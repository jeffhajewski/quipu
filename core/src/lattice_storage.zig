const std = @import("std");
const aggregation = @import("aggregation.zig");
const patterns = @import("patterns.zig");
const providers = @import("providers.zig");
const storage = @import("storage.zig");
const streams = @import("streams.zig");

const c = @cImport({
    @cInclude("lattice.h");
});

/// Every Quipu node carries this Lattice label in addition to its Quipu label,
/// so a label scan enumerates the whole store.
const node_label = "QuipuNode";
/// Internal adapter metadata node (never carries `QuipuNode` or `QuipuSearchable`).
const meta_label = "__QuipuMeta";
/// Nodes that full-text search may return carry this label. One FTS index is
/// declared over (search_label, search_property), so BM25 statistics are shared
/// and scores are comparable across Quipu labels.
const search_label = "QuipuSearchable";
const search_property = "searchText";
const vector_key = "embedding";
/// Scoped 0.21.0 two-tier VSQ8 vector index for non-Assertion vector-indexed
/// nodes (`exclude_assertions = true`), avoiding Assertion overfetch loops.
const content_label = "QuipuContent";
const content_vector_key = "contentVec";
/// Episodic, semantic, and entity graph nodes eligible for topological community
/// detection (`CALL algo.leiden`), excluding audit/telemetry hubs (`Retrieval`,
/// `Feedback`), internal scheduler nodes (`Job`, `Schema`), and `CognitiveCheck` lenses.
const memory_graph_label = "QuipuMemory";
/// Scoped 0.21.0 two-tier VSQ8 vector index dedicated to `Assertion` claims.
const assertion_label = "Assertion";
const assertion_vector_key = "assertionVec";
/// Internal metathinking `CognitiveCheck` label kept in the single `.lattice` DB
/// while isolated from user-content FTS/vector/GraphRAG queries unless
/// `only_label == "CognitiveCheck"` is explicitly requested.
const cognitive_check_label = "CognitiveCheck";
const cognitive_check_vector_key = "checkVec";
/// Fields that hold a node's searchable text, in priority order.
const search_text_fields = [_][]const u8{ "searchText", "content", "text", "name", "question" };
/// Lattice's tokenizer ignores tokens outside this length range.
const min_term_len: usize = 2;
const max_term_len: usize = 64;

const default_page_size: u32 = 4096;
/// Payloads at or above 256 bytes are stored as 16B `LATTICE_VALUE_SPAN` handles
/// inside LatticeDB 0.25.0's content-addressed LZ4 `BLOBS` B+Tree; shorter values
/// remain inline strings so tiny metadata records pay zero indirection.
const span_inline_threshold: usize = 256;
const default_vector_dimensions: u16 = 128;
pub const default_local_vector_dimensions: u16 = 384;
pub const default_local_embedding_model = "bge-small";
pub const default_ollama_vector_dimensions: u16 = 768;
const default_embedding_model = "lattice_hash_embed";
const default_openrouter_embedding_url = "https://openrouter.ai/api/v1/embeddings";
const default_openrouter_embedding_model = "openai/text-embedding-3-small";
pub const default_ollama_embedding_url = "http://localhost:11434/api/embed";
pub const default_ollama_embedding_model = "nomic-embed-text";

/// Native equality indexes declared on searchable/vector labels so LatticeDB
/// 0.24.0 `lattice_fts_search_filtered_txn` and `lattice_vector_search_filtered_txn`
/// push multi-tenant scope and `quipuLabel` predicates into Top-K index evaluation.
const search_filter_properties = [_][:0]const u8{
    "quipuLabel",
    "projectId",
    "userId",
    "agentId",
    "tenantId",
    "scopeKey",
};
const lattice_file_magic: u32 = 0x4C54_4442; // "LTDB"
const lattice_ext_magic: u32 = 0x3458_544C; // "LTX4"
const lattice_header_ext_offset: usize = 200;
const lattice_header_dims_offset: usize = 204;
/// Most inputs one batched embedding request carries. OpenAI accepts 2048.
const embedding_batch_max_inputs: usize = 128;
/// Most text bytes one batched embedding request carries. Every token covers at
/// least one byte, so a batch stays far under OpenAI's 300K-token request limit.
const embedding_batch_max_bytes: usize = 128 * 1024;
const default_embedding_timeout_ms: u32 = 60_000;

pub const EmbeddingProviderKind = enum {
    hash,
    /// Built-in LatticeDB 0.24.0 GGUF BERT engine (Apple Accelerate AMX / Metal GPU / SIMD).
    local,
    openai_compatible,
    ollama,
};

pub const Options = struct {
    io: std.Io,
    page_size: u32 = default_page_size,
    vector_dimensions: u16 = default_vector_dimensions,
    /// When true and `path` already exists with a recorded vector index,
    /// preserve the store's recorded vector dimensions instead of failing
    /// with `error.VectorConfigMismatch`.
    adopt_existing_dimensions: bool = false,
    /// Open as a concurrent cross-process WAL snapshot reader (`read_only = true`)
    /// alongside an active writer without acquiring an exclusive writer lock.
    read_only: bool = false,
    /// Optional secret passphrase enabling XChaCha20-Poly1305 AEAD encrypted-at-rest
    /// database, WAL, and journal vaults (`lattice_open_encrypted`).
    encryption_key: ?[]const u8 = null,
    embedding_provider: EmbeddingProviderKind = .hash,
    embedding_url: []const u8 = default_openrouter_embedding_url,
    embedding_model: []const u8 = default_embedding_model,
    embedding_api_key: ?[]const u8 = null,
    embedding_request_dimensions: bool = false,
    embedding_timeout_ms: ?u32 = default_embedding_timeout_ms,
    /// When false (default), uses `LATTICE_SYNC_MODE_NORMAL` so WAL commits
    /// survive process crashes without stalling every transaction on a physical
    /// disk fsync (SQLite WAL parity). Set true for power-cut per-commit fsync.
    full_sync: bool = false,
    skip_close: bool = false,
};

const NodeIndex = struct {
    node_id: u64,
    label: []u8,
    /// Carries `search_label`, so full-text search can return it.
    searchable: bool,
    /// Has a vector in the HNSW index.
    has_vector: bool,

    fn deinit(self: NodeIndex, allocator: std.mem.Allocator) void {
        allocator.free(self.label);
    }
};

/// What a node write puts into the search indexes. Computed before the write
/// transaction opens, so a provider embedding call never holds the writer.
const IndexPlan = struct {
    /// Text for `search_property`; null when the node is not searchable.
    text: ?[]u8 = null,
    vector: ?[]f32 = null,
    entity_canonical_name: ?[]u8 = null,
    is_deleted: bool = false,
    /// Values for the native property indexes; see `storage.indexed_properties`.
    indexed: storage.IndexedValues = @splat(null),
    /// Typed scalar properties promoted onto native LatticeDB node properties.
    typed: aggregation.TypedNodeProperties = .{},

    fn deinit(self: IndexPlan, allocator: std.mem.Allocator) void {
        if (self.text) |text| allocator.free(text);
        if (self.vector) |vector| allocator.free(vector);
        if (self.entity_canonical_name) |cname| allocator.free(cname);
        storage.freeIndexedValues(allocator, self.indexed);
        self.typed.deinit(allocator);
    }
};

fn freeEdge(allocator: std.mem.Allocator, edge: storage.Edge) void {
    allocator.free(edge.qid);
    allocator.free(edge.from_qid);
    allocator.free(edge.to_qid);
    allocator.free(edge.edge_type);
    allocator.free(edge.properties_json);
}

const TxUndoEntry = struct {
    qid: []u8,
    node_id: u64,
    had_previous: bool,
    prev_label: ?[]u8 = null,
    prev_searchable: bool = false,
    prev_has_vector: bool = false,

    fn deinit(self: TxUndoEntry, allocator: std.mem.Allocator) void {
        allocator.free(self.qid);
        if (self.prev_label) |lbl| allocator.free(lbl);
    }
};

const PendingStreamPublish = struct {
    stream: []u8,
    sequence: u64,
};

const EdgeMeta = struct {
    qid: []u8,
    has_custom_props: bool,
};

const ReadTx = struct {
    tx: *c.lattice_txn,
    owned: bool,
};

const WriteTx = struct {
    tx: *c.lattice_txn,
    standalone: bool,
};

pub const LatticeAdapter = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    db: ?*c.lattice_database,
    path: []u8,
    qid_to_node: std.StringHashMap(NodeIndex),
    /// Lattice node id to qid. Values borrow the keys of `qid_to_node`, which
    /// are never removed outside transaction rollback.
    node_to_qid: std.AutoHashMap(u64, []const u8),
    page_size: u32,
    vector_dimensions: u16,
    embedding_provider: EmbeddingProviderKind,
    embedding_url: [:0]u8,
    embedding_model: [:0]u8,
    embedding_api_key: ?[:0]u8,
    embedding_request_dimensions: bool,
    embedding_timeout_ms: ?u32,
    read_only: bool = false,
    skip_close: bool,
    http_client: ?std.http.Client = null,
    meta_node_id: ?u64 = null,
    persisted_runtime_id: u64 = 0,
    active_tx: ?*c.lattice_txn = null,
    tx_depth: usize = 0,
    tx_aborted: bool = false,
    tx_saved_runtime_id: u64 = 1,
    tx_saved_persisted_runtime_id: u64 = 0,
    tx_saved_meta_node_id: ?u64 = null,
    tx_undo: std.ArrayList(TxUndoEntry) = .empty,
    tx_pending_publishes: std.ArrayList(PendingStreamPublish) = .empty,
    stream_notify: ?storage.StreamNotify = null,
    next_tx_id: u64 = 1,
    next_runtime_id: u64 = 1,
    /// Vectors from `prefetchEmbeddings`, keyed by the exact text embedded.
    /// Keys and values are owned and live until `clearPrefetched`.
    prefetched: std.StringHashMapUnmanaged([]f32) = .empty,
    /// Cached edge metadata (`edge_id -> { qid, has_custom_props }`) so
    /// repeated `findEdges` graph traversals avoid per-edge B+Tree property
    /// FFI lookups for the common `{}` case.
    edge_meta: std.AutoHashMapUnmanaged(u64, EdgeMeta) = .empty,
    /// True when LatticeDB 0.21.0 Format-5 scoped VSQ8 vector indexes
    /// (`QuipuContent.contentVec` and `Assertion.assertionVec`) are active.
    scoped_vectors_enabled: bool = false,
    /// True when the dedicated `CognitiveCheck.checkVec` scoped vector index is active.
    check_vectors_enabled: bool = false,
    is_fork: bool = false,
    fork_base_qids: std.StringHashMapUnmanaged(u64) = .empty,
    fork_base_edges: std.StringHashMapUnmanaged(void) = .empty,

    /// Inspects an existing `.lattice` database header without acquiring a
    /// file lock and returns its recorded vector dimensions, or null when the
    /// file does not exist or has no recorded format-4 vector configuration.
    pub fn storedVectorDimensions(io: std.Io, path: []const u8) ?u16 {
        const file = (if (std.fs.path.isAbsolute(path))
            std.Io.Dir.openFileAbsolute(io, path, .{})
        else
            std.Io.Dir.cwd().openFile(io, path, .{})) catch return null;
        defer file.close(io);

        var header: [208]u8 = undefined;
        const read_len = file.readPositionalAll(io, &header, 0) catch return null;
        if (read_len < lattice_header_dims_offset + 2) return null;
        const magic = std.mem.readInt(u32, header[0..4], .little);
        if (magic != lattice_file_magic) return null;
        const ext_magic = std.mem.readInt(u32, header[lattice_header_ext_offset..][0..4], .little);
        if (ext_magic != lattice_ext_magic) return null;
        const dims = std.mem.readInt(u16, header[lattice_header_dims_offset..][0..2], .little);
        if (dims == 0 or dims > 4096) return null;
        return dims;
    }

    pub fn open(allocator: std.mem.Allocator, path: []const u8, options: Options) !LatticeAdapter {
        const owned_path = try allocator.dupe(u8, path);
        var owned_path_transferred = false;
        errdefer if (!owned_path_transferred) allocator.free(owned_path);
        const owned_embedding_url = if (options.embedding_provider == .ollama)
            if (std.mem.eql(u8, options.embedding_url, default_openrouter_embedding_url))
                try allocator.dupeZ(u8, default_ollama_embedding_url)
            else
                try normalizeOllamaEmbeddingUrl(allocator, options.embedding_url, false)
        else
            try allocator.dupeZ(u8, options.embedding_url);
        var owned_embedding_url_transferred = false;
        errdefer if (!owned_embedding_url_transferred) allocator.free(owned_embedding_url);
        const resolved_model = if (options.embedding_provider == .ollama and std.mem.eql(u8, options.embedding_model, default_embedding_model))
            default_ollama_embedding_model
        else if (options.embedding_provider == .local and std.mem.eql(u8, options.embedding_model, default_embedding_model))
            default_local_embedding_model
        else
            options.embedding_model;
        const owned_embedding_model = try allocator.dupeZ(u8, resolved_model);
        var owned_embedding_model_transferred = false;
        errdefer if (!owned_embedding_model_transferred) allocator.free(owned_embedding_model);
        const owned_embedding_api_key = if (options.embedding_api_key) |api_key| try allocator.dupeZ(u8, api_key) else null;
        var owned_embedding_api_key_transferred = false;
        errdefer if (!owned_embedding_api_key_transferred) if (owned_embedding_api_key) |api_key| allocator.free(api_key);

        const path_z = try allocator.dupeZ(u8, path);
        defer allocator.free(path_z);

        var effective_dimensions: u16 = options.vector_dimensions;
        if (options.adopt_existing_dimensions or options.read_only) {
            if (storedVectorDimensions(options.io, path)) |existing_dims| {
                effective_dimensions = existing_dims;
            }
        }
        const effective_page_size = @max(options.page_size, minPageSizeForDimensions(effective_dimensions));

        var opts = c.lattice_open_options_v5{
            .struct_size = @sizeOf(c.lattice_open_options_v5),
            .create = !options.read_only,
            .read_only = options.read_only,
            .cache_size_mb = 100,
            .page_size = effective_page_size,
            .enable_vector = !options.read_only,
            // A store that already has a vector index opens only with the
            // dimensions and metric it records; anything else is
            // `error.VectorConfigMismatch`.
            .vector_dimensions = if (options.read_only) 0 else effective_dimensions,
            .enable_wal = true,
            .enable_adjacency_cache = false,
            .lock = true,
            .sync_mode = if (options.full_sync) c.LATTICE_SYNC_MODE_FULL else c.LATTICE_SYNC_MODE_NORMAL,
            .full_fsync = c.LATTICE_FULL_FSYNC_DEFAULT,
            // `vectorSearch` turns distances into scores assuming cosine.
            .vector_metric = c.LATTICE_VECTOR_METRIC_COSINE,
            .vector_m = 0,
            .vector_ef_construction = 0,
            // The changefeed records every property change with its old and
            // new value in full, so it would keep forgotten text. Nothing in
            // Quipu reads it.
            .changefeed_retention = c.LATTICE_CHANGEFEED_RETENTION_OFF,
            .changefeed_retention_value = 0,
        };
        var db: ?*c.lattice_database = null;
        const openDatabase = struct {
            fn call(pz: [:0]const u8, enc_key: ?[]const u8, o: *const c.lattice_open_options_v5, out_db: *?*c.lattice_database) c.lattice_error {
                if (enc_key) |ek| {
                    if (ek.len > 0) return c.lattice_open_encrypted(pz.ptr, ek.ptr, ek.len, o, out_db);
                }
                return c.lattice_open_v5(pz.ptr, o, out_db);
            }
        }.call;
        const open_rc = openDatabase(path_z, options.encryption_key, &opts, &db);
        if (open_rc == c.LATTICE_ERROR_CONFIG_MISMATCH and (options.adopt_existing_dimensions or options.read_only)) {
            opts.vector_dimensions = 0;
            try check(openDatabase(path_z, options.encryption_key, &opts, &db));
            if (storedVectorDimensions(options.io, path)) |folded_dims| {
                effective_dimensions = folded_dims;
            }
        } else {
            try check(open_rc);
        }

        var self = LatticeAdapter{
            .allocator = allocator,
            .io = options.io,
            .db = db,
            .path = owned_path,
            .qid_to_node = std.StringHashMap(NodeIndex).init(allocator),
            .node_to_qid = std.AutoHashMap(u64, []const u8).init(allocator),
            .page_size = effective_page_size,
            .vector_dimensions = effective_dimensions,
            .embedding_provider = options.embedding_provider,
            .embedding_url = owned_embedding_url,
            .embedding_model = owned_embedding_model,
            .embedding_api_key = owned_embedding_api_key,
            .embedding_request_dimensions = options.embedding_request_dimensions,
            .embedding_timeout_ms = options.embedding_timeout_ms,
            .read_only = options.read_only,
            .skip_close = options.skip_close,
        };
        owned_path_transferred = true;
        owned_embedding_url_transferred = true;
        owned_embedding_model_transferred = true;
        owned_embedding_api_key_transferred = true;
        errdefer self.deinit();
        if (!options.read_only) {
            // Turning the changefeed off drops its events a few at a time, at
            // checkpoints. A store written with the feed on (every store from
            // before LatticeDB 0.17) may hold forgotten text there, so drop them
            // all now.
            try check(c.lattice_changefeed_trim(self.db, null));
            try self.ensureSchema();
            try self.loadIndexes();
            try self.ensureScopedVectorIndexes();
        } else {
            var ignored_stale = std.ArrayList(u64).empty;
            defer ignored_stale.deinit(self.allocator);
            try self.readIndexes(&ignored_stale);
            try self.detectScopedVectorIndexesReadOnly();
        }
        return self;
    }

    pub fn deinit(self: *LatticeAdapter) void {
        if (self.active_tx) |tx| {
            self.rollbackQuiet(tx);
            self.active_tx = null;
            self.tx_depth = 0;
            self.tx_aborted = false;
        }
        self.clearTxUndo();
        self.tx_undo.deinit(self.allocator);
        self.clearTxPendingPublishes();
        self.tx_pending_publishes.deinit(self.allocator);
        if (self.http_client) |*client| {
            client.deinit();
            self.http_client = null;
        }
        self.clearPrefetched();
        self.prefetched.deinit(self.allocator);
        self.clearEdgeMeta();
        self.edge_meta.deinit(self.allocator);
        var fbq_it = self.fork_base_qids.keyIterator();
        while (fbq_it.next()) |k| self.allocator.free(k.*);
        self.fork_base_qids.deinit(self.allocator);
        var fbe_it = self.fork_base_edges.keyIterator();
        while (fbe_it.next()) |k| self.allocator.free(k.*);
        self.fork_base_edges.deinit(self.allocator);
        self.node_to_qid.deinit();
        var it = self.qid_to_node.iterator();
        while (it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            entry.value_ptr.deinit(self.allocator);
        }
        self.qid_to_node.deinit();
        if (self.db) |db| {
            if (self.skip_close) {
                self.db = null;
            } else {
                _ = c.lattice_close(db);
                self.db = null;
            }
        }
        self.allocator.free(self.path);
        self.allocator.free(self.embedding_url);
        self.allocator.free(self.embedding_model);
        if (self.embedding_api_key) |api_key| self.allocator.free(api_key);
    }

    pub fn adapter(self: *LatticeAdapter) storage.Adapter {
        return .{
            .context = self,
            .vtable = &vtable,
        };
    }

    pub fn latticeVersion() []const u8 {
        const version = c.lattice_version();
        if (version == null) return "unknown";
        return std.mem.span(version);
    }

    pub fn nextRuntimeId(self: *const LatticeAdapter) u64 {
        return @max(self.next_runtime_id, 1);
    }

    pub const ReindexStats = struct {
        nodesCopied: usize = 0,
        edgesCopied: usize = 0,
        streamsCopied: usize = 0,
        vectorsEmbedded: usize = 0,
        vectorDimensions: u16 = 0,
        embeddingModel: []const u8 = "",
    };

    /// Rebuilds an existing LatticeDB store into a fresh file configured with
    /// `options` (new vector dimensions, page size, and embedding model/provider),
    /// re-embedding all searchable vector-indexed nodes plus active `Summary` and
    /// `Assertion` quantized vectors, verifying store integrity, and atomically
    /// swapping the rebuilt database into place.
    pub fn reindexStore(allocator: std.mem.Allocator, path: []const u8, options: Options) !ReindexStats {
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        const ExportNode = struct {
            qid: []u8,
            label: []u8,
            properties_json: []u8,
        };
        const ExportEdge = struct {
            qid: []u8,
            from_qid: []u8,
            to_qid: []u8,
            edge_type: []u8,
            properties_json: []u8,
        };

        const path_z = try arena.dupeZ(u8, path);
        var read_opts = c.lattice_open_options_v5{
            .struct_size = @sizeOf(c.lattice_open_options_v5),
            .create = false,
            .read_only = true,
            .cache_size_mb = 100,
            .page_size = default_page_size,
            .enable_vector = false,
            .vector_dimensions = default_vector_dimensions,
            .enable_wal = true,
            .enable_adjacency_cache = false,
            .lock = true,
            .sync_mode = if (options.full_sync) c.LATTICE_SYNC_MODE_FULL else c.LATTICE_SYNC_MODE_NORMAL,
            .full_fsync = c.LATTICE_FULL_FSYNC_DEFAULT,
            .vector_metric = 0,
            .vector_m = 0,
            .vector_ef_construction = 0,
            .changefeed_retention = 0,
            .changefeed_retention_value = 0,
        };
        var old_db: ?*c.lattice_database = null;
        try check(c.lattice_open_v5(path_z.ptr, &read_opts, &old_db));
        var old_db_closed = false;
        defer if (!old_db_closed) if (old_db) |db| {
            _ = c.lattice_close(db);
        };

        var exported_nodes = std.ArrayList(ExportNode).empty;
        var exported_edges = std.ArrayList(ExportEdge).empty;
        var exported_streams = std.ArrayList(storage.StreamEntry).empty;
        var old_next_runtime_id: u64 = 1;

        {
            var old_tx: ?*c.lattice_txn = null;
            try check(c.lattice_begin(old_db, c.LATTICE_TXN_READ_ONLY, &old_tx));
            defer _ = c.lattice_rollback(old_tx);

            var old_id_to_qid = std.AutoHashMap(u64, []const u8).init(arena);
            const node_ids = try nodesWithLabel(arena, old_tx.?, node_label);
            try exported_nodes.ensureTotalCapacity(arena, node_ids.len);
            for (node_ids) |node_id| {
                const qid = (try readNodeString(arena, old_tx.?, node_id, "qid")) orelse continue;
                const label = (try readNodeString(arena, old_tx.?, node_id, "quipuLabel")) orelse continue;
                const props = (try readNodeString(arena, old_tx.?, node_id, "propertiesJson")) orelse try arena.dupe(u8, "{}");
                try old_id_to_qid.put(node_id, qid);
                exported_nodes.appendAssumeCapacity(.{
                    .qid = qid,
                    .label = label,
                    .properties_json = props,
                });
            }

            const meta_ids = try nodesWithLabel(arena, old_tx.?, meta_label);
            if (meta_ids.len > 0) {
                if (try readNodeInt(old_tx.?, meta_ids[0], "nextRuntimeId")) |stored_next| {
                    if (stored_next > 0) old_next_runtime_id = @intCast(stored_next);
                }
            }

            var edge_res: ?*c.lattice_edge_result = null;
            try check(c.lattice_edge_scan(old_tx.?, null, 0, &edge_res));
            defer if (edge_res) |ptr| c.lattice_edge_result_free(ptr);
            const edge_count = c.lattice_edge_result_count(edge_res);
            try exported_edges.ensureTotalCapacity(arena, edge_count);
            var idx: u32 = 0;
            while (idx < edge_count) : (idx += 1) {
                var src_id: c.lattice_node_id = 0;
                var dst_id: c.lattice_node_id = 0;
                var type_ptr: [*c]const u8 = null;
                var type_len: c_uint = 0;
                try check(c.lattice_edge_result_get(edge_res, idx, &src_id, &dst_id, &type_ptr, &type_len));
                var edge_id: c.lattice_edge_id = 0;
                try check(c.lattice_edge_result_get_id(edge_res, idx, &edge_id));
                const edge_qid = (try readEdgeString(arena, old_tx.?, edge_id, "qid")) orelse continue;
                const from_qid = (try readEdgeString(arena, old_tx.?, edge_id, "fromQid")) orelse
                    (if (old_id_to_qid.get(src_id)) |q| try arena.dupe(u8, q) else continue);
                const to_qid = (try readEdgeString(arena, old_tx.?, edge_id, "toQid")) orelse
                    (if (old_id_to_qid.get(dst_id)) |q| try arena.dupe(u8, q) else continue);
                const edge_type = try arena.dupe(u8, type_ptr[0..type_len]);
                const props = (try readEdgeString(arena, old_tx.?, edge_id, "propertiesJson")) orelse try arena.dupe(u8, "{}");
                exported_edges.appendAssumeCapacity(.{
                    .qid = edge_qid,
                    .from_qid = from_qid,
                    .to_qid = to_qid,
                    .edge_type = edge_type,
                    .properties_json = props,
                });
            }
        }

        for (streams.materialized_streams) |spec| {
            var after_seq: u64 = 0;
            while (true) {
                var batch: ?*c.lattice_stream_batch = null;
                try check(c.lattice_stream_read(old_db, spec.name.ptr, spec.name.len, after_seq, 1000, 0, &batch));
                defer if (batch) |ptr| c.lattice_stream_batch_free(ptr);
                const ptr = batch orelse break;
                const count = c.lattice_stream_batch_count(ptr);
                if (count == 0) break;
                var i: usize = 0;
                while (i < count) : (i += 1) {
                    var sequence: u64 = 0;
                    var kind_ptr: [*c]const u8 = null;
                    var kind_len: usize = 0;
                    var payload_val: ?*const c.lattice_value = null;
                    try check(c.lattice_stream_batch_get(ptr, i, &sequence, &kind_ptr, &kind_len, &payload_val));
                    after_seq = @max(after_seq, sequence);
                    const value = payload_val orelse continue;
                    if (value.type != c.LATTICE_VALUE_STRING) continue;
                    const str = value.data.string_val;
                    const payload = if (str.len == 0) try arena.dupe(u8, "") else try arena.dupe(u8, str.ptr[0..str.len]);
                    try exported_streams.append(arena, .{
                        .stream = spec.name,
                        .sequence = sequence,
                        .payload_json = payload,
                    });
                }
                if (count < 1000) break;
            }
        }

        std.mem.sort(storage.StreamEntry, exported_streams.items, {}, struct {
            fn before(_: void, a: storage.StreamEntry, b: storage.StreamEntry) bool {
                return a.sequence < b.sequence;
            }
        }.before);

        const tmp_path = try std.fmt.allocPrint(arena, "{s}.reindex.tmp", .{path});
        const tmp_wal_path = try std.fmt.allocPrint(arena, "{s}-wal", .{tmp_path});
        deletePathQuiet(options.io, tmp_path);
        deletePathQuiet(options.io, tmp_wal_path);
        errdefer {
            deletePathQuiet(options.io, tmp_path);
            deletePathQuiet(options.io, tmp_wal_path);
        }

        var stats = ReindexStats{
            .vectorDimensions = options.vector_dimensions,
            .embeddingModel = options.embedding_model,
        };

        {
            var target = try LatticeAdapter.open(allocator, tmp_path, options);
            defer target.deinit();
            const target_adapter = target.adapter();

            // Collect texts that need embeddings in the target store.
            var embed_texts = std.ArrayList([]const u8).empty;
            for (exported_nodes.items) |item| {
                if (try searchTextFor(arena, item.label, item.properties_json)) |text| {
                    if (isVectorIndexedLabel(item.label)) {
                        try embed_texts.append(arena, text);
                    }
                }
                if (try quantizedVectorTextForReindex(arena, item.label, item.properties_json)) |qtext| {
                    try embed_texts.append(arena, qtext);
                }
            }

            var batch_start: usize = 0;
            while (batch_start < embed_texts.items.len) {
                const batch_end = @min(batch_start + 64, embed_texts.items.len);
                try target_adapter.prefetchEmbeddings(embed_texts.items[batch_start..batch_end]);
                batch_start = batch_end;
            }
            defer target_adapter.clearPrefetchedEmbeddings();

            const tx_token = try target_adapter.beginTransaction();
            errdefer target_adapter.rollbackTransaction(tx_token) catch {};

            for (exported_nodes.items) |item| {
                const updated_props = try rewriteNodePropertiesForReindex(
                    arena,
                    target_adapter,
                    item.label,
                    item.properties_json,
                    options.embedding_model,
                );
                if (isVectorIndexedLabel(item.label)) {
                    if (try searchTextFor(arena, item.label, updated_props)) |_| {
                        stats.vectorsEmbedded += 1;
                    }
                }
                try target_adapter.putNode(.{
                    .qid = item.qid,
                    .label = item.label,
                    .properties_json = updated_props,
                });
                stats.nodesCopied += 1;
            }

            for (exported_edges.items) |edge| {
                try target_adapter.putEdge(.{
                    .qid = edge.qid,
                    .from_qid = edge.from_qid,
                    .to_qid = edge.to_qid,
                    .edge_type = edge.edge_type,
                    .properties_json = edge.properties_json,
                });
                stats.edgesCopied += 1;
            }

            var last_seq: u64 = 0;
            for (exported_streams.items) |entry| {
                while (last_seq + 1 < entry.sequence) {
                    const pad = try target_adapter.appendStream("__quipu.reindex.pad", "{}");
                    last_seq = pad.sequence;
                }
                const published = try target_adapter.appendStream(entry.stream, entry.payload_json);
                last_seq = published.sequence;
                stats.streamsCopied += 1;
            }

            target.next_runtime_id = @max(target.next_runtime_id, old_next_runtime_id);
            try target_adapter.commitTransaction(tx_token);

            const issues = try target_adapter.verify(allocator);
            defer {
                freeIssues(allocator, issues);
                allocator.free(issues);
            }
            if (issues.len > 0) return error.VerificationFailed;
        }

        // Release old file lock right before atomic swap.
        if (old_db) |db| {
            _ = c.lattice_close(db);
            old_db = null;
            old_db_closed = true;
        }
        const old_wal_path = try std.fmt.allocPrint(arena, "{s}-wal", .{path});
        deletePathQuiet(options.io, old_wal_path);
        try std.Io.Dir.rename(std.Io.Dir.cwd(), tmp_path, std.Io.Dir.cwd(), path, options.io);
        deletePathQuiet(options.io, tmp_wal_path);

        return stats;
    }

    fn capabilities(context: *anyopaque) storage.Capabilities {
        const self = ctx(context);
        return .{
            .backend = "lattice",
            .durable = true,
            .full_text = true,
            .vector = true,
            .streams = true,
            .transactions = true,
            .verification = true,
            .vector_dimensions = self.vector_dimensions,
            .embedding_model = self.embedding_model,
        };
    }

    /// Declares the full-text index and the equality indexes behind
    /// `findNodes`. Schema operations cannot run while a write transaction is
    /// open, so this happens once, at open.
    fn ensureSchema(self: *LatticeAdapter) !void {
        var exists = false;
        try check(c.lattice_node_fts_index_exists(self.db, search_label, search_property, &exists));
        if (!exists) try check(c.lattice_node_fts_index_create(self.db, search_label, search_property));

        var missing: [storage.indexed_properties.len]bool = @splat(false);
        var any_missing = false;
        for (storage.indexed_properties, 0..) |name, index| {
            missing[index] = !try self.labelPropertyIndexExists(node_label, name);
            any_missing = any_missing or missing[index];
        }
        if (any_missing) {
            // Copy the values into native properties first: index creation reads
            // them, and an interrupted backfill is redone because the index is
            // still missing at the next open.
            try self.backfillIndexedProperties();
            for (storage.indexed_properties, 0..) |name, index| {
                if (!missing[index]) continue;
                try check(c.lattice_node_property_index_create(self.db, node_label, name.ptr));
            }
        }
        // Declare 0.24.0 search pre-filter equality indexes on `QuipuSearchable`
        // so `lattice_fts_search_filtered_txn` pushes scope & label predicates into Top-K.
        try self.ensureSearchFilterIndexes(search_label);
    }

    /// Lattice reports a lookup on an undeclared index as unsupported.
    fn labelPropertyIndexExists(self: *LatticeAdapter, label: [:0]const u8, name: [:0]const u8) !bool {
        const tx = try self.beginRead();
        defer self.rollbackQuiet(tx);
        var probe = stringValue("\x00");
        var ids: [*c]c.lattice_node_id = null;
        var count: usize = 0;
        const rc = c.lattice_nodes_find_by_label_property(tx, label.ptr, name.ptr, &probe, 1, &ids, &count);
        if (ids != null) c.lattice_free_node_ids(ids, count);
        if (rc == c.LATTICE_ERROR_UNSUPPORTED) return false;
        try check(rc);
        return true;
    }

    fn ensureSearchFilterIndexes(self: *LatticeAdapter, label: [:0]const u8) !void {
        for (search_filter_properties) |prop| {
            if (try self.labelPropertyIndexExists(label, prop)) continue;
            const rc = c.lattice_node_property_index_create(self.db, label.ptr, prop.ptr);
            if (rc != c.LATTICE_OK and rc != c.LATTICE_ERROR_UNSUPPORTED) try check(rc);
        }
    }

    fn detectScopedVectorIndexesReadOnly(self: *LatticeAdapter) !void {
        if (self.vector_dimensions == 0) {
            self.scoped_vectors_enabled = false;
            self.check_vectors_enabled = false;
            return;
        }
        var content_exists = false;
        var assertion_exists = false;
        var check_exists = false;
        if (c.lattice_node_vector_index_exists(self.db, content_label, content_vector_key, &content_exists) != c.LATTICE_OK) {
            self.scoped_vectors_enabled = false;
            return;
        }
        if (c.lattice_node_vector_index_exists(self.db, assertion_label, assertion_vector_key, &assertion_exists) != c.LATTICE_OK) {
            self.scoped_vectors_enabled = false;
            return;
        }
        if (c.lattice_node_vector_index_exists(self.db, cognitive_check_label, cognitive_check_vector_key, &check_exists) == c.LATTICE_OK) {
            self.check_vectors_enabled = check_exists;
        }
        self.scoped_vectors_enabled = content_exists and assertion_exists;
    }

    /// Writes the native copy of every indexed property for nodes stored before
    /// the indexes existed.
    fn backfillIndexedProperties(self: *LatticeAdapter) !void {
        const tx = try self.beginWrite();
        errdefer self.rollbackQuiet(tx);
        const node_ids = try nodesWithLabel(self.allocator, tx, node_label);
        defer self.allocator.free(node_ids);
        for (node_ids) |node_id| {
            const properties_json = (try readNodeString(self.allocator, tx, node_id, "propertiesJson")) orelse continue;
            defer self.allocator.free(properties_json);
            const indexed = try storage.indexedValues(self.allocator, properties_json);
            defer storage.freeIndexedValues(self.allocator, indexed);
            try writeIndexedProperties(self.allocator, tx, node_id, indexed, true);
        }
        try check(c.lattice_commit(tx));
    }

    fn loadIndexes(self: *LatticeAdapter) !void {
        var stale_vectors = std.ArrayList(u64).empty;
        defer stale_vectors.deinit(self.allocator);
        try self.readIndexes(&stale_vectors);
        if (stale_vectors.items.len == 0) return;

        const tx = try self.beginWrite();
        errdefer self.rollbackQuiet(tx);
        for (stale_vectors.items) |node_id| try self.dropNodeVector(tx, node_id);
        try check(c.lattice_commit(tx));
    }

    /// Declares LatticeDB 0.21.0 scoped two-tier VSQ8 vector indexes for
    /// non-Assertion content (`QuipuContent.contentVec`) and extracted claims
    /// (`Assertion.assertionVec`), backfilling existing global vectors in-place
    /// without external embedding calls. Legacy pre-Format-5 files fall back
    /// transparently to the global `embedding` vector index.
    fn ensureScopedVectorIndexes(self: *LatticeAdapter) !void {
        if (self.vector_dimensions == 0) {
            self.scoped_vectors_enabled = false;
            return;
        }
        var content_exists = false;
        const rc_exists_content = c.lattice_node_vector_index_exists(self.db, content_label, content_vector_key, &content_exists);
        if (rc_exists_content != c.LATTICE_OK) {
            if (rc_exists_content == c.LATTICE_ERROR_OUT_OF_MEMORY or rc_exists_content == c.LATTICE_ERROR_IO) try check(rc_exists_content);
            self.scoped_vectors_enabled = false;
            return;
        }

        var assertion_exists = false;
        const rc_exists_assertion = c.lattice_node_vector_index_exists(self.db, assertion_label, assertion_vector_key, &assertion_exists);
        if (rc_exists_assertion != c.LATTICE_OK) {
            if (rc_exists_assertion == c.LATTICE_ERROR_OUT_OF_MEMORY or rc_exists_assertion == c.LATTICE_ERROR_IO) try check(rc_exists_assertion);
            self.scoped_vectors_enabled = false;
            return;
        }

        if (!content_exists) {
            const rc_create = c.lattice_node_vector_index_create(
                self.db,
                content_label,
                content_vector_key,
                self.vector_dimensions,
                c.LATTICE_VECTOR_METRIC_COSINE,
                0,
                0,
            );
            if (rc_create != c.LATTICE_OK) {
                if (rc_create == c.LATTICE_ERROR_OUT_OF_MEMORY or rc_create == c.LATTICE_ERROR_IO) try check(rc_create);
                self.scoped_vectors_enabled = false;
                return;
            }
        }
        if (!assertion_exists) {
            const rc_create = c.lattice_node_vector_index_create(
                self.db,
                assertion_label,
                assertion_vector_key,
                self.vector_dimensions,
                c.LATTICE_VECTOR_METRIC_COSINE,
                0,
                0,
            );
            if (rc_create != c.LATTICE_OK) {
                if (rc_create == c.LATTICE_ERROR_OUT_OF_MEMORY or rc_create == c.LATTICE_ERROR_IO) try check(rc_create);
                self.scoped_vectors_enabled = false;
                return;
            }
        }

        if ((!content_exists or !assertion_exists) and self.qid_to_node.count() > 0) {
            const tx = try self.beginWrite();
            errdefer self.rollbackQuiet(tx);
            var modified = false;
            var it = self.qid_to_node.iterator();
            while (it.next()) |entry| {
                const info = entry.value_ptr.*;
                if (!info.has_vector) continue;
                var vec_ptr: [*c]f32 = null;
                var dims: u32 = 0;
                try check(c.lattice_node_get_vector(tx, info.node_id, vector_key, &vec_ptr, &dims));
                defer c.lattice_free_vector(vec_ptr, dims);
                if (vec_ptr == null or dims != self.vector_dimensions) continue;
                if (std.mem.eql(u8, info.label, assertion_label)) {
                    if (!assertion_exists) {
                        try check(c.lattice_node_set_vector(tx, info.node_id, assertion_vector_key, vec_ptr, dims));
                        modified = true;
                    }
                } else if (isContentVectorIndexedLabel(info.label)) {
                    if (!content_exists) {
                        try check(c.lattice_node_add_label(tx, info.node_id, content_label));
                        try check(c.lattice_node_set_vector(tx, info.node_id, content_vector_key, vec_ptr, dims));
                        modified = true;
                    }
                }
            }
            if (modified) {
                try check(c.lattice_commit(tx));
            } else {
                self.rollbackQuiet(tx);
            }
        }
        try self.ensureSearchFilterIndexes(content_label);
        try self.ensureSearchFilterIndexes(assertion_label);
        self.scoped_vectors_enabled = true;

        var check_exists = false;
        if (c.lattice_node_vector_index_exists(self.db, cognitive_check_label, cognitive_check_vector_key, &check_exists) == c.LATTICE_OK) {
            if (!check_exists) {
                const rc_chk = c.lattice_node_vector_index_create(
                    self.db,
                    cognitive_check_label,
                    cognitive_check_vector_key,
                    self.vector_dimensions,
                    c.LATTICE_VECTOR_METRIC_COSINE,
                    0,
                    0,
                );
                if (rc_chk == c.LATTICE_OK) {
                    check_exists = true;
                    if (self.qid_to_node.count() > 0) {
                        const tx = try self.beginWrite();
                        errdefer self.rollbackQuiet(tx);
                        var modified = false;
                        var it = self.qid_to_node.iterator();
                        while (it.next()) |entry| {
                            const info = entry.value_ptr.*;
                            if (!info.has_vector or !std.mem.eql(u8, info.label, cognitive_check_label)) continue;
                            var vec_ptr: [*c]f32 = null;
                            var dims: u32 = 0;
                            try check(c.lattice_node_get_vector(tx, info.node_id, vector_key, &vec_ptr, &dims));
                            defer c.lattice_free_vector(vec_ptr, dims);
                            if (vec_ptr == null or dims != self.vector_dimensions) continue;
                            try check(c.lattice_node_set_vector(tx, info.node_id, cognitive_check_vector_key, vec_ptr, dims));
                            modified = true;
                        }
                        if (modified) {
                            try check(c.lattice_commit(tx));
                        } else {
                            self.rollbackQuiet(tx);
                        }
                    }
                }
            }
            if (check_exists) {
                try self.ensureSearchFilterIndexes(cognitive_check_label);
                self.check_vectors_enabled = true;
            }
        }
    }

    fn clearEdgeMeta(self: *LatticeAdapter) void {
        var it = self.edge_meta.valueIterator();
        while (it.next()) |meta| self.allocator.free(meta.qid);
        self.edge_meta.clearRetainingCapacity();
    }

    fn putEdgeMetaCache(self: *LatticeAdapter, edge_id: u64, qid: []const u8, has_custom_props: bool) void {
        if (self.edge_meta.getPtr(edge_id)) |existing| {
            if (!std.mem.eql(u8, existing.qid, qid)) {
                const duped = self.allocator.dupe(u8, qid) catch {
                    if (self.edge_meta.fetchRemove(edge_id)) |kv| self.allocator.free(kv.value.qid);
                    return;
                };
                self.allocator.free(existing.qid);
                existing.qid = duped;
            }
            existing.has_custom_props = has_custom_props;
            return;
        }
        const duped = self.allocator.dupe(u8, qid) catch return;
        self.edge_meta.put(self.allocator, edge_id, .{
            .qid = duped,
            .has_custom_props = has_custom_props,
        }) catch {
            self.allocator.free(duped);
        };
    }

    /// Rebuilds the in-memory indexes from the store. `stale_vectors` receives
    /// every node that holds a vector it should not: a build against LatticeDB
    /// 0.17 could not remove a vector and left a constant placeholder on a
    /// forgotten or unsearchable node.
    fn readIndexes(self: *LatticeAdapter, stale_vectors: *std.ArrayList(u64)) !void {
        const tx = try self.beginRead();
        defer self.rollbackQuiet(tx);

        const searchable_ids = try nodesWithLabel(self.allocator, tx, search_label);
        defer self.allocator.free(searchable_ids);
        var searchable = std.AutoHashMap(u64, void).init(self.allocator);
        defer searchable.deinit();
        for (searchable_ids) |node_id| try searchable.put(node_id, {});

        const node_ids = try nodesWithLabel(self.allocator, tx, node_label);
        defer self.allocator.free(node_ids);
        for (node_ids) |node_id| {
            const qid = (try readNodeString(self.allocator, tx, node_id, "qid")) orelse continue;
            defer self.allocator.free(qid);
            const label = (try readNodeString(self.allocator, tx, node_id, "quipuLabel")) orelse continue;
            defer self.allocator.free(label);
            const is_searchable = searchable.contains(node_id);
            // Vectors are written only for searchable nodes with vector-indexed
            // labels, and removed when either stops holding.
            const has_vector = is_searchable and isVectorIndexedLabel(label);
            if (!has_vector and try nodeHoldsVector(tx, node_id)) try stale_vectors.append(self.allocator, node_id);
            try self.indexNode(qid, node_id, label, is_searchable, has_vector);
            self.trackRuntimeId(qid);
        }

        // Fast path: read persisted sequential runtime id counter from `__QuipuMeta`
        // so opening a large database does not have to scan every edge in the store.
        const meta_ids = try nodesWithLabel(self.allocator, tx, meta_label);
        defer self.allocator.free(meta_ids);
        if (meta_ids.len > 0) {
            self.meta_node_id = meta_ids[0];
            if (try readNodeInt(tx, meta_ids[0], "nextRuntimeId")) |stored_next| {
                if (stored_next > 0) {
                    const as_u64: u64 = @intCast(stored_next);
                    self.next_runtime_id = @max(self.next_runtime_id, as_u64);
                    self.persisted_runtime_id = as_u64;
                }
            }
        } else if (node_ids.len > 0) {
            // Legacy store without `__QuipuMeta`: scan edge qids once.
            var result: ?*c.lattice_edge_result = null;
            try check(c.lattice_edge_scan(tx, null, 0, &result));
            defer if (result) |ptr| c.lattice_edge_result_free(ptr);
            const count = c.lattice_edge_result_count(result);
            var index: u32 = 0;
            while (index < count) : (index += 1) {
                var edge_id: c.lattice_edge_id = 0;
                try check(c.lattice_edge_result_get_id(result, index, &edge_id));
                const qid = (try readEdgeString(self.allocator, tx, edge_id, "qid")) orelse continue;
                defer self.allocator.free(qid);
                self.trackRuntimeId(qid);
            }
        }
    }

    fn syncMetaRuntimeId(self: *LatticeAdapter, tx: *c.lattice_txn) !void {
        if (self.next_runtime_id <= self.persisted_runtime_id and self.meta_node_id != null) return;
        const meta_id: u64 = if (self.meta_node_id) |id| id else blk: {
            var created: c.lattice_node_id = 0;
            try check(c.lattice_node_create(tx, meta_label, &created));
            const id: u64 = @intCast(created);
            self.meta_node_id = id;
            break :blk id;
        };
        const clamped: i64 = @intCast(@min(self.next_runtime_id, @as(u64, std.math.maxInt(i64))));
        var val = c.lattice_value{
            .type = c.LATTICE_VALUE_INT,
            .data = .{ .int_val = clamped },
        };
        try check(c.lattice_node_set_property(tx, @intCast(meta_id), "nextRuntimeId", &val));
        self.persisted_runtime_id = self.next_runtime_id;
    }

    fn recordTxUndo(self: *LatticeAdapter, qid: []const u8, node_id: u64, existing: ?NodeIndex) !void {
        const qid_copy = try self.allocator.dupe(u8, qid);
        errdefer self.allocator.free(qid_copy);
        const prev_label = if (existing) |e| try self.allocator.dupe(u8, e.label) else null;
        errdefer if (prev_label) |lbl| self.allocator.free(lbl);
        try self.tx_undo.append(self.allocator, .{
            .qid = qid_copy,
            .node_id = node_id,
            .had_previous = existing != null,
            .prev_label = prev_label,
            .prev_searchable = if (existing) |e| e.searchable else false,
            .prev_has_vector = if (existing) |e| e.has_vector else false,
        });
    }

    fn clearTxUndo(self: *LatticeAdapter) void {
        for (self.tx_undo.items) |entry| entry.deinit(self.allocator);
        self.tx_undo.clearRetainingCapacity();
    }

    fn clearTxPendingPublishes(self: *LatticeAdapter) void {
        for (self.tx_pending_publishes.items) |entry| self.allocator.free(entry.stream);
        self.tx_pending_publishes.clearRetainingCapacity();
    }

    fn replayTxUndo(self: *LatticeAdapter) void {
        var i = self.tx_undo.items.len;
        while (i > 0) {
            i -= 1;
            const entry = self.tx_undo.items[i];
            if (entry.had_previous) {
                if (self.qid_to_node.getPtr(entry.qid)) |current| {
                    // Swap back `prev_label` ownership into `current.label`.
                    self.allocator.free(current.label);
                    current.label = entry.prev_label.?;
                    current.node_id = entry.node_id;
                    current.searchable = entry.prev_searchable;
                    current.has_vector = entry.prev_has_vector;
                    self.allocator.free(entry.qid);
                    continue;
                }
            } else {
                _ = self.node_to_qid.remove(entry.node_id);
                if (self.qid_to_node.fetchRemove(entry.qid)) |removed| {
                    self.allocator.free(removed.key);
                    removed.value.deinit(self.allocator);
                }
            }
            entry.deinit(self.allocator);
        }
        self.tx_undo.clearRetainingCapacity();
    }

    fn acquireReadTx(self: *LatticeAdapter) !ReadTx {
        if (self.active_tx) |tx| return .{ .tx = tx, .owned = false };
        return .{ .tx = try self.beginRead(), .owned = true };
    }

    fn releaseReadTx(self: *LatticeAdapter, read_tx: ReadTx) void {
        if (read_tx.owned) self.rollbackQuiet(read_tx.tx);
    }

    fn acquireWriteTx(self: *LatticeAdapter) !WriteTx {
        if (self.active_tx) |tx| {
            if (self.tx_aborted) return error.TransactionAborted;
            return .{ .tx = tx, .standalone = false };
        }
        return .{ .tx = try self.beginWrite(), .standalone = true };
    }

    fn putNode(context: *anyopaque, node: storage.Node) !void {
        const self = ctx(context);
        if (isReservedLabel(node.label) or node.label.len == 0) return error.InvalidRequest;

        const plan = try self.planIndexes(node);
        defer plan.deinit(self.allocator);
        const is_searchable = plan.text != null;
        const has_vector = plan.vector != null;

        const label_z = try self.allocator.dupeZ(u8, node.label);
        defer self.allocator.free(label_z);

        // Pre-allocate in-memory index strings and capacity BEFORE touching/committing
        // Lattice so `indexNode` cannot fail after a standalone commit.
        const key_copy = try self.allocator.dupe(u8, node.qid);
        var key_transferred = false;
        errdefer if (!key_transferred) self.allocator.free(key_copy);
        const label_copy = try self.allocator.dupe(u8, node.label);
        var label_transferred = false;
        errdefer if (!label_transferred) self.allocator.free(label_copy);
        try self.qid_to_node.ensureUnusedCapacity(1);
        try self.node_to_qid.ensureUnusedCapacity(1);

        const write_tx = try self.acquireWriteTx();
        const tx = write_tx.tx;
        errdefer if (write_tx.standalone) self.rollbackQuiet(tx);

        var was_searchable = false;
        var had_vector = false;
        var prev_was_assertion_vec = false;
        var prev_was_check_vec = false;
        var prev_was_content_vec = false;
        const next_is_assertion_vec = has_vector and std.mem.eql(u8, node.label, assertion_label);
        const next_is_check_vec = has_vector and std.mem.eql(u8, node.label, cognitive_check_label);
        const next_is_content_vec = has_vector and isContentVectorIndexedLabel(node.label);
        const prev_entry = self.qid_to_node.get(node.qid);
        const existed = prev_entry != null;
        const node_id: u64 = if (prev_entry) |entry| blk: {
            was_searchable = entry.searchable;
            had_vector = entry.has_vector;
            prev_was_assertion_vec = had_vector and std.mem.eql(u8, entry.label, assertion_label);
            prev_was_check_vec = had_vector and std.mem.eql(u8, entry.label, cognitive_check_label);
            prev_was_content_vec = had_vector and isContentVectorIndexedLabel(entry.label);
            // Scoped vector removal resolves the index via the node's current
            // labels in `tx`, so drop retired scoped vectors BEFORE removing labels.
            if (self.scoped_vectors_enabled) {
                if (prev_was_assertion_vec and !next_is_assertion_vec) {
                    try removeScopedVectorQuiet(tx, entry.node_id, assertion_vector_key);
                }
                if (prev_was_content_vec and !next_is_content_vec) {
                    try removeScopedVectorQuiet(tx, entry.node_id, content_vector_key);
                    try check(c.lattice_node_remove_label(tx, entry.node_id, content_label));
                }
            }
            if (self.check_vectors_enabled and prev_was_check_vec and !next_is_check_vec) {
                try removeScopedVectorQuiet(tx, entry.node_id, cognitive_check_vector_key);
            }
            if (!std.mem.eql(u8, entry.label, node.label)) {
                const old_label_z = try self.allocator.dupeZ(u8, entry.label);
                defer self.allocator.free(old_label_z);
                try check(c.lattice_node_remove_label(tx, entry.node_id, old_label_z.ptr));
                try check(c.lattice_node_add_label(tx, entry.node_id, label_z.ptr));
                try setNodeString(tx, entry.node_id, "quipuLabel", node.label);
            }
            break :blk entry.node_id;
        } else blk: {
            var created: c.lattice_node_id = 0;
            try check(c.lattice_node_create(tx, label_z.ptr, &created));
            try check(c.lattice_node_add_label(tx, created, node_label));
            try setNodeString(tx, created, "qid", node.qid);
            try setNodeString(tx, created, "quipuLabel", node.label);
            break :blk @intCast(created);
        };

        const props_span = try setNodeTextOrSpan(tx, node_id, "propertiesJson", node.properties_json);
        const next_is_memory_graph = !isMemoryGraphExcludedLabel(node.label) and !plan.is_deleted;
        if (next_is_memory_graph) {
            try check(c.lattice_node_add_label(tx, node_id, memory_graph_label));
        } else if (existed) {
            _ = c.lattice_node_remove_label(tx, node_id, memory_graph_label);
        }
        try writeIndexedProperties(self.allocator, tx, node_id, plan.indexed, existed);
        try writeTypedProperties(tx, node_id, plan.typed, existed);
        if (std.mem.eql(u8, node.label, "Entity")) {
            if (plan.entity_canonical_name) |cname| {
                try setNodeString(tx, node_id, "canonicalName", cname);
            } else if (existed) {
                var clear_val: c.lattice_value = std.mem.zeroes(c.lattice_value);
                clear_val.type = c.LATTICE_VALUE_NULL;
                try check(c.lattice_node_set_property(tx, @intCast(node_id), "canonicalName", &clear_val));
            }
        }
        if (plan.text) |text| {
            try setNodeSearchTextOrSubspan(tx, node_id, text, node.properties_json, props_span);
            if (!was_searchable) try check(c.lattice_node_add_label(tx, node_id, search_label));
        } else if (was_searchable) {
            // Dropping the label removes the node from the index at commit;
            // clearing the text keeps forgotten content out of the record.
            try check(c.lattice_node_remove_label(tx, node_id, search_label));
            try setNodeString(tx, node_id, search_property, "");
        }

        if (plan.vector) |vector| {
            try check(c.lattice_node_set_vector(tx, node_id, vector_key, vector.ptr, @intCast(vector.len)));
            if (self.check_vectors_enabled and next_is_check_vec) {
                try check(c.lattice_node_set_vector(tx, node_id, cognitive_check_vector_key, vector.ptr, @intCast(vector.len)));
            }
            if (self.scoped_vectors_enabled) {
                if (next_is_assertion_vec) {
                    try check(c.lattice_node_set_vector(tx, node_id, assertion_vector_key, vector.ptr, @intCast(vector.len)));
                } else if (next_is_content_vec) {
                    if (!prev_was_content_vec) {
                        try check(c.lattice_node_add_label(tx, node_id, content_label));
                    }
                    try check(c.lattice_node_set_vector(tx, node_id, content_vector_key, vector.ptr, @intCast(vector.len)));
                }
            }
        } else if (had_vector) {
            try check(c.lattice_node_remove_vector(tx, node_id, vector_key));
        }

        if (!write_tx.standalone) {
            try self.recordTxUndo(node.qid, node_id, prev_entry);
            self.trackRuntimeId(node.qid);
        } else {
            const saved_id = self.next_runtime_id;
            const saved_meta = self.meta_node_id;
            const saved_persisted = self.persisted_runtime_id;
            self.trackRuntimeId(node.qid);
            self.syncMetaRuntimeId(tx) catch |err| {
                self.next_runtime_id = saved_id;
                self.meta_node_id = saved_meta;
                self.persisted_runtime_id = saved_persisted;
                return err;
            };
            check(c.lattice_commit(tx)) catch |err| {
                self.next_runtime_id = saved_id;
                self.meta_node_id = saved_meta;
                self.persisted_runtime_id = saved_persisted;
                return err;
            };
        }

        const map_entry = self.qid_to_node.getOrPutAssumeCapacity(key_copy);
        if (map_entry.found_existing) {
            self.allocator.free(key_copy);
            key_transferred = true;
            map_entry.value_ptr.deinit(self.allocator);
        } else {
            key_transferred = true;
        }
        label_transferred = true;
        map_entry.value_ptr.* = .{ .node_id = node_id, .label = label_copy, .searchable = is_searchable, .has_vector = has_vector };
        self.node_to_qid.putAssumeCapacity(node_id, map_entry.key_ptr.*);
    }

    fn planIndexes(self: *LatticeAdapter, node: storage.Node) !IndexPlan {
        var plan = IndexPlan{};
        errdefer plan.deinit(self.allocator);
        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, node.properties_json, .{}) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return plan,
        };
        defer parsed.deinit();
        const object = switch (parsed.value) {
            .object => |object| object,
            else => return plan,
        };
        plan.is_deleted = jsonBool(object.get("deleted")) == true;
        plan.indexed = try storage.indexedValuesFromObject(self.allocator, object);
        plan.typed = try aggregation.extractTypedPropertiesFromObject(self.allocator, node.label, object);
        plan.text = try searchTextFromObject(self.allocator, node.label, object);
        if (std.mem.eql(u8, node.label, "Entity") and jsonBool(object.get("deleted")) != true) {
            if (jsonString(object.get("canonicalName"))) |cname| {
                const trimmed_cname = std.mem.trim(u8, cname, " \t\r\n");
                if (trimmed_cname.len > 0) {
                    plan.entity_canonical_name = try self.allocator.dupe(u8, trimmed_cname);
                }
            }
        }
        if (plan.text) |text| {
            if (isVectorIndexedLabel(node.label)) {
                // A prefetched vector embeds this exact text with the same
                // model and dimensions, so it is the vector embed would return.
                const vector = if (self.prefetched.get(text)) |prefetched|
                    try self.allocator.dupe(f32, prefetched)
                else
                    try self.embed(self.allocator, text);
                if (vector.len == 0) {
                    self.allocator.free(vector);
                } else {
                    plan.vector = vector;
                }
            }
        }
        return plan;
    }

    fn getNode(context: *anyopaque, allocator: std.mem.Allocator, qid: []const u8) !?storage.Node {
        const self = ctx(context);
        const index = self.qid_to_node.get(qid) orelse return null;
        const read_tx = try self.acquireReadTx();
        defer self.releaseReadTx(read_tx);

        const properties_json = (try readNodeString(allocator, read_tx.tx, index.node_id, "propertiesJson")) orelse return null;
        errdefer allocator.free(properties_json);
        const label = try allocator.dupe(u8, index.label);
        errdefer allocator.free(label);
        return .{
            .qid = try allocator.dupe(u8, qid),
            .label = label,
            .properties_json = properties_json,
        };
    }

    /// Stores the edge as a native Lattice edge between the endpoint nodes, with
    /// its qid and properties as edge properties. Both endpoints must exist.
    /// Putting an edge whose qid already joins the same endpoints updates it.
    fn putEdge(context: *anyopaque, edge: storage.Edge) !void {
        const self = ctx(context);
        const from = self.qid_to_node.get(edge.from_qid) orelse return error.NotFound;
        const to = self.qid_to_node.get(edge.to_qid) orelse return error.NotFound;
        const type_z = try self.allocator.dupeZ(u8, edge.edge_type);
        defer self.allocator.free(type_z);

        const write_tx = try self.acquireWriteTx();
        const tx = write_tx.tx;
        errdefer if (write_tx.standalone) self.rollbackQuiet(tx);

        var is_new = false;
        const edge_id = (try self.findEdgeId(tx, from.node_id, to.node_id, type_z, edge.qid)) orelse blk: {
            var created: c.lattice_edge_id = 0;
            try check(c.lattice_edge_create(tx, from.node_id, to.node_id, type_z.ptr, &created));
            try setEdgeString(tx, created, "qid", edge.qid);
            try setEdgeString(tx, created, "fromQid", edge.from_qid);
            try setEdgeString(tx, created, "toQid", edge.to_qid);
            is_new = true;
            break :blk created;
        };
        const has_custom_props = !std.mem.eql(u8, edge.properties_json, "{}");
        if (!is_new or has_custom_props) {
            try setEdgeTextOrSpan(tx, edge_id, "propertiesJson", edge.properties_json);
        }
        if (!write_tx.standalone) {
            self.trackRuntimeId(edge.qid);
        } else {
            const saved_id = self.next_runtime_id;
            const saved_meta = self.meta_node_id;
            const saved_persisted = self.persisted_runtime_id;
            self.trackRuntimeId(edge.qid);
            self.syncMetaRuntimeId(tx) catch |err| {
                self.next_runtime_id = saved_id;
                self.meta_node_id = saved_meta;
                self.persisted_runtime_id = saved_persisted;
                return err;
            };
            check(c.lattice_commit(tx)) catch |err| {
                self.next_runtime_id = saved_id;
                self.meta_node_id = saved_meta;
                self.persisted_runtime_id = saved_persisted;
                return err;
            };
        }
        self.putEdgeMetaCache(@intCast(edge_id), edge.qid, has_custom_props);
    }

    fn deleteEdge(context: *anyopaque, from_qid: []const u8, to_qid: []const u8, edge_type: []const u8) !void {
        const self = ctx(context);
        const from = self.qid_to_node.get(from_qid) orelse return;
        const to = self.qid_to_node.get(to_qid) orelse return;
        const type_z = try self.allocator.dupeZ(u8, edge_type);
        defer self.allocator.free(type_z);

        const write_tx = try self.acquireWriteTx();
        const tx = write_tx.tx;
        errdefer if (write_tx.standalone) self.rollbackQuiet(tx);

        const rc = c.lattice_edge_delete(tx, from.node_id, to.node_id, type_z.ptr);
        if (rc != c.LATTICE_OK and rc != c.LATTICE_ERROR_NOT_FOUND) try check(rc);
        if (write_tx.standalone) try check(c.lattice_commit(tx));
        self.clearEdgeMeta();
    }

    fn findEdgeId(
        self: *LatticeAdapter,
        tx: *c.lattice_txn,
        from_node: u64,
        to_node: u64,
        edge_type_z: [:0]const u8,
        qid: []const u8,
    ) !?c.lattice_edge_id {
        var result: ?*c.lattice_edge_result = null;
        try check(c.lattice_edge_get_outgoing_by_type(tx, from_node, edge_type_z.ptr, 0, &result));
        defer if (result) |ptr| c.lattice_edge_result_free(ptr);
        const count = c.lattice_edge_result_count(result);
        var index: u32 = 0;
        while (index < count) : (index += 1) {
            var source: c.lattice_node_id = 0;
            var target: c.lattice_node_id = 0;
            var type_ptr: [*c]const u8 = null;
            var type_len: c_uint = 0;
            try check(c.lattice_edge_result_get(result, index, &source, &target, &type_ptr, &type_len));
            if (target != to_node) continue;
            var edge_id: c.lattice_edge_id = 0;
            try check(c.lattice_edge_result_get_id(result, index, &edge_id));
            if (self.edge_meta.get(@intCast(edge_id))) |cached| {
                if (std.mem.eql(u8, cached.qid, qid)) return edge_id;
                continue;
            }
            const existing_qid = (try readEdgeString(self.allocator, tx, edge_id, "qid")) orelse continue;
            defer self.allocator.free(existing_qid);
            if (std.mem.eql(u8, existing_qid, qid)) return edge_id;
        }
        return null;
    }

    fn findEdges(context: *anyopaque, allocator: std.mem.Allocator, query: storage.EdgeQuery) ![]storage.Edge {
        const self = ctx(context);
        if (query.limit == 0) return allocator.alloc(storage.Edge, 0);

        const from_node: ?u64 = if (query.from_qid) |qid| (self.qid_to_node.get(qid) orelse return allocator.alloc(storage.Edge, 0)).node_id else null;
        const to_node: ?u64 = if (query.to_qid) |qid| (self.qid_to_node.get(qid) orelse return allocator.alloc(storage.Edge, 0)).node_id else null;
        const type_z: ?[:0]u8 = if (query.edge_type) |edge_type| try allocator.dupeZ(u8, edge_type) else null;
        defer if (type_z) |value| allocator.free(value);
        const type_ptr: [*c]const u8 = if (type_z) |value| value.ptr else null;
        // Ask Lattice for at most `limit` only when it applies every filter;
        // its 0 means unlimited.
        const native_limit: usize = if ((from_node != null and to_node != null) or query.limit == storage.unlimited) 0 else query.limit;

        const read_tx = try self.acquireReadTx();
        defer self.releaseReadTx(read_tx);
        const tx = read_tx.tx;

        var result: ?*c.lattice_edge_result = null;
        if (from_node) |node_id| {
            if (type_z != null) {
                try check(c.lattice_edge_get_outgoing_by_type(tx, node_id, type_ptr, native_limit, &result));
            } else {
                try check(c.lattice_edge_get_outgoing(tx, node_id, &result));
            }
        } else if (to_node) |node_id| {
            if (type_z != null) {
                try check(c.lattice_edge_get_incoming_by_type(tx, node_id, type_ptr, native_limit, &result));
            } else {
                try check(c.lattice_edge_get_incoming(tx, node_id, &result));
            }
        } else {
            try check(c.lattice_edge_scan(tx, type_ptr, native_limit, &result));
        }
        defer if (result) |ptr| c.lattice_edge_result_free(ptr);

        var edges = std.ArrayList(storage.Edge).empty;
        errdefer {
            for (edges.items) |edge| freeEdge(allocator, edge);
            edges.deinit(allocator);
        }

        const count = c.lattice_edge_result_count(result);
        var index: u32 = 0;
        while (index < count and edges.items.len < query.limit) : (index += 1) {
            var source: c.lattice_node_id = 0;
            var target: c.lattice_node_id = 0;
            var edge_type_ptr: [*c]const u8 = null;
            var edge_type_len: c_uint = 0;
            try check(c.lattice_edge_result_get(result, index, &source, &target, &edge_type_ptr, &edge_type_len));
            if (from_node) |expected| if (source != expected) continue;
            if (to_node) |expected| if (target != expected) continue;
            const edge_type: []const u8 = if (edge_type_len == 0) "" else edge_type_ptr[0..edge_type_len];
            if (query.edge_type) |expected| if (!std.mem.eql(u8, edge_type, expected)) continue;
            const from_qid = self.node_to_qid.get(source) orelse continue;
            const to_qid = self.node_to_qid.get(target) orelse continue;

            var edge_id: c.lattice_edge_id = 0;
            try check(c.lattice_edge_result_get_id(result, index, &edge_id));
            const eid_u64: u64 = @intCast(edge_id);
            var qid: []u8 = undefined;
            var properties_json: []u8 = undefined;
            if (self.edge_meta.get(eid_u64)) |cached| {
                qid = try allocator.dupe(u8, cached.qid);
                errdefer allocator.free(qid);
                properties_json = if (cached.has_custom_props)
                    (try readEdgeString(allocator, tx, edge_id, "propertiesJson")) orelse try allocator.dupe(u8, "{}")
                else
                    try allocator.dupe(u8, "{}");
            } else {
                qid = (try readEdgeString(allocator, tx, edge_id, "qid")) orelse continue;
                errdefer allocator.free(qid);
                const raw_props = try readEdgeString(allocator, tx, edge_id, "propertiesJson");
                const has_custom = if (raw_props) |rp| !std.mem.eql(u8, rp, "{}") else false;
                properties_json = raw_props orelse try allocator.dupe(u8, "{}");
                self.putEdgeMetaCache(eid_u64, qid, has_custom);
            }
            errdefer allocator.free(properties_json);
            const owned_from = try allocator.dupe(u8, from_qid);
            errdefer allocator.free(owned_from);
            const owned_to = try allocator.dupe(u8, to_qid);
            errdefer allocator.free(owned_to);
            const owned_type = try allocator.dupe(u8, edge_type);
            errdefer allocator.free(owned_type);
            try edges.append(allocator, .{
                .qid = qid,
                .from_qid = owned_from,
                .to_qid = owned_to,
                .edge_type = owned_type,
                .properties_json = properties_json,
            });
        }
        return edges.toOwnedSlice(allocator);
    }

    /// Candidates come from the native equality index of each indexed property
    /// in `where` (intersected), or else from a label scan. Lattice node ids
    /// grow with creation, so they order the result and serve as the cursor.
    /// Unindexed properties are checked against each candidate's JSON.
    fn findNodes(context: *anyopaque, allocator: std.mem.Allocator, query: storage.NodeQuery) !storage.NodePage {
        const self = ctx(context);
        var qids = std.ArrayList([]u8).empty;
        errdefer {
            for (qids.items) |qid| allocator.free(qid);
            qids.deinit(allocator);
        }
        for (query.where) |match| {
            if (match.value.len == 0) return .{ .qids = try qids.toOwnedSlice(allocator) };
        }
        if (query.limit == 0) return .{ .qids = try qids.toOwnedSlice(allocator) };

        const read_tx = try self.acquireReadTx();
        defer self.releaseReadTx(read_tx);
        const tx = read_tx.tx;

        var indexed_matches: [storage.indexed_properties.len]storage.PropertyMatch = undefined;
        var indexed_count: usize = 0;
        for (query.where) |match| {
            if (storage.indexedPropertyIndex(match.name) == null) continue;
            if (indexed_count < indexed_matches.len) {
                indexed_matches[indexed_count] = match;
                indexed_count += 1;
            }
        }
        std.mem.sort(storage.PropertyMatch, indexed_matches[0..indexed_count], {}, moreSelectivePropertyMatch);

        var candidates: ?[]u64 = null;
        defer if (candidates) |ids| allocator.free(ids);
        for (indexed_matches[0..indexed_count]) |match| {
            const prop_idx = storage.indexedPropertyIndex(match.name).?;
            const prop_key = storage.indexed_properties[prop_idx];
            const ids = try self.findIdsByProperty(allocator, tx, prop_key, match.value, if (candidates == null) query.label else null);
            if (candidates) |previous| {
                defer allocator.free(ids);
                const kept = intersectSorted(previous, ids);
                candidates = try allocator.realloc(previous, kept);
                if (kept == 0) break;
            } else {
                candidates = ids;
                if (ids.len == 0) break;
            }
        }
        if (candidates == null) {
            const ids = try nodesWithLabel(allocator, tx, query.label orelse node_label);
            std.mem.sort(u64, ids, {}, std.sort.asc(u64));
            candidates = ids;
        }
        const ids = candidates.?;

        var next: ?u64 = null;
        var position: usize = switch (query.order) {
            .oldest_first => if (query.after) |after| std.sort.upperBound(u64, ids, after, orderU64) else 0,
            .newest_first => if (query.after) |after| std.sort.lowerBound(u64, ids, after, orderU64) else ids.len,
        };
        while (true) {
            const node_id = switch (query.order) {
                .oldest_first => blk: {
                    if (position >= ids.len) break;
                    position += 1;
                    break :blk ids[position - 1];
                },
                .newest_first => blk: {
                    if (position == 0) break;
                    position -= 1;
                    break :blk ids[position];
                },
            };
            const qid = self.node_to_qid.get(node_id) orelse continue;
            if (query.label) |label| {
                const entry = self.qid_to_node.get(qid) orelse continue;
                if (!std.mem.eql(u8, entry.label, label)) continue;
            }
            if (!try self.matchesUnindexed(allocator, tx, node_id, query.where)) continue;
            try qids.ensureUnusedCapacity(allocator, 1);
            qids.appendAssumeCapacity(try allocator.dupe(u8, qid));
            if (qids.items.len >= query.limit) {
                next = node_id;
                break;
            }
        }
        return .{ .qids = try qids.toOwnedSlice(allocator), .next = next };
    }

    fn matchesUnindexed(self: *LatticeAdapter, allocator: std.mem.Allocator, tx: *c.lattice_txn, node_id: u64, where: []const storage.PropertyMatch) !bool {
        _ = self;
        var has_unindexed = false;
        for (where) |match| {
            if (storage.indexedPropertyIndex(match.name) == null) {
                has_unindexed = true;
                break;
            }
        }
        if (!has_unindexed) return true;
        const properties_json = (try readNodeString(allocator, tx, node_id, "propertiesJson")) orelse return false;
        defer allocator.free(properties_json);
        return storage.matchesUnindexedJson(allocator, properties_json, where);
    }

    /// Empty text enumerates every node, searchable or not, in creation order.
    /// Other text is ranked by BM25 over the searchable nodes' `searchText`,
    /// matching any query term via a single bounded native LatticeDB `OR`
    /// full-text query, best first.
    fn fullTextSearch(context: *anyopaque, allocator: std.mem.Allocator, query: storage.FullTextQuery) ![]storage.SearchHit {
        const self = ctx(context);
        if (query.limit == 0) return allocator.alloc(storage.SearchHit, 0);
        if (query.exclude_assertions and query.only_label != null and std.mem.eql(u8, query.only_label.?, assertion_label)) {
            return allocator.alloc(storage.SearchHit, 0);
        }
        if (query.text.len == 0) {
            return self.enumerateLabelFiltered(allocator, node_label, query.limit, query.only_label, query.exclude_assertions);
        }

        const or_query = if (query.match_all_terms)
            try buildNativeAndQuery(allocator, query.text)
        else
            try buildNativeOrQuery(allocator, query.text);
        defer allocator.free(or_query);
        if (or_query.len == 0) return allocator.alloc(storage.SearchHit, 0);

        const pushdown = resolveNativeFilterPushdown(query.scope_filter, query.only_label);

        const read_tx = try self.acquireReadTx();
        defer self.releaseReadTx(read_tx);

        var hits = std.ArrayList(storage.SearchHit).empty;
        errdefer {
            for (hits.items) |hit| allocator.free(hit.qid);
            hits.deinit(allocator);
        }

        const label_pushed_down = pushdown != null and std.mem.eql(u8, pushdown.?.key, "quipuLabel");
        const has_post_filter = (query.only_label != null and !label_pushed_down) or query.exclude_assertions or query.only_label == null;
        var request_limit: usize = if (query.limit == storage.unlimited)
            std.math.maxInt(u32)
        else if (has_post_filter)
            @min(query.limit *| 2, std.math.maxInt(u32))
        else
            @min(query.limit, std.math.maxInt(u32));

        while (true) {
            hits.clearRetainingCapacity();
            const limit_u32: u32 = @intCast(@min(request_limit, std.math.maxInt(u32)));
            var result: ?*c.lattice_fts_result = null;
            if (pushdown) |pd| {
                var filter_val = stringValue(pd.value);
                try check(c.lattice_fts_search_filtered_txn(
                    read_tx.tx,
                    search_label,
                    search_property,
                    or_query.ptr,
                    limit_u32,
                    pd.key.ptr,
                    &filter_val,
                    &result,
                ));
            } else {
                try check(c.lattice_fts_search_txn(
                    read_tx.tx,
                    search_label,
                    search_property,
                    or_query.ptr,
                    or_query.len,
                    limit_u32,
                    &result,
                ));
            }
            defer if (result) |ptr| c.lattice_fts_result_free(ptr);

            const count = c.lattice_fts_result_count(result);
            var index: u32 = 0;
            while (index < count and hits.items.len < query.limit) : (index += 1) {
                var node_id: c.lattice_node_id = 0;
                var score: f32 = 0;
                try check(c.lattice_fts_result_get(result, index, &node_id, &score));
                const qid = self.node_to_qid.get(@intCast(node_id)) orelse continue;
                const entry = self.qid_to_node.get(qid) orelse continue;
                if (!entry.searchable) continue;
                if (query.only_label) |lbl| {
                    if (!std.mem.eql(u8, entry.label, lbl)) continue;
                } else if (std.mem.eql(u8, entry.label, cognitive_check_label)) {
                    continue;
                }
                if (query.exclude_assertions and std.mem.eql(u8, entry.label, assertion_label)) continue;
                if (query.scope_filter) |sf| {
                    if (pushdown == null or !std.mem.eql(u8, pushdown.?.key, sf.name)) {
                        const prop_val = (try readNodeString(allocator, read_tx.tx, entry.node_id, "propertiesJson")) orelse continue;
                        defer allocator.free(prop_val);
                        if (!try storage.propertyStringEquals(allocator, prop_val, sf.name, sf.value)) continue;
                    }
                }
                try hits.append(allocator, .{ .qid = try allocator.dupe(u8, qid), .score = score });
            }
            if (!has_post_filter or hits.items.len >= query.limit or count < limit_u32 or limit_u32 == std.math.maxInt(u32)) {
                break;
            }
            for (hits.items) |hit| allocator.free(hit.qid);
            request_limit = @min(request_limit *| 2, std.math.maxInt(u32));
        }
        return hits.toOwnedSlice(allocator);
    }

    fn enumerateLabel(self: *LatticeAdapter, allocator: std.mem.Allocator, label: []const u8, limit: usize) ![]storage.SearchHit {
        return self.enumerateLabelFiltered(allocator, label, limit, null, false);
    }

    fn enumerateLabelFiltered(
        self: *LatticeAdapter,
        allocator: std.mem.Allocator,
        label: []const u8,
        limit: usize,
        only_label: ?[]const u8,
        exclude_assertions: bool,
    ) ![]storage.SearchHit {
        const read_tx = try self.acquireReadTx();
        defer self.releaseReadTx(read_tx);
        const node_ids = try nodesWithLabel(allocator, read_tx.tx, label);
        defer allocator.free(node_ids);
        // A label scan returns ids in no particular order; ids grow with
        // creation.
        std.mem.sort(u64, node_ids, {}, std.sort.asc(u64));

        var hits = std.ArrayList(storage.SearchHit).empty;
        errdefer {
            for (hits.items) |hit| allocator.free(hit.qid);
            hits.deinit(allocator);
        }
        for (node_ids) |node_id| {
            if (hits.items.len >= limit) break;
            const qid = self.node_to_qid.get(node_id) orelse continue;
            const entry = self.qid_to_node.get(qid) orelse continue;
            if (only_label) |lbl| {
                if (!std.mem.eql(u8, entry.label, lbl)) continue;
            } else if (std.mem.eql(u8, entry.label, cognitive_check_label)) {
                continue;
            }
            if (exclude_assertions and std.mem.eql(u8, entry.label, assertion_label)) continue;
            try hits.append(allocator, .{ .qid = try allocator.dupe(u8, qid), .score = 1.0 });
        }
        return hits.toOwnedSlice(allocator);
    }

    fn vectorSearch(context: *anyopaque, allocator: std.mem.Allocator, query: storage.VectorQuery) ![]storage.SearchHit {
        const self = ctx(context);
        if (query.vector.len == 0 or query.limit == 0) return allocator.alloc(storage.SearchHit, 0);
        if (query.exclude_assertions and query.only_label != null and std.mem.eql(u8, query.only_label.?, assertion_label)) {
            return allocator.alloc(storage.SearchHit, 0);
        }

        const read_tx = try self.acquireReadTx();
        defer self.releaseReadTx(read_tx);

        var hits = std.ArrayList(storage.SearchHit).empty;
        errdefer {
            for (hits.items) |hit| allocator.free(hit.qid);
            hits.deinit(allocator);
        }

        const use_assertion_scoped = self.scoped_vectors_enabled and
            query.only_label != null and
            std.mem.eql(u8, query.only_label.?, assertion_label) and
            !query.exclude_assertions;
        const use_check_scoped = self.check_vectors_enabled and
            query.only_label != null and
            std.mem.eql(u8, query.only_label.?, cognitive_check_label);
        const use_content_scoped = self.scoped_vectors_enabled and
            query.exclude_assertions and
            (query.only_label == null or
                (!std.mem.eql(u8, query.only_label.?, assertion_label) and
                    !std.mem.eql(u8, query.only_label.?, cognitive_check_label)));

        const pushdown = resolveNativeFilterPushdown(
            query.scope_filter,
            if (use_assertion_scoped or use_check_scoped) null else query.only_label,
        );
        const label_pushed_down = use_assertion_scoped or use_check_scoped or (pushdown != null and std.mem.eql(u8, pushdown.?.key, "quipuLabel"));
        const needs_post_filter = (query.only_label != null and !label_pushed_down) or
            (query.exclude_assertions and !use_content_scoped and !use_check_scoped) or
            (query.only_label == null and !use_content_scoped);
        var request_k: usize = if (needs_post_filter) @min(query.limit *| 2, std.math.maxInt(u32)) else query.limit;

        while (true) {
            hits.clearRetainingCapacity();
            const k_u32: u32 = @intCast(@min(request_k, std.math.maxInt(u32)));
            var result: ?*c.lattice_vector_result = null;
            if (pushdown) |pd| {
                var filter_val = stringValue(pd.value);
                const idx_label: [*c]const u8 = if (use_assertion_scoped)
                    assertion_label
                else if (use_check_scoped)
                    cognitive_check_label
                else if (use_content_scoped)
                    content_label
                else
                    null;
                const idx_prop: [*c]const u8 = if (use_assertion_scoped)
                    assertion_vector_key
                else if (use_check_scoped)
                    cognitive_check_vector_key
                else if (use_content_scoped)
                    content_vector_key
                else
                    null;
                try check(c.lattice_vector_search_filtered_txn(
                    read_tx.tx,
                    idx_label,
                    idx_prop,
                    query.vector.ptr,
                    @intCast(query.vector.len),
                    k_u32,
                    0,
                    pd.key.ptr,
                    &filter_val,
                    &result,
                ));
            } else if (use_assertion_scoped) {
                try check(c.lattice_vector_search_index_txn(
                    read_tx.tx,
                    assertion_label,
                    assertion_vector_key,
                    query.vector.ptr,
                    @intCast(query.vector.len),
                    k_u32,
                    0,
                    &result,
                ));
            } else if (use_check_scoped) {
                try check(c.lattice_vector_search_index_txn(
                    read_tx.tx,
                    cognitive_check_label,
                    cognitive_check_vector_key,
                    query.vector.ptr,
                    @intCast(query.vector.len),
                    k_u32,
                    0,
                    &result,
                ));
            } else if (use_content_scoped) {
                try check(c.lattice_vector_search_index_txn(
                    read_tx.tx,
                    content_label,
                    content_vector_key,
                    query.vector.ptr,
                    @intCast(query.vector.len),
                    k_u32,
                    0,
                    &result,
                ));
            } else {
                try check(c.lattice_vector_search_txn(
                    read_tx.tx,
                    query.vector.ptr,
                    @intCast(query.vector.len),
                    k_u32,
                    0,
                    &result,
                ));
            }
            defer if (result) |ptr| c.lattice_vector_result_free(ptr);

            const count = c.lattice_vector_result_count(result);
            var index: u32 = 0;
            while (index < count and hits.items.len < query.limit) : (index += 1) {
                var node_id: c.lattice_node_id = 0;
                var distance: f32 = 0;
                try check(c.lattice_vector_result_get(result, index, &node_id, &distance));
                const qid = self.node_to_qid.get(@intCast(node_id)) orelse continue;
                const entry = self.qid_to_node.get(qid) orelse continue;
                if (!entry.searchable or !entry.has_vector) continue;
                if (query.only_label) |lbl| {
                    if (!std.mem.eql(u8, entry.label, lbl)) continue;
                } else if (std.mem.eql(u8, entry.label, cognitive_check_label)) {
                    continue;
                }
                if (query.exclude_assertions and std.mem.eql(u8, entry.label, assertion_label)) continue;
                if (query.scope_filter) |sf| {
                    if (pushdown == null or !std.mem.eql(u8, pushdown.?.key, sf.name)) {
                        const prop_val = (try readNodeString(allocator, read_tx.tx, entry.node_id, "propertiesJson")) orelse continue;
                        defer allocator.free(prop_val);
                        if (!try storage.propertyStringEquals(allocator, prop_val, sf.name, sf.value)) continue;
                    }
                }
                try hits.append(allocator, .{ .qid = try allocator.dupe(u8, qid), .score = 1.0 / (1.0 + distance) });
            }
            if (!needs_post_filter or hits.items.len >= query.limit or count < k_u32 or k_u32 == std.math.maxInt(u32)) {
                break;
            }
            for (hits.items) |hit| allocator.free(hit.qid);
            request_k = @min(request_k *| 2, std.math.maxInt(u32));
        }
        return hits.toOwnedSlice(allocator);
    }

    fn personalizedPageRank(context: *anyopaque, allocator: std.mem.Allocator, query: storage.PprQuery) ![]storage.PprHit {
        const self = ctx(context);
        if (query.seeds.len == 0 or query.limit == 0) return allocator.alloc(storage.PprHit, 0);

        var seed_ids = std.ArrayList(c.lattice_node_id).empty;
        defer seed_ids.deinit(allocator);
        var seed_weights = std.ArrayList(f64).empty;
        defer seed_weights.deinit(allocator);

        for (query.seeds) |seed| {
            if (seed.weight <= 0 or !std.math.isFinite(seed.weight)) continue;
            const entry = self.qid_to_node.get(seed.qid) orelse continue;
            try seed_ids.append(allocator, @intCast(entry.node_id));
            try seed_weights.append(allocator, seed.weight);
        }
        if (seed_ids.items.len == 0) return allocator.alloc(storage.PprHit, 0);

        const read_tx = try self.acquireReadTx();
        defer self.releaseReadTx(read_tx);

        const max_results: u32 = @intCast(@min(@max(query.limit *| 2, 16), std.math.maxInt(u32)));
        var result: ?*c.lattice_ppr_result = null;
        try check(c.lattice_graph_ppr_txn(
            read_tx.tx,
            seed_ids.items.ptr,
            seed_weights.items.ptr,
            seed_ids.items.len,
            query.damping,
            query.epsilon,
            query.max_hops,
            max_results,
            query.penalize_hubs,
            &result,
        ));
        defer if (result) |ptr| c.lattice_ppr_result_free(ptr);

        var hits = std.ArrayList(storage.PprHit).empty;
        errdefer {
            for (hits.items) |hit| allocator.free(hit.qid);
            hits.deinit(allocator);
        }

        const count = c.lattice_ppr_result_count(result);
        var index: u32 = 0;
        while (index < count and hits.items.len < query.limit) : (index += 1) {
            var node_id: c.lattice_node_id = 0;
            var score: f64 = 0;
            var hop: u16 = 0;
            var is_seed = false;
            try check(c.lattice_ppr_result_get(result, index, &node_id, &score, &hop, &is_seed));
            const qid = self.node_to_qid.get(@intCast(node_id)) orelse continue;
            try hits.append(allocator, .{
                .qid = try allocator.dupe(u8, qid),
                .score = @floatCast(score),
                .hop = hop,
                .is_seed = is_seed,
            });
        }
        return hits.toOwnedSlice(allocator);
    }

    /// One-call LatticeDB 0.24.0 `lattice_retrieve_context_txn_v4` hybrid GraphRAG
    /// engine pass (BM25 OR query + HNSW vector search + RRF + Forward-Push Local PPR
    /// + pre-filtered multi-tenant `scope_filter` pushdown).
    fn retrieveGraphContext(
        context: *anyopaque,
        allocator: std.mem.Allocator,
        query: storage.GraphContextQuery,
    ) ![]storage.PprHit {
        const self = ctx(context);
        if (query.limit == 0 or query.text.len == 0) return allocator.alloc(storage.PprHit, 0);

        const or_query = try buildNativeOrQuery(allocator, query.text);
        defer allocator.free(or_query);
        if (or_query.len == 0) return allocator.alloc(storage.PprHit, 0);

        var owned_qvec: ?[]f32 = null;
        defer if (owned_qvec) |v| allocator.free(v);
        const qvec: ?[]const f32 = if (query.query_vector) |qv|
            (if (qv.len > 0) qv else null)
        else if (self.embedding_provider != .local and self.vector_dimensions > 0) blk: {
            const embedded = self.embed(allocator, query.text) catch null;
            if (embedded) |ev| {
                if (ev.len > 0) {
                    owned_qvec = ev;
                    break :blk ev;
                }
                allocator.free(ev);
            }
            break :blk null;
        } else null;

        const use_content_scoped = self.scoped_vectors_enabled and query.exclude_assertions;
        const pushdown = resolveNativeFilterPushdown(query.scope_filter, null);

        const read_tx = try self.acquireReadTx();
        defer self.releaseReadTx(read_tx);

        var opts = std.mem.zeroes(c.lattice_context_options_v4);
        opts.struct_size = @sizeOf(c.lattice_context_options_v4);
        opts.query_text = or_query.ptr;
        opts.query_text_len = or_query.len;
        opts.fts_label = search_label;
        opts.fts_property = search_property;
        if (self.embedding_provider == .local and qvec == null and self.vector_dimensions > 0) {
            opts.use_local_embed = true;
            opts.embed_model = if (self.embedding_model.len > 0) self.embedding_model.ptr else null;
        } else if (qvec) |qv| {
            opts.query_vector = qv.ptr;
            opts.query_vector_dims = @intCast(qv.len);
        }
        if (use_content_scoped) {
            opts.vector_label = content_label;
            opts.vector_property = content_vector_key;
        } else if (self.vector_dimensions > 0) {
            opts.vector_label = search_label;
            opts.vector_property = vector_key;
        }
        opts.damping = query.damping;
        opts.epsilon = query.epsilon;
        opts.max_hops = query.max_hops;
        opts.max_nodes = @intCast(@min(@max(query.limit *| 3, 32), 512));
        opts.max_tokens = 0;
        opts.penalize_hubs = query.penalize_hubs;
        if (pushdown) |pd| {
            opts.filter_property = pd.key.ptr;
            opts.filter_value = stringValue(pd.value);
        }

        var result: ?*c.lattice_context_result = null;
        try check(c.lattice_retrieve_context_txn_v4(read_tx.tx, &opts, &result));
        defer if (result) |ptr| c.lattice_context_result_free(ptr);

        var hits = std.ArrayList(storage.PprHit).empty;
        errdefer {
            for (hits.items) |h| allocator.free(h.qid);
            hits.deinit(allocator);
        }

        const count = c.lattice_context_result_node_count(result);
        var idx: u32 = 0;
        while (idx < count and hits.items.len < query.limit) : (idx += 1) {
            var node_id: c.lattice_node_id = 0;
            var score: f64 = 0;
            var hop: u16 = 0;
            var is_seed = false;
            try check(c.lattice_context_result_get_node(result, idx, &node_id, &score, &hop, &is_seed));
            const qid = self.node_to_qid.get(@intCast(node_id)) orelse continue;
            const entry = self.qid_to_node.get(qid) orelse continue;
            if (!entry.searchable) continue;
            if (std.mem.eql(u8, entry.label, cognitive_check_label)) continue;
            if (query.exclude_assertions and std.mem.eql(u8, entry.label, assertion_label)) continue;
            if (query.scope_filter) |sf| {
                const prop_val = (try readNodeString(allocator, read_tx.tx, entry.node_id, "propertiesJson")) orelse continue;
                defer allocator.free(prop_val);
                if (!try storage.propertyStringEquals(allocator, prop_val, sf.name, sf.value)) continue;
            }
            try hits.append(allocator, .{
                .qid = try allocator.dupe(u8, qid),
                .score = @floatCast(score),
                .hop = hop,
                .is_seed = is_seed,
            });
        }
        return hits.toOwnedSlice(allocator);
    }

    fn detectCommunities(context: *anyopaque, allocator: std.mem.Allocator, query: storage.CommunityQuery) ![]storage.CommunityHit {
        const self = ctx(context);
        const db = self.db orelse return allocator.alloc(storage.CommunityHit, 0);

        var cypher_buf = std.ArrayList(u8).empty;
        defer cypher_buf.deinit(allocator);
        try cypher_buf.print(
            allocator,
            "CALL algo.leiden({{resolution: {d:.4}, maxIterations: {d}",
            .{ query.resolution, @max(query.max_passes, 1) },
        );
        if (query.label) |lbl| {
            if (isSafeIdentifier(lbl)) {
                try cypher_buf.print(allocator, ", label: '{s}'", .{lbl});
            }
        }
        if (query.relationship_type) |rt| {
            if (isSafeIdentifier(rt)) {
                try cypher_buf.print(allocator, ", relationshipType: '{s}'", .{rt});
            }
        }
        try cypher_buf.appendSlice(allocator, "}) YIELD nodeId, communityId, modularity RETURN nodeId, communityId, modularity");
        const cypher_z = try cypher_buf.toOwnedSliceSentinel(allocator, 0);
        defer allocator.free(cypher_z);

        const read_tx = try self.acquireReadTx();
        defer self.releaseReadTx(read_tx);

        var prepared: ?*c.lattice_query = null;
        try check(c.lattice_query_prepare(db, cypher_z.ptr, &prepared));
        defer if (prepared) |pq| c.lattice_query_free(pq);

        var res: ?*c.lattice_result = null;
        try check(c.lattice_query_execute(prepared, read_tx.tx, &res));
        defer if (res) |r| c.lattice_result_free(r);

        var hits = std.ArrayList(storage.CommunityHit).empty;
        errdefer {
            for (hits.items) |h| allocator.free(h.qid);
            hits.deinit(allocator);
        }

        while (c.lattice_result_next(res)) {
            var nid_val: c.lattice_value = std.mem.zeroes(c.lattice_value);
            var cid_val: c.lattice_value = std.mem.zeroes(c.lattice_value);
            var mod_val: c.lattice_value = std.mem.zeroes(c.lattice_value);
            try check(c.lattice_result_get(res, 0, &nid_val));
            try check(c.lattice_result_get(res, 1, &cid_val));
            try check(c.lattice_result_get(res, 2, &mod_val));
            if (nid_val.type != c.LATTICE_VALUE_INT or cid_val.type != c.LATTICE_VALUE_INT) continue;
            if (nid_val.data.int_val < 0 or cid_val.data.int_val < 0) continue;
            const node_id: u64 = @intCast(nid_val.data.int_val);
            const qid = self.node_to_qid.get(node_id) orelse continue;
            const modularity: f64 = switch (mod_val.type) {
                c.LATTICE_VALUE_FLOAT => mod_val.data.float_val,
                c.LATTICE_VALUE_INT => @floatFromInt(mod_val.data.int_val),
                else => 0.0,
            };
            try hits.append(allocator, .{
                .qid = try allocator.dupe(u8, qid),
                .community_id = @intCast(cid_val.data.int_val),
                .modularity = modularity,
            });
        }
        return hits.toOwnedSlice(allocator);
    }

    fn resolveEntity(
        context: *anyopaque,
        allocator: std.mem.Allocator,
        query: storage.EntityResolveQuery,
    ) !?storage.EntityResolveResult {
        const self = ctx(context);
        const trimmed = std.mem.trim(u8, query.name, " \t\r\n");
        if (trimmed.len < 3) return null;

        const read_tx = try self.acquireReadTx();
        defer self.releaseReadTx(read_tx);

        var opts = std.mem.zeroes(c.lattice_resolve_entity_options);
        opts.struct_size = @sizeOf(c.lattice_resolve_entity_options);
        opts.label = "Entity";
        opts.name = trimmed.ptr;
        opts.name_len = trimmed.len;
        opts.name_property = "canonicalName";
        opts.aliases_property = "";
        opts.vector_property = null;
        opts.query_vector = null;
        opts.query_vector_dims = 0;
        opts.disable_fuzzy = trimmed.len < 9;
        opts.max_edit_distance = if (trimmed.len >= 14) 2 else if (trimmed.len >= 9) 1 else 0;
        opts.max_vector_distance = 0.0;
        opts.use_hash_embed = false;
        opts.create_if_missing = false;
        opts.record_alias = false;

        var res = std.mem.zeroes(c.lattice_resolve_entity_result);
        const rc = c.lattice_resolve_entity(read_tx.tx, &opts, &res);
        if (rc != c.LATTICE_OK or !res.found) return null;

        const node_id: u64 = @intCast(res.node_id);
        const qid = self.node_to_qid.get(node_id) orelse return null;
        const entry = self.qid_to_node.get(qid) orelse return null;
        if (!entry.searchable or !std.mem.eql(u8, entry.label, "Entity")) return null;

        const cname = (try readNodeString(allocator, read_tx.tx, node_id, "canonicalName")) orelse return null;
        errdefer allocator.free(cname);
        if (!entityDigitSignatureMatches(trimmed, cname)) {
            allocator.free(cname);
            return null;
        }

        const props_json = (try readNodeString(allocator, read_tx.tx, node_id, "propertiesJson")) orelse {
            allocator.free(cname);
            return null;
        };
        defer allocator.free(props_json);
        if (!try entityPropsMatchExactScope(allocator, props_json, query)) {
            allocator.free(cname);
            return null;
        }

        return .{
            .qid = try allocator.dupe(u8, qid),
            .canonical_name = cname,
            .confidence = res.confidence,
        };
    }

    fn engineMetricsJson(context: *anyopaque, allocator: std.mem.Allocator) !?[]u8 {
        const self = ctx(context);
        const db = self.db orelse return null;
        var json_ptr: [*c]u8 = null;
        var json_len: usize = 0;
        try check(c.lattice_database_metrics_json(db, &json_ptr, &json_len));
        defer if (json_ptr != null) c.lattice_free_string(json_ptr);
        if (json_ptr == null or json_len == 0) return null;
        return try allocator.dupe(u8, json_ptr[0..json_len]);
    }

    /// Runs LatticeDB 0.24.0's native incremental directory, codebase, and
    /// Markdown knowledge-graph indexer (`lattice_index_directory`).
    pub fn indexDirectory(
        self: *LatticeAdapter,
        allocator: std.mem.Allocator,
        dir_path: []const u8,
        opts: storage.DirectoryIndexOptions,
    ) !storage.DirectoryIndexStats {
        const db = self.db orelse return error.InvalidRequest;
        if (self.read_only or self.active_tx != null) return error.InvalidRequest;
        const trimmed_dir = std.mem.trim(u8, dir_path, " \t\r\n");
        if (trimmed_dir.len == 0) return error.InvalidRequest;

        const dir_z = try allocator.dupeZ(u8, trimmed_dir);
        defer allocator.free(dir_z);
        const model_z: ?[:0]u8 = if (opts.embed_model) |em| try allocator.dupeZ(u8, em) else null;
        defer if (model_z) |mz| allocator.free(mz);

        var c_opts = std.mem.zeroes(c.lattice_index_options);
        c_opts.struct_size = @sizeOf(c.lattice_index_options);
        c_opts.max_file_bytes = opts.max_file_bytes;
        c_opts.chunk_max_chars = opts.chunk_max_chars;
        c_opts.embed_model = if (model_z) |mz| mz.ptr else null;
        c_opts.hash_embed_dims = if (opts.hash_embed_dims != 0)
            opts.hash_embed_dims
        else if (opts.use_hash_embed and self.vector_dimensions > 0)
            self.vector_dimensions
        else
            0;
        c_opts.disable_prune_deleted = opts.disable_prune_deleted;
        c_opts.disable_gitignore = opts.disable_gitignore;
        c_opts.use_hash_embed = opts.use_hash_embed;
        c_opts.use_local_embed = opts.use_local_embed;

        var c_stats = std.mem.zeroes(c.lattice_index_stats);
        try check(c.lattice_index_directory(db, dir_z.ptr, &c_opts, &c_stats));
        return .{
            .files_scanned = c_stats.files_scanned,
            .files_added = c_stats.files_added,
            .files_updated = c_stats.files_updated,
            .files_unchanged = c_stats.files_unchanged,
            .files_deleted = c_stats.files_deleted,
            .files_skipped = c_stats.files_skipped,
            .sections_created = c_stats.sections_created,
            .symbols_created = c_stats.symbols_created,
            .links_created = c_stats.links_created,
            .embeddings_computed = c_stats.embeddings_computed,
            .duration_ns = c_stats.duration_ns,
        };
    }

    fn indexDirectoryVtable(
        context: *anyopaque,
        allocator: std.mem.Allocator,
        dir_path: []const u8,
        opts: storage.DirectoryIndexOptions,
    ) !storage.DirectoryIndexStats {
        return ctx(context).indexDirectory(allocator, dir_path, opts);
    }

    /// Executes a read-only Cypher query against LatticeDB and decodes the
    /// packed LPR1 binary result buffer in a single FFI round-trip.
    pub fn executeCypherPacked(
        self: *LatticeAdapter,
        allocator: std.mem.Allocator,
        cypher: []const u8,
        params: []const storage.CypherParam,
    ) !storage.CypherResult {
        const db = self.db orelse return error.InvalidRequest;
        const trimmed_cypher = std.mem.trim(u8, cypher, " \t\r\n");
        if (trimmed_cypher.len == 0 or containsMutatingCypherClause(trimmed_cypher)) {
            return error.InvalidRequest;
        }

        var name_z_list = try allocator.alloc([:0]u8, params.len);
        var names_built: usize = 0;
        defer {
            for (name_z_list[0..names_built]) |nz| allocator.free(nz);
            allocator.free(name_z_list);
        }

        var c_params = try allocator.alloc(c.lattice_query_param, params.len);
        defer allocator.free(c_params);

        for (params, 0..) |p, idx| {
            const clean_name = if (std.mem.startsWith(u8, p.name, "$")) p.name[1..] else p.name;
            if (clean_name.len == 0) return error.InvalidRequest;
            name_z_list[idx] = try allocator.dupeZ(u8, clean_name);
            names_built += 1;

            var c_val: c.lattice_value = std.mem.zeroes(c.lattice_value);
            switch (p.value) {
                .null => c_val.type = c.LATTICE_VALUE_NULL,
                .bool => |b| {
                    c_val.type = c.LATTICE_VALUE_BOOL;
                    c_val.data.bool_val = b;
                },
                .int => |iv| {
                    c_val.type = c.LATTICE_VALUE_INT;
                    c_val.data.int_val = iv;
                },
                .float => |fv| {
                    c_val.type = c.LATTICE_VALUE_FLOAT;
                    c_val.data.float_val = fv;
                },
                .string => |sv| c_val = stringValue(sv),
            }
            c_params[idx] = .{
                .name = name_z_list[idx].ptr,
                .value = c_val,
            };
        }

        const SpanReadCtx = struct {
            db: *c.lattice_database,
            tx: ?*c.lattice_txn,
            fn resolve(ctx_ptr: *anyopaque, alloc: std.mem.Allocator, blob_id: u64, offset: u32, length: u32) anyerror![]u8 {
                const sctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
                if (length == 0) return try alloc.dupe(u8, "");
                const buf = try alloc.alloc(u8, length);
                errdefer alloc.free(buf);
                var bytes_read: usize = 0;
                const sp: c.lattice_span = .{ .blob_id = blob_id, .offset = offset, .length = length };
                if (sctx.tx) |tx_handle| {
                    try check(c.lattice_span_read(null, tx_handle, sp, 0, length, buf.ptr, &bytes_read, null));
                } else {
                    try check(c.lattice_span_read(sctx.db, null, sp, 0, length, buf.ptr, &bytes_read, null));
                }
                if (bytes_read != length) return error.InvalidLatticeValue;
                return buf;
            }
        };

        if (self.active_tx) |active_tx| {
            const cypher_z = try allocator.dupeZ(u8, trimmed_cypher);
            defer allocator.free(cypher_z);
            var prepared: ?*c.lattice_query = null;
            try check(c.lattice_query_prepare(db, cypher_z.ptr, &prepared));
            defer if (prepared) |pq| c.lattice_query_free(pq);
            if (c.lattice_query_writes(prepared.?)) return error.InvalidRequest;
            for (c_params) |*cp| {
                try check(c.lattice_query_bind(prepared.?, cp.name, &cp.value));
            }
            var packed_res: ?*c.lattice_packed_result = null;
            const exec_rc = c.lattice_query_execute_packed(prepared.?, active_tx, &packed_res);
            defer if (packed_res) |pr| c.lattice_packed_result_free(pr);
            try check(exec_rc);
            var data_ptr: [*c]const u8 = null;
            var data_len: usize = 0;
            try check(c.lattice_packed_result_data(packed_res.?, &data_ptr, &data_len));
            var span_ctx = SpanReadCtx{ .db = db, .tx = active_tx };
            return storage.decodeLpr1PackedResultWithSpans(
                allocator,
                if (data_len == 0) &.{} else data_ptr[0..data_len],
                .{ .context = &span_ctx, .resolve = SpanReadCtx.resolve },
            );
        }

        var packed_res: ?*c.lattice_packed_result = null;
        const rc = c.lattice_database_query_packed(
            db,
            trimmed_cypher.ptr,
            trimmed_cypher.len,
            if (c_params.len > 0) c_params.ptr else null,
            c_params.len,
            &packed_res,
        );
        defer if (packed_res) |pr| c.lattice_packed_result_free(pr);
        try check(rc);

        var data_ptr: [*c]const u8 = null;
        var data_len: usize = 0;
        try check(c.lattice_packed_result_data(packed_res.?, &data_ptr, &data_len));
        var span_ctx = SpanReadCtx{ .db = db, .tx = null };
        return storage.decodeLpr1PackedResultWithSpans(
            allocator,
            if (data_len == 0) &.{} else data_ptr[0..data_len],
            .{ .context = &span_ctx, .resolve = SpanReadCtx.resolve },
        );
    }

    fn queryCypherVtable(
        context: *anyopaque,
        allocator: std.mem.Allocator,
        cypher: []const u8,
        params: []const storage.CypherParam,
    ) !storage.CypherResult {
        return ctx(context).executeCypherPacked(allocator, cypher, params);
    }

    fn embedText(context: *anyopaque, allocator: std.mem.Allocator, text: []const u8) ![]f32 {
        const self = ctx(context);
        // A prefetched vector embeds this exact text with the same model.
        if (self.prefetched.get(text)) |prefetched| return allocator.dupe(f32, prefetched);
        return self.embed(allocator, text);
    }

    /// Embeds the distinct texts in batched provider requests and caches the
    /// vectors by text for putNode. Hash embeddings are local and cheap, so
    /// they are not prefetched. A failed batch is skipped: putNode embeds its
    /// texts one request at a time, as it would without a prefetch.
    fn prefetchEmbeddings(context: *anyopaque, texts: []const []const u8) !void {
        const self = ctx(context);
        if (self.embedding_provider == .hash) return;

        var pending = std.ArrayList([]const u8).empty;
        defer pending.deinit(self.allocator);
        var seen = std.StringHashMapUnmanaged(void).empty;
        defer seen.deinit(self.allocator);
        for (texts) |text| {
            // putNode never embeds blank text.
            if (isBlank(text) or self.prefetched.contains(text)) continue;
            if ((try seen.getOrPut(self.allocator, text)).found_existing) continue;
            try pending.append(self.allocator, text);
        }

        var start: usize = 0;
        while (start < pending.items.len) {
            const end = embeddingBatchEnd(pending.items, start);
            self.prefetchBatch(pending.items[start..end]) catch |err| switch (err) {
                error.OutOfMemory => return err,
                else => {},
            };
            start = end;
        }
    }

    fn prefetchBatch(self: *LatticeAdapter, texts: []const []const u8) !void {
        const vectors = try self.providerEmbedBatch(self.allocator, texts);
        defer self.allocator.free(vectors);
        var stored: usize = 0;
        defer for (vectors[stored..]) |vector| self.allocator.free(vector);
        try self.prefetched.ensureUnusedCapacity(self.allocator, @intCast(texts.len));
        for (texts, vectors) |text, vector| {
            const key = try self.allocator.dupe(u8, text);
            self.prefetched.putAssumeCapacityNoClobber(key, vector);
            stored += 1;
        }
    }

    fn clearPrefetchedEmbeddings(context: *anyopaque) void {
        ctx(context).clearPrefetched();
    }

    fn clearPrefetched(self: *LatticeAdapter) void {
        var it = self.prefetched.iterator();
        while (it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            self.allocator.free(entry.value_ptr.*);
        }
        self.prefetched.clearRetainingCapacity();
    }

    fn appendStream(context: *anyopaque, stream: []const u8, payload_json: []const u8) !storage.StreamEntry {
        const self = ctx(context);
        const write_tx = try self.acquireWriteTx();
        const tx = write_tx.tx;
        errdefer if (write_tx.standalone) self.rollbackQuiet(tx);
        var payload = stringValue(payload_json);
        var sequence: u64 = 0;
        try check(c.lattice_stream_publish_get_sequence(tx, stream.ptr, stream.len, "message", "message".len, &payload, &sequence));
        if (write_tx.standalone) {
            try check(c.lattice_commit(tx));
            if (self.stream_notify) |notify| {
                notify.on_publish(notify.context, stream, sequence);
            }
        } else {
            const owned_stream = try self.allocator.dupe(u8, stream);
            errdefer self.allocator.free(owned_stream);
            try self.tx_pending_publishes.append(self.allocator, .{
                .stream = owned_stream,
                .sequence = sequence,
            });
        }
        return .{ .stream = stream, .sequence = sequence, .payload_json = payload_json };
    }

    fn readStreamInternal(
        self: *LatticeAdapter,
        allocator: std.mem.Allocator,
        stream: []const u8,
        after_sequence: u64,
        limit: usize,
        timeout_ms: u32,
    ) ![]storage.StreamEntry {
        if (limit == 0) return allocator.alloc(storage.StreamEntry, 0);
        var batch: ?*c.lattice_stream_batch = null;
        try check(c.lattice_stream_read(self.db, stream.ptr, stream.len, after_sequence, limit, timeout_ms, &batch));
        defer if (batch) |ptr| c.lattice_stream_batch_free(ptr);

        const ptr = batch orelse return allocator.alloc(storage.StreamEntry, 0);
        const count = c.lattice_stream_batch_count(ptr);
        var entries = std.ArrayList(storage.StreamEntry).empty;
        errdefer {
            for (entries.items) |entry| {
                allocator.free(entry.stream);
                allocator.free(entry.payload_json);
            }
            entries.deinit(allocator);
        }

        var index: usize = 0;
        while (index < count) : (index += 1) {
            var sequence: u64 = 0;
            var kind_ptr: [*c]const u8 = null;
            var kind_len: usize = 0;
            var payload_value: ?*const c.lattice_value = null;
            try check(c.lattice_stream_batch_get(ptr, index, &sequence, &kind_ptr, &kind_len, &payload_value));
            const value = payload_value orelse continue;
            if (value.type != c.LATTICE_VALUE_STRING) return error.InvalidLatticeValue;
            const string = value.data.string_val;
            if (string.len > 0 and string.ptr == null) return error.InvalidLatticeValue;
            const payload = if (string.len == 0)
                try allocator.dupe(u8, "")
            else
                try allocator.dupe(u8, string.ptr[0..string.len]);
            errdefer allocator.free(payload);
            const owned_stream = try allocator.dupe(u8, stream);
            errdefer allocator.free(owned_stream);
            try entries.append(allocator, .{
                .stream = owned_stream,
                .sequence = sequence,
                .payload_json = payload,
            });
        }
        return entries.toOwnedSlice(allocator);
    }

    fn readStream(
        context: *anyopaque,
        allocator: std.mem.Allocator,
        stream: []const u8,
        after_sequence: u64,
        limit: usize,
    ) ![]storage.StreamEntry {
        return ctx(context).readStreamInternal(allocator, stream, after_sequence, limit, 0);
    }

    fn waitForStream(
        context: *anyopaque,
        allocator: std.mem.Allocator,
        stream: []const u8,
        after_sequence: u64,
        limit: usize,
        timeout_ms: u32,
    ) ![]storage.StreamEntry {
        return ctx(context).readStreamInternal(allocator, stream, after_sequence, limit, timeout_ms);
    }

    fn setStreamNotify(context: *anyopaque, notify: ?storage.StreamNotify) void {
        ctx(context).stream_notify = notify;
    }

    fn abortOuterTransaction(self: *LatticeAdapter) void {
        if (self.active_tx) |tx| {
            self.rollbackQuiet(tx);
            self.active_tx = null;
        }
        self.replayTxUndo();
        self.clearEdgeMeta();
        self.clearTxPendingPublishes();
        self.next_runtime_id = self.tx_saved_runtime_id;
        self.persisted_runtime_id = self.tx_saved_persisted_runtime_id;
        self.meta_node_id = self.tx_saved_meta_node_id;
        self.tx_depth = 0;
        self.tx_aborted = false;
    }

    fn beginTransaction(context: *anyopaque) !storage.Transaction {
        const self = ctx(context);
        if (self.tx_depth == 0) {
            const tx = try self.beginWrite();
            self.active_tx = tx;
            self.tx_aborted = false;
            self.tx_saved_runtime_id = self.next_runtime_id;
            self.tx_saved_persisted_runtime_id = self.persisted_runtime_id;
            self.tx_saved_meta_node_id = self.meta_node_id;
            self.clearTxUndo();
            self.clearTxPendingPublishes();
        } else if (self.tx_aborted) {
            return error.TransactionAborted;
        }
        self.tx_depth += 1;
        const tx = storage.Transaction{ .id = self.next_tx_id };
        self.next_tx_id +|= 1;
        return tx;
    }

    fn commitTransaction(context: *anyopaque, _: storage.Transaction) !void {
        const self = ctx(context);
        if (self.tx_depth == 0) return error.InvalidRequest;
        if (self.tx_aborted) {
            self.tx_depth -= 1;
            if (self.tx_depth == 0) self.abortOuterTransaction();
            return error.TransactionAborted;
        }
        if (self.tx_depth > 1) {
            self.tx_depth -= 1;
            return;
        }
        const tx = self.active_tx orelse return error.InvalidRequest;
        self.syncMetaRuntimeId(tx) catch |err| {
            self.abortOuterTransaction();
            return err;
        };
        check(c.lattice_commit(tx)) catch |err| {
            self.abortOuterTransaction();
            return err;
        };
        self.active_tx = null;
        self.tx_depth = 0;
        self.tx_aborted = false;
        self.clearTxUndo();
        var pending = self.tx_pending_publishes;
        self.tx_pending_publishes = .empty;
        defer {
            for (pending.items) |entry| self.allocator.free(entry.stream);
            pending.deinit(self.allocator);
        }
        if (self.stream_notify) |notify| {
            for (pending.items) |entry| {
                notify.on_publish(notify.context, entry.stream, entry.sequence);
            }
        }
    }

    fn rollbackTransaction(context: *anyopaque, _: storage.Transaction) !void {
        const self = ctx(context);
        if (self.tx_depth == 0) return error.InvalidRequest;
        self.tx_depth -= 1;
        if (self.tx_depth > 0) {
            self.tx_aborted = true;
            return;
        }
        self.abortOuterTransaction();
    }

    fn verify(context: *anyopaque, allocator: std.mem.Allocator) ![]storage.VerificationIssue {
        const self = ctx(context);
        var issues = std.ArrayList(storage.VerificationIssue).empty;
        errdefer {
            freeIssues(allocator, issues.items);
            issues.deinit(allocator);
        }

        const read_tx = try self.acquireReadTx();
        defer self.releaseReadTx(read_tx);
        const tx = read_tx.tx;

        try self.verifyEdges(allocator, tx, &issues);

        const searchable_ids = try nodesWithLabel(allocator, tx, search_label);
        defer allocator.free(searchable_ids);
        var searchable = std.AutoHashMap(u64, void).init(allocator);
        defer searchable.deinit();
        for (searchable_ids) |node_id| try searchable.put(node_id, {});

        var seen_qids = std.StringHashMap(void).init(allocator);
        defer {
            var it = seen_qids.keyIterator();
            while (it.next()) |key| allocator.free(key.*);
            seen_qids.deinit();
        }
        var deleted_qids = std.StringHashMap(void).init(allocator);
        defer {
            var it = deleted_qids.keyIterator();
            while (it.next()) |key| allocator.free(key.*);
            deleted_qids.deinit();
        }
        // (derived qid, evidence qid) for active derived nodes.
        var active_evidence = std.ArrayList([2][]u8).empty;
        defer {
            for (active_evidence.items) |pair| {
                allocator.free(pair[0]);
                allocator.free(pair[1]);
            }
            active_evidence.deinit(allocator);
        }

        const node_ids = try nodesWithLabel(allocator, tx, node_label);
        defer allocator.free(node_ids);
        for (node_ids) |node_id| {
            const qid = (try readNodeString(allocator, tx, node_id, "qid")) orelse {
                try appendIssueFmt(allocator, &issues, "missing_node_qid", "lattice node carries QuipuNode but has no qid", "lattice:{d}", .{node_id});
                continue;
            };
            defer allocator.free(qid);
            if (seen_qids.contains(qid)) {
                try appendIssue(allocator, &issues, "duplicate_qid", "more than one lattice node carries this qid", qid);
                continue;
            }
            try putOwnedKey(allocator, &seen_qids, qid);

            const index = self.qid_to_node.get(qid);
            if (index == null or index.?.node_id != node_id) {
                try appendIssue(allocator, &issues, "node_index_mismatch", "in-memory qid index does not point at the stored node", qid);
                continue;
            }
            const label = index.?.label;
            const properties_json = (try readNodeString(allocator, tx, node_id, "propertiesJson")) orelse {
                try appendIssue(allocator, &issues, "missing_node_properties", "node has no propertiesJson", qid);
                continue;
            };
            defer allocator.free(properties_json);

            try self.verifySearchIndex(allocator, tx, &issues, node_id, qid, label, properties_json, searchable.contains(node_id));

            if (propertyBool(allocator, properties_json, "deleted")) {
                try putOwnedKey(allocator, &deleted_qids, qid);
                continue;
            }
            if (isDerivedLabel(label)) {
                try verifyDerivedNode(self, allocator, &issues, qid, label, properties_json);
                if (try readOptionalString(allocator, properties_json, "evidenceQid")) |evidence_qid| {
                    errdefer allocator.free(evidence_qid);
                    const derived_qid = try allocator.dupe(u8, qid);
                    errdefer allocator.free(derived_qid);
                    try active_evidence.append(allocator, .{ derived_qid, evidence_qid });
                }
            }
        }

        for (searchable_ids) |node_id| {
            if (!self.node_to_qid.contains(node_id)) {
                try appendIssueFmt(allocator, &issues, "search_index_orphan", "searchable lattice node is not a Quipu node", "lattice:{d}", .{node_id});
            }
        }
        for (active_evidence.items) |pair| {
            if (deleted_qids.contains(pair[1])) {
                try appendIssue(allocator, &issues, "active_derived_from_deleted_evidence", "active derived node references deleted evidence", pair[0]);
            }
        }

        return issues.toOwnedSlice(allocator);
    }

    fn verifyEdges(self: *LatticeAdapter, allocator: std.mem.Allocator, tx: *c.lattice_txn, issues: *std.ArrayList(storage.VerificationIssue)) !void {
        var result: ?*c.lattice_edge_result = null;
        try check(c.lattice_edge_scan(tx, null, 0, &result));
        defer if (result) |ptr| c.lattice_edge_result_free(ptr);
        const count = c.lattice_edge_result_count(result);
        var index: u32 = 0;
        while (index < count) : (index += 1) {
            var source: c.lattice_node_id = 0;
            var target: c.lattice_node_id = 0;
            var type_ptr: [*c]const u8 = null;
            var type_len: c_uint = 0;
            try check(c.lattice_edge_result_get(result, index, &source, &target, &type_ptr, &type_len));
            var edge_id: c.lattice_edge_id = 0;
            try check(c.lattice_edge_result_get_id(result, index, &edge_id));
            const edge_qid_opt = try readEdgeString(allocator, tx, edge_id, "qid");
            if (edge_qid_opt == null) {
                if (!self.node_to_qid.contains(source) and !self.node_to_qid.contains(target)) {
                    continue;
                }
                try appendIssueFmt(allocator, issues, "missing_edge_qid", "lattice edge has no qid", "lattice-edge:{d}", .{edge_id});
                continue;
            }
            const edge_qid = edge_qid_opt.?;
            defer allocator.free(edge_qid);
            try verifyEdgeEndpoint(self, allocator, tx, issues, edge_id, edge_qid, source, "fromQid", "missing_edge_source", "edge source node is missing");
            try verifyEdgeEndpoint(self, allocator, tx, issues, edge_id, edge_qid, target, "toQid", "missing_edge_target", "edge target node is missing");
        }
    }

    fn verifyEdgeEndpoint(
        self: *LatticeAdapter,
        allocator: std.mem.Allocator,
        tx: *c.lattice_txn,
        issues: *std.ArrayList(storage.VerificationIssue),
        edge_id: c.lattice_edge_id,
        edge_qid: []const u8,
        node_id: u64,
        recorded_key: [*:0]const u8,
        missing_code: []const u8,
        missing_message: []const u8,
    ) !void {
        const endpoint_qid = self.node_to_qid.get(node_id) orelse {
            try appendIssue(allocator, issues, missing_code, missing_message, edge_qid);
            return;
        };
        const recorded = (try readEdgeString(allocator, tx, edge_id, recorded_key)) orelse return;
        defer allocator.free(recorded);
        if (!std.mem.eql(u8, recorded, endpoint_qid)) {
            try appendIssue(allocator, issues, "edge_endpoint_mismatch", "edge endpoint does not match its recorded qid", edge_qid);
        }
    }

    fn verifySearchIndex(
        self: *LatticeAdapter,
        allocator: std.mem.Allocator,
        tx: *c.lattice_txn,
        issues: *std.ArrayList(storage.VerificationIssue),
        node_id: u64,
        qid: []const u8,
        label: []const u8,
        properties_json: []const u8,
        indexed: bool,
    ) !void {
        _ = self;
        const expected = try searchTextFor(allocator, label, properties_json);
        defer if (expected) |text| allocator.free(text);

        const expects_vector = expected != null and isVectorIndexedLabel(label);
        if (expects_vector != try nodeHoldsVector(tx, node_id)) {
            try appendIssue(allocator, issues, "vector_index_mismatch", "node vector index presence does not match expected state", qid);
        }

        if (expected == null and indexed) {
            try appendIssue(allocator, issues, "search_index_stale", "unsearchable node is still in the full-text index", qid);
            return;
        }
        if (expected != null and !indexed) {
            try appendIssue(allocator, issues, "search_index_missing", "searchable node is missing from the full-text index", qid);
            return;
        }
        const stored = (try readNodeString(allocator, tx, node_id, search_property)) orelse {
            if (expected != null) try appendIssue(allocator, issues, "search_text_mismatch", "indexed searchText does not match the node", qid);
            return;
        };
        defer allocator.free(stored);
        const matches = if (expected) |text| std.mem.eql(u8, stored, text) else stored.len == 0;
        if (!matches) {
            try appendIssue(allocator, issues, "search_text_mismatch", "indexed searchText does not match the node", qid);
        }
    }

    fn indexNode(self: *LatticeAdapter, qid: []const u8, node_id: u64, label: []const u8, searchable: bool, has_vector: bool) !void {
        const key = try self.allocator.dupe(u8, qid);
        errdefer self.allocator.free(key);
        const label_copy = try self.allocator.dupe(u8, label);
        errdefer self.allocator.free(label_copy);

        try self.node_to_qid.ensureUnusedCapacity(1);
        const entry = try self.qid_to_node.getOrPut(key);
        if (entry.found_existing) {
            self.allocator.free(key);
            entry.value_ptr.deinit(self.allocator);
        }
        entry.value_ptr.* = .{ .node_id = node_id, .label = label_copy, .searchable = searchable, .has_vector = has_vector };
        self.node_to_qid.putAssumeCapacity(node_id, entry.key_ptr.*);
    }

    fn trackRuntimeId(self: *LatticeAdapter, qid: []const u8) void {
        if (!std.mem.startsWith(u8, qid, "q_")) return;
        const second_underscore = std.mem.indexOfScalarPos(u8, qid, 2, '_') orelse return;
        const suffix = qid[second_underscore + 1 ..];
        if (suffix.len == 0 or suffix.len >= 16 or suffix[0] == '0') return;
        if (std.mem.indexOfScalar(u8, suffix, '_') != null) return;
        const parsed = std.fmt.parseInt(u64, suffix, 10) catch return;
        self.next_runtime_id = @max(self.next_runtime_id, parsed +| 1);
    }

    fn beginRead(self: *LatticeAdapter) !*c.lattice_txn {
        var tx: ?*c.lattice_txn = null;
        try check(c.lattice_begin(self.db, c.LATTICE_TXN_READ_ONLY, &tx));
        return tx.?;
    }

    fn beginWrite(self: *LatticeAdapter) !*c.lattice_txn {
        var tx: ?*c.lattice_txn = null;
        try check(c.lattice_begin(self.db, c.LATTICE_TXN_READ_WRITE, &tx));
        return tx.?;
    }

    fn rollbackQuiet(_: *LatticeAdapter, tx: *c.lattice_txn) void {
        _ = c.lattice_rollback(tx);
    }

    /// Takes the node's vector out of the index. The node stays: its id is its
    /// place in creation order and its edges hang off it.
    fn dropNodeVector(self: *LatticeAdapter, tx: *c.lattice_txn, node_id: u64) !void {
        if (self.scoped_vectors_enabled) {
            try removeScopedVectorQuiet(tx, node_id, assertion_vector_key);
            try removeScopedVectorQuiet(tx, node_id, content_vector_key);
        }
        if (self.check_vectors_enabled) {
            try removeScopedVectorQuiet(tx, node_id, cognitive_check_vector_key);
        }
        try check(c.lattice_node_remove_vector(tx, node_id, vector_key));
    }

    fn embed(self: *LatticeAdapter, allocator: std.mem.Allocator, text: []const u8) ![]f32 {
        return switch (self.embedding_provider) {
            .hash => hashEmbed(allocator, text, self.vector_dimensions),
            .local => try localEmbed(allocator, text, self.embedding_model, self.vector_dimensions),
            .openai_compatible, .ollama => try self.providerEmbed(allocator, text),
        };
    }

    fn providerEmbed(self: *LatticeAdapter, allocator: std.mem.Allocator, text: []const u8) ![]f32 {
        const response = if (self.embedding_provider == .ollama and isLegacyOllamaEmbeddingsEndpoint(self.embedding_url))
            try self.postLegacyOllamaEmbedding(allocator, text)
        else
            try self.postEmbeddings(allocator, text);
        defer allocator.free(response);
        return parseEmbeddingResponse(allocator, response, self.vector_dimensions);
    }

    /// One request for all of `texts` (except legacy Ollama `/api/embeddings`,
    /// which accepts only a single `prompt` per call); vectors come back in
    /// input order.
    fn providerEmbedBatch(self: *LatticeAdapter, allocator: std.mem.Allocator, texts: []const []const u8) ![][]f32 {
        if (self.embedding_provider == .local) {
            return localEmbedBatch(allocator, texts, self.embedding_model, self.vector_dimensions);
        }
        if (self.embedding_provider == .ollama and isLegacyOllamaEmbeddingsEndpoint(self.embedding_url)) {
            const vectors = try allocator.alloc([]f32, texts.len);
            var filled: usize = 0;
            errdefer {
                for (vectors[0..filled]) |vec| allocator.free(vec);
                allocator.free(vectors);
            }
            for (texts) |text| {
                vectors[filled] = try self.providerEmbed(allocator, text);
                filled += 1;
            }
            return vectors;
        }
        const response = try self.postEmbeddings(allocator, texts);
        defer allocator.free(response);
        return parseBatchEmbeddingResponse(allocator, response, texts.len, self.vector_dimensions);
    }

    fn postLegacyOllamaEmbedding(self: *LatticeAdapter, allocator: std.mem.Allocator, prompt: []const u8) ![]u8 {
        const request_body = try stringifyAlloc(allocator, .{
            .model = self.embedding_model,
            .prompt = prompt,
        });
        defer allocator.free(request_body);

        const authorization = if (self.embedding_api_key) |api_key|
            try std.fmt.allocPrint(allocator, "Bearer {s}", .{api_key})
        else
            null;
        defer if (authorization) |value| allocator.free(value);

        return self.postEmbeddingsBytesWithRetries(allocator, request_body, authorization);
    }

    fn resetHttpClient(self: *LatticeAdapter) void {
        if (self.http_client) |*client| {
            client.deinit();
            self.http_client = null;
        }
    }

    /// POSTs an embeddings request whose `input` is one string or an array of
    /// strings, and returns the response body.
    fn postEmbeddings(self: *LatticeAdapter, allocator: std.mem.Allocator, input: anytype) ![]u8 {
        const request_body = if (self.embedding_request_dimensions)
            try stringifyAlloc(allocator, .{
                .model = self.embedding_model,
                .input = input,
                .dimensions = self.vector_dimensions,
            })
        else
            try stringifyAlloc(allocator, .{
                .model = self.embedding_model,
                .input = input,
            });
        defer allocator.free(request_body);

        const authorization = if (self.embedding_api_key) |api_key|
            try std.fmt.allocPrint(allocator, "Bearer {s}", .{api_key})
        else
            null;
        defer if (authorization) |value| allocator.free(value);

        return self.postEmbeddingsBytesWithRetries(allocator, request_body, authorization);
    }

    fn postEmbeddingsBytesWithRetries(
        self: *LatticeAdapter,
        allocator: std.mem.Allocator,
        request_body: []const u8,
        authorization: ?[]const u8,
    ) ![]u8 {
        var attempt: usize = 0;
        while (true) : (attempt += 1) {
            return self.postEmbeddingsBytesWithDeadline(allocator, request_body, authorization) catch |err| {
                if (attempt < 2 and isRetryableEmbeddingError(err)) {
                    _ = self.io.sleep(std.Io.Duration.fromMilliseconds(if (attempt == 0) 150 else 350), .awake) catch {};
                    continue;
                }
                if (err == error.EmbeddingProviderRateLimited) return error.EmbeddingProviderRequestFailed;
                return err;
            };
        }
    }

    fn postEmbeddingsBytesWithDeadline(
        self: *LatticeAdapter,
        allocator: std.mem.Allocator,
        request_body: []const u8,
        authorization: ?[]const u8,
    ) ![]u8 {
        const limit = self.embedding_timeout_ms orelse
            return self.postEmbeddingsBytesOnce(allocator, request_body, authorization);
        const outcome = blk: {
            var buffer: [2]EmbeddingPostOutcome = undefined;
            var select = std.Io.Select(EmbeddingPostOutcome).init(self.io, &buffer);
            defer drainEmbeddingPostOutcomes(&select, allocator);
            select.concurrent(.response, postEmbeddingsBytesOnce, .{ self, allocator, request_body, authorization }) catch
                return self.postEmbeddingsBytesOnce(allocator, request_body, authorization);
            select.concurrent(.deadline, std.Io.sleep, .{ self.io, std.Io.Duration.fromMilliseconds(limit), .awake }) catch {};
            break :blk try select.await();
        };
        return switch (outcome) {
            .response => |response| response,
            .deadline => {
                self.resetHttpClient();
                return error.EmbeddingProviderTimeout;
            },
        };
    }

    fn postEmbeddingsBytesOnce(
        self: *LatticeAdapter,
        allocator: std.mem.Allocator,
        request_body: []const u8,
        authorization: ?[]const u8,
    ) anyerror![]u8 {
        if (self.http_client == null) {
            self.http_client = .{ .allocator = self.allocator, .io = self.io };
        }
        var response_body: std.Io.Writer.Allocating = .init(allocator);
        defer response_body.deinit();
        const result = providers.safeHttpFetch(&self.http_client.?, .{
            .location = .{ .url = self.embedding_url },
            .method = .POST,
            .payload = request_body,
            .response_writer = &response_body.writer,
            .headers = .{
                .authorization = if (authorization) |value| .{ .override = value } else .omit,
                .content_type = .{ .override = "application/json" },
                .user_agent = .{ .override = "quipu/0.1.0" },
            },
        }) catch |err| {
            self.resetHttpClient();
            return err;
        };
        if (result.status == .too_many_requests or result.status == .request_timeout) {
            return error.EmbeddingProviderRateLimited;
        }
        if (result.status.class() != .success) return error.EmbeddingProviderRequestFailed;
        return response_body.toOwnedSlice();
    }

    fn verifyDerivedNode(
        self: *LatticeAdapter,
        allocator: std.mem.Allocator,
        issues: *std.ArrayList(storage.VerificationIssue),
        qid: []const u8,
        label: []const u8,
        properties_json: []const u8,
    ) !void {
        if (propertyBool(allocator, properties_json, "deleted")) return;

        const state = try readOptionalString(allocator, properties_json, "state");
        defer if (state) |value| allocator.free(value);
        if (state == null or (!std.mem.eql(u8, state.?, "current") and !std.mem.eql(u8, state.?, "superseded") and !std.mem.eql(u8, state.?, "historical") and !std.mem.eql(u8, state.?, "suspect"))) {
            try appendIssue(allocator, issues, "invalid_derived_state", "active derived node has invalid state", qid);
        }

        const slot_key = try readOptionalString(allocator, properties_json, "slotKey");
        defer if (slot_key) |value| allocator.free(value);
        if (slot_key == null) {
            try appendIssue(allocator, issues, "missing_slot_key", "active derived node is missing slotKey", qid);
        } else if (!slotAllowedForLabel(label, slot_key.?)) {
            try appendIssue(allocator, issues, "slot_label_mismatch", "active derived node slotKey does not match label", qid);
        }

        const valid_from = try readOptionalString(allocator, properties_json, "validFrom");
        defer if (valid_from) |value| allocator.free(value);
        const valid_to = try readOptionalString(allocator, properties_json, "validTo");
        defer if (valid_to) |value| allocator.free(value);
        if (state) |value| {
            if (std.mem.eql(u8, value, "superseded") and valid_to == null) {
                try appendIssue(allocator, issues, "superseded_derived_missing_valid_to", "superseded derived node must have validTo", qid);
            }
        }
        if (valid_from != null and valid_to != null and std.mem.order(u8, valid_to.?, valid_from.?) == .lt) {
            try appendIssue(allocator, issues, "invalid_temporal_window", "derived node validTo is before validFrom", qid);
        }

        const evidence_qid = try readOptionalString(allocator, properties_json, "evidenceQid");
        defer if (evidence_qid) |value| allocator.free(value);
        if (evidence_qid == null) {
            try appendIssue(allocator, issues, "missing_evidence_qid", "active derived node is missing evidenceQid", qid);
            return;
        }
        if (!self.qid_to_node.contains(evidence_qid.?)) {
            try appendIssue(allocator, issues, "missing_evidence_node", "active derived node references missing evidence", qid);
        }
    }

    fn ctx(context: *anyopaque) *LatticeAdapter {
        return @ptrCast(@alignCast(context));
    }

    fn backingAllocator(context: *anyopaque) std.mem.Allocator {
        return ctx(context).allocator;
    }

    fn hashLatticeNodeState(label: []const u8, properties_json: []const u8) u64 {
        var hasher = std.hash.Wyhash.init(0x7175_6970_755f_6e64);
        hasher.update(label);
        hasher.update(&.{0});
        hasher.update(properties_json);
        return hasher.final();
    }

    fn isInternalDiffCountSkipLabel(label: []const u8) bool {
        return std.mem.eql(u8, label, "Job") or
            std.mem.eql(u8, label, "Idempotency") or
            std.mem.eql(u8, label, "Schema") or
            std.mem.eql(u8, label, "Migration") or
            std.mem.eql(u8, label, "Retrieval");
    }

    fn isDiffAddedItemSkipLabel(label: []const u8) bool {
        return isInternalDiffCountSkipLabel(label) or
            std.mem.eql(u8, label, "Session") or
            std.mem.eql(u8, label, "Turn") or
            std.mem.eql(u8, label, "Chunk");
    }

    fn extractDiffItemText(allocator: std.mem.Allocator, label: []const u8, properties_json: []const u8) !?[]u8 {
        if (isDiffAddedItemSkipLabel(label)) return null;
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, properties_json, .{}) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return null,
        };
        defer parsed.deinit();
        const object = switch (parsed.value) {
            .object => |obj| obj,
            else => return null,
        };
        if (object.get("deleted")) |dv| {
            if (dv == .bool and dv.bool) return null;
        }
        const candidates = [_][]const u8{ "text", "content", "summary", "title", "canonicalName", "toolName" };
        for (candidates) |key| {
            if (object.get(key)) |val| {
                if (val == .string and std.mem.trim(u8, val.string, " \t\r\n").len > 0) {
                    return try allocator.dupe(u8, val.string);
                }
            }
        }
        return try allocator.dupe(u8, label);
    }

    fn forkAdapter(context: *anyopaque, allocator: std.mem.Allocator) !storage.Adapter {
        const self = ctx(context);
        if (self.active_tx != null) return error.LockTimeout;

        // Ensure `__QuipuMeta` exists before CoW fork so base and fork share its node ID.
        if (self.meta_node_id == null) {
            const mtx = try self.beginWrite();
            errdefer self.rollbackQuiet(mtx);
            self.persisted_runtime_id = 0;
            try self.syncMetaRuntimeId(mtx);
            try check(c.lattice_commit(mtx));
        }

        var fork_db: ?*c.lattice_database = null;
        try check(c.lattice_database_fork(self.db, &fork_db));
        var fork_db_transferred = false;
        errdefer if (!fork_db_transferred) if (fork_db) |fdb| {
            _ = c.lattice_close(fdb);
        };

        const owned_path = try std.fmt.allocPrint(allocator, "{s}#fork", .{self.path});
        var path_transferred = false;
        errdefer if (!path_transferred) allocator.free(owned_path);

        const owned_url = try allocator.dupeZ(u8, self.embedding_url);
        var url_transferred = false;
        errdefer if (!url_transferred) allocator.free(owned_url);

        const owned_model = try allocator.dupeZ(u8, self.embedding_model);
        var model_transferred = false;
        errdefer if (!model_transferred) allocator.free(owned_model);

        const owned_api_key = if (self.embedding_api_key) |k| try allocator.dupeZ(u8, k) else null;
        var key_transferred = false;
        errdefer if (!key_transferred) if (owned_api_key) |k| allocator.free(k);

        const forked = try allocator.create(LatticeAdapter);
        errdefer allocator.destroy(forked);

        forked.* = .{
            .allocator = allocator,
            .io = self.io,
            .db = fork_db,
            .path = owned_path,
            .qid_to_node = std.StringHashMap(NodeIndex).init(allocator),
            .node_to_qid = std.AutoHashMap(u64, []const u8).init(allocator),
            .page_size = self.page_size,
            .vector_dimensions = self.vector_dimensions,
            .embedding_provider = self.embedding_provider,
            .embedding_url = owned_url,
            .embedding_model = owned_model,
            .embedding_api_key = owned_api_key,
            .embedding_request_dimensions = self.embedding_request_dimensions,
            .embedding_timeout_ms = self.embedding_timeout_ms,
            .skip_close = false,
            .meta_node_id = self.meta_node_id,
            .persisted_runtime_id = self.persisted_runtime_id,
            .next_runtime_id = self.next_runtime_id,
            .scoped_vectors_enabled = self.scoped_vectors_enabled,
            .check_vectors_enabled = self.check_vectors_enabled,
            .is_fork = true,
        };
        fork_db_transferred = true;
        path_transferred = true;
        url_transferred = true;
        model_transferred = true;
        key_transferred = true;
        errdefer forked.deinit();

        try forked.loadIndexes();

        // Snapshot pre-fork node state hashes and edge qids for exact branch diffing.
        const rtx = try forked.beginRead();
        defer forked.rollbackQuiet(rtx);

        var node_it = forked.qid_to_node.iterator();
        while (node_it.next()) |entry| {
            const props = (try readNodeString(allocator, rtx, entry.value_ptr.node_id, "propertiesJson")) orelse continue;
            defer allocator.free(props);
            const qcopy = try allocator.dupe(u8, entry.key_ptr.*);
            errdefer allocator.free(qcopy);
            try forked.fork_base_qids.put(allocator, qcopy, hashLatticeNodeState(entry.value_ptr.label, props));
        }

        var edge_res: ?*c.lattice_edge_result = null;
        try check(c.lattice_edge_scan(rtx, null, 0, &edge_res));
        defer if (edge_res) |ptr| c.lattice_edge_result_free(ptr);
        const edge_count = c.lattice_edge_result_count(edge_res);
        var eidx: u32 = 0;
        while (eidx < edge_count) : (eidx += 1) {
            var eid: c.lattice_edge_id = 0;
            try check(c.lattice_edge_result_get_id(edge_res, eidx, &eid));
            const eqid = (try readEdgeString(allocator, rtx, eid, "qid")) orelse continue;
            if (forked.fork_base_edges.contains(eqid)) {
                allocator.free(eqid);
                continue;
            }
            try forked.fork_base_edges.put(allocator, eqid, {});
        }

        return forked.adapter();
    }

    fn destroyForkAdapter(context: *anyopaque, allocator: std.mem.Allocator) void {
        const self = ctx(context);
        self.deinit();
        allocator.destroy(self);
    }

    fn diffAdapter(branch_ctx: *anyopaque, base_ctx: *anyopaque, allocator: std.mem.Allocator) !storage.BranchDiff {
        const branch = ctx(branch_ctx);
        const base = ctx(base_ctx);

        var json_ptr: [*c]u8 = null;
        var json_len: usize = 0;
        try check(c.lattice_database_diff_json(branch.db, base.db, &json_ptr, &json_len));
        defer if (json_ptr != null) c.lattice_free_string(json_ptr);
        const engine_json = if (json_ptr != null and json_len > 0)
            try allocator.dupe(u8, json_ptr[0..json_len])
        else
            null;
        errdefer if (engine_json) |j| allocator.free(j);

        var nodes_added: usize = 0;
        var nodes_modified: usize = 0;
        var edges_added: usize = 0;
        var added_items = std.ArrayList(storage.BranchDiffItem).empty;
        errdefer {
            for (added_items.items) |it| {
                allocator.free(it.qid);
                allocator.free(it.label);
                allocator.free(it.text);
            }
            added_items.deinit(allocator);
        }

        const rtx = try branch.acquireReadTx();
        defer branch.releaseReadTx(rtx);

        const node_ids = try nodesWithLabel(allocator, rtx.tx, node_label);
        defer allocator.free(node_ids);
        std.mem.sort(u64, node_ids, {}, std.sort.asc(u64));

        const base_rtx = if (!branch.is_fork) try base.acquireReadTx() else null;
        defer if (base_rtx) |br| base.releaseReadTx(br);

        for (node_ids) |nid| {
            const qid = branch.node_to_qid.get(nid) orelse continue;
            const info = branch.qid_to_node.get(qid) orelse continue;
            if (isInternalDiffCountSkipLabel(info.label)) continue;
            const props = (try readNodeString(allocator, rtx.tx, nid, "propertiesJson")) orelse continue;
            defer allocator.free(props);
            const cur_h = hashLatticeNodeState(info.label, props);

            const base_h: ?u64 = if (branch.is_fork)
                branch.fork_base_qids.get(qid)
            else blk: {
                const binfo = base.qid_to_node.get(qid) orelse break :blk null;
                const bprops = (try readNodeString(allocator, base_rtx.?.tx, binfo.node_id, "propertiesJson")) orelse break :blk null;
                defer allocator.free(bprops);
                break :blk hashLatticeNodeState(binfo.label, bprops);
            };

            if (base_h) |bh| {
                if (bh != cur_h) nodes_modified += 1;
            } else {
                nodes_added += 1;
                if (try extractDiffItemText(allocator, info.label, props)) |txt| {
                    errdefer allocator.free(txt);
                    const qcp = try allocator.dupe(u8, qid);
                    errdefer allocator.free(qcp);
                    const lcp = try allocator.dupe(u8, info.label);
                    errdefer allocator.free(lcp);
                    try added_items.append(allocator, .{
                        .qid = qcp,
                        .label = lcp,
                        .text = txt,
                    });
                }
            }
        }

        var edge_res: ?*c.lattice_edge_result = null;
        try check(c.lattice_edge_scan(rtx.tx, null, 0, &edge_res));
        defer if (edge_res) |ptr| c.lattice_edge_result_free(ptr);
        const edge_count = c.lattice_edge_result_count(edge_res);
        var eidx: u32 = 0;
        while (eidx < edge_count) : (eidx += 1) {
            var eid: c.lattice_edge_id = 0;
            try check(c.lattice_edge_result_get_id(edge_res, eidx, &eid));
            const eqid = (try readEdgeString(allocator, rtx.tx, eid, "qid")) orelse continue;
            defer allocator.free(eqid);
            if (branch.is_fork) {
                if (!branch.fork_base_edges.contains(eqid)) edges_added += 1;
            } else {
                edges_added += 1;
            }
        }

        return .{
            .nodes_added = nodes_added,
            .nodes_modified = nodes_modified,
            .edges_added = edges_added,
            .engine_diff_json = engine_json,
            .added_items = try added_items.toOwnedSlice(allocator),
        };
    }

    fn mergeForkAdapter(target_ctx: *anyopaque, fork_ctx: *anyopaque, allocator: std.mem.Allocator) !storage.BranchMergeStats {
        const target = ctx(target_ctx);
        const fork = ctx(fork_ctx);
        if (target.active_tx != null or fork.active_tx != null) return error.LockTimeout;

        const diff_preview = try diffAdapter(fork_ctx, target_ctx, allocator);
        defer diff_preview.deinit(allocator);

        var c_stats: c.lattice_merge_stats = std.mem.zeroes(c.lattice_merge_stats);
        try check(c.lattice_database_merge_fork(target.db, fork.db, &c_stats));
        target.next_runtime_id = @max(target.next_runtime_id, fork.next_runtime_id);

        try target.deduplicateAndReloadAfterMerge(allocator);

        return .{
            .nodes_added = diff_preview.nodes_added,
            .nodes_modified = diff_preview.nodes_modified,
            .edges_added = diff_preview.edges_added,
            .nodes_deleted = @intCast(c_stats.nodes_deleted),
            .edges_modified = @intCast(c_stats.edges_modified),
            .edges_deleted = @intCast(c_stats.edges_deleted),
        };
    }

    fn resetInMemoryIndexes(self: *LatticeAdapter) void {
        self.clearEdgeMeta();
        self.node_to_qid.clearRetainingCapacity();
        var it = self.qid_to_node.iterator();
        while (it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            entry.value_ptr.deinit(self.allocator);
        }
        self.qid_to_node.clearRetainingCapacity();
        self.meta_node_id = null;
        self.persisted_runtime_id = 0;
    }

    /// Reconciles any post-fork content-hashed or stream-numbered `qid` collisions
    /// created concurrently on `target` and `fork` after the fork point so no two
    /// Lattice nodes ever carry the same `qid`, then reloads all in-memory indexes.
    fn deduplicateAndReloadAfterMerge(self: *LatticeAdapter, allocator: std.mem.Allocator) !void {
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        const DupNodePlan = struct {
            qid: []u8,
            canonical_id: u64,
            dup_id: u64,
            dup_label: []u8,
            dup_props: []u8,
        };
        const RepointEdgePlan = struct {
            src: u64,
            dst: u64,
            edge_type_z: [:0]const u8,
            qid: []const u8,
            from_qid: []const u8,
            to_qid: []const u8,
            props: []const u8,
        };

        var dup_nodes = std.ArrayList(DupNodePlan).empty;
        var extra_metas = std.ArrayList(u64).empty;
        var primary_meta: ?u64 = null;

        {
            const rtx = try self.beginRead();
            defer self.rollbackQuiet(rtx);

            const node_ids = try nodesWithLabel(arena, rtx, node_label);
            std.mem.sort(u64, node_ids, {}, std.sort.asc(u64));

            var seen = std.StringHashMap(u64).init(arena);
            for (node_ids) |nid| {
                const qid = (try readNodeString(arena, rtx, nid, "qid")) orelse continue;
                if (seen.get(qid)) |canonical_id| {
                    const lbl = (try readNodeString(arena, rtx, nid, "quipuLabel")) orelse try arena.dupe(u8, "Message");
                    const props = (try readNodeString(arena, rtx, nid, "propertiesJson")) orelse try arena.dupe(u8, "{}");
                    try dup_nodes.append(arena, .{
                        .qid = qid,
                        .canonical_id = canonical_id,
                        .dup_id = nid,
                        .dup_label = lbl,
                        .dup_props = props,
                    });
                } else {
                    try seen.put(qid, nid);
                }
            }

            const meta_ids = try nodesWithLabel(arena, rtx, meta_label);
            std.mem.sort(u64, meta_ids, {}, std.sort.asc(u64));
            if (meta_ids.len > 0) {
                primary_meta = meta_ids[0];
                for (meta_ids) |mid| {
                    if (try readNodeInt(rtx, mid, "nextRuntimeId")) |stored_next| {
                        if (stored_next > 0) {
                            self.next_runtime_id = @max(self.next_runtime_id, @as(u64, @intCast(stored_next)));
                        }
                    }
                }
                for (meta_ids[1..]) |extra_id| {
                    try extra_metas.append(arena, extra_id);
                }
            }
        }

        if (dup_nodes.items.len > 0 or extra_metas.items.len > 0) {
            var remap = std.AutoHashMap(u64, u64).init(arena);
            for (dup_nodes.items) |dn| {
                try remap.put(dn.dup_id, dn.canonical_id);
            }

            const wtx = try self.beginWrite();
            errdefer self.rollbackQuiet(wtx);

            var repoints = std.ArrayList(RepointEdgePlan).empty;
            for (dup_nodes.items) |dn| {
                // Collect outgoing edges from dup_id
                {
                    var out_res: ?*c.lattice_edge_result = null;
                    try check(c.lattice_edge_get_outgoing(wtx, dn.dup_id, &out_res));
                    defer if (out_res) |ptr| c.lattice_edge_result_free(ptr);
                    const cnt = c.lattice_edge_result_count(out_res);
                    var i: u32 = 0;
                    while (i < cnt) : (i += 1) {
                        var s: c.lattice_node_id = 0;
                        var t: c.lattice_node_id = 0;
                        var tp: [*c]const u8 = null;
                        var tl: c_uint = 0;
                        try check(c.lattice_edge_result_get(out_res, i, &s, &t, &tp, &tl));
                        var eid: c.lattice_edge_id = 0;
                        try check(c.lattice_edge_result_get_id(out_res, i, &eid));
                        const eqid = (try readEdgeString(arena, wtx, eid, "qid")) orelse continue;
                        const efrom = (try readEdgeString(arena, wtx, eid, "fromQid")) orelse dn.qid;
                        const eto = (try readEdgeString(arena, wtx, eid, "toQid")) orelse continue;
                        const eprops = (try readEdgeString(arena, wtx, eid, "propertiesJson")) orelse "{}";
                        try repoints.append(arena, .{
                            .src = remap.get(@intCast(s)) orelse @intCast(s),
                            .dst = remap.get(@intCast(t)) orelse @intCast(t),
                            .edge_type_z = try arena.dupeZ(u8, tp[0..tl]),
                            .qid = eqid,
                            .from_qid = efrom,
                            .to_qid = eto,
                            .props = eprops,
                        });
                    }
                }
                // Collect incoming edges to dup_id
                {
                    var in_res: ?*c.lattice_edge_result = null;
                    try check(c.lattice_edge_get_incoming(wtx, dn.dup_id, &in_res));
                    defer if (in_res) |ptr| c.lattice_edge_result_free(ptr);
                    const cnt = c.lattice_edge_result_count(in_res);
                    var i: u32 = 0;
                    while (i < cnt) : (i += 1) {
                        var s: c.lattice_node_id = 0;
                        var t: c.lattice_node_id = 0;
                        var tp: [*c]const u8 = null;
                        var tl: c_uint = 0;
                        try check(c.lattice_edge_result_get(in_res, i, &s, &t, &tp, &tl));
                        if (remap.contains(@intCast(s))) continue; // already collected in outgoing pass
                        var eid: c.lattice_edge_id = 0;
                        try check(c.lattice_edge_result_get_id(in_res, i, &eid));
                        const eqid = (try readEdgeString(arena, wtx, eid, "qid")) orelse continue;
                        const efrom = (try readEdgeString(arena, wtx, eid, "fromQid")) orelse continue;
                        const eto = (try readEdgeString(arena, wtx, eid, "toQid")) orelse dn.qid;
                        const eprops = (try readEdgeString(arena, wtx, eid, "propertiesJson")) orelse "{}";
                        try repoints.append(arena, .{
                            .src = remap.get(@intCast(s)) orelse @intCast(s),
                            .dst = remap.get(@intCast(t)) orelse @intCast(t),
                            .edge_type_z = try arena.dupeZ(u8, tp[0..tl]),
                            .qid = eqid,
                            .from_qid = efrom,
                            .to_qid = eto,
                            .props = eprops,
                        });
                    }
                }
            }

            for (repoints.items) |rp| {
                // Skip if an edge with `rp.qid` already joins `(rp.src, rp.dst, rp.edge_type_z)`
                var existing_res: ?*c.lattice_edge_result = null;
                try check(c.lattice_edge_get_outgoing_by_type(wtx, rp.src, rp.edge_type_z.ptr, 0, &existing_res));
                defer if (existing_res) |ptr| c.lattice_edge_result_free(ptr);
                const cnt = c.lattice_edge_result_count(existing_res);
                var exists = false;
                var i: u32 = 0;
                while (i < cnt) : (i += 1) {
                    var s: c.lattice_node_id = 0;
                    var t: c.lattice_node_id = 0;
                    var tp: [*c]const u8 = null;
                    var tl: c_uint = 0;
                    try check(c.lattice_edge_result_get(existing_res, i, &s, &t, &tp, &tl));
                    if (t != rp.dst) continue;
                    var eid: c.lattice_edge_id = 0;
                    try check(c.lattice_edge_result_get_id(existing_res, i, &eid));
                    const eq = (try readEdgeString(arena, wtx, eid, "qid")) orelse continue;
                    if (std.mem.eql(u8, eq, rp.qid)) {
                        exists = true;
                        break;
                    }
                }
                if (!exists) {
                    var created_eid: c.lattice_edge_id = 0;
                    try check(c.lattice_edge_create(wtx, rp.src, rp.dst, rp.edge_type_z.ptr, &created_eid));
                    try setEdgeString(wtx, created_eid, "qid", rp.qid);
                    try setEdgeString(wtx, created_eid, "fromQid", rp.from_qid);
                    try setEdgeString(wtx, created_eid, "toQid", rp.to_qid);
                    if (!std.mem.eql(u8, rp.props, "{}")) {
                        try setEdgeString(wtx, created_eid, "propertiesJson", rp.props);
                    }
                }
            }

            for (dup_nodes.items) |dn| {
                try self.dropNodeVector(wtx, dn.dup_id);
                _ = c.lattice_node_remove_label(wtx, dn.dup_id, memory_graph_label);
                _ = c.lattice_node_remove_label(wtx, dn.dup_id, content_label);
                _ = c.lattice_node_remove_label(wtx, dn.dup_id, search_label);
                _ = c.lattice_node_remove_label(wtx, dn.dup_id, node_label);
                try check(c.lattice_node_detach_delete(wtx, dn.dup_id));
            }
            for (extra_metas.items) |em| {
                try check(c.lattice_node_detach_delete(wtx, em));
            }
            self.meta_node_id = primary_meta;
            self.persisted_runtime_id = 0;
            try self.syncMetaRuntimeId(wtx);
            try check(c.lattice_commit(wtx));
        }

        self.resetInMemoryIndexes();
        try self.loadIndexes();

        // Upsert branch property state onto surviving canonical nodes for non-Job collisions
        // so FTS, native property indexes, and VSQ8 vectors match the merged node properties.
        for (dup_nodes.items) |dn| {
            if (std.mem.eql(u8, dn.dup_label, "Job")) continue;
            try putNode(self, .{
                .qid = dn.qid,
                .label = dn.dup_label,
                .properties_json = dn.dup_props,
            });
        }
    }

    const vtable = storage.Adapter.VTable{
        .capabilities = capabilities,
        .put_node = putNode,
        .get_node = getNode,
        .put_edge = putEdge,
        .delete_edge = deleteEdge,
        .find_edges = findEdges,
        .find_nodes = findNodes,
        .full_text_search = fullTextSearch,
        .embed_text = embedText,
        .prefetch_embeddings = prefetchEmbeddings,
        .clear_prefetched_embeddings = clearPrefetchedEmbeddings,
        .vector_search = vectorSearch,
        .graph_ppr = personalizedPageRank,
        .retrieve_graph_context = retrieveGraphContext,
        .detect_communities = detectCommunities,
        .resolve_entity = resolveEntity,
        .index_directory = indexDirectoryVtable,
        .query_cypher = queryCypherVtable,
        .engine_metrics_json = engineMetricsJson,
        .backing_allocator = backingAllocator,
        .fork_adapter = forkAdapter,
        .destroy_fork_adapter = destroyForkAdapter,
        .diff_adapter = diffAdapter,
        .merge_fork_adapter = mergeForkAdapter,
        .append_stream = appendStream,
        .read_stream = readStream,
        .wait_stream = waitForStream,
        .set_stream_notify = setStreamNotify,
        .begin_transaction = beginTransaction,
        .commit_transaction = commitTransaction,
        .rollback_transaction = rollbackTransaction,
        .verify = verify,
    };

    fn findIdsByProperty(
        self: *const LatticeAdapter,
        allocator: std.mem.Allocator,
        tx: *c.lattice_txn,
        name: [:0]const u8,
        value: []const u8,
        expected_label: ?[]const u8,
    ) ![]u64 {
        var property = stringValue(value);
        var ids: [*c]c.lattice_node_id = null;
        var count: usize = 0;
        try check(c.lattice_nodes_find_by_label_property(tx, node_label, name.ptr, &property, std.math.maxInt(usize), &ids, &count));
        defer if (ids != null) c.lattice_free_node_ids(ids, count);
        var out = try allocator.alloc(u64, count);
        errdefer allocator.free(out);
        var kept: usize = 0;
        for (0..count) |index| {
            const node_id: u64 = @intCast(ids[index]);
            if (expected_label) |label| {
                const qid = self.node_to_qid.get(node_id) orelse continue;
                const entry = self.qid_to_node.get(qid) orelse continue;
                if (!std.mem.eql(u8, entry.label, label)) continue;
            }
            out[kept] = node_id;
            kept += 1;
        }
        if (kept < count) out = try allocator.realloc(out, kept);
        std.mem.sort(u64, out, {}, std.sort.asc(u64));
        return out;
    }
};

const EmbeddingPostOutcome = union(enum) {
    response: anyerror![]u8,
    deadline: std.Io.Cancelable!void,
};

fn drainEmbeddingPostOutcomes(select: *std.Io.Select(EmbeddingPostOutcome), allocator: std.mem.Allocator) void {
    while (select.cancel()) |outcome| switch (outcome) {
        .response => |response| if (response) |bytes| allocator.free(bytes) else |_| {},
        .deadline => {},
    };
}

fn isRetryableEmbeddingError(err: anyerror) bool {
    const name = @errorName(err);
    return std.mem.eql(u8, name, "EmbeddingProviderRateLimited") or
        std.mem.eql(u8, name, "ConnectionRefused") or
        std.mem.eql(u8, name, "ConnectionResetByPeer") or
        std.mem.eql(u8, name, "ConnectionTimedOut") or
        std.mem.eql(u8, name, "TemporaryNameServerFailure") or
        std.mem.eql(u8, name, "NetworkUnreachable") or
        std.mem.eql(u8, name, "TlsFailure") or
        std.mem.eql(u8, name, "EndOfStream") or
        std.mem.eql(u8, name, "HttpConnectionClosing");
}

fn moreSelectivePropertyMatch(_: void, left: storage.PropertyMatch, right: storage.PropertyMatch) bool {
    return storage.indexedPropertySelectivity(left.name) < storage.indexedPropertySelectivity(right.name);
}

fn hasNonBlankStringArrayOrScalar(value: ?std.json.Value) bool {
    const present = value orelse return false;
    return switch (present) {
        .array => |array| blk: {
            for (array.items) |item| {
                const s = jsonString(item) orelse continue;
                if (!isBlank(s)) break :blk true;
            }
            break :blk false;
        },
        .string => |s| !isBlank(s),
        else => false,
    };
}

fn searchTextFromObject(allocator: std.mem.Allocator, label: []const u8, object: std.json.ObjectMap) !?[]u8 {
    if (!isSearchableLabel(label)) return null;
    if (jsonBool(object.get("searchable")) == false) return null;
    if (jsonBool(object.get("deleted")) == true) return null;

    const cues_val = object.get("searchCues");
    const has_cues = hasNonBlankStringArrayOrScalar(cues_val);

    if (std.mem.eql(u8, label, cognitive_check_label)) {
        for ([_][]const u8{ "triggerSignature", "title", "readerCheck", "consolidationCheck", "text" }) |chk_field| {
            const val = jsonString(object.get(chk_field)) orelse continue;
            if (isBlank(val)) continue;
            if (!has_cues) return try allocator.dupe(u8, val);
            var writer: std.Io.Writer.Allocating = .init(allocator);
            errdefer writer.deinit();
            try writer.writer.writeAll(val);
            try appendStringArrayField(&writer.writer, cues_val);
            return try writer.toOwnedSlice();
        }
    }

    if (std.mem.eql(u8, label, "Inquiry")) {
        const question = jsonString(object.get("question")) orelse jsonString(object.get("text"));
        const rationale = jsonString(object.get("rationale"));
        const has_q = if (question) |q| !isBlank(q) else false;
        const has_r = if (rationale) |r| !isBlank(r) else false;
        if (has_q or has_r) {
            var writer: std.Io.Writer.Allocating = .init(allocator);
            errdefer writer.deinit();
            if (has_q) try writer.writer.writeAll(question.?);
            if (has_r) {
                if (has_q) try writer.writer.writeByte('\n');
                try writer.writer.writeAll(rationale.?);
            }
            try appendStringArrayField(&writer.writer, object.get("suggestedQueries"));
            if (has_cues) try appendStringArrayField(&writer.writer, cues_val);
            return try writer.toOwnedSlice();
        }
    }

    for (search_text_fields) |field| {
        const value = jsonString(object.get(field)) orelse continue;
        if (isBlank(value)) continue;
        if (!has_cues) return try allocator.dupe(u8, value);
        var writer: std.Io.Writer.Allocating = .init(allocator);
        errdefer writer.deinit();
        try writer.writer.writeAll(value);
        try appendStringArrayField(&writer.writer, cues_val);
        return try writer.toOwnedSlice();
    }

    const canonical_name = jsonString(object.get("canonicalName")) orelse return null;
    if (isBlank(canonical_name)) return null;
    var writer: std.Io.Writer.Allocating = .init(allocator);
    errdefer writer.deinit();
    try writer.writer.writeAll(canonical_name);
    try appendStringArrayField(&writer.writer, object.get("aliases"));
    if (has_cues) try appendStringArrayField(&writer.writer, cues_val);
    return try writer.toOwnedSlice();
}

/// The text full-text search and vectors index for a node, or null when the node
/// must not be a search hit: internal, Session and Turn labels, nodes marked
/// `searchable:false` or `deleted:true`, and nodes with no text.
///
/// The text is the first non-blank of `searchText`, `content`, `text` and
/// `name`. Entities carry none of those, so they fall back to their canonical
/// name and aliases.
fn searchTextFor(allocator: std.mem.Allocator, label: []const u8, properties_json: []const u8) !?[]u8 {
    if (!isSearchableLabel(label)) return null;
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, properties_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return null,
    };
    defer parsed.deinit();
    const object = switch (parsed.value) {
        .object => |object| object,
        else => return null,
    };
    return searchTextFromObject(allocator, label, object);
}

/// Distinct query terms, split where Lattice's tokenizer splits words: runs of
/// ASCII letters, digits and underscores and of letters, digits and marks of
/// other scripts, 2 to 64 bytes long. Splitting the same way matters because
/// each term is searched alone, and Lattice requires every word of a query: a
/// term it would split again matches only documents with all the pieces.
///
/// ASCII letters are lowercased here; Lattice folds the case and accents of
/// the rest. Regular English plurals become their singular ("responses" ->
/// "response", "memories" -> "memory", "boxes" -> "box"), so singular and
/// plural count once without mangling words like "news" or "Paris".
fn queryTerms(allocator: std.mem.Allocator, text: []const u8) ![][]u8 {
    var terms = std.ArrayList([]u8).empty;
    errdefer {
        for (terms.items) |term| allocator.free(term);
        terms.deinit(allocator);
    }
    var norm_buf: [65]u8 = undefined;
    var start: ?usize = null;
    var index: usize = 0;
    while (true) {
        const char: Char = if (index < text.len) charAt(text, index) else .{ .len = 1, .word = false };
        if (char.word) {
            if (start == null) start = index;
            index += char.len;
            continue;
        }
        const end = index;
        if (index >= text.len and start == null) break;
        index += char.len;
        const word_start = start orelse continue;
        start = null;
        const word = text[word_start..end];
        if (word.len < min_term_len or word.len > max_term_len) continue;
        const normalized = storage.normalizeSearchTerm(word, &norm_buf);
        if (normalized.len < min_term_len) continue;
        var duplicate = false;
        for (terms.items) |existing| {
            if (std.mem.eql(u8, existing, normalized)) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) continue;
        const term = try allocator.dupe(u8, normalized);
        terms.append(allocator, term) catch |err| {
            allocator.free(term);
            return err;
        };
    }
    return terms.toOwnedSlice(allocator);
}

fn freeTerms(allocator: std.mem.Allocator, terms: []const []u8) void {
    for (terms) |term| allocator.free(term);
    allocator.free(terms);
}

/// Builds a single native LatticeDB `OR` full-text query string expanding each
/// normalized query token with its regular plural so LatticeDB's own top-k
/// BM25 heap ranks matches in one FFI call instead of `2 * N` unbounded scans.
fn buildNativeOrQuery(allocator: std.mem.Allocator, text: []const u8) ![:0]u8 {
    const terms = try queryTerms(allocator, text);
    defer freeTerms(allocator, terms);
    if (terms.len == 0) return allocator.dupeZ(u8, "");

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var seen = std.StringHashMapUnmanaged(void).empty;
    defer {
        var it = seen.keyIterator();
        while (it.next()) |key| allocator.free(key.*);
        seen.deinit(allocator);
    }

    var plural_buf: [66]u8 = undefined;
    for (terms) |term| {
        try appendOrQueryToken(allocator, &out, &seen, term);
        if (storage.pluralizeSearchTerm(term, &plural_buf)) |plural| {
            if (!std.mem.eql(u8, plural, term)) {
                try appendOrQueryToken(allocator, &out, &seen, plural);
            }
        }
    }
    return out.toOwnedSliceSentinel(allocator, 0);
}

fn appendOrQueryToken(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    seen: *std.StringHashMapUnmanaged(void),
    token: []const u8,
) !void {
    if (token.len == 0 or seen.contains(token)) return;
    const owned = try allocator.dupe(u8, token);
    errdefer allocator.free(owned);
    try seen.put(allocator, owned, {});
    if (out.items.len > 0) try out.appendSlice(allocator, " OR ");
    if (std.mem.eql(u8, token, "OR")) {
        try out.appendSlice(allocator, "\\OR");
    } else {
        try out.appendSlice(allocator, token);
    }
}

fn appendEscapedAndToken(allocator: std.mem.Allocator, out: *std.ArrayList(u8), token: []const u8) !void {
    if (std.mem.eql(u8, token, "OR")) {
        try out.appendSlice(allocator, "\\OR");
    } else {
        try out.appendSlice(allocator, token);
    }
}

/// Builds a conjunctive LatticeDB full-text query requiring every normalized
/// query term (or its regular plural) to appear in the document.
fn buildNativeAndQuery(allocator: std.mem.Allocator, text: []const u8) ![:0]u8 {
    const terms = try queryTerms(allocator, text);
    defer freeTerms(allocator, terms);
    if (terms.len == 0) return allocator.dupeZ(u8, "");
    if (terms.len == 1) return buildNativeOrQuery(allocator, text);

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);

    if (terms.len == 2) {
        var p0_buf: [66]u8 = undefined;
        var p1_buf: [66]u8 = undefined;
        const p0_opt = if (storage.pluralizeSearchTerm(terms[0], &p0_buf)) |p|
            (if (!std.mem.eql(u8, p, terms[0])) p else null)
        else
            null;
        const p1_opt = if (storage.pluralizeSearchTerm(terms[1], &p1_buf)) |p|
            (if (!std.mem.eql(u8, p, terms[1])) p else null)
        else
            null;

        const v0 = [2]?[]const u8{ terms[0], p0_opt };
        const v1 = [2]?[]const u8{ terms[1], p1_opt };
        var branch_idx: usize = 0;
        for (v0) |t0_maybe| {
            const t0 = t0_maybe orelse continue;
            for (v1) |t1_maybe| {
                const t1 = t1_maybe orelse continue;
                if (branch_idx > 0) try out.appendSlice(allocator, " OR ");
                try appendEscapedAndToken(allocator, &out, t0);
                try out.append(allocator, ' ');
                try appendEscapedAndToken(allocator, &out, t1);
                branch_idx += 1;
            }
        }
        return out.toOwnedSliceSentinel(allocator, 0);
    }

    for (terms, 0..) |term, idx| {
        if (idx > 0) try out.append(allocator, ' ');
        try appendEscapedAndToken(allocator, &out, term);
    }
    return out.toOwnedSliceSentinel(allocator, 0);
}

fn entityDigitSignatureMatches(left: []const u8, right: []const u8) bool {
    var i: usize = 0;
    var j: usize = 0;
    while (true) {
        while (i < left.len and !std.ascii.isDigit(left[i])) i += 1;
        while (j < right.len and !std.ascii.isDigit(right[j])) j += 1;
        if (i >= left.len and j >= right.len) return true;
        if (i >= left.len or j >= right.len) return false;
        const i_start = i;
        while (i < left.len and std.ascii.isDigit(left[i])) i += 1;
        const j_start = j;
        while (j < right.len and std.ascii.isDigit(right[j])) j += 1;
        if (!std.mem.eql(u8, left[i_start..i], right[j_start..j])) return false;
    }
}

fn optionalJsonFieldMatches(object: std.json.ObjectMap, key: []const u8, expected: ?[]const u8) bool {
    const actual: ?[]const u8 = if (jsonString(object.get(key))) |s| (if (s.len > 0) s else null) else null;
    const exp: ?[]const u8 = if (expected) |s| (if (s.len > 0) s else null) else null;
    if (actual == null and exp == null) return true;
    if (actual == null or exp == null) return false;
    return std.mem.eql(u8, actual.?, exp.?);
}

fn entityPropsMatchExactScope(
    allocator: std.mem.Allocator,
    properties_json: []const u8,
    query: storage.EntityResolveQuery,
) !bool {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, properties_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return false,
    };
    defer parsed.deinit();
    const object = switch (parsed.value) {
        .object => |object| object,
        else => return false,
    };
    if (jsonBool(object.get("deleted")) == true) return false;
    return optionalJsonFieldMatches(object, "tenantId", query.tenant_id) and
        optionalJsonFieldMatches(object, "userId", query.user_id) and
        optionalJsonFieldMatches(object, "agentId", query.agent_id) and
        optionalJsonFieldMatches(object, "projectId", query.project_id);
}

fn removeScopedVectorQuiet(tx: *c.lattice_txn, node_id: u64, key: [*:0]const u8) !void {
    const rc = c.lattice_node_remove_vector(tx, @intCast(node_id), key);
    if (rc != c.LATTICE_OK and rc != c.LATTICE_ERROR_UNSUPPORTED) try check(rc);
}

fn isWordChar(byte: u8) bool {
    return std.ascii.isAlphanumeric(byte) or byte == '_';
}

const Char = struct {
    /// Bytes the character takes; 1 for a byte that is not valid UTF-8.
    len: usize,
    word: bool,
};

fn charAt(text: []const u8, index: usize) Char {
    const first = text[index];
    if (first < 0x80) return .{ .len = 1, .word = isWordChar(first) };
    const len = std.unicode.utf8ByteSequenceLength(first) catch return .{ .len = 1, .word = false };
    if (index + len > text.len) return .{ .len = 1, .word = false };
    const codepoint = std.unicode.utf8Decode(text[index .. index + len]) catch return .{ .len = 1, .word = false };
    return .{ .len = len, .word = isWordCodepoint(codepoint) };
}

/// Whether a code point above ASCII is part of a word. Mirrors
/// `isWordCodepoint` in LatticeDB 0.17's `src/fts/tokenizer.zig`: everything
/// except the spaces, punctuation and symbols in the blocks that hold them.
fn isWordCodepoint(codepoint: u21) bool {
    return switch (codepoint) {
        0xAA, 0xB5, 0xBA => true,
        0x80...0xA9, 0xAB...0xB4, 0xB6...0xB9, 0xBB...0xBF, 0xD7, 0xF7 => false,
        0x37E, 0x387, 0x55A...0x55F, 0x589, 0x5BE, 0x5C0, 0x5C3, 0x5C6, 0x5F3, 0x5F4 => false,
        0x60C, 0x61B, 0x61F, 0x66A...0x66D, 0x6D4, 0x964, 0x965 => false,
        0x2000...0x206F, 0x20A0...0x20CF, 0x2190...0x2BFF, 0x2E00...0x2E7F => false,
        0x3000...0x3004, 0x3008...0x3020, 0x3030, 0x303D => false,
        0xFE10...0xFE1F, 0xFE30...0xFE6F, 0xFEFF => false,
        0xFF00...0xFF0F, 0xFF1A...0xFF20, 0xFF3B...0xFF40, 0xFF5B...0xFF65 => false,
        0x1F000...0x1FAFF => false,
        else => true,
    };
}

fn isBlank(text: []const u8) bool {
    return std.mem.trim(u8, text, " \t\r\n").len == 0;
}

fn nodesWithLabel(allocator: std.mem.Allocator, tx: *c.lattice_txn, label: []const u8) ![]u64 {
    var ids: [*c]c.lattice_node_id = null;
    var count: usize = 0;
    try check(c.lattice_get_nodes_by_label_txn(tx, label.ptr, label.len, &ids, &count));
    defer if (ids != null) c.lattice_free_node_ids(ids, count);
    const out = try allocator.alloc(u64, count);
    for (out, 0..) |*slot, index| slot.* = @intCast(ids[index]);
    return out;
}

/// Keeps the ids of sorted `left` that sorted `right` also holds, in place,
/// and returns how many remain.
fn intersectSorted(left: []u64, right: []const u64) usize {
    var kept: usize = 0;
    var r: usize = 0;
    for (left) |id| {
        while (r < right.len and right[r] < id) r += 1;
        if (r < right.len and right[r] == id) {
            left[kept] = id;
            kept += 1;
        }
    }
    return kept;
}

fn orderU64(context: u64, item: u64) std.math.Order {
    return std.math.order(context, item);
}

/// Mirrors each indexed property into a native node property, which the
/// equality indexes read. Lattice cannot remove a property, so a value the
/// node no longer has becomes "", which `findNodes` never matches. A new node
/// only writes the values it has; an existing one rewrites what changed.
fn writeIndexedProperties(allocator: std.mem.Allocator, tx: *c.lattice_txn, node_id: u64, indexed: storage.IndexedValues, existed: bool) !void {
    for (storage.indexed_properties, indexed) |name, value| {
        if (!existed) {
            if (value) |present| try setNodeString(tx, node_id, name.ptr, present);
            continue;
        }
        const current = try readNodeString(allocator, tx, node_id, name.ptr);
        defer if (current) |text| allocator.free(text);
        const wanted = value orelse "";
        if (std.mem.eql(u8, current orelse "", wanted)) continue;
        try setNodeString(tx, node_id, name.ptr, wanted);
    }
}

fn writeTypedProperties(
    tx: *c.lattice_txn,
    node_id: u64,
    typed: aggregation.TypedNodeProperties,
    existed: bool,
) !void {
    try setOrClearNodeInt(tx, node_id, "eventStartMs", typed.event_start_ms, existed);
    try setOrClearNodeInt(tx, node_id, "eventEndMs", typed.event_end_ms, existed);
    try setOrClearNodeFloat(tx, node_id, "numericValue", typed.numeric_value, existed);
    try setOrClearNodeOptionalString(tx, node_id, "numericUnit", typed.numeric_unit, existed);
    try setOrClearNodeOptionalString(tx, node_id, "predicateKey", typed.predicate_key, existed);
    try setOrClearNodeOptionalString(tx, node_id, "speakerRole", typed.speaker_role, existed);
}

fn setOrClearNodeInt(tx: *c.lattice_txn, node_id: u64, key: [*:0]const u8, val_opt: ?i64, existed: bool) !void {
    if (val_opt) |iv| {
        var prop = c.lattice_value{
            .type = c.LATTICE_VALUE_INT,
            .data = .{ .int_val = iv },
        };
        try check(c.lattice_node_set_property(tx, @intCast(node_id), key, &prop));
    } else if (existed) {
        var clear_val: c.lattice_value = std.mem.zeroes(c.lattice_value);
        clear_val.type = c.LATTICE_VALUE_NULL;
        try check(c.lattice_node_set_property(tx, @intCast(node_id), key, &clear_val));
    }
}

fn setOrClearNodeFloat(tx: *c.lattice_txn, node_id: u64, key: [*:0]const u8, val_opt: ?f64, existed: bool) !void {
    if (val_opt) |fv| {
        var prop = c.lattice_value{
            .type = c.LATTICE_VALUE_FLOAT,
            .data = .{ .float_val = fv },
        };
        try check(c.lattice_node_set_property(tx, @intCast(node_id), key, &prop));
    } else if (existed) {
        var clear_val: c.lattice_value = std.mem.zeroes(c.lattice_value);
        clear_val.type = c.LATTICE_VALUE_NULL;
        try check(c.lattice_node_set_property(tx, @intCast(node_id), key, &clear_val));
    }
}

fn setOrClearNodeOptionalString(tx: *c.lattice_txn, node_id: u64, key: [*:0]const u8, val_opt: ?[]const u8, existed: bool) !void {
    if (val_opt) |sv| {
        try setNodeString(tx, node_id, key, sv);
    } else if (existed) {
        var clear_val: c.lattice_value = std.mem.zeroes(c.lattice_value);
        clear_val.type = c.LATTICE_VALUE_NULL;
        try check(c.lattice_node_set_property(tx, @intCast(node_id), key, &clear_val));
    }
}

fn containsMutatingCypherClause(cypher: []const u8) bool {
    var i: usize = 0;
    while (i < cypher.len) {
        const ch = cypher[i];
        // Skip string literals (`'...'`, `"..."`) and backtick-quoted identifiers.
        if (ch == '\'' or ch == '"' or ch == '`') {
            const quote = ch;
            i += 1;
            while (i < cypher.len) : (i += 1) {
                if (cypher[i] == '\\' and i + 1 < cypher.len) {
                    i += 1;
                    continue;
                }
                if (cypher[i] == quote) {
                    i += 1;
                    break;
                }
            }
            continue;
        }
        // Skip `$parameter` names and `.property` names.
        if ((ch == '$' or ch == '.') and i + 1 < cypher.len and (std.ascii.isAlphabetic(cypher[i + 1]) or cypher[i + 1] == '_')) {
            i += 1;
            while (i < cypher.len and (std.ascii.isAlphanumeric(cypher[i]) or cypher[i] == '_')) : (i += 1) {}
            continue;
        }
        if (std.ascii.isAlphabetic(ch) or ch == '_') {
            const start = i;
            i += 1;
            while (i < cypher.len and (std.ascii.isAlphanumeric(cypher[i]) or cypher[i] == '_')) : (i += 1) {}
            const word = cypher[start..i];
            for ([_][]const u8{ "CREATE", "MERGE", "SET", "DELETE", "DETACH", "REMOVE", "DROP" }) |kw| {
                if (std.ascii.eqlIgnoreCase(word, kw)) return true;
            }
            continue;
        }
        i += 1;
    }
    return false;
}

fn setNodeString(tx: *c.lattice_txn, node_id: u64, key: [*:0]const u8, value: []const u8) !void {
    var property = stringValue(value);
    try check(c.lattice_node_set_property(tx, @intCast(node_id), key, &property));
}

fn setNodeTextOrSpan(tx: *c.lattice_txn, node_id: u64, key: [*:0]const u8, value: []const u8) !?c.lattice_span {
    if (value.len < span_inline_threshold) {
        try setNodeString(tx, node_id, key, value);
        return null;
    }
    var span: c.lattice_span = std.mem.zeroes(c.lattice_span);
    try check(c.lattice_blob_put(tx, value.ptr, value.len, true, &span));
    var property: c.lattice_value = std.mem.zeroes(c.lattice_value);
    property.type = c.LATTICE_VALUE_SPAN;
    property.data = .{ .span_val = span };
    try check(c.lattice_node_set_property(tx, @intCast(node_id), key, &property));
    return span;
}

fn setNodeSearchTextOrSubspan(
    tx: *c.lattice_txn,
    node_id: u64,
    text: []const u8,
    parent_json: []const u8,
    parent_span: ?c.lattice_span,
) !void {
    if (text.len < span_inline_threshold) {
        try setNodeString(tx, node_id, search_property, text);
        return;
    }
    if (parent_span) |ps| {
        if (std.mem.indexOf(u8, parent_json, text)) |sub_off| {
            if (sub_off + text.len <= ps.length) {
                var property: c.lattice_value = std.mem.zeroes(c.lattice_value);
                property.type = c.LATTICE_VALUE_SPAN;
                property.data = .{
                    .span_val = .{
                        .blob_id = ps.blob_id,
                        .offset = ps.offset + @as(u32, @intCast(sub_off)),
                        .length = @as(u32, @intCast(text.len)),
                    },
                };
                try check(c.lattice_node_set_property(tx, @intCast(node_id), search_property, &property));
                return;
            }
        }
    }
    _ = try setNodeTextOrSpan(tx, node_id, search_property, text);
}

fn setEdgeString(tx: *c.lattice_txn, edge_id: c.lattice_edge_id, key: [*:0]const u8, value: []const u8) !void {
    var property = stringValue(value);
    try check(c.lattice_edge_set_property(tx, edge_id, key, &property));
}

fn setEdgeTextOrSpan(tx: *c.lattice_txn, edge_id: c.lattice_edge_id, key: [*:0]const u8, value: []const u8) !void {
    if (value.len < span_inline_threshold) {
        try setEdgeString(tx, edge_id, key, value);
        return;
    }
    var span: c.lattice_span = std.mem.zeroes(c.lattice_span);
    try check(c.lattice_blob_put(tx, value.ptr, value.len, true, &span));
    var property: c.lattice_value = std.mem.zeroes(c.lattice_value);
    property.type = c.LATTICE_VALUE_SPAN;
    property.data = .{ .span_val = span };
    try check(c.lattice_edge_set_property(tx, edge_id, key, &property));
}

fn readNodeInt(tx: *c.lattice_txn, node_id: u64, key: [*:0]const u8) !?i64 {
    var value: c.lattice_value = std.mem.zeroes(c.lattice_value);
    const rc = c.lattice_node_get_property(tx, @intCast(node_id), key, &value);
    if (rc == c.LATTICE_ERROR_NOT_FOUND) return null;
    try check(rc);
    defer c.lattice_value_free(&value);
    if (value.type != c.LATTICE_VALUE_INT) return null;
    return value.data.int_val;
}

fn readNodeString(allocator: std.mem.Allocator, tx: *c.lattice_txn, node_id: u64, key: [*:0]const u8) !?[]u8 {
    var value: c.lattice_value = std.mem.zeroes(c.lattice_value);
    const rc = c.lattice_node_get_property(tx, @intCast(node_id), key, &value);
    if (rc == c.LATTICE_ERROR_NOT_FOUND) return null;
    try check(rc);
    defer c.lattice_value_free(&value);
    return try ownedStringOrSpan(allocator, tx, value);
}

fn readEdgeString(allocator: std.mem.Allocator, tx: *c.lattice_txn, edge_id: c.lattice_edge_id, key: [*:0]const u8) !?[]u8 {
    var value: c.lattice_value = std.mem.zeroes(c.lattice_value);
    const rc = c.lattice_edge_get_property(tx, edge_id, key, &value);
    if (rc == c.LATTICE_ERROR_NOT_FOUND) return null;
    try check(rc);
    defer c.lattice_value_free(&value);
    return try ownedStringOrSpan(allocator, tx, value);
}

fn ownedStringOrSpan(allocator: std.mem.Allocator, tx: *c.lattice_txn, value: c.lattice_value) ![]u8 {
    if (value.type == c.LATTICE_VALUE_SPAN) {
        const sp = value.data.span_val;
        if (sp.length == 0) return try allocator.dupe(u8, "");
        const buf = try allocator.alloc(u8, sp.length);
        errdefer allocator.free(buf);
        var bytes_read: usize = 0;
        try check(c.lattice_span_read(null, tx, sp, 0, sp.length, buf.ptr, &bytes_read, null));
        if (bytes_read != sp.length) return error.InvalidLatticeValue;
        return buf;
    }
    return try ownedString(allocator, value);
}

fn ownedString(allocator: std.mem.Allocator, value: c.lattice_value) ![]u8 {
    if (value.type != c.LATTICE_VALUE_STRING) return error.InvalidLatticeValue;
    const string = value.data.string_val;
    if (string.len == 0) return try allocator.dupe(u8, "");
    if (string.ptr == null) return error.InvalidLatticeValue;
    return try allocator.dupe(u8, string.ptr[0..string.len]);
}

/// O(1) zero-float-copy vector existence probe (`lattice_node_has_vector`).
fn nodeHoldsVector(tx: *c.lattice_txn, node_id: u64) !bool {
    var has_vector = false;
    const rc = c.lattice_node_has_vector(tx, @intCast(node_id), vector_key, &has_vector);
    if (rc == c.LATTICE_ERROR_NOT_FOUND) return false;
    try check(rc);
    return has_vector;
}

const NativeFilterPushdown = struct {
    key: [:0]const u8,
    value: []const u8,
};

fn resolveNativeFilterPushdown(scope_filter: ?storage.PropertyMatch, only_label: ?[]const u8) ?NativeFilterPushdown {
    if (scope_filter) |sf| {
        if (sf.value.len > 0) {
            for (search_filter_properties) |prop| {
                if (std.mem.eql(u8, prop, sf.name)) {
                    return .{ .key = prop, .value = sf.value };
                }
            }
        }
    }
    if (only_label) |lbl| {
        if (lbl.len > 0) {
            return .{ .key = "quipuLabel", .value = lbl };
        }
    }
    return null;
}

fn isSafeIdentifier(s: []const u8) bool {
    if (s.len == 0 or s.len > 64) return false;
    for (s) |ch| {
        if (!std.ascii.isAlphanumeric(ch) and ch != '_') return false;
    }
    return true;
}

/// Inspects a local GGUF embedding model via `lattice_local_embed_info` without
/// network downloads when `pull_if_missing == false`, returning its vector width.
pub fn localEmbeddingDimensions(allocator: std.mem.Allocator, model: ?[]const u8, pull_if_missing: bool) ?u16 {
    const model_z: ?[:0]u8 = if (model) |m| (if (m.len > 0) (allocator.dupeZ(u8, m) catch return null) else null) else null;
    defer if (model_z) |mz| allocator.free(mz);
    var dims: u32 = 0;
    const rc = c.lattice_local_embed_info(
        if (model_z) |mz| mz.ptr else null,
        pull_if_missing,
        &dims,
        null,
        null,
    );
    if (rc != c.LATTICE_OK or dims == 0 or dims > 4096) return null;
    return @intCast(dims);
}

fn localEmbed(allocator: std.mem.Allocator, text: []const u8, model_z: [:0]const u8, expected_dims: u16) ![]f32 {
    var vector_ptr: [*c]f32 = null;
    var dims: u32 = 0;
    const model_ptr: [*c]const u8 = if (model_z.len > 0) model_z.ptr else null;
    try check(c.lattice_local_embed(text.ptr, text.len, model_ptr, &vector_ptr, &dims));
    defer if (vector_ptr != null) c.lattice_hash_embed_free(vector_ptr, dims);
    if (vector_ptr == null or dims == 0) return allocator.alloc(f32, 0);
    if (dims != expected_dims) return error.InvalidEmbeddingDimensions;
    return try allocator.dupe(f32, vector_ptr[0..dims]);
}

fn localEmbedBatch(
    allocator: std.mem.Allocator,
    texts: []const []const u8,
    model_z: [:0]const u8,
    expected_dims: u16,
) ![][]f32 {
    if (texts.len == 0) return allocator.alloc([]f32, 0);
    const ptrs = try allocator.alloc([*c]const u8, texts.len);
    defer allocator.free(ptrs);
    const lens = try allocator.alloc(usize, texts.len);
    defer allocator.free(lens);
    for (texts, 0..) |t, idx| {
        ptrs[idx] = t.ptr;
        lens[idx] = t.len;
    }

    var flat_ptr: [*c]f32 = null;
    var dims: u32 = 0;
    const model_ptr: [*c]const u8 = if (model_z.len > 0) model_z.ptr else null;
    try check(c.lattice_local_embed_batch(ptrs.ptr, lens.ptr, texts.len, model_ptr, &flat_ptr, &dims));
    defer if (flat_ptr != null and dims > 0) {
        c.lattice_hash_embed_free(flat_ptr, @intCast(texts.len * @as(usize, dims)));
    };
    if (flat_ptr == null or dims != expected_dims) return error.InvalidEmbeddingDimensions;

    const vectors = try allocator.alloc([]f32, texts.len);
    var filled: usize = 0;
    errdefer {
        for (vectors[0..filled]) |vec| allocator.free(vec);
        allocator.free(vectors);
    }
    const width: usize = @intCast(dims);
    for (0..texts.len) |idx| {
        const start = idx * width;
        vectors[idx] = try allocator.dupe(f32, flat_ptr[start .. start + width]);
        filled += 1;
    }
    return vectors;
}

/// Scores documents in-process using LatticeDB 0.24.0's native GGUF cross-encoder
/// engine (`lattice_local_rerank` over Apple Accelerate AMX / Metal GPU / SIMD).
pub fn localRerank(
    allocator: std.mem.Allocator,
    model: ?[]const u8,
    request: providers.RerankRequest,
) ![]providers.RerankResult {
    const count = request.documents.len;
    if (count == 0) return allocator.alloc(providers.RerankResult, 0);

    const doc_ptrs = try allocator.alloc([*c]const u8, count);
    defer allocator.free(doc_ptrs);
    const doc_lens = try allocator.alloc(usize, count);
    defer allocator.free(doc_lens);
    for (request.documents, 0..) |doc, idx| {
        doc_ptrs[idx] = doc.ptr;
        doc_lens[idx] = doc.len;
    }

    const model_z: ?[:0]u8 = if (model) |m| (if (m.len > 0) try allocator.dupeZ(u8, m) else null) else null;
    defer if (model_z) |mz| allocator.free(mz);

    const scores = try allocator.alloc(f32, count);
    defer allocator.free(scores);

    const rc = c.lattice_local_rerank(
        request.query.ptr,
        request.query.len,
        doc_ptrs.ptr,
        doc_lens.ptr,
        count,
        if (model_z) |mz| mz.ptr else null,
        scores.ptr,
    );
    if (rc != c.LATTICE_OK) {
        if (model_z == null and rc == c.LATTICE_ERROR_IO) {
            try check(c.lattice_local_rerank(
                request.query.ptr,
                request.query.len,
                doc_ptrs.ptr,
                doc_lens.ptr,
                count,
                default_local_embedding_model,
                scores.ptr,
            ));
        } else {
            try check(rc);
        }
    }

    const results = try allocator.alloc(providers.RerankResult, count);
    for (scores, 0..) |sc, idx| {
        results[idx] = .{
            .index = idx,
            .relevance_score = if (std.math.isFinite(sc)) @as(f64, sc) else 0.0,
        };
    }
    return results;
}

fn hashEmbed(allocator: std.mem.Allocator, text: []const u8, dimensions: u16) ![]f32 {
    var vector_ptr: [*c]f32 = null;
    var dims: u32 = 0;
    try check(c.lattice_hash_embed(text.ptr, text.len, dimensions, &vector_ptr, &dims));
    defer if (vector_ptr != null) c.lattice_hash_embed_free(vector_ptr, dims);
    if (vector_ptr == null or dims == 0) return allocator.alloc(f32, 0);
    return try allocator.dupe(f32, vector_ptr[0..dims]);
}

pub fn normalizeOllamaEmbeddingUrl(
    allocator: std.mem.Allocator,
    raw_url: []const u8,
    is_base_url: bool,
) ![:0]u8 {
    const trimmed = std.mem.trim(u8, raw_url, " \t\r\n");
    if (trimmed.len == 0) {
        return allocator.dupeZ(u8, default_ollama_embedding_url);
    }
    const with_scheme = if (std.mem.startsWith(u8, trimmed, "http://") or std.mem.startsWith(u8, trimmed, "https://"))
        try allocator.dupe(u8, trimmed)
    else
        try std.fmt.allocPrint(allocator, "http://{s}", .{trimmed});
    defer allocator.free(with_scheme);

    const scheme_end = (std.mem.indexOf(u8, with_scheme, "://") orelse 0) + 3;
    var clean = with_scheme;
    while (clean.len > scheme_end and clean[clean.len - 1] == '/') {
        clean = clean[0 .. clean.len - 1];
    }

    const slash_pos = std.mem.indexOfScalarPos(u8, clean, scheme_end, '/');
    const path = if (slash_pos) |idx| clean[idx..] else "";

    if (path.len == 0) {
        const full = try std.fmt.allocPrint(allocator, "{s}/api/embed", .{clean});
        defer allocator.free(full);
        return allocator.dupeZ(u8, full);
    }
    if (std.mem.endsWith(u8, path, "/v1")) {
        const full = try std.fmt.allocPrint(allocator, "{s}/embeddings", .{clean});
        defer allocator.free(full);
        return allocator.dupeZ(u8, full);
    }
    if (std.mem.endsWith(u8, path, "/api")) {
        const full = try std.fmt.allocPrint(allocator, "{s}/embed", .{clean});
        defer allocator.free(full);
        return allocator.dupeZ(u8, full);
    }
    if (is_base_url and
        !std.mem.endsWith(u8, path, "/embed") and
        !std.mem.endsWith(u8, path, "/embeddings"))
    {
        const full = try std.fmt.allocPrint(allocator, "{s}/api/embed", .{clean});
        defer allocator.free(full);
        return allocator.dupeZ(u8, full);
    }
    return allocator.dupeZ(u8, clean);
}

fn isLegacyOllamaEmbeddingsEndpoint(url: []const u8) bool {
    const query_pos = std.mem.indexOfScalar(u8, url, '?') orelse url.len;
    const without_query = std.mem.trimEnd(u8, url[0..query_pos], "/");
    return std.mem.endsWith(u8, without_query, "/api/embeddings");
}

fn minPageSizeForDimensions(dimensions: u16) u32 {
    const vector_bytes = @as(u32, dimensions) * @sizeOf(f32);
    const minimum = vector_bytes + 1024;
    var page_size: u32 = default_page_size;
    while (page_size < minimum) {
        page_size *= 2;
    }
    return page_size;
}

fn parseEmbeddingResponse(allocator: std.mem.Allocator, response: []const u8, expected_dimensions: u16) ![]f32 {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, response, .{});
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |object| object,
        else => return error.InvalidEmbeddingResponse,
    };
    if (root.get("data")) |data_value| {
        const data = switch (data_value) {
            .array => |array| array,
            else => return error.InvalidEmbeddingResponse,
        };
        if (data.items.len == 0) return error.InvalidEmbeddingResponse;
        return parseEmbeddingItem(allocator, data.items[0], expected_dimensions);
    }
    if (root.get("embeddings")) |embeddings_value| {
        const embeddings = switch (embeddings_value) {
            .array => |array| array,
            else => return error.InvalidEmbeddingResponse,
        };
        if (embeddings.items.len == 0) return error.InvalidEmbeddingResponse;
        return parseVectorArray(allocator, embeddings.items[0], expected_dimensions);
    }
    if (root.get("embedding")) |embedding_value| {
        return parseVectorArray(allocator, embedding_value, expected_dimensions);
    }
    return error.InvalidEmbeddingResponse;
}

/// The vectors of a batched embeddings response, in input order. OpenAI-format
/// items (`data[]`) are placed by `index` (or position when absent); Ollama
/// `/api/embed` responses (`embeddings[]`) arrive in input order.
fn parseBatchEmbeddingResponse(allocator: std.mem.Allocator, response: []const u8, count: usize, expected_dimensions: u16) ![][]f32 {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, response, .{});
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |object| object,
        else => return error.InvalidEmbeddingResponse,
    };
    if (root.get("data")) |data_value| {
        const data = switch (data_value) {
            .array => |array| array,
            else => return error.InvalidEmbeddingResponse,
        };
        if (data.items.len != count) return error.InvalidEmbeddingResponse;

        const slots = try allocator.alloc(?[]f32, count);
        defer allocator.free(slots);
        @memset(slots, null);
        errdefer for (slots) |slot| if (slot) |vector| allocator.free(vector);
        for (data.items, 0..) |item, position| {
            const index: usize = switch (item) {
                .object => |object| if (object.get("index")) |value| switch (value) {
                    .integer => |integer| std.math.cast(usize, integer) orelse return error.InvalidEmbeddingResponse,
                    else => return error.InvalidEmbeddingResponse,
                } else position,
                else => return error.InvalidEmbeddingResponse,
            };
            if (index >= count or slots[index] != null) return error.InvalidEmbeddingResponse;
            slots[index] = try parseEmbeddingItem(allocator, item, expected_dimensions);
        }

        const vectors = try allocator.alloc([]f32, count);
        for (vectors, slots) |*vector, slot| vector.* = slot.?;
        return vectors;
    }

    if (root.get("embeddings")) |embeddings_value| {
        const embeddings = switch (embeddings_value) {
            .array => |array| array,
            else => return error.InvalidEmbeddingResponse,
        };
        if (embeddings.items.len != count) return error.InvalidEmbeddingResponse;
        const vectors = try allocator.alloc([]f32, count);
        var filled: usize = 0;
        errdefer {
            for (vectors[0..filled]) |vec| allocator.free(vec);
            allocator.free(vectors);
        }
        for (embeddings.items) |item| {
            vectors[filled] = try parseVectorArray(allocator, item, expected_dimensions);
            filled += 1;
        }
        return vectors;
    }

    if (count == 1) {
        if (root.get("embedding")) |embedding_value| {
            const vector = try parseVectorArray(allocator, embedding_value, expected_dimensions);
            errdefer allocator.free(vector);
            const vectors = try allocator.alloc([]f32, 1);
            vectors[0] = vector;
            return vectors;
        }
    }

    return error.InvalidEmbeddingResponse;
}

fn parseEmbeddingItem(allocator: std.mem.Allocator, item: std.json.Value, expected_dimensions: u16) ![]f32 {
    const object = switch (item) {
        .object => |object| object,
        else => return error.InvalidEmbeddingResponse,
    };
    const embedding_value = object.get("embedding") orelse return error.InvalidEmbeddingResponse;
    return parseVectorArray(allocator, embedding_value, expected_dimensions);
}

fn parseVectorArray(allocator: std.mem.Allocator, embedding_value: std.json.Value, expected_dimensions: u16) ![]f32 {
    const embedding = switch (embedding_value) {
        .array => |array| array,
        else => return error.InvalidEmbeddingResponse,
    };
    if (embedding.items.len != expected_dimensions) return error.InvalidEmbeddingDimensions;
    const vector = try allocator.alloc(f32, embedding.items.len);
    errdefer allocator.free(vector);
    for (embedding.items, 0..) |value, index| {
        vector[index] = switch (value) {
            .float => |float| @floatCast(float),
            .integer => |integer| @floatFromInt(integer),
            else => return error.InvalidEmbeddingResponse,
        };
    }
    return vector;
}

/// End of the embedding batch that starts at `start`: at most
/// `embedding_batch_max_inputs` texts and `embedding_batch_max_bytes` bytes,
/// but always at least one text.
fn embeddingBatchEnd(texts: []const []const u8, start: usize) usize {
    var end = start;
    var bytes: usize = 0;
    while (end < texts.len and end - start < embedding_batch_max_inputs) : (end += 1) {
        if (end > start and bytes + texts[end].len > embedding_batch_max_bytes) break;
        bytes += texts[end].len;
    }
    return end;
}

fn stringifyAlloc(allocator: std.mem.Allocator, value: anytype) ![]u8 {
    var writer: std.Io.Writer.Allocating = .init(allocator);
    errdefer writer.deinit();
    try std.json.Stringify.value(value, .{}, &writer.writer);
    return writer.toOwnedSlice();
}

fn stringValue(value: []const u8) c.lattice_value {
    return .{
        .type = c.LATTICE_VALUE_STRING,
        .data = .{ .string_val = .{ .ptr = value.ptr, .len = value.len } },
    };
}

fn check(rc: c.lattice_error) !void {
    if (rc == c.LATTICE_OK) return;
    return switch (rc) {
        c.LATTICE_ERROR => error.LatticeFailure,
        c.LATTICE_ERROR_IO => error.LatticeIo,
        c.LATTICE_ERROR_CORRUPTION => error.LatticeCorruption,
        c.LATTICE_ERROR_NOT_FOUND => error.NotFound,
        c.LATTICE_ERROR_ALREADY_EXISTS => error.AlreadyExists,
        c.LATTICE_ERROR_INVALID_ARG => error.InvalidRequest,
        c.LATTICE_ERROR_TXN_ABORTED => error.TransactionAborted,
        c.LATTICE_ERROR_LOCK_TIMEOUT => error.LockTimeout,
        c.LATTICE_ERROR_READ_ONLY => error.ReadOnly,
        c.LATTICE_ERROR_FULL => error.LatticeFull,
        c.LATTICE_ERROR_VERSION_MISMATCH => error.VersionMismatch,
        c.LATTICE_ERROR_CHECKSUM => error.ChecksumFailure,
        c.LATTICE_ERROR_OUT_OF_MEMORY => error.OutOfMemory,
        c.LATTICE_ERROR_UNSUPPORTED => error.Unsupported,
        c.LATTICE_ERROR_VALUE_TOO_LARGE => error.ValueTooLarge,
        c.LATTICE_ERROR_DATABASE_LOCKED => error.DatabaseLocked,
        c.LATTICE_ERROR_HAS_RELATIONSHIPS => error.NodeHasRelationships,
        c.LATTICE_ERROR_CONFIG_MISMATCH => error.VectorConfigMismatch,
        c.LATTICE_ERROR_NEEDS_NEWER_WRITER => error.VersionMismatch,
        else => error.LatticeFailure,
    };
}

fn appendIssue(
    allocator: std.mem.Allocator,
    issues: *std.ArrayList(storage.VerificationIssue),
    code: []const u8,
    message: []const u8,
    qid: []const u8,
) !void {
    const issue_qid = try allocator.dupe(u8, qid);
    errdefer allocator.free(issue_qid);
    try issues.append(allocator, .{
        .code = code,
        .message = message,
        .qid = issue_qid,
    });
}

fn appendIssueFmt(
    allocator: std.mem.Allocator,
    issues: *std.ArrayList(storage.VerificationIssue),
    code: []const u8,
    message: []const u8,
    comptime ref_format: []const u8,
    ref_args: anytype,
) !void {
    const issue_ref = try std.fmt.allocPrint(allocator, ref_format, ref_args);
    errdefer allocator.free(issue_ref);
    try issues.append(allocator, .{
        .code = code,
        .message = message,
        .qid = issue_ref,
    });
}

fn putOwnedKey(allocator: std.mem.Allocator, set: *std.StringHashMap(void), key: []const u8) !void {
    const owned = try allocator.dupe(u8, key);
    errdefer allocator.free(owned);
    try set.put(owned, {});
}

fn freeIssues(allocator: std.mem.Allocator, issues: []const storage.VerificationIssue) void {
    for (issues) |issue| {
        if (issue.qid) |qid| allocator.free(qid);
        if (issue.relatedQid) |qid| allocator.free(qid);
    }
}

fn freeStreamEntries(allocator: std.mem.Allocator, entries: []const storage.StreamEntry) void {
    for (entries) |entry| {
        allocator.free(entry.stream);
        allocator.free(entry.payload_json);
    }
    allocator.free(entries);
}

fn isDerivedLabel(label: []const u8) bool {
    return std.mem.eql(u8, label, "Fact") or std.mem.eql(u8, label, "Preference") or std.mem.eql(u8, label, "Procedure");
}

fn isInternalLabel(label: []const u8) bool {
    return std.mem.eql(u8, label, "Job") or std.mem.eql(u8, label, "Idempotency") or std.mem.eql(u8, label, "Schema") or std.mem.eql(u8, label, "Migration");
}

fn isMemoryGraphExcludedLabel(label: []const u8) bool {
    return isInternalLabel(label) or
        std.mem.eql(u8, label, "Retrieval") or
        std.mem.eql(u8, label, "RetrievalEvent") or
        std.mem.eql(u8, label, "AuditEvent") or
        std.mem.eql(u8, label, "Feedback") or
        std.mem.eql(u8, label, cognitive_check_label);
}

fn isReservedLabel(label: []const u8) bool {
    return std.mem.eql(u8, label, node_label) or
        std.mem.eql(u8, label, search_label) or
        std.mem.eql(u8, label, content_label) or
        std.mem.eql(u8, label, memory_graph_label) or
        std.mem.eql(u8, label, meta_label);
}

fn isSearchableLabel(label: []const u8) bool {
    return !isInternalLabel(label) and !std.mem.eql(u8, label, "Session") and !std.mem.eql(u8, label, "Turn");
}

fn isVectorIndexedLabel(label: []const u8) bool {
    return std.mem.eql(u8, label, "Message") or
        std.mem.eql(u8, label, "Chunk") or
        std.mem.eql(u8, label, "MemoryCard") or
        std.mem.eql(u8, label, "Fact") or
        std.mem.eql(u8, label, "Preference") or
        std.mem.eql(u8, label, "Procedure") or
        std.mem.eql(u8, label, "Assertion") or
        std.mem.eql(u8, label, "Core") or
        std.mem.eql(u8, label, "Playbook") or
        std.mem.eql(u8, label, "Contradiction") or
        std.mem.eql(u8, label, "Mechanism") or
        std.mem.eql(u8, label, "Hypothesis") or
        std.mem.eql(u8, label, "CausalRule") or
        std.mem.eql(u8, label, "Inquiry") or
        std.mem.eql(u8, label, cognitive_check_label);
}

fn isContentVectorIndexedLabel(label: []const u8) bool {
    return isVectorIndexedLabel(label) and
        !std.mem.eql(u8, label, assertion_label) and
        !std.mem.eql(u8, label, cognitive_check_label);
}

fn jsonString(value: ?std.json.Value) ?[]const u8 {
    const present = value orelse return null;
    return switch (present) {
        .string => |string| string,
        else => null,
    };
}

fn jsonBool(value: ?std.json.Value) ?bool {
    const present = value orelse return null;
    return switch (present) {
        .bool => |boolean| boolean,
        else => null,
    };
}

fn appendStringArrayField(writer: *std.Io.Writer, value: ?std.json.Value) !void {
    const present = value orelse return;
    switch (present) {
        .array => |array| for (array.items) |item| {
            const string = jsonString(item) orelse continue;
            if (isBlank(string)) continue;
            try writer.print("\n{s}", .{string});
        },
        .string => |string| if (!isBlank(string)) try writer.print("\n{s}", .{string}),
        else => {},
    }
}

fn slotAllowedForLabel(label: []const u8, slot_key: []const u8) bool {
    if (slot_key.len == 0) return false;
    if (std.mem.eql(u8, label, "Fact")) {
        return !std.mem.eql(u8, slot_key, "user.response_style") and
            !std.mem.startsWith(u8, slot_key, "pref.") and
            !std.mem.eql(u8, slot_key, "project.test_command") and
            !std.mem.startsWith(u8, slot_key, "procedure.");
    }
    if (std.mem.eql(u8, label, "Preference")) {
        return !std.mem.startsWith(u8, slot_key, "project.") and
            !std.mem.startsWith(u8, slot_key, "procedure.");
    }
    if (std.mem.eql(u8, label, "Procedure")) {
        return !std.mem.eql(u8, slot_key, "user.response_style") and
            !std.mem.startsWith(u8, slot_key, "pref.") and
            !std.mem.eql(u8, slot_key, "project.package_manager") and
            !std.mem.eql(u8, slot_key, "project.repo_style") and
            !std.mem.eql(u8, slot_key, "project.constraint");
    }
    return false;
}

fn readOptionalString(allocator: std.mem.Allocator, properties_json: []const u8, key: []const u8) !?[]u8 {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, properties_json, .{});
    defer parsed.deinit();
    const object = switch (parsed.value) {
        .object => |object| object,
        else => return null,
    };
    const value = object.get(key) orelse return null;
    return switch (value) {
        .null => null,
        .string => |string| try allocator.dupe(u8, string),
        else => null,
    };
}

fn propertyBool(allocator: std.mem.Allocator, properties_json: []const u8, key: []const u8) bool {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, properties_json, .{}) catch return false;
    defer parsed.deinit();
    const object = switch (parsed.value) {
        .object => |object| object,
        else => return false,
    };
    const value = object.get(key) orelse return false;
    return switch (value) {
        .bool => |boolean| boolean,
        else => false,
    };
}

const TestStore = struct {
    tmp: std.testing.TmpDir,
    path: []u8,

    fn init(name: []const u8) !TestStore {
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        const path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/{s}", .{ tmp.sub_path[0..], name });
        return .{ .tmp = tmp, .path = path };
    }

    fn deinit(self: *TestStore) void {
        std.testing.allocator.free(self.path);
        self.tmp.cleanup();
    }

    fn open(self: *TestStore) !LatticeAdapter {
        return LatticeAdapter.open(std.testing.allocator, self.path, .{ .io = std.testing.io });
    }
};

fn testPut(store: storage.Adapter, qid: []const u8, label: []const u8, properties_json: []const u8) !void {
    try store.putNode(.{ .qid = qid, .label = label, .properties_json = properties_json });
}

fn testEdge(store: storage.Adapter, qid: []const u8, from_qid: []const u8, to_qid: []const u8, edge_type: []const u8, properties_json: []const u8) !void {
    try store.putEdge(.{ .qid = qid, .from_qid = from_qid, .to_qid = to_qid, .edge_type = edge_type, .properties_json = properties_json });
}

fn freeTestHits(hits: []const storage.SearchHit) void {
    for (hits) |hit| std.testing.allocator.free(hit.qid);
    std.testing.allocator.free(hits);
}

fn freeTestIssues(issues: []const storage.VerificationIssue) void {
    freeIssues(std.testing.allocator, issues);
    std.testing.allocator.free(issues);
}

fn expectSearch(store: storage.Adapter, text: []const u8, limit: usize, expected: []const []const u8) !void {
    const hits = try store.fullTextSearch(std.testing.allocator, .{ .text = text, .limit = limit });
    defer freeTestHits(hits);
    if (hits.len != expected.len) {
        std.debug.print("search \"{s}\": expected {d} hits, got {d}\n", .{ text, expected.len, hits.len });
        for (hits) |hit| std.debug.print("  {s} {d}\n", .{ hit.qid, hit.score });
        return error.TestUnexpectedResult;
    }
    for (expected, hits) |qid, hit| try std.testing.expectEqualStrings(qid, hit.qid);
}

fn hitsContain(hits: []const storage.SearchHit, qid: []const u8) bool {
    for (hits) |hit| {
        if (std.mem.eql(u8, hit.qid, qid)) return true;
    }
    return false;
}

test "lattice adapter persists stream records with native sequences" {
    var store = try TestStore.init("stream.lattice");
    defer store.deinit();

    {
        var state = try store.open();
        defer state.deinit();
        const adapter = state.adapter();
        try std.testing.expectEqual(@as(u64, 1), (try adapter.appendStream("quipu.audit", "{\"n\":1}")).sequence);
        try std.testing.expectEqual(@as(u64, 2), (try adapter.appendStream("quipu.audit", "{\"n\":2}")).sequence);
        try std.testing.expectEqual(@as(u64, 1), (try adapter.appendStream("quipu.other", "{\"n\":1}")).sequence);
        try std.testing.expectEqual(@as(u64, 3), (try adapter.appendStream("quipu.audit", "{\"n\":3}")).sequence);
    }

    var state = try store.open();
    defer state.deinit();
    const adapter = state.adapter();
    try std.testing.expectEqual(@as(u64, 4), (try adapter.appendStream("quipu.audit", "{\"n\":4}")).sequence);

    const all = try adapter.readStream(std.testing.allocator, "quipu.audit", 0, 10);
    defer freeStreamEntries(std.testing.allocator, all);
    try std.testing.expectEqual(@as(usize, 4), all.len);
    for (all, 1..) |entry, sequence| {
        try std.testing.expectEqual(@as(u64, sequence), entry.sequence);
        try std.testing.expectEqualStrings("quipu.audit", entry.stream);
    }
    try std.testing.expectEqualStrings("{\"n\":1}", all[0].payload_json);

    const page = try adapter.readStream(std.testing.allocator, "quipu.audit", 2, 1);
    defer freeStreamEntries(std.testing.allocator, page);
    try std.testing.expectEqual(@as(usize, 1), page.len);
    try std.testing.expectEqual(@as(u64, 3), page[0].sequence);
    try std.testing.expectEqualStrings("{\"n\":3}", page[0].payload_json);
}

test "lattice adapter ranks full-text hits by BM25 over any query term" {
    var store = try TestStore.init("rank.lattice");
    defer store.deinit();
    var state = try store.open();
    defer state.deinit();
    const adapter = state.adapter();

    // Weak matches first, so insertion order disagrees with rank order.
    var qid_buffer: [32]u8 = undefined;
    for (0..20) |index| {
        const qid = try std.fmt.bufPrint(&qid_buffer, "q_msg_{d}", .{index + 1});
        try testPut(adapter, qid, "Message", "{\"content\":\"an apple a day keeps the doctor away, says the orchard sign\",\"projectId\":\"alpha\"}");
    }
    try testPut(adapter, "q_msg_100", "Message", "{\"content\":\"apple banana smoothie\",\"projectId\":\"alpha\"}");
    try testPut(adapter, "q_msg_101", "Message", "{\"content\":\"durian\",\"projectId\":\"alpha\"}");

    // Best first, truncated after ranking.
    try expectSearch(adapter, "apple banana", 1, &.{"q_msg_100"});
    // Any term matches: zebra is absent everywhere.
    try expectSearch(adapter, "banana zebra", 10, &.{"q_msg_100"});
    // Plurals and singulars match each other.
    try expectSearch(adapter, "bananas", 10, &.{"q_msg_100"});

    const hits = try adapter.fullTextSearch(std.testing.allocator, .{ .text = "apple banana", .limit = 100 });
    defer freeTestHits(hits);
    try std.testing.expectEqual(@as(usize, 21), hits.len);
    try std.testing.expectEqualStrings("q_msg_100", hits[0].qid);
    for (hits[1..], hits[0 .. hits.len - 1]) |hit, previous| try std.testing.expect(hit.score <= previous.score);

    // Only the node's text is indexed: property names and other values are not.
    try expectSearch(adapter, "projectId", 10, &.{});
    try expectSearch(adapter, "alpha", 10, &.{});
    try expectSearch(adapter, "content", 10, &.{});
    // Stopwords and punctuation alone find nothing.
    try expectSearch(adapter, "the", 10, &.{});
    try expectSearch(adapter, "  ?! ", 10, &.{});
    // Lattice's query operators are punctuation here, not syntax: to Lattice
    // itself "-banana" is an error and "zebra OR" is incomplete.
    try expectSearch(adapter, "-banana", 10, &.{"q_msg_100"});
    try expectSearch(adapter, "\"durian\"* zebra~ OR", 10, &.{"q_msg_101"});
}

test "lattice adapter searches words outside ASCII" {
    var store = try TestStore.init("unicode.lattice");
    defer store.deinit();
    var state = try store.open();
    defer state.deinit();
    const adapter = state.adapter();

    try testPut(adapter, "q_msg_1", "Message", "{\"content\":\"Dinner with Jürgen Müller at the café\"}");
    try testPut(adapter, "q_msg_2", "Message", "{\"content\":\"Мы переехали в Москву\"}");
    try testPut(adapter, "q_msg_3", "Message", "{\"content\":\"the orchard’s ladder\"}");

    // A word is searched whole, in any case, with or without its accents.
    try expectSearch(adapter, "Müller", 10, &.{"q_msg_1"});
    try expectSearch(adapter, "MÜLLER", 10, &.{"q_msg_1"});
    try expectSearch(adapter, "muller", 10, &.{"q_msg_1"});
    try expectSearch(adapter, "cafe", 10, &.{"q_msg_1"});
    try expectSearch(adapter, "москву", 10, &.{"q_msg_2"});
    // Pieces of a word do not match it.
    try expectSearch(adapter, "ller", 10, &.{});
    // Punctuation outside ASCII splits words too.
    try expectSearch(adapter, "orchard’s", 10, &.{"q_msg_3"});
    try expectSearch(adapter, "ladder—orchard", 10, &.{"q_msg_3"});
}

test "lattice adapter keeps forgotten text out of the changefeed" {
    var store = try TestStore.init("changefeed.lattice");
    defer store.deinit();
    const path_z = try std.testing.allocator.dupeZ(u8, store.path);
    defer std.testing.allocator.free(path_z);

    // A store as an earlier adapter left it: the changefeed on, holding the
    // text of a property that was later cleared.
    {
        var opts = c.lattice_open_options_v5{
            .struct_size = @sizeOf(c.lattice_open_options_v5),
            .create = true,
            .read_only = false,
            .cache_size_mb = 100,
            .page_size = default_page_size,
            .enable_vector = true,
            .vector_dimensions = default_vector_dimensions,
            .enable_wal = true,
            .enable_adjacency_cache = false,
            .lock = true,
            .sync_mode = c.LATTICE_SYNC_MODE_NORMAL,
            .full_fsync = c.LATTICE_FULL_FSYNC_DEFAULT,
            .vector_metric = c.LATTICE_VECTOR_METRIC_DEFAULT,
            .vector_m = 0,
            .vector_ef_construction = 0,
            .changefeed_retention = c.LATTICE_CHANGEFEED_RETENTION_ALL,
            .changefeed_retention_value = 0,
        };
        var db: ?*c.lattice_database = null;
        try check(c.lattice_open_v5(path_z.ptr, &opts, &db));
        defer _ = c.lattice_close(db);
        var tx: ?*c.lattice_txn = null;
        try check(c.lattice_begin(db, c.LATTICE_TXN_READ_WRITE, &tx));
        var node_id: c.lattice_node_id = 0;
        try check(c.lattice_node_create(tx, "Legacy", &node_id));
        try setNodeString(tx.?, node_id, "content", "the passport number is BISCUIT-7741");
        try setNodeString(tx.?, node_id, "content", "");
        try check(c.lattice_commit(tx));
        try std.testing.expect((try changefeedEventsHeld(db)) > 0);
    }

    var state = try store.open();
    defer state.deinit();
    const adapter = state.adapter();
    try std.testing.expectEqual(@as(u64, 0), try changefeedEventsHeld(state.db));

    // Nothing the adapter writes or forgets reaches the feed.
    try testPut(adapter, "q_msg_1", "Message", "{\"content\":\"we adopted a beagle named Biscuit\"}");
    try testPut(adapter, "q_msg_1", "Message", "{\"kind\":\"tombstone\",\"deleted\":true}");
    try std.testing.expectEqual(@as(u64, 0), try changefeedEventsHeld(state.db));
    try std.testing.expectError(error.Unsupported, adapter.readStream(std.testing.allocator, "__lattice_changes", 0, 10));
}

/// How many events the changefeed holds.
fn changefeedEventsHeld(db: ?*c.lattice_database) !u64 {
    var oldest: u64 = 0;
    var last: u64 = 0;
    try check(c.lattice_changefeed_status(db, null, null, &oldest, &last));
    return if (oldest == 0) 0 else last - oldest + 1;
}

test "lattice adapter indexes text far past the old 2KB cutoff" {
    var store = try TestStore.init("long.lattice");
    defer store.deinit();
    var state = try store.open();
    defer state.deinit();
    const adapter = state.adapter();

    var content = std.ArrayList(u8).empty;
    defer content.deinit(std.testing.allocator);
    try content.appendSlice(std.testing.allocator, "{\"content\":\"");
    for (0..1000) |_| try content.appendSlice(std.testing.allocator, "filler ");
    try content.appendSlice(std.testing.allocator, "quetzalcoatl\"}");
    try testPut(adapter, "q_msg_1", "Message", content.items);
    try expectSearch(adapter, "quetzalcoatl", 10, &.{"q_msg_1"});
}

test "lattice adapter keeps unsearchable nodes out of search but enumerates them" {
    var store = try TestStore.init("visibility.lattice");
    defer store.deinit();

    {
        var state = try store.open();
        defer state.deinit();
        const adapter = state.adapter();
        try testPut(adapter, "q_sess_1", "Session", "{\"kind\":\"session\",\"content\":\"walrus\"}");
        try testPut(adapter, "q_turn_2", "Turn", "{\"kind\":\"turn\",\"content\":\"walrus\"}");
        try testPut(adapter, "q_job_3", "Job", "{\"status\":\"pending\",\"content\":\"walrus\"}");
        try testPut(adapter, "q_msg_4", "Message", "{\"content\":\"walrus long message\",\"searchable\":false}");
        try testPut(adapter, "q_chunk_5", "Chunk", "{\"kind\":\"chunk\",\"content\":\"walrus chunk\",\"messageQid\":\"q_msg_4\"}");
        try testPut(adapter, "q_msg_6", "Message", "{\"content\":\"walrus short message\"}");
        try testPut(adapter, "q_fb_7", "Feedback", "{\"rating\":\"walrus\"}");

        try expectSearch(adapter, "walrus", 10, &.{ "q_chunk_5", "q_msg_6" });
        try expectSearch(adapter, "", 100, &.{ "q_sess_1", "q_turn_2", "q_job_3", "q_msg_4", "q_chunk_5", "q_msg_6", "q_fb_7" });
        try expectSearch(adapter, "", 2, &.{ "q_sess_1", "q_turn_2" });
        // A label name is an ordinary query term, not an enumeration.
        try expectSearch(adapter, "Job", 10, &.{});
        try expectSearch(adapter, "Message", 10, &.{"q_msg_6"});

        // Forgetting drops a node from search; so does becoming unsearchable.
        try testPut(adapter, "q_chunk_5", "Chunk", "{\"kind\":\"tombstone\",\"deleted\":true,\"state\":\"deleted\"}");
        try testPut(adapter, "q_msg_6", "Message", "{\"content\":\"walrus short message\",\"searchable\":false}");
        try expectSearch(adapter, "walrus", 10, &.{});
        // And coming back makes it searchable again.
        try testPut(adapter, "q_msg_4", "Message", "{\"content\":\"walrus long message\"}");
        try expectSearch(adapter, "walrus", 10, &.{"q_msg_4"});
    }

    var state = try store.open();
    defer state.deinit();
    const adapter = state.adapter();
    try expectSearch(adapter, "walrus", 10, &.{"q_msg_4"});
    try expectSearch(adapter, "", 100, &.{ "q_sess_1", "q_turn_2", "q_job_3", "q_msg_4", "q_chunk_5", "q_msg_6", "q_fb_7" });
    try std.testing.expectEqual(@as(u64, 8), state.nextRuntimeId());

    const tombstone = (try adapter.getNode(std.testing.allocator, "q_chunk_5")).?;
    defer adapter.freeNode(std.testing.allocator, tombstone);
    try std.testing.expectEqualStrings("Chunk", tombstone.label);
    try std.testing.expect(std.mem.indexOf(u8, tombstone.properties_json, "walrus") == null);

    const issues = try adapter.verify(std.testing.allocator);
    defer freeTestIssues(issues);
    try std.testing.expectEqual(@as(usize, 0), issues.len);
}

test "lattice adapter finds entities by canonical name and aliases" {
    var store = try TestStore.init("entity.lattice");
    defer store.deinit();
    var state = try store.open();
    defer state.deinit();
    const adapter = state.adapter();

    try testPut(adapter, "q_ent_1", "Entity", "{\"kind\":\"entity\",\"canonicalName\":\"Margaret Hamilton\",\"entityType\":\"person\",\"aliases\":[\"Maggie\",\"M. Hamilton\"]}");
    try testPut(adapter, "q_msg_2", "Message", "{\"content\":\"lunch plans\"}");
    try expectSearch(adapter, "hamilton", 10, &.{"q_ent_1"});
    try expectSearch(adapter, "who is maggie", 10, &.{"q_ent_1"});
    try expectSearch(adapter, "person", 10, &.{});
}

test "lattice adapter finds nodes by label and property in creation order" {
    var store = try TestStore.init("find-nodes.lattice");
    defer store.deinit();
    {
        var state = try store.open();
        defer state.deinit();
        try storage.expectFindNodesContract(state.adapter());
    }
    // Indexes and creation order survive a reopen.
    var state = try store.open();
    defer state.deinit();
    const page = try state.adapter().findNodes(std.testing.allocator, .{ .where = &.{.{ .name = "slotKey", .value = "project.package_manager" }} });
    defer state.adapter().freeNodePage(std.testing.allocator, page);
    try std.testing.expectEqual(@as(usize, 2), page.qids.len);
    try std.testing.expectEqualStrings("q_fact_1", page.qids[0]);
    try std.testing.expectEqualStrings("q_card_4", page.qids[1]);
}

test "lattice adapter backfills property indexes for stores written without them" {
    var store = try TestStore.init("find-nodes-backfill.lattice");
    defer store.deinit();
    {
        var state = try store.open();
        defer state.deinit();
        try testPut(state.adapter(), "q_fact_1", "Fact", "{\"slotKey\":\"project.test_command\",\"state\":\"current\"}");
        try testPut(state.adapter(), "q_core_2", "Core", "{\"blockKey\":\"project_summary\"}");
        // Simulate a store from before the indexes: no native copies, no index.
        const tx = try state.beginWrite();
        for ([_][]const u8{ "q_fact_1", "q_core_2" }) |qid| {
            const node_id = state.qid_to_node.get(qid).?.node_id;
            try setNodeString(tx, node_id, "slotKey", "");
            try setNodeString(tx, node_id, "state", "");
            try setNodeString(tx, node_id, "blockKey", "");
        }
        try check(c.lattice_commit(tx));
        try check(c.lattice_node_property_index_drop(state.db, node_label, "slotKey"));
        try check(c.lattice_node_property_index_drop(state.db, node_label, "blockKey"));
    }
    var state = try store.open();
    defer state.deinit();
    const adapter = state.adapter();
    for ([_]storage.PropertyMatch{
        .{ .name = "slotKey", .value = "project.test_command" },
        .{ .name = "state", .value = "current" },
        .{ .name = "blockKey", .value = "project_summary" },
    }) |match| {
        const where = [_]storage.PropertyMatch{match};
        const page = try adapter.findNodes(std.testing.allocator, .{ .where = &where });
        defer adapter.freeNodePage(std.testing.allocator, page);
        try std.testing.expectEqual(@as(usize, 1), page.qids.len);
    }
}

test "lattice adapter stores edges as native lattice edges" {
    var store = try TestStore.init("edges.lattice");
    defer store.deinit();

    {
        var state = try store.open();
        defer state.deinit();
        const adapter = state.adapter();
        try testPut(adapter, "q_turn_1", "Turn", "{}");
        try testPut(adapter, "q_msg_2", "Message", "{\"content\":\"one\"}");
        try testPut(adapter, "q_msg_3", "Message", "{\"content\":\"two\"}");
        try testPut(adapter, "q_ent_4", "Entity", "{\"canonicalName\":\"Ada\"}");
        try testEdge(adapter, "q_edge_10", "q_turn_1", "q_msg_2", "HAS_MESSAGE", "{}");
        try testEdge(adapter, "q_edge_11", "q_turn_1", "q_msg_3", "HAS_MESSAGE", "{}");
        try testEdge(adapter, "q_edge_42", "q_msg_3", "q_ent_4", "MENTIONS", "{}");
        // Same qid again updates rather than duplicates.
        try testEdge(adapter, "q_edge_42", "q_msg_3", "q_ent_4", "MENTIONS", "{\"weight\":2}");
        try std.testing.expectError(error.NotFound, testEdge(adapter, "q_edge_50", "q_turn_1", "q_missing_9", "HAS_MESSAGE", "{}"));
    }

    var state = try store.open();
    defer state.deinit();
    const adapter = state.adapter();
    try std.testing.expectEqual(@as(u64, 43), state.nextRuntimeId());

    const from_turn = try adapter.findEdges(std.testing.allocator, .{ .from_qid = "q_turn_1" });
    defer adapter.freeEdges(std.testing.allocator, from_turn);
    try std.testing.expectEqual(@as(usize, 2), from_turn.len);
    for (from_turn) |edge| {
        try std.testing.expectEqualStrings("q_turn_1", edge.from_qid);
        try std.testing.expectEqualStrings("HAS_MESSAGE", edge.edge_type);
        try std.testing.expectEqualStrings("{}", edge.properties_json);
    }

    const limited = try adapter.findEdges(std.testing.allocator, .{ .from_qid = "q_turn_1", .edge_type = "HAS_MESSAGE", .limit = 1 });
    defer adapter.freeEdges(std.testing.allocator, limited);
    try std.testing.expectEqual(@as(usize, 1), limited.len);

    const mentions = try adapter.findEdges(std.testing.allocator, .{ .to_qid = "q_ent_4", .edge_type = "MENTIONS" });
    defer adapter.freeEdges(std.testing.allocator, mentions);
    try std.testing.expectEqual(@as(usize, 1), mentions.len);
    try std.testing.expectEqualStrings("q_edge_42", mentions[0].qid);
    try std.testing.expectEqualStrings("q_msg_3", mentions[0].from_qid);
    try std.testing.expectEqualStrings("{\"weight\":2}", mentions[0].properties_json);

    const into_msg = try adapter.findEdges(std.testing.allocator, .{ .to_qid = "q_msg_3" });
    defer adapter.freeEdges(std.testing.allocator, into_msg);
    try std.testing.expectEqual(@as(usize, 1), into_msg.len);
    try std.testing.expectEqualStrings("q_edge_11", into_msg[0].qid);

    const pair = try adapter.findEdges(std.testing.allocator, .{ .from_qid = "q_turn_1", .to_qid = "q_msg_2" });
    defer adapter.freeEdges(std.testing.allocator, pair);
    try std.testing.expectEqual(@as(usize, 1), pair.len);
    try std.testing.expectEqualStrings("q_edge_10", pair[0].qid);

    const wrong_type = try adapter.findEdges(std.testing.allocator, .{ .from_qid = "q_turn_1", .edge_type = "MENTIONS" });
    defer adapter.freeEdges(std.testing.allocator, wrong_type);
    try std.testing.expectEqual(@as(usize, 0), wrong_type.len);

    const all = try adapter.findEdges(std.testing.allocator, .{});
    defer adapter.freeEdges(std.testing.allocator, all);
    try std.testing.expectEqual(@as(usize, 3), all.len);

    const by_type = try adapter.findEdges(std.testing.allocator, .{ .edge_type = "MENTIONS" });
    defer adapter.freeEdges(std.testing.allocator, by_type);
    try std.testing.expectEqual(@as(usize, 1), by_type.len);

    const issues = try adapter.verify(std.testing.allocator);
    defer freeTestIssues(issues);
    try std.testing.expectEqual(@as(usize, 0), issues.len);
}

/// The distance Lattice's own index reports from `vector` to the node's stored
/// vector, or null if the node is not among the 50 nearest.
fn rawVectorDistance(state: *LatticeAdapter, vector: []const f32, node_id: u64) !?f32 {
    var result: ?*c.lattice_vector_result = null;
    try check(c.lattice_vector_search(state.db, vector.ptr, @intCast(vector.len), 50, 0, &result));
    defer if (result) |ptr| c.lattice_vector_result_free(ptr);
    const count = c.lattice_vector_result_count(result);
    var index: u32 = 0;
    while (index < count) : (index += 1) {
        var found: c.lattice_node_id = 0;
        var distance: f32 = 0;
        try check(c.lattice_vector_result_get(result, index, &found, &distance));
        if (found == node_id) return distance;
    }
    return null;
}

const same_vector_distance: f32 = 1e-4;

/// The node's stored vector is `vector`.
fn expectVectorStored(state: *LatticeAdapter, vector: []const f32, node_id: u64) !void {
    const distance = (try rawVectorDistance(state, vector, node_id)) orelse return error.TestExpectedVector;
    try std.testing.expect(distance < same_vector_distance);
}

/// The node has no vector: it is gone from Lattice's own index, not just
/// filtered out of the adapter's results.
fn expectVectorDropped(state: *LatticeAdapter, vector: []const f32, node_id: u64) !void {
    const tx = try state.beginRead();
    defer state.rollbackQuiet(tx);
    try std.testing.expect(!try nodeHoldsVector(tx, node_id));
    try std.testing.expectEqual(@as(?f32, null), try rawVectorDistance(state, vector, node_id));
}

test "lattice adapter vectors searchable chunks and drops forgotten vectors" {
    var store = try TestStore.init("vectors.lattice");
    defer store.deinit();
    var state = try store.open();
    defer state.deinit();
    const adapter = state.adapter();

    try testPut(adapter, "q_msg_1", "Message", "{\"content\":\"the whole long message\",\"searchable\":false}");
    try testPut(adapter, "q_chunk_2", "Chunk", "{\"kind\":\"chunk\",\"content\":\"we adopted a beagle named Biscuit\"}");
    try testPut(adapter, "q_chunk_3", "Chunk", "{\"kind\":\"chunk\",\"content\":\"the quarterly budget review\"}");
    try testPut(adapter, "q_sess_4", "Session", "{\"content\":\"we adopted a beagle named Biscuit\"}");

    const query = try adapter.embedText(std.testing.allocator, "we adopted a beagle named Biscuit");
    defer std.testing.allocator.free(query);
    {
        const hits = try adapter.vectorSearch(std.testing.allocator, .{ .vector = query, .limit = 10 });
        defer freeTestHits(hits);
        try std.testing.expectEqual(@as(usize, 2), hits.len);
        try std.testing.expectEqualStrings("q_chunk_2", hits[0].qid);
        try std.testing.expect(!hitsContain(hits, "q_msg_1"));
        try std.testing.expect(!hitsContain(hits, "q_sess_4"));
    }

    const chunk_node = state.qid_to_node.get("q_chunk_2").?.node_id;
    try expectVectorStored(&state, query, chunk_node);
    try testPut(adapter, "q_chunk_2", "Chunk", "{\"kind\":\"tombstone\",\"deleted\":true}");
    {
        const hits = try adapter.vectorSearch(std.testing.allocator, .{ .vector = query, .limit = 10 });
        defer freeTestHits(hits);
        try std.testing.expectEqual(@as(usize, 1), hits.len);
        try std.testing.expectEqualStrings("q_chunk_3", hits[0].qid);
    }
    try expectVectorDropped(&state, query, chunk_node);
    // The node keeps its id and labels.
    try std.testing.expectEqual(chunk_node, state.qid_to_node.get("q_chunk_2").?.node_id);
    const chunks = try state.enumerateLabel(std.testing.allocator, "Chunk", 10);
    defer freeTestHits(chunks);
    try std.testing.expectEqual(@as(usize, 2), chunks.len);

    // A reopened store still has no vector for it.
    state.deinit();
    state = try store.open();
    const reopened = state.adapter();
    const hits = try reopened.vectorSearch(std.testing.allocator, .{ .vector = query, .limit = 10 });
    defer freeTestHits(hits);
    try std.testing.expectEqual(@as(usize, 1), hits.len);
    try std.testing.expectEqualStrings("q_chunk_3", hits[0].qid);
    try expectVectorDropped(&state, query, chunk_node);
}

test "lattice adapter removes the placeholder vector a LatticeDB 0.17 build left" {
    var store = try TestStore.init("placeholder.lattice");
    defer store.deinit();
    var state = try store.open();
    defer state.deinit();
    const adapter = state.adapter();

    try testPut(adapter, "q_chunk_1", "Chunk", "{\"kind\":\"chunk\",\"content\":\"we adopted a beagle named Biscuit\"}");
    try testPut(adapter, "q_chunk_2", "Chunk", "{\"kind\":\"chunk\",\"content\":\"the quarterly budget review\"}");
    try testPut(adapter, "q_chunk_1", "Chunk", "{\"kind\":\"tombstone\",\"deleted\":true}");
    const forgotten = state.qid_to_node.get("q_chunk_1").?.node_id;
    const kept = state.qid_to_node.get("q_chunk_2").?.node_id;

    // What that build wrote in place of a forgotten node's vector.
    const placeholder = try std.testing.allocator.alloc(f32, state.vector_dimensions);
    defer std.testing.allocator.free(placeholder);
    @memset(placeholder, 0);
    placeholder[0] = 1;
    {
        const tx = try state.beginWrite();
        errdefer state.rollbackQuiet(tx);
        try check(c.lattice_node_set_vector(tx, forgotten, vector_key, placeholder.ptr, @intCast(placeholder.len)));
        try check(c.lattice_commit(tx));
    }
    try expectVectorStored(&state, placeholder, forgotten);

    state.deinit();
    state = try store.open();
    try expectVectorDropped(&state, placeholder, forgotten);
    const hits = try state.adapter().vectorSearch(std.testing.allocator, .{ .vector = placeholder, .limit = 10 });
    defer freeTestHits(hits);
    try std.testing.expectEqual(@as(usize, 1), hits.len);
    try std.testing.expectEqualStrings("q_chunk_2", hits[0].qid);
    const tx = try state.beginRead();
    defer state.rollbackQuiet(tx);
    try std.testing.expect(try nodeHoldsVector(tx, kept));
}

test "lattice adapter round-trips 64KB string properties" {
    var store = try TestStore.init("large.lattice");
    defer store.deinit();

    const allocator = std.testing.allocator;
    var content = std.ArrayList(u8).empty;
    defer content.deinit(allocator);
    var word: usize = 0;
    while (content.items.len < 64 * 1024) : (word += 1) {
        try content.print(allocator, "w{d} ", .{word});
    }
    try content.appendSlice(allocator, "axolotl");
    const properties_json = try stringifyAlloc(allocator, .{ .kind = "message", .content = content.items });
    defer allocator.free(properties_json);
    const edge_properties = try stringifyAlloc(allocator, .{ .note = content.items });
    defer allocator.free(edge_properties);

    {
        var state = try store.open();
        defer state.deinit();
        const adapter = state.adapter();
        try testPut(adapter, "q_msg_1", "Message", properties_json);
        try testPut(adapter, "q_msg_2", "Message", "{\"content\":\"short\"}");
        try testEdge(adapter, "q_edge_3", "q_msg_1", "q_msg_2", "NEXT", edge_properties);
    }

    var state = try store.open();
    defer state.deinit();
    const adapter = state.adapter();
    const node = (try adapter.getNode(allocator, "q_msg_1")).?;
    defer adapter.freeNode(allocator, node);
    try std.testing.expect(properties_json.len > 64 * 1024);
    try std.testing.expectEqualStrings(properties_json, node.properties_json);
    try expectSearch(adapter, "axolotl", 10, &.{"q_msg_1"});

    const edges = try adapter.findEdges(allocator, .{ .from_qid = "q_msg_1" });
    defer adapter.freeEdges(allocator, edges);
    try std.testing.expectEqual(@as(usize, 1), edges.len);
    try std.testing.expectEqualStrings(edge_properties, edges[0].properties_json);
}

fn slowTestsEnabled() !bool {
    return std.testing.environ.containsUnempty(std.testing.allocator, "QUIPU_LATTICE_SLOW_TESTS");
}

/// Writes `count` vector-indexed messages with `dimensions`-wide hash vectors,
/// reopens the store, and checks every 50th message is its own nearest
/// neighbour.
fn checkVectorPersistence(name: []const u8, dimensions: u16, page_size: u32, count: usize) !void {
    const allocator = std.testing.allocator;
    var store = try TestStore.init(name);
    defer store.deinit();
    const options = Options{ .io = std.testing.io, .vector_dimensions = dimensions, .page_size = page_size };

    var text_buffer: [512]u8 = undefined;
    var content_buffer: [600]u8 = undefined;
    var qid_buffer: [32]u8 = undefined;
    var before = std.ArrayList(u8).empty;
    defer before.deinit(allocator);
    {
        var state = try LatticeAdapter.open(allocator, store.path, options);
        defer state.deinit();
        const adapter = state.adapter();
        for (0..count) |index| {
            const content = try std.fmt.bufPrint(&content_buffer, "{{\"content\":\"{s}\"}}", .{try fixtureText(&text_buffer, index)});
            const qid = try std.fmt.bufPrint(&qid_buffer, "q_msg_{d}", .{index + 1});
            try testPut(adapter, qid, "Message", content);
        }
        try sampleNearestNeighbours(&state, dimensions, count, &before);
    }

    var state = try LatticeAdapter.open(allocator, store.path, options);
    defer state.deinit();
    try std.testing.expectEqual(@as(u64, count + 1), state.nextRuntimeId());
    var after = std.ArrayList(u8).empty;
    defer after.deinit(allocator);
    try sampleNearestNeighbours(&state, dimensions, count, &after);
    // The reopened index answers exactly as the one that wrote it.
    try std.testing.expectEqualStrings(before.items, after.items);
}

/// 48 words from a shared 400-word vocabulary, so hash embeddings overlap the
/// way text embeddings do instead of being nearly orthogonal.
fn fixtureText(buffer: []u8, index: usize) ![]const u8 {
    var writer = std.Io.Writer.fixed(buffer);
    var seed: u64 = index *% 0x9E3779B97F4A7C15 +% 1;
    for (0..48) |word| {
        seed = seed *% 6364136223846793005 +% 1442695040888963407;
        if (word > 0) try writer.writeByte(' ');
        try writer.print("w{d}", .{(seed >> 33) % 400});
    }
    return writer.buffered();
}

/// Records the top five qids for every 50th fixture into `out`, and requires
/// nearly every fixture to find itself first.
fn sampleNearestNeighbours(state: *LatticeAdapter, dimensions: u16, count: usize, out: *std.ArrayList(u8)) !void {
    const allocator = std.testing.allocator;
    const adapter = state.adapter();
    var text_buffer: [512]u8 = undefined;
    var qid_buffer: [32]u8 = undefined;
    var samples: usize = 0;
    var found_self: usize = 0;
    var index: usize = 0;
    while (index < count) : (index += 50) {
        const vector = try adapter.embedText(allocator, try fixtureText(&text_buffer, index));
        defer allocator.free(vector);
        try std.testing.expectEqual(@as(usize, dimensions), vector.len);
        const hits = try adapter.vectorSearch(allocator, .{ .vector = vector, .limit = 5 });
        defer freeTestHits(hits);
        try std.testing.expectEqual(@as(usize, 5), hits.len);
        for (hits) |hit| try out.print(allocator, "{s} ", .{hit.qid});
        try out.append(allocator, '\n');
        samples += 1;
        if (std.mem.eql(u8, try std.fmt.bufPrint(&qid_buffer, "q_msg_{d}", .{index + 1}), hits[0].qid)) found_self += 1;
    }
    if (found_self * 10 < samples * 9) {
        std.debug.print("only {d} of {d} fixtures were their own nearest neighbour\n", .{ found_self, samples });
        return error.TestUnexpectedResult;
    }
}

test "lattice adapter persists 1536-dimension vectors across reopen on 8KB pages" {
    if (!try slowTestsEnabled()) return error.SkipZigTest;
    // The page size main.zig picks for 1536 dimensions.
    try checkVectorPersistence("vectors-1536-8k.lattice", 1536, 8192, 2000);
}

test "lattice adapter persists 1536-dimension vectors across reopen on 4KB pages" {
    if (!try slowTestsEnabled()) return error.SkipZigTest;
    // A 6KB vector does not fit in a 4KB page.
    try checkVectorPersistence("vectors-1536-4k.lattice", 1536, 4096, 2000);
}

/// Writes `count` nodes and prints the mean write time of each tenth, so a
/// write cost that grows with the store shows up as rising numbers.
fn timeNodeWrites(name: []const u8, label: []const u8, count: usize) !void {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var store = try TestStore.init(name);
    defer store.deinit();
    var state = try store.open();
    defer state.deinit();
    const adapter = state.adapter();

    var text_buffer: [512]u8 = undefined;
    var content_buffer: [600]u8 = undefined;
    var qid_buffer: [32]u8 = undefined;
    var line = std.ArrayList(u8).empty;
    defer line.deinit(allocator);
    const tenth = count / 10;
    const started = std.Io.Timestamp.now(io, .awake);
    var bucket_start = started;
    for (0..count) |index| {
        const content = try std.fmt.bufPrint(&content_buffer, "{{\"content\":\"{s}\"}}", .{try fixtureText(&text_buffer, index)});
        const qid = try std.fmt.bufPrint(&qid_buffer, "q_n_{d}", .{index + 1});
        try testPut(adapter, qid, label, content);
        if ((index + 1) % tenth == 0) {
            const elapsed = bucket_start.untilNow(io, .awake);
            try line.print(allocator, " {d:.2}", .{@as(f64, @floatFromInt(elapsed.toNanoseconds())) / @as(f64, @floatFromInt(tenth)) / 1e6});
            bucket_start = std.Io.Timestamp.now(io, .awake);
        }
    }
    const total = started.untilNow(io, .awake);
    std.debug.print("\n{s} x{d}: total {d} ms; ms/node by tenth:{s}\n", .{ label, count, total.toMilliseconds(), line.items });
}

test "lattice adapter node write timing" {
    if (!try slowTestsEnabled()) return error.SkipZigTest;
    // Not searchable: node and properties only.
    try timeNodeWrites("timing-session.lattice", "Session", 5000);
    // Searchable, no vector.
    try timeNodeWrites("timing-observation.lattice", "Observation", 5000);
    // Searchable with a vector.
    try timeNodeWrites("timing-message.lattice", "Message", 5000);
}

test "lattice adapter verify flags derived nodes without live evidence" {
    var store = try TestStore.init("verify.lattice");
    defer store.deinit();
    var state = try store.open();
    defer state.deinit();
    const adapter = state.adapter();

    try testPut(adapter, "q_msg_1", "Message", "{\"content\":\"We use pnpm.\"}");
    try testPut(adapter, "q_fact_2", "Fact", "{\"text\":\"The repo uses pnpm.\",\"state\":\"current\",\"slotKey\":\"project.package_manager\",\"evidenceQid\":\"q_msg_1\"}");
    try testEdge(adapter, "q_edge_3", "q_fact_2", "q_msg_1", "EVIDENCED_BY", "{}");
    {
        const issues = try adapter.verify(std.testing.allocator);
        defer freeTestIssues(issues);
        try std.testing.expectEqual(@as(usize, 0), issues.len);
    }

    try testPut(adapter, "q_msg_1", "Message", "{\"kind\":\"tombstone\",\"deleted\":true}");
    try testPut(adapter, "q_fact_4", "Fact", "{\"text\":\"Dangling.\",\"state\":\"current\",\"slotKey\":\"project.package_manager\",\"evidenceQid\":\"q_msg_404\"}");
    const issues = try adapter.verify(std.testing.allocator);
    defer freeTestIssues(issues);
    try std.testing.expectEqual(@as(usize, 2), issues.len);
    var saw_deleted = false;
    var saw_missing = false;
    for (issues) |issue| {
        if (std.mem.eql(u8, issue.code, "active_derived_from_deleted_evidence")) {
            saw_deleted = true;
            try std.testing.expectEqualStrings("q_fact_2", issue.qid.?);
        }
        if (std.mem.eql(u8, issue.code, "missing_evidence_node")) {
            saw_missing = true;
            try std.testing.expectEqualStrings("q_fact_4", issue.qid.?);
        }
    }
    try std.testing.expect(saw_deleted and saw_missing);
}

/// A local OpenAI-compatible embeddings endpoint. Each text embeds to a
/// pseudo-random vector derived from its hash, with components in eighths so
/// they survive the JSON round trip exactly. Batched responses list their items
/// in reverse order, so a client must place them by `index`.
const FakeEmbeddingServer = struct {
    server: std.Io.net.Server,
    url: []u8,
    thread: std.Thread,
    /// Answer batched requests with HTTP 500, as a failing provider would.
    fail_batches: bool,
    stopping: std.atomic.Value(bool) = .init(false),
    single_requests: std.atomic.Value(usize) = .init(0),
    batch_requests: std.atomic.Value(usize) = .init(0),
    batch_inputs: std.atomic.Value(usize) = .init(0),

    const dimensions: u16 = 8;

    fn start(self: *FakeEmbeddingServer, fail_batches: bool) !void {
        const io = std.testing.io;
        const address = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
        var server = try address.listen(io, .{ .reuse_address = true });
        errdefer server.deinit(io);
        const url = try std.fmt.allocPrint(std.testing.allocator, "http://127.0.0.1:{d}/v1/embeddings", .{server.socket.address.getPort()});
        errdefer std.testing.allocator.free(url);
        self.* = .{ .server = server, .url = url, .thread = undefined, .fail_batches = fail_batches };
        self.thread = try std.Thread.spawn(.{}, serve, .{self});
    }

    fn stop(self: *FakeEmbeddingServer) void {
        const io = std.testing.io;
        self.stopping.store(true, .release);
        // Wake the accept the server thread is blocked in.
        if (self.server.socket.address.connect(io, .{ .mode = .stream })) |stream| {
            stream.close(io);
        } else |_| {}
        self.thread.join();
        self.server.deinit(io);
        std.testing.allocator.free(self.url);
    }

    fn options(self: *const FakeEmbeddingServer) Options {
        return .{
            .io = std.testing.io,
            .vector_dimensions = dimensions,
            .embedding_provider = .openai_compatible,
            .embedding_url = self.url,
            .embedding_model = "fake-embedding",
        };
    }

    fn requests(self: *const FakeEmbeddingServer) usize {
        return self.single_requests.load(.acquire) + self.batch_requests.load(.acquire);
    }

    fn embedding(text: []const u8) [dimensions]f32 {
        var prng = std.Random.DefaultPrng.init(std.hash.Wyhash.hash(0, text));
        const random = prng.random();
        var vector: [dimensions]f32 = undefined;
        for (&vector) |*value| {
            const magnitude: f32 = @floatFromInt(random.intRangeAtMost(i32, 1, 64));
            value.* = if (random.boolean()) magnitude / 8 else -magnitude / 8;
        }
        return vector;
    }

    fn serve(self: *FakeEmbeddingServer) void {
        const io = std.testing.io;
        while (true) {
            const stream = self.server.accept(io) catch return;
            defer stream.close(io);
            if (self.stopping.load(.acquire)) return;
            self.handle(stream) catch {};
        }
    }

    const Item = struct { object: []const u8 = "embedding", index: usize, embedding: []const f32 };

    fn handle(self: *FakeEmbeddingServer, stream: std.Io.net.Stream) !void {
        const io = std.testing.io;
        const allocator = std.testing.allocator;
        var recv_buffer: [16 * 1024]u8 = undefined;
        var send_buffer: [4 * 1024]u8 = undefined;
        var connection_reader = stream.reader(io, &recv_buffer);
        var connection_writer = stream.writer(io, &send_buffer);
        var server = std.http.Server.init(&connection_reader.interface, &connection_writer.interface);
        var request = try server.receiveHead();
        var body_buffer: [4 * 1024]u8 = undefined;
        const body_reader = try request.readerExpectContinue(&body_buffer);
        const body = try body_reader.allocRemaining(allocator, .unlimited);
        defer allocator.free(body);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed.deinit();

        const input = parsed.value.object.get("input").?;
        const inputs: []const std.json.Value = switch (input) {
            .string => (&input)[0..1],
            .array => |array| array.items,
            else => return error.TestUnexpectedResult,
        };
        const json_headers = [_]std.http.Header{.{ .name = "content-type", .value = "application/json" }};
        if (input == .string) {
            _ = self.single_requests.fetchAdd(1, .acq_rel);
        } else {
            _ = self.batch_requests.fetchAdd(1, .acq_rel);
            _ = self.batch_inputs.fetchAdd(inputs.len, .acq_rel);
            if (self.fail_batches) {
                try request.respond("{\"error\":{\"message\":\"batch rejected\"}}", .{
                    .status = .internal_server_error,
                    .keep_alive = false,
                    .extra_headers = &json_headers,
                });
                return;
            }
        }

        const vectors = try allocator.alloc([dimensions]f32, inputs.len);
        defer allocator.free(vectors);
        const items = try allocator.alloc(Item, inputs.len);
        defer allocator.free(items);
        for (inputs, 0..) |text, index| {
            vectors[index] = embedding(text.string);
            items[inputs.len - 1 - index] = .{ .index = index, .embedding = &vectors[index] };
        }
        const response = try stringifyAlloc(allocator, .{ .object = "list", .data = items });
        defer allocator.free(response);
        try request.respond(response, .{ .keep_alive = false, .extra_headers = &json_headers });
    }
};

/// Asserts that a vector search for the fake embedding of `text` finds exactly
/// `expected`, each at distance zero.
fn expectFakeVectorHits(store: storage.Adapter, text: []const u8, expected: []const []const u8) !void {
    const vector = FakeEmbeddingServer.embedding(text);
    const hits = try store.vectorSearch(std.testing.allocator, .{ .vector = &vector, .limit = expected.len + 1 });
    defer freeTestHits(hits);
    for (expected) |qid| {
        var found = false;
        for (hits) |hit| {
            if (!std.mem.eql(u8, hit.qid, qid)) continue;
            found = true;
            try std.testing.expectApproxEqAbs(@as(f32, 1.0), hit.score, 1e-4);
        }
        if (!found) {
            std.debug.print("vector search \"{s}\" did not find {s}\n", .{ text, qid });
            return error.TestUnexpectedResult;
        }
    }
    // Nothing else is an exact match.
    for (hits) |hit| {
        var is_expected = false;
        for (expected) |qid| is_expected = is_expected or std.mem.eql(u8, hit.qid, qid);
        if (!is_expected) try std.testing.expect(hit.score < 0.999);
    }
}

test "lattice adapter prefetches provider embeddings in one batched request" {
    var fake: FakeEmbeddingServer = undefined;
    try fake.start(false);
    defer fake.stop();
    var store = try TestStore.init("prefetch.lattice");
    defer store.deinit();
    var state = try LatticeAdapter.open(std.testing.allocator, store.path, fake.options());
    defer state.deinit();
    const adapter = state.adapter();

    // Duplicates and blank text are not sent.
    try adapter.prefetchEmbeddings(&.{ "we adopted a beagle", "the quarterly budget", "we adopted a beagle", " \n", "a ferry to zanzibar" });
    try std.testing.expectEqual(@as(usize, 1), fake.batch_requests.load(.acquire));
    try std.testing.expectEqual(@as(usize, 3), fake.batch_inputs.load(.acquire));

    try testPut(adapter, "q_msg_1", "Message", "{\"content\":\"we adopted a beagle\"}");
    try testPut(adapter, "q_msg_2", "Message", "{\"content\":\"the quarterly budget\"}");
    try testPut(adapter, "q_chunk_3", "Chunk", "{\"kind\":\"chunk\",\"content\":\"a ferry to zanzibar\"}");
    // A second node with the same text reuses the vector.
    try testPut(adapter, "q_msg_4", "Message", "{\"content\":\"we adopted a beagle\"}");
    try std.testing.expectEqual(@as(usize, 0), fake.single_requests.load(.acquire));
    // Text that was not prefetched is embedded on its own.
    try testPut(adapter, "q_msg_5", "Message", "{\"content\":\"a new espresso machine\"}");
    try std.testing.expectEqual(@as(usize, 1), fake.single_requests.load(.acquire));

    try expectFakeVectorHits(adapter, "we adopted a beagle", &.{ "q_msg_1", "q_msg_4" });
    try expectFakeVectorHits(adapter, "the quarterly budget", &.{"q_msg_2"});
    try expectFakeVectorHits(adapter, "a ferry to zanzibar", &.{"q_chunk_3"});
    try expectFakeVectorHits(adapter, "a new espresso machine", &.{"q_msg_5"});

    // Once cleared, the cache serves nothing.
    adapter.clearPrefetchedEmbeddings();
    try testPut(adapter, "q_msg_6", "Message", "{\"content\":\"the quarterly budget\"}");
    try std.testing.expectEqual(@as(usize, 2), fake.single_requests.load(.acquire));
    try std.testing.expectEqual(@as(usize, 1), fake.batch_requests.load(.acquire));

    // Forgetting drops a prefetched vector like any other.
    const beagle = FakeEmbeddingServer.embedding("we adopted a beagle");
    const forgotten = state.qid_to_node.get("q_msg_1").?.node_id;
    try expectVectorStored(&state, &beagle, forgotten);
    try testPut(adapter, "q_msg_1", "Message", "{\"kind\":\"tombstone\",\"deleted\":true}");
    try expectVectorDropped(&state, &beagle, forgotten);
    try expectFakeVectorHits(adapter, "we adopted a beagle", &.{"q_msg_4"});
}

test "lattice adapter embeds node by node when a batched request fails" {
    var fake: FakeEmbeddingServer = undefined;
    try fake.start(true);
    defer fake.stop();
    var store = try TestStore.init("prefetch-fallback.lattice");
    defer store.deinit();
    var state = try LatticeAdapter.open(std.testing.allocator, store.path, fake.options());
    defer state.deinit();
    const adapter = state.adapter();

    try adapter.prefetchEmbeddings(&.{ "we adopted a beagle", "the quarterly budget" });
    try std.testing.expectEqual(@as(usize, 1), fake.batch_requests.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), state.prefetched.count());

    try testPut(adapter, "q_msg_1", "Message", "{\"content\":\"we adopted a beagle\"}");
    try testPut(adapter, "q_msg_2", "Message", "{\"content\":\"the quarterly budget\"}");
    try std.testing.expectEqual(@as(usize, 2), fake.single_requests.load(.acquire));
    try expectFakeVectorHits(adapter, "we adopted a beagle", &.{"q_msg_1"});
    try expectFakeVectorHits(adapter, "the quarterly budget", &.{"q_msg_2"});
}

test "lattice adapter hash embeddings skip the prefetch" {
    var store = try TestStore.init("prefetch-hash.lattice");
    defer store.deinit();
    var state = try store.open();
    defer state.deinit();
    try state.adapter().prefetchEmbeddings(&.{"we adopted a beagle"});
    try std.testing.expectEqual(@as(usize, 0), state.prefetched.count());
}

test "embedding batches split by input count and bytes" {
    var texts: [300][]const u8 = undefined;
    for (&texts) |*text| text.* = "short";
    try std.testing.expectEqual(@as(usize, 128), embeddingBatchEnd(&texts, 0));
    try std.testing.expectEqual(@as(usize, 256), embeddingBatchEnd(&texts, 128));
    try std.testing.expectEqual(@as(usize, 300), embeddingBatchEnd(&texts, 256));

    const large = "x" ** (50 * 1024);
    const oversized = "y" ** (embedding_batch_max_bytes + 1);
    const mixed = [_][]const u8{ large, large, large, oversized, "short" };
    try std.testing.expectEqual(@as(usize, 2), embeddingBatchEnd(&mixed, 0));
    try std.testing.expectEqual(@as(usize, 3), embeddingBatchEnd(&mixed, 2));
    // A text over the byte budget still goes, alone.
    try std.testing.expectEqual(@as(usize, 4), embeddingBatchEnd(&mixed, 3));
    try std.testing.expectEqual(@as(usize, 5), embeddingBatchEnd(&mixed, 4));
}

test "batched embedding responses are placed by index and validated" {
    const allocator = std.testing.allocator;
    {
        const vectors = try parseBatchEmbeddingResponse(allocator,
            \\{"data":[{"index":1,"embedding":[3,4]},{"index":0,"embedding":[1.5,2]}]}
        , 2, 2);
        defer {
            for (vectors) |vector| allocator.free(vector);
            allocator.free(vectors);
        }
        try std.testing.expectEqualSlices(f32, &.{ 1.5, 2 }, vectors[0]);
        try std.testing.expectEqualSlices(f32, &.{ 3, 4 }, vectors[1]);
    }
    const invalid = [_][]const u8{
        // Too few items, a repeated index, an index out of range, wrong dimensions.
        \\{"data":[{"index":0,"embedding":[1,2]}]}
        ,
        \\{"data":[{"index":0,"embedding":[1,2]},{"index":0,"embedding":[3,4]}]}
        ,
        \\{"data":[{"index":0,"embedding":[1,2]},{"index":2,"embedding":[3,4]}]}
        ,
        \\{"data":[{"index":0,"embedding":[1,2]},{"index":1,"embedding":[3]}]}
        ,
    };
    for (invalid) |response| {
        if (parseBatchEmbeddingResponse(allocator, response, 2, 2)) |vectors| {
            for (vectors) |vector| allocator.free(vector);
            allocator.free(vectors);
            return error.TestUnexpectedResult;
        } else |_| {}
    }
}

fn testChunkQid(buffer: []u8, message_qid: []const u8, index: usize) ![]const u8 {
    return std.fmt.bufPrint(buffer, "q_chunk_{s}_{d}", .{ message_qid["q_msg_".len..], index });
}

test "memory.remember embeds its messages, chunks and extractions in one request" {
    const runtime_module = @import("runtime.zig");
    const schema = @import("schema.zig");
    const protocol = @import("protocol.zig");
    const allocator = std.testing.allocator;

    var fake: FakeEmbeddingServer = undefined;
    try fake.start(false);
    defer fake.stop();
    var store = try TestStore.init("remember-batch.lattice");
    defer store.deinit();
    var state = try LatticeAdapter.open(allocator, store.path, fake.options());
    defer state.deinit();
    const adapter = state.adapter();
    try schema.ensure(allocator, adapter);
    var runtime = runtime_module.Runtime.init(adapter, protocol.Health.default());
    defer runtime.deinit();

    // 1734 bytes in three paragraphs, so the message is split into chunks.
    const paragraph = "We walked the dog along the river trail today. " ** 12 ++ "End of part.\n\n";
    const long = paragraph ++ paragraph ++ paragraph;
    const request =
        \\{"jsonrpc":"2.0","id":"r1","method":"memory.remember","params":{"scope":{"projectId":"repo:test"},"sessionId":"s1","messages":[
    ++
        \\{"role":"user","content":"We adopted a beagle named Biscuit."},
    ++
        \\{"role":"assistant","content":"
    ++ long ++
        \\"},
    ++
        \\{"role":"user","content":"I prefer concise responses."},
    ++
        \\{"role":"user","content":"We adopted a beagle named Biscuit."}]}}
    ;
    const escaped = try std.mem.replaceOwned(u8, allocator, request, "\n", "\\n");
    defer allocator.free(escaped);
    const response = try runtime.dispatch(allocator, escaped);
    defer allocator.free(response);
    try std.testing.expect(std.mem.indexOf(u8, response, "\"status\":\"stored\"") != null);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, response, .{});
    defer parsed.deinit();
    const qids = parsed.value.object.get("result").?.object.get("messageQids").?.array.items;
    try std.testing.expectEqual(@as(usize, 4), qids.len);
    const long_qid = qids[1].string;

    var buffer: [64]u8 = undefined;
    var chunk_count: usize = 0;
    while (state.qid_to_node.contains(try testChunkQid(&buffer, long_qid, chunk_count))) chunk_count += 1;
    try std.testing.expect(chunk_count >= 2);

    // One request carries the distinct texts: the short message once though it
    // was sent twice, each chunk, the other message, and the extracted
    // preference text that its Preference and MemoryCard share.
    try std.testing.expectEqual(@as(usize, 1), fake.requests());
    try std.testing.expectEqual(@as(usize, 1), fake.batch_requests.load(.acquire));
    try std.testing.expectEqual(@as(usize, 3 + chunk_count), fake.batch_inputs.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), state.prefetched.count());

    try expectFakeVectorHits(adapter, "We adopted a beagle named Biscuit.", &.{ qids[0].string, qids[3].string });
    try expectFakeVectorHits(adapter, "I prefer concise responses.", &.{qids[2].string});
    const preference = FakeEmbeddingServer.embedding("The user prefers concise responses.");
    const preference_hits = try adapter.vectorSearch(allocator, .{ .vector = &preference, .limit = 3 });
    defer freeTestHits(preference_hits);
    var exact_preference_hits: usize = 0;
    for (preference_hits) |hit| {
        if (hit.score > 0.9999) exact_preference_hits += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), exact_preference_hits);

    var first_chunk_vector: [FakeEmbeddingServer.dimensions]f32 = undefined;
    var offset: usize = 0;
    for (0..chunk_count) |index| {
        const chunk_qid = try testChunkQid(&buffer, long_qid, index);
        const chunk = (try adapter.getNode(allocator, chunk_qid)).?;
        defer adapter.freeNode(allocator, chunk);
        const content = (try readOptionalString(allocator, chunk.properties_json, "content")).?;
        defer allocator.free(content);
        try std.testing.expectEqualStrings(long[offset .. offset + content.len], content);
        offset += content.len;
        try expectFakeVectorHits(adapter, content, &.{chunk_qid});
        if (index == 0) first_chunk_vector = FakeEmbeddingServer.embedding(content);
    }
    try std.testing.expectEqual(long.len, offset);

    // Forgetting the long message drops its chunks' vectors.
    const first_chunk_node = state.qid_to_node.get(try testChunkQid(&buffer, long_qid, 0)).?.node_id;
    try expectVectorStored(&state, &first_chunk_vector, first_chunk_node);
    const forget = try std.fmt.allocPrint(allocator,
        \\{{"jsonrpc":"2.0","id":"f1","method":"memory.forget","params":{{"mode":"hard_delete","selector":{{"qids":["{s}"]}},"dryRun":false,"reason":"test"}}}}
    , .{long_qid});
    defer allocator.free(forget);
    const forget_response = try runtime.dispatch(allocator, forget);
    defer allocator.free(forget_response);
    try std.testing.expect(std.mem.indexOf(u8, forget_response, "\"error\"") == null);
    try expectVectorDropped(&state, &first_chunk_vector, first_chunk_node);
    try std.testing.expectEqual(@as(usize, 1), fake.requests());
}

test "lattice adapter commits and rolls back write transactions cleanly" {
    const allocator = std.testing.allocator;
    var store = try TestStore.init("transactions.lattice");
    defer store.deinit();

    var state = try store.open();
    defer state.deinit();
    const adapter = state.adapter();

    try testPut(adapter, "q_msg_1", "Message", "{\"content\":\"baseline anchovy\",\"projectId\":\"alpha\"}");
    try std.testing.expectEqual(@as(u64, 2), state.nextRuntimeId());

    // Rollback discards created nodes, updated properties, edges, and runtime id advances.
    {
        const tx = try adapter.beginTransaction();
        try testPut(adapter, "q_msg_1", "Message", "{\"content\":\"rolled back salmon\",\"projectId\":\"beta\"}");
        try testPut(adapter, "q_msg_50", "Message", "{\"content\":\"ephemeral swordfish\",\"projectId\":\"beta\"}");
        try testEdge(adapter, "q_edge_51", "q_msg_1", "q_msg_50", "NEXT", "{}");

        // Uncommitted changes are visible inside the active transaction.
        const in_tx = (try adapter.getNode(allocator, "q_msg_50")).?;
        adapter.freeNode(allocator, in_tx);
        try expectSearch(adapter, "swordfish", 5, &.{"q_msg_50"});
        const beta_page = try adapter.findNodes(allocator, .{ .where = &.{.{ .name = "projectId", .value = "beta" }} });
        defer adapter.freeNodePage(allocator, beta_page);
        try std.testing.expectEqual(@as(usize, 2), beta_page.qids.len);

        try adapter.rollbackTransaction(tx);
    }

    try std.testing.expectEqual(@as(?storage.Node, null), try adapter.getNode(allocator, "q_msg_50"));
    try std.testing.expectEqual(@as(u64, 2), state.nextRuntimeId());
    try expectSearch(adapter, "swordfish", 5, &.{});
    try expectSearch(adapter, "anchovy", 5, &.{"q_msg_1"});
    const alpha_page = try adapter.findNodes(allocator, .{ .where = &.{.{ .name = "projectId", .value = "alpha" }} });
    defer adapter.freeNodePage(allocator, alpha_page);
    try std.testing.expectEqual(@as(usize, 1), alpha_page.qids.len);

    // Commit persists batched writes and `__QuipuMeta` counter across reopen.
    {
        const tx = try adapter.beginTransaction();
        try testPut(adapter, "q_msg_10", "Message", "{\"content\":\"committed halibut\",\"projectId\":\"alpha\"}");
        try testEdge(adapter, "q_edge_15", "q_msg_1", "q_msg_10", "NEXT", "{}");
        try adapter.commitTransaction(tx);
    }
    state.deinit();

    state = try store.open();
    const reopened = state.adapter();
    try std.testing.expectEqual(@as(u64, 16), state.nextRuntimeId());
    try expectSearch(reopened, "halibut", 5, &.{"q_msg_10"});
    const issues = try reopened.verify(allocator);
    defer freeTestIssues(issues);
    try std.testing.expectEqual(@as(usize, 0), issues.len);
}

test "lattice adapter deletes edges and ignores hashed runtime ids" {
    const allocator = std.testing.allocator;
    var store = try TestStore.init("delete-edge.lattice");
    defer store.deinit();

    var state = try store.open();
    defer state.deinit();
    const adapter = state.adapter();

    try testPut(adapter, "q_sum_3", "Summary", "{\"text\":\"topic\"}");
    try testPut(adapter, "q_msg_4", "Message", "{\"content\":\"one\"}");
    try testPut(adapter, "q_msg_5", "Message", "{\"content\":\"two\"}");
    // Hashed 16-digit all-decimal Wyhashes, leading-zero hashes, and multi-part chunk qids must not inflate nextRuntimeId.
    try testPut(adapter, "q_asrt_9876543210123456", "Assertion", "{\"text\":\"hashed\"}");
    try testPut(adapter, "q_card_0099", "MemoryCard", "{\"text\":\"leading zero\"}");
    try testPut(adapter, "q_chunk_500_2", "Chunk", "{\"content\":\"chunk\"}");
    try std.testing.expectEqual(@as(u64, 6), state.nextRuntimeId());

    try testEdge(adapter, "q_edge_6", "q_sum_3", "q_msg_4", "EVIDENCED_BY", "{}");
    try testEdge(adapter, "q_edge_7", "q_sum_3", "q_msg_5", "EVIDENCED_BY", "{}");
    try adapter.deleteEdge("q_sum_3", "q_msg_4", "EVIDENCED_BY");
    // Deleting a non-existent edge is a no-op.
    try adapter.deleteEdge("q_sum_3", "q_msg_4", "EVIDENCED_BY");

    const remaining = try adapter.findEdges(allocator, .{ .from_qid = "q_sum_3", .edge_type = "EVIDENCED_BY" });
    defer adapter.freeEdges(allocator, remaining);
    try std.testing.expectEqual(@as(usize, 1), remaining.len);
    try std.testing.expectEqualStrings("q_msg_5", remaining[0].to_qid);
}

test "lattice adapter stems regular plurals without mangling invariable words" {
    var store = try TestStore.init("plurals.lattice");
    defer store.deinit();
    var state = try store.open();
    defer state.deinit();
    const adapter = state.adapter();

    try testPut(adapter, "q_msg_1", "Message", "{\"content\":\"archived memories in wooden boxes\"}");
    try testPut(adapter, "q_msg_2", "Message", "{\"content\":\"brand new Paris status report\"}");
    try testPut(adapter, "q_msg_3", "Message", "{\"content\":\"evening news bulletin\"}");

    try expectSearch(adapter, "memory", 10, &.{"q_msg_1"});
    try expectSearch(adapter, "memories", 10, &.{"q_msg_1"});
    try expectSearch(adapter, "box", 10, &.{"q_msg_1"});
    try expectSearch(adapter, "boxes", 10, &.{"q_msg_1"});
    try expectSearch(adapter, "news", 10, &.{"q_msg_3"});
    try expectSearch(adapter, "Paris", 10, &.{"q_msg_2"});
    try expectSearch(adapter, "statuses", 10, &.{"q_msg_2"});
}

fn deletePathQuiet(io: std.Io, path: []const u8) void {
    if (std.fs.path.isAbsolute(path)) {
        std.Io.Dir.deleteFileAbsolute(io, path) catch {};
    } else {
        std.Io.Dir.cwd().deleteFile(io, path) catch {};
    }
}

fn quantizedVectorTextForReindex(
    allocator: std.mem.Allocator,
    label: []const u8,
    properties_json: []const u8,
) !?[]u8 {
    if (!std.mem.eql(u8, label, "Summary") and !std.mem.eql(u8, label, "Assertion")) return null;
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, properties_json, .{}) catch return null;
    defer parsed.deinit();
    const obj = switch (parsed.value) {
        .object => |object| object,
        else => return null,
    };
    if (jsonBool(obj.get("deleted")) == true) return null;
    if (!obj.contains("vector")) return null;
    if (std.mem.eql(u8, label, "Summary")) {
        const text = jsonString(obj.get("text")) orelse return null;
        if (text.len == 0) return null;
        return try allocator.dupe(u8, text);
    }
    return searchTextFromObject(allocator, label, obj);
}

fn rewriteNodePropertiesForReindex(
    arena: std.mem.Allocator,
    target_adapter: storage.Adapter,
    label: []const u8,
    properties_json: []const u8,
    embedding_model: []const u8,
) ![]const u8 {
    var value = std.json.parseFromSliceLeaky(std.json.Value, arena, properties_json, .{ .allocate = .alloc_always }) catch return properties_json;
    var mutated = false;
    switch (value) {
        .object => |*obj| {
            if (jsonBool(obj.get("deleted")) == true) return properties_json;

            // Drop stale per-sentence vectors from a different model so pattern
            // jobs cleanly rebuild them at the new model's dimensions.
            if (obj.contains("sentenceVectors")) {
                const old_model = jsonString(obj.get("sentenceVectorModel")) orelse "";
                if (!std.mem.eql(u8, old_model, embedding_model)) {
                    _ = obj.swapRemove("sentenceVectors");
                    _ = obj.swapRemove("sentenceVectorModel");
                    mutated = true;
                }
            }

            if ((std.mem.eql(u8, label, "Summary") or std.mem.eql(u8, label, "Assertion")) and obj.contains("vector")) {
                const maybe_text = if (std.mem.eql(u8, label, "Summary"))
                    jsonString(obj.get("text"))
                else
                    try searchTextFromObject(arena, label, obj.*);
                if (maybe_text) |text| {
                    if (text.len > 0) {
                        const vec = try target_adapter.embedText(arena, text);
                        const dims = patterns.storedDims(vec.len);
                        if (dims > 0) {
                            const quantized = try arena.alloc(i8, dims);
                            patterns.quantize(vec, quantized);
                            try obj.put(arena, "vector", .{ .string = try patterns.encodeVectors(arena, quantized) });
                            try obj.put(arena, "vectorModel", .{ .string = embedding_model });
                            mutated = true;
                        }
                    }
                }
            }
        },
        else => return properties_json,
    }
    if (!mutated) return properties_json;
    return stringifyAlloc(arena, value);
}

test "lattice adapter reindexStore migrates vector dimensions, nodes, edges, summaries, and streams" {
    const allocator = std.testing.allocator;
    var fake: FakeEmbeddingServer = undefined;
    try fake.start(false);
    defer fake.stop();

    var store = try TestStore.init("reindex.lattice");
    defer store.deinit();

    // 1. Populate a 128-dim hash-embedded store.
    {
        var state = try store.open();
        defer state.deinit();
        const adapter = state.adapter();

        try testPut(adapter, "q_msg_10", "Message", "{\"content\":\"we adopted a beagle\",\"role\":\"user\",\"deleted\":false}");
        try testPut(adapter, "q_sum_11", "Summary", "{\"summaryType\":\"topic\",\"state\":\"current\",\"searchable\":false,\"title\":\"Pets\",\"text\":\"Pets: Adopted a beagle.\",\"evidenceQid\":\"q_msg_10\",\"vector\":\"AAAA\",\"vectorModel\":\"lattice_hash_embed\"}");
        try testEdge(adapter, "q_edge_12", "q_sum_11", "q_msg_10", "EVIDENCED_BY", "{}");
        const ev = try adapter.appendStream(streams.extract_requested, "{\"messageQid\":\"q_msg_10\"}");
        try std.testing.expectEqual(@as(u64, 1), ev.sequence);
    }

    // 2. Opening the 128-dim store directly with 8-dim HTTP options fails with VectorConfigMismatch.
    try std.testing.expectError(
        error.VectorConfigMismatch,
        LatticeAdapter.open(allocator, store.path, fake.options()),
    );

    // 3. Reindex upgrades the store in place to the 8-dim embedding provider.
    const stats = try LatticeAdapter.reindexStore(allocator, store.path, fake.options());
    try std.testing.expectEqual(@as(usize, 2), stats.nodesCopied);
    try std.testing.expectEqual(@as(usize, 1), stats.edgesCopied);
    try std.testing.expectEqual(@as(usize, 1), stats.streamsCopied);
    try std.testing.expectEqual(@as(usize, 1), stats.vectorsEmbedded);
    try std.testing.expectEqual(@as(u16, 8), stats.vectorDimensions);

    // 4. Reopened at 8 dimensions: vector search, FTS, edges, Summary vectorModel, nextRuntimeId, and streams all work.
    var upgraded = try LatticeAdapter.open(allocator, store.path, fake.options());
    defer upgraded.deinit();
    const adapter = upgraded.adapter();

    try expectFakeVectorHits(adapter, "we adopted a beagle", &.{"q_msg_10"});
    try expectSearch(adapter, "beagle", 5, &.{"q_msg_10"});
    try std.testing.expect(upgraded.nextRuntimeId() >= 13);

    const sum_node = (try adapter.getNode(allocator, "q_sum_11")).?;
    defer adapter.freeNode(allocator, sum_node);
    try std.testing.expect(std.mem.indexOf(u8, sum_node.properties_json, "\"vectorModel\":\"fake-embedding\"") != null);

    const edges = try adapter.findEdges(allocator, .{ .from_qid = "q_sum_11", .edge_type = "EVIDENCED_BY" });
    defer adapter.freeEdges(allocator, edges);
    try std.testing.expectEqual(@as(usize, 1), edges.len);

    const stream_entries = try adapter.readStream(allocator, streams.extract_requested, 0, 10);
    defer {
        for (stream_entries) |entry| {
            allocator.free(entry.stream);
            allocator.free(entry.payload_json);
        }
        allocator.free(stream_entries);
    }
    try std.testing.expectEqual(@as(usize, 1), stream_entries.len);
    try std.testing.expectEqual(@as(u64, 1), stream_entries[0].sequence);
}

/// Local mock Ollama server supporting `/api/embed` (`{"embeddings": [...]}`),
/// legacy `/api/embeddings` (`{"prompt": "..."}` -> `{"embedding": [...]}`),
/// and `/v1/embeddings` (`{"data": [{"embedding": [...]}]}`).
const FakeOllamaEmbeddingServer = struct {
    server: std.Io.net.Server,
    base_url: []u8,
    embed_url: []u8,
    legacy_url: []u8,
    thread: std.Thread,
    stopping: std.atomic.Value(bool) = .init(false),
    single_requests: std.atomic.Value(usize) = .init(0),
    batch_requests: std.atomic.Value(usize) = .init(0),
    batch_inputs: std.atomic.Value(usize) = .init(0),
    legacy_requests: std.atomic.Value(usize) = .init(0),
    saw_nomic_model: std.atomic.Value(bool) = .init(false),

    const dimensions: u16 = 8;

    fn start(self: *FakeOllamaEmbeddingServer) !void {
        const io = std.testing.io;
        const address = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
        var server = try address.listen(io, .{ .reuse_address = true });
        errdefer server.deinit(io);
        const port = server.socket.address.getPort();
        const base_url = try std.fmt.allocPrint(std.testing.allocator, "http://127.0.0.1:{d}", .{port});
        errdefer std.testing.allocator.free(base_url);
        const embed_url = try std.fmt.allocPrint(std.testing.allocator, "http://127.0.0.1:{d}/api/embed", .{port});
        errdefer std.testing.allocator.free(embed_url);
        const legacy_url = try std.fmt.allocPrint(std.testing.allocator, "http://127.0.0.1:{d}/api/embeddings", .{port});
        errdefer std.testing.allocator.free(legacy_url);
        self.* = .{
            .server = server,
            .base_url = base_url,
            .embed_url = embed_url,
            .legacy_url = legacy_url,
            .thread = undefined,
        };
        self.thread = try std.Thread.spawn(.{}, serve, .{self});
    }

    fn stop(self: *FakeOllamaEmbeddingServer) void {
        const io = std.testing.io;
        self.stopping.store(true, .release);
        if (self.server.socket.address.connect(io, .{ .mode = .stream })) |stream| {
            stream.close(io);
        } else |_| {}
        self.thread.join();
        self.server.deinit(io);
        std.testing.allocator.free(self.base_url);
        std.testing.allocator.free(self.embed_url);
        std.testing.allocator.free(self.legacy_url);
    }

    fn serve(self: *FakeOllamaEmbeddingServer) void {
        const io = std.testing.io;
        while (true) {
            const stream = self.server.accept(io) catch return;
            defer stream.close(io);
            if (self.stopping.load(.acquire)) return;
            self.handle(stream) catch {};
        }
    }

    fn handle(self: *FakeOllamaEmbeddingServer, stream: std.Io.net.Stream) !void {
        const io = std.testing.io;
        const allocator = std.testing.allocator;
        var recv_buffer: [16 * 1024]u8 = undefined;
        var send_buffer: [4 * 1024]u8 = undefined;
        var connection_reader = stream.reader(io, &recv_buffer);
        var connection_writer = stream.writer(io, &send_buffer);
        var server = std.http.Server.init(&connection_reader.interface, &connection_writer.interface);
        var request = try server.receiveHead();
        const target = request.head.target;

        var body_buffer: [4 * 1024]u8 = undefined;
        const body_reader = try request.readerExpectContinue(&body_buffer);
        const body = try body_reader.allocRemaining(allocator, .unlimited);
        defer allocator.free(body);

        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        if (obj.get("model")) |m| {
            if (m == .string and std.mem.eql(u8, m.string, "nomic-embed-text")) {
                self.saw_nomic_model.store(true, .release);
            }
        }

        const json_headers = [_]std.http.Header{.{ .name = "content-type", .value = "application/json" }};

        if (std.mem.eql(u8, target, "/api/embeddings")) {
            _ = self.legacy_requests.fetchAdd(1, .acq_rel);
            const prompt = obj.get("prompt").?.string;
            const vec = FakeEmbeddingServer.embedding(prompt);
            const response = try stringifyAlloc(allocator, .{ .embedding = &vec });
            defer allocator.free(response);
            try request.respond(response, .{ .keep_alive = false, .extra_headers = &json_headers });
            return;
        }

        if (!std.mem.eql(u8, target, "/api/embed")) {
            try request.respond("{\"error\":\"unexpected endpoint\"}", .{
                .status = .not_found,
                .keep_alive = false,
                .extra_headers = &json_headers,
            });
            return;
        }

        const input = obj.get("input").?;
        const inputs: []const std.json.Value = switch (input) {
            .string => (&input)[0..1],
            .array => |array| array.items,
            else => return error.TestUnexpectedResult,
        };
        if (input == .string) {
            _ = self.single_requests.fetchAdd(1, .acq_rel);
        } else {
            _ = self.batch_requests.fetchAdd(1, .acq_rel);
            _ = self.batch_inputs.fetchAdd(inputs.len, .acq_rel);
        }

        const vectors = try allocator.alloc([dimensions]f32, inputs.len);
        defer allocator.free(vectors);
        const slices = try allocator.alloc([]const f32, inputs.len);
        defer allocator.free(slices);
        for (inputs, 0..) |text, idx| {
            vectors[idx] = FakeEmbeddingServer.embedding(text.string);
            slices[idx] = &vectors[idx];
        }
        const response = try stringifyAlloc(allocator, .{
            .model = "nomic-embed-text",
            .embeddings = slices,
        });
        defer allocator.free(response);
        try request.respond(response, .{ .keep_alive = false, .extra_headers = &json_headers });
    }
};

test "lattice adapter embeds single and batched texts via Ollama /api/embed and legacy /api/embeddings" {
    const allocator = std.testing.allocator;
    var ollama: FakeOllamaEmbeddingServer = undefined;
    try ollama.start();
    defer ollama.stop();

    var store = try TestStore.init("ollama-embed.lattice");
    defer store.deinit();

    // Passing bare root base URL with `.ollama` normalizes to `/api/embed` and defaults model to `nomic-embed-text`.
    {
        var state = try LatticeAdapter.open(allocator, store.path, .{
            .io = std.testing.io,
            .vector_dimensions = FakeOllamaEmbeddingServer.dimensions,
            .embedding_provider = .ollama,
            .embedding_url = ollama.base_url,
        });
        defer state.deinit();
        const adapter = state.adapter();

        try std.testing.expectEqualStrings(ollama.embed_url, state.embedding_url);
        try std.testing.expectEqualStrings("nomic-embed-text", state.embedding_model);

        try adapter.prefetchEmbeddings(&.{
            "local ollama batch alpha",
            "local ollama batch beta",
            "local ollama batch alpha",
        });
        try std.testing.expectEqual(@as(usize, 1), ollama.batch_requests.load(.acquire));
        try std.testing.expectEqual(@as(usize, 2), ollama.batch_inputs.load(.acquire));
        try std.testing.expect(ollama.saw_nomic_model.load(.acquire));

        try testPut(adapter, "q_msg_1", "Message", "{\"content\":\"local ollama batch alpha\"}");
        try testPut(adapter, "q_msg_2", "Message", "{\"content\":\"local ollama batch beta\"}");
        try std.testing.expectEqual(@as(usize, 0), ollama.single_requests.load(.acquire));

        // Unprefetched node triggers single `/api/embed` request (`{"embeddings": [[...]]}`).
        try testPut(adapter, "q_msg_3", "Message", "{\"content\":\"local ollama single gamma\"}");
        try std.testing.expectEqual(@as(usize, 1), ollama.single_requests.load(.acquire));

        try expectFakeVectorHits(adapter, "local ollama batch alpha", &.{"q_msg_1"});
        try expectFakeVectorHits(adapter, "local ollama batch beta", &.{"q_msg_2"});
        try expectFakeVectorHits(adapter, "local ollama single gamma", &.{"q_msg_3"});
    }

    // Reopening the existing 8-dim store with `adopt_existing_dimensions = true` and
    // default 768 dims preserves the existing 8-dim vector config without VectorConfigMismatch,
    // and legacy `/api/embeddings` works seamlessly for both prefetch and single embed.
    {
        try std.testing.expectEqual(@as(?u16, FakeOllamaEmbeddingServer.dimensions), LatticeAdapter.storedVectorDimensions(std.testing.io, store.path));
        var reopened = try LatticeAdapter.open(allocator, store.path, .{
            .io = std.testing.io,
            .vector_dimensions = default_ollama_vector_dimensions,
            .adopt_existing_dimensions = true,
            .embedding_provider = .ollama,
            .embedding_url = ollama.legacy_url,
        });
        defer reopened.deinit();
        try std.testing.expectEqual(FakeOllamaEmbeddingServer.dimensions, reopened.vector_dimensions);

        const adapter = reopened.adapter();
        try adapter.prefetchEmbeddings(&.{"legacy ollama delta"});
        try testPut(adapter, "q_msg_4", "Message", "{\"content\":\"legacy ollama delta\"}");
        try std.testing.expectEqual(@as(usize, 1), ollama.legacy_requests.load(.acquire));
        try expectFakeVectorHits(adapter, "legacy ollama delta", &.{"q_msg_4"});
    }
}

test "lattice adapter waitForStream wakes immediately on stream commit" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var store = try TestStore.init("stream-wakeup.lattice");
    defer store.deinit();
    var state = try store.open();
    defer state.deinit();
    const adapter = state.adapter();

    const Waiter = struct {
        store: storage.Adapter,
        allocator: std.mem.Allocator,
        ready: std.atomic.Value(bool) = .init(false),
        got_count: usize = 0,
        got_seq: u64 = 0,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            self.ready.store(true, .release);
            const entries = self.store.waitForStream(self.allocator, streams.extract_requested, 0, 10, 5000) catch |e| {
                self.err = e;
                return;
            };
            defer freeStreamEntries(self.allocator, entries);
            self.got_count = entries.len;
            if (entries.len > 0) self.got_seq = entries[0].sequence;
        }
    };

    var waiter = Waiter{ .store = adapter, .allocator = allocator };
    const started = std.Io.Timestamp.now(io, .awake);
    const thread = try std.Thread.spawn(.{}, Waiter.run, .{&waiter});
    while (!waiter.ready.load(.acquire)) std.atomic.spinLoopHint();
    _ = io.sleep(std.Io.Duration.fromMilliseconds(25), .awake) catch {};

    const tx = try adapter.beginTransaction();
    _ = try adapter.appendStream(streams.extract_requested, "{\"messageQids\":[\"q_msg_1\"]}");
    try adapter.commitTransaction(tx);

    thread.join();
    const elapsed_ms = started.untilNow(io, .awake).toMilliseconds();
    try std.testing.expectEqual(@as(?anyerror, null), waiter.err);
    try std.testing.expectEqual(@as(usize, 1), waiter.got_count);
    try std.testing.expectEqual(@as(u64, 1), waiter.got_seq);
    try std.testing.expect(elapsed_ms < 1000);
}

test "lattice adapter 0.21.0 scoped VSQ8 vectors, OR FTS filters, edge cache, PPR, and engine metrics" {
    const allocator = std.testing.allocator;
    try std.testing.expect(std.mem.startsWith(u8, LatticeAdapter.latticeVersion(), "0.2"));

    var store = try TestStore.init("v021-features.lattice");
    defer store.deinit();

    {
        var state = try store.open();
        defer state.deinit();
        try std.testing.expect(state.scoped_vectors_enabled);
        const adapter = state.adapter();

        try testPut(adapter, "q_msg_1", "Message", "{\"content\":\"migrated build pipeline to zig 0.16\"}");
        try testPut(adapter, "q_msg_2", "Message", "{\"content\":\"She deployed the canary cluster in Lisbon\"}");
        try testPut(adapter, "q_asrt_3", "Assertion", "{\"text\":\"migrated build pipeline to zig 0.16\",\"sourceMessageQid\":\"q_msg_1\"}");
        try testPut(adapter, "q_ent_4", "Entity", "{\"canonicalName\":\"Alice Smith\",\"aliases\":[\"Alice\"]}");

        try testEdge(adapter, "q_edge_10", "q_msg_1", "q_ent_4", "MENTIONS", "{}");
        try testEdge(adapter, "q_edge_11", "q_msg_2", "q_ent_4", "MENTIONS", "{\"confidence\":0.95}");

        // Native OR FTS with label and exclude_assertions filters.
        const fts_no_asrt = try adapter.fullTextSearch(allocator, .{
            .text = "migrated pipeline",
            .limit = 5,
            .exclude_assertions = true,
        });
        defer freeTestHits(fts_no_asrt);
        try std.testing.expectEqual(@as(usize, 1), fts_no_asrt.len);
        try std.testing.expectEqualStrings("q_msg_1", fts_no_asrt[0].qid);

        const fts_only_asrt = try adapter.fullTextSearch(allocator, .{
            .text = "migrated pipeline",
            .limit = 5,
            .only_label = "Assertion",
        });
        defer freeTestHits(fts_only_asrt);
        try std.testing.expectEqual(@as(usize, 1), fts_only_asrt.len);
        try std.testing.expectEqualStrings("q_asrt_3", fts_only_asrt[0].qid);

        // Scoped VSQ8 vector search: QuipuContent.contentVec vs Assertion.assertionVec.
        const qvec = try adapter.embedText(allocator, "migrated build pipeline to zig 0.16");
        defer allocator.free(qvec);

        const vec_content = try adapter.vectorSearch(allocator, .{
            .vector = qvec,
            .limit = 5,
            .exclude_assertions = true,
        });
        defer freeTestHits(vec_content);
        try std.testing.expect(!hitsContain(vec_content, "q_asrt_3"));
        try std.testing.expectEqualStrings("q_msg_1", vec_content[0].qid);

        const vec_asrt = try adapter.vectorSearch(allocator, .{
            .vector = qvec,
            .limit = 5,
            .only_label = "Assertion",
        });
        defer freeTestHits(vec_asrt);
        try std.testing.expectEqual(@as(usize, 1), vec_asrt.len);
        try std.testing.expectEqualStrings("q_asrt_3", vec_asrt[0].qid);

        // Edge metadata cache round-trip ({} and custom JSON) + delete invalidation.
        const edges_before = try adapter.findEdges(allocator, .{ .to_qid = "q_ent_4" });
        defer adapter.freeEdges(allocator, edges_before);
        try std.testing.expectEqual(@as(usize, 2), edges_before.len);

        // Native Forward-Push Local PPR walks incoming MENTIONS edges from Entity hub.
        const ppr_hits = try adapter.personalizedPageRank(allocator, .{
            .seeds = &.{.{ .qid = "q_ent_4", .weight = 1.0 }},
            .max_hops = 2,
            .limit = 10,
            .penalize_hubs = true,
        });
        defer adapter.freePprHits(allocator, ppr_hits);
        var saw_msg1 = false;
        var saw_msg2 = false;
        for (ppr_hits) |ph| {
            if (std.mem.eql(u8, ph.qid, "q_msg_1")) saw_msg1 = true;
            if (std.mem.eql(u8, ph.qid, "q_msg_2")) saw_msg2 = true;
        }
        try std.testing.expect(saw_msg1 and saw_msg2);

        // Engine telemetry JSON snapshot.
        const metrics_opt = try adapter.engineMetricsJson(allocator);
        try std.testing.expect(metrics_opt != null);
        defer allocator.free(metrics_opt.?);
        var parsed_metrics = try std.json.parseFromSlice(std.json.Value, allocator, metrics_opt.?, .{});
        defer parsed_metrics.deinit();
        try std.testing.expectEqualStrings(LatticeAdapter.latticeVersion(), parsed_metrics.value.object.get("version").?.string);
        try std.testing.expect(parsed_metrics.value.object.get("buffer_pool") != null);

        // Forgetting removes the node from its scoped VSQ8 vector index cleanly.
        try testPut(adapter, "q_asrt_3", "Assertion", "{\"kind\":\"tombstone\",\"deleted\":true}");
        const vec_asrt_after = try adapter.vectorSearch(allocator, .{
            .vector = qvec,
            .limit = 5,
            .only_label = "Assertion",
        });
        defer freeTestHits(vec_asrt_after);
        try std.testing.expectEqual(@as(usize, 0), vec_asrt_after.len);

        const issues = try adapter.verify(allocator);
        defer freeTestIssues(issues);
        try std.testing.expectEqual(@as(usize, 0), issues.len);
    }
}

test "lattice adapter 0.21.0 indexes Playbook and Contradiction in FTS + VSQ8 and forks/diffs/merges CoW branches with zero duplicate_qid issues" {
    const allocator = std.testing.allocator;
    var store = try TestStore.init("v021-fork-playbook.lattice");
    defer store.deinit();

    var state = try store.open();
    defer state.deinit();
    const base = state.adapter();

    try testPut(base, "q_msg_1", "Message", "{\"content\":\"shard-7 WAL migration deadlock diagnostic\"}");
    try testPut(base, "q_play_base", "Playbook", "{\"kind\":\"playbook\",\"qtype\":\"playbook\",\"state\":\"current\",\"title\":\"Playbook: Unlock WAL\",\"text\":\"Quiesce shard readers before passive checkpoint\",\"searchText\":\"playbook quiesce shard readers passive checkpoint\",\"evidenceQids\":[\"q_msg_1\"],\"deleted\":false}");
    try testEdge(base, "q_edge_ev1", "q_play_base", "q_msg_1", "EVIDENCED_BY", "{}");

    // Verify Playbook is indexed in both FTS and scoped VSQ8 `QuipuContent.contentVec`.
    const pb_fts = try base.fullTextSearch(allocator, .{ .text = "quiesce passive", .limit = 5, .only_label = "Playbook" });
    defer freeTestHits(pb_fts);
    try std.testing.expectEqual(@as(usize, 1), pb_fts.len);
    try std.testing.expectEqualStrings("q_play_base", pb_fts[0].qid);

    const pb_vec_q = try base.embedText(allocator, "playbook quiesce shard readers passive checkpoint");
    defer allocator.free(pb_vec_q);
    const pb_vec = try base.vectorSearch(allocator, .{ .vector = pb_vec_q, .limit = 5, .exclude_assertions = true });
    defer freeTestHits(pb_vec);
    try std.testing.expect(hitsContain(pb_vec, "q_play_base"));

    // Instant zero-copy CoW fork via `lattice_database_fork`.
    const fork = try base.forkAdapter(allocator);
    var fork_destroyed = false;
    defer if (!fork_destroyed) fork.destroyForkAdapter(allocator);

    // Concurrent writes on base AND fork, deliberately creating overlapping content-hashed QIDs (`q_sess_collide`, `q_job_collide`) after fork!
    try testPut(base, "q_msg_main_2", "Message", "{\"content\":\"main concurrent write\"}");
    try testPut(base, "q_sess_collide", "Session", "{\"sessionId\":\"collide\",\"messageCount\":1}");
    try testPut(base, "q_job_collide", "Job", "{\"kind\":\"job\",\"status\":\"pending\"}");

    try testPut(fork, "q_msg_b1_2", "Message", "{\"content\":\"branch contradiction evidence\"}");
    try testPut(fork, "q_sess_collide", "Session", "{\"sessionId\":\"collide\",\"messageCount\":2}");
    try testPut(fork, "q_job_collide", "Job", "{\"kind\":\"job\",\"status\":\"pending\"}");
    try testPut(fork, "q_cntr_b1", "Contradiction", "{\"kind\":\"contradiction\",\"qtype\":\"contradiction\",\"state\":\"current\",\"resolutionState\":\"unresolved\",\"text\":\"Conflicting DMA flags on NVMe\",\"searchText\":\"contradiction conflicting DMA flags NVMe\",\"tensionSummary\":\"DMA conflict\",\"disambiguationQuestion\":\"Is IOMMU strict enabled?\",\"evidenceQids\":[\"q_msg_b1_2\"],\"deleted\":false}");
    try testEdge(fork, "q_edge_b1_ev", "q_cntr_b1", "q_msg_b1_2", "EVIDENCED_BY", "{}");
    try testEdge(fork, "q_edge_b1_st", "q_sess_collide", "q_msg_b1_2", "HAS_MESSAGE", "{}");

    // Base remains isolated from fork mutations prior to merge.
    try std.testing.expect((try base.getNode(allocator, "q_cntr_b1")) == null);

    // Diff via `lattice_database_diff_json` + Quipu diff item extraction.
    const diff = try fork.diffAdapter(base, allocator);
    defer diff.deinit(allocator);
    try std.testing.expect(diff.engine_diff_json != null);
    try std.testing.expect(diff.nodes_added >= 2);
    try std.testing.expect(diff.edges_added >= 2);

    // Merge fork back into base and verify 0 duplicate_qid or index issues!
    const stats = try base.mergeForkAdapter(fork, allocator);
    fork.destroyForkAdapter(allocator);
    fork_destroyed = true;
    try std.testing.expect(stats.nodes_added >= 2);

    const cntr_fts = try base.fullTextSearch(allocator, .{ .text = "DMA NVMe", .limit = 5, .only_label = "Contradiction" });
    defer freeTestHits(cntr_fts);
    try std.testing.expectEqual(@as(usize, 1), cntr_fts.len);
    try std.testing.expectEqualStrings("q_cntr_b1", cntr_fts[0].qid);

    const issues = try base.verify(allocator);
    defer freeTestIssues(issues);
    try std.testing.expectEqual(@as(usize, 0), issues.len);
}

test "lattice adapter 0.24.0 pre-filtered multi-tenant search, concurrent snapshot readers, encrypted vaults, and CSR Leiden communities" {
    const allocator = std.testing.allocator;

    // 1. Pre-filtered BM25 + HNSW search pushdown prevents top-K multi-tenant starvation
    //    AND concurrent `read_only = true` snapshot reader attaches alongside an open writer.
    var store = try TestStore.init("v024-prefilter-snapshot.lattice");
    defer store.deinit();

    {
        var writer = try store.open();
        defer writer.deinit();
        const w_adapter = writer.adapter();

        var n: usize = 0;
        while (n < 24) : (n += 1) {
            const qid = try std.fmt.allocPrint(allocator, "q_msg_other_{d}", .{n});
            defer allocator.free(qid);
            const props = try std.fmt.allocPrint(
                allocator,
                "{{\"content\":\"shared migration token sentinel alpha beta gamma {d}\",\"projectId\":\"noisy_tenant\"}}",
                .{n},
            );
            defer allocator.free(props);
            try testPut(w_adapter, qid, "Message", props);
        }
        try testPut(
            w_adapter,
            "q_msg_mine",
            "Message",
            "{\"content\":\"shared migration token sentinel alpha beta gamma target\",\"projectId\":\"my_tenant\"}",
        );

        // At limit=1 without scope_filter, noisy_tenant wins; WITH scope_filter pushed down
        // into native BM25 and VSQ8 HNSW, `q_msg_mine` is returned immediately at limit=1!
        const fts_scoped = try w_adapter.fullTextSearch(allocator, .{
            .text = "shared migration token sentinel",
            .limit = 1,
            .exclude_assertions = true,
            .scope_filter = .{ .name = "projectId", .value = "my_tenant" },
        });
        defer freeTestHits(fts_scoped);
        try std.testing.expectEqual(@as(usize, 1), fts_scoped.len);
        try std.testing.expectEqualStrings("q_msg_mine", fts_scoped[0].qid);

        const qvec = try w_adapter.embedText(allocator, "shared migration token sentinel alpha beta gamma target");
        defer allocator.free(qvec);
        const vec_scoped = try w_adapter.vectorSearch(allocator, .{
            .vector = qvec,
            .limit = 1,
            .exclude_assertions = true,
            .scope_filter = .{ .name = "projectId", .value = "my_tenant" },
        });
        defer freeTestHits(vec_scoped);
        try std.testing.expectEqual(@as(usize, 1), vec_scoped.len);
        try std.testing.expectEqualStrings("q_msg_mine", vec_scoped[0].qid);

        // Open a concurrent read-only snapshot reader WHILE `writer` is still open!
        var reader = try LatticeAdapter.open(allocator, store.path, .{
            .io = std.testing.io,
            .read_only = true,
        });
        defer reader.deinit();
        const r_adapter = reader.adapter();
        const snap_node = (try r_adapter.getNode(allocator, "q_msg_mine")) orelse return error.TestUnexpectedResult;
        defer r_adapter.freeNode(allocator, snap_node);
        try std.testing.expect(std.mem.indexOf(u8, snap_node.properties_json, "my_tenant") != null);

        // Build two disconnected 3-node cliques and run CSR Leiden community detection.
        try testPut(w_adapter, "q_ent_a1", "Entity", "{\"canonicalName\":\"ClusterA1\"}");
        try testPut(w_adapter, "q_ent_a2", "Entity", "{\"canonicalName\":\"ClusterA2\"}");
        try testPut(w_adapter, "q_ent_a3", "Entity", "{\"canonicalName\":\"ClusterA3\"}");
        try testEdge(w_adapter, "q_e_a12", "q_ent_a1", "q_ent_a2", "RELATED_TO", "{}");
        try testEdge(w_adapter, "q_e_a23", "q_ent_a2", "q_ent_a3", "RELATED_TO", "{}");
        try testEdge(w_adapter, "q_e_a31", "q_ent_a3", "q_ent_a1", "RELATED_TO", "{}");

        try testPut(w_adapter, "q_ent_b1", "Entity", "{\"canonicalName\":\"ClusterB1\"}");
        try testPut(w_adapter, "q_ent_b2", "Entity", "{\"canonicalName\":\"ClusterB2\"}");
        try testPut(w_adapter, "q_ent_b3", "Entity", "{\"canonicalName\":\"ClusterB3\"}");
        try testEdge(w_adapter, "q_e_b12", "q_ent_b1", "q_ent_b2", "RELATED_TO", "{}");
        try testEdge(w_adapter, "q_e_b23", "q_ent_b2", "q_ent_b3", "RELATED_TO", "{}");
        try testEdge(w_adapter, "q_e_b31", "q_ent_b3", "q_ent_b1", "RELATED_TO", "{}");

        const communities = try w_adapter.detectCommunities(allocator, .{
            .label = "Entity",
            .relationship_type = "RELATED_TO",
        });
        defer w_adapter.freeCommunityHits(allocator, communities);
        var comm_a1: ?u64 = null;
        var comm_a2: ?u64 = null;
        var comm_b1: ?u64 = null;
        for (communities) |ch| {
            if (std.mem.eql(u8, ch.qid, "q_ent_a1")) comm_a1 = ch.community_id;
            if (std.mem.eql(u8, ch.qid, "q_ent_a2")) comm_a2 = ch.community_id;
            if (std.mem.eql(u8, ch.qid, "q_ent_b1")) comm_b1 = ch.community_id;
        }
        try std.testing.expect(comm_a1 != null and comm_a2 != null and comm_b1 != null);
        try std.testing.expectEqual(comm_a1.?, comm_a2.?);
        try std.testing.expect(comm_a1.? != comm_b1.?);

        const issues = try w_adapter.verify(allocator);
        defer freeTestIssues(issues);
        try std.testing.expectEqual(@as(usize, 0), issues.len);
    }

    // 2. XChaCha20-Poly1305 encrypted-at-rest vault (`encryption_key`).
    var enc_store = try TestStore.init("v024-encrypted.lattice");
    defer enc_store.deinit();

    {
        var enc = try LatticeAdapter.open(allocator, enc_store.path, .{
            .io = std.testing.io,
            .encryption_key = "quipu-vault-passphrase-024",
        });
        defer enc.deinit();
        try testPut(enc.adapter(), "q_msg_secret", "Message", "{\"content\":\"classified vault payload\"}");
    }

    // Opening an encrypted vault without a key or with the wrong key must fail authentication!
    try std.testing.expectError(
        error.LatticeCorruption,
        LatticeAdapter.open(allocator, enc_store.path, .{ .io = std.testing.io }),
    );
    try std.testing.expectError(
        error.LatticeCorruption,
        LatticeAdapter.open(allocator, enc_store.path, .{
            .io = std.testing.io,
            .encryption_key = "wrong-passphrase",
        }),
    );

    {
        var reopened = try LatticeAdapter.open(allocator, enc_store.path, .{
            .io = std.testing.io,
            .encryption_key = "quipu-vault-passphrase-024",
        });
        defer reopened.deinit();
        const got = (try reopened.adapter().getNode(allocator, "q_msg_secret")) orelse return error.TestUnexpectedResult;
        defer reopened.adapter().freeNode(allocator, got);
        try std.testing.expect(std.mem.indexOf(u8, got.properties_json, "classified vault payload") != null);
    }
}

test "LatticeDB 0.24.0 conjunctive match_all_terms FTS and scoped 4-tier resolveEntity" {
    const allocator = std.testing.allocator;
    var store = try TestStore.init("v024-and-entity.lattice");
    defer store.deinit();

    var lattice = try LatticeAdapter.open(allocator, store.path, .{ .io = std.testing.io });
    defer lattice.deinit();
    const adapter = lattice.adapter();

    // 1. Conjunctive `match_all_terms = true` FTS handles hyphen/space + singular/plural while rejecting partial single-word distractors.
    try testPut(adapter, "q_msg_mural", "Message", "{\"content\":\"Sunken Vault mural shows two Zenith-Suns carved in stone.\",\"projectId\":\"p1\"}");
    try testPut(adapter, "q_msg_ledger", "Message", "{\"content\":\"Cipher ledger: each Zenith Sun rotates heading +30 degrees.\",\"projectId\":\"p1\"}");
    try testPut(adapter, "q_msg_distractor", "Message", "{\"content\":\"Sunny afternoon walk under the bright sun.\",\"projectId\":\"p1\"}");

    const conj_hits = try adapter.fullTextSearch(allocator, .{
        .text = "Zenith-Sun",
        .limit = 10,
        .only_label = "Message",
        .match_all_terms = true,
        .scope_filter = .{ .name = "projectId", .value = "p1" },
    });
    defer freeTestHits(conj_hits);
    try std.testing.expectEqual(@as(usize, 2), conj_hits.len);

    // 2. Native `resolveEntity` merges hyphen/typo variants within exact scope, blocks digit mismatches, and honors tombstones.
    try testPut(
        adapter,
        "q_ent_pg",
        "Entity",
        "{\"kind\":\"entity\",\"canonicalName\":\"PostgreSQL\",\"searchText\":\"PostgreSQL\",\"projectId\":\"p1\",\"deleted\":false}",
    );
    try testPut(
        adapter,
        "q_ent_v12",
        "Entity",
        "{\"kind\":\"entity\",\"canonicalName\":\"Sunken Vault 12\",\"searchText\":\"Sunken Vault 12\",\"projectId\":\"p1\",\"deleted\":false}",
    );

    const resolved_pg = (try adapter.resolveEntity(allocator, .{ .name = "Postgre-SQL", .project_id = "p1" })) orelse return error.TestUnexpectedResult;
    defer adapter.freeEntityResolveResult(allocator, resolved_pg);
    try std.testing.expectEqualStrings("q_ent_pg", resolved_pg.qid);

    // Cross-project lookup must not leak across scopes.
    try std.testing.expect((try adapter.resolveEntity(allocator, .{ .name = "Postgre-SQL", .project_id = "p2" })) == null);

    // Mismatched numbers ("Sunken Vault 13" vs "Sunken Vault 12", edit distance 1) must NEVER merge!
    try std.testing.expect((try adapter.resolveEntity(allocator, .{ .name = "Sunken Vault 13", .project_id = "p1" })) == null);

    // Tombstoned entities must be invisible to `resolveEntity`.
    try testPut(
        adapter,
        "q_ent_pg",
        "Entity",
        "{\"kind\":\"entity\",\"canonicalName\":\"PostgreSQL\",\"searchText\":\"PostgreSQL\",\"projectId\":\"p1\",\"deleted\":true}",
    );
    try std.testing.expect((try adapter.resolveEntity(allocator, .{ .name = "PostgreSQL", .project_id = "p1" })) == null);

    // 3. Native `retrieveGraphContext` (`lattice_retrieve_context_txn_v4`) walks multi-hop graph neighbors under scope pushdown.
    try testPut(adapter, "q_ent_cipher", "Entity", "{\"kind\":\"entity\",\"canonicalName\":\"Owl Reliquary\",\"searchText\":\"Owl Reliquary\",\"projectId\":\"p1\",\"deleted\":false}");
    try testPut(adapter, "q_msg_hop2", "Message", "{\"content\":\"Cistern tablet rule: invert tumbler dials against eleven when flooded.\",\"projectId\":\"p1\"}");
    try adapter.putEdge(.{ .qid = "q_e_m1", .from_qid = "q_msg_mural", .to_qid = "q_ent_cipher", .edge_type = "MENTIONS", .properties_json = "{}" });
    try adapter.putEdge(.{ .qid = "q_e_m2", .from_qid = "q_msg_hop2", .to_qid = "q_ent_cipher", .edge_type = "MENTIONS", .properties_json = "{}" });

    const ctx_hits = try adapter.retrieveGraphContext(allocator, .{
        .text = "Sunken Vault mural",
        .exclude_assertions = true,
        .scope_filter = .{ .name = "projectId", .value = "p1" },
        .max_hops = 3,
        .limit = 16,
    });
    defer adapter.freePprHits(allocator, ctx_hits);
    var saw_hop2 = false;
    for (ctx_hits) |ch| {
        if (std.mem.eql(u8, ch.qid, "q_msg_hop2")) saw_hop2 = true;
    }
    try std.testing.expect(saw_hop2);
}

test "lattice cypher: LPR1 packed decoder, typed numericValue and eventStartMs properties, indexDirectory, and native Cypher aggregation" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. Direct unit test of LPR1 binary wire format decoding across NULL, BOOL, INT, FLOAT, STRING, LIST, MAP.
    {
        var lpr = std.ArrayList(u8).empty;
        defer lpr.deinit(allocator);
        var u32_buf: [4]u8 = undefined;
        var i64_buf: [8]u8 = undefined;
        var u64_buf: [8]u8 = undefined;

        std.mem.writeInt(u32, &u32_buf, storage.lpr1_magic, .little);
        try lpr.appendSlice(allocator, &u32_buf);
        std.mem.writeInt(u32, &u32_buf, storage.lpr1_version, .little);
        try lpr.appendSlice(allocator, &u32_buf);
        std.mem.writeInt(u32, &u32_buf, 5, .little); // 5 columns
        try lpr.appendSlice(allocator, &u32_buf);
        std.mem.writeInt(u32, &u32_buf, 1, .little); // 1 row
        try lpr.appendSlice(allocator, &u32_buf);

        for ([_][]const u8{ "n", "flag", "ms", "amt", "tags" }) |col_name| {
            std.mem.writeInt(u32, &u32_buf, @intCast(col_name.len), .little);
            try lpr.appendSlice(allocator, &u32_buf);
            try lpr.appendSlice(allocator, col_name);
        }

        // Cell 0: NULL (tag 0)
        try lpr.append(allocator, 0);
        // Cell 1: BOOL true (tag 1, 1)
        try lpr.appendSlice(allocator, &.{ 1, 1 });
        // Cell 2: INT 1700000000000 (tag 2)
        try lpr.append(allocator, 2);
        std.mem.writeInt(i64, &i64_buf, 1_700_000_000_000, .little);
        try lpr.appendSlice(allocator, &i64_buf);
        // Cell 3: FLOAT 42.75 (tag 3)
        try lpr.append(allocator, 3);
        std.mem.writeInt(u64, &u64_buf, @bitCast(@as(f64, 42.75)), .little);
        try lpr.appendSlice(allocator, &u64_buf);
        // Cell 4: LIST of 1 STRING "usd" (tag 7)
        try lpr.append(allocator, 7);
        std.mem.writeInt(u32, &u32_buf, 1, .little);
        try lpr.appendSlice(allocator, &u32_buf);
        try lpr.append(allocator, 4);
        std.mem.writeInt(u32, &u32_buf, 3, .little);
        try lpr.appendSlice(allocator, &u32_buf);
        try lpr.appendSlice(allocator, "usd");

        const decoded = try storage.decodeLpr1PackedResult(allocator, lpr.items);
        defer decoded.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 5), decoded.columns.len);
        try std.testing.expectEqual(@as(usize, 1), decoded.rows.len);
        try std.testing.expect(decoded.rows[0][0] == .null);
        try std.testing.expectEqual(true, decoded.rows[0][1].bool);
        try std.testing.expectEqual(@as(i64, 1_700_000_000_000), decoded.rows[0][2].int);
        try std.testing.expectApproxEqAbs(@as(f64, 42.75), decoded.rows[0][3].float, 0.0001);
        try std.testing.expectEqualStrings("usd", decoded.rows[0][4].list[0].string);
    }

    // 2. Live LatticeAdapter typed node properties + LPR1 Cypher query execution + mutating Cypher rejection.
    var store = try TestStore.init("cypher_typed_props.lattice");
    defer store.deinit();
    var lattice_state = try store.open();
    defer lattice_state.deinit();
    const adapter = lattice_state.adapter();

    try testPut(
        adapter,
        "q_msg_c1",
        "Message",
        "{\"kind\":\"message\",\"role\":\"user\",\"sessionId\":\"sc1\",\"createdAt\":\"2026-04-10T00:00:00Z\",\"content\":\"Paid $120 for staging load balancer\",\"projectId\":\"p_cypher\",\"deleted\":false}",
    );
    try testPut(
        adapter,
        "q_fact_c1",
        "Fact",
        "{\"kind\":\"fact\",\"slotKey\":\"infra.lb_cost\",\"text\":\"Staging load balancer cost $120\",\"value\":\"$120\",\"numericValue\":120,\"unit\":\"USD\",\"state\":\"current\",\"validFrom\":\"2026-04-10T00:00:00Z\",\"evidenceQid\":\"q_msg_c1\",\"projectId\":\"p_cypher\",\"deleted\":false}",
    );
    try testEdge(adapter, "q_e_c1", "q_fact_c1", "q_msg_c1", "EVIDENCED_BY", "{}");

    try testPut(
        adapter,
        "q_msg_c2",
        "Message",
        "{\"kind\":\"message\",\"role\":\"user\",\"sessionId\":\"sc2\",\"createdAt\":\"2026-04-12T00:00:00Z\",\"content\":\"Paid $80 for staging load balancer\",\"projectId\":\"p_cypher\",\"deleted\":false}",
    );

    // Reject mutating Cypher through read-only `queryCypher`.
    try std.testing.expectError(
        error.InvalidRequest,
        adapter.queryCypher(allocator, "CREATE (x:Rogue {name: 'bad'}) RETURN x", &.{}),
    );

    const min_ms = aggregation.parseTimestampToEpochMs("2026-04-01T00:00:00Z").?;
    const cypher_res = try adapter.queryCypher(
        allocator,
        "MATCH (n:QuipuNode) WHERE n.projectId = $pid AND n.eventStartMs >= $minMs RETURN n.qid, n.numericValue, n.numericUnit, n.eventStartMs, n.predicateKey, n.speakerRole",
        &.{
            .{ .name = "pid", .value = .{ .string = "p_cypher" } },
            .{ .name = "minMs", .value = .{ .int = min_ms } },
        },
    );
    defer cypher_res.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 3), cypher_res.rows.len);

    var saw_fact = false;
    var saw_extracted_msg = false;
    for (cypher_res.rows) |row| {
        const qid = row[0].string;
        if (std.mem.eql(u8, qid, "q_fact_c1")) {
            saw_fact = true;
            try std.testing.expectApproxEqAbs(@as(f64, 120.0), row[1].float, 0.0001);
            try std.testing.expectEqualStrings("usd", row[2].string);
            try std.testing.expect(row[3].int >= min_ms);
            try std.testing.expectEqualStrings("infra.lb_cost", row[4].string);
        } else if (std.mem.eql(u8, qid, "q_msg_c2")) {
            saw_extracted_msg = true;
            try std.testing.expectApproxEqAbs(@as(f64, 80.0), row[1].float, 0.0001);
            try std.testing.expectEqualStrings("usd", row[2].string);
            try std.testing.expectEqualStrings("user", row[5].string);
        }
    }
    try std.testing.expect(saw_fact);
    try std.testing.expect(saw_extracted_msg);

    // Verify `aggregation.aggregate` uses native Cypher on `LatticeAdapter` (`usedNativeCypher == true`)
    // and deduplicates `q_fact_c1` + `q_msg_c1` (`120 + 80 = 200`, NOT `120 + 120 + 80 = 320`)!
    const agg_res = try aggregation.aggregate(allocator, .{
        .store = adapter,
        .scope = .{ .project_id = "p_cypher" },
        .query = "Total staging load balancer spend",
    });
    defer agg_res.deinit(allocator);
    try std.testing.expect(agg_res.usedNativeCypher);
    try std.testing.expectEqual(@as(usize, 2), agg_res.matchedCount);
    try std.testing.expectEqual(@as(usize, 2), agg_res.sessionCount);
    try std.testing.expectApproxEqAbs(@as(f64, 200.0), agg_res.numericSum, 0.0001);

    // 3. Native `indexDirectory` indexes a workspace directory cleanly while preserving `adapter.verify()`.
    const ws_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/codebase", .{store.tmp.sub_path[0..]});
    defer allocator.free(ws_dir);
    try std.Io.Dir.cwd().createDirPath(io, ws_dir);
    const code_file_path = try std.fmt.allocPrint(allocator, "{s}/engine.zig", .{ws_dir});
    defer allocator.free(code_file_path);
    {
        const cf = try std.Io.Dir.cwd().createFile(io, code_file_path, .{ .truncate = true });
        defer cf.close(io);
        try cf.writeStreamingAll(io, "pub fn computeChecksum(data: []const u8) u32 { return @intCast(data.len); }\n");
    }

    const idx_stats = try adapter.indexDirectory(allocator, ws_dir, .{});
    try std.testing.expect(idx_stats.files_scanned >= 1);
    try std.testing.expect(idx_stats.files_added >= 1);

    const verify_issues = try adapter.verify(allocator);
    defer freeIssues(allocator, verify_issues);
    defer allocator.free(verify_issues);
    try std.testing.expectEqual(@as(usize, 0), verify_issues.len);
}

test "metathink Inquiry and searchCues index in LatticeDB FTS and VSQ8" {
    const allocator = std.testing.allocator;
    var store = try TestStore.init("metathink-inquiry-cues.lattice");
    defer store.deinit();

    var state = try store.open();
    defer state.deinit();
    const base = state.adapter();

    try testPut(
        base,
        "q_msg_cued",
        "Message",
        "{\"content\":\"We capped NAND program-erase wear at 10000 cycles.\",\"searchCues\":[\"ssd endurance ceiling\"],\"projectId\":\"repo:hw\",\"deleted\":false}",
    );
    try testPut(
        base,
        "q_inq_lat1",
        "Inquiry",
        "{\"kind\":\"inquiry\",\"qtype\":\"inquiry\",\"question\":\"Does direct I/O bypass apply only to WAL segments?\",\"rationale\":\"Unresolved contradiction between OS page cache prefetch and O_DIRECT flags.\",\"suggestedQueries\":[\"WAL O_DIRECT boundary\"],\"status\":\"open\",\"priority\":0.9,\"evidenceQid\":\"q_msg_cued\",\"projectId\":\"repo:hw\",\"deleted\":false}",
    );
    try testEdge(base, "q_e_inqlat", "q_inq_lat1", "q_msg_cued", "EVIDENCED_BY", "{}");

    // 1. `searchCues` makes `q_msg_cued` discoverable via FTS while preserving raw `content`.
    const cue_fts = try base.fullTextSearch(allocator, .{ .text = "ssd endurance ceiling", .limit = 5 });
    defer freeTestHits(cue_fts);
    try std.testing.expect(hitsContain(cue_fts, "q_msg_cued"));

    // 2. `Inquiry` is indexed in both FTS (`question` + `rationale`) and VSQ8 content vectors.
    const inq_fts = try base.fullTextSearch(allocator, .{ .text = "direct bypass page cache prefetch", .limit = 5, .only_label = "Inquiry" });
    defer freeTestHits(inq_fts);
    try std.testing.expectEqual(@as(usize, 1), inq_fts.len);
    try std.testing.expectEqualStrings("q_inq_lat1", inq_fts[0].qid);

    const inq_vec_q = try base.embedText(allocator, "Does direct I/O bypass apply only to WAL segments?");
    defer allocator.free(inq_vec_q);
    const inq_vec = try base.vectorSearch(allocator, .{ .vector = inq_vec_q, .limit = 5, .only_label = "Inquiry" });
    defer freeTestHits(inq_vec);
    try std.testing.expect(hitsContain(inq_vec, "q_inq_lat1"));

    // 3. `CognitiveCheck` lives in the same `.lattice` file, stays out of `QuipuContent`
    // and general searches (`only_label == null`), and is retrieved via `only_label == "CognitiveCheck"`.
    try testPut(
        base,
        "q_chk_lat1",
        "CognitiveCheck",
        "{\"kind\":\"cognitive_check\",\"qtype\":\"cognitive_check\",\"state\":\"current\",\"title\":\"Speaker and condition attribution\",\"triggerSignature\":\"Inferring voluntary preference or global rule from mixed episodes\",\"readerCheck\":\"Verify speaker attribution and governing conditions on each supporting turn.\",\"targetStage\":\"retrieve\",\"alpha\":2.0,\"beta\":1.0,\"evidenceQid\":\"q_msg_cued\",\"evidenceQids\":[\"q_msg_cued\"],\"projectId\":\"repo:hw\",\"deleted\":false}",
    );
    try testEdge(base, "q_e_chklat", "q_chk_lat1", "q_msg_cued", "EVIDENCED_BY", "{}");

    const general_fts = try base.fullTextSearch(allocator, .{ .text = "voluntary preference global rule", .limit = 10 });
    defer freeTestHits(general_fts);
    try std.testing.expect(!hitsContain(general_fts, "q_chk_lat1"));

    const chk_vec_q = try base.embedText(allocator, "Inferring voluntary preference or global rule from mixed episodes");
    defer allocator.free(chk_vec_q);
    const general_vec = try base.vectorSearch(allocator, .{ .vector = chk_vec_q, .limit = 10, .exclude_assertions = true });
    defer freeTestHits(general_vec);
    try std.testing.expect(!hitsContain(general_vec, "q_chk_lat1"));

    const only_chk_fts = try base.fullTextSearch(allocator, .{
        .text = "voluntary preference global rule",
        .limit = 5,
        .only_label = "CognitiveCheck",
    });
    defer freeTestHits(only_chk_fts);
    try std.testing.expect(hitsContain(only_chk_fts, "q_chk_lat1"));

    const only_chk_vec = try base.vectorSearch(allocator, .{
        .vector = chk_vec_q,
        .limit = 5,
        .only_label = "CognitiveCheck",
        .exclude_assertions = false,
    });
    defer freeTestHits(only_chk_vec);
    try std.testing.expect(hitsContain(only_chk_vec, "q_chk_lat1"));

    const verify_issues = try base.verify(allocator);
    defer freeIssues(allocator, verify_issues);
    defer allocator.free(verify_issues);
    try std.testing.expectEqual(@as(usize, 0), verify_issues.len);
}

test "lattice adapter stores large propertiesJson and searchText as zero-copy subspans and deduplicated blobs" {
    const allocator = std.testing.allocator;
    var store = try TestStore.init("span-blobs-subspan.lattice");
    defer store.deinit();

    var state = try store.open();
    defer state.deinit();
    const adapter = state.adapter();

    const long_body =
        "Tool output trace alpha-bravo-7741: verified BLAKE3 content-addressed 32 KiB LZ4 chunking " ++
        "across multi-session longitudinal episodic memory without evicting hot HNSW or B+Tree graph " ++
        "pages from the constrained buffer pool during speculative fork() metathinking runs. " ++
        "Repeated payload segment for threshold verification and subspan offset sharing check.";
    const json_payload = "{\"role\":\"tool\",\"salience\":91,\"content\":\"" ++ long_body ++ "\"}";

    try testPut(adapter, "q_tool_1", "Observation", json_payload);
    try testPut(adapter, "q_tool_2", "Observation", json_payload);

    // Inspect underlying LatticeDB property types directly: both `propertiesJson`
    // and `searchText` (>= 256 B) are `LATTICE_VALUE_SPAN`, and `searchText` is a
    // zero-copy `subspan` sharing `propertiesJson`'s `blob_id`!
    {
        const rtx = try state.beginRead();
        defer state.rollbackQuiet(rtx);
        const nid1 = state.qid_to_node.get("q_tool_1").?.node_id;
        const nid2 = state.qid_to_node.get("q_tool_2").?.node_id;

        var p1: c.lattice_value = std.mem.zeroes(c.lattice_value);
        try check(c.lattice_node_get_property(rtx, @intCast(nid1), "propertiesJson", &p1));
        defer c.lattice_value_free(&p1);
        try std.testing.expectEqual(@as(c_uint, c.LATTICE_VALUE_SPAN), p1.type);

        var s1: c.lattice_value = std.mem.zeroes(c.lattice_value);
        try check(c.lattice_node_get_property(rtx, @intCast(nid1), search_property, &s1));
        defer c.lattice_value_free(&s1);
        try std.testing.expectEqual(@as(c_uint, c.LATTICE_VALUE_SPAN), s1.type);
        try std.testing.expectEqual(p1.data.span_val.blob_id, s1.data.span_val.blob_id);
        try std.testing.expect(s1.data.span_val.offset > p1.data.span_val.offset);
        try std.testing.expectEqual(@as(u32, long_body.len), s1.data.span_val.length);

        var p2: c.lattice_value = std.mem.zeroes(c.lattice_value);
        try check(c.lattice_node_get_property(rtx, @intCast(nid2), "propertiesJson", &p2));
        defer c.lattice_value_free(&p2);
        try std.testing.expectEqual(p1.data.span_val.blob_id, p2.data.span_val.blob_id);
    }

    // Verify full-text search, transparent node read hydration, CoW fork(), and store verify()
    const hits = try adapter.fullTextSearch(allocator, .{ .text = "alpha-bravo-7741 metathinking", .limit = 10 });
    defer freeTestHits(hits);
    try std.testing.expect(hitsContain(hits, "q_tool_1"));
    try std.testing.expect(hitsContain(hits, "q_tool_2"));

    const loaded = (try adapter.getNode(allocator, "q_tool_1")).?;
    defer adapter.freeNode(allocator, loaded);
    try std.testing.expectEqualStrings(json_payload, loaded.properties_json);

    const branch = try adapter.forkAdapter(allocator);
    defer branch.destroyForkAdapter(allocator);
    const branch_loaded = (try branch.getNode(allocator, "q_tool_2")).?;
    defer branch.freeNode(allocator, branch_loaded);
    try std.testing.expectEqualStrings(json_payload, branch_loaded.properties_json);

    const issues = try adapter.verify(allocator);
    defer freeIssues(allocator, issues);
    defer allocator.free(issues);
    try std.testing.expectEqual(@as(usize, 0), issues.len);

    // Verify LPR1 packed Cypher queries over LATTICE_VALUE_SPAN properties (`tag == 9`) materialize transparently.
    var cypher_res = try adapter.queryCypher(
        allocator,
        "MATCH (n:Observation) WHERE n.qid = 'q_tool_1' RETURN n.propertiesJson, n.searchText",
        &.{},
    );
    defer cypher_res.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), cypher_res.rows.len);
    try std.testing.expectEqualStrings(json_payload, cypher_res.rows[0][0].string);
    try std.testing.expectEqualStrings(long_body, cypher_res.rows[0][1].string);
}

test "QuipuMemory Leiden community projection isolates memory clusters from Retrieval USED_IN audit hubs" {
    const allocator = std.testing.allocator;
    var store = try TestStore.init("leiden-audit-hub-isolation.lattice");
    defer store.deinit();

    var state = try store.open();
    defer state.deinit();
    const adapter = state.adapter();

    // Cluster A: three tightly connected messages + entity
    try testPut(adapter, "q_msg_a1", "Message", "{\"content\":\"Alpha cluster episode 1\",\"deleted\":false}");
    try testPut(adapter, "q_msg_a2", "Message", "{\"content\":\"Alpha cluster episode 2\",\"deleted\":false}");
    try testPut(adapter, "q_ent_a", "Entity", "{\"canonicalName\":\"TopicAlpha\",\"searchText\":\"TopicAlpha\",\"deleted\":false}");
    try testEdge(adapter, "q_e_ma1", "q_msg_a1", "q_ent_a", "MENTIONS", "{}");
    try testEdge(adapter, "q_e_ma2", "q_msg_a2", "q_ent_a", "MENTIONS", "{}");

    // Cluster B: three tightly connected messages + entity
    try testPut(adapter, "q_msg_b1", "Message", "{\"content\":\"Beta cluster episode 1\",\"deleted\":false}");
    try testPut(adapter, "q_msg_b2", "Message", "{\"content\":\"Beta cluster episode 2\",\"deleted\":false}");
    try testPut(adapter, "q_ent_b", "Entity", "{\"canonicalName\":\"TopicBeta\",\"searchText\":\"TopicBeta\",\"deleted\":false}");
    try testEdge(adapter, "q_e_mb1", "q_msg_b1", "q_ent_b", "MENTIONS", "{}");
    try testEdge(adapter, "q_e_mb2", "q_msg_b2", "q_ent_b", "MENTIONS", "{}");

    // Add dense Retrieval audit star-hubs bridging Cluster A and Cluster B via USED_IN edges
    for (0..8) |ridx| {
        const rqid = try std.fmt.allocPrint(allocator, "q_retr_hub_{d}", .{ridx});
        defer allocator.free(rqid);
        try testPut(adapter, rqid, "Retrieval", "{\"query\":\"broad sweep\",\"deleted\":false}");
        for ([_][]const u8{ "q_msg_a1", "q_msg_a2", "q_msg_b1", "q_msg_b2" }, 0..) |mq, midx| {
            const eqid = try std.fmt.allocPrint(allocator, "q_e_u_{d}_{d}", .{ ridx, midx });
            defer allocator.free(eqid);
            try testEdge(adapter, eqid, rqid, mq, "USED_IN", "{}");
        }
    }

    const comms = try adapter.detectCommunities(allocator, .{
        .label = "QuipuMemory",
        .resolution = 1.15,
        .max_passes = 10,
    });
    defer adapter.freeCommunityHits(allocator, comms);

    var comm_a1: ?u64 = null;
    var comm_a2: ?u64 = null;
    var comm_b1: ?u64 = null;
    var comm_b2: ?u64 = null;
    for (comms) |ch| {
        try std.testing.expect(!std.mem.startsWith(u8, ch.qid, "q_retr_hub_"));
        if (std.mem.eql(u8, ch.qid, "q_msg_a1")) comm_a1 = ch.community_id;
        if (std.mem.eql(u8, ch.qid, "q_msg_a2")) comm_a2 = ch.community_id;
        if (std.mem.eql(u8, ch.qid, "q_msg_b1")) comm_b1 = ch.community_id;
        if (std.mem.eql(u8, ch.qid, "q_msg_b2")) comm_b2 = ch.community_id;
    }
    try std.testing.expect(comm_a1 != null and comm_a2 != null and comm_b1 != null and comm_b2 != null);
    try std.testing.expectEqual(comm_a1.?, comm_a2.?);
    try std.testing.expectEqual(comm_b1.?, comm_b2.?);
    try std.testing.expect(comm_a1.? != comm_b1.?);
}
