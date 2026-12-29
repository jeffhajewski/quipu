const std = @import("std");

pub const StorageError = error{
    NotFound,
    Unsupported,
    InvalidRequest,
    VerificationFailed,
};

pub const Node = struct {
    qid: []const u8,
    label: []const u8,
    properties_json: []const u8,
};

pub const Edge = struct {
    qid: []const u8,
    from_qid: []const u8,
    to_qid: []const u8,
    edge_type: []const u8,
    properties_json: []const u8,
};

pub const EdgeQuery = struct {
    from_qid: ?[]const u8 = null,
    to_qid: ?[]const u8 = null,
    edge_type: ?[]const u8 = null,
    limit: usize = 100,
};

/// A query limit meaning "every result". `EdgeQuery`, `FullTextQuery` and
/// `NodeQuery` accept it.
pub const unlimited: usize = std.math.maxInt(usize);

pub const FullTextQuery = struct {
    text: []const u8,
    limit: usize = 20,
    /// Optional Quipu label filter applied inside the search adapter.
    only_label: ?[]const u8 = null,
    /// When true, exclude Assertion hits directly inside the search adapter.
    exclude_assertions: bool = false,
    /// When true, require every normalized query term (or its regular plural)
    /// to appear in the document (conjunctive `AND` semantics).
    match_all_terms: bool = false,
    /// Optional indexed scope equality predicate (`projectId`, `userId`,
    /// `agentId`, or `tenantId`) pushed down into native Top-K evaluation.
    scope_filter: ?PropertyMatch = null,
};

/// Top-level string properties every adapter indexes for `findNodes`: a
/// lookup on one of these costs about the size of its result, not the store.
/// A lookup on any other property is answered by a scan.
pub const indexed_properties = [_][:0]const u8{
    "slotKey",
    "state",
    "evidenceQid",
    "blockKey",
    "cardKind",
    "status",
    "jobType",
    "tenantId",
    "userId",
    "agentId",
    "projectId",
    "scopeKey",
};

pub fn indexedPropertyIndex(name: []const u8) ?usize {
    for (indexed_properties, 0..) |indexed, index| {
        if (std.mem.eql(u8, indexed, name)) return index;
    }
    return null;
}

/// Lower value means higher selectivity, so `findNodes` intersects narrow keys
/// (`evidenceQid`, `slotKey`, `blockKey`, `jobType`, scope) before broad
/// lifecycle buckets (`status`, `state`).
pub fn indexedPropertySelectivity(name: []const u8) u8 {
    if (std.mem.eql(u8, name, "evidenceQid")) return 0;
    if (std.mem.eql(u8, name, "blockKey")) return 1;
    if (std.mem.eql(u8, name, "slotKey")) return 2;
    if (std.mem.eql(u8, name, "scopeKey")) return 3;
    if (std.mem.eql(u8, name, "projectId") or std.mem.eql(u8, name, "userId") or
        std.mem.eql(u8, name, "agentId") or std.mem.eql(u8, name, "tenantId")) return 4;
    if (std.mem.eql(u8, name, "jobType") or std.mem.eql(u8, name, "cardKind")) return 5;
    if (std.mem.eql(u8, name, "status")) return 8;
    if (std.mem.eql(u8, name, "state")) return 9;
    return 10;
}

pub const IndexedValues = [indexed_properties.len]?[]u8;

/// Extracts indexed property values from an already-parsed JSON object.
pub fn indexedValuesFromObject(allocator: std.mem.Allocator, object: std.json.ObjectMap) !IndexedValues {
    var values: IndexedValues = @splat(null);
    errdefer freeIndexedValues(allocator, values);
    for (indexed_properties, 0..) |name, index| {
        const value = switch (object.get(name) orelse continue) {
            .string => |string| string,
            else => continue,
        };
        if (value.len == 0) continue;
        values[index] = try allocator.dupe(u8, value);
    }
    return values;
}

/// The non-empty top-level string value of each indexed property in
/// `properties_json`, owned by the caller; null where absent. JSON that is not
/// an object indexes nothing.
pub fn indexedValues(allocator: std.mem.Allocator, properties_json: []const u8) !IndexedValues {
    const values: IndexedValues = @splat(null);
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, properties_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return values,
    };
    defer parsed.deinit();
    const object = switch (parsed.value) {
        .object => |object| object,
        else => return values,
    };
    return indexedValuesFromObject(allocator, object);
}

pub fn freeIndexedValues(allocator: std.mem.Allocator, values: IndexedValues) void {
    for (values) |value| if (value) |owned| allocator.free(owned);
}

/// Checks all unindexed `where` clauses against a single parsed JSON object.
pub fn matchesUnindexedJson(allocator: std.mem.Allocator, properties_json: []const u8, where: []const PropertyMatch) !bool {
    var has_unindexed = false;
    for (where) |match| {
        if (indexedPropertyIndex(match.name) == null) {
            if (match.value.len == 0) return false;
            has_unindexed = true;
        }
    }
    if (!has_unindexed) return true;
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, properties_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return false,
    };
    defer parsed.deinit();
    const object = switch (parsed.value) {
        .object => |object| object,
        else => return false,
    };
    for (where) |match| {
        if (indexedPropertyIndex(match.name) != null) continue;
        const val = object.get(match.name) orelse return false;
        switch (val) {
            .string => |s| if (!std.mem.eql(u8, s, match.value)) return false,
            else => return false,
        }
    }
    return true;
}

const invariable_s_words = [_][]const u8{
    "news",   "does",    "goes",    "was",     "has",    "his",     "its",    "yes",
    "always", "perhaps", "towards", "besides", "series", "species", "means",  "lens",
    "mars",   "plus",    "bias",    "chaos",   "ethos",  "alias",   "canvas", "atlas",
    "gas",    "bus",
};

fn isAsciiVowel(byte: u8) bool {
    return switch (byte) {
        'a', 'e', 'i', 'o', 'u' => true,
        else => false,
    };
}

pub fn isInvariableSWord(lower: []const u8) bool {
    if (lower.len < 3 or lower[lower.len - 1] != 's') return false;
    for (invariable_s_words) |word| {
        if (std.mem.eql(u8, lower, word)) return true;
    }
    if (lower.len < 4) return false;
    if (std.mem.endsWith(u8, lower, "ss") or std.mem.endsWith(u8, lower, "us") or std.mem.endsWith(u8, lower, "is")) return true;
    return false;
}

/// Lowercases ASCII letters of `word` (up to 64 bytes) into `buf` and folds
/// regular English plurals (`bananas` -> `banana`, `memories` -> `memory`,
/// `boxes` -> `box`) without mangling non-plurals (`news`, `paris`, `status`, `this`).
pub fn normalizeSearchTerm(word: []const u8, buf: *[65]u8) []const u8 {
    const len = @min(word.len, 64);
    for (word[0..len], 0..) |byte, i| buf[i] = std.ascii.toLower(byte);
    const lower = buf[0..len];
    if (len < 4 or lower[len - 1] != 's') return lower;
    if (isInvariableSWord(lower)) return lower;
    if (len >= 5 and std.mem.endsWith(u8, lower, "ies") and !isAsciiVowel(lower[len - 4])) {
        buf[len - 3] = 'y';
        return buf[0 .. len - 2];
    }
    if (len >= 5 and (std.mem.endsWith(u8, lower, "xes") or
        std.mem.endsWith(u8, lower, "zes") or
        std.mem.endsWith(u8, lower, "ches") or
        std.mem.endsWith(u8, lower, "shes") or
        std.mem.endsWith(u8, lower, "sses") or
        (std.mem.endsWith(u8, lower, "ses") and isInvariableSWord(lower[0 .. len - 2]))))
    {
        return buf[0 .. len - 2];
    }
    return buf[0 .. len - 1];
}

/// Builds the regular English plural of an already-normalized `term` into `buf`,
/// or returns null when `term` shouldn't take a plural expansion.
pub fn pluralizeSearchTerm(term: []const u8, buf: *[66]u8) ?[]const u8 {
    if (term.len < 2 or term.len > 63) return null;
    if (term.len >= 3 and term[term.len - 1] == 'y' and !isAsciiVowel(term[term.len - 2])) {
        @memcpy(buf[0 .. term.len - 1], term[0 .. term.len - 1]);
        @memcpy(buf[term.len - 1 .. term.len + 2], "ies");
        return buf[0 .. term.len + 2];
    }
    if (term[term.len - 1] == 's' or term[term.len - 1] == 'x' or term[term.len - 1] == 'z' or
        std.mem.endsWith(u8, term, "ch") or std.mem.endsWith(u8, term, "sh"))
    {
        @memcpy(buf[0..term.len], term);
        @memcpy(buf[term.len .. term.len + 2], "es");
        return buf[0 .. term.len + 2];
    }
    @memcpy(buf[0..term.len], term);
    buf[term.len] = 's';
    return buf[0 .. term.len + 1];
}

/// Whether `properties_json` has `name` as a top-level, non-empty string equal
/// to `value`. The scan path of `findNodes` for unindexed properties.
pub fn propertyStringEquals(allocator: std.mem.Allocator, properties_json: []const u8, name: []const u8, value: []const u8) !bool {
    if (value.len == 0) return false;
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, properties_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return false,
    };
    defer parsed.deinit();
    const object = switch (parsed.value) {
        .object => |object| object,
        else => return false,
    };
    return switch (object.get(name) orelse return false) {
        .string => |string| std.mem.eql(u8, string, value),
        else => false,
    };
}

pub const PropertyMatch = struct {
    name: []const u8,
    value: []const u8,
};

/// Selects nodes by label and exact top-level property values, in node
/// creation order, one page at a time. Every adapter returns every match
/// across pages: nothing is dropped for being old or new.
pub const NodeQuery = struct {
    /// Only nodes with this label. Null matches every label.
    label: ?[]const u8 = null,
    /// Only nodes whose properties JSON has each `name` as a top-level string
    /// equal to `value` (all must hold). An empty `value` matches nothing.
    where: []const PropertyMatch = &.{},
    /// Resume after this cursor, a previous page's `next`. Null starts at the
    /// first node in `order`.
    after: ?u64 = null,
    order: Order = .oldest_first,
    /// Most qids one page holds. Zero returns an empty page.
    limit: usize = 512,

    pub const Order = enum { oldest_first, newest_first };
};

pub const NodePage = struct {
    qids: [][]u8,
    /// Pass as `after` to read the next page; null once the matches are
    /// exhausted. A page that ends exactly at the last match may still carry
    /// a cursor, whose page is then empty.
    next: ?u64 = null,
};

/// Every qid a `NodeQuery` matches, fetched page by page. A qid returned by
/// `next` stays valid until the following call to `next` or `deinit`.
pub const NodeIterator = struct {
    store: Adapter,
    allocator: std.mem.Allocator,
    query: NodeQuery,
    page: ?NodePage = null,
    position: usize = 0,
    exhausted: bool = false,

    pub fn next(self: *NodeIterator) !?[]const u8 {
        while (true) {
            if (self.page) |page| {
                if (self.position < page.qids.len) {
                    self.position += 1;
                    return page.qids[self.position - 1];
                }
                self.query.after = page.next;
                self.exhausted = page.next == null;
                self.store.freeNodePage(self.allocator, page);
                self.page = null;
            }
            if (self.exhausted) return null;
            self.page = try self.store.findNodes(self.allocator, self.query);
            self.position = 0;
        }
    }

    pub fn deinit(self: *NodeIterator) void {
        if (self.page) |page| self.store.freeNodePage(self.allocator, page);
        self.page = null;
        self.exhausted = true;
    }
};

pub const VectorQuery = struct {
    vector: []const f32,
    limit: usize = 20,
    /// Optional Quipu label filter (uses scoped VSQ8 HNSW index + pre-filter pushdown).
    only_label: ?[]const u8 = null,
    /// When true, searches the non-Assertion scoped VSQ8 HNSW index directly.
    exclude_assertions: bool = false,
    /// Optional indexed scope equality predicate pushed down into native HNSW search.
    scope_filter: ?PropertyMatch = null,
};

pub const CommunityQuery = struct {
    resolution: f64 = 1.0,
    max_passes: u32 = 10,
    label: ?[]const u8 = null,
    relationship_type: ?[]const u8 = null,
};

pub const CommunityHit = struct {
    qid: []u8,
    community_id: u64,
    modularity: f64,
};

pub const EntityResolveQuery = struct {
    name: []const u8,
    tenant_id: ?[]const u8 = null,
    user_id: ?[]const u8 = null,
    agent_id: ?[]const u8 = null,
    project_id: ?[]const u8 = null,
};

pub const EntityResolveResult = struct {
    qid: []u8,
    canonical_name: []u8,
    confidence: f64,
};

pub const PprSeed = struct {
    qid: []const u8,
    weight: f64 = 1.0,
};

pub const PprQuery = struct {
    seeds: []const PprSeed,
    damping: f64 = 0.82,
    epsilon: f64 = 1e-4,
    max_hops: u16 = 3,
    limit: usize = 64,
    penalize_hubs: bool = true,
};

pub const PprHit = struct {
    qid: []const u8,
    score: f32,
    hop: u16,
    is_seed: bool,
};

pub const GraphContextQuery = struct {
    text: []const u8,
    query_vector: ?[]const f32 = null,
    exclude_assertions: bool = false,
    scope_filter: ?PropertyMatch = null,
    damping: f64 = 0.82,
    epsilon: f64 = 1e-4,
    max_hops: u16 = 3,
    limit: usize = 64,
    penalize_hubs: bool = true,
};

pub const Capabilities = struct {
    backend: []const u8 = "memory",
    durable: bool = false,
    full_text: bool = true,
    vector: bool = false,
    streams: bool = true,
    transactions: bool = true,
    verification: bool = true,
    vector_dimensions: ?u16 = null,
    embedding_model: ?[]const u8 = null,
};

pub const SearchHit = struct {
    qid: []const u8,
    score: f32,
};

pub const StreamEntry = struct {
    stream: []const u8,
    sequence: u64,
    payload_json: []const u8,
};

pub const StreamNotify = struct {
    context: *anyopaque,
    on_publish: *const fn (context: *anyopaque, stream: []const u8, sequence: u64) void,
};

pub const Transaction = struct {
    id: u64,
};

pub const VerificationIssue = struct {
    code: []const u8,
    message: []const u8,
    qid: ?[]const u8 = null,
    /// A second node the issue involves, such as the tombstone a leak copies.
    relatedQid: ?[]const u8 = null,
};

pub const BranchDiffItem = struct {
    qid: []u8,
    label: []u8,
    text: []u8,
};

pub const BranchDiff = struct {
    nodes_added: usize = 0,
    nodes_modified: usize = 0,
    edges_added: usize = 0,
    engine_diff_json: ?[]u8 = null,
    added_items: []BranchDiffItem = &.{},

    pub fn deinit(self: BranchDiff, allocator: std.mem.Allocator) void {
        if (self.engine_diff_json) |j| allocator.free(j);
        for (self.added_items) |item| {
            allocator.free(item.qid);
            allocator.free(item.label);
            allocator.free(item.text);
        }
        if (self.added_items.len > 0) allocator.free(self.added_items);
    }
};

pub const BranchMergeStats = struct {
    nodes_added: usize = 0,
    nodes_modified: usize = 0,
    nodes_deleted: usize = 0,
    edges_added: usize = 0,
    edges_modified: usize = 0,
    edges_deleted: usize = 0,
};

pub const Adapter = struct {
    context: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        capabilities: *const fn (*anyopaque) Capabilities,
        put_node: *const fn (*anyopaque, Node) anyerror!void,
        get_node: *const fn (*anyopaque, std.mem.Allocator, []const u8) anyerror!?Node,
        put_edge: *const fn (*anyopaque, Edge) anyerror!void,
        delete_edge: *const fn (*anyopaque, []const u8, []const u8, []const u8) anyerror!void,
        find_edges: *const fn (*anyopaque, std.mem.Allocator, EdgeQuery) anyerror![]Edge,
        find_nodes: *const fn (*anyopaque, std.mem.Allocator, NodeQuery) anyerror!NodePage,
        full_text_search: *const fn (*anyopaque, std.mem.Allocator, FullTextQuery) anyerror![]SearchHit,
        embed_text: *const fn (*anyopaque, std.mem.Allocator, []const u8) anyerror![]f32,
        prefetch_embeddings: *const fn (*anyopaque, []const []const u8) anyerror!void,
        clear_prefetched_embeddings: *const fn (*anyopaque) void,
        vector_search: *const fn (*anyopaque, std.mem.Allocator, VectorQuery) anyerror![]SearchHit,
        graph_ppr: ?*const fn (*anyopaque, std.mem.Allocator, PprQuery) anyerror![]PprHit = null,
        retrieve_graph_context: ?*const fn (*anyopaque, std.mem.Allocator, GraphContextQuery) anyerror![]PprHit = null,
        detect_communities: ?*const fn (*anyopaque, std.mem.Allocator, CommunityQuery) anyerror![]CommunityHit = null,
        resolve_entity: ?*const fn (*anyopaque, std.mem.Allocator, EntityResolveQuery) anyerror!?EntityResolveResult = null,
        engine_metrics_json: ?*const fn (*anyopaque, std.mem.Allocator) anyerror!?[]u8 = null,
        backing_allocator: ?*const fn (*anyopaque) std.mem.Allocator = null,
        fork_adapter: ?*const fn (*anyopaque, std.mem.Allocator) anyerror!Adapter = null,
        destroy_fork_adapter: ?*const fn (*anyopaque, std.mem.Allocator) void = null,
        diff_adapter: ?*const fn (*anyopaque, *anyopaque, std.mem.Allocator) anyerror!BranchDiff = null,
        merge_fork_adapter: ?*const fn (*anyopaque, *anyopaque, std.mem.Allocator) anyerror!BranchMergeStats = null,
        append_stream: *const fn (*anyopaque, []const u8, []const u8) anyerror!StreamEntry,
        read_stream: *const fn (*anyopaque, std.mem.Allocator, []const u8, u64, usize) anyerror![]StreamEntry,
        wait_stream: ?*const fn (*anyopaque, std.mem.Allocator, []const u8, u64, usize, u32) anyerror![]StreamEntry = null,
        set_stream_notify: ?*const fn (*anyopaque, ?StreamNotify) void = null,
        begin_transaction: *const fn (*anyopaque) anyerror!Transaction,
        commit_transaction: *const fn (*anyopaque, Transaction) anyerror!void,
        rollback_transaction: *const fn (*anyopaque, Transaction) anyerror!void,
        verify: *const fn (*anyopaque, std.mem.Allocator) anyerror![]VerificationIssue,
    };

    pub fn capabilities(self: Adapter) Capabilities {
        return self.vtable.capabilities(self.context);
    }

    pub fn putNode(self: Adapter, node: Node) !void {
        try self.vtable.put_node(self.context, node);
    }

    pub fn getNode(self: Adapter, allocator: std.mem.Allocator, qid: []const u8) !?Node {
        return self.vtable.get_node(self.context, allocator, qid);
    }

    pub fn freeNode(_: Adapter, allocator: std.mem.Allocator, node: Node) void {
        allocator.free(node.qid);
        allocator.free(node.label);
        allocator.free(node.properties_json);
    }

    pub fn putEdge(self: Adapter, edge: Edge) !void {
        try self.vtable.put_edge(self.context, edge);
    }

    pub fn deleteEdge(self: Adapter, from_qid: []const u8, to_qid: []const u8, edge_type: []const u8) !void {
        try self.vtable.delete_edge(self.context, from_qid, to_qid, edge_type);
    }

    pub fn findEdges(self: Adapter, allocator: std.mem.Allocator, query: EdgeQuery) ![]Edge {
        return self.vtable.find_edges(self.context, allocator, query);
    }

    pub fn freeEdges(_: Adapter, allocator: std.mem.Allocator, edges: []const Edge) void {
        for (edges) |edge| {
            allocator.free(edge.qid);
            allocator.free(edge.from_qid);
            allocator.free(edge.to_qid);
            allocator.free(edge.edge_type);
            allocator.free(edge.properties_json);
        }
        allocator.free(edges);
    }

    /// One page of the nodes `query` selects. See `NodeQuery`.
    pub fn findNodes(self: Adapter, allocator: std.mem.Allocator, query: NodeQuery) !NodePage {
        return self.vtable.find_nodes(self.context, allocator, query);
    }

    pub fn freeNodePage(_: Adapter, allocator: std.mem.Allocator, page: NodePage) void {
        for (page.qids) |qid| allocator.free(qid);
        allocator.free(page.qids);
    }

    /// Pages through every node `query` selects; `query.limit` is the page
    /// size.
    pub fn iterateNodes(self: Adapter, allocator: std.mem.Allocator, query: NodeQuery) NodeIterator {
        return .{ .store = self, .allocator = allocator, .query = query };
    }

    /// Empty `query.text` enumerates nodes; maintenance paths should use
    /// `findNodes`, which pages and filters by label and property.
    pub fn fullTextSearch(self: Adapter, allocator: std.mem.Allocator, query: FullTextQuery) ![]SearchHit {
        return self.vtable.full_text_search(self.context, allocator, query);
    }

    pub fn embedText(self: Adapter, allocator: std.mem.Allocator, text: []const u8) ![]f32 {
        return self.vtable.embed_text(self.context, allocator, text);
    }

    /// Embeds `texts` in batched requests ahead of the putNode calls that will
    /// index them; a putNode whose index text exactly matches a prefetched text
    /// reuses that vector instead of making its own request. Best effort: a
    /// text left unembedded by an error is embedded by putNode as before.
    /// Vectors stay cached until `clearPrefetchedEmbeddings`.
    pub fn prefetchEmbeddings(self: Adapter, texts: []const []const u8) !void {
        return self.vtable.prefetch_embeddings(self.context, texts);
    }

    pub fn clearPrefetchedEmbeddings(self: Adapter) void {
        self.vtable.clear_prefetched_embeddings(self.context);
    }

    pub fn vectorSearch(self: Adapter, allocator: std.mem.Allocator, query: VectorQuery) ![]SearchHit {
        return self.vtable.vector_search(self.context, allocator, query);
    }

    pub fn personalizedPageRank(self: Adapter, allocator: std.mem.Allocator, query: PprQuery) ![]PprHit {
        const ppr_fn = self.vtable.graph_ppr orelse return error.Unsupported;
        return ppr_fn(self.context, allocator, query);
    }

    pub fn retrieveGraphContext(self: Adapter, allocator: std.mem.Allocator, query: GraphContextQuery) ![]PprHit {
        const ctx_fn = self.vtable.retrieve_graph_context orelse return error.Unsupported;
        return ctx_fn(self.context, allocator, query);
    }

    pub fn freePprHits(_: Adapter, allocator: std.mem.Allocator, hits: []const PprHit) void {
        for (hits) |hit| allocator.free(hit.qid);
        allocator.free(hits);
    }

    pub fn detectCommunities(self: Adapter, allocator: std.mem.Allocator, query: CommunityQuery) ![]CommunityHit {
        const comm_fn = self.vtable.detect_communities orelse return error.Unsupported;
        return comm_fn(self.context, allocator, query);
    }

    pub fn freeCommunityHits(_: Adapter, allocator: std.mem.Allocator, hits: []const CommunityHit) void {
        for (hits) |hit| allocator.free(hit.qid);
        allocator.free(hits);
    }

    pub fn resolveEntity(self: Adapter, allocator: std.mem.Allocator, query: EntityResolveQuery) !?EntityResolveResult {
        const resolve_fn = self.vtable.resolve_entity orelse return null;
        return resolve_fn(self.context, allocator, query);
    }

    pub fn freeEntityResolveResult(_: Adapter, allocator: std.mem.Allocator, res: EntityResolveResult) void {
        allocator.free(res.qid);
        allocator.free(res.canonical_name);
    }

    pub fn engineMetricsJson(self: Adapter, allocator: std.mem.Allocator) !?[]u8 {
        const metrics_fn = self.vtable.engine_metrics_json orelse return null;
        return metrics_fn(self.context, allocator);
    }

    pub fn backingAllocator(self: Adapter) std.mem.Allocator {
        if (self.vtable.backing_allocator) |alloc_fn| {
            return alloc_fn(self.context);
        }
        return std.heap.page_allocator;
    }

    pub fn forkAdapter(self: Adapter, allocator: std.mem.Allocator) !Adapter {
        const fork_fn = self.vtable.fork_adapter orelse return error.Unsupported;
        return fork_fn(self.context, allocator);
    }

    pub fn destroyForkAdapter(self: Adapter, allocator: std.mem.Allocator) void {
        if (self.vtable.destroy_fork_adapter) |destroy_fn| {
            destroy_fn(self.context, allocator);
        }
    }

    pub fn diffAdapter(self: Adapter, base: Adapter, allocator: std.mem.Allocator) !BranchDiff {
        const diff_fn = self.vtable.diff_adapter orelse return error.Unsupported;
        if (self.vtable != base.vtable) return error.InvalidRequest;
        return diff_fn(self.context, base.context, allocator);
    }

    pub fn mergeForkAdapter(self: Adapter, fork: Adapter, allocator: std.mem.Allocator) !BranchMergeStats {
        const merge_fn = self.vtable.merge_fork_adapter orelse return error.Unsupported;
        if (self.vtable != fork.vtable) return error.InvalidRequest;
        return merge_fn(self.context, fork.context, allocator);
    }

    pub fn appendStream(self: Adapter, stream: []const u8, payload_json: []const u8) !StreamEntry {
        return self.vtable.append_stream(self.context, stream, payload_json);
    }

    pub fn readStream(
        self: Adapter,
        allocator: std.mem.Allocator,
        stream: []const u8,
        after_sequence: u64,
        limit: usize,
    ) ![]StreamEntry {
        return self.vtable.read_stream(self.context, allocator, stream, after_sequence, limit);
    }

    /// Reads up to `limit` stream records after `after_sequence`, waiting up to
    /// `timeout_ms` for a commit wakeup when no matching records are immediately
    /// available. Returns an empty slice when `timeout_ms` elapses.
    pub fn waitForStream(
        self: Adapter,
        allocator: std.mem.Allocator,
        stream: []const u8,
        after_sequence: u64,
        limit: usize,
        timeout_ms: u32,
    ) ![]StreamEntry {
        if (self.vtable.wait_stream) |wait_fn| {
            return wait_fn(self.context, allocator, stream, after_sequence, limit, timeout_ms);
        }
        return self.vtable.read_stream(self.context, allocator, stream, after_sequence, limit);
    }

    /// Registers or clears a callback invoked when a stream entry is committed.
    pub fn setStreamNotify(self: Adapter, notify: ?StreamNotify) void {
        if (self.vtable.set_stream_notify) |set_fn| {
            set_fn(self.context, notify);
        }
    }

    pub fn beginTransaction(self: Adapter) !Transaction {
        return self.vtable.begin_transaction(self.context);
    }

    pub fn commitTransaction(self: Adapter, tx: Transaction) !void {
        try self.vtable.commit_transaction(self.context, tx);
    }

    pub fn rollbackTransaction(self: Adapter, tx: Transaction) !void {
        try self.vtable.rollback_transaction(self.context, tx);
    }

    pub fn verify(self: Adapter, allocator: std.mem.Allocator) ![]VerificationIssue {
        return self.vtable.verify(self.context, allocator);
    }
};

/// Shared `findNodes` checks that every adapter's tests run against an empty
/// store, so both backends honor one contract.
pub fn expectFindNodesContract(store: Adapter) !void {
    const allocator = std.testing.allocator;
    try store.putNode(.{ .qid = "q_fact_1", .label = "Fact", .properties_json = "{\"slotKey\":\"project.package_manager\",\"state\":\"current\",\"kind\":\"fact\"}" });
    try store.putNode(.{ .qid = "q_msg_2", .label = "Message", .properties_json = "{\"content\":\"we use pnpm\",\"kind\":\"message\"}" });
    try store.putNode(.{ .qid = "q_fact_3", .label = "Fact", .properties_json = "{\"slotKey\":\"project.package_manager\",\"state\":\"superseded\",\"kind\":\"fact\"}" });
    try store.putNode(.{ .qid = "q_card_4", .label = "MemoryCard", .properties_json = "{\"slotKey\":\"project.package_manager\",\"state\":\"current\",\"cardKind\":\"fact\"}" });
    try store.putNode(.{ .qid = "q_core_5", .label = "Core", .properties_json = "{\"blockKey\":\"project_summary\",\"slotKey\":\"\"}" });

    const slot = PropertyMatch{ .name = "slotKey", .value = "project.package_manager" };
    const current = PropertyMatch{ .name = "state", .value = "current" };
    try expectPage(store, .{ .where = &.{slot} }, &.{ "q_fact_1", "q_fact_3", "q_card_4" });
    try expectPage(store, .{ .where = &.{ slot, current } }, &.{ "q_fact_1", "q_card_4" });
    try expectPage(store, .{ .where = &.{ current, slot } }, &.{ "q_fact_1", "q_card_4" });
    try expectPage(store, .{ .label = "Fact", .where = &.{slot} }, &.{ "q_fact_1", "q_fact_3" });
    try expectPage(store, .{ .where = &.{slot}, .order = .newest_first }, &.{ "q_card_4", "q_fact_3", "q_fact_1" });
    try expectPage(store, .{ .label = "Core" }, &.{"q_core_5"});
    try expectPage(store, .{}, &.{ "q_fact_1", "q_msg_2", "q_fact_3", "q_card_4", "q_core_5" });
    // Unindexed properties are matched by a scan.
    try expectPage(store, .{ .where = &.{.{ .name = "kind", .value = "fact" }} }, &.{ "q_fact_1", "q_fact_3" });
    // Empty values and empty properties never match.
    try expectPage(store, .{ .where = &.{.{ .name = "slotKey", .value = "" }} }, &.{});
    try expectPage(store, .{ .where = &.{.{ .name = "slotKey", .value = "missing" }} }, &.{});
    try expectPage(store, .{ .where = &.{slot}, .limit = 0 }, &.{});

    // Paging walks every match, forwards and backwards.
    for ([_]Query.Order{ .oldest_first, .newest_first }) |order| {
        var seen = std.ArrayList([]const u8).empty;
        defer {
            for (seen.items) |qid| allocator.free(qid);
            seen.deinit(allocator);
        }
        var query = Query{ .where = &.{slot}, .limit = 1, .order = order };
        var pages: usize = 0;
        while (true) {
            const page = try store.findNodes(allocator, query);
            defer store.freeNodePage(allocator, page);
            pages += 1;
            try std.testing.expect(page.qids.len <= 1);
            for (page.qids) |qid| try seen.append(allocator, try allocator.dupe(u8, qid));
            query.after = page.next orelse break;
        }
        try std.testing.expectEqual(@as(usize, 3), seen.items.len);
        try std.testing.expect(pages >= 3);
        const first: []const u8 = if (order == .oldest_first) "q_fact_1" else "q_card_4";
        try std.testing.expectEqualStrings(first, seen.items[0]);
    }

    // The iterator pages to the end.
    var iterator = store.iterateNodes(allocator, .{ .where = &.{slot}, .limit = 2 });
    defer iterator.deinit();
    var count: usize = 0;
    while (try iterator.next()) |_| count += 1;
    try std.testing.expectEqual(@as(usize, 3), count);

    // Rewrites move nodes between values but keep their creation position.
    try store.putNode(.{ .qid = "q_fact_1", .label = "Fact", .properties_json = "{\"slotKey\":\"project.package_manager\",\"state\":\"superseded\"}" });
    try expectPage(store, .{ .where = &.{ slot, current } }, &.{"q_card_4"});
    try expectPage(store, .{ .label = "Fact", .where = &.{slot} }, &.{ "q_fact_1", "q_fact_3" });
    // A tombstone carries no slot, so it leaves the slot's results.
    try store.putNode(.{ .qid = "q_fact_3", .label = "Fact", .properties_json = "{\"kind\":\"tombstone\",\"deleted\":true,\"state\":\"deleted\"}" });
    try expectPage(store, .{ .where = &.{slot} }, &.{ "q_fact_1", "q_card_4" });
    try expectPage(store, .{ .where = &.{.{ .name = "state", .value = "deleted" }} }, &.{"q_fact_3"});
}

const Query = NodeQuery;

fn expectPage(store: Adapter, query: NodeQuery, expected: []const []const u8) !void {
    const page = try store.findNodes(std.testing.allocator, query);
    defer store.freeNodePage(std.testing.allocator, page);
    errdefer {
        std.debug.print("expected:", .{});
        for (expected) |qid| std.debug.print(" {s}", .{qid});
        std.debug.print("\nactual:  ", .{});
        for (page.qids) |qid| std.debug.print(" {s}", .{qid});
        std.debug.print("\n", .{});
    }
    try std.testing.expectEqual(expected.len, page.qids.len);
    for (expected, page.qids) |want, got| try std.testing.expectEqualStrings(want, got);
}
