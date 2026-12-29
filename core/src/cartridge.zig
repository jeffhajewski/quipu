//! Portable Memory Cartridges (`exportCartridge`, `inspectCartridge`) and
//! Multi-DB Read Federation (`FederatedStore`) over read-only `.lattice` mounts.
const std = @import("std");
const build_options = @import("build_options");
const daemon = @import("daemon.zig");
const lattice_storage = if (build_options.enable_lattice) @import("lattice_storage.zig") else struct {};
const schema = @import("schema.zig");
const storage = @import("storage.zig");

const Value = std.json.Value;
const ObjectMap = std.json.ObjectMap;

pub const cartridge_meta_qid = "q_cartridge_meta";
pub const cartridge_meta_label = "CartridgeMeta";
pub const default_cartridge_version = "1.0.0";

pub const CartridgeScope = struct {
    tenant_id: ?[]const u8 = null,
    user_id: ?[]const u8 = null,
    agent_id: ?[]const u8 = null,
    project_id: ?[]const u8 = null,

    pub fn matchesObject(self: CartridgeScope, props: *const ObjectMap) bool {
        if (self.tenant_id) |expected| {
            const actual = jsonStringField(props, "tenantId") orelse return false;
            if (!std.mem.eql(u8, actual, expected)) return false;
        }
        if (self.user_id) |expected| {
            const actual = jsonStringField(props, "userId") orelse return false;
            if (!std.mem.eql(u8, actual, expected)) return false;
        }
        if (self.agent_id) |expected| {
            const actual = jsonStringField(props, "agentId") orelse return false;
            if (!std.mem.eql(u8, actual, expected)) return false;
        }
        if (self.project_id) |expected| {
            const actual = jsonStringField(props, "projectId") orelse return false;
            if (!std.mem.eql(u8, actual, expected)) return false;
        }
        return true;
    }
};

pub const ExportOptions = struct {
    cartridge_id: ?[]const u8 = null,
    name: ?[]const u8 = null,
    version: []const u8 = default_cartridge_version,
    created_at: ?[]const u8 = null,
    include_raw: bool = false,
    scope: CartridgeScope = .{},
    encryption_key: ?[]const u8 = null,
};

pub const ExportResult = struct {
    path: []u8,
    cartridgeId: []u8,
    name: []u8,
    version: []u8,
    createdAt: []u8,
    nodeCount: usize,
    edgeCount: usize,
    includeRaw: bool,

    pub fn deinit(self: ExportResult, allocator: std.mem.Allocator) void {
        allocator.free(self.path);
        allocator.free(self.cartridgeId);
        allocator.free(self.name);
        allocator.free(self.version);
        allocator.free(self.createdAt);
    }
};

pub const LabelCount = struct {
    label: []u8,
    count: usize,
};

pub const InspectResult = struct {
    path: []u8,
    cartridgeId: []u8,
    name: []u8,
    version: []u8,
    createdAt: []u8,
    includeRaw: bool,
    nodeCount: usize,
    edgeCount: usize,
    labelCounts: []LabelCount,

    pub fn deinit(self: InspectResult, allocator: std.mem.Allocator) void {
        allocator.free(self.path);
        allocator.free(self.cartridgeId);
        allocator.free(self.name);
        allocator.free(self.version);
        allocator.free(self.createdAt);
        for (self.labelCounts) |lc| allocator.free(lc.label);
        allocator.free(self.labelCounts);
    }
};

pub const MountedCartridgeSummary = struct {
    path: []u8,
    cartridgeId: []u8,
    name: []u8,
    version: []u8,
    nodeCount: usize,
    edgeCount: usize,
    includeRaw: bool,
    readOnly: bool = true,

    pub fn deinit(self: MountedCartridgeSummary, allocator: std.mem.Allocator) void {
        allocator.free(self.path);
        allocator.free(self.cartridgeId);
        allocator.free(self.name);
        allocator.free(self.version);
    }
};

/// Verified shareable derived knowledge labels eligible for cartridge export.
fn isShareableDerivedLabel(label: []const u8) bool {
    const shareable = [_][]const u8{
        "Playbook",
        "CausalRule",
        "Procedure",
        "Fact",
        "Preference",
        "Mechanism",
        "Hypothesis",
        "Entity",
        "Core",
        "Pattern",
        "Summary",
        "Inquiry",
        "Contradiction",
        "MemoryCard",
    };
    for (shareable) |allowed| {
        if (std.mem.eql(u8, label, allowed)) return true;
    }
    return false;
}

fn isShareableRawLabel(label: []const u8) bool {
    return std.mem.eql(u8, label, "Message") or std.mem.eql(u8, label, "Chunk");
}

fn isRestrictedPrivacyClass(privacy_class: ?[]const u8) bool {
    const raw = std.mem.trim(u8, privacy_class orelse return false, " \t\r\n");
    if (raw.len == 0) return false;
    return std.ascii.eqlIgnoreCase(raw, "secret") or
        std.ascii.eqlIgnoreCase(raw, "private") or
        std.ascii.eqlIgnoreCase(raw, "local_only") or
        std.ascii.eqlIgnoreCase(raw, "local-only");
}

fn isExcludedLifecycleState(state: ?[]const u8) bool {
    const raw = std.mem.trim(u8, state orelse return false, " \t\r\n");
    if (raw.len == 0) return false;
    return std.ascii.eqlIgnoreCase(raw, "deleted") or
        std.ascii.eqlIgnoreCase(raw, "retracted") or
        std.ascii.eqlIgnoreCase(raw, "superseded") or
        std.ascii.eqlIgnoreCase(raw, "retired");
}

fn isInternalMountHiddenLabel(label: []const u8) bool {
    return std.mem.eql(u8, label, "Schema") or
        std.mem.eql(u8, label, "Migration") or
        std.mem.eql(u8, label, cartridge_meta_label) or
        std.mem.eql(u8, label, "Job") or
        std.mem.eql(u8, label, "Retrieval") or
        std.mem.eql(u8, label, "RetrievalEvent") or
        std.mem.eql(u8, label, "Feedback") or
        std.mem.eql(u8, label, "AuditEvent") or
        std.mem.eql(u8, label, "Idempotency");
}

fn sourceNodeIsRestricted(
    arena: std.mem.Allocator,
    source_store: storage.Adapter,
    cache: *std.StringHashMap(bool),
    qid: []const u8,
) !bool {
    if (cache.get(qid)) |cached| return cached;
    const node = (try source_store.getNode(arena, qid)) orelse {
        try cache.put(try arena.dupe(u8, qid), false);
        return false;
    };
    const parsed = std.json.parseFromSliceLeaky(Value, arena, node.properties_json, .{}) catch {
        try cache.put(try arena.dupe(u8, qid), false);
        return false;
    };
    if (parsed != .object) {
        try cache.put(try arena.dupe(u8, qid), false);
        return false;
    }
    const obj = parsed.object;
    const restricted = (jsonBoolField(&obj, "deleted") orelse false) or
        isRestrictedPrivacyClass(jsonStringField(&obj, "privacyClass"));
    try cache.put(try arena.dupe(u8, qid), restricted);
    return restricted;
}

/// Sanitizes exported node properties when `include_raw == false`: strips or
/// redacts raw `quote` / `evidenceQuote` / `evidence` quotes whose source
/// `evidenceQid` message in `source_store` was `secret`, `private`, or `local_only`.
fn sanitizeExportedProperties(
    arena: std.mem.Allocator,
    source_store: storage.Adapter,
    restricted_cache: *std.StringHashMap(bool),
    props_obj: *const ObjectMap,
    include_raw: bool,
) ![]const u8 {
    if (include_raw) {
        return stringifyAlloc(arena, Value{ .object = props_obj.* });
    }

    var any_restricted_ev = false;
    if (jsonStringField(props_obj, "evidenceQid")) |eq| {
        if (try sourceNodeIsRestricted(arena, source_store, restricted_cache, eq)) {
            any_restricted_ev = true;
        }
    }
    if (props_obj.get("evidenceQids")) |eqs_val| {
        if (eqs_val == .array) {
            for (eqs_val.array.items) |v| {
                if (v == .string) {
                    if (try sourceNodeIsRestricted(arena, source_store, restricted_cache, v.string)) {
                        any_restricted_ev = true;
                    }
                }
            }
        }
    }
    if (props_obj.get("evidence")) |ev_arr_val| {
        if (ev_arr_val == .array) {
            for (ev_arr_val.array.items) |ev_item| {
                if (ev_item == .object) {
                    if (jsonStringField(&ev_item.object, "qid")) |eq| {
                        if (try sourceNodeIsRestricted(arena, source_store, restricted_cache, eq)) {
                            any_restricted_ev = true;
                        }
                    }
                }
            }
        }
    }

    if (!any_restricted_ev) {
        return stringifyAlloc(arena, Value{ .object = props_obj.* });
    }

    var sanitized: ObjectMap = .empty;
    var it = props_obj.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        const val = kv.value_ptr.*;
        if (std.mem.eql(u8, key, "quote") or std.mem.eql(u8, key, "evidenceQuote")) {
            continue;
        }
        if (std.mem.eql(u8, key, "evidenceQid")) {
            if (val == .string and try sourceNodeIsRestricted(arena, source_store, restricted_cache, val.string)) {
                continue;
            }
        }
        if (std.mem.eql(u8, key, "evidenceQids") and val == .array) {
            var clean_qids = std.json.Array.init(arena);
            for (val.array.items) |item| {
                if (item == .string and try sourceNodeIsRestricted(arena, source_store, restricted_cache, item.string)) {
                    continue;
                }
                try clean_qids.append(item);
            }
            try sanitized.put(arena, key, .{ .array = clean_qids });
            continue;
        }
        if (std.mem.eql(u8, key, "evidence") and val == .array) {
            var clean_ev = std.json.Array.init(arena);
            for (val.array.items) |ev_item| {
                if (ev_item == .object) {
                    if (jsonStringField(&ev_item.object, "qid")) |eq| {
                        if (try sourceNodeIsRestricted(arena, source_store, restricted_cache, eq)) {
                            var redacted_obj: ObjectMap = .empty;
                            try redacted_obj.put(arena, "qid", .{ .string = eq });
                            try redacted_obj.put(arena, "quote", .{ .string = "[redacted]" });
                            try clean_ev.append(.{ .object = redacted_obj });
                            continue;
                        }
                    }
                }
                try clean_ev.append(ev_item);
            }
            try sanitized.put(arena, key, .{ .array = clean_ev });
            continue;
        }
        try sanitized.put(arena, key, val);
    }
    return stringifyAlloc(arena, Value{ .object = sanitized });
}

fn defaultCartridgeName(dest_db_path: []const u8) []const u8 {
    const base = std.fs.path.basename(dest_db_path);
    if (std.mem.endsWith(u8, base, ".lattice") and base.len > ".lattice".len) {
        return base[0 .. base.len - ".lattice".len];
    }
    return if (base.len > 0) base else "quipu-cartridge";
}

fn deleteIfPresent(io: std.Io, path: []const u8) void {
    if (std.fs.path.isAbsolute(path)) {
        std.Io.Dir.deleteFileAbsolute(io, path) catch {};
    } else {
        std.Io.Dir.cwd().deleteFile(io, path) catch {};
    }
}

/// Exports verified shareable knowledge nodes from `source_store` into a fresh
/// `.lattice` cartridge database at `dest_db_path` enforcing the Strict Privacy Gate.
pub fn exportCartridge(
    allocator: std.mem.Allocator,
    io: std.Io,
    source_store: storage.Adapter,
    dest_db_path: []const u8,
    opts: ExportOptions,
) !ExportResult {
    if (comptime !build_options.enable_lattice) {
        return error.Unsupported;
    }
    if (std.mem.trim(u8, dest_db_path, " \t\r\n").len == 0) {
        return error.InvalidRequest;
    }

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // Ensure a clean fresh destination database file.
    try daemon.ensureParentDir(io, dest_db_path);
    deleteIfPresent(io, dest_db_path);
    const wal_path = try std.fmt.allocPrint(arena, "{s}-wal", .{dest_db_path});
    deleteIfPresent(io, wal_path);
    const lock_path = try std.fmt.allocPrint(arena, "{s}.lock", .{dest_db_path});
    deleteIfPresent(io, lock_path);

    const src_caps = source_store.capabilities();
    const vec_dims: u16 = src_caps.vector_dimensions orelse 128;

    var dest_lattice = try lattice_storage.LatticeAdapter.open(allocator, dest_db_path, .{
        .io = io,
        .vector_dimensions = vec_dims,
        .embedding_provider = .hash,
        .encryption_key = opts.encryption_key,
    });
    defer dest_lattice.deinit();
    const dest_store = dest_lattice.adapter();

    try schema.ensure(allocator, dest_store);

    var restricted_cache = std.StringHashMap(bool).init(arena);
    var exported_qids = std.StringHashMap(void).init(arena);

    const tx = try dest_store.beginTransaction();
    errdefer dest_store.rollbackTransaction(tx) catch {};

    var node_count: usize = 0;
    {
        var it = source_store.iterateNodes(arena, .{});
        defer it.deinit();
        while (try it.next()) |qid| {
            if (std.mem.eql(u8, qid, schema.metadata_qid) or
                std.mem.eql(u8, qid, schema.initial_migration_qid) or
                std.mem.eql(u8, qid, cartridge_meta_qid))
            {
                continue;
            }
            const node = (try source_store.getNode(arena, qid)) orelse continue;
            if (isInternalMountHiddenLabel(node.label)) continue;

            const label_allowed = isShareableDerivedLabel(node.label) or
                (opts.include_raw and isShareableRawLabel(node.label));
            if (!label_allowed) continue;

            const parsed = std.json.parseFromSliceLeaky(Value, arena, node.properties_json, .{}) catch continue;
            if (parsed != .object) continue;
            const props = parsed.object;

            // Strict Privacy & Lifecycle Gate:
            if (jsonBoolField(&props, "deleted") orelse false) continue;
            if (isExcludedLifecycleState(jsonStringField(&props, "state"))) continue;
            if (isRestrictedPrivacyClass(jsonStringField(&props, "privacyClass"))) continue;
            if (!opts.scope.matchesObject(&props)) continue;

            const sanitized_props = try sanitizeExportedProperties(
                arena,
                source_store,
                &restricted_cache,
                &props,
                opts.include_raw,
            );

            try dest_store.putNode(.{
                .qid = node.qid,
                .label = node.label,
                .properties_json = sanitized_props,
            });
            try exported_qids.put(try arena.dupe(u8, node.qid), {});
            node_count += 1;
        }
    }

    var edge_count: usize = 0;
    {
        const all_edges = try source_store.findEdges(arena, .{ .limit = storage.unlimited });
        for (all_edges) |edge| {
            if (!exported_qids.contains(edge.from_qid)) continue;
            if (!exported_qids.contains(edge.to_qid)) continue;
            try dest_store.putEdge(edge);
            edge_count += 1;
        }
    }

    const effective_name = if (opts.name) |n|
        (if (std.mem.trim(u8, n, " \t\r\n").len > 0) std.mem.trim(u8, n, " \t\r\n") else defaultCartridgeName(dest_db_path))
    else
        defaultCartridgeName(dest_db_path);

    const created_at_str = if (opts.created_at) |ca|
        ca
    else blk: {
        const now_ms = std.Io.Timestamp.now(io, .real).toMilliseconds();
        break :blk try std.fmt.allocPrint(arena, "{d}", .{now_ms});
    };

    const cartridge_id_str = if (opts.cartridge_id) |cid|
        cid
    else blk: {
        var h = std.hash.Wyhash.init(0x5175_6970_7543_6172);
        h.update(effective_name);
        h.update(opts.version);
        h.update(std.mem.asBytes(&node_count));
        h.update(std.mem.asBytes(&edge_count));
        break :blk try std.fmt.allocPrint(arena, "cart_{x:0>16}", .{h.final()});
    };

    const meta_props = try stringifyAlloc(arena, .{
        .kind = "cartridge_meta",
        .cartridgeId = cartridge_id_str,
        .name = effective_name,
        .version = opts.version,
        .createdAt = created_at_str,
        .nodeCount = node_count,
        .edgeCount = edge_count,
        .includeRaw = opts.include_raw,
        .deleted = false,
    });
    try dest_store.putNode(.{
        .qid = cartridge_meta_qid,
        .label = cartridge_meta_label,
        .properties_json = meta_props,
    });

    try dest_store.commitTransaction(tx);

    return .{
        .path = try allocator.dupe(u8, dest_db_path),
        .cartridgeId = try allocator.dupe(u8, cartridge_id_str),
        .name = try allocator.dupe(u8, effective_name),
        .version = try allocator.dupe(u8, opts.version),
        .createdAt = try allocator.dupe(u8, created_at_str),
        .nodeCount = node_count,
        .edgeCount = edge_count,
        .includeRaw = opts.include_raw,
    };
}

/// Opens `db_path` in zero-lock `read_only = true` mode and returns cartridge
/// metadata alongside per-label live knowledge node counts.
pub fn inspectCartridge(
    allocator: std.mem.Allocator,
    io: std.Io,
    db_path: []const u8,
) !InspectResult {
    if (comptime !build_options.enable_lattice) {
        return error.Unsupported;
    }
    var reader = try lattice_storage.LatticeAdapter.open(allocator, db_path, .{
        .io = io,
        .read_only = true,
    });
    defer reader.deinit();
    return inspectStoreAdapter(allocator, reader.adapter(), db_path);
}

fn inspectStoreAdapter(
    allocator: std.mem.Allocator,
    store: storage.Adapter,
    db_path: []const u8,
) !InspectResult {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var cartridge_id: []const u8 = "unpacked_store";
    var name: []const u8 = defaultCartridgeName(db_path);
    var version: []const u8 = default_cartridge_version;
    var created_at: []const u8 = "";
    var include_raw = false;

    if (try store.getNode(arena, cartridge_meta_qid)) |meta_node| {
        if (std.json.parseFromSliceLeaky(Value, arena, meta_node.properties_json, .{})) |parsed| {
            if (parsed == .object) {
                const m = parsed.object;
                if (jsonStringField(&m, "cartridgeId")) |v| cartridge_id = v;
                if (jsonStringField(&m, "name")) |v| name = v;
                if (jsonStringField(&m, "version")) |v| version = v;
                if (jsonStringField(&m, "createdAt")) |v| created_at = v;
                if (jsonBoolField(&m, "includeRaw")) |v| include_raw = v;
            }
        } else |_| {}
    }

    var counts_by_label = std.StringHashMap(usize).init(arena);
    var knowledge_nodes: usize = 0;

    var it = store.iterateNodes(arena, .{});
    defer it.deinit();
    while (try it.next()) |qid| {
        const node = (try store.getNode(arena, qid)) orelse continue;
        if (std.mem.eql(u8, node.label, "Schema") or
            std.mem.eql(u8, node.label, "Migration") or
            std.mem.eql(u8, node.label, cartridge_meta_label))
        {
            continue;
        }
        if (std.json.parseFromSliceLeaky(Value, arena, node.properties_json, .{})) |parsed| {
            if (parsed == .object and (jsonBoolField(&parsed.object, "deleted") orelse false)) {
                continue;
            }
        } else |_| {}

        knowledge_nodes += 1;
        const prev = counts_by_label.get(node.label) orelse 0;
        if (prev == 0) {
            try counts_by_label.put(try arena.dupe(u8, node.label), 1);
        } else {
            try counts_by_label.put(node.label, prev + 1);
        }
    }

    const edges = try store.findEdges(arena, .{ .limit = storage.unlimited });

    var label_counts = std.ArrayList(LabelCount).empty;
    errdefer {
        for (label_counts.items) |lc| allocator.free(lc.label);
        label_counts.deinit(allocator);
    }
    var cit = counts_by_label.iterator();
    while (cit.next()) |entry| {
        const dup_lbl = try allocator.dupe(u8, entry.key_ptr.*);
        errdefer allocator.free(dup_lbl);
        try label_counts.append(allocator, .{
            .label = dup_lbl,
            .count = entry.value_ptr.*,
        });
    }
    std.mem.sort(LabelCount, label_counts.items, {}, struct {
        fn less(_: void, a: LabelCount, b: LabelCount) bool {
            return std.mem.order(u8, a.label, b.label) == .lt;
        }
    }.less);

    return .{
        .path = try allocator.dupe(u8, db_path),
        .cartridgeId = try allocator.dupe(u8, cartridge_id),
        .name = try allocator.dupe(u8, name),
        .version = try allocator.dupe(u8, version),
        .createdAt = try allocator.dupe(u8, created_at),
        .includeRaw = include_raw,
        .nodeCount = knowledge_nodes,
        .edgeCount = edges.len,
        .labelCounts = try label_counts.toOwnedSlice(allocator),
    };
}

// ============================================================================
// Multi-DB Read Federation (`FederatedStore`)
// ============================================================================

const LatticeAdapterType = if (build_options.enable_lattice) lattice_storage.LatticeAdapter else struct {};

pub const MountedCartridge = struct {
    path: []u8,
    cartridge_id: []u8,
    name: []u8,
    version: []u8,
    node_count: usize,
    edge_count: usize,
    include_raw: bool,
    adapter: storage.Adapter,
    owned_lattice: ?*LatticeAdapterType = null,

    fn deinit(self: *MountedCartridge, allocator: std.mem.Allocator) void {
        if (comptime build_options.enable_lattice) {
            if (self.owned_lattice) |lat| {
                lat.deinit();
                allocator.destroy(lat);
                self.owned_lattice = null;
            }
        }
        allocator.free(self.path);
        allocator.free(self.cartridge_id);
        allocator.free(self.name);
        allocator.free(self.version);
    }
};

pub const FederatedStore = struct {
    allocator: std.mem.Allocator,
    primary: storage.Adapter,
    mounts: []MountedCartridge,

    /// Opens each path in `mount_paths` via `LatticeAdapter.open(..., .{ .read_only = true })`
    /// (zero write locks!) and wraps `primary` + `mounts` in a single `storage.Adapter`.
    pub fn open(
        allocator: std.mem.Allocator,
        io: std.Io,
        primary: storage.Adapter,
        mount_paths: []const []const u8,
        encryption_key: ?[]const u8,
    ) !FederatedStore {
        if (comptime !build_options.enable_lattice) {
            if (mount_paths.len > 0) return error.Unsupported;
            return .{
                .allocator = allocator,
                .primary = primary,
                .mounts = try allocator.alloc(MountedCartridge, 0),
            };
        }

        var list = std.ArrayList(MountedCartridge).empty;
        errdefer {
            for (list.items) |*m| m.deinit(allocator);
            list.deinit(allocator);
        }

        for (mount_paths) |raw_path| {
            const trimmed = std.mem.trim(u8, raw_path, " \t\r\n");
            if (trimmed.len == 0) continue;

            const lat_ptr = try allocator.create(lattice_storage.LatticeAdapter);
            errdefer allocator.destroy(lat_ptr);
            lat_ptr.* = try lattice_storage.LatticeAdapter.open(allocator, trimmed, .{
                .io = io,
                .read_only = true,
                .encryption_key = encryption_key,
            });
            errdefer lat_ptr.deinit();

            const m_adapter = lat_ptr.adapter();
            var inspect = try inspectStoreAdapter(allocator, m_adapter, trimmed);
            defer inspect.deinit(allocator);

            const path_dup = try allocator.dupe(u8, trimmed);
            errdefer allocator.free(path_dup);
            const id_dup = try allocator.dupe(u8, inspect.cartridgeId);
            errdefer allocator.free(id_dup);
            const name_dup = try allocator.dupe(u8, inspect.name);
            errdefer allocator.free(name_dup);
            const ver_dup = try allocator.dupe(u8, inspect.version);
            errdefer allocator.free(ver_dup);

            try list.append(allocator, .{
                .path = path_dup,
                .cartridge_id = id_dup,
                .name = name_dup,
                .version = ver_dup,
                .node_count = inspect.nodeCount,
                .edge_count = inspect.edgeCount,
                .include_raw = inspect.includeRaw,
                .adapter = m_adapter,
                .owned_lattice = lat_ptr,
            });
        }

        return .{
            .allocator = allocator,
            .primary = primary,
            .mounts = try list.toOwnedSlice(allocator),
        };
    }

    pub fn deinit(self: *FederatedStore) void {
        for (self.mounts) |*m| m.deinit(self.allocator);
        self.allocator.free(self.mounts);
        self.mounts = &.{};
    }

    pub fn adapter(self: *FederatedStore) storage.Adapter {
        return .{
            .context = self,
            .vtable = &vtable,
        };
    }

    fn ctx(raw: *anyopaque) *FederatedStore {
        return @ptrCast(@alignCast(raw));
    }

    fn primaryHasQid(self: *FederatedStore, arena: std.mem.Allocator, qid: []const u8) !bool {
        if (try self.primary.getNode(arena, qid)) |_| {
            return true;
        }
        return false;
    }

    fn isWildcardMountScopeProp(name: []const u8) bool {
        return std.mem.eql(u8, name, "projectId") or
            std.mem.eql(u8, name, "userId") or
            std.mem.eql(u8, name, "agentId") or
            std.mem.eql(u8, name, "scopeKey");
    }

    fn stripMountScopeFilter(sf: ?storage.PropertyMatch) ?storage.PropertyMatch {
        const filter = sf orelse return null;
        if (isWildcardMountScopeProp(filter.name)) return null;
        return filter;
    }

    /// Injects `"cartridgeMounted":true` into a mounted node's `properties_json`
    /// so `Runtime`'s scope checks treat explicitly mounted cartridge knowledge
    /// as cross-project readable while `memory.sleep.run` never retires it.
    fn tagMountedPropertiesJson(allocator: std.mem.Allocator, props_json: []const u8, cartridge_id: []const u8) ![]u8 {
        if (std.mem.indexOf(u8, props_json, "\"cartridgeMounted\":true") != null) {
            return allocator.dupe(u8, props_json);
        }
        const trimmed = std.mem.trimEnd(u8, props_json, " \t\r\n");
        if (trimmed.len >= 2 and trimmed[0] == '{' and trimmed[trimmed.len - 1] == '}') {
            const inner = std.mem.trim(u8, trimmed[1 .. trimmed.len - 1], " \t\r\n");
            if (inner.len == 0) {
                return std.fmt.allocPrint(
                    allocator,
                    "{{\"cartridgeMounted\":true,\"cartridgeSource\":\"{s}\"}}",
                    .{cartridge_id},
                );
            }
            return std.fmt.allocPrint(
                allocator,
                "{s},\"cartridgeMounted\":true,\"cartridgeSource\":\"{s}\"}}",
                .{ trimmed[0 .. trimmed.len - 1], cartridge_id },
            );
        }
        return allocator.dupe(u8, props_json);
    }

    // ------------------------------------------------------------------------
    // `storage.Adapter` VTable Implementation
    // ------------------------------------------------------------------------

    fn capabilities(context: *anyopaque) storage.Capabilities {
        return ctx(context).primary.capabilities();
    }

    // 100% of mutating methods delegate strictly to `primary`!
    fn putNode(context: *anyopaque, node: storage.Node) anyerror!void {
        return ctx(context).primary.putNode(node);
    }

    fn putEdge(context: *anyopaque, edge: storage.Edge) anyerror!void {
        return ctx(context).primary.putEdge(edge);
    }

    fn deleteEdge(context: *anyopaque, from_qid: []const u8, to_qid: []const u8, edge_type: []const u8) anyerror!void {
        return ctx(context).primary.deleteEdge(from_qid, to_qid, edge_type);
    }

    fn appendStream(context: *anyopaque, stream: []const u8, payload_json: []const u8) anyerror!storage.StreamEntry {
        return ctx(context).primary.appendStream(stream, payload_json);
    }

    fn readStream(context: *anyopaque, allocator: std.mem.Allocator, stream: []const u8, after_sequence: u64, limit: usize) anyerror![]storage.StreamEntry {
        return ctx(context).primary.readStream(allocator, stream, after_sequence, limit);
    }

    fn waitStream(context: *anyopaque, allocator: std.mem.Allocator, stream: []const u8, after_sequence: u64, limit: usize, timeout_ms: u32) anyerror![]storage.StreamEntry {
        return ctx(context).primary.waitForStream(allocator, stream, after_sequence, limit, timeout_ms);
    }

    fn setStreamNotify(context: *anyopaque, notify: ?storage.StreamNotify) void {
        ctx(context).primary.setStreamNotify(notify);
    }

    fn beginTransaction(context: *anyopaque) anyerror!storage.Transaction {
        return ctx(context).primary.beginTransaction();
    }

    fn commitTransaction(context: *anyopaque, tx: storage.Transaction) anyerror!void {
        return ctx(context).primary.commitTransaction(tx);
    }

    fn rollbackTransaction(context: *anyopaque, tx: storage.Transaction) anyerror!void {
        return ctx(context).primary.rollbackTransaction(tx);
    }

    fn verify(context: *anyopaque, allocator: std.mem.Allocator) anyerror![]storage.VerificationIssue {
        return ctx(context).primary.verify(allocator);
    }

    fn embedText(context: *anyopaque, allocator: std.mem.Allocator, text: []const u8) anyerror![]f32 {
        return ctx(context).primary.embedText(allocator, text);
    }

    fn prefetchEmbeddings(context: *anyopaque, texts: []const []const u8) anyerror!void {
        return ctx(context).primary.prefetchEmbeddings(texts);
    }

    fn clearPrefetchedEmbeddings(context: *anyopaque) void {
        ctx(context).primary.clearPrefetchedEmbeddings();
    }

    fn backingAllocator(context: *anyopaque) std.mem.Allocator {
        return ctx(context).primary.backingAllocator();
    }

    fn engineMetricsJson(context: *anyopaque, allocator: std.mem.Allocator) anyerror!?[]u8 {
        return ctx(context).primary.engineMetricsJson(allocator);
    }

    // Read methods: `primary` first (local overrides win!), then mounted cartridges.
    fn getNode(context: *anyopaque, allocator: std.mem.Allocator, qid: []const u8) anyerror!?storage.Node {
        const self = ctx(context);
        if (try self.primary.getNode(allocator, qid)) |primary_node| {
            return primary_node;
        }
        if (std.mem.eql(u8, qid, schema.metadata_qid) or
            std.mem.eql(u8, qid, schema.initial_migration_qid) or
            std.mem.eql(u8, qid, cartridge_meta_qid))
        {
            return null;
        }
        for (self.mounts) |mount| {
            if (try mount.adapter.getNode(allocator, qid)) |m_node| {
                if (isInternalMountHiddenLabel(m_node.label)) {
                    mount.adapter.freeNode(allocator, m_node);
                    continue;
                }
                const tagged = tagMountedPropertiesJson(allocator, m_node.properties_json, mount.cartridge_id) catch |err| {
                    mount.adapter.freeNode(allocator, m_node);
                    return err;
                };
                allocator.free(m_node.properties_json);
                return .{
                    .qid = m_node.qid,
                    .label = m_node.label,
                    .properties_json = tagged,
                };
            }
        }
        return null;
    }

    fn findNodes(context: *anyopaque, allocator: std.mem.Allocator, query: storage.NodeQuery) anyerror!storage.NodePage {
        const self = ctx(context);
        if (self.mounts.len == 0) {
            return self.primary.findNodes(allocator, query);
        }
        for (query.where) |match| {
            if (match.value.len == 0) return .{ .qids = try allocator.alloc([]u8, 0), .next = null };
        }
        if (query.limit == 0) return .{ .qids = try allocator.alloc([]u8, 0), .next = null };

        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        var seen = std.StringHashMap(void).init(arena);
        var all_qids = std.ArrayList([]const u8).empty;

        // 1. Collect all matching `primary` QIDs in requested order.
        {
            var p_it = self.primary.iterateNodes(arena, .{
                .label = query.label,
                .where = query.where,
                .order = query.order,
            });
            defer p_it.deinit();
            while (try p_it.next()) |pqid| {
                if (!seen.contains(pqid)) {
                    const dup = try arena.dupe(u8, pqid);
                    try seen.put(dup, {});
                    try all_qids.append(arena, dup);
                }
            }
        }

        // 2. Collect matching QIDs from each mounted cartridge (unless label is internal or overridden in `primary`).
        const skip_mounts = if (query.label) |lbl| isInternalMountHiddenLabel(lbl) else false;
        if (!skip_mounts) {
            var mount_where = std.ArrayList(storage.PropertyMatch).empty;
            for (query.where) |wm| {
                if (isWildcardMountScopeProp(wm.name)) continue;
                try mount_where.append(arena, wm);
            }

            for (self.mounts) |mount| {
                var m_it = mount.adapter.iterateNodes(arena, .{
                    .label = query.label,
                    .where = mount_where.items,
                    .order = query.order,
                });
                defer m_it.deinit();
                while (try m_it.next()) |mqid| {
                    if (seen.contains(mqid)) continue;
                    if (std.mem.eql(u8, mqid, schema.metadata_qid) or
                        std.mem.eql(u8, mqid, schema.initial_migration_qid) or
                        std.mem.eql(u8, mqid, cartridge_meta_qid))
                    {
                        continue;
                    }
                    // If `primary` has an overridden or tombstoned node for `mqid`, `primary` wins!
                    if (try self.primaryHasQid(arena, mqid)) {
                        try seen.put(try arena.dupe(u8, mqid), {});
                        continue;
                    }
                    if (query.label == null) {
                        if (try mount.adapter.getNode(arena, mqid)) |m_node| {
                            if (isInternalMountHiddenLabel(m_node.label)) continue;
                        } else continue;
                    }
                    const dup = try arena.dupe(u8, mqid);
                    try seen.put(dup, {});
                    try all_qids.append(arena, dup);
                }
            }
        }

        const start: usize = if (query.after) |cursor| @min(@as(usize, @intCast(cursor)), all_qids.items.len) else 0;
        const max_take = if (query.limit == storage.unlimited) all_qids.items.len - start else @min(query.limit, all_qids.items.len - start);
        const end = start + max_take;

        var page_qids = try allocator.alloc([]u8, max_take);
        var filled: usize = 0;
        errdefer {
            for (page_qids[0..filled]) |q| allocator.free(q);
            allocator.free(page_qids);
        }
        for (all_qids.items[start..end], 0..) |q, idx| {
            page_qids[idx] = try allocator.dupe(u8, q);
            filled += 1;
        }

        return .{
            .qids = page_qids,
            .next = if (end < all_qids.items.len) @as(u64, @intCast(end)) else null,
        };
    }

    fn findEdges(context: *anyopaque, allocator: std.mem.Allocator, query: storage.EdgeQuery) anyerror![]storage.Edge {
        const self = ctx(context);
        if (self.mounts.len == 0) {
            return self.primary.findEdges(allocator, query);
        }
        if (query.limit == 0) return allocator.alloc(storage.Edge, 0);

        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        var seen_triples = std.StringHashMap(void).init(arena);
        var seen_qids = std.StringHashMap(void).init(arena);
        var merged = std.ArrayList(storage.Edge).empty;
        errdefer {
            for (merged.items) |e| {
                allocator.free(e.qid);
                allocator.free(e.from_qid);
                allocator.free(e.to_qid);
                allocator.free(e.edge_type);
                allocator.free(e.properties_json);
            }
            merged.deinit(allocator);
        }

        const p_edges = try self.primary.findEdges(arena, query);
        for (p_edges) |pe| {
            if (merged.items.len >= query.limit) break;
            const triple_key = try std.fmt.allocPrint(arena, "{s}\x1f{s}\x1f{s}", .{ pe.from_qid, pe.to_qid, pe.edge_type });
            try seen_triples.put(triple_key, {});
            try seen_qids.put(try arena.dupe(u8, pe.qid), {});
            try merged.append(allocator, try dupeEdge(allocator, pe));
        }

        for (self.mounts) |mount| {
            if (merged.items.len >= query.limit) break;
            const m_edges = try mount.adapter.findEdges(arena, query);
            for (m_edges) |me| {
                if (merged.items.len >= query.limit) break;
                if (seen_qids.contains(me.qid)) continue;
                const triple_key = try std.fmt.allocPrint(arena, "{s}\x1f{s}\x1f{s}", .{ me.from_qid, me.to_qid, me.edge_type });
                if (seen_triples.contains(triple_key)) continue;
                try seen_triples.put(triple_key, {});
                try seen_qids.put(try arena.dupe(u8, me.qid), {});
                try merged.append(allocator, try dupeEdge(allocator, me));
            }
        }

        return merged.toOwnedSlice(allocator);
    }

    fn fullTextSearch(context: *anyopaque, allocator: std.mem.Allocator, query: storage.FullTextQuery) anyerror![]storage.SearchHit {
        const self = ctx(context);
        if (self.mounts.len == 0) {
            return self.primary.fullTextSearch(allocator, query);
        }
        if (query.limit == 0) return allocator.alloc(storage.SearchHit, 0);

        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        var hit_map = std.StringHashMap(f32).init(arena);
        var from_primary = std.StringHashMap(void).init(arena);

        const p_hits = try self.primary.fullTextSearch(arena, query);
        for (p_hits) |ph| {
            const key = try arena.dupe(u8, ph.qid);
            try hit_map.put(key, ph.score);
            try from_primary.put(key, {});
        }

        var mount_query = query;
        mount_query.scope_filter = stripMountScopeFilter(query.scope_filter);

        for (self.mounts) |mount| {
            const m_hits = mount.adapter.fullTextSearch(arena, mount_query) catch |err| switch (err) {
                error.OutOfMemory => return err,
                else => continue,
            };
            for (m_hits) |mh| {
                if (from_primary.contains(mh.qid)) continue;
                if (try self.primaryHasQid(arena, mh.qid)) {
                    try from_primary.put(try arena.dupe(u8, mh.qid), {});
                    continue;
                }
                if (hit_map.get(mh.qid)) |prev| {
                    if (mh.score > prev) try hit_map.put(mh.qid, mh.score);
                } else {
                    try hit_map.put(try arena.dupe(u8, mh.qid), mh.score);
                }
            }
        }

        return finalizeMergedSearchHits(allocator, &hit_map, query.limit);
    }

    fn vectorSearch(context: *anyopaque, allocator: std.mem.Allocator, query: storage.VectorQuery) anyerror![]storage.SearchHit {
        const self = ctx(context);
        if (self.mounts.len == 0) {
            return self.primary.vectorSearch(allocator, query);
        }
        if (query.limit == 0 or query.vector.len == 0) return allocator.alloc(storage.SearchHit, 0);

        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        var hit_map = std.StringHashMap(f32).init(arena);
        var from_primary = std.StringHashMap(void).init(arena);

        const p_hits = try self.primary.vectorSearch(arena, query);
        for (p_hits) |ph| {
            const key = try arena.dupe(u8, ph.qid);
            try hit_map.put(key, ph.score);
            try from_primary.put(key, {});
        }

        var mount_query = query;
        mount_query.scope_filter = stripMountScopeFilter(query.scope_filter);

        for (self.mounts) |mount| {
            const m_caps = mount.adapter.capabilities();
            if (!m_caps.vector) continue;
            if (m_caps.vector_dimensions) |dims| {
                if (dims != query.vector.len) continue;
            }
            const m_hits = mount.adapter.vectorSearch(arena, mount_query) catch |err| switch (err) {
                error.OutOfMemory => return err,
                else => continue,
            };
            for (m_hits) |mh| {
                if (from_primary.contains(mh.qid)) continue;
                if (try self.primaryHasQid(arena, mh.qid)) {
                    try from_primary.put(try arena.dupe(u8, mh.qid), {});
                    continue;
                }
                if (hit_map.get(mh.qid)) |prev| {
                    if (mh.score > prev) try hit_map.put(mh.qid, mh.score);
                } else {
                    try hit_map.put(try arena.dupe(u8, mh.qid), mh.score);
                }
            }
        }

        return finalizeMergedSearchHits(allocator, &hit_map, query.limit);
    }

    fn graphPpr(context: *anyopaque, allocator: std.mem.Allocator, query: storage.PprQuery) anyerror![]storage.PprHit {
        const self = ctx(context);
        if (self.mounts.len == 0) {
            return self.primary.personalizedPageRank(allocator, query);
        }
        if (query.limit == 0) return allocator.alloc(storage.PprHit, 0);

        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        var merged_map = std.StringHashMap(storage.PprHit).init(arena);
        var from_primary = std.StringHashMap(void).init(arena);

        if (self.primary.personalizedPageRank(arena, query)) |p_hits| {
            for (p_hits) |ph| {
                const key = try arena.dupe(u8, ph.qid);
                try merged_map.put(key, .{ .qid = key, .score = ph.score, .hop = ph.hop, .is_seed = ph.is_seed });
                try from_primary.put(key, {});
            }
        } else |err| switch (err) {
            error.Unsupported => {},
            else => return err,
        }

        for (self.mounts) |mount| {
            const m_hits = mount.adapter.personalizedPageRank(arena, query) catch |err| switch (err) {
                error.OutOfMemory => return err,
                else => continue,
            };
            for (m_hits) |mh| {
                if (from_primary.contains(mh.qid)) continue;
                if (try self.primaryHasQid(arena, mh.qid)) {
                    try from_primary.put(try arena.dupe(u8, mh.qid), {});
                    continue;
                }
                if (merged_map.getPtr(mh.qid)) |existing| {
                    if (mh.score > existing.score) {
                        existing.score = mh.score;
                        existing.hop = @min(existing.hop, mh.hop);
                    }
                } else {
                    const key = try arena.dupe(u8, mh.qid);
                    try merged_map.put(key, .{ .qid = key, .score = mh.score, .hop = mh.hop, .is_seed = mh.is_seed });
                }
            }
        }

        return finalizeMergedPprHits(allocator, &merged_map, query.limit);
    }

    fn retrieveGraphContext(context: *anyopaque, allocator: std.mem.Allocator, query: storage.GraphContextQuery) anyerror![]storage.PprHit {
        const self = ctx(context);
        if (self.mounts.len == 0) {
            return self.primary.retrieveGraphContext(allocator, query);
        }
        if (query.limit == 0) return allocator.alloc(storage.PprHit, 0);

        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        var merged_map = std.StringHashMap(storage.PprHit).init(arena);
        var from_primary = std.StringHashMap(void).init(arena);

        if (self.primary.retrieveGraphContext(arena, query)) |p_hits| {
            for (p_hits) |ph| {
                const key = try arena.dupe(u8, ph.qid);
                try merged_map.put(key, .{ .qid = key, .score = ph.score, .hop = ph.hop, .is_seed = ph.is_seed });
                try from_primary.put(key, {});
            }
        } else |err| switch (err) {
            error.Unsupported => return error.Unsupported,
            else => return err,
        }

        for (self.mounts) |mount| {
            var m_query = query;
            m_query.scope_filter = stripMountScopeFilter(query.scope_filter);
            if (query.query_vector) |qv| {
                const m_caps = mount.adapter.capabilities();
                if (!m_caps.vector or (m_caps.vector_dimensions != null and m_caps.vector_dimensions.? != qv.len)) {
                    m_query.query_vector = null;
                }
            }
            const m_hits = mount.adapter.retrieveGraphContext(arena, m_query) catch |err| switch (err) {
                error.OutOfMemory => return err,
                else => continue,
            };
            for (m_hits) |mh| {
                if (from_primary.contains(mh.qid)) continue;
                if (try self.primaryHasQid(arena, mh.qid)) {
                    try from_primary.put(try arena.dupe(u8, mh.qid), {});
                    continue;
                }
                if (merged_map.getPtr(mh.qid)) |existing| {
                    if (mh.score > existing.score) {
                        existing.score = mh.score;
                        existing.hop = @min(existing.hop, mh.hop);
                    }
                } else {
                    const key = try arena.dupe(u8, mh.qid);
                    try merged_map.put(key, .{ .qid = key, .score = mh.score, .hop = mh.hop, .is_seed = mh.is_seed });
                }
            }
        }

        return finalizeMergedPprHits(allocator, &merged_map, query.limit);
    }

    fn detectCommunities(context: *anyopaque, allocator: std.mem.Allocator, query: storage.CommunityQuery) anyerror![]storage.CommunityHit {
        return ctx(context).primary.detectCommunities(allocator, query);
    }

    fn resolveEntity(context: *anyopaque, allocator: std.mem.Allocator, query: storage.EntityResolveQuery) anyerror!?storage.EntityResolveResult {
        const self = ctx(context);
        if (try self.primary.resolveEntity(allocator, query)) |primary_res| {
            return primary_res;
        }
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        var mount_query = query;
        mount_query.project_id = null;
        mount_query.user_id = null;
        mount_query.agent_id = null;

        for (self.mounts) |mount| {
            if (try mount.adapter.resolveEntity(allocator, mount_query)) |m_res| {
                if (try self.primaryHasQid(arena, m_res.qid)) {
                    mount.adapter.freeEntityResolveResult(allocator, m_res);
                    continue;
                }
                return m_res;
            }
        }
        return null;
    }

    fn indexDirectory(
        context: *anyopaque,
        allocator: std.mem.Allocator,
        dir_path: []const u8,
        opts: storage.DirectoryIndexOptions,
    ) anyerror!storage.DirectoryIndexStats {
        const self = ctx(context);
        return self.primary.indexDirectory(allocator, dir_path, opts);
    }

    pub const vtable = storage.Adapter.VTable{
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
        .graph_ppr = graphPpr,
        .retrieve_graph_context = retrieveGraphContext,
        .detect_communities = detectCommunities,
        .resolve_entity = resolveEntity,
        .index_directory = indexDirectory,
        .engine_metrics_json = engineMetricsJson,
        .backing_allocator = backingAllocator,
        .append_stream = appendStream,
        .read_stream = readStream,
        .wait_stream = waitStream,
        .set_stream_notify = setStreamNotify,
        .begin_transaction = beginTransaction,
        .commit_transaction = commitTransaction,
        .rollback_transaction = rollbackTransaction,
        .verify = verify,
    };
};

/// Returns summaries of all mounted cartridges when `store` is a `FederatedStore`,
/// or an empty owned slice for a standalone single-DB adapter.
pub fn listMountedCartridges(allocator: std.mem.Allocator, store: storage.Adapter) ![]MountedCartridgeSummary {
    if (store.vtable != &FederatedStore.vtable) {
        return allocator.alloc(MountedCartridgeSummary, 0);
    }
    const fed: *const FederatedStore = @ptrCast(@alignCast(store.context));
    var out = std.ArrayList(MountedCartridgeSummary).empty;
    errdefer {
        for (out.items) |item| item.deinit(allocator);
        out.deinit(allocator);
    }
    for (fed.mounts) |m| {
        const p = try allocator.dupe(u8, m.path);
        errdefer allocator.free(p);
        const cid = try allocator.dupe(u8, m.cartridge_id);
        errdefer allocator.free(cid);
        const nm = try allocator.dupe(u8, m.name);
        errdefer allocator.free(nm);
        const ver = try allocator.dupe(u8, m.version);
        errdefer allocator.free(ver);
        try out.append(allocator, .{
            .path = p,
            .cartridgeId = cid,
            .name = nm,
            .version = ver,
            .nodeCount = m.node_count,
            .edgeCount = m.edge_count,
            .includeRaw = m.include_raw,
            .readOnly = true,
        });
    }
    return out.toOwnedSlice(allocator);
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn dupeEdge(allocator: std.mem.Allocator, edge: storage.Edge) !storage.Edge {
    const qid = try allocator.dupe(u8, edge.qid);
    errdefer allocator.free(qid);
    const from_qid = try allocator.dupe(u8, edge.from_qid);
    errdefer allocator.free(from_qid);
    const to_qid = try allocator.dupe(u8, edge.to_qid);
    errdefer allocator.free(to_qid);
    const edge_type = try allocator.dupe(u8, edge.edge_type);
    errdefer allocator.free(edge_type);
    const props = try allocator.dupe(u8, edge.properties_json);
    return .{
        .qid = qid,
        .from_qid = from_qid,
        .to_qid = to_qid,
        .edge_type = edge_type,
        .properties_json = props,
    };
}

fn finalizeMergedSearchHits(
    allocator: std.mem.Allocator,
    hit_map: *const std.StringHashMap(f32),
    limit: usize,
) ![]storage.SearchHit {
    var temp = std.ArrayList(storage.SearchHit).empty;
    defer temp.deinit(allocator);
    var it = hit_map.iterator();
    while (it.next()) |entry| {
        try temp.append(allocator, .{
            .qid = entry.key_ptr.*,
            .score = entry.value_ptr.*,
        });
    }
    std.mem.sort(storage.SearchHit, temp.items, {}, struct {
        fn before(_: void, a: storage.SearchHit, b: storage.SearchHit) bool {
            if (a.score != b.score) return a.score > b.score;
            return std.mem.order(u8, a.qid, b.qid) == .lt;
        }
    }.before);

    const take = @min(limit, temp.items.len);
    var out = try allocator.alloc(storage.SearchHit, take);
    var filled: usize = 0;
    errdefer {
        for (out[0..filled]) |h| allocator.free(h.qid);
        allocator.free(out);
    }
    for (temp.items[0..take], 0..) |h, idx| {
        out[idx] = .{
            .qid = try allocator.dupe(u8, h.qid),
            .score = h.score,
        };
        filled += 1;
    }
    return out;
}

fn finalizeMergedPprHits(
    allocator: std.mem.Allocator,
    merged_map: *const std.StringHashMap(storage.PprHit),
    limit: usize,
) ![]storage.PprHit {
    var temp = std.ArrayList(storage.PprHit).empty;
    defer temp.deinit(allocator);
    var it = merged_map.iterator();
    while (it.next()) |entry| {
        try temp.append(allocator, entry.value_ptr.*);
    }
    std.mem.sort(storage.PprHit, temp.items, {}, struct {
        fn before(_: void, a: storage.PprHit, b: storage.PprHit) bool {
            if (a.score != b.score) return a.score > b.score;
            return std.mem.order(u8, a.qid, b.qid) == .lt;
        }
    }.before);

    const take = @min(limit, temp.items.len);
    var out = try allocator.alloc(storage.PprHit, take);
    var filled: usize = 0;
    errdefer {
        for (out[0..filled]) |h| allocator.free(h.qid);
        allocator.free(out);
    }
    for (temp.items[0..take], 0..) |h, idx| {
        out[idx] = .{
            .qid = try allocator.dupe(u8, h.qid),
            .score = h.score,
            .hop = h.hop,
            .is_seed = h.is_seed,
        };
        filled += 1;
    }
    return out;
}

fn jsonStringField(obj: *const ObjectMap, key: []const u8) ?[]const u8 {
    const val = obj.get(key) orelse return null;
    if (val != .string) return null;
    return if (val.string.len > 0) val.string else null;
}

fn jsonBoolField(obj: *const ObjectMap, key: []const u8) ?bool {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .bool => |b| b,
        else => null,
    };
}

fn stringifyAlloc(allocator: std.mem.Allocator, value: anytype) ![]u8 {
    var writer: std.Io.Writer.Allocating = .init(allocator);
    errdefer writer.deinit();
    try std.json.Stringify.value(value, .{}, &writer.writer);
    return writer.toOwnedSlice();
}

// ============================================================================
// Unit Tests
// ============================================================================

test "cartridge export enforces strict privacy gate and FederatedStore surfaces two mounted cartridges across scopes while keeping writes in primary" {
    if (comptime !build_options.enable_lattice) return;

    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const protocol = @import("protocol.zig");
    const runtime_mod = @import("runtime.zig");

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(tmp_abs);

    const src_a_path = try std.fs.path.join(allocator, &.{ tmp_abs, "author_a.lattice" });
    defer allocator.free(src_a_path);
    const cart_a_path = try std.fs.path.join(allocator, &.{ tmp_abs, "zig_safety.cartridge.lattice" });
    defer allocator.free(cart_a_path);

    const src_b_path = try std.fs.path.join(allocator, &.{ tmp_abs, "author_b.lattice" });
    defer allocator.free(src_b_path);
    const cart_b_path = try std.fs.path.join(allocator, &.{ tmp_abs, "team_playbooks.cartridge.lattice" });
    defer allocator.free(cart_b_path);

    const primary_path = try std.fs.path.join(allocator, &.{ tmp_abs, "consumer_primary.lattice" });
    defer allocator.free(primary_path);

    // 1. Build Author A store containing shareable CausalRule + Fact, plus `secret`, `private`, `local_only`,
    //    `superseded`, `Job`, and raw `Message` nodes, then pack derived-only Cartridge A!
    {
        var src_a = try lattice_storage.LatticeAdapter.open(allocator, src_a_path, .{ .io = io });
        defer src_a.deinit();
        const store_a = src_a.adapter();
        try schema.ensure(allocator, store_a);

        // Raw public message + secret message (neither raw message should be exported in default derived-only mode!)
        try store_a.putNode(.{
            .qid = "q_msg_pub_a",
            .label = "Message",
            .properties_json = "{\"kind\":\"message\",\"role\":\"user\",\"content\":\"Public raw message text\",\"privacyClass\":\"normal\",\"projectId\":\"repo:author-a\",\"deleted\":false}",
        });
        try store_a.putNode(.{
            .qid = "q_msg_sec_a",
            .label = "Message",
            .properties_json = "{\"kind\":\"message\",\"role\":\"user\",\"content\":\"SUPER_SECRET_API_TOKEN_999\",\"privacyClass\":\"secret\",\"projectId\":\"repo:author-a\",\"deleted\":false}",
        });

        // Secret Fact, Private Preference, Local-only Procedure, Superseded Fact, Internal Job -> ALL MUST BE EXCLUDED!
        try store_a.putNode(.{
            .qid = "q_fact_secret",
            .label = "Fact",
            .properties_json = "{\"kind\":\"fact\",\"state\":\"current\",\"text\":\"Vault token is SUPER_SECRET_API_TOKEN_999\",\"searchText\":\"vault token secret\",\"privacyClass\":\"secret\",\"projectId\":\"repo:author-a\",\"deleted\":false}",
        });
        try store_a.putNode(.{
            .qid = "q_pref_private",
            .label = "Preference",
            .properties_json = "{\"kind\":\"preference\",\"state\":\"current\",\"text\":\"Private personal calendar preference\",\"searchText\":\"private calendar\",\"privacyClass\":\"private\",\"projectId\":\"repo:author-a\",\"deleted\":false}",
        });
        try store_a.putNode(.{
            .qid = "q_proc_local",
            .label = "Procedure",
            .properties_json = "{\"kind\":\"procedure\",\"state\":\"current\",\"text\":\"Local laptop path /Users/alice/dev\",\"searchText\":\"local laptop path\",\"privacyClass\":\"local_only\",\"projectId\":\"repo:author-a\",\"deleted\":false}",
        });
        try store_a.putNode(.{
            .qid = "q_fact_superseded",
            .label = "Fact",
            .properties_json = "{\"kind\":\"fact\",\"state\":\"superseded\",\"text\":\"Old deprecated ABI v0\",\"searchText\":\"old deprecated abi\",\"privacyClass\":\"normal\",\"projectId\":\"repo:author-a\",\"deleted\":false}",
        });
        try store_a.putNode(.{
            .qid = "q_job_internal",
            .label = "Job",
            .properties_json = "{\"kind\":\"job\",\"status\":\"pending\",\"jobType\":\"extract\",\"deleted\":false}",
        });

        // Shareable CausalRule landmine + shareable Fact (with a quote from `q_msg_sec_a` that must be redacted!)
        try store_a.putNode(.{
            .qid = "q_rule_cart_zig",
            .label = "CausalRule",
            .properties_json = "{\"kind\":\"causal_rule\",\"ruleKind\":\"invariant\",\"state\":\"current\",\"antecedentFactors\":[\"std_fs_cwd_zig016\"],\"outcome\":\"fault\",\"confidence\":0.94,\"block\":true,\"text\":\"In Zig 0.16 std.fs.cwd() was replaced by std.Io.Dir.cwd() with explicit std.Io.\",\"searchText\":\"zig 0.16 std_fs_cwd_zig016 std.Io.Dir.cwd explicit std.Io\",\"privacyClass\":\"normal\",\"projectId\":\"repo:author-a\",\"deleted\":false}",
        });
        try store_a.putNode(.{
            .qid = "q_fact_cart_shared",
            .label = "Fact",
            .properties_json = "{\"kind\":\"fact\",\"state\":\"current\",\"slotKey\":\"zig.allocator_policy\",\"text\":\"Always test Zig modules with std.testing.allocator for zero memory leaks.\",\"searchText\":\"always test zig modules std.testing.allocator zero memory leaks\",\"evidenceQid\":\"q_msg_sec_a\",\"quote\":\"SUPER_SECRET_API_TOKEN_999\",\"privacyClass\":\"normal\",\"projectId\":\"repo:author-a\",\"deleted\":false}",
        });
        try store_a.putNode(.{
            .qid = "q_ent_cart_zig",
            .label = "Entity",
            .properties_json = "{\"kind\":\"entity\",\"canonicalName\":\"Zig 0.16\",\"searchText\":\"Zig 0.16\",\"privacyClass\":\"normal\",\"projectId\":\"repo:author-a\",\"deleted\":false}",
        });
        // Edge between two exported nodes (kept) and edge to excluded raw message (dropped).
        try store_a.putEdge(.{
            .qid = "q_edge_kept",
            .from_qid = "q_fact_cart_shared",
            .to_qid = "q_ent_cart_zig",
            .edge_type = "MENTIONS",
            .properties_json = "{}",
        });
        try store_a.putEdge(.{
            .qid = "q_edge_dropped",
            .from_qid = "q_rule_cart_zig",
            .to_qid = "q_msg_pub_a",
            .edge_type = "EVIDENCED_BY",
            .properties_json = "{}",
        });

        const exp_a = try exportCartridge(allocator, io, store_a, cart_a_path, .{
            .name = "zig-016-safety",
            .version = "1.2.0",
            .include_raw = false,
            .scope = .{ .project_id = "repo:author-a" },
        });
        defer exp_a.deinit(allocator);

        try std.testing.expectEqual(@as(usize, 3), exp_a.nodeCount);
        try std.testing.expectEqual(@as(usize, 1), exp_a.edgeCount);
        try std.testing.expectEqual(false, exp_a.includeRaw);
    }

    // Inspect Cartridge A and verify privacy filtering & quote redaction.
    {
        var info_a = try inspectCartridge(allocator, io, cart_a_path);
        defer info_a.deinit(allocator);
        try std.testing.expectEqualStrings("zig-016-safety", info_a.name);
        try std.testing.expectEqualStrings("1.2.0", info_a.version);
        try std.testing.expectEqual(@as(usize, 3), info_a.nodeCount);
        try std.testing.expectEqual(@as(usize, 1), info_a.edgeCount);

        var ro_a = try lattice_storage.LatticeAdapter.open(allocator, cart_a_path, .{ .io = io, .read_only = true });
        defer ro_a.deinit();
        const ro_store = ro_a.adapter();
        try std.testing.expect((try ro_store.getNode(allocator, "q_fact_secret")) == null);
        try std.testing.expect((try ro_store.getNode(allocator, "q_pref_private")) == null);
        try std.testing.expect((try ro_store.getNode(allocator, "q_proc_local")) == null);
        try std.testing.expect((try ro_store.getNode(allocator, "q_fact_superseded")) == null);
        try std.testing.expect((try ro_store.getNode(allocator, "q_job_internal")) == null);
        try std.testing.expect((try ro_store.getNode(allocator, "q_msg_pub_a")) == null);
        try std.testing.expect((try ro_store.getNode(allocator, "q_msg_sec_a")) == null);

        const shared_fact = (try ro_store.getNode(allocator, "q_fact_cart_shared")) orelse return error.TestUnexpectedResult;
        defer ro_store.freeNode(allocator, shared_fact);
        try std.testing.expect(std.mem.indexOf(u8, shared_fact.properties_json, "SUPER_SECRET_API_TOKEN_999") == null);
    }

    // 2. Build Author B store containing a shareable Playbook + overridable Fact, then pack Cartridge B!
    {
        var src_b = try lattice_storage.LatticeAdapter.open(allocator, src_b_path, .{ .io = io });
        defer src_b.deinit();
        const store_b = src_b.adapter();
        try schema.ensure(allocator, store_b);

        try store_b.putNode(.{
            .qid = "q_play_cart_release",
            .label = "Playbook",
            .properties_json = "{\"kind\":\"playbook\",\"qtype\":\"playbook\",\"state\":\"current\",\"title\":\"Playbook: Blue-Green Canary Release\",\"text\":\"Deploy blue-green canary slice and verify error budget before full traffic shift.\",\"searchText\":\"playbook blue-green canary release error budget traffic shift\",\"steps\":[\"Deploy 5% canary\",\"Check p99 latency and error budget\",\"Shift 100% traffic\"],\"avoidanceNotes\":[\"Never bypass canary health gate\"],\"alphaSuccess\":6.0,\"betaFailure\":1.0,\"utilityScore\":0.35,\"privacyClass\":\"normal\",\"projectId\":\"repo:team-ops\",\"deleted\":false}",
        });
        try store_b.putNode(.{
            .qid = "q_fact_overridable",
            .label = "Fact",
            .properties_json = "{\"kind\":\"fact\",\"state\":\"current\",\"text\":\"Cartridge default deploy target is staging-us-west.\",\"searchText\":\"deploy target staging-us-west\",\"privacyClass\":\"normal\",\"projectId\":\"repo:team-ops\",\"deleted\":false}",
        });

        const exp_b = try exportCartridge(allocator, io, store_b, cart_b_path, .{
            .name = "team-ops-playbooks",
            .version = "2.0.0",
        });
        defer exp_b.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 2), exp_b.nodeCount);
    }

    // 3. Open read-write Primary DB (`repo:consumer-app`) and mount BOTH Cartridge A and Cartridge B via `FederatedStore`!
    {
        var primary_lat = try lattice_storage.LatticeAdapter.open(allocator, primary_path, .{ .io = io });
        defer primary_lat.deinit();
        try schema.ensure(allocator, primary_lat.adapter());

        var federated = try FederatedStore.open(
            allocator,
            io,
            primary_lat.adapter(),
            &.{ cart_a_path, cart_b_path },
            null,
        );
        defer federated.deinit();

        var runtime = runtime_mod.Runtime.initWithOptions(
            federated.adapter(),
            protocol.Health.default(),
            .{ .io = io, .cognition_mode = .deterministic },
        );
        defer runtime.deinit();

        // Override `q_fact_overridable` locally in `primary` -> local override MUST win!
        try federated.adapter().putNode(.{
            .qid = "q_fact_overridable",
            .label = "Fact",
            .properties_json = "{\"kind\":\"fact\",\"state\":\"current\",\"text\":\"Local primary deploy target is prod-eu-central.\",\"searchText\":\"deploy target prod-eu-central\",\"privacyClass\":\"normal\",\"projectId\":\"repo:consumer-app\",\"deleted\":false}",
        });

        // `memory.cartridge.list` reports both mounted read-only cartridges.
        {
            const list_resp = try runtime.dispatch(
                allocator,
                "{\"jsonrpc\":\"2.0\",\"id\":\"cl1\",\"method\":\"memory.cartridge.list\",\"params\":{}}",
            );
            defer allocator.free(list_resp);
            try std.testing.expect(std.mem.indexOf(u8, list_resp, "zig-016-safety") != null);
            try std.testing.expect(std.mem.indexOf(u8, list_resp, "team-ops-playbooks") != null);
        }

        // `memory.preflight` in caller's `repo:consumer-app` scope surfaces Cartridge A's `CausalRule` landmine
        // AND Cartridge B's `Playbook` seamlessly!
        {
            const pf_landmine = try runtime.dispatch(
                allocator,
                "{\"jsonrpc\":\"2.0\",\"id\":\"pf_cart1\",\"method\":\"memory.preflight\",\"params\":{\"scope\":{\"projectId\":\"repo:consumer-app\"},\"intent\":\"call std_fs_cwd_zig016 in file helper\"}}",
            );
            defer allocator.free(pf_landmine);
            var p1 = try std.json.parseFromSlice(Value, allocator, pf_landmine, .{});
            defer p1.deinit();
            const lms = p1.value.object.get("result").?.object.get("landmines").?.array.items;
            try std.testing.expect(lms.len >= 1);
            try std.testing.expectEqualStrings("q_rule_cart_zig", lms[0].object.get("qid").?.string);
            try std.testing.expectEqual(true, lms[0].object.get("block").?.bool);

            const pf_play = try runtime.dispatch(
                allocator,
                "{\"jsonrpc\":\"2.0\",\"id\":\"pf_cart2\",\"method\":\"memory.preflight\",\"params\":{\"scope\":{\"projectId\":\"repo:consumer-app\"},\"intent\":\"run blue-green canary release traffic shift\"}}",
            );
            defer allocator.free(pf_play);
            var p2 = try std.json.parseFromSlice(Value, allocator, pf_play, .{});
            defer p2.deinit();
            const pbs = p2.value.object.get("result").?.object.get("playbooks").?.array.items;
            try std.testing.expect(pbs.len >= 1);
            try std.testing.expectEqualStrings("q_play_cart_release", pbs[0].object.get("qid").?.string);
        }

        // `memory.retrieve` in `repo:consumer-app` surfaces Cartridge B's `Playbook` and Cartridge A's `Fact`!
        {
            const ret_play = try runtime.dispatch(
                allocator,
                "{\"jsonrpc\":\"2.0\",\"id\":\"ret_cart_pb\",\"method\":\"memory.retrieve\",\"params\":{\"query\":\"blue-green canary release traffic shift\",\"scope\":{\"projectId\":\"repo:consumer-app\"},\"needs\":[\"procedural\"]}}",
            );
            defer allocator.free(ret_play);
            try std.testing.expect(std.mem.indexOf(u8, ret_play, "q_play_cart_release") != null);

            const ret_override = try runtime.dispatch(
                allocator,
                "{\"jsonrpc\":\"2.0\",\"id\":\"ret_override\",\"method\":\"memory.retrieve\",\"params\":{\"query\":\"deploy target\",\"scope\":{\"projectId\":\"repo:consumer-app\"}}}",
            );
            defer allocator.free(ret_override);
            try std.testing.expect(std.mem.indexOf(u8, ret_override, "prod-eu-central") != null);
            try std.testing.expect(std.mem.indexOf(u8, ret_override, "staging-us-west") == null);
        }

        // Writes (`memory.remember` + `memory.sleep.run`) go 100% into `primary` and never retire cartridge nodes!
        {
            const rem_local = try runtime.dispatch(
                allocator,
                "{\"jsonrpc\":\"2.0\",\"id\":\"rem_loc\",\"method\":\"memory.remember\",\"params\":{\"scope\":{\"projectId\":\"repo:consumer-app\"},\"messages\":[{\"role\":\"user\",\"content\":\"Consumer app local note: port is 9091.\"}],\"extract\":true}}",
            );
            defer allocator.free(rem_local);

            const sleep_resp = try runtime.dispatch(
                allocator,
                "{\"jsonrpc\":\"2.0\",\"id\":\"sl_loc\",\"method\":\"memory.sleep.run\",\"params\":{\"mode\":\"deterministic\",\"waves\":1}}",
            );
            defer allocator.free(sleep_resp);

            // Cartridge A's `CausalRule` is still live after `memory.sleep.run`!
            const node_after_sleep = (try federated.adapter().getNode(allocator, "q_rule_cart_zig")) orelse return error.TestUnexpectedResult;
            defer federated.adapter().freeNode(allocator, node_after_sleep);
        }
    }

    // Verify mounted cartridges A and B still have their exact original node counts (zero writes leaked into mounts!),
    // while `primary` never copied `q_rule_cart_zig` into itself.
    {
        var check_a = try inspectCartridge(allocator, io, cart_a_path);
        defer check_a.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 3), check_a.nodeCount);

        var check_b = try inspectCartridge(allocator, io, cart_b_path);
        defer check_b.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 2), check_b.nodeCount);

        var check_primary = try lattice_storage.LatticeAdapter.open(allocator, primary_path, .{ .io = io, .read_only = true });
        defer check_primary.deinit();
        try std.testing.expect((try check_primary.adapter().getNode(allocator, "q_rule_cart_zig")) == null);
        try std.testing.expect((try check_primary.adapter().getNode(allocator, "q_play_cart_release")) == null);
    }
}

test "cartridge RPC memory.cartridge.export with includeRaw exports public Message nodes while excluding secret Message nodes and FederatedStore honors findNodes contract" {
    if (comptime !build_options.enable_lattice) return;

    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const in_memory = @import("in_memory_storage.zig");
    const protocol = @import("protocol.zig");
    const runtime_mod = @import("runtime.zig");

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(tmp_abs);

    // 1. FederatedStore findNodes contract test.
    {
        const empty_mount_path = try std.fs.path.join(allocator, &.{ tmp_abs, "empty_mount.lattice" });
        defer allocator.free(empty_mount_path);
        {
            var m = try lattice_storage.LatticeAdapter.open(allocator, empty_mount_path, .{ .io = io });
            defer m.deinit();
            try schema.ensure(allocator, m.adapter());
        }
        var mem_primary = in_memory.InMemoryAdapter.initWithIo(allocator, io);
        defer mem_primary.deinit();
        var fed = try FederatedStore.open(allocator, io, mem_primary.adapter(), &.{empty_mount_path}, null);
        defer fed.deinit();
        try storage.expectFindNodesContract(fed.adapter());
    }

    // 2. `memory.cartridge.export` RPC with `includeRaw: true` includes public raw messages while still blocking `secret`!
    {
        var mem_src = in_memory.InMemoryAdapter.initWithIo(allocator, io);
        defer mem_src.deinit();
        try schema.ensure(allocator, mem_src.adapter());
        var rt = runtime_mod.Runtime.initWithOptions(mem_src.adapter(), protocol.Health.default(), .{ .io = io });
        defer rt.deinit();

        const r_pub = try rt.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"r_pub\",\"method\":\"memory.remember\",\"params\":{\"scope\":{\"projectId\":\"repo:raw-cart\"},\"privacyClass\":\"normal\",\"messages\":[{\"role\":\"user\",\"content\":\"Public architecture discussion for cartridge.\"}],\"extract\":true}}",
        );
        defer allocator.free(r_pub);

        const r_sec = try rt.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"r_sec\",\"method\":\"memory.remember\",\"params\":{\"scope\":{\"projectId\":\"repo:raw-cart\"},\"privacyClass\":\"secret\",\"messages\":[{\"role\":\"user\",\"content\":\"SECRET_CREDENTIAL_DO_NOT_EXPORT_777\"}],\"extract\":true}}",
        );
        defer allocator.free(r_sec);

        const raw_cart_path = try std.fs.path.join(allocator, &.{ tmp_abs, "with_raw.cartridge.lattice" });
        defer allocator.free(raw_cart_path);
        const exp_req = try std.fmt.allocPrint(
            allocator,
            "{{\"jsonrpc\":\"2.0\",\"id\":\"exp1\",\"method\":\"memory.cartridge.export\",\"params\":{{\"path\":\"{s}\",\"name\":\"raw-demo\",\"includeRaw\":true,\"scope\":{{\"projectId\":\"repo:raw-cart\"}}}}}}",
            .{raw_cart_path},
        );
        defer allocator.free(exp_req);

        const exp_resp = try rt.dispatch(allocator, exp_req);
        defer allocator.free(exp_resp);
        try std.testing.expect(std.mem.indexOf(u8, exp_resp, "\"includeRaw\":true") != null);

        var inspected = try inspectCartridge(allocator, io, raw_cart_path);
        defer inspected.deinit(allocator);
        try std.testing.expect(inspected.includeRaw);
        var saw_message_label = false;
        for (inspected.labelCounts) |lc| {
            if (std.mem.eql(u8, lc.label, "Message")) {
                saw_message_label = true;
                try std.testing.expectEqual(@as(usize, 1), lc.count);
            }
        }
        try std.testing.expect(saw_message_label);

        var ro = try lattice_storage.LatticeAdapter.open(allocator, raw_cart_path, .{ .io = io, .read_only = true });
        defer ro.deinit();
        const hits = try ro.adapter().fullTextSearch(allocator, .{ .text = "SECRET_CREDENTIAL_DO_NOT_EXPORT_777", .limit = 10 });
        defer {
            for (hits) |h| allocator.free(h.qid);
            allocator.free(hits);
        }
        try std.testing.expectEqual(@as(usize, 0), hits.len);
    }
}
