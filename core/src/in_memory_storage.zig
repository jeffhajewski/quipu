const std = @import("std");
const storage = @import("storage.zig");

const NodeRecord = struct {
    qid: []u8,
    label: []u8,
    properties_json: []u8,
    /// Position in creation order, from 1. Kept when the node is rewritten.
    seq: u64,
    /// Lexical index for this node. Empty when the node is not searchable.
    index: IndexedText = .{},
    /// This node's value of each `storage.indexed_properties` entry, so
    /// `findNodes` compares strings instead of parsing JSON.
    indexed: storage.IndexedValues = @splat(null),

    fn deinit(self: NodeRecord, allocator: std.mem.Allocator) void {
        allocator.free(self.qid);
        allocator.free(self.label);
        allocator.free(self.properties_json);
        self.index.deinit(allocator);
        storage.freeIndexedValues(allocator, self.indexed);
    }
};

/// Tokenized index text for one node. `terms` slices point into `buffer`.
const IndexedText = struct {
    buffer: []u8 = &.{},
    terms: []const []const u8 = &.{},

    fn deinit(self: IndexedText, allocator: std.mem.Allocator) void {
        if (self.terms.len > 0) allocator.free(self.terms);
        if (self.buffer.len > 0) allocator.free(self.buffer);
    }
};

const bm25_k1: f32 = 1.2;
const bm25_b: f32 = 0.75;

const EdgeRecord = struct {
    qid: []u8,
    from_qid: []u8,
    to_qid: []u8,
    edge_type: []u8,
    properties_json: []u8,
    deleted: bool = false,

    fn deinit(self: EdgeRecord, allocator: std.mem.Allocator) void {
        allocator.free(self.qid);
        allocator.free(self.from_qid);
        allocator.free(self.to_qid);
        allocator.free(self.edge_type);
        allocator.free(self.properties_json);
    }
};

fn freeEdge(allocator: std.mem.Allocator, edge: storage.Edge) void {
    allocator.free(edge.qid);
    allocator.free(edge.from_qid);
    allocator.free(edge.to_qid);
    allocator.free(edge.edge_type);
    allocator.free(edge.properties_json);
}

const StreamRecord = struct {
    stream: []u8,
    sequence: u64,
    payload_json: []u8,

    fn deinit(self: StreamRecord, allocator: std.mem.Allocator) void {
        allocator.free(self.stream);
        allocator.free(self.payload_json);
    }
};

const PendingStreamPublish = struct {
    stream: []u8,
    sequence: u64,
};

const SpinMutex = struct {
    locked: std.atomic.Value(u8) = .init(0),

    fn lock(self: *SpinMutex) void {
        while (self.locked.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    fn unlock(self: *SpinMutex) void {
        self.locked.store(0, .release);
    }
};

pub const InMemoryAdapter = struct {
    allocator: std.mem.Allocator,
    io: ?std.Io = null,
    /// Qid to position in `records`. Keys are owned.
    nodes: std.StringHashMap(usize),
    /// Nodes in creation order; a node's `seq` is its position plus one.
    /// Nodes are rewritten in place and never removed.
    records: std.ArrayList(NodeRecord),
    edges: std.ArrayList(EdgeRecord),
    /// Edge qid to position in `edges`. Keys are owned.
    edge_index: std.StringHashMapUnmanaged(usize) = .empty,
    /// Positions in `edges` by endpoint, in creation order. Keys are owned.
    edges_from: std.StringHashMapUnmanaged(std.ArrayList(usize)) = .empty,
    edges_to: std.StringHashMapUnmanaged(std.ArrayList(usize)) = .empty,
    streams: std.ArrayList(StreamRecord),
    stream_sequences: std.StringHashMapUnmanaged(u64) = .empty,
    stream_lock: SpinMutex = .{},
    stream_epoch: std.atomic.Value(u32) = .init(0),
    closing: std.atomic.Value(bool) = .init(false),
    stream_notify: ?storage.StreamNotify = null,
    tx_depth: usize = 0,
    tx_pending_publishes: std.ArrayList(PendingStreamPublish) = .empty,
    next_tx_id: u64 = 1,
    is_fork: bool = false,
    fork_base_node_hashes: std.StringHashMapUnmanaged(u64) = .empty,
    fork_base_edge_hashes: std.StringHashMapUnmanaged(u64) = .empty,

    pub fn init(allocator: std.mem.Allocator) InMemoryAdapter {
        return .{
            .allocator = allocator,
            .nodes = std.StringHashMap(usize).init(allocator),
            .records = std.ArrayList(NodeRecord).empty,
            .edges = std.ArrayList(EdgeRecord).empty,
            .streams = std.ArrayList(StreamRecord).empty,
        };
    }

    pub fn initWithIo(allocator: std.mem.Allocator, io: std.Io) InMemoryAdapter {
        var self = init(allocator);
        self.io = io;
        return self;
    }

    pub fn setIo(self: *InMemoryAdapter, io: std.Io) void {
        self.io = io;
    }

    pub fn deinit(self: *InMemoryAdapter) void {
        self.stream_lock.lock();
        self.closing.store(true, .release);
        _ = self.stream_epoch.fetchAdd(1, .release);
        self.stream_lock.unlock();
        if (self.io) |io| {
            io.futexWake(u32, &self.stream_epoch.raw, std.math.maxInt(u32));
        }

        var key_it = self.nodes.keyIterator();
        while (key_it.next()) |key| self.allocator.free(key.*);
        self.nodes.deinit();
        for (self.records.items) |record| record.deinit(self.allocator);
        self.records.deinit(self.allocator);

        for (self.edges.items) |edge| {
            edge.deinit(self.allocator);
        }
        self.edges.deinit(self.allocator);
        var edge_key_it = self.edge_index.keyIterator();
        while (edge_key_it.next()) |key| self.allocator.free(key.*);
        self.edge_index.deinit(self.allocator);
        deinitAdjacency(self.allocator, &self.edges_from);
        deinitAdjacency(self.allocator, &self.edges_to);

        for (self.tx_pending_publishes.items) |pending| {
            self.allocator.free(pending.stream);
        }
        self.tx_pending_publishes.deinit(self.allocator);

        for (self.streams.items) |entry| {
            entry.deinit(self.allocator);
        }
        self.streams.deinit(self.allocator);
        var stream_key_it = self.stream_sequences.keyIterator();
        while (stream_key_it.next()) |key| self.allocator.free(key.*);
        self.stream_sequences.deinit(self.allocator);

        var fn_key_it = self.fork_base_node_hashes.keyIterator();
        while (fn_key_it.next()) |key| self.allocator.free(key.*);
        self.fork_base_node_hashes.deinit(self.allocator);

        var fe_key_it = self.fork_base_edge_hashes.keyIterator();
        while (fe_key_it.next()) |key| self.allocator.free(key.*);
        self.fork_base_edge_hashes.deinit(self.allocator);
    }

    fn deinitAdjacency(allocator: std.mem.Allocator, map: *std.StringHashMapUnmanaged(std.ArrayList(usize))) void {
        var it = map.iterator();
        while (it.next()) |entry| {
            allocator.free(entry.key_ptr.*);
            entry.value_ptr.deinit(allocator);
        }
        map.deinit(allocator);
    }

    pub fn adapter(self: *InMemoryAdapter) storage.Adapter {
        return .{
            .context = self,
            .vtable = &vtable,
        };
    }

    fn capabilities(_: *anyopaque) storage.Capabilities {
        return .{
            .backend = "memory",
            .durable = false,
            .full_text = true,
            .vector = false,
            .streams = true,
            .transactions = true,
            .verification = true,
        };
    }

    fn recordFor(self: *InMemoryAdapter, qid: []const u8) ?*NodeRecord {
        const position = self.nodes.get(qid) orelse return null;
        return &self.records.items[position];
    }

    fn putNode(context: *anyopaque, node: storage.Node) !void {
        const self = ctx(context);
        const parsed_plan = try parseNodePlan(self.allocator, node.label, node.properties_json);
        errdefer {
            parsed_plan.index.deinit(self.allocator);
            storage.freeIndexedValues(self.allocator, parsed_plan.indexed);
        }
        const owned_qid = try self.allocator.dupe(u8, node.qid);
        errdefer self.allocator.free(owned_qid);
        const owned_label = try self.allocator.dupe(u8, node.label);
        errdefer self.allocator.free(owned_label);
        const owned_properties = try self.allocator.dupe(u8, node.properties_json);
        errdefer self.allocator.free(owned_properties);
        var new_record = NodeRecord{
            .qid = owned_qid,
            .label = owned_label,
            .properties_json = owned_properties,
            .seq = 0,
            .index = parsed_plan.index,
            .indexed = parsed_plan.indexed,
        };

        if (self.recordFor(node.qid)) |existing| {
            new_record.seq = existing.seq;
            existing.deinit(self.allocator);
            existing.* = new_record;
            return;
        }
        const key = try self.allocator.dupe(u8, node.qid);
        errdefer self.allocator.free(key);
        try self.records.ensureUnusedCapacity(self.allocator, 1);
        try self.nodes.put(key, self.records.items.len);
        new_record.seq = self.records.items.len + 1;
        self.records.appendAssumeCapacity(new_record);
    }

    fn getNode(context: *anyopaque, allocator: std.mem.Allocator, qid: []const u8) !?storage.Node {
        const self = ctx(context);
        const found = self.recordFor(qid) orelse return null;
        const owned_qid = try allocator.dupe(u8, found.qid);
        errdefer allocator.free(owned_qid);
        const owned_label = try allocator.dupe(u8, found.label);
        errdefer allocator.free(owned_label);
        return .{
            .qid = owned_qid,
            .label = owned_label,
            .properties_json = try allocator.dupe(u8, found.properties_json),
        };
    }

    fn putEdge(context: *anyopaque, edge: storage.Edge) !void {
        const self = ctx(context);
        const owned_qid = try self.allocator.dupe(u8, edge.qid);
        var record_transferred = false;
        errdefer if (!record_transferred) self.allocator.free(owned_qid);
        const owned_from = try self.allocator.dupe(u8, edge.from_qid);
        errdefer if (!record_transferred) self.allocator.free(owned_from);
        const owned_to = try self.allocator.dupe(u8, edge.to_qid);
        errdefer if (!record_transferred) self.allocator.free(owned_to);
        const owned_type = try self.allocator.dupe(u8, edge.edge_type);
        errdefer if (!record_transferred) self.allocator.free(owned_type);
        const owned_props = try self.allocator.dupe(u8, edge.properties_json);
        errdefer if (!record_transferred) self.allocator.free(owned_props);

        const new_record = EdgeRecord{
            .qid = owned_qid,
            .from_qid = owned_from,
            .to_qid = owned_to,
            .edge_type = owned_type,
            .properties_json = owned_props,
        };
        record_transferred = true;
        errdefer new_record.deinit(self.allocator);

        if (self.edge_index.get(edge.qid)) |position| {
            const existing = &self.edges.items[position];
            if (existing.deleted or !std.mem.eql(u8, existing.from_qid, edge.from_qid) or !std.mem.eql(u8, existing.to_qid, edge.to_qid)) {
                try self.addAdjacency(&self.edges_from, edge.from_qid, position);
                errdefer removeAdjacency(&self.edges_from, edge.from_qid, position);
                try self.addAdjacency(&self.edges_to, edge.to_qid, position);
                if (!existing.deleted) {
                    removeAdjacency(&self.edges_from, existing.from_qid, position);
                    removeAdjacency(&self.edges_to, existing.to_qid, position);
                }
            }
            existing.deinit(self.allocator);
            existing.* = new_record;
            return;
        }

        const position = self.edges.items.len;
        const key = try self.allocator.dupe(u8, edge.qid);
        errdefer self.allocator.free(key);
        try self.edges.ensureUnusedCapacity(self.allocator, 1);
        try self.edge_index.put(self.allocator, key, position);
        errdefer _ = self.edge_index.remove(key);
        try self.addAdjacency(&self.edges_from, edge.from_qid, position);
        errdefer removeAdjacency(&self.edges_from, edge.from_qid, position);
        try self.addAdjacency(&self.edges_to, edge.to_qid, position);
        self.edges.appendAssumeCapacity(new_record);
    }

    fn deleteEdge(context: *anyopaque, from_qid: []const u8, to_qid: []const u8, edge_type: []const u8) !void {
        const self = ctx(context);
        const list = self.edges_from.getPtr(from_qid) orelse return;
        var idx: usize = 0;
        while (idx < list.items.len) {
            const pos = list.items[idx];
            const edge = &self.edges.items[pos];
            if (!edge.deleted and std.mem.eql(u8, edge.to_qid, to_qid) and std.mem.eql(u8, edge.edge_type, edge_type)) {
                edge.deleted = true;
                _ = list.orderedRemove(idx);
                removeAdjacency(&self.edges_to, to_qid, pos);
                if (self.edge_index.fetchRemove(edge.qid)) |kv| {
                    self.allocator.free(kv.key);
                }
                continue;
            }
            idx += 1;
        }
    }

    fn addAdjacency(self: *InMemoryAdapter, map: *std.StringHashMapUnmanaged(std.ArrayList(usize)), qid: []const u8, position: usize) !void {
        const entry = try map.getOrPut(self.allocator, qid);
        if (!entry.found_existing) {
            entry.key_ptr.* = self.allocator.dupe(u8, qid) catch |err| {
                map.removeByPtr(entry.key_ptr);
                return err;
            };
            entry.value_ptr.* = .empty;
        }
        try entry.value_ptr.append(self.allocator, position);
    }

    fn removeAdjacency(map: *std.StringHashMapUnmanaged(std.ArrayList(usize)), qid: []const u8, position: usize) void {
        const list = map.getPtr(qid) orelse return;
        for (list.items, 0..) |item, index| {
            if (item == position) {
                _ = list.orderedRemove(index);
                return;
            }
        }
    }

    /// Served from the endpoint indexes when either endpoint is given, in
    /// creation order.
    fn findEdges(context: *anyopaque, allocator: std.mem.Allocator, query: storage.EdgeQuery) ![]storage.Edge {
        const self = ctx(context);
        var edges = std.ArrayList(storage.Edge).empty;
        errdefer {
            for (edges.items) |edge| freeEdge(allocator, edge);
            edges.deinit(allocator);
        }
        if (query.limit == 0) return edges.toOwnedSlice(allocator);
        const positions: ?[]const usize = if (query.from_qid) |from_qid|
            (if (self.edges_from.get(from_qid)) |list| list.items else &.{})
        else if (query.to_qid) |to_qid|
            (if (self.edges_to.get(to_qid)) |list| list.items else &.{})
        else
            null;
        const count = if (positions) |list| list.len else self.edges.items.len;
        for (0..count) |index| {
            const edge = self.edges.items[if (positions) |list| list[index] else index];
            if (edge.deleted) continue;
            if (query.from_qid) |from_qid| {
                if (!std.mem.eql(u8, edge.from_qid, from_qid)) continue;
            }
            if (query.to_qid) |to_qid| {
                if (!std.mem.eql(u8, edge.to_qid, to_qid)) continue;
            }
            if (query.edge_type) |edge_type| {
                if (!std.mem.eql(u8, edge.edge_type, edge_type)) continue;
            }
            try edges.ensureUnusedCapacity(allocator, 1);
            const owned_qid = try allocator.dupe(u8, edge.qid);
            errdefer allocator.free(owned_qid);
            const owned_from = try allocator.dupe(u8, edge.from_qid);
            errdefer allocator.free(owned_from);
            const owned_to = try allocator.dupe(u8, edge.to_qid);
            errdefer allocator.free(owned_to);
            const owned_type = try allocator.dupe(u8, edge.edge_type);
            errdefer allocator.free(owned_type);
            edges.appendAssumeCapacity(.{
                .qid = owned_qid,
                .from_qid = owned_from,
                .to_qid = owned_to,
                .edge_type = owned_type,
                .properties_json = try allocator.dupe(u8, edge.properties_json),
            });
            if (edges.items.len >= query.limit) break;
        }
        return edges.toOwnedSlice(allocator);
    }

    /// Scans nodes in creation order. Indexed properties compare the values
    /// cached at write time; other properties parse each node's JSON.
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

        const total: u64 = self.records.items.len;
        var next: ?u64 = null;
        switch (query.order) {
            .oldest_first => {
                var seq: u64 = (query.after orelse 0) + 1;
                while (seq <= total) : (seq += 1) {
                    const candidate = &self.records.items[seq - 1];
                    if (!try recordMatches(allocator, candidate, query)) continue;
                    try qids.ensureUnusedCapacity(allocator, 1);
                    qids.appendAssumeCapacity(try allocator.dupe(u8, candidate.qid));
                    if (qids.items.len >= query.limit) {
                        next = seq;
                        break;
                    }
                }
            },
            .newest_first => {
                var seq: u64 = if (query.after) |after| @min(after -| 1, total) else total;
                while (seq >= 1) : (seq -= 1) {
                    const candidate = &self.records.items[seq - 1];
                    if (!try recordMatches(allocator, candidate, query)) continue;
                    try qids.ensureUnusedCapacity(allocator, 1);
                    qids.appendAssumeCapacity(try allocator.dupe(u8, candidate.qid));
                    if (qids.items.len >= query.limit) {
                        next = seq;
                        break;
                    }
                }
            },
        }
        return .{ .qids = try qids.toOwnedSlice(allocator), .next = next };
    }

    fn recordMatches(allocator: std.mem.Allocator, candidate: *const NodeRecord, query: storage.NodeQuery) !bool {
        if (query.label) |label| {
            if (!std.mem.eql(u8, candidate.label, label)) return false;
        }
        for (query.where) |match| {
            if (storage.indexedPropertyIndex(match.name)) |index| {
                const value = candidate.indexed[index] orelse return false;
                if (!std.mem.eql(u8, value, match.value)) return false;
            }
        }
        return storage.matchesUnindexedJson(allocator, candidate.properties_json, query.where);
    }

    /// BM25 (k1=1.2, b=0.75) over each searchable node's index text.
    /// An empty query enumerates every node, including unsearchable ones, in
    /// creation order.
    fn fullTextSearch(context: *anyopaque, allocator: std.mem.Allocator, query: storage.FullTextQuery) ![]storage.SearchHit {
        const self = ctx(context);
        var hits = std.ArrayList(storage.SearchHit).empty;
        errdefer {
            for (hits.items) |hit| allocator.free(hit.qid);
            hits.deinit(allocator);
        }
        if (query.limit == 0) return hits.toOwnedSlice(allocator);

        if (query.text.len == 0) {
            for (self.records.items) |entry| {
                if (query.only_label) |lbl| {
                    if (!std.mem.eql(u8, entry.label, lbl)) continue;
                } else if (std.mem.eql(u8, entry.label, "CognitiveCheck")) {
                    continue;
                }
                if (query.exclude_assertions and std.mem.eql(u8, entry.label, "Assertion")) continue;
                if (query.scope_filter) |sf| {
                    const where = [_]storage.PropertyMatch{sf};
                    if (!try recordMatches(allocator, &entry, .{ .where = &where })) continue;
                }
                try hits.append(allocator, .{
                    .qid = try allocator.dupe(u8, entry.qid),
                    .score = 1.0,
                });
                if (hits.items.len >= query.limit) break;
            }
            return hits.toOwnedSlice(allocator);
        }

        const query_index = try tokenize(allocator, query.text);
        defer query_index.deinit(allocator);
        const query_terms = try uniqueTerms(allocator, query_index.terms);
        defer allocator.free(query_terms);
        if (query_terms.len == 0) return hits.toOwnedSlice(allocator);

        // Pass 1: corpus statistics and per-document term frequencies.
        const term_count = query_terms.len;
        var records = std.ArrayList(*const NodeRecord).empty;
        defer records.deinit(allocator);
        var frequencies = std.ArrayList(u32).empty;
        defer frequencies.deinit(allocator);
        const document_frequency = try allocator.alloc(u32, term_count);
        defer allocator.free(document_frequency);
        @memset(document_frequency, 0);
        var corpus_size: usize = 0;
        var total_length: usize = 0;

        for (self.records.items) |*record| {
            const terms = record.index.terms;
            if (terms.len == 0) continue;
            corpus_size += 1;
            total_length += terms.len;

            const start = frequencies.items.len;
            try frequencies.appendNTimes(allocator, 0, term_count);
            const row = frequencies.items[start..];
            var matched = false;
            for (terms) |term| {
                for (query_terms, 0..) |query_term, term_index| {
                    if (std.mem.eql(u8, term, query_term)) {
                        row[term_index] += 1;
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) {
                frequencies.shrinkRetainingCapacity(start);
                continue;
            }
            if (query.match_all_terms) {
                var has_all = true;
                for (row) |count| {
                    if (count == 0) {
                        has_all = false;
                        break;
                    }
                }
                if (!has_all) {
                    frequencies.shrinkRetainingCapacity(start);
                    continue;
                }
            }
            for (row, 0..) |count, term_index| {
                if (count > 0) document_frequency[term_index] += 1;
            }
            try records.append(allocator, record);
        }
        if (records.items.len == 0) return hits.toOwnedSlice(allocator);

        // Pass 2: score matching documents.
        const n: f32 = @floatFromInt(corpus_size);
        const average_length: f32 = @as(f32, @floatFromInt(total_length)) / n;
        const idf = try allocator.alloc(f32, term_count);
        defer allocator.free(idf);
        for (document_frequency, 0..) |df_count, term_index| {
            const df: f32 = @floatFromInt(df_count);
            idf[term_index] = @log(1.0 + (n - df + 0.5) / (df + 0.5));
        }
        for (records.items, 0..) |record, record_index| {
            const row = frequencies.items[record_index * term_count .. (record_index + 1) * term_count];
            const length: f32 = @floatFromInt(record.index.terms.len);
            const norm = bm25_k1 * (1.0 - bm25_b + bm25_b * length / average_length);
            var score: f32 = 0;
            for (row, 0..) |count, term_index| {
                if (count == 0) continue;
                const tf: f32 = @floatFromInt(count);
                score += idf[term_index] * tf * (bm25_k1 + 1.0) / (tf + norm);
            }
            if (score <= 0) continue;
            if (query.only_label) |lbl| {
                if (!std.mem.eql(u8, record.label, lbl)) continue;
            } else if (std.mem.eql(u8, record.label, "CognitiveCheck")) {
                continue;
            }
            if (query.exclude_assertions and std.mem.eql(u8, record.label, "Assertion")) continue;
            if (query.scope_filter) |sf| {
                const where = [_]storage.PropertyMatch{sf};
                if (!try recordMatches(allocator, record, .{ .where = &where })) continue;
            }
            try hits.append(allocator, .{
                .qid = try allocator.dupe(u8, record.qid),
                .score = score,
            });
        }

        std.mem.sort(storage.SearchHit, hits.items, {}, hitRanksBefore);
        if (hits.items.len > query.limit) {
            for (hits.items[query.limit..]) |hit| allocator.free(hit.qid);
            hits.shrinkRetainingCapacity(query.limit);
        }
        return hits.toOwnedSlice(allocator);
    }

    fn hitRanksBefore(_: void, left: storage.SearchHit, right: storage.SearchHit) bool {
        if (left.score != right.score) return left.score > right.score;
        return std.mem.order(u8, left.qid, right.qid) == .lt;
    }

    fn vectorSearch(_: *anyopaque, allocator: std.mem.Allocator, _: storage.VectorQuery) ![]storage.SearchHit {
        return allocator.alloc(storage.SearchHit, 0);
    }

    fn embedText(_: *anyopaque, _: std.mem.Allocator, _: []const u8) ![]f32 {
        return error.Unsupported;
    }

    /// No embeddings, so nothing to prefetch.
    fn prefetchEmbeddings(_: *anyopaque, _: []const []const u8) !void {}

    fn clearPrefetchedEmbeddings(_: *anyopaque) void {}

    fn appendStream(context: *anyopaque, stream: []const u8, payload_json: []const u8) !storage.StreamEntry {
        const self = ctx(context);
        const owned_stream = try self.allocator.dupe(u8, stream);
        var record_transferred = false;
        errdefer if (!record_transferred) self.allocator.free(owned_stream);
        const owned_payload = try self.allocator.dupe(u8, payload_json);
        errdefer if (!record_transferred) self.allocator.free(owned_payload);

        var notify_now: ?storage.StreamNotify = null;
        var wake_now = false;
        var result_entry: storage.StreamEntry = undefined;
        {
            self.stream_lock.lock();
            defer self.stream_lock.unlock();

            const seq_entry = try self.stream_sequences.getOrPut(self.allocator, stream);
            if (!seq_entry.found_existing) {
                seq_entry.key_ptr.* = self.allocator.dupe(u8, stream) catch |err| {
                    self.stream_sequences.removeByPtr(seq_entry.key_ptr);
                    return err;
                };
                seq_entry.value_ptr.* = 0;
            }
            const sequence = seq_entry.value_ptr.* + 1;
            const record = StreamRecord{
                .stream = owned_stream,
                .sequence = sequence,
                .payload_json = owned_payload,
            };
            record_transferred = true;
            errdefer record.deinit(self.allocator);
            try self.streams.append(self.allocator, record);
            seq_entry.value_ptr.* = sequence;

            if (self.tx_depth == 0) {
                _ = self.stream_epoch.fetchAdd(1, .release);
                notify_now = self.stream_notify;
                wake_now = true;
            } else {
                const pending_stream = try self.allocator.dupe(u8, stream);
                errdefer self.allocator.free(pending_stream);
                try self.tx_pending_publishes.append(self.allocator, .{
                    .stream = pending_stream,
                    .sequence = sequence,
                });
            }
            result_entry = .{
                .stream = record.stream,
                .sequence = record.sequence,
                .payload_json = record.payload_json,
            };
        }

        if (wake_now) {
            if (self.io) |io| {
                io.futexWake(u32, &self.stream_epoch.raw, std.math.maxInt(u32));
            }
            if (notify_now) |notify| {
                notify.on_publish(notify.context, stream, result_entry.sequence);
            }
        }
        return result_entry;
    }

    fn readStreamLocked(
        self: *InMemoryAdapter,
        allocator: std.mem.Allocator,
        stream: []const u8,
        after_sequence: u64,
        limit: usize,
    ) ![]storage.StreamEntry {
        var entries = std.ArrayList(storage.StreamEntry).empty;
        errdefer {
            for (entries.items) |entry| {
                allocator.free(entry.stream);
                allocator.free(entry.payload_json);
            }
            entries.deinit(allocator);
        }
        for (self.streams.items) |entry| {
            if (std.mem.eql(u8, entry.stream, stream) and entry.sequence > after_sequence) {
                const owned_stream = try allocator.dupe(u8, entry.stream);
                errdefer allocator.free(owned_stream);
                const owned_payload = try allocator.dupe(u8, entry.payload_json);
                errdefer allocator.free(owned_payload);
                try entries.append(allocator, .{
                    .stream = owned_stream,
                    .sequence = entry.sequence,
                    .payload_json = owned_payload,
                });
                if (entries.items.len >= limit) break;
            }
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
        const self = ctx(context);
        if (limit == 0) return allocator.alloc(storage.StreamEntry, 0);
        self.stream_lock.lock();
        defer self.stream_lock.unlock();
        return self.readStreamLocked(allocator, stream, after_sequence, limit);
    }

    fn waitForStream(
        context: *anyopaque,
        allocator: std.mem.Allocator,
        stream: []const u8,
        after_sequence: u64,
        limit: usize,
        timeout_ms: u32,
    ) ![]storage.StreamEntry {
        const self = ctx(context);
        if (limit == 0) return allocator.alloc(storage.StreamEntry, 0);
        const io_opt = self.io;
        const started = if (io_opt) |io| std.Io.Timestamp.now(io, .awake) else null;

        while (true) {
            self.stream_lock.lock();
            if (self.closing.load(.acquire)) {
                self.stream_lock.unlock();
                return error.InvalidRequest;
            }
            const observed_epoch = self.stream_epoch.load(.acquire);
            const entries = self.readStreamLocked(allocator, stream, after_sequence, limit) catch |err| {
                self.stream_lock.unlock();
                return err;
            };
            self.stream_lock.unlock();

            if (entries.len > 0 or timeout_ms == 0 or io_opt == null) {
                return entries;
            }
            allocator.free(entries);

            const io = io_opt.?;
            const elapsed_ms = started.?.untilNow(io, .awake).toMilliseconds();
            if (elapsed_ms >= timeout_ms) {
                return allocator.alloc(storage.StreamEntry, 0);
            }
            const remaining_ms: i64 = @as(i64, timeout_ms) - @max(elapsed_ms, 0);
            io.futexWaitTimeout(u32, &self.stream_epoch.raw, observed_epoch, .{
                .duration = .{
                    .clock = .awake,
                    .raw = .fromMilliseconds(remaining_ms),
                },
            }) catch {};
        }
    }

    fn setStreamNotify(context: *anyopaque, notify: ?storage.StreamNotify) void {
        const self = ctx(context);
        self.stream_lock.lock();
        defer self.stream_lock.unlock();
        self.stream_notify = notify;
    }

    fn beginTransaction(context: *anyopaque) !storage.Transaction {
        const self = ctx(context);
        self.stream_lock.lock();
        self.tx_depth += 1;
        const tx = storage.Transaction{ .id = self.next_tx_id };
        self.next_tx_id += 1;
        self.stream_lock.unlock();
        return tx;
    }

    fn commitTransaction(context: *anyopaque, _: storage.Transaction) !void {
        const self = ctx(context);
        var pending = std.ArrayList(PendingStreamPublish).empty;
        var notify_now: ?storage.StreamNotify = null;
        var wake_now = false;
        {
            self.stream_lock.lock();
            defer self.stream_lock.unlock();
            if (self.tx_depth > 0) self.tx_depth -= 1;
            if (self.tx_depth == 0 and self.tx_pending_publishes.items.len > 0) {
                pending = self.tx_pending_publishes;
                self.tx_pending_publishes = .empty;
                _ = self.stream_epoch.fetchAdd(1, .release);
                notify_now = self.stream_notify;
                wake_now = true;
            }
        }
        defer {
            for (pending.items) |item| self.allocator.free(item.stream);
            pending.deinit(self.allocator);
        }
        if (wake_now) {
            if (self.io) |io| {
                io.futexWake(u32, &self.stream_epoch.raw, std.math.maxInt(u32));
            }
            if (notify_now) |notify| {
                for (pending.items) |item| {
                    notify.on_publish(notify.context, item.stream, item.sequence);
                }
            }
        }
    }

    fn rollbackTransaction(context: *anyopaque, _: storage.Transaction) !void {
        const self = ctx(context);
        self.stream_lock.lock();
        defer self.stream_lock.unlock();
        if (self.tx_depth > 0) self.tx_depth -= 1;
        if (self.tx_depth == 0) {
            for (self.tx_pending_publishes.items) |item| self.allocator.free(item.stream);
            self.tx_pending_publishes.clearRetainingCapacity();
        }
    }

    fn verify(context: *anyopaque, allocator: std.mem.Allocator) ![]storage.VerificationIssue {
        const self = ctx(context);
        var issues = std.ArrayList(storage.VerificationIssue).empty;
        errdefer {
            freeIssues(allocator, issues.items);
            issues.deinit(allocator);
        }

        for (self.edges.items) |edge| {
            if (edge.deleted) continue;
            if (!self.nodes.contains(edge.from_qid)) {
                try appendIssue(allocator, &issues, "missing_edge_source", "edge source node is missing", edge.qid);
            }
            if (!self.nodes.contains(edge.to_qid)) {
                try appendIssue(allocator, &issues, "missing_edge_target", "edge target node is missing", edge.qid);
            }
        }

        for (self.records.items) |node| {
            if (isDerivedLabel(node.label)) {
                try verifyDerivedNode(self, allocator, &issues, node);
                try verifyEvidenceNotDeleted(self, allocator, &issues, node);
            }
        }

        return issues.toOwnedSlice(allocator);
    }

    /// One pass: a live derived node whose evidence is a tombstone.
    fn verifyEvidenceNotDeleted(
        self: *InMemoryAdapter,
        allocator: std.mem.Allocator,
        issues: *std.ArrayList(storage.VerificationIssue),
        node: NodeRecord,
    ) !void {
        const evidence_qid = node.indexed[storage.indexedPropertyIndex("evidenceQid").?] orelse return;
        const evidence = self.recordFor(evidence_qid) orelse return;
        if (!propertyBool(allocator, evidence.properties_json, "deleted")) return;
        if (propertyBool(allocator, node.properties_json, "deleted")) return;
        try appendIssue(allocator, issues, "active_derived_from_deleted_evidence", "active derived node references deleted evidence", node.qid);
    }

    fn verifyDerivedNode(
        self: *InMemoryAdapter,
        allocator: std.mem.Allocator,
        issues: *std.ArrayList(storage.VerificationIssue),
        node: NodeRecord,
    ) !void {
        if (propertyBool(allocator, node.properties_json, "deleted")) return;

        const state = try readOptionalString(allocator, node.properties_json, "state");
        defer if (state) |value| allocator.free(value);
        if (state == null or (!std.mem.eql(u8, state.?, "current") and !std.mem.eql(u8, state.?, "superseded") and !std.mem.eql(u8, state.?, "historical") and !std.mem.eql(u8, state.?, "suspect"))) {
            try appendIssue(allocator, issues, "invalid_derived_state", "active derived node has invalid state", node.qid);
        }

        const slot_key = try readOptionalString(allocator, node.properties_json, "slotKey");
        defer if (slot_key) |value| allocator.free(value);
        if (slot_key == null) {
            try appendIssue(allocator, issues, "missing_slot_key", "active derived node is missing slotKey", node.qid);
        } else if (!slotAllowedForLabel(node.label, slot_key.?)) {
            try appendIssue(allocator, issues, "slot_label_mismatch", "active derived node slotKey does not match label", node.qid);
        }

        const valid_from = try readOptionalString(allocator, node.properties_json, "validFrom");
        defer if (valid_from) |value| allocator.free(value);
        const valid_to = try readOptionalString(allocator, node.properties_json, "validTo");
        defer if (valid_to) |value| allocator.free(value);
        if (state) |value| {
            if (std.mem.eql(u8, value, "superseded") and valid_to == null) {
                try appendIssue(allocator, issues, "superseded_derived_missing_valid_to", "superseded derived node must have validTo", node.qid);
            }
        }
        if (valid_from != null and valid_to != null and std.mem.order(u8, valid_to.?, valid_from.?) == .lt) {
            try appendIssue(allocator, issues, "invalid_temporal_window", "derived node validTo is before validFrom", node.qid);
        }

        const evidence_qid = try readOptionalString(allocator, node.properties_json, "evidenceQid");
        defer if (evidence_qid) |value| allocator.free(value);
        if (evidence_qid == null) {
            try appendIssue(allocator, issues, "missing_evidence_qid", "active derived node is missing evidenceQid", node.qid);
            return;
        }

        _ = self.nodes.get(evidence_qid.?) orelse {
            try appendIssue(allocator, issues, "missing_evidence_node", "active derived node references missing evidence", node.qid);
            return;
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

    fn freeIssues(allocator: std.mem.Allocator, issues: []const storage.VerificationIssue) void {
        for (issues) |issue| {
            if (issue.qid) |qid| allocator.free(qid);
            if (issue.relatedQid) |qid| allocator.free(qid);
        }
    }

    fn isDerivedLabel(label: []const u8) bool {
        return std.mem.eql(u8, label, "Fact") or std.mem.eql(u8, label, "Preference") or std.mem.eql(u8, label, "Procedure");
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

    fn ctx(context: *anyopaque) *InMemoryAdapter {
        return @ptrCast(@alignCast(context));
    }

    fn backingAllocator(context: *anyopaque) std.mem.Allocator {
        return ctx(context).allocator;
    }

    fn hashNodeState(label: []const u8, properties_json: []const u8) u64 {
        var hasher = std.hash.Wyhash.init(0x7175_6970_755f_6e64);
        hasher.update(label);
        hasher.update(&.{0});
        hasher.update(properties_json);
        return hasher.final();
    }

    fn hashEdgeState(from_qid: []const u8, to_qid: []const u8, edge_type: []const u8, properties_json: []const u8) u64 {
        var hasher = std.hash.Wyhash.init(0x7175_6970_755f_6564);
        hasher.update(from_qid);
        hasher.update(&.{0});
        hasher.update(to_qid);
        hasher.update(&.{0});
        hasher.update(edge_type);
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
        const forked = try allocator.create(InMemoryAdapter);
        errdefer allocator.destroy(forked);
        forked.* = InMemoryAdapter.init(allocator);
        forked.io = self.io;
        forked.is_fork = true;
        errdefer forked.deinit();

        for (self.records.items) |rec| {
            try putNode(forked, .{
                .qid = rec.qid,
                .label = rec.label,
                .properties_json = rec.properties_json,
            });
            const k = try allocator.dupe(u8, rec.qid);
            errdefer allocator.free(k);
            try forked.fork_base_node_hashes.put(allocator, k, hashNodeState(rec.label, rec.properties_json));
        }

        for (self.edges.items) |edge| {
            if (edge.deleted) continue;
            try putEdge(forked, .{
                .qid = edge.qid,
                .from_qid = edge.from_qid,
                .to_qid = edge.to_qid,
                .edge_type = edge.edge_type,
                .properties_json = edge.properties_json,
            });
            const ek = try allocator.dupe(u8, edge.qid);
            errdefer allocator.free(ek);
            try forked.fork_base_edge_hashes.put(
                allocator,
                ek,
                hashEdgeState(edge.from_qid, edge.to_qid, edge.edge_type, edge.properties_json),
            );
        }

        self.stream_lock.lock();
        defer self.stream_lock.unlock();
        for (self.streams.items) |entry| {
            const owned_stream = try allocator.dupe(u8, entry.stream);
            errdefer allocator.free(owned_stream);
            const owned_payload = try allocator.dupe(u8, entry.payload_json);
            errdefer allocator.free(owned_payload);
            try forked.streams.append(allocator, .{
                .stream = owned_stream,
                .sequence = entry.sequence,
                .payload_json = owned_payload,
            });
            const seq_gop = try forked.stream_sequences.getOrPut(allocator, entry.stream);
            if (!seq_gop.found_existing) {
                seq_gop.key_ptr.* = allocator.dupe(u8, entry.stream) catch |err| {
                    forked.stream_sequences.removeByPtr(seq_gop.key_ptr);
                    return err;
                };
                seq_gop.value_ptr.* = entry.sequence;
            } else {
                seq_gop.value_ptr.* = @max(seq_gop.value_ptr.*, entry.sequence);
            }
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

        for (branch.records.items) |rec| {
            if (isInternalDiffCountSkipLabel(rec.label)) continue;
            const cur_h = hashNodeState(rec.label, rec.properties_json);
            const base_h: ?u64 = if (branch.is_fork)
                branch.fork_base_node_hashes.get(rec.qid)
            else if (base.recordFor(rec.qid)) |b_rec|
                hashNodeState(b_rec.label, b_rec.properties_json)
            else
                null;

            if (base_h) |bh| {
                if (bh != cur_h) nodes_modified += 1;
            } else {
                nodes_added += 1;
                if (try extractDiffItemText(allocator, rec.label, rec.properties_json)) |txt| {
                    errdefer allocator.free(txt);
                    const qid_cp = try allocator.dupe(u8, rec.qid);
                    errdefer allocator.free(qid_cp);
                    const lbl_cp = try allocator.dupe(u8, rec.label);
                    errdefer allocator.free(lbl_cp);
                    try added_items.append(allocator, .{
                        .qid = qid_cp,
                        .label = lbl_cp,
                        .text = txt,
                    });
                }
            }
        }

        for (branch.edges.items) |edge| {
            if (edge.deleted) continue;
            const existed = if (branch.is_fork)
                branch.fork_base_edge_hashes.contains(edge.qid)
            else
                base.edge_index.contains(edge.qid);
            if (!existed) edges_added += 1;
        }

        return .{
            .nodes_added = nodes_added,
            .nodes_modified = nodes_modified,
            .edges_added = edges_added,
            .added_items = try added_items.toOwnedSlice(allocator),
        };
    }

    fn mergeForkAdapter(target_ctx: *anyopaque, fork_ctx: *anyopaque, _: std.mem.Allocator) !storage.BranchMergeStats {
        const target = ctx(target_ctx);
        const fork = ctx(fork_ctx);
        var stats = storage.BranchMergeStats{};

        for (fork.records.items) |rec| {
            const cur_h = hashNodeState(rec.label, rec.properties_json);
            if (fork.fork_base_node_hashes.get(rec.qid)) |base_h| {
                if (cur_h == base_h) continue;
                try putNode(target, .{
                    .qid = rec.qid,
                    .label = rec.label,
                    .properties_json = rec.properties_json,
                });
                if (!isInternalDiffCountSkipLabel(rec.label)) stats.nodes_modified += 1;
            } else {
                const already_in_target = target.nodes.contains(rec.qid);
                if (already_in_target and std.mem.eql(u8, rec.label, "Job")) continue;
                try putNode(target, .{
                    .qid = rec.qid,
                    .label = rec.label,
                    .properties_json = rec.properties_json,
                });
                if (!isInternalDiffCountSkipLabel(rec.label)) {
                    if (already_in_target) stats.nodes_modified += 1 else stats.nodes_added += 1;
                }
            }
        }

        var del_it = fork.fork_base_edge_hashes.keyIterator();
        while (del_it.next()) |base_eqid| {
            if (fork.edge_index.contains(base_eqid.*)) continue;
            for (fork.edges.items) |edge| {
                if (edge.deleted and std.mem.eql(u8, edge.qid, base_eqid.*)) {
                    try deleteEdge(target, edge.from_qid, edge.to_qid, edge.edge_type);
                    stats.edges_deleted += 1;
                    break;
                }
            }
        }

        for (fork.edges.items) |edge| {
            if (edge.deleted) continue;
            const cur_eh = hashEdgeState(edge.from_qid, edge.to_qid, edge.edge_type, edge.properties_json);
            if (fork.fork_base_edge_hashes.get(edge.qid)) |base_eh| {
                if (cur_eh == base_eh) continue;
                try putEdge(target, .{
                    .qid = edge.qid,
                    .from_qid = edge.from_qid,
                    .to_qid = edge.to_qid,
                    .edge_type = edge.edge_type,
                    .properties_json = edge.properties_json,
                });
                stats.edges_modified += 1;
            } else {
                const existed = target.edge_index.contains(edge.qid);
                try putEdge(target, .{
                    .qid = edge.qid,
                    .from_qid = edge.from_qid,
                    .to_qid = edge.to_qid,
                    .edge_type = edge.edge_type,
                    .properties_json = edge.properties_json,
                });
                if (existed) stats.edges_modified += 1 else stats.edges_added += 1;
            }
        }

        return stats;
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
};

/// Labels that are never full-text hits: bookkeeping nodes and the
/// Session/Turn containers, which carry no searchable text of their own.
fn isExcludedSearchLabel(label: []const u8) bool {
    const excluded = [_][]const u8{ "Job", "Idempotency", "Schema", "Migration", "Session", "Turn" };
    for (excluded) |name| {
        if (std.mem.eql(u8, label, name)) return true;
    }
    return false;
}

const ParsedNodePlan = struct {
    index: IndexedText = .{},
    indexed: storage.IndexedValues = @splat(null),
};

/// Single-pass parse of `properties_json` for both indexed equality fields and
/// full-text BM25 terms, matching `LatticeAdapter.searchTextFor` semantics.
fn parseNodePlan(allocator: std.mem.Allocator, label: []const u8, properties_json: []const u8) !ParsedNodePlan {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, properties_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return .{},
    };
    defer parsed.deinit();
    const object = switch (parsed.value) {
        .object => |object| object,
        else => return .{},
    };
    const indexed = try storage.indexedValuesFromObject(allocator, object);
    errdefer storage.freeIndexedValues(allocator, indexed);
    const index = try buildIndexFromObject(allocator, label, object);
    return .{ .index = index, .indexed = indexed };
}

fn isBlankText(text: []const u8) bool {
    return std.mem.trim(u8, text, " \t\r\n").len == 0;
}

fn appendStringListOrScalar(writer: *std.Io.Writer, val_opt: ?std.json.Value) !void {
    const val = val_opt orelse return;
    switch (val) {
        .array => |arr| for (arr.items) |item| {
            if (item == .string and !isBlankText(item.string)) {
                try writer.print("\n{s}", .{item.string});
            }
        },
        .string => |s| if (!isBlankText(s)) try writer.print("\n{s}", .{s}),
        else => {},
    }
}

fn hasNonBlankListOrScalar(val_opt: ?std.json.Value) bool {
    const val = val_opt orelse return false;
    return switch (val) {
        .array => |arr| blk: {
            for (arr.items) |item| {
                if (item == .string and !isBlankText(item.string)) break :blk true;
            }
            break :blk false;
        },
        .string => |s| !isBlankText(s),
        else => false,
    };
}

fn buildIndexFromObject(allocator: std.mem.Allocator, label: []const u8, object: std.json.ObjectMap) !IndexedText {
    if (isExcludedSearchLabel(label)) return .{};
    if (object.get("deleted")) |value| {
        if (value == .bool and value.bool) return .{};
    }
    if (object.get("searchable")) |value| {
        if (value == .bool and !value.bool) return .{};
    }
    const cues_val = object.get("searchCues");
    const has_cues = hasNonBlankListOrScalar(cues_val);

    if (std.mem.eql(u8, label, "CognitiveCheck")) {
        for ([_][]const u8{ "triggerSignature", "title", "readerCheck", "consolidationCheck", "text" }) |chk_field| {
            if (object.get(chk_field)) |fv| {
                if (fv == .string and !isBlankText(fv.string)) {
                    if (!has_cues) return tokenize(allocator, fv.string);
                    var writer: std.Io.Writer.Allocating = .init(allocator);
                    defer writer.deinit();
                    try writer.writer.writeAll(fv.string);
                    try appendStringListOrScalar(&writer.writer, cues_val);
                    return tokenize(allocator, writer.written());
                }
            }
        }
    }

    if (std.mem.eql(u8, label, "Inquiry")) {
        const q_val = object.get("question") orelse object.get("text");
        const r_val = object.get("rationale");
        const q_str: ?[]const u8 = if (q_val) |qv| (if (qv == .string and !isBlankText(qv.string)) qv.string else null) else null;
        const r_str: ?[]const u8 = if (r_val) |rv| (if (rv == .string and !isBlankText(rv.string)) rv.string else null) else null;
        if (q_str != null or r_str != null) {
            var writer: std.Io.Writer.Allocating = .init(allocator);
            defer writer.deinit();
            if (q_str) |qs| try writer.writer.writeAll(qs);
            if (r_str) |rs| {
                if (q_str != null) try writer.writer.writeByte('\n');
                try writer.writer.writeAll(rs);
            }
            try appendStringListOrScalar(&writer.writer, object.get("suggestedQueries"));
            if (has_cues) try appendStringListOrScalar(&writer.writer, cues_val);
            return tokenize(allocator, writer.written());
        }
    }

    const fields = [_][]const u8{ "searchText", "content", "text", "name" };
    for (fields) |field| {
        const value = object.get(field) orelse continue;
        switch (value) {
            .string => |text| {
                if (isBlankText(text)) continue;
                if (!has_cues) return tokenize(allocator, text);
                var writer: std.Io.Writer.Allocating = .init(allocator);
                defer writer.deinit();
                try writer.writer.writeAll(text);
                try appendStringListOrScalar(&writer.writer, cues_val);
                return tokenize(allocator, writer.written());
            },
            else => continue,
        }
    }
    if (object.get("canonicalName")) |cn_val| {
        if (cn_val == .string and !isBlankText(cn_val.string)) {
            var writer: std.Io.Writer.Allocating = .init(allocator);
            defer writer.deinit();
            try writer.writer.writeAll(cn_val.string);
            try appendStringListOrScalar(&writer.writer, object.get("aliases"));
            if (has_cues) try appendStringListOrScalar(&writer.writer, cues_val);
            return tokenize(allocator, writer.written());
        }
    }
    return .{};
}

/// Lowercased alphanumeric tokens (non-ASCII bytes stay inside tokens so
/// UTF-8 words are kept whole), minus a small stopword list.
fn tokenize(allocator: std.mem.Allocator, text: []const u8) !IndexedText {
    const buffer = try allocator.alloc(u8, text.len);
    errdefer allocator.free(buffer);
    for (text, 0..) |byte, index| buffer[index] = std.ascii.toLower(byte);

    var terms = std.ArrayList([]const u8).empty;
    errdefer terms.deinit(allocator);
    var start: ?usize = null;
    for (buffer, 0..) |byte, index| {
        if (isTokenByte(byte)) {
            if (start == null) start = index;
            continue;
        }
        if (start) |token_start| {
            try appendTerm(allocator, &terms, buffer[token_start..index]);
            start = null;
        }
    }
    if (start) |token_start| {
        try appendTerm(allocator, &terms, buffer[token_start..]);
    }
    if (terms.items.len == 0) {
        terms.deinit(allocator);
        allocator.free(buffer);
        return .{};
    }
    return .{ .buffer = buffer, .terms = try terms.toOwnedSlice(allocator) };
}

/// Drops stopwords and folds regular plurals in place ("responses" -> "response",
/// "memories" -> "memory", without corrupting "news", "paris", "status").
fn appendTerm(allocator: std.mem.Allocator, terms: *std.ArrayList([]const u8), token: []u8) !void {
    if (isStopWord(token)) return;
    if (token.len <= 64) {
        var norm_buf: [65]u8 = undefined;
        const norm = storage.normalizeSearchTerm(token, &norm_buf);
        if (isStopWord(norm)) return;
        @memcpy(token[0..norm.len], norm);
        try terms.append(allocator, token[0..norm.len]);
        return;
    }
    try terms.append(allocator, token);
}

fn isTokenByte(byte: u8) bool {
    return std.ascii.isAlphanumeric(byte) or byte >= 0x80;
}

fn uniqueTerms(allocator: std.mem.Allocator, terms: []const []const u8) ![]const []const u8 {
    var unique = std.ArrayList([]const u8).empty;
    errdefer unique.deinit(allocator);
    outer: for (terms) |term| {
        for (unique.items) |existing| {
            if (std.mem.eql(u8, existing, term)) continue :outer;
        }
        try unique.append(allocator, term);
    }
    return unique.toOwnedSlice(allocator);
}

fn isStopWord(token: []const u8) bool {
    const stop_words = [_][]const u8{
        "a",   "an",  "and",  "as",     "at",    "be",    "before", "did",
        "do",  "for", "her",  "his",    "i",     "in",    "is",     "it",
        "of",  "on",  "or",   "should", "that",  "the",   "this",   "to",
        "was", "we",  "what", "when",   "where", "which", "who",    "with",
    };
    for (stop_words) |word| {
        if (std.mem.eql(u8, token, word)) return true;
    }
    return false;
}

test "in-memory adapter stores nodes and searches text" {
    var adapter_state = InMemoryAdapter.init(std.testing.allocator);
    defer adapter_state.deinit();
    const adapter = adapter_state.adapter();

    try adapter.putNode(.{
        .qid = "q_msg_1",
        .label = "Message",
        .properties_json = "{\"text\":\"Use pnpm\"}",
    });

    const hits = try adapter.fullTextSearch(std.testing.allocator, .{ .text = "pnpm", .limit = 10 });
    defer {
        for (hits) |hit| std.testing.allocator.free(hit.qid);
        std.testing.allocator.free(hits);
    }

    try std.testing.expectEqual(@as(usize, 1), hits.len);
    try std.testing.expectEqualStrings("q_msg_1", hits[0].qid);
}

test "in-memory search indexes text fields, not property keys" {
    var adapter_state = InMemoryAdapter.init(std.testing.allocator);
    defer adapter_state.deinit();
    const adapter = adapter_state.adapter();

    try adapter.putNode(.{
        .qid = "q_msg_1",
        .label = "Message",
        .properties_json = "{\"kind\":\"message\",\"content\":\"Bring the snacks\",\"sessionQid\":\"q_sess_1\"}",
    });
    try adapter.putNode(.{
        .qid = "q_note_1",
        .label = "Observation",
        .properties_json = "{\"searchText\":\"zulu\",\"content\":\"yankee\"}",
    });

    for ([_][]const u8{ "kind", "session", "message", "yankee" }) |text| {
        const hits = try adapter.fullTextSearch(std.testing.allocator, .{ .text = text, .limit = 10 });
        defer freeTestHits(hits);
        try std.testing.expectEqual(@as(usize, 0), hits.len);
    }
    const snack_hits = try adapter.fullTextSearch(std.testing.allocator, .{ .text = "snack", .limit = 10 });
    defer freeTestHits(snack_hits);
    try std.testing.expectEqual(@as(usize, 1), snack_hits.len);
    try std.testing.expectEqualStrings("q_msg_1", snack_hits[0].qid);
    const zulu_hits = try adapter.fullTextSearch(std.testing.allocator, .{ .text = "zulu", .limit = 10 });
    defer freeTestHits(zulu_hits);
    try std.testing.expectEqual(@as(usize, 1), zulu_hits.len);
    try std.testing.expectEqualStrings("q_note_1", zulu_hits[0].qid);
}

test "in-memory BM25 ranks rare and dense matches first and truncates after sorting" {
    var adapter_state = InMemoryAdapter.init(std.testing.allocator);
    defer adapter_state.deinit();
    const adapter = adapter_state.adapter();

    const docs = [_][2][]const u8{
        .{ "q_doc_1", "apple pie recipe from grandma" },
        .{ "q_doc_2", "apple tart" },
        .{ "q_doc_3", "apple juice" },
        .{ "q_doc_4", "zebra crossing near the market" },
        .{ "q_doc_5", "pie" },
    };
    for (docs) |doc| {
        const props = try std.fmt.allocPrint(std.testing.allocator, "{{\"content\":\"{s}\"}}", .{doc[1]});
        defer std.testing.allocator.free(props);
        try adapter.putNode(.{ .qid = doc[0], .label = "Message", .properties_json = props });
    }

    const all = try adapter.fullTextSearch(std.testing.allocator, .{ .text = "apple zebra", .limit = 10 });
    defer freeTestHits(all);
    try std.testing.expectEqual(@as(usize, 4), all.len);
    try std.testing.expectEqualStrings("q_doc_4", all[0].qid);
    for (all[1..], 1..) |hit, index| {
        try std.testing.expect(hit.score <= all[index - 1].score);
    }

    const top = try adapter.fullTextSearch(std.testing.allocator, .{ .text = "apple zebra", .limit = 1 });
    defer freeTestHits(top);
    try std.testing.expectEqual(@as(usize, 1), top.len);
    try std.testing.expectEqualStrings("q_doc_4", top[0].qid);

    const pie = try adapter.fullTextSearch(std.testing.allocator, .{ .text = "pie", .limit = 10 });
    defer freeTestHits(pie);
    try std.testing.expectEqual(@as(usize, 2), pie.len);
    try std.testing.expectEqualStrings("q_doc_5", pie[0].qid);
    try std.testing.expect(pie[0].score > pie[1].score);
}

test "in-memory search skips unsearchable nodes but empty query enumerates them" {
    var adapter_state = InMemoryAdapter.init(std.testing.allocator);
    defer adapter_state.deinit();
    const adapter = adapter_state.adapter();

    try adapter.putNode(.{ .qid = "q_msg_1", .label = "Message", .properties_json = "{\"content\":\"alpha long message\",\"searchable\":false}" });
    try adapter.putNode(.{ .qid = "q_chunk_1_0", .label = "Chunk", .properties_json = "{\"content\":\"alpha chunk\"}" });
    try adapter.putNode(.{ .qid = "q_sess_1", .label = "Session", .properties_json = "{\"content\":\"alpha\"}" });
    try adapter.putNode(.{ .qid = "q_turn_1", .label = "Turn", .properties_json = "{\"text\":\"alpha\"}" });
    try adapter.putNode(.{ .qid = "q_job_1", .label = "Job", .properties_json = "{\"text\":\"alpha\"}" });

    const hits = try adapter.fullTextSearch(std.testing.allocator, .{ .text = "alpha", .limit = 10 });
    defer freeTestHits(hits);
    try std.testing.expectEqual(@as(usize, 1), hits.len);
    try std.testing.expectEqualStrings("q_chunk_1_0", hits[0].qid);

    const all = try adapter.fullTextSearch(std.testing.allocator, .{ .text = "", .limit = 100 });
    defer freeTestHits(all);
    try std.testing.expectEqual(@as(usize, 5), all.len);

    const stop_only = try adapter.fullTextSearch(std.testing.allocator, .{ .text = "what is the", .limit = 10 });
    defer freeTestHits(stop_only);
    try std.testing.expectEqual(@as(usize, 0), stop_only.len);
}

test "in-memory adapter finds nodes by label and property in creation order" {
    var adapter_state = InMemoryAdapter.init(std.testing.allocator);
    defer adapter_state.deinit();
    try storage.expectFindNodesContract(adapter_state.adapter());
}

test "in-memory adapter reports storage capabilities" {
    var adapter_state = InMemoryAdapter.init(std.testing.allocator);
    defer adapter_state.deinit();
    const adapter = adapter_state.adapter();
    const caps = adapter.capabilities();

    try std.testing.expectEqualStrings("memory", caps.backend);
    try std.testing.expect(!caps.durable);
    try std.testing.expect(caps.full_text);
    try std.testing.expect(!caps.vector);
}

test "in-memory verification reports dangling edges" {
    var adapter_state = InMemoryAdapter.init(std.testing.allocator);
    defer adapter_state.deinit();
    const adapter = adapter_state.adapter();

    try adapter.putEdge(.{
        .qid = "q_edge_1",
        .from_qid = "q_missing_source",
        .to_qid = "q_missing_target",
        .edge_type = "EVIDENCED_BY",
        .properties_json = "{}",
    });

    const issues = try adapter.verify(std.testing.allocator);
    defer {
        for (issues) |issue| {
            if (issue.qid) |qid| std.testing.allocator.free(qid);
        }
        std.testing.allocator.free(issues);
    }

    try std.testing.expectEqual(@as(usize, 2), issues.len);
}

test "in-memory verification reports missing derived evidence" {
    var adapter_state = InMemoryAdapter.init(std.testing.allocator);
    defer adapter_state.deinit();
    const adapter = adapter_state.adapter();

    try adapter.putNode(.{
        .qid = "q_fact_1",
        .label = "Fact",
        .properties_json = "{\"kind\":\"fact\",\"text\":\"The repo uses pnpm.\",\"slotKey\":\"project.package_manager\",\"value\":\"pnpm\",\"state\":\"current\",\"validFrom\":\"2026-01-01T00:00:00Z\",\"validTo\":null,\"evidenceQid\":\"q_msg_missing\",\"deleted\":false}",
    });

    const issues = try adapter.verify(std.testing.allocator);
    defer freeVerificationIssues(std.testing.allocator, issues);

    try std.testing.expect(hasIssueCode(issues, "missing_evidence_node"));
}

test "in-memory verification reports active derived memory from deleted evidence" {
    var adapter_state = InMemoryAdapter.init(std.testing.allocator);
    defer adapter_state.deinit();
    const adapter = adapter_state.adapter();

    try adapter.putNode(.{
        .qid = "q_msg_1",
        .label = "Message",
        .properties_json = "{\"kind\":\"tombstone\",\"deleted\":true,\"state\":\"deleted\",\"previousLabel\":\"Message\"}",
    });
    try adapter.putNode(.{
        .qid = "q_fact_1",
        .label = "Fact",
        .properties_json = "{\"kind\":\"fact\",\"text\":\"The repo uses pnpm.\",\"slotKey\":\"project.package_manager\",\"value\":\"pnpm\",\"state\":\"current\",\"validFrom\":\"2026-01-01T00:00:00Z\",\"validTo\":null,\"evidenceQid\":\"q_msg_1\",\"deleted\":false}",
    });

    const issues = try adapter.verify(std.testing.allocator);
    defer freeVerificationIssues(std.testing.allocator, issues);

    try std.testing.expect(hasIssueCode(issues, "active_derived_from_deleted_evidence"));
}

test "in-memory verification reports derived slot label mismatch" {
    var adapter_state = InMemoryAdapter.init(std.testing.allocator);
    defer adapter_state.deinit();
    const adapter = adapter_state.adapter();

    try adapter.putNode(.{
        .qid = "q_msg_1",
        .label = "Message",
        .properties_json = "{\"kind\":\"message\",\"content\":\"Please be concise.\",\"deleted\":false}",
    });
    try adapter.putNode(.{
        .qid = "q_fact_1",
        .label = "Fact",
        .properties_json = "{\"kind\":\"fact\",\"text\":\"The user prefers concise responses.\",\"slotKey\":\"user.response_style\",\"value\":\"concise\",\"state\":\"current\",\"validFrom\":\"2026-01-01T00:00:00Z\",\"validTo\":null,\"evidenceQid\":\"q_msg_1\",\"deleted\":false}",
    });

    const issues = try adapter.verify(std.testing.allocator);
    defer freeVerificationIssues(std.testing.allocator, issues);

    try std.testing.expect(hasIssueCode(issues, "slot_label_mismatch"));
}

fn hasIssueCode(issues: []const storage.VerificationIssue, code: []const u8) bool {
    for (issues) |issue| {
        if (std.mem.eql(u8, issue.code, code)) return true;
    }
    return false;
}

fn freeVerificationIssues(allocator: std.mem.Allocator, issues: []const storage.VerificationIssue) void {
    for (issues) |issue| {
        if (issue.qid) |qid| allocator.free(qid);
    }
    allocator.free(issues);
}

fn freeTestHits(hits: []const storage.SearchHit) void {
    for (hits) |hit| std.testing.allocator.free(hit.qid);
    std.testing.allocator.free(hits);
}

test "in-memory adapter deletes edges, stems plurals, and sequences streams independently" {
    const allocator = std.testing.allocator;
    var adapter_state = InMemoryAdapter.init(allocator);
    defer adapter_state.deinit();
    const adapter = adapter_state.adapter();

    try adapter.putNode(.{ .qid = "q_sum_1", .label = "Summary", .properties_json = "{\"text\":\"archived memories in boxes\"}" });
    try adapter.putNode(.{ .qid = "q_msg_2", .label = "Message", .properties_json = "{\"content\":\"brand new Paris status\"}" });
    try adapter.putNode(.{ .qid = "q_msg_3", .label = "Message", .properties_json = "{\"content\":\"evening news\"}" });

    try adapter.putEdge(.{ .qid = "q_edge_1", .from_qid = "q_sum_1", .to_qid = "q_msg_2", .edge_type = "EVIDENCED_BY", .properties_json = "{}" });
    try adapter.putEdge(.{ .qid = "q_edge_2", .from_qid = "q_sum_1", .to_qid = "q_msg_3", .edge_type = "EVIDENCED_BY", .properties_json = "{}" });
    try adapter.deleteEdge("q_sum_1", "q_msg_2", "EVIDENCED_BY");

    const edges = try adapter.findEdges(allocator, .{ .from_qid = "q_sum_1", .edge_type = "EVIDENCED_BY" });
    defer adapter.freeEdges(allocator, edges);
    try std.testing.expectEqual(@as(usize, 1), edges.len);
    try std.testing.expectEqualStrings("q_msg_3", edges[0].to_qid);

    for ([_][]const u8{ "memory", "box" }) |term| {
        const hits = try adapter.fullTextSearch(allocator, .{ .text = term, .limit = 10 });
        defer freeTestHits(hits);
        try std.testing.expectEqual(@as(usize, 1), hits.len);
        try std.testing.expectEqualStrings("q_sum_1", hits[0].qid);
    }
    const news_hits = try adapter.fullTextSearch(allocator, .{ .text = "news", .limit = 10 });
    defer freeTestHits(news_hits);
    try std.testing.expectEqual(@as(usize, 1), news_hits.len);
    try std.testing.expectEqualStrings("q_msg_3", news_hits[0].qid);

    try std.testing.expectEqual(@as(u64, 1), (try adapter.appendStream("s.a", "{}")).sequence);
    try std.testing.expectEqual(@as(u64, 1), (try adapter.appendStream("s.b", "{}")).sequence);
    try std.testing.expectEqual(@as(u64, 2), (try adapter.appendStream("s.a", "{}")).sequence);
}

test "in-memory adapter waitForStream wakes immediately on commit and notifies listeners" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var adapter_state = InMemoryAdapter.initWithIo(allocator, io);
    defer adapter_state.deinit();
    const adapter = adapter_state.adapter();

    const NotifyTracker = struct {
        count: std.atomic.Value(usize) = .init(0),
        last_seq: std.atomic.Value(u64) = .init(0),

        fn onPublish(ctx_ptr: *anyopaque, stream: []const u8, seq: u64) void {
            if (!std.mem.eql(u8, stream, "quipu.extract.requested")) return;
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            self.last_seq.store(seq, .release);
            _ = self.count.fetchAdd(1, .acq_rel);
        }
    };
    var tracker = NotifyTracker{};
    adapter.setStreamNotify(.{ .context = &tracker, .on_publish = NotifyTracker.onPublish });

    const Waiter = struct {
        store: storage.Adapter,
        allocator: std.mem.Allocator,
        ready: std.atomic.Value(bool) = .init(false),
        got_count: usize = 0,
        got_seq: u64 = 0,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            self.ready.store(true, .release);
            const entries = self.store.waitForStream(self.allocator, "quipu.extract.requested", 0, 10, 5000) catch |e| {
                self.err = e;
                return;
            };
            defer {
                for (entries) |entry| {
                    self.allocator.free(entry.stream);
                    self.allocator.free(entry.payload_json);
                }
                self.allocator.free(entries);
            }
            self.got_count = entries.len;
            if (entries.len > 0) self.got_seq = entries[0].sequence;
        }
    };

    var waiter = Waiter{ .store = adapter, .allocator = allocator };
    const started = std.Io.Timestamp.now(io, .awake);
    const thread = try std.Thread.spawn(.{}, Waiter.run, .{&waiter});
    while (!waiter.ready.load(.acquire)) std.atomic.spinLoopHint();
    _ = io.sleep(std.Io.Duration.fromMilliseconds(20), .awake) catch {};

    // Rolled-back transaction must not notify; committed transaction wakes immediately.
    {
        const rolled_tx = try adapter.beginTransaction();
        try adapter.rollbackTransaction(rolled_tx);
    }
    try std.testing.expectEqual(@as(usize, 0), tracker.count.load(.acquire));

    {
        const tx = try adapter.beginTransaction();
        _ = try adapter.appendStream("quipu.extract.requested", "{\"job\":1}");
        try std.testing.expectEqual(@as(usize, 0), tracker.count.load(.acquire));
        try adapter.commitTransaction(tx);
    }

    thread.join();
    const elapsed_ms = started.untilNow(io, .awake).toMilliseconds();
    try std.testing.expectEqual(@as(?anyerror, null), waiter.err);
    try std.testing.expectEqual(@as(usize, 1), waiter.got_count);
    try std.testing.expectEqual(@as(u64, 1), waiter.got_seq);
    try std.testing.expectEqual(@as(usize, 1), tracker.count.load(.acquire));
    try std.testing.expectEqual(@as(u64, 1), tracker.last_seq.load(.acquire));
    try std.testing.expect(elapsed_ms < 1000);
}

test "in-memory adapter forkAdapter isolates branch writes, computes diff, and merges without duplicate qids" {
    const allocator = std.testing.allocator;
    var base_state = InMemoryAdapter.init(allocator);
    defer base_state.deinit();
    const base = base_state.adapter();

    try base.putNode(.{ .qid = "q_msg_1", .label = "Message", .properties_json = "{\"content\":\"baseline memory\"}" });

    const fork = try base.forkAdapter(allocator);
    var fork_destroyed = false;
    defer if (!fork_destroyed) fork.destroyForkAdapter(allocator);

    // Concurrent writes on base and fork, including a colliding content-hashed qid.
    try base.putNode(.{ .qid = "q_msg_2", .label = "Message", .properties_json = "{\"content\":\"main post-fork note\"}" });
    try base.putNode(.{ .qid = "q_sess_shared", .label = "Session", .properties_json = "{\"sessionId\":\"shared\",\"messageCount\":1}" });

    try fork.putNode(.{ .qid = "q_msg_b1_2", .label = "Message", .properties_json = "{\"content\":\"speculative branch discovery\"}" });
    try fork.putNode(.{ .qid = "q_sess_shared", .label = "Session", .properties_json = "{\"sessionId\":\"shared\",\"messageCount\":2}" });
    try fork.putEdge(.{ .qid = "q_edge_b1_1", .from_qid = "q_msg_b1_2", .to_qid = "q_msg_1", .edge_type = "DERIVED_FROM", .properties_json = "{}" });

    // Base does not see branch nodes before merge.
    try std.testing.expect((try base.getNode(allocator, "q_msg_b1_2")) == null);

    const diff = try fork.diffAdapter(base, allocator);
    defer diff.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 2), diff.nodes_added);
    try std.testing.expectEqual(@as(usize, 1), diff.edges_added);
    try std.testing.expectEqual(@as(usize, 1), diff.added_items.len);
    try std.testing.expectEqualStrings("q_msg_b1_2", diff.added_items[0].qid);

    const stats = try base.mergeForkAdapter(fork, allocator);
    fork.destroyForkAdapter(allocator);
    fork_destroyed = true;
    try std.testing.expect(stats.nodes_added >= 1);

    const merged_node = (try base.getNode(allocator, "q_msg_b1_2")) orelse return error.TestUnexpectedResult;
    defer base.freeNode(allocator, merged_node);
    try std.testing.expect(std.mem.indexOf(u8, merged_node.properties_json, "speculative branch discovery") != null);

    const issues = try base.verify(allocator);
    defer freeVerificationIssues(allocator, issues);
    try std.testing.expectEqual(@as(usize, 0), issues.len);
}

test "in-memory CognitiveCheck nodes stay isolated from general search and match only_label queries" {
    const allocator = std.testing.allocator;
    var adapter_state = InMemoryAdapter.init(allocator);
    defer adapter_state.deinit();
    const adapter = adapter_state.adapter();

    try adapter.putNode(.{
        .qid = "q_msg_pref",
        .label = "Message",
        .properties_json = "{\"content\":\"Personal preference for mechanical keyboards\"}",
    });
    try adapter.putNode(.{
        .qid = "q_chk_1",
        .label = "CognitiveCheck",
        .properties_json = "{\"kind\":\"cognitive_check\",\"title\":\"Voluntary vs imposed attribution\",\"triggerSignature\":\"Inferring genuine personal preference from mixed history\",\"readerCheck\":\"Separate voluntary choices from external obligations.\",\"targetStage\":\"retrieve\",\"deleted\":false}",
    });

    const general_hits = try adapter.fullTextSearch(allocator, .{ .text = "personal preference", .limit = 10 });
    defer freeTestHits(general_hits);
    try std.testing.expectEqual(@as(usize, 1), general_hits.len);
    try std.testing.expectEqualStrings("q_msg_pref", general_hits[0].qid);

    const browse_hits = try adapter.fullTextSearch(allocator, .{ .text = "", .limit = 10 });
    defer freeTestHits(browse_hits);
    try std.testing.expectEqual(@as(usize, 1), browse_hits.len);
    try std.testing.expectEqualStrings("q_msg_pref", browse_hits[0].qid);

    const check_hits = try adapter.fullTextSearch(allocator, .{
        .text = "genuine personal preference mixed history",
        .only_label = "CognitiveCheck",
        .limit = 10,
    });
    defer freeTestHits(check_hits);
    try std.testing.expectEqual(@as(usize, 1), check_hits.len);
    try std.testing.expectEqualStrings("q_chk_1", check_hits[0].qid);
}
