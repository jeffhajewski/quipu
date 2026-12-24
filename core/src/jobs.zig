const std = @import("std");
const storage = @import("storage.zig");
const streams = @import("streams.zig");

pub const MaterializeOptions = struct {
    after_sequence: u64 = 0,
    limit: usize = 1000,
    max_attempts: u32 = 3,
};

pub const MaterializeSummary = struct {
    stream: []const u8,
    workerKind: []const u8,
    readCount: usize,
    createdCount: usize,
    existingCount: usize,
    lastSequence: u64,
};

pub const LeaseOptions = struct {
    worker_kind: []const u8,
    owner: []const u8,
    now_ms: i64 = 0,
    ttl_ms: i64 = 300_000,
    limit: usize = 10,
};

pub const LeaseResult = struct {
    qid: []const u8,
    workerKind: []const u8,
    stream: []const u8,
    sequence: u64,
    leaseOwner: []const u8,
    leaseUntilMs: i64,
};

const JobView = struct {
    job_type: []const u8,
    stream_name: []const u8,
    stream_sequence: u64,
    status: []const u8,
    attempts: u32,
    max_attempts: u32,
    started_at_ms: ?i64,
    error_json: ?[]const u8,
    payload_hash: []const u8,
    payload_bytes: usize,
    payload_json: ?[]const u8,
};

pub fn materializeDefaultStreams(
    allocator: std.mem.Allocator,
    store: storage.Adapter,
    options: MaterializeOptions,
) ![]MaterializeSummary {
    var summaries = std.ArrayList(MaterializeSummary).empty;
    errdefer summaries.deinit(allocator);
    for (streams.worker_streams) |spec| {
        const summary = if (options.after_sequence == 0)
            try catchUpStream(allocator, store, spec.name, spec.worker_kind, options.max_attempts)
        else
            try materializeStream(allocator, store, spec.name, spec.worker_kind, options);
        try summaries.append(allocator, summary);
    }
    return summaries.toOwnedSlice(allocator);
}

pub fn materializeNamedStreams(
    allocator: std.mem.Allocator,
    store: storage.Adapter,
    names: []const []const u8,
    options: MaterializeOptions,
) ![]MaterializeSummary {
    var summaries = std.ArrayList(MaterializeSummary).empty;
    errdefer summaries.deinit(allocator);
    for (names) |name| {
        const worker_kind = streams.workerKindForStream(name);
        const summary = if (options.after_sequence == 0 and options.limit == 1000)
            try catchUpStream(allocator, store, name, worker_kind, options.max_attempts)
        else
            try materializeStream(allocator, store, name, worker_kind, options);
        try summaries.append(allocator, summary);
    }
    return summaries.toOwnedSlice(allocator);
}

/// Materializes a single already-published stream entry into a `Job` node
/// without re-reading the stream (safe inside an uncommitted write transaction).
/// Returns true if the job node was created, false if it already existed.
pub fn materializeEntry(
    allocator: std.mem.Allocator,
    store: storage.Adapter,
    entry: storage.StreamEntry,
    worker_kind: []const u8,
    max_attempts: u32,
) !bool {
    const qid = try jobQid(allocator, entry.stream, entry.sequence, worker_kind);
    defer allocator.free(qid);
    if (try store.getNode(allocator, qid)) |node| {
        store.freeNode(allocator, node);
        return false;
    }

    const payload_hash = try payloadHash(allocator, entry.payload_json);
    defer allocator.free(payload_hash);
    const props = try stringifyAlloc(allocator, .{
        .kind = "job",
        .qtype = "job",
        .jobType = worker_kind,
        .streamName = entry.stream,
        .streamSequence = entry.sequence,
        .status = "pending",
        .attempts = @as(u32, 0),
        .maxAttempts = max_attempts,
        .leaseOwner = @as(?[]const u8, null),
        .leaseUntilMs = @as(?i64, null),
        .startedAtMs = @as(?i64, null),
        .completedAtMs = @as(?i64, null),
        .errorJson = @as(?[]const u8, null),
        .payloadHash = payload_hash,
        .payloadBytes = entry.payload_json.len,
        .payloadInlined = false,
        .payloadJson = @as(?[]const u8, null),
        .deleted = false,
    });
    defer allocator.free(props);
    try store.putNode(.{
        .qid = qid,
        .label = "Job",
        .properties_json = props,
    });
    return true;
}

/// Pages from the saved per-(stream, worker_kind) high-water cursor to the end
/// of the stream so streams longer than 1,000 records never stall.
pub fn catchUpStream(
    allocator: std.mem.Allocator,
    store: storage.Adapter,
    stream: []const u8,
    worker_kind: []const u8,
    max_attempts: u32,
) !MaterializeSummary {
    const cursor_qid = try streamCursorQid(allocator, stream, worker_kind);
    defer allocator.free(cursor_qid);
    var cursor = try readStreamCursor(allocator, store, cursor_qid);

    var total = MaterializeSummary{
        .stream = stream,
        .workerKind = worker_kind,
        .readCount = 0,
        .createdCount = 0,
        .existingCount = 0,
        .lastSequence = cursor,
    };
    const page_size: usize = 1000;
    while (true) {
        const page = try materializeStream(allocator, store, stream, worker_kind, .{
            .after_sequence = cursor,
            .limit = page_size,
            .max_attempts = max_attempts,
        });
        total.readCount += page.readCount;
        total.createdCount += page.createdCount;
        total.existingCount += page.existingCount;
        total.lastSequence = @max(total.lastSequence, page.lastSequence);
        if (page.readCount == 0 or page.lastSequence <= cursor) break;
        cursor = page.lastSequence;
        try writeStreamCursor(allocator, store, cursor_qid, stream, worker_kind, cursor);
        if (page.readCount < page_size) break;
    }
    return total;
}

fn streamCursorQid(allocator: std.mem.Allocator, stream: []const u8, worker_kind: []const u8) ![]u8 {
    const key = try std.fmt.allocPrint(allocator, "{s}:{s}", .{ stream, worker_kind });
    defer allocator.free(key);
    const hash = std.hash.Wyhash.hash(3, key);
    return std.fmt.allocPrint(allocator, "q_idem_cursor_{x}", .{hash});
}

fn readStreamCursor(allocator: std.mem.Allocator, store: storage.Adapter, cursor_qid: []const u8) !u64 {
    const node = (try store.getNode(allocator, cursor_qid)) orelse return 0;
    defer store.freeNode(allocator, node);
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, node.properties_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return 0,
    };
    defer parsed.deinit();
    const object = switch (parsed.value) {
        .object => |object| object,
        else => return 0,
    };
    const seq = switch (object.get("lastSequence") orelse return 0) {
        .integer => |i| std.math.cast(u64, i) orelse 0,
        else => 0,
    };
    return seq;
}

fn writeStreamCursor(
    allocator: std.mem.Allocator,
    store: storage.Adapter,
    cursor_qid: []const u8,
    stream: []const u8,
    worker_kind: []const u8,
    last_sequence: u64,
) !void {
    const props = try stringifyAlloc(allocator, .{
        .kind = "stream_cursor",
        .streamName = stream,
        .workerKind = worker_kind,
        .lastSequence = last_sequence,
        .searchable = false,
        .deleted = false,
    });
    defer allocator.free(props);
    try store.putNode(.{ .qid = cursor_qid, .label = "Idempotency", .properties_json = props });
}

pub fn materializeStream(
    allocator: std.mem.Allocator,
    store: storage.Adapter,
    stream: []const u8,
    worker_kind: []const u8,
    options: MaterializeOptions,
) !MaterializeSummary {
    const entries = try store.readStream(allocator, stream, options.after_sequence, options.limit);
    defer freeStreamEntries(allocator, entries);

    var summary = MaterializeSummary{
        .stream = stream,
        .workerKind = worker_kind,
        .readCount = entries.len,
        .createdCount = 0,
        .existingCount = 0,
        .lastSequence = options.after_sequence,
    };

    const tx = try store.beginTransaction();
    errdefer store.rollbackTransaction(tx) catch {};
    for (entries) |entry| {
        summary.lastSequence = @max(summary.lastSequence, entry.sequence);
        if (try materializeEntry(allocator, store, entry, worker_kind, options.max_attempts)) {
            summary.createdCount += 1;
        } else {
            summary.existingCount += 1;
        }
    }
    try store.commitTransaction(tx);

    return summary;
}

pub fn jobQid(allocator: std.mem.Allocator, stream: []const u8, sequence: u64, worker_kind: []const u8) ![]u8 {
    const key = try std.fmt.allocPrint(allocator, "{s}:{d}:{s}", .{ stream, sequence, worker_kind });
    defer allocator.free(key);
    const hash = std.hash.Wyhash.hash(0, key);
    return std.fmt.allocPrint(allocator, "q_job_{x}", .{hash});
}

/// Leases up to `options.limit` pending jobs of `options.worker_kind`, oldest
/// first. Both `status` and `jobType` are indexed, so leasing touches only
/// matching pending jobs.
pub fn leasePendingJobs(allocator: std.mem.Allocator, store: storage.Adapter, options: LeaseOptions) ![]LeaseResult {
    var leased = std.ArrayList(LeaseResult).empty;
    errdefer {
        freeLeaseResultItems(allocator, leased.items);
        leased.deinit(allocator);
    }
    if (options.limit == 0) return leased.toOwnedSlice(allocator);

    const tx = try store.beginTransaction();
    errdefer store.rollbackTransaction(tx) catch {};

    const where = [_]storage.PropertyMatch{
        .{ .name = "jobType", .value = options.worker_kind },
        .{ .name = "status", .value = "pending" },
    };
    var pending = store.iterateNodes(allocator, .{ .label = "Job", .where = &where });
    defer pending.deinit();
    while (try pending.next()) |qid| {
        if (leased.items.len >= options.limit) break;
        const node = (try store.getNode(allocator, qid)) orelse continue;
        defer store.freeNode(allocator, node);
        if (!std.mem.eql(u8, node.label, "Job")) continue;

        const view = readJobView(allocator, node.properties_json) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => continue,
        };
        defer freeJobView(allocator, view);
        if (!std.mem.eql(u8, view.status, "pending")) continue;
        if (!std.mem.eql(u8, view.job_type, options.worker_kind)) continue;

        const ttl = @max(options.ttl_ms, 1);
        const lease_until = options.now_ms +| ttl;
        try writeJobState(allocator, store, node.qid, view, .{
            .status = "leased",
            .attempts = view.attempts,
            .lease_owner = options.owner,
            .lease_until_ms = lease_until,
            .started_at_ms = options.now_ms,
            .completed_at_ms = null,
            .error_json = view.error_json,
        });
        const owned_qid = try allocator.dupe(u8, node.qid);
        errdefer allocator.free(owned_qid);
        const owned_kind = try allocator.dupe(u8, view.job_type);
        errdefer allocator.free(owned_kind);
        const owned_stream = try allocator.dupe(u8, view.stream_name);
        errdefer allocator.free(owned_stream);
        const owned_owner = try allocator.dupe(u8, options.owner);
        errdefer allocator.free(owned_owner);
        try leased.append(allocator, .{
            .qid = owned_qid,
            .workerKind = owned_kind,
            .stream = owned_stream,
            .sequence = view.stream_sequence,
            .leaseOwner = owned_owner,
            .leaseUntilMs = lease_until,
        });
    }
    try store.commitTransaction(tx);

    return leased.toOwnedSlice(allocator);
}

pub fn completeJob(allocator: std.mem.Allocator, store: storage.Adapter, qid: []const u8, now_ms: i64) !void {
    return completeJobWithResult(allocator, store, qid, now_ms, null);
}

/// Marks the job succeeded and records the worker's result summary (JSON).
pub fn completeJobWithResult(allocator: std.mem.Allocator, store: storage.Adapter, qid: []const u8, now_ms: i64, result_json: ?[]const u8) !void {
    const node = (try store.getNode(allocator, qid)) orelse return error.NotFound;
    defer store.freeNode(allocator, node);
    if (!std.mem.eql(u8, node.label, "Job")) return error.InvalidJob;
    const view = try readJobView(allocator, node.properties_json);
    defer freeJobView(allocator, view);
    if (std.mem.eql(u8, view.status, "succeeded")) return;
    if (std.mem.eql(u8, view.status, "deadlettered")) return error.InvalidJob;
    try writeJobState(allocator, store, node.qid, view, .{
        .status = "succeeded",
        .attempts = view.attempts,
        .lease_owner = null,
        .lease_until_ms = null,
        .started_at_ms = view.started_at_ms,
        .completed_at_ms = now_ms,
        .error_json = null,
        .result_json = result_json,
    });
}

pub fn failJob(allocator: std.mem.Allocator, store: storage.Adapter, qid: []const u8, error_json: []const u8, now_ms: i64) ![]const u8 {
    const node = (try store.getNode(allocator, qid)) orelse return error.NotFound;
    defer store.freeNode(allocator, node);
    if (!std.mem.eql(u8, node.label, "Job")) return error.InvalidJob;
    const view = try readJobView(allocator, node.properties_json);
    defer freeJobView(allocator, view);
    if (std.mem.eql(u8, view.status, "succeeded")) return "succeeded";
    if (std.mem.eql(u8, view.status, "deadlettered")) return "deadlettered";
    const attempts = view.attempts +| 1;
    const deadletter = attempts >= view.max_attempts;
    const status: []const u8 = if (deadletter) "deadlettered" else "pending";

    const tx = try store.beginTransaction();
    errdefer store.rollbackTransaction(tx) catch {};
    try writeJobState(allocator, store, node.qid, view, .{
        .status = status,
        .attempts = attempts,
        .lease_owner = null,
        .lease_until_ms = null,
        .started_at_ms = if (deadletter) view.started_at_ms else null,
        .completed_at_ms = if (deadletter) now_ms else null,
        .error_json = error_json,
    });
    if (deadletter) {
        const payload = try stringifyAlloc(allocator, .{
            .jobQid = qid,
            .workerKind = view.job_type,
            .stream = view.stream_name,
            .sequence = view.stream_sequence,
            .attempts = attempts,
            .errorJson = error_json,
        });
        defer allocator.free(payload);
        _ = try store.appendStream(streams.deadletter, payload);
    }
    try store.commitTransaction(tx);
    return status;
}

/// Returns a leased job to pending without counting an attempt: the worker
/// gave the job back before running it, as at shutdown. A job that is no
/// longer leased is left alone.
pub fn releaseLease(allocator: std.mem.Allocator, store: storage.Adapter, qid: []const u8) !void {
    const node = (try store.getNode(allocator, qid)) orelse return;
    defer store.freeNode(allocator, node);
    if (!std.mem.eql(u8, node.label, "Job")) return;
    const view = readJobView(allocator, node.properties_json) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return,
    };
    defer freeJobView(allocator, view);
    if (!std.mem.eql(u8, view.status, "leased")) return;
    try writeJobState(allocator, store, node.qid, view, .{
        .status = "pending",
        .attempts = view.attempts,
        .lease_owner = null,
        .lease_until_ms = null,
        .started_at_ms = null,
        .completed_at_ms = null,
        .error_json = view.error_json,
    });
}

/// Gives back every job `owner` holds a lease on, attempts unchanged. A worker
/// calls this at startup: leases under its own name were left by an earlier
/// run of itself that never finished them. Returns how many were released.
pub fn releaseOwnedLeases(allocator: std.mem.Allocator, store: storage.Adapter, owner: []const u8) !usize {
    var owned = std.ArrayList([]u8).empty;
    defer {
        for (owned.items) |qid| allocator.free(qid);
        owned.deinit(allocator);
    }
    {
        var leased = store.iterateNodes(allocator, .{ .label = "Job", .where = &.{.{ .name = "status", .value = "leased" }} });
        defer leased.deinit();
        while (try leased.next()) |qid| {
            const node = (try store.getNode(allocator, qid)) orelse continue;
            defer store.freeNode(allocator, node);
            if (!try propertyEquals(allocator, node.properties_json, "leaseOwner", owner)) continue;
            const copy = try allocator.dupe(u8, qid);
            owned.append(allocator, copy) catch |err| {
                allocator.free(copy);
                return err;
            };
        }
    }
    for (owned.items) |qid| try releaseLease(allocator, store, qid);
    return owned.items.len;
}

/// Fails every leased job whose lease ended at or before `now_ms`, so a job
/// whose worker died goes back to pending, or to the deadletter stream once
/// its attempts run out. Returns how many leases expired.
pub fn reclaimExpiredLeases(allocator: std.mem.Allocator, store: storage.Adapter, now_ms: i64) !usize {
    var expired = std.ArrayList([]u8).empty;
    defer {
        for (expired.items) |qid| allocator.free(qid);
        expired.deinit(allocator);
    }
    {
        var leased = store.iterateNodes(allocator, .{ .label = "Job", .where = &.{.{ .name = "status", .value = "leased" }} });
        defer leased.deinit();
        while (try leased.next()) |qid| {
            const node = (try store.getNode(allocator, qid)) orelse continue;
            defer store.freeNode(allocator, node);
            const lease_until = readPropertyInt(allocator, node.properties_json, "leaseUntilMs") catch |err| switch (err) {
                error.OutOfMemory => return err,
                else => continue,
            };
            if (lease_until > now_ms) continue;
            const owned = try allocator.dupe(u8, qid);
            expired.append(allocator, owned) catch |err| {
                allocator.free(owned);
                return err;
            };
        }
    }
    for (expired.items) |qid| {
        _ = try failJob(allocator, store, qid, "{\"error\":\"lease_expired\"}", now_ms);
    }
    return expired.items.len;
}

pub fn freeLeaseResults(allocator: std.mem.Allocator, results: []const LeaseResult) void {
    freeLeaseResultItems(allocator, results);
    allocator.free(results);
}

fn freeLeaseResultItems(allocator: std.mem.Allocator, results: []const LeaseResult) void {
    for (results) |result| {
        allocator.free(result.qid);
        allocator.free(result.workerKind);
        allocator.free(result.stream);
        allocator.free(result.leaseOwner);
    }
}

fn payloadHash(allocator: std.mem.Allocator, payload_json: []const u8) ![]u8 {
    const hash = std.hash.Wyhash.hash(1, payload_json);
    return std.fmt.allocPrint(allocator, "{x}", .{hash});
}

const JobStateUpdate = struct {
    status: []const u8,
    attempts: u32,
    lease_owner: ?[]const u8,
    lease_until_ms: ?i64,
    started_at_ms: ?i64,
    completed_at_ms: ?i64,
    error_json: ?[]const u8,
    result_json: ?[]const u8 = null,
};

fn readJobView(allocator: std.mem.Allocator, properties_json: []const u8) !JobView {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, properties_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return error.InvalidJob,
    };
    defer parsed.deinit();
    const object = switch (parsed.value) {
        .object => |object| object,
        else => return error.InvalidJob,
    };

    const job_type_raw = objectString(object, "jobType") orelse return error.InvalidJob;
    const stream_name_raw = objectString(object, "streamName") orelse return error.InvalidJob;
    const status_raw = objectString(object, "status") orelse return error.InvalidJob;
    const payload_hash_raw = objectString(object, "payloadHash") orelse return error.InvalidJob;

    const stream_sequence = std.math.cast(u64, objectInt(object, "streamSequence") orelse return error.InvalidJob) orelse return error.InvalidJob;
    const attempts = std.math.cast(u32, objectInt(object, "attempts") orelse return error.InvalidJob) orelse return error.InvalidJob;
    const max_attempts = std.math.cast(u32, objectInt(object, "maxAttempts") orelse return error.InvalidJob) orelse return error.InvalidJob;
    const payload_bytes = std.math.cast(usize, objectInt(object, "payloadBytes") orelse return error.InvalidJob) orelse return error.InvalidJob;
    const started_at_ms = objectInt(object, "startedAtMs");

    const job_type = try allocator.dupe(u8, job_type_raw);
    errdefer allocator.free(job_type);
    const stream_name = try allocator.dupe(u8, stream_name_raw);
    errdefer allocator.free(stream_name);
    const status = try allocator.dupe(u8, status_raw);
    errdefer allocator.free(status);
    const payload_hash = try allocator.dupe(u8, payload_hash_raw);
    errdefer allocator.free(payload_hash);
    const error_json = if (objectString(object, "errorJson")) |raw| try allocator.dupe(u8, raw) else null;
    errdefer if (error_json) |v| allocator.free(v);
    const payload_json = if (objectString(object, "payloadJson")) |raw| try allocator.dupe(u8, raw) else null;
    errdefer if (payload_json) |v| allocator.free(v);

    return .{
        .job_type = job_type,
        .stream_name = stream_name,
        .stream_sequence = stream_sequence,
        .status = status,
        .attempts = attempts,
        .max_attempts = max_attempts,
        .started_at_ms = started_at_ms,
        .error_json = error_json,
        .payload_hash = payload_hash,
        .payload_bytes = payload_bytes,
        .payload_json = payload_json,
    };
}

fn objectString(object: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    return switch (object.get(key) orelse return null) {
        .string => |s| s,
        else => null,
    };
}

fn objectInt(object: std.json.ObjectMap, key: []const u8) ?i64 {
    return switch (object.get(key) orelse return null) {
        .integer => |i| i,
        else => null,
    };
}

fn freeJobView(allocator: std.mem.Allocator, view: JobView) void {
    allocator.free(view.job_type);
    allocator.free(view.stream_name);
    allocator.free(view.status);
    if (view.error_json) |err_json| allocator.free(err_json);
    allocator.free(view.payload_hash);
    if (view.payload_json) |payload_json| allocator.free(payload_json);
}

fn writeJobState(allocator: std.mem.Allocator, store: storage.Adapter, qid: []const u8, view: JobView, update: JobStateUpdate) !void {
    const props = try stringifyAlloc(allocator, .{
        .kind = "job",
        .qtype = "job",
        .jobType = view.job_type,
        .streamName = view.stream_name,
        .streamSequence = view.stream_sequence,
        .status = update.status,
        .attempts = update.attempts,
        .maxAttempts = view.max_attempts,
        .leaseOwner = update.lease_owner,
        .leaseUntilMs = update.lease_until_ms,
        .startedAtMs = update.started_at_ms,
        .completedAtMs = update.completed_at_ms,
        .errorJson = update.error_json,
        .resultJson = update.result_json,
        .payloadHash = view.payload_hash,
        .payloadBytes = view.payload_bytes,
        .payloadInlined = view.payload_json != null,
        .payloadJson = view.payload_json,
        .deleted = false,
    });
    defer allocator.free(props);
    try store.putNode(.{ .qid = qid, .label = "Job", .properties_json = props });
}

fn readPropertyString(allocator: std.mem.Allocator, properties_json: []const u8, key: []const u8) ![]const u8 {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, properties_json, .{});
    defer parsed.deinit();
    const object = switch (parsed.value) {
        .object => |object| object,
        else => return error.InvalidJob,
    };
    const value = object.get(key) orelse return error.InvalidJob;
    return switch (value) {
        .string => |string| try allocator.dupe(u8, string),
        else => error.InvalidJob,
    };
}

fn readOptionalPropertyString(allocator: std.mem.Allocator, properties_json: []const u8, key: []const u8) !?[]const u8 {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, properties_json, .{});
    defer parsed.deinit();
    const object = switch (parsed.value) {
        .object => |object| object,
        else => return null,
    };
    const value = object.get(key) orelse return null;
    return switch (value) {
        .string => |string| try allocator.dupe(u8, string),
        .null => null,
        else => null,
    };
}

fn readPropertyInt(allocator: std.mem.Allocator, properties_json: []const u8, key: []const u8) !i64 {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, properties_json, .{});
    defer parsed.deinit();
    const object = switch (parsed.value) {
        .object => |object| object,
        else => return error.InvalidJob,
    };
    const value = object.get(key) orelse return error.InvalidJob;
    return switch (value) {
        .integer => |integer| integer,
        else => error.InvalidJob,
    };
}

fn propertyEquals(allocator: std.mem.Allocator, properties_json: []const u8, key: []const u8, expected: []const u8) !bool {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, properties_json, .{});
    defer parsed.deinit();
    const object = switch (parsed.value) {
        .object => |object| object,
        else => return false,
    };
    const value = object.get(key) orelse return false;
    return switch (value) {
        .string => |string| std.mem.eql(u8, string, expected),
        else => false,
    };
}

fn freeStreamEntries(allocator: std.mem.Allocator, entries: []storage.StreamEntry) void {
    for (entries) |entry| {
        allocator.free(entry.stream);
        allocator.free(entry.payload_json);
    }
    allocator.free(entries);
}

fn stringifyAlloc(allocator: std.mem.Allocator, value: anytype) ![]u8 {
    var writer: std.Io.Writer.Allocating = .init(allocator);
    errdefer writer.deinit();
    try std.json.Stringify.value(value, .{}, &writer.writer);
    return writer.toOwnedSlice();
}

test "materializes stream entries into idempotent job nodes" {
    const in_memory = @import("in_memory_storage.zig");
    var adapter_state = in_memory.InMemoryAdapter.init(std.testing.allocator);
    defer adapter_state.deinit();
    const store = adapter_state.adapter();

    _ = try store.appendStream(streams.retrieval_logged, "{\"retrievalId\":\"q_retr_1\"}");
    const first = try materializeStream(std.testing.allocator, store, streams.retrieval_logged, "retrieval_log", .{});
    try std.testing.expectEqual(@as(usize, 1), first.readCount);
    try std.testing.expectEqual(@as(usize, 1), first.createdCount);
    try std.testing.expectEqual(@as(usize, 0), first.existingCount);

    const qid = try jobQid(std.testing.allocator, streams.retrieval_logged, 1, "retrieval_log");
    defer std.testing.allocator.free(qid);
    const node = (try store.getNode(std.testing.allocator, qid)) orelse return error.TestUnexpectedResult;
    defer store.freeNode(std.testing.allocator, node);
    try std.testing.expectEqualStrings("Job", node.label);
    try std.testing.expect(std.mem.indexOf(u8, node.properties_json, "\"status\":\"pending\"") != null);

    const second = try materializeStream(std.testing.allocator, store, streams.retrieval_logged, "retrieval_log", .{});
    try std.testing.expectEqual(@as(usize, 1), second.readCount);
    try std.testing.expectEqual(@as(usize, 0), second.createdCount);
    try std.testing.expectEqual(@as(usize, 1), second.existingCount);
}

test "leases completes and deadletters jobs" {
    const in_memory = @import("in_memory_storage.zig");
    var adapter_state = in_memory.InMemoryAdapter.init(std.testing.allocator);
    defer adapter_state.deinit();
    const store = adapter_state.adapter();

    _ = try store.appendStream(streams.extract_requested, "{\"turnQid\":\"q_turn_1\"}");
    _ = try materializeStream(std.testing.allocator, store, streams.extract_requested, "extract", .{ .max_attempts = 1 });

    const leases = try leasePendingJobs(std.testing.allocator, store, .{
        .worker_kind = "extract",
        .owner = "worker-1",
        .now_ms = 100,
        .ttl_ms = 500,
        .limit = 1,
    });
    defer freeLeaseResults(std.testing.allocator, leases);
    try std.testing.expectEqual(@as(usize, 1), leases.len);
    try std.testing.expectEqualStrings("worker-1", leases[0].leaseOwner);
    try std.testing.expectEqual(@as(i64, 600), leases[0].leaseUntilMs);

    const leased_node = (try store.getNode(std.testing.allocator, leases[0].qid)) orelse return error.TestUnexpectedResult;
    defer store.freeNode(std.testing.allocator, leased_node);
    try std.testing.expect(std.mem.indexOf(u8, leased_node.properties_json, "\"status\":\"leased\"") != null);

    const status = try failJob(std.testing.allocator, store, leases[0].qid, "{\"message\":\"boom\"}", 700);
    try std.testing.expectEqualStrings("deadlettered", status);
    const deadletters = try store.readStream(std.testing.allocator, streams.deadletter, 0, 10);
    defer freeStreamEntries(std.testing.allocator, deadletters);
    try std.testing.expectEqual(@as(usize, 1), deadletters.len);
    try std.testing.expect(std.mem.indexOf(u8, deadletters[0].payload_json, "\"attempts\":1") != null);
}

test "an expired lease returns its job to pending and a released one keeps its attempts" {
    const in_memory = @import("in_memory_storage.zig");
    var adapter_state = in_memory.InMemoryAdapter.init(std.testing.allocator);
    defer adapter_state.deinit();
    const store = adapter_state.adapter();

    _ = try store.appendStream(streams.extract_requested, "{\"turnQid\":\"q_turn_1\"}");
    _ = try store.appendStream(streams.extract_requested, "{\"turnQid\":\"q_turn_2\"}");
    _ = try materializeStream(std.testing.allocator, store, streams.extract_requested, "extract", .{ .max_attempts = 2 });

    const first = try leasePendingJobs(std.testing.allocator, store, .{ .worker_kind = "extract", .owner = "worker-1", .now_ms = 100, .ttl_ms = 500, .limit = 2 });
    defer freeLeaseResults(std.testing.allocator, first);
    try std.testing.expectEqual(@as(usize, 2), first.len);

    // A worker that gives a job back has not used an attempt.
    try releaseLease(std.testing.allocator, store, first[1].qid);
    try expectJob(store, first[1].qid, "\"status\":\"pending\"", "\"attempts\":0");

    // A live lease is left alone; one past its end is failed back to pending.
    try std.testing.expectEqual(@as(usize, 0), try reclaimExpiredLeases(std.testing.allocator, store, 599));
    try expectJob(store, first[0].qid, "\"status\":\"leased\"", "\"attempts\":0");
    try std.testing.expectEqual(@as(usize, 1), try reclaimExpiredLeases(std.testing.allocator, store, 600));
    try expectJob(store, first[0].qid, "\"status\":\"pending\"", "\"attempts\":1");
    try expectJob(store, first[0].qid, "lease_expired", "\"leaseUntilMs\":null");

    // The second expiry uses up the job's attempts.
    const second = try leasePendingJobs(std.testing.allocator, store, .{ .worker_kind = "extract", .owner = "worker-2", .now_ms = 1000, .ttl_ms = 500, .limit = 1 });
    defer freeLeaseResults(std.testing.allocator, second);
    try std.testing.expectEqualStrings(first[0].qid, second[0].qid);
    try std.testing.expectEqual(@as(usize, 1), try reclaimExpiredLeases(std.testing.allocator, store, 5000));
    try expectJob(store, first[0].qid, "\"status\":\"deadlettered\"", "\"attempts\":2");
    try std.testing.expectEqual(@as(usize, 0), try reclaimExpiredLeases(std.testing.allocator, store, 9000));
}

fn expectJob(store: storage.Adapter, qid: []const u8, first: []const u8, second: []const u8) !void {
    const node = (try store.getNode(std.testing.allocator, qid)) orelse return error.TestUnexpectedResult;
    defer store.freeNode(std.testing.allocator, node);
    errdefer std.debug.print("job {s}: {s}\n", .{ qid, node.properties_json });
    try std.testing.expect(std.mem.indexOf(u8, node.properties_json, first) != null);
    try std.testing.expect(std.mem.indexOf(u8, node.properties_json, second) != null);
}

test "materializeDefaultStreams catches up past 1000 entries and skips audit streams" {
    const in_memory = @import("in_memory_storage.zig");
    var adapter_state = in_memory.InMemoryAdapter.init(std.testing.allocator);
    defer adapter_state.deinit();
    const store = adapter_state.adapter();

    for (0..1050) |i| {
        var buf: [64]u8 = undefined;
        const payload = try std.fmt.bufPrint(&buf, "{{\"turnQid\":\"q_turn_{d}\"}}", .{i + 1});
        _ = try store.appendStream(streams.extract_requested, payload);
    }
    _ = try store.appendStream(streams.retrieval_logged, "{\"retrievalId\":\"q_retr_1\"}");
    _ = try store.appendStream(streams.audit, "{\"method\":\"memory.remember\"}");

    const first = try materializeDefaultStreams(std.testing.allocator, store, .{});
    defer std.testing.allocator.free(first);
    var first_created: usize = 0;
    for (first) |s| first_created += s.createdCount;
    try std.testing.expectEqual(@as(usize, 1050), first_created);

    // Subsequent run uses the persisted cursor and re-reads 0 already-processed entries.
    const second = try materializeDefaultStreams(std.testing.allocator, store, .{});
    defer std.testing.allocator.free(second);
    var second_read: usize = 0;
    var second_created: usize = 0;
    for (second) |s| {
        second_read += s.readCount;
        second_created += s.createdCount;
    }
    try std.testing.expectEqual(@as(usize, 0), second_read);
    try std.testing.expectEqual(@as(usize, 0), second_created);

    // Log streams were not turned into unconsumable pending jobs.
    const log_page = try store.findNodes(std.testing.allocator, .{
        .label = "Job",
        .where = &.{.{ .name = "jobType", .value = "retrieval_log" }},
    });
    defer store.freeNodePage(std.testing.allocator, log_page);
    try std.testing.expectEqual(@as(usize, 0), log_page.qids.len);
}
