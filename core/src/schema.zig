const std = @import("std");
const storage = @import("storage.zig");

pub const current_version: u32 = 1;
pub const metadata_qid = "q_schema_current";
pub const initial_migration_qid = "q_migration_0001_initial";

pub const playbook_label = "Playbook";
pub const contradiction_label = "Contradiction";
pub const contradicts_edge = "CONTRADICTS";
pub const synthesizes_edge = "SYNTHESIZES";

pub const node_labels = [_][]const u8{
    "Schema",
    "Migration",
    "Session",
    "Turn",
    "Message",
    "Chunk",
    "ToolCall",
    "Observation",
    "Episode",
    "MemoryCard",
    "Fact",
    "Preference",
    "Procedure",
    "Assertion",
    "Update",
    "Entity",
    "Summary",
    "Pattern",
    "Core",
    "Goal",
    "Mechanism",
    "Hypothesis",
    "CausalRule",
    "Playbook",
    "Contradiction",
    "Retrieval",
    "RetrievalEvent",
    "Feedback",
    "AuditEvent",
    "Job",
    "Idempotency",
};

pub const edge_types = [_][]const u8{
    "HAS_TURN",
    "HAS_MESSAGE",
    "HAS_CHUNK",
    "HAS_TOOL_CALL",
    "HAS_OBSERVATION",
    "EVIDENCED_BY",
    "DERIVED_FROM",
    "COMPILED_FROM",
    "SUMMARIZES",
    "MENTIONS",
    "ILLUMINATES",
    "ANOMALY_OF",
    "EXEMPLIFIES",
    "SUPERSEDES",
    "CONTRADICTS",
    "SYNTHESIZES",
    "USED_IN",
    "FEEDBACK_ON",
    "RATES_ITEM",
    "SYNAPSE",
};

pub fn isKnownNodeLabel(label: []const u8) bool {
    for (node_labels) |known| {
        if (std.mem.eql(u8, known, label)) return true;
    }
    return false;
}

pub fn isKnownEdgeType(edge_type: []const u8) bool {
    for (edge_types) |known| {
        if (std.mem.eql(u8, known, edge_type)) return true;
    }
    return false;
}

pub fn ensure(allocator: std.mem.Allocator, store: storage.Adapter) !void {
    const tx = try store.beginTransaction();
    errdefer store.rollbackTransaction(tx) catch {};
    try ensureMetadata(allocator, store);
    try ensureInitialMigration(allocator, store);
    try store.commitTransaction(tx);
}

pub fn verify(allocator: std.mem.Allocator, store: storage.Adapter) ![]storage.VerificationIssue {
    var issues = std.ArrayList(storage.VerificationIssue).empty;
    errdefer {
        freeIssues(allocator, issues.items);
        issues.deinit(allocator);
    }

    if (try store.getNode(allocator, metadata_qid)) |node| {
        defer store.freeNode(allocator, node);
        if (!std.mem.eql(u8, node.label, "Schema")) {
            try appendIssue(allocator, &issues, "schema_metadata_label", "schema metadata node has the wrong label", metadata_qid);
        }
        if (try propertyBoolEquals(allocator, node.properties_json, "deleted", true)) {
            try appendIssue(allocator, &issues, "schema_metadata_deleted", "schema metadata node is marked deleted", metadata_qid);
        }
        if (!try propertyIntegerEquals(allocator, node.properties_json, "schemaVersion", current_version)) {
            try appendIssue(allocator, &issues, "schema_version_mismatch", "schema metadata version does not match the runtime", metadata_qid);
        }
        if (!try propertyStringEquals(allocator, node.properties_json, "state", "active")) {
            try appendIssue(allocator, &issues, "schema_state_invalid", "schema metadata state must be active", metadata_qid);
        }
    } else {
        try appendIssue(allocator, &issues, "schema_metadata_missing", "schema metadata node is missing", null);
    }

    if (try store.getNode(allocator, initial_migration_qid)) |node| {
        defer store.freeNode(allocator, node);
        if (!std.mem.eql(u8, node.label, "Migration")) {
            try appendIssue(allocator, &issues, "migration_label_invalid", "initial migration node has the wrong label", initial_migration_qid);
        }
        if (try propertyBoolEquals(allocator, node.properties_json, "deleted", true)) {
            try appendIssue(allocator, &issues, "migration_deleted", "initial migration node is marked deleted", initial_migration_qid);
        }
        if (!try propertyStringEquals(allocator, node.properties_json, "status", "applied")) {
            try appendIssue(allocator, &issues, "migration_not_applied", "initial migration is not marked applied", initial_migration_qid);
        }
    } else {
        try appendIssue(allocator, &issues, "migration_initial_missing", "initial migration record is missing", null);
    }

    return issues.toOwnedSlice(allocator);
}

fn ensureMetadata(allocator: std.mem.Allocator, store: storage.Adapter) !void {
    if (try store.getNode(allocator, metadata_qid)) |node| {
        defer store.freeNode(allocator, node);
        if (!std.mem.eql(u8, node.label, "Schema")) return error.SchemaMetadataInvalid;
        if (try propertyBoolEquals(allocator, node.properties_json, "deleted", true)) return error.SchemaMetadataInvalid;
        const stored_version = (try readPropertyInteger(allocator, node.properties_json, "schemaVersion")) orelse return error.SchemaMetadataInvalid;
        if (stored_version > current_version or stored_version < 1) return error.SchemaVersionMismatch;
        return;
    }

    const now_ms: i64 = 0;
    const props = try stringifyAlloc(allocator, .{
        .kind = "schema",
        .qtype = "schema",
        .schemaVersion = current_version,
        .schema_version = current_version,
        .state = "active",
        .createdAtMs = now_ms,
        .created_at_ms = now_ms,
        .updatedAtMs = now_ms,
        .updated_at_ms = now_ms,
        .migration = "initial",
        .deleted = false,
    });
    defer allocator.free(props);
    try store.putNode(.{
        .qid = metadata_qid,
        .label = "Schema",
        .properties_json = props,
    });
}

fn ensureInitialMigration(allocator: std.mem.Allocator, store: storage.Adapter) !void {
    if (try store.getNode(allocator, initial_migration_qid)) |node| {
        store.freeNode(allocator, node);
        return;
    }

    const now_ms: i64 = 0;
    const props = try stringifyAlloc(allocator, .{
        .kind = "migration",
        .qtype = "migration",
        .name = "initial",
        .schemaVersion = current_version,
        .schema_version = current_version,
        .status = "applied",
        .appliedAtMs = now_ms,
        .applied_at_ms = now_ms,
        .deleted = false,
    });
    defer allocator.free(props);
    try store.putNode(.{
        .qid = initial_migration_qid,
        .label = "Migration",
        .properties_json = props,
    });
}

fn appendIssue(
    allocator: std.mem.Allocator,
    issues: *std.ArrayList(storage.VerificationIssue),
    code: []const u8,
    message: []const u8,
    qid: ?[]const u8,
) !void {
    const owned_qid = if (qid) |value| try allocator.dupe(u8, value) else null;
    errdefer if (owned_qid) |value| allocator.free(value);
    try issues.append(allocator, .{
        .code = code,
        .message = message,
        .qid = owned_qid,
    });
}

fn freeIssues(allocator: std.mem.Allocator, issues: []const storage.VerificationIssue) void {
    for (issues) |issue| {
        if (issue.qid) |qid| allocator.free(qid);
    }
}

fn propertyStringEquals(allocator: std.mem.Allocator, properties_json: []const u8, key: []const u8, expected: []const u8) !bool {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, properties_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return false,
    };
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

fn readPropertyInteger(allocator: std.mem.Allocator, properties_json: []const u8, key: []const u8) !?i64 {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, properties_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return null,
    };
    defer parsed.deinit();
    const object = switch (parsed.value) {
        .object => |object| object,
        else => return null,
    };
    const value = object.get(key) orelse return null;
    return switch (value) {
        .integer => |integer| integer,
        else => null,
    };
}

fn propertyIntegerEquals(allocator: std.mem.Allocator, properties_json: []const u8, key: []const u8, expected: i64) !bool {
    const actual = (try readPropertyInteger(allocator, properties_json, key)) orelse return false;
    return actual == expected;
}

fn propertyBoolEquals(allocator: std.mem.Allocator, properties_json: []const u8, key: []const u8, expected: bool) !bool {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, properties_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return false,
    };
    defer parsed.deinit();
    const object = switch (parsed.value) {
        .object => |object| object,
        else => return false,
    };
    const value = object.get(key) orelse return false;
    return switch (value) {
        .bool => |flag| flag == expected,
        else => false,
    };
}

fn stringifyAlloc(allocator: std.mem.Allocator, value: anytype) ![]u8 {
    var writer: std.Io.Writer.Allocating = .init(allocator);
    errdefer writer.deinit();
    try std.json.Stringify.value(value, .{}, &writer.writer);
    return writer.toOwnedSlice();
}

test "schema ensure creates metadata node idempotently" {
    const in_memory = @import("in_memory_storage.zig");
    var adapter_state = in_memory.InMemoryAdapter.init(std.testing.allocator);
    defer adapter_state.deinit();
    const adapter = adapter_state.adapter();

    try ensure(std.testing.allocator, adapter);
    try ensure(std.testing.allocator, adapter);

    const node = (try adapter.getNode(std.testing.allocator, metadata_qid)) orelse return error.TestUnexpectedResult;
    defer adapter.freeNode(std.testing.allocator, node);
    try std.testing.expectEqualStrings("Schema", node.label);
    try std.testing.expect(std.mem.indexOf(u8, node.properties_json, "\"schemaVersion\":1") != null);

    const migration = (try adapter.getNode(std.testing.allocator, initial_migration_qid)) orelse return error.TestUnexpectedResult;
    defer adapter.freeNode(std.testing.allocator, migration);
    try std.testing.expectEqualStrings("Migration", migration.label);
    try std.testing.expect(std.mem.indexOf(u8, migration.properties_json, "\"status\":\"applied\"") != null);
}

test "schema verify reports missing metadata" {
    const in_memory = @import("in_memory_storage.zig");
    var adapter_state = in_memory.InMemoryAdapter.init(std.testing.allocator);
    defer adapter_state.deinit();
    const adapter = adapter_state.adapter();

    const issues = try verify(std.testing.allocator, adapter);
    defer {
        freeIssues(std.testing.allocator, issues);
        std.testing.allocator.free(issues);
    }

    try std.testing.expectEqual(@as(usize, 2), issues.len);
    try std.testing.expectEqualStrings("schema_metadata_missing", issues[0].code);
    try std.testing.expectEqualStrings("migration_initial_missing", issues[1].code);
}

test "schema ensure rejects newer schema versions and verify flags deleted or malformed metadata" {
    const in_memory = @import("in_memory_storage.zig");
    var adapter_state = in_memory.InMemoryAdapter.init(std.testing.allocator);
    defer adapter_state.deinit();
    const adapter = adapter_state.adapter();

    try adapter.putNode(.{
        .qid = metadata_qid,
        .label = "Schema",
        .properties_json = "{\"kind\":\"schema_metadata\",\"schemaVersion\":99}",
    });
    try std.testing.expectError(error.SchemaVersionMismatch, ensure(std.testing.allocator, adapter));

    try adapter.putNode(.{
        .qid = metadata_qid,
        .label = "Schema",
        .properties_json = "{\"kind\":\"schema_metadata\",\"schemaVersion\":1,\"deleted\":true}",
    });
    try adapter.putNode(.{
        .qid = initial_migration_qid,
        .label = "Migration",
        .properties_json = "{malformed",
    });
    const issues = try verify(std.testing.allocator, adapter);
    defer {
        freeIssues(std.testing.allocator, issues);
        std.testing.allocator.free(issues);
    }
    try std.testing.expect(issues.len >= 2);
}

test "schema registers Playbook and Contradiction labels and CONTRADICTS and SYNTHESIZES edges" {
    try std.testing.expect(isKnownNodeLabel("Playbook"));
    try std.testing.expect(isKnownNodeLabel("Contradiction"));
    try std.testing.expect(isKnownEdgeType("CONTRADICTS"));
    try std.testing.expect(isKnownEdgeType("SYNTHESIZES"));
    try std.testing.expect(isKnownEdgeType("EVIDENCED_BY"));
    try std.testing.expect(isKnownEdgeType("ILLUMINATES"));
    try std.testing.expect(isKnownEdgeType("ANOMALY_OF"));
}
