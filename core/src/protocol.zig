const std = @import("std");

pub const ProtocolError = error{
    InvalidRequest,
};

pub const RpcId = union(enum) {
    null,
    string: []const u8,
    integer: i64,

    pub fn fromJson(value: ?std.json.Value) RpcId {
        const present = value orelse return .null;
        return switch (present) {
            .string => |s| .{ .string = s },
            .integer => |i| .{ .integer = i },
            else => .null,
        };
    }

    pub fn jsonStringify(self: @This(), jw: anytype) !void {
        switch (self) {
            .null => try jw.write(null),
            .string => |s| try jw.write(s),
            .integer => |i| try jw.write(i),
        }
    }
};

pub const StorageHealth = struct {
    backend: []const u8 = "memory",
    durable: bool = false,
    fullText: bool = true,
    vector: bool = false,
    streams: bool = true,
    transactions: bool = true,
    verification: bool = true,
    vectorDimensions: ?u16 = null,
    embeddingModel: ?[]const u8 = null,
};

pub const Health = struct {
    version: []const u8 = "0.1.0",
    protocol_version: []const u8 = "2026-04-quipu-v1",
    db_path: ?[]const u8 = null,
    lattice_version: ?[]const u8 = null,
    schema_version: u32 = 1,
    storage: StorageHealth = .{},

    pub fn default() Health {
        return .{};
    }
};

pub fn dispatch(allocator: std.mem.Allocator, request_json: []const u8, health: Health) ![]u8 {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, request_json, .{}) catch {
        return errorResponse(allocator, .null, "invalid_request", "request body must be valid JSON");
    };
    defer parsed.deinit();

    const root = switch (parsed.value) {
        .object => |object| object,
        else => return errorResponse(allocator, .null, "invalid_request", "request must be a JSON object"),
    };

    const id = RpcId.fromJson(root.get("id"));
    const jsonrpc = stringValue(root.get("jsonrpc")) orelse {
        return errorResponse(allocator, id, "invalid_request", "jsonrpc is required");
    };
    if (!std.mem.eql(u8, jsonrpc, "2.0")) {
        return errorResponse(allocator, id, "invalid_request", "jsonrpc must be 2.0");
    }

    const method = stringValue(root.get("method")) orelse {
        return errorResponse(allocator, id, "invalid_request", "method is required");
    };
    if (std.mem.eql(u8, method, "system.health")) {
        return healthResponse(allocator, id, health);
    }

    return errorResponse(allocator, id, "not_found", "unsupported method");
}

fn healthResponse(allocator: std.mem.Allocator, id: RpcId, health: Health) ![]u8 {
    const response = .{
        .jsonrpc = "2.0",
        .id = id,
        .result = .{
            .status = "ok",
            .version = health.version,
            .protocolVersion = health.protocol_version,
            .dbPath = health.db_path,
            .latticeVersion = health.lattice_version,
            .schemaVersion = health.schema_version,
            .storage = health.storage,
            .workers = .{
                .extractor = "unavailable",
                .consolidator = "unavailable",
            },
        },
    };
    return stringifyAlloc(allocator, response);
}

fn errorResponse(allocator: std.mem.Allocator, id: RpcId, code: []const u8, message: []const u8) ![]u8 {
    const response = .{
        .jsonrpc = "2.0",
        .id = id,
        .@"error" = .{
            .code = code,
            .message = message,
            .details = .{},
        },
    };
    return stringifyAlloc(allocator, response);
}

fn stringifyAlloc(allocator: std.mem.Allocator, value: anytype) ![]u8 {
    var writer: std.Io.Writer.Allocating = .init(allocator);
    errdefer writer.deinit();
    try std.json.Stringify.value(value, .{}, &writer.writer);
    return writer.toOwnedSlice();
}

fn stringValue(value: ?std.json.Value) ?[]const u8 {
    const present = value orelse return null;
    return switch (present) {
        .string => |string| string,
        else => null,
    };
}

test "dispatches system.health" {
    const response = try dispatch(
        std.testing.allocator,
        "{\"jsonrpc\":\"2.0\",\"id\":\"req_1\",\"method\":\"system.health\",\"params\":{}}",
        Health.default(),
    );
    defer std.testing.allocator.free(response);

    try std.testing.expect(std.mem.indexOf(u8, response, "\"status\":\"ok\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, response, "\"protocolVersion\":\"2026-04-quipu-v1\"") != null);
}

test "returns JSON-RPC error for unsupported method" {
    const response = try dispatch(
        std.testing.allocator,
        "{\"jsonrpc\":\"2.0\",\"id\":\"req_1\",\"method\":\"memory.retrieve\",\"params\":{}}",
        Health.default(),
    );
    defer std.testing.allocator.free(response);

    try std.testing.expect(std.mem.indexOf(u8, response, "\"code\":\"not_found\"") != null);
}

test "preserves integer and null JSON-RPC request ids" {
    const int_resp = try dispatch(
        std.testing.allocator,
        "{\"jsonrpc\":\"2.0\",\"id\":42,\"method\":\"system.health\",\"params\":{}}",
        Health.default(),
    );
    defer std.testing.allocator.free(int_resp);
    try std.testing.expect(std.mem.indexOf(u8, int_resp, "\"id\":42") != null);

    const null_resp = try dispatch(
        std.testing.allocator,
        "{\"jsonrpc\":\"2.0\",\"id\":null,\"method\":\"unknown\",\"params\":{}}",
        Health.default(),
    );
    defer std.testing.allocator.free(null_resp);
    try std.testing.expect(std.mem.indexOf(u8, null_resp, "\"id\":null") != null);
}
