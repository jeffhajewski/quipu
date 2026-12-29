//! Quipu Studio (`quipu dashboard` / `quipu studio`) — Embedded local visual
//! memory graph, bitemporal belief-revision ledger, epistemic frontier,
//! retrieval & thinking-mode simulator, formal forgetting auditor, and live
//! SSE memory lifecycle workbench.
//!
//! Zero external runtime dependencies: embeds `dashboard_ui.html` directly into
//! the `quipu` binary via `@embedFile` and talks to `Runtime` either in-process
//! (serialized via `std.Io.Mutex`) or transparently over a live `quipu serve`
//! Unix domain socket so the dashboard can attach to an active agent daemon
//! without hitting `error.DatabaseLocked`.

const std = @import("std");
const builtin = @import("builtin");
const daemon = @import("daemon.zig");
const in_memory_storage = @import("in_memory_storage.zig");
const protocol = @import("protocol.zig");
const runtime_mod = @import("runtime.zig");
const schema = @import("schema.zig");

const Allocator = std.mem.Allocator;
const Value = std.json.Value;

pub const dashboard_html = @embedFile("dashboard_ui.html");
const max_http_body_bytes: usize = 8 * 1024 * 1024;

pub const DashboardOptions = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 7338,
    read_only: bool = false,
    open_browser: bool = false,
    db_path: ?[]const u8 = null,
};

pub const Backend = union(enum) {
    runtime: *runtime_mod.Runtime,
    daemon_socket: []const u8,
};

pub const DashboardState = struct {
    allocator: Allocator,
    io: std.Io,
    backend: Backend,
    db_path: []const u8,
    read_only: bool,
    mutex: std.Io.Mutex = .init,
    stop_requested: std.atomic.Value(bool) = .init(false),

    pub fn init(
        allocator: Allocator,
        io: std.Io,
        backend: Backend,
        db_path: ?[]const u8,
        read_only: bool,
    ) DashboardState {
        return .{
            .allocator = allocator,
            .io = io,
            .backend = backend,
            .db_path = db_path orelse ":memory:",
            .read_only = read_only,
        };
    }

    pub fn backendModeName(self: *const DashboardState) []const u8 {
        return switch (self.backend) {
            .runtime => "embedded",
            .daemon_socket => "daemon_socket",
        };
    }
};

pub const HttpResponse = struct {
    status_code: u16 = 200,
    status_text: []const u8 = "OK",
    content_type: []const u8 = "application/json; charset=utf-8",
    body: []const u8,
};

const ConnectionArgs = struct {
    io: std.Io,
    state: *DashboardState,
    stream: std.Io.net.Stream,
};

pub fn serve(
    io: std.Io,
    allocator: Allocator,
    backend: Backend,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
    options: DashboardOptions,
) !void {
    const host_ip = if (std.mem.eql(u8, options.host, "localhost")) "127.0.0.1" else options.host;
    const addr = std.Io.net.IpAddress.parse(host_ip, options.port) catch {
        try stderr.print("quipu: invalid dashboard bind address '{s}:{d}'\n", .{ options.host, options.port });
        try stderr.flush();
        return error.InvalidAddress;
    };

    var server = addr.listen(io, .{ .reuse_address = true }) catch |err| {
        try stderr.print("quipu: failed to listen on {s}:{d}: {s}\n", .{ host_ip, options.port, @errorName(err) });
        try stderr.flush();
        return err;
    };
    defer server.deinit(io);

    const bound_port = server.socket.address.getPort();
    var state = DashboardState.init(allocator, io, backend, options.db_path, options.read_only);

    var url_buf: [256]u8 = undefined;
    const display_host = if (std.mem.indexOfScalar(u8, host_ip, ':') != null) "localhost" else host_ip;
    const url = try std.fmt.bufPrint(&url_buf, "http://{s}:{d}", .{ display_host, bound_port });

    try stdout.print("Quipu Studio listening on {s} ({s}, {s}{s})\n", .{
        url,
        state.db_path,
        state.backendModeName(),
        if (state.read_only) ", read-only" else "",
    });
    try stdout.flush();

    if (options.open_browser) {
        tryOpenBrowser(io, url);
    }

    while (!state.stop_requested.load(.acquire)) {
        const stream = server.accept(io) catch |err| switch (err) {
            error.ConnectionAborted => continue,
            error.SocketNotListening => break,
            else => return err,
        };

        const conn_args = allocator.create(ConnectionArgs) catch {
            stream.close(io);
            continue;
        };
        conn_args.* = .{
            .io = io,
            .state = &state,
            .stream = stream,
        };

        const thread = std.Thread.spawn(.{}, connectionWorker, .{conn_args}) catch {
            allocator.destroy(conn_args);
            handleConnection(io, &state, stream);
            continue;
        };
        thread.detach();
    }
}

fn tryOpenBrowser(io: std.Io, url: []const u8) void {
    if (!std.process.can_spawn) return;
    const argv: []const []const u8 = switch (builtin.os.tag) {
        .macos => &.{ "open", url },
        .linux => &.{ "xdg-open", url },
        .windows => &.{ "cmd", "/c", "start", url },
        else => return,
    };
    var child = std.process.spawn(io, .{
        .argv = argv,
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = .ignore,
    }) catch return;
    _ = child.wait(io) catch {};
}

fn connectionWorker(args: *ConnectionArgs) void {
    const io = args.io;
    const state = args.state;
    const stream = args.stream;
    state.allocator.destroy(args);
    handleConnection(io, state, stream);
}

const SocketReader = struct {
    io: std.Io,
    stream: std.Io.net.Stream,
    buf: [8192]u8 = undefined,
    pos: usize = 0,
    end: usize = 0,
    eof: bool = false,

    fn readByte(self: *SocketReader) ?u8 {
        if (self.pos >= self.end) {
            if (self.eof) return null;
            var dest: [1][]u8 = .{&self.buf};
            const n = self.io.vtable.netRead(self.io.userdata, self.stream.socket.handle, &dest) catch {
                self.eof = true;
                return null;
            };
            if (n == 0) {
                self.eof = true;
                return null;
            }
            self.pos = 0;
            self.end = n;
        }
        const b = self.buf[self.pos];
        self.pos += 1;
        return b;
    }

    fn readLineAlloc(self: *SocketReader, allocator: Allocator, max_len: usize) !?[]u8 {
        var line: std.ArrayList(u8) = .empty;
        errdefer line.deinit(allocator);

        while (true) {
            const b = self.readByte() orelse {
                if (line.items.len == 0) {
                    line.deinit(allocator);
                    return null;
                }
                return try line.toOwnedSlice(allocator);
            };
            if (b == '\n') {
                if (line.items.len > 0 and line.items[line.items.len - 1] == '\r') {
                    _ = line.pop();
                }
                return try line.toOwnedSlice(allocator);
            }
            if (line.items.len >= max_len) return error.HeaderTooLarge;
            try line.append(allocator, b);
        }
    }

    fn readExact(self: *SocketReader, dest: []u8) bool {
        var i: usize = 0;
        while (i < dest.len) : (i += 1) {
            dest[i] = self.readByte() orelse return false;
        }
        return true;
    }
};

fn handleConnection(io: std.Io, state: *DashboardState, stream: std.Io.net.Stream) void {
    defer stream.close(io);

    var reader = SocketReader{ .io = io, .stream = stream };
    var wbuf: [16384]u8 = undefined;
    var sw = stream.writer(io, &wbuf);
    const out = &sw.interface;

    while (!state.stop_requested.load(.acquire)) {
        var arena = std.heap.ArenaAllocator.init(state.allocator);
        defer arena.deinit();
        const req_alloc = arena.allocator();

        const req_line = (reader.readLineAlloc(req_alloc, 16384) catch return) orelse return;
        const trimmed_line = std.mem.trim(u8, req_line, " \t\r");
        if (trimmed_line.len == 0) continue;

        var parts = std.mem.tokenizeScalar(u8, trimmed_line, ' ');
        const method = parts.next() orelse return;
        const target = parts.next() orelse return;

        var content_len: usize = 0;
        var close_conn = false;

        while (true) {
            const hdr = (reader.readLineAlloc(req_alloc, 16384) catch return) orelse return;
            if (hdr.len == 0) break;
            if (std.mem.indexOfScalar(u8, hdr, ':')) |colon| {
                const name = std.mem.trim(u8, hdr[0..colon], " \t");
                const val = std.mem.trim(u8, hdr[colon + 1 ..], " \t");
                if (std.ascii.eqlIgnoreCase(name, "content-length")) {
                    content_len = std.fmt.parseInt(usize, val, 10) catch return;
                } else if (std.ascii.eqlIgnoreCase(name, "connection")) {
                    if (std.ascii.eqlIgnoreCase(val, "close")) close_conn = true;
                }
            }
        }

        if (content_len > max_http_body_bytes) {
            writeHttpResponse(out, .{
                .status_code = 413,
                .status_text = "Payload Too Large",
                .body = "{\"error\":\"Payload exceeds 8 MiB limit\"}",
            }, true) catch {};
            return;
        }

        const body = req_alloc.alloc(u8, content_len) catch return;
        if (content_len > 0 and !reader.readExact(body)) return;

        const split = splitPathAndQuery(target);
        if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, split.path, "/api/events")) {
            serveSseEvents(req_alloc, state, out, split.query);
            return;
        }

        if (std.mem.eql(u8, method, "OPTIONS")) {
            writeHttpResponse(out, .{
                .status_code = 204,
                .status_text = "No Content",
                .body = "",
            }, close_conn) catch return;
            if (close_conn) return;
            continue;
        }

        const resp = handleHttpRequest(req_alloc, state, method, target, body) catch |err| HttpResponse{
            .status_code = 500,
            .status_text = "Internal Server Error",
            .body = std.fmt.allocPrint(req_alloc, "{{\"error\":\"{s}\"}}", .{@errorName(err)}) catch "{\"error\":\"InternalError\"}",
        };

        writeHttpResponse(out, resp, close_conn) catch return;
        if (close_conn) return;
    }
}

fn writeHttpResponse(out: *std.Io.Writer, resp: HttpResponse, close_conn: bool) !void {
    try out.print(
        "HTTP/1.1 {d} {s}\r\n" ++
            "Content-Type: {s}\r\n" ++
            "Content-Length: {d}\r\n" ++
            "Cache-Control: no-store\r\n" ++
            "Access-Control-Allow-Origin: *\r\n" ++
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
            "Access-Control-Allow-Headers: Content-Type\r\n" ++
            "Connection: {s}\r\n\r\n",
        .{
            resp.status_code,
            resp.status_text,
            resp.content_type,
            resp.body.len,
            if (close_conn) "close" else "keep-alive",
        },
    );
    if (resp.body.len > 0) {
        try out.writeAll(resp.body);
    }
    try out.flush();
}

fn serveSseEvents(
    allocator: Allocator,
    state: *DashboardState,
    out: *std.Io.Writer,
    query_string: []const u8,
) void {
    out.writeAll(
        "HTTP/1.1 200 OK\r\n" ++
            "Content-Type: text/event-stream; charset=utf-8\r\n" ++
            "Cache-Control: no-cache, no-store\r\n" ++
            "Connection: keep-alive\r\n" ++
            "X-Accel-Buffering: no\r\n" ++
            "Access-Control-Allow-Origin: *\r\n\r\n" ++
            ": connected\n\n",
    ) catch return;
    out.flush() catch return;

    var cursor: u64 = parseQueryU64(allocator, query_string, "after") orelse 0;
    var idle_ticks: usize = 0;

    while (!state.stop_requested.load(.acquire)) {
        var step_arena = std.heap.ArenaAllocator.init(state.allocator);
        defer step_arena.deinit();
        const step_alloc = step_arena.allocator();

        var emitted = false;
        const params_json = std.fmt.allocPrint(step_alloc, "{{\"after\":{d},\"limit\":32}}", .{cursor}) catch break;
        if (callRpcResultValue(step_alloc, state, "memory.dashboard.events", params_json)) |res_val| {
            if (res_val == .object) {
                if (res_val.object.get("lastSequence")) |ls| {
                    if (ls == .integer and ls.integer > 0) {
                        const seq_u64: u64 = @intCast(ls.integer);
                        if (seq_u64 > cursor) cursor = seq_u64;
                    }
                }
                if (res_val.object.get("events")) |ev_val| {
                    if (ev_val == .array and ev_val.array.items.len > 0) {
                        for (ev_val.array.items) |item| {
                            const line = stringifyAlloc(step_alloc, item) catch continue;
                            out.print("event: memory\ndata: {s}\n\n", .{line}) catch return;
                            emitted = true;
                        }
                        out.flush() catch return;
                    }
                }
            }
        } else |_| {}

        if (emitted) {
            idle_ticks = 0;
            continue;
        }

        std.Io.sleep(state.io, std.Io.Duration.fromMilliseconds(400), .awake) catch return;
        idle_ticks += 1;
        if (idle_ticks >= 12) {
            idle_ticks = 0;
            out.writeAll(": keepalive\n\n") catch return;
            out.flush() catch return;
        }
    }
}

// ============================================================================
// Pure HTTP Router & RPC Bridge
// ============================================================================

const SplitTarget = struct {
    path: []const u8,
    query: []const u8,
};

fn splitPathAndQuery(target: []const u8) SplitTarget {
    if (std.mem.indexOfScalar(u8, target, '?')) |q_idx| {
        return .{ .path = target[0..q_idx], .query = target[q_idx + 1 ..] };
    }
    return .{ .path = target, .query = "" };
}

pub fn handleHttpRequest(
    allocator: Allocator,
    state: *DashboardState,
    method: []const u8,
    target: []const u8,
    body: []const u8,
) !HttpResponse {
    const split = splitPathAndQuery(target);
    const path = split.path;
    const query = split.query;

    if (std.mem.eql(u8, method, "GET")) {
        if (std.mem.eql(u8, path, "/") or std.mem.eql(u8, path, "/index.html")) {
            return .{
                .status_code = 200,
                .status_text = "OK",
                .content_type = "text/html; charset=utf-8",
                .body = dashboard_html,
            };
        }
        if (std.mem.eql(u8, path, "/api/info") or std.mem.eql(u8, path, "/api/health")) {
            return try handleGetInfo(allocator, state);
        }
        if (std.mem.eql(u8, path, "/api/snapshot")) {
            return try handleGetSnapshot(allocator, state, query);
        }
        if (std.mem.eql(u8, path, "/api/memories")) {
            return try handleGetMemories(allocator, state, query);
        }
        if (std.mem.eql(u8, path, "/api/observability")) {
            return try handleGetObservability(allocator, state);
        }
        if (std.mem.eql(u8, path, "/api/sessions")) {
            return try handleGetSessions(allocator, state, query);
        }
        if (std.mem.eql(u8, path, "/api/session-transcript")) {
            return try handleGetSessionTranscript(allocator, state, query);
        }
        if (std.mem.eql(u8, path, "/api/entity-dossier")) {
            return try handleGetEntityDossier(allocator, state, query);
        }
        if (std.mem.eql(u8, path, "/api/belief-timeline")) {
            return try handleGetBeliefTimeline(allocator, state, query);
        }
        if (std.mem.eql(u8, path, "/api/neighbors")) {
            return try handleGetNeighbors(allocator, state, query);
        }
        if (std.mem.eql(u8, path, "/api/node")) {
            return try handleGetNode(allocator, state, query);
        }
        if (std.mem.eql(u8, path, "/api/core")) {
            return try handleGetCore(allocator, state, query);
        }
        if (std.mem.eql(u8, path, "/api/verify")) {
            const branch_id = try parseQueryString(allocator, query, "branchId");
            const params_json = try stringifyAlloc(allocator, .{
                .leaks = true,
                .branchId = nonEmptyOpt(branch_id),
            });
            return try forwardRpc(allocator, state, "system.verify", params_json);
        }
        if (std.mem.eql(u8, path, "/api/zoom")) {
            return try handleGetZoom(allocator, state, query);
        }
        if (std.mem.eql(u8, path, "/api/branches")) {
            return try forwardRpc(allocator, state, "memory.branch.list", "{}");
        }
        if (std.mem.eql(u8, path, "/api/llm-config")) {
            return try forwardRpc(allocator, state, "memory.dashboard.llm_config", "{}");
        }
        return jsonError(allocator, 404, "Not Found", "Unknown GET endpoint");
    }

    if (std.mem.eql(u8, method, "POST")) {
        const clean_body = if (std.mem.trim(u8, body, " \t\r\n").len == 0) "{}" else body;

        if (std.mem.eql(u8, path, "/api/retrieve")) {
            return try forwardRpc(allocator, state, "memory.retrieve", clean_body);
        }
        if (std.mem.eql(u8, path, "/api/answer")) {
            return try handleAnswer(allocator, state, clean_body);
        }
        if (std.mem.eql(u8, path, "/api/search")) {
            return try forwardRpc(allocator, state, "memory.search", clean_body);
        }
        if (std.mem.eql(u8, path, "/api/preflight")) {
            return try forwardRpc(allocator, state, "memory.preflight", clean_body);
        }
        if (std.mem.eql(u8, path, "/api/zoom")) {
            return try forwardRpc(allocator, state, "memory.zoom", clean_body);
        }
        if (std.mem.eql(u8, path, "/api/forget-preview")) {
            return try handleForgetPreview(allocator, state, clean_body);
        }
        if (std.mem.eql(u8, path, "/api/why-missed")) {
            return try forwardRpc(allocator, state, "memory.dashboard.why_missed", clean_body);
        }
        if (std.mem.eql(u8, path, "/api/branches")) {
            return try handlePostBranches(allocator, state, clean_body);
        }

        // Mutating endpoints enforce read-only guard!
        if (state.read_only) {
            return jsonError(allocator, 403, "Forbidden", "Quipu Studio is running in read-only mode");
        }

        if (std.mem.eql(u8, path, "/api/remember")) {
            return try forwardRpc(allocator, state, "memory.remember", clean_body);
        }
        if (std.mem.eql(u8, path, "/api/curate")) {
            return try forwardRpc(allocator, state, "memory.dashboard.curate", clean_body);
        }
        if (std.mem.eql(u8, path, "/api/entity-curate")) {
            return try forwardRpc(allocator, state, "memory.dashboard.entity_curate", clean_body);
        }
        if (std.mem.eql(u8, path, "/api/feedback")) {
            return try forwardRpc(allocator, state, "memory.feedback", clean_body);
        }
        if (std.mem.eql(u8, path, "/api/forget")) {
            return try forwardRpc(allocator, state, "memory.forget", clean_body);
        }
        if (std.mem.eql(u8, path, "/api/sleep")) {
            return try handleRunSleepCycle(allocator, state, clean_body);
        }
        if (std.mem.eql(u8, path, "/api/metathink")) {
            return try handleRunMetathink(allocator, state, clean_body);
        }
        if (std.mem.eql(u8, path, "/api/worker")) {
            return try handleRunWorker(allocator, state, clean_body);
        }
        if (std.mem.eql(u8, path, "/api/core-consolidate")) {
            return try forwardRpc(allocator, state, "memory.core.consolidate", clean_body);
        }
        if (std.mem.eql(u8, path, "/api/core-update")) {
            return try forwardRpc(allocator, state, "memory.core.update", clean_body);
        }
        if (std.mem.eql(u8, path, "/api/llm-config")) {
            return try forwardRpc(allocator, state, "memory.dashboard.llm_config", clean_body);
        }
        return jsonError(allocator, 404, "Not Found", "Unknown POST endpoint");
    }

    return jsonError(allocator, 405, "Method Not Allowed", "Unsupported HTTP method");
}

fn handleGetInfo(allocator: Allocator, state: *DashboardState) !HttpResponse {
    const health_val = try callRpcResultValue(allocator, state, "system.health", "{}");
    const llm_val = callRpcResultValue(allocator, state, "memory.dashboard.llm_config", "{}") catch Value.null;
    const body = try stringifyAlloc(allocator, .{
        .readOnly = state.read_only,
        .backendMode = state.backendModeName(),
        .dbPath = state.db_path,
        .dbFileSizeBytes = statDbFileSizeBytes(state.io, state.db_path),
        .health = health_val,
        .llm = llm_val,
    });
    return .{ .body = body };
}

fn statDbFileSizeBytes(io: std.Io, db_path: []const u8) ?u64 {
    if (db_path.len == 0 or std.mem.eql(u8, db_path, ":memory:")) return null;
    const file = (if (std.fs.path.isAbsolute(db_path))
        std.Io.Dir.openFileAbsolute(io, db_path, .{})
    else
        std.Io.Dir.cwd().openFile(io, db_path, .{})) catch return null;
    defer file.close(io);
    return file.length(io) catch null;
}

fn handleGetMemories(allocator: Allocator, state: *DashboardState, query: []const u8) !HttpResponse {
    const tenant_id = try parseQueryString(allocator, query, "tenantId");
    const user_id = try parseQueryString(allocator, query, "userId");
    const agent_id = try parseQueryString(allocator, query, "agentId");
    const project_id = try parseQueryString(allocator, query, "projectId");
    const category = try parseQueryString(allocator, query, "category");
    const label = try parseQueryString(allocator, query, "label");
    const privacy_class = try parseQueryString(allocator, query, "privacyClass");
    const item_state = try parseQueryString(allocator, query, "state");
    const search_q = try parseQueryString(allocator, query, "q");
    const sort = try parseQueryString(allocator, query, "sort");
    const offset = parseQueryU64(allocator, query, "offset") orelse 0;
    const limit = parseQueryU64(allocator, query, "limit") orelse 100;

    const params_json = try stringifyAlloc(allocator, .{
        .scope = .{
            .tenantId = nonEmptyOpt(tenant_id),
            .userId = nonEmptyOpt(user_id),
            .agentId = nonEmptyOpt(agent_id),
            .projectId = nonEmptyOpt(project_id),
        },
        .category = nonEmptyOpt(category),
        .label = nonEmptyOpt(label),
        .privacyClass = nonEmptyOpt(privacy_class),
        .state = nonEmptyOpt(item_state),
        .q = nonEmptyOpt(search_q),
        .sort = nonEmptyOpt(sort),
        .offset = offset,
        .limit = limit,
    });
    return forwardRpc(allocator, state, "memory.dashboard.memories", params_json);
}

fn handleGetObservability(allocator: Allocator, state: *DashboardState) !HttpResponse {
    var obs_val = try callRpcResultValue(allocator, state, "memory.dashboard.observability", "{}");
    const health_val = callRpcResultValue(allocator, state, "system.health", "{}") catch Value.null;
    if (obs_val == .object) {
        if (statDbFileSizeBytes(state.io, state.db_path)) |sz| {
            try obs_val.object.put(allocator, "dbFileSizeBytes", .{ .integer = @intCast(sz) });
        } else {
            try obs_val.object.put(allocator, "dbFileSizeBytes", Value.null);
        }
        try obs_val.object.put(allocator, "dbPath", .{ .string = state.db_path });
        try obs_val.object.put(allocator, "backendMode", .{ .string = state.backendModeName() });
        try obs_val.object.put(allocator, "readOnly", .{ .bool = state.read_only });
        try obs_val.object.put(allocator, "health", health_val);
    }
    return .{ .body = try stringifyAlloc(allocator, obs_val) };
}

fn handleGetSessions(allocator: Allocator, state: *DashboardState, query: []const u8) !HttpResponse {
    const tenant_id = try parseQueryString(allocator, query, "tenantId");
    const user_id = try parseQueryString(allocator, query, "userId");
    const agent_id = try parseQueryString(allocator, query, "agentId");
    const project_id = try parseQueryString(allocator, query, "projectId");

    const params_json = try stringifyAlloc(allocator, .{
        .scope = .{
            .tenantId = nonEmptyOpt(tenant_id),
            .userId = nonEmptyOpt(user_id),
            .agentId = nonEmptyOpt(agent_id),
            .projectId = nonEmptyOpt(project_id),
        },
    });
    return forwardRpc(allocator, state, "memory.dashboard.sessions", params_json);
}

fn handleGetSessionTranscript(allocator: Allocator, state: *DashboardState, query: []const u8) !HttpResponse {
    const session_id = (try parseQueryString(allocator, query, "sessionId")) orelse {
        return jsonError(allocator, 400, "Bad Request", "Missing required query parameter 'sessionId'");
    };
    const params_json = try stringifyAlloc(allocator, .{ .sessionId = session_id });
    return forwardRpc(allocator, state, "memory.dashboard.session_transcript", params_json);
}

fn handleGetEntityDossier(allocator: Allocator, state: *DashboardState, query: []const u8) !HttpResponse {
    const qid = (try parseQueryString(allocator, query, "qid")) orelse {
        return jsonError(allocator, 400, "Bad Request", "Missing required query parameter 'qid'");
    };
    const params_json = try stringifyAlloc(allocator, .{ .qid = qid });
    return forwardRpc(allocator, state, "memory.dashboard.entity_dossier", params_json);
}

fn handleGetBeliefTimeline(allocator: Allocator, state: *DashboardState, query: []const u8) !HttpResponse {
    const qid = try parseQueryString(allocator, query, "qid");
    const slot_key = try parseQueryString(allocator, query, "slotKey");
    const tenant_id = try parseQueryString(allocator, query, "tenantId");
    const user_id = try parseQueryString(allocator, query, "userId");
    const agent_id = try parseQueryString(allocator, query, "agentId");
    const project_id = try parseQueryString(allocator, query, "projectId");

    const params_json = try stringifyAlloc(allocator, .{
        .qid = nonEmptyOpt(qid),
        .slotKey = nonEmptyOpt(slot_key),
        .scope = .{
            .tenantId = nonEmptyOpt(tenant_id),
            .userId = nonEmptyOpt(user_id),
            .agentId = nonEmptyOpt(agent_id),
            .projectId = nonEmptyOpt(project_id),
        },
    });
    return forwardRpc(allocator, state, "memory.dashboard.belief_timeline", params_json);
}

fn handleGetNeighbors(allocator: Allocator, state: *DashboardState, query: []const u8) !HttpResponse {
    const qid = (try parseQueryString(allocator, query, "qid")) orelse {
        return jsonError(allocator, 400, "Bad Request", "Missing required query parameter 'qid'");
    };
    const include_deleted = parseQueryBool(allocator, query, "includeDeleted");
    const params_json = try stringifyAlloc(allocator, .{
        .qid = qid,
        .includeDeleted = include_deleted,
    });
    return forwardRpc(allocator, state, "memory.dashboard.neighbors", params_json);
}

fn handleAnswer(allocator: Allocator, state: *DashboardState, body: []const u8) !HttpResponse {
    const parsed = std.json.parseFromSliceLeaky(Value, allocator, body, .{}) catch {
        return jsonError(allocator, 400, "Bad Request", "Invalid JSON body");
    };
    if (parsed != .object) {
        return jsonError(allocator, 400, "Bad Request", "Body must be a JSON object");
    }
    var obj = parsed.object;
    var opts: std.json.ObjectMap = if (obj.get("options")) |ov|
        (if (ov == .object) ov.object else .empty)
    else
        .empty;
    if (opts.get("fallbackDeterministic") == null) {
        try opts.put(allocator, "fallbackDeterministic", .{ .bool = true });
    }
    if (opts.get("includeDebug") == null) {
        try opts.put(allocator, "includeDebug", .{ .bool = true });
    }
    if (opts.get("includeEvidence") == null) {
        try opts.put(allocator, "includeEvidence", .{ .bool = true });
    }
    if (state.read_only and opts.get("logRetrieval") == null) {
        try opts.put(allocator, "logRetrieval", .{ .bool = false });
    }
    try obj.put(allocator, "options", .{ .object = opts });
    const forced_json = try stringifyAlloc(allocator, Value{ .object = obj });
    return forwardRpc(allocator, state, "memory.answer", forced_json);
}

fn handleRunWorker(allocator: Allocator, state: *DashboardState, body: []const u8) !HttpResponse {
    const parsed = std.json.parseFromSliceLeaky(Value, allocator, body, .{}) catch {
        return jsonError(allocator, 400, "Bad Request", "Invalid JSON body");
    };
    if (parsed != .object) {
        return jsonError(allocator, 400, "Bad Request", "Body must be a JSON object");
    }
    const worker = if (parsed.object.get("worker")) |wv|
        (if (wv == .string) wv.string else "all")
    else
        "all";
    if (std.mem.eql(u8, worker, "all")) {
        return handleRunSleepCycle(allocator, state, body);
    }
    const rpc_method: []const u8 = if (std.mem.eql(u8, worker, "extract"))
        "memory.extract.run"
    else if (std.mem.eql(u8, worker, "entity_resolve"))
        "memory.entityResolve.run"
    else if (std.mem.eql(u8, worker, "consolidate"))
        "memory.consolidate.run"
    else if (std.mem.eql(u8, worker, "summaries"))
        "memory.summaries.run"
    else if (std.mem.eql(u8, worker, "patterns"))
        "memory.patterns.run"
    else if (std.mem.eql(u8, worker, "cognition"))
        "memory.cognition.run"
    else if (std.mem.eql(u8, worker, "metathink"))
        "memory.metathink.run"
    else
        return jsonError(allocator, 400, "Bad Request", "Unknown worker; expected extract, entity_resolve, consolidate, summaries, patterns, cognition, metathink, or all");
    const params = if (std.mem.eql(u8, worker, "cognition") or std.mem.eql(u8, worker, "metathink")) "{}" else "{\"limit\":100}";
    return forwardRpc(allocator, state, rpc_method, params);
}

fn handleGetSnapshot(allocator: Allocator, state: *DashboardState, query: []const u8) !HttpResponse {
    const tenant_id = try parseQueryString(allocator, query, "tenantId");
    const user_id = try parseQueryString(allocator, query, "userId");
    const agent_id = try parseQueryString(allocator, query, "agentId");
    const project_id = try parseQueryString(allocator, query, "projectId");
    const label = try parseQueryString(allocator, query, "label");
    const focus_qid = try parseQueryString(allocator, query, "focusQid");
    const hops = parseQueryU64(allocator, query, "hops") orelse 2;
    const limit = parseQueryU64(allocator, query, "limit") orelse 180;
    const include_deleted = parseQueryBool(allocator, query, "includeDeleted");

    const params_json = try stringifyAlloc(allocator, .{
        .scope = .{
            .tenantId = nonEmptyOpt(tenant_id),
            .userId = nonEmptyOpt(user_id),
            .agentId = nonEmptyOpt(agent_id),
            .projectId = nonEmptyOpt(project_id),
        },
        .label = nonEmptyOpt(label),
        .focusQid = nonEmptyOpt(focus_qid),
        .hops = hops,
        .limit = limit,
        .includeDeleted = include_deleted,
    });
    return forwardRpc(allocator, state, "memory.dashboard.snapshot", params_json);
}

fn handleGetNode(allocator: Allocator, state: *DashboardState, query: []const u8) !HttpResponse {
    const qid = (try parseQueryString(allocator, query, "qid")) orelse {
        return jsonError(allocator, 400, "Bad Request", "Missing required query parameter 'qid'");
    };
    if (qid.len == 0) {
        return jsonError(allocator, 400, "Bad Request", "Query parameter 'qid' must not be empty");
    }
    const params_json = try stringifyAlloc(allocator, .{
        .qid = qid,
        .includeProvenance = true,
        .includeDependents = true,
        .includeRaw = true,
    });
    return forwardRpc(allocator, state, "memory.inspect", params_json);
}

fn handleGetCore(allocator: Allocator, state: *DashboardState, query: []const u8) !HttpResponse {
    const tenant_id = try parseQueryString(allocator, query, "tenantId");
    const user_id = try parseQueryString(allocator, query, "userId");
    const agent_id = try parseQueryString(allocator, query, "agentId");
    const project_id = try parseQueryString(allocator, query, "projectId");

    const params_json = try stringifyAlloc(allocator, .{
        .scope = .{
            .tenantId = nonEmptyOpt(tenant_id),
            .userId = nonEmptyOpt(user_id),
            .agentId = nonEmptyOpt(agent_id),
            .projectId = nonEmptyOpt(project_id),
        },
    });
    return forwardRpc(allocator, state, "memory.core.get", params_json);
}

fn handleForgetPreview(allocator: Allocator, state: *DashboardState, body: []const u8) !HttpResponse {
    const parsed = std.json.parseFromSliceLeaky(Value, allocator, body, .{}) catch {
        return jsonError(allocator, 400, "Bad Request", "Invalid JSON body");
    };
    if (parsed != .object) {
        return jsonError(allocator, 400, "Bad Request", "Body must be a JSON object");
    }
    var obj = parsed.object;
    try obj.put(allocator, "dryRun", .{ .bool = true });
    if (obj.get("propagate") == null) {
        try obj.put(allocator, "propagate", .{ .bool = true });
    }
    if (obj.get("mode") == null) {
        try obj.put(allocator, "mode", .{ .string = "hard_delete" });
    }
    const forced_json = try stringifyAlloc(allocator, Value{ .object = obj });
    return forwardRpc(allocator, state, "memory.forget", forced_json);
}

fn handleGetZoom(allocator: Allocator, state: *DashboardState, query: []const u8) !HttpResponse {
    const qid = (try parseQueryString(allocator, query, "qid")) orelse {
        return jsonError(allocator, 400, "Bad Request", "Missing required query parameter 'qid'");
    };
    if (std.mem.trim(u8, qid, " \t\r\n").len == 0) {
        return jsonError(allocator, 400, "Bad Request", "Query parameter 'qid' must not be empty");
    }
    const depth = parseQueryU64(allocator, query, "depth") orelse 1;
    const limit = parseQueryU64(allocator, query, "limit") orelse 24;
    const branch_id = try parseQueryString(allocator, query, "branchId");
    const params_json = try stringifyAlloc(allocator, .{
        .qid = qid,
        .depth = depth,
        .limit = limit,
        .branchId = nonEmptyOpt(branch_id),
    });
    return forwardRpc(allocator, state, "memory.zoom", params_json);
}

fn handlePostBranches(allocator: Allocator, state: *DashboardState, body: []const u8) !HttpResponse {
    const parsed = std.json.parseFromSliceLeaky(Value, allocator, body, .{}) catch {
        return jsonError(allocator, 400, "Bad Request", "Invalid JSON body");
    };
    if (parsed != .object) {
        return jsonError(allocator, 400, "Bad Request", "Body must be a JSON object");
    }
    const action = if (parsed.object.get("action")) |av|
        (if (av == .string) std.mem.trim(u8, av.string, " \t\r\n") else "")
    else
        "";
    if (std.mem.eql(u8, action, "diff")) {
        return forwardRpc(allocator, state, "memory.branch.diff", body);
    }
    if (std.mem.eql(u8, action, "list")) {
        return forwardRpc(allocator, state, "memory.branch.list", body);
    }
    if (state.read_only) {
        return jsonError(allocator, 403, "Forbidden", "Quipu Studio is running in read-only mode");
    }
    if (std.mem.eql(u8, action, "create")) {
        return forwardRpc(allocator, state, "memory.branch.create", body);
    }
    if (std.mem.eql(u8, action, "merge")) {
        return forwardRpc(allocator, state, "memory.branch.merge", body);
    }
    if (std.mem.eql(u8, action, "abort")) {
        return forwardRpc(allocator, state, "memory.branch.abort", body);
    }
    return jsonError(allocator, 400, "Bad Request", "Invalid or missing branch action; expected create, diff, merge, or abort");
}

fn handleRunSleepCycle(allocator: Allocator, state: *DashboardState, body: []const u8) !HttpResponse {
    return forwardRpc(allocator, state, "memory.sleep.run", body);
}

fn handleRunMetathink(allocator: Allocator, state: *DashboardState, body: []const u8) !HttpResponse {
    return forwardRpc(allocator, state, "memory.metathink.run", body);
}

fn forwardRpc(
    allocator: Allocator,
    state: *DashboardState,
    rpc_method: []const u8,
    params_json: []const u8,
) !HttpResponse {
    const raw_resp = try sendBackendRpc(allocator, state, rpc_method, params_json);
    const parsed = std.json.parseFromSliceLeaky(Value, allocator, raw_resp, .{}) catch {
        return jsonError(allocator, 502, "Bad Gateway", "Invalid JSON-RPC response from runtime");
    };
    if (parsed != .object) {
        return jsonError(allocator, 502, "Bad Gateway", "Malformed JSON-RPC envelope");
    }
    if (parsed.object.get("error")) |err_val| {
        if (err_val == .object) {
            const msg = if (err_val.object.get("message")) |mv|
                (if (mv == .string) mv.string else "RPC failed")
            else
                "RPC failed";
            const code = if (err_val.object.get("code")) |cv|
                (if (cv == .string) cv.string else "rpc_error")
            else
                "rpc_error";
            const status_code: u16 = if (std.mem.eql(u8, code, "invalid_request"))
                400
            else if (std.mem.eql(u8, code, "not_found"))
                404
            else
                500;
            return jsonError(allocator, status_code, "RPC Error", msg);
        }
        return jsonError(allocator, 400, "RPC Error", "Request failed");
    }
    if (parsed.object.get("result")) |res_val| {
        return .{ .body = try stringifyAlloc(allocator, res_val) };
    }
    return jsonError(allocator, 502, "Bad Gateway", "Missing result in JSON-RPC response");
}

fn callRpcResultValue(
    allocator: Allocator,
    state: *DashboardState,
    rpc_method: []const u8,
    params_json: []const u8,
) !Value {
    const raw_resp = try sendBackendRpc(allocator, state, rpc_method, params_json);
    const parsed = try std.json.parseFromSliceLeaky(Value, allocator, raw_resp, .{});
    if (parsed != .object) return error.InvalidRpcResponse;
    if (parsed.object.get("error") != null) return error.RpcError;
    return parsed.object.get("result") orelse error.MissingRpcResult;
}

fn sendBackendRpc(
    allocator: Allocator,
    state: *DashboardState,
    rpc_method: []const u8,
    params_json: []const u8,
) ![]u8 {
    const req_json = try std.fmt.allocPrint(
        allocator,
        "{{\"jsonrpc\":\"2.0\",\"id\":\"studio\",\"method\":\"{s}\",\"params\":{s}}}",
        .{ rpc_method, params_json },
    );
    return switch (state.backend) {
        .runtime => |rt| blk: {
            state.mutex.lockUncancelable(state.io);
            defer state.mutex.unlock(state.io);
            break :blk try rt.dispatch(allocator, req_json);
        },
        .daemon_socket => |sock_path| try daemon.sendOneRequest(allocator, state.io, sock_path, req_json),
    };
}

fn jsonError(allocator: Allocator, code: u16, status_text: []const u8, msg: []const u8) !HttpResponse {
    const body = try stringifyAlloc(allocator, .{ .@"error" = msg });
    return .{
        .status_code = code,
        .status_text = status_text,
        .body = body,
    };
}

fn stringifyAlloc(allocator: Allocator, value: anytype) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    try std.json.Stringify.value(value, .{}, &out.writer);
    return out.toOwnedSlice();
}

fn nonEmptyOpt(val: ?[]const u8) ?[]const u8 {
    const v = val orelse return null;
    const trimmed = std.mem.trim(u8, v, " \t\r\n");
    return if (trimmed.len > 0) trimmed else null;
}

fn parseQueryU64(allocator: Allocator, query: []const u8, key: []const u8) ?u64 {
    const val = (parseQueryString(allocator, query, key) catch return null) orelse return null;
    return std.fmt.parseInt(u64, val, 10) catch null;
}

fn parseQueryBool(allocator: Allocator, query: []const u8, key: []const u8) bool {
    const val = (parseQueryString(allocator, query, key) catch return false) orelse return false;
    return std.ascii.eqlIgnoreCase(val, "1") or
        std.ascii.eqlIgnoreCase(val, "true") or
        std.ascii.eqlIgnoreCase(val, "yes") or
        std.ascii.eqlIgnoreCase(val, "on");
}

fn parseQueryString(allocator: Allocator, query: []const u8, key: []const u8) !?[]u8 {
    if (query.len == 0) return null;
    var it = std.mem.tokenizeScalar(u8, query, '&');
    while (it.next()) |pair| {
        const eq = std.mem.indexOfScalar(u8, pair, '=') orelse continue;
        const k = pair[0..eq];
        if (!std.mem.eql(u8, k, key)) continue;
        return try urlDecodeAlloc(allocator, pair[eq + 1 ..]);
    }
    return null;
}

fn urlDecodeAlloc(allocator: Allocator, raw: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var i: usize = 0;
    while (i < raw.len) : (i += 1) {
        const c = raw[i];
        if (c == '+') {
            try out.append(allocator, ' ');
        } else if (c == '%' and i + 2 < raw.len) {
            if (std.fmt.parseInt(u8, raw[i + 1 .. i + 3], 16)) |decoded| {
                try out.append(allocator, decoded);
                i += 2;
            } else |_| {
                try out.append(allocator, c);
            }
        } else {
            try out.append(allocator, c);
        }
    }
    return out.toOwnedSlice(allocator);
}

// ============================================================================
// Unit Tests
// ============================================================================

test "Quipu Studio router serves UI, snapshot, retrieval lab, dry-run forget, verify, and enforces read-only" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var adapter_state = in_memory_storage.InMemoryAdapter.initWithIo(allocator, io);
    defer adapter_state.deinit();
    try schema.ensure(allocator, adapter_state.adapter());

    var runtime = runtime_mod.Runtime.initWithOptions(
        adapter_state.adapter(),
        protocol.Health.default(),
        .{ .io = io },
    );
    defer runtime.deinit();

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var state = DashboardState.init(allocator, io, .{ .runtime = &runtime }, ":memory:", false);

    // 1. Root serves embedded Studio HTML
    const html_resp = try handleHttpRequest(arena, &state, "GET", "/", "");
    try std.testing.expectEqual(@as(u16, 200), html_resp.status_code);
    try std.testing.expect(std.mem.indexOf(u8, html_resp.body, "Quipu") != null);
    try std.testing.expect(std.mem.indexOf(u8, html_resp.body, "ws-memories") != null);
    try std.testing.expect(std.mem.indexOf(u8, html_resp.body, "ws-qa") != null);
    try std.testing.expect(std.mem.indexOf(u8, html_resp.body, "ws-graph") != null);
    try std.testing.expect(std.mem.indexOf(u8, html_resp.body, "ws-observability") != null);

    // 2. Remember an episode via /api/remember
    const rem_resp = try handleHttpRequest(
        arena,
        &state,
        "POST",
        "/api/remember",
        "{\"scope\":{\"projectId\":\"repo:quipu\",\"userId\":\"u_ada\"},\"sessionId\":\"sess_01\",\"messages\":[{\"role\":\"user\",\"content\":\"For this repo, use Zig 0.16 and LatticeDB for agent memory.\"}],\"extract\":true}",
    );
    try std.testing.expectEqual(@as(u16, 200), rem_resp.status_code);

    // 3. Memories catalog returns categorized memories and counts
    const mem_resp = try handleHttpRequest(arena, &state, "GET", "/api/memories?projectId=repo%3Aquipu", "");
    try std.testing.expectEqual(@as(u16, 200), mem_resp.status_code);
    const mem_val = try std.json.parseFromSliceLeaky(Value, arena, mem_resp.body, .{});
    try std.testing.expect(mem_val.object.get("totalMatching").?.integer >= 1);

    // 4. Q&A (/api/answer) synthesizes a grounded answer and logs a retrievalId for /api/feedback
    const ans_resp = try handleHttpRequest(
        arena,
        &state,
        "POST",
        "/api/answer",
        "{\"query\":\"Which Zig version do we use?\",\"scope\":{\"projectId\":\"repo:quipu\"},\"budgetTokens\":1200}",
    );
    try std.testing.expectEqual(@as(u16, 200), ans_resp.status_code);
    const ans_val = try std.json.parseFromSliceLeaky(Value, arena, ans_resp.body, .{});
    const ret_id = ans_val.object.get("retrievalId").?.string;
    const fb_body = try std.fmt.allocPrint(arena, "{{\"retrievalId\":\"{s}\",\"rating\":\"helpful\"}}", .{ret_id});
    const fb_resp = try handleHttpRequest(arena, &state, "POST", "/api/feedback", fb_body);
    try std.testing.expectEqual(@as(u16, 200), fb_resp.status_code);

    // 5. Observability endpoint aggregates counts, retrieval telemetry, and streams
    const obs_resp = try handleHttpRequest(arena, &state, "GET", "/api/observability", "");
    try std.testing.expectEqual(@as(u16, 200), obs_resp.status_code);
    const obs_val = try std.json.parseFromSliceLeaky(Value, arena, obs_resp.body, .{});
    try std.testing.expect(obs_val.object.get("counts").?.object.get("liveNodes").?.integer >= 1);
    try std.testing.expect(obs_val.object.get("retrievalTelemetry").?.object.get("loggedCalls").?.integer >= 1);

    // 3. Snapshot returns nodes, scopes, and totals
    const snap_resp = try handleHttpRequest(arena, &state, "GET", "/api/snapshot?projectId=repo%3Aquipu", "");
    try std.testing.expectEqual(@as(u16, 200), snap_resp.status_code);
    const snap_val = try std.json.parseFromSliceLeaky(Value, arena, snap_resp.body, .{});
    const nodes_arr = snap_val.object.get("nodes").?.array;
    try std.testing.expect(nodes_arr.items.len >= 1);
    const first_qid = nodes_arr.items[0].object.get("qid").?.string;

    // 4. Node inspector returns node + provenance
    const insp_url = try std.fmt.allocPrint(arena, "/api/node?qid={s}", .{first_qid});
    const node_resp = try handleHttpRequest(arena, &state, "GET", insp_url, "");
    try std.testing.expectEqual(@as(u16, 200), node_resp.status_code);

    // 5. Retrieval lab returns rendered prompt and context
    const retr_resp = try handleHttpRequest(
        arena,
        &state,
        "POST",
        "/api/retrieve",
        "{\"query\":\"Which Zig version do we use?\",\"scope\":{\"projectId\":\"repo:quipu\"},\"budgetTokens\":1200,\"options\":{\"includeDebug\":true,\"includeEvidence\":true}}",
    );
    try std.testing.expectEqual(@as(u16, 200), retr_resp.status_code);
    try std.testing.expect(std.mem.indexOf(u8, retr_resp.body, "Zig 0.16") != null);

    const mem_items = mem_val.object.get("items").?.array;
    const fact_or_msg_qid = mem_items.items[0].object.get("qid").?.string;

    // 6. Sessions, annotated transcript, why-missed diagnostic, inline curation, belief timeline, and neighbors
    const sess_resp = try handleHttpRequest(arena, &state, "GET", "/api/sessions?projectId=repo%3Aquipu", "");
    try std.testing.expectEqual(@as(u16, 200), sess_resp.status_code);
    const tr_resp = try handleHttpRequest(arena, &state, "GET", "/api/session-transcript?sessionId=sess_01", "");
    try std.testing.expectEqual(@as(u16, 200), tr_resp.status_code);
    try std.testing.expect(std.mem.indexOf(u8, tr_resp.body, "Zig 0.16") != null);

    const why_body = try std.fmt.allocPrint(
        arena,
        "{{\"query\":\"Which Zig version do we use?\",\"targetQid\":\"{s}\",\"scope\":{{\"projectId\":\"repo:other\"}}}}",
        .{fact_or_msg_qid},
    );
    const why_resp = try handleHttpRequest(arena, &state, "POST", "/api/why-missed", why_body);
    try std.testing.expectEqual(@as(u16, 200), why_resp.status_code);
    try std.testing.expect(std.mem.indexOf(u8, why_resp.body, "\"scope_mismatch\"") != null);

    const pin_resp = try handleHttpRequest(
        arena,
        &state,
        "POST",
        "/api/curate",
        "{\"action\":\"pin_core\",\"text\":\"Always run just test before committing.\",\"scope\":{\"projectId\":\"repo:quipu\"}}",
    );
    try std.testing.expectEqual(@as(u16, 200), pin_resp.status_code);

    const neigh_url = try std.fmt.allocPrint(arena, "/api/neighbors?qid={s}", .{first_qid});
    const neigh_resp = try handleHttpRequest(arena, &state, "GET", neigh_url, "");
    try std.testing.expectEqual(@as(u16, 200), neigh_resp.status_code);

    const llm_get_resp = try handleHttpRequest(arena, &state, "GET", "/api/llm-config", "");
    try std.testing.expectEqual(@as(u16, 200), llm_get_resp.status_code);
    const llm_set_resp = try handleHttpRequest(
        arena,
        &state,
        "POST",
        "/api/llm-config",
        "{\"provider\":\"openrouter\",\"model\":\"anthropic/claude-sonnet-4.5\"}",
    );
    try std.testing.expectEqual(@as(u16, 200), llm_set_resp.status_code);
    try std.testing.expect(std.mem.indexOf(u8, llm_set_resp.body, "\"anthropic/claude-sonnet-4.5\"") != null);

    // 7. Verify returns status ok after inline curation
    const ver_resp = try handleHttpRequest(arena, &state, "GET", "/api/verify", "");
    try std.testing.expectEqual(@as(u16, 200), ver_resp.status_code);
    try std.testing.expect(std.mem.indexOf(u8, ver_resp.body, "\"status\":\"ok\"") != null);

    // 8. Read-only mode blocks mutations while still allowing forget-preview & why-missed!
    state.read_only = true;
    const blocked_rem = try handleHttpRequest(arena, &state, "POST", "/api/remember", "{}");
    try std.testing.expectEqual(@as(u16, 403), blocked_rem.status_code);
    const blocked_cur = try handleHttpRequest(arena, &state, "POST", "/api/curate", "{\"action\":\"correct\",\"text\":\"x\"}");
    try std.testing.expectEqual(@as(u16, 403), blocked_cur.status_code);
    const blocked_llm = try handleHttpRequest(arena, &state, "POST", "/api/llm-config", "{\"provider\":\"openai\",\"model\":\"gpt-4o\"}");
    try std.testing.expectEqual(@as(u16, 403), blocked_llm.status_code);

    const preview_body = try std.fmt.allocPrint(arena, "{{\"selector\":{{\"qids\":[\"{s}\"]}}}}", .{first_qid});
    const preview_resp = try handleHttpRequest(arena, &state, "POST", "/api/forget-preview", preview_body);
    try std.testing.expectEqual(@as(u16, 200), preview_resp.status_code);

    // 9. Frontier HTTP routes: /api/sleep, /api/preflight, /api/zoom, /api/branches (read-write & read-only guards)
    const ro_preflight = try handleHttpRequest(
        arena,
        &state,
        "POST",
        "/api/preflight",
        "{\"scope\":{\"projectId\":\"repo:quipu\"},\"intent\":\"run tests\",\"command\":\"just test\"}",
    );
    try std.testing.expectEqual(@as(u16, 200), ro_preflight.status_code);
    try std.testing.expect(std.mem.indexOf(u8, ro_preflight.body, "\"status\":") != null);

    const ro_zoom_url = try std.fmt.allocPrint(arena, "/api/zoom?qid={s}&depth=1", .{fact_or_msg_qid});
    const ro_zoom = try handleHttpRequest(arena, &state, "GET", ro_zoom_url, "");
    try std.testing.expectEqual(@as(u16, 200), ro_zoom.status_code);
    try std.testing.expect(std.mem.indexOf(u8, ro_zoom.body, "\"root\":") != null);

    const ro_branch_create = try handleHttpRequest(arena, &state, "POST", "/api/branches", "{\"action\":\"create\",\"name\":\"ro-test\"}");
    try std.testing.expectEqual(@as(u16, 403), ro_branch_create.status_code);
    const ro_metathink = try handleHttpRequest(arena, &state, "POST", "/api/metathink", "{}");
    try std.testing.expectEqual(@as(u16, 403), ro_metathink.status_code);

    try std.testing.expect(std.mem.indexOf(u8, html_resp.body, "btnRunMetathink") != null);
    try std.testing.expect(std.mem.indexOf(u8, html_resp.body, "Lines of Thought") != null);
    try std.testing.expect(std.mem.indexOf(u8, html_resp.body, "pill-suspect") != null);
    try std.testing.expect(std.mem.indexOf(u8, html_resp.body, "pill-qualified") != null);

    state.read_only = false;
    // Seed a suspect world-drift fact, a misattributed assistant preference, and a near-promotion hypothesis.
    try adapter_state.adapter().putNode(.{
        .qid = "q_fact_drift_ui",
        .label = "Fact",
        .properties_json = "{\"kind\":\"fact\",\"state\":\"suspect\",\"slotKey\":\"project.ci_runner\",\"text\":\"CI uses macos-13 runners.\",\"driftReason\":\"Workflow file updated to macos-15\",\"projectId\":\"repo:quipu\",\"deleted\":false}",
    });
    try adapter_state.adapter().putNode(.{
        .qid = "q_msg_asst_ui",
        .label = "Message",
        .properties_json = "{\"role\":\"assistant\",\"content\":\"You could configure Helix as your default editor.\",\"projectId\":\"repo:quipu\",\"deleted\":false}",
    });
    try adapter_state.adapter().putNode(.{
        .qid = "q_pref_asst_ui",
        .label = "Preference",
        .properties_json = "{\"kind\":\"preference\",\"state\":\"current\",\"slotKey\":\"user.editor\",\"text\":\"User uses Helix as default editor.\",\"confidence\":0.90,\"evidenceQid\":\"q_msg_asst_ui\",\"projectId\":\"repo:quipu\",\"deleted\":false}",
    });
    try adapter_state.adapter().putEdge(.{
        .qid = "q_e_asst_ui",
        .from_qid = "q_pref_asst_ui",
        .to_qid = "q_msg_asst_ui",
        .edge_type = "EVIDENCED_BY",
        .properties_json = "{}",
    });
    try adapter_state.adapter().putNode(.{
        .qid = "q_hyp_open_ui",
        .label = "Hypothesis",
        .properties_json = "{\"kind\":\"hypothesis\",\"state\":\"current\",\"hypothesisState\":\"open\",\"text\":\"Batching WAL fsync intervals under 8ms removes p99 jitter\",\"supportCount\":2,\"contrastCount\":0,\"wakeTriggers\":[\"wal_jitter\"],\"evidenceQids\":[\"q_msg_asst_ui\"],\"projectId\":\"repo:quipu\",\"deleted\":false}",
    });
    try adapter_state.adapter().putEdge(.{
        .qid = "q_e_hyp_ui",
        .from_qid = "q_hyp_open_ui",
        .to_qid = "q_msg_asst_ui",
        .edge_type = "EVIDENCED_BY",
        .properties_json = "{}",
    });

    const mt_resp = try handleHttpRequest(
        arena,
        &state,
        "POST",
        "/api/metathink",
        "{\"scope\":{\"projectId\":\"repo:quipu\"},\"mode\":\"deterministic\",\"limit\":20}",
    );
    try std.testing.expectEqual(@as(u16, 200), mt_resp.status_code);
    try std.testing.expect(std.mem.indexOf(u8, mt_resp.body, "\"factsQualified\":1") != null);
    try std.testing.expect(std.mem.indexOf(u8, mt_resp.body, "\"inquiriesWritten\":1") != null);
    try std.testing.expect(std.mem.indexOf(u8, mt_resp.body, "\"q_inq_") != null);

    const inq_mem_resp = try handleHttpRequest(arena, &state, "GET", "/api/memories?projectId=repo%3Aquipu&category=inquiries", "");
    try std.testing.expectEqual(@as(u16, 200), inq_mem_resp.status_code);
    try std.testing.expect(std.mem.indexOf(u8, inq_mem_resp.body, "\"label\":\"Inquiry\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, inq_mem_resp.body, "\"suggestedQueries\":") != null);

    const suspect_mem_resp = try handleHttpRequest(arena, &state, "GET", "/api/memories?projectId=repo%3Aquipu&state=suspect", "");
    try std.testing.expectEqual(@as(u16, 200), suspect_mem_resp.status_code);
    try std.testing.expect(std.mem.indexOf(u8, suspect_mem_resp.body, "\"q_fact_drift_ui\"") != null);

    const all_mem_after_mt = try handleHttpRequest(arena, &state, "GET", "/api/memories?projectId=repo%3Aquipu", "");
    try std.testing.expectEqual(@as(u16, 200), all_mem_after_mt.status_code);
    try std.testing.expect(std.mem.indexOf(u8, all_mem_after_mt.body, "\"metathinkAudit\":\"scope_qualified\"") != null);
    const sleep_resp = try handleHttpRequest(
        arena,
        &state,
        "POST",
        "/api/sleep",
        "{\"scope\":{\"projectId\":\"repo:quipu\"},\"mode\":\"deterministic\",\"waves\":2}",
    );
    try std.testing.expectEqual(@as(u16, 200), sleep_resp.status_code);
    try std.testing.expect(std.mem.indexOf(u8, sleep_resp.body, "\"status\":\"completed\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, sleep_resp.body, "\"rumination\":") != null);

    const br_create = try handleHttpRequest(
        arena,
        &state,
        "POST",
        "/api/branches",
        "{\"action\":\"create\",\"name\":\"exp-branch\",\"note\":\"testing speculative fork\"}",
    );
    try std.testing.expectEqual(@as(u16, 200), br_create.status_code);
    try std.testing.expect(std.mem.indexOf(u8, br_create.body, "\"branchId\":\"br_1\"") != null);

    const br_list = try handleHttpRequest(arena, &state, "GET", "/api/branches", "");
    try std.testing.expectEqual(@as(u16, 200), br_list.status_code);
    try std.testing.expect(std.mem.indexOf(u8, br_list.body, "\"exp-branch\"") != null);

    const br_diff = try handleHttpRequest(arena, &state, "POST", "/api/branches", "{\"action\":\"diff\",\"branchId\":\"br_1\"}");
    try std.testing.expectEqual(@as(u16, 200), br_diff.status_code);
    try std.testing.expect(std.mem.indexOf(u8, br_diff.body, "\"nodesAdded\":0") != null);

    const br_abort = try handleHttpRequest(
        arena,
        &state,
        "POST",
        "/api/branches",
        "{\"action\":\"abort\",\"branchId\":\"br_1\",\"distillFailure\":true,\"scope\":{\"projectId\":\"repo:quipu\"},\"hypothesis\":\"Zero-lock mmap write path\",\"rejectionReason\":\"Triggered SIGBUS on page truncate\"}",
    );
    try std.testing.expectEqual(@as(u16, 200), br_abort.status_code);
    try std.testing.expect(std.mem.indexOf(u8, br_abort.body, "\"status\":\"aborted\"") != null);
}
