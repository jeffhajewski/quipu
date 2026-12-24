//! Local multi-client daemon over a Unix domain socket (and optional localhost
//! HTTP endpoint), with transparent client auto-proxying.
//!
//! `LatticeDB` locks a database file to one OS process, and `Runtime` executes
//! storage reads and writes on a single owner thread while background model
//! calls run concurrently. This module accepts multiple concurrent persistent
//! and one-shot client connections (SDKs, MCP adapters, CLI commands, proxy,
//! dashboard) and serializes their JSON-RPC requests onto the `Runtime` owner
//! thread so concurrent local processes share one live store without hitting
//! `error.DatabaseLocked`.
const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const in_memory_storage = @import("in_memory_storage.zig");
const jobs = @import("jobs.zig");
const lattice_storage = if (build_options.enable_lattice) @import("lattice_storage.zig") else struct {};
const protocol = @import("protocol.zig");
const runtime_mod = @import("runtime.zig");
const schema = @import("schema.zig");
const streams = @import("streams.zig");

const Value = std.json.Value;

/// Conservative portable limit below macOS/BSD 104-byte `sun_path` (103 chars + NUL)
/// and Linux 108-byte `sun_path`.
pub const max_socket_path_bytes: usize = 100;
pub const max_request_line_bytes: usize = 1024 * 1024;
pub const max_response_line_bytes: usize = 16 * 1024 * 1024;
pub const default_worker_interval_ms: u32 = 2_000;

pub const oversized_request = "{\"jsonrpc\":\"2.0\",\"id\":null,\"method\":\"system.invalid\",\"params\":{}}";

pub const ServeOptions = struct {
    socket_path: ?[]const u8 = null,
    /// When true (`quipu serve`), failure to bind `socket_path` is fatal.
    /// When false (`quipu serve-stdio`), socket sharing is best-effort.
    socket_required: bool = false,
    http_address: ?std.Io.net.IpAddress = null,
    http_port_out: ?*std.atomic.Value(u16) = null,
    enable_stdio: bool = false,
    /// Idle fallback interval between background worker sweeps when background
    /// workers are enabled. Stream commits and write RPCs wake workers
    /// immediately without waiting for this interval.
    worker_interval_ms: u32 = default_worker_interval_ms,
};

/// Resolves the Unix domain socket path for a store:
/// 1. Explicit `--socket PATH`
/// 2. `QUIPU_SOCKET_PATH` environment variable
/// 3. `<abs_db_path>.sock` when `<= 100` bytes, falling back deterministically
///    to `/tmp/quipu-<16-hex-wyhash>.sock` for deep directory paths.
pub fn resolveSocketPath(
    allocator: std.mem.Allocator,
    io: std.Io,
    explicit_path: ?[]const u8,
    env_path: ?[]const u8,
    db_path: ?[]const u8,
) !?[]u8 {
    if (nonEmpty(explicit_path)) |path| {
        if (path.len > max_socket_path_bytes) return error.NameTooLong;
        return try allocator.dupe(u8, path);
    }
    if (nonEmpty(env_path)) |path| {
        if (path.len > max_socket_path_bytes) return error.NameTooLong;
        return try allocator.dupe(u8, path);
    }
    const raw_db = nonEmpty(db_path) orelse return null;
    if (!std.Io.net.has_unix_sockets) return null;

    const abs_db = if (std.fs.path.isAbsolute(raw_db))
        try allocator.dupe(u8, raw_db)
    else blk: {
        const cwd_z = std.Io.Dir.cwd().realPathFileAlloc(io, ".", allocator) catch {
            if (raw_db.len + 5 <= max_socket_path_bytes) {
                return try std.fmt.allocPrint(allocator, "{s}.sock", .{raw_db});
            }
            return try std.fmt.allocPrint(allocator, "/tmp/quipu-{x:0>16}.sock", .{std.hash.Wyhash.hash(0, raw_db)});
        };
        defer allocator.free(cwd_z);
        break :blk try std.fs.path.resolve(allocator, &.{ cwd_z, raw_db });
    };
    defer allocator.free(abs_db);

    if (abs_db.len + 5 <= max_socket_path_bytes) {
        return try std.fmt.allocPrint(allocator, "{s}.sock", .{abs_db});
    }
    return try std.fmt.allocPrint(allocator, "/tmp/quipu-{x:0>16}.sock", .{std.hash.Wyhash.hash(0, abs_db)});
}

/// Parses `--http [HOST:]PORT` (bare `7336` or `:7336` binds `127.0.0.1:7336`).
pub fn parseHttpAddress(raw: []const u8) !std.Io.net.IpAddress {
    const text = std.mem.trim(u8, raw, " \t\r\n");
    if (text.len == 0) return error.InvalidAddress;
    if (text[0] == ':') {
        const port = std.fmt.parseInt(u16, text[1..], 10) catch return error.InvalidPort;
        return .{ .ip4 = .loopback(port) };
    }
    var digits_only = true;
    for (text) |ch| {
        if (!std.ascii.isDigit(ch)) {
            digits_only = false;
            break;
        }
    }
    if (digits_only) {
        const port = std.fmt.parseInt(u16, text, 10) catch return error.InvalidPort;
        return .{ .ip4 = .loopback(port) };
    }
    return std.Io.net.IpAddress.parseLiteral(text);
}

pub fn ensureParentDir(io: std.Io, path: []const u8) !void {
    const parent = std.fs.path.dirname(path) orelse return;
    if (parent.len == 0) return;
    if (std.fs.path.isAbsolute(parent)) {
        var existing = std.Io.Dir.openDirAbsolute(io, parent, .{}) catch |err| switch (err) {
            error.FileNotFound => {
                if (std.mem.eql(u8, parent, std.fs.path.sep_str)) return;
                var root = try std.Io.Dir.openDirAbsolute(io, std.fs.path.sep_str, .{});
                defer root.close(io);
                const relative = std.mem.trimStart(u8, parent, std.fs.path.sep_str);
                try root.createDirPath(io, relative);
                return;
            },
            else => return err,
        };
        existing.close(io);
        return;
    }
    try std.Io.Dir.cwd().createDirPath(io, parent);
}

/// Probes whether a live Quipu daemon answers `system.health` on `socket_path`.
pub fn isDaemonAlive(allocator: std.mem.Allocator, io: std.Io, socket_path: []const u8) bool {
    const response = sendOneRequest(
        allocator,
        io,
        socket_path,
        "{\"jsonrpc\":\"2.0\",\"id\":\"quipu_probe\",\"method\":\"system.health\",\"params\":{}}",
    ) catch return false;
    defer allocator.free(response);
    return std.mem.indexOf(u8, response, "\"jsonrpc\":\"2.0\"") != null and
        std.mem.indexOf(u8, response, "\"result\"") != null;
}

/// Waits briefly for a peer process that just locked the database to finish
/// binding `socket_path`.
pub fn waitForDaemon(allocator: std.mem.Allocator, io: std.Io, socket_path: []const u8, timeout_ms: u64) bool {
    var elapsed: u64 = 0;
    const step_ms: u64 = 50;
    while (true) {
        if (isDaemonAlive(allocator, io, socket_path)) return true;
        if (elapsed >= timeout_ms) return false;
        _ = io.sleep(std.Io.Duration.fromMilliseconds(@intCast(@min(step_ms, timeout_ms - elapsed))), .awake) catch {};
        elapsed += step_ms;
    }
}

/// Sends a single JSON-RPC request over `socket_path` and returns the trimmed
/// response line owned by `allocator`.
pub fn sendOneRequest(
    allocator: std.mem.Allocator,
    io: std.Io,
    socket_path: []const u8,
    request: []const u8,
) ![]u8 {
    const stream = try connectUnixStream(io, socket_path);
    defer stream.close(io);

    var framed = try frameSingleLine(allocator, request);
    defer framed.deinit(allocator);

    var write_buf: [4096]u8 = undefined;
    var read_buf: [4096]u8 = undefined;
    var writer = stream.writer(io, &write_buf);
    var reader = stream.reader(io, &read_buf);

    try writer.interface.print("{s}\n", .{framed.slice});
    try writer.interface.flush();

    switch (readNdjsonLine(allocator, &reader.interface, max_response_line_bytes)) {
        .line => |line| return line,
        .oversized => return error.ResponseTooLarge,
        .eof => return error.EndOfStream,
        .failed => |err| return err,
    }
}

/// Asks a running daemon on `socket_path` to shut down cleanly.
pub fn requestShutdown(allocator: std.mem.Allocator, io: std.Io, socket_path: []const u8) ![]u8 {
    return sendOneRequest(
        allocator,
        io,
        socket_path,
        "{\"jsonrpc\":\"2.0\",\"id\":\"cli_stop\",\"method\":\"system.shutdown\",\"params\":{}}",
    );
}

/// Proxies an entire `serve-stdio` session (stdin NDJSON -> Unix socket -> stdout)
/// over one persistent socket connection to a running daemon.
pub fn proxyStdio(
    io: std.Io,
    allocator: std.mem.Allocator,
    socket_path: []const u8,
    stdout: *std.Io.Writer,
) !void {
    var stream = try connectUnixStream(io, socket_path);
    defer stream.close(io);

    var stdin_buffer: [4096]u8 = undefined;
    var stdin_reader: std.Io.File.Reader = .init(.stdin(), io, &stdin_buffer);

    while (true) {
        switch (readNdjsonLine(allocator, &stdin_reader.interface, max_request_line_bytes)) {
            .line => |line| {
                defer allocator.free(line);
                const response = sendOverStreamOrReconnect(allocator, io, &stream, socket_path, line) catch |err| return err;
                defer allocator.free(response);
                try stdout.print("{s}\n", .{response});
                try stdout.flush();
            },
            .oversized => {
                const response = sendOverStreamOrReconnect(allocator, io, &stream, socket_path, oversized_request) catch |err| return err;
                defer allocator.free(response);
                try stdout.print("{s}\n", .{response});
                try stdout.flush();
                return;
            },
            .eof => return,
            .failed => |err| return err,
        }
    }
}

fn sendOverStreamOrReconnect(
    allocator: std.mem.Allocator,
    io: std.Io,
    stream: *std.Io.net.Stream,
    socket_path: []const u8,
    line: []const u8,
) ![]u8 {
    if (exchangeOnStream(allocator, io, stream.*, line)) |response| {
        return response;
    } else |_| {
        stream.close(io);
        stream.* = try connectUnixStream(io, socket_path);
        return exchangeOnStream(allocator, io, stream.*, line);
    }
}

fn exchangeOnStream(
    allocator: std.mem.Allocator,
    io: std.Io,
    stream: std.Io.net.Stream,
    line: []const u8,
) ![]u8 {
    var write_buf: [4096]u8 = undefined;
    var read_buf: [4096]u8 = undefined;
    var writer = stream.writer(io, &write_buf);
    var reader = stream.reader(io, &read_buf);
    try writer.interface.print("{s}\n", .{line});
    try writer.interface.flush();
    return switch (readNdjsonLine(allocator, &reader.interface, max_response_line_bytes)) {
        .line => |resp| resp,
        .oversized => error.ResponseTooLarge,
        .eof => error.EndOfStream,
        .failed => |err| err,
    };
}

const LineReadResult = union(enum) {
    line: []u8,
    oversized,
    eof,
    failed: anyerror,
};

pub fn readNdjsonLine(allocator: std.mem.Allocator, reader: *std.Io.Reader, limit_bytes: usize) LineReadResult {
    while (true) {
        var line_writer: std.Io.Writer.Allocating = .init(allocator);
        defer line_writer.deinit();
        _ = reader.streamDelimiterLimit(&line_writer.writer, '\n', .limited(limit_bytes)) catch |err| switch (err) {
            error.StreamTooLong => return .oversized,
            else => |e| return .{ .failed = e },
        };
        const saw_delimiter = blk: {
            const next = reader.peekByte() catch |err| switch (err) {
                error.EndOfStream => break :blk false,
                else => |e| return .{ .failed = e },
            };
            if (next != '\n') break :blk false;
            _ = reader.takeByte() catch |err| return .{ .failed = err };
            break :blk true;
        };
        const raw = line_writer.written();
        if (raw.len == 0 and !saw_delimiter) return .eof;
        const trimmed = std.mem.trim(u8, raw, " \t\r");
        if (trimmed.len == 0) continue;
        return .{ .line = allocator.dupe(u8, trimmed) catch |err| return .{ .failed = err } };
    }
}

const PendingCall = struct {
    request: []const u8,
    allow_shutdown: bool = false,
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done: bool = false,
    response: ?[]u8 = null,
    err: ?anyerror = null,
};

const DaemonEvent = union(enum) {
    stdio_line: []u8,
    stdio_oversized,
    stdio_eof,
    stdio_failed: anyerror,
    call: *PendingCall,
    work_done,
    stream_published,
    worker_tick,
};

const DaemonQueue = std.Io.Queue(DaemonEvent);

const ServeWake = struct {
    io: std.Io,
    queue: *DaemonQueue,

    fn wake(context: *anyopaque) void {
        const self: *ServeWake = @ptrCast(@alignCast(context));
        _ = self.queue.putUncancelable(self.io, &.{.work_done}, 0) catch {};
    }
};

const StreamWake = struct {
    io: std.Io,
    queue: *DaemonQueue,
    dirty: std.atomic.Value(bool) = .init(false),
    queued: std.atomic.Value(bool) = .init(false),

    fn onPublish(context: *anyopaque, stream: []const u8, _: u64) void {
        if (!isWorkerStream(stream)) return;
        const self: *StreamWake = @ptrCast(@alignCast(context));
        self.dirty.store(true, .release);
        if (!self.queued.swap(true, .acq_rel)) {
            _ = self.queue.putUncancelable(self.io, &.{.stream_published}, 0) catch {
                self.queued.store(false, .release);
            };
        }
    }
};

fn isWorkerStream(stream: []const u8) bool {
    for (streams.worker_streams) |spec| {
        if (std.mem.eql(u8, stream, spec.name)) return true;
    }
    return false;
}

const WorkerTickerContext = struct {
    io: std.Io,
    queue: *DaemonQueue,
    stop_event: *std.Io.Event,
    stopping: *std.atomic.Value(bool),
    tick_queued: std.atomic.Value(bool) = .init(false),
    interval_ms: u32,
};

fn workerTickerLoop(ctx: *WorkerTickerContext) void {
    const interval_ms: i64 = @intCast(@max(ctx.interval_ms, 1));
    while (!ctx.stopping.load(.acquire)) {
        ctx.stop_event.waitTimeout(ctx.io, .{
            .duration = .{
                .clock = .awake,
                .raw = .fromMilliseconds(interval_ms),
            },
        }) catch |err| switch (err) {
            error.Timeout => {
                if (ctx.stopping.load(.acquire)) return;
                if (!ctx.tick_queued.swap(true, .acq_rel)) {
                    _ = ctx.queue.putUncancelable(ctx.io, &.{.worker_tick}, 0) catch return;
                }
                continue;
            },
            error.Canceled => return,
        };
        return;
    }
}

const ClientRegistry = struct {
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    next_id: usize = 1,
    active_workers: usize = 0,
    handles: std.AutoHashMapUnmanaged(usize, std.Io.net.Socket.Handle) = .empty,

    fn deinit(self: *ClientRegistry, allocator: std.mem.Allocator) void {
        self.handles.deinit(allocator);
    }

    fn register(
        self: *ClientRegistry,
        io: std.Io,
        allocator: std.mem.Allocator,
        handle: std.Io.net.Socket.Handle,
    ) !usize {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const id = self.next_id;
        self.next_id += 1;
        try self.handles.put(allocator, id, handle);
        self.active_workers += 1;
        return id;
    }

    fn unregister(
        self: *ClientRegistry,
        io: std.Io,
        id: usize,
    ) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        _ = self.handles.remove(id);
        self.active_workers -= 1;
        if (self.active_workers == 0) {
            self.cond.broadcast(io);
        }
    }

    fn shutdownAllAndWait(self: *ClientRegistry, io: std.Io) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        var it = self.handles.valueIterator();
        while (it.next()) |handle_ptr| {
            shutdownSocketHandle(io, handle_ptr.*);
        }
        while (self.active_workers > 0) {
            self.cond.waitUncancelable(io, &self.mutex);
        }
    }
};

const ListenerContext = struct {
    io: std.Io,
    allocator: std.mem.Allocator,
    queue: *DaemonQueue,
    registry: *ClientRegistry,
    stopping: *std.atomic.Value(bool),
    server: *std.Io.net.Server,
    is_http: bool,
};

const ClientWorkerArgs = struct {
    io: std.Io,
    allocator: std.mem.Allocator,
    queue: *DaemonQueue,
    registry: *ClientRegistry,
    stopping: *std.atomic.Value(bool),
    stream: std.Io.net.Stream,
    reg_id: usize,
    is_http: bool,
};

/// Serves JSON-RPC requests on a single `Runtime` owner thread across Unix
/// domain socket clients, an optional localhost HTTP listener, and/or `stdio`,
/// draining background extraction/consolidation/summary/pattern batches between
/// requests when `runtime.backgroundEnabled()` is true.
pub fn serve(
    io: std.Io,
    allocator: std.mem.Allocator,
    runtime: *runtime_mod.Runtime,
    stdout: ?*std.Io.Writer,
    options: ServeOptions,
) !void {
    // Fast single-threaded path for pure in-memory stdio with background off.
    if (options.enable_stdio and options.socket_path == null and options.http_address == null and !runtime.backgroundEnabled()) {
        return serveInlineStdio(io, allocator, runtime, stdout orelse return error.InvalidArgs);
    }

    var unix_server: ?std.Io.net.Server = null;
    var bound_socket_path: ?[]const u8 = null;
    if (options.socket_path) |path| {
        if (listenUnixServer(allocator, io, path)) |srv| {
            unix_server = srv;
            bound_socket_path = path;
        } else |err| {
            if (options.socket_required) return err;
        }
    }
    errdefer {
        if (unix_server) |*srv| srv.deinit(io);
        if (bound_socket_path) |path| unlinkSocketFile(io, path);
    }

    var http_server: ?std.Io.net.Server = null;
    if (options.http_address) |addr| {
        http_server = try addr.listen(io, .{ .reuse_address = true });
        if (options.http_port_out) |port_out| {
            port_out.store(http_server.?.socket.address.getPort(), .release);
        }
    }
    errdefer if (http_server) |*srv| srv.deinit(io);

    if (!options.enable_stdio and unix_server == null and http_server == null) {
        return error.NoListenersConfigured;
    }

    var queue_buffer: [64]DaemonEvent = undefined;
    var queue: DaemonQueue = .init(&queue_buffer);
    var stopping: std.atomic.Value(bool) = .init(false);
    var registry = ClientRegistry{};
    defer registry.deinit(allocator);

    var unix_ctx: ListenerContext = undefined;
    var unix_thread: ?std.Thread = null;
    if (unix_server != null) {
        unix_ctx = .{
            .io = io,
            .allocator = allocator,
            .queue = &queue,
            .registry = &registry,
            .stopping = &stopping,
            .server = &unix_server.?,
            .is_http = false,
        };
        unix_thread = try std.Thread.spawn(.{}, acceptLoop, .{&unix_ctx});
    }

    var http_ctx: ListenerContext = undefined;
    var http_thread: ?std.Thread = null;
    if (http_server != null) {
        http_ctx = .{
            .io = io,
            .allocator = allocator,
            .queue = &queue,
            .registry = &registry,
            .stopping = &stopping,
            .server = &http_server.?,
            .is_http = true,
        };
        http_thread = std.Thread.spawn(.{}, acceptLoop, .{&http_ctx}) catch |err| {
            stopping.store(true, .release);
            queue.close(io);
            if (bound_socket_path) |path| wakeUnixAccept(io, path);
            if (unix_thread) |t| t.join();
            registry.shutdownAllAndWait(io);
            return err;
        };
    }

    var stdio_future = if (options.enable_stdio)
        io.concurrent(readStdioLines, .{ io, allocator, &queue }) catch null
    else
        null;
    if (options.enable_stdio and stdio_future == null and unix_server == null and http_server == null) {
        return serveInlineStdio(io, allocator, runtime, stdout.?);
    }

    var wake = ServeWake{ .io = io, .queue = &queue };
    var stream_wake = StreamWake{ .io = io, .queue = &queue };
    var stop_event: std.Io.Event = .unset;
    var ticker_ctx = WorkerTickerContext{
        .io = io,
        .queue = &queue,
        .stop_event = &stop_event,
        .stopping = &stopping,
        .interval_ms = if (options.worker_interval_ms == 0) default_worker_interval_ms else options.worker_interval_ms,
    };
    var ticker_thread: ?std.Thread = null;
    if (runtime.backgroundEnabled()) {
        runtime.background_notify = .{ .context = &wake, .wake = ServeWake.wake };
        runtime.store.setStreamNotify(.{ .context = &stream_wake, .on_publish = StreamWake.onPublish });
        ticker_thread = std.Thread.spawn(.{}, workerTickerLoop, .{&ticker_ctx}) catch null;
    }

    defer {
        if (runtime.backgroundEnabled()) {
            runtime.store.setStreamNotify(null);
            runtime.cancelBackgroundWork();
            runtime.background_notify = null;
        }
        stopping.store(true, .release);
        stop_event.set(io);
        queue.close(io);
        drainClosedQueue(io, allocator, &queue);

        if (ticker_thread) |t| t.join();
        if (stdio_future) |*future| {
            future.cancel(io);
        }
        if (bound_socket_path) |path| {
            wakeUnixAccept(io, path);
        }
        if (http_server) |*srv| {
            if (srv.socket.address.connect(io, .{ .mode = .stream })) |wake_stream| {
                wake_stream.close(io);
            } else |_| {}
        }
        if (unix_thread) |t| t.join();
        if (http_thread) |t| t.join();

        if (bound_socket_path) |path| unlinkSocketFile(io, path);
        if (unix_server) |*srv| srv.deinit(io);
        if (http_server) |*srv| srv.deinit(io);

        registry.shutdownAllAndWait(io);
        drainClosedQueue(io, allocator, &queue);
    }

    if (runtime.backgroundEnabled()) {
        advanceBackground(io, allocator, runtime, true, true);
    }

    while (true) {
        const event = queue.getOne(io) catch return;
        var check_streams = false;
        var force_dirty = false;
        switch (event) {
            .stdio_line => |line| {
                defer allocator.free(line);
                if (stdout) |out| {
                    try respondToStdio(allocator, runtime, out, line);
                }
                const saw_stream = stream_wake.dirty.swap(false, .acq_rel);
                check_streams = saw_stream;
                force_dirty = saw_stream;
            },
            .stdio_oversized => {
                if (stdout) |out| {
                    try respondToStdio(allocator, runtime, out, oversized_request);
                }
                return;
            },
            .stdio_eof => return,
            .stdio_failed => |err| return err,
            .call => |call| {
                const should_stop = handlePendingCall(io, allocator, runtime, call);
                if (should_stop) return;
                const saw_stream = stream_wake.dirty.swap(false, .acq_rel);
                check_streams = saw_stream;
                force_dirty = saw_stream;
            },
            .work_done => {
                check_streams = stream_wake.dirty.swap(false, .acq_rel);
            },
            .stream_published => {
                stream_wake.queued.store(false, .release);
                _ = stream_wake.dirty.swap(false, .acq_rel);
                check_streams = true;
                force_dirty = true;
            },
            .worker_tick => {
                ticker_ctx.tick_queued.store(false, .release);
                _ = stream_wake.dirty.swap(false, .acq_rel);
                check_streams = true;
                force_dirty = true;
            },
        }
        if (runtime.backgroundEnabled()) {
            advanceBackground(io, allocator, runtime, check_streams, force_dirty);
        }
    }
}

fn serveInlineStdio(
    io: std.Io,
    allocator: std.mem.Allocator,
    runtime: *runtime_mod.Runtime,
    stdout: *std.Io.Writer,
) !void {
    var stdin_buffer: [4096]u8 = undefined;
    var stdin_reader: std.Io.File.Reader = .init(.stdin(), io, &stdin_buffer);
    while (true) {
        switch (readNdjsonLine(allocator, &stdin_reader.interface, max_request_line_bytes)) {
            .line => |line| {
                defer allocator.free(line);
                try respondToStdio(allocator, runtime, stdout, line);
            },
            .oversized => return respondToStdio(allocator, runtime, stdout, oversized_request),
            .eof => return,
            .failed => |err| return err,
        }
    }
}

fn readStdioLines(io: std.Io, allocator: std.mem.Allocator, queue: *DaemonQueue) void {
    var stdin_buffer: [4096]u8 = undefined;
    var stdin_reader: std.Io.File.Reader = .init(.stdin(), io, &stdin_buffer);
    while (true) {
        const event: DaemonEvent = switch (readNdjsonLine(allocator, &stdin_reader.interface, max_request_line_bytes)) {
            .line => |line| .{ .stdio_line = line },
            .oversized => .stdio_oversized,
            .eof => .stdio_eof,
            .failed => |err| .{ .stdio_failed = err },
        };
        queue.putOne(io, event) catch {
            if (event == .stdio_line) allocator.free(event.stdio_line);
            return;
        };
        if (event != .stdio_line) return;
    }
}

fn respondToStdio(
    allocator: std.mem.Allocator,
    runtime: *runtime_mod.Runtime,
    stdout: *std.Io.Writer,
    request: []const u8,
) !void {
    const response = try runtime.dispatch(allocator, request);
    defer allocator.free(response);
    try stdout.print("{s}\n", .{response});
    try stdout.flush();
}

fn handlePendingCall(
    io: std.Io,
    allocator: std.mem.Allocator,
    runtime: *runtime_mod.Runtime,
    call: *PendingCall,
) bool {
    if (call.allow_shutdown) {
        if (buildShutdownResponseIfRequested(allocator, call.request)) |shutdown_resp| {
            completePendingCall(io, call, shutdown_resp, null);
            return true;
        }
    }
    const response = runtime.dispatch(allocator, call.request) catch |err| {
        completePendingCall(io, call, null, err);
        return false;
    };
    completePendingCall(io, call, response, null);
    return false;
}

fn completePendingCall(io: std.Io, call: *PendingCall, response: ?[]u8, err: ?anyerror) void {
    call.mutex.lockUncancelable(io);
    defer call.mutex.unlock(io);
    call.response = response;
    call.err = err;
    call.done = true;
    call.cond.signal(io);
}

fn submitPendingCall(
    io: std.Io,
    queue: *DaemonQueue,
    request: []const u8,
    allow_shutdown: bool,
) ![]u8 {
    var call = PendingCall{
        .request = request,
        .allow_shutdown = allow_shutdown,
    };
    try queue.putOneUncancelable(io, .{ .call = &call });
    call.mutex.lockUncancelable(io);
    defer call.mutex.unlock(io);
    while (!call.done) {
        call.cond.waitUncancelable(io, &call.mutex);
    }
    if (call.err) |err| return err;
    return call.response orelse error.ServerStopping;
}

fn drainClosedQueue(io: std.Io, allocator: std.mem.Allocator, queue: *DaemonQueue) void {
    while (true) {
        var batch: [16]DaemonEvent = undefined;
        const count = queue.getUncancelable(io, &batch, 0) catch break;
        if (count == 0) break;
        for (batch[0..count]) |event| switch (event) {
            .stdio_line => |line| allocator.free(line),
            .call => |call| completePendingCall(io, call, null, error.ServerStopping),
            else => {},
        };
    }
}

fn acceptLoop(ctx: *ListenerContext) void {
    while (!ctx.stopping.load(.acquire)) {
        const stream = ctx.server.accept(ctx.io) catch {
            if (ctx.stopping.load(.acquire)) return;
            continue;
        };
        if (ctx.stopping.load(.acquire)) {
            stream.close(ctx.io);
            return;
        }
        enableNoSigpipe(stream.socket.handle);
        const reg_id = ctx.registry.register(ctx.io, ctx.allocator, stream.socket.handle) catch {
            stream.close(ctx.io);
            continue;
        };
        const worker_args = ctx.allocator.create(ClientWorkerArgs) catch {
            ctx.registry.unregister(ctx.io, reg_id);
            stream.close(ctx.io);
            continue;
        };
        worker_args.* = .{
            .io = ctx.io,
            .allocator = ctx.allocator,
            .queue = ctx.queue,
            .registry = ctx.registry,
            .stopping = ctx.stopping,
            .stream = stream,
            .reg_id = reg_id,
            .is_http = ctx.is_http,
        };
        const thread = std.Thread.spawn(.{}, clientWorkerMain, .{worker_args}) catch {
            ctx.allocator.destroy(worker_args);
            ctx.registry.unregister(ctx.io, reg_id);
            stream.close(ctx.io);
            continue;
        };
        thread.detach();
    }
}

fn clientWorkerMain(args_ptr: *ClientWorkerArgs) void {
    const args = args_ptr.*;
    args.allocator.destroy(args_ptr);
    defer {
        args.stream.close(args.io);
        args.registry.unregister(args.io, args.reg_id);
    }
    if (args.is_http) {
        serveHttpClient(args.io, args.allocator, args.queue, args.stopping, args.stream);
    } else {
        serveUnixClient(args.io, args.allocator, args.queue, args.stopping, args.stream);
    }
}

fn serveUnixClient(
    io: std.Io,
    allocator: std.mem.Allocator,
    queue: *DaemonQueue,
    stopping: *std.atomic.Value(bool),
    stream: std.Io.net.Stream,
) void {
    var read_buf: [4096]u8 = undefined;
    var write_buf: [4096]u8 = undefined;
    var reader = stream.reader(io, &read_buf);
    var writer = stream.writer(io, &write_buf);

    while (!stopping.load(.acquire)) {
        switch (readNdjsonLine(allocator, &reader.interface, max_request_line_bytes)) {
            .line => |line| {
                defer allocator.free(line);
                const response = submitPendingCall(io, queue, line, true) catch return;
                defer allocator.free(response);
                writer.interface.print("{s}\n", .{response}) catch return;
                writer.interface.flush() catch return;
            },
            .oversized => {
                const response = submitPendingCall(io, queue, oversized_request, false) catch return;
                defer allocator.free(response);
                writer.interface.print("{s}\n", .{response}) catch return;
                writer.interface.flush() catch return;
                return;
            },
            .eof, .failed => return,
        }
    }
}

fn serveHttpClient(
    io: std.Io,
    allocator: std.mem.Allocator,
    queue: *DaemonQueue,
    stopping: *std.atomic.Value(bool),
    stream: std.Io.net.Stream,
) void {
    var recv_buffer: [16 * 1024]u8 = undefined;
    var send_buffer: [4 * 1024]u8 = undefined;
    var connection_reader = stream.reader(io, &recv_buffer);
    var connection_writer = stream.writer(io, &send_buffer);
    var server = std.http.Server.init(&connection_reader.interface, &connection_writer.interface);

    while (!stopping.load(.acquire)) {
        var request = server.receiveHead() catch return;
        handleOneHttpRequest(io, allocator, queue, &request) catch return;
    }
}

fn handleOneHttpRequest(
    io: std.Io,
    allocator: std.mem.Allocator,
    queue: *DaemonQueue,
    request: *std.http.Server.Request,
) !void {
    const cors_headers = [_]std.http.Header{
        .{ .name = "content-type", .value = "application/json" },
        .{ .name = "access-control-allow-origin", .value = "*" },
        .{ .name = "access-control-allow-methods", .value = "GET, POST, OPTIONS" },
        .{ .name = "access-control-allow-headers", .value = "content-type, authorization" },
    };

    if (request.head.method == .OPTIONS) {
        try request.respond("", .{
            .status = .no_content,
            .keep_alive = false,
            .extra_headers = &cors_headers,
        });
        return error.Done;
    }

    const path = blk: {
        const target = request.head.target;
        const q = std.mem.indexOfScalar(u8, target, '?') orelse target.len;
        break :blk target[0..q];
    };

    if (request.head.method == .GET and (std.mem.eql(u8, path, "/health") or std.mem.eql(u8, path, "/status"))) {
        const response = try submitPendingCall(
            io,
            queue,
            "{\"jsonrpc\":\"2.0\",\"id\":\"http_health\",\"method\":\"system.health\",\"params\":{}}",
            false,
        );
        defer allocator.free(response);
        try request.respond(response, .{
            .status = .ok,
            .keep_alive = request.head.keep_alive,
            .extra_headers = &cors_headers,
        });
        return;
    }

    if (request.head.method == .POST and (std.mem.eql(u8, path, "/") or std.mem.eql(u8, path, "/rpc"))) {
        var body_buffer: [4096]u8 = undefined;
        const body_reader = try request.readerExpectContinue(&body_buffer);
        const body = body_reader.allocRemaining(allocator, .limited(max_request_line_bytes)) catch |err| switch (err) {
            error.StreamTooLong => {
                const response = try submitPendingCall(io, queue, oversized_request, false);
                defer allocator.free(response);
                try request.respond(response, .{
                    .status = .payload_too_large,
                    .keep_alive = false,
                    .extra_headers = &cors_headers,
                });
                return error.Done;
            },
            else => return err,
        };
        defer allocator.free(body);

        const response = try submitPendingCall(io, queue, body, true);
        defer allocator.free(response);
        try request.respond(response, .{
            .status = .ok,
            .keep_alive = request.head.keep_alive,
            .extra_headers = &cors_headers,
        });
        return;
    }

    try request.respond("{\"error\":{\"code\":\"not_found\",\"message\":\"use POST /rpc or GET /health\"}}", .{
        .status = .not_found,
        .keep_alive = false,
        .extra_headers = &cors_headers,
    });
}

fn buildShutdownResponseIfRequested(allocator: std.mem.Allocator, raw_request: []const u8) ?[]u8 {
    if (std.mem.indexOf(u8, raw_request, "system.shutdown") == null) return null;
    var parsed = std.json.parseFromSlice(Value, allocator, raw_request, .{}) catch return null;
    defer parsed.deinit();
    const obj = switch (parsed.value) {
        .object => |object| object,
        else => return null,
    };
    const jsonrpc = switch (obj.get("jsonrpc") orelse return null) {
        .string => |s| s,
        else => return null,
    };
    if (!std.mem.eql(u8, jsonrpc, "2.0")) return null;
    const method = switch (obj.get("method") orelse return null) {
        .string => |s| s,
        else => return null,
    };
    if (!std.mem.eql(u8, method, "system.shutdown")) return null;
    const id = protocol.RpcId.fromJson(obj.get("id"));

    var writer: std.Io.Writer.Allocating = .init(allocator);
    errdefer writer.deinit();
    std.json.Stringify.value(.{
        .jsonrpc = "2.0",
        .id = id,
        .result = .{ .status = "stopping" },
    }, .{}, &writer.writer) catch {
        writer.deinit();
        return null;
    };
    return writer.toOwnedSlice() catch null;
}

fn advanceBackground(
    io: std.Io,
    allocator: std.mem.Allocator,
    runtime: *runtime_mod.Runtime,
    check_streams: bool,
    force_dirty: bool,
) void {
    if (runtime.backgroundReady()) {
        _ = runtime.finishBackgroundWork(allocator) catch |err| reportBackgroundError(io, "finishing", err);
    }
    if (check_streams) {
        if (jobs.materializeDefaultStreams(allocator, runtime.store, .{})) |summaries| {
            defer allocator.free(summaries);
            for (summaries) |summary| {
                if (summary.createdCount > 0) {
                    runtime.background_dirty = true;
                }
            }
        } else |err| {
            reportBackgroundError(io, "materializing", err);
        }
    }
    if (force_dirty and !runtime.backgroundActive()) {
        runtime.background_dirty = true;
    }
    _ = runtime.startBackgroundWork(allocator) catch |err| reportBackgroundError(io, "starting", err);
}

fn reportBackgroundError(io: std.Io, step: []const u8, err: anyerror) void {
    var stderr_buffer: [256]u8 = undefined;
    var stderr_file_writer: std.Io.File.Writer = .init(.stderr(), io, &stderr_buffer);
    const stderr = &stderr_file_writer.interface;
    stderr.print("quipu: background work failed while {s} a batch: {s}\n", .{ step, @errorName(err) }) catch {};
    stderr.flush() catch {};
}

const SingleLineFrame = struct {
    slice: []const u8,
    owned: ?[]u8 = null,

    fn deinit(self: SingleLineFrame, allocator: std.mem.Allocator) void {
        if (self.owned) |buf| allocator.free(buf);
    }
};

/// RFC 8259 forbids raw unescaped `\r` and `\n` inside JSON string literals, so
/// replacing raw newlines with spaces converts any multi-line JSON payload into
/// a valid single-line NDJSON frame without re-parsing.
fn frameSingleLine(allocator: std.mem.Allocator, request: []const u8) !SingleLineFrame {
    const trimmed = std.mem.trim(u8, request, " \t\r\n");
    if (std.mem.indexOfAny(u8, trimmed, "\r\n") == null) {
        return .{ .slice = trimmed };
    }
    const copy = try allocator.dupe(u8, trimmed);
    for (copy) |*ch| {
        if (ch.* == '\r' or ch.* == '\n') ch.* = ' ';
    }
    return .{ .slice = copy, .owned = copy };
}

fn listenUnixServer(allocator: std.mem.Allocator, io: std.Io, socket_path: []const u8) !std.Io.net.Server {
    if (!std.Io.net.has_unix_sockets) return error.AddressFamilyUnsupported;
    if (socket_path.len == 0 or socket_path.len > max_socket_path_bytes) return error.NameTooLong;
    try ensureParentDir(io, socket_path);

    const ua = try std.Io.net.UnixAddress.init(socket_path);
    if (ua.listen(io, .{})) |srv| {
        enableNoSigpipe(srv.socket.handle);
        restrictSocketPermissions(socket_path);
        return srv;
    } else |err| switch (err) {
        error.AddressInUse => {
            if (isDaemonAlive(allocator, io, socket_path)) {
                return error.DaemonAlreadyRunning;
            }
            unlinkSocketFile(io, socket_path);
            const srv = try ua.listen(io, .{});
            enableNoSigpipe(srv.socket.handle);
            restrictSocketPermissions(socket_path);
            return srv;
        },
        else => return err,
    }
}

/// Connects to a Unix domain socket, mapping `ECONNREFUSED` and `ENOENT`
/// cleanly without triggering `std.posix.unexpectedErrno` stack traces on stale
/// socket files.
fn connectUnixStream(io: std.Io, socket_path: []const u8) !std.Io.net.Stream {
    if (!std.Io.net.has_unix_sockets) return error.AddressFamilyUnsupported;
    if (socket_path.len == 0 or socket_path.len > max_socket_path_bytes) return error.NameTooLong;

    if (builtin.os.tag == .windows or builtin.os.tag == .wasi) {
        const ua = try std.Io.net.UnixAddress.init(socket_path);
        return ua.connect(io);
    }

    const sock_rc = std.posix.system.socket(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0);
    switch (std.posix.errno(sock_rc)) {
        .SUCCESS => {},
        .MFILE => return error.ProcessFdQuotaExceeded,
        .NFILE => return error.SystemFdQuotaExceeded,
        .NOBUFS, .NOMEM => return error.SystemResources,
        else => return error.Unexpected,
    }
    const fd: std.posix.fd_t = @intCast(sock_rc);
    errdefer _ = std.posix.system.close(fd);

    if (@hasDecl(std.posix, "FD_CLOEXEC") and @hasDecl(std.posix.F, "SETFD")) {
        _ = std.posix.system.fcntl(fd, std.posix.F.SETFD, @as(usize, std.posix.FD_CLOEXEC));
    }
    enableNoSigpipe(fd);

    var un: std.posix.sockaddr.un = std.mem.zeroes(std.posix.sockaddr.un);
    un.family = std.posix.AF.UNIX;
    if (socket_path.len >= un.path.len) return error.NameTooLong;
    @memcpy(un.path[0..socket_path.len], socket_path);
    un.path[socket_path.len] = 0;
    const addr_len: std.posix.socklen_t = @intCast(@offsetOf(std.posix.sockaddr.un, "path") + socket_path.len + 1);

    while (true) {
        switch (std.posix.errno(std.posix.system.connect(fd, @ptrCast(&un), addr_len))) {
            .SUCCESS => break,
            .INTR => continue,
            .CONNREFUSED => return error.ConnectionRefused,
            .NOENT => return error.FileNotFound,
            .NOTDIR => return error.NotDir,
            .ACCES => return error.AccessDenied,
            .PERM => return error.PermissionDenied,
            .AGAIN, .INPROGRESS => return error.WouldBlock,
            .CONNRESET => return error.ConnectionResetByPeer,
            .TIMEDOUT => return error.Timeout,
            else => return error.ConnectionFailed,
        }
    }

    return .{
        .socket = .{
            .handle = fd,
            .address = .{ .ip4 = .loopback(0) },
        },
    };
}

fn wakeUnixAccept(io: std.Io, socket_path: []const u8) void {
    if (connectUnixStream(io, socket_path)) |stream| {
        stream.close(io);
    } else |_| {}
}

fn unlinkSocketFile(io: std.Io, socket_path: []const u8) void {
    if (std.fs.path.isAbsolute(socket_path)) {
        std.Io.Dir.deleteFileAbsolute(io, socket_path) catch {};
    } else {
        std.Io.Dir.cwd().deleteFile(io, socket_path) catch {};
    }
}

fn restrictSocketPermissions(socket_path: []const u8) void {
    if (builtin.os.tag == .windows or builtin.os.tag == .wasi) return;
    if (@hasDecl(std.posix.system, "chmod")) {
        if (socket_path.len > max_socket_path_bytes) return;
        var path_z: [max_socket_path_bytes + 1:0]u8 = undefined;
        @memcpy(path_z[0..socket_path.len], socket_path);
        path_z[socket_path.len] = 0;
        _ = std.posix.system.chmod((&path_z)[0..socket_path.len :0], 0o600);
    }
}

fn enableNoSigpipe(handle: std.Io.net.Socket.Handle) void {
    if (builtin.os.tag == .windows or builtin.os.tag == .wasi) return;
    if (@hasDecl(std.posix.SO, "NOSIGPIPE")) {
        const one: c_int = 1;
        std.posix.setsockopt(handle, std.posix.SOL.SOCKET, std.posix.SO.NOSIGPIPE, std.mem.asBytes(&one)) catch {};
    }
}

fn shutdownSocketHandle(io: std.Io, handle: std.Io.net.Socket.Handle) void {
    if (builtin.os.tag == .windows or builtin.os.tag == .wasi) {
        const stream = std.Io.net.Stream{ .socket = .{ .handle = handle, .address = .{ .ip4 = .loopback(0) } } };
        stream.shutdown(io, .both) catch {};
        return;
    }
    _ = std.posix.system.shutdown(handle, std.posix.SHUT.RDWR);
}

fn nonEmpty(value: ?[]const u8) ?[]const u8 {
    const text = value orelse return null;
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0) return null;
    return trimmed;
}

test "resolveSocketPath derives short db socket paths and hashes long paths" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const explicit = (try resolveSocketPath(allocator, io, "/tmp/custom-quipu.sock", "/tmp/env.sock", "/tmp/db.lattice")).?;
    defer allocator.free(explicit);
    try std.testing.expectEqualStrings("/tmp/custom-quipu.sock", explicit);

    const from_env = (try resolveSocketPath(allocator, io, null, "/tmp/env-quipu.sock", "/tmp/db.lattice")).?;
    defer allocator.free(from_env);
    try std.testing.expectEqualStrings("/tmp/env-quipu.sock", from_env);

    const short_db = (try resolveSocketPath(allocator, io, null, null, "/tmp/quipu-short/quipu.lattice")).?;
    defer allocator.free(short_db);
    try std.testing.expectEqualStrings("/tmp/quipu-short/quipu.lattice.sock", short_db);

    const long_db = "/tmp/" ++ ("nested-directory-" ** 7) ++ "quipu.lattice";
    const hashed = (try resolveSocketPath(allocator, io, null, null, long_db)).?;
    defer allocator.free(hashed);
    try std.testing.expect(std.mem.startsWith(u8, hashed, "/tmp/quipu-"));
    try std.testing.expect(std.mem.endsWith(u8, hashed, ".sock"));
    try std.testing.expect(hashed.len <= max_socket_path_bytes);

    const loopback_port = try parseHttpAddress("7336");
    try std.testing.expectEqual(@as(u16, 7336), loopback_port.getPort());
    const colon_port = try parseHttpAddress(":7337");
    try std.testing.expectEqual(@as(u16, 7337), colon_port.getPort());
    const explicit_addr = try parseHttpAddress("127.0.0.1:7338");
    try std.testing.expectEqual(@as(u16, 7338), explicit_addr.getPort());
}

test "daemon recovers stale socket files, rejects duplicate live daemons, and serves HTTP and Unix clients" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(tmp_abs);

    const raw_sock = try std.fmt.allocPrint(allocator, "{s}/daemon.sock", .{tmp_abs});
    defer allocator.free(raw_sock);
    const socket_path = (try resolveSocketPath(allocator, io, null, null, raw_sock)).?;
    defer allocator.free(socket_path);
    defer unlinkSocketFile(io, socket_path);

    // Leave a stale file at socket_path before starting.
    {
        try ensureParentDir(io, socket_path);
        const stale_file = if (std.fs.path.isAbsolute(socket_path))
            try std.Io.Dir.createFileAbsolute(io, socket_path, .{})
        else
            try std.Io.Dir.cwd().createFile(io, socket_path, .{});
        stale_file.close(io);
    }
    try std.testing.expect(!isDaemonAlive(allocator, io, socket_path));

    var store_state = in_memory_storage.InMemoryAdapter.init(allocator);
    defer store_state.deinit();
    try schema.ensure(allocator, store_state.adapter());
    var runtime = runtime_mod.Runtime.init(store_state.adapter(), protocol.Health.default());
    defer runtime.deinit();

    const ServerRunner = struct {
        io: std.Io,
        allocator: std.mem.Allocator,
        runtime: *runtime_mod.Runtime,
        socket_path: []const u8,
        http_port: std.atomic.Value(u16) = .init(0),
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            serve(self.io, self.allocator, self.runtime, null, .{
                .socket_path = self.socket_path,
                .socket_required = true,
                .http_address = .{ .ip4 = .loopback(0) },
                .http_port_out = &self.http_port,
            }) catch |err| {
                self.err = err;
            };
        }
    };

    var runner = ServerRunner{
        .io = io,
        .allocator = allocator,
        .runtime = &runtime,
        .socket_path = socket_path,
    };
    const server_thread = try std.Thread.spawn(.{}, ServerRunner.run, .{&runner});
    try std.testing.expect(waitForDaemon(allocator, io, socket_path, 2000));
    const bound_port = runner.http_port.load(.acquire);
    try std.testing.expect(bound_port != 0);

    // HTTP GET /health and POST /rpc share the same runtime sequentially.
    {
        var client = std.http.Client{ .allocator = allocator, .io = io };
        defer client.deinit();

        const health_url = try std.fmt.allocPrint(allocator, "http://127.0.0.1:{d}/health", .{bound_port});
        defer allocator.free(health_url);
        var health_body: std.Io.Writer.Allocating = .init(allocator);
        defer health_body.deinit();
        const get_res = try client.fetch(.{
            .location = .{ .url = health_url },
            .method = .GET,
            .response_writer = &health_body.writer,
        });
        try std.testing.expectEqual(std.http.Status.ok, get_res.status);
        try std.testing.expect(std.mem.indexOf(u8, health_body.written(), "\"status\":\"ok\"") != null);

        const rpc_url = try std.fmt.allocPrint(allocator, "http://127.0.0.1:{d}/rpc", .{bound_port});
        defer allocator.free(rpc_url);
        var rpc_body: std.Io.Writer.Allocating = .init(allocator);
        defer rpc_body.deinit();
        const post_res = try client.fetch(.{
            .location = .{ .url = rpc_url },
            .method = .POST,
            .payload = "{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"memory.remember\",\"params\":{\"messages\":[{\"role\":\"user\",\"content\":\"HTTP RPC stored note\"}],\"extract\":false}}",
            .response_writer = &rpc_body.writer,
            .headers = .{ .content_type = .{ .override = "application/json" } },
        });
        try std.testing.expectEqual(std.http.Status.ok, post_res.status);
        try std.testing.expect(std.mem.indexOf(u8, rpc_body.written(), "\"id\":7") != null);
        try std.testing.expect(std.mem.indexOf(u8, rpc_body.written(), "\"messageQids\"") != null);
    }

    // A second daemon targeting the same live socket must fail with DaemonAlreadyRunning.
    var second_store = in_memory_storage.InMemoryAdapter.init(allocator);
    defer second_store.deinit();
    var second_runtime = runtime_mod.Runtime.init(second_store.adapter(), protocol.Health.default());
    defer second_runtime.deinit();
    try std.testing.expectError(
        error.DaemonAlreadyRunning,
        serve(io, allocator, &second_runtime, null, .{
            .socket_path = socket_path,
            .socket_required = true,
        }),
    );

    // Multi-line JSON request is framed cleanly over NDJSON.
    const health_resp = try sendOneRequest(
        allocator,
        io,
        socket_path,
        "{\n  \"jsonrpc\": \"2.0\",\n  \"id\": 42,\n  \"method\": \"system.health\",\n  \"params\": {}\n}",
    );
    defer allocator.free(health_resp);
    try std.testing.expect(std.mem.indexOf(u8, health_resp, "\"id\":42") != null);
    try std.testing.expect(std.mem.indexOf(u8, health_resp, "\"status\":\"ok\"") != null);

    const stop_resp = try requestShutdown(allocator, io, socket_path);
    defer allocator.free(stop_resp);
    try std.testing.expect(std.mem.indexOf(u8, stop_resp, "\"status\":\"stopping\"") != null);

    server_thread.join();
    try std.testing.expectEqual(@as(?anyerror, null), runner.err);
    try std.testing.expect(!isDaemonAlive(allocator, io, socket_path));
}

test "daemon serializes concurrent Unix socket clients against one LatticeDB store without DatabaseLocked" {
    if (!build_options.enable_lattice) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(tmp_abs);

    const db_path = try std.fmt.allocPrint(allocator, "{s}/concurrent.lattice", .{tmp_abs});
    defer allocator.free(db_path);
    const socket_path = (try resolveSocketPath(allocator, io, null, null, db_path)).?;
    defer allocator.free(socket_path);
    defer unlinkSocketFile(io, socket_path);

    var adapter_state = try lattice_storage.LatticeAdapter.open(allocator, db_path, .{ .io = io });
    defer adapter_state.deinit();
    try schema.ensure(allocator, adapter_state.adapter());

    var health = protocol.Health.default();
    health.db_path = db_path;
    health.lattice_version = lattice_storage.LatticeAdapter.latticeVersion();
    var runtime = runtime_mod.Runtime.initWithNextId(adapter_state.adapter(), health, adapter_state.nextRuntimeId());
    defer runtime.deinit();

    const DaemonRunner = struct {
        io: std.Io,
        allocator: std.mem.Allocator,
        runtime: *runtime_mod.Runtime,
        socket_path: []const u8,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            serve(self.io, self.allocator, self.runtime, null, .{
                .socket_path = self.socket_path,
                .socket_required = true,
            }) catch |err| {
                self.err = err;
            };
        }
    };

    var daemon_runner = DaemonRunner{
        .io = io,
        .allocator = allocator,
        .runtime = &runtime,
        .socket_path = socket_path,
    };
    const daemon_thread = try std.Thread.spawn(.{}, DaemonRunner.run, .{&daemon_runner});
    try std.testing.expect(waitForDaemon(allocator, io, socket_path, 3000));

    // Confirm direct second open really is locked while the daemon holds the DB.
    try std.testing.expectError(
        error.DatabaseLocked,
        lattice_storage.LatticeAdapter.open(allocator, db_path, .{ .io = io }),
    );

    const ClientWorker = struct {
        io: std.Io,
        allocator: std.mem.Allocator,
        socket_path: []const u8,
        client_id: usize,
        failed: bool = false,

        fn run(self: *@This()) void {
            self.runInner() catch {
                self.failed = true;
            };
        }

        fn runInner(self: *@This()) !void {
            // Persistent connection sending 4 pipelined sequential RPCs + 1 one-shot RPC.
            const stream = try connectUnixStream(self.io, self.socket_path);
            defer stream.close(self.io);

            for (0..3) |round| {
                const remember_req = try std.fmt.allocPrint(
                    self.allocator,
                    "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"method\":\"memory.remember\",\"params\":{{\"sessionId\":\"sess-{d}\",\"scope\":{{\"projectId\":\"proj-shared\"}},\"messages\":[{{\"role\":\"user\",\"content\":\"Concurrent client {d} round {d} recorded token_marker_{d}_{d}.\"}}],\"extract\":false}}}}",
                    .{ self.client_id * 100 + round, self.client_id, self.client_id, round, self.client_id, round },
                );
                defer self.allocator.free(remember_req);
                const remember_resp = try exchangeOnStream(self.allocator, self.io, stream, remember_req);
                defer self.allocator.free(remember_resp);
                if (std.mem.indexOf(u8, remember_resp, "\"messageQids\"") == null) return error.UnexpectedResponse;
            }

            const search_req = try std.fmt.allocPrint(
                self.allocator,
                "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"method\":\"memory.search\",\"params\":{{\"query\":\"token_marker_{d}_2\",\"scope\":{{\"projectId\":\"proj-shared\"}},\"mode\":\"fts\",\"limit\":5}}}}",
                .{ self.client_id * 100 + 99, self.client_id },
            );
            defer self.allocator.free(search_req);
            const search_resp = try sendOneRequest(self.allocator, self.io, self.socket_path, search_req);
            defer self.allocator.free(search_resp);
            if (std.mem.indexOf(u8, search_resp, "token_marker_") == null) return error.SearchMiss;
        }
    };

    const client_count = 6;
    var workers: [client_count]ClientWorker = undefined;
    var threads: [client_count]std.Thread = undefined;
    for (0..client_count) |i| {
        workers[i] = .{
            .io = io,
            .allocator = allocator,
            .socket_path = socket_path,
            .client_id = i + 1,
        };
        threads[i] = try std.Thread.spawn(.{}, ClientWorker.run, .{&workers[i]});
    }
    for (0..client_count) |i| {
        threads[i].join();
        try std.testing.expect(!workers[i].failed);
    }

    // All 6 * 3 = 18 messages are searchable before shutdown.
    const retrieve_resp = try sendOneRequest(
        allocator,
        io,
        socket_path,
        "{\"jsonrpc\":\"2.0\",\"id\":\"final_check\",\"method\":\"memory.search\",\"params\":{\"query\":\"Concurrent client\",\"scope\":{\"projectId\":\"proj-shared\"},\"mode\":\"fts\",\"limit\":50}}",
    );
    defer allocator.free(retrieve_resp);
    var parsed = try std.json.parseFromSlice(Value, allocator, retrieve_resp, .{});
    defer parsed.deinit();
    const hits = parsed.value.object.get("result").?.object.get("results").?.array.items;
    try std.testing.expectEqual(@as(usize, 18), hits.len);

    const stop_resp = try requestShutdown(allocator, io, socket_path);
    defer allocator.free(stop_resp);
    daemon_thread.join();
    try std.testing.expectEqual(@as(?anyerror, null), daemon_runner.err);

    // Store integrity remains clean after concurrent multi-client writes.
    const issues = try adapter_state.adapter().verify(allocator);
    defer allocator.free(issues);
    try std.testing.expectEqual(@as(usize, 0), issues.len);
}

test "daemon wakes background workers immediately on remember and stream publish under 5000ms worker interval" {
    const providers = @import("providers.zig");
    const summaries = @import("summaries.zig");
    const storage = @import("storage.zig");

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(tmp_abs);

    const raw_sock = try std.fmt.allocPrint(allocator, "{s}/wakeup.sock", .{tmp_abs});
    defer allocator.free(raw_sock);
    const socket_path = (try resolveSocketPath(allocator, io, null, null, raw_sock)).?;
    defer allocator.free(socket_path);
    defer unlinkSocketFile(io, socket_path);

    const WakeupExtractor = struct {
        extract_calls: std.atomic.Value(usize) = .init(0),

        fn respond(ctx_ptr: ?*anyopaque, alloc: std.mem.Allocator, turn: providers.ChatTurn) anyerror![]u8 {
            if (std.mem.startsWith(u8, turn.system_prompt, summaries.session_prompt) or
                std.mem.startsWith(u8, turn.system_prompt, summaries.topic_prompt))
            {
                return alloc.dupe(u8, "{\"title\":\"Pets\",\"summary\":\"The user adopted pets.\"}");
            }
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr.?));
            _ = self.extract_calls.fetchAdd(1, .acq_rel);
            if (std.mem.indexOf(u8, turn.user_content, "corgi named Waffle") != null) {
                return alloc.dupe(
                    u8,
                    "{\"assertions\":[{\"text\":\"The user adopted a corgi named Waffle.\",\"messageIndex\":0,\"quote\":\"adopted a corgi named Waffle\"}]}",
                );
            }
            if (std.mem.indexOf(u8, turn.user_content, "parrot named Mango") != null) {
                return alloc.dupe(
                    u8,
                    "{\"assertions\":[{\"text\":\"The user adopted a parrot named Mango.\",\"messageIndex\":0,\"quote\":\"adopted a parrot named Mango\"}]}",
                );
            }
            return alloc.dupe(u8, "{\"assertions\":[]}");
        }

        fn endpoint(self: *@This()) providers.ProviderEndpoint {
            return .{
                .kind = .callback,
                .name = "wakeup-test-extractor",
                .model = "wakeup-test-model",
                .callback = .{ .context = self, .respond = respond },
            };
        }
    };

    var extractor = WakeupExtractor{};
    var mem_store: if (!build_options.enable_lattice) in_memory_storage.InMemoryAdapter else void =
        if (comptime !build_options.enable_lattice) in_memory_storage.InMemoryAdapter.initWithIo(allocator, io) else {};
    defer if (comptime !build_options.enable_lattice) mem_store.deinit();

    const db_path = try std.fmt.allocPrint(allocator, "{s}/wakeup.lattice", .{tmp_abs});
    defer allocator.free(db_path);
    var lat_store: if (build_options.enable_lattice) lattice_storage.LatticeAdapter else void =
        if (comptime build_options.enable_lattice) try lattice_storage.LatticeAdapter.open(allocator, db_path, .{ .io = io }) else {};
    defer if (comptime build_options.enable_lattice) lat_store.deinit();

    const store: storage.Adapter = if (comptime build_options.enable_lattice) lat_store.adapter() else mem_store.adapter();
    try schema.ensure(allocator, store);

    var health = protocol.Health.default();
    if (build_options.enable_lattice) {
        health.db_path = db_path;
        health.lattice_version = lattice_storage.LatticeAdapter.latticeVersion();
    }
    var runtime = runtime_mod.Runtime.initWithOptions(store, health, .{
        .io = io,
        .extract_provider = extractor.endpoint(),
        .background_workers = true,
    });
    defer runtime.deinit();

    const DaemonRunner = struct {
        io: std.Io,
        allocator: std.mem.Allocator,
        runtime: *runtime_mod.Runtime,
        socket_path: []const u8,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            serve(self.io, self.allocator, self.runtime, null, .{
                .socket_path = self.socket_path,
                .socket_required = true,
                .worker_interval_ms = 5000,
            }) catch |e| {
                self.err = e;
            };
        }
    };

    var runner = DaemonRunner{
        .io = io,
        .allocator = allocator,
        .runtime = &runtime,
        .socket_path = socket_path,
    };
    const server_thread = try std.Thread.spawn(.{}, DaemonRunner.run, .{&runner});
    var server_joined = false;
    defer if (!server_joined) {
        if (requestShutdown(allocator, io, socket_path)) |resp| {
            allocator.free(resp);
        } else |_| {}
        server_thread.join();
    };
    try std.testing.expect(waitForDaemon(allocator, io, socket_path, 2000));
    // Let the initial startup sweep settle so the daemon is parked idle.
    _ = io.sleep(std.Io.Duration.fromMilliseconds(30), .awake) catch {};

    // 1. First `memory.remember` wakes background worker immediately (well under 5000ms).
    const first_start = std.Io.Timestamp.now(io, .awake);
    const remember_1 = try sendOneRequest(
        allocator,
        io,
        socket_path,
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"memory.remember\",\"params\":{\"sessionId\":\"s-waffle\",\"scope\":{\"projectId\":\"proj-wake\"},\"messages\":[{\"role\":\"user\",\"content\":\"We adopted a corgi named Waffle today.\"}],\"extract\":true}}",
    );
    defer allocator.free(remember_1);
    try std.testing.expect(std.mem.indexOf(u8, remember_1, "\"queuedJobs\"") != null);

    var found_waffle = false;
    while (first_start.untilNow(io, .awake).toMilliseconds() < 1500) {
        const search_resp = try sendOneRequest(
            allocator,
            io,
            socket_path,
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"memory.search\",\"params\":{\"query\":\"Waffle\",\"scope\":{\"projectId\":\"proj-wake\"},\"mode\":\"fts\",\"labels\":[\"Assertion\"],\"limit\":5}}",
        );
        const hit = std.mem.indexOf(u8, search_resp, "\"type\":\"assertion\"") != null and
            std.mem.indexOf(u8, search_resp, "corgi named Waffle") != null;
        allocator.free(search_resp);
        if (hit) {
            found_waffle = true;
            break;
        }
        _ = io.sleep(std.Io.Duration.fromMilliseconds(10), .awake) catch {};
    }
    const first_elapsed_ms = first_start.untilNow(io, .awake).toMilliseconds();
    try std.testing.expect(found_waffle);
    try std.testing.expect(first_elapsed_ms < 1500);

    // 2. Second `memory.remember` after returning to idle also wakes immediately.
    _ = io.sleep(std.Io.Duration.fromMilliseconds(30), .awake) catch {};
    const second_start = std.Io.Timestamp.now(io, .awake);
    const remember_2 = try sendOneRequest(
        allocator,
        io,
        socket_path,
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"memory.remember\",\"params\":{\"sessionId\":\"s-mango\",\"scope\":{\"projectId\":\"proj-wake\"},\"messages\":[{\"role\":\"user\",\"content\":\"We adopted a parrot named Mango yesterday.\"}],\"extract\":true}}",
    );
    defer allocator.free(remember_2);

    var found_mango = false;
    while (second_start.untilNow(io, .awake).toMilliseconds() < 1500) {
        const search_resp = try sendOneRequest(
            allocator,
            io,
            socket_path,
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"memory.search\",\"params\":{\"query\":\"Mango\",\"scope\":{\"projectId\":\"proj-wake\"},\"mode\":\"fts\",\"labels\":[\"Assertion\"],\"limit\":5}}",
        );
        const hit = std.mem.indexOf(u8, search_resp, "\"type\":\"assertion\"") != null and
            std.mem.indexOf(u8, search_resp, "parrot named Mango") != null;
        allocator.free(search_resp);
        if (hit) {
            found_mango = true;
            break;
        }
        _ = io.sleep(std.Io.Duration.fromMilliseconds(10), .awake) catch {};
    }
    const second_elapsed_ms = second_start.untilNow(io, .awake).toMilliseconds();
    try std.testing.expect(found_mango);
    try std.testing.expect(second_elapsed_ms < 1500);
    try std.testing.expect(extractor.extract_calls.load(.acquire) >= 2);

    // 3. Shutdown cancels the 5000ms idle ticker immediately without hanging.
    const stop_start = std.Io.Timestamp.now(io, .awake);
    const stop_resp = try requestShutdown(allocator, io, socket_path);
    defer allocator.free(stop_resp);
    server_thread.join();
    server_joined = true;
    try std.testing.expect(stop_start.untilNow(io, .awake).toMilliseconds() < 1000);
    try std.testing.expectEqual(@as(?anyerror, null), runner.err);
}
