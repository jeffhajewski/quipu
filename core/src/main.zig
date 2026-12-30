const std = @import("std");
const build_options = @import("build_options");
const cartridge = @import("cartridge.zig");
const cognition = @import("cognition.zig");
const daemon = @import("daemon.zig");
const dashboard = @import("dashboard.zig");
const hooks = @import("hooks.zig");
const in_memory_storage = @import("in_memory_storage.zig");
const jobs = @import("jobs.zig");
const lattice_storage = if (build_options.enable_lattice) @import("lattice_storage.zig") else struct {};
const protocol = @import("protocol.zig");
const forgetting = @import("forgetting.zig");
const providers = @import("providers.zig");
const runtime_mod = @import("runtime.zig");
const schema = @import("schema.zig");
const storage = @import("storage.zig");
const streams = @import("streams.zig");

const LatticeOptions = if (build_options.enable_lattice) lattice_storage.Options else struct {};
const LatticeEmbeddingProviderKind = if (build_options.enable_lattice) lattice_storage.EmbeddingProviderKind else enum {
    hash,
    local,
    openai_compatible,
    ollama,
};
/// Native width of `text-embedding-3-small`, the default hosted embedding model.
const default_hosted_embedding_dimensions: u16 = 1536;
/// Native width of `bge-small`, the default built-in LatticeDB GGUF local model.
const default_local_embedding_dimensions: u16 = 384;
/// Native width of `nomic-embed-text`, the default local Ollama embedding model.
const default_ollama_embedding_dimensions: u16 = 768;
/// A rerank call past this deadline is abandoned and retrieval keeps fused order.
const default_reranker_timeout_ms: u32 = 30_000;
/// How long one chat call to a model provider may take. A connection that
/// died (the machine slept, the network changed) never answers; this is as
/// long as a job's lease, so a call that outlives it was lost anyway.
const default_chat_timeout_ms: u32 = 5 * 60 * 1000;

const RuntimeConfig = struct {
    config_path: ?[]const u8 = null,
    db_path: ?[]const u8 = null,
    socket_path: ?[]const u8 = null,
    http_listen: ?[]const u8 = null,
    page_size: ?u32 = null,
    vector_dimensions: ?u16 = null,
    llm_provider: ?[]const u8 = null,
    llm_url: ?[]const u8 = null,
    llm_model: ?[]const u8 = null,
    llm_api_key: ?[]const u8 = null,
    llm_temperature: ?f32 = null,
    llm_max_tokens: ?u32 = null,
    embedding_provider: ?[]const u8 = null,
    embedding_url: ?[]const u8 = null,
    embedding_model: ?[]const u8 = null,
    embedding_api_key: ?[]const u8 = null,
    answer_provider: ?[]const u8 = null,
    answer_url: ?[]const u8 = null,
    answer_model: ?[]const u8 = null,
    expand_provider: ?[]const u8 = null,
    expand_url: ?[]const u8 = null,
    expand_model: ?[]const u8 = null,
    entity_provider: ?[]const u8 = null,
    entity_url: ?[]const u8 = null,
    entity_model: ?[]const u8 = null,
    extract_provider: ?[]const u8 = null,
    extract_url: ?[]const u8 = null,
    extract_model: ?[]const u8 = null,
    pattern_provider: ?[]const u8 = null,
    pattern_url: ?[]const u8 = null,
    pattern_model: ?[]const u8 = null,
    /// `--background on|off`: whether `serve` drains long-term jobs itself.
    background: ?[]const u8 = null,
    /// `--consolidate on|off`: whether extraction queues consolidation jobs.
    consolidate: ?[]const u8 = null,
    /// `--cognition-mode auto|llm-only|deterministic`.
    cognition_mode: ?[]const u8 = null,
    workspace_root: ?[]const u8 = null,
    worker_interval_ms: ?u32 = null,
    reranker_url: ?[]const u8 = null,
    reranker_model: ?[]const u8 = null,
    reranker_api_key: ?[]const u8 = null,
    reranker_timeout_ms: ?u32 = null,
    encryption_key: ?[]const u8 = null,
    mount_paths: []const []const u8 = &.{},
    show_help: bool = false,
};

const FileConfig = struct {
    db_path: ?[]const u8 = null,
    socket_path: ?[]const u8 = null,
    http_listen: ?[]const u8 = null,
    page_size: ?u32 = null,
    vector_dimensions: ?u16 = null,
    encryption_key: ?[]const u8 = null,
    background: ?[]const u8 = null,
    consolidate: ?[]const u8 = null,
    cognition_mode: ?[]const u8 = null,
    workspace_root: ?[]const u8 = null,
    worker_interval_ms: ?u32 = null,
    llm_provider: ?[]const u8 = null,
    llm_url: ?[]const u8 = null,
    llm_model: ?[]const u8 = null,
    llm_api_key: ?[]const u8 = null,
    llm_temperature: ?f32 = null,
    llm_max_tokens: ?u32 = null,
    embedding_provider: ?[]const u8 = null,
    embedding_url: ?[]const u8 = null,
    embedding_model: ?[]const u8 = null,
    embedding_api_key: ?[]const u8 = null,
    reranker_url: ?[]const u8 = null,
    reranker_model: ?[]const u8 = null,
    reranker_api_key: ?[]const u8 = null,
    reranker_timeout_ms: ?u32 = null,
};

const ProviderRole = enum {
    answer,
    extract,
    entity,
    pattern,
    expand,
};

const ProviderDefaults = struct {
    name: []const u8,
    format: providers.ProviderFormat = .openai_compatible,
    url: ?[]const u8,
    model: []const u8,
    api_key_env: ?[]const u8,
    capabilities: providers.ProviderCapabilities = .{},
};

const MaterializeCliArgs = struct {
    options: jobs.MaterializeOptions,
    streams: std.ArrayList([]const u8),

    fn deinit(self: *MaterializeCliArgs, allocator: std.mem.Allocator) void {
        self.streams.deinit(allocator);
    }
};

const FailCliArgs = struct {
    qid: []const u8,
    error_json: []const u8 = "{}",
};

const ScopeCliArgs = struct {
    tenant_id: ?[]const u8 = null,
    user_id: ?[]const u8 = null,
    agent_id: ?[]const u8 = null,
    project_id: ?[]const u8 = null,

    fn json(self: ScopeCliArgs) ScopeJson {
        return .{
            .tenantId = self.tenant_id,
            .userId = self.user_id,
            .agentId = self.agent_id,
            .projectId = self.project_id,
        };
    }
};

const ScopeJson = struct {
    tenantId: ?[]const u8 = null,
    userId: ?[]const u8 = null,
    agentId: ?[]const u8 = null,
    projectId: ?[]const u8 = null,
};

const RememberCliArgs = struct {
    text: ?[]const u8 = null,
    role: []const u8 = "user",
    created_at: ?[]const u8 = null,
    session_id: ?[]const u8 = null,
    privacy_class: []const u8 = "normal",
    extract: bool = true,
    scope: ScopeCliArgs = .{},
};

const RetrieveCliArgs = struct {
    query: ?[]const u8 = null,
    mode: ?[]const u8 = null,
    budget_tokens: i64 = 1200,
    include_debug: bool = false,
    include_evidence: bool = true,
    needs: std.ArrayList([]const u8),
    scope: ScopeCliArgs = .{},

    fn deinit(self: *RetrieveCliArgs, allocator: std.mem.Allocator) void {
        self.needs.deinit(allocator);
    }
};

const AnswerCliArgs = struct {
    query: ?[]const u8 = null,
    mode: ?[]const u8 = null,
    budget_tokens: i64 = 1200,
    include_debug: bool = false,
    include_evidence: bool = true,
    needs: std.ArrayList([]const u8),
    scope: ScopeCliArgs = .{},

    fn deinit(self: *AnswerCliArgs, allocator: std.mem.Allocator) void {
        self.needs.deinit(allocator);
    }
};

const InspectCliArgs = struct {
    qid: ?[]const u8 = null,
};

const ForgetCliArgs = struct {
    mode: []const u8 = "hard_delete",
    reason: []const u8 = "cli_request",
    dry_run: bool = true,
    query: ?[]const u8 = null,
    qids: std.ArrayList([]const u8),
    scope: ScopeCliArgs = .{},

    fn deinit(self: *ForgetCliArgs, allocator: std.mem.Allocator) void {
        self.qids.deinit(allocator);
    }
};

const FeedbackCliArgs = struct {
    retrieval_id: ?[]const u8 = null,
    rating: ?[]const u8 = null,
};

const ConsolidateCliArgs = struct {
    block_key: []const u8 = "project_summary",
    limit: i64 = 50,
    scope: ScopeCliArgs = .{},
};

const SyncCliArgs = struct {
    workspace_root: ?[]const u8 = null,
    index_codebase: bool = false,
    scope: ScopeCliArgs = .{},
};

const ParsedCli = struct {
    config: RuntimeConfig = .{},
    command_args: []const [:0]const u8 = &.{},
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const arena = init.arena.allocator();
    const raw_args = try init.minimal.args.toSlice(arena);
    const exe_arg: ?[]const u8 = if (raw_args.len > 0) raw_args[0] else null;

    var cli_err_msg: ?[]const u8 = null;
    const parsed_cli = parseCliArgs(arena, raw_args, &cli_err_msg) catch {
        try printStartupError(init.io, cli_err_msg orelse "invalid command-line arguments");
        std.process.exit(1);
    };
    var config = parsed_cli.config;
    const cmd_args = parsed_cli.command_args;

    if (config.show_help or cmd_args.len == 0 or std.mem.eql(u8, cmd_args[0], "help")) {
        try printUsageToStdout(init.io);
        return;
    }

    const file_config = loadFileConfig(init.io, arena, init.environ_map, config.config_path) catch |err| {
        const msg = try std.fmt.allocPrint(arena, "failed to load config file: {s}", .{@errorName(err)});
        try printStartupError(init.io, msg);
        std.process.exit(1);
    };

    if (config.workspace_root == null) {
        config.workspace_root = init.environ_map.get("QUIPU_WORKSPACE_ROOT") orelse file_config.workspace_root;
    }

    if (config.db_path == null and build_options.enable_lattice) {
        config.db_path = init.environ_map.get("QUIPU_DB_PATH") orelse file_config.db_path;
        if (config.db_path == null and commandUsesDefaultDb(cmd_args)) {
            config.db_path = try defaultDbPath(arena, init.environ_map.get("HOME"));
        }
    }

    if (!build_options.enable_lattice and config.db_path != null) {
        try printStartupError(init.io, "quipu was built without LatticeDB support; --db requires rebuilding with -Denable-lattice=true and system liblattice");
        std.process.exit(1);
    }

    if (config.db_path) |path| {
        try ensureParentDir(init.io, path);
    }

    const socket_path = daemon.resolveSocketPath(
        arena,
        init.io,
        config.socket_path,
        init.environ_map.get("QUIPU_SOCKET_PATH") orelse file_config.socket_path,
        config.db_path,
    ) catch |err| {
        if (err == error.NameTooLong) {
            try printStartupError(init.io, "Unix socket path exceeds 100-byte limit; pass a shorter --socket path");
            std.process.exit(1);
        }
        return err;
    };

    // Launch external Python tools before opening LatticeDB so the parent Zig
    // process never holds an exclusive file lock while the child runs.
    if (std.mem.eql(u8, cmd_args[0], "proxy")) {
        runPythonTool(init.io, allocator, init.environ_map, exe_arg, "scripts/quipu_proxy.py", cmd_args[1..], config.db_path, socket_path) catch {
            std.process.exit(1);
        };
        return;
    }

    const dashboard_opts: ?dashboard.DashboardOptions = if (isDashboardCommand(cmd_args))
        parseDashboardArgs(cmd_args[1..], config.db_path) catch {
            try printStartupError(init.io, "invalid dashboard arguments; usage: quipu dashboard [--host 127.0.0.1] [--port 7338] [--open] [--read-only]");
            std.process.exit(1);
        }
    else
        null;

    if (dashboard_opts) |dash_opts| {
        if (socket_path) |sp| {
            if (daemon.isDaemonAlive(allocator, init.io, sp)) {
                try runDashboardOverDaemonSocket(init.io, allocator, sp, dash_opts);
                return;
            }
        }
    }

    const http_address: ?std.Io.net.IpAddress = if (config.http_listen orelse init.environ_map.get("QUIPU_HTTP_LISTEN") orelse file_config.http_listen) |raw_http|
        daemon.parseHttpAddress(raw_http) catch {
            try printStartupError(init.io, "invalid --http address; expected [HOST:]PORT such as 127.0.0.1:7336");
            std.process.exit(1);
        }
    else
        null;

    if (std.mem.eql(u8, cmd_args[0], "stop")) {
        runStopCommand(init.io, allocator, socket_path) catch |err| {
            if (err == error.CliCommandFailed) std.process.exit(1);
            return err;
        };
        return;
    }

    if (std.mem.eql(u8, cmd_args[0], "hook")) {
        if (cmd_args.len < 2 or !std.mem.eql(u8, cmd_args[1], "run")) {
            runHookConfigCommand(init.io, allocator, init.environ_map, cmd_args[1..]) catch |err| {
                if (err == error.CliCommandFailed) std.process.exit(1);
                return err;
            };
            return;
        }
        if (socket_path) |sp| {
            if (try tryRunHookViaDaemon(init.io, allocator, init.environ_map, cmd_args[2..], sp)) {
                return;
            }
        }
    }

    if (std.mem.eql(u8, cmd_args[0], "cartridge") and cmd_args.len >= 2 and std.mem.eql(u8, cmd_args[1], "inspect")) {
        runCartridgeInspectCommand(init.io, allocator, cmd_args[2..]) catch |err| {
            if (err == error.CliCommandFailed) std.process.exit(1);
            return err;
        };
        return;
    }

    if (std.mem.eql(u8, cmd_args[0], "reindex")) {
        runReindexCommand(init.io, allocator, init.environ_map, config, file_config, socket_path, cmd_args[1..]) catch |err| {
            if (err == error.CliCommandFailed) std.process.exit(1);
            const msg = try std.fmt.allocPrint(arena, "reindex failed: {s}", .{@errorName(err)});
            try printStartupError(init.io, msg);
            std.process.exit(1);
        };
        return;
    }

    if (socket_path) |sp| {
        if (commandCanProxyViaDaemon(cmd_args) and daemon.isDaemonAlive(allocator, init.io, sp)) {
            const proxied = tryRunViaDaemon(init.io, allocator, cmd_args, config.workspace_root, sp) catch |err| {
                if (err == error.CliCommandFailed) std.process.exit(1);
                return err;
            };
            if (proxied) return;
        }
    }

    const worker_interval_ms = workerIntervalFromConfig(config, file_config, init.environ_map);

    if (build_options.enable_lattice and config.db_path != null) {
        var lattice_options = latticeOptionsFromConfig(arena, init.io, init.environ_map, config, file_config, true) catch |err| {
            try reportLatticeConfigError(init.io, err);
            std.process.exit(1);
        };
        if (dashboard_opts != null and dashboard_opts.?.read_only) {
            lattice_options.read_only = true;
        }
        if (dashboard_opts != null and config.vector_dimensions == null) {
            if (lattice_storage.LatticeAdapter.storedVectorDimensions(init.io, config.db_path.?)) |stored_dims| {
                lattice_options.vector_dimensions = stored_dims;
                lattice_options.page_size = normalizePageSize(@max(lattice_options.page_size, pageSizeForVectorDimensions(stored_dims)));
                lattice_options.adopt_existing_dimensions = true;
            }
        }
        var runtime_options = runtimeOptionsFromConfig(init.io, arena, init.environ_map, config, file_config);
        runtime_options.background_workers = if (dashboard_opts != null and dashboard_opts.?.read_only)
            false
        else
            backgroundWorkersFromConfig(cmd_args, config, file_config, init.environ_map, runtime_options.extract_provider);
        runtime_options.consolidate_updates = consolidateFromConfig(cmd_args, config, file_config, init.environ_map, runtime_options.extract_provider);
        var adapter_state = lattice_storage.LatticeAdapter.open(allocator, config.db_path.?, lattice_options) catch |err| {
            if (err == error.DatabaseLocked and std.mem.eql(u8, cmd_args[0], "hook") and cmd_args.len >= 2 and std.mem.eql(u8, cmd_args[1], "run")) {
                if (socket_path) |sp| {
                    if (daemon.waitForDaemon(allocator, init.io, sp, 150)) {
                        if (try tryRunHookViaDaemon(init.io, allocator, init.environ_map, cmd_args[2..], sp)) {
                            return;
                        }
                    }
                }
                // Never crash the user's editor/agent hook on lock contention: degrade read-only or emit `{}`!
                var ro_opts = lattice_options;
                ro_opts.read_only = true;
                if (lattice_storage.LatticeAdapter.open(allocator, config.db_path.?, ro_opts)) |ro_val| {
                    var ro_state = ro_val;
                    defer ro_state.deinit();
                    const effective_mounts_ro = try resolveEffectiveMountPaths(arena, init.io, config.db_path, config.mount_paths);
                    var fed_ro = try cartridge.FederatedStore.open(allocator, init.io, ro_state.adapter(), effective_mounts_ro, ro_opts.encryption_key);
                    defer fed_ro.deinit();
                    const active_ro = if (effective_mounts_ro.len > 0) fed_ro.adapter() else ro_state.adapter();
                    var ro_rt_opts = runtime_options;
                    ro_rt_opts.background_workers = false;
                    var ro_rt = runtime_mod.Runtime.initWithOptions(active_ro, protocol.Health.default(), ro_rt_opts);
                    defer ro_rt.deinit();
                    runHookCommandWithRuntime(init.io, allocator, init.environ_map, cmd_args[2..], &ro_rt) catch {};
                    return;
                } else |_| {
                    try emitEmptyHookJson(init.io);
                    return;
                }
            }
            if (err == error.DatabaseLocked and socket_path != null and dashboard_opts != null) {
                if (daemon.waitForDaemon(allocator, init.io, socket_path.?, 750)) {
                    try runDashboardOverDaemonSocket(init.io, allocator, socket_path.?, dashboard_opts.?);
                    return;
                }
            }
            if (err == error.DatabaseLocked and socket_path != null and commandCanProxyViaDaemon(cmd_args)) {
                if (daemon.waitForDaemon(allocator, init.io, socket_path.?, 750)) {
                    const proxied = tryRunViaDaemon(init.io, allocator, cmd_args, config.workspace_root, socket_path.?) catch |proxy_err| {
                        if (proxy_err == error.CliCommandFailed) std.process.exit(1);
                        return proxy_err;
                    };
                    if (proxied) return;
                }
            }
            if (err == error.DatabaseLocked) {
                try printStartupError(init.io, "database is locked by another process; stop the other process or use 'quipu serve'");
                std.process.exit(1);
            }
            if (err == error.VectorConfigMismatch) {
                try printStartupError(init.io, "database vector dimensions do not match current embedding settings; run 'quipu reindex' to migrate vectors");
                std.process.exit(1);
            }
            return err;
        };
        defer adapter_state.deinit();
        if (!lattice_options.read_only) {
            try schema.ensure(allocator, adapter_state.adapter());
        }
        const effective_mounts = try resolveEffectiveMountPaths(arena, init.io, config.db_path, config.mount_paths);
        var federated_state = try cartridge.FederatedStore.open(
            allocator,
            init.io,
            adapter_state.adapter(),
            effective_mounts,
            lattice_options.encryption_key,
        );
        defer federated_state.deinit();
        const active_store = if (effective_mounts.len > 0) federated_state.adapter() else adapter_state.adapter();

        var health = protocol.Health.default();
        health.db_path = config.db_path;
        health.lattice_version = lattice_storage.LatticeAdapter.latticeVersion();
        var runtime = runtime_mod.Runtime.initWithNextIdAndOptions(active_store, health, adapter_state.nextRuntimeId(), runtime_options);
        defer runtime.deinit();
        runCommand(init.io, allocator, cmd_args, config, &runtime, active_store, socket_path, http_address, worker_interval_ms) catch |err| {
            if (err == error.CliCommandFailed) std.process.exit(1);
            return err;
        };
        return;
    }

    var adapter_state = in_memory_storage.InMemoryAdapter.initWithIo(allocator, init.io);
    defer adapter_state.deinit();
    const mem_mounts = if (comptime build_options.enable_lattice)
        try resolveEffectiveMountPaths(arena, init.io, null, config.mount_paths)
    else
        &[_][]const u8{};
    var mem_federated = try cartridge.FederatedStore.open(
        allocator,
        init.io,
        adapter_state.adapter(),
        mem_mounts,
        config.encryption_key,
    );
    defer mem_federated.deinit();
    const active_mem_store = if (mem_mounts.len > 0) mem_federated.adapter() else adapter_state.adapter();
    var runtime_options = runtimeOptionsFromConfig(init.io, arena, init.environ_map, config, file_config);
    runtime_options.background_workers = backgroundWorkersFromConfig(cmd_args, config, file_config, init.environ_map, runtime_options.extract_provider);
    runtime_options.consolidate_updates = consolidateFromConfig(cmd_args, config, file_config, init.environ_map, runtime_options.extract_provider);
    var runtime = runtime_mod.Runtime.initWithOptions(active_mem_store, protocol.Health.default(), runtime_options);
    defer runtime.deinit();
    runCommand(init.io, allocator, cmd_args, config, &runtime, active_mem_store, socket_path, http_address, worker_interval_ms) catch |err| {
        if (err == error.CliCommandFailed) std.process.exit(1);
        return err;
    };
}

fn reportLatticeConfigError(io: std.Io, err: anyerror) !void {
    switch (err) {
        error.MissingOpenRouterApiKey => try printStartupError(io, "embedding provider 'openrouter' requires OPENROUTER_API_KEY or QUIPU_EMBEDDING_API_KEY"),
        error.MissingOpenAiApiKey => try printStartupError(io, "embedding provider 'openai' requires OPENAI_API_KEY or QUIPU_EMBEDDING_API_KEY"),
        error.InvalidEmbeddingProvider => try printStartupError(io, "unsupported --embedding-provider; expected hash, local, ollama, openai, openrouter, or openai-compatible"),
        else => try printStartupError(io, @errorName(err)),
    }
}

fn printStartupError(io: std.Io, message: []const u8) !void {
    var stderr_buffer: [1024]u8 = undefined;
    var stderr_file_writer: std.Io.File.Writer = .init(.stderr(), io, &stderr_buffer);
    const stderr = &stderr_file_writer.interface;
    defer stderr.flush() catch {};
    try stderr.print("quipu: {s}\n", .{message});
}

const usage_text = "quipu core\nusage: quipu [--config PATH] [--db PATH] [--mount PATH.lattice]... [--workspace-root DIR] [--encryption-key KEY] [--socket PATH] [--http [HOST:]PORT] [--llm-provider openai|anthropic|google|openrouter|azure|groq|ollama|together|mistral|deepseek|kimi|cohere|custom] [--llm-model MODEL] [--llm-base-url URL] [--llm-api-key KEY] [--llm-temperature N] [--llm-max-tokens N] [--vector-dimensions N] [--page-size BYTES] [--embedding-provider hash|local|ollama|openrouter|openai] [--embedding-url URL] [--embedding-model MODEL] [--embedding-api-key KEY] [--answer-provider deterministic|openrouter|openai|anthropic|google|ollama|custom] [--answer-model MODEL] [--expand-provider PROVIDER] [--expand-url URL] [--expand-model MODEL] [--entity-provider deterministic|openrouter|openai|anthropic|google|ollama|custom] [--entity-model MODEL] [--extract-provider openrouter|openai|anthropic|google|ollama|custom] [--extract-url URL] [--extract-model MODEL] [--pattern-provider PROVIDER] [--pattern-url URL] [--pattern-model MODEL] [--background on|off] [--consolidate on|off] [--worker-interval-ms N] [--reranker-url URL|local] [--reranker-model MODEL] [--reranker-api-key KEY] [--reranker-timeout-ms N] init | quickstart | status | health | llm-check | reindex | sync [--workspace-root DIR] [--index-codebase] [--project ID] | remember --text TEXT [--project ID] | retrieve --query TEXT [--mode fts|vector|hybrid|graph] [--need NEED] | answer --query TEXT [--mode fts|vector|hybrid|graph] [--need NEED] | inspect ID | forget --id ID|--query TEXT [--yes] | feedback --retrieval ID --rating RATING | consolidate [--project ID] | compile-core --project ID|--user ID | hook install|uninstall|status|run ... | cartridge pack|inspect|list ... | proxy --port 7337 | dashboard|studio [--host 127.0.0.1] [--port 7338] [--open] [--read-only] | verify [all|schema|provenance|temporal|forgetting|streams|leaks]... [--leaks] | jobs materialize|lease|complete|fail|run entity-resolve|extract|consolidate|summaries|patterns|cognition ... | rpc-stdin | serve | serve-stdio | stop\n";

fn printUsageToStdout(io: std.Io) !void {
    var stdout_buffer: [4096]u8 = undefined;
    var stdout_file_writer: std.Io.File.Writer = .init(.stdout(), io, &stdout_buffer);
    const stdout = &stdout_file_writer.interface;
    defer stdout.flush() catch {};
    try stdout.print("{s}", .{usage_text});
}

fn requireFlagValue(
    allocator: std.mem.Allocator,
    args: []const [:0]const u8,
    index: *usize,
    flag: []const u8,
    err_out: *?[]const u8,
) ![]const u8 {
    if (index.* + 1 >= args.len) {
        err_out.* = try std.fmt.allocPrint(allocator, "option '{s}' requires a value", .{flag});
        return error.InvalidCliArgs;
    }
    index.* += 1;
    return args[index.*];
}

fn validateSwitchValue(allocator: std.mem.Allocator, flag: []const u8, val: []const u8, err_out: *?[]const u8) ![]const u8 {
    if (parseSwitchSetting(val) == null) {
        err_out.* = try std.fmt.allocPrint(allocator, "invalid {s} value '{s}'; expected on or off", .{ flag, val });
        return error.InvalidCliArgs;
    }
    return val;
}

/// Parses global flags anywhere on the command line (before or after the
/// subcommand) and collects remaining positional/subcommand tokens into
/// `command_args`.
fn parseCliArgs(
    allocator: std.mem.Allocator,
    args: []const [:0]const u8,
    err_out: *?[]const u8,
) !ParsedCli {
    var config = RuntimeConfig{};
    var command_args = std.ArrayList([:0]const u8).empty;
    errdefer command_args.deinit(allocator);
    var mount_paths = std.ArrayList([]const u8).empty;
    errdefer mount_paths.deinit(allocator);

    var i: usize = if (args.len > 0) 1 else 0;
    while (i < args.len) : (i += 1) {
        const arg: []const u8 = args[i];
        if (command_args.items.len == 0 and (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h"))) {
            config.show_help = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--db")) {
            config.db_path = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--encryption-key")) {
            config.encryption_key = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--socket")) {
            config.socket_path = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--http")) {
            config.http_listen = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--config")) {
            config.config_path = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--workspace-root")) {
            config.workspace_root = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--llm-provider")) {
            config.llm_provider = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--llm-url") or std.mem.eql(u8, arg, "--llm-base-url")) {
            config.llm_url = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--llm-model")) {
            config.llm_model = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--llm-api-key")) {
            config.llm_api_key = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--llm-temperature")) {
            const raw = try requireFlagValue(allocator, args, &i, arg, err_out);
            const val = std.fmt.parseFloat(f32, raw) catch {
                err_out.* = try std.fmt.allocPrint(allocator, "invalid --llm-temperature value '{s}'", .{raw});
                return error.InvalidCliArgs;
            };
            if (!std.math.isFinite(val) or val < 0) {
                err_out.* = try std.fmt.allocPrint(allocator, "--llm-temperature must be a non-negative finite number, got '{s}'", .{raw});
                return error.InvalidCliArgs;
            }
            config.llm_temperature = val;
        } else if (std.mem.eql(u8, arg, "--llm-max-tokens")) {
            const raw = try requireFlagValue(allocator, args, &i, arg, err_out);
            const val = std.fmt.parseInt(u32, raw, 10) catch {
                err_out.* = try std.fmt.allocPrint(allocator, "invalid --llm-max-tokens value '{s}'", .{raw});
                return error.InvalidCliArgs;
            };
            if (val == 0) {
                err_out.* = "--llm-max-tokens must be positive";
                return error.InvalidCliArgs;
            }
            config.llm_max_tokens = val;
        } else if (std.mem.eql(u8, arg, "--vector-dimensions")) {
            const raw = try requireFlagValue(allocator, args, &i, arg, err_out);
            const val = std.fmt.parseInt(u16, raw, 10) catch {
                err_out.* = try std.fmt.allocPrint(allocator, "invalid --vector-dimensions value '{s}'", .{raw});
                return error.InvalidCliArgs;
            };
            if (val == 0 or val > 4096) {
                err_out.* = "--vector-dimensions must be between 1 and 4096";
                return error.InvalidCliArgs;
            }
            config.vector_dimensions = val;
        } else if (std.mem.eql(u8, arg, "--page-size")) {
            const raw = try requireFlagValue(allocator, args, &i, arg, err_out);
            const val = std.fmt.parseInt(u32, raw, 10) catch {
                err_out.* = try std.fmt.allocPrint(allocator, "invalid --page-size value '{s}'", .{raw});
                return error.InvalidCliArgs;
            };
            if (val < 512) {
                err_out.* = "--page-size must be at least 512";
                return error.InvalidCliArgs;
            }
            config.page_size = val;
        } else if (std.mem.eql(u8, arg, "--embedding-provider")) {
            config.embedding_provider = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--embedding-url")) {
            config.embedding_url = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--embedding-model")) {
            config.embedding_model = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--embedding-api-key")) {
            config.embedding_api_key = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--answer-provider")) {
            config.answer_provider = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--answer-url")) {
            config.answer_url = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--answer-model")) {
            config.answer_model = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--expand-provider") or std.mem.eql(u8, arg, "--expansion-provider")) {
            config.expand_provider = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--expand-url") or std.mem.eql(u8, arg, "--expansion-url")) {
            config.expand_url = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--expand-model") or std.mem.eql(u8, arg, "--expansion-model")) {
            config.expand_model = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--entity-provider")) {
            config.entity_provider = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--entity-url")) {
            config.entity_url = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--entity-model")) {
            config.entity_model = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--extract-provider")) {
            config.extract_provider = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--extract-url")) {
            config.extract_url = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--extract-model")) {
            config.extract_model = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--pattern-provider")) {
            config.pattern_provider = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--pattern-url")) {
            config.pattern_url = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--pattern-model")) {
            config.pattern_model = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--consolidate")) {
            const raw = try requireFlagValue(allocator, args, &i, arg, err_out);
            config.consolidate = try validateSwitchValue(allocator, arg, raw, err_out);
        } else if (std.mem.eql(u8, arg, "--cognition-mode")) {
            const raw = try requireFlagValue(allocator, args, &i, arg, err_out);
            if (cognition.CognitionMode.parse(raw) == null) {
                err_out.* = try std.fmt.allocPrint(allocator, "invalid --cognition-mode '{s}'; expected auto, llm-only, or deterministic", .{raw});
                return error.InvalidCliArgs;
            }
            config.cognition_mode = raw;
        } else if (std.mem.eql(u8, arg, "--background")) {
            const raw = try requireFlagValue(allocator, args, &i, arg, err_out);
            config.background = try validateSwitchValue(allocator, arg, raw, err_out);
        } else if (std.mem.eql(u8, arg, "--worker-interval-ms")) {
            const raw = try requireFlagValue(allocator, args, &i, arg, err_out);
            const val = std.fmt.parseInt(u32, raw, 10) catch {
                err_out.* = try std.fmt.allocPrint(allocator, "invalid --worker-interval-ms value '{s}'", .{raw});
                return error.InvalidCliArgs;
            };
            if (val == 0) {
                err_out.* = "--worker-interval-ms must be positive";
                return error.InvalidCliArgs;
            }
            config.worker_interval_ms = val;
        } else if (std.mem.eql(u8, arg, "--reranker-url")) {
            config.reranker_url = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--reranker-model")) {
            config.reranker_model = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--reranker-api-key")) {
            config.reranker_api_key = try requireFlagValue(allocator, args, &i, arg, err_out);
        } else if (std.mem.eql(u8, arg, "--reranker-timeout-ms")) {
            const raw = try requireFlagValue(allocator, args, &i, arg, err_out);
            const val = std.fmt.parseInt(u32, raw, 10) catch {
                err_out.* = try std.fmt.allocPrint(allocator, "invalid --reranker-timeout-ms value '{s}'", .{raw});
                return error.InvalidCliArgs;
            };
            if (val == 0) {
                err_out.* = "--reranker-timeout-ms must be positive";
                return error.InvalidCliArgs;
            }
            config.reranker_timeout_ms = val;
        } else if (std.mem.eql(u8, arg, "--mount")) {
            const mount_val = try requireFlagValue(allocator, args, &i, arg, err_out);
            try mount_paths.append(allocator, mount_val);
        } else if (command_args.items.len == 0 and std.mem.startsWith(u8, arg, "-")) {
            err_out.* = try std.fmt.allocPrint(allocator, "unknown option '{s}'", .{arg});
            return error.InvalidCliArgs;
        } else {
            try command_args.append(allocator, args[i]);
        }
    }

    config.mount_paths = try mount_paths.toOwnedSlice(allocator);
    return .{
        .config = config,
        .command_args = try command_args.toOwnedSlice(allocator),
    };
}

fn loadFileConfig(
    io: std.Io,
    allocator: std.mem.Allocator,
    environ_map: *std.process.Environ.Map,
    explicit_path: ?[]const u8,
) !FileConfig {
    if (explicit_path) |path| {
        const content = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64 * 1024));
        return parseFileConfig(allocator, environ_map, content);
    }

    if (std.Io.Dir.cwd().readFileAlloc(io, "quipu.yaml", allocator, .limited(64 * 1024))) |content| {
        return parseFileConfig(allocator, environ_map, content);
    } else |_| {}

    if (environ_map.get("HOME")) |home| {
        const path = try std.fmt.allocPrint(allocator, "{s}/.quipu/config.yaml", .{home});
        if (std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64 * 1024))) |content| {
            return parseFileConfig(allocator, environ_map, content);
        } else |_| {}
    }
    return .{};
}

fn parseFileConfig(
    allocator: std.mem.Allocator,
    environ_map: *std.process.Environ.Map,
    content: []const u8,
) !FileConfig {
    var config = FileConfig{};
    var section: []const u8 = "";
    var lines = std.mem.splitScalar(u8, content, '\n');
    while (lines.next()) |raw_line| {
        const line_no_cr = std.mem.trimEnd(u8, raw_line, "\r");
        const trimmed = std.mem.trim(u8, line_no_cr, " \t");
        if (trimmed.len == 0 or trimmed[0] == '#') continue;
        const indent = line_no_cr.len - std.mem.trimStart(u8, line_no_cr, " ").len;
        const colon = std.mem.indexOfScalar(u8, trimmed, ':') orelse continue;
        const key = std.mem.trim(u8, trimmed[0..colon], " \t\"'");
        const raw_value = std.mem.trim(u8, trimmed[colon + 1 ..], " \t");
        if (raw_value.len == 0) {
            if (indent == 0) {
                section = key;
            } else if (std.mem.eql(u8, section, "providers") and indent == 2 and
                (std.mem.eql(u8, key, "primary") or std.mem.eql(u8, key, "default")))
            {
                section = "providers.primary";
            }
            continue;
        }
        if (indent == 0) {
            section = "";
        }
        const value = try yamlScalar(allocator, environ_map, raw_value);
        if (value == null) continue;
        if (indent == 0) {
            if (std.mem.eql(u8, key, "db") or std.mem.eql(u8, key, "db_path") or std.mem.eql(u8, key, "dbPath")) config.db_path = value.?;
            if (std.mem.eql(u8, key, "encryption_key") or std.mem.eql(u8, key, "encryptionKey")) config.encryption_key = value.?;
            if (std.mem.eql(u8, key, "socket") or std.mem.eql(u8, key, "socket_path") or std.mem.eql(u8, key, "socketPath")) config.socket_path = value.?;
            if (std.mem.eql(u8, key, "http") or std.mem.eql(u8, key, "http_listen") or std.mem.eql(u8, key, "httpListen")) config.http_listen = value.?;
            if (std.mem.eql(u8, key, "background")) config.background = value.?;
            if (std.mem.eql(u8, key, "consolidate")) config.consolidate = value.?;
            if (std.mem.eql(u8, key, "cognition_mode") or std.mem.eql(u8, key, "cognitionMode")) config.cognition_mode = value.?;
            if (std.mem.eql(u8, key, "workspace_root") or std.mem.eql(u8, key, "workspaceRoot")) config.workspace_root = value.?;
            if (std.mem.eql(u8, key, "worker_interval_ms") or std.mem.eql(u8, key, "workerIntervalMs")) {
                const parsed = std.fmt.parseInt(u32, value.?, 10) catch null;
                if (parsed) |ms| if (ms > 0) {
                    config.worker_interval_ms = ms;
                };
            }
            if (std.mem.eql(u8, key, "embedding_provider") or std.mem.eql(u8, key, "embeddingProvider")) config.embedding_provider = value.?;
            if (std.mem.eql(u8, key, "embedding_model") or std.mem.eql(u8, key, "embeddingModel")) config.embedding_model = value.?;
            if (std.mem.eql(u8, key, "embedding_url") or std.mem.eql(u8, key, "embeddingUrl")) config.embedding_url = value.?;
            if (std.mem.eql(u8, key, "embedding_api_key") or std.mem.eql(u8, key, "embeddingApiKey")) config.embedding_api_key = value.?;
            if (std.mem.eql(u8, key, "vector_dimensions") or std.mem.eql(u8, key, "vectorDimensions")) {
                config.vector_dimensions = std.fmt.parseInt(u16, value.?, 10) catch null;
            }
            if (std.mem.eql(u8, key, "page_size") or std.mem.eql(u8, key, "pageSize")) {
                config.page_size = std.fmt.parseInt(u32, value.?, 10) catch null;
            }
        } else if ((std.mem.eql(u8, section, "llm") and indent >= 2) or
            (std.mem.eql(u8, section, "providers.primary") and indent >= 4))
        {
            if (std.mem.eql(u8, key, "provider") or std.mem.eql(u8, key, "service")) config.llm_provider = value.?;
            if (std.mem.eql(u8, key, "model")) config.llm_model = value.?;
            if (std.mem.eql(u8, key, "api_key") or std.mem.eql(u8, key, "apiKey")) config.llm_api_key = value.?;
            if (std.mem.eql(u8, key, "base_url") or std.mem.eql(u8, key, "baseUrl") or std.mem.eql(u8, key, "url")) config.llm_url = value.?;
            if (std.mem.eql(u8, key, "temperature")) config.llm_temperature = std.fmt.parseFloat(f32, value.?) catch null;
            if (std.mem.eql(u8, key, "max_tokens") or std.mem.eql(u8, key, "maxTokens")) config.llm_max_tokens = std.fmt.parseInt(u32, value.?, 10) catch null;
        } else if (std.mem.eql(u8, section, "embedding") and indent >= 2) {
            if (std.mem.eql(u8, key, "provider") or std.mem.eql(u8, key, "service")) config.embedding_provider = value.?;
            if (std.mem.eql(u8, key, "model")) config.embedding_model = value.?;
            if (std.mem.eql(u8, key, "api_key") or std.mem.eql(u8, key, "apiKey")) config.embedding_api_key = value.?;
            if (std.mem.eql(u8, key, "base_url") or std.mem.eql(u8, key, "baseUrl") or std.mem.eql(u8, key, "url")) config.embedding_url = value.?;
            if (std.mem.eql(u8, key, "dimensions") or std.mem.eql(u8, key, "vector_dimensions") or std.mem.eql(u8, key, "vectorDimensions")) {
                config.vector_dimensions = std.fmt.parseInt(u16, value.?, 10) catch config.vector_dimensions;
            }
        } else if (std.mem.eql(u8, section, "reranker") and indent >= 2) {
            if (std.mem.eql(u8, key, "url") or std.mem.eql(u8, key, "base_url") or std.mem.eql(u8, key, "baseUrl")) config.reranker_url = value.?;
            if (std.mem.eql(u8, key, "model")) config.reranker_model = value.?;
            if (std.mem.eql(u8, key, "api_key") or std.mem.eql(u8, key, "apiKey")) config.reranker_api_key = value.?;
            if (std.mem.eql(u8, key, "timeout_ms") or std.mem.eql(u8, key, "timeoutMs")) {
                config.reranker_timeout_ms = std.fmt.parseInt(u32, value.?, 10) catch null;
            }
        }
    }
    return config;
}

fn yamlScalar(allocator: std.mem.Allocator, environ_map: *std.process.Environ.Map, raw_value: []const u8) !?[]const u8 {
    var value = std.mem.trim(u8, raw_value, " \t");
    if (std.mem.indexOf(u8, value, " #")) |comment_start| {
        value = std.mem.trim(u8, value[0..comment_start], " \t");
    }
    if ((std.mem.startsWith(u8, value, "\"") and std.mem.endsWith(u8, value, "\"")) or
        (std.mem.startsWith(u8, value, "'") and std.mem.endsWith(u8, value, "'")))
    {
        value = value[1 .. value.len - 1];
    }
    if (std.mem.startsWith(u8, value, "${") and std.mem.endsWith(u8, value, "}")) {
        const env_key = value[2 .. value.len - 1];
        return environ_map.get(env_key);
    }
    return try allocator.dupe(u8, value);
}

fn latticeOptionsFromConfig(
    allocator: std.mem.Allocator,
    io: std.Io,
    environ_map: *std.process.Environ.Map,
    config: RuntimeConfig,
    file_config: FileConfig,
    inspect_existing_db: bool,
) !LatticeOptions {
    if (comptime !build_options.enable_lattice) {
        return .{};
    }
    const provider_name = config.embedding_provider orelse
        environ_map.get("QUIPU_EMBEDDING_PROVIDER") orelse
        file_config.embedding_provider orelse
        "hash";
    const provider = try parseEmbeddingProvider(provider_name);
    const is_openrouter = isProviderName(provider_name, "openrouter");
    const is_openai = isProviderName(provider_name, "openai");
    const is_ollama = provider == .ollama;
    const is_local = provider == .local;
    const hosted_openai_embeddings = provider == .openai_compatible and (is_openrouter or is_openai);
    const embedding_model = config.embedding_model orelse
        (if (is_ollama) environ_map.get("OLLAMA_EMBEDDING_MODEL") else null) orelse
        (if (is_local) environ_map.get("LATTICE_EMBED_MODEL") else null) orelse
        environ_map.get("QUIPU_EMBEDDING_MODEL") orelse
        (if (is_openrouter) environ_map.get("OPENROUTER_EMBEDDING_MODEL") else null) orelse
        (if (is_openai) environ_map.get("OPENAI_EMBEDDING_MODEL") else null) orelse
        file_config.embedding_model orelse
        if (is_ollama)
            "nomic-embed-text"
        else if (is_local)
            lattice_storage.default_local_embedding_model
        else if (provider == .openai_compatible and is_openrouter)
            "openai/text-embedding-3-small"
        else if (provider == .openai_compatible and (is_openai or isProviderName(provider_name, "openai-compatible") or isProviderName(provider_name, "http")))
            "text-embedding-3-small"
        else
            "lattice_hash_embed";
    const configured_dimensions = config.vector_dimensions orelse
        envU16(environ_map, "QUIPU_VECTOR_DIMENSIONS") orelse
        (if (is_openrouter) envU16(environ_map, "OPENROUTER_EMBEDDING_DIMENSIONS") else null) orelse
        (if (is_openai) envU16(environ_map, "OPENAI_EMBEDDING_DIMENSIONS") else null) orelse
        (if (is_ollama) envU16(environ_map, "OLLAMA_EMBEDDING_DIMENSIONS") else null) orelse
        file_config.vector_dimensions;
    const existing_db_dimensions: ?u16 = if ((is_ollama or is_local) and configured_dimensions == null and inspect_existing_db and config.db_path != null)
        lattice_storage.LatticeAdapter.storedVectorDimensions(io, config.db_path.?)
    else
        null;
    const local_model_dimensions: ?u16 = if (is_local and configured_dimensions == null and existing_db_dimensions == null)
        lattice_storage.localEmbeddingDimensions(allocator, embedding_model, false)
    else
        null;
    // Hosted models, built-in local GGUF models, and local Ollama default to
    // their native widths; existing local/Ollama stores preserve recorded widths.
    const vector_dimensions = configured_dimensions orelse
        existing_db_dimensions orelse
        local_model_dimensions orelse
        if (is_ollama)
            default_ollama_embedding_dimensions
        else if (is_local)
            default_local_embedding_dimensions
        else if (hosted_openai_embeddings)
            default_hosted_embedding_dimensions
        else
            @as(u16, 128);
    const requested_page_size = config.page_size orelse
        envU32(environ_map, "QUIPU_LATTICE_PAGE_SIZE") orelse
        file_config.page_size orelse
        @as(u32, 4096);
    const page_size = normalizePageSize(@max(requested_page_size, pageSizeForVectorDimensions(vector_dimensions)));
    const embedding_url: []const u8 = if (is_ollama) blk: {
        if (config.embedding_url) |raw| break :blk try lattice_storage.normalizeOllamaEmbeddingUrl(allocator, raw, false);
        if (environ_map.get("OLLAMA_EMBEDDING_URL")) |raw| break :blk try lattice_storage.normalizeOllamaEmbeddingUrl(allocator, raw, false);
        if (environ_map.get("QUIPU_EMBEDDING_URL")) |raw| break :blk try lattice_storage.normalizeOllamaEmbeddingUrl(allocator, raw, false);
        if (environ_map.get("OLLAMA_BASE_URL")) |raw| break :blk try lattice_storage.normalizeOllamaEmbeddingUrl(allocator, raw, true);
        if (file_config.embedding_url) |raw| break :blk try lattice_storage.normalizeOllamaEmbeddingUrl(allocator, raw, false);
        break :blk lattice_storage.default_ollama_embedding_url;
    } else config.embedding_url orelse
        environ_map.get("QUIPU_EMBEDDING_URL") orelse
        (if (is_openrouter) environ_map.get("OPENROUTER_EMBEDDING_URL") else null) orelse
        (if (is_openai) environ_map.get("OPENAI_EMBEDDING_URL") else null) orelse
        file_config.embedding_url orelse
        if (provider == .openai_compatible and is_openai)
            "https://api.openai.com/v1/embeddings"
        else
            "https://openrouter.ai/api/v1/embeddings";
    const embedding_api_key = config.embedding_api_key orelse
        environ_map.get("QUIPU_EMBEDDING_API_KEY") orelse
        file_config.embedding_api_key orelse
        if (is_ollama)
            environ_map.get("OLLAMA_API_KEY")
        else if (is_openai)
            environ_map.get("OPENAI_API_KEY")
        else if (is_openrouter)
            environ_map.get("OPENROUTER_API_KEY")
        else
            (environ_map.get("OPENAI_API_KEY") orelse environ_map.get("OPENROUTER_API_KEY"));
    if (provider == .openai_compatible and is_openrouter and embedding_api_key == null) {
        return error.MissingOpenRouterApiKey;
    }
    if (provider == .openai_compatible and is_openai and embedding_api_key == null) {
        return error.MissingOpenAiApiKey;
    }
    const encryption_key = config.encryption_key orelse
        environ_map.get("QUIPU_ENCRYPTION_KEY") orelse
        environ_map.get("LATTICE_ENCRYPTION_KEY") orelse
        file_config.encryption_key;
    return .{
        .io = io,
        .page_size = page_size,
        .vector_dimensions = vector_dimensions,
        .adopt_existing_dimensions = (is_ollama or is_local) and configured_dimensions == null and inspect_existing_db,
        .encryption_key = encryption_key,
        .embedding_provider = provider,
        .embedding_url = embedding_url,
        .embedding_model = embedding_model,
        .embedding_api_key = embedding_api_key,
        .embedding_request_dimensions = hosted_openai_embeddings and configured_dimensions != null,
        .skip_close = envBool(environ_map, "QUIPU_LATTICE_SKIP_CLOSE"),
    };
}

fn runtimeOptionsFromConfig(
    io: std.Io,
    allocator: std.mem.Allocator,
    environ_map: *std.process.Environ.Map,
    config: RuntimeConfig,
    file_config: FileConfig,
) runtime_mod.RuntimeOptions {
    var ollama_probe_cache: ?bool = null;
    return .{
        .io = io,
        .environ_map = environ_map,
        .answer_provider = providerEndpointFromConfig(
            allocator,
            io,
            environ_map,
            .answer,
            config.answer_provider,
            config.answer_url,
            config.answer_model,
            config,
            file_config,
            "QUIPU_ANSWER_PROVIDER",
            "QUIPU_ANSWER_URL",
            "QUIPU_ANSWER_MODEL",
            "OPENROUTER_ANSWER_MODEL",
            "openai/gpt-4o",
            &ollama_probe_cache,
        ),
        .expansion_provider = expansionEndpointFromConfig(allocator, io, environ_map, config, file_config, &ollama_probe_cache),
        .entity_provider = entityEndpointFromConfig(allocator, io, environ_map, config, file_config, &ollama_probe_cache),
        // LLM fact extraction (`quipu jobs run extract`); falls back to the
        // shared --llm-* settings like the answer provider.
        .extract_provider = providerEndpointFromConfig(
            allocator,
            io,
            environ_map,
            .extract,
            config.extract_provider,
            config.extract_url,
            config.extract_model,
            config,
            file_config,
            "QUIPU_EXTRACT_PROVIDER",
            "QUIPU_EXTRACT_URL",
            "QUIPU_EXTRACT_MODEL",
            "OPENROUTER_EXTRACT_MODEL",
            "openai/gpt-4o-mini",
            &ollama_probe_cache,
        ),
        .pattern_provider = patternEndpointFromConfig(allocator, io, environ_map, config, file_config, &ollama_probe_cache),
        .reranker = rerankerEndpointFromConfig(allocator, environ_map, config, file_config),
        .cognition_mode = cognition.CognitionMode.parse(
            config.cognition_mode orelse
                environ_map.get("QUIPU_COGNITION_MODE") orelse
                file_config.cognition_mode,
        ) orelse .auto,
        .workspace_root = config.workspace_root orelse
            environ_map.get("QUIPU_WORKSPACE_ROOT") orelse
            file_config.workspace_root,
    };
}

fn entityEndpointFromConfig(
    allocator: std.mem.Allocator,
    io: std.Io,
    environ_map: *std.process.Environ.Map,
    config: RuntimeConfig,
    file_config: FileConfig,
    ollama_probe_cache: *?bool,
) providers.ProviderEndpoint {
    const provider = config.entity_provider orelse environ_map.get("QUIPU_ENTITY_PROVIDER");
    const url = config.entity_url orelse environ_map.get("QUIPU_ENTITY_URL");
    const model = config.entity_model orelse environ_map.get("QUIPU_ENTITY_MODEL");
    if (provider == null and url == null and model == null) return .{};
    return providerEndpointFromConfig(
        allocator,
        io,
        environ_map,
        .entity,
        provider,
        url,
        model,
        config,
        file_config,
        "QUIPU_ENTITY_PROVIDER",
        "QUIPU_ENTITY_URL",
        "QUIPU_ENTITY_MODEL",
        "OPENROUTER_ENTITY_MODEL",
        "openai/gpt-4o-mini",
        ollama_probe_cache,
    );
}

/// The provider for pattern jobs. With no `--pattern-*` flag or
/// `QUIPU_PATTERN_*` variable it stays unset and the runtime uses the extract
/// provider. A model or URL alone keeps the extract provider for the rest,
/// so `--pattern-model` picks a stronger model on the same endpoint.
fn patternEndpointFromConfig(
    allocator: std.mem.Allocator,
    io: std.Io,
    environ_map: *std.process.Environ.Map,
    config: RuntimeConfig,
    file_config: FileConfig,
    ollama_probe_cache: *?bool,
) providers.ProviderEndpoint {
    const provider = config.pattern_provider orelse environ_map.get("QUIPU_PATTERN_PROVIDER");
    const url = config.pattern_url orelse environ_map.get("QUIPU_PATTERN_URL");
    const model = config.pattern_model orelse environ_map.get("QUIPU_PATTERN_MODEL");
    if (provider == null and url == null and model == null) return .{};
    const same_provider = provider == null;
    return providerEndpointFromConfig(
        allocator,
        io,
        environ_map,
        .pattern,
        provider orelse config.extract_provider orelse environ_map.get("QUIPU_EXTRACT_PROVIDER"),
        url orelse if (same_provider) config.extract_url orelse environ_map.get("QUIPU_EXTRACT_URL") else null,
        model orelse if (same_provider) config.extract_model orelse environ_map.get("QUIPU_EXTRACT_MODEL") else null,
        config,
        file_config,
        "QUIPU_PATTERN_PROVIDER",
        "QUIPU_PATTERN_URL",
        "QUIPU_PATTERN_MODEL",
        "OPENROUTER_PATTERN_MODEL",
        "openai/gpt-4o",
        ollama_probe_cache,
    );
}

/// The provider for `options.queryExpansion: "llm"`. With no `--expand-*`
/// flag or `QUIPU_EXPAND_*` variable it stays unset and the runtime uses the
/// answer provider. A model or URL alone keeps the answer provider for the
/// rest, so `--expand-model` picks a cheaper model on the same endpoint.
fn expansionEndpointFromConfig(
    allocator: std.mem.Allocator,
    io: std.Io,
    environ_map: *std.process.Environ.Map,
    config: RuntimeConfig,
    file_config: FileConfig,
    ollama_probe_cache: *?bool,
) providers.ProviderEndpoint {
    const provider = config.expand_provider orelse environ_map.get("QUIPU_EXPAND_PROVIDER");
    const url = config.expand_url orelse environ_map.get("QUIPU_EXPAND_URL");
    const model = config.expand_model orelse environ_map.get("QUIPU_EXPAND_MODEL");
    if (provider == null and url == null and model == null) return .{};
    const same_provider = provider == null;
    return providerEndpointFromConfig(
        allocator,
        io,
        environ_map,
        .expand,
        provider orelse config.answer_provider orelse environ_map.get("QUIPU_ANSWER_PROVIDER"),
        url orelse if (same_provider) config.answer_url orelse environ_map.get("QUIPU_ANSWER_URL") else null,
        model orelse if (same_provider) config.answer_model orelse environ_map.get("QUIPU_ANSWER_MODEL") else null,
        config,
        file_config,
        "QUIPU_EXPAND_PROVIDER",
        "QUIPU_EXPAND_URL",
        "QUIPU_EXPAND_MODEL",
        "OPENROUTER_EXPAND_MODEL",
        "openai/gpt-4o-mini",
        ollama_probe_cache,
    );
}

const LocalLatticeRerankContext = struct {
    model: ?[]const u8 = null,

    fn call(ctx_ptr: ?*anyopaque, alloc: std.mem.Allocator, request: providers.RerankRequest) anyerror![]providers.RerankResult {
        if (comptime !build_options.enable_lattice) return error.ProviderUnavailable;
        const self: *const LocalLatticeRerankContext = if (ctx_ptr) |p| @ptrCast(@alignCast(p)) else &.{};
        return lattice_storage.localRerank(alloc, self.model, request);
    }
};

/// The optional cross-encoder reranker: either LatticeDB 0.24.0's built-in
/// local GGUF engine (`--reranker-url local` or `local://<model>`), or a
/// Cohere/Jina-compatible `/rerank` HTTP endpoint.
fn rerankerEndpointFromConfig(
    allocator: std.mem.Allocator,
    environ_map: *std.process.Environ.Map,
    config: RuntimeConfig,
    file_config: FileConfig,
) providers.ProviderEndpoint {
    const url = config.reranker_url orelse environ_map.get("QUIPU_RERANKER_URL") orelse file_config.reranker_url orelse return .{};
    if (url.len == 0) return .{};
    const configured_model = config.reranker_model orelse environ_map.get("QUIPU_RERANKER_MODEL") orelse file_config.reranker_model;
    if (build_options.enable_lattice and (std.ascii.eqlIgnoreCase(url, "local") or std.mem.startsWith(u8, url, "local://"))) {
        const url_model: ?[]const u8 = if (std.mem.startsWith(u8, url, "local://") and url.len > "local://".len)
            url["local://".len..]
        else
            null;
        const resolved_model = configured_model orelse url_model;
        const ctx = allocator.create(LocalLatticeRerankContext) catch return .{};
        ctx.* = .{ .model = resolved_model };
        return .{
            .kind = .callback,
            .name = "lattice-local-reranker",
            .model = resolved_model orelse "ms-marco-minilm",
            .rerank_callback = .{
                .context = ctx,
                .rerank = LocalLatticeRerankContext.call,
            },
        };
    }
    return .{
        .kind = .http,
        .name = "reranker",
        .url = url,
        .model = configured_model,
        .api_key = config.reranker_api_key orelse environ_map.get("QUIPU_RERANKER_API_KEY") orelse file_config.reranker_api_key,
        .timeout_ms = config.reranker_timeout_ms orelse
            envU32(environ_map, "QUIPU_RERANKER_TIMEOUT_MS") orelse
            file_config.reranker_timeout_ms orelse
            default_reranker_timeout_ms,
    };
}

fn providerEndpointFromConfig(
    allocator: std.mem.Allocator,
    io: std.Io,
    environ_map: *std.process.Environ.Map,
    role: ProviderRole,
    cli_provider: ?[]const u8,
    cli_url: ?[]const u8,
    cli_model: ?[]const u8,
    config: RuntimeConfig,
    file_config: FileConfig,
    provider_env: []const u8,
    url_env: []const u8,
    model_env: []const u8,
    openrouter_model_env: []const u8,
    default_model: []const u8,
    ollama_probe_cache: *?bool,
) providers.ProviderEndpoint {
    const provider_name = cli_provider orelse
        config.llm_provider orelse
        environ_map.get(provider_env) orelse
        environ_map.get("QUIPU_LLM_PROVIDER") orelse
        file_config.llm_provider orelse
        detectProviderFromEnv(environ_map) orelse blk: {
        if (ollama_probe_cache.* == null) {
            ollama_probe_cache.* = ollamaAvailable(allocator, io);
        }
        break :blk if (ollama_probe_cache.*.?) "ollama" else "none";
    };
    if (isProviderName(provider_name, "none") or isProviderName(provider_name, "off") or isProviderName(provider_name, "disabled")) {
        return .{ .kind = .none, .name = "none" };
    }
    if (isProviderName(provider_name, "deterministic") or isProviderName(provider_name, "fixture")) {
        return .{ .kind = .deterministic, .name = "deterministic" };
    }
    const defaults = providerDefaults(provider_name, default_model);
    const url = cli_url orelse
        config.llm_url orelse
        environ_map.get(url_env) orelse
        environ_map.get("QUIPU_LLM_URL") orelse
        environ_map.get("QUIPU_LLM_BASE_URL") orelse
        providerSpecificUrlEnv(environ_map, provider_name) orelse
        file_config.llm_url orelse
        defaults.url;
    const model = cli_model orelse
        config.llm_model orelse
        environ_map.get(model_env) orelse
        environ_map.get("QUIPU_LLM_MODEL") orelse
        (if (isProviderName(defaults.name, "openrouter")) environ_map.get(openrouter_model_env) else null) orelse
        providerSpecificModelEnv(environ_map, provider_name, role) orelse
        file_config.llm_model orelse
        defaults.model;
    const provider_api_key: ?[]const u8 = if (isProviderName(defaults.name, "google"))
        (environ_map.get("GOOGLE_API_KEY") orelse environ_map.get("GEMINI_API_KEY"))
    else if (defaults.api_key_env) |key|
        environ_map.get(key)
    else
        null;
    const api_key = config.llm_api_key orelse
        environ_map.get("QUIPU_LLM_API_KEY") orelse
        environ_map.get("QUIPU_MODEL_API_KEY") orelse
        (if (isProviderName(defaults.name, "openrouter")) environ_map.get("QUIPU_OPENROUTER_API_KEY") else null) orelse
        provider_api_key orelse
        file_config.llm_api_key;
    return .{
        .kind = .http,
        .name = defaults.name,
        .format = defaults.format,
        .url = url,
        .model = model,
        .api_key = api_key,
        .temperature = config.llm_temperature orelse envF32(environ_map, "QUIPU_LLM_TEMPERATURE") orelse file_config.llm_temperature orelse 0,
        .max_tokens = config.llm_max_tokens orelse envU32(environ_map, "QUIPU_LLM_MAX_TOKENS") orelse file_config.llm_max_tokens,
        .capabilities = defaults.capabilities,
        .timeout_ms = default_chat_timeout_ms,
    };
}

fn providerDefaults(provider_name: []const u8, fallback_model: []const u8) ProviderDefaults {
    if (isProviderName(provider_name, "openai")) return .{
        .name = "openai",
        .url = "https://api.openai.com/v1/chat/completions",
        .model = "gpt-4o",
        .api_key_env = "OPENAI_API_KEY",
        .capabilities = .{ .supports_vision = true, .supports_json_mode = true, .supports_streaming = true, .supports_tools = true, .max_context_length = 128000 },
    };
    if (isProviderName(provider_name, "anthropic")) return .{
        .name = "anthropic",
        .format = .anthropic_messages,
        .url = "https://api.anthropic.com/v1/messages",
        .model = "claude-sonnet-4-20250514",
        .api_key_env = "ANTHROPIC_API_KEY",
        .capabilities = .{ .supports_vision = true, .supports_json_mode = true, .supports_streaming = true, .supports_tools = true, .max_context_length = 200000 },
    };
    if (isProviderName(provider_name, "google") or isProviderName(provider_name, "gemini")) return .{
        .name = "google",
        .format = .google_gemini,
        .url = "https://generativelanguage.googleapis.com/v1beta",
        .model = "gemini-2.0-flash",
        .api_key_env = "GOOGLE_API_KEY",
        .capabilities = .{ .supports_vision = true, .supports_json_mode = true, .supports_streaming = true, .supports_tools = true, .max_context_length = 1000000 },
    };
    if (isProviderName(provider_name, "openrouter")) return .{
        .name = "openrouter",
        .url = "https://openrouter.ai/api/v1/chat/completions",
        .model = fallback_model,
        .api_key_env = "OPENROUTER_API_KEY",
        .capabilities = .{ .supports_vision = true, .supports_json_mode = true, .supports_streaming = true, .supports_tools = true },
    };
    if (isProviderName(provider_name, "azure") or isProviderName(provider_name, "azure-openai")) return .{
        .name = "azure",
        .url = null,
        .model = fallback_model,
        .api_key_env = "AZURE_OPENAI_API_KEY",
        .capabilities = .{ .supports_vision = true, .supports_json_mode = true, .supports_streaming = true, .supports_tools = true },
    };
    if (isProviderName(provider_name, "groq")) return .{
        .name = "groq",
        .url = "https://api.groq.com/openai/v1/chat/completions",
        .model = "llama-3.3-70b-versatile",
        .api_key_env = "GROQ_API_KEY",
        .capabilities = .{ .supports_json_mode = true, .supports_streaming = true, .supports_tools = true },
    };
    if (isProviderName(provider_name, "ollama")) return .{
        .name = "ollama",
        .url = "http://localhost:11434/v1/chat/completions",
        .model = "llama3.3",
        .api_key_env = null,
        .capabilities = .{ .supports_streaming = true },
    };
    if (isProviderName(provider_name, "together")) return .{
        .name = "together",
        .url = "https://api.together.xyz/v1/chat/completions",
        .model = "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        .api_key_env = "TOGETHER_API_KEY",
        .capabilities = .{ .supports_json_mode = true, .supports_streaming = true },
    };
    if (isProviderName(provider_name, "mistral")) return .{
        .name = "mistral",
        .url = "https://api.mistral.ai/v1/chat/completions",
        .model = "mistral-large-latest",
        .api_key_env = "MISTRAL_API_KEY",
        .capabilities = .{ .supports_json_mode = true, .supports_streaming = true, .supports_tools = true },
    };
    if (isProviderName(provider_name, "deepseek")) return .{
        .name = "deepseek",
        .url = "https://api.deepseek.com/chat/completions",
        .model = "deepseek-chat",
        .api_key_env = "DEEPSEEK_API_KEY",
        .capabilities = .{ .supports_json_mode = true, .supports_streaming = true },
    };
    if (isProviderName(provider_name, "kimi") or isProviderName(provider_name, "moonshot")) return .{
        .name = "kimi",
        .url = "https://api.moonshot.ai/v1/chat/completions",
        .model = "kimi-latest",
        .api_key_env = "MOONSHOT_API_KEY",
        .capabilities = .{ .supports_json_mode = true, .supports_streaming = true },
    };
    if (isProviderName(provider_name, "cohere")) return .{
        .name = "cohere",
        .format = .cohere_chat,
        .url = "https://api.cohere.com/v2/chat",
        .model = "command-a-03-2025",
        .api_key_env = "COHERE_API_KEY",
        .capabilities = .{ .supports_json_mode = true, .supports_streaming = true, .supports_tools = true },
    };
    return .{
        .name = provider_name,
        .url = null,
        .model = fallback_model,
        .api_key_env = "QUIPU_MODEL_API_KEY",
        .capabilities = .{ .supports_json_mode = true, .supports_streaming = true },
    };
}

fn detectProviderFromEnv(environ_map: *std.process.Environ.Map) ?[]const u8 {
    if (environ_map.get("OPENAI_API_KEY") != null) return "openai";
    if (environ_map.get("ANTHROPIC_API_KEY") != null) return "anthropic";
    if (environ_map.get("GOOGLE_API_KEY") != null or environ_map.get("GEMINI_API_KEY") != null) return "google";
    if (environ_map.get("OPENROUTER_API_KEY") != null) return "openrouter";
    if (environ_map.get("AZURE_OPENAI_API_KEY") != null) return "azure";
    if (environ_map.get("GROQ_API_KEY") != null) return "groq";
    if (environ_map.get("TOGETHER_API_KEY") != null) return "together";
    if (environ_map.get("MISTRAL_API_KEY") != null) return "mistral";
    if (environ_map.get("DEEPSEEK_API_KEY") != null) return "deepseek";
    if (environ_map.get("MOONSHOT_API_KEY") != null) return "kimi";
    if (environ_map.get("COHERE_API_KEY") != null) return "cohere";
    return null;
}

fn providerSpecificUrlEnv(environ_map: *std.process.Environ.Map, provider_name: []const u8) ?[]const u8 {
    if (isProviderName(provider_name, "openai")) return environ_map.get("OPENAI_CHAT_URL") orelse environ_map.get("OPENAI_BASE_URL");
    if (isProviderName(provider_name, "anthropic")) return environ_map.get("ANTHROPIC_MESSAGES_URL") orelse environ_map.get("ANTHROPIC_BASE_URL");
    if (isProviderName(provider_name, "google") or isProviderName(provider_name, "gemini")) return environ_map.get("GOOGLE_GENERATE_CONTENT_URL") orelse environ_map.get("GOOGLE_BASE_URL") orelse environ_map.get("GEMINI_BASE_URL");
    if (isProviderName(provider_name, "openrouter")) return environ_map.get("OPENROUTER_CHAT_URL") orelse environ_map.get("OPENROUTER_BASE_URL");
    if (isProviderName(provider_name, "azure") or isProviderName(provider_name, "azure-openai")) return environ_map.get("AZURE_OPENAI_CHAT_URL") orelse environ_map.get("AZURE_OPENAI_ENDPOINT");
    if (isProviderName(provider_name, "groq")) return environ_map.get("GROQ_CHAT_URL") orelse environ_map.get("GROQ_BASE_URL");
    if (isProviderName(provider_name, "ollama")) return environ_map.get("OLLAMA_CHAT_URL") orelse environ_map.get("OLLAMA_BASE_URL");
    if (isProviderName(provider_name, "together")) return environ_map.get("TOGETHER_CHAT_URL") orelse environ_map.get("TOGETHER_BASE_URL");
    if (isProviderName(provider_name, "mistral")) return environ_map.get("MISTRAL_CHAT_URL") orelse environ_map.get("MISTRAL_BASE_URL");
    if (isProviderName(provider_name, "deepseek")) return environ_map.get("DEEPSEEK_CHAT_URL") orelse environ_map.get("DEEPSEEK_BASE_URL");
    if (isProviderName(provider_name, "kimi") or isProviderName(provider_name, "moonshot")) return environ_map.get("MOONSHOT_CHAT_URL") orelse environ_map.get("MOONSHOT_BASE_URL");
    if (isProviderName(provider_name, "cohere")) return environ_map.get("COHERE_CHAT_URL") orelse environ_map.get("COHERE_BASE_URL");
    return environ_map.get("QUIPU_LLM_BASE_URL");
}

fn providerSpecificModelEnv(environ_map: *std.process.Environ.Map, provider_name: []const u8, role: ProviderRole) ?[]const u8 {
    const answer_role = role == .answer;
    const extract_role = role == .extract;
    if (isProviderName(provider_name, "openai")) return (if (answer_role) environ_map.get("OPENAI_ANSWER_MODEL") else if (extract_role) environ_map.get("OPENAI_EXTRACT_MODEL") else null) orelse environ_map.get("OPENAI_MODEL");
    if (isProviderName(provider_name, "anthropic")) return (if (answer_role) environ_map.get("ANTHROPIC_ANSWER_MODEL") else if (extract_role) environ_map.get("ANTHROPIC_EXTRACT_MODEL") else null) orelse environ_map.get("ANTHROPIC_MODEL");
    if (isProviderName(provider_name, "google") or isProviderName(provider_name, "gemini")) return (if (answer_role) environ_map.get("GOOGLE_ANSWER_MODEL") else if (extract_role) environ_map.get("GOOGLE_EXTRACT_MODEL") else null) orelse environ_map.get("GOOGLE_MODEL") orelse environ_map.get("GEMINI_MODEL");
    if (isProviderName(provider_name, "openrouter")) return (if (answer_role) environ_map.get("OPENROUTER_ANSWER_MODEL") else if (extract_role) environ_map.get("OPENROUTER_EXTRACT_MODEL") else null) orelse environ_map.get("OPENROUTER_MODEL");
    if (isProviderName(provider_name, "azure") or isProviderName(provider_name, "azure-openai")) return (if (answer_role) environ_map.get("AZURE_OPENAI_ANSWER_MODEL") else if (extract_role) environ_map.get("AZURE_OPENAI_EXTRACT_MODEL") else null) orelse environ_map.get("AZURE_OPENAI_DEPLOYMENT");
    if (isProviderName(provider_name, "groq")) return (if (answer_role) environ_map.get("GROQ_ANSWER_MODEL") else if (extract_role) environ_map.get("GROQ_EXTRACT_MODEL") else null) orelse environ_map.get("GROQ_MODEL");
    if (isProviderName(provider_name, "ollama")) return (if (answer_role) environ_map.get("OLLAMA_ANSWER_MODEL") else if (extract_role) environ_map.get("OLLAMA_EXTRACT_MODEL") else null) orelse environ_map.get("OLLAMA_MODEL");
    if (isProviderName(provider_name, "together")) return (if (answer_role) environ_map.get("TOGETHER_ANSWER_MODEL") else if (extract_role) environ_map.get("TOGETHER_EXTRACT_MODEL") else null) orelse environ_map.get("TOGETHER_MODEL");
    if (isProviderName(provider_name, "mistral")) return (if (answer_role) environ_map.get("MISTRAL_ANSWER_MODEL") else if (extract_role) environ_map.get("MISTRAL_EXTRACT_MODEL") else null) orelse environ_map.get("MISTRAL_MODEL");
    if (isProviderName(provider_name, "deepseek")) return (if (answer_role) environ_map.get("DEEPSEEK_ANSWER_MODEL") else if (extract_role) environ_map.get("DEEPSEEK_EXTRACT_MODEL") else null) orelse environ_map.get("DEEPSEEK_MODEL");
    if (isProviderName(provider_name, "kimi") or isProviderName(provider_name, "moonshot")) return (if (answer_role) environ_map.get("MOONSHOT_ANSWER_MODEL") else if (extract_role) environ_map.get("MOONSHOT_EXTRACT_MODEL") else null) orelse environ_map.get("MOONSHOT_MODEL");
    if (isProviderName(provider_name, "cohere")) return (if (answer_role) environ_map.get("COHERE_ANSWER_MODEL") else if (extract_role) environ_map.get("COHERE_EXTRACT_MODEL") else null) orelse environ_map.get("COHERE_MODEL");
    return null;
}

const OllamaProbeOutcome = union(enum) {
    available: bool,
    deadline: std.Io.Cancelable!void,
};

fn ollamaProbeOnce(allocator: std.mem.Allocator, io: std.Io) bool {
    var client = std.http.Client{ .allocator = allocator, .io = io };
    defer client.deinit();
    var response_body: std.Io.Writer.Allocating = .init(allocator);
    defer response_body.deinit();
    const result = client.fetch(.{
        .location = .{ .url = "http://localhost:11434/api/tags" },
        .method = .GET,
        .response_writer = &response_body.writer,
        .headers = .{ .user_agent = .{ .override = "quipu/0.1.0" } },
    }) catch return false;
    return result.status.class() == .success;
}

fn ollamaAvailable(allocator: std.mem.Allocator, io: std.Io) bool {
    var buffer: [2]OllamaProbeOutcome = undefined;
    var select = std.Io.Select(OllamaProbeOutcome).init(io, &buffer);
    defer while (select.cancel()) |_| {};
    select.concurrent(.available, ollamaProbeOnce, .{ allocator, io }) catch
        return ollamaProbeOnce(allocator, io);
    select.concurrent(.deadline, std.Io.sleep, .{ io, std.Io.Duration.fromMilliseconds(250), .awake }) catch {};
    return switch (select.await() catch return false) {
        .available => |ok| ok,
        .deadline => false,
    };
}

fn parseEmbeddingProvider(provider: []const u8) !LatticeEmbeddingProviderKind {
    if (isProviderName(provider, "hash") or isProviderName(provider, "lattice_hash_embed")) return .hash;
    if (isProviderName(provider, "local") or isProviderName(provider, "gguf") or isProviderName(provider, "lattice_local_embed")) return .local;
    if (isProviderName(provider, "ollama")) return .ollama;
    if (isProviderName(provider, "openrouter") or
        isProviderName(provider, "openai") or
        isProviderName(provider, "openai-compatible") or
        isProviderName(provider, "http"))
    {
        return .openai_compatible;
    }
    return error.InvalidEmbeddingProvider;
}

fn isProviderName(actual: []const u8, expected: []const u8) bool {
    return std.ascii.eqlIgnoreCase(actual, expected);
}

fn envU16(environ_map: *std.process.Environ.Map, key: []const u8) ?u16 {
    const value = environ_map.get(key) orelse return null;
    return std.fmt.parseInt(u16, value, 10) catch null;
}

fn envU32(environ_map: *std.process.Environ.Map, key: []const u8) ?u32 {
    const value = environ_map.get(key) orelse return null;
    return std.fmt.parseInt(u32, value, 10) catch null;
}

fn envF32(environ_map: *std.process.Environ.Map, key: []const u8) ?f32 {
    const value = environ_map.get(key) orelse return null;
    return std.fmt.parseFloat(f32, value) catch null;
}

/// Whether this invocation drains long-term jobs in the background.
/// Standalone `quipu serve` enables background workers automatically whenever
/// an HTTP extract provider is configured unless explicitly set to `off`;
/// `quipu serve-stdio` stays opt-in (`--background on` or `QUIPU_BACKGROUND=on`).
fn backgroundWorkersFromConfig(
    cmd_args: []const [:0]const u8,
    config: RuntimeConfig,
    file_config: FileConfig,
    environ_map: *std.process.Environ.Map,
    extract_provider: providers.ProviderEndpoint,
) bool {
    if (cmd_args.len == 0) return false;
    const command = cmd_args[0];
    const is_serve = std.mem.eql(u8, command, "serve");
    const is_serve_stdio = std.mem.eql(u8, command, "serve-stdio");
    if (!is_serve and !is_serve_stdio) return false;
    if (parseSwitchSetting(config.background orelse environ_map.get("QUIPU_BACKGROUND") orelse file_config.background)) |explicit| {
        return explicit;
    }
    return is_serve and extract_provider.kind == .http;
}

/// `--consolidate on|off` or `QUIPU_CONSOLIDATE=on|off`. Standalone `quipu serve`
/// enables consolidation automatically when an HTTP extract provider is
/// configured unless explicitly turned off.
fn consolidateFromConfig(
    cmd_args: []const [:0]const u8,
    config: RuntimeConfig,
    file_config: FileConfig,
    environ_map: *std.process.Environ.Map,
    extract_provider: providers.ProviderEndpoint,
) bool {
    if (parseSwitchSetting(config.consolidate orelse environ_map.get("QUIPU_CONSOLIDATE") orelse file_config.consolidate)) |explicit| {
        return explicit;
    }
    if (cmd_args.len > 0 and std.mem.eql(u8, cmd_args[0], "serve") and extract_provider.kind == .http) {
        return true;
    }
    return false;
}

fn parseSwitchSetting(setting: ?[]const u8) ?bool {
    const value = setting orelse return null;
    if (std.ascii.eqlIgnoreCase(value, "on") or
        std.ascii.eqlIgnoreCase(value, "1") or
        std.ascii.eqlIgnoreCase(value, "true") or
        std.ascii.eqlIgnoreCase(value, "yes"))
    {
        return true;
    }
    if (std.ascii.eqlIgnoreCase(value, "off") or
        std.ascii.eqlIgnoreCase(value, "0") or
        std.ascii.eqlIgnoreCase(value, "false") or
        std.ascii.eqlIgnoreCase(value, "no"))
    {
        return false;
    }
    return null;
}

fn wallClockMs(io: std.Io) i64 {
    return std.Io.Timestamp.now(io, .real).toMilliseconds();
}

fn envBool(environ_map: *std.process.Environ.Map, key: []const u8) bool {
    const value = environ_map.get(key) orelse return false;
    return std.ascii.eqlIgnoreCase(value, "1") or
        std.ascii.eqlIgnoreCase(value, "true") or
        std.ascii.eqlIgnoreCase(value, "yes") or
        std.ascii.eqlIgnoreCase(value, "on");
}

fn workerIntervalFromConfig(
    config: RuntimeConfig,
    file_config: FileConfig,
    environ_map: *std.process.Environ.Map,
) u32 {
    const configured = config.worker_interval_ms orelse
        envU32(environ_map, "QUIPU_WORKER_INTERVAL_MS") orelse
        file_config.worker_interval_ms orelse
        daemon.default_worker_interval_ms;
    return if (configured == 0) daemon.default_worker_interval_ms else configured;
}

fn pageSizeForVectorDimensions(dimensions: u16) u32 {
    const vector_bytes = @as(u32, dimensions) * @sizeOf(f32);
    return normalizePageSize(vector_bytes + 1024);
}

fn normalizePageSize(minimum: u32) u32 {
    var page_size: u32 = 4096;
    while (page_size < minimum) {
        page_size *= 2;
    }
    return page_size;
}

fn runCommand(
    io: std.Io,
    allocator: std.mem.Allocator,
    cmd_args: []const [:0]const u8,
    config: RuntimeConfig,
    runtime: *runtime_mod.Runtime,
    store: storage.Adapter,
    socket_path: ?[]const u8,
    http_address: ?std.Io.net.IpAddress,
    worker_interval_ms: u32,
) !void {
    _ = config;
    var stdout_buffer: [4096]u8 = undefined;
    var stdout_file_writer: std.Io.File.Writer = .init(.stdout(), io, &stdout_buffer);
    const stdout = &stdout_file_writer.interface;
    defer stdout.flush() catch {};

    if (cmd_args.len == 0) {
        try stdout.print("{s}", .{usage_text});
        return;
    }
    const command = cmd_args[0];
    const sub_args = cmd_args[1..];

    if (std.mem.eql(u8, command, "init")) {
        if (sub_args.len != 0) return printCliError(stdout, allocator, "init takes no positional arguments");
        try schema.ensure(allocator, store);
        const response = try stringifyAlloc(allocator, .{
            .status = "ok",
            .dbPath = runtime.health.db_path,
            .schemaVersion = schema.current_version,
        });
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        return;
    }

    if (std.mem.eql(u8, command, "quickstart")) {
        try schema.ensure(allocator, store);
        const remember_request =
            \\{"jsonrpc":"2.0","id":"quickstart_remember","method":"memory.remember","params":{"sessionId":"quickstart","scope":{"projectId":"repo:quipu-quickstart"},"messages":[{"role":"user","content":"For this repo, use pnpm and run just test before committing. Please be concise in responses."}],"extract":true}}
        ;
        const remember_response = try runtime.dispatch(allocator, remember_request);
        defer allocator.free(remember_response);
        const retrieve_request =
            \\{"jsonrpc":"2.0","id":"quickstart_retrieve","method":"memory.retrieve","params":{"query":"What should I know before editing this repo?","scope":{"projectId":"repo:quipu-quickstart"},"needs":["current_facts","procedural","preferences"],"budgetTokens":800,"options":{"includeDebug":true}}}
        ;
        const retrieve_response = try runtime.dispatch(allocator, retrieve_request);
        defer allocator.free(retrieve_response);
        const response = try stringifyAlloc(allocator, .{
            .status = "ok",
            .dbPath = runtime.health.db_path,
            .daemon = .{
                .status = "ready",
                .command = "quipu serve",
                .transport = "unix-socket",
            },
            .sample = .{
                .remember = .{ .rawJson = remember_response },
                .retrieve = .{ .rawJson = retrieve_response },
            },
            .nextSteps = &[_][]const u8{
                "Run `quipu serve` to keep a local multi-client Unix socket daemon open.",
                "Use `Quipu()` in Python or `await Quipu.local()` / `new Quipu()` in TypeScript.",
                "Store memory with memory.remember and retrieve context with memory.retrieve.",
            },
        });
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        return;
    }

    if (std.mem.eql(u8, command, "health")) {
        if (sub_args.len != 0) return printCliError(stdout, allocator, "health takes no arguments");
        const response = try runtime.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"cli_health\",\"method\":\"system.health\",\"params\":{}}",
        );
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        return;
    }

    if (std.mem.eql(u8, command, "llm-check") or std.mem.eql(u8, command, "provider-check")) {
        const endpoint = runtime.options.answer_provider;
        if (endpoint.kind == .none) {
            const response = try stringifyAlloc(allocator, .{
                .status = "error",
                .provider = endpoint.name,
                .model = endpoint.model,
                .message = "no LLM provider configured; set OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY, or --llm-provider",
            });
            defer allocator.free(response);
            try stdout.print("{s}\n", .{response});
            return error.CliCommandFailed;
        }
        const probe = providers.generateAnswer(allocator, runtime.options.io, endpoint, .{ .question = "Reply with OK." }) catch |err| {
            const message = try providerErrorMessage(allocator, endpoint, err);
            defer allocator.free(message);
            const response = try stringifyAlloc(allocator, .{
                .status = "error",
                .provider = endpoint.name,
                .model = endpoint.model,
                .message = message,
            });
            defer allocator.free(response);
            try stdout.print("{s}\n", .{response});
            return error.CliCommandFailed;
        };
        defer allocator.free(probe);
        const response = try stringifyAlloc(allocator, .{
            .status = "ok",
            .provider = endpoint.name,
            .model = endpoint.model,
            .url = endpoint.url,
            .capabilities = endpoint.capabilities,
            .sample = probe,
        });
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        return;
    }

    if (std.mem.eql(u8, command, "status")) {
        if (sub_args.len != 0) return printCliError(stdout, allocator, "status takes no arguments");
        const response = try runtime.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"cli_status\",\"method\":\"system.health\",\"params\":{}}",
        );
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        return;
    }

    if (std.mem.eql(u8, command, "verify")) {
        const plan = try parseVerifyChecks(allocator, sub_args);
        defer allocator.free(plan.checks);
        const schema_issues = try schema.verify(allocator, store);
        defer freeVerificationIssues(allocator, schema_issues);
        const storage_issues = try store.verify(allocator);
        defer freeVerificationIssues(allocator, storage_issues);
        const forgetting_issues = try forgetting.verify(allocator, store, .{ .leaks = plan.leaks });
        defer forgetting.freeIssues(allocator, forgetting_issues);
        const issues = try mergeVerificationIssues(allocator, &.{ schema_issues, storage_issues, forgetting_issues });
        defer allocator.free(issues);
        const checks = plan.checks;
        const response = try stringifyAlloc(allocator, .{
            .status = if (issues.len == 0) "ok" else "failed",
            .checks = checks,
            .issueCount = issues.len,
            .issues = issues,
        });
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        if (issues.len != 0) return error.CliCommandFailed;
        return;
    }

    if (std.mem.eql(u8, command, "jobs")) {
        if (sub_args.len == 0) {
            return printCliError(stdout, allocator, "usage: quipu [--db PATH] jobs materialize|lease|complete|fail|run ...");
        }
        if (std.mem.eql(u8, sub_args[0], "lease")) {
            var parsed = parseLeaseArgs(sub_args[1..]) catch {
                return printCliError(stdout, allocator, "invalid jobs lease arguments");
            };
            parsed.now_ms = wallClockMs(io);
            const leases = try jobs.leasePendingJobs(allocator, store, parsed);
            defer jobs.freeLeaseResults(allocator, leases);
            const response = try stringifyAlloc(allocator, .{
                .status = "ok",
                .leasedCount = leases.len,
                .leases = leases,
            });
            defer allocator.free(response);
            try stdout.print("{s}\n", .{response});
            return;
        }
        if (std.mem.eql(u8, sub_args[0], "complete")) {
            const qid = parseJobQid(sub_args[1..]) catch {
                return printCliError(stdout, allocator, "invalid jobs complete arguments");
            };
            try jobs.completeJob(allocator, store, qid, wallClockMs(io));
            const response = try stringifyAlloc(allocator, .{ .status = "ok", .jobQid = qid });
            defer allocator.free(response);
            try stdout.print("{s}\n", .{response});
            return;
        }
        if (std.mem.eql(u8, sub_args[0], "fail")) {
            const parsed = parseFailArgs(sub_args[1..]) catch {
                return printCliError(stdout, allocator, "invalid jobs fail arguments");
            };
            const status = try jobs.failJob(allocator, store, parsed.qid, parsed.error_json, wallClockMs(io));
            const response = try stringifyAlloc(allocator, .{ .status = status, .jobQid = parsed.qid });
            defer allocator.free(response);
            try stdout.print("{s}\n", .{response});
            return;
        }
        if (std.mem.eql(u8, sub_args[0], "run") and sub_args.len > 1 and std.mem.eql(u8, sub_args[1], "consolidate")) {
            const parsed = parseExtractRunArgs(sub_args[2..]) catch {
                return printCliError(stdout, allocator, "invalid jobs run consolidate arguments");
            };
            const result = runtime.runConsolidateJobs(allocator, parsed.owner, parsed.limit, parsed.concurrency) catch |err| {
                if (err == error.ProviderUnavailable) {
                    return printCliError(stdout, allocator, "no extract provider configured; set --extract-provider or --llm-provider");
                }
                return err;
            };
            const response = try stringifyAlloc(allocator, .{
                .status = "ok",
                .worker = "consolidate",
                .leasedCount = result.leasedCount,
                .succeededCount = result.succeededCount,
                .failedCount = result.failedCount,
                .lastError = result.lastError,
                .calls = result.calls,
                .claims = result.claims,
                .earlier = result.earlier,
                .updatesWritten = result.updatesWritten,
                .counts = result.counts,
            });
            defer allocator.free(response);
            try stdout.print("{s}\n", .{response});
            return;
        }
        if (std.mem.eql(u8, sub_args[0], "run") and sub_args.len > 1 and std.mem.eql(u8, sub_args[1], "summaries")) {
            const parsed = parseExtractRunArgs(sub_args[2..]) catch {
                return printCliError(stdout, allocator, "invalid jobs run summaries arguments");
            };
            const result = runtime.runSummaryJobs(allocator, parsed.owner, parsed.limit) catch |err| {
                if (err == error.ProviderUnavailable) {
                    return printCliError(stdout, allocator, "no extract provider configured; set --extract-provider or --llm-provider");
                }
                return err;
            };
            const response = try stringifyAlloc(allocator, .{
                .status = "ok",
                .worker = "summaries",
                .leasedCount = result.leasedCount,
                .succeededCount = result.succeededCount,
                .failedCount = result.failedCount,
                .lastError = result.lastError,
                .calls = result.calls,
                .scopes = result.scopes,
                .counts = result.counts,
            });
            defer allocator.free(response);
            try stdout.print("{s}\n", .{response});
            return;
        }
        if (std.mem.eql(u8, sub_args[0], "run") and sub_args.len > 1 and std.mem.eql(u8, sub_args[1], "patterns")) {
            const parsed = parseExtractRunArgs(sub_args[2..]) catch {
                return printCliError(stdout, allocator, "invalid jobs run patterns arguments");
            };
            const result = runtime.runPatternJobs(allocator, parsed.owner, parsed.limit) catch |err| {
                if (err == error.ProviderUnavailable) {
                    return printCliError(stdout, allocator, "no extract provider configured; set --extract-provider or --llm-provider");
                }
                return err;
            };
            const response = try stringifyAlloc(allocator, .{
                .status = "ok",
                .worker = "patterns",
                .leasedCount = result.leasedCount,
                .succeededCount = result.succeededCount,
                .failedCount = result.failedCount,
                .lastError = result.lastError,
                .calls = result.calls,
                .scopes = result.scopes,
                .counts = result.counts,
            });
            defer allocator.free(response);
            try stdout.print("{s}\n", .{response});
            return;
        }
        if (std.mem.eql(u8, sub_args[0], "run") and sub_args.len > 1 and std.mem.eql(u8, sub_args[1], "extract")) {
            const parsed = parseExtractRunArgs(sub_args[2..]) catch {
                return printCliError(stdout, allocator, "invalid jobs run extract arguments");
            };
            const result = runtime.runExtractJobs(allocator, parsed.owner, parsed.limit, parsed.concurrency) catch |err| {
                if (err == error.ProviderUnavailable) {
                    return printCliError(stdout, allocator, "no extract provider configured; set --extract-provider or --llm-provider");
                }
                return err;
            };
            const response = try stringifyAlloc(allocator, .{
                .status = "ok",
                .worker = "extract",
                .materializedCount = result.materializedCount,
                .leasedCount = result.leasedCount,
                .succeededCount = result.succeededCount,
                .failedCount = result.failedCount,
                .lastError = result.lastError,
                .calls = result.calls,
                .jsonRetries = result.jsonRetries,
                .sourceMessages = result.sourceMessages,
                .assertionsWritten = result.assertionsWritten,
                .recallMessages = result.recallMessages,
                .recallAssertions = result.recallAssertions,
                .counts = result.counts,
            });
            defer allocator.free(response);
            try stdout.print("{s}\n", .{response});
            return;
        }
        if (std.mem.eql(u8, sub_args[0], "run") and sub_args.len > 1 and std.mem.eql(u8, sub_args[1], "cognition")) {
            const parsed = parseCognitionRunArgs(sub_args[2..]) catch {
                return printCliError(stdout, allocator, "invalid jobs run cognition arguments");
            };
            const req = try stringifyAlloc(allocator, .{
                .jsonrpc = "2.0",
                .id = "cli_cognition_run",
                .method = "memory.cognition.run",
                .params = .{
                    .owner = parsed.owner,
                    .limit = parsed.limit,
                    .scope = if (parsed.has_scope) parsed.scope.json() else null,
                },
            });
            defer allocator.free(req);
            try dispatchAndPrint(stdout, allocator, runtime, req);
            return;
        }
        if (std.mem.eql(u8, sub_args[0], "run")) {
            if (sub_args.len <= 1 or !std.mem.eql(u8, sub_args[1], "entity-resolve")) {
                return printCliError(stdout, allocator, "usage: quipu jobs run entity-resolve|extract|consolidate|summaries|patterns|cognition [--limit N] [--owner ID]");
            }
            const parsed = parseLeaseArgsWithDefault(sub_args[2..], streams.workerKindForStream(streams.entity_resolve_requested)) catch {
                return printCliError(stdout, allocator, "invalid jobs run entity-resolve arguments");
            };
            const result = try runtime.runEntityResolveJobs(allocator, parsed.owner, parsed.limit);
            const response = try stringifyAlloc(allocator, .{
                .status = "ok",
                .worker = "entity_resolve",
                .materializedCount = result.materializedCount,
                .leasedCount = result.leasedCount,
                .succeededCount = result.succeededCount,
                .failedCount = result.failedCount,
                .lastError = result.lastError,
            });
            defer allocator.free(response);
            try stdout.print("{s}\n", .{response});
            return;
        }
        if (!std.mem.eql(u8, sub_args[0], "materialize")) {
            return printCliError(stdout, allocator, "unsupported jobs subcommand");
        }
        var parsed = parseMaterializeArgs(allocator, sub_args[1..]) catch {
            return printCliError(stdout, allocator, "invalid jobs materialize arguments");
        };
        defer parsed.deinit(allocator);

        const summaries = if (parsed.streams.items.len == 0)
            try jobs.materializeDefaultStreams(allocator, store, parsed.options)
        else
            try jobs.materializeNamedStreams(allocator, store, parsed.streams.items, parsed.options);
        defer allocator.free(summaries);

        var read_count: usize = 0;
        var created_count: usize = 0;
        var existing_count: usize = 0;
        for (summaries) |summary| {
            read_count += summary.readCount;
            created_count += summary.createdCount;
            existing_count += summary.existingCount;
        }
        const response = try stringifyAlloc(allocator, .{
            .status = "ok",
            .streamCount = summaries.len,
            .readCount = read_count,
            .createdCount = created_count,
            .existingCount = existing_count,
            .summaries = summaries,
        });
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        return;
    }

    if (std.mem.eql(u8, command, "remember")) {
        const request = buildRememberRequest(allocator, sub_args) catch {
            return printCliError(stdout, allocator, "invalid remember arguments");
        };
        defer allocator.free(request);
        try dispatchAndPrint(stdout, allocator, runtime, request);
        return;
    }

    if (std.mem.eql(u8, command, "retrieve")) {
        const request = buildRetrieveRequest(allocator, sub_args) catch {
            return printCliError(stdout, allocator, "invalid retrieve arguments");
        };
        defer allocator.free(request);
        try dispatchAndPrint(stdout, allocator, runtime, request);
        return;
    }

    if (std.mem.eql(u8, command, "answer")) {
        const request = buildAnswerRequest(allocator, sub_args) catch {
            return printCliError(stdout, allocator, "invalid answer arguments");
        };
        defer allocator.free(request);
        try dispatchAndPrint(stdout, allocator, runtime, request);
        return;
    }

    if (std.mem.eql(u8, command, "inspect")) {
        const request = buildInspectRequest(allocator, sub_args) catch {
            return printCliError(stdout, allocator, "invalid inspect arguments");
        };
        defer allocator.free(request);
        try dispatchAndPrint(stdout, allocator, runtime, request);
        return;
    }

    if (std.mem.eql(u8, command, "forget")) {
        const request = buildForgetRequest(allocator, sub_args) catch {
            return printCliError(stdout, allocator, "invalid forget arguments");
        };
        defer allocator.free(request);
        try dispatchAndPrint(stdout, allocator, runtime, request);
        return;
    }

    if (std.mem.eql(u8, command, "feedback")) {
        const request = buildFeedbackRequest(allocator, sub_args) catch {
            return printCliError(stdout, allocator, "invalid feedback arguments");
        };
        defer allocator.free(request);
        try dispatchAndPrint(stdout, allocator, runtime, request);
        return;
    }

    if (std.mem.eql(u8, command, "consolidate")) {
        const request = buildConsolidateRequest(allocator, sub_args) catch {
            return printCliError(stdout, allocator, "invalid consolidate arguments");
        };
        defer allocator.free(request);
        try dispatchAndPrint(stdout, allocator, runtime, request);
        return;
    }

    if (std.mem.eql(u8, command, "sync")) {
        const request = buildSyncRequest(allocator, sub_args, runtime.options.workspace_root) catch {
            return printCliError(stdout, allocator, "invalid sync arguments; usage: quipu sync [--workspace-root DIR] [--index-codebase] [--project ID]");
        };
        defer allocator.free(request);
        try dispatchAndPrint(stdout, allocator, runtime, request);
        return;
    }

    if (std.mem.eql(u8, command, "compile-core")) {
        const parsed = parseConsolidateArgs(sub_args) catch {
            return printCliError(stdout, allocator, "invalid compile-core arguments");
        };
        if (parsed.scope.project_id == null and parsed.scope.user_id == null) {
            return printCliError(stdout, allocator, "compile-core requires --project ID and/or --user ID");
        }
        const project_response = if (parsed.scope.project_id) |project_id|
            try dispatchCoreConsolidate(
                allocator,
                runtime,
                "project_context",
                .{ .projectId = project_id },
                parsed.limit,
                "cli_compile_project_core",
            )
        else
            null;
        defer if (project_response) |response| allocator.free(response);
        const user_response = if (parsed.scope.user_id) |user_id|
            try dispatchCoreConsolidate(
                allocator,
                runtime,
                "user_context",
                .{ .userId = user_id },
                parsed.limit,
                "cli_compile_user_core",
            )
        else
            null;
        defer if (user_response) |response| allocator.free(response);
        const response = try stringifyAlloc(allocator, .{
            .status = "ok",
            .projectRawJson = project_response,
            .userRawJson = user_response,
        });
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        return;
    }

    if (std.mem.eql(u8, command, "rpc-stdin")) {
        var stdin_buffer: [4096]u8 = undefined;
        var stdin_file_reader: std.Io.File.Reader = .init(.stdin(), io, &stdin_buffer);
        const request = try stdin_file_reader.interface.allocRemaining(allocator, .limited(1024 * 1024));
        defer allocator.free(request);
        const response = try runtime.dispatch(allocator, request);
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        return;
    }

    if (std.mem.eql(u8, command, "dashboard") or std.mem.eql(u8, command, "studio")) {
        const dash_opts = parseDashboardArgs(sub_args, runtime.health.db_path) catch {
            return printCliError(stdout, allocator, "invalid dashboard arguments; usage: quipu dashboard [--host 127.0.0.1] [--port 7338] [--open] [--read-only]");
        };
        var stderr_buffer: [1024]u8 = undefined;
        var stderr_file_writer: std.Io.File.Writer = .init(.stderr(), io, &stderr_buffer);
        const stderr = &stderr_file_writer.interface;
        defer stderr.flush() catch {};
        return dashboard.serve(io, allocator, .{ .runtime = runtime }, stdout, stderr, dash_opts);
    }

    if (std.mem.eql(u8, command, "serve-stdio")) {
        return daemon.serve(io, allocator, runtime, stdout, .{
            .socket_path = socket_path,
            .socket_required = false,
            .http_address = http_address,
            .enable_stdio = true,
            .worker_interval_ms = worker_interval_ms,
        });
    }

    if (std.mem.eql(u8, command, "hook")) {
        if (sub_args.len >= 1 and std.mem.eql(u8, sub_args[0], "run")) {
            return runHookCommandWithRuntime(io, allocator, runtime.options.environ_map, sub_args[1..], runtime);
        }
        return printCliError(stdout, allocator, "usage: quipu hook install|uninstall|status|run ...");
    }

    if (std.mem.eql(u8, command, "cartridge")) {
        const request = buildCartridgeRpcRequest(allocator, sub_args) catch {
            return printCliError(stdout, allocator, "invalid cartridge arguments; usage: quipu cartridge pack --out PATH [--name NAME] [--include-raw] | inspect PATH | list");
        };
        defer allocator.free(request);
        try dispatchAndPrint(stdout, allocator, runtime, request);
        return;
    }

    if (std.mem.eql(u8, command, "serve")) {
        if (socket_path != null or http_address != null) {
            return daemon.serve(io, allocator, runtime, null, .{
                .socket_path = socket_path,
                .socket_required = socket_path != null,
                .http_address = http_address,
                .enable_stdio = false,
                .worker_interval_ms = worker_interval_ms,
            });
        }
        return daemon.serve(io, allocator, runtime, stdout, .{
            .enable_stdio = true,
            .worker_interval_ms = worker_interval_ms,
        });
    }

    const unknown_msg = try std.fmt.allocPrint(allocator, "unknown command '{s}'; run 'quipu --help' for usage", .{command});
    defer allocator.free(unknown_msg);
    try printStartupError(io, unknown_msg);
    return error.CliCommandFailed;
}

fn commandCanProxyViaDaemon(cmd_args: []const [:0]const u8) bool {
    if (cmd_args.len == 0) return false;
    const command = cmd_args[0];
    if (std.mem.eql(u8, command, "cartridge") and cmd_args.len >= 2) {
        return std.mem.eql(u8, cmd_args[1], "pack") or std.mem.eql(u8, cmd_args[1], "list");
    }
    return std.mem.eql(u8, command, "serve-stdio") or
        std.mem.eql(u8, command, "rpc-stdin") or
        std.mem.eql(u8, command, "health") or
        std.mem.eql(u8, command, "status") or
        std.mem.eql(u8, command, "remember") or
        std.mem.eql(u8, command, "retrieve") or
        std.mem.eql(u8, command, "answer") or
        std.mem.eql(u8, command, "inspect") or
        std.mem.eql(u8, command, "forget") or
        std.mem.eql(u8, command, "feedback") or
        std.mem.eql(u8, command, "consolidate") or
        std.mem.eql(u8, command, "sync") or
        std.mem.eql(u8, command, "compile-core");
}

fn tryRunViaDaemon(
    io: std.Io,
    allocator: std.mem.Allocator,
    cmd_args: []const [:0]const u8,
    default_workspace_root: ?[]const u8,
    socket_path: []const u8,
) !bool {
    if (cmd_args.len == 0) return false;
    var stdout_buffer: [4096]u8 = undefined;
    var stdout_file_writer: std.Io.File.Writer = .init(.stdout(), io, &stdout_buffer);
    const stdout = &stdout_file_writer.interface;
    defer stdout.flush() catch {};

    const command = cmd_args[0];
    const sub_args = cmd_args[1..];
    if (std.mem.eql(u8, command, "serve-stdio")) {
        try daemon.proxyStdio(io, allocator, socket_path, stdout);
        return true;
    }
    if (std.mem.eql(u8, command, "rpc-stdin")) {
        var stdin_buffer: [4096]u8 = undefined;
        var stdin_file_reader: std.Io.File.Reader = .init(.stdin(), io, &stdin_buffer);
        const request = try stdin_file_reader.interface.allocRemaining(allocator, .limited(daemon.max_request_line_bytes));
        defer allocator.free(request);
        const response = try daemon.sendOneRequest(allocator, io, socket_path, request);
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        return true;
    }
    if (std.mem.eql(u8, command, "health") or std.mem.eql(u8, command, "status")) {
        if (sub_args.len != 0) {
            return printCliError(stdout, allocator, "command takes no arguments");
        }
        const req = if (std.mem.eql(u8, command, "health"))
            "{\"jsonrpc\":\"2.0\",\"id\":\"cli_health\",\"method\":\"system.health\",\"params\":{}}"
        else
            "{\"jsonrpc\":\"2.0\",\"id\":\"cli_status\",\"method\":\"system.health\",\"params\":{}}";
        const response = try daemon.sendOneRequest(allocator, io, socket_path, req);
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        return true;
    }
    if (std.mem.eql(u8, command, "remember")) {
        const request = buildRememberRequest(allocator, sub_args) catch {
            return printCliError(stdout, allocator, "invalid remember arguments");
        };
        defer allocator.free(request);
        const response = try daemon.sendOneRequest(allocator, io, socket_path, request);
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        return true;
    }
    if (std.mem.eql(u8, command, "retrieve")) {
        const request = buildRetrieveRequest(allocator, sub_args) catch {
            return printCliError(stdout, allocator, "invalid retrieve arguments");
        };
        defer allocator.free(request);
        const response = try daemon.sendOneRequest(allocator, io, socket_path, request);
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        return true;
    }
    if (std.mem.eql(u8, command, "answer")) {
        const request = buildAnswerRequest(allocator, sub_args) catch {
            return printCliError(stdout, allocator, "invalid answer arguments");
        };
        defer allocator.free(request);
        const response = try daemon.sendOneRequest(allocator, io, socket_path, request);
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        return true;
    }
    if (std.mem.eql(u8, command, "inspect")) {
        const request = buildInspectRequest(allocator, sub_args) catch {
            return printCliError(stdout, allocator, "invalid inspect arguments");
        };
        defer allocator.free(request);
        const response = try daemon.sendOneRequest(allocator, io, socket_path, request);
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        return true;
    }
    if (std.mem.eql(u8, command, "forget")) {
        const request = buildForgetRequest(allocator, sub_args) catch {
            return printCliError(stdout, allocator, "invalid forget arguments");
        };
        defer allocator.free(request);
        const response = try daemon.sendOneRequest(allocator, io, socket_path, request);
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        return true;
    }
    if (std.mem.eql(u8, command, "feedback")) {
        const request = buildFeedbackRequest(allocator, sub_args) catch {
            return printCliError(stdout, allocator, "invalid feedback arguments");
        };
        defer allocator.free(request);
        const response = try daemon.sendOneRequest(allocator, io, socket_path, request);
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        return true;
    }
    if (std.mem.eql(u8, command, "sync")) {
        const request = buildSyncRequest(allocator, sub_args, default_workspace_root) catch {
            return printCliError(stdout, allocator, "invalid sync arguments; usage: quipu sync [--workspace-root DIR] [--index-codebase] [--project ID]");
        };
        defer allocator.free(request);
        const response = try daemon.sendOneRequest(allocator, io, socket_path, request);
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        return true;
    }
    if (std.mem.eql(u8, command, "consolidate")) {
        const request = buildConsolidateRequest(allocator, sub_args) catch {
            return printCliError(stdout, allocator, "invalid consolidate arguments");
        };
        defer allocator.free(request);
        const response = try daemon.sendOneRequest(allocator, io, socket_path, request);
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        return true;
    }
    if (std.mem.eql(u8, command, "compile-core")) {
        const parsed = parseConsolidateArgs(sub_args) catch {
            return printCliError(stdout, allocator, "invalid compile-core arguments");
        };
        if (parsed.scope.project_id == null and parsed.scope.user_id == null) {
            return printCliError(stdout, allocator, "compile-core requires --project ID and/or --user ID");
        }
        const project_response = if (parsed.scope.project_id) |project_id| blk: {
            const req = try stringifyAlloc(allocator, .{
                .jsonrpc = "2.0",
                .id = "cli_compile_project_core",
                .method = "memory.core.consolidate",
                .params = .{ .blockKey = "project_context", .scope = .{ .projectId = project_id }, .limit = parsed.limit },
            });
            defer allocator.free(req);
            break :blk try daemon.sendOneRequest(allocator, io, socket_path, req);
        } else null;
        defer if (project_response) |resp| allocator.free(resp);

        const user_response = if (parsed.scope.user_id) |user_id| blk: {
            const req = try stringifyAlloc(allocator, .{
                .jsonrpc = "2.0",
                .id = "cli_compile_user_core",
                .method = "memory.core.consolidate",
                .params = .{ .blockKey = "user_context", .scope = .{ .userId = user_id }, .limit = parsed.limit },
            });
            defer allocator.free(req);
            break :blk try daemon.sendOneRequest(allocator, io, socket_path, req);
        } else null;
        defer if (user_response) |resp| allocator.free(resp);

        const response = try stringifyAlloc(allocator, .{
            .status = "ok",
            .projectRawJson = project_response,
            .userRawJson = user_response,
        });
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        return true;
    }
    if (std.mem.eql(u8, command, "cartridge")) {
        const request = buildCartridgeRpcRequest(allocator, sub_args) catch {
            return printCliError(stdout, allocator, "invalid cartridge arguments; usage: quipu cartridge pack --out PATH [--name NAME] [--include-raw] | inspect PATH | list");
        };
        defer allocator.free(request);
        const response = try daemon.sendOneRequest(allocator, io, socket_path, request);
        defer allocator.free(response);
        try stdout.print("{s}\n", .{response});
        return true;
    }
    return false;
}

fn runReindexCommand(
    io: std.Io,
    allocator: std.mem.Allocator,
    environ_map: *std.process.Environ.Map,
    config: RuntimeConfig,
    file_config: FileConfig,
    socket_path: ?[]const u8,
    sub_args: []const [:0]const u8,
) !void {
    var stdout_buffer: [4096]u8 = undefined;
    var stdout_file_writer: std.Io.File.Writer = .init(.stdout(), io, &stdout_buffer);
    const stdout = &stdout_file_writer.interface;
    defer stdout.flush() catch {};

    if (comptime !build_options.enable_lattice) {
        return printCliError(stdout, allocator, "reindex requires a LatticeDB-enabled build");
    }
    if (sub_args.len != 0) {
        return printCliError(stdout, allocator, "reindex takes no positional arguments; pass --embedding-provider / --vector-dimensions");
    }
    const db_path = config.db_path orelse {
        return printCliError(stdout, allocator, "reindex requires --db PATH or HOME/.quipu/default/quipu.lattice");
    };
    if (socket_path) |sp| {
        if (daemon.isDaemonAlive(allocator, io, sp)) {
            return printCliError(stdout, allocator, "cannot reindex while 'quipu serve' is running; run 'quipu stop' first");
        }
    }
    var reindex_arena_state = std.heap.ArenaAllocator.init(allocator);
    defer reindex_arena_state.deinit();
    const lattice_options = latticeOptionsFromConfig(reindex_arena_state.allocator(), io, environ_map, config, file_config, false) catch |err| {
        try reportLatticeConfigError(io, err);
        return error.CliCommandFailed;
    };
    const stats = try lattice_storage.LatticeAdapter.reindexStore(allocator, db_path, lattice_options);
    const response = try stringifyAlloc(allocator, .{
        .status = "ok",
        .dbPath = db_path,
        .nodesCopied = stats.nodesCopied,
        .edgesCopied = stats.edgesCopied,
        .streamsCopied = stats.streamsCopied,
        .vectorsEmbedded = stats.vectorsEmbedded,
        .vectorDimensions = stats.vectorDimensions,
        .embeddingModel = stats.embeddingModel,
    });
    defer allocator.free(response);
    try stdout.print("{s}\n", .{response});
}

fn runStopCommand(io: std.Io, allocator: std.mem.Allocator, socket_path: ?[]const u8) !void {
    var stdout_buffer: [4096]u8 = undefined;
    var stdout_file_writer: std.Io.File.Writer = .init(.stdout(), io, &stdout_buffer);
    const stdout = &stdout_file_writer.interface;
    defer stdout.flush() catch {};

    const sp = socket_path orelse {
        return printCliError(stdout, allocator, "stop requires --db or --socket");
    };
    const response = daemon.requestShutdown(allocator, io, sp) catch {
        const not_running = try stringifyAlloc(allocator, .{
            .status = "not_running",
            .socketPath = sp,
        });
        defer allocator.free(not_running);
        try stdout.print("{s}\n", .{not_running});
        return;
    };
    defer allocator.free(response);
    try stdout.print("{s}\n", .{response});
}

fn commandUsesDefaultDb(cmd_args: []const [:0]const u8) bool {
    if (cmd_args.len == 0) return false;
    const command = cmd_args[0];
    if (std.mem.eql(u8, command, "hook")) {
        return cmd_args.len >= 2 and std.mem.eql(u8, cmd_args[1], "run");
    }
    if (std.mem.eql(u8, command, "cartridge")) {
        return cmd_args.len >= 2 and (std.mem.eql(u8, cmd_args[1], "pack") or std.mem.eql(u8, cmd_args[1], "list"));
    }
    return std.mem.eql(u8, command, "init") or
        std.mem.eql(u8, command, "quickstart") or
        std.mem.eql(u8, command, "serve") or
        std.mem.eql(u8, command, "serve-stdio") or
        std.mem.eql(u8, command, "stop") or
        std.mem.eql(u8, command, "reindex") or
        std.mem.eql(u8, command, "sync") or
        std.mem.eql(u8, command, "status") or
        std.mem.eql(u8, command, "health") or
        std.mem.eql(u8, command, "rpc-stdin") or
        std.mem.eql(u8, command, "remember") or
        std.mem.eql(u8, command, "retrieve") or
        std.mem.eql(u8, command, "answer") or
        std.mem.eql(u8, command, "inspect") or
        std.mem.eql(u8, command, "forget") or
        std.mem.eql(u8, command, "feedback") or
        std.mem.eql(u8, command, "consolidate") or
        std.mem.eql(u8, command, "compile-core") or
        std.mem.eql(u8, command, "proxy") or
        std.mem.eql(u8, command, "dashboard") or
        std.mem.eql(u8, command, "studio") or
        std.mem.eql(u8, command, "verify") or
        std.mem.eql(u8, command, "jobs");
}

fn defaultDbPath(allocator: std.mem.Allocator, home: ?[]const u8) !?[]const u8 {
    const root = home orelse return null;
    const path = try std.fmt.allocPrint(allocator, "{s}/.quipu/default/quipu.lattice", .{root});
    return @as(?[]const u8, path);
}

fn ensureParentDir(io: std.Io, path: []const u8) !void {
    const parent = std.fs.path.dirname(path) orelse return;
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

fn dispatchAndPrint(stdout: *std.Io.Writer, allocator: std.mem.Allocator, runtime: *runtime_mod.Runtime, request: []const u8) !void {
    const response = try runtime.dispatch(allocator, request);
    defer allocator.free(response);
    try stdout.print("{s}\n", .{response});
}

fn providerErrorMessage(allocator: std.mem.Allocator, endpoint: providers.ProviderEndpoint, err: anyerror) ![]u8 {
    if (err == error.MissingProviderApiKey) {
        const hint = if (isProviderName(endpoint.name, "google"))
            "GOOGLE_API_KEY or GEMINI_API_KEY"
        else
            (providers.apiKeyEnvName(endpoint.name) orelse "QUIPU_LLM_API_KEY");
        return std.fmt.allocPrint(
            allocator,
            "provider '{s}' is missing an API key; set {s} or QUIPU_LLM_API_KEY",
            .{ endpoint.name, hint },
        );
    }
    if (err == error.ProviderUnauthorized) {
        return std.fmt.allocPrint(
            allocator,
            "provider '{s}' rejected the configured API key (HTTP 401/403)",
            .{endpoint.name},
        );
    }
    if (err == error.InvalidProviderConfig) {
        return std.fmt.allocPrint(
            allocator,
            "provider '{s}' is not fully configured; set --llm-provider, --llm-model, and --llm-base-url as needed",
            .{endpoint.name},
        );
    }
    return std.fmt.allocPrint(allocator, "provider '{s}' failed: {s}", .{ endpoint.name, @errorName(err) });
}

fn dispatchCoreConsolidate(
    allocator: std.mem.Allocator,
    runtime: *runtime_mod.Runtime,
    block_key: []const u8,
    scope: anytype,
    limit: i64,
    request_id: []const u8,
) ![]u8 {
    const request = try stringifyAlloc(allocator, .{
        .jsonrpc = "2.0",
        .id = request_id,
        .method = "memory.core.consolidate",
        .params = .{
            .blockKey = block_key,
            .scope = scope,
            .limit = limit,
        },
    });
    defer allocator.free(request);
    return runtime.dispatch(allocator, request);
}

fn resolvePythonToolPath(io: std.Io, allocator: std.mem.Allocator, exe_arg: ?[]const u8, script_rel: []const u8) ![]u8 {
    if (std.Io.Dir.cwd().openFile(io, script_rel, .{})) |f| {
        f.close(io);
        return allocator.dupe(u8, script_rel);
    } else |_| {}

    if (exe_arg) |arg0| {
        // Check <exe_dir>/../../../<script_rel> for core/zig-out/bin/quipu and <exe_dir>/../<script_rel> for ~/.quipu/bin/quipu.
        if (std.fs.path.dirname(arg0)) |exe_dir| {
            for ([_][]const u8{ "../../..", "../..", ".." }) |rel_root| {
                const candidate = try std.fs.path.resolve(allocator, &.{ exe_dir, rel_root, script_rel });
                const file = if (std.fs.path.isAbsolute(candidate))
                    std.Io.Dir.openFileAbsolute(io, candidate, .{})
                else
                    std.Io.Dir.cwd().openFile(io, candidate, .{});
                if (file) |f| {
                    f.close(io);
                    return candidate;
                } else |_| {
                    allocator.free(candidate);
                }
            }
        }
    }
    return allocator.dupe(u8, script_rel);
}

fn runPythonTool(
    io: std.Io,
    allocator: std.mem.Allocator,
    parent_env: *std.process.Environ.Map,
    exe_arg: ?[]const u8,
    script: []const u8,
    args: []const [:0]const u8,
    db_path: ?[]const u8,
    socket_path: ?[]const u8,
) !void {
    const resolved_script = try resolvePythonToolPath(io, allocator, exe_arg, script);
    defer allocator.free(resolved_script);

    var child_env = try parent_env.clone(allocator);
    defer child_env.deinit();
    if (db_path) |db| try child_env.put("QUIPU_DB_PATH", db);
    if (socket_path) |sp| try child_env.put("QUIPU_SOCKET_PATH", sp);
    if (exe_arg) |arg0| {
        if (child_env.get("QUIPU_CORE_BINARY") == null and std.mem.indexOfScalar(u8, arg0, std.fs.path.sep) != null) {
            try child_env.put("QUIPU_CORE_BINARY", arg0);
        }
    }

    var argv = std.ArrayList([]const u8).empty;
    defer argv.deinit(allocator);
    try argv.append(allocator, "python3");
    try argv.append(allocator, resolved_script);
    for (args) |arg| try argv.append(allocator, arg);
    var child = try std.process.spawn(io, .{
        .argv = argv.items,
        .environ_map = &child_env,
        .stdin = .inherit,
        .stdout = .inherit,
        .stderr = .inherit,
    });
    const term = try child.wait(io);
    switch (term) {
        .exited => |code| if (code != 0) return error.ToolFailed,
        else => return error.ToolFailed,
    }
}

fn printCliError(stdout: *std.Io.Writer, allocator: std.mem.Allocator, message: []const u8) anyerror {
    const response = stringifyAlloc(allocator, .{
        .status = "error",
        .message = message,
    }) catch return error.OutOfMemory;
    defer allocator.free(response);
    stdout.print("{s}\n", .{response}) catch return error.WriteFailed;
    return error.CliCommandFailed;
}

fn parseMaterializeArgs(allocator: std.mem.Allocator, args: []const [:0]const u8) !MaterializeCliArgs {
    var parsed = MaterializeCliArgs{
        .options = .{},
        .streams = std.ArrayList([]const u8).empty,
    };
    errdefer parsed.deinit(allocator);

    var index: usize = 0;
    while (index < args.len) : (index += 1) {
        const arg = args[index];
        if (std.mem.eql(u8, arg, "--after")) {
            index += 1;
            if (index >= args.len) return error.InvalidArgs;
            parsed.options.after_sequence = try std.fmt.parseInt(u64, args[index], 10);
        } else if (std.mem.eql(u8, arg, "--limit")) {
            index += 1;
            if (index >= args.len) return error.InvalidArgs;
            parsed.options.limit = try std.fmt.parseInt(usize, args[index], 10);
        } else if (std.mem.eql(u8, arg, "--max-attempts")) {
            index += 1;
            if (index >= args.len) return error.InvalidArgs;
            parsed.options.max_attempts = try std.fmt.parseInt(u32, args[index], 10);
        } else if (std.mem.startsWith(u8, arg, "--")) {
            return error.InvalidArgs;
        } else {
            try parsed.streams.append(allocator, arg);
        }
    }
    return parsed;
}

fn parseLeaseArgs(args: []const [:0]const u8) !jobs.LeaseOptions {
    var parsed = jobs.LeaseOptions{
        .worker_kind = "",
        .owner = "cli",
    };
    var index: usize = 0;
    while (index < args.len) : (index += 1) {
        const arg = args[index];
        if (std.mem.eql(u8, arg, "--worker")) {
            parsed.worker_kind = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--owner")) {
            parsed.owner = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--limit")) {
            parsed.limit = try std.fmt.parseInt(usize, try nextArg(args, &index), 10);
        } else if (std.mem.eql(u8, arg, "--ttl-ms")) {
            parsed.ttl_ms = try std.fmt.parseInt(i64, try nextArg(args, &index), 10);
        } else {
            return error.InvalidArgs;
        }
    }
    if (parsed.worker_kind.len == 0) return error.InvalidArgs;
    return parsed;
}

fn parseLeaseArgsWithDefault(args: []const [:0]const u8, worker_kind: []const u8) !jobs.LeaseOptions {
    var parsed = jobs.LeaseOptions{
        .worker_kind = worker_kind,
        .owner = "cli",
    };
    var index: usize = 0;
    while (index < args.len) : (index += 1) {
        const arg = args[index];
        if (std.mem.eql(u8, arg, "--worker")) {
            parsed.worker_kind = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--owner")) {
            parsed.owner = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--limit")) {
            parsed.limit = try std.fmt.parseInt(usize, try nextArg(args, &index), 10);
        } else if (std.mem.eql(u8, arg, "--ttl-ms")) {
            parsed.ttl_ms = try std.fmt.parseInt(i64, try nextArg(args, &index), 10);
        } else {
            return error.InvalidArgs;
        }
    }
    return parsed;
}

const ExtractRunCliArgs = struct {
    owner: []const u8 = "cli",
    limit: usize = 100_000,
    concurrency: usize = 8,
};

const CognitionRunCliArgs = struct {
    owner: []const u8 = "cli",
    limit: usize = 100_000,
    has_scope: bool = false,
    scope: ScopeCliArgs = .{},
};

fn parseCognitionRunArgs(args: []const [:0]const u8) !CognitionRunCliArgs {
    var parsed = CognitionRunCliArgs{};
    var index: usize = 0;
    while (index < args.len) : (index += 1) {
        const arg = args[index];
        if (std.mem.eql(u8, arg, "--owner")) {
            parsed.owner = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--limit")) {
            parsed.limit = try std.fmt.parseInt(usize, try nextArg(args, &index), 10);
        } else if (std.mem.eql(u8, arg, "--concurrency")) {
            _ = try std.fmt.parseInt(usize, try nextArg(args, &index), 10);
        } else if (try parseScopeArg(arg, args, &index, &parsed.scope)) {
            parsed.has_scope = true;
        } else {
            return error.InvalidArgs;
        }
    }
    if (parsed.limit == 0) return error.InvalidArgs;
    return parsed;
}

/// `jobs run extract [--limit N] [--owner ID] [--concurrency N]`; by default
/// every pending extract job runs, eight provider calls at a time.
fn parseExtractRunArgs(args: []const [:0]const u8) !ExtractRunCliArgs {
    var parsed = ExtractRunCliArgs{};
    var index: usize = 0;
    while (index < args.len) : (index += 1) {
        const arg = args[index];
        if (std.mem.eql(u8, arg, "--owner")) {
            parsed.owner = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--limit")) {
            parsed.limit = try std.fmt.parseInt(usize, try nextArg(args, &index), 10);
        } else if (std.mem.eql(u8, arg, "--concurrency")) {
            parsed.concurrency = try std.fmt.parseInt(usize, try nextArg(args, &index), 10);
        } else {
            return error.InvalidArgs;
        }
    }
    if (parsed.limit == 0 or parsed.concurrency == 0) return error.InvalidArgs;
    return parsed;
}

fn parseJobQid(args: []const [:0]const u8) ![]const u8 {
    if (args.len == 1 and !std.mem.startsWith(u8, args[0], "--")) return args[0];
    var index: usize = 0;
    while (index < args.len) : (index += 1) {
        if (std.mem.eql(u8, args[index], "--id")) return try nextArg(args, &index);
    }
    return error.InvalidArgs;
}

fn parseFailArgs(args: []const [:0]const u8) !FailCliArgs {
    var qid: ?[]const u8 = null;
    var error_json: []const u8 = "{}";
    var index: usize = 0;
    while (index < args.len) : (index += 1) {
        const arg = args[index];
        if (std.mem.eql(u8, arg, "--id")) {
            qid = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--error")) {
            error_json = try nextArg(args, &index);
        } else if (qid == null and !std.mem.startsWith(u8, arg, "--")) {
            qid = arg;
        } else {
            return error.InvalidArgs;
        }
    }
    return .{ .qid = qid orelse return error.InvalidArgs, .error_json = error_json };
}

fn buildRememberRequest(allocator: std.mem.Allocator, args: []const [:0]const u8) ![]u8 {
    const parsed = try parseRememberArgs(args);
    const text = parsed.text orelse return error.InvalidArgs;
    const message = .{
        .role = parsed.role,
        .content = text,
        .createdAt = parsed.created_at,
    };
    const messages = [_]@TypeOf(message){message};
    return stringifyAlloc(allocator, .{
        .jsonrpc = "2.0",
        .id = "cli_remember",
        .method = "memory.remember",
        .params = .{
            .sessionId = parsed.session_id,
            .scope = parsed.scope.json(),
            .messages = &messages,
            .extract = parsed.extract,
            .privacyClass = parsed.privacy_class,
        },
    });
}

fn buildRetrieveRequest(allocator: std.mem.Allocator, args: []const [:0]const u8) ![]u8 {
    var parsed = try parseRetrieveArgs(allocator, args);
    defer parsed.deinit(allocator);
    const query = parsed.query orelse return error.InvalidArgs;
    return stringifyAlloc(allocator, .{
        .jsonrpc = "2.0",
        .id = "cli_retrieve",
        .method = "memory.retrieve",
        .params = .{
            .query = query,
            .mode = parsed.mode,
            .scope = parsed.scope.json(),
            .budgetTokens = parsed.budget_tokens,
            .needs = parsed.needs.items,
            .options = .{
                .includeEvidence = parsed.include_evidence,
                .includeDebug = parsed.include_debug,
                .logTrace = parsed.include_debug,
            },
        },
    });
}

fn buildAnswerRequest(allocator: std.mem.Allocator, args: []const [:0]const u8) ![]u8 {
    var parsed = try parseAnswerArgs(allocator, args);
    defer parsed.deinit(allocator);
    const query = parsed.query orelse return error.InvalidArgs;
    return stringifyAlloc(allocator, .{
        .jsonrpc = "2.0",
        .id = "cli_answer",
        .method = "memory.answer",
        .params = .{
            .query = query,
            .mode = parsed.mode,
            .scope = parsed.scope.json(),
            .budgetTokens = parsed.budget_tokens,
            .needs = parsed.needs.items,
            .options = .{
                .includeEvidence = parsed.include_evidence,
                .includeDebug = parsed.include_debug,
                .logTrace = parsed.include_debug,
            },
        },
    });
}

fn buildInspectRequest(allocator: std.mem.Allocator, args: []const [:0]const u8) ![]u8 {
    const parsed = try parseInspectArgs(args);
    const qid = parsed.qid orelse return error.InvalidArgs;
    return stringifyAlloc(allocator, .{
        .jsonrpc = "2.0",
        .id = "cli_inspect",
        .method = "memory.inspect",
        .params = .{
            .qid = qid,
            .includeProvenance = true,
            .includeDependents = true,
            .includeRaw = true,
        },
    });
}

fn buildForgetRequest(allocator: std.mem.Allocator, args: []const [:0]const u8) ![]u8 {
    var parsed = try parseForgetArgs(allocator, args);
    defer parsed.deinit(allocator);
    if (parsed.qids.items.len == 0 and parsed.query == null) return error.InvalidArgs;
    return stringifyAlloc(allocator, .{
        .jsonrpc = "2.0",
        .id = "cli_forget",
        .method = "memory.forget",
        .params = .{
            .mode = parsed.mode,
            .selector = .{
                .qids = parsed.qids.items,
                .query = parsed.query,
                .scope = parsed.scope.json(),
            },
            .propagate = true,
            .dryRun = parsed.dry_run,
            .reason = parsed.reason,
        },
    });
}

fn buildFeedbackRequest(allocator: std.mem.Allocator, args: []const [:0]const u8) ![]u8 {
    const parsed = try parseFeedbackArgs(args);
    const retrieval_id = parsed.retrieval_id orelse return error.InvalidArgs;
    const rating = parsed.rating orelse return error.InvalidArgs;
    return stringifyAlloc(allocator, .{
        .jsonrpc = "2.0",
        .id = "cli_feedback",
        .method = "memory.feedback",
        .params = .{
            .retrievalId = retrieval_id,
            .rating = rating,
        },
    });
}

fn buildConsolidateRequest(allocator: std.mem.Allocator, args: []const [:0]const u8) ![]u8 {
    const parsed = try parseConsolidateArgs(args);
    return stringifyAlloc(allocator, .{
        .jsonrpc = "2.0",
        .id = "cli_consolidate",
        .method = "memory.core.consolidate",
        .params = .{
            .blockKey = parsed.block_key,
            .scope = parsed.scope.json(),
            .limit = parsed.limit,
        },
    });
}

fn buildSyncRequest(
    allocator: std.mem.Allocator,
    args: []const [:0]const u8,
    default_workspace_root: ?[]const u8,
) ![]u8 {
    const parsed = try parseSyncArgs(args);
    return stringifyAlloc(allocator, .{
        .jsonrpc = "2.0",
        .id = "cli_sync",
        .method = "memory.world.sync",
        .params = .{
            .scope = parsed.scope.json(),
            .workspaceRoot = parsed.workspace_root orelse default_workspace_root,
            .indexDirectory = parsed.index_codebase,
        },
    });
}

fn parseSyncArgs(args: []const [:0]const u8) !SyncCliArgs {
    var parsed = SyncCliArgs{};
    var index: usize = 0;
    while (index < args.len) : (index += 1) {
        const arg = args[index];
        if (std.mem.eql(u8, arg, "--workspace-root")) {
            parsed.workspace_root = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--index-codebase") or std.mem.eql(u8, arg, "--index-directory")) {
            parsed.index_codebase = true;
        } else if (try parseScopeArg(arg, args, &index, &parsed.scope)) {
            continue;
        } else {
            return error.InvalidArgs;
        }
    }
    return parsed;
}

fn parseRememberArgs(args: []const [:0]const u8) !RememberCliArgs {
    var parsed = RememberCliArgs{};
    var index: usize = 0;
    while (index < args.len) : (index += 1) {
        const arg = args[index];
        if (std.mem.eql(u8, arg, "--text")) {
            parsed.text = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--role")) {
            parsed.role = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--created-at")) {
            parsed.created_at = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--session")) {
            parsed.session_id = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--privacy")) {
            parsed.privacy_class = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--extract")) {
            parsed.extract = try parseBool(try nextArg(args, &index));
        } else if (std.mem.eql(u8, arg, "--no-extract")) {
            parsed.extract = false;
        } else if (try parseScopeArg(arg, args, &index, &parsed.scope)) {
            continue;
        } else {
            return error.InvalidArgs;
        }
    }
    return parsed;
}

fn parseRetrieveArgs(allocator: std.mem.Allocator, args: []const [:0]const u8) !RetrieveCliArgs {
    var parsed = RetrieveCliArgs{ .needs = std.ArrayList([]const u8).empty };
    errdefer parsed.deinit(allocator);
    var index: usize = 0;
    while (index < args.len) : (index += 1) {
        const arg = args[index];
        if (std.mem.eql(u8, arg, "--query")) {
            parsed.query = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--mode")) {
            parsed.mode = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--budget-tokens")) {
            parsed.budget_tokens = try std.fmt.parseInt(i64, try nextArg(args, &index), 10);
        } else if (std.mem.eql(u8, arg, "--need")) {
            try parsed.needs.append(allocator, try nextArg(args, &index));
        } else if (std.mem.eql(u8, arg, "--debug")) {
            parsed.include_debug = true;
        } else if (std.mem.eql(u8, arg, "--no-evidence")) {
            parsed.include_evidence = false;
        } else if (try parseScopeArg(arg, args, &index, &parsed.scope)) {
            continue;
        } else {
            return error.InvalidArgs;
        }
    }
    return parsed;
}

fn parseAnswerArgs(allocator: std.mem.Allocator, args: []const [:0]const u8) !AnswerCliArgs {
    var parsed = AnswerCliArgs{ .needs = std.ArrayList([]const u8).empty };
    errdefer parsed.deinit(allocator);
    var index: usize = 0;
    while (index < args.len) : (index += 1) {
        const arg = args[index];
        if (std.mem.eql(u8, arg, "--query")) {
            parsed.query = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--mode")) {
            parsed.mode = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--budget-tokens")) {
            parsed.budget_tokens = try std.fmt.parseInt(i64, try nextArg(args, &index), 10);
        } else if (std.mem.eql(u8, arg, "--need")) {
            try parsed.needs.append(allocator, try nextArg(args, &index));
        } else if (std.mem.eql(u8, arg, "--debug")) {
            parsed.include_debug = true;
        } else if (std.mem.eql(u8, arg, "--no-evidence")) {
            parsed.include_evidence = false;
        } else if (try parseScopeArg(arg, args, &index, &parsed.scope)) {
            continue;
        } else {
            return error.InvalidArgs;
        }
    }
    return parsed;
}

fn parseInspectArgs(args: []const [:0]const u8) !InspectCliArgs {
    var parsed = InspectCliArgs{};
    var index: usize = 0;
    while (index < args.len) : (index += 1) {
        const arg = args[index];
        if (std.mem.eql(u8, arg, "--id")) {
            parsed.qid = try nextArg(args, &index);
        } else if (parsed.qid == null and !std.mem.startsWith(u8, arg, "--")) {
            parsed.qid = arg;
        } else {
            return error.InvalidArgs;
        }
    }
    return parsed;
}

fn parseForgetArgs(allocator: std.mem.Allocator, args: []const [:0]const u8) !ForgetCliArgs {
    var parsed = ForgetCliArgs{ .qids = std.ArrayList([]const u8).empty };
    errdefer parsed.deinit(allocator);
    var index: usize = 0;
    while (index < args.len) : (index += 1) {
        const arg = args[index];
        if (std.mem.eql(u8, arg, "--id")) {
            try parsed.qids.append(allocator, try nextArg(args, &index));
        } else if (std.mem.eql(u8, arg, "--query")) {
            parsed.query = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--mode")) {
            parsed.mode = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--reason")) {
            parsed.reason = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--dry-run")) {
            parsed.dry_run = true;
        } else if (std.mem.eql(u8, arg, "--yes")) {
            parsed.dry_run = false;
        } else if (try parseScopeArg(arg, args, &index, &parsed.scope)) {
            continue;
        } else {
            return error.InvalidArgs;
        }
    }
    return parsed;
}

fn parseFeedbackArgs(args: []const [:0]const u8) !FeedbackCliArgs {
    var parsed = FeedbackCliArgs{};
    var index: usize = 0;
    while (index < args.len) : (index += 1) {
        const arg = args[index];
        if (std.mem.eql(u8, arg, "--retrieval")) {
            parsed.retrieval_id = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--rating")) {
            parsed.rating = try nextArg(args, &index);
        } else {
            return error.InvalidArgs;
        }
    }
    return parsed;
}

fn parseConsolidateArgs(args: []const [:0]const u8) !ConsolidateCliArgs {
    var parsed = ConsolidateCliArgs{};
    var index: usize = 0;
    while (index < args.len) : (index += 1) {
        const arg = args[index];
        if (std.mem.eql(u8, arg, "--block-key")) {
            parsed.block_key = try nextArg(args, &index);
        } else if (std.mem.eql(u8, arg, "--limit")) {
            parsed.limit = try std.fmt.parseInt(i64, try nextArg(args, &index), 10);
        } else if (try parseScopeArg(arg, args, &index, &parsed.scope)) {
            continue;
        } else {
            return error.InvalidArgs;
        }
    }
    return parsed;
}

fn parseScopeArg(arg: []const u8, args: []const [:0]const u8, index: *usize, scope: *ScopeCliArgs) !bool {
    if (std.mem.eql(u8, arg, "--tenant")) {
        scope.tenant_id = try nextArg(args, index);
        return true;
    }
    if (std.mem.eql(u8, arg, "--user")) {
        scope.user_id = try nextArg(args, index);
        return true;
    }
    if (std.mem.eql(u8, arg, "--agent")) {
        scope.agent_id = try nextArg(args, index);
        return true;
    }
    if (std.mem.eql(u8, arg, "--project")) {
        scope.project_id = try nextArg(args, index);
        return true;
    }
    return false;
}

fn nextArg(args: []const [:0]const u8, index: *usize) ![]const u8 {
    index.* += 1;
    if (index.* >= args.len) return error.InvalidArgs;
    return args[index.*];
}

fn parseBool(value: []const u8) !bool {
    if (std.mem.eql(u8, value, "true") or std.mem.eql(u8, value, "1") or std.mem.eql(u8, value, "yes")) return true;
    if (std.mem.eql(u8, value, "false") or std.mem.eql(u8, value, "0") or std.mem.eql(u8, value, "no")) return false;
    return error.InvalidArgs;
}

fn freeVerificationIssues(allocator: std.mem.Allocator, issues: []const @import("storage.zig").VerificationIssue) void {
    for (issues) |issue| {
        if (issue.qid) |qid| allocator.free(qid);
    }
    allocator.free(issues);
}

/// Concatenates issue lists, dropping a repeated (code, qid) pair: the
/// adapter and the forgetting checks can both report one derived node. The
/// kept issue borrows the dropped one's `relatedQid` when it has none. The
/// result borrows every string from `sources`.
fn mergeVerificationIssues(
    allocator: std.mem.Allocator,
    sources: []const []const storage.VerificationIssue,
) ![]storage.VerificationIssue {
    var merged = std.ArrayList(storage.VerificationIssue).empty;
    errdefer merged.deinit(allocator);
    for (sources) |issues| {
        next: for (issues) |issue| {
            for (merged.items) |*kept| {
                if (!std.mem.eql(u8, kept.code, issue.code)) continue;
                if (!optionalStringsEqual(kept.qid, issue.qid)) continue;
                if (kept.relatedQid == null) kept.relatedQid = issue.relatedQid;
                continue :next;
            }
            try merged.append(allocator, issue);
        }
    }
    return merged.toOwnedSlice(allocator);
}

fn optionalStringsEqual(left: ?[]const u8, right: ?[]const u8) bool {
    if (left == null or right == null) return left == null and right == null;
    return std.mem.eql(u8, left.?, right.?);
}

const VerifyPlan = struct {
    /// Names echoed in the report; borrowed from the arguments or constants.
    checks: []const []const u8,
    leaks: bool,
};

const default_verify_checks = [_][]const u8{ "schema", "provenance", "temporal", "forgetting", "streams" };

/// `verify` runs the default checks; `verify all` adds `leaks`; `leaks` or
/// `--leaks` adds the leak scan to whatever else is named.
fn parseVerifyChecks(allocator: std.mem.Allocator, requested: []const []const u8) !VerifyPlan {
    var checks = std.ArrayList([]const u8).empty;
    errdefer checks.deinit(allocator);
    var leaks = false;
    var named = false;
    for (requested) |arg| {
        if (std.mem.eql(u8, arg, "--leaks") or std.mem.eql(u8, arg, "leaks")) {
            leaks = true;
        } else if (std.mem.eql(u8, arg, "all")) {
            leaks = true;
            try checks.appendSlice(allocator, &default_verify_checks);
            named = true;
        } else {
            try checks.append(allocator, arg);
            named = true;
        }
    }
    if (!named) try checks.appendSlice(allocator, &default_verify_checks);
    if (leaks) try checks.append(allocator, "leaks");
    return .{ .checks = try checks.toOwnedSlice(allocator), .leaks = leaks };
}

fn stringifyAlloc(allocator: std.mem.Allocator, value: anytype) ![]u8 {
    var writer: std.Io.Writer.Allocating = .init(allocator);
    errdefer writer.deinit();
    try std.json.Stringify.value(value, .{}, &writer.writer);
    return writer.toOwnedSlice();
}

test "parseCliArgs accepts global flags before or after subcommands and rejects invalid flags" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var err_msg: ?[]const u8 = null;
    const after = try parseCliArgs(
        arena,
        &.{ "quipu", "remember", "--text", "hello", "--db", "/tmp/x.lattice", "--llm-provider", "openai" },
        &err_msg,
    );
    try std.testing.expectEqualStrings("/tmp/x.lattice", after.config.db_path.?);
    try std.testing.expectEqualStrings("openai", after.config.llm_provider.?);
    try std.testing.expectEqual(@as(usize, 3), after.command_args.len);
    try std.testing.expectEqualStrings("remember", after.command_args[0]);
    try std.testing.expectEqualStrings("--text", after.command_args[1]);
    try std.testing.expectEqualStrings("hello", after.command_args[2]);

    // Unknown pre-command flag fails with an actionable error.
    err_msg = null;
    try std.testing.expectError(
        error.InvalidCliArgs,
        parseCliArgs(arena, &.{ "quipu", "--unknown-flag", "status" }, &err_msg),
    );
    try std.testing.expect(std.mem.indexOf(u8, err_msg.?, "--unknown-flag") != null);

    // Invalid numeric flag value fails instead of silently dropping to null.
    err_msg = null;
    try std.testing.expectError(
        error.InvalidCliArgs,
        parseCliArgs(arena, &.{ "quipu", "--vector-dimensions", "notanumber", "status" }, &err_msg),
    );
}

test "openai embedding config, GEMINI_API_KEY, parseFileConfig, and smart serve defaults resolve cleanly" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var env = std.process.Environ.Map.init(arena);
    try env.put("GEMINI_API_KEY", "gem-secret");
    try env.put("OPENAI_API_KEY", "sk-openai-test");
    try env.put("OPENROUTER_EMBEDDING_MODEL", "should-not-bleed-into-openai");

    const yaml =
        \\db: /tmp/from-yaml.lattice
        \\background: on
        \\llm:
        \\  provider: google
        \\embedding:
        \\  provider: openai
        \\  dimensions: 512
        \\reranker:
        \\  url: http://127.0.0.1:7341/v1/rerank
        \\  model: bge-reranker
        \\consolidate: off
    ;
    const file_cfg = try parseFileConfig(arena, &env, yaml);
    try std.testing.expectEqualStrings("/tmp/from-yaml.lattice", file_cfg.db_path.?);
    try std.testing.expectEqualStrings("on", file_cfg.background.?);
    try std.testing.expectEqualStrings("off", file_cfg.consolidate.?);
    try std.testing.expectEqualStrings("google", file_cfg.llm_provider.?);
    try std.testing.expectEqualStrings("openai", file_cfg.embedding_provider.?);
    try std.testing.expectEqual(@as(?u16, 512), file_cfg.vector_dimensions);
    try std.testing.expectEqualStrings("http://127.0.0.1:7341/v1/rerank", file_cfg.reranker_url.?);

    const runtime_opts = runtimeOptionsFromConfig(std.testing.io, arena, &env, .{}, file_cfg);
    try std.testing.expectEqualStrings("google", runtime_opts.answer_provider.name);
    try std.testing.expectEqualStrings("gem-secret", runtime_opts.answer_provider.api_key.?);
    try std.testing.expectEqual(providers.ProviderKind.none, runtime_opts.entity_provider.kind);
    try std.testing.expectEqualStrings("http://127.0.0.1:7341/v1/rerank", runtime_opts.reranker.url.?);

    if (comptime build_options.enable_lattice) {
        const lattice_opts = try latticeOptionsFromConfig(arena, std.testing.io, &env, .{}, file_cfg, true);
        try std.testing.expectEqualStrings("https://api.openai.com/v1/embeddings", lattice_opts.embedding_url);
        try std.testing.expectEqualStrings("text-embedding-3-small", lattice_opts.embedding_model);
        try std.testing.expectEqualStrings("sk-openai-test", lattice_opts.embedding_api_key.?);
        try std.testing.expectEqual(@as(u16, 512), lattice_opts.vector_dimensions);
        try std.testing.expect(lattice_opts.embedding_request_dimensions);
    }

    // Smart defaults: standalone `serve` enables background & consolidate with an HTTP extractor,
    // while `serve-stdio` stays opt-in unless explicitly enabled.
    const http_extractor = providers.ProviderEndpoint{ .kind = .http, .name = "openai", .url = "https://api.openai.com/v1/chat/completions", .model = "gpt-4o-mini" };
    try std.testing.expect(backgroundWorkersFromConfig(&.{"serve"}, .{}, .{}, &env, http_extractor));
    try std.testing.expect(consolidateFromConfig(&.{"serve"}, .{}, .{}, &env, http_extractor));
    try std.testing.expect(!backgroundWorkersFromConfig(&.{"serve-stdio"}, .{}, .{}, &env, http_extractor));
    try std.testing.expect(!consolidateFromConfig(&.{"serve-stdio"}, .{}, .{}, &env, http_extractor));
    try std.testing.expect(!consolidateFromConfig(&.{"serve"}, .{}, file_cfg, &env, http_extractor));
}

test "ollama embedding config, URL normalization, existing store dimensions, and worker interval resolve cleanly" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    try std.testing.expectEqual(LatticeEmbeddingProviderKind.hash, try parseEmbeddingProvider("hash"));
    try std.testing.expectEqual(LatticeEmbeddingProviderKind.ollama, try parseEmbeddingProvider("ollama"));
    try std.testing.expectEqual(LatticeEmbeddingProviderKind.ollama, try parseEmbeddingProvider("OLLAMA"));

    // CLI parsing accepts --embedding-provider ollama and --worker-interval-ms.
    var err_msg: ?[]const u8 = null;
    const cli = try parseCliArgs(
        arena,
        &.{ "quipu", "--embedding-provider", "ollama", "--worker-interval-ms", "5000", "serve" },
        &err_msg,
    );
    try std.testing.expectEqualStrings("ollama", cli.config.embedding_provider.?);
    try std.testing.expectEqual(@as(?u32, 5000), cli.config.worker_interval_ms);

    err_msg = null;
    try std.testing.expectError(
        error.InvalidCliArgs,
        parseCliArgs(arena, &.{ "quipu", "--worker-interval-ms", "0", "serve" }, &err_msg),
    );

    var env = std.process.Environ.Map.init(arena);
    // Unrelated hosted keys must not leak into local Ollama auth headers.
    try env.put("OPENAI_API_KEY", "sk-unrelated");
    try env.put("OPENROUTER_API_KEY", "or-unrelated");

    // Top-level quipu.yaml `embeddingProvider: ollama` and `workerIntervalMs`.
    const yaml =
        \\embeddingProvider: ollama
        \\workerIntervalMs: 4500
    ;
    const file_cfg = try parseFileConfig(arena, &env, yaml);
    try std.testing.expectEqualStrings("ollama", file_cfg.embedding_provider.?);
    try std.testing.expectEqual(@as(?u32, 4500), file_cfg.worker_interval_ms);
    try std.testing.expectEqual(@as(u32, 4500), workerIntervalFromConfig(.{}, file_cfg, &env));
    try std.testing.expectEqual(@as(u32, 5000), workerIntervalFromConfig(cli.config, file_cfg, &env));

    if (comptime build_options.enable_lattice) {
        // 1. Global default when no embedding provider is set stays `hash` (128 dims).
        const default_opts = try latticeOptionsFromConfig(arena, std.testing.io, &env, .{}, .{}, true);
        try std.testing.expectEqual(LatticeEmbeddingProviderKind.hash, default_opts.embedding_provider);
        try std.testing.expectEqual(@as(u16, 128), default_opts.vector_dimensions);
        try std.testing.expectEqualStrings("lattice_hash_embed", default_opts.embedding_model);

        // 2. `--embedding-provider ollama` defaults to `nomic-embed-text`, 768 dims, and `/api/embed`.
        const ollama_defaults = try latticeOptionsFromConfig(
            arena,
            std.testing.io,
            &env,
            .{ .embedding_provider = "ollama" },
            .{},
            true,
        );
        try std.testing.expectEqual(LatticeEmbeddingProviderKind.ollama, ollama_defaults.embedding_provider);
        try std.testing.expectEqual(@as(u16, 768), ollama_defaults.vector_dimensions);
        try std.testing.expectEqualStrings("nomic-embed-text", ollama_defaults.embedding_model);
        try std.testing.expectEqualStrings("http://localhost:11434/api/embed", ollama_defaults.embedding_url);
        try std.testing.expectEqual(@as(?[]const u8, null), ollama_defaults.embedding_api_key);

        // 3. `OLLAMA_BASE_URL` root and `/v1` normalize cleanly; `OLLAMA_EMBEDDING_URL` and `OLLAMA_EMBEDDING_MODEL` win.
        try env.put("QUIPU_EMBEDDING_PROVIDER", "ollama");
        try env.put("OLLAMA_BASE_URL", "http://127.0.0.1:11434/");
        try env.put("QUIPU_EMBEDDING_MODEL", "mxbai-embed-large");
        const from_base = try latticeOptionsFromConfig(arena, std.testing.io, &env, .{}, .{}, true);
        try std.testing.expectEqualStrings("http://127.0.0.1:11434/api/embed", from_base.embedding_url);
        try std.testing.expectEqualStrings("mxbai-embed-large", from_base.embedding_model);

        try env.put("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1/");
        try env.put("OLLAMA_EMBEDDING_MODEL", "snowflake-arctic-embed");
        const from_v1 = try latticeOptionsFromConfig(arena, std.testing.io, &env, .{}, .{}, true);
        try std.testing.expectEqualStrings("http://127.0.0.1:11434/v1/embeddings", from_v1.embedding_url);
        try std.testing.expectEqualStrings("snowflake-arctic-embed", from_v1.embedding_model);

        try env.put("OLLAMA_EMBEDDING_URL", "http://127.0.0.1:11434/api/embeddings");
        const from_explicit_env = try latticeOptionsFromConfig(arena, std.testing.io, &env, .{}, .{}, true);
        try std.testing.expectEqualStrings("http://127.0.0.1:11434/api/embeddings", from_explicit_env.embedding_url);

        // 4. Opening an existing `.lattice` store with `--embedding-provider ollama` and no explicit
        // `--vector-dimensions` preserves the store's recorded dimensions (384), while `reindex` targets 768.
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const existing_path = try std.fmt.allocPrint(arena, ".zig-cache/tmp/{s}/existing-384.lattice", .{tmp.sub_path[0..]});
        {
            var created = try lattice_storage.LatticeAdapter.open(std.testing.allocator, existing_path, .{
                .io = std.testing.io,
                .vector_dimensions = 384,
            });
            created.deinit();
        }
        const preserved_opts = try latticeOptionsFromConfig(
            arena,
            std.testing.io,
            &env,
            .{ .db_path = existing_path, .embedding_provider = "ollama" },
            .{},
            true,
        );
        try std.testing.expectEqual(@as(u16, 384), preserved_opts.vector_dimensions);
        var reopened = try lattice_storage.LatticeAdapter.open(std.testing.allocator, existing_path, preserved_opts);
        reopened.deinit();

        const reindex_opts = try latticeOptionsFromConfig(
            arena,
            std.testing.io,
            &env,
            .{ .db_path = existing_path, .embedding_provider = "ollama" },
            .{},
            false,
        );
        try std.testing.expectEqual(@as(u16, 768), reindex_opts.vector_dimensions);
    }
}

test "parseCognitionRunArgs parses optional scope, owner, and limit flags cleanly" {
    const defaults = try parseCognitionRunArgs(&.{});
    try std.testing.expectEqualStrings("cli", defaults.owner);
    try std.testing.expectEqual(@as(usize, 100_000), defaults.limit);
    try std.testing.expect(!defaults.has_scope);

    const scoped = try parseCognitionRunArgs(&.{ "--project", "repo:dsp", "--user", "u_dev", "--limit", "50", "--owner", "eval" });
    try std.testing.expect(scoped.has_scope);
    try std.testing.expectEqualStrings("repo:dsp", scoped.scope.project_id.?);
    try std.testing.expectEqualStrings("u_dev", scoped.scope.user_id.?);
    try std.testing.expectEqual(@as(usize, 50), scoped.limit);
    try std.testing.expectEqualStrings("eval", scoped.owner);

    try std.testing.expectError(error.InvalidArgs, parseCognitionRunArgs(&.{ "--limit", "0" }));
    try std.testing.expectError(error.InvalidArgs, parseCognitionRunArgs(&.{"--bogus"}));
}

fn isDashboardCommand(cmd_args: []const [:0]const u8) bool {
    return cmd_args.len > 0 and
        (std.mem.eql(u8, cmd_args[0], "dashboard") or std.mem.eql(u8, cmd_args[0], "studio"));
}

fn parseDashboardArgs(sub_args: []const [:0]const u8, db_path: ?[]const u8) !dashboard.DashboardOptions {
    var opts = dashboard.DashboardOptions{
        .db_path = db_path,
    };
    var i: usize = 0;
    while (i < sub_args.len) : (i += 1) {
        const arg: []const u8 = sub_args[i];
        if (std.mem.eql(u8, arg, "--host")) {
            if (i + 1 >= sub_args.len) return error.InvalidArgs;
            i += 1;
            opts.host = sub_args[i];
        } else if (std.mem.eql(u8, arg, "--port") or std.mem.eql(u8, arg, "-p")) {
            if (i + 1 >= sub_args.len) return error.InvalidArgs;
            i += 1;
            opts.port = std.fmt.parseInt(u16, sub_args[i], 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--open")) {
            opts.open_browser = true;
        } else if (std.mem.eql(u8, arg, "--read-only") or std.mem.eql(u8, arg, "--readonly")) {
            opts.read_only = true;
        } else {
            return error.InvalidArgs;
        }
    }
    return opts;
}

fn runDashboardOverDaemonSocket(
    io: std.Io,
    allocator: std.mem.Allocator,
    socket_path: []const u8,
    dash_opts: dashboard.DashboardOptions,
) !void {
    var stdout_buffer: [4096]u8 = undefined;
    var stdout_file_writer: std.Io.File.Writer = .init(.stdout(), io, &stdout_buffer);
    const stdout = &stdout_file_writer.interface;
    defer stdout.flush() catch {};

    var stderr_buffer: [1024]u8 = undefined;
    var stderr_file_writer: std.Io.File.Writer = .init(.stderr(), io, &stderr_buffer);
    const stderr = &stderr_file_writer.interface;
    defer stderr.flush() catch {};

    try dashboard.serve(io, allocator, .{ .daemon_socket = socket_path }, stdout, stderr, dash_opts);
}

const default_project_cartridge_rel = ".quipu/project.lattice";

fn canonicalPathOrDupe(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    if (std.fs.path.isAbsolute(path)) {
        return allocator.dupe(u8, path);
    }
    if (std.Io.Dir.cwd().realPathFileAlloc(io, path, allocator)) |real| {
        return real;
    } else |_| {
        if (std.Io.Dir.cwd().realPathFileAlloc(io, ".", allocator)) |cwd_real| {
            defer allocator.free(cwd_real);
            return std.fs.path.resolve(allocator, &.{ cwd_real, path });
        } else |_| {
            return allocator.dupe(u8, path);
        }
    }
}

fn fileExistsOnDisk(io: std.Io, path: []const u8) bool {
    const f = (if (std.fs.path.isAbsolute(path))
        std.Io.Dir.openFileAbsolute(io, path, .{})
    else
        std.Io.Dir.cwd().openFile(io, path, .{})) catch return false;
    f.close(io);
    return true;
}

fn resolveEffectiveMountPaths(
    allocator: std.mem.Allocator,
    io: std.Io,
    primary_db_path: ?[]const u8,
    explicit_mounts: []const []const u8,
) ![]const []const u8 {
    var out = std.ArrayList([]const u8).empty;
    errdefer out.deinit(allocator);

    const primary_canon = if (primary_db_path) |pdb|
        try canonicalPathOrDupe(allocator, io, pdb)
    else
        null;
    defer if (primary_canon) |pc| allocator.free(pc);

    var seen_canon = std.ArrayList([]u8).empty;
    defer {
        for (seen_canon.items) |s| allocator.free(s);
        seen_canon.deinit(allocator);
    }

    for (explicit_mounts) |mp| {
        const trimmed = std.mem.trim(u8, mp, " \t\r\n");
        if (trimmed.len == 0) continue;
        const mc = try canonicalPathOrDupe(allocator, io, trimmed);
        if (primary_canon) |pc| {
            if (std.mem.eql(u8, pc, mc)) {
                allocator.free(mc);
                continue;
            }
        }
        var dup_mount = false;
        for (seen_canon.items) |prev| {
            if (std.mem.eql(u8, prev, mc)) {
                dup_mount = true;
                break;
            }
        }
        if (dup_mount) {
            allocator.free(mc);
            continue;
        }
        try seen_canon.append(allocator, mc);
        try out.append(allocator, try allocator.dupe(u8, trimmed));
    }

    // Auto-mount `<cwd>/.quipu/project.lattice` when it exists on disk and is distinct from `--db`!
    if (fileExistsOnDisk(io, default_project_cartridge_rel)) {
        const auto_canon = try canonicalPathOrDupe(allocator, io, default_project_cartridge_rel);
        var skip = if (primary_canon) |pc| std.mem.eql(u8, pc, auto_canon) else false;
        if (!skip) {
            for (seen_canon.items) |prev| {
                if (std.mem.eql(u8, prev, auto_canon)) {
                    skip = true;
                    break;
                }
            }
        }
        if (skip) {
            allocator.free(auto_canon);
        } else {
            try seen_canon.append(allocator, auto_canon);
            try out.append(allocator, try allocator.dupe(u8, default_project_cartridge_rel));
        }
    }

    return out.toOwnedSlice(allocator);
}

fn emitEmptyHookJson(io: std.Io) !void {
    var stdout_buffer: [256]u8 = undefined;
    var stdout_file_writer: std.Io.File.Writer = .init(.stdout(), io, &stdout_buffer);
    const stdout = &stdout_file_writer.interface;
    defer stdout.flush() catch {};
    try stdout.writeAll("{}\n");
}

const ParsedHookRunCli = struct {
    event: hooks.HookEvent,
    options: hooks.HookRunOptions = .{},
};

fn parseHookRunCliArgs(
    environ_map: ?*const std.process.Environ.Map,
    args: []const [:0]const u8,
) !ParsedHookRunCli {
    if (args.len == 0) return error.InvalidHookArgs;
    const event = hooks.HookEvent.parse(args[0]) orelse return error.InvalidHookArgs;
    var opts = hooks.HookRunOptions{
        .project_id = if (environ_map) |em| em.get("QUIPU_PROJECT_ID") else null,
    };

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg: []const u8 = args[i];
        if (std.mem.eql(u8, arg, "--project")) {
            opts.project_id = try nextArg(args, &i);
        } else if (std.mem.eql(u8, arg, "--user")) {
            opts.user_id = try nextArg(args, &i);
        } else if (std.mem.eql(u8, arg, "--tenant")) {
            opts.tenant_id = try nextArg(args, &i);
        } else if (std.mem.eql(u8, arg, "--agent")) {
            opts.agent_id = try nextArg(args, &i);
        } else if (std.mem.eql(u8, arg, "--hook-sleep-mode") or std.mem.eql(u8, arg, "--sleep-mode")) {
            const raw = try nextArg(args, &i);
            if (cognition.CognitionMode.parse(raw) == null) return error.InvalidHookArgs;
            opts.sleep_mode = raw;
        } else if (std.mem.eql(u8, arg, "--salience-threshold")) {
            const raw = try nextArg(args, &i);
            const val = std.fmt.parseFloat(f64, raw) catch return error.InvalidHookArgs;
            if (!std.math.isFinite(val) or val < 0.0 or val > 1.0) return error.InvalidHookArgs;
            opts.salience_threshold = val;
        } else {
            return error.InvalidHookArgs;
        }
    }
    return .{ .event = event, .options = opts };
}

fn readHookStdinAlloc(io: std.Io, allocator: std.mem.Allocator) []u8 {
    var stdin_buffer: [4096]u8 = undefined;
    var stdin_file_reader: std.Io.File.Reader = .init(.stdin(), io, &stdin_buffer);
    return stdin_file_reader.interface.allocRemaining(allocator, .limited(4 * 1024 * 1024)) catch {
        return allocator.dupe(u8, "") catch &.{};
    };
}

fn tryRunHookViaDaemon(
    io: std.Io,
    allocator: std.mem.Allocator,
    environ_map: *const std.process.Environ.Map,
    run_args: []const [:0]const u8,
    socket_path: []const u8,
) !bool {
    var stdout_buffer: [4096]u8 = undefined;
    var stdout_file_writer: std.Io.File.Writer = .init(.stdout(), io, &stdout_buffer);
    const stdout = &stdout_file_writer.interface;
    defer stdout.flush() catch {};

    const parsed = parseHookRunCliArgs(environ_map, run_args) catch {
        _ = printCliError(stdout, allocator, "usage: quipu hook run <user-prompt-submit|pre-tool-use|post-tool-use|stop> [--project ID] [--hook-sleep-mode deterministic|auto]") catch {};
        std.process.exit(1);
    };

    if (!daemon.isDaemonAlive(allocator, io, socket_path)) return false;

    const stdin_bytes = readHookStdinAlloc(io, allocator);
    defer if (stdin_bytes.len > 0) allocator.free(stdin_bytes);

    var sock_ctx = DaemonSocketHookCtx{
        .io = io,
        .socket_path = socket_path,
    };
    const output = try hooks.evaluateLifecycleHook(
        allocator,
        parsed.event,
        stdin_bytes,
        parsed.options,
        &sock_ctx,
        DaemonSocketHookCtx.dispatch,
    );
    defer allocator.free(output);
    try stdout.print("{s}\n", .{output});
    return true;
}

const DaemonSocketHookCtx = struct {
    io: std.Io,
    socket_path: []const u8,

    fn dispatch(raw_ctx: *anyopaque, allocator: std.mem.Allocator, req: []const u8) anyerror![]u8 {
        const self: *DaemonSocketHookCtx = @ptrCast(@alignCast(raw_ctx));
        return daemon.sendOneRequest(allocator, self.io, self.socket_path, req);
    }
};

fn runHookCommandWithRuntime(
    io: std.Io,
    allocator: std.mem.Allocator,
    environ_map: ?*const std.process.Environ.Map,
    run_args: []const [:0]const u8,
    runtime: *runtime_mod.Runtime,
) !void {
    var stdout_buffer: [4096]u8 = undefined;
    var stdout_file_writer: std.Io.File.Writer = .init(.stdout(), io, &stdout_buffer);
    const stdout = &stdout_file_writer.interface;
    defer stdout.flush() catch {};

    const parsed = parseHookRunCliArgs(environ_map, run_args) catch {
        return printCliError(stdout, allocator, "usage: quipu hook run <user-prompt-submit|pre-tool-use|post-tool-use|stop> [--project ID] [--hook-sleep-mode deterministic|auto]");
    };

    const stdin_bytes = readHookStdinAlloc(io, allocator);
    defer if (stdin_bytes.len > 0) allocator.free(stdin_bytes);

    const RuntimeHookDispatcher = struct {
        fn call(raw_rt: *anyopaque, alloc: std.mem.Allocator, req: []const u8) anyerror![]u8 {
            const rt: *runtime_mod.Runtime = @ptrCast(@alignCast(raw_rt));
            return rt.dispatch(alloc, req);
        }
    };

    const output = try hooks.evaluateLifecycleHook(
        allocator,
        parsed.event,
        stdin_bytes,
        parsed.options,
        runtime,
        RuntimeHookDispatcher.call,
    );
    defer allocator.free(output);
    try stdout.print("{s}\n", .{output});
}

fn runHookConfigCommand(
    io: std.Io,
    allocator: std.mem.Allocator,
    environ_map: *std.process.Environ.Map,
    sub_args: []const [:0]const u8,
) !void {
    var stdout_buffer: [4096]u8 = undefined;
    var stdout_file_writer: std.Io.File.Writer = .init(.stdout(), io, &stdout_buffer);
    const stdout = &stdout_file_writer.interface;
    defer stdout.flush() catch {};

    if (sub_args.len == 0) {
        return printCliError(stdout, allocator, "usage: quipu hook install|uninstall|status|run ...");
    }
    const action: []const u8 = sub_args[0];
    const home_dir = environ_map.get("HOME");

    if (std.mem.eql(u8, action, "status")) {
        var is_global = false;
        var workspace_dir: ?[]const u8 = null;
        var i: usize = 1;
        while (i < sub_args.len) : (i += 1) {
            const arg: []const u8 = sub_args[i];
            if (std.mem.eql(u8, arg, "--global")) {
                is_global = true;
            } else if (std.mem.eql(u8, arg, "--project")) {
                is_global = false;
            } else if (std.mem.eql(u8, arg, "--dir")) {
                workspace_dir = nextArg(sub_args, &i) catch {
                    return printCliError(stdout, allocator, "--dir requires a directory path");
                };
            } else {
                return printCliError(stdout, allocator, "usage: quipu hook status [--project|--global] [--dir DIR]");
            }
        }
        const entries = try hooks.inspectHooksStatus(allocator, io, .{
            .is_global = is_global,
            .workspace_dir = workspace_dir,
            .home_dir = home_dir,
        });
        defer {
            for (entries) |e| e.deinit(allocator);
            allocator.free(entries);
        }
        const resp = try stringifyAlloc(allocator, .{
            .status = "ok",
            .scope = if (is_global) "global" else "project",
            .harnesses = entries,
        });
        defer allocator.free(resp);
        try stdout.print("{s}\n", .{resp});
        return;
    }

    if (std.mem.eql(u8, action, "install")) {
        if (sub_args.len < 2) {
            return printCliError(stdout, allocator, "usage: quipu hook install <claude-code|cursor|codex> [--project|--global] [--dir DIR] [--quipu-bin PATH]");
        }
        const harness = hooks.HarnessTarget.parse(sub_args[1]) orelse {
            return printCliError(stdout, allocator, "unsupported harness; expected claude-code, cursor, or codex");
        };
        var is_global = false;
        var workspace_dir: ?[]const u8 = null;
        var quipu_bin: []const u8 = "quipu";
        var sleep_mode: []const u8 = "deterministic";
        var i: usize = 2;
        while (i < sub_args.len) : (i += 1) {
            const arg: []const u8 = sub_args[i];
            if (std.mem.eql(u8, arg, "--global")) {
                is_global = true;
            } else if (std.mem.eql(u8, arg, "--project")) {
                is_global = false;
            } else if (std.mem.eql(u8, arg, "--dir")) {
                workspace_dir = nextArg(sub_args, &i) catch {
                    return printCliError(stdout, allocator, "--dir requires a directory path");
                };
            } else if (std.mem.eql(u8, arg, "--quipu-bin")) {
                quipu_bin = nextArg(sub_args, &i) catch {
                    return printCliError(stdout, allocator, "--quipu-bin requires an executable path");
                };
            } else if (std.mem.eql(u8, arg, "--hook-sleep-mode")) {
                const raw = nextArg(sub_args, &i) catch {
                    return printCliError(stdout, allocator, "--hook-sleep-mode requires deterministic, auto, or llm-only");
                };
                if (cognition.CognitionMode.parse(raw) == null) {
                    return printCliError(stdout, allocator, "invalid --hook-sleep-mode; expected deterministic, auto, or llm-only");
                }
                sleep_mode = raw;
            } else {
                return printCliError(stdout, allocator, "usage: quipu hook install <claude-code|cursor|codex> [--project|--global] [--dir DIR] [--quipu-bin PATH]");
            }
        }
        const cfg_path = try hooks.installHarnessHooks(allocator, io, .{
            .harness = harness,
            .is_global = is_global,
            .workspace_dir = workspace_dir,
            .home_dir = home_dir,
            .quipu_bin = quipu_bin,
            .sleep_mode = sleep_mode,
        });
        defer allocator.free(cfg_path);
        const resp = try stringifyAlloc(allocator, .{
            .status = "ok",
            .action = "installed",
            .harness = harness.asString(),
            .scope = if (is_global) "global" else "project",
            .configPath = cfg_path,
        });
        defer allocator.free(resp);
        try stdout.print("{s}\n", .{resp});
        return;
    }

    if (std.mem.eql(u8, action, "uninstall")) {
        if (sub_args.len < 2) {
            return printCliError(stdout, allocator, "usage: quipu hook uninstall <claude-code|cursor|codex> [--project|--global] [--dir DIR]");
        }
        const harness = hooks.HarnessTarget.parse(sub_args[1]) orelse {
            return printCliError(stdout, allocator, "unsupported harness; expected claude-code, cursor, or codex");
        };
        var is_global = false;
        var workspace_dir: ?[]const u8 = null;
        var i: usize = 2;
        while (i < sub_args.len) : (i += 1) {
            const arg: []const u8 = sub_args[i];
            if (std.mem.eql(u8, arg, "--global")) {
                is_global = true;
            } else if (std.mem.eql(u8, arg, "--project")) {
                is_global = false;
            } else if (std.mem.eql(u8, arg, "--dir")) {
                workspace_dir = nextArg(sub_args, &i) catch {
                    return printCliError(stdout, allocator, "--dir requires a directory path");
                };
            } else {
                return printCliError(stdout, allocator, "usage: quipu hook uninstall <claude-code|cursor|codex> [--project|--global] [--dir DIR]");
            }
        }
        const uninst = try hooks.uninstallHarnessHooks(allocator, io, .{
            .harness = harness,
            .is_global = is_global,
            .workspace_dir = workspace_dir,
            .home_dir = home_dir,
        });
        defer allocator.free(uninst.config_path);
        const resp = try stringifyAlloc(allocator, .{
            .status = "ok",
            .action = "uninstalled",
            .harness = harness.asString(),
            .modified = uninst.modified,
            .configPath = uninst.config_path,
        });
        defer allocator.free(resp);
        try stdout.print("{s}\n", .{resp});
        return;
    }

    return printCliError(stdout, allocator, "unsupported hook subcommand; expected install, uninstall, status, or run");
}

fn runCartridgeInspectCommand(
    io: std.Io,
    allocator: std.mem.Allocator,
    args: []const [:0]const u8,
) !void {
    var stdout_buffer: [4096]u8 = undefined;
    var stdout_file_writer: std.Io.File.Writer = .init(.stdout(), io, &stdout_buffer);
    const stdout = &stdout_file_writer.interface;
    defer stdout.flush() catch {};

    if (comptime !build_options.enable_lattice) {
        return printCliError(stdout, allocator, "cartridge inspect requires a LatticeDB-enabled build");
    }

    var target_path: ?[]const u8 = null;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg: []const u8 = args[i];
        if (std.mem.eql(u8, arg, "--path")) {
            target_path = nextArg(args, &i) catch {
                return printCliError(stdout, allocator, "--path requires a cartridge file path");
            };
        } else if (!std.mem.startsWith(u8, arg, "-") and target_path == null) {
            target_path = arg;
        } else {
            return printCliError(stdout, allocator, "usage: quipu cartridge inspect <path.lattice>");
        }
    }
    const db_path = target_path orelse {
        return printCliError(stdout, allocator, "usage: quipu cartridge inspect <path.lattice>");
    };

    var inspected = cartridge.inspectCartridge(allocator, io, db_path) catch |err| {
        const msg = try std.fmt.allocPrint(allocator, "failed to inspect cartridge '{s}': {s}", .{ db_path, @errorName(err) });
        defer allocator.free(msg);
        return printCliError(stdout, allocator, msg);
    };
    defer inspected.deinit(allocator);

    const resp = try stringifyAlloc(allocator, .{
        .status = "ok",
        .path = inspected.path,
        .cartridgeId = inspected.cartridgeId,
        .name = inspected.name,
        .version = inspected.version,
        .createdAt = inspected.createdAt,
        .includeRaw = inspected.includeRaw,
        .nodeCount = inspected.nodeCount,
        .edgeCount = inspected.edgeCount,
        .labelCounts = inspected.labelCounts,
    });
    defer allocator.free(resp);
    try stdout.print("{s}\n", .{resp});
}

fn buildCartridgeRpcRequest(allocator: std.mem.Allocator, sub_args: []const [:0]const u8) ![]u8 {
    if (sub_args.len == 0) return error.InvalidCartridgeArgs;
    const sub: []const u8 = sub_args[0];

    if (std.mem.eql(u8, sub, "list")) {
        if (sub_args.len != 1) return error.InvalidCartridgeArgs;
        return allocator.dupe(u8, "{\"jsonrpc\":\"2.0\",\"id\":\"cli_cartridge_list\",\"method\":\"memory.cartridge.list\",\"params\":{}}");
    }

    if (std.mem.eql(u8, sub, "pack") or std.mem.eql(u8, sub, "export")) {
        var out_path: ?[]const u8 = null;
        var name: ?[]const u8 = null;
        var version: []const u8 = cartridge.default_cartridge_version;
        var include_raw = false;
        var scope = ScopeCliArgs{};

        var i: usize = 1;
        while (i < sub_args.len) : (i += 1) {
            const arg: []const u8 = sub_args[i];
            if (try parseScopeArg(arg, sub_args, &i, &scope)) continue;
            if (std.mem.eql(u8, arg, "--out") or std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--path")) {
                out_path = try nextArg(sub_args, &i);
            } else if (std.mem.eql(u8, arg, "--name")) {
                name = try nextArg(sub_args, &i);
            } else if (std.mem.eql(u8, arg, "--version")) {
                version = try nextArg(sub_args, &i);
            } else if (std.mem.eql(u8, arg, "--include-raw")) {
                include_raw = true;
            } else if (std.mem.eql(u8, arg, "--derived-only")) {
                include_raw = false;
            } else {
                return error.InvalidCartridgeArgs;
            }
        }
        const path = out_path orelse return error.InvalidCartridgeArgs;
        return stringifyAlloc(allocator, .{
            .jsonrpc = "2.0",
            .id = "cli_cartridge_pack",
            .method = "memory.cartridge.export",
            .params = .{
                .path = path,
                .name = name,
                .version = version,
                .includeRaw = include_raw,
                .scope = scope.json(),
            },
        });
    }

    return error.InvalidCartridgeArgs;
}

test "parseDashboardArgs supports dashboard and studio CLI flags" {
    try std.testing.expect(isDashboardCommand(&.{"dashboard"}));
    try std.testing.expect(isDashboardCommand(&.{"studio"}));
    try std.testing.expect(!isDashboardCommand(&.{"serve"}));

    const defaults = try parseDashboardArgs(&.{}, "/tmp/demo.lattice");
    try std.testing.expectEqualStrings("127.0.0.1", defaults.host);
    try std.testing.expectEqual(@as(u16, 7338), defaults.port);
    try std.testing.expect(!defaults.open_browser);
    try std.testing.expect(!defaults.read_only);
    try std.testing.expectEqualStrings("/tmp/demo.lattice", defaults.db_path.?);

    const custom = try parseDashboardArgs(&.{ "--host", "localhost", "--port", "0", "--open", "--read-only" }, null);
    try std.testing.expectEqualStrings("localhost", custom.host);
    try std.testing.expectEqual(@as(u16, 0), custom.port);
    try std.testing.expect(custom.open_browser);
    try std.testing.expect(custom.read_only);
    try std.testing.expectEqual(@as(?[]const u8, null), custom.db_path);

    try std.testing.expectError(error.InvalidArgs, parseDashboardArgs(&.{ "--port", "99999" }, null));
    try std.testing.expectError(error.InvalidArgs, parseDashboardArgs(&.{"--unknown"}, null));
}

test "LatticeDB 0.24.0 local GGUF embedding, local reranker, and encryption key CLI config" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var err_msg: ?[]const u8 = null;
    const cli = try parseCliArgs(
        arena,
        &.{
            "quipu",
            "--embedding-provider",
            "local",
            "--encryption-key",
            "vault-secret",
            "--reranker-url",
            "local://bge-reranker",
            "status",
        },
        &err_msg,
    );
    try std.testing.expectEqualStrings("local", cli.config.embedding_provider.?);
    try std.testing.expectEqualStrings("vault-secret", cli.config.encryption_key.?);
    try std.testing.expectEqualStrings("local://bge-reranker", cli.config.reranker_url.?);

    var env = std.process.Environ.Map.init(arena);
    if (comptime build_options.enable_lattice) {
        const opts = try latticeOptionsFromConfig(arena, std.testing.io, &env, cli.config, .{}, false);
        try std.testing.expectEqual(LatticeEmbeddingProviderKind.local, opts.embedding_provider);
        try std.testing.expectEqualStrings("bge-small", opts.embedding_model);
        try std.testing.expectEqual(@as(u16, 384), opts.vector_dimensions);
        try std.testing.expectEqualStrings("vault-secret", opts.encryption_key.?);

        const reranker_ep = rerankerEndpointFromConfig(arena, &env, cli.config, .{});
        try std.testing.expectEqual(providers.ProviderKind.callback, reranker_ep.kind);
        try std.testing.expectEqualStrings("bge-reranker", reranker_ep.model.?);
    }
}

test "CLI sync subcommand and --workspace-root flag build memory.world.sync JSON-RPC request" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var err_msg: ?[]const u8 = null;
    const cli = try parseCliArgs(
        arena,
        &.{ "quipu", "sync", "--workspace-root", "/tmp/my-repo", "--index-codebase", "--project", "repo:demo" },
        &err_msg,
    );
    try std.testing.expectEqualStrings("/tmp/my-repo", cli.config.workspace_root.?);
    try std.testing.expectEqualStrings("sync", cli.command_args[0]);
    try std.testing.expect(commandCanProxyViaDaemon(cli.command_args));
    try std.testing.expect(commandUsesDefaultDb(cli.command_args));

    const sync_req = try buildSyncRequest(std.testing.allocator, cli.command_args[1..], cli.config.workspace_root);
    defer std.testing.allocator.free(sync_req);
    try std.testing.expect(std.mem.indexOf(u8, sync_req, "\"method\":\"memory.world.sync\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, sync_req, "\"workspaceRoot\":\"/tmp/my-repo\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, sync_req, "\"indexDirectory\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, sync_req, "\"projectId\":\"repo:demo\"") != null);
}

test "hook and cartridge CLI argument parsing and repeatable --mount flags" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var err_msg: ?[]const u8 = null;
    const cli = try parseCliArgs(
        arena,
        &.{
            "quipu",
            "--db",
            "/tmp/primary.lattice",
            "--mount",
            "/tmp/cart1.lattice",
            "--mount",
            "/tmp/cart2.lattice",
            "cartridge",
            "pack",
            "--out",
            "/tmp/out.lattice",
            "--name",
            "team-pack",
            "--project",
            "repo:team",
        },
        &err_msg,
    );
    try std.testing.expectEqual(@as(usize, 2), cli.config.mount_paths.len);
    try std.testing.expectEqualStrings("/tmp/cart1.lattice", cli.config.mount_paths[0]);
    try std.testing.expectEqualStrings("/tmp/cart2.lattice", cli.config.mount_paths[1]);
    try std.testing.expect(commandCanProxyViaDaemon(cli.command_args));
    try std.testing.expect(commandUsesDefaultDb(cli.command_args));

    // `hook install` and `cartridge inspect` do NOT force creating a default DB.
    try std.testing.expect(!commandUsesDefaultDb(&.{ "hook", "install", "claude-code" }));
    try std.testing.expect(!commandUsesDefaultDb(&.{ "cartridge", "inspect", "/tmp/c.lattice" }));
    try std.testing.expect(commandUsesDefaultDb(&.{ "hook", "run", "pre-tool-use" }));

    const pack_req = try buildCartridgeRpcRequest(std.testing.allocator, cli.command_args[1..]);
    defer std.testing.allocator.free(pack_req);
    try std.testing.expect(std.mem.indexOf(u8, pack_req, "\"method\":\"memory.cartridge.export\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, pack_req, "\"name\":\"team-pack\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, pack_req, "\"includeRaw\":false") != null);

    const list_req = try buildCartridgeRpcRequest(std.testing.allocator, &.{"list"});
    defer std.testing.allocator.free(list_req);
    try std.testing.expect(std.mem.indexOf(u8, list_req, "\"method\":\"memory.cartridge.list\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, list_req, "\"params\":{}") != null);

    const hook_parsed = try parseHookRunCliArgs(null, &.{ "stop", "--project", "repo:demo", "--hook-sleep-mode", "auto" });
    try std.testing.expectEqual(hooks.HookEvent.stop, hook_parsed.event);
    try std.testing.expectEqualStrings("repo:demo", hook_parsed.options.project_id.?);
    try std.testing.expectEqualStrings("auto", hook_parsed.options.sleep_mode);
}
