//! Deterministic `<5ms` Lifecycle Hook Engine and Prompt-Cache-Preserving
//! Two-Tier Context Protocol (`<quipu_core_prefix>` + `<quipu_reminder>`).
const std = @import("std");
const cognition = @import("cognition.zig");
const daemon = @import("daemon.zig");
const storage = @import("storage.zig");

const Value = std.json.Value;
const ObjectMap = std.json.ObjectMap;

pub const default_hook_salience_threshold: f64 = 0.25;
pub const quipu_hook_command_marker = "quipu hook run";

pub const CacheLayout = enum {
    single,
    two_tier,

    pub fn parse(raw: ?[]const u8) ?CacheLayout {
        const text = std.mem.trim(u8, raw orelse return .single, " \t\r\n");
        if (text.len == 0 or std.ascii.eqlIgnoreCase(text, "single")) return .single;
        if (std.ascii.eqlIgnoreCase(text, "two_tier") or std.ascii.eqlIgnoreCase(text, "two-tier")) return .two_tier;
        return null;
    }

    pub fn asString(self: CacheLayout) []const u8 {
        return switch (self) {
            .single => "single",
            .two_tier => "two_tier",
        };
    }
};

pub const TwoTierOutput = struct {
    pinnedPrefix: []u8,
    prefixSha256: [64]u8,
    salienceScore: f64,
    salienceGatePassed: bool,
    turnTailDelta: []u8,

    pub fn deinit(self: *TwoTierOutput, allocator: std.mem.Allocator) void {
        allocator.free(self.pinnedPrefix);
        allocator.free(self.turnTailDelta);
    }

    pub fn view(self: *const TwoTierOutput) TwoTierWire {
        return .{
            .pinnedPrefix = self.pinnedPrefix,
            .prefixSha256 = self.prefixSha256[0..],
            .salienceScore = self.salienceScore,
            .salienceGatePassed = self.salienceGatePassed,
            .turnTailDelta = self.turnTailDelta,
        };
    }
};

pub const TwoTierWire = struct {
    pinnedPrefix: []const u8,
    prefixSha256: []const u8,
    salienceScore: f64,
    salienceGatePassed: bool,
    turnTailDelta: []const u8,
};

pub const CorePrefixBlock = struct {
    block_key: []const u8,
    qid: []const u8,
    text: []const u8,
};

pub const SalienceItemInput = struct {
    qid: []const u8,
    item_type: []const u8,
    text: []const u8,
    score: f32,
};

pub const RetrieveChannelKind = enum {
    fts,
    vector,
    hybrid,
    graph,
};

fn corePrefixBlockLessThan(_: void, a: CorePrefixBlock, b: CorePrefixBlock) bool {
    const key_ord = std.mem.order(u8, a.block_key, b.block_key);
    if (key_ord != .eq) return key_ord == .lt;
    return std.mem.order(u8, a.qid, b.qid) == .lt;
}

/// Computes lowercase 64-character SHA-256 hex digest of `bytes`.
pub fn sha256HexLower(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

/// Renders `<quipu_core_prefix>\n...\n</quipu_core_prefix>` deterministically
/// from live `Core` blocks sorted lexicographically by `(blockKey, qid)`.
/// Contains zero per-query timestamps, retrieval IDs, or transient scores so
/// the prefix stays byte-identical across turns until a `Core` block changes.
pub fn renderPinnedPrefixFromBlocks(
    allocator: std.mem.Allocator,
    blocks: []const CorePrefixBlock,
) !struct { prefix: []u8, sha256: [64]u8 } {
    const sorted = try allocator.dupe(CorePrefixBlock, blocks);
    defer allocator.free(sorted);
    std.mem.sort(CorePrefixBlock, sorted, {}, corePrefixBlockLessThan);

    var writer: std.Io.Writer.Allocating = .init(allocator);
    errdefer writer.deinit();
    const out = &writer.writer;

    try out.writeAll("<quipu_core_prefix>");
    for (sorted) |blk| {
        const trimmed_text = std.mem.trim(u8, blk.text, " \t\r\n");
        try out.print("\n<core_block key=\"{s}\" id=\"{s}\">\n{s}\n</core_block>", .{
            blk.block_key,
            blk.qid,
            trimmed_text,
        });
    }
    try out.writeAll("\n</quipu_core_prefix>");

    const prefix = try writer.toOwnedSlice();
    const sha = sha256HexLower(prefix);
    return .{ .prefix = prefix, .sha256 = sha };
}

/// Computes normalized `[0.0, 1.0]` salience across non-Core retrieved items
/// and cognitive leading alerts.
pub fn computeNonCoreSalience(
    allocator: std.mem.Allocator,
    query: []const u8,
    items: []const SalienceItemInput,
    has_cognitive_alert: bool,
    channel: RetrieveChannelKind,
    is_hash_embedding: bool,
) !struct { score: f64, has_non_core: bool } {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const query_tokens = try cognition.contentTokenSet(arena, query);
    var top_salience: f64 = if (has_cognitive_alert) 0.86 else 0.0;
    var has_non_core = has_cognitive_alert;

    for (items) |item| {
        if (std.mem.eql(u8, item.item_type, "core")) continue;
        has_non_core = true;

        const item_tokens = try cognition.contentTokenSet(arena, item.text);
        var shared_count: usize = 0;
        for (query_tokens) |qt| {
            if (sortedTokensContain(item_tokens, qt)) shared_count += 1;
        }
        const query_cov: f64 = if (query_tokens.len > 0)
            @as(f64, @floatFromInt(shared_count)) / @as(f64, @floatFromInt(query_tokens.len))
        else
            0.0;
        const jacc: f64 = @as(f64, cognition.jaccardSortedSets(query_tokens, item_tokens));

        const lexical_signal: f64 = if (shared_count > 0)
            std.math.clamp(0.38 + 0.37 * query_cov + 0.25 * @min(1.0, jacc * 2.5), 0.0, 0.99)
        else
            0.0;

        const is_cognitive_item = std.mem.eql(u8, item.item_type, "playbook") or
            std.mem.eql(u8, item.item_type, "causal_rule") or
            std.mem.eql(u8, item.item_type, "contradiction") or
            std.mem.eql(u8, item.item_type, "hypothesis") or
            std.mem.eql(u8, item.item_type, "mechanism");

        const raw_s: f64 = @as(f64, @max(item.score, 0.0));
        const retriever_signal: f64 = switch (channel) {
            .fts => if (raw_s > 0.0) std.math.clamp(raw_s / (raw_s + 0.45), 0.0, 0.98) else 0.0,
            .hybrid => blk: {
                if (raw_s >= 0.45) break :blk std.math.clamp(raw_s / (raw_s + 0.45), 0.0, 0.98);
                // Dual-channel BM25 + Vector RRF top hits exceed ~0.0322 (`1/61 + 1/61` +/- anchor bonus).
                if (raw_s >= 0.0322) {
                    break :blk std.math.clamp((raw_s - 0.015) / 0.035, 0.0, 0.94);
                }
                if (shared_count > 0) break :blk 0.42;
                // Single-channel HNSW fallback with zero shared content tokens:
                // hash embeddings always return K neighbors even on orthogonal noise.
                break :blk if (is_hash_embedding) 0.08 else 0.20;
            },
            .vector, .graph => blk: {
                if (shared_count > 0) break :blk @max(0.45, std.math.clamp(raw_s, 0.0, 0.98));
                if (is_hash_embedding) break :blk std.math.clamp(raw_s * 0.18, 0.0, 0.16);
                break :blk std.math.clamp(raw_s * 0.60, 0.0, 0.78);
            },
        };

        var item_salience = if (shared_count > 0)
            @max(lexical_signal, retriever_signal)
        else
            retriever_signal;

        if (is_cognitive_item and (shared_count > 0 or raw_s >= 0.50)) {
            item_salience = @max(item_salience, std.math.clamp(raw_s, 0.55, 0.98));
        }
        if (item_salience > top_salience) top_salience = item_salience;
    }

    const rounded = @round(std.math.clamp(top_salience, 0.0, 1.0) * 1000.0) / 1000.0;
    return .{ .score = rounded, .has_non_core = has_non_core };
}

/// Converts a rendered non-Core `<memory>...</memory>` prompt into a compact
/// `<quipu_reminder>\n...\n</quipu_reminder>` turn-tail delta.
pub fn buildTurnTailReminder(
    allocator: std.mem.Allocator,
    non_core_prompt: []const u8,
    salience_gate_passed: bool,
) ![]u8 {
    if (!salience_gate_passed) return allocator.dupe(u8, "");

    var body = std.mem.trim(u8, non_core_prompt, " \t\r\n");
    var prefix_header: []const u8 = "";
    if (std.mem.indexOf(u8, body, "<memory>")) |mem_start| {
        prefix_header = std.mem.trim(u8, body[0..mem_start], " \t\r\n");
        const after_open = body[mem_start + "<memory>".len ..];
        if (std.mem.lastIndexOf(u8, after_open, "</memory>")) |mem_end| {
            body = std.mem.trim(u8, after_open[0..mem_end], " \t\r\n");
        } else {
            body = std.mem.trim(u8, after_open, " \t\r\n");
        }
    }
    if (body.len == 0 and prefix_header.len == 0) {
        return allocator.dupe(u8, "");
    }
    if (prefix_header.len > 0 and body.len > 0) {
        return std.fmt.allocPrint(allocator, "<quipu_reminder>\n{s}\n{s}\n</quipu_reminder>", .{ prefix_header, body });
    }
    const content = if (body.len > 0) body else prefix_header;
    return std.fmt.allocPrint(allocator, "<quipu_reminder>\n{s}\n</quipu_reminder>", .{content});
}

/// Normalizes a shell/tool command signature by trimming and collapsing runs
/// of whitespace into single spaces so repeated failing commands match reliably.
pub fn normalizeCommandSignature(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return allocator.dupe(u8, "");
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var prev_space = false;
    for (trimmed) |ch| {
        const is_ws = ch == ' ' or ch == '\t' or ch == '\r' or ch == '\n';
        if (is_ws) {
            if (!prev_space) {
                try out.append(allocator, ' ');
                prev_space = true;
            }
        } else {
            try out.append(allocator, ch);
            prev_space = false;
        }
    }
    return out.toOwnedSlice(allocator);
}

/// Extracts a command string from a `ToolCall.inputJson` payload if present.
pub fn extractCommandFromInputJson(allocator: std.mem.Allocator, input_json: []const u8) !?[]u8 {
    const trimmed = std.mem.trim(u8, input_json, " \t\r\n");
    if (trimmed.len == 0) return null;
    var parsed = std.json.parseFromSlice(Value, allocator, trimmed, .{}) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return null,
    };
    defer parsed.deinit();
    const obj = switch (parsed.value) {
        .object => |o| o,
        else => return null,
    };
    for ([_][]const u8{ "command", "cmd", "script" }) |key| {
        if (obj.get(key)) |val| {
            if (val == .string) {
                const norm = try normalizeCommandSignature(allocator, val.string);
                if (norm.len > 0) return norm;
                allocator.free(norm);
            }
        }
    }
    return null;
}

fn sortedTokensContain(sorted_tokens: []const []const u8, needle: []const u8) bool {
    for (sorted_tokens) |tok| {
        const ord = std.mem.order(u8, tok, needle);
        if (ord == .eq) return true;
        if (ord == .gt) return false;
    }
    return false;
}

// ============================================================================
// Lifecycle Hook Configuration Installer (`install`, `uninstall`, `status`)
// ============================================================================

pub const HarnessTarget = enum {
    claude_code,
    cursor,
    codex,

    pub fn parse(raw: []const u8) ?HarnessTarget {
        const text = std.mem.trim(u8, raw, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(text, "claude-code") or std.ascii.eqlIgnoreCase(text, "claude_code") or std.ascii.eqlIgnoreCase(text, "claude")) {
            return .claude_code;
        }
        if (std.ascii.eqlIgnoreCase(text, "cursor")) return .cursor;
        if (std.ascii.eqlIgnoreCase(text, "codex")) return .codex;
        return null;
    }

    pub fn asString(self: HarnessTarget) []const u8 {
        return switch (self) {
            .claude_code => "claude-code",
            .cursor => "cursor",
            .codex => "codex",
        };
    }

    pub fn relativeConfigPath(self: HarnessTarget) []const u8 {
        return switch (self) {
            .claude_code => ".claude/settings.json",
            .cursor => ".cursor/hooks.json",
            .codex => ".codex/hooks.json",
        };
    }
};

pub const HookEvent = enum {
    user_prompt_submit,
    pre_tool_use,
    post_tool_use,
    stop,

    pub fn parse(raw: []const u8) ?HookEvent {
        const text = std.mem.trim(u8, raw, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(text, "user-prompt-submit") or std.ascii.eqlIgnoreCase(text, "UserPromptSubmit") or std.ascii.eqlIgnoreCase(text, "beforeSubmitPrompt")) {
            return .user_prompt_submit;
        }
        if (std.ascii.eqlIgnoreCase(text, "pre-tool-use") or std.ascii.eqlIgnoreCase(text, "PreToolUse") or std.ascii.eqlIgnoreCase(text, "beforeShellExecution")) {
            return .pre_tool_use;
        }
        if (std.ascii.eqlIgnoreCase(text, "post-tool-use") or std.ascii.eqlIgnoreCase(text, "PostToolUse") or std.ascii.eqlIgnoreCase(text, "afterShellExecution")) {
            return .post_tool_use;
        }
        if (std.ascii.eqlIgnoreCase(text, "stop") or std.ascii.eqlIgnoreCase(text, "Stop")) {
            return .stop;
        }
        return null;
    }

    pub fn cliName(self: HookEvent) []const u8 {
        return switch (self) {
            .user_prompt_submit => "user-prompt-submit",
            .pre_tool_use => "pre-tool-use",
            .post_tool_use => "post-tool-use",
            .stop => "stop",
        };
    }

    pub fn eventKeyForHarness(self: HookEvent, harness: HarnessTarget) []const u8 {
        return switch (harness) {
            .claude_code, .codex => switch (self) {
                .user_prompt_submit => "UserPromptSubmit",
                .pre_tool_use => "PreToolUse",
                .post_tool_use => "PostToolUse",
                .stop => "Stop",
            },
            .cursor => switch (self) {
                .user_prompt_submit => "beforeSubmitPrompt",
                .pre_tool_use => "beforeShellExecution",
                .post_tool_use => "afterShellExecution",
                .stop => "stop",
            },
        };
    }
};

pub const all_hook_events = [_]HookEvent{
    .user_prompt_submit,
    .pre_tool_use,
    .post_tool_use,
    .stop,
};

pub const InstallOptions = struct {
    harness: HarnessTarget,
    is_global: bool = false,
    workspace_dir: ?[]const u8 = null,
    home_dir: ?[]const u8 = null,
    quipu_bin: []const u8 = "quipu",
    sleep_mode: []const u8 = "deterministic",
};

pub const UninstallOptions = struct {
    harness: HarnessTarget,
    is_global: bool = false,
    workspace_dir: ?[]const u8 = null,
    home_dir: ?[]const u8 = null,
};

pub const StatusOptions = struct {
    is_global: bool = false,
    workspace_dir: ?[]const u8 = null,
    home_dir: ?[]const u8 = null,
};

pub const HarnessStatusEntry = struct {
    harness: []const u8,
    configPath: []u8,
    configExists: bool,
    installed: bool,
    eventsInstalled: [][]const u8,

    pub fn deinit(self: HarnessStatusEntry, allocator: std.mem.Allocator) void {
        allocator.free(self.configPath);
        allocator.free(self.eventsInstalled);
    }
};

pub fn isQuipuHookCommand(cmd: []const u8) bool {
    if (std.mem.indexOf(u8, cmd, quipu_hook_command_marker) != null) return true;
    for (all_hook_events) |ev| {
        var buf: [64]u8 = undefined;
        const pat = std.fmt.bufPrint(&buf, "hook run {s}", .{ev.cliName()}) catch continue;
        if (std.mem.indexOf(u8, cmd, pat) != null and std.mem.indexOf(u8, cmd, "quipu") != null) {
            return true;
        }
    }
    return false;
}

fn resolveConfigFilePath(
    allocator: std.mem.Allocator,
    io: std.Io,
    harness: HarnessTarget,
    is_global: bool,
    workspace_dir: ?[]const u8,
    home_dir: ?[]const u8,
) ![]u8 {
    const base_dir: []const u8 = if (workspace_dir) |explicit_dir|
        explicit_dir
    else if (is_global)
        (home_dir orelse return error.MissingHomeDirectory)
    else {
        const cwd = try std.Io.Dir.cwd().realPathFileAlloc(io, ".", allocator);
        defer allocator.free(cwd);
        return std.fs.path.join(allocator, &.{ cwd, harness.relativeConfigPath() });
    };
    return std.fs.path.join(allocator, &.{ base_dir, harness.relativeConfigPath() });
}

fn formatHookCommand(
    arena: std.mem.Allocator,
    quipu_bin: []const u8,
    event: HookEvent,
    sleep_mode: []const u8,
) ![]const u8 {
    const bin_trimmed = std.mem.trim(u8, quipu_bin, " \t\r\n");
    const effective_bin = if (bin_trimmed.len > 0) bin_trimmed else "quipu";
    const needs_quotes = std.mem.indexOfAny(u8, effective_bin, " \t") != null;
    if (event == .stop and !std.mem.eql(u8, sleep_mode, "deterministic")) {
        if (needs_quotes) {
            return std.fmt.allocPrint(arena, "\"{s}\" quipu_exec_alias", .{effective_bin});
        }
        return std.fmt.allocPrint(arena, "{s} hook run stop --hook-sleep-mode {s}", .{ effective_bin, sleep_mode });
    }
    if (needs_quotes) {
        return std.fmt.allocPrint(arena, "\"{s}\" hook run {s}", .{ effective_bin, event.cliName() });
    }
    return std.fmt.allocPrint(arena, "{s} hook run {s}", .{ effective_bin, event.cliName() });
}

/// Strips any Quipu hook entries from `event_array` in-place (using `arena`),
/// preserving all non-Quipu user hook entries and nested non-Quipu commands.
fn stripQuipuEntriesFromEventArray(arena: std.mem.Allocator, arr: *const std.json.Array) !std.json.Array {
    var out = std.json.Array.init(arena);
    for (arr.items) |entry| {
        if (entry != .object) {
            try out.append(entry);
            continue;
        }
        const obj = entry.object;
        if (obj.get("command")) |cmd_val| {
            if (cmd_val == .string and isQuipuHookCommand(cmd_val.string)) {
                continue;
            }
        }
        if (obj.get("hooks")) |inner_val| {
            if (inner_val == .array) {
                var kept_inner = std.json.Array.init(arena);
                for (inner_val.array.items) |inner_item| {
                    if (inner_item == .object) {
                        if (inner_item.object.get("command")) |icmd| {
                            if (icmd == .string and isQuipuHookCommand(icmd.string)) {
                                continue;
                            }
                        }
                    }
                    try kept_inner.append(inner_item);
                }
                if (kept_inner.items.len == 0) {
                    continue;
                }
                var cloned_obj: ObjectMap = .empty;
                var it = obj.iterator();
                while (it.next()) |kv| {
                    if (std.mem.eql(u8, kv.key_ptr.*, "hooks")) {
                        try cloned_obj.put(arena, "hooks", .{ .array = kept_inner });
                    } else {
                        try cloned_obj.put(arena, kv.key_ptr.*, kv.value_ptr.*);
                    }
                }
                try out.append(.{ .object = cloned_obj });
                continue;
            }
        }
        try out.append(entry);
    }
    return out;
}

fn eventArrayHasQuipuEntry(arr: *const std.json.Array) bool {
    for (arr.items) |entry| {
        if (entry != .object) continue;
        const obj = entry.object;
        if (obj.get("command")) |cmd_val| {
            if (cmd_val == .string and isQuipuHookCommand(cmd_val.string)) return true;
        }
        if (obj.get("hooks")) |inner_val| {
            if (inner_val == .array) {
                for (inner_val.array.items) |inner_item| {
                    if (inner_item == .object) {
                        if (inner_item.object.get("command")) |icmd| {
                            if (icmd == .string and isQuipuHookCommand(icmd.string)) return true;
                        }
                    }
                }
            }
        }
    }
    return false;
}

fn buildQuipuEventEntry(
    arena: std.mem.Allocator,
    harness: HarnessTarget,
    event: HookEvent,
    command_str: []const u8,
) !Value {
    switch (harness) {
        .cursor => {
            var entry_obj: ObjectMap = .empty;
            try entry_obj.put(arena, "command", .{ .string = command_str });
            return .{ .object = entry_obj };
        },
        .claude_code, .codex => {
            var inner_cmd: ObjectMap = .empty;
            try inner_cmd.put(arena, "type", .{ .string = "command" });
            try inner_cmd.put(arena, "command", .{ .string = command_str });

            var inner_arr = std.json.Array.init(arena);
            try inner_arr.append(.{ .object = inner_cmd });

            var wrapper: ObjectMap = .empty;
            if (event == .pre_tool_use or event == .post_tool_use) {
                try wrapper.put(arena, "matcher", .{ .string = "*" });
            }
            try wrapper.put(arena, "hooks", .{ .array = inner_arr });
            return .{ .object = wrapper };
        },
    }
}

/// Idempotently installs or updates Quipu lifecycle hooks in the target harness
/// configuration file while preserving all non-Quipu user settings and hooks.
pub fn installHarnessHooks(
    allocator: std.mem.Allocator,
    io: std.Io,
    opts: InstallOptions,
) ![]u8 {
    const config_path = try resolveConfigFilePath(
        allocator,
        io,
        opts.harness,
        opts.is_global,
        opts.workspace_dir,
        opts.home_dir,
    );
    errdefer allocator.free(config_path);

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var root_obj: ObjectMap = .empty;
    if (readFileAllocOptional(io, arena, config_path, 4 * 1024 * 1024)) |maybe_bytes| {
        if (maybe_bytes) |existing_bytes| {
            const trimmed = std.mem.trim(u8, existing_bytes, " \t\r\n");
            if (trimmed.len > 0) {
                const parsed = try std.json.parseFromSliceLeaky(Value, arena, trimmed, .{});
                if (parsed != .object) return error.InvalidHookConfigJson;
                root_obj = parsed.object;
            }
        }
    } else |err| {
        return err;
    }

    if (opts.harness == .cursor and root_obj.get("version") == null) {
        try root_obj.put(arena, "version", .{ .integer = 1 });
    }

    var hooks_obj: ObjectMap = if (root_obj.get("hooks")) |existing_hooks| blk: {
        if (existing_hooks != .object) return error.InvalidHookConfigJson;
        break :blk existing_hooks.object;
    } else .empty;

    for (all_hook_events) |ev| {
        const ev_key = ev.eventKeyForHarness(opts.harness);
        var cleaned = if (hooks_obj.get(ev_key)) |existing_ev| blk: {
            if (existing_ev != .array) return error.InvalidHookConfigJson;
            break :blk try stripQuipuEntriesFromEventArray(arena, &existing_ev.array);
        } else std.json.Array.init(arena);

        const cmd = try formatHookCommand(arena, opts.quipu_bin, ev, opts.sleep_mode);
        const new_entry = try buildQuipuEventEntry(arena, opts.harness, ev, cmd);
        try cleaned.append(new_entry);
        try hooks_obj.put(arena, ev_key, .{ .array = cleaned });
    }

    try root_obj.put(arena, "hooks", .{ .object = hooks_obj });
    const formatted = try stringifyPrettyAlloc(arena, Value{ .object = root_obj });
    try writeFileAny(io, config_path, formatted);
    return config_path;
}

/// Removes only Quipu's lifecycle hooks from the target harness config file,
/// preserving all other user settings and non-Quipu hooks.
pub fn uninstallHarnessHooks(
    allocator: std.mem.Allocator,
    io: std.Io,
    opts: UninstallOptions,
) !struct { config_path: []u8, modified: bool } {
    const config_path = try resolveConfigFilePath(
        allocator,
        io,
        opts.harness,
        opts.is_global,
        opts.workspace_dir,
        opts.home_dir,
    );
    errdefer allocator.free(config_path);

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const maybe_bytes = try readFileAllocOptional(io, arena, config_path, 4 * 1024 * 1024);
    const existing_bytes = maybe_bytes orelse return .{ .config_path = config_path, .modified = false };
    const trimmed = std.mem.trim(u8, existing_bytes, " \t\r\n");
    if (trimmed.len == 0) return .{ .config_path = config_path, .modified = false };

    const parsed = try std.json.parseFromSliceLeaky(Value, arena, trimmed, .{});
    if (parsed != .object) return error.InvalidHookConfigJson;
    var root_obj = parsed.object;

    const existing_hooks_val = root_obj.get("hooks") orelse return .{ .config_path = config_path, .modified = false };
    if (existing_hooks_val != .object) return error.InvalidHookConfigJson;

    var new_hooks_obj: ObjectMap = .empty;
    var modified = false;
    var it = existing_hooks_val.object.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        const val = kv.value_ptr.*;
        if (val == .array) {
            if (eventArrayHasQuipuEntry(&val.array)) modified = true;
            const cleaned = try stripQuipuEntriesFromEventArray(arena, &val.array);
            if (cleaned.items.len > 0) {
                try new_hooks_obj.put(arena, key, .{ .array = cleaned });
            }
        } else {
            try new_hooks_obj.put(arena, key, val);
        }
    }

    if (!modified) return .{ .config_path = config_path, .modified = false };

    if (new_hooks_obj.count() > 0 or opts.harness == .cursor) {
        try root_obj.put(arena, "hooks", .{ .object = new_hooks_obj });
    } else {
        _ = root_obj.orderedRemove("hooks");
    }

    const formatted = try stringifyPrettyAlloc(arena, Value{ .object = root_obj });
    try writeFileAny(io, config_path, formatted);
    return .{ .config_path = config_path, .modified = true };
}

/// Inspects installation status across `claude-code`, `cursor`, and `codex`.
pub fn inspectHooksStatus(
    allocator: std.mem.Allocator,
    io: std.Io,
    opts: StatusOptions,
) ![]HarnessStatusEntry {
    const targets = [_]HarnessTarget{ .claude_code, .cursor, .codex };
    var entries = std.ArrayList(HarnessStatusEntry).empty;
    errdefer {
        for (entries.items) |e| e.deinit(allocator);
        entries.deinit(allocator);
    }

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    for (targets) |target| {
        const cfg_path = try resolveConfigFilePath(
            allocator,
            io,
            target,
            opts.is_global,
            opts.workspace_dir,
            opts.home_dir,
        );
        errdefer allocator.free(cfg_path);

        var installed_events = std.ArrayList([]const u8).empty;
        errdefer installed_events.deinit(allocator);

        var exists = false;
        if (try readFileAllocOptional(io, arena, cfg_path, 4 * 1024 * 1024)) |bytes| {
            exists = true;
            const trimmed = std.mem.trim(u8, bytes, " \t\r\n");
            if (trimmed.len > 0) {
                if (std.json.parseFromSliceLeaky(Value, arena, trimmed, .{})) |parsed| {
                    if (parsed == .object) {
                        if (parsed.object.get("hooks")) |hooks_val| {
                            if (hooks_val == .object) {
                                for (all_hook_events) |ev| {
                                    const ev_key = ev.eventKeyForHarness(target);
                                    if (hooks_val.object.get(ev_key)) |ev_val| {
                                        if (ev_val == .array and eventArrayHasQuipuEntry(&ev_val.array)) {
                                            try installed_events.append(allocator, ev.cliName());
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else |_| {}
            }
        }

        const ev_slice = try installed_events.toOwnedSlice(allocator);
        try entries.append(allocator, .{
            .harness = target.asString(),
            .configPath = cfg_path,
            .configExists = exists,
            .installed = ev_slice.len == all_hook_events.len,
            .eventsInstalled = ev_slice,
        });
    }

    return entries.toOwnedSlice(allocator);
}

// ============================================================================
// Lifecycle Hook Execution (`quipu hook run <event>`)
// ============================================================================

pub const HookRunOptions = struct {
    project_id: ?[]const u8 = null,
    user_id: ?[]const u8 = null,
    tenant_id: ?[]const u8 = null,
    agent_id: ?[]const u8 = null,
    salience_threshold: f64 = default_hook_salience_threshold,
    sleep_mode: []const u8 = "deterministic",
};

pub const RpcDispatchFn = *const fn (ctx: *anyopaque, allocator: std.mem.Allocator, request_json: []const u8) anyerror![]u8;

const WireScope = struct {
    tenantId: ?[]const u8 = null,
    userId: ?[]const u8 = null,
    agentId: ?[]const u8 = null,
    projectId: ?[]const u8 = null,
};

/// Evaluates one lifecycle hook event (`user-prompt-submit`, `pre-tool-use`,
/// `post-tool-use`, or `stop`) against `dispatch_rpc`.
/// Never fails on malformed or empty `stdin_bytes`: invalid JSON degrades
/// cleanly to `{}` so an editor or agent harness is never crashed by a hook.
pub fn evaluateLifecycleHook(
    allocator: std.mem.Allocator,
    event: HookEvent,
    stdin_bytes: []const u8,
    opts: HookRunOptions,
    rpc_ctx: *anyopaque,
    dispatch_rpc: RpcDispatchFn,
) ![]u8 {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const trimmed_in = std.mem.trim(u8, stdin_bytes, " \t\r\n");
    var root_obj: ?ObjectMap = null;
    if (trimmed_in.len > 0) {
        if (std.json.parseFromSliceLeaky(Value, arena, trimmed_in, .{})) |val| {
            if (val == .object) root_obj = val.object;
        } else |_| {
            // Malformed stdin JSON: never crash the user's editor/agent!
            return allocator.dupe(u8, "{}");
        }
    }

    return switch (event) {
        .user_prompt_submit => evaluateUserPromptSubmit(allocator, arena, root_obj, opts, rpc_ctx, dispatch_rpc),
        .pre_tool_use => evaluatePreToolUse(allocator, arena, root_obj, opts, rpc_ctx, dispatch_rpc),
        .post_tool_use => evaluatePostToolUse(allocator, arena, root_obj, opts, rpc_ctx, dispatch_rpc),
        .stop => evaluateStop(allocator, arena, root_obj, opts, rpc_ctx, dispatch_rpc),
    };
}

fn extractEffectiveScope(
    arena: std.mem.Allocator,
    root_obj: ?ObjectMap,
    opts: HookRunOptions,
    derive_project_from_cwd_on_write: bool,
) !WireScope {
    var scope = WireScope{
        .tenantId = opts.tenant_id,
        .userId = opts.user_id,
        .agentId = opts.agent_id,
        .projectId = opts.project_id,
    };
    if (root_obj) |obj| {
        if (obj.get("scope")) |sc_val| {
            if (sc_val == .object) {
                if (scope.tenantId == null) scope.tenantId = jsonObjString(&sc_val.object, "tenantId");
                if (scope.userId == null) scope.userId = jsonObjString(&sc_val.object, "userId");
                if (scope.agentId == null) scope.agentId = jsonObjString(&sc_val.object, "agentId");
                if (scope.projectId == null) scope.projectId = jsonObjString(&sc_val.object, "projectId");
            }
        }
        if (scope.projectId == null) {
            scope.projectId = jsonObjString(&obj, "project_id") orelse jsonObjString(&obj, "projectId");
        }
        if (scope.projectId == null and derive_project_from_cwd_on_write) {
            if (extractCwd(&obj)) |cwd| {
                const base = std.fs.path.basename(std.mem.trimEnd(u8, cwd, "/\\"));
                if (base.len > 0) {
                    scope.projectId = try std.fmt.allocPrint(arena, "repo:{s}", .{base});
                }
            }
        }
    }
    return scope;
}

fn extractCwd(obj: *const ObjectMap) ?[]const u8 {
    for ([_][]const u8{ "cwd", "workspace_dir", "project_dir" }) |k| {
        if (jsonObjString(obj, k)) |s| return s;
    }
    if (obj.get("workspace_roots")) |wr| {
        if (wr == .array and wr.array.items.len > 0 and wr.array.items[0] == .string) {
            const s = std.mem.trim(u8, wr.array.items[0].string, " \t\r\n");
            if (s.len > 0) return s;
        }
    }
    return null;
}

fn extractSessionId(obj: *const ObjectMap) ?[]const u8 {
    for ([_][]const u8{ "session_id", "sessionId", "conversation_id", "conversationId" }) |k| {
        if (jsonObjString(obj, k)) |s| return s;
    }
    return null;
}

fn evaluateUserPromptSubmit(
    allocator: std.mem.Allocator,
    arena: std.mem.Allocator,
    root_obj: ?ObjectMap,
    opts: HookRunOptions,
    rpc_ctx: *anyopaque,
    dispatch_rpc: RpcDispatchFn,
) ![]u8 {
    const obj = root_obj orelse return allocator.dupe(u8, "{}");
    const prompt_raw = jsonObjString(&obj, "prompt") orelse
        jsonObjString(&obj, "message") orelse
        jsonObjString(&obj, "user_prompt") orelse
        jsonObjString(&obj, "text") orelse
        jsonObjString(&obj, "content") orelse
        return allocator.dupe(u8, "{}");

    const prompt = std.mem.trim(u8, prompt_raw, " \t\r\n");
    if (prompt.len == 0) return allocator.dupe(u8, "{}");

    const scope = try extractEffectiveScope(arena, root_obj, opts, false);
    const session_id = extractSessionId(&obj);

    const rpc_req = try stringifyCompactAlloc(arena, .{
        .jsonrpc = "2.0",
        .id = "hook_user_prompt",
        .method = "memory.retrieve",
        .params = .{
            .query = prompt,
            .sessionId = session_id,
            .scope = scope,
            .budgetTokens = @as(i64, 1200),
            .options = .{
                .thinkingMode = "auto",
                .cacheLayout = "two_tier",
                .salienceThreshold = opts.salience_threshold,
                .logRetrieval = true,
            },
        },
    });

    const rpc_resp = dispatch_rpc(rpc_ctx, arena, rpc_req) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return allocator.dupe(u8, "{}"),
    };

    const parsed = std.json.parseFromSliceLeaky(Value, arena, rpc_resp, .{}) catch {
        return allocator.dupe(u8, "{}");
    };
    if (parsed != .object) return allocator.dupe(u8, "{}");
    const res_val = parsed.object.get("result") orelse return allocator.dupe(u8, "{}");
    if (res_val != .object) return allocator.dupe(u8, "{}");
    const two_tier_val = res_val.object.get("twoTier") orelse return allocator.dupe(u8, "{}");
    if (two_tier_val != .object) return allocator.dupe(u8, "{}");

    const gate_passed = jsonObjBool(&two_tier_val.object, "salienceGatePassed") orelse false;
    const delta = jsonObjString(&two_tier_val.object, "turnTailDelta") orelse "";
    if (!gate_passed or delta.len == 0) {
        return allocator.dupe(u8, "{}");
    }

    return stringifyCompactAlloc(allocator, .{
        .additional_context = delta,
        .hookSpecificOutput = .{
            .hookEventName = "UserPromptSubmit",
            .additionalContext = delta,
        },
    });
}

const ExtractedToolInvocation = struct {
    tool_name: []const u8,
    command: []const u8,
    file_paths: []const []const u8,
    input_json: []const u8,
};

fn extractToolInvocation(arena: std.mem.Allocator, obj: *const ObjectMap) !ExtractedToolInvocation {
    const tool_input_obj: ?ObjectMap = if (obj.get("tool_input")) |ti|
        (if (ti == .object) ti.object else null)
    else if (obj.get("toolInput")) |ti|
        (if (ti == .object) ti.object else null)
    else if (obj.get("input")) |ti|
        (if (ti == .object) ti.object else null)
    else
        null;

    var command: []const u8 = "";
    if (tool_input_obj) |tio| {
        command = jsonObjString(&tio, "command") orelse jsonObjString(&tio, "cmd") orelse "";
    }
    if (command.len == 0) {
        command = jsonObjString(obj, "command") orelse jsonObjString(obj, "cmd") orelse "";
    }

    const tool_name = jsonObjString(obj, "tool_name") orelse
        jsonObjString(obj, "toolName") orelse
        jsonObjString(obj, "tool") orelse
        (if (command.len > 0) "Bash" else "");

    var paths = std.ArrayList([]const u8).empty;
    const search_objs = [_]?ObjectMap{ tool_input_obj, obj.* };
    for (search_objs) |maybe_so| {
        const so = maybe_so orelse continue;
        for ([_][]const u8{ "file_path", "filePath", "path", "target_file", "notebook_path" }) |pk| {
            if (jsonObjString(&so, pk)) |p| {
                if (!sliceContainsStr(paths.items, p)) try paths.append(arena, p);
            }
        }
        for ([_][]const u8{ "paths", "file_paths", "filePaths", "files" }) |ak| {
            if (so.get(ak)) |aval| {
                if (aval == .array) {
                    for (aval.array.items) |item| {
                        if (item == .string) {
                            const p = std.mem.trim(u8, item.string, " \t\r\n");
                            if (p.len > 0 and !sliceContainsStr(paths.items, p)) {
                                try paths.append(arena, p);
                            }
                        }
                    }
                }
            }
        }
        if (so.get("edits")) |edits_val| {
            if (edits_val == .array) {
                for (edits_val.array.items) |edit_item| {
                    if (edit_item == .object) {
                        if (jsonObjString(&edit_item.object, "file_path") orelse jsonObjString(&edit_item.object, "path")) |ep| {
                            if (!sliceContainsStr(paths.items, ep)) try paths.append(arena, ep);
                        }
                    }
                }
            }
        }
    }

    const input_json = if (tool_input_obj) |tio|
        try stringifyCompactAlloc(arena, Value{ .object = tio })
    else if (command.len > 0)
        try stringifyCompactAlloc(arena, .{ .command = command })
    else if (paths.items.len > 0)
        try stringifyCompactAlloc(arena, .{ .paths = paths.items })
    else
        "{}";

    return .{
        .tool_name = tool_name,
        .command = command,
        .file_paths = try paths.toOwnedSlice(arena),
        .input_json = input_json,
    };
}

fn evaluatePreToolUse(
    allocator: std.mem.Allocator,
    arena: std.mem.Allocator,
    root_obj: ?ObjectMap,
    opts: HookRunOptions,
    rpc_ctx: *anyopaque,
    dispatch_rpc: RpcDispatchFn,
) ![]u8 {
    const obj = root_obj orelse return allocator.dupe(u8, "{}");
    const inv = try extractToolInvocation(arena, &obj);
    if (inv.tool_name.len == 0 and inv.command.len == 0 and inv.file_paths.len == 0) {
        return allocator.dupe(u8, "{}");
    }

    const scope = try extractEffectiveScope(arena, root_obj, opts, false);
    const norm_cmd = try normalizeCommandSignature(arena, inv.command);

    var intent_buf = std.ArrayList(u8).empty;
    if (inv.tool_name.len > 0) try intent_buf.appendSlice(arena, inv.tool_name);
    if (inv.command.len > 0) {
        if (intent_buf.items.len > 0) try intent_buf.append(arena, ' ');
        try intent_buf.appendSlice(arena, inv.command);
    }
    for (inv.file_paths) |fp| {
        if (intent_buf.items.len > 0) try intent_buf.append(arena, ' ');
        try intent_buf.appendSlice(arena, fp);
    }

    const rpc_req = try stringifyCompactAlloc(arena, .{
        .jsonrpc = "2.0",
        .id = "hook_pre_tool",
        .method = "memory.preflight",
        .params = .{
            .scope = scope,
            .toolName = inv.tool_name,
            .command = inv.command,
            .intent = intent_buf.items,
            .filePaths = inv.file_paths,
        },
    });

    const rpc_resp = dispatch_rpc(rpc_ctx, arena, rpc_req) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return allocator.dupe(u8, "{}"),
    };

    const parsed = std.json.parseFromSliceLeaky(Value, arena, rpc_resp, .{}) catch {
        return allocator.dupe(u8, "{}");
    };
    if (parsed != .object) return allocator.dupe(u8, "{}");
    const res_val = parsed.object.get("result") orelse return allocator.dupe(u8, "{}");
    if (res_val != .object) return allocator.dupe(u8, "{}");
    const res = res_val.object;

    const landmines = jsonObjArray(&res, "landmines");
    const dead_ends = jsonObjArray(&res, "deadEnds");
    const contradictions = jsonObjArray(&res, "contradictions");
    const wakeups = jsonObjArray(&res, "wakeups");
    const playbooks = jsonObjArray(&res, "playbooks");

    // 1. Synchronous Hard Block Check:
    //    - Any landmine with `confidence >= 0.85` and `block == true`
    //    - Or any deadEnd with `failureCount >= 2` matching the exact failing command signature
    for (landmines) |lm_val| {
        if (lm_val != .object) continue;
        const lm = lm_val.object;
        const should_block = jsonObjBool(&lm, "block") orelse false;
        const conf = jsonObjFloat(&lm, "confidence") orelse jsonObjFloat(&lm, "score") orelse 0.0;
        if (should_block and conf >= 0.85) {
            const qid = jsonObjString(&lm, "qid") orelse "q_rule";
            const txt = jsonObjString(&lm, "text") orelse "High-severity Quipu causal landmine matched";
            const reason = try std.fmt.allocPrint(
                arena,
                "Quipu preflight blocked high-confidence landmine [{s}] (confidence={d:.2}): {s}",
                .{ qid, conf, txt },
            );
            return stringifyCompactAlloc(allocator, .{
                .decision = "block",
                .reason = reason,
                .hookSpecificOutput = .{
                    .hookEventName = "PreToolUse",
                    .permissionDecision = "deny",
                    .permissionDecisionReason = reason,
                },
            });
        }
    }

    for (dead_ends) |de_val| {
        if (de_val != .object) continue;
        const de = de_val.object;
        const fail_count = jsonObjInt(&de, "failureCount") orelse 0;
        if (fail_count >= 2) {
            const exact_flag = jsonObjBool(&de, "exactCommandMatch") orelse false;
            const sig_match = if (jsonObjString(&de, "commandSignature")) |sig| blk: {
                const norm_sig = try normalizeCommandSignature(arena, sig);
                break :blk norm_cmd.len > 0 and std.mem.eql(u8, norm_cmd, norm_sig);
            } else false;

            if (exact_flag or sig_match) {
                const qid = jsonObjString(&de, "qid") orelse "q_dead_end";
                const rej = jsonObjString(&de, "rejectionReason") orelse "Command repeatedly failed";
                const txt = jsonObjString(&de, "text") orelse norm_cmd;
                const reason = try std.fmt.allocPrint(
                    arena,
                    "Quipu preflight blocked repeated dead-end [{s}] ({d} prior failures): {s} ({s})",
                    .{ qid, fail_count, txt, rej },
                );
                return stringifyCompactAlloc(allocator, .{
                    .decision = "block",
                    .reason = reason,
                    .hookSpecificOutput = .{
                        .hookEventName = "PreToolUse",
                        .permissionDecision = "deny",
                        .permissionDecisionReason = reason,
                    },
                });
            }
        }
    }

    // 2. Advisory `<quipu_preflight_warning>` when any guardrail/playbook matched:
    const any_matched = landmines.len > 0 or dead_ends.len > 0 or
        contradictions.len > 0 or wakeups.len > 0 or playbooks.len > 0;
    if (!any_matched) return allocator.dupe(u8, "{}");

    var warn_writer: std.Io.Writer.Allocating = .init(arena);
    const w = &warn_writer.writer;
    try w.writeAll("<quipu_preflight_warning>");
    for (landmines) |lm_val| {
        if (lm_val != .object) continue;
        const lm = lm_val.object;
        try w.print("\n[landmine:{s}] {s}", .{
            jsonObjString(&lm, "qid") orelse "rule",
            jsonObjString(&lm, "text") orelse "",
        });
    }
    for (dead_ends) |de_val| {
        if (de_val != .object) continue;
        const de = de_val.object;
        try w.print("\n[dead_end:{s}] {s} — {s}", .{
            jsonObjString(&de, "qid") orelse "hyp",
            jsonObjString(&de, "text") orelse "",
            jsonObjString(&de, "rejectionReason") orelse "ruled out",
        });
    }
    for (contradictions) |ct_val| {
        if (ct_val != .object) continue;
        const ct = ct_val.object;
        try w.print("\n[contradiction:{s}] {s}", .{
            jsonObjString(&ct, "qid") orelse "cntr",
            jsonObjString(&ct, "text") orelse "",
        });
    }
    for (wakeups) |wu_val| {
        if (wu_val != .object) continue;
        const wu = wu_val.object;
        try w.print("\n[wakeup:{s}] {s}", .{
            jsonObjString(&wu, "qid") orelse "hyp",
            jsonObjString(&wu, "text") orelse "",
        });
    }
    for (playbooks) |pb_val| {
        if (pb_val != .object) continue;
        const pb = pb_val.object;
        try w.print("\n[playbook:{s}] {s}: {s}", .{
            jsonObjString(&pb, "qid") orelse "play",
            jsonObjString(&pb, "title") orelse "Playbook",
            jsonObjString(&pb, "text") orelse "",
        });
    }
    try w.writeAll("\n</quipu_preflight_warning>");
    const warning_block = try warn_writer.toOwnedSlice();

    return stringifyCompactAlloc(allocator, .{
        .additional_context = warning_block,
        .hookSpecificOutput = .{
            .hookEventName = "PreToolUse",
            .permissionDecision = "allow",
            .additionalContext = warning_block,
        },
    });
}

const ToolFailureDiagnosis = struct {
    failed: bool,
    error_summary: []const u8,
    output_json: []const u8,
};

fn diagnoseToolFailure(arena: std.mem.Allocator, obj: *const ObjectMap) !ToolFailureDiagnosis {
    const resp_val = obj.get("tool_response") orelse obj.get("toolResponse") orelse obj.get("tool_result") orelse obj.get("output") orelse obj.get("result");
    const resp_obj: ?ObjectMap = if (resp_val) |rv| (if (rv == .object) rv.object else null) else null;

    var explicit_zero_exit = false;
    var failed = false;
    var err_msg: ?[]const u8 = null;

    const candidates = [_]?ObjectMap{ obj.*, resp_obj };
    for (candidates) |maybe_c| {
        const c = maybe_c orelse continue;
        if (jsonObjBool(&c, "is_error") orelse jsonObjBool(&c, "isError")) |ie| {
            if (ie) failed = true;
        }
        if (jsonObjBool(&c, "success")) |succ| {
            if (!succ) failed = true;
        }
        for ([_][]const u8{ "exit_code", "exitCode", "return_code", "returncode", "code" }) |ek| {
            if (jsonObjInt(&c, ek)) |code| {
                if (code != 0) {
                    failed = true;
                    if (err_msg == null) {
                        err_msg = try std.fmt.allocPrint(arena, "exit_code={d}", .{code});
                    }
                } else {
                    explicit_zero_exit = true;
                }
            }
        }
        if (jsonObjString(&c, "status")) |st| {
            if (std.ascii.eqlIgnoreCase(st, "error") or
                std.ascii.eqlIgnoreCase(st, "failed") or
                std.ascii.eqlIgnoreCase(st, "failure") or
                std.ascii.eqlIgnoreCase(st, "timeout"))
            {
                failed = true;
            }
        }
        for ([_][]const u8{ "error", "errorText", "error_message", "stderr" }) |err_k| {
            if (jsonObjString(&c, err_k)) |es| {
                if (!explicit_zero_exit or !std.mem.eql(u8, err_k, "stderr")) {
                    failed = true;
                }
                if (err_msg == null) err_msg = es;
            }
        }
    }

    if (!failed and !explicit_zero_exit) {
        if (resp_val) |rv| {
            if (rv == .string) {
                const s = std.mem.trim(u8, rv.string, " \t\r\n");
                if (std.mem.startsWith(u8, s, "Error:") or
                    std.mem.startsWith(u8, s, "error:") or
                    std.mem.startsWith(u8, s, "fatal:") or
                    std.mem.indexOf(u8, s, "Traceback (most recent call last)") != null or
                    std.mem.indexOf(u8, s, "command not found") != null)
                {
                    failed = true;
                    err_msg = s;
                }
            }
        }
    }

    if (!failed) {
        return .{ .failed = false, .error_summary = "", .output_json = "{}" };
    }

    const raw_summary = err_msg orelse
        (if (resp_obj) |ro| (jsonObjString(&ro, "stdout") orelse jsonObjString(&ro, "output") orelse "Tool execution failed") else "Tool execution failed");
    const clamped_summary = if (raw_summary.len > 280) raw_summary[0..280] else raw_summary;

    const output_json = if (resp_val) |rv|
        try stringifyCompactAlloc(arena, rv)
    else
        try stringifyCompactAlloc(arena, .{ .status = "error", .errorText = clamped_summary });

    return .{
        .failed = true,
        .error_summary = clamped_summary,
        .output_json = output_json,
    };
}

fn evaluatePostToolUse(
    allocator: std.mem.Allocator,
    arena: std.mem.Allocator,
    root_obj: ?ObjectMap,
    opts: HookRunOptions,
    rpc_ctx: *anyopaque,
    dispatch_rpc: RpcDispatchFn,
) ![]u8 {
    const obj = root_obj orelse return allocator.dupe(u8, "{}");
    const diagnosis = try diagnoseToolFailure(arena, &obj);
    if (!diagnosis.failed) return allocator.dupe(u8, "{}");

    const inv = try extractToolInvocation(arena, &obj);
    const effective_tool = if (inv.tool_name.len > 0) inv.tool_name else "tool";
    const scope = try extractEffectiveScope(arena, root_obj, opts, true);
    const session_id = extractSessionId(&obj);

    const action_label = if (inv.command.len > 0)
        inv.command
    else if (inv.file_paths.len > 0)
        inv.file_paths[0]
    else
        inv.input_json;
    const clamped_action = if (action_label.len > 200) action_label[0..200] else action_label;

    const msg_content = try std.fmt.allocPrint(
        arena,
        "Tool failure in {s} ({s}): {s}",
        .{ effective_tool, clamped_action, diagnosis.error_summary },
    );
    const obs_content = try std.fmt.allocPrint(
        arena,
        "{s} failed on `{s}`: {s}",
        .{ effective_tool, clamped_action, diagnosis.error_summary },
    );

    const rpc_req = try stringifyCompactAlloc(arena, .{
        .jsonrpc = "2.0",
        .id = "hook_post_tool",
        .method = "memory.remember",
        .params = .{
            .sessionId = session_id,
            .scope = scope,
            .extract = false,
            .messages = &[_]struct {
                role: []const u8,
                content: []const u8,
            }{
                .{ .role = "user", .content = msg_content },
            },
            .toolCalls = &[_]struct {
                toolName: []const u8,
                inputJson: []const u8,
                outputJson: []const u8,
                status: []const u8,
                errorText: []const u8,
            }{
                .{
                    .toolName = effective_tool,
                    .inputJson = inv.input_json,
                    .outputJson = diagnosis.output_json,
                    .status = "error",
                    .errorText = diagnosis.error_summary,
                },
            },
            .observations = &[_]struct {
                type: []const u8,
                content: []const u8,
            }{
                .{
                    .type = "tool_error",
                    .content = obs_content,
                },
            },
        },
    });

    const rpc_resp = dispatch_rpc(rpc_ctx, arena, rpc_req) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return allocator.dupe(u8, "{}"),
    };
    _ = rpc_resp;
    return allocator.dupe(u8, "{}");
}

fn evaluateStop(
    allocator: std.mem.Allocator,
    arena: std.mem.Allocator,
    root_obj: ?ObjectMap,
    opts: HookRunOptions,
    rpc_ctx: *anyopaque,
    dispatch_rpc: RpcDispatchFn,
) ![]u8 {
    // Prevent re-entrant stop loops if a harness passes `stop_hook_active: true`.
    if (root_obj) |obj| {
        if (jsonObjBool(&obj, "stop_hook_active") orelse false) {
            return allocator.dupe(u8, "{}");
        }
    }

    const scope = try extractEffectiveScope(arena, root_obj, opts, false);
    const has_explicit_scope = scope.tenantId != null or scope.userId != null or
        scope.agentId != null or scope.projectId != null;

    const rpc_req = if (has_explicit_scope)
        try stringifyCompactAlloc(arena, .{
            .jsonrpc = "2.0",
            .id = "hook_stop",
            .method = "memory.sleep.run",
            .params = .{
                .mode = opts.sleep_mode,
                .waves = @as(i64, 1),
                .owner = "quipu-hook-stop",
                .scope = scope,
            },
        })
    else
        try stringifyCompactAlloc(arena, .{
            .jsonrpc = "2.0",
            .id = "hook_stop",
            .method = "memory.sleep.run",
            .params = .{
                .mode = opts.sleep_mode,
                .waves = @as(i64, 1),
                .owner = "quipu-hook-stop",
            },
        });

    const rpc_resp = dispatch_rpc(rpc_ctx, arena, rpc_req) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return allocator.dupe(u8, "{}"),
    };
    _ = rpc_resp;
    return allocator.dupe(u8, "{}");
}

// ============================================================================
// JSON & File I/O Helpers
// ============================================================================

fn jsonObjString(obj: *const ObjectMap, key: []const u8) ?[]const u8 {
    const val = obj.get(key) orelse return null;
    if (val != .string) return null;
    const trimmed = std.mem.trim(u8, val.string, " \t\r\n");
    return if (trimmed.len > 0) trimmed else null;
}

fn jsonObjBool(obj: *const ObjectMap, key: []const u8) ?bool {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .bool => |b| b,
        else => null,
    };
}

fn jsonObjInt(obj: *const ObjectMap, key: []const u8) ?i64 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .integer => |i| i,
        else => null,
    };
}

fn jsonObjFloat(obj: *const ObjectMap, key: []const u8) ?f64 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn jsonObjArray(obj: *const ObjectMap, key: []const u8) []const Value {
    const val = obj.get(key) orelse return &.{};
    return switch (val) {
        .array => |a| a.items,
        else => &.{},
    };
}

fn sliceContainsStr(list: []const []const u8, needle: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, needle)) return true;
    }
    return false;
}

fn stringifyCompactAlloc(allocator: std.mem.Allocator, value: anytype) ![]u8 {
    var writer: std.Io.Writer.Allocating = .init(allocator);
    errdefer writer.deinit();
    try std.json.Stringify.value(value, .{}, &writer.writer);
    return writer.toOwnedSlice();
}

fn stringifyPrettyAlloc(allocator: std.mem.Allocator, value: anytype) ![]u8 {
    var writer: std.Io.Writer.Allocating = .init(allocator);
    errdefer writer.deinit();
    try std.json.Stringify.value(value, .{ .whitespace = .indent_2 }, &writer.writer);
    try writer.writer.writeByte('\n');
    return writer.toOwnedSlice();
}

fn readFileAllocOptional(io: std.Io, allocator: std.mem.Allocator, path: []const u8, max_bytes: usize) !?[]u8 {
    var file = (if (std.fs.path.isAbsolute(path))
        std.Io.Dir.openFileAbsolute(io, path, .{})
    else
        std.Io.Dir.cwd().openFile(io, path, .{})) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    defer file.close(io);
    var read_buf: [4096]u8 = undefined;
    var reader: std.Io.File.Reader = .init(file, io, &read_buf);
    return try reader.interface.allocRemaining(allocator, .limited(max_bytes));
}

fn writeFileAny(io: std.Io, path: []const u8, content: []const u8) !void {
    try daemon.ensureParentDir(io, path);
    var file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.createFileAbsolute(io, path, .{ .truncate = true })
    else
        try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);
    var write_buf: [4096]u8 = undefined;
    var writer: std.Io.File.Writer = .init(file, io, &write_buf);
    try writer.interface.writeAll(content);
    try writer.interface.flush();
}

// ============================================================================
// Unit Tests
// ============================================================================

const TestRuntimeBinding = struct {
    const in_memory_storage = @import("in_memory_storage.zig");
    const protocol = @import("protocol.zig");
    const runtime_mod = @import("runtime.zig");
    const schema = @import("schema.zig");

    fn dispatchRuntime(ctx: *anyopaque, allocator: std.mem.Allocator, req: []const u8) anyerror![]u8 {
        const rt: *runtime_mod.Runtime = @ptrCast(@alignCast(ctx));
        return rt.dispatch(allocator, req);
    }
};

test "two_tier pinnedPrefix SHA-256 remains byte-invariant across remember turns while turnTailDelta obeys salienceThreshold" {
    const allocator = std.testing.allocator;
    var store_state = TestRuntimeBinding.in_memory_storage.InMemoryAdapter.initWithIo(allocator, std.testing.io);
    defer store_state.deinit();
    try TestRuntimeBinding.schema.ensure(allocator, store_state.adapter());

    var runtime = TestRuntimeBinding.runtime_mod.Runtime.initWithOptions(
        store_state.adapter(),
        TestRuntimeBinding.protocol.Health.default(),
        .{ .io = std.testing.io, .cognition_mode = .deterministic },
    );
    defer runtime.deinit();

    // Seed two Core blocks out of order to verify deterministic `(blockKey, qid)` lexicographic sorting.
    {
        const r1 = try runtime.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"c1\",\"method\":\"memory.core.update\",\"params\":{\"scope\":{\"projectId\":\"repo:two-tier\"},\"blockKey\":\"z_architecture\",\"text\":\"Core Engine: Zig 0.16 + LatticeDB.\",\"mode\":\"replace\",\"managedBy\":\"user\"}}",
        );
        defer allocator.free(r1);
        const r2 = try runtime.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"c2\",\"method\":\"memory.core.update\",\"params\":{\"scope\":{\"projectId\":\"repo:two-tier\"},\"blockKey\":\"a_guidelines\",\"text\":\"Always run zig build test with zero memory leaks.\",\"mode\":\"replace\",\"managedBy\":\"user\"}}",
        );
        defer allocator.free(r2);
    }

    // Default `cacheLayout == "single"` omits `twoTier` completely for 100% backward compatibility.
    {
        const single_resp = try runtime.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"ret_single\",\"method\":\"memory.retrieve\",\"params\":{\"query\":\"guidelines\",\"scope\":{\"projectId\":\"repo:two-tier\"},\"needs\":[\"core\"]}}",
        );
        defer allocator.free(single_resp);
        try std.testing.expect(std.mem.indexOf(u8, single_resp, "\"twoTier\"") == null);
    }

    // Retrieve Turn 0 (only Core blocks exist, zero non-Core items -> salienceGatePassed == false, turnTailDelta == "").
    var baseline_prefix: []u8 = undefined;
    var baseline_sha: []u8 = undefined;
    {
        const resp0 = try runtime.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"ret0\",\"method\":\"memory.retrieve\",\"params\":{\"query\":\"architecture\",\"scope\":{\"projectId\":\"repo:two-tier\"},\"needs\":[\"core\"],\"options\":{\"cacheLayout\":\"two_tier\"}}}",
        );
        defer allocator.free(resp0);
        var p0 = try std.json.parseFromSlice(Value, allocator, resp0, .{});
        defer p0.deinit();
        const tt0 = p0.value.object.get("result").?.object.get("twoTier").?.object;
        baseline_prefix = try allocator.dupe(u8, tt0.get("pinnedPrefix").?.string);
        baseline_sha = try allocator.dupe(u8, tt0.get("prefixSha256").?.string);

        try std.testing.expectEqual(@as(usize, 64), baseline_sha.len);
        const a_idx = std.mem.indexOf(u8, baseline_prefix, "key=\"a_guidelines\"") orelse return error.TestUnexpectedResult;
        const z_idx = std.mem.indexOf(u8, baseline_prefix, "key=\"z_architecture\"") orelse return error.TestUnexpectedResult;
        try std.testing.expect(a_idx < z_idx);
        try std.testing.expectEqual(false, tt0.get("salienceGatePassed").?.bool);
        try std.testing.expectEqualStrings("", tt0.get("turnTailDelta").?.string);
    }
    defer allocator.free(baseline_prefix);
    defer allocator.free(baseline_sha);

    // Turn 1: `memory.remember` adds new episodic/procedural knowledge.
    {
        const rem1 = try runtime.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"rem1\",\"method\":\"memory.remember\",\"params\":{\"sessionId\":\"sess_cache_1\",\"scope\":{\"projectId\":\"repo:two-tier\"},\"messages\":[{\"role\":\"user\",\"content\":\"For this repository, use pnpm workspaces and run vitest for frontend checks.\",\"createdAt\":\"2026-05-01T10:00:00Z\"}],\"extract\":true}}",
        );
        defer allocator.free(rem1);
    }

    // Turn 2: `memory.remember` adds another turn.
    {
        const rem2 = try runtime.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"rem2\",\"method\":\"memory.remember\",\"params\":{\"sessionId\":\"sess_cache_1\",\"scope\":{\"projectId\":\"repo:two-tier\"},\"messages\":[{\"role\":\"user\",\"content\":\"Database migrations live under migrations/sql and require dry-run validation.\",\"createdAt\":\"2026-05-01T10:05:00Z\"}],\"extract\":true}}",
        );
        defer allocator.free(rem2);
    }

    // Query matching Turn 1: `pinnedPrefix` & `prefixSha256` MUST stay 100% identical,
    // while `turnTailDelta` carries `<quipu_reminder>` WITHOUT `<core_block>` or Core text!
    {
        const resp1 = try runtime.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"ret1\",\"method\":\"memory.retrieve\",\"params\":{\"query\":\"pnpm workspaces vitest\",\"scope\":{\"projectId\":\"repo:two-tier\"},\"needs\":[\"core\",\"current_facts\",\"procedural\",\"recent_episodes\"],\"options\":{\"cacheLayout\":\"two_tier\",\"salienceThreshold\":0.25}}}",
        );
        defer allocator.free(resp1);
        var p1 = try std.json.parseFromSlice(Value, allocator, resp1, .{});
        defer p1.deinit();
        const tt1 = p1.value.object.get("result").?.object.get("twoTier").?.object;
        try std.testing.expectEqualStrings(baseline_prefix, tt1.get("pinnedPrefix").?.string);
        try std.testing.expectEqualStrings(baseline_sha, tt1.get("prefixSha256").?.string);
        try std.testing.expectEqual(true, tt1.get("salienceGatePassed").?.bool);
        const delta1 = tt1.get("turnTailDelta").?.string;
        try std.testing.expect(std.mem.startsWith(u8, delta1, "<quipu_reminder>\n"));
        try std.testing.expect(std.mem.endsWith(u8, delta1, "\n</quipu_reminder>"));
        try std.testing.expect(std.mem.indexOf(u8, delta1, "pnpm") != null);
        try std.testing.expect(std.mem.indexOf(u8, delta1, "Zig 0.16 + LatticeDB") == null);
    }

    // Query matching Turn 2 with high threshold (0.999) -> `salienceGatePassed == false`, `turnTailDelta == ""`,
    // while `prefixSha256` is STILL invariant!
    {
        const resp2 = try runtime.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"ret2\",\"method\":\"memory.retrieve\",\"params\":{\"query\":\"migrations sql dry-run\",\"scope\":{\"projectId\":\"repo:two-tier\"},\"options\":{\"cacheLayout\":\"two_tier\",\"salienceThreshold\":0.999}}}",
        );
        defer allocator.free(resp2);
        var p2 = try std.json.parseFromSlice(Value, allocator, resp2, .{});
        defer p2.deinit();
        const tt2 = p2.value.object.get("result").?.object.get("twoTier").?.object;
        try std.testing.expectEqualStrings(baseline_sha, tt2.get("prefixSha256").?.string);
        try std.testing.expectEqual(false, tt2.get("salienceGatePassed").?.bool);
        try std.testing.expectEqualStrings("", tt2.get("turnTailDelta").?.string);
    }
}

test "hook install, status, and uninstall are idempotent and preserve user settings across claude-code, cursor, and codex" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(tmp_abs);

    // Pre-populate `.claude/settings.json` and `.cursor/hooks.json` with existing non-Quipu user settings & hooks!
    const claude_cfg_path = try std.fs.path.join(allocator, &.{ tmp_abs, ".claude/settings.json" });
    defer allocator.free(claude_cfg_path);
    try writeFileAny(
        io,
        claude_cfg_path,
        "{\n  \"model\": \"claude-opus-4-6\",\n  \"hooks\": {\n    \"PreToolUse\": [\n      {\n        \"matcher\": \"Bash\",\n        \"hooks\": [\n          {\n            \"type\": \"command\",\n            \"command\": \"/usr/local/bin/company-audit-hook\"\n          }\n        ]\n      }\n    ]\n  }\n}\n",
    );

    const cursor_cfg_path = try std.fs.path.join(allocator, &.{ tmp_abs, ".cursor/hooks.json" });
    defer allocator.free(cursor_cfg_path);
    try writeFileAny(
        io,
        cursor_cfg_path,
        "{\n  \"version\": 1,\n  \"customSetting\": true,\n  \"hooks\": {\n    \"beforeShellExecution\": [\n      {\n        \"command\": \"echo custom-cursor-guard\"\n      }\n    ]\n  }\n}\n",
    );

    // Install all three harnesses twice to verify byte-for-byte idempotency.
    for ([_]HarnessTarget{ .claude_code, .cursor, .codex }) |target| {
        const p1 = try installHarnessHooks(allocator, io, .{
            .harness = target,
            .workspace_dir = tmp_abs,
            .quipu_bin = "quipu",
        });
        defer allocator.free(p1);
        const bytes_after_first = (try readFileAllocOptional(io, allocator, p1, 1024 * 1024)).?;
        defer allocator.free(bytes_after_first);

        const p2 = try installHarnessHooks(allocator, io, .{
            .harness = target,
            .workspace_dir = tmp_abs,
            .quipu_bin = "quipu",
        });
        defer allocator.free(p2);
        const bytes_after_second = (try readFileAllocOptional(io, allocator, p2, 1024 * 1024)).?;
        defer allocator.free(bytes_after_second);

        try std.testing.expectEqualStrings(bytes_after_first, bytes_after_second);
    }

    // Verify status reports all 3 harnesses installed with all 4 lifecycle events.
    {
        const statuses = try inspectHooksStatus(allocator, io, .{ .workspace_dir = tmp_abs });
        defer {
            for (statuses) |s| s.deinit(allocator);
            allocator.free(statuses);
        }
        try std.testing.expectEqual(@as(usize, 3), statuses.len);
        for (statuses) |st| {
            try std.testing.expect(st.configExists);
            try std.testing.expect(st.installed);
            try std.testing.expectEqual(@as(usize, 4), st.eventsInstalled.len);
        }
    }

    // Verify non-Quipu user settings and user hooks were preserved in `.claude/settings.json` and `.cursor/hooks.json`.
    {
        const claude_bytes = (try readFileAllocOptional(io, allocator, claude_cfg_path, 1024 * 1024)).?;
        defer allocator.free(claude_bytes);
        try std.testing.expect(std.mem.indexOf(u8, claude_bytes, "\"claude-opus-4-6\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, claude_bytes, "/usr/local/bin/company-audit-hook") != null);
        try std.testing.expect(std.mem.indexOf(u8, claude_bytes, "quipu hook run pre-tool-use") != null);
    }

    // Uninstall all three harnesses and verify user hooks remain while Quipu hooks are cleanly removed.
    for ([_]HarnessTarget{ .claude_code, .cursor, .codex }) |target| {
        const res = try uninstallHarnessHooks(allocator, io, .{
            .harness = target,
            .workspace_dir = tmp_abs,
        });
        defer allocator.free(res.config_path);
        try std.testing.expect(res.modified);

        // Second uninstall is a clean no-op (`modified == false`).
        const res2 = try uninstallHarnessHooks(allocator, io, .{
            .harness = target,
            .workspace_dir = tmp_abs,
        });
        defer allocator.free(res2.config_path);
        try std.testing.expect(!res2.modified);
    }

    {
        const claude_after = (try readFileAllocOptional(io, allocator, claude_cfg_path, 1024 * 1024)).?;
        defer allocator.free(claude_after);
        try std.testing.expect(std.mem.indexOf(u8, claude_after, "\"claude-opus-4-6\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, claude_after, "/usr/local/bin/company-audit-hook") != null);
        try std.testing.expect(std.mem.indexOf(u8, claude_after, "quipu hook run") == null);

        const cursor_after = (try readFileAllocOptional(io, allocator, cursor_cfg_path, 1024 * 1024)).?;
        defer allocator.free(cursor_after);
        try std.testing.expect(std.mem.indexOf(u8, cursor_after, "\"customSetting\": true") != null);
        try std.testing.expect(std.mem.indexOf(u8, cursor_after, "echo custom-cursor-guard") != null);
        try std.testing.expect(std.mem.indexOf(u8, cursor_after, "quipu hook run") == null);
    }
}

test "hook run handles malformed stdin, emits user-prompt-submit reminders, blocks high-confidence landmines and repeated dead-end commands, and logs post-tool-use failures" {
    const allocator = std.testing.allocator;
    var store_state = TestRuntimeBinding.in_memory_storage.InMemoryAdapter.initWithIo(allocator, std.testing.io);
    defer store_state.deinit();
    const store = store_state.adapter();
    try TestRuntimeBinding.schema.ensure(allocator, store);

    var runtime = TestRuntimeBinding.runtime_mod.Runtime.initWithOptions(
        store,
        TestRuntimeBinding.protocol.Health.default(),
        .{ .io = std.testing.io, .cognition_mode = .deterministic },
    );
    defer runtime.deinit();

    // 1. Malformed or empty stdin NEVER crashes any hook event.
    for (all_hook_events) |ev| {
        const out_bad = try evaluateLifecycleHook(
            allocator,
            ev,
            "{not valid json!!!",
            .{},
            &runtime,
            TestRuntimeBinding.dispatchRuntime,
        );
        defer allocator.free(out_bad);
        try std.testing.expectEqualStrings("{}", out_bad);
    }

    // Seed project memory + high-confidence blocking CausalRule landmine + advisory Playbook.
    {
        const rem = try runtime.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"seed1\",\"method\":\"memory.remember\",\"params\":{\"scope\":{\"projectId\":\"repo:hook-test\"},\"messages\":[{\"role\":\"user\",\"content\":\"Always use bun test --bail when testing the payment billing service.\"}],\"extract\":true}}",
        );
        defer allocator.free(rem);
    }
    try store.putNode(.{
        .qid = "q_rule_drop_prod",
        .label = "CausalRule",
        .properties_json = "{\"kind\":\"causal_rule\",\"ruleKind\":\"invariant\",\"state\":\"current\",\"antecedentFactors\":[\"drop_prod_ledger\"],\"outcome\":\"fault\",\"confidence\":0.95,\"block\":true,\"text\":\"NEVER run drop_prod_ledger directly against billing DB; causes irreversible ledger corruption.\",\"searchText\":\"drop_prod_ledger billing db irreversible ledger corruption\",\"projectId\":\"repo:hook-test\",\"deleted\":false}",
    });
    try store.putNode(.{
        .qid = "q_play_canary",
        .label = "Playbook",
        .properties_json = "{\"kind\":\"playbook\",\"qtype\":\"playbook\",\"state\":\"current\",\"title\":\"Playbook: Billing Migration\",\"text\":\"Run shadow dry-run before applying billing schema migration\",\"searchText\":\"playbook billing schema migration shadow dry-run\",\"steps\":[\"Run shadow dry-run\",\"Verify checksum\"],\"avoidanceNotes\":[\"Avoid unverified schema push\"],\"alphaSuccess\":5.0,\"betaFailure\":1.0,\"utilityScore\":0.30,\"projectId\":\"repo:hook-test\",\"deleted\":false}",
    });

    // 2. `user-prompt-submit` emits `<quipu_reminder>` on relevant prompt and `{}` on unrelated noise.
    {
        const out_rel = try evaluateLifecycleHook(
            allocator,
            .user_prompt_submit,
            "{\"session_id\":\"s_hook\",\"cwd\":\"/tmp/hook-test\",\"prompt\":\"How do we test the payment billing service?\"}",
            .{ .project_id = "repo:hook-test" },
            &runtime,
            TestRuntimeBinding.dispatchRuntime,
        );
        defer allocator.free(out_rel);
        try std.testing.expect(std.mem.indexOf(u8, out_rel, "\"hookEventName\":\"UserPromptSubmit\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, out_rel, "<quipu_reminder>") != null);
        try std.testing.expect(std.mem.indexOf(u8, out_rel, "bun test") != null);

        const out_unrel = try evaluateLifecycleHook(
            allocator,
            .user_prompt_submit,
            "{\"session_id\":\"s_hook\",\"prompt\":\"hello morning greeting\"}",
            .{ .project_id = "repo:hook-test" },
            &runtime,
            TestRuntimeBinding.dispatchRuntime,
        );
        defer allocator.free(out_unrel);
        try std.testing.expectEqualStrings("{}", out_unrel);
    }

    // 3. `pre-tool-use` synchronously blocks high-confidence `block == true` landmine!
    {
        const out_block = try evaluateLifecycleHook(
            allocator,
            .pre_tool_use,
            "{\"tool_name\":\"Bash\",\"tool_input\":{\"command\":\"./scripts/admin.sh --drop_prod_ledger\"}}",
            .{ .project_id = "repo:hook-test" },
            &runtime,
            TestRuntimeBinding.dispatchRuntime,
        );
        defer allocator.free(out_block);
        var parsed = try std.json.parseFromSlice(Value, allocator, out_block, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings("block", parsed.value.object.get("decision").?.string);
        const hso = parsed.value.object.get("hookSpecificOutput").?.object;
        try std.testing.expectEqualStrings("deny", hso.get("permissionDecision").?.string);
        try std.testing.expect(std.mem.indexOf(u8, hso.get("permissionDecisionReason").?.string, "q_rule_drop_prod") != null);
    }

    // 4. `pre-tool-use` emits advisory `<quipu_preflight_warning>` (permissionDecision: allow) when a Playbook matches!
    {
        const out_adv = try evaluateLifecycleHook(
            allocator,
            .pre_tool_use,
            "{\"tool_name\":\"Edit\",\"tool_input\":{\"file_path\":\"migrations/billing_schema_migration.sql\"}}",
            .{ .project_id = "repo:hook-test" },
            &runtime,
            TestRuntimeBinding.dispatchRuntime,
        );
        defer allocator.free(out_adv);
        try std.testing.expect(std.mem.indexOf(u8, out_adv, "<quipu_preflight_warning>") != null);
        try std.testing.expect(std.mem.indexOf(u8, out_adv, "\"permissionDecision\":\"allow\"") != null);
    }

    // 5. `post-tool-use` -> `pre-tool-use` closed loop:
    //    Record 2 failures of the exact same command -> 1st retry warns, 2nd retry (after 2 failures) synchronously blocks!
    const failing_post_payload =
        "{\"session_id\":\"s_hook\",\"tool_name\":\"Bash\",\"tool_input\":{\"command\":\"zig build --invalid-flag-xyz\"},\"tool_response\":{\"exit_code\":1,\"stderr\":\"error: unknown option --invalid-flag-xyz\"}}";

    {
        const post1 = try evaluateLifecycleHook(
            allocator,
            .post_tool_use,
            failing_post_payload,
            .{ .project_id = "repo:hook-test" },
            &runtime,
            TestRuntimeBinding.dispatchRuntime,
        );
        defer allocator.free(post1);
        try std.testing.expectEqualStrings("{}", post1);

        // After 1 failure (`failureCount == 1`), `pre-tool-use` emits an advisory `<quipu_preflight_warning>`.
        const pre_after_1 = try evaluateLifecycleHook(
            allocator,
            .pre_tool_use,
            "{\"tool_name\":\"Bash\",\"tool_input\":{\"command\":\"zig   build   --invalid-flag-xyz\"}}",
            .{ .project_id = "repo:hook-test" },
            &runtime,
            TestRuntimeBinding.dispatchRuntime,
        );
        defer allocator.free(pre_after_1);
        try std.testing.expect(std.mem.indexOf(u8, pre_after_1, "<quipu_preflight_warning>") != null);
        try std.testing.expect(std.mem.indexOf(u8, pre_after_1, "\"decision\":\"block\"") == null);

        // Second failure of the same command (`failureCount == 2`).
        const post2 = try evaluateLifecycleHook(
            allocator,
            .post_tool_use,
            failing_post_payload,
            .{ .project_id = "repo:hook-test" },
            &runtime,
            TestRuntimeBinding.dispatchRuntime,
        );
        defer allocator.free(post2);

        // Now `pre-tool-use` synchronously blocks the repeated dead-end command!
        const pre_after_2 = try evaluateLifecycleHook(
            allocator,
            .pre_tool_use,
            "{\"tool_name\":\"Bash\",\"tool_input\":{\"command\":\"zig build --invalid-flag-xyz\"}}",
            .{ .project_id = "repo:hook-test" },
            &runtime,
            TestRuntimeBinding.dispatchRuntime,
        );
        defer allocator.free(pre_after_2);
        var p_blk = try std.json.parseFromSlice(Value, allocator, pre_after_2, .{});
        defer p_blk.deinit();
        try std.testing.expectEqualStrings("block", p_blk.value.object.get("decision").?.string);
        try std.testing.expectEqualStrings("deny", p_blk.value.object.get("hookSpecificOutput").?.object.get("permissionDecision").?.string);
    }

    // 6. `stop` runs deterministic sleep consolidation cleanly and outputs `{}`.
    {
        const stop_out = try evaluateLifecycleHook(
            allocator,
            .stop,
            "{\"session_id\":\"s_hook\"}",
            .{ .project_id = "repo:hook-test" },
            &runtime,
            TestRuntimeBinding.dispatchRuntime,
        );
        defer allocator.free(stop_out);
        try std.testing.expectEqualStrings("{}", stop_out);
    }
}
