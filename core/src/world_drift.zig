//! Pillar B: World-State Drift & Artifact Provenance.
//!
//! Anchors code/project memories (`Fact`, `Procedure`, `Playbook`, `CausalRule`,
//! and `ToolCall`) to workspace file SHA-256 digests, structural code symbol
//! identifiers, and active Git branch state (parsed directly from `.git/HEAD`
//! without spawning subprocesses). Reconciles on-disk mutations via
//! `memory.world.sync` (`current` <-> `suspect`) and enforces drift & branch
//! provenance hygiene during retrieval and preflight.
const std = @import("std");
const storage = @import("storage.zig");
const temporal = @import("temporal.zig");

const Value = std.json.Value;
const ObjectMap = std.json.ObjectMap;

pub const suspect_score_multiplier: f32 = 0.55;
pub const branch_drift_score_multiplier: f32 = 0.60;
pub const max_anchor_file_bytes: u64 = 32 * 1024 * 1024;
pub const max_anchored_files: usize = 24;
pub const max_anchored_symbols: usize = 24;

pub const FileAnchor = struct {
    path: []u8,
    sha256: [64]u8,

    pub fn jsonStringify(self: @This(), jw: anytype) !void {
        try jw.beginObject();
        try jw.objectField("path");
        try jw.write(self.path);
        try jw.objectField("sha256");
        try jw.write(self.sha256[0..]);
        try jw.endObject();
    }
};

pub const ArtifactAnchors = struct {
    files: []FileAnchor = &.{},
    symbols: [][]u8 = &.{},
    git_branch: ?[]u8 = null,

    pub fn hasAny(self: ArtifactAnchors) bool {
        return self.files.len > 0 or self.git_branch != null;
    }

    pub fn deinit(self: ArtifactAnchors, allocator: std.mem.Allocator) void {
        for (self.files) |f| allocator.free(f.path);
        if (self.files.len > 0) allocator.free(self.files);
        for (self.symbols) |s| allocator.free(s);
        if (self.symbols.len > 0) allocator.free(self.symbols);
        if (self.git_branch) |b| allocator.free(b);
    }

    pub fn jsonStringify(self: @This(), jw: anytype) !void {
        try jw.beginObject();
        try jw.objectField("files");
        try jw.write(self.files);
        try jw.objectField("symbols");
        try jw.write(self.symbols);
        if (self.git_branch) |branch| {
            try jw.objectField("gitBranch");
            try jw.write(branch);
        }
        try jw.endObject();
    }
};

pub const DriftScope = struct {
    tenant_id: ?[]const u8 = null,
    user_id: ?[]const u8 = null,
    agent_id: ?[]const u8 = null,
    project_id: ?[]const u8 = null,

    pub fn matchesObject(self: DriftScope, props: *const ObjectMap) bool {
        if (self.tenant_id) |expected| {
            const actual = jsonString(props.get("tenantId")) orelse return false;
            if (!std.mem.eql(u8, actual, expected)) return false;
        }
        if (self.user_id) |expected| {
            const actual = jsonString(props.get("userId")) orelse return false;
            if (!std.mem.eql(u8, actual, expected)) return false;
        }
        if (self.agent_id) |expected| {
            const actual = jsonString(props.get("agentId")) orelse return false;
            if (!std.mem.eql(u8, actual, expected)) return false;
        }
        if (self.project_id) |expected| {
            const actual = jsonString(props.get("projectId")) orelse return false;
            if (!std.mem.eql(u8, actual, expected)) return false;
        }
        return true;
    }
};

pub const SyncResult = struct {
    current_branch: ?[]u8 = null,
    scanned_nodes: usize = 0,
    demoted_to_suspect: usize = 0,
    restored_to_current: usize = 0,
    drifted_qids: [][]u8 = &.{},
    index_stats: ?storage.DirectoryIndexStats = null,

    pub fn deinit(self: SyncResult, allocator: std.mem.Allocator) void {
        if (self.current_branch) |b| allocator.free(b);
        for (self.drifted_qids) |q| allocator.free(q);
        if (self.drifted_qids.len > 0) allocator.free(self.drifted_qids);
    }

    pub fn jsonStringify(self: @This(), jw: anytype) !void {
        try jw.beginObject();
        try jw.objectField("currentBranch");
        try jw.write(self.current_branch);
        try jw.objectField("scannedNodes");
        try jw.write(self.scanned_nodes);
        try jw.objectField("demotedToSuspect");
        try jw.write(self.demoted_to_suspect);
        try jw.objectField("restoredToCurrent");
        try jw.write(self.restored_to_current);
        try jw.objectField("driftedQids");
        try jw.write(self.drifted_qids);
        if (self.index_stats) |stats| {
            try jw.objectField("indexStats");
            try jw.write(stats);
        }
        try jw.endObject();
    }
};

pub const DriftEvaluation = struct {
    score_multiplier: f32 = 1.0,
    is_suspect: bool = false,
    branch_mismatch: bool = false,
    anchored_branch: ?[]u8 = null,

    pub fn deinit(self: DriftEvaluation, allocator: std.mem.Allocator) void {
        if (self.anchored_branch) |ab| allocator.free(ab);
    }

    pub fn triggersWarning(self: DriftEvaluation) bool {
        return self.is_suspect or self.branch_mismatch;
    }
};

pub fn isArtifactAnchoredLabel(label: []const u8) bool {
    return std.mem.eql(u8, label, "Fact") or
        std.mem.eql(u8, label, "Procedure") or
        std.mem.eql(u8, label, "Playbook") or
        std.mem.eql(u8, label, "CausalRule") or
        std.mem.eql(u8, label, "ToolCall");
}

pub fn isDriftReconciledLabel(label: []const u8) bool {
    return std.mem.eql(u8, label, "Fact") or
        std.mem.eql(u8, label, "Procedure") or
        std.mem.eql(u8, label, "Playbook") or
        std.mem.eql(u8, label, "CausalRule");
}

/// Formats epoch milliseconds as UTC ISO-8601 `YYYY-MM-DDTHH:MM:SSZ`.
pub fn formatEpochMsIso(allocator: std.mem.Allocator, epoch_ms: i64) ![]u8 {
    if (epoch_ms <= 0) return allocator.dupe(u8, "1970-01-01T00:00:00Z");
    const total_sec = @divFloor(epoch_ms, 1000);
    const days = @divFloor(total_sec, 86_400);
    const sec_of_day: u64 = @intCast(@mod(total_sec, 86_400));
    const hh: u64 = sec_of_day / 3600;
    const mm: u64 = (sec_of_day % 3600) / 60;
    const ss: u64 = sec_of_day % 60;
    const civil = temporal.civilFromDays(days);
    if (!temporal.writable(civil)) return allocator.dupe(u8, "1970-01-01T00:00:00Z");
    return std.fmt.allocPrint(
        allocator,
        "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z",
        .{ @as(u32, @intCast(civil.year)), civil.month, civil.day, hh, mm, ss },
    );
}

fn canonicalizeWorkspaceRoot(
    allocator: std.mem.Allocator,
    io: std.Io,
    workspace_root: []const u8,
) ![]u8 {
    const trimmed = std.mem.trim(u8, workspace_root, " \t\r\n");
    if (trimmed.len == 0) return error.FileNotFound;
    const canon_z = if (std.fs.path.isAbsolute(trimmed))
        try std.Io.Dir.realPathFileAbsoluteAlloc(io, trimmed, allocator)
    else
        try std.Io.Dir.cwd().realPathFileAlloc(io, trimmed, allocator);
    defer allocator.free(canon_z);
    return allocator.dupe(u8, canon_z);
}

fn readSmallFileAtPath(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    max_bytes: usize,
) ?[]u8 {
    const file = (if (std.fs.path.isAbsolute(path))
        std.Io.Dir.openFileAbsolute(io, path, .{})
    else
        std.Io.Dir.cwd().openFile(io, path, .{})) catch return null;
    defer file.close(io);

    const st = file.stat(io) catch return null;
    if (st.kind != .file or st.size > max_bytes) return null;
    const size: usize = @intCast(st.size);
    const buf = allocator.alloc(u8, size) catch return null;
    const n = file.readPositionalAll(io, buf, 0) catch {
        allocator.free(buf);
        return null;
    };
    if (n < size) {
        const shrunk = allocator.dupe(u8, buf[0..n]) catch {
            allocator.free(buf);
            return null;
        };
        allocator.free(buf);
        return shrunk;
    }
    return buf;
}

/// Reads `<workspace_root>/.git/HEAD` directly (also supporting git worktree
/// `.git` pointer files `gitdir: ...`) without spawning any shell subprocess.
/// Returns the active branch name (e.g. `"main"`, `"feat/x"`) or a 12-char
/// short commit SHA when HEAD is detached.
pub fn detectCurrentGitBranch(
    allocator: std.mem.Allocator,
    io: std.Io,
    workspace_root: []const u8,
) ?[]u8 {
    const trimmed_root = std.mem.trim(u8, workspace_root, " \t\r\n");
    if (trimmed_root.len == 0) return null;

    const direct_head_path = std.fs.path.join(allocator, &.{ trimmed_root, ".git", "HEAD" }) catch return null;
    defer allocator.free(direct_head_path);

    if (readSmallFileAtPath(allocator, io, direct_head_path, 4096)) |head_bytes| {
        defer allocator.free(head_bytes);
        return parseGitHeadBytes(allocator, head_bytes);
    }

    // Fallback: `.git` may be a worktree pointer file (`gitdir: <path>`).
    const dot_git_path = std.fs.path.join(allocator, &.{ trimmed_root, ".git" }) catch return null;
    defer allocator.free(dot_git_path);
    const dot_git_bytes = readSmallFileAtPath(allocator, io, dot_git_path, 4096) orelse return null;
    defer allocator.free(dot_git_bytes);

    const line = std.mem.trim(u8, dot_git_bytes, " \t\r\n");
    if (!std.mem.startsWith(u8, line, "gitdir:")) return null;
    const gitdir_raw = std.mem.trim(u8, line["gitdir:".len..], " \t\r\n");
    if (gitdir_raw.len == 0) return null;

    const worktree_head_path = if (std.fs.path.isAbsolute(gitdir_raw))
        std.fs.path.join(allocator, &.{ gitdir_raw, "HEAD" }) catch return null
    else
        std.fs.path.resolve(allocator, &.{ trimmed_root, gitdir_raw, "HEAD" }) catch return null;
    defer allocator.free(worktree_head_path);

    const wt_head_bytes = readSmallFileAtPath(allocator, io, worktree_head_path, 4096) orelse return null;
    defer allocator.free(wt_head_bytes);
    return parseGitHeadBytes(allocator, wt_head_bytes);
}

pub fn parseGitHeadBytes(allocator: std.mem.Allocator, raw_head: []const u8) ?[]u8 {
    const first_line_end = std.mem.indexOfAny(u8, raw_head, "\r\n") orelse raw_head.len;
    const trimmed = std.mem.trim(u8, raw_head[0..first_line_end], " \t\r\n");
    if (trimmed.len == 0) return null;

    if (std.mem.startsWith(u8, trimmed, "ref:")) {
        const ref_target = std.mem.trim(u8, trimmed["ref:".len..], " \t");
        if (ref_target.len == 0) return null;
        if (std.mem.startsWith(u8, ref_target, "refs/heads/")) {
            const branch = ref_target["refs/heads/".len..];
            if (branch.len == 0) return null;
            return allocator.dupe(u8, branch) catch null;
        }
        return allocator.dupe(u8, ref_target) catch null;
    }

    if (trimmed.len >= 7) {
        var all_hex = true;
        for (trimmed) |ch| {
            if (!std.ascii.isHex(ch)) {
                all_hex = false;
                break;
            }
        }
        if (all_hex) {
            return allocator.dupe(u8, trimmed[0..@min(trimmed.len, 12)]) catch null;
        }
    }
    return null;
}

/// Lexically normalizes a candidate relative path and rejects empty paths,
/// `.git` internals, NUL/control bytes, or any `..` traversal escaping root.
fn normalizeSafeRelativePath(allocator: std.mem.Allocator, raw_rel: []const u8) !?[]u8 {
    if (raw_rel.len == 0 or raw_rel.len > 512) return null;
    for (raw_rel) |ch| {
        if (ch < 0x20 or ch == 0x7f or ch == '\\') return null;
    }
    if (std.fs.path.isAbsolute(raw_rel)) return null;

    var parts = std.ArrayList([]const u8).empty;
    defer parts.deinit(allocator);

    var it = std.mem.splitScalar(u8, raw_rel, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
        if (std.mem.eql(u8, seg, "..")) {
            if (parts.items.len == 0) return null;
            _ = parts.pop();
            continue;
        }
        try parts.append(allocator, seg);
    }
    if (parts.items.len == 0) return null;
    if (std.mem.eql(u8, parts.items[0], ".git")) return null;

    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    for (parts.items, 0..) |seg, idx| {
        if (idx > 0) try out.writer.writeByte('/');
        try out.writer.writeAll(seg);
    }
    return try out.toOwnedSlice();
}

fn isStrictlyInsideCanonicalRoot(canon_root: []const u8, canon_target: []const u8) bool {
    const clean_root = if (canon_root.len > 1 and canon_root[canon_root.len - 1] == '/')
        canon_root[0 .. canon_root.len - 1]
    else
        canon_root;
    if (std.mem.eql(u8, clean_root, "/")) {
        return canon_target.len > 1 and canon_target[0] == '/';
    }
    if (!std.mem.startsWith(u8, canon_target, clean_root)) return false;
    if (canon_target.len <= clean_root.len or canon_target[clean_root.len] != '/') return false;
    const rel_tail = canon_target[clean_root.len + 1 ..];
    if (std.mem.eql(u8, rel_tail, ".git") or std.mem.startsWith(u8, rel_tail, ".git/")) return false;
    return true;
}

/// Computes the lowercase 64-byte SHA-256 hex digest of `rel_path` under
/// `canon_root`, returning `null` if the file does not exist, is not a regular
/// file, or resolves (via `..` or symlinks) outside `canon_root`.
pub fn hashWorkspaceFileWithCanonicalRoot(
    allocator: std.mem.Allocator,
    io: std.Io,
    canon_root: []const u8,
    rel_path: []const u8,
) !?[64]u8 {
    const normalized = (try normalizeSafeRelativePath(allocator, rel_path)) orelse return null;
    defer allocator.free(normalized);

    const joined = try std.fs.path.join(allocator, &.{ canon_root, normalized });
    defer allocator.free(joined);

    const canon_target_z = std.Io.Dir.realPathFileAbsoluteAlloc(io, joined, allocator) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer allocator.free(canon_target_z);

    if (!isStrictlyInsideCanonicalRoot(canon_root, canon_target_z)) return null;

    const file = std.Io.Dir.openFileAbsolute(io, canon_target_z, .{}) catch return null;
    defer file.close(io);

    const st = file.stat(io) catch return null;
    if (st.kind != .file or st.size > max_anchor_file_bytes) return null;

    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var offset: u64 = 0;
    var buf: [8192]u8 = undefined;
    while (true) {
        const n = file.readPositionalAll(io, &buf, offset) catch return null;
        if (n == 0) break;
        hasher.update(buf[0..n]);
        offset += n;
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

fn isKnownTopLevelFileName(token: []const u8) bool {
    const names = [_][]const u8{
        "Makefile",
        "Dockerfile",
        "justfile",
        "Justfile",
        "LICENSE",
        "Procfile",
        "Gemfile",
        "Rakefile",
        "Vagrantfile",
        "BUILD",
        "WORKSPACE",
    };
    for (names) |name| {
        if (std.mem.eql(u8, token, name)) return true;
    }
    return false;
}

fn looksLikeFilePathToken(token: []const u8) bool {
    if (token.len == 0 or token.len > 512) return false;
    if (std.mem.indexOf(u8, token, "://") != null) return false;
    if (std.mem.indexOfScalar(u8, token, '/') != null) {
        var has_alpha = false;
        for (token) |ch| {
            if (std.ascii.isAlphabetic(ch)) {
                has_alpha = true;
                break;
            }
        }
        return has_alpha;
    }
    if (isKnownTopLevelFileName(token)) return true;
    const dot = std.mem.lastIndexOfScalar(u8, token, '.') orelse return false;
    if (dot + 1 >= token.len) return false;
    const ext = token[dot + 1 ..];
    if (ext.len < 1 or ext.len > 12) return false;
    var ext_has_alpha = false;
    for (ext) |ch| {
        if (!std.ascii.isAlphanumeric(ch)) return false;
        if (std.ascii.isAlphabetic(ch)) ext_has_alpha = true;
    }
    return ext_has_alpha;
}

/// Strips markdown/JSON delimiters, `file://` scheme, `:line[:col]`, and `#L...`
/// fragments from a raw whitespace/delimiter token, and relativizes absolute
/// paths that sit under `workspace_root` or `canon_root`.
fn cleanCandidatePathSlice(
    raw_tok: []const u8,
    workspace_root: []const u8,
    canon_root: []const u8,
) ?[]const u8 {
    var s = std.mem.trim(u8, raw_tok, " \t\r\n\"'`()[]{}<>,;\\");
    if (s.len == 0) return null;
    if (std.mem.startsWith(u8, s, "file://")) {
        s = s["file://".len..];
    }
    if (std.mem.indexOf(u8, s, "://") != null) return null;

    // Strip `#L10-L20` fragment if present.
    if (std.mem.indexOfScalar(u8, s, '#')) |hash_pos| {
        if (hash_pos == 0) return null;
        s = s[0..hash_pos];
    }
    // Strip trailing punctuation like `.` or `:` or `,`.
    while (s.len > 0 and (s[s.len - 1] == '.' or s[s.len - 1] == ',' or s[s.len - 1] == ';' or s[s.len - 1] == ':')) {
        s = s[0 .. s.len - 1];
    }
    // Strip up to two `:digits` (`:line:col` or `:line`) suffixes.
    var stripped_colon: usize = 0;
    while (stripped_colon < 2) : (stripped_colon += 1) {
        const colon = std.mem.lastIndexOfScalar(u8, s, ':') orelse break;
        if (colon == 0 or colon + 1 >= s.len) break;
        var all_digits = true;
        for (s[colon + 1 ..]) |ch| {
            if (!std.ascii.isDigit(ch)) {
                all_digits = false;
                break;
            }
        }
        if (!all_digits) break;
        s = s[0..colon];
    }

    // Relativize absolute paths inside `canon_root` or `workspace_root`.
    for ([_][]const u8{ canon_root, std.mem.trim(u8, workspace_root, " \t\r\n") }) |root_prefix| {
        if (root_prefix.len == 0) continue;
        const clean_prefix = if (root_prefix.len > 1 and root_prefix[root_prefix.len - 1] == '/')
            root_prefix[0 .. root_prefix.len - 1]
        else
            root_prefix;
        if (std.mem.startsWith(u8, s, clean_prefix) and s.len > clean_prefix.len and s[clean_prefix.len] == '/') {
            s = s[clean_prefix.len + 1 ..];
            break;
        }
    }

    while (std.mem.startsWith(u8, s, "./")) {
        s = s[2..];
    }
    if (s.len == 0 or std.fs.path.isAbsolute(s)) return null;
    if (!looksLikeFilePathToken(s)) return null;
    return s;
}

fn isIdentifierStart(ch: u8) bool {
    return std.ascii.isAlphabetic(ch) or ch == '_';
}

fn isIdentifierContinue(ch: u8) bool {
    return std.ascii.isAlphanumeric(ch) or ch == '_';
}

fn isValidCodeSymbolToken(tok: []const u8) bool {
    if (tok.len < 3 or tok.len > 96) return false;
    // Skip internal Quipu QIDs (`q_msg_1`, `q_fact_2`, etc.).
    if (std.mem.startsWith(u8, tok, "q_")) return false;
    if (!isIdentifierStart(tok[0])) return false;

    var has_underscore = false;
    var has_dot_or_colon = false;
    var internal_upper = false;
    var upper_count: usize = 0;
    var lower_count: usize = 0;
    var prev_was_sep = false;

    for (tok, 0..) |ch, idx| {
        if (ch == '_') {
            has_underscore = true;
            prev_was_sep = false;
            continue;
        }
        if (ch == '.' or ch == ':') {
            if (idx == 0 or idx + 1 >= tok.len) return false;
            has_dot_or_colon = true;
            prev_was_sep = true;
            continue;
        }
        if (!isIdentifierContinue(ch)) return false;
        if (prev_was_sep and !isIdentifierStart(ch)) return false;
        prev_was_sep = false;
        if (std.ascii.isUpper(ch)) {
            upper_count += 1;
            if (idx > 0 and (std.ascii.isLower(tok[idx - 1]) or std.ascii.isDigit(tok[idx - 1]))) {
                internal_upper = true;
            }
        } else if (std.ascii.isLower(ch)) {
            lower_count += 1;
        }
    }

    if (has_underscore) return upper_count + lower_count >= 2;
    if (internal_upper) return true;
    if (upper_count >= 3 and lower_count == 0) return true; // SCREAMING_CONST / FFI macro
    if (has_dot_or_colon) {
        // Accept `Module.symbol` or `ns::symbol`, provided it does not look like a filename extension.
        if (std.mem.indexOf(u8, tok, "::") != null) return true;
        if (std.mem.indexOfScalar(u8, tok, '.')) |dot| {
            const rhs = tok[dot + 1 ..];
            if (rhs.len >= 4 and (internal_upper or upper_count > 0)) return true;
        }
    }
    return false;
}

fn appendUniqueSymbol(
    allocator: std.mem.Allocator,
    symbols: *std.ArrayList([]u8),
    seen: *std.StringHashMapUnmanaged(void),
    matched_paths: []const FileAnchor,
    candidate: []const u8,
) !void {
    if (symbols.items.len >= max_anchored_symbols) return;
    if (seen.contains(candidate)) return;
    for (matched_paths) |fa| {
        if (std.mem.eql(u8, fa.path, candidate) or std.mem.eql(u8, std.fs.path.basename(fa.path), candidate)) {
            return;
        }
    }
    const owned = try allocator.dupe(u8, candidate);
    errdefer allocator.free(owned);
    try seen.put(allocator, owned, {});
    try symbols.append(allocator, owned);
}

/// Scans `text` for relative (or workspace-local) file paths that actually
/// exist on disk under `workspace_root` (preventing `..` and symlink traversal
/// outside `workspace_root`), computes their SHA-256 hex digests, extracts
/// structural code symbol identifiers, and detects `gitBranch` from `.git/HEAD`.
pub fn extractArtifactAnchors(
    allocator: std.mem.Allocator,
    io: std.Io,
    workspace_root: []const u8,
    text: []const u8,
) !ArtifactAnchors {
    const git_branch = detectCurrentGitBranch(allocator, io, workspace_root);
    errdefer if (git_branch) |b| allocator.free(b);

    const canon_root_opt: ?[]u8 = canonicalizeWorkspaceRoot(allocator, io, workspace_root) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => null,
    };
    defer if (canon_root_opt) |cr| allocator.free(cr);

    var files = std.ArrayList(FileAnchor).empty;
    errdefer {
        for (files.items) |f| allocator.free(f.path);
        files.deinit(allocator);
    }
    var seen_files = std.StringHashMapUnmanaged(void).empty;
    defer seen_files.deinit(allocator);

    if (canon_root_opt) |canon_root| {
        var tok_it = std.mem.tokenizeAny(u8, text, " \t\r\n\"'`()[]{}<>,;=");
        while (tok_it.next()) |raw_tok| {
            if (files.items.len >= max_anchored_files) break;
            // Handle escaped quotes inside JSON tool payloads (`\"src/foo.zig\"` or `src\/foo.zig`).
            var unescaped_buf: [512]u8 = undefined;
            const candidate_input: []const u8 = if (std.mem.indexOfScalar(u8, raw_tok, '\\') != null and raw_tok.len <= unescaped_buf.len) blk: {
                var w: usize = 0;
                var idx: usize = 0;
                while (idx < raw_tok.len) : (idx += 1) {
                    if (raw_tok[idx] == '\\' and idx + 1 < raw_tok.len and (raw_tok[idx + 1] == '/' or raw_tok[idx + 1] == '"')) {
                        if (raw_tok[idx + 1] == '/') {
                            unescaped_buf[w] = '/';
                            w += 1;
                        }
                        idx += 1;
                        continue;
                    }
                    if (raw_tok[idx] != '\\') {
                        unescaped_buf[w] = raw_tok[idx];
                        w += 1;
                    }
                }
                break :blk unescaped_buf[0..w];
            } else raw_tok;

            const cleaned = cleanCandidatePathSlice(candidate_input, workspace_root, canon_root) orelse continue;
            const normalized = (try normalizeSafeRelativePath(allocator, cleaned)) orelse continue;
            if (seen_files.contains(normalized)) {
                allocator.free(normalized);
                continue;
            }
            const sha_opt = hashWorkspaceFileWithCanonicalRoot(allocator, io, canon_root, normalized) catch |err| {
                allocator.free(normalized);
                return err;
            };
            const sha = sha_opt orelse {
                allocator.free(normalized);
                continue;
            };
            errdefer allocator.free(normalized);
            try seen_files.put(allocator, normalized, {});
            try files.append(allocator, .{
                .path = normalized,
                .sha256 = sha,
            });
        }
    }

    std.mem.sort(FileAnchor, files.items, {}, struct {
        fn before(_: void, l: FileAnchor, r: FileAnchor) bool {
            return std.mem.order(u8, l.path, r.path) == .lt;
        }
    }.before);

    var symbols = std.ArrayList([]u8).empty;
    errdefer {
        for (symbols.items) |s| allocator.free(s);
        symbols.deinit(allocator);
    }
    var seen_syms = std.StringHashMapUnmanaged(void).empty;
    defer seen_syms.deinit(allocator);

    // 1. Backtick-enclosed identifiers (e.g. `` `mySymbol` `` or `` `fnName()` ``).
    {
        var pos: usize = 0;
        while (pos < text.len and symbols.items.len < max_anchored_symbols) {
            const open_bt = std.mem.indexOfScalarPos(u8, text, pos, '`') orelse break;
            const close_bt = std.mem.indexOfScalarPos(u8, text, open_bt + 1, '`') orelse break;
            const span = std.mem.trim(u8, text[open_bt + 1 .. close_bt], " \t()");
            pos = close_bt + 1;
            if (span.len >= 3 and span.len <= 96 and std.mem.indexOfAny(u8, span, " \t\r\n/") == null) {
                if (!std.mem.startsWith(u8, span, "q_") and isIdentifierStart(span[0])) {
                    var clean_ident = true;
                    for (span) |ch| {
                        if (!isIdentifierContinue(ch) and ch != '.' and ch != ':') {
                            clean_ident = false;
                            break;
                        }
                    }
                    if (clean_ident and !looksLikeFilePathToken(span)) {
                        try appendUniqueSymbol(allocator, &symbols, &seen_syms, files.items, span);
                    }
                }
            }
        }
    }

    // 2. Structural code symbol identifiers (`snake_case`, `camelCase`, `PascalCase`, `fnCall(`).
    {
        var i: usize = 0;
        while (i < text.len and symbols.items.len < max_anchored_symbols) {
            if (!isIdentifierStart(text[i])) {
                i += 1;
                continue;
            }
            const start = i;
            i += 1;
            while (i < text.len and (isIdentifierContinue(text[i]) or text[i] == '.' or text[i] == ':')) : (i += 1) {}
            var tok = text[start..i];
            while (tok.len > 0 and (tok[tok.len - 1] == '.' or tok[tok.len - 1] == ':')) {
                tok = tok[0 .. tok.len - 1];
            }
            if (tok.len < 3) continue;
            const followed_by_call_paren = i < text.len and text[i] == '(';
            if (isValidCodeSymbolToken(tok) or
                (followed_by_call_paren and !std.mem.startsWith(u8, tok, "q_") and std.mem.indexOfAny(u8, tok, ".:") == null))
            {
                if (!looksLikeFilePathToken(tok)) {
                    try appendUniqueSymbol(allocator, &symbols, &seen_syms, files.items, tok);
                }
            }
        }
    }

    return .{
        .files = try files.toOwnedSlice(allocator),
        .symbols = try symbols.toOwnedSlice(allocator),
        .git_branch = git_branch,
    };
}

fn collectAnchorableTextFromObject(
    allocator: std.mem.Allocator,
    object: *const ObjectMap,
    extra_text: ?[]const u8,
) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();

    for ([_][]const u8{
        "text",
        "quote",
        "baseText",
        "title",
        "triggerPattern",
        "verificationCheck",
        "toolName",
        "inputJson",
        "outputJson",
        "errorText",
        "value",
    }) |field| {
        if (jsonString(object.get(field))) |s| {
            if (s.len > 0) {
                if (out.written().len > 0) try out.writer.writeByte('\n');
                try out.writer.writeAll(s);
            }
        }
    }

    for ([_][]const u8{ "steps", "preconditions", "avoidanceNotes", "antecedentFactors" }) |arr_field| {
        if (object.get(arr_field)) |arr_val| {
            if (arr_val == .array) {
                for (arr_val.array.items) |elem| {
                    if (elem == .string and elem.string.len > 0) {
                        if (out.written().len > 0) try out.writer.writeByte('\n');
                        try out.writer.writeAll(elem.string);
                    }
                }
            }
        }
    }

    if (extra_text) |extra| {
        if (extra.len > 0) {
            if (out.written().len > 0) try out.writer.writeByte('\n');
            try out.writer.writeAll(extra);
        }
    }
    return out.toOwnedSlice();
}

/// Attaches `artifactAnchors: { files, symbols, gitBranch }` to `properties_json`
/// for `Fact`, `Procedure`, `Playbook`, `CausalRule`, and `ToolCall` nodes when
/// `workspace_root` is active and at least one existing workspace file or
/// `gitBranch` is detected. Returns `null` when no modification is needed.
pub fn attachAnchorsToPropertiesJson(
    allocator: std.mem.Allocator,
    io_opt: ?std.Io,
    workspace_root_opt: ?[]const u8,
    label: []const u8,
    properties_json: []const u8,
    extra_text: ?[]const u8,
) !?[]u8 {
    if (!isArtifactAnchoredLabel(label)) return null;
    const io = io_opt orelse return null;
    const workspace_root = std.mem.trim(u8, workspace_root_opt orelse return null, " \t\r\n");
    if (workspace_root.len == 0) return null;

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const parsed = std.json.parseFromSliceLeaky(Value, arena, properties_json, .{}) catch return null;
    var object = switch (parsed) {
        .object => |o| o,
        else => return null,
    };
    if (jsonBool(object.get("deleted")) == true) return null;
    if (object.get("artifactAnchors") != null) return null;

    const combined_text = try collectAnchorableTextFromObject(arena, &object, extra_text);
    const anchors = try extractArtifactAnchors(arena, io, workspace_root, combined_text);
    if (!anchors.hasAny()) return null;

    var anchors_json_writer: std.Io.Writer.Allocating = .init(arena);
    try std.json.Stringify.value(anchors, .{}, &anchors_json_writer.writer);
    const anchors_val = try std.json.parseFromSliceLeaky(Value, arena, anchors_json_writer.written(), .{});
    try object.put(arena, "artifactAnchors", anchors_val);

    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    try std.json.Stringify.value(Value{ .object = object }, .{}, &out.writer);
    return try out.toOwnedSlice();
}

fn hasLiveCurrentSingleValueConflict(
    arena: std.mem.Allocator,
    store: storage.Adapter,
    candidate_qid: []const u8,
    label: []const u8,
    props: *const ObjectMap,
) !bool {
    const slot_key = jsonString(props.get("slotKey")) orelse return false;
    if (slot_key.len == 0) return false;
    const agg_mode = jsonString(props.get("aggregationMode")) orelse "single_value";
    if (!std.mem.eql(u8, agg_mode, "single_value")) return false;

    const where = [_]storage.PropertyMatch{
        .{ .name = "slotKey", .value = slot_key },
        .{ .name = "state", .value = "current" },
    };
    var it = store.iterateNodes(arena, .{ .label = label, .where = &where });
    defer it.deinit();
    while (try it.next()) |other_qid| {
        if (std.mem.eql(u8, other_qid, candidate_qid)) continue;
        const other_node = (try store.getNode(arena, other_qid)) orelse continue;
        const other_val = std.json.parseFromSliceLeaky(Value, arena, other_node.properties_json, .{}) catch continue;
        const other_obj = switch (other_val) {
            .object => |o| o,
            else => continue,
        };
        if (jsonBool(other_obj.get("deleted")) == true) continue;
        if (!std.mem.eql(u8, jsonString(other_obj.get("state")) orelse "", "current")) continue;
        if (!std.mem.eql(u8, jsonString(other_obj.get("slotKey")) orelse "", slot_key)) continue;
        if (!std.mem.eql(u8, jsonString(other_obj.get("tenantId")) orelse "", jsonString(props.get("tenantId")) orelse "")) continue;
        if (!std.mem.eql(u8, jsonString(other_obj.get("userId")) orelse "", jsonString(props.get("userId")) orelse "")) continue;
        if (!std.mem.eql(u8, jsonString(other_obj.get("agentId")) orelse "", jsonString(props.get("agentId")) orelse "")) continue;
        if (!std.mem.eql(u8, jsonString(other_obj.get("projectId")) orelse "", jsonString(props.get("projectId")) orelse "")) continue;
        return true;
    }
    return false;
}

/// Reconciles `Fact`, `Procedure`, `Playbook`, and `CausalRule` nodes in `scope`
/// carrying `artifactAnchors` against the current files on disk under
/// `workspace_root`.
pub fn reconcileWorkspaceDrift(
    allocator: std.mem.Allocator,
    io: std.Io,
    store: storage.Adapter,
    scope: DriftScope,
    workspace_root: []const u8,
    drifted_at_iso: []const u8,
) !SyncResult {
    const canon_root = try canonicalizeWorkspaceRoot(allocator, io, workspace_root);
    defer allocator.free(canon_root);

    const current_branch = detectCurrentGitBranch(allocator, io, workspace_root);
    errdefer if (current_branch) |b| allocator.free(b);

    var drifted_qids = std.ArrayList([]u8).empty;
    errdefer {
        for (drifted_qids.items) |q| allocator.free(q);
        drifted_qids.deinit(allocator);
    }

    var scanned_nodes: usize = 0;
    var demoted_to_suspect: usize = 0;
    var restored_to_current: usize = 0;

    const labels = [_][]const u8{ "Fact", "Procedure", "Playbook", "CausalRule" };
    for (labels) |lbl| {
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        var qids = std.ArrayList([]u8).empty;
        {
            var it = store.iterateNodes(arena, .{ .label = lbl });
            defer it.deinit();
            while (try it.next()) |qid| {
                try qids.append(arena, try arena.dupe(u8, qid));
            }
        }

        for (qids.items) |qid| {
            const node = (try store.getNode(arena, qid)) orelse continue;
            const parsed = std.json.parseFromSliceLeaky(Value, arena, node.properties_json, .{}) catch continue;
            var props = switch (parsed) {
                .object => |o| o,
                else => continue,
            };
            if (jsonBool(props.get("deleted")) == true) continue;
            if (!scope.matchesObject(&props)) continue;

            const anchors_val = props.get("artifactAnchors") orelse continue;
            const anchors_obj = switch (anchors_val) {
                .object => |o| o,
                else => continue,
            };
            scanned_nodes += 1;

            const files_val = anchors_obj.get("files") orelse continue;
            if (files_val != .array or files_val.array.items.len == 0) continue;

            var drifted_files = std.ArrayList(Value).empty;
            var saw_deleted = false;
            var saw_modified = false;
            var checked_files: usize = 0;

            for (files_val.array.items) |f_val| {
                const f_obj = switch (f_val) {
                    .object => |o| o,
                    else => continue,
                };
                const rel_path = jsonString(f_obj.get("path")) orelse continue;
                const old_sha = jsonString(f_obj.get("sha256")) orelse continue;
                checked_files += 1;

                const disk_sha_opt = try hashWorkspaceFileWithCanonicalRoot(arena, io, canon_root, rel_path);
                if (disk_sha_opt) |new_sha| {
                    if (!std.ascii.eqlIgnoreCase(new_sha[0..], old_sha)) {
                        saw_modified = true;
                        try drifted_files.append(arena, .{ .string = rel_path });
                    }
                } else {
                    saw_deleted = true;
                    try drifted_files.append(arena, .{ .string = rel_path });
                }
            }
            if (checked_files == 0) continue;

            const state = jsonString(props.get("state")) orelse "current";
            if (drifted_files.items.len > 0) {
                try drifted_qids.append(allocator, try allocator.dupe(u8, node.qid));
                const reason: []const u8 = if (saw_deleted) "file_deleted" else "file_modified";
                if (std.mem.eql(u8, state, "current") or std.mem.eql(u8, state, "suspect")) {
                    const was_current = std.mem.eql(u8, state, "current");
                    const prev_reason = jsonString(props.get("driftReason")) orelse "";
                    const prev_count: usize = if (props.get("driftedFiles")) |df|
                        (if (df == .array) df.array.items.len else 0)
                    else
                        0;
                    if (was_current or !std.mem.eql(u8, prev_reason, reason) or prev_count != drifted_files.items.len) {
                        try props.put(arena, "state", .{ .string = "suspect" });
                        try props.put(arena, "verificationStatus", .{ .string = "needs_reverification" });
                        try props.put(arena, "driftReason", .{ .string = reason });
                        var arr = std.json.Array.init(arena);
                        try arr.appendSlice(drifted_files.items);
                        try props.put(arena, "driftedFiles", .{ .array = arr });
                        try props.put(arena, "driftedAt", .{ .string = drifted_at_iso });

                        var out: std.Io.Writer.Allocating = .init(arena);
                        try std.json.Stringify.value(Value{ .object = props }, .{}, &out.writer);
                        try store.putNode(.{
                            .qid = node.qid,
                            .label = node.label,
                            .properties_json = out.written(),
                        });
                        if (was_current) demoted_to_suspect += 1;
                    }
                }
            } else if (std.mem.eql(u8, state, "suspect")) {
                if (!try hasLiveCurrentSingleValueConflict(arena, store, node.qid, node.label, &props)) {
                    try props.put(arena, "state", .{ .string = "current" });
                    try props.put(arena, "verificationStatus", .{ .string = "verified" });
                    _ = props.orderedRemove("driftReason");
                    _ = props.orderedRemove("driftedFiles");
                    _ = props.orderedRemove("driftedAt");

                    var out: std.Io.Writer.Allocating = .init(arena);
                    try std.json.Stringify.value(Value{ .object = props }, .{}, &out.writer);
                    try store.putNode(.{
                        .qid = node.qid,
                        .label = node.label,
                        .properties_json = out.written(),
                    });
                    restored_to_current += 1;
                }
            }
        }
    }

    return .{
        .current_branch = current_branch,
        .scanned_nodes = scanned_nodes,
        .demoted_to_suspect = demoted_to_suspect,
        .restored_to_current = restored_to_current,
        .drifted_qids = try drifted_qids.toOwnedSlice(allocator),
    };
}

/// Evaluates retrieval & preflight hygiene penalties for a node's parsed
/// properties:
/// - `state == "suspect"` -> `0.55x` score multiplier.
/// - `current_branch` known and `artifactAnchors.gitBranch != current_branch`
///   with mismatched or missing on-disk file SHA -> `0.60x` score multiplier
///   and records `anchored_branch` so unmerged feature-branch claims are tagged.
pub fn evaluateNodeDriftOnObject(
    allocator: std.mem.Allocator,
    io_opt: ?std.Io,
    workspace_root_opt: ?[]const u8,
    current_branch_opt: ?[]const u8,
    state: []const u8,
    props: *const ObjectMap,
) !DriftEvaluation {
    var eval = DriftEvaluation{};
    errdefer eval.deinit(allocator);

    if (std.mem.eql(u8, state, "suspect")) {
        eval.is_suspect = true;
        eval.score_multiplier *= suspect_score_multiplier;
    }

    const current_branch = current_branch_opt orelse return eval;
    const io = io_opt orelse return eval;
    const ws_root = std.mem.trim(u8, workspace_root_opt orelse return eval, " \t\r\n");
    if (ws_root.len == 0 or current_branch.len == 0) return eval;

    const anchors_val = props.get("artifactAnchors") orelse return eval;
    const anchors_obj = switch (anchors_val) {
        .object => |o| o,
        else => return eval,
    };
    const anchored_branch = std.mem.trim(u8, jsonString(anchors_obj.get("gitBranch")) orelse return eval, " \t\r\n");
    if (anchored_branch.len == 0 or std.mem.eql(u8, anchored_branch, current_branch)) return eval;

    const files_val = anchors_obj.get("files") orelse return eval;
    if (files_val != .array or files_val.array.items.len == 0) return eval;

    const canon_root = canonicalizeWorkspaceRoot(allocator, io, ws_root) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return eval,
    };
    defer allocator.free(canon_root);

    var any_sha_mismatch = false;
    for (files_val.array.items) |f_val| {
        const f_obj = switch (f_val) {
            .object => |o| o,
            else => continue,
        };
        const rel_path = jsonString(f_obj.get("path")) orelse continue;
        const old_sha = jsonString(f_obj.get("sha256")) orelse continue;
        const disk_sha = try hashWorkspaceFileWithCanonicalRoot(allocator, io, canon_root, rel_path);
        if (disk_sha == null or !std.ascii.eqlIgnoreCase(disk_sha.?[0..], old_sha)) {
            any_sha_mismatch = true;
            break;
        }
    }

    if (any_sha_mismatch) {
        eval.branch_mismatch = true;
        eval.anchored_branch = try allocator.dupe(u8, anchored_branch);
        eval.score_multiplier *= branch_drift_score_multiplier;
    }
    return eval;
}

/// Formats the rendered prompt provenance prefix for a drifted / branch-isolated
/// memory item, or returns `null` when no drift tag applies.
pub fn formatPromptDriftPrefix(
    allocator: std.mem.Allocator,
    is_suspect: bool,
    anchored_branch: ?[]const u8,
    current_branch: ?[]const u8,
) !?[]u8 {
    if (!is_suspect and anchored_branch == null) return null;
    if (is_suspect and anchored_branch != null) {
        return try std.fmt.allocPrint(
            allocator,
            "[SUSPECT: world-state drift; branch={s} != {s}] ",
            .{ anchored_branch.?, current_branch orelse "current" },
        );
    }
    if (is_suspect) {
        return try allocator.dupe(u8, "[SUSPECT: world-state drift — needs reverification] ");
    }
    return try std.fmt.allocPrint(
        allocator,
        "[UNVERIFIED BRANCH: branch={s} != {s}] ",
        .{ anchored_branch.?, current_branch orelse "current" },
    );
}

fn jsonString(val: ?Value) ?[]const u8 {
    return switch (val orelse return null) {
        .string => |s| s,
        else => null,
    };
}

fn jsonBool(val: ?Value) ?bool {
    return switch (val orelse return null) {
        .bool => |b| b,
        else => null,
    };
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

fn writeTestFile(io: std.Io, dir_path: []const u8, rel_path: []const u8, content: []const u8) !void {
    const full = try std.fs.path.join(std.testing.allocator, &.{ dir_path, rel_path });
    defer std.testing.allocator.free(full);
    if (std.fs.path.dirname(full)) |parent| {
        try std.Io.Dir.cwd().createDirPath(io, parent);
    }
    const file = try std.Io.Dir.cwd().createFile(io, full, .{ .truncate = true });
    defer file.close(io);
    try file.writeStreamingAll(io, content);
}

fn deleteTestFile(io: std.Io, dir_path: []const u8, rel_path: []const u8) !void {
    const full = try std.fs.path.join(std.testing.allocator, &.{ dir_path, rel_path });
    defer std.testing.allocator.free(full);
    try std.Io.Dir.cwd().deleteFile(io, full);
}

test "world_drift: detectCurrentGitBranch parses symbolic refs, nested feature branches, detached HEADs, and worktree gitdir pointers" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const ws_root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/repo", .{tmp.sub_path[0..]});
    defer allocator.free(ws_root);

    try writeTestFile(io, ws_root, ".git/HEAD", "ref: refs/heads/main\n");
    {
        const br = detectCurrentGitBranch(allocator, io, ws_root).?;
        defer allocator.free(br);
        try std.testing.expectEqualStrings("main", br);
    }

    try writeTestFile(io, ws_root, ".git/HEAD", "ref: refs/heads/feat/world-drift\r\n");
    {
        const br = detectCurrentGitBranch(allocator, io, ws_root).?;
        defer allocator.free(br);
        try std.testing.expectEqualStrings("feat/world-drift", br);
    }

    try writeTestFile(io, ws_root, ".git/HEAD", "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678\n");
    {
        const br = detectCurrentGitBranch(allocator, io, ws_root).?;
        defer allocator.free(br);
        try std.testing.expectEqualStrings("a1b2c3d4e5f6", br);
    }

    // Worktree `.git` file pointing to external gitdir.
    const wt_root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/worktree_copy", .{tmp.sub_path[0..]});
    defer allocator.free(wt_root);
    const gitdir_meta = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/git_meta/worktrees/wt1", .{tmp.sub_path[0..]});
    defer allocator.free(gitdir_meta);
    try writeTestFile(io, gitdir_meta, "HEAD", "ref: refs/heads/feat/worktree-branch\n");
    try writeTestFile(io, wt_root, ".git", "gitdir: ../git_meta/worktrees/wt1\n");
    {
        const br = detectCurrentGitBranch(allocator, io, wt_root).?;
        defer allocator.free(br);
        try std.testing.expectEqualStrings("feat/worktree-branch", br);
    }
}

test "world_drift: extractArtifactAnchors hashes workspace files, blocks path traversal, and extracts code symbols" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path[0..]});
    defer allocator.free(base_dir);
    const ws_root = try std.fmt.allocPrint(allocator, "{s}/ws", .{base_dir});
    defer allocator.free(ws_root);

    try writeTestFile(io, base_dir, "outside_secret.txt", "do not hash outside workspace");
    try writeTestFile(io, ws_root, ".git/HEAD", "ref: refs/heads/main\n");
    try writeTestFile(io, ws_root, "src/auth_guard.zig", "pub fn verifyTokenHash() bool { return true; }\n");
    try writeTestFile(io, ws_root, "justfile", "test:\n\tzig build test\n");

    const sample_text =
        "In `src/auth_guard.zig:12` and ./justfile we call `verifyTokenHash` and check `LATTICE_VALUE_INT`, " ++
        "ignoring ../outside_secret.txt, ../../etc/passwd, .git/HEAD, and src/nonexistent.zig.";

    const anchors = try extractArtifactAnchors(allocator, io, ws_root, sample_text);
    defer anchors.deinit(allocator);

    try std.testing.expectEqualStrings("main", anchors.git_branch.?);
    try std.testing.expectEqual(@as(usize, 2), anchors.files.len);
    try std.testing.expectEqualStrings("justfile", anchors.files[0].path);
    try std.testing.expectEqualStrings("src/auth_guard.zig", anchors.files[1].path);

    // Verify exact SHA-256 of `src/auth_guard.zig`.
    var expected_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("pub fn verifyTokenHash() bool { return true; }\n", &expected_digest, .{});
    const expected_hex = std.fmt.bytesToHex(expected_digest, .lower);
    try std.testing.expectEqualStrings(expected_hex[0..], anchors.files[1].sha256[0..]);

    var saw_verify_fn = false;
    var saw_const = false;
    for (anchors.symbols) |sym| {
        if (std.mem.eql(u8, sym, "verifyTokenHash")) saw_verify_fn = true;
        if (std.mem.eql(u8, sym, "LATTICE_VALUE_INT")) saw_const = true;
    }
    try std.testing.expect(saw_verify_fn);
    try std.testing.expect(saw_const);
}

test "world_drift: reconcileWorkspaceDrift demotes modified and deleted Fact and CausalRule to suspect, restores on revert, and isolates feature branches" {
    const in_memory = @import("in_memory_storage.zig");
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const ws_root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/drift_repo", .{tmp.sub_path[0..]});
    defer allocator.free(ws_root);

    const v1_proxy = "pub const default_timeout_ms: u32 = 2500;\n";
    const v1_latch = "pub const latch_order = .catalog_before_wal;\n";
    try writeTestFile(io, ws_root, ".git/HEAD", "ref: refs/heads/feat/x\n");
    try writeTestFile(io, ws_root, "src/edge_proxy.zig", v1_proxy);
    try writeTestFile(io, ws_root, "src/compactor_latch.zig", v1_latch);

    var store_state = in_memory.InMemoryAdapter.init(allocator);
    defer store_state.deinit();
    const store = store_state.adapter();

    try store.putNode(.{
        .qid = "q_msg_1",
        .label = "Message",
        .properties_json = "{\"kind\":\"message\",\"role\":\"user\",\"content\":\"src/edge_proxy.zig sets default_timeout_ms to 2500\",\"projectId\":\"repo:drift\",\"deleted\":false}",
    });

    const raw_fact_props =
        "{\"kind\":\"fact\",\"slotKey\":\"project.proxy_timeout\",\"text\":\"src/edge_proxy.zig sets default_timeout_ms = 2500\"," ++
        "\"state\":\"current\",\"validFrom\":\"2026-03-01T00:00:00Z\",\"evidenceQid\":\"q_msg_1\",\"quote\":\"src/edge_proxy.zig\"," ++
        "\"projectId\":\"repo:drift\",\"deleted\":false}";
    const anchored_fact_props = (try attachAnchorsToPropertiesJson(allocator, io, ws_root, "Fact", raw_fact_props, null)).?;
    defer allocator.free(anchored_fact_props);
    try store.putNode(.{ .qid = "q_fact_1", .label = "Fact", .properties_json = anchored_fact_props });

    const raw_rule_props =
        "{\"kind\":\"causal_rule\",\"qtype\":\"causal_rule\",\"ruleKind\":\"invariant\",\"state\":\"current\"," ++
        "\"validFrom\":\"2026-03-01T00:00:00Z\",\"text\":\"src/compactor_latch.zig requires catalog_before_wal latch_order\"," ++
        "\"evidenceQids\":[\"q_msg_1\"],\"projectId\":\"repo:drift\",\"deleted\":false}";
    const anchored_rule_props = (try attachAnchorsToPropertiesJson(allocator, io, ws_root, "CausalRule", raw_rule_props, null)).?;
    defer allocator.free(anchored_rule_props);
    try store.putNode(.{ .qid = "q_rule_1", .label = "CausalRule", .properties_json = anchored_rule_props });

    // 1. Feature-branch isolation BEFORE sync: switch `.git/HEAD` to `main` and modify `src/edge_proxy.zig` to `main`'s version.
    try writeTestFile(io, ws_root, ".git/HEAD", "ref: refs/heads/main\n");
    try writeTestFile(io, ws_root, "src/edge_proxy.zig", "pub const default_timeout_ms: u32 = 5000;\n");

    {
        var parsed_fact = try std.json.parseFromSlice(Value, allocator, anchored_fact_props, .{});
        defer parsed_fact.deinit();
        const eval = try evaluateNodeDriftOnObject(
            allocator,
            io,
            ws_root,
            "main",
            "current",
            &parsed_fact.value.object,
        );
        defer eval.deinit(allocator);
        try std.testing.expect(eval.branch_mismatch);
        try std.testing.expectEqualStrings("feat/x", eval.anchored_branch.?);
        try std.testing.expectApproxEqAbs(branch_drift_score_multiplier, eval.score_multiplier, 0.0001);
    }

    // 2. Delete `src/compactor_latch.zig` and run `reconcileWorkspaceDrift`: both Fact (modified) and CausalRule (deleted) demote to `suspect`.
    try deleteTestFile(io, ws_root, "src/compactor_latch.zig");
    {
        const sync1 = try reconcileWorkspaceDrift(
            allocator,
            io,
            store,
            .{ .project_id = "repo:drift" },
            ws_root,
            "2026-03-02T00:00:00Z",
        );
        defer sync1.deinit(allocator);
        try std.testing.expectEqualStrings("main", sync1.current_branch.?);
        try std.testing.expectEqual(@as(usize, 2), sync1.scanned_nodes);
        try std.testing.expectEqual(@as(usize, 2), sync1.demoted_to_suspect);
        try std.testing.expectEqual(@as(usize, 0), sync1.restored_to_current);
        try std.testing.expectEqual(@as(usize, 2), sync1.drifted_qids.len);
    }

    // Verify `store.verify()` passes cleanly when derived nodes carry `state: "suspect"`.
    {
        const issues = try store.verify(allocator);
        defer allocator.free(issues);
        try std.testing.expectEqual(@as(usize, 0), issues.len);
    }

    {
        const fact_after = (try store.getNode(allocator, "q_fact_1")).?;
        defer store.freeNode(allocator, fact_after);
        try std.testing.expect(std.mem.indexOf(u8, fact_after.properties_json, "\"state\":\"suspect\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, fact_after.properties_json, "\"verificationStatus\":\"needs_reverification\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, fact_after.properties_json, "\"driftReason\":\"file_modified\"") != null);

        const rule_after = (try store.getNode(allocator, "q_rule_1")).?;
        defer store.freeNode(allocator, rule_after);
        try std.testing.expect(std.mem.indexOf(u8, rule_after.properties_json, "\"state\":\"suspect\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, rule_after.properties_json, "\"driftReason\":\"file_deleted\"") != null);
    }

    // 3. Revert both files back to their anchored contents and verify restoration to `state: "current"`.
    try writeTestFile(io, ws_root, "src/edge_proxy.zig", v1_proxy);
    try writeTestFile(io, ws_root, "src/compactor_latch.zig", v1_latch);
    {
        const sync2 = try reconcileWorkspaceDrift(
            allocator,
            io,
            store,
            .{ .project_id = "repo:drift" },
            ws_root,
            "2026-03-03T00:00:00Z",
        );
        defer sync2.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 2), sync2.scanned_nodes);
        try std.testing.expectEqual(@as(usize, 0), sync2.demoted_to_suspect);
        try std.testing.expectEqual(@as(usize, 2), sync2.restored_to_current);
        try std.testing.expectEqual(@as(usize, 0), sync2.drifted_qids.len);
    }

    {
        const fact_restored = (try store.getNode(allocator, "q_fact_1")).?;
        defer store.freeNode(allocator, fact_restored);
        try std.testing.expect(std.mem.indexOf(u8, fact_restored.properties_json, "\"state\":\"current\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, fact_restored.properties_json, "\"driftReason\"") == null);
    }
}

test "world_drift: runtime memory.remember anchors artifacts, memory.world.sync indexes and reconciles, and retrieve/preflight down-weight suspect and feat/x branch drift" {
    const build_options = @import("build_options");
    const in_memory = @import("in_memory_storage.zig");
    const lattice_storage = if (build_options.enable_lattice) @import("lattice_storage.zig") else struct {};
    const protocol = @import("protocol.zig");
    const runtime_mod = @import("runtime.zig");
    const schema = @import("schema.zig");

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const ws_root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/runtime_ws", .{tmp.sub_path[0..]});
    defer allocator.free(ws_root);

    const feat_router = "pub fn selectBackendPool() []const u8 { return \"canary_v2\"; }\n";
    const orig_justfile = "test:\n\tzig build test\n";
    try writeTestFile(io, ws_root, ".git/HEAD", "ref: refs/heads/feat/x\n");
    try writeTestFile(io, ws_root, "src/router.zig", feat_router);
    try writeTestFile(io, ws_root, "justfile", orig_justfile);

    var mem_store = in_memory.InMemoryAdapter.init(allocator);
    defer mem_store.deinit();
    try std.testing.expectError(error.Unsupported, mem_store.adapter().indexDirectory(allocator, ws_root, .{}));

    var lattice_db_path: ?[]u8 = null;
    defer if (lattice_db_path) |p| allocator.free(p);
    var lattice_state: if (build_options.enable_lattice) ?lattice_storage.LatticeAdapter else void = if (build_options.enable_lattice) null else {};
    defer if (comptime build_options.enable_lattice) {
        if (lattice_state) |*ls| ls.deinit();
    };

    const store: storage.Adapter = if (comptime build_options.enable_lattice) blk: {
        const db_p = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/drift_rt.lattice", .{tmp.sub_path[0..]});
        lattice_db_path = db_p;
        lattice_state = try lattice_storage.LatticeAdapter.open(allocator, db_p, .{ .io = io });
        break :blk lattice_state.?.adapter();
    } else mem_store.adapter();

    try schema.ensure(allocator, store);
    var rt = runtime_mod.Runtime.initWithOptions(store, protocol.Health.default(), .{
        .io = io,
        .workspace_root = ws_root,
    });
    defer rt.deinit();

    // 1. Store memory + ToolCall while on `feat/x`: verify `Procedure` and `ToolCall` get `artifactAnchors`.
    const rem_feat_req = try std.fmt.allocPrint(
        allocator,
        "{{\"jsonrpc\":\"2.0\",\"id\":\"r_feat\",\"method\":\"memory.remember\",\"params\":{{" ++
            "\"sessionId\":\"s_feat\",\"scope\":{{\"projectId\":\"repo:rt_drift\"}}," ++
            "\"messages\":[{{\"role\":\"user\",\"content\":\"Run just test via justfile after editing src/router.zig selectBackendPool.\"}}]," ++
            "\"toolCalls\":[{{\"toolName\":\"edit_file\",\"inputJson\":\"{{\\\"path\\\":\\\"src/router.zig\\\"}}\",\"status\":\"success\"}}]" ++
            "}}}}",
        .{},
    );
    defer allocator.free(rem_feat_req);
    const rem_feat_resp = try rt.dispatch(allocator, rem_feat_req);
    defer allocator.free(rem_feat_resp);

    // Verify `ToolCall` and `Procedure` carry `artifactAnchors` with `gitBranch: "feat/x"`.
    {
        var tool_it = store.iterateNodes(allocator, .{ .label = "ToolCall" });
        defer tool_it.deinit();
        const tool_qid = (try tool_it.next()).?;
        const tool_node = (try store.getNode(allocator, tool_qid)).?;
        defer store.freeNode(allocator, tool_node);
        try std.testing.expect(std.mem.indexOf(u8, tool_node.properties_json, "\"artifactAnchors\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, tool_node.properties_json, "\"src/router.zig\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, tool_node.properties_json, "\"gitBranch\":\"feat/x\"") != null);
    }

    // Insert a feature-branch `Fact` anchored on `feat/x` (`src/router.zig`), then switch workspace to `main`
    // with `main`'s version of `src/router.zig` and insert `main`'s settled `Fact` (`multi_value` so both coexist).
    const feat_fact_raw =
        "{\"kind\":\"fact\",\"slotKey\":\"project.router_pool\",\"aggregationMode\":\"multi_value\"," ++
        "\"text\":\"Router pool in src/router.zig selects canary_v2 pool\",\"value\":\"canary_v2\"," ++
        "\"state\":\"current\",\"validFrom\":\"2026-04-01T10:00:00Z\",\"evidenceQid\":\"q_msg_3\",\"quote\":\"src/router.zig\"," ++
        "\"projectId\":\"repo:rt_drift\",\"deleted\":false}";
    const feat_fact_anchored = (try attachAnchorsToPropertiesJson(allocator, io, ws_root, "Fact", feat_fact_raw, null)).?;
    defer allocator.free(feat_fact_anchored);
    try store.putNode(.{ .qid = "q_fact_feat", .label = "Fact", .properties_json = feat_fact_anchored });
    try store.putEdge(.{ .qid = "q_e_ff", .from_qid = "q_fact_feat", .to_qid = "q_msg_3", .edge_type = "EVIDENCED_BY", .properties_json = "{}" });

    // Switch workspace `.git/HEAD` to `main` and update `src/router.zig` to `main`'s content!
    try writeTestFile(io, ws_root, ".git/HEAD", "ref: refs/heads/main\n");
    try writeTestFile(io, ws_root, "src/router.zig", "pub fn selectBackendPool() []const u8 { return \"stable_v1\"; }\n");

    const main_fact_raw =
        "{\"kind\":\"fact\",\"slotKey\":\"project.router_pool\",\"aggregationMode\":\"multi_value\"," ++
        "\"text\":\"Router pool in src/router.zig selects stable_v1 pool\",\"value\":\"stable_v1\"," ++
        "\"state\":\"current\",\"validFrom\":\"2026-04-01T09:00:00Z\",\"evidenceQid\":\"q_msg_3\",\"quote\":\"src/router.zig\"," ++
        "\"projectId\":\"repo:rt_drift\",\"deleted\":false}";
    const main_fact_anchored = (try attachAnchorsToPropertiesJson(allocator, io, ws_root, "Fact", main_fact_raw, null)).?;
    defer allocator.free(main_fact_anchored);
    try store.putNode(.{ .qid = "q_fact_main", .label = "Fact", .properties_json = main_fact_anchored });
    try store.putEdge(.{ .qid = "q_e_fm", .from_qid = "q_fact_main", .to_qid = "q_msg_3", .edge_type = "EVIDENCED_BY", .properties_json = "{}" });

    // 2. BEFORE `memory.world.sync`, retrieve on `main`: `q_fact_feat` (`feat/x` != `main` + mismatched SHA)
    //    must be down-weighted by 0.60x behind `q_fact_main`, tagged with branch provenance, and emit `suspect_world_drift`!
    {
        const ret_before = try rt.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"ret_branch\",\"method\":\"memory.retrieve\",\"params\":{" ++
                "\"query\":\"Router pool in src/router.zig selects pool\",\"mode\":\"fts\"," ++
                "\"scope\":{\"projectId\":\"repo:rt_drift\"},\"needs\":[\"current_facts\"]," ++
                "\"options\":{\"includeDebug\":true}}}",
        );
        defer allocator.free(ret_before);
        var parsed = try std.json.parseFromSlice(Value, allocator, ret_before, .{});
        defer parsed.deinit();
        const res = parsed.value.object.get("result").?.object;
        const items = res.get("items").?.array.items;
        try std.testing.expect(items.len >= 2);
        try std.testing.expectEqualStrings("q_fact_main", items[0].object.get("qid").?.string);
        try std.testing.expectEqualStrings("q_fact_feat", items[1].object.get("qid").?.string);
        const main_score = switch (items[0].object.get("score").?) {
            .float => |f| f,
            .integer => |i| @as(f64, @floatFromInt(i)),
            else => 0.0,
        };
        const feat_score = switch (items[1].object.get("score").?) {
            .float => |f| f,
            .integer => |i| @as(f64, @floatFromInt(i)),
            else => 0.0,
        };
        try std.testing.expect(feat_score < main_score * 0.70);
        const prompt_txt = res.get("prompt").?.string;
        try std.testing.expect(std.mem.indexOf(u8, prompt_txt, "branch=feat/x != main") != null);
        try std.testing.expect(std.mem.indexOf(u8, ret_before, "\"suspect_world_drift\"") != null);
        const trace_warnings = res.get("trace").?.object.get("warnings").?.array.items;
        var saw_trace_warn = false;
        for (trace_warnings) |tw| {
            if (tw == .string and std.mem.eql(u8, tw.string, "suspect_world_drift")) saw_trace_warn = true;
        }
        try std.testing.expect(saw_trace_warn);
    }

    // 3. Run `memory.world.sync` with `indexDirectory: true` and deleted `justfile`:
    //    `q_fact_feat` (modified `src/router.zig`) and extracted `Procedure` (deleted `justfile`) demote to `suspect`!
    try deleteTestFile(io, ws_root, "justfile");
    {
        const sync_resp = try rt.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"sync1\",\"method\":\"memory.world.sync\",\"params\":{" ++
                "\"scope\":{\"projectId\":\"repo:rt_drift\"},\"indexDirectory\":true}}",
        );
        defer allocator.free(sync_resp);
        var parsed_sync = try std.json.parseFromSlice(Value, allocator, sync_resp, .{});
        defer parsed_sync.deinit();
        const sres = parsed_sync.value.object.get("result").?.object;
        try std.testing.expectEqualStrings("main", sres.get("currentBranch").?.string);
        try std.testing.expect(sres.get("demotedToSuspect").?.integer >= 2);
        if (comptime build_options.enable_lattice) {
            const istats = sres.get("indexStats").?.object;
            try std.testing.expect(istats.get("filesScanned").?.integer >= 1);
        }
    }

    // Verify all Quipu invariants (`system.verify`) hold after world sync + directory indexing!
    {
        const ver_resp = try rt.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"ver1\",\"method\":\"system.verify\",\"params\":{}}",
        );
        defer allocator.free(ver_resp);
        try std.testing.expect(std.mem.indexOf(u8, ver_resp, "\"status\":\"ok\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, ver_resp, "\"issueCount\":0") != null);
    }

    // 4. Partial revert (`justfile` restored while `src/router.zig` remains modified) keeps multi-file nodes `suspect`;
    //    reverting `src/router.zig` as well restores all drifted nodes back to `current`!
    try writeTestFile(io, ws_root, "justfile", orig_justfile);
    {
        const sync_partial = try rt.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"sync_partial\",\"method\":\"memory.world.sync\",\"params\":{" ++
                "\"scope\":{\"projectId\":\"repo:rt_drift\"}}}",
        );
        defer allocator.free(sync_partial);
        var parsed_partial = try std.json.parseFromSlice(Value, allocator, sync_partial, .{});
        defer parsed_partial.deinit();
        const pres = parsed_partial.value.object.get("result").?.object;
        try std.testing.expectEqual(@as(i64, 0), pres.get("restoredToCurrent").?.integer);
    }

    // Also verify `memory.preflight` tags suspect `CausalRule` landmines with world-state drift provenance!
    try store.putNode(.{
        .qid = "q_rule_drift_pf",
        .label = "CausalRule",
        .properties_json = "{\"kind\":\"causal_rule\",\"qtype\":\"causal_rule\",\"ruleKind\":\"invariant\",\"state\":\"suspect\"," ++
            "\"validFrom\":\"2026-04-01T00:00:00Z\",\"antecedentFactors\":[\"selectbackendpool\"],\"outcome\":\"panic\"," ++
            "\"text\":\"Calling selectBackendPool without pool lock panics\",\"searchText\":\"selectBackendPool pool lock panic\"," ++
            "\"evidenceQids\":[\"q_msg_3\"],\"projectId\":\"repo:rt_drift\",\"deleted\":false}",
    });
    try store.putEdge(.{ .qid = "q_e_rpf", .from_qid = "q_rule_drift_pf", .to_qid = "q_msg_3", .edge_type = "EVIDENCED_BY", .properties_json = "{}" });
    {
        const pf_resp = try rt.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"pf_drift\",\"method\":\"memory.preflight\",\"params\":{" ++
                "\"scope\":{\"projectId\":\"repo:rt_drift\"},\"intent\":\"refactor selectBackendPool in router\"," ++
                "\"filePaths\":[\"src/router.zig\"]}}",
        );
        defer allocator.free(pf_resp);
        try std.testing.expect(std.mem.indexOf(u8, pf_resp, "SUSPECT: world-state drift") != null);
    }

    try writeTestFile(io, ws_root, "src/router.zig", feat_router);
    {
        const sync_restore = try rt.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"sync2\",\"method\":\"memory.world.sync\",\"params\":{" ++
                "\"scope\":{\"projectId\":\"repo:rt_drift\"}}}",
        );
        defer allocator.free(sync_restore);
        var parsed_restore = try std.json.parseFromSlice(Value, allocator, sync_restore, .{});
        defer parsed_restore.deinit();
        const rres = parsed_restore.value.object.get("result").?.object;
        try std.testing.expect(rres.get("restoredToCurrent").?.integer >= 2);
    }
}
