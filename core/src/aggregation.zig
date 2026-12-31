//! Pillar C: Exhaustive Set Aggregation via Native LatticeDB Properties & Cypher.
//!
//! Promotes typed scalar properties (`eventStartMs`, `eventEndMs`, `numericValue`,
//! `numericUnit`, `predicateKey`, `speakerRole`) onto LatticeDB nodes, queries
//! live scoped memories exhaustively without prompt-window truncation (using
//! native LPR1 packed Cypher on `LatticeAdapter` and falling back seamlessly to
//! `iterateNodes` on `InMemoryAdapter`), deduplicates `Fact`/`MemoryCard`/`Message`
//! records sharing the same `evidenceQid` or `(sessionId, slotKey, numericValue)`,
//! separates sums strictly by unit (`unitBreakdown`), and renders verified
//! `<exhaustive_aggregation>` prompt sections for `thinkingMode: "aggregative"`.
const std = @import("std");
const storage = @import("storage.zig");
const temporal = @import("temporal.zig");

const Value = std.json.Value;
const ObjectMap = std.json.ObjectMap;

pub const default_prompt_max_rows: usize = 40;

pub const ExtractedQuantity = struct {
    value: f64,
    unit: ?[]const u8 = null,
};

pub const TypedNodeProperties = struct {
    event_start_ms: ?i64 = null,
    event_end_ms: ?i64 = null,
    numeric_value: ?f64 = null,
    numeric_unit: ?[]u8 = null,
    predicate_key: ?[]u8 = null,
    speaker_role: ?[]u8 = null,

    pub fn deinit(self: TypedNodeProperties, allocator: std.mem.Allocator) void {
        if (self.numeric_unit) |u| allocator.free(u);
        if (self.predicate_key) |p| allocator.free(p);
        if (self.speaker_role) |r| allocator.free(r);
    }
};

pub const AggregateScope = struct {
    tenant_id: ?[]const u8 = null,
    user_id: ?[]const u8 = null,
    agent_id: ?[]const u8 = null,
    project_id: ?[]const u8 = null,

    pub fn matchesObject(self: AggregateScope, props: *const ObjectMap) bool {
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

pub const EventWindow = struct {
    start: ?[]const u8 = null,
    end: ?[]const u8 = null,

    pub fn active(self: EventWindow) bool {
        return self.start != null or self.end != null;
    }
};

pub const AggregateOptions = struct {
    store: storage.Adapter,
    scope: AggregateScope = .{},
    query: []const u8 = "",
    valid_at: ?[]const u8 = null,
    event_window: EventWindow = .{},
    predicate_filter: ?[]const u8 = null,
    label_filter: ?[]const u8 = null,
    group_by: ?[]const u8 = null,
};

pub const UnitBucket = struct {
    unit: []u8,
    count: usize,
    sum: f64,
    avg: f64,
    min: f64,
    max: f64,
};

pub const GroupBucket = struct {
    key: []u8,
    count: usize,
    numericCount: usize,
    numericSum: f64,
};

pub const AggregateRow = struct {
    qid: []u8,
    sessionId: ?[]u8 = null,
    date: ?[]u8 = null,
    label: []u8,
    value: ?[]u8 = null,
    numericValue: ?f64 = null,
    unit: ?[]u8 = null,
    snippet: []u8,

    pub fn deinit(self: AggregateRow, allocator: std.mem.Allocator) void {
        allocator.free(self.qid);
        if (self.sessionId) |s| allocator.free(s);
        if (self.date) |d| allocator.free(d);
        allocator.free(self.label);
        if (self.value) |v| allocator.free(v);
        if (self.unit) |u| allocator.free(u);
        allocator.free(self.snippet);
    }
};

pub const AggregateResult = struct {
    query: []u8,
    matchedCount: usize = 0,
    sessionCount: usize = 0,
    numericCount: usize = 0,
    numericSum: f64 = 0.0,
    numericAvg: ?f64 = null,
    numericMin: ?f64 = null,
    numericMax: ?f64 = null,
    unitBreakdown: []UnitBucket = &.{},
    groups: []GroupBucket = &.{},
    rows: []AggregateRow = &.{},
    usedNativeCypher: bool = false,

    pub fn deinit(self: AggregateResult, allocator: std.mem.Allocator) void {
        allocator.free(self.query);
        for (self.unitBreakdown) |ub| allocator.free(ub.unit);
        if (self.unitBreakdown.len > 0) allocator.free(self.unitBreakdown);
        for (self.groups) |gb| allocator.free(gb.key);
        if (self.groups.len > 0) allocator.free(self.groups);
        for (self.rows) |row| row.deinit(allocator);
        if (self.rows.len > 0) allocator.free(self.rows);
    }

    pub fn jsonStringify(self: @This(), jw: anytype) !void {
        try jw.beginObject();
        try jw.objectField("query");
        try jw.write(self.query);
        try jw.objectField("matchedCount");
        try jw.write(self.matchedCount);
        try jw.objectField("sessionCount");
        try jw.write(self.sessionCount);
        try jw.objectField("numericCount");
        try jw.write(self.numericCount);
        try jw.objectField("numericSum");
        try jw.write(self.numericSum);
        try jw.objectField("numericAvg");
        try jw.write(self.numericAvg);
        try jw.objectField("numericMin");
        try jw.write(self.numericMin);
        try jw.objectField("numericMax");
        try jw.write(self.numericMax);
        try jw.objectField("unitBreakdown");
        try jw.write(self.unitBreakdown);
        if (self.groups.len > 0) {
            try jw.objectField("groups");
            try jw.write(self.groups);
        }
        try jw.objectField("rows");
        try jw.write(self.rows);
        try jw.objectField("usedNativeCypher");
        try jw.write(self.usedNativeCypher);
        try jw.endObject();
    }
};

/// Parses an ISO-8601 timestamp (`YYYY-MM-DD`, `YYYY-MM-DDTHH:MM:SS[.sss][Z|±HH:MM]`,
/// or `YYYY-MM`) into proleptic Gregorian UTC epoch milliseconds.
pub fn parseTimestampToEpochMs(raw: []const u8) ?i64 {
    const ts = std.mem.trim(u8, raw, " \t\r\n");
    if (ts.len < 7) return null;

    if (ts.len == 7 and ts[4] == '-') {
        for ([_]usize{ 0, 1, 2, 3, 5, 6 }) |idx| {
            if (!std.ascii.isDigit(ts[idx])) return null;
        }
        const year = std.fmt.parseInt(i32, ts[0..4], 10) catch return null;
        const month = std.fmt.parseInt(u8, ts[5..7], 10) catch return null;
        if (month < 1 or month > 12) return null;
        const days = temporal.daysFromCivil(.{ .year = year, .month = month, .day = 1 });
        return std.math.mul(i64, days, 86_400_000) catch null;
    }

    const civil = temporal.parseIsoDate(ts) catch return null;
    const base_ms = std.math.mul(i64, temporal.daysFromCivil(civil), 86_400_000) catch return null;
    if (ts.len == 10) return base_ms;

    if (ts[10] != 'T' and ts[10] != 't' and ts[10] != ' ') return base_ms;
    const rest = ts[11..];
    if (rest.len < 5 or rest[2] != ':') return null;
    const hh = std.fmt.parseInt(i64, rest[0..2], 10) catch return null;
    const mm = std.fmt.parseInt(i64, rest[3..5], 10) catch return null;
    if (hh < 0 or hh > 23 or mm < 0 or mm > 59) return null;

    var cursor: usize = 5;
    var ss: i64 = 0;
    if (cursor < rest.len and rest[cursor] == ':') {
        if (cursor + 3 > rest.len) return null;
        ss = std.fmt.parseInt(i64, rest[cursor + 1 .. cursor + 3], 10) catch return null;
        if (ss < 0 or ss > 60) return null;
        cursor += 3;
    }

    var frac_ms: i64 = 0;
    if (cursor < rest.len and (rest[cursor] == '.' or rest[cursor] == ',')) {
        cursor += 1;
        var scale: i64 = 100;
        var digits: usize = 0;
        while (cursor < rest.len and std.ascii.isDigit(rest[cursor])) : (cursor += 1) {
            if (scale > 0) {
                frac_ms += @as(i64, rest[cursor] - '0') * scale;
                scale = @divTrunc(scale, 10);
            }
            digits += 1;
        }
        if (digits == 0) return null;
    }

    var tz_offset_ms: i64 = 0;
    if (cursor < rest.len) {
        const tz = rest[cursor..];
        if (std.mem.eql(u8, tz, "Z") or std.mem.eql(u8, tz, "z")) {
            tz_offset_ms = 0;
        } else if ((tz[0] == '+' or tz[0] == '-') and (tz.len == 5 or tz.len == 6)) {
            const sign: i64 = if (tz[0] == '-') -1 else 1;
            const tz_hh = std.fmt.parseInt(i64, tz[1..3], 10) catch return null;
            const mm_start: usize = if (tz.len == 6 and tz[3] == ':') 4 else if (tz.len == 5) 3 else return null;
            const tz_mm = std.fmt.parseInt(i64, tz[mm_start .. mm_start + 2], 10) catch return null;
            if (tz_hh > 23 or tz_mm > 59) return null;
            tz_offset_ms = sign * ((tz_hh * 3600 + tz_mm * 60) * 1000);
        } else {
            return null;
        }
    }

    const time_ms = (hh * 3600 + mm * 60 + ss) * 1000 + frac_ms;
    return base_ms + time_ms - tz_offset_ms;
}

/// Canonicalizes common currency, duration, distance, mass, percentage, and
/// digital unit tokens to a stable lowercase unit identifier.
pub fn canonicalUnitName(raw: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n.,;:!?()[]{}");
    if (trimmed.len == 0) return null;
    if (std.mem.eql(u8, trimmed, "$") or std.ascii.eqlIgnoreCase(trimmed, "us$") or
        std.ascii.eqlIgnoreCase(trimmed, "usd") or
        std.ascii.eqlIgnoreCase(trimmed, "dollar") or std.ascii.eqlIgnoreCase(trimmed, "dollars"))
    {
        return "usd";
    }
    if (std.mem.eql(u8, trimmed, "€") or std.ascii.eqlIgnoreCase(trimmed, "eur") or
        std.ascii.eqlIgnoreCase(trimmed, "euro") or std.ascii.eqlIgnoreCase(trimmed, "euros"))
    {
        return "eur";
    }
    if (std.mem.eql(u8, trimmed, "£") or std.ascii.eqlIgnoreCase(trimmed, "gbp") or
        std.ascii.eqlIgnoreCase(trimmed, "pound") or std.ascii.eqlIgnoreCase(trimmed, "pounds"))
    {
        return "gbp";
    }
    if (std.mem.eql(u8, trimmed, "¥") or std.ascii.eqlIgnoreCase(trimmed, "jpy") or
        std.ascii.eqlIgnoreCase(trimmed, "yen"))
    {
        return "jpy";
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "cent") or std.ascii.eqlIgnoreCase(trimmed, "cents")) return "cents";

    if (std.ascii.eqlIgnoreCase(trimmed, "ms") or std.ascii.eqlIgnoreCase(trimmed, "msec") or
        std.ascii.eqlIgnoreCase(trimmed, "millisecond") or std.ascii.eqlIgnoreCase(trimmed, "milliseconds"))
    {
        return "ms";
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "us") or std.ascii.eqlIgnoreCase(trimmed, "usec") or
        std.ascii.eqlIgnoreCase(trimmed, "microsecond") or std.ascii.eqlIgnoreCase(trimmed, "microseconds"))
    {
        return "us";
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "ns") or
        std.ascii.eqlIgnoreCase(trimmed, "nanosecond") or std.ascii.eqlIgnoreCase(trimmed, "nanoseconds"))
    {
        return "ns";
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "s") or std.ascii.eqlIgnoreCase(trimmed, "sec") or
        std.ascii.eqlIgnoreCase(trimmed, "secs") or
        std.ascii.eqlIgnoreCase(trimmed, "second") or std.ascii.eqlIgnoreCase(trimmed, "seconds"))
    {
        return "seconds";
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "min") or std.ascii.eqlIgnoreCase(trimmed, "mins") or
        std.ascii.eqlIgnoreCase(trimmed, "minute") or std.ascii.eqlIgnoreCase(trimmed, "minutes"))
    {
        return "minutes";
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "h") or std.ascii.eqlIgnoreCase(trimmed, "hr") or
        std.ascii.eqlIgnoreCase(trimmed, "hrs") or
        std.ascii.eqlIgnoreCase(trimmed, "hour") or std.ascii.eqlIgnoreCase(trimmed, "hours"))
    {
        return "hours";
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "d") or
        std.ascii.eqlIgnoreCase(trimmed, "day") or std.ascii.eqlIgnoreCase(trimmed, "days"))
    {
        return "days";
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "wk") or std.ascii.eqlIgnoreCase(trimmed, "wks") or
        std.ascii.eqlIgnoreCase(trimmed, "week") or std.ascii.eqlIgnoreCase(trimmed, "weeks"))
    {
        return "weeks";
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "month") or std.ascii.eqlIgnoreCase(trimmed, "months")) return "months";
    if (std.ascii.eqlIgnoreCase(trimmed, "yr") or std.ascii.eqlIgnoreCase(trimmed, "yrs") or
        std.ascii.eqlIgnoreCase(trimmed, "year") or std.ascii.eqlIgnoreCase(trimmed, "years"))
    {
        return "years";
    }

    if (std.ascii.eqlIgnoreCase(trimmed, "km") or
        std.ascii.eqlIgnoreCase(trimmed, "kilometer") or std.ascii.eqlIgnoreCase(trimmed, "kilometers") or
        std.ascii.eqlIgnoreCase(trimmed, "kilometre") or std.ascii.eqlIgnoreCase(trimmed, "kilometres"))
    {
        return "km";
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "mi") or
        std.ascii.eqlIgnoreCase(trimmed, "mile") or std.ascii.eqlIgnoreCase(trimmed, "miles"))
    {
        return "miles";
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "m") or
        std.ascii.eqlIgnoreCase(trimmed, "meter") or std.ascii.eqlIgnoreCase(trimmed, "meters") or
        std.ascii.eqlIgnoreCase(trimmed, "metre") or std.ascii.eqlIgnoreCase(trimmed, "metres"))
    {
        return "meters";
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "cm")) return "cm";
    if (std.ascii.eqlIgnoreCase(trimmed, "mm")) return "mm";
    if (std.ascii.eqlIgnoreCase(trimmed, "ft") or std.ascii.eqlIgnoreCase(trimmed, "feet") or std.ascii.eqlIgnoreCase(trimmed, "foot")) return "ft";

    if (std.ascii.eqlIgnoreCase(trimmed, "kg") or
        std.ascii.eqlIgnoreCase(trimmed, "kilogram") or std.ascii.eqlIgnoreCase(trimmed, "kilograms"))
    {
        return "kg";
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "g") or
        std.ascii.eqlIgnoreCase(trimmed, "gram") or std.ascii.eqlIgnoreCase(trimmed, "grams"))
    {
        return "g";
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "mg")) return "mg";
    if (std.ascii.eqlIgnoreCase(trimmed, "lb") or std.ascii.eqlIgnoreCase(trimmed, "lbs")) return "lbs";
    if (std.ascii.eqlIgnoreCase(trimmed, "oz")) return "oz";
    if (std.ascii.eqlIgnoreCase(trimmed, "l") or std.ascii.eqlIgnoreCase(trimmed, "liter") or std.ascii.eqlIgnoreCase(trimmed, "liters")) return "liters";
    if (std.ascii.eqlIgnoreCase(trimmed, "ml")) return "ml";

    if (std.mem.eql(u8, trimmed, "%") or std.ascii.eqlIgnoreCase(trimmed, "pct") or
        std.ascii.eqlIgnoreCase(trimmed, "percent") or std.ascii.eqlIgnoreCase(trimmed, "percentage"))
    {
        return "percent";
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "kb") or std.ascii.eqlIgnoreCase(trimmed, "kib")) return "kb";
    if (std.ascii.eqlIgnoreCase(trimmed, "mb") or std.ascii.eqlIgnoreCase(trimmed, "mib")) return "mb";
    if (std.ascii.eqlIgnoreCase(trimmed, "gb") or std.ascii.eqlIgnoreCase(trimmed, "gib")) return "gb";
    if (std.ascii.eqlIgnoreCase(trimmed, "tb") or std.ascii.eqlIgnoreCase(trimmed, "tib")) return "tb";
    if (std.ascii.eqlIgnoreCase(trimmed, "bytes") or std.ascii.eqlIgnoreCase(trimmed, "byte")) return "bytes";
    if (std.ascii.eqlIgnoreCase(trimmed, "token") or std.ascii.eqlIgnoreCase(trimmed, "tokens")) return "tokens";
    if (std.ascii.eqlIgnoreCase(trimmed, "kcal") or std.ascii.eqlIgnoreCase(trimmed, "cal") or
        std.ascii.eqlIgnoreCase(trimmed, "calorie") or std.ascii.eqlIgnoreCase(trimmed, "calories"))
    {
        return "kcal";
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "pt") or std.ascii.eqlIgnoreCase(trimmed, "pts") or
        std.ascii.eqlIgnoreCase(trimmed, "point") or std.ascii.eqlIgnoreCase(trimmed, "points"))
    {
        return "points";
    }
    if (std.ascii.eqlIgnoreCase(trimmed, "page") or std.ascii.eqlIgnoreCase(trimmed, "pages")) return "pages";
    if (std.ascii.eqlIgnoreCase(trimmed, "commit") or std.ascii.eqlIgnoreCase(trimmed, "commits")) return "commits";
    if (std.ascii.eqlIgnoreCase(trimmed, "item") or std.ascii.eqlIgnoreCase(trimmed, "items")) return "items";
    if (std.ascii.eqlIgnoreCase(trimmed, "rps")) return "rps";
    if (std.ascii.eqlIgnoreCase(trimmed, "qps")) return "qps";
    return null;
}

pub fn normalizeUnitAlloc(allocator: std.mem.Allocator, raw: []const u8) !?[]u8 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return null;
    if (canonicalUnitName(trimmed)) |canon| {
        return try allocator.dupe(u8, canon);
    }
    const out = try allocator.alloc(u8, trimmed.len);
    for (trimmed, 0..) |ch, idx| out[idx] = std.ascii.toLower(ch);
    return out;
}

fn parseCleanNumberBytes(raw: []const u8) ?f64 {
    if (raw.len == 0 or raw.len > 48) return null;
    var clean_buf: [48]u8 = undefined;
    var w: usize = 0;
    var dot_count: usize = 0;
    var digit_count: usize = 0;
    for (raw, 0..) |ch, idx| {
        if (ch == ',') {
            // Thousands separator must sit between digits.
            if (idx == 0 or idx + 1 >= raw.len or !std.ascii.isDigit(raw[idx - 1]) or !std.ascii.isDigit(raw[idx + 1])) return null;
            continue;
        }
        if (ch == '+' or ch == '-') {
            if (idx != 0) return null;
            clean_buf[w] = ch;
            w += 1;
            continue;
        }
        if (ch == '.') {
            dot_count += 1;
            if (dot_count > 1) return null;
            clean_buf[w] = ch;
            w += 1;
            continue;
        }
        if (!std.ascii.isDigit(ch)) return null;
        digit_count += 1;
        clean_buf[w] = ch;
        w += 1;
    }
    if (digit_count == 0) return null;
    const val = std.fmt.parseFloat(f64, clean_buf[0..w]) catch return null;
    if (!std.math.isFinite(val)) return null;
    return val;
}

fn detectCurrencyPrefix(text: []const u8, pos: usize) ?struct { unit: []const u8, len: usize } {
    const rem = text[pos..];
    if (std.mem.startsWith(u8, rem, "$")) return .{ .unit = "usd", .len = 1 };
    if (std.mem.startsWith(u8, rem, "€")) return .{ .unit = "eur", .len = "€".len };
    if (std.mem.startsWith(u8, rem, "£")) return .{ .unit = "gbp", .len = "£".len };
    if (std.mem.startsWith(u8, rem, "¥")) return .{ .unit = "jpy", .len = "¥".len };
    if (rem.len >= 4 and (pos == 0 or !std.ascii.isAlphabetic(text[pos - 1]))) {
        const code = rem[0..3];
        if ((rem[3] == ' ' or std.ascii.isDigit(rem[3])) and
            (std.ascii.eqlIgnoreCase(code, "USD") or
                std.ascii.eqlIgnoreCase(code, "EUR") or
                std.ascii.eqlIgnoreCase(code, "GBP") or
                std.ascii.eqlIgnoreCase(code, "JPY")))
        {
            return .{ .unit = canonicalUnitName(code).?, .len = 3 };
        }
    }
    return null;
}

/// Extracts an unambiguous primary scalar numeric quantity (and optional
/// canonical unit) from `text_or_value`.
///
/// - Never extracts ISO dates (`2026-03-14`), times (`14:30:00`), versions
///   (`0.24.0`), hex literals (`0x4C50`), QIDs (`q_msg_12`), or bare 4-digit
///   years in prose.
/// - Returns `{ value, unit }` when `text_or_value` carries a single
///   unambiguous currency/unit-qualified number, or when `text_or_value` as a
///   whole is a pure standalone number. Returns `null` when multiple
///   unit-qualified quantities compete in free-form prose.
pub fn extractPrimaryQuantity(text_or_value: []const u8) ?ExtractedQuantity {
    const trimmed = std.mem.trim(u8, text_or_value, " \t\r\n");
    if (trimmed.len == 0) return null;

    // Fast path: whole string is a pure scalar number (e.g. `Fact.value = "42.5"`).
    if (parseCleanNumberBytes(trimmed)) |pure_val| {
        return .{ .value = pure_val, .unit = null };
    }

    var found_qualified: ?ExtractedQuantity = null;
    var qualified_count: usize = 0;

    var i: usize = 0;
    while (i < trimmed.len) {
        var prefix_unit: ?[]const u8 = null;
        if (detectCurrencyPrefix(trimmed, i)) |cp| {
            prefix_unit = cp.unit;
            i += cp.len;
            while (i < trimmed.len and trimmed[i] == ' ') : (i += 1) {}
        }

        const allow_sign = i < trimmed.len and (trimmed[i] == '-' or trimmed[i] == '+') and
            i + 1 < trimmed.len and std.ascii.isDigit(trimmed[i + 1]) and
            (i == 0 or trimmed[i - 1] == ' ' or trimmed[i - 1] == '=' or trimmed[i - 1] == '(' or prefix_unit != null);

        if (i >= trimmed.len or (!std.ascii.isDigit(trimmed[i]) and !allow_sign)) {
            i += 1;
            continue;
        }

        // Reject numbers glued to preceding identifier characters (`q_msg_12`, `v2`, `0x10`, `#FF00`).
        if (prefix_unit == null and i > 0) {
            const prev = trimmed[i - 1];
            if (std.ascii.isAlphabetic(prev) or prev == '_' or prev == '#' or prev == '/') {
                while (i < trimmed.len and (std.ascii.isAlphanumeric(trimmed[i]) or trimmed[i] == '.' or trimmed[i] == '_')) : (i += 1) {}
                continue;
            }
        }

        const num_start = i;
        if (allow_sign) i += 1;
        // Reject hex `0x...`.
        if (i + 1 < trimmed.len and trimmed[i] == '0' and (trimmed[i + 1] == 'x' or trimmed[i + 1] == 'X')) {
            i += 2;
            while (i < trimmed.len and std.ascii.isHex(trimmed[i])) : (i += 1) {}
            continue;
        }

        var dots: usize = 0;
        while (i < trimmed.len) {
            const ch = trimmed[i];
            if (std.ascii.isDigit(ch)) {
                i += 1;
            } else if (ch == ',' and i + 1 < trimmed.len and std.ascii.isDigit(trimmed[i + 1])) {
                i += 1;
            } else if (ch == '.' and i + 1 < trimmed.len and std.ascii.isDigit(trimmed[i + 1])) {
                dots += 1;
                i += 1;
            } else {
                break;
            }
        }
        const num_end = i;

        // Multi-dot sequences (`0.24.0`, IP addresses) are versions, never scalar quantities.
        if (dots > 1) continue;

        // Reject ISO dates/ranges (`2023-05-14`), slashes (`05/14`), or clock times (`14:30`).
        if (prefix_unit == null) {
            if (num_end < trimmed.len and (trimmed[num_end] == ':' or trimmed[num_end] == '/')) {
                while (i < trimmed.len and !std.ascii.isWhitespace(trimmed[i])) : (i += 1) {}
                continue;
            }
            if (num_end + 2 < trimmed.len and trimmed[num_end] == '-' and std.ascii.isDigit(trimmed[num_end + 1])) {
                while (i < trimmed.len and !std.ascii.isWhitespace(trimmed[i])) : (i += 1) {}
                continue;
            }
            if (num_start >= 2 and (trimmed[num_start - 1] == '-' or trimmed[num_start - 1] == ':' or trimmed[num_start - 1] == '/')) {
                if (std.ascii.isDigit(trimmed[num_start - 2])) continue;
            }
        }

        const parsed_num = parseCleanNumberBytes(trimmed[num_start..num_end]) orelse continue;

        // Check immediate suffix (`150ms`, `50%`, `5km`) or whitespace-separated unit (`5 km`, `42 dollars`).
        var suffix_unit: ?[]const u8 = null;
        if (i < trimmed.len and trimmed[i] == '%') {
            suffix_unit = "percent";
            i += 1;
        } else if (i < trimmed.len and std.ascii.isAlphabetic(trimmed[i])) {
            const u_start = i;
            while (i < trimmed.len and std.ascii.isAlphabetic(trimmed[i])) : (i += 1) {}
            suffix_unit = canonicalUnitName(trimmed[u_start..i]);
            if (suffix_unit == null) {
                // Glued to unknown identifier letters (e.g. `12th`, `3d_mesh`, `4k_video`): skip!
                continue;
            }
        } else {
            var look = i;
            while (look < trimmed.len and trimmed[look] == ' ') : (look += 1) {}
            if (look < trimmed.len) {
                if (trimmed[look] == '%') {
                    suffix_unit = "percent";
                    i = look + 1;
                } else if (trimmed[look] == '$') {
                    suffix_unit = "usd";
                    i = look + 1;
                } else if (std.ascii.isAlphabetic(trimmed[look])) {
                    var u_end = look;
                    while (u_end < trimmed.len and std.ascii.isAlphabetic(trimmed[u_end])) : (u_end += 1) {}
                    if (canonicalUnitName(trimmed[look..u_end])) |cu| {
                        // Guard against single-letter `"s"` / `"m"` / `"d"` / `"g"` / `"l"` / `"h"`
                        // when separated by a space (e.g. `"2 m"` is fine ONLY for multi-char `"meters"`/`"miles"`,
                        // whereas `"ran 3 miles"` has `"miles"` while `"item 3 is"` or `"step 2 a"` won't match;
                        // note `"m"`, `"s"`, `"d"`, `"g"`, `"l"`, `"h"` after a space could be an initial in prose like `"room 4 b"` vs `"room 4 g"`!).
                        const word_len = u_end - look;
                        if (word_len >= 2) {
                            suffix_unit = cu;
                            i = u_end;
                        }
                    }
                }
            }
        }

        const resolved_unit = prefix_unit orelse suffix_unit;
        if (resolved_unit != null) {
            qualified_count += 1;
            if (qualified_count == 1) {
                found_qualified = .{ .value = parsed_num, .unit = resolved_unit };
            } else {
                // Ambiguous: multiple unit/currency-qualified quantities in one text block.
                return null;
            }
        }
    }

    return found_qualified;
}

fn isContentQuantityLabel(label: []const u8) bool {
    return std.mem.eql(u8, label, "Fact") or
        std.mem.eql(u8, label, "Preference") or
        std.mem.eql(u8, label, "Procedure") or
        std.mem.eql(u8, label, "Assertion") or
        std.mem.eql(u8, label, "MemoryCard") or
        std.mem.eql(u8, label, "Message") or
        std.mem.eql(u8, label, "Chunk") or
        std.mem.eql(u8, label, "Observation") or
        std.mem.eql(u8, label, "Episode") or
        std.mem.eql(u8, label, "CausalRule");
}

/// Extracts typed scalar properties from a node's parsed JSON `ObjectMap` for
/// promotion onto native LatticeDB properties and fast aggregation.
pub fn extractTypedPropertiesFromObject(
    allocator: std.mem.Allocator,
    label: []const u8,
    object: ObjectMap,
) !TypedNodeProperties {
    var props = TypedNodeProperties{};
    errdefer props.deinit(allocator);

    if (jsonBool(object.get("deleted")) == true) return props;

    for ([_][]const u8{ "eventStart", "eventDate", "validFrom", "eventTime", "createdAt" }) |key| {
        if (jsonString(object.get(key))) |ts| {
            if (parseTimestampToEpochMs(ts)) |ms| {
                props.event_start_ms = ms;
                break;
            }
        }
    }

    for ([_][]const u8{ "eventEnd", "validTo" }) |key| {
        if (jsonString(object.get(key))) |ts| {
            if (parseTimestampToEpochMs(ts)) |ms| {
                props.event_end_ms = ms;
                break;
            }
        }
    }

    var explicit_unit: ?[]u8 = null;
    errdefer if (explicit_unit) |u| allocator.free(u);
    for ([_][]const u8{ "unit", "numericUnit" }) |ukey| {
        if (jsonString(object.get(ukey))) |u_raw| {
            explicit_unit = try normalizeUnitAlloc(allocator, u_raw);
            if (explicit_unit != null) break;
        }
    }

    if (jsonFloat(object.get("numericValue"))) |num| {
        props.numeric_value = num;
        props.numeric_unit = explicit_unit;
        explicit_unit = null;
    } else if (isContentQuantityLabel(label)) {
        var extracted: ?ExtractedQuantity = null;
        for ([_][]const u8{ "value", "statedText", "content", "text" }) |tkey| {
            if (jsonString(object.get(tkey))) |txt| {
                if (extractPrimaryQuantity(txt)) |eq| {
                    extracted = eq;
                    break;
                }
            }
        }
        if (extracted) |eq| {
            props.numeric_value = eq.value;
            if (explicit_unit != null) {
                props.numeric_unit = explicit_unit;
                explicit_unit = null;
            } else if (eq.unit) |u| {
                props.numeric_unit = try allocator.dupe(u8, u);
            }
        } else if (explicit_unit != null) {
            props.numeric_unit = explicit_unit;
            explicit_unit = null;
        }
    } else if (explicit_unit != null) {
        allocator.free(explicit_unit.?);
        explicit_unit = null;
    }

    for ([_][]const u8{ "slotKey", "predicate", "attribute" }) |pkey| {
        if (jsonString(object.get(pkey))) |pval| {
            const trimmed = std.mem.trim(u8, pval, " \t\r\n");
            if (trimmed.len > 0) {
                props.predicate_key = try allocator.dupe(u8, trimmed);
                break;
            }
        }
    }

    if (jsonString(object.get("role"))) |rval| {
        const trimmed = std.mem.trim(u8, rval, " \t\r\n");
        if (trimmed.len > 0) {
            props.speaker_role = try allocator.dupe(u8, trimmed);
        }
    }

    return props;
}

/// Structural detector for quantitative multi-event count, sum, total, average,
/// or exhaustive enumeration queries (used when `thinkingMode == .auto`).
pub fn isQuantitativeAggregationQuery(query: []const u8) bool {
    const trimmed = std.mem.trim(u8, query, " \t\r\n");
    if (trimmed.len < 6) return false;

    // Exclude pairwise temporal/comparative span questions (`how many days between X and Y`, `X or Y`).
    if (containsPhraseIgnoreCase(trimmed, " between ") and containsPhraseIgnoreCase(trimmed, " and ")) {
        return false;
    }
    if (containsPhraseIgnoreCase(trimmed, " days ago") or containsPhraseIgnoreCase(trimmed, " weeks ago")) {
        return false;
    }

    if (containsPhraseIgnoreCase(trimmed, "how many ")) return true;
    if (containsPhraseIgnoreCase(trimmed, "in total") or
        containsPhraseIgnoreCase(trimmed, "total number") or
        containsPhraseIgnoreCase(trimmed, "total count") or
        containsPhraseIgnoreCase(trimmed, "total amount") or
        containsPhraseIgnoreCase(trimmed, "total spend") or
        containsPhraseIgnoreCase(trimmed, "total cost") or
        containsPhraseIgnoreCase(trimmed, "total hours") or
        containsPhraseIgnoreCase(trimmed, "total time") or
        containsPhraseIgnoreCase(trimmed, "combined total") or
        containsPhraseIgnoreCase(trimmed, "sum of ") or
        containsPhraseIgnoreCase(trimmed, "cumulative ") or
        containsPhraseIgnoreCase(trimmed, "across all ") or
        containsPhraseIgnoreCase(trimmed, "over all ") or
        containsPhraseIgnoreCase(trimmed, "list all ") or
        containsPhraseIgnoreCase(trimmed, "enumerate all ") or
        containsPhraseIgnoreCase(trimmed, "count all "))
    {
        return true;
    }
    if ((containsPhraseIgnoreCase(trimmed, "how much ") or containsPhraseIgnoreCase(trimmed, "what is the total ")) and
        (containsPhraseIgnoreCase(trimmed, "total") or
            containsPhraseIgnoreCase(trimmed, "altogether") or
            containsPhraseIgnoreCase(trimmed, "combined") or
            containsPhraseIgnoreCase(trimmed, "so far") or
            containsPhraseIgnoreCase(trimmed, "across ") or
            containsPhraseIgnoreCase(trimmed, "all ")))
    {
        return true;
    }
    return false;
}

fn containsPhraseIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    return std.ascii.indexOfIgnoreCase(haystack, needle) != null;
}

const aggregatable_labels = [_][]const u8{
    "Fact",
    "Preference",
    "Procedure",
    "Assertion",
    "MemoryCard",
    "CausalRule",
    "Message",
    "Observation",
    "ToolCall",
};

fn isAggregatableLabel(label: []const u8) bool {
    for (aggregatable_labels) |known| {
        if (std.mem.eql(u8, label, known)) return true;
    }
    return false;
}

fn labelMatchesFilter(label: []const u8, filter_opt: ?[]const u8) bool {
    const raw = std.mem.trim(u8, filter_opt orelse return isAggregatableLabel(label), " \t\r\n");
    if (raw.len == 0) return isAggregatableLabel(label);
    var it = std.mem.tokenizeAny(u8, raw, ", |");
    while (it.next()) |part| {
        if (std.ascii.eqlIgnoreCase(label, part)) return true;
    }
    return false;
}

fn isSingleSafeLabelIdentifier(filter_opt: ?[]const u8) ?[]const u8 {
    const raw = std.mem.trim(u8, filter_opt orelse return null, " \t\r\n");
    if (raw.len == 0 or raw.len > 48) return null;
    for (raw) |ch| {
        if (!std.ascii.isAlphabetic(ch)) return null;
    }
    for (aggregatable_labels) |known| {
        if (std.ascii.eqlIgnoreCase(raw, known)) return known;
    }
    return null;
}

fn labelStructurePriority(label: []const u8) u8 {
    if (std.mem.eql(u8, label, "Fact") or
        std.mem.eql(u8, label, "Procedure") or
        std.mem.eql(u8, label, "Preference") or
        std.mem.eql(u8, label, "CausalRule"))
    {
        return 4;
    }
    if (std.mem.eql(u8, label, "MemoryCard")) return 3;
    if (std.mem.eql(u8, label, "Assertion")) return 2;
    return 1;
}

fn isSpeakerRole(role: []const u8) bool {
    for ([_][]const u8{ "assistant", "system", "tool", "function", "developer" }) |non_speaker| {
        if (std.ascii.eqlIgnoreCase(role, non_speaker)) return false;
    }
    return true;
}

const grammar_stopwords = [_][]const u8{
    "a",          "an",        "and",        "are",     "as",       "at",      "be",       "been",
    "by",         "did",       "do",         "does",    "each",     "every",   "for",      "from",
    "had",        "has",       "have",       "how",     "i",        "in",      "into",     "is",
    "it",         "its",       "list",       "many",    "max",      "maximum", "me",       "mean",
    "min",        "minimum",   "much",       "my",      "number",   "of",      "on",       "or",
    "our",        "over",      "overall",    "per",     "show",     "so",      "sum",      "tell",
    "than",       "that",      "the",        "their",   "them",     "there",   "these",    "they",
    "this",       "time",      "times",      "to",      "total",    "up",      "us",       "was",
    "we",         "were",      "what",       "when",    "where",    "which",   "who",      "with",
    "all",        "across",    "altogether", "amount",  "average",  "avg",     "combined", "count",
    "cumulative", "enumerate", "far",        "session", "sessions",
};

fn isQueryGrammarStopword(norm_term: []const u8) bool {
    for (grammar_stopwords) |sw| {
        if (std.mem.eql(u8, norm_term, sw)) return true;
    }
    return false;
}

fn extractNormalizedTerms(
    arena: std.mem.Allocator,
    text: []const u8,
    filter_grammar: bool,
) ![][]const u8 {
    var out = std.ArrayList([]const u8).empty;
    var i: usize = 0;
    while (i < text.len) {
        if (!std.ascii.isAlphanumeric(text[i])) {
            i += 1;
            continue;
        }
        const start = i;
        while (i < text.len and std.ascii.isAlphanumeric(text[i])) : (i += 1) {}
        const word = text[start..i];
        if (word.len < 2) continue;
        var norm_buf: [65]u8 = undefined;
        const norm = storage.normalizeSearchTerm(word, &norm_buf);
        if (norm.len < 2) continue;
        if (filter_grammar and isQueryGrammarStopword(norm)) continue;
        var dup = false;
        for (out.items) |existing| {
            if (std.mem.eql(u8, existing, norm)) {
                dup = true;
                break;
            }
        }
        if (!dup) try out.append(arena, try arena.dupe(u8, norm));
    }
    return out.toOwnedSlice(arena);
}

const RawCandidate = struct {
    qid: []const u8,
    label: []const u8,
    properties_json: []const u8,
    event_start_ms: ?i64 = null,
    event_end_ms: ?i64 = null,
    numeric_value: ?f64 = null,
    numeric_unit: ?[]const u8 = null,
    predicate_key: ?[]const u8 = null,
    speaker_role: ?[]const u8 = null,
    evidence_qid: ?[]const u8 = null,
};

const CandidateRecord = struct {
    qid: []const u8,
    label: []const u8,
    priority: u8,
    evidence_root_qid: []const u8,
    session_id: ?[]const u8,
    session_qid: ?[]const u8,
    date_str: ?[]const u8,
    event_ms: ?i64,
    predicate_key: ?[]const u8,
    value_str: ?[]const u8,
    numeric_value: ?f64,
    numeric_unit: ?[]const u8,
    text: []const u8,
    terms: [][]const u8,
};

fn cypherCellString(arena: std.mem.Allocator, cell: storage.CypherValue) !?[]const u8 {
    return switch (cell) {
        .string => |s| if (s.len > 0) try arena.dupe(u8, s) else null,
        else => null,
    };
}

fn cypherCellInt(cell: storage.CypherValue) ?i64 {
    return switch (cell) {
        .int => |i| i,
        else => null,
    };
}

fn cypherCellFloat(cell: storage.CypherValue) ?f64 {
    return switch (cell) {
        .float => |f| f,
        .int => |i| @floatFromInt(i),
        else => null,
    };
}

fn tryFetchCandidatesViaCypher(
    arena: std.mem.Allocator,
    opts: AggregateOptions,
    out_candidates: *std.ArrayList(RawCandidate),
) !bool {
    var cypher_buf: std.Io.Writer.Allocating = .init(arena);
    var params = std.ArrayList(storage.CypherParam).empty;

    const target_label = isSingleSafeLabelIdentifier(opts.label_filter) orelse "QuipuNode";
    try cypher_buf.writer.print("MATCH (n:{s})", .{target_label});

    var has_where = false;
    const addConj = struct {
        fn write(w: *std.Io.Writer, hw: *bool) !void {
            if (!hw.*) {
                try w.writeAll(" WHERE ");
                hw.* = true;
            } else {
                try w.writeAll(" AND ");
            }
        }
    }.write;

    if (opts.scope.tenant_id) |tid| {
        try addConj(&cypher_buf.writer, &has_where);
        try cypher_buf.writer.writeAll("n.tenantId = $tenantId");
        try params.append(arena, .{ .name = "tenantId", .value = .{ .string = tid } });
    }
    if (opts.scope.user_id) |uid| {
        try addConj(&cypher_buf.writer, &has_where);
        try cypher_buf.writer.writeAll("n.userId = $userId");
        try params.append(arena, .{ .name = "userId", .value = .{ .string = uid } });
    }
    if (opts.scope.agent_id) |aid| {
        try addConj(&cypher_buf.writer, &has_where);
        try cypher_buf.writer.writeAll("n.agentId = $agentId");
        try params.append(arena, .{ .name = "agentId", .value = .{ .string = aid } });
    }
    if (opts.scope.project_id) |pid| {
        try addConj(&cypher_buf.writer, &has_where);
        try cypher_buf.writer.writeAll("n.projectId = $projectId");
        try params.append(arena, .{ .name = "projectId", .value = .{ .string = pid } });
    }
    if (opts.predicate_filter) |pf_raw| {
        const pf = std.mem.trim(u8, pf_raw, " \t\r\n");
        if (pf.len > 0 and std.mem.indexOfScalar(u8, pf, '*') == null) {
            try addConj(&cypher_buf.writer, &has_where);
            try cypher_buf.writer.writeAll("n.predicateKey = $predicateKey");
            try params.append(arena, .{ .name = "predicateKey", .value = .{ .string = pf } });
        }
    }

    try cypher_buf.writer.writeAll(
        " RETURN n.qid, n.quipuLabel, n.propertiesJson, n.eventStartMs, n.eventEndMs, n.numericValue, n.numericUnit, n.predicateKey, n.speakerRole, n.evidenceQid",
    );

    const res = opts.store.queryCypher(arena, cypher_buf.written(), params.items) catch |err| switch (err) {
        error.Unsupported => return false,
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };

    for (res.rows) |row| {
        if (row.len < 10) continue;
        const qid = (try cypherCellString(arena, row[0])) orelse continue;
        const label = (try cypherCellString(arena, row[1])) orelse continue;
        if (!labelMatchesFilter(label, opts.label_filter)) continue;
        const properties_json = (try cypherCellString(arena, row[2])) orelse continue;
        try out_candidates.append(arena, .{
            .qid = qid,
            .label = label,
            .properties_json = properties_json,
            .event_start_ms = cypherCellInt(row[3]),
            .event_end_ms = cypherCellInt(row[4]),
            .numeric_value = cypherCellFloat(row[5]),
            .numeric_unit = try cypherCellString(arena, row[6]),
            .predicate_key = try cypherCellString(arena, row[7]),
            .speaker_role = try cypherCellString(arena, row[8]),
            .evidence_qid = try cypherCellString(arena, row[9]),
        });
    }
    return true;
}

fn fetchCandidatesViaScan(
    arena: std.mem.Allocator,
    opts: AggregateOptions,
    out_candidates: *std.ArrayList(RawCandidate),
) !void {
    var where_list = std.ArrayList(storage.PropertyMatch).empty;
    if (opts.scope.tenant_id) |tid| if (tid.len > 0) try where_list.append(arena, .{ .name = "tenantId", .value = tid });
    if (opts.scope.user_id) |uid| if (uid.len > 0) try where_list.append(arena, .{ .name = "userId", .value = uid });
    if (opts.scope.agent_id) |aid| if (aid.len > 0) try where_list.append(arena, .{ .name = "agentId", .value = aid });
    if (opts.scope.project_id) |pid| if (pid.len > 0) try where_list.append(arena, .{ .name = "projectId", .value = pid });

    for (aggregatable_labels) |lbl| {
        if (!labelMatchesFilter(lbl, opts.label_filter)) continue;
        var it = opts.store.iterateNodes(arena, .{ .label = lbl, .where = where_list.items });
        defer it.deinit();
        while (try it.next()) |qid| {
            const node = (try opts.store.getNode(arena, qid)) orelse continue;
            try out_candidates.append(arena, .{
                .qid = node.qid,
                .label = node.label,
                .properties_json = node.properties_json,
            });
        }
    }
}

fn validAtBefore(valid_at: []const u8, timestamp: []const u8) bool {
    if (valid_at.len == 10 and (temporal.parseIsoDate(valid_at) catch null) != null) {
        const ts_day = timestamp[0..@min(timestamp.len, 10)];
        return std.mem.order(u8, valid_at, ts_day) == .lt;
    }
    return std.mem.order(u8, valid_at, timestamp) == .lt;
}

fn validAtAtOrAfter(valid_at: []const u8, timestamp: []const u8) bool {
    if (valid_at.len == 10 and (temporal.parseIsoDate(valid_at) catch null) != null) {
        const ts_day = timestamp[0..@min(timestamp.len, 10)];
        return std.mem.order(u8, valid_at, ts_day) != .lt;
    }
    return std.mem.order(u8, valid_at, timestamp) != .lt;
}

fn matchesPredicateFilter(predicate_key: ?[]const u8, filter_opt: ?[]const u8) bool {
    const raw = std.mem.trim(u8, filter_opt orelse return true, " \t\r\n");
    if (raw.len == 0) return true;
    const actual = predicate_key orelse return false;
    if (std.mem.endsWith(u8, raw, "*")) {
        const prefix = raw[0 .. raw.len - 1];
        if (actual.len < prefix.len) return false;
        return std.ascii.eqlIgnoreCase(actual[0..prefix.len], prefix);
    }
    return std.ascii.eqlIgnoreCase(actual, raw);
}

const SourceMeta = struct {
    session_id: ?[]const u8 = null,
    session_qid: ?[]const u8 = null,
    date_str: ?[]const u8 = null,
    event_ms: ?i64 = null,
};

fn lookupEvidenceSourceMeta(
    arena: std.mem.Allocator,
    store: storage.Adapter,
    cache: *std.StringHashMap(SourceMeta),
    evidence_qid: []const u8,
) !SourceMeta {
    if (cache.get(evidence_qid)) |cached| return cached;
    var meta = SourceMeta{};
    if (try store.getNode(arena, evidence_qid)) |ev_node| {
        if (std.json.parseFromSliceLeaky(Value, arena, ev_node.properties_json, .{})) |ev_parsed| {
            if (ev_parsed == .object) {
                const ev_obj = ev_parsed.object;
                if (jsonBool(ev_obj.get("deleted")) != true) {
                    meta.session_id = jsonString(ev_obj.get("sessionId"));
                    meta.session_qid = jsonString(ev_obj.get("sessionQid"));
                    const ts = jsonString(ev_obj.get("createdAt")) orelse
                        jsonString(ev_obj.get("eventTime")) orelse
                        jsonString(ev_obj.get("validFrom"));
                    if (ts) |t| {
                        meta.date_str = t;
                        meta.event_ms = parseTimestampToEpochMs(t);
                    }
                }
            }
        } else |_| {}
    }
    try cache.put(try arena.dupe(u8, evidence_qid), meta);
    return meta;
}

fn roundCleanFloat(val: f64) f64 {
    return @round(val * 1_000_000.0) / 1_000_000.0;
}

fn makeCompactSnippet(allocator: std.mem.Allocator, text: []const u8, max_bytes: usize) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    var prev_space = true;
    var written: usize = 0;
    var i: usize = 0;
    while (i < text.len and written < max_bytes) {
        const byte = text[i];
        if (std.ascii.isWhitespace(byte)) {
            if (!prev_space) {
                try out.writer.writeByte(' ');
                written += 1;
                prev_space = true;
            }
            i += 1;
            continue;
        }
        const seq_len = std.unicode.utf8ByteSequenceLength(byte) catch 1;
        if (i + seq_len > text.len or written + seq_len > max_bytes) break;
        try out.writer.writeAll(text[i .. i + seq_len]);
        written += seq_len;
        prev_space = false;
        i += seq_len;
    }
    const slice = std.mem.trim(u8, out.written(), " ");
    const result = try allocator.dupe(u8, slice);
    out.deinit();
    return result;
}

/// Exhaustively aggregates all live matching episodic & factual memories in
/// `opts.scope`, deduplicating derived + raw pairs sharing `evidenceQid` /
/// `EVIDENCED_BY` or `(sessionId, slotKey, numericValue)` and separating
/// numeric sums strictly by unit.
pub fn aggregate(allocator: std.mem.Allocator, opts: AggregateOptions) !AggregateResult {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var raw_candidates = std.ArrayList(RawCandidate).empty;
    const used_native_cypher = try tryFetchCandidatesViaCypher(arena, opts, &raw_candidates);
    if (!used_native_cypher) {
        try fetchCandidatesViaScan(arena, opts, &raw_candidates);
    }

    var source_meta_cache = std.StringHashMap(SourceMeta).init(arena);
    var live_records = std.ArrayList(CandidateRecord).empty;

    for (raw_candidates.items) |rc| {
        const parsed = std.json.parseFromSliceLeaky(Value, arena, rc.properties_json, .{}) catch continue;
        const obj = switch (parsed) {
            .object => |o| o,
            else => continue,
        };
        if (jsonBool(obj.get("deleted")) == true) continue;
        if (!opts.scope.matchesObject(&obj)) continue;

        const state = jsonString(obj.get("state")) orelse "current";
        if (std.mem.eql(u8, state, "retracted") or
            std.mem.eql(u8, state, "deleted") or
            std.mem.eql(u8, state, "falsified"))
        {
            continue;
        }
        if (opts.valid_at == null and std.mem.eql(u8, state, "superseded")) continue;

        if (std.mem.eql(u8, rc.label, "Message")) {
            const role = rc.speaker_role orelse jsonString(obj.get("role")) orelse "user";
            if (opts.label_filter == null and !isSpeakerRole(role)) continue;
        }

        const typed = try extractTypedPropertiesFromObject(arena, rc.label, obj);
        const predicate_key = rc.predicate_key orelse typed.predicate_key;
        if (!matchesPredicateFilter(predicate_key, opts.predicate_filter)) continue;

        const date_str = jsonString(obj.get("eventStart")) orelse
            jsonString(obj.get("eventDate")) orelse
            jsonString(obj.get("validFrom")) orelse
            jsonString(obj.get("eventTime")) orelse
            jsonString(obj.get("createdAt"));
        const valid_to_str = jsonString(obj.get("validTo"));

        if (opts.valid_at) |v_at| {
            if (date_str) |ds| {
                if (validAtBefore(v_at, ds)) continue;
            }
            if (valid_to_str) |vt| {
                if (validAtAtOrAfter(v_at, vt)) continue;
            }
        }

        if (opts.event_window.active()) {
            const ds = date_str orelse continue;
            if (opts.event_window.start) |ws| {
                if (std.mem.order(u8, ds, ws) == .lt) continue;
            }
            if (opts.event_window.end) |we| {
                if (std.mem.order(u8, ds, we) != .lt) continue;
            }
        }

        const text = jsonString(obj.get("statedText")) orelse
            jsonString(obj.get("text")) orelse
            jsonString(obj.get("content")) orelse
            jsonString(obj.get("value")) orelse
            jsonString(obj.get("toolName")) orelse
            continue;
        if (std.mem.trim(u8, text, " \t\r\n").len == 0) continue;

        // Resolve canonical evidence root (`evidenceQid`, `sourceMessageQid`, `evidenceQids[0]`, or `EVIDENCED_BY` edge).
        var evidence_root: ?[]const u8 = null;
        if (std.mem.eql(u8, rc.label, "Message") or
            std.mem.eql(u8, rc.label, "Observation") or
            std.mem.eql(u8, rc.label, "ToolCall"))
        {
            evidence_root = rc.qid;
        } else {
            evidence_root = rc.evidence_qid orelse
                jsonString(obj.get("evidenceQid")) orelse
                jsonString(obj.get("sourceMessageQid"));
            if (evidence_root == null) {
                if (obj.get("evidenceQids")) |ev_arr| {
                    if (ev_arr == .array and ev_arr.array.items.len == 1 and ev_arr.array.items[0] == .string) {
                        evidence_root = ev_arr.array.items[0].string;
                    }
                }
            }
            if (evidence_root == null) {
                const edges = opts.store.findEdges(arena, .{
                    .from_qid = rc.qid,
                    .edge_type = "EVIDENCED_BY",
                    .limit = 2,
                }) catch &[_]storage.Edge{};
                if (edges.len == 1) {
                    evidence_root = edges[0].to_qid;
                }
            }
        }
        const canonical_root = evidence_root orelse rc.qid;

        var session_id = jsonString(obj.get("sessionId"));
        var session_qid = jsonString(obj.get("sessionQid"));
        var eff_date = date_str;
        var eff_ms = rc.event_start_ms orelse typed.event_start_ms;

        if ((session_id == null and session_qid == null) or eff_date == null) {
            if (!std.mem.eql(u8, canonical_root, rc.qid)) {
                const src_meta = try lookupEvidenceSourceMeta(arena, opts.store, &source_meta_cache, canonical_root);
                if (session_id == null) session_id = src_meta.session_id;
                if (session_qid == null) session_qid = src_meta.session_qid;
                if (eff_date == null) eff_date = src_meta.date_str;
                if (eff_ms == null) eff_ms = src_meta.event_ms;
            }
        }

        // Indexable terms for query relevance (combine text + predicateKey + value + unit).
        var combined_for_terms: std.Io.Writer.Allocating = .init(arena);
        try combined_for_terms.writer.writeAll(text);
        if (predicate_key) |pk| try combined_for_terms.writer.print(" {s}", .{pk});
        if (jsonString(obj.get("value"))) |vs| try combined_for_terms.writer.print(" {s}", .{vs});
        if (rc.numeric_unit orelse typed.numeric_unit) |nu| try combined_for_terms.writer.print(" {s}", .{nu});

        const rec_terms = try extractNormalizedTerms(arena, combined_for_terms.written(), false);

        try live_records.append(arena, .{
            .qid = rc.qid,
            .label = rc.label,
            .priority = labelStructurePriority(rc.label),
            .evidence_root_qid = canonical_root,
            .session_id = session_id,
            .session_qid = session_qid,
            .date_str = eff_date,
            .event_ms = eff_ms,
            .predicate_key = predicate_key,
            .value_str = jsonString(obj.get("value")),
            .numeric_value = rc.numeric_value orelse typed.numeric_value,
            .numeric_unit = rc.numeric_unit orelse typed.numeric_unit,
            .text = text,
            .terms = rec_terms,
        });
    }

    // Corpus-IDF query relevance filtering across all live scoped records.
    const query_terms = try extractNormalizedTerms(arena, opts.query, true);
    var matched_records = std.ArrayList(CandidateRecord).empty;

    if (query_terms.len == 0) {
        try matched_records.appendSlice(arena, live_records.items);
    } else if (live_records.items.len > 0) {
        const df = try arena.alloc(usize, query_terms.len);
        @memset(df, 0);
        for (live_records.items) |rec| {
            for (query_terms, 0..) |qt, ti| {
                for (rec.terms) |rt| {
                    if (std.mem.eql(u8, qt, rt)) {
                        df[ti] += 1;
                        break;
                    }
                }
            }
        }

        var present_indices = std.ArrayList(usize).empty;
        for (df, 0..) |count, ti| {
            if (count > 0) try present_indices.append(arena, ti);
        }

        if (present_indices.items.len > 0) {
            const n_docs: f64 = @floatFromInt(live_records.items.len);
            const idfs = try arena.alloc(f64, present_indices.items.len);
            var total_idf: f64 = 0.0;
            var best_anchor_idx: usize = 0;
            var best_anchor_idf: f64 = -1.0;

            for (present_indices.items, 0..) |q_idx, pi| {
                const df_f: f64 = @floatFromInt(df[q_idx]);
                const w = @log(1.0 + (n_docs - df_f + 0.5) / (df_f + 0.5));
                idfs[pi] = w;
                total_idf += w;
                if (w > best_anchor_idf) {
                    best_anchor_idf = w;
                    best_anchor_idx = pi;
                }
            }

            // Check the maximum number of present query terms co-occurring in any single record.
            var max_cooccurring: usize = 0;
            for (live_records.items) |rec| {
                var c_cnt: usize = 0;
                for (present_indices.items) |q_idx| {
                    const qt = query_terms[q_idx];
                    for (rec.terms) |rt| {
                        if (std.mem.eql(u8, qt, rt)) {
                            c_cnt += 1;
                            break;
                        }
                    }
                }
                if (c_cnt > max_cooccurring) max_cooccurring = c_cnt;
            }

            const min_terms_required: usize = if (max_cooccurring <= 1)
                1
            else if (max_cooccurring == 2)
                2
            else
                @max(@as(usize, 2), (max_cooccurring * 2 + 2) / 3);
            const idf_threshold = if (total_idf > 0.0) total_idf * 0.50 else 0.0;
            const anchor_term = query_terms[present_indices.items[best_anchor_idx]];

            for (live_records.items) |rec| {
                var matched_cnt: usize = 0;
                var matched_idf: f64 = 0.0;
                var has_anchor = false;
                for (present_indices.items, 0..) |q_idx, pi| {
                    const qt = query_terms[q_idx];
                    for (rec.terms) |rt| {
                        if (std.mem.eql(u8, qt, rt)) {
                            matched_cnt += 1;
                            matched_idf += idfs[pi];
                            if (std.mem.eql(u8, qt, anchor_term)) has_anchor = true;
                            break;
                        }
                    }
                }
                if (matched_cnt == 0) continue;
                if (present_indices.items.len == 1) {
                    try matched_records.append(arena, rec);
                } else if (matched_cnt >= min_terms_required and (has_anchor or matched_idf >= idf_threshold)) {
                    try matched_records.append(arena, rec);
                }
            }
        }
    }

    // Pass 1 Deduplication: collapse records pointing to the same `evidence_root_qid`
    // (e.g. `Fact` + `MemoryCard` + `Assertion` + `Message` sharing `EVIDENCED_BY` / `evidenceQid`),
    // merging structured numeric/predicate metadata with raw session/timestamp metadata!
    var by_evidence = std.StringHashMap(usize).init(arena);
    var dedup_stage1 = std.ArrayList(CandidateRecord).empty;

    for (matched_records.items) |rec| {
        if (by_evidence.get(rec.evidence_root_qid)) |existing_idx| {
            var cur = &dedup_stage1.items[existing_idx];
            const rec_better = (rec.priority > cur.priority) or
                (rec.priority == cur.priority and cur.numeric_value == null and rec.numeric_value != null);
            if (rec_better) {
                var merged = rec;
                if (merged.session_id == null) merged.session_id = cur.session_id;
                if (merged.session_qid == null) merged.session_qid = cur.session_qid;
                if (merged.date_str == null) merged.date_str = cur.date_str;
                if (merged.event_ms == null) merged.event_ms = cur.event_ms;
                if (merged.numeric_value == null) {
                    merged.numeric_value = cur.numeric_value;
                    merged.numeric_unit = cur.numeric_unit;
                } else if (merged.numeric_unit == null) {
                    merged.numeric_unit = cur.numeric_unit;
                }
                if (merged.predicate_key == null) merged.predicate_key = cur.predicate_key;
                if (merged.value_str == null) merged.value_str = cur.value_str;
                cur.* = merged;
            } else {
                if (cur.session_id == null) cur.session_id = rec.session_id;
                if (cur.session_qid == null) cur.session_qid = rec.session_qid;
                if (cur.date_str == null) cur.date_str = rec.date_str;
                if (cur.event_ms == null) cur.event_ms = rec.event_ms;
                if (cur.numeric_value == null and rec.numeric_value != null) {
                    cur.numeric_value = rec.numeric_value;
                    cur.numeric_unit = rec.numeric_unit;
                } else if (cur.numeric_unit == null) {
                    cur.numeric_unit = rec.numeric_unit;
                }
                if (cur.predicate_key == null) cur.predicate_key = rec.predicate_key;
                if (cur.value_str == null) cur.value_str = rec.value_str;
            }
        } else {
            try by_evidence.put(rec.evidence_root_qid, dedup_stage1.items.len);
            try dedup_stage1.append(arena, rec);
        }
    }

    // Pass 2 Deduplication: collapse duplicate `(sessionKey, slotKey, numericValue/value)`
    // so repeating or re-extracting the same slot fact within a session never double-counts.
    var by_session_slot = std.StringHashMap(void).init(arena);
    var deduped = std.ArrayList(CandidateRecord).empty;

    for (dedup_stage1.items) |rec| {
        const sess_key = rec.session_id orelse rec.session_qid;
        if (sess_key != null and rec.predicate_key != null and (rec.numeric_value != null or rec.value_str != null)) {
            const tuple_key = if (rec.numeric_value) |nv|
                try std.fmt.allocPrint(
                    arena,
                    "{s}\x1f{s}\x1f{d:.4}\x1f{s}",
                    .{ sess_key.?, rec.predicate_key.?, nv, rec.numeric_unit orelse "" },
                )
            else
                try std.fmt.allocPrint(
                    arena,
                    "{s}\x1f{s}\x1f{s}",
                    .{ sess_key.?, rec.predicate_key.?, rec.value_str.? },
                );
            if (by_session_slot.contains(tuple_key)) continue;
            try by_session_slot.put(tuple_key, {});
        }
        try deduped.append(arena, rec);
    }

    // Sort chronologically (`event_ms` / `date_str` ascending, tie-broken by `qid` ascending).
    std.mem.sort(CandidateRecord, deduped.items, {}, struct {
        fn before(_: void, l: CandidateRecord, r: CandidateRecord) bool {
            if (l.event_ms != null and r.event_ms != null and l.event_ms.? != r.event_ms.?) {
                return l.event_ms.? < r.event_ms.?;
            }
            const ld = l.date_str orelse "";
            const rd = r.date_str orelse "";
            if (!std.mem.eql(u8, ld, rd)) {
                if (ld.len == 0) return false;
                if (rd.len == 0) return true;
                return std.mem.order(u8, ld, rd) == .lt;
            }
            return std.mem.order(u8, l.qid, r.qid) == .lt;
        }
    }.before);

    // Count distinct sessions and build unit-separated numeric accumulators.
    var distinct_sessions = std.StringHashMap(void).init(arena);
    const UnitAccum = struct {
        unit: []const u8,
        count: usize = 0,
        sum: f64 = 0.0,
        min: f64 = std.math.inf(f64),
        max: f64 = -std.math.inf(f64),
    };
    var unit_map = std.StringHashMap(usize).init(arena);
    var unit_accums = std.ArrayList(UnitAccum).empty;

    const GroupAccum = struct {
        key: []const u8,
        count: usize = 0,
        numeric_count: usize = 0,
        numeric_sum: f64 = 0.0,
    };
    var group_map = std.StringHashMap(usize).init(arena);
    var group_accums = std.ArrayList(GroupAccum).empty;

    for (deduped.items) |rec| {
        const sess_key = rec.session_id orelse rec.session_qid orelse rec.evidence_root_qid;
        if (!distinct_sessions.contains(sess_key)) {
            try distinct_sessions.put(sess_key, {});
        }

        if (rec.numeric_value) |nv| {
            const unit_key = rec.numeric_unit orelse "unitless";
            const bucket_idx = if (unit_map.get(unit_key)) |idx| idx else blk: {
                const new_idx = unit_accums.items.len;
                try unit_map.put(unit_key, new_idx);
                try unit_accums.append(arena, .{ .unit = unit_key });
                break :blk new_idx;
            };
            var acc = &unit_accums.items[bucket_idx];
            acc.count += 1;
            acc.sum += nv;
            if (nv < acc.min) acc.min = nv;
            if (nv > acc.max) acc.max = nv;
        }

        if (opts.group_by) |gb_raw| {
            const gb = std.mem.trim(u8, gb_raw, " \t\r\n");
            if (gb.len > 0) {
                const gkey: []const u8 = if (std.ascii.eqlIgnoreCase(gb, "session") or std.ascii.eqlIgnoreCase(gb, "sessionId"))
                    (rec.session_id orelse rec.session_qid orelse "unknown")
                else if (std.ascii.eqlIgnoreCase(gb, "predicate") or std.ascii.eqlIgnoreCase(gb, "slotKey"))
                    (rec.predicate_key orelse "unscoped")
                else if (std.ascii.eqlIgnoreCase(gb, "label"))
                    rec.label
                else if (std.ascii.eqlIgnoreCase(gb, "month") or std.ascii.eqlIgnoreCase(gb, "date"))
                    (if (rec.date_str) |ds| ds[0..@min(ds.len, if (std.ascii.eqlIgnoreCase(gb, "month")) @as(usize, 7) else @as(usize, 10))] else "undated")
                else
                    (rec.numeric_unit orelse "unitless");

                const g_idx = if (group_map.get(gkey)) |idx| idx else blk: {
                    const new_idx = group_accums.items.len;
                    try group_map.put(gkey, new_idx);
                    try group_accums.append(arena, .{ .key = gkey });
                    break :blk new_idx;
                };
                var gacc = &group_accums.items[g_idx];
                gacc.count += 1;
                if (rec.numeric_value) |nv| {
                    gacc.numeric_count += 1;
                    gacc.numeric_sum += nv;
                }
            }
        }
    }

    // Order `unitBreakdown` by `count` descending, tie-broken by `unit` ascending.
    std.mem.sort(UnitAccum, unit_accums.items, {}, struct {
        fn before(_: void, l: UnitAccum, r: UnitAccum) bool {
            if (l.count != r.count) return l.count > r.count;
            return std.mem.order(u8, l.unit, r.unit) == .lt;
        }
    }.before);

    // Build owned `AggregateResult`.
    const owned_query = try allocator.dupe(u8, opts.query);
    errdefer allocator.free(owned_query);

    const unit_breakdown = try allocator.alloc(UnitBucket, unit_accums.items.len);
    var ub_built: usize = 0;
    errdefer {
        for (unit_breakdown[0..ub_built]) |ub| allocator.free(ub.unit);
        allocator.free(unit_breakdown);
    }
    for (unit_accums.items) |acc| {
        const avg = acc.sum / @as(f64, @floatFromInt(acc.count));
        unit_breakdown[ub_built] = .{
            .unit = try allocator.dupe(u8, acc.unit),
            .count = acc.count,
            .sum = roundCleanFloat(acc.sum),
            .avg = roundCleanFloat(avg),
            .min = roundCleanFloat(acc.min),
            .max = roundCleanFloat(acc.max),
        };
        ub_built += 1;
    }

    const groups_out: []GroupBucket = if (group_accums.items.len > 0)
        try allocator.alloc(GroupBucket, group_accums.items.len)
    else
        &.{};
    var gb_built: usize = 0;
    errdefer {
        for (groups_out[0..gb_built]) |gb| allocator.free(gb.key);
        if (groups_out.len > 0) allocator.free(groups_out);
    }
    for (group_accums.items) |gacc| {
        groups_out[gb_built] = .{
            .key = try allocator.dupe(u8, gacc.key),
            .count = gacc.count,
            .numericCount = gacc.numeric_count,
            .numericSum = roundCleanFloat(gacc.numeric_sum),
        };
        gb_built += 1;
    }

    const rows_out = try allocator.alloc(AggregateRow, deduped.items.len);
    var rows_built: usize = 0;
    errdefer {
        for (rows_out[0..rows_built]) |r| r.deinit(allocator);
        allocator.free(rows_out);
    }
    for (deduped.items) |rec| {
        const qid = try allocator.dupe(u8, rec.qid);
        errdefer allocator.free(qid);
        const sess = if (rec.session_id) |s| try allocator.dupe(u8, s) else null;
        errdefer if (sess) |s| allocator.free(s);
        const date_val = if (rec.date_str) |d| try allocator.dupe(u8, d[0..@min(d.len, 10)]) else null;
        errdefer if (date_val) |d| allocator.free(d);
        const lbl = try allocator.dupe(u8, rec.label);
        errdefer allocator.free(lbl);
        const val = if (rec.value_str) |v| try allocator.dupe(u8, v) else null;
        errdefer if (val) |v| allocator.free(v);
        const unit_val = if (rec.numeric_unit) |u| try allocator.dupe(u8, u) else null;
        errdefer if (unit_val) |u| allocator.free(u);
        const snippet = try makeCompactSnippet(allocator, rec.text, 140);

        rows_out[rows_built] = .{
            .qid = qid,
            .sessionId = sess,
            .date = date_val,
            .label = lbl,
            .value = val,
            .numericValue = if (rec.numeric_value) |nv| roundCleanFloat(nv) else null,
            .unit = unit_val,
            .snippet = snippet,
        };
        rows_built += 1;
    }

    // Choose primary top-level numeric summary without ever mixing incompatible units
    // (e.g. `usd` and `hours` stay strictly separated!).
    var primary_bucket: ?UnitBucket = if (unit_breakdown.len > 0) unit_breakdown[0] else null;
    if (unit_breakdown.len > 1 and opts.query.len > 0) {
        // Check if the query explicitly mentions one of the units in `unitBreakdown`.
        var q_tok_it = std.mem.tokenizeAny(u8, opts.query, " \t\r\n?,.;:!()[]{}");
        outer_q: while (q_tok_it.next()) |qtok| {
            const target_u = canonicalUnitName(qtok) orelse qtok;
            for (unit_breakdown) |ub| {
                if (std.ascii.eqlIgnoreCase(ub.unit, target_u)) {
                    primary_bucket = ub;
                    break :outer_q;
                }
            }
        }
    }

    return .{
        .query = owned_query,
        .matchedCount = deduped.items.len,
        .sessionCount = distinct_sessions.count(),
        .numericCount = if (primary_bucket) |pb| pb.count else 0,
        .numericSum = if (primary_bucket) |pb| pb.sum else 0.0,
        .numericAvg = if (primary_bucket) |pb| pb.avg else null,
        .numericMin = if (primary_bucket) |pb| pb.min else null,
        .numericMax = if (primary_bucket) |pb| pb.max else null,
        .unitBreakdown = unit_breakdown,
        .groups = groups_out,
        .rows = rows_out,
        .usedNativeCypher = used_native_cypher,
    };
}

fn estimateTokens(bytes: []const u8) usize {
    return @max(@as(usize, 1), (bytes.len * 5 + 20) / 21);
}

/// Renders the `<exhaustive_aggregation>` prompt block with exact verified
/// counts, unit-separated sums, and chronologically ordered QID-cited rows
/// (up to `max_rows`, adapting gracefully to tight prompt budgets so exact
/// counts and unit sums always fit).
pub fn renderExhaustiveAggregationBlock(
    allocator: std.mem.Allocator,
    result: *const AggregateResult,
    max_rows: usize,
    token_budget_cap: usize,
) ![]u8 {
    var header: std.Io.Writer.Allocating = .init(allocator);
    defer header.deinit();

    try header.writer.print(
        "\n<exhaustive_aggregation>\nVerified exhaustive set aggregation (all live scoped memories scanned; uncapped by prompt window):\n- Matched distinct events: {d} across {d} distinct sessions",
        .{ result.matchedCount, result.sessionCount },
    );
    if (result.unitBreakdown.len > 0) {
        try header.writer.writeAll("\n- Unit-separated numeric totals:");
        for (result.unitBreakdown, 0..) |ub, idx| {
            if (idx > 0) try header.writer.writeByte(';');
            try header.writer.print(
                " {s}: count={d}, sum={d}, avg={d}, min={d}, max={d}",
                .{ ub.unit, ub.count, ub.sum, ub.avg, ub.min, ub.max },
            );
        }
    }

    const row_cap = @min(result.rows.len, max_rows);
    var rows_buf: std.Io.Writer.Allocating = .init(allocator);
    defer rows_buf.deinit();

    const base_tokens = estimateTokens(header.written()) + 16;
    const snippet_cap: usize = if (token_budget_cap <= 320) 44 else 96;
    var rendered_rows: usize = 0;

    for (result.rows[0..row_cap], 0..) |row, idx| {
        var line: std.Io.Writer.Allocating = .init(allocator);
        defer line.deinit();

        try line.writer.print("\n  {d}. [{s}] (", .{ idx + 1, row.qid });
        if (row.sessionId) |sid| {
            try line.writer.print("session={s}, ", .{sid});
        }
        if (row.date) |d| {
            try line.writer.print("{s}, ", .{d});
        }
        try line.writer.print("{s})", .{row.label});
        if (row.numericValue) |nv| {
            if (row.unit) |u| {
                try line.writer.print(" qty={d} {s}", .{ nv, u });
            } else {
                try line.writer.print(" qty={d}", .{nv});
            }
        }
        const snip = row.snippet[0..@min(row.snippet.len, snippet_cap)];
        if (snip.len > 0) {
            try line.writer.print(" | {s}", .{snip});
        }

        const projected_tokens = base_tokens + estimateTokens(rows_buf.written()) + estimateTokens(line.written());
        if (rendered_rows >= 3 and token_budget_cap > 0 and projected_tokens > token_budget_cap) {
            break;
        }
        try rows_buf.writer.writeAll(line.written());
        rendered_rows += 1;
    }

    var final_out: std.Io.Writer.Allocating = .init(allocator);
    errdefer final_out.deinit();
    try final_out.writer.writeAll(header.written());
    if (rendered_rows > 0) {
        try final_out.writer.print(
            "\n- Chronological evidence rows (showing {d} of {d}):{s}",
            .{ rendered_rows, result.matchedCount, rows_buf.written() },
        );
        if (rendered_rows < result.matchedCount) {
            try final_out.writer.print(
                "\n  ... (+{d} additional verified records included in exact counts/sums above)",
                .{result.matchedCount - rendered_rows},
            );
        }
    }
    try final_out.writer.writeAll("\n</exhaustive_aggregation>");
    return final_out.toOwnedSlice();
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

fn jsonFloat(val: ?Value) ?f64 {
    return switch (val orelse return null) {
        .float => |f| if (std.math.isFinite(f)) f else null,
        .integer => |i| @floatFromInt(i),
        .number_string => |s| std.fmt.parseFloat(f64, s) catch null,
        else => null,
    };
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

test "aggregation: parseTimestampToEpochMs and extractPrimaryQuantity handle dates, currencies, units, and reject ambiguous/non-quantity tokens" {
    try std.testing.expectEqual(@as(?i64, 0), parseTimestampToEpochMs("1970-01-01T00:00:00Z"));
    try std.testing.expectEqual(@as(?i64, 86_400_000), parseTimestampToEpochMs("1970-01-02"));
    try std.testing.expectEqual(@as(?i64, 3_600_000), parseTimestampToEpochMs("1970-01-01T02:00:00+01:00"));
    try std.testing.expect(parseTimestampToEpochMs("not-a-date") == null);

    const q_usd = extractPrimaryQuantity("Paid $1,250.50 for cloud compute on 2026-03-14").?;
    try std.testing.expectApproxEqAbs(@as(f64, 1250.5), q_usd.value, 0.0001);
    try std.testing.expectEqualStrings("usd", q_usd.unit.?);

    const q_ms = extractPrimaryQuantity("p99 latency dropped to 145ms after commit q_msg_42").?;
    try std.testing.expectApproxEqAbs(@as(f64, 145.0), q_ms.value, 0.0001);
    try std.testing.expectEqualStrings("ms", q_ms.unit.?);

    const q_hours = extractPrimaryQuantity("Pair-programmed for 3.5 hours").?;
    try std.testing.expectApproxEqAbs(@as(f64, 3.5), q_hours.value, 0.0001);
    try std.testing.expectEqualStrings("hours", q_hours.unit.?);

    // Rejects dates, versions, QIDs, and multi-quantity ambiguity.
    try std.testing.expect(extractPrimaryQuantity("Upgraded v0.24.0 on 2026-03-14 in q_msg_99") == null);
    try std.testing.expect(extractPrimaryQuantity("Spent $40 on lunch and $15 on coffee") == null);
}

test "aggregation: exhaustive set aggregation across 38 sessions deduplicates Fact + Message + MemoryCard sharing EVIDENCED_BY and separates units" {
    const in_memory = @import("in_memory_storage.zig");
    const allocator = std.testing.allocator;

    var store_state = in_memory.InMemoryAdapter.init(allocator);
    defer store_state.deinit();
    const store = store_state.adapter();

    var expected_usd_sum: f64 = 0.0;
    // Insert 38 distinct cloud compute billing sessions (each with Message + Fact + MemoryCard sharing EVIDENCED_BY),
    // far exceeding any 300-token retrieval prompt budget!
    for (1..39) |idx| {
        const amount: f64 = @as(f64, @floatFromInt(idx)) * 10.0;
        expected_usd_sum += amount;
        const day: usize = ((idx - 1) % 28) + 1;
        const month: usize = if (idx <= 28) 1 else 2;

        const msg_qid = try std.fmt.allocPrint(allocator, "q_msg_{d}", .{idx});
        defer allocator.free(msg_qid);
        const fact_qid = try std.fmt.allocPrint(allocator, "q_fact_{d}", .{idx});
        defer allocator.free(fact_qid);
        const card_qid = try std.fmt.allocPrint(allocator, "q_card_{d}", .{idx});
        defer allocator.free(card_qid);
        const edge_fm = try std.fmt.allocPrint(allocator, "q_edge_fm_{d}", .{idx});
        defer allocator.free(edge_fm);
        const edge_cm = try std.fmt.allocPrint(allocator, "q_edge_cm_{d}", .{idx});
        defer allocator.free(edge_cm);

        const msg_props = try std.fmt.allocPrint(
            allocator,
            "{{\"kind\":\"message\",\"role\":\"user\",\"sessionId\":\"sess_{d:0>2}\",\"createdAt\":\"2026-{d:0>2}-{d:0>2}T10:00:00Z\",\"content\":\"Paid ${d} for cloud gpu cluster invoice #{d} during weekly training batch and archived receipt in billing vault.\",\"userId\":\"u_agg\",\"projectId\":\"proj_agg\",\"deleted\":false}}",
            .{ idx, month, day, @as(usize, @intFromFloat(amount)), idx },
        );
        defer allocator.free(msg_props);
        try store.putNode(.{ .qid = msg_qid, .label = "Message", .properties_json = msg_props });

        // Note: intentionally omit `evidenceQid` on odd facts so `EVIDENCED_BY` graph edge resolution is exercised too!
        const fact_props = if (idx % 2 == 1)
            try std.fmt.allocPrint(
                allocator,
                "{{\"kind\":\"fact\",\"slotKey\":\"billing.cloud_gpu\",\"text\":\"Cloud gpu cluster invoice cost ${d}\",\"value\":\"${d}\",\"numericValue\":{d},\"unit\":\"USD\",\"aggregationMode\":\"multi_value\",\"state\":\"current\",\"validFrom\":\"2026-{d:0>2}-{d:0>2}T10:00:00Z\",\"userId\":\"u_agg\",\"projectId\":\"proj_agg\",\"deleted\":false}}",
                .{ @as(usize, @intFromFloat(amount)), @as(usize, @intFromFloat(amount)), @as(usize, @intFromFloat(amount)), month, day },
            )
        else
            try std.fmt.allocPrint(
                allocator,
                "{{\"kind\":\"fact\",\"slotKey\":\"billing.cloud_gpu\",\"text\":\"Cloud gpu cluster invoice cost ${d}\",\"value\":\"${d}\",\"numericValue\":{d},\"unit\":\"USD\",\"aggregationMode\":\"multi_value\",\"state\":\"current\",\"validFrom\":\"2026-{d:0>2}-{d:0>2}T10:00:00Z\",\"evidenceQid\":\"{s}\",\"userId\":\"u_agg\",\"projectId\":\"proj_agg\",\"deleted\":false}}",
                .{ @as(usize, @intFromFloat(amount)), @as(usize, @intFromFloat(amount)), @as(usize, @intFromFloat(amount)), month, day, msg_qid },
            );
        defer allocator.free(fact_props);
        try store.putNode(.{ .qid = fact_qid, .label = "Fact", .properties_json = fact_props });
        try store.putEdge(.{ .qid = edge_fm, .from_qid = fact_qid, .to_qid = msg_qid, .edge_type = "EVIDENCED_BY", .properties_json = "{}" });

        const card_props = try std.fmt.allocPrint(
            allocator,
            "{{\"kind\":\"memory_card\",\"cardKind\":\"fact\",\"slotKey\":\"billing.cloud_gpu\",\"text\":\"Cloud gpu cluster invoice cost ${d}\",\"numericValue\":{d},\"unit\":\"usd\",\"state\":\"current\",\"validFrom\":\"2026-{d:0>2}-{d:0>2}T10:00:00Z\",\"evidenceQid\":\"{s}\",\"userId\":\"u_agg\",\"projectId\":\"proj_agg\",\"deleted\":false}}",
            .{ @as(usize, @intFromFloat(amount)), @as(usize, @intFromFloat(amount)), month, day, msg_qid },
        );
        defer allocator.free(card_props);
        try store.putNode(.{ .qid = card_qid, .label = "MemoryCard", .properties_json = card_props });
        try store.putEdge(.{ .qid = edge_cm, .from_qid = card_qid, .to_qid = msg_qid, .edge_type = "EVIDENCED_BY", .properties_json = "{}" });
    }

    // Add 2 sessions measuring `hours` on `cloud gpu cluster` to verify `usd` and `hours` are NEVER summed together!
    try store.putNode(.{
        .qid = "q_msg_hrs_1",
        .label = "Message",
        .properties_json = "{\"kind\":\"message\",\"role\":\"user\",\"sessionId\":\"sess_h1\",\"createdAt\":\"2026-02-15T12:00:00Z\",\"content\":\"Ran cloud gpu cluster benchmark for 4 hours\",\"userId\":\"u_agg\",\"projectId\":\"proj_agg\",\"deleted\":false}",
    });
    try store.putNode(.{
        .qid = "q_msg_hrs_2",
        .label = "Message",
        .properties_json = "{\"kind\":\"message\",\"role\":\"user\",\"sessionId\":\"sess_h2\",\"createdAt\":\"2026-02-16T12:00:00Z\",\"content\":\"Ran cloud gpu cluster benchmark for 6 hours\",\"userId\":\"u_agg\",\"projectId\":\"proj_agg\",\"deleted\":false}",
    });

    // Add superseded, deleted, and unrelated distractor items that must NOT be counted!
    try store.putNode(.{
        .qid = "q_fact_sup",
        .label = "Fact",
        .properties_json = "{\"kind\":\"fact\",\"slotKey\":\"billing.cloud_gpu\",\"text\":\"Cloud gpu cluster invoice cost $9999\",\"numericValue\":9999,\"unit\":\"usd\",\"state\":\"superseded\",\"validFrom\":\"2026-01-01T00:00:00Z\",\"validTo\":\"2026-01-02T00:00:00Z\",\"userId\":\"u_agg\",\"projectId\":\"proj_agg\",\"deleted\":false}",
    });
    try store.putNode(.{
        .qid = "q_msg_distractor",
        .label = "Message",
        .properties_json = "{\"kind\":\"message\",\"role\":\"user\",\"sessionId\":\"sess_dist\",\"createdAt\":\"2026-02-20T12:00:00Z\",\"content\":\"Paid $85 for office groceries\",\"userId\":\"u_agg\",\"projectId\":\"proj_agg\",\"deleted\":false}",
    });

    const res = try aggregate(allocator, .{
        .store = store,
        .scope = .{ .user_id = "u_agg", .project_id = "proj_agg" },
        .query = "How much did we spend on cloud gpu cluster in total?",
    });
    defer res.deinit(allocator);

    try std.testing.expect(!res.usedNativeCypher);
    try std.testing.expectEqual(@as(usize, 40), res.matchedCount); // 38 usd invoices + 2 hours runs, zero double-counts!
    try std.testing.expectEqual(@as(usize, 40), res.sessionCount);
    try std.testing.expectEqual(@as(usize, 2), res.unitBreakdown.len);

    // Primary unit is `usd` (38 items, sum = 10 + 20 + ... + 380 = 7410), strictly separate from `hours` (2 items, sum = 10)!
    try std.testing.expectEqual(@as(usize, 38), res.numericCount);
    try std.testing.expectApproxEqAbs(expected_usd_sum, res.numericSum, 0.001);
    try std.testing.expectEqualStrings("usd", res.unitBreakdown[0].unit);
    try std.testing.expectEqual(@as(usize, 38), res.unitBreakdown[0].count);
    try std.testing.expectApproxEqAbs(@as(f64, 7410.0), res.unitBreakdown[0].sum, 0.001);
    try std.testing.expectEqualStrings("hours", res.unitBreakdown[1].unit);
    try std.testing.expectEqual(@as(usize, 2), res.unitBreakdown[1].count);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), res.unitBreakdown[1].sum, 0.001);

    // Verify rendered `<exhaustive_aggregation>` block even under a tight 300-token cap!
    const block = try renderExhaustiveAggregationBlock(allocator, &res, 40, 220);
    defer allocator.free(block);
    try std.testing.expect(std.mem.indexOf(u8, block, "<exhaustive_aggregation>") != null);
    try std.testing.expect(std.mem.indexOf(u8, block, "40 across 40 distinct sessions") != null);
    try std.testing.expect(std.mem.indexOf(u8, block, "usd: count=38, sum=7410") != null);
    try std.testing.expect(std.mem.indexOf(u8, block, "hours: count=2, sum=10") != null);
}

test "aggregation: runtime memory.aggregate and memory.retrieve/answer with thinkingMode aggregative and auto across 36 sessions under 300-token budget" {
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

    var mem_store = in_memory.InMemoryAdapter.init(allocator);
    defer mem_store.deinit();

    var lattice_db_path: ?[]u8 = null;
    defer if (lattice_db_path) |p| allocator.free(p);
    var lattice_state: if (build_options.enable_lattice) ?lattice_storage.LatticeAdapter else void = if (build_options.enable_lattice) null else {};
    defer if (comptime build_options.enable_lattice) {
        if (lattice_state) |*ls| ls.deinit();
    };

    const store: storage.Adapter = if (comptime build_options.enable_lattice) blk: {
        const db_p = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/agg_rt.lattice", .{tmp.sub_path[0..]});
        lattice_db_path = db_p;
        lattice_state = try lattice_storage.LatticeAdapter.open(allocator, db_p, .{ .io = io });
        break :blk lattice_state.?.adapter();
    } else mem_store.adapter();

    try schema.ensure(allocator, store);
    var rt = runtime_mod.Runtime.initWithOptions(store, protocol.Health.default(), .{ .io = io });
    defer rt.deinit();

    // Populate 36 distinct sessions via `memory.remember`, plus explicit `Fact` nodes linked via `EVIDENCED_BY`
    // to each session's `Message` so deduplication across `Fact` + `Message` is verified end-to-end!
    var expected_sum: i64 = 0;
    for (1..37) |idx| {
        const amt: i64 = @as(i64, @intCast(idx)) * 10;
        expected_sum += amt;
        const month: usize = if (idx <= 28) 3 else 4;
        const day: usize = ((idx - 1) % 28) + 1;

        const rem_req = try std.fmt.allocPrint(
            allocator,
            "{{\"jsonrpc\":\"2.0\",\"id\":\"rem_{d}\",\"method\":\"memory.remember\",\"params\":{{" ++
                "\"sessionId\":\"s_agg_{d:0>2}\",\"scope\":{{\"userId\":\"u_rt_agg\",\"projectId\":\"p_rt_agg\"}}," ++
                "\"extract\":false," ++
                "\"messages\":[{{\"role\":\"user\",\"createdAt\":\"2026-{d:0>2}-{d:0>2}T09:00:00Z\"," ++
                "\"content\":\"Paid ${d} for staging cluster node reservation batch {d} and saved detailed telemetry log.\"}}]" ++
                "}}}}",
            .{ idx, idx, month, day, amt, idx },
        );
        defer allocator.free(rem_req);
        const rem_resp = try rt.dispatch(allocator, rem_req);
        defer allocator.free(rem_resp);

        var parsed_rem = try std.json.parseFromSlice(Value, allocator, rem_resp, .{});
        defer parsed_rem.deinit();
        const msg_qid = parsed_rem.value.object.get("result").?.object.get("messageQids").?.array.items[0].string;

        const fact_qid = try std.fmt.allocPrint(allocator, "q_fact_agg_{d}", .{idx});
        defer allocator.free(fact_qid);
        const edge_qid = try std.fmt.allocPrint(allocator, "q_edge_agg_{d}", .{idx});
        defer allocator.free(edge_qid);
        const fact_props = try std.fmt.allocPrint(
            allocator,
            "{{\"kind\":\"fact\",\"slotKey\":\"infra.staging_cluster_cost\",\"aggregationMode\":\"multi_value\"," ++
                "\"text\":\"Staging cluster node reservation cost ${d}\",\"value\":\"${d}\"," ++
                "\"numericValue\":{d},\"unit\":\"usd\",\"state\":\"current\"," ++
                "\"validFrom\":\"2026-{d:0>2}-{d:0>2}T09:00:00Z\",\"evidenceQid\":\"{s}\",\"quote\":\"Paid ${d}\"," ++
                "\"userId\":\"u_rt_agg\",\"projectId\":\"p_rt_agg\",\"deleted\":false}}",
            .{ amt, amt, amt, month, day, msg_qid, amt },
        );
        defer allocator.free(fact_props);
        try store.putNode(.{ .qid = fact_qid, .label = "Fact", .properties_json = fact_props });
        try store.putEdge(.{ .qid = edge_qid, .from_qid = fact_qid, .to_qid = msg_qid, .edge_type = "EVIDENCED_BY", .properties_json = "{}" });
    }

    // Add an unrelated distractor session so query filtering is verified too.
    {
        const dist_resp = try rt.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"rem_dist\",\"method\":\"memory.remember\",\"params\":{" ++
                "\"sessionId\":\"s_dist\",\"scope\":{\"userId\":\"u_rt_agg\",\"projectId\":\"p_rt_agg\"}," ++
                "\"extract\":false," ++
                "\"messages\":[{\"role\":\"user\",\"createdAt\":\"2026-04-15T11:00:00Z\",\"content\":\"Paid $75 for team bakery snacks.\"}]}}",
        );
        defer allocator.free(dist_resp);
    }

    // 1. Test `memory.aggregate` RPC directly.
    {
        const agg_resp = try rt.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"agg_rpc\",\"method\":\"memory.aggregate\",\"params\":{" ++
                "\"scope\":{\"userId\":\"u_rt_agg\",\"projectId\":\"p_rt_agg\"}," ++
                "\"query\":\"How much did we spend on staging cluster in total?\"}}",
        );
        defer allocator.free(agg_resp);
        var parsed_agg = try std.json.parseFromSlice(Value, allocator, agg_resp, .{});
        defer parsed_agg.deinit();
        const ares = parsed_agg.value.object.get("result").?.object;
        try std.testing.expectEqual(@as(i64, 36), ares.get("matchedCount").?.integer);
        try std.testing.expectEqual(@as(i64, 36), ares.get("sessionCount").?.integer);
        try std.testing.expectEqual(@as(i64, 36), ares.get("numericCount").?.integer);
        const got_sum: f64 = switch (ares.get("numericSum").?) {
            .float => |f| f,
            .integer => |i| @floatFromInt(i),
            else => 0.0,
        };
        try std.testing.expectApproxEqAbs(@as(f64, @floatFromInt(expected_sum)), got_sum, 0.001);
        if (comptime build_options.enable_lattice) {
            try std.testing.expectEqual(true, ares.get("usedNativeCypher").?.bool);
        }
    }

    // 2. Test `memory.retrieve` with a tight 300-token budget and `thinkingMode: "aggregative"`:
    //    `<exhaustive_aggregation>` must appear with exact count=36 and sum=6660 while staying within 300 tokens!
    {
        const ret_resp = try rt.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"ret_agg\",\"method\":\"memory.retrieve\",\"params\":{" ++
                "\"scope\":{\"userId\":\"u_rt_agg\",\"projectId\":\"p_rt_agg\"}," ++
                "\"query\":\"How many staging cluster reservations and what was the total spend?\"," ++
                "\"mode\":\"fts\",\"budgetTokens\":300," ++
                "\"options\":{\"thinkingMode\":\"aggregative\",\"includeDebug\":true}}}",
        );
        defer allocator.free(ret_resp);
        var parsed_ret = try std.json.parseFromSlice(Value, allocator, ret_resp, .{});
        defer parsed_ret.deinit();
        const rres = parsed_ret.value.object.get("result").?.object;
        const prompt = rres.get("prompt").?.string;
        const tok_est = rres.get("tokenEstimate").?.integer;
        try std.testing.expect(tok_est <= 300);
        try std.testing.expect(std.mem.indexOf(u8, prompt, "<exhaustive_aggregation>") != null);
        try std.testing.expect(std.mem.indexOf(u8, prompt, "36 across 36 distinct sessions") != null);
        try std.testing.expect(std.mem.indexOf(u8, prompt, "usd: count=36, sum=6660") != null);
    }

    // 3. Test `thinkingMode: "auto"` on `memory.retrieve` and `memory.answer`: automatically prepends `<exhaustive_aggregation>`.
    {
        const auto_resp = try rt.dispatch(
            allocator,
            "{\"jsonrpc\":\"2.0\",\"id\":\"ret_auto_agg\",\"method\":\"memory.retrieve\",\"params\":{" ++
                "\"scope\":{\"userId\":\"u_rt_agg\",\"projectId\":\"p_rt_agg\"}," ++
                "\"query\":\"How much did we spend on staging cluster in total?\"," ++
                "\"mode\":\"fts\",\"budgetTokens\":800," ++
                "\"options\":{\"thinkingMode\":\"auto\"}}}",
        );
        defer allocator.free(auto_resp);
        try std.testing.expect(std.mem.indexOf(u8, auto_resp, "<exhaustive_aggregation>") != null);
        try std.testing.expect(std.mem.indexOf(u8, auto_resp, "sum=6660") != null);
    }
}

test "extractPrimaryQuantity handles trailing currency prefixes without out-of-bounds read" {
    try std.testing.expect(extractPrimaryQuantity("$") == null);
    try std.testing.expect(extractPrimaryQuantity("shell prompt $") == null);
    try std.testing.expect(extractPrimaryQuantity("budget USD") == null);
    try std.testing.expect(extractPrimaryQuantity("price € ") == null);
    const parsed = extractPrimaryQuantity("total $42.50 spent in shell $").?;
    try std.testing.expectApproxEqAbs(@as(f64, 42.5), parsed.value, 0.001);
    try std.testing.expectEqualStrings("usd", parsed.unit.?);
}
