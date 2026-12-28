//! Proleptic Gregorian calendar arithmetic, ISO-8601 date validation, and
//! grounded temporal span formatting.
//!
//! Natural-language temporal recognition lives in the ER/LLM provider layer
//! (`providers.resolveTemporalExpressions` and `fact_extraction`), never in
//! hardcoded phrase or holiday tables. Everything here is pure calendar math
//! and deterministic validation over caller-supplied dates (`time.validAt`).
const std = @import("std");

pub const CivilDate = struct {
    year: i32,
    month: u8,
    day: u8,

    pub fn eql(self: CivilDate, other: CivilDate) bool {
        return self.year == other.year and self.month == other.month and self.day == other.day;
    }
};

/// The `YYYY-MM-DD` prefix of an ISO-8601 timestamp.
pub fn parseIsoDate(timestamp: []const u8) !CivilDate {
    if (timestamp.len < 10 or timestamp[4] != '-' or timestamp[7] != '-') return error.InvalidDate;
    for ([_]usize{ 0, 1, 2, 3, 5, 6, 8, 9 }) |index| {
        if (!std.ascii.isDigit(timestamp[index])) return error.InvalidDate;
    }
    const year = try std.fmt.parseInt(i32, timestamp[0..4], 10);
    const month = try std.fmt.parseInt(u8, timestamp[5..7], 10);
    const day = try std.fmt.parseInt(u8, timestamp[8..10], 10);
    if (month < 1 or month > 12) return error.InvalidDate;
    if (day < 1 or day > daysInMonth(year, month)) return error.InvalidDate;
    return .{ .year = year, .month = month, .day = day };
}

/// Days since 1970-01-01 in the proleptic Gregorian calendar.
pub fn daysFromCivil(date: CivilDate) i64 {
    const month: i64 = date.month;
    const year: i64 = if (month <= 2) @as(i64, date.year) - 1 else date.year;
    const era = @divFloor(year, 400);
    const year_of_era = year - era * 400;
    const shifted_month = @mod(month + 9, 12);
    const day_of_year = @divFloor(153 * shifted_month + 2, 5) + @as(i64, date.day) - 1;
    const day_of_era = year_of_era * 365 + @divFloor(year_of_era, 4) - @divFloor(year_of_era, 100) + day_of_year;
    return era * 146097 + day_of_era - 719468;
}

/// Inverse of `daysFromCivil`.
pub fn civilFromDays(days: i64) CivilDate {
    const z = days + 719468;
    const era = @divFloor(z, 146097);
    const day_of_era = z - era * 146097;
    const year_of_era = @divFloor(day_of_era - @divFloor(day_of_era, 1460) + @divFloor(day_of_era, 36524) - @divFloor(day_of_era, 146096), 365);
    const day_of_year = day_of_era - (365 * year_of_era + @divFloor(year_of_era, 4) - @divFloor(year_of_era, 100));
    const shifted_month = @divFloor(5 * day_of_year + 2, 153);
    const day = day_of_year - @divFloor(153 * shifted_month + 2, 5) + 1;
    const month = if (shifted_month < 10) shifted_month + 3 else shifted_month - 9;
    const year = year_of_era + era * 400 + @as(i64, if (month <= 2) 1 else 0);
    return .{ .year = @intCast(year), .month = @intCast(month), .day = @intCast(day) };
}

pub fn addDays(date: CivilDate, days: i64) CivilDate {
    return civilFromDays(daysFromCivil(date) + days);
}

/// Calendar month shift. The day is clamped to the target month, so
/// 2024-03-31 minus one month is 2024-02-29 and 2024-02-29 minus twelve
/// months is 2023-02-28.
pub fn addMonths(date: CivilDate, months: i64) CivilDate {
    const index = @as(i64, date.year) * 12 + @as(i64, date.month) - 1 + months;
    const year: i32 = @intCast(@divFloor(index, 12));
    const month: u8 = @intCast(@mod(index, 12) + 1);
    return .{ .year = year, .month = month, .day = @min(date.day, daysInMonth(year, month)) };
}

/// 0 = Monday ... 6 = Sunday.
pub fn isoWeekday(date: CivilDate) u8 {
    // 1970-01-01 was a Thursday.
    return @intCast(@mod(daysFromCivil(date) + 3, 7));
}

const weekday_names = [_][]const u8{ "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday" };

pub fn weekdayName(date: CivilDate) []const u8 {
    return weekday_names[isoWeekday(date)];
}

pub fn daysInMonth(year: i32, month: u8) u8 {
    return switch (month) {
        1, 3, 5, 7, 8, 10, 12 => 31,
        4, 6, 9, 11 => 30,
        2 => if (isLeapYear(year)) 29 else 28,
        else => 30,
    };
}

pub fn isLeapYear(year: i32) bool {
    return @mod(year, 4) == 0 and (@mod(year, 100) != 0 or @mod(year, 400) == 0);
}

/// Dates outside years 1..9999 cannot be written as `YYYY-MM-DD`.
pub fn writable(date: CivilDate) bool {
    return date.year >= 1 and date.year <= 9999;
}

/// `YYYY-MM-DD`.
pub fn writeDate(out: *std.Io.Writer, date: CivilDate) !void {
    try out.print("{d:0>4}-{d:0>2}-{d:0>2}", .{ @as(u32, @intCast(date.year)), date.month, date.day });
}

/// `YYYY-MM-DD (Ddd)`.
pub fn writeDayWithWeekday(out: *std.Io.Writer, date: CivilDate) !void {
    try writeDate(out, date);
    try out.print(" ({s})", .{weekdayName(date)[0..3]});
}

/// Distance of `date` from `current` for a session header: `today`, then
/// `N days ago` under 60 days, `~N months (D days) ago` under two years, and
/// `~N years (D days) ago` beyond. Dates after `current` read `in N days`.
pub fn writeOffset(out: *std.Io.Writer, date: CivilDate, current: CivilDate) !void {
    const delta = daysFromCivil(current) - daysFromCivil(date);
    if (delta == 0) return out.writeAll("today");
    const days: u64 = @abs(delta);
    if (delta < 0) try out.writeAll("in ");
    if (days < 60) {
        try out.print("{d} day{s}", .{ days, if (days == 1) "" else "s" });
    } else if (days < 730) {
        // Mean Gregorian month: 365.2425 / 12 days.
        const months: u64 = @intFromFloat(@round(@as(f64, @floatFromInt(days)) / 30.436875));
        try out.print("~{d} months ({d} days)", .{ months, days });
    } else {
        const years: u64 = @intFromFloat(@round(@as(f64, @floatFromInt(days)) / 365.2425));
        try out.print("~{d} years ({d} days)", .{ years, days });
    }
    if (delta > 0) try out.writeAll(" ago");
}

/// An inclusive span of days that a time reference points at.
pub const Window = struct { start: CivilDate, end: CivilDate };

/// Whether `date` falls inside `window`, ends included.
pub fn windowContains(window: Window, date: CivilDate) bool {
    const day = daysFromCivil(date);
    return day >= daysFromCivil(window.start) and day <= daysFromCivil(window.end);
}

/// A window wider than this says too little about when something happened to
/// be worth anchoring retrieval on (`this year`, `in 2023`).
pub const max_window_days: i64 = 92;

/// Default symmetric slack around an approximate date (`max(1, |current - date| / 7)`).
pub fn aroundWindow(date: CivilDate, current: CivilDate) Window {
    const distance = @abs(daysFromCivil(current) - daysFromCivil(date));
    const slack: i64 = @intCast(@max(1, distance / 7));
    return .{ .start = addDays(date, -slack), .end = addDays(date, slack) };
}

pub const Resolution = union(enum) {
    /// An exact calendar day.
    day: CivilDate,
    /// An approximate day with surrounding slack.
    around: CivilDate,
    /// An inclusive date range (`start <= end`).
    range: struct { start: CivilDate, end: CivilDate },

    pub fn isWritable(self: Resolution) bool {
        return switch (self) {
            .day, .around => |date| writable(date),
            .range => |span| writable(span.start) and writable(span.end) and daysFromCivil(span.start) <= daysFromCivil(span.end),
        };
    }

    pub fn write(self: Resolution, out: *std.Io.Writer) !void {
        switch (self) {
            .day => |date| try writeDayWithWeekday(out, date),
            .around => |date| {
                try out.writeAll("around ");
                try writeDayWithWeekday(out, date);
            },
            .range => |span| {
                if (span.start.eql(span.end)) return writeDayWithWeekday(out, span.start);
                try writeDate(out, span.start);
                try out.writeAll(" to ");
                try writeDate(out, span.end);
            },
        }
    }
};

/// A grounded temporal expression in a query: the verbatim surface span, its
/// resolved ISO calendar value, and the bounded retrieval window (if narrow
/// enough and distinct from `current`).
pub const NamedTime = struct {
    phrase: []const u8,
    value: Resolution,
    /// Null for `today` (`start == current == end`) and for spans wider than
    /// `max_window_days`, which say too little to anchor retrieval on.
    window: ?Window,

    pub fn relation(self: NamedTime, date: CivilDate) enum { is, near, within } {
        return switch (self.value) {
            .day => .is,
            .around => |day| if (day.eql(date)) .is else .near,
            .range => |span| if (span.start.eql(span.end)) .is else .within,
        };
    }
};

/// Validates and constructs a `NamedTime` against `current`.
pub fn makeNamedTime(
    phrase: []const u8,
    value: Resolution,
    explicit_window: ?Window,
    current: CivilDate,
) ?NamedTime {
    if (phrase.len == 0 or !writable(current) or !value.isWritable()) return null;
    const raw_window: Window = if (explicit_window) |w| blk: {
        if (!writable(w.start) or !writable(w.end) or daysFromCivil(w.end) < daysFromCivil(w.start)) return null;
        break :blk w;
    } else switch (value) {
        .day => |date| .{ .start = date, .end = date },
        .around => |date| aroundWindow(date, current),
        .range => |span| .{ .start = span.start, .end = span.end },
    };

    const today = daysFromCivil(current);
    const from = daysFromCivil(raw_window.start);
    const to = daysFromCivil(raw_window.end);
    const window: ?Window = if ((from == today and to == today) or to < from or to - from + 1 > max_window_days)
        null
    else
        raw_window;

    return .{
        .phrase = phrase,
        .value = value,
        .window = window,
    };
}

/// Formats validated `NamedTime` entries for the `Time references:` prompt line,
/// e.g. `"last month" = 2023-04-01 to 2023-04-30; "yesterday" = 2023-05-29 (Mon)`,
/// or `null` when `named` is empty.
pub fn formatTimeReferences(allocator: std.mem.Allocator, named: []const NamedTime) !?[]u8 {
    if (named.len == 0) return null;
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    for (named, 0..) |time, position| {
        if (position > 0) try out.writer.writeAll("; ");
        try out.writer.print("\"{s}\" = ", .{time.phrase});
        try time.value.write(&out.writer);
    }
    return try out.toOwnedSlice();
}

/// Extracts deduplicated retrieval windows from `named`. Caller owns the slice.
pub fn windowsFromNamedTimes(allocator: std.mem.Allocator, named: []const NamedTime) ![]Window {
    var windows = std.ArrayList(Window).empty;
    errdefer windows.deinit(allocator);
    for (named) |time| {
        const window = time.window orelse continue;
        const repeated = for (windows.items) |seen| {
            if (seen.start.eql(window.start) and seen.end.eql(window.end)) break true;
        } else false;
        if (!repeated) try windows.append(allocator, window);
    }
    return windows.toOwnedSlice(allocator);
}

fn isIsoTokenBoundary(byte: u8) bool {
    return !std.ascii.isAlphanumeric(byte) and byte != '-' and byte != '_';
}

/// Offline fallback when no ER/LLM provider is configured: extracts only
/// explicit ISO-8601 `YYYY-MM-DD` and `YYYY-MM` date literals in `query`.
/// Contains zero natural-language vocabulary or hardcoded phrase rules.
pub fn extractIsoLiteralNamedTimes(
    arena: std.mem.Allocator,
    query: []const u8,
    current: CivilDate,
) ![]NamedTime {
    if (!writable(current) or query.len < 7) return &.{};
    var named = std.ArrayList(NamedTime).empty;
    var i: usize = 0;
    while (i + 7 <= query.len) {
        if (i > 0 and !isIsoTokenBoundary(query[i - 1])) {
            i += 1;
            continue;
        }
        // Try `YYYY-MM-DD` first.
        if (i + 10 <= query.len and (i + 10 == query.len or isIsoTokenBoundary(query[i + 10]))) {
            if (parseIsoDate(query[i .. i + 10]) catch null) |date| {
                if (date.year >= 1900 and date.year <= 2999) {
                    const phrase = try arena.dupe(u8, query[i .. i + 10]);
                    if (!containsPhrase(named.items, phrase)) {
                        if (makeNamedTime(phrase, .{ .day = date }, null, current)) |item| {
                            try named.append(arena, item);
                        }
                    }
                    i += 10;
                    continue;
                }
            }
        }
        // Otherwise try `YYYY-MM`.
        if ((i + 7 == query.len or isIsoTokenBoundary(query[i + 7])) and query[i + 4] == '-') {
            const digits_ok = std.ascii.isDigit(query[i]) and
                std.ascii.isDigit(query[i + 1]) and
                std.ascii.isDigit(query[i + 2]) and
                std.ascii.isDigit(query[i + 3]) and
                std.ascii.isDigit(query[i + 5]) and
                std.ascii.isDigit(query[i + 6]);
            if (digits_ok) {
                const year = std.fmt.parseInt(i32, query[i .. i + 4], 10) catch 0;
                const month = std.fmt.parseInt(u8, query[i + 5 .. i + 7], 10) catch 0;
                if (year >= 1900 and year <= 2999 and month >= 1 and month <= 12) {
                    const start = CivilDate{ .year = year, .month = month, .day = 1 };
                    const end = CivilDate{ .year = year, .month = month, .day = daysInMonth(year, month) };
                    const phrase = try arena.dupe(u8, query[i .. i + 7]);
                    if (!containsPhrase(named.items, phrase)) {
                        if (makeNamedTime(phrase, .{ .range = .{ .start = start, .end = end } }, null, current)) |item| {
                            try named.append(arena, item);
                        }
                    }
                    i += 7;
                    continue;
                }
            }
        }
        i += 1;
    }
    return named.items;
}

fn containsPhrase(items: []const NamedTime, phrase: []const u8) bool {
    for (items) |seen| {
        if (std.ascii.eqlIgnoreCase(seen.phrase, phrase)) return true;
    }
    return false;
}

fn testDate(text: []const u8) CivilDate {
    return parseIsoDate(text) catch unreachable;
}

fn expectOffset(date: []const u8, current: []const u8, expected: []const u8) !void {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try writeOffset(&out.writer, testDate(date), testDate(current));
    try std.testing.expectEqualStrings(expected, out.written());
}

test "civil date arithmetic round-trips and clamps month ends" {
    for ([_][]const u8{ "1970-01-01", "2000-02-29", "2023-12-31", "2024-02-29", "2100-03-01", "1969-12-31" }) |text| {
        const date = testDate(text);
        try std.testing.expect(civilFromDays(daysFromCivil(date)).eql(date));
    }
    try std.testing.expectEqualStrings("Tuesday", weekdayName(testDate("2023-05-30")));
    try std.testing.expectEqualStrings("Thursday", weekdayName(testDate("1970-01-01")));
    try std.testing.expect(addDays(testDate("2024-03-01"), -1).eql(testDate("2024-02-29")));
    try std.testing.expect(addDays(testDate("2023-03-01"), -1).eql(testDate("2023-02-28")));
    try std.testing.expect(addMonths(testDate("2024-03-31"), -1).eql(testDate("2024-02-29")));
    try std.testing.expect(addMonths(testDate("2023-03-31"), -1).eql(testDate("2023-02-28")));
    try std.testing.expect(addMonths(testDate("2024-02-29"), -12).eql(testDate("2023-02-28")));
    try std.testing.expect(addMonths(testDate("2023-01-15"), -1).eql(testDate("2022-12-15")));
    try std.testing.expect(addMonths(testDate("2023-05-31"), -3).eql(testDate("2023-02-28")));
    try std.testing.expectError(error.InvalidDate, parseIsoDate("2023-02-29"));
    try std.testing.expectError(error.InvalidDate, parseIsoDate("-123-05-01"));
    try std.testing.expectError(error.InvalidDate, parseIsoDate("2023-13-01"));
}

test "session offsets use days, then months, then years" {
    try expectOffset("2023-05-30", "2023-05-30", "today");
    try expectOffset("2023-05-29", "2023-05-30", "1 day ago");
    try expectOffset("2023-05-20", "2023-05-30", "10 days ago");
    try expectOffset("2023-04-01", "2023-05-30", "59 days ago");
    try expectOffset("2023-03-31", "2023-05-30", "~2 months (60 days) ago");
    try expectOffset("2023-02-21", "2023-05-30", "~3 months (98 days) ago");
    try expectOffset("2022-05-30", "2023-05-30", "~12 months (365 days) ago");
    try expectOffset("2021-05-31", "2023-05-30", "~24 months (729 days) ago");
    try expectOffset("2021-05-30", "2023-05-30", "~2 years (730 days) ago");
    // 2024 is a leap year: Feb 28 to Mar 1 is two days.
    try expectOffset("2024-02-28", "2024-03-01", "2 days ago");
    try expectOffset("2023-06-02", "2023-05-30", "in 3 days");
}

test "makeNamedTime validates bounds, widens around dates, and drops today or oversized windows" {
    const current = testDate("2023-05-30");

    const exact = makeNamedTime("last Saturday", .{ .day = testDate("2023-05-27") }, null, current).?;
    try std.testing.expect(exact.relation(testDate("2023-05-27")) == .is);
    try std.testing.expect(exact.window.?.start.eql(testDate("2023-05-27")));
    try std.testing.expect(exact.window.?.end.eql(testDate("2023-05-27")));

    const approx = makeNamedTime("two weeks ago", .{ .around = testDate("2023-05-16") }, null, current).?;
    try std.testing.expect(approx.relation(testDate("2023-05-16")) == .is);
    try std.testing.expect(approx.relation(testDate("2023-05-17")) == .near);
    try std.testing.expect(approx.window.?.start.eql(testDate("2023-05-14")));
    try std.testing.expect(approx.window.?.end.eql(testDate("2023-05-18")));

    const today_ref = makeNamedTime("today", .{ .day = current }, null, current).?;
    try std.testing.expect(today_ref.window == null);

    const wide_ref = makeNamedTime("since the start of the year", .{ .range = .{
        .start = testDate("2023-01-01"),
        .end = current,
    } }, null, current).?;
    try std.testing.expect(wide_ref.window == null);

    // Inverted ranges are rejected.
    try std.testing.expect(makeNamedTime("bad", .{ .range = .{
        .start = testDate("2023-05-10"),
        .end = testDate("2023-05-01"),
    } }, null, current) == null);

    const formatted = (try formatTimeReferences(std.testing.allocator, &.{ exact, approx, today_ref })).?;
    defer std.testing.allocator.free(formatted);
    try std.testing.expectEqualStrings(
        "\"last Saturday\" = 2023-05-27 (Sat); \"two weeks ago\" = around 2023-05-16 (Tue); \"today\" = 2023-05-30 (Tue)",
        formatted,
    );

    const windows = try windowsFromNamedTimes(std.testing.allocator, &.{ exact, approx, today_ref, wide_ref });
    defer std.testing.allocator.free(windows);
    try std.testing.expectEqual(@as(usize, 2), windows.len);
    try std.testing.expect(windowContains(windows[1], testDate("2023-05-15")));
    try std.testing.expect(!windowContains(windows[1], testDate("2023-05-19")));
}

test "offline ISO literal extraction parses only well-bounded ISO-8601 dates" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const current = testDate("2023-05-30");

    const found = try extractIsoLiteralNamedTimes(
        arena_state.allocator(),
        "Compare logs from 2023-05-14 and 2023-04 against form 2023-01-281, id 12023-01-28, and 2023-02-30.",
        current,
    );
    try std.testing.expectEqual(@as(usize, 2), found.len);
    try std.testing.expectEqualStrings("2023-05-14", found[0].phrase);
    try std.testing.expect(found[0].window.?.start.eql(testDate("2023-05-14")));
    try std.testing.expectEqualStrings("2023-04", found[1].phrase);
    try std.testing.expect(found[1].window.?.start.eql(testDate("2023-04-01")));
    try std.testing.expect(found[1].window.?.end.eql(testDate("2023-04-30")));
}
