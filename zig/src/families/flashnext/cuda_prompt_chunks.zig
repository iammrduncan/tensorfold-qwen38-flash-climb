//! Where a prompt's chunks end.
const std = @import("std");

/// A chunk ends at its cap or the next cache mark; a short final tail shares rows with its predecessor.
pub fn planStop(chunk: usize, total: usize, at: usize, marks: []const u32, tail: usize) usize {
    var stop = @min(total, at + chunk);
    if (tail > 0 and stop < total and total - stop < tail) {
        const half = (total - at + 1) / 2;
        const even = (half + 15) / 16 * 16;
        stop = at + @min(even, chunk);
    }
    for (marks) |m| if (m > at and m < stop) {
        stop = m;
        break;
    };
    return stop;
}

/// Start a long solo prompt with a short pass, then use the full pass size.
pub fn firstPassRows(rows: usize, total: usize, at: usize, busy: usize) usize {
    if (at == 0 and rows > busy and total > rows) return @min(rows, 2048);
    return rows;
}

fn plan(chunk: usize, total: usize, marks: []const u32, tail: usize, out: []usize) []usize {
    var at: usize = 0;
    var n: usize = 0;
    while (at < total) : (n += 1) {
        const stop = planStop(chunk, total, at, marks, tail);
        out[n] = stop - at;
        at = stop;
    }
    return out[0..n];
}

test "the tail rule evens out a short last chunk and leaves the rest alone" {
    var buf: [16]usize = undefined;
    try std.testing.expectEqualSlices(usize, &.{ 3072, 3072, 3072, 3072, 193 }, plan(3072, 12481, &.{}, 0, &buf));
    try std.testing.expectEqualSlices(usize, &.{ 3072, 3072, 3072, 1648, 1617 }, plan(3072, 12481, &.{}, 512, &buf));
    try std.testing.expectEqualSlices(usize, &.{ 3072, 3072, 3072, 3072, 600 }, plan(3072, 12888, &.{}, 512, &buf));
    try std.testing.expectEqualSlices(usize, &.{ 3072, 3072 }, plan(3072, 6144, &.{}, 512, &buf));
    try std.testing.expectEqualSlices(usize, &.{100}, plan(3072, 100, &.{}, 512, &buf));
    try std.testing.expectEqualSlices(usize, &.{ 3072, 1584, 1584 }, plan(3072, 6240, &.{}, 512, &buf));
    // a cache mark still cuts a chunk, and the chunks after it are planned afresh
    try std.testing.expectEqualSlices(usize, &.{ 1000, 3072, 1616, 1612 }, plan(3072, 7300, &.{1000}, 512, &buf));
}

test "tail chunks fit v1.2.3 scratch and preserve every row and cache mark" {
    for ([_]usize{ 1, 16, 256, 1536, 3072 }) |chunk| {
        for (0..3 * chunk + 17) |total| {
            var at: usize = 0;
            while (at < total) {
                const stop = planStop(chunk, total, at, &.{}, 512);
                try std.testing.expect(stop > at and stop <= total and stop - at <= chunk);
                at = stop;
            }
            try std.testing.expectEqual(total, at);
        }
    }
    const marks = [_]u32{ 100, 900, 3000 };
    var at: usize = 0;
    var marked: usize = 0;
    while (at < 3301) {
        const stop = planStop(1536, 3301, at, &marks, 512);
        for (marks) |m| {
            try std.testing.expect(!(at < m and m < stop));
            if (stop == m) marked += 1;
        }
        at = stop;
    }
    try std.testing.expectEqual(marks.len, marked);
}

test "only long solo prompts use a short initial pass" {
    try std.testing.expectEqual(@as(usize, 2048), firstPassRows(8192, 32768, 0, 1536));
    try std.testing.expectEqual(@as(usize, 8192), firstPassRows(8192, 8192, 0, 1536));
    try std.testing.expectEqual(@as(usize, 8192), firstPassRows(8192, 32768, 2048, 1536));
    try std.testing.expectEqual(@as(usize, 1536), firstPassRows(1536, 32768, 0, 1536));
}
