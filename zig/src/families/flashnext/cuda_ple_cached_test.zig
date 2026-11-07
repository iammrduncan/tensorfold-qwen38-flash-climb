//! The positional reader returns the mapping's rows, bit for bit, however they were asked for.
const std = @import("std");
const ple = @import("cuda_ple.zig");
const fixture = @import("cuda_ple_nvfp4_test.zig").fixture;
const a = std.testing.allocator;
const io = std.testing.io;

test "NVFP4 rows read by pread equal the mapped rows, cold, ahead and after eviction" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try fixture(tmp.dir, true);
    const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(path);
    var g = try ple.Ngram.init(a, io, path);
    defer g.deinit();
    if (g.reader) |r| r.destroy();
    g.reader = null;
    g.read_mode = .mmap;
    var tokens: [513]u32 = undefined;
    for (&tokens, 0..) |*v, i| v.* = @intCast((i * 11 + 3) % 100);
    var want: [513 * 32]u16 = undefined;
    var want_xs: [513]f32 = undefined;
    var want_hist = [_]i64{99};
    try g.rows(&want_hist, &tokens, &want, &want_xs);

    try g.openReader(io);
    const rd = g.reader.?;
    var got: [513 * 32]u16 = undefined;
    var got_xs: [513]f32 = undefined;
    // cold: every row from the file
    @memset(&got, 0xdead);
    var hist = [_]i64{99};
    try g.rows(&hist, &tokens, &got, &got_xs);
    try std.testing.expectEqualSlices(u16, &want, &got);
    try std.testing.expectEqualSlices(f32, &want_xs, &got_xs);
    try std.testing.expectEqualSlices(i64, &want_hist, &hist);
    const cold = rd.take();
    try std.testing.expect(cold.own > 0);
    // warm: the same rows from the cache
    @memset(&got, 0xdead);
    hist = .{99};
    try g.rows(&hist, &tokens, &got, &got_xs);
    try std.testing.expectEqualSlices(u16, &want, &got);
    const warm = rd.take();
    try std.testing.expectEqual(@as(u64, 0), warm.own);
    try std.testing.expect(warm.hits > 0);
    // A fresh reader's cache is filled ahead, then gathered with no reads of its own.
    g.reader = null;
    rd.destroy();
    try g.openReader(io);
    const rd2 = g.reader.?;
    g.aheadChunk(&[_]i64{99}, tokens[0..300]);
    g.ahead_thread.?.join();
    g.ahead_thread = null;
    rd2.drain();
    _ = rd2.take();
    @memset(&got, 0xdead);
    hist = .{99};
    try g.rows(&hist, tokens[0..300], got[0 .. 300 * 32], got_xs[0..300]);
    try std.testing.expectEqualSlices(u16, want[0 .. 300 * 32], got[0 .. 300 * 32]);
    try std.testing.expectEqual(@as(u64, 0), rd2.take().own);
    // the decode read-ahead pushes tokens with a lane's moving history
    var ahead: ple.Ahead = .{ .g = &g };
    ahead.lane(0, &[_]i64{tokens[299]});
    for (tokens[300..310]) |t| ahead.push(0, t);
    ahead.flush();
    rd2.drain();
    var hist2 = [_]i64{99};
    try g.rows(&hist2, tokens[0..300], got[0 .. 300 * 32], got_xs[0..300]);
    _ = rd2.take();
    @memset(&got, 0xdead);
    try g.rows(&hist2, tokens[300..310], got[0 .. 10 * 32], got_xs[0..10]);
    try std.testing.expectEqualSlices(u16, want[300 * 32 .. 310 * 32], got[0 .. 10 * 32]);
    try std.testing.expectEqual(@as(u64, 0), rd2.take().own);
}

test "NVFP4 rows read by pread stay exact when slots collide" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try fixture(tmp.dir, true);
    const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(path);
    var g = try ple.Ngram.init(a, io, path);
    defer g.deinit();
    if (g.reader) |r| r.destroy();
    g.reader = null;
    g.read_mode = .mmap;
    var tokens: [257]u32 = undefined;
    for (&tokens, 0..) |*v, i| v.* = @intCast((i * 7 + 1) % 100);
    var want: [257 * 32]u16 = undefined;
    var want_xs: [257]f32 = undefined;
    var h0 = [_]i64{99};
    try g.rows(&h0, &tokens, &want, &want_xs);
    // two slots for every row of the table: nearly every read evicts another
    const reader = @import("cuda_ple_cached.zig");
    var paths = [_][:0]const u8{g.files.items[0].file.path};
    const base = @intFromPtr(g.files.items[0].file.map.memory.ptr);
    var shards: [2]reader.Shard = undefined;
    for (g.tables[0..2], &shards) |t, *s| s.* = .{ .file = 0, .codes_at = @intFromPtr(t.codes.ptr) - base, .scales_at = @intFromPtr(t.scales.ptr) - base };
    g.reader = try reader.Reader.create(a, io, &paths, &shards, g.hash.starts[0..3], 8, 1, 2, 8);
    var got: [257 * 32]u16 = undefined;
    var got_xs: [257]f32 = undefined;
    for (0..3) |_| {
        var h = [_]i64{99};
        @memset(&got, 0xdead);
        try g.rows(&h, &tokens, &got, &got_xs);
        try std.testing.expectEqualSlices(u16, &want, &got);
        g.reader.?.prefetch(&.{ 0, 1, 2, 3, 4, 5, 6, 7 });
    }
}

test "NVFP4 rows read by pread: a failed read leaves that row to the mapping and the others are still gathered" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try fixture(tmp.dir, true);
    const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(path);
    var g = try ple.Ngram.init(a, io, path);
    defer g.deinit();
    if (g.reader) |r| r.destroy();
    g.reader = null;
    g.read_mode = .mmap;
    var tokens: [257]u32 = undefined;
    for (&tokens, 0..) |*v, i| v.* = @intCast((i * 5 + 2) % 100);
    var want: [257 * 32]u16 = undefined;
    var want_xs: [257]f32 = undefined;
    var h0 = [_]i64{99};
    try g.rows(&h0, &tokens, &want, &want_xs);
    try g.openReader(io);
    // Shard 0 reads fail past EOF; shard 1 reads and both mappings remain valid.
    g.reader.?.shards[0].codes_at = 1 << 40;
    var got: [257 * 32]u16 = undefined;
    var got_xs: [257]f32 = undefined;
    @memset(&got, 0xdead);
    var h1 = [_]i64{99};
    try g.rows(&h1, &tokens, &got, &got_xs);
    try std.testing.expectEqualSlices(u16, &want, &got);
    try std.testing.expectEqualSlices(f32, &want_xs, &got_xs);
    try std.testing.expect(g.reader.?.take().own > 0);
}

test "NVFP4 cache: colliding concurrent readers and prefetchers retain complete raw rows" {
    const cache = @import("cuda_ple_cached.zig");
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const count = 256;
    const codes_at = 7;
    const scales_at = codes_at + count * 80 + 3;
    var data: [scales_at + count * 10]u8 = @splat(0);
    for (0..count) |id| {
        for (0..80) |col| data[codes_at + id * 80 + col] = @intCast((id * 19 + col * 7) % 251);
        for (0..10) |col| data[scales_at + id * 10 + col] = @intCast((id * 23 + col * 11) % 251);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "rows", .data = &data });
    const path = try std.fmt.allocPrintSentinel(a, ".zig-cache/tmp/{s}/rows", .{tmp.sub_path}, 0);
    defer a.free(path);
    const r = try cache.Reader.create(a, io, &.{path}, &.{.{ .file = 0, .codes_at = codes_at, .scales_at = scales_at }}, &.{ 0, count }, 80, 10, 2, 8);
    defer r.destroy();
    const Worker = struct {
        fn run(rd: *cache.Reader, index: usize, bad: *std.atomic.Value(bool)) void {
            for (0..1024) |step| {
                const id = (step * 31 + index * 17) % count;
                var raw: [cache.max_row]u8 = undefined;
                rd.get(@intCast(id), &raw) catch {
                    bad.store(true, .release);
                    return;
                };
                for (0..80) |col| if (raw[col] != (id * 19 + col * 7) % 251) {
                    bad.store(true, .release);
                    return;
                };
                for (0..10) |col| if (raw[80 + col] != (id * 23 + col * 11) % 251) {
                    bad.store(true, .release);
                    return;
                };
                if (step % 16 == 0) rd.prefetch(&.{ @intCast(id), @intCast((id + 1) % count) });
            }
        }
    };
    var bad: std.atomic.Value(bool) = .init(false);
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |th| th.join();
    for (&threads, 0..) |*th, index| {
        th.* = try std.Thread.spawn(.{}, Worker.run, .{ r, index, &bad });
        spawned += 1;
    }
    for (threads) |th| th.join();
    spawned = 0;
    r.drain();
    try std.testing.expect(!bad.load(.acquire));
}

test "NVFP4 cache: real checkpoint bytes equal mapped gathers across prompt chunk boundaries" {
    const model_dir = std.c.getenv("TF_PLE_REAL_DIR") orelse return error.SkipZigTest;
    var g = try ple.Ngram.init(a, io, std.mem.span(model_dir));
    defer g.deinit();
    if (g.reader) |r| r.destroy();
    g.reader = null;
    g.read_mode = .mmap;
    if (g.format != .nvfp4) return error.SkipZigTest;
    const n = 1536;
    const width = g.width();
    const tokens = try a.alloc(u32, 2 * n);
    defer a.free(tokens);
    var random = std.Random.DefaultPrng.init(42);
    for (tokens) |*t| t.* = random.random().uintLessThan(u32, 248000);
    tokens[7] = @intCast(g.hash.eos);
    const want = try a.alloc(u16, tokens.len * width);
    defer a.free(want);
    const got = try a.alloc(u16, want.len);
    defer a.free(got);
    const want_xs = try a.alloc(f32, want.len / 32);
    defer a.free(want_xs);
    const got_xs = try a.alloc(f32, want_xs.len);
    defer a.free(got_xs);
    const initial: [ple.max_n]i64 = @splat(g.hash.eos);
    var history = initial;
    const hist = history[0 .. g.hash.n - 1];
    try g.rows(hist, tokens, want, want_xs);
    const want_history = history;
    try g.openReader(io);
    history = initial;
    try g.rows(hist, tokens[0..n], got[0 .. n * width], got_xs[0 .. n * width / 32]);
    try g.rows(hist, tokens[n..], got[n * width ..], got_xs[n * width / 32 ..]);
    try std.testing.expectEqualSlices(u16, want, got);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_xs), std.mem.sliceAsBytes(got_xs));
    try std.testing.expectEqualSlices(i64, &want_history, &history);
    g.reader.?.destroy();
    g.reader = null;
    try g.openReader(io);
    g.aheadChunk(initial[0 .. g.hash.n - 1], tokens);
    g.ahead_thread.?.join();
    g.ahead_thread = null;
    g.reader.?.drain();
    history = initial;
    try g.rows(hist, tokens, got, got_xs);
    try std.testing.expectEqualSlices(u16, want, got);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_xs), std.mem.sliceAsBytes(got_xs));
    try std.testing.expectEqualSlices(i64, &want_history, &history);
    std.debug.print("real NVFP4 cache: {d} tokens, {d} BF16 values equal mapped rows\n", .{ tokens.len, want.len });
}
