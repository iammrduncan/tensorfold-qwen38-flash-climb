//! Flash Next prompt states for the shared prompt cache: one stream's caches after `at` tokens, copied on the device.

const std = @import("std");
const cuda = @import("cuda");
const prompt = @import("cuda_prompt.zig");
const wt = @import("cuda_prompt_wt.zig");
const Draft = @import("cuda_mtp_draft.zig").Draft;
const pages = @import("cuda_pages.zig");
const sizes = @import("cuda_seq_bytes.zig");
const Heads = @import("cuda_heads.zig").Heads;
const Kv = @import("cuda_kv.zig").Kv;

const index_row = wt.index_dim * 2;
const tail_bytes = wt.ple_tail_n * wt.wide * 2;
/// The MTP head's cache: its own layer, whole on every rank.
const head_heads: Heads = .full;

/// A state's shape for its disk image (cuda_disk.zig, one rank, the whole layer, bf16 rows): layer counts and bytes a row.
pub const shape = .{ .linear = wt.linear_n, .attn = wt.attn_n, .conv = sizes.convBytes(.full), .state = sizes.stateBytes(.full), .kv_row = Heads.full.kvRow(), .index_row = index_row, .ratio = wt.index_ratio, .tail = tail_bytes };

/// One attention cache's first `at` key, value and indexer-key rows at heads `h` in format `format`, and the pooled blocks
/// they complete.
fn attnBytes(format: Kv, at: usize, h: Heads) usize {
    return at * (h.kv * (format.keyHead() + format.valueHead()) + index_row) + at / wt.index_ratio * index_row;
}

/// Device bytes a state at the model's heads `h` after `at` tokens takes: fixed DeltaNet pieces, attention by token.
pub fn bytes(at: usize, head: bool, h: Heads) usize {
    return bytesFor(.bf16, at, head, h);
}

/// bytes with the attention caches (and the head's) in format `format` (--kv-cache): an fp8 state takes 1,056 bytes of
/// keys and values a layer and token where a bf16 one takes 2,048.
pub fn bytesFor(format: Kv, at: usize, head: bool, h: Heads) usize {
    const own = wt.linear_n * (sizes.convBytes(h) + sizes.stateBytes(h)) + wt.attn_n * attnBytes(format, at, h) + tail_bytes;
    return own + if (head) attnBytes(format, at, head_heads) else 0;
}

/// bytesFor with the head's cache (when `head_format` is not null) in its own format.
pub fn bytesWith(format: Kv, head_format: ?Kv, at: usize, h: Heads) usize {
    const own = wt.linear_n * (sizes.convBytes(h) + sizes.stateBytes(h)) + wt.attn_n * attnBytes(format, at, h) + tail_bytes;
    return own + if (head_format) |f| attnBytes(f, at, head_heads) else 0;
}

/// One kept state; `head`: it holds the MTP head's cache over the same rows, which a drafting stream needs.
pub const Snap = struct {
    rank_id: u64 = 0,
    buf: cuda.DeviceBuffer,
    at: usize,
    history: [2]i64,
    head: bool,
    /// The model's heads its pieces hold (the saved sequence's): a sequence of other heads cannot take it.
    heads: Heads = .full,
    /// The format of the attention rows it holds (the engine's --kv-cache).
    kv: Kv = .bf16,
    /// The format of the head's rows when it holds them.
    head_kv: Kv = .bf16,
};

const Way = enum { save, restore };

/// A piece `move` copies: `layers` buffers of `n` bytes, rows of `row` bytes (0: whole) a `per`-position block each.
pub const Piece = struct { layers: usize, n: usize, row: usize = 0, per: usize = 1 };

/// `move`'s pieces, the first `len` of them in order.
pub const Order = struct { p: [11]Piece, len: usize };

/// `move`'s pieces in order at `at` and the model's heads `h` (the disk image's at full): DeltaNet, attention, tail.
pub fn order(at: usize, head: bool, h: Heads) Order {
    return orderFor(.bf16, at, head, h);
}

/// order with the attention rows (and the head's) in format `format`.
pub fn orderFor(format: Kv, at: usize, head: bool, h: Heads) Order {
    return orderWith(format, if (head) format else null, at, h);
}

/// order with an independently formatted head cache.
pub fn orderWith(format: Kv, head_format: ?Kv, at: usize, h: Heads) Order {
    var o: [11]Piece = undefined;
    o[0] = .{ .layers = wt.linear_n, .n = sizes.convBytes(h) };
    o[1] = .{ .layers = wt.linear_n, .n = sizes.stateBytes(h) };
    o[2..6].* = attnOrder(format, wt.attn_n, at, h);
    o[6] = .{ .layers = 1, .n = tail_bytes };
    if (head_format) |f| o[7..11].* = attnOrder(f, 1, at, head_heads);
    return .{ .p = o, .len = if (head_format != null) 11 else 7 };
}

/// An attention cache's pieces for `at` rows: complete pooled blocks only (the rest pool again as later rows land).
fn attnOrder(format: Kv, layers: usize, at: usize, h: Heads) [4]Piece {
    const key_row = h.kv * format.keyHead();
    const value_row = h.kv * format.valueHead();
    return .{
        .{ .layers = layers, .n = at * key_row, .row = key_row },
        .{ .layers = layers, .n = at * value_row, .row = value_row },
        .{ .layers = layers, .n = at * index_row, .row = index_row },
        .{ .layers = layers, .n = at / wt.index_ratio * index_row, .row = index_row, .per = wt.index_ratio },
    };
}

/// Each piece of the sequence (and the head's cache, with `d`) to or from its place in the buffer at `base`.
fn move(stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, base: u64, at: usize, way: Way) !void {
    const dr = stream.d;
    var off: u64 = 0;
    const head_kv: ?Kv = if (d) |head| head.kv else null;
    const o = orderWith(seq.kv, head_kv, at, seq.heads);
    var bufs: [11][]cuda.DeviceBuffer = undefined;
    bufs[0..7].* = .{ seq.conv, seq.state, seq.kc, seq.vc, seq.ikc, seq.pooled, (&seq.tail)[0..1] };
    if (d) |h| bufs[7..11].* = .{ (&h.kc)[0..1], (&h.vc)[0..1], (&h.ikc)[0..1], (&h.pooled)[0..1] };
    for (o.p[0..o.len], bufs[0..o.len], 0..) |p, layers, pi| {
        if (layers.len != p.layers) return error.SnapShape;
        for (layers, 0..) |b, layer| {
            if (p.n == 0) continue;
            // the model's caches on the stream's pages; the head's too in a pool lane (the layer after the model's)
            const head = pi >= 7 and d != null and d.?.pg.pt != 0;
            if ((pi >= 2 and pi < 6) or head) if (seq.paged) |*pg| {
                // the same bytes in the same order as a contiguous cache's, a run a page
                const part: pages.Part = @fromBackingInt(@intCast(if (head) pi - 7 else pi - 2));
                const at_layer = if (head) wt.attn_n else layer;
                const row = pages.rowBytes(part);
                if (row != p.row) return error.SnapShape;
                const per = pages.rows(part, pg.tokens);
                const n = p.n / row;
                var r: usize = 0;
                while (r < n) {
                    const run = @min(per - r % per, n - r);
                    const at_row = pg.rowAt(at_layer, part, r);
                    const dst, const src = if (way == .save) .{ base + off, at_row } else .{ at_row, base + off };
                    try dr.check(dr.api.cuMemcpyDtoDAsync_v2(dst, src, run * row, stream.handle), "cuMemcpyDtoDAsync");
                    off += run * row;
                    r += run;
                }
                continue;
            };
            const dst, const src = if (way == .save) .{ base + off, b.ptr } else .{ b.ptr, base + off };
            try dr.check(dr.api.cuMemcpyDtoDAsync_v2(dst, src, p.n, stream.handle), "cuMemcpyDtoDAsync");
            off += p.n;
        }
    }
    std.debug.assert(off == bytesWith(seq.kv, head_kv, at, seq.heads));
}

/// A copy of `seq` (and of the head's cache, with `d`) as it stands after `seq.fed` tokens.
pub fn save(gpa: std.mem.Allocator, driver: *const cuda.Driver, stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft) !*Snap {
    const at = seq.fed;
    if (d) |h| if (h.len != at or h.drafted != 0) return error.NotAtMark;
    const head_kv: Kv = if (d) |h| h.kv else .bf16;
    const snap = try gpa.create(Snap);
    errdefer gpa.destroy(snap);
    snap.* = .{ .buf = try cuda.DeviceBuffer.alloc(driver, bytesWith(seq.kv, if (d != null) head_kv else null, at, seq.heads)), .at = at, .history = seq.history, .head = d != null, .heads = seq.heads, .kv = seq.kv, .head_kv = head_kv };
    errdefer snap.buf.free();
    errdefer cuda.completion.drain(driver, stream, "a failed snapshot save did not drain");
    try move(stream, seq, d, snap.buf.ptr, at, .save);
    try stream.synchronize();
    return snap;
}

/// `seq` (and the head's cache, with `d`) becomes `snap`'s state; refused before any copy when it cannot hold it.
pub fn restore(stream: cuda.Stream, seq: *prompt.Seq, d: ?*Draft, snap: *const Snap) !void {
    // A failed restore falls back to cold prefill, so no deferred head rows may survive it.
    if (d) |h| h.reset();
    if (snap.at > seq.cap) return error.SequenceTooShort;
    if (!snap.heads.eql(seq.heads)) return error.SnapShape;
    if (snap.kv != seq.kv) return error.KvFormat;
    if (d) |h| if (!snap.head or snap.at > h.cap) return error.NoHeadState;
    if (d) |h| if (h.kv != snap.head_kv) return error.NoHeadState;
    // a state with the head's rows serves a stream without drafts too: those rows stay in the buffer
    try move(stream, seq, d, snap.buf.ptr, snap.at, .restore);
    try stream.synchronize();
    seq.history = snap.history;
    seq.fed = snap.at;
    if (d) |h| {
        h.len = snap.at;
    }
}

pub fn drop(gpa: std.mem.Allocator, stream: cuda.Stream, snap: *Snap) void {
    cuda.completion.drain(stream.d, stream, "a snapshot drop did not drain");
    snap.buf.free();
    gpa.destroy(snap);
}

test "a state's bytes: about 110 MiB of DeltaNet states and the n-gram tail, then 27 KiB a token" {
    try std.testing.expectEqual(@as(usize, 12 * (2 * 2 * 256 * 2 + 128 * 2)), bytes(1, false, .full) - bytes(0, false, .full));
    // a complete block of 4 adds its pooled row
    try std.testing.expectEqual(@as(usize, 12 * (4 * (2 * 2 * 256 * 2 + 128 * 2) + 128 * 2)), bytes(4, false, .full) - bytes(0, false, .full));
    // the head's cache is one more attention layer's rows
    try std.testing.expectEqual(@as(usize, 13 * (2 * 2 * 256 * 2 + 128 * 2)), bytes(1, true, .full) - bytes(0, true, .full));
    try std.testing.expect(bytes(0, false, .full) > 100 << 20 and bytes(0, false, .full) < 120 << 20);
}

test "a state at a rank's half of the heads: half the conv windows, states and KV rows, the indexer and the head's whole" {
    const h = Heads.half;
    try std.testing.expectEqual(@as(usize, 36 * (3 * 5120 * 2 + 24 * 128 * 128 * 4) + 9 * 4 * 2560 * 2), bytes(0, false, h));
    try std.testing.expectEqual(@as(usize, 12 * (2 * 256 * 2 + 128 * 2)), bytes(1, false, h) - bytes(0, false, h));
    // the head's cache keeps its two KV heads beside the model's one
    try std.testing.expectEqual(@as(usize, 12 * (2 * 256 * 2 + 128 * 2) + (2 * 2 * 256 * 2 + 128 * 2)), bytes(1, true, h) - bytes(0, true, h));
    const o = order(8, true, h);
    try std.testing.expectEqual(@as(usize, 3 * 5120 * 2), o.p[0].n);
    try std.testing.expectEqual(@as(usize, 24 * 128 * 128 * 4), o.p[1].n);
    for (o.p[2..4]) |p| try std.testing.expectEqual(@as(usize, 512), p.row);
    for (o.p[7..9]) |p| try std.testing.expectEqual(@as(usize, 1024), p.row);
    var sum: usize = 0;
    for (o.p[0..o.len]) |p| sum += p.layers * p.n;
    try std.testing.expectEqual(bytes(8, true, h), sum);
}

test "a state of the whole layer restores into no sequence of half the heads, and the reverse" {
    var driver: cuda.Driver = undefined;
    const stream: cuda.Stream = .{ .d = &driver, .handle = null };
    for ([_][2]Heads{ .{ .full, .half }, .{ .half, .full } }) |pair| {
        const kept: Snap = .{ .buf = .{ .d = &driver, .ptr = 0x100, .len = 1, .borrowed = true }, .at = 1, .history = .{ 0, 0 }, .head = false, .heads = pair[0] };
        var seq: prompt.Seq = .{ .heads = pair[1], .conv = &.{}, .state = &.{}, .kc = &.{}, .vc = &.{}, .ikc = &.{}, .pooled = &.{}, .tail = .{ .d = &driver, .ptr = 0, .len = 0 }, .history = .{ 0, 0 }, .fed = 0, .logits = &.{}, .cap = 8 };
        // refused before any copy: no driver call is made
        try std.testing.expectError(error.SnapShape, restore(stream, &seq, null, &kept));
        try std.testing.expectEqual(@as(usize, 0), seq.fed);
    }
}

test "a refused restore clears deferred prompt-head ownership before cold prefill" {
    var driver: cuda.Driver = undefined;
    const stream: cuda.Stream = .{ .d = &driver, .handle = null };
    var staged: @import("cuda_mtp_stage.zig").Buffer = .{ .gpa = std.testing.allocator, .owner = 0x1234, .n = 7 };
    var draft: Draft = undefined;
    draft.kc = .{ .d = &driver, .ptr = 0x1234, .len = 0, .borrowed = true };
    draft.mtp_deferred = &staged;
    draft.len = 7;
    draft.drafted = 2;
    draft.rows = 3;
    draft.log_first = 4;
    draft.pending = 5;
    const kept: Snap = .{ .buf = .{ .d = &driver, .ptr = 0x100, .len = 1, .borrowed = true }, .at = 1, .history = .{ 0, 0 }, .head = false, .heads = .half };
    var seq: prompt.Seq = .{ .heads = .full, .conv = &.{}, .state = &.{}, .kc = &.{}, .vc = &.{}, .ikc = &.{}, .pooled = &.{}, .tail = .{ .d = &driver, .ptr = 0, .len = 0 }, .history = .{ 0, 0 }, .fed = 0, .logits = &.{}, .cap = 8 };

    try std.testing.expectError(error.SnapShape, restore(stream, &seq, &draft, &kept));
    try std.testing.expectEqual(@as(?u64, null), staged.owner);
    try std.testing.expectEqual(@as(usize, 0), staged.n);
    try std.testing.expectEqual(@as(usize, 0), draft.len);
    try std.testing.expectEqual(@as(usize, 0), draft.drafted);
    try std.testing.expectEqual(@as(usize, 0), draft.rows);
    try std.testing.expectEqual(@as(usize, 0), draft.log_first);
    try std.testing.expectEqual(@as(usize, 0), draft.pending);
}

test {
    _ = @import("cuda_paging_snap_test.zig");
}

test "an fp8 state's bytes: the DeltaNet's and the n-gram tail as in bf16, then 1,056 + 256 bytes a layer and token" {
    const per_layer = 1056 + 128 * 2;
    try std.testing.expectEqual(@as(usize, 12 * per_layer), bytesFor(.fp8, 1, false, .full) - bytesFor(.fp8, 0, false, .full));
    try std.testing.expectEqual(@as(usize, 12 * (4 * per_layer + 128 * 2)), bytesFor(.fp8, 4, false, .full) - bytesFor(.fp8, 0, false, .full));
    try std.testing.expectEqual(@as(usize, 13 * per_layer), bytesFor(.fp8, 1, true, .full) - bytesFor(.fp8, 0, true, .full));
    try std.testing.expectEqual(bytes(0, false, .full), bytesFor(.fp8, 0, false, .full));
    for ([_]usize{ 1, 4, 513, 262144 }) |at| {
        try std.testing.expectEqual(bytes(at, true, .full), bytesFor(.bf16, at, true, .full));
        // a state at `at` tokens is smaller by (2,048 - 1,056) bytes a token of each of the 13 layers
        try std.testing.expectEqual(at * 13 * (2048 - 1056), bytes(at, true, .full) - bytesFor(.fp8, at, true, .full));
    }
}

test "a piece list moves exactly a state's bytes in either format, at either heads" {
    for ([_]Kv{ .bf16, .fp8 }) |format| for ([_]Heads{ .full, .half }) |h| {
        for ([_]usize{ 0, 3, 4, 1000 }) |at| {
            var n: usize = 0;
            for (attnOrder(format, 1, at, h)) |p| n += p.n;
            try std.testing.expectEqual(attnBytes(format, at, h), n);
            // and the whole order, the head's included, is the state's bytes
            const o = orderFor(format, at, true, h);
            var all: usize = 0;
            for (o.p[0..o.len]) |p| all += p.layers * p.n;
            try std.testing.expectEqual(bytesFor(format, at, true, h), all);
        }
    };
}

test "a state can keep an independent bf16 head cache alongside fp8 model caches" {
    for ([_]usize{ 0, 1, 4, 513, 262144 }) |at| {
        try std.testing.expectEqual(bytesFor(.fp8, at, true, .full), bytesWith(.fp8, .fp8, at, .full));
        try std.testing.expectEqual(bytesFor(.fp8, at, false, .full), bytesWith(.fp8, null, at, .full));
        try std.testing.expectEqual(at * (2048 - 1056), bytesWith(.fp8, .bf16, at, .full) - bytesWith(.fp8, .fp8, at, .full));
        const o = orderWith(.fp8, .bf16, at, .full);
        var total: usize = 0;
        for (o.p[0..o.len]) |p| total += p.layers * p.n;
        try std.testing.expectEqual(bytesWith(.fp8, .bf16, at, .full), total);
    }
}
