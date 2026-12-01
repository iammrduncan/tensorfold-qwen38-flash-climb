//! Flash Next's NVFP4 expert tile: prompt tiles from factRows() rows, the 16-pair decode form below; same bits.
const std = @import("std");
const cuda = @import("cuda");

/// Rows from which NVFP4 experts take the prompt tiles (TF_FLASHNEXT_FACT_ROWS, 0 never), read once at load.
pub fn factRows() usize {
    // the startup check refused every malformed value already, so a plain default stands here
    const r = @import("sys").environment.read(usize, "TF_FLASHNEXT_FACT_ROWS", 64) catch 64;
    return if (r == 0) std.math.maxInt(usize) else r;
}

/// Pairs a routed item holds for an n-row pass: the prompt tile's, an expert's weights read once an item, or 16.
pub fn size(k: anytype, n: usize) usize {
    return if (n >= k.forms.fact_rows) cuda.experts.promptTile(.nvfp4) else 16;
}

fn isExpertFast(k: anytype) bool {
    const T = @TypeOf(k);
    const S = if (@typeInfo(T) == .pointer) @typeInfo(T).pointer.child else T;
    return if (@hasField(S, "forms")) k.forms.expert_fast else false;
}

/// Prompt passes with expert_fast always use the prompt tile so a row's bits never depend on chunk size or resume offset.
pub fn sizeFor(k: anytype, n: usize, prompt: bool) usize {
    if (prompt and isExpertFast(k) and k.expert_tile != null) return cuda.experts.promptTile(.nvfp4);
    return size(k, n);
}

/// Prompt tiles may select the K32 pipeline; decode calls take the decode form in equal waves; same bits.
pub fn run(k: anytype, pt: usize, s: cuda.Stream, epi: cuda.experts.Epi, in: cuda.experts.Rows, l: cuda.experts.Layer, p: cuda.grouped.Plan, out: u64, items: usize, skip: i32) !void {
    return runFor(k, pt, false, s, epi, in, l, p, out, items, skip);
}

/// Prompt passes (`prompt`) with TF_FLASHNEXT_PROMPT_EXPERT_FAST=1 take the relaxed BF16 scale-folded K32 tiles.
pub fn runFor(k: anytype, pt: usize, prompt: bool, s: cuda.Stream, epi: cuda.experts.Epi, in: cuda.experts.Rows, l: cuda.experts.Layer, p: cuda.grouped.Plan, out: u64, items: usize, skip: i32) !void {
    if (pt != 16) if (k.expert_tile) |*tile| if (tile.takes(epi)) return tile.runFor(prompt and isExpertFast(k), s, epi, in, l, p, out, items, skip);
    const launch = if (pt == 16) &cuda.experts_waves.run else &cuda.experts.Nvfp4Experts.runFact;
    return launch(&k.nvfp4, s, epi, in, l, p, out, items, skip);
}

test {
    _ = @import("cuda_nvfp4_tile_test.zig");
}

test "isExpertFast reads forms.expert_fast without recursing and defaults false without forms" {
    const WithForms = struct { forms: struct { expert_fast: bool, fact_rows: usize = 64 }, expert_tile: ?u8 = 1 };
    const WithoutForms = struct { expert_tile: ?u8 = 1 };
    var on: WithForms = .{ .forms = .{ .expert_fast = true } };
    var off: WithForms = .{ .forms = .{ .expert_fast = false } };
    var bare: WithoutForms = .{};
    try std.testing.expect(isExpertFast(&on));
    try std.testing.expect(!isExpertFast(&off));
    try std.testing.expect(!isExpertFast(&bare));
    try std.testing.expectEqual(cuda.experts.promptTile(.nvfp4), sizeFor(&on, 1, true));
    try std.testing.expectEqual(@as(usize, 16), sizeFor(&on, 1, false));
    try std.testing.expectEqual(@as(usize, 16), sizeFor(&off, 1, true));
}
