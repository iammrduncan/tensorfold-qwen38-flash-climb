//! A decode or verify pass's shared expert on its own stream beside the routed experts (TF_FLASHNEXT_SHARED_SIDE).
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const knobs = @import("cuda_knobs.zig");

const dims = wt.dims;
const slots = wt.slots;
const moe_w = wt.moe_w;

fn highPriority() bool {
    const v = std.c.getenv("TF_FLASHNEXT_SHARED_SIDE_PRIO") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "high");
}

fn poison() bool {
    const v = std.c.getenv("TF_FLASHNEXT_SHARED_SIDE_POISON") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

/// On by default: its slot rows of y are apart from the routed experts', so the bits match; =0 runs it after them.
pub fn on() bool {
    const v = std.c.getenv("TF_FLASHNEXT_SHARED_SIDE") orelse return true;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

/// The shared expert's stream and the two points it forks and joins at.
pub const Side = struct {
    stream: cuda.Stream,
    fork: cuda.Event,
    join: cuda.Event,

    pub fn init(d: *const cuda.Driver) !Side {
        var st = if (highPriority()) try cuda.Stream.initPriority(d, .highest) else try cuda.Stream.init(d, true);
        errdefer st.deinit();
        var f = try cuda.Event.init(d, false);
        errdefer f.deinit();
        return .{ .stream = st, .fork = f, .join = try cuda.Event.init(d, false) };
    }

    pub fn deinit(x: *Side) void {
        x.join.deinit();
        x.fork.deinit();
        x.stream.deinit();
    }
};

/// The shared expert over the pass's `n` rows on `st`: gate and up from the MoE input, SwiGLU, down, into y's slot.
pub fn run(pass: anytype, st: cuda.Stream, native: anytype, n: usize, direct_shared: bool) !void {
    const s = pass.s;
    const glue = pass.tri.own orelse return error.NativeGlueRequired;
    if (poison() and st.handle != pass.stream.handle) {
        const d = st.d;
        inline for (.{ .{ s.shared_gate, n * moe_w * 2 }, .{ s.shared_up, n * moe_w * 2 }, .{ s.shared_act, n * moe_w * 2 }, .{ s.shared_out, n * dims * 4 } }) |b| {
            try d.check(d.api.cuMemsetD8Async(b[0], 0xff, b[1], st.handle), "cuMemsetD8Async");
        }
        if (s.native_part != 0) try d.check(d.api.cuMemsetD8Async(s.native_part, 0xff, 8 * n * dims * 4, st.handle), "cuMemsetD8Async");
    }
    try pass.k.nativeMatmul(st, s.mixed, dims, n, native.shared[0].native.?, s.shared_gate, s.native_part, .bf16);
    try pass.k.nativeMatmul(st, s.mixed, dims, n, native.shared[1].native.?, s.shared_up, s.native_part, .bf16);
    try glue.sharedSwiGLU(st, s.shared_gate, s.shared_up, s.shared_act, n, moe_w);
    try pass.k.nativeMatmul(st, s.shared_act, moe_w, n, native.shared[2].native.?, s.shared_out, s.native_part, .f32);
    const direct = direct_shared and pass.hooks.prompt and knobs.sharedDirect() and
        (pass.hooks.logits == .none or pass.hooks.streams != 0) and pass.hooks.moe_add == null and
        pass.m.pocket == null and native.world == 1;
    if (direct) pass.shared_direct = true else try glue.sharedScatter(st, s.shared_out, s.y, n, dims, slots);
}

/// After y is cleared: the shared expert forked onto the side stream (one GPU, not a prompt fill), or null.
pub fn fork(pass: anytype, native: anytype, n: usize, direct_shared: bool) !?Side {
    const x = pass.s.side orelse return null;
    if (native.rank != 0 or native.world != 1 or pass.hooks.prompt) return null;
    try x.fork.record(pass.stream);
    try x.stream.wait(x.fork);
    try run(pass, x.stream, native, n, direct_shared);
    try x.join.record(x.stream);
    return x;
}

/// After the routed experts: the forked shared expert joined, or run here on rank 0 as before.
pub fn join(pass: anytype, side: ?Side, native: anytype, n: usize, direct_shared: bool) !void {
    if (side) |x| return pass.stream.wait(x.join);
    if (native.rank == 0) try run(pass, pass.stream, native, n, direct_shared);
}
