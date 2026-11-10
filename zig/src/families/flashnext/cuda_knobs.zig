//! Prompt-only switches for the HC2 and shared-direct paths carried from recipe patch 0014.
const std = @import("std");

/// Enable the fused native prompt read-out only when the recipe opts in.
pub fn promptHc2() bool {
    const value = std.c.getenv("TF_FLASHNEXT_PROMPT_HC2") orelse return false;
    return std.mem.eql(u8, std.mem.span(value), "1");
}

/// The down/up HC2 kernels' CTA tile; zero leaves their row-count selector on auto.
pub fn hc2Tile(name: [:0]const u8) usize {
    const value = std.c.getenv(name) orelse return 0;
    return std.fmt.parseInt(usize, std.mem.span(value), 10) catch 0;
}

/// Rows below this threshold keep the existing read-out's better small-batch occupancy.
pub fn hc2MinRows() usize {
    const value = std.c.getenv("TF_FLASHNEXT_HC2_MIN") orelse return 768;
    return std.fmt.parseInt(usize, std.mem.span(value), 10) catch 768;
}

/// Enable direct use of the shared expert output in prompt writeback.
pub fn sharedDirect() bool {
    const value = std.c.getenv("TF_FLASHNEXT_PROMPT_SHARED_DIRECT") orelse return false;
    return std.mem.eql(u8, std.mem.span(value), "1");
}

/// The scatter may be skipped only when this pass's writeback will consume the shared output directly.
pub fn sharedDirectEligible(pass: anytype, native: anytype, enabled: bool) bool {
    return enabled and pass.hooks.prompt and sharedDirect() and
        (pass.hooks.logits == .none or pass.hooks.streams != 0) and pass.hooks.moe_add == null and
        pass.m.pocket == null and native.world == 1;
}

/// TF_FLASHNEXT_GDN_LANES=1 batches late-logged shared-round DeltaNet lanes into three launches per layer.
pub fn gdnLanes() bool {
    const v = std.c.getenv("TF_FLASHNEXT_GDN_LANES") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}
