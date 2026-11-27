# The climb's changes on its v1.2.3 base

The 25 changes the Thermite hill climb kept on its TensorFold v1.2.3 base, one patch file each, in the order they were kept. Each is a patch for that base (fork branches `thermite/flash-next-v123r-prefill-2/champion` and `thermite/flash-next-v123-prefill-c19-1/champion`), not for this tree: none is applied here. On this tree, TensorFold v1.3.6 with the recipe's patches 0002 to 0005, each one is an experiment of the climb: carried over, built, measured by the judge, and kept only if it still helps and every reply is the same.

- **Run `flash-next-v123r-prefill-2`** (2026-11-06 to 11-19): prefill 1,603 to 2,377 tok/s on the v1.2.3 base, 18 champions. Patches 1 to 17 are the 17 commits of its last champion's lineage. Champions 2 and 4 are not in it: later champions carried their work (champion 4, 3,072-row prompt chunks, is the recipe's `TF_FLASHNEXT_CHUNK=3072` on v1.3.6). Patch 15 (`a-718d395a18871701`) was never kept on its own: champion 18 was built on it.
- **Run `flash-next-v123-prefill-c19-1`** (2026-11-19 to 11-27): prefill 2,313 to 2,730 tok/s from that champion, at a 131,072-token window, 8 champions. Patches 18 to 25.

The gain is the judge's, against the champion before, on the v1.2.3 base. "On v1.3.6" says what `git apply` makes of the patch alone on this tree: most need a real port, because v1.3.6 rewrote much of Flash Next's CUDA engine, and some of their work may already be in v1.3.6 in another form.

| # | Run | Champion | Attempt | Gain | Lines | On v1.3.6 | Files |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [1](p2-01-champion-03-a-d30264c1c49cd89a.patch) | prefill-2 | 3 | `a-d30264c1c49cd89a` | +1.14% | +909 −44 | conflicts in 3 files | `cuda_batch.zig`, `cuda_lanes.zig`, `cuda_lanes_draft.zig`, `cuda_mtp_ops.zig`, `cuda_ple.zig`, `cuda_ple_cached.zig`, `cuda_ple_cached_test.zig`, `cuda_ple_nvfp4_test.zig`, `cuda_ple_prefetch.zig`, `cuda_prompt_chunks.zig` |
| [2](p2-02-champion-05-a-925d70797f5614bb.patch) | prefill-2 | 5 | `a-925d70797f5614bb` | +4.34% | +9 −5 | conflicts in 3 files | `cuda_batch.zig`, `cuda_chunk.zig`, `cuda_mtp_draft.zig` |
| [3](p2-03-champion-06-a-c13e0ee2c9a3975b.patch) | prefill-2 | 6 | `a-c13e0ee2c9a3975b` | +2.97% | +47 −15 | conflicts in 1 file | `flashnext_attn.cu` |
| [4](p2-04-champion-07-a-43044bd389eee364.patch) | prefill-2 | 7 | `a-43044bd389eee364` | +0.76% | +16 −6 | conflicts in 2 files | `cuda_batch.zig`, `cuda_mtp_pieces.zig` |
| [5](p2-05-champion-08-a-e38e9550958ee6e5.patch) | prefill-2 | 8 | `a-e38e9550958ee6e5` | +0.16% | +49 −10 | conflicts in 4 files | `cuda_lanes.zig`, `cuda_lanes_snap.zig`, `cuda_mtp.zig`, `cuda_mtp_draft.zig`, `cuda_snap.zig` |
| [6](p2-06-champion-09-a-476472a8b70ded34.patch) | prefill-2 | 9 | `a-476472a8b70ded34` | +2.49% | +711 −13 | conflicts in 5 files | `flashnext_hc.cu`, `flashnext_hcf.cu`, `cuda_batch.zig`, `cuda_batch_side.zig`, `cuda_glue.zig`, `cuda_knobs.zig`, `cuda_moe_native.zig`, `cuda_tile_kernels.zig`, `cuda_tiles.zig` |
| [7](p2-07-champion-10-a-6cb90437b68e4ad6.patch) | prefill-2 | 10 | `a-6cb90437b68e4ad6` | +2.66% | +33 −7 | conflicts in 2 files | `qmmf.cu`, `qmmf.zig` |
| [8](p2-08-champion-11-a-277be7b64d39a624.patch) | prefill-2 | 11 | `a-277be7b64d39a624` | -0.08% | +157 −1 | conflicts in 3 files, 1 not found | `flashnext_batch.cu`, `cuda_batch.zig`, `cuda_batch_kernels.zig`, `cuda_batch_side.zig`, `cuda_gdn.zig`, `cuda_knobs.zig` |
| [9](p2-09-champion-12-a-5a83b628841f0537.patch) | prefill-2 | 12 | `a-5a83b628841f0537` | +0.88% | +42 −15 | conflicts in 7 files, 1 not found | `flashnext_hc.cu`, `cuda_batch.zig`, `cuda_batch_hc.zig`, `cuda_batch_side.zig`, `cuda_glue.zig`, `cuda_knobs.zig`, `cuda_moe_native.zig`, `cuda_shared_split.zig` |
| [10](p2-10-champion-13-a-5ee20cf3cded1d68.patch) | prefill-2 | 13 | `a-5ee20cf3cded1d68` | +1.65% | +55 −19 | conflicts in 2 files | `qmmf.cu`, `qmmf.zig` |
| [11](p2-11-champion-14-a-547c2aa2ca3418ca.patch) | prefill-2 | 14 | `a-547c2aa2ca3418ca` | +1.41% | +142 −4 | conflicts in 4 files | `cuda_lanes.zig`, `cuda_lanes_load.zig`, `cuda_lanes_snap.zig`, `cuda_mtp_draft.zig`, `cuda_mtp_ops.zig`, `cuda_mtp_stage.zig`, `cuda_prompt.zig`, `cuda_snap.zig` |
| [12](p2-12-champion-15-a-6eb083aad8e47a72.patch) | prefill-2 | 15 | `a-6eb083aad8e47a72` | +1.66% | +123 −4 | conflicts in 3 files, 1 not found | `cuda_batch.zig`, `cuda_batch_head.zig`, `cuda_batch_state.zig`, `cuda_mtp_draft.zig`, `cuda_mtp_ops.zig`, `cuda_mtp_stage.zig` |
| [13](p2-13-champion-16-a-f2ef0a22240d1e30.patch) | prefill-2 | 16 | `a-f2ef0a22240d1e30` | +2.29% | +44 −13 | conflicts in 2 files, 1 not found | `flashnext_hcf.cu`, `cuda_batch.zig`, `cuda_batch_state.zig`, `cuda_ple.zig`, `cuda_ple_cached.zig`, `cuda_ple_nvfp4_test.zig`, `cuda_tiles.zig` |
| [14](p2-14-champion-17-a-94763be0215e4735.patch) | prefill-2 | 17 | `a-94763be0215e4735` | +0.79% | +3 −1 | conflicts in 1 file | `qmmf.cu` |
| [15](p2-15-not-promoted-a-718d395a18871701.patch) | prefill-2 | not kept | `a-718d395a18871701` |  | +25 −7 | conflicts in 2 files, 1 not found | `cuda_chunk.zig`, `cuda_lanes.zig`, `cuda_prompt_chunks.zig` |
| [16](p2-16-champion-18-a-d7e1aa3112e8b045.patch) | prefill-2 | 18 | `a-d7e1aa3112e8b045` | +0.96% | +22 −9 | applies as it is | `flashnext_attn.cu` |
| [17](p2-17-champion-19-a-53b6f02e89a16172.patch) | prefill-2 | 19 | `a-53b6f02e89a16172` | +1.15% | +6 −0 | conflicts in 1 file | `cuda_tiles.zig` |
| [18](c19-18-champion-02-a-66ea68be10a0e642.patch) | c19-1 | 2 | `a-66ea68be10a0e642` | +1.30% | +19 −10 | conflicts in 2 files, 1 not found | `cuda_batch_side.zig`, `cuda_chunk.zig`, `cuda_mtp_ops.zig`, `cuda_prompt_chunks.zig` |
| [19](c19-19-champion-03-a-e018e3a2b2264842.patch) | c19-1 | 3 | `a-e018e3a2b2264842` | +1.27% | +10 −7 | applies as it is | `nvfp4_experts_tile.cu`, `experts_tile.zig`, `experts_tile_test.zig` |
| [20](c19-20-champion-04-a-092a45b2738f1c15.patch) | c19-1 | 4 | `a-092a45b2738f1c15` | +1.22% | +23 −11 | applies as it is | `nvfp4_experts_tile.cu` |
| [21](c19-21-champion-05-a-5ae9fc71664d66ff.patch) | c19-1 | 5 | `a-5ae9fc71664d66ff` | +1.46% | +34 −2 | conflicts in 2 files | `ck_experts.cu`, `qmmf.cu`, `qmmf.zig` |
| [22](c19-22-champion-06-a-09a80b33ce0e6839.patch) | c19-1 | 6 | `a-09a80b33ce0e6839` | +5.36% | +10 −6 | conflicts in 2 files | `cuda_batch.zig`, `cuda_tiles.zig` |
| [23](c19-23-champion-07-a-4b8c11a717c6a3e0.patch) | c19-1 | 7 | `a-4b8c11a717c6a3e0` | +1.65% | +113 −37 | conflicts in 5 files | `fp_pairs.cuh`, `experts.cu`, `flashnext_hc.cu`, `flashnext_hcf.cu`, `flashnext_qsa_tile.cuh`, `nvfp4_experts32.cu`, `nvfp4_experts_tile.cu`, `cuda_mtp_draft.zig`, `cuda_prompt.zig`, `cuda_seq_parts.zig`, `cuda_tile_kernels.zig`, `cuda_tiles.zig`, `cuda_zero_slice.zig`, `cuda_zero_slice_test.zig` |
| [24](c19-24-champion-08-a-075a149391098df7.patch) | c19-1 | 8 | `a-075a149391098df7` | +1.44% | +16 −4 | applies as it is | `flashnext_hc.cu` |
| [25](c19-25-champion-09-a-16939efc2d0e4d2e.patch) | c19-1 | 9 | `a-16939efc2d0e4d2e` | +1.29% | +15 −9 | applies as it is | `flashnext_hc.cu`, `nvfp4_experts.cu` |

Champion 11's prefill change (-0.08%) is within the judge's noise: prefill tied, and the judge kept it on a lower priority.
