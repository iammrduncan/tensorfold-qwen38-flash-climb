# Modifications

This repository is [TensorFold](https://github.com/ashhart/TensorFold), release v1.3.6 (commit `f56b1420ff3e17fa531d90eb97bef41053cd852d`), by Ash Hart and the TensorFold contributors, under its licences (`LICENSE`, `NOTICE`, `LICENSES/`), with the changes below. As the Apache License 2.0 asks, this file states which files were changed.

## The recipe's patches on v1.3.6

MiaAI-Lab's recipe [Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold), as its pull request 94 brings it to TensorFold v1.3.6 (commit `8c1de69`, not yet merged on 2026-11-27): its patches `0002` to `0005` (`patches/` there), each as its own commit and unchanged. `0002` to `0004` are by MiaAI-Lab under the MIT License (`LICENSES/MiaAI-Lab-MIT.txt`); the recipe's notice is in `NOTICE-recipe` and its `CREDITS.md` names every patch's author.

## Logprobs on Flash Next's CUDA engine

Two commits of this fork, for the hill climb's quality check, carried over from its v1.2.3 base (commits `1a6e786f` and `0bda3255` there): the first token's logprob row (OpenAI `logprobs`, `cuda_logprob_row.zig`) and every prompt row's (vLLM's `prompt_logprobs`, `cuda_prompt_logprobs.zig`). On v1.3.6 a `prompt_logprobs` stream restores no kept prompt state and keeps none on the way, and runs its prompt in chunks of at most 512 rows.

## The climb's earlier changes

The top of `README.md` and `assets/mia-tensorfold-thermite.png` say what this fork is; TensorFold's own README follows them.

`recipe/v1.2.3-climb/` holds the 25 changes the hill climb kept on its v1.2.3 base, as patch files for that base. They are not applied here: each is an experiment of the climb on this base.

## The files changed

- `docs/recipes/flash-next-cuda.md`
- `zig/kernels/cuda/flashnext_attn.cu`
- `zig/kernels/cuda/qmmf.cu`
- `zig/src/cuda/qmmf.zig`
- `zig/src/families/flashnext/cuda_batch.zig`
- `zig/src/families/flashnext/cuda_batch_cache.zig`
- `zig/src/families/flashnext/cuda_batch_kernels.zig`
- `zig/src/families/flashnext/cuda_batch_lanes.zig`
- `zig/src/families/flashnext/cuda_batch_marks.zig`
- `zig/src/families/flashnext/cuda_batch_state.zig`
- `zig/src/families/flashnext/cuda_disk.zig`
- `zig/src/families/flashnext/cuda_glue.zig`
- `zig/src/families/flashnext/cuda_images.zig`
- `zig/src/families/flashnext/cuda_kv.zig`
- `zig/src/families/flashnext/cuda_lanes.zig`
- `zig/src/families/flashnext/cuda_lanes_explain.zig`
- `zig/src/families/flashnext/cuda_lanes_load.zig`
- `zig/src/families/flashnext/cuda_lanes_snap.zig`
- `zig/src/families/flashnext/cuda_launch.zig`
- `zig/src/families/flashnext/cuda_logprob_row.zig`
- `zig/src/families/flashnext/cuda_media.zig`
- `zig/src/families/flashnext/cuda_mtp.zig`
- `zig/src/families/flashnext/cuda_mtp_draft.zig`
- `zig/src/families/flashnext/cuda_mtp_ops.zig`
- `zig/src/families/flashnext/cuda_mtp_prefill_test.zig`
- `zig/src/families/flashnext/cuda_paging_batch_test.zig`
- `zig/src/families/flashnext/cuda_prompt.zig`
- `zig/src/families/flashnext/cuda_prompt_knobs.zig`
- `zig/src/families/flashnext/cuda_prompt_logprobs.zig`
- `zig/src/families/flashnext/cuda_seq_bytes.zig`
- `zig/src/families/flashnext/cuda_seq_parts.zig`
- `zig/src/families/flashnext/cuda_snap.zig`
- `zig/src/families/flashnext/cuda_tiles.zig`
- `zig/src/families/flashnext/cuda_zero_slice.zig`
- `zig/src/native/cuda.zig`
- `zig/src/native/cuda_disk_policy_test.zig`
- `zig/src/native/cuda_flashnext_kv8_test.zig`
- `zig/src/native/cuda_vision_offer.zig`
- `zig/src/vision/qwen_cuda_media.zig`
- `zig/tests/cuda/flashnext_kv8_tests.zig`
- `zig/tests/cuda/main.zig`
- `zig/tests/cuda/main_usage.zig`
- `zig/tests/cuda/qmmf_prompt_mx_tests.zig`
- `README.md`
- `assets/mia-tensorfold-thermite.png`
