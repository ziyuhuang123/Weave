# Reproducible Weave Presets (`Spatial / Temporal / Implementation`)

This directory contains executable presets for NVIDIA SM103, NVIDIA H20, and AMD Instinct MI308X (`EP8` and 2-node `EP16`) together with the WeaveProfiler timeline driver, built over the unified **14 `WEAVE_*` parameters** in [../docs/TUNABLE_PARAMETERS.md](../docs/TUNABLE_PARAMETERS.md).

## Files

Runnable starting points (no preset sourcing, automatic selection stays on):

- `minimal_multigpu.py` — smallest complete single-node multi-GPU MoE: builds weights, runs
  `weave_mega_moe`, and checks the result against a PyTorch reference. SM100/SM103 `bf16`.
- `calibrate_costmodel.sh` — L0 `hwprobe` → L1 `calibrate` → L2 `select`. `--offline-demo`
  runs the L2 preview against a bundled profile with no GPU at all.
- `framework_integration.py` — the stable public facade as an inference framework uses it:
  capability gate, one symmetric buffer reused across layers, weight transform at load time,
  eager prefill, and CUDA-graph capture/replay for decode. SM100/SM103 `bf16`.

Hand-tuning presets and the profiler driver:

- `sm103_qwen38max_ep8_s1024.sh` — NVIDIA SM103 (148-SM), `fp8xfp4` / `fp4xfp4`
- `sm103_qwen38max_ep4_s1024.sh` — same, EP4
- `h20_qwen38max_ep8_s1024.sh` — NVIDIA H20 (78-SM), `fp8xfp8`
- `h20_qwen38max_ep4_s1024.sh` — same, EP4
- `mi308x_qwen38max_ep8_s1024.sh` — AMD MI308X (80-CU), single-node EP8
- `mi308x_qwen38max_ep16_s128.sh` — AMD MI308X (80-CU), 2-node 16-GPU EP16
- `mi308x_qwen38max_ep16_s16384.sh` — same, `S=16384`
- `profile_and_render_timeline.py` — 3-axis `WEAVE_*` parameter table printer & WeaveProfiler timeline renderer driver

## Quick start

```bash
# 4 GPUs, correctness-checked against a PyTorch reference
torchrun --nproc_per_node=4 examples/minimal_multigpu.py

# 2 GPUs, more tokens per rank
torchrun --nproc_per_node=2 examples/minimal_multigpu.py --tokens 128

# framework-style integration with CUDA-graph decode
torchrun --nproc_per_node=4 examples/framework_integration.py

# cost-model selection preview, no GPU required
examples/calibrate_costmodel.sh --offline-demo
```

`minimal_multigpu.py` and `framework_integration.py` target SM100/SM103 `bf16` and exit with a
clear message on other architectures. For H20, MI308X, and the quantized `fp8xfp4` /
`fp4xfp4` modes, use the presets below or the harnesses under `tests/`.

## Read this before using the presets

- **The presets disable automatic selection.** They export several historical variables that are
  no longer part of the public 14-knob surface (`WEAVE_SM0_STREAM_SCHED`, `WEAVE_REDUCE_WARPS`,
  `WEAVE_REG_BALANCE`, `WEAVE_READY_QUEUE`, `WEAVE_COMBINE_SYNC_CHUNK`). The selector treats any
  non-exempt `WEAVE_*` variable as hand tuning, so a preset run reports
  `Selection.source = "manual"` and the cost model does not participate. To exercise automatic
  selection, do not source these presets.
- **Two presets do not run the shape their filename names.**
  - Both `h20_qwen38max_ep8_s1024.sh` and `h20_qwen38max_ep4_s1024.sh` default to
    `H20_FILTER=L3.h200_pro_m128`, which runs the SM90 shape-coverage case with `hidden=7168`,
    `intermediate_hidden=3072`, `E=48×ranks`, `K=6` and 128 tokens per rank
    (`tests/test_mega_moe_sm90.py:402`) — not Qwen3.8-Max (`E=512, K=10, H=8192, I=2048`) at
    `S=1024`. Override `H20_FILTER` to select a different case.
  - `sm103_qwen38max_ep4_s1024.sh` passes `--num-experts 256 --num-topk 8 --hidden 7168
    --intermediate-hidden 2048`, i.e. `E=256, K=8, H=7168, I=2048`, not Qwen3.8-Max. Its own
    header comment states that shape. `sm103_qwen38max_ep8_s1024.sh` does run Qwen3.8-Max
    (`E=512, K=10, H=8192, I=2048`), and the MI308X presets pass `--model qwen38max`.
- The presets are **hand-tuning examples**, not the reproduction entry point for the published
  tables. For reproduction see [../docs/benchmarks.md](../docs/benchmarks.md).

## 3-Axis Taxonomy

| Axis | Responsibility | Unified `WEAVE_*` Parameters |
|---|---|---|
| **Spatial** (5) | Cross-SM/CU heterogeneous mixing, independent Dispatch/Scatter SM subsets, and intra-SM/CU warp/wave ratios | `WEAVE_DISPATCH_ACTIVE_SMS`, `WEAVE_SCATTER_ACTIVE_SMS`, `WEAVE_DISPATCH_WARPS`, `WEAVE_SCATTER_WARPS`, `WEAVE_CU_WAVE_SPLIT` |
| **Temporal** (3) | Opening helper pull, fine-grained `N`-tile readiness, and middle async Scatter role transitions | `WEAVE_V_HEAD`, `WEAVE_READY_GROUP_SIZE`, `WEAVE_SCATTER_OWNER` |
| **Implementation** (6) | Independent GEMM1, GEMM2, Dispatch, and Scatter tile, multi-stage pipeline, and staging configurations | `WEAVE_PRECISION_MODE`, `WEAVE_GEMM1_CONFIG`, `WEAVE_GEMM2_CONFIG`, `WEAVE_REG_PULL_BYTES`, `WEAVE_DEDUP_MODE`, `WEAVE_SCATTER_STAGING` |

## Profiler driver

```bash
python examples/profile_and_render_timeline.py --preset sm103 --no-render
python examples/profile_and_render_timeline.py --preset h20 --no-render
python examples/profile_and_render_timeline.py --preset mi308x_ep8 --no-render
```
