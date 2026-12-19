# Architecture

![Weave system design overview](figures/weave_design_overview.png)

## The problem

A fused MoE megakernel runs four operators — Dispatch, GEMM1 (FC1), GEMM2 (FC2) and Scatter,
plus a tail Combine — inside one kernel launch, so cross-GPU communication can overlap with
matrix compute instead of serializing against it.

Token routing breaks the static schedule that makes this work. At a fixed global token count
`S`, the routing distribution still changes:

- how many local experts are active, and therefore how many times expert weights stream from
  HBM;
- how many M tiles each expert produces, which depends on the tile height;
- how many rows arrive from remote ranks, and how many of those are duplicates of the same
  `(source rank, token)` pair;
- which rank is the bottleneck, since a step finishes when its slowest rank finishes.

Two steps with the same `S` can therefore prefer different tile shapes and different
communication configurations. Weave measures the cost of each candidate once, then evaluates
that cost model on the routing of the current step.

## Layers

```
┌──────────────────────────────────────────────────────────────────────┐
│ Python: weave_moe.mega                                               │
│   weave_mega_moe()  ──►  RuntimeSelector.select()                    │
│                            L0 hardware profile + L1 op profile       │
│                            + batched L2 routing → WeaveConfig        │
├──────────────────────────────────────────────────────────────────────┤
│ Host C++: csrc/jit_kernels                                           │
│   heuristics/weave_knob_config.hpp  parse and validate WeaveConfig   │
│   heuristics/mega_moe.hpp           tile / stage / cluster selection │
│   impls/*.hpp                       JIT compile and launch           │
├──────────────────────────────────────────────────────────────────────┤
│ Device: weave_moe/include/deep_gemm                                  │
│   v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh FP8xMXFP4  │
│   impls/sm100_fp4_fp4_mega_moe.cuh   SM100/SM103 NVFP4 megakernel    │
│   impls/sm100_bf16_mega_moe.cuh      SM100/SM103 BF16 megakernel     │
│   impls/sm90_fp8_mega_moe.cuh        H20 megakernel                  │
│   impls/amd/ep8, impls/amd/ep16      MI308X megakernels              │
│   scheduler/weave_knobs.cuh          knob constants in device code   │
│   scheduler/weave_cost_model.cuh     CTA-0 on-device policy          │
│   scheduler/weave_policy_runtime.cuh policy publication rail         │
└──────────────────────────────────────────────────────────────────────┘
```

### Host selection (per step)

`RuntimeSelector.select` in [`weave_moe/mega/selector.py`](../weave_moe/mega/selector.py)
chooses a verified variant across all four precisions (`fp8xfp4`, `fp4xfp4`, `fp8xfp8`, `bf16`)
from all-reduced routing features that `PeriodicEngine` (`weave_moe/mega/periodic.py`) extracts
once every `RECOMPUTE_N=16` steps through `BatchedFeaturePipeline`
(`weave_moe/mega/features.py`), and returns an immutable `WeaveConfig`
(`weave_moe/mega/config.py`) passed directly to C++ (no `os.environ` mutation). Steps between
recomputes return the cached selection with no collective and no D2H. Every rank executes the
exact same collective count even when a rank holds 0 tokens. The cost model itself is
[`weave_moe/mega/costmodel.py`](../weave_moe/mega/costmodel.py); see
[cost-model.md](cost-model.md) for the formula and a worked example.

Only variants that compiled and passed an accuracy guard against a same-precision reference are
eligible. Selection cannot invent a configuration that was never measured.

### Device policy (within a step)

Some decisions cannot be made on the host, because they depend on progress inside the running
kernel. [`scheduler/weave_cost_model.cuh`](../weave_moe/include/deep_gemm/scheduler/weave_cost_model.cuh)
runs a small policy on CTA 0, driven strictly by L0/L1 coefficients injected at JIT time
(`WEAVE_CTA0_*`). It retains only runtime-switchable decisions:

- `selected_r_mask` — active pull warps per SM after the head-pull phase ends;
- `selected_v_head` — the head-pull token window (`0` = single-phase full pull);
- `active_reduce_warps` — gate for the dedicated middle-phase streaming reduce warps.

CTA 0 publishes a complete `PolicyDecision` into a 64-byte aligned header in global memory, then
release-stores an epoch. Every other CTA acquire-loads the epoch and reads the decision
([`scheduler/weave_policy_runtime.cuh`](../weave_moe/include/deep_gemm/scheduler/weave_policy_runtime.cuh)).
There is no coarse whole-operator barrier in this rail.

## Three scheduling axes

Weave exposes 14 public `WEAVE_*` parameters across three orthogonal axes. The generated
reference is [TUNABLE_PARAMETERS.md](TUNABLE_PARAMETERS.md).

### Spatial (5)

Three hardware levels at once:

1. **Across GPUs.** Each GPU selects its own schedule from its own live routing histogram —
   rows per expert, unique remote pulls, outgoing sends — and coordinates through peer-to-peer
   readiness queues rather than a global barrier.
2. **Across SMs/CUs on one GPU.** Different SMs can run different communication-to-compute
   ratios. Dispatch and Scatter use independently sized active subsets (`D` and `K`, with
   `D ≠ K` allowed), so total communication bandwidth is tunable while matrix units stay busy
   on every SM.
3. **Within one SM/CU.** Resident warps or wavefronts are partitioned across communication,
   asynchronous data movement, and matrix/epilogue execution. Warp counts differ by
   architecture, and on MI308X a CU's 8 Wave64s split between communication and compute.

### Temporal (3)

Execution units change role across phases of one kernel:

- **Head.** Idle compute/epilogue warps help open remote pulls up to a quota (`WEAVE_V_HEAD`),
  and readiness published every `N` tiles (`WEAVE_READY_GROUP_SIZE`) lets GEMM1 start before a
  whole expert has arrived.
- **Middle.** Communication warps that finished pulling either become asynchronous FC2 scatter
  workers (`comm_only`) or leave the writes to the epilogue (`epilogue_only`). Tile-ready
  bitmaps and rings pipeline GEMM1 into GEMM2.
- **Tail.** Per-token arrival counts wake all warps for the cooperative weighted Combine
  reduction.

### Implementation (6)

GEMM1, GEMM2, Dispatch and Scatter are configured independently: separate tile shapes, mainloop
stage counts and epilogue register pipeline depths for the two GEMMs; register-direct pull width
and remote-pull deduplication for Dispatch; register, shared-memory or HBM staging for Scatter.
Numeric format is selected separately by `WEAVE_PRECISION_MODE`.

## Hardware backends

| Platform | Architecture | Language | Kernel entry |
|---|---|---|---|
| NVIDIA SM100 / SM103 | Blackwell; SM count read from the device (148 on the measured SM103 part) | CUDA C++ | `v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh`, `impls/sm100_fp4_fp4_mega_moe.cuh`, `impls/sm100_bf16_mega_moe.cuh` |
| NVIDIA H20 | SM90, 78 SM | CUDA C++ | `impls/sm90_fp8_mega_moe.cuh` |
| AMD MI308X | CDNA3 gfx942, 80 CU | HIP C++ | `impls/amd/ep8/megamoe_amd_ep8.hip`, `impls/amd/ep16/` |

The NVIDIA path builds through `setup.py` as `weave_moe._C` (coexisting with upstream
`deep_gemm`). The AMD EP16 path has its own builder,
[`impls/amd/ep16/build_port.py`](../weave_moe/include/deep_gemm/impls/amd/ep16/build_port.py),
which supports `--dry-run` on a host without a ROCm toolchain.

## Where the numbers come from

- End-to-end latency and bound utilization: [benchmarks.md](benchmarks.md).
- Cost-model accuracy and a complete worked example: [cost-model.md](cost-model.md).
- The published performance numbers are recomputed from checked-in receipts by
  [`scripts/verify_docs_numbers.py`](../scripts/verify_docs_numbers.py). The one exception is
  the `WEAVE_COMBINE_MERGE` prototype section of [benchmarks.md](benchmarks.md), whose receipt
  is not shipped and which is labelled accordingly.
