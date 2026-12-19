[English](README.md) | [简体中文](README_zh.md)

# Weave: Routing-Adaptive Runtime Scheduling for MoE Megakernels

Weave is a fused MoE megakernel system in C++/CUDA/HIP, built on
[DeepGEMM](https://github.com/DeepSeek-AI/DeepGEMM). It runs Dispatch, GEMM1, GEMM2, Scatter and
the tail Combine inside one kernel launch, and chooses the kernel configuration per decoding
step from the routing of that step.

Paper: [Weave: Routing-Adaptive Runtime Warp Scheduling for MoE Megakernels](https://arxiv.org/abs/2611.27765)
(arXiv:2611.27765).

## What problem it solves

Fusing the MoE operators lets cross-GPU communication overlap with matrix compute. Token routing
decides how well that works, and it changes every step.

At a fixed global token count `S`, the routing distribution still changes:

- how many local experts are active, and so how many times expert weights stream from HBM;
- how many M tiles each expert produces at a given tile height;
- how many rows arrive from remote ranks, and how many are duplicate `(source rank, token)` pairs;
- which rank is the bottleneck — a step finishes when its slowest rank finishes.

Two steps with the same `S` can prefer different tile shapes and different communication
configurations. A table keyed on `S` cannot express that. Weave measures each candidate
configuration once, then evaluates a small cost model on the live routing and takes the cheapest
verified variant.

![Weave system design overview](docs/figures/weave_design_overview.png)

## Supported hardware and precision

| Platform | Architecture | Language | Precision (`WEAVE_PRECISION_MODE`) |
|---|---|---|---|
| NVIDIA SM100 / SM103 | Blackwell; SM count read from the device (148 on the measured SM103 part) | CUDA C++ | `0` = `fp8xfp4` (default), `1` = `fp4xfp4` (NVFP4), `3` = `bf16` |
| NVIDIA H20 | SM90, 78 SM | CUDA C++ | `2` = `fp8xfp8` |
| AMD MI308X | CDNA3 gfx942, 80 CU | HIP C++ | FP8, single-node EP8 and two-node EP16 |

Modes accept the numeric code or a spelling: `nvfp4` → `fp4xfp4`, `fp8` → `fp8xfp8`,
`bf16xbf16` → `bf16`. Spellings are case-insensitive. SM10x accepts modes 0, 1 and 3 and rejects
2; SM90 accepts only 2. A mismatch raises `ValueError` before any buffer is allocated.

`fp8xfp4` means FP8 activations against MXFP4 weights. `fp4xfp4` means NVFP4 on both sides.
These are different numeric formats, and the performance table below labels them per system.

## Installation

The pip package is **`weave-moe`** (import name `weave_moe`, CLI `weave-moe`). It installs
side by side with upstream `deep_gemm` / `sgl-deep-gemm`: separate extension module
(`weave_moe._C`, linked with `-Wl,-Bsymbolic` and a version script on Linux), separate JIT
cache root (`~/.cache/weave_moe/jit`), and separate environment-variable prefix (`WEAVE_*`,
never `DG_*`).

### Requirements

| Component | Supported |
|---|---|
| Python | >= 3.10 |
| PyTorch | >= 2.6, CUDA build (NVIDIA) or ROCm build (AMD) |
| CUDA toolkit (`nvcc`) | 12.8+ / 13.x, matching the PyTorch CUDA major |
| GPU | NVIDIA SM90 (H20) / SM100 (`B200`) / SM103 (`B300`); AMD `gfx942` (MI308X) |
| ROCm (AMD only) | 6.4+ / 7.x with `hipcc`/`clang` and an `aiter_meta` CK tree |
| Build deps | `setuptools>=64`, `wheel`; `torch` importable in the build environment |

`nvcc` must be on `PATH` (or `CUDA_HOME` set): kernels are JIT-compiled at runtime, and the
wheel bundles the CUTLASS/CuTe and Weave headers they need. A C++20 compiler is required to
build the `weave_moe._C` extension.

### From a wheel or sdist

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch                      # CUDA/ROCm build, must already be present
pip install --no-build-isolation weave_moe-0.1.0-*.whl
# or, from a source distribution (compiles weave_moe._C, needs nvcc + torch):
pip install --no-build-isolation weave_moe-0.1.0.tar.gz
```

`--no-build-isolation` is required for the sdist so the build links against the installed
PyTorch. Building a CUDA wheel without a CUDA PyTorch fails loudly instead of silently shipping
a package without kernels; set `WEAVE_SKIP_CUDA_BUILD=1` (or `WEAVE_TARGET=rocm`) to build a
pure-Python CPU/ROCm package on purpose.

### From a git checkout

```bash
git clone --recurse-submodules https://github.com/ziyuhuang123/weave.git
cd weave
# if you cloned without --recursive:
git submodule update --init --recursive

pip install --no-build-isolation .
```

The `third-party/cutlass` and `third-party/deep_jit` submodules must be populated for a source
build; the sdist already contains the headers they provide.

Use a **non-editable** install to run kernels. The build copies the CUTLASS/CuTe headers into
the package's `weave_moe/include/` directory, and the runtime JIT compiles against that
directory. `pip install -e .` leaves the headers out of the source tree, so an editable install
imports fine but every kernel launch fails with
`fatal error: cutlass/arch/barrier.h: No such file or directory`. Editable installs are only
suitable for pure-Python work (selector, cost model, CLI); see [CONTRIBUTING.md](CONTRIBUTING.md).

The AMD EP16 kernels use a separate builder,
`weave_moe/include/deep_gemm/impls/amd/ep16/build_port.py`, and need a ROCm toolchain.

The sdist and wheel contain the runtime package only. `scripts/`, `tests/`, `examples/`,
`docs/`, `results/`, `data/`, `ablation/` and `baselines/` are in the git repository but are
pruned from the distributions (see [MANIFEST.in](MANIFEST.in)), so every command and receipt
link below that names one of those directories needs a
[git checkout](https://github.com/ziyuhuang123/weave), not an installed package.

### Verify the installation

Run these outside the source tree:

```bash
python -c "import weave_moe; print(weave_moe.__version__, weave_moe._HAS_CUDA_EXT)"
weave-moe info                                   # version, GPU fingerprint, toolchains, profiles
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for build variables and CPU-only tests.

## Minimal example

One process per GPU; the expert-parallel size is the process-group world size.

```python
import torch
import torch.distributed as dist
from weave_moe.mega import SymmBuffer, weave_mega_moe

dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(rank)

E, K, H, I = 512, 10, 8192, 2048   # experts, top-k, hidden, intermediate
tokens = 128                       # token capacity on this rank

# The buffer must be built for the precision you will run.
buf = SymmBuffer(dist.group.WORLD, E, tokens, K, H, I, mma_type="fp8xfp4")

# y is the output tensor; l1_weights / l2_weights are the backend's weight tuples.
# num_global_tokens is the token count summed over ALL ranks (identical on every rank).
# It lets runtime selection rescale its routing sample to the current step immediately;
# without it, selection re-samples only every 16 steps and can lag behind token-count changes.
weave_mega_moe(y, l1_weights, l2_weights, buf, mma_type="fp8xfp4", site=0,
               num_global_tokens=tokens * world)
```

For inference-framework integrations (such as SGLang; see
[docs/SGLANG_INTEGRATION.md](docs/SGLANG_INTEGRATION.md)), the stable top-level API in
`weave_moe` exports `supports_moe_config`, `allocate_symm_buffer`, `transform_moe_weights`,
`weave_mega_moe`, and `WeaveConfig`.

Signature:

```python
weave_mega_moe(y, l1_weights, l2_weights, sym_buffer, mma_type=None, *,
               precision_mode=None, routing_stats=None, num_global_tokens=None,
               tokens_uniform=None, site=None, config=None, **kwargs)
```

Keyword arguments are forwarded to the selected backend unchanged. `site` isolates
selector state per layer when layers share one symmetric buffer; `config` passes an explicit
immutable `WeaveConfig` directly to C++ without touching `os.environ`. `num_global_tokens`
is the token count summed over all ranks (every rank must pass the same value); it rescales
the periodic routing sample to the current step, so a token-count change takes effect
immediately instead of at the next extract (the sampling period is 16 steps). Without it,
multi-rank cost-model selection warns once when this rank's token count drifts more than 20%
from the sampled step. Never pass a rank-local count: ranks would select different variants
and the first-call cross-rank agreement check raises. `tokens_uniform=True` derives the hint
as `local tokens × world` under the caller's guarantee that every rank holds the same local
count; a wrong guarantee fails that same check.

The snippet above is a sketch: `y`, `l1_weights` and `l2_weights` come from your framework.
For complete, runnable programs — weight construction, a PyTorch reference and a correctness
check — start with [`examples/`](examples/README.md):

```bash
# Minimal single-node multi-GPU MoE, checked against a PyTorch reference (SM100/SM103, bf16)
torchrun --nproc_per_node=4 examples/minimal_multigpu.py

# Calibrate the cost model on this machine, then preview a selection
examples/calibrate_costmodel.sh --ep 8 --model qwen3.8-2.4t
examples/calibrate_costmodel.sh --offline-demo      # L2 preview only, no GPU needed

# Framework-style integration: capability gate, weight load, prefill + CUDA-graph decode
torchrun --nproc_per_node=4 examples/framework_integration.py
```

The platform test harnesses cover the quantized modes and larger shapes:

```bash
# SM100 / SM103, FP8 x MXFP4, 8 ranks
python tests/test_mega_moe.py --num-processes 8 --num-max-tokens-per-rank 1024 \
    --num-tokens 1024 --hidden 8192 --intermediate-hidden 2048 \
    --num-experts 512 --num-topk 10 --num-shared-experts 0 --mma-type fp8xfp4

# SM100 / SM103, NVFP4
python tests/test_nvfp4_mega_moe.py --num-processes 8 --num-max-tokens-per-rank 1024 \
    --num-tokens 1024 --hidden 8192 --intermediate-hidden 2048 \
    --num-experts 512 --num-topk 10 --num-shared-experts 0

# H20 SM90 shape-coverage suite
python tests/bench_h20_ep8.py --num-processes 8
```

## Performance

3 hardware platforms × 6 MoE models × 5 global token counts `S ∈ {16, 128, 1024, 8192, 16384}`,
real ShareGPT routing, 90 cells. Receipt:
[`results/bound_utilization_90cells_3hw.json`](results/bound_utilization_90cells_3hw.json).

**Precisions differ between systems.** The table below is not a same-precision comparison on
SM103. Read the precision column with the speedup column.

| Platform | Weave precision | Baselines compared | Baseline precision |
|---|---|---|---|
| 8× NVIDIA SM103 (148 SM), EP8 | **NVFP4 × NVFP4** | DeepGEMM-MegaMoE | **FP8 × MXFP4** |
| | | FlashInfer, SGLang, mKernel, FlashMoE, NanoFlow | not recorded in the shipped receipt |
| 8× NVIDIA H20 (SM90), EP8 | FP8 × FP8 | DeepGEMM-MegaMoE, FlashInfer | FP8 × FP8 |
| 16× AMD MI308X (CDNA3), 2-node EP16 | FP8 × FP8 | AITER-1stage, vLLM (RCCL + 2-stage CK) | FP8 × FP8 |

Speedup is against the fastest baseline in the same cell. Bound-resource utilization is
`100 · T_bound / measured_latency`, where `T_bound` is the slowest rank's lower bound across HBM
bandwidth, interconnect bandwidth and peak compute, using theoretical peaks only.

| Platform | Cells | Speedup geomean | Speedup peak | Util. geomean | Util. peak | Weave fastest |
|---|---:|---:|---:|---:|---:|---:|
| SM103 (148 SM), EP8 | 30 | **1.219×** | **1.97×** | 32.5% | 64.4% | 30 / 30 |
| H20 (SM90), EP8 | 30 | **1.212×** | **1.61×** | 53.6% | 85.5% | 30 / 30 |
| MI308X (CDNA3), 2-node EP16 | 30 | **1.875×** | **2.87×** | 16.1% | 81.5% | 30 / 30 |

**The MI308X EP16 row is a per-cell best-of across three Weave kernel builds, not one build.**
Its source CSV labels 18 cells `v70`, 11 `v30` and 1 `v31`; in all 12 non-`v70` cells the champion
`v70` kernel was the slower of the two (−40.31 % to −4.15 %). Details, the one cell that matches
neither receipt, and the baseline column the champion receipt excludes are in
[docs/benchmarks.md](docs/benchmarks.md#mi308x-ep16-the-30-published-cells-are-a-per-cell-best-of-across-three-kernel-builds).

![End-to-end speedup across 6 models × 5 batch sizes on 3 platforms](docs/figures/weave_eval_3hw_speedup.png)

![Bound-resource utilization across the same 90 cells](docs/figures/weave_bound_utilization_3hw.png)

For a **matched-precision** comparison, see the GC-MoE EP4 table in
[docs/benchmarks.md](docs/benchmarks.md): FP8 × FP8 on H20 and FP8 × MXFP4 on SM103, paired
palindromic windows, `num_shared_experts = 0`.

Recompute every number above without a GPU, from a git checkout:

```bash
python scripts/verify_docs_numbers.py
```

## Using the cost model

Selection is automatic across all four precisions (`fp8xfp4`, `fp4xfp4`, `fp8xfp8`, `bf16`).
With no startup `WEAVE_*` tuning variable set and no explicit `config=`, `weave_mega_moe`
evaluates the measured cost model on all-reduced routing features and passes an immutable
`WeaveConfig` directly to C++ (never mutating `os.environ`). `PeriodicEngine` re-extracts those
features once every `RECOMPUTE_N=16` steps; the steps in between return the cached selection
with zero collectives and zero device-to-host copies.

The package ships bundled profiles in `weave_moe/mega/profiles/` covering the 6 reference MoE
models on SM103 EP4 (`fp8xfp4`, `fp4xfp4`, plus 2 `bf16` models), SM100 (B200) EP4 (`fp8xfp4`),
H20 EP8 (`fp8xfp8`), and MI308X EP8 (`fp8xfp8`). All four platform families also ship an L0
hardware profile (`hw__*`) and a hardware-model deploy document (`hwmodel__*`), which the
`hwmodel` tier below uses to select with no per-model calibration at all.
On a new GPU model, EP size, or MoE shape, calibrate once:

```bash
# L0: measure hardware constants. Use the EP size you deploy on; the peer tests
# need at least 2 visible GPUs.
weave-moe hwprobe --ep 8

# L1: calibrate every compiled variant for one model shape, on top of the L0 profile.
weave-moe calibrate --model qwen3.8-2.4t --ep 8 \
    --hw-profile ~/.cache/weave_moe/costmodel/hw__<hw_id>.json
```

`--model` accepts any of the 12 presets in `weave_moe.mega.fingerprint.MODEL_PRESETS`: the six
reference shapes `qwen3.8-2.4t`, `qwen3.5-35b`, `qwen3.5-122b`, `qwen3.5-397b`, `minimax-m3`,
`dskv4-flash`, and six public-model shapes `qwen3-235b`, `qwen3-30b-a3b`, `qwen2-57b`,
`deepseek-v3`, `glm-4.5`, `minimax-m2`. Aliases (`qwen3.8-max`, `dsv3`, `glm4.5`, ...) and
`_`/space spellings resolve to the same shape, and an explicit `E<num>_K<num>_H<num>_I<num>`
tuple is accepted too. An unknown name raises `KeyError` listing every valid preset.
Alternatively `--hf-config` reads a HuggingFace `config.json`, or you can pass
`--num-experts / --top-k / --hidden-size / --intermediate-size` explicitly.

User profiles are written to `~/.cache/weave_moe/costmodel/` (searched before bundled
`weave_moe/mega/profiles/`). Archived calibration and validation receipts are in
[`results/costmodel/`](results/costmodel/).

Selection order, from `RuntimeSelector.select` (`weave_moe/mega/selector.py`):

1. Explicit `config=WeaveConfig(...)` → used verbatim (`source="explicit"`).
2. Any startup `WEAVE_*` tuning variable set → manual mode (`source="manual"`).
3. `WEAVE_COSTMODEL=0` → compiled defaults (`source="disabled"`).
4. Matching `OpProfile` found (user cache or bundled) → cost-model selection
   (`source="costmodel"`). Routing features are re-extracted once every `RECOMPUTE_N=16` steps
   by `PeriodicEngine`; other steps return the cached selection with no collective and no D2H.
   **Measured kernel-time tables are consulted before the fitted formula**: when
   `weave_moe/mega/measured/` ships a table for the resolved plan, the raw per-variant kernel
   timings at the queried token level decide (`source="measured"`, `"measured_decode"` on the
   decode fixed-config path, `"measured_nosample"` before the first sample when a global-token
   hint is given, `"measured_default"` when the table keeps the compiled default). The fitted
   `costmodel` / `hwmodel` ranking runs only when no measured table applies.
   Decode-sized steps (a globally consistent `num_global_tokens <= 128`) take a separate
   fixed-config path: one cached config per token bucket, zero feature extraction and zero
   collective (`source="decode_fixed"`, or `"measured_decode"` when a measured table decides).
5. No per-model calibration but a hardware-model deploy doc for this `(hw_id, precision)` →
   **hardware-model selection** (`source="hwmodel"`). The paper formula runs in C++
   (`_C.select_hwmodel_from_vec`), bit-for-bit identical to the Python reference, with all
   routing-independent coefficients precomputed once at profile load (≈16 µs/select). Candidates
   are legality-filtered per shape, and a residual-derived guard keeps the host heuristic's dynamic
   `BLOCK_M` unless the predicted gain clears the leave-one-model-out error. This needs **no
   per-model calibration** — only the machine's L0 hardware profile (`weave-moe hwprobe`).
6. No hardware profile either → compiled host defaults (`source="compiled_default"`), with a
   one-time warning to run `weave-moe hwprobe --ep <N>`.
7. During CUDA graph capture → pinned config for `(sym_buffer, site)` (`source="graph_pinned"`),
   zero collectives.

On B200 EP4 (`fp8xfp4`, 6 models × 200 steps × 5 interleaved rounds), the hardware model with **no
per-model calibration** (leave-one-model-out hardware params, synthetic routing only) is faster than
the **official upstream `09e7d8e`** on every model — whole-sequence geomean **+8.69%** (1.0869×),
drop-first-2 **+10.74%** (1.1074×) — and within **0.6%** of the per-step oracle on that same
drop-first-2 sequence (**2.26%** over the whole 200-step sequence; the two conventions are not
interchangeable). Against the
compile-time default it is 1.099× (whole) / 1.106× (drop-first-2), and it tracks the
per-model-calibration costmodel to <0.1%. The hardware constants are measured by `weave-moe hwprobe`
(one run per machine generates the L0 profile); the directly-measured `B_mem` is held fixed in the
fit, which *improved* the leave-one-model-out regret (B200 mean 2.72%→2.19%).
See [`results/costmodel/hwmodel/b200_accept/summary.md`](results/costmodel/hwmodel/b200_accept/summary.md)
and [`docs/cost-model.md`](docs/cost-model.md) (provenance of each hardware quantity).

On the H20 EP8 reference grid (6 models × 24 cells), the geomean ratio of selected to best
measured arm is 1.0008–1.0119 and the worst single-cell regret is 19.37% (one cell,
`qwen3.5-397b` S=256 `zipf:1.5`, reported as measured). On the H20 held-out gate grid
(6 models × 9 cells, S ∈ {2048, 6144, 12288} × zipf ∈ {0.7, 1.2, 2.0}, never used in
calibration) all six models pass geomean ≤ 1.02 and max regret ≤ 5% (measured 0.15%–4.90%).
On SM103 EP4 holdout
grids, `fp8xfp4` achieves 1.01159 geomean / 4.94% max regret across 54 cells
([`results/costmodel/knobs_b300/`](results/costmodel/knobs_b300/)) and `fp4xfp4`/`bf16` pass
all 8/8 holdout sets against geomean ≤ 1.02, regret ≤ 5% and not-slower-than-`compiled_default`
([`results/costmodel/b300_ep4_fp4/`](results/costmodel/b300_ep4_fp4/)). On the wider 24-cell
reference grid the same receipts give 6/8, and two sets are marginally slower than the compiled
default; see
[docs/benchmarks.md](docs/benchmarks.md#sm103-ep4-quantized-modes-the-reference-grid-is-weaker-than-the-holdout-grid).
These are **offline cost-model** metrics: the arm the model picks on the cell's own routing,
scored against the measured arms. They are not a claim about the arm the runtime launches,
which selects on features from an earlier recompute step; see
[docs/benchmarks.md](docs/benchmarks.md#runtime-vs-offline-selection-on-the-holdout-grids)
for the measured gap. 8 of the 54 `fp8xfp4` holdout cells are slower than `compiled_default`
(overall geomean 0.97178, i.e. faster on average).

**MI308X EP8 does not meet that bar.** Its bundled profiles are shipped and used, but both
validation reports record `all_pass: false`: the predicted-vs-measured ranking (Spearman) is
below 0.8 on every model in both grids, and single-cell regret reaches 9.35% on holdout and
17.69% on reference. No model is slower than `compiled_default` on geomean. See
[docs/benchmarks.md](docs/benchmarks.md#mi308x-ep8-cost-model-validation-does-not-pass-the-published-gates).

See [docs/cost-model.md](docs/cost-model.md) for the formula and a complete worked example.

## Scheduling axes

Weave exposes 14 public `WEAVE_*` parameters across three orthogonal axes:

- **Spatial (5)** — active SM/CU subsets for Dispatch and Scatter independently, warps per SM
  assigned to communication, and the per-CU wave split on MI308X.
- **Temporal (3)** — the opening helper-pull quota, tile-granularity readiness publishing, and
  whether freed communication warps or the epilogue own the FC2 scatter.
- **Implementation (6)** — numeric format, independent GEMM1 and GEMM2 tile/stage/epilogue
  configurations, register pull width, remote-pull deduplication, and scatter staging.

![Multi-granularity spatial partitioning and dynamic temporal roles](docs/figures/weave_design_rolegraph.png)

## The 14 WEAVE_* parameters

Weave exposes **14 unified parameters across 3 axes** (Spatial 5 / Temporal 3 / Implementation 6) covering cross-SM/CU and intra-SM/CU partitioning, dynamic temporal role transitions, and independent per-operator configurations. With no startup `WEAVE_*` tuning override and no explicit `config=WeaveConfig(...)`, `RuntimeSelector` resolves unset parameters (`0` / `auto`) from the bundled or calibrated profile and periodically batched routing features across `fp8xfp4`, `fp4xfp4`, `fp8xfp8`, and `bf16`. See [docs/TUNABLE_PARAMETERS.md](docs/TUNABLE_PARAMETERS.md) and [docs/cost-model.md](docs/cost-model.md).

### Spatial

| Parameter | Category | Values (`0` = auto) | Mechanism | Code (`host` / `kernel`) |
|---|---|---|---|---|
| `WEAVE_DISPATCH_ACTIVE_SMS` | Spatial | `0=auto`, `D=1..N` (`D != K`) | Cross-SM/CU active Dispatch subset; remaining SMs/CUs prefetch and start GEMM1 immediately | `csrc/apis/mega_moe_v2.cpp:400` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:467` |
| `WEAVE_SCATTER_ACTIVE_SMS` | Spatial | `0=auto`, `K=1..N` (`K != D`) | Cross-SM/CU active Scatter subset; tail Combine still uses all SMs/CUs | `csrc/apis/mega_moe_v2.cpp:487` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:98` |
| `WEAVE_DISPATCH_WARPS` | Spatial | `0=auto`, `4`, `8` | Intra-SM communication warps per CTA assigned to remote token/scale pulling | `csrc/apis/mega_moe_v2.cpp:378` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:109` |
| `WEAVE_SCATTER_WARPS` | Spatial | `0=auto`, `4`, `8` | Intra-SM/CU communication warps/waves dedicated to async FC2 scatter | `csrc/apis/mega_moe_v2.cpp:492` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:99` |
| `WEAVE_CU_WAVE_SPLIT` | Spatial | MI308X: `auto, 0-8, 4-4, 8-0`; H20: `auto` or `E` | MI308X per-CU 8-Wave64 comm/compute split; H20 GEMM1/GEMM2 expert-stream interleaving | `csrc/jit_kernels/heuristics/weave_knob_config.hpp:229` / `weave_moe/include/deep_gemm/impls/amd/ep8/megamoe_amd_ep8.hip:91` |

### Temporal

| Parameter | Category | Values (`0` = auto) | Mechanism | Code (`host` / `kernel`) |
|---|---|---|---|---|
| `WEAVE_V_HEAD` | Temporal | `0=auto`, `N=1..65536` | Opening pull quota for helper warps before transitioning into GEMM1 | `csrc/apis/mega_moe_v2.cpp:442` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:88` |
| `WEAVE_READY_GROUP_SIZE` | Temporal | `0=full expert`, `1, 2, 4, 8, 16` | Publishes readiness every `N` `BLOCK_M` tiles so GEMM1 starts before full expert arrives | `csrc/apis/mega_moe_v2.cpp:452` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:89` |
| `WEAVE_SCATTER_OWNER` | Temporal | `0=epilogue_only`, `1=comm_only` | Assigns FC2 cross-GPU scatter either to epilogue warps directly or to freed comm warps | `csrc/apis/mega_moe_v2.cpp:474` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:91` |

### Implementation

| Parameter | Category | Values (`0` = auto) | Mechanism | Code (`host` / `kernel`) |
|---|---|---|---|---|
| `WEAVE_PRECISION_MODE` | Implementation | `0=fp8xfp4`, `1=fp4xfp4`, `2=fp8`, `3=bf16` | Tensor/Matrix Core numeric format across GEMM1 and GEMM2 | `csrc/jit_kernels/heuristics/weave_knob_config.hpp:451` / `weave_moe/include/deep_gemm/scheduler/weave_knobs.cuh:621` |
| `WEAVE_GEMM1_CONFIG` | Implementation | `0=auto` or `BM[:STORE_BM[:BK[:ST[:EPI]]]]` (`EPI=0..4`) | Independent FC1 tile & multi-stage mainloop/epilogue configuration | `csrc/apis/mega_moe_v2.cpp:242` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:92` |
| `WEAVE_GEMM2_CONFIG` | Implementation | `0=auto` or `BM[:STORE_BM[:BK[:ST[:EPI]]]]`; v2: only STORE_BM differs | FC2 store-height specialization with explicit shared-ring legality gates | `csrc/apis/mega_moe_v2.cpp:243` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:78` |
| `WEAVE_REG_PULL_BYTES` | Implementation | `0=SMEM`, `1024/2048/4096` (NV/EP8), `8192` (MI308X EP16) | Dispatch register-direct pull chunk width per warp/wavefront (preserves SMEM/LDS for GEMM) | `csrc/apis/mega_moe_v2.cpp:392` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:76` |
| `WEAVE_DEDUP_MODE` | Implementation | `0=off`, `1=on` | Dispatch remote-pull deduplication: pulls unique `(src_rank, token)` once and fans out locally | `csrc/apis/mega_moe_v2.cpp:462` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:90` |
| `WEAVE_SCATTER_STAGING` | Implementation | `0=reg`, `1=smem`, `2=hbm` | Scatter staging path: multi-stage register-direct (`reg`), shared memory (`smem`), or HBM buffer (`hbm`) | `csrc/apis/mega_moe_v2.cpp:480` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:97` |

## Documentation

| Page | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Layers, host selection, the CTA-0 on-device policy, the three axes |
| [docs/WEAVE_TWO_LEVEL_FRAMEWORK.md](docs/WEAVE_TWO_LEVEL_FRAMEWORK.md) | Short L0/L1/L2 overview, selection precedence, legal `BLOCK_M` sets per backend |
| [docs/cost-model.md](docs/cost-model.md) | L0 / L1 / L2, the formula, a complete worked example, accuracy |
| [docs/benchmarks.md](docs/benchmarks.md) | Measurement contract, every table's receipt, reproduction steps |
| [docs/TUNABLE_PARAMETERS.md](docs/TUNABLE_PARAMETERS.md) | Generated parameter reference |
| [docs/AUTOTUNE_AND_TUNING_GUIDE.md](docs/AUTOTUNE_AND_TUNING_GUIDE.md) | Calibration and tuning workflow |
| [docs/SGLANG_INTEGRATION.md](docs/SGLANG_INTEGRATION.md) | SGLang coexistence, symbol isolation, and serving integration |
| [docs/scaling-factor-format.md](docs/scaling-factor-format.md) | Scaling-factor layouts for the quantized backends |
| [docs/PACKAGING.md](docs/PACKAGING.md) | Per-platform requirements, sdist/wheel contents, the release script |
| [docs/faq.md](docs/faq.md) | Common questions |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Build, tests, rules for changes |
| [CHANGELOG.md](CHANGELOG.md) | Notable changes |
| [baselines/README.md](baselines/README.md) | Baseline installation and per-platform arms |
| [ablation/README.md](ablation/README.md) | Four-arm ablation, cost-model ranking, profiler capture |
| [data/routing/README.md](data/routing/README.md) | Public routing statistics |

WeaveProfiler timelines captured from single executions, aligning on-device software traces with
hardware counters:

![SM103 WeaveProfiler software and hardware timeline](docs/figures/weaveprofiler_sm103_timeline.png)

![H20 WeaveProfiler software and hardware timeline](docs/figures/weaveprofiler_h20_timeline.png)

![MI308X 16-GPU EP16 WeaveProfiler software and hardware timeline](docs/figures/weaveprofiler_mi308x_timeline.png)

## Limitations

- **The SM103 end-to-end comparison is not same-precision.** Weave runs NVFP4 × NVFP4 there while
  the official DeepGEMM arm defaults to FP8 × MXFP4. The shipped receipt does not record a
  numeric format for FlashInfer, SGLang, mKernel, FlashMoE or NanoFlow, so no precision claim is
  made for those columns.
- **`fp4xfp4` (NVFP4) defaults to the `v1` kernel base; the `v2` base is opt-in and experimental.**
  `allocate_symm_buffer` picks `default_kb = "v1"` for `fp4xfp4` (`weave_moe/mega/__init__.py`).
  Setting `WEAVE_KERNEL_BASE=v2` (or passing it in `config=`) selects the verbatim-upstream
  `v2_sgl` base and emits a `RuntimeWarning`: staging now writes the per-token activation scales
  that kernel expects, but v2 **has not been cleared end-to-end on a real quantized checkpoint**,
  so real models should stay on the default. Everything [docs/v2_advantages.md](docs/v2_advantages.md)
  says about "B200 NVFP4 defaults" describes that **opt-in** v2 path, not the default `fp4xfp4`
  path. `fp8xfp4` is the opposite: it defaults to the `v2` inference base and `WEAVE_KERNEL_BASE=v1`
  is rejected there (the legacy kernel was removed after v2 beat it on all 30 B200 EP4 ShareGPT
  cells); `bf16` always uses v1.
- **The v2 NVFP4 FP8 combine is opt-in, not a default.** `WEAVE_V2_FP8_COMBINE=1` enables
  upstream's FP8 combine, which roughly halves the cross-card return traffic but quantizes the
  expert output to FP8, so the result is no longer bit-identical to upstream's BF16 combine. It
  defaults to upstream's OFF and is never chosen by the cost model; the caller opts in accepting
  the quantization error. Every rank must agree on it (the buffer rendezvous enforces equal
  sizes). The only v2 NVFP4 default that differs from upstream is the output-bit-identical,
  size-gated SIMT dispatch pull. See [docs/v2_advantages.md](docs/v2_advantages.md).
- **Weave is not always faster.** On single-node MI308X EP8 the unified 14-knob build is 0.977×
  the official baseline over the full 48-cell ablation grid; its advantage is at small batch
  (1.768× at `S ≤ 128`). In the matched-precision SM103 GC-MoE sweep it is slower at
  `S_rank = 128` and `256`. Both results are documented in [docs/benchmarks.md](docs/benchmarks.md).
- **Some SM103 candidates are held out on measured evidence.** Decoupled `BM1 != BM2` tiles,
  8-warp dispatch/scatter, and `WEAVE_READY_GROUP_SIZE > 0` are excluded from the SM103 candidate
  set pending correctness fixes; `WEAVE_DEDUP_MODE=1` is held at default `0` on SM103 because
  hottest-expert concentration is not isolated in the SM103 calibration set; and local combine
  pre-reduction (`WEAVE_COMBINE_MERGE`) was evaluated and not merged because every measured cell
  was slower (+24%..+172%; see [docs/benchmarks.md](docs/benchmarks.md)).
- **Setting any startup `WEAVE_*` tuning variable disables automatic selection.** This includes
  variables outside the public 14-knob surface. Those variables are still consumed by the kernels
  (they are internal knobs, not dead ones), but they are not part of the documented parameter set
  and the cost model does not tune them. The launch presets in `examples/` export several of them
  (`WEAVE_SM0_STREAM_SCHED`, `WEAVE_REDUCE_WARPS`, `WEAVE_REG_BALANCE`, `WEAVE_READY_QUEUE`,
  `WEAVE_COMBINE_SYNC_CHUNK`), so a preset run reports `source="manual"`; see
  [examples/README.md](examples/README.md).
- **The upstream raw measurements are not shipped.** 11 of the 12 entries in the ledger's
  `sources` list point at a `paper_data/` directory that is not in this repository. The published
  numbers still recompute from the shipped ledger, but regenerating the ledger from raw
  measurements requires those files.
- **Figure rendering needs the Arial font.** Both figure scripts assert its presence and abort
  with `AssertionError: Arial font required` otherwise; Arial is not freely redistributable, so
  a stock Linux host needs it installed first. Both render from the shipped ledger by default.
  Only the bound-utilization script's `--rebuild` mode additionally needs `WEAVE_PAPER_DATA_DIR`
  pointing at the unshipped upstream measurements.
- **Only the three platforms above are measured.** Other architectures are not covered.
- **No EPLB latency claim.** The shipped EPLB data is routing statistics only; it shows mean rank
  imbalance falling from 1.361 to 1.001 with 32 redundant experts, not an end-to-end speedup.

## Citation

```bibtex
@misc{huang2026weaveroutingadaptiveruntimewarp,
      title={Weave: Routing-Adaptive Runtime Warp Scheduling for MoE Megakernels},
      author={Ziyu Huang and Yangjie Zhou and Chenhao Zhu and Hongzhe Yan and Tianwei Qiao and Sicheng He and Zihan Liu and Peng Yu and Shulai Zhang and Xingxun Tang and Xinhao Luo and Minyi Guo and Xiu Lin and Yinghao Yu and Guodong Yang and Liping Zhang and Shixuan Sun and Qingyun Chen and Jingwen Leng},
      year={2026},
      eprint={2611.27765},
      archivePrefix={arXiv},
      primaryClass={cs.DC},
      url={https://arxiv.org/abs/2611.27765},
}
```

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE). This repository derives from DeepGEMM and
retains its copyright notice.
