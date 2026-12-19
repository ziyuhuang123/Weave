# Weave Measured L0/L1/L2 Scheduling Architecture

Weave schedules fused MoE megakernels through a single converged pipeline built over the unified **14-knob surface** (Spatial 5, Temporal 3, Implementation 6; see [TUNABLE_PARAMETERS.md](TUNABLE_PARAMETERS.md)). Most `WEAVE_*` tuning knobs treat `0` as `auto`; `WEAVE_DEDUP_MODE` instead distinguishes *unset* (auto, resolved by a live gate) from an explicit `0` or `1`. Any explicit `WEAVE_*` tuning override bypasses automatic selection for that launch.

This page is the short overview. The formula, the coefficient definitions and a complete worked
example are in [cost-model.md](cost-model.md).

```text
L0  (Hardware Profile)                        once per (GPU architecture, EP size)
    weave_moe/mega/hwprobe.py -> mb.cu (or mb.hip on CDNA3)
    Measures streaming HBM BW, peer copy BW, p2p_read b_w(q),
    all-to-all B_in(D, w) / B_out(K, w), peer latency, flag latency
        |
L1  (Per-Variant Operator Profile)            once per (Hardware, EP, Model shape, Precision)
    weave_moe/mega/costmodel_calibrate.py
    Measures compiled + accuracy-verified variants on synthetic grid/comm/hotrank routings;
    fits the single non-negative Lp roofline per variant:
      T0, tau, tau_extra, tau_extra2, gamma, psi, dup, imbal, overlap_inv_p, hot, flat
        |
L2  (Per-Step Routing Adaptation)             every weave_mega_moe launch
    weave_moe/mega/costmodel.py + selector.py RuntimeSelector + periodic.py + features.py
    PeriodicEngine re-extracts all-reduced per-rank routing features every RECOMPUTE_N=16 steps
    (BatchedFeaturePipeline); other steps return the cached selection with no collective / D2H
    and selects argmin_v T_v -> returns immutable WeaveConfig passed directly to C++
    Covers all four precisions (fp8xfp4, fp4xfp4, fp8xfp8, bf16) with bundled profiles
```

## 1. Converged `BLOCK_M` and Tuning Precedence

All legacy heuristic threshold tables, bucket searches, and unmeasured analytical guesses have been removed in favor of one host-side selection chain (`weave_moe/mega/selector.py`):

1. **Explicit `config=WeaveConfig(...)`** (`Selection.source = "explicit"`): bypasses selection and passes the immutable configuration directly to C++.
2. **Startup `WEAVE_*` tuning overrides** (such as `WEAVE_GEMM1_CONFIG` / `WEAVE_GEMM2_CONFIG`): captured once at import and take precedence (`Selection.source = "manual"`).
3. **`WEAVE_COSTMODEL=0`** (`Selection.source = "disabled"`): disables automatic selection and uses compiled host shape defaults.
4. **Measured L0/L1/L2 Cost Model (`WEAVE_COSTMODEL=1`, default)**: loads the `OpProfile` for `(hw_id, E, K, H, I, shared, mma_type, ep)` (user cache `~/.cache/weave_moe/costmodel/` first, then bundled `weave_moe/mega/profiles/`), scores all verified variants via `costmodel.select_table_vec` (the C++ `CoeffTable` selector, with a bit-identical flat-table Python fallback), re-extracting the all-reduced routing features only every `RECOMPUTE_N=16` steps and returning the cached selection in between, and returns the winning `WeaveConfig` (`Selection.source = "costmodel"`). `costmodel.select_matrix` remains the offline reference API. Measured kernel-time tables are consulted before the fitted formula: when `weave_moe/mega/measured/` ships a table for the resolved plan, the raw per-variant kernel timings at the queried token level decide (`Selection.source = "measured"`, `"measured_decode"` on the decode fixed-config path, `"measured_nosample"` before the first sample when a global-token hint is given, `"measured_default"` when the table keeps the compiled default); the fitted ranking runs only when no measured table applies. Decode-sized steps (a globally consistent `num_global_tokens <= 128`) take a separate fixed-config path: one cached config per token bucket, zero extraction, zero collective, and no advance of the recompute step counter (`Selection.source = "decode_fixed"`, or `"measured_decode"` when a measured table decides).
5. **Paper-style hardware model** (`Selection.source = "hwmodel"`): when the shape has no per-model calibration but a hardware-model deploy document exists for `(hw_id, precision, kernel_base)`, `weave_moe/mega/hwmodel.py` predicts every legal candidate from hardware quantities alone (fitted leave-one-model-out, never per-model), behind the same residual-derived compiled-default guard. A shape whose leave-one-model-out holdout verdict loses to `compiled_default` is distrusted: it keeps the default with no routing sampling at all. See [cost-model.md](cost-model.md#paper-style-hardware-model-no-per-model-calibration).
6. **Compiled defaults** (`Selection.source = "compiled_default"`): used when neither an `OpProfile` nor a hardware-model document exists, or during the first `WEAVE_COSTMODEL_LAG` steps.
7. **CUDA graph capture** (`Selection.source = "graph_pinned"`): reuses the pre-capture pinned config for `(sym_buffer, site)` with zero collectives.

## 2. Independent GEMM1 & GEMM2 Envelope Selection

GEMM1 (`N1 = 2I, K1 = H`) and GEMM2 (`N2 = H, K2 = I`) accept independent tile tuples (`WEAVE_GEMM1_CONFIG`, `WEAVE_GEMM2_CONFIG`). The tile height a caller may pin is a discrete legal set per backend:

| Backend | Legal `BLOCK_M` |
|---|---|
| NVIDIA SM103 | `16, 32, 64, 80, 96, 128, 192, 240, 256` |
| NVIDIA H20 | `8, 16, 32, 64, 96, 128, 192` |
| AMD MI308X | `16, 32, 64, 128` |

Enforced by `is_candidate_block_m` (`csrc/jit_kernels/heuristics/weave_knob_config.hpp`) on SM10x and by the `l1_bm` / `l2_bm` `one_of` spec in `csrc/jit_kernels/heuristics/sm90_mega_moe.hpp` on H20.

`BLOCK_N` and `BLOCK_K` are **not** caller-pinned sets: the host heuristics derive them from the shape, the MMA kind and the cluster size (`csrc/jit_kernels/heuristics/mega_moe.hpp`, `nvfp4_mega_moe.hpp`). Within a full GEMM tuple the `BK` field accepts `128` or `256`, and `STORE_BM` must be a multiple of 8 no larger than `BM`.

Calibrate an operator profile with:

```bash
weave-moe hwprobe --ep 4
weave-moe calibrate --model qwen3.8-2.4t --ep 4
```
