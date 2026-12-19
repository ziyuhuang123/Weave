# B300 (SM103, 148 SM, EP4, fp8xfp4) knob -> cost-model data

All numbers are measured on B300 EP4 with same-window palindromic 3-round medians and a
`cos > 0.99` gate. Device labels are the public name (`NVIDIA B300`,
`hw_id = sm103_nvidia_b300_148sm_ep4`).

| file | content |
|---|---|
| `knob_delta_summary.txt` | per-knob Delta% ranges over the 18 cells; RGS groups flagged invalid |
| `validation_summary.json` | independent recomputation (`tools/analyze_val_knobs_b300.py`), both holdout (9 cells) and reference (24 cells) grids kept separate |
| `val2_hold9_summary.json` | the 54 holdout cells (6 models x 9) as a per-cell projection (arm medians, predictions, picks, ratios, runtime-wiring flags); `scripts/verify_docs_numbers.py` recomputes the published holdout aggregates from it |
| `decoupled_pending_fix/README.md` | note on the two superseded decoupled-tile cells kept for the correctness follow-up |

Raw per-cell sweep, coordinate-descent, operator-profile, holdout and reference-grid validation
JSONs (`sweep_*.json`, `coord2/*.json`, `op2_*_ep4.json`, `val2_*_hold9.json`, `val2_*_ref24.json`)
are kept on the calibration branches rather than `main`; the holdout per-cell projection
`val2_hold9_summary.json` is shipped, and bundled L1 operator profiles are in `weave_moe/mega/profiles/`.

Calibration and validation use disjoint routings: a calibration point may not reuse a routing
type or length that the validation grids score. `method.points[].kind` is
always one of `grid` / `comm` / `concentrated` / `hotrank` — all constructed synthetically by
`costmodel.grid_topk*`, never by a validation routing generator. The `hotrank` points put
`k_hot * world / K` = 2x and ~3x the mean row count on one rank.

## Why `WEAVE_DEDUP_MODE=1` is measured but not shipped

`bm192+dedup1` was an extended-oracle winner (qwen3.5-35b S=16384 concentrated, 310.30 us,
1.195x the W3 arm in the same window). The 24-cell reference validation then showed it is
selected far too often: geomean(model/oracle) 1.05242, **max regret 30.31%**, and
geomean(model/compiled_default) 1.01137 — i.e. slower than the compiled default.

Isolating the driver over all 24 cells (`bm192+dedup1` / `bm192`, same window):

| S | routing | hot-expert rows / rank rows | hot rank / mean | dedup / plain |
|---:|---|---:|---:|---:|
| 16384 | concentrated | 0.017 | 1.005 | **0.816** |
| 16384 | spread | 0.017 | 1.000 | 0.952 |
| 16384 | uniform | 0.018 | 1.005 | 0.920 |
| 16384 | skew | 0.051 | 1.201 | 0.902 |
| 16384 | zipf:1.0 | 0.288 | 1.357 | **1.124** |
| 16384 | zipf:1.5 | 0.329 | 1.510 | **1.103** |
| 8192 | concentrated | 0.018 | 1.005 | 0.927 |
| 8192 | zipf:1.0 | 0.335 | 1.180 | **1.251** |
| 8192 | zipf:1.5 | 0.395 | 1.261 | **1.267** |
| 4096 | zipf:1.5 | 0.259 | 1.398 | 1.158 |
| 1024 | zipf:1.5 | 0.233 | 2.125 | 1.194 |

The gain requires the rank's rows to be spread evenly over its experts (hot-expert share
<= 0.06); once one expert dominates (share >= 0.17, every zipf cell) dedup costs 10-27%.
Rank imbalance alone is **not** the driver: synthetic `hotrank` points at 2x/3x mean load but
even expert spread still show dedup winning (0.74-0.92x), and `skew` at 1.2x mean load wins.

The runtime feature matrix (`experts, rows, k_tiles[BM...], r_in, u_in`) carries no hot-expert
column, and no non-negative coefficient on the available features separates the two regimes:
a hot-expert routing has *fewer* M tiles at the same row count, so the compute term moves the
wrong way. Two calibration designs were tried (balanced-only; balanced + synthetic hot-rank)
and neither produced a safe selector. The holdout grid is entirely zipf, i.e. entirely inside
the loss regime, so the combo is removed from `BLACKWELL_KNOB_COMBOS`.

Follow-up that would let it ship: add `max_expert_rows` to the device feature matrix
(`autotune._gpu_routing_features_tensor` already holds the full per-rank histogram after the
single all-reduce, so `h.amax(1)` needs no extra collective), then price
`hot_us * max_expert_rows` and recalibrate. Until then DEDUP stays at its default 0.

## Other knobs held out (measured, never beneficial or unsafe on SM103)

* `WEAVE_GEMM_DECOUPLED` (BM1 != BM2): deadlock / cos 0.66-0.69 on minimax-m3 — correctness hold.
* `WEAVE_DISPATCH_WARPS=8`, `WEAVE_SCATTER_WARPS=8`: GPU deadlock in 4 independent 25 s probes.
* `WEAVE_READY_GROUP_SIZE>0`: drops tokens (`sm100_fp8_fp4_mega_moe.cuh:3307-3328,3427`).
* `WEAVE_SCATTER_OWNER=comm_only` (+`smem`/`hbm` staging) and `WEAVE_SCATTER_ACTIVE_SMS`:
  +0.7%..+787% across all 18 cells.
* `WEAVE_V_HEAD`: best -0.71%, below the 2% significance bar; `WEAVE_CU_WAVE_SPLIT`: not read
  by any SM103 kernel (pure no-op).
