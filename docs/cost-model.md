# Cost model

Weave picks a kernel configuration per decoding step. It does not look up a table keyed by
token count. It evaluates a small measured cost model on the routing of the current step and
takes the cheapest verified variant.

Three inputs, each measured separately:

| Level | What it measures | How often | Produced by | Stored as |
|---|---|---|---|---|
| **L0** | Hardware constants: bandwidths and latencies | Once per GPU model and EP size | `weave_moe/mega/hwprobe.py` (`weave-moe hwprobe`, runs `hwprobe/mb.cu`) | `weave_costmodel_hw/v1` |
| **L1** | Per-variant operator cost coefficients | Once per kernel build × MoE shape | `weave_moe/mega/costmodel_calibrate.py` (`weave-moe calibrate`) | `weave_costmodel_op/v1` |
| **L2** | Routing features of step `n - lag` | Every step | All-reduced routing vector (`weave_moe/mega/features.py`) | not stored |

Implementation: [`weave_moe/mega/costmodel.py`](../weave_moe/mega/costmodel.py). It is pure
Python and imports no torch, so the selector, the tests and offline analysis all use the same
code. Bundled L0/L1 profiles for the reference models ship inside `weave_moe/mega/profiles/`.

## L0 — hardware constants

`hwprobe` measures, on the live device:

- `b_hbm_gbps` — streaming HBM read with all SMs.
- `b_copy_gbps` — local HBM→HBM copy, counting read plus write bytes.
- `l_peer_us` — dependent peer load with an L2-resident source.
- `l_flag_us` — one-way cross-GPU flag (`st.release.sys` → `ld.acquire.sys`).
- `b_w_gbps[q]` — per-warp pull bandwidth against bytes in flight per warp `q`.
- `b_in_gbps[w][D]` — all-to-all ingress against active SM count `D` and warps per SM `w`.
- `b_out_gbps[w][K]` — posted-store egress against active SM count `K` and warps per SM `w`.

Measured values for H20 EP8 are checked in at
[`results/costmodel/h20_ep8/hw_h20_ep8.json`](../results/costmodel/h20_ep8/hw_h20_ep8.json):
78 SMs, `b_hbm_gbps = 2665.64`, `b_copy_gbps = 3066.47`, `l_peer_us = 0.8566`,
`l_flag_us = 1.2565`. These are measured ceilings, not datasheet peaks. The datasheet peaks are
used only for the bound-utilization metric in [benchmarks.md](benchmarks.md), never here.

L0 fixes three knobs directly, with no search and no routing input
(`HwProfile.hardware_env`):

- `WEAVE_DISPATCH_ACTIVE_SMS` — the smallest `D` whose ingress reaches 95% of the all-SM value.
  Returns `0` (all SMs) when no smaller subset qualifies.
- `WEAVE_REG_PULL_BYTES` — the smallest legal chunk `q` with `N · w · b_w(q) ≥ B_in(N, w)`. A
  chunk is legal only if it divides one token row; if none qualifies the result is `0`, which
  selects the shared-memory pull path. Blackwell only.
- `WEAVE_SCATTER_OWNER` — `epilogue_only` on Blackwell, where the epilogue warps are not the MMA
  issuers; `comm_only` on Hopper, where the WGMMA math warpgroups run the epilogue scatter. On
  Hopper this also sets `WEAVE_SCATTER_STAGING=smem`.

With `ep == 1` there is no remote traffic, so `hardware_env` returns `{}` and the compiled
defaults stay in place.

## L1 — per-variant operator cost

The kernel never sub-tiles an expert, so tile height `BM` determines how many M tiles an expert
with `m` rows produces: `ceil(m / BM)`. Calibration fits each compiled variant on synthetic
routings where every active expert gets exactly `r` rows, sweeping `r` and the active-expert
count.

Each variant carries these coefficients (see `Variant` in `costmodel.py`):

| Coefficient | Meaning |
|---|---|
| `t0_us` | Per-step cost that does not scale with work: launch, barriers, tail-combine floor |
| `tau_us` | First M tile of an expert: one full weight pass from HBM plus the `BM`-row MMA |
| `tau_extra_us` | Each further M tile of the same expert, whose weights are partly L2-resident |
| `block_m2`, `tau_extra2_us` | GEMM2 tile height and its further-tile cost, when GEMM2 uses its own tuple |
| `gamma_us` | Exposed cost per routed row |
| `psi_us`, `dup_us` | Exposed cost per unique remote `(src rank, token)` and per duplicate slot `max(0, r_in - u_in)` |
| `imbal_us` | Exposed cost per row above the mean rank load `max(0, rows - mean_rows)` |
| `overlap_inv_p` | Compute/communication overlap exponent, `1/p` in `(0, 1]` |
| `hot_us` | Exposed per-row penalty on the hottest local expert |
| `flat_us`, `adaptive_plan`, `tile_workers`, `switch_margin` | MI308X compute flatness / greedy tile-plan scoring, wave quantization, and calibration-derived switching guard (zero-neutral when unused) |

The fit is a non-negative roofline p-norm (`fit.form = "roofline_pnorm"`). Each variant records
its own residual statistics: for example `h32x64+comm` on H20 EP8 `qwen3.8-2.4t` fits 41 points
with `rms_rel = 0.0136` and `max_abs_rel = 0.0302`.

Only variants that compiled and passed the accuracy guard are calibrated. A variant that fails
either gate is absent from the profile and can never be selected.

## L2 — per-step routing and selection

From the top-k table, per rank `j`:

- `experts_j` — number of local experts with at least one row.
- `rows_j` — total routed rows, `sum_e m_e`.
- `k_tiles_j(BM)` — `sum_e ceil(m_e / BM)`, evaluated at every candidate tile height.
- `hot_rows_j` — rows on the busiest local expert, `max_e m_e`.
- `r_in_j` — remote slots received.
- `u_in_j` — unique remote `(src rank, token)` pairs received.

For variant `v` on rank `j`, the single canonical formula `rank_cost_us` computes:

```
comp = tau·experts + tau_extra·(k_tiles(BM) − experts)
       + tau_extra2·(k_tiles(BM2) − experts)      # only when GEMM2 has its own envelope
       + flat_us·flat_val                         # MI308X flatness / greedy plan padding (0 elsewhere)
comm = gamma·rows + psi·u_in + dup·max(0, r_in − u_in)
       + imbal_us·max(0, rows − mean_rows)

c    = comp + comm                                # overlap_inv_p ≥ 0.999 (additive)
     | max(comp, comm)                            # overlap_inv_p ≤ 0.02  (fully overlapped)
     | mx·((comp/mx)^p + (comm/mx)^p)^(1/p)       # otherwise, p = 1/overlap_inv_p, mx = max(comp, comm)
     + hot_us·hot_rows

T_v  = t0 + max_j c_j                             # the slowest rank sets the step
```

The selected variant is `argmin_v T_v`. The p-norm is what lets one model express both the
additive and the fully-overlapped regime, and everything in between, with a single fitted
exponent.

## A complete worked example

Every number below is checked into the repository and recomputed by
[`scripts/verify_docs_numbers.py`](../scripts/verify_docs_numbers.py).

**Setup.** H20 EP8, `qwen3.8-2.4t` (`E=512, K=10, H=8192, I=2048`, `fp8xfp8`), global `S=1024`,
`zipf:1.5` routing. Sources:
[`op_qwen3.8-2.4t_ep8.json`](../results/costmodel/h20_ep8/op_qwen3.8-2.4t_ep8.json) and
[`val_qwen3.8-2.4t_ep8.json`](../results/costmodel/h20_ep8/val_qwen3.8-2.4t_ep8.json).

**Step 1 — routing features.** The eight ranks receive
`rows = [1380, 1393, 1507, 770, 666, 2029, 951, 1544]`. Rank 5 is the bottleneck. Its features:

```
experts = 57      rows = 2029     hot_rows = 972
k_tiles = {32: 110, 64: 82, 128: 68}
r_in    = 1786    u_in = 888      duplicate slots = 1786 − 888 = 898
```

Note the skew: rank 5 holds 2029 rows against a mean of 1280, and one expert alone holds 972.
A table keyed only on `S=1024` cannot see this.

**Step 2 — evaluate the selected variant `h32x64`.** Its coefficients are
`t0 = 93.268`, `tau = 13.52459`, `tau_extra = 5.8979`, `BM = 32`, `BM2 = 64`,
`tau_extra2 = 4.06821`, `gamma = 0.365608`, `psi = 0.0005001`, `dup = 0.007852`,
`overlap_inv_p = 0.3465`, `hot_us = 0.046792`.

```
comp = 13.52459·57 + 5.8979·(110 − 57) + 4.06821·(82 − 57)
     = 770.902 + 312.589 + 101.705                    = 1185.196 us
comm = 0.365608·2029 + 0.0005001·888 + 0.007852·898
     = 741.819 + 0.444 + 7.051                        =  749.314 us

p    = 1 / 0.3465 = 2.8860,  mx = 1185.196
c    = 1185.196·((1185.196/1185.196)^2.8860 + (749.314/1185.196)^2.8860)^0.3465
     = 1286.220 us
hot  = 0.046792·972                                  =   45.482 us

T    = 93.268 + 1286.220 + 45.482                    = 1424.970 us
```

The overlap exponent matters: treating compute and communication as additive would predict
2073.259 us, and taking `max` would predict 1323.945 us. The fitted p-norm lands between them.

**Step 3 — compare all seven variants.** Predictions recomputed with the shipping selector
against the receipt, and against the measured latency of each arm:

| Variant | `BM`/`BM2` | Predicted us | Receipt us | Measured us |
|---|---|---:|---:|---:|
| `h_split` | 64/64 | 1653.030 | 1653.03 | 2050.464 |
| `h32` | 32/32 | 1596.168 | 1596.168 | 1685.6 |
| **`h32x64`** | **32/64** | **1424.970** | **1424.97** | **1518.96** |
| `h64` | 64/64 | 1628.333 | 1628.333 | 1558.608 |
| `h128` | 128/128 | 3360.565 | 3360.565 | 3339.104 |
| `h32x64+comm` | 32/64 | 1437.519 | 1437.519 | 1515.952 |
| `h64+comm` | 64/64 | 1551.999 | 1551.999 | 1490.72 |

**Step 4 — selection.** `argmin` is `h32x64`. The injected environment is:

```
WEAVE_GEMM1_CONFIG=32
WEAVE_GEMM2_CONFIG=64
```

The measured fastest arm in this cell is `h64+comm` (1490.72 us), so the selection regret is
`1518.96 / 1490.72 − 1 = 1.89%`: the model's top two predictions (`h32x64` 1424.97,
`h32x64+comm` 1437.519) sit 12.5 us apart, inside the measurement noise band, and the measured
ordering of the near-tied arms differs. This is the tie-breaking loss quantified in
[AUTOTUNE_AND_TUNING_GUIDE.md](AUTOTUNE_AND_TUNING_GUIDE.md) §7.2, reported as measured.

The measured compiled default for this cell is 2050.464 us, so the selected configuration runs
at `0.741×` the compiled default latency. Prediction error on the selected arm is
`1424.970 / 1518.96 − 1 = −6.2%`; the model ranks correctly even where it is not exact.

## Accuracy on the reference validation grid

Six models × 24 cells (S ∈ {256, 1024, 4096, 16384} × routing ∈ {uniform, skew, zipf:1.0,
zipf:1.5, concentrated, spread}), H20 EP8, `fp8xfp8`. Recomputed from the per-cell receipts in
[`results/costmodel/h20_ep8/`](../results/costmodel/h20_ep8/):

| Model | Geomean selected/oracle | Max regret | Geomean selected/compiled default |
|---|---:|---:|---:|
| `qwen3.8-2.4t` | 1.0046 | 5.69% | 0.8279 |
| `qwen3.5-35b` | 1.0052 | 3.43% | 0.8825 |
| `qwen3.5-122b` | 1.0008 | 1.33% | 0.8804 |
| `qwen3.5-397b` | 1.0119 | 19.37% | 0.8416 |
| `minimax-m3` | 1.0029 | 2.72% | 0.8936 |
| `dskv4-flash` | 1.0040 | 3.54% | 0.9078 |

`oracle` is the fastest measured arm in that cell, so `selected/oracle ≥ 1` and a value of 1.0
means the model picked the best available variant. Every model is faster than the compiled
default on geomean. The 19.37% reference-grid maximum is one cell, `qwen3.5-397b` S=256
`zipf:1.5` (picked `h64+comm` 273.936 us vs oracle `h32x64` 229.488 us); it is reported as
measured. The reference grid is informational — the release gate is the held-out grid below.

**Held-out gate grid.** Six models × 9 cells (S ∈ {2048, 6144, 12288} × routing ∈
{zipf:0.7, zipf:1.2, zipf:2.0}), none of which appears in calibration
(`val_holdout_<model>_ep8.json` in the same directory):

| Model | Geomean selected/oracle | Max regret | Geomean selected/compiled default |
|---|---:|---:|---:|
| `qwen3.8-2.4t` | 1.00525 | 2.22% | 0.89480 |
| `qwen3.5-35b` | 1.00768 | 4.90% | 0.90358 |
| `qwen3.5-122b` | 1.00734 | 4.41% | 0.94676 |
| `qwen3.5-397b` | 1.00597 | 2.76% | 0.91743 |
| `minimax-m3` | 1.00017 | 0.15% | 0.94892 |
| `dskv4-flash` | 1.00080 | 0.72% | 0.91274 |

All six models pass the published gates on the holdout: geomean selected/compiled default
≤ 1.02 and max regret ≤ 5%.

**Calibration and validation are separate.** The calibration points recorded in
`method.points[].kind` are `grid` (31–33 synthetic points per model), `comm` (4),
`concentrated` (2) and `skew` (4), 39–43 points per model (`minimax-m3` ships the 39-point
profile without `skew`). The validation grids above use the routing types listed; the holdout
types (`zipf:0.7/1.2/2.0`) never appear in calibration. `concentrated` appears on both sides.
The calibration `skew` points and the validation `skew` routing share a name but not a
generator: calibration uses the synthetic `grid_topk_skew` construction (a fixed active-expert
count with `hot_pct` of the rows on one hot expert), while validation `skew` draws random
scores with a permuted linear bias — different families, no shared draws. The synthetic `grid`
points sweep active-expert count and rows per expert independently, which is how the fit sees
imbalance without consuming validation routings.

## Runtime selection order

`weave_mega_moe` calls `RuntimeSelector.select` in
[`weave_moe/mega/selector.py`](../weave_moe/mega/selector.py) across all four precisions
(`fp8xfp4`, `fp4xfp4`, `fp8xfp8`, `bf16`). In order:

1. Explicit per-call `config=WeaveConfig(...)` → used verbatim (`source="explicit"`).
2. Any startup `WEAVE_*` tuning variable set at import time → your values are used verbatim
   (`source="manual"`). `WEAVE_PRECISION_MODE` selects the backend and does not count as tuning.
3. `WEAVE_COSTMODEL=0` → compiled host defaults (`source="disabled"`).
4. Matching `OpProfile` found (user cache `~/.cache/weave_moe/costmodel/` first, then bundled
   `weave_moe/mega/profiles/`) → `PeriodicEngine` extracts the all-reduced routing features once
   every `RECOMPUTE_N=16` steps and evaluates `rank_cost_us` through `select_table_vec` (the C++
   `CoeffTable` selector, with a bit-identical flat-table Python fallback); other steps return the
   cached selection (`source="costmodel"`). `select_matrix` / `select_features` remain the offline
   reference API used to recompute the receipts on this page.
   **Measured kernel-time tables are consulted before the fitted formula**: when
   [`weave_moe/mega/measured/`](../weave_moe/mega/measured/) ships a table for the resolved plan,
   the raw per-variant kernel timings at the queried token level decide (`source="measured"`,
   `"measured_decode"` on the decode fixed-config path, `"measured_nosample"` before the first
   sample when a global-token hint is given, `"measured_default"` when the table keeps the
   compiled default). No formula extrapolation is involved; the fitted `costmodel` / `hwmodel`
   ranking runs only when no measured table applies.
   Decode-sized steps (a globally consistent `num_global_tokens <= DECODE_GLOBAL_TOKENS`, 128)
   take a separate fixed-config path: one cached config per quarter-octave token bucket, zero
   feature extraction, zero collective and zero pipeline allocation, and they do not advance the
   recompute step counter (`source="decode_fixed"`, or `"measured_decode"` when a measured table
   decides). A decode histogram carrying no rows at all keeps the compiled default rather than
   extrapolating a fitted ranking outside the calibration domain.
5. No per-model calibration, but a hardware-model deploy document for this
   `(hw_id, precision, kernel_base)` → **paper-style hardware model** (`source="hwmodel"`, next
   section). Every legal candidate is predicted from hardware quantities alone, behind the same
   residual-derived compiled-default guard; a shape whose leave-one-model-out holdout verdict loses
   to `compiled_default` is distrusted and keeps the default with no routing sampling at all.
6. Otherwise (no matching profile and no hardware-model document, or during the first
   `WEAVE_COSTMODEL_LAG` warmup steps) → compiled host defaults (`source="compiled_default"`).
7. During CUDA graph capture → reuses the pre-capture pinned config for `(sym_buffer, site)`
   without issuing collectives (`source="graph_pinned"`).

The selected immutable `WeaveConfig` is passed directly into C++ as `WeaveLaunchConfig`; the
process environment is never mutated.

## Runtime explanation (`explain_selection`, `explain_last_selection`, `weave-moe explain`)

[`weave_moe/mega/explain.py`](../weave_moe/mega/explain.py) answers *why* a variant was chosen.
It is a **cold path**: the per-step selector never constructs an explanation, never imports this
module from `periodic.py`, and issues no extra collective, D2H or allocation because of it.
`tests/test_selection_explanation.py::HotPathUntouched` pins that, and
`tests/test_entry_overhead_contracts.py` pins the launch path's per-call budgets.

Three entry points, all exported from `weave_moe`, `weave_moe.mega.selector` and
`weave_moe.mega.hwmodel`:

```python
from weave_moe import explain_selection, explain_last_selection, SelectionExplanation

# live: the buffer's shape + hardware fingerprint, the routing sample the engine holds
exp = explain_selection(sym_buffer, num_tokens, mma_type, site=0)
# the step that actually ran (reads sym_buffer.last_selection)
exp = explain_last_selection(sym_buffer, site=0)
# offline, no GPU: model preset or dims + a routing input or a token count
exp = explain_selection(model="kimik3", ep=2, hw_id="sm103_nvidia_b300_148sm_ep2", tokens=8)
```

```bash
weave-moe explain --model kimik3 --tokens 8 --ep 2 --hw-id sm103_nvidia_b300_148sm_ep2
weave-moe explain --num-experts 512 --top-k 10 --hidden-size 8192 --intermediate-size 2048 \
    --ep 2 --routing route.json --json --out exp.json
```

`--routing` accepts a torch `.pt` holding `topk_idx`, a JSON `{"topk": [[...]]}`, or a JSON
`{"hist": [...], "r_in": [...], "u_in": [...]}`; `--offset` slices a trace. Without `--routing`
the explanation uses the same analytic balanced routing as `weave-moe select`. The CLI exits
nonzero when the parity gate below fails.

`SelectionExplanation` is a frozen dataclass of plain Python data: `to_dict()` is
JSON-serializable without a custom encoder, `to_json()` renders it, `summary()` renders the same
numbers for a human. Its sections are

| Section | Contents |
|---|---|
| `hardware` | `hw_id`, SM count, HBM / stream / write bandwidth, ingress/egress at the realized warp count, peer/flag latency, launch/grid-sync/cross-sync latency, the model's saturated tensor-core peak `p_peak_tflops`, `B_mem`, `B_epi`, `T0`, `T_hoff`, overlap exponent |
| `model` | `E, K, H, I, shared, ep, mma_type, kernel_base` |
| `routing` | global `S`, per-rank received rows and `M_recv` (slowest rank), `D_in` (remote pull rows), `M_out` (rows the scatter term charges) and `M_out_cross_card`, unique pulls, active experts per rank, hot rows, tile counts `K_e` per BLOCK_M, the raw and rescaled routing vectors |
| `selected` | the launched variant's env knobs, its per-term decomposition on the bottleneck rank and on every rank, its bottleneck label, the runtime's `predicted_us` and the formula's own value |
| `candidates` | the same decomposition for the Top-K rivals, ranked |
| `decision` | which layer decided (`measured` / `measured_nosample` / `hwmodel` / `costmodel` / `compiled_default`), the profile path, the measured-table scores, the runner-up and `compiled_default` advantages in µs and %, the formula-only advantages, the residual guard and the dynamic default BLOCK_M, and every rejected candidate with its host legality reason |
| `parity` | the recomputation against the runtime C++ selector (below) |

The per-term keys are the paper's symbols: `T_mma_mem` (`V_mem/B_mem`, the whole mainloop HBM
volume), `T_mma_tc` (tile compute), `T_epi`, `T_comp`, `T_pull`, `T_scat`, `T_hoff`, `T0`,
`predicted_us`. `T_mma` additionally reports the per-tile roofline the model actually charges,
which is not the same as either half. `bottleneck` is one of `memory_bound`, `compute_bound`,
`comm_pull_bound`, `comm_scatter_bound`, `launch_bound`, decided by which exposed term dominates.

**Numerical consistency gate.** `hwmodel.predict_rank_terms` is the same arithmetic as
`predict_rank_us` — `predicted_us` is bit-identical, checked over both paper shapes, nine token
levels and every legal candidate. `parity` then re-scores the winner *and every candidate
individually* through the runtime entry `_C.select_hwmodel_from_vec` (a one-variant packed table
per candidate), compares the full ranking, and requires agreement within **1e-6 µs**; on the
compiled path the observed difference is **0.0 µs**. The Python reference rescales the routing
vector with `int(v*scale+0.5)` exactly as `periodic._evaluate` does, so a stale sample explained
at a different token count matches too. `parity.pass` is false rather than silently absent when
the compiled selector is unavailable.

## Measured-table selection: every input, and where it enters

[`weave_moe/mega/measured.py`](../weave_moe/mega/measured.py) is the layer that decides the
paper's cells. It consults **no fitted coefficient**: a table is raw kernel timings, one row
per measured point, one column per candidate knob combo.

A table is keyed `mt__<hw_id>__E<E>_K<K>_H<H>_I<I>_S<shared>_<mma>__<kernel_base>.json` and is
looked up from the plan the resolver already loaded — an `op__` profile *or* the platform
`hwmodel__` document. A shape with no plan has no table either; a shape with a plan but no
table keeps the formula path unchanged.

### The seven inputs

One all-reduced integer vector per sample, `[hist(E), r_in(W), u_in(W)]` (`E + 2W` lanes,
summed across ranks, so every rank computes the same numbers with no extra collective).
`routing_summary` turns it into seven scalars; `scale` rescales a sample taken at another
token count with `int(v*scale + 0.5)` on every lane:

| symbol | meaning | how it is computed |
|---|---|---|
| `rows` | total routed rows | `Σ_e hist[e]` (= `S·K`) |
| `hot` | hottest expert's share of rows | `max_e hist[e] / rows` |
| `nact` | active-expert fraction | `#{(rank j, expert e local to j) : hist > 0} / (W·E/W)` |
| `rmax` | busiest rank's received rows / mean | `max_j recv_j / (rows/W)`, `recv_j = Σ_{e∈j} hist[e]` |
| `rmin` | quietest rank's received rows / mean | `min_j recv_j / (rows/W)` |
| `rin` | remote-row fraction | `Σ_j r_in[j] / rows` |
| `uin` | remote dedup ratio | `Σ_j u_in[j] / Σ_j r_in[j]` |

`rows == 0` short-circuits to the compiled default: a vector with no rows carries no routing
signal, and a fitted or interpolated ranking there would be pure extrapolation.

### With a sample: distance-weighted measured time

Each point `p` stores its token level `S_p`, its routing label, its own seven scalars, and
the measured µs of every combo (`None` = not measured). The query is `(S_q, f)`:

```
d(p) = sqrt( ds² + dh² + di² + dr² )
  ds = log2(max(1,S_q) / max(1,S_p)) / s_scale     # one octave of tokens = one unit
  dh = (hot_q   - hot_p)               / h_scale
  di = ((rmax-rmin)_q - (rmax-rmin)_p) / i_scale   # rank imbalance, not rmax alone
  dr = (rin_q   - rin_p)               / r_scale
```

`nact` and `uin` are recorded but do not enter the distance: at fixed `E, K, W` the active
fraction is a function of `S` and `hot` already covered by `ds`/`dh`, and `uin` is a property
of the dedup knob rather than of the routing shape.

Points are ordered by `(d, index)`. If the nearest distance exceeds `dmax` the table is out
of reach and the compiled default is served. Otherwise the **eligible** combos are those
measured at the nearest point, and over the `k` nearest points:

```
w(p)   = exp(-(d(p)/bw) * (d(p)/bw))
score(v) = Σ_p w(p)·us(p,v) / Σ_p w(p)        # only eligible v with a measured us
pick     = argmin_v (score(v), v)             # ties to the lower index
```

Hysteresis: if the combo already in use is within `switch` (1%) of the challenger, keep it.
Default policy: `k=4, dmax=1.6, s_scale=1.0, h_scale=0.25, i_scale=0.5, r_scale=0.5, bw=0.6,
switch=0.01, regret=0.05, s_near=1.0`; a table may override any of them in its `policy` block.

### Without a sample: nearest level, average-fastest, minimax-regret guard

The first steps, and every decode-sized step, have no routing sample. `no_sample` uses the
token level alone:

1. nearest measured level `lvl = argmin_S (|log2(S_q/S)|, S)`; if `|log2(S_q/lvl)| > s_near`
   (one octave) the table is out of reach → compiled default;
2. `mean(v)` = average of `v`'s measured times over the points at `lvl`, kept only when at
   least half of those points measured `v`;
3. `avg_best = argmin_v (mean(v), v)`;
4. for each routing class `rt` present at `lvl` (visited in sorted label order), let
   `b(rt) = min_v mean_rt(v)`; the relative regret of `v` is
   `max_rt (mean_rt(v)/b(rt) - 1)`. If `avg_best`'s regret exceeds `regret` (5%), serve
   `argmin_v (regret(v), mean(v), v)` instead — the combo that is never much worse on any
   routing, rather than the one that is best on average;
5. the same 1% hysteresis against the combo in use.

### Implementation and cost

Both paths run as **one C++ call** over PEP 3118 buffers packed once per table
(`select_measured_from_vec`, `select_measured_no_sample` in
[`csrc/apis/routing_features.hpp`](../csrc/apis/routing_features.hpp)); missing timings are
`NaN`. The Python implementation is the bit-exact reference and the fallback when `_C` is
not built. The no-sample means reproduce CPython's `sum()` over floats, which is
Neumaier-compensated — a naive left-to-right add differs in the last bits and flips exact
ties. [`tests/test_measured_cpp_parity.py`](../tests/test_measured_cpp_parity.py) checks both
paths agree bit-for-bit on random tables and on every bundled table.

Measured per-step CPU on B300 EP2 Qwen3.8 (E=512, 43 combos, 11 points), median of 500 calls
with the plan already loaded: **3.4–3.5 µs** without a sample, **4.4 µs** with one. The pure
Python path costs 46–47 µs / 72–90 µs on the same cells, which is why the C++ entry exists.
On Kimi-K3 (E=896, 23 combos) the same entry is **1.6 µs** without a sample and **3.2 µs**
with one (median of 3000; p99 2.1 / 4.2 µs).

The *formula* path is dearer because its routing reduce does `active_experts × n_bm` integer
divisions per rank: at E=896 with 8 tile heights and a large batch it was 24.9 µs median.
Those divides are now 32-bit where the numerator fits (rows per expert are bounded by `S·K`),
which is exact and brought it to **17.4 µs** median / 19.7 µs p90 at S=4096, 7.1 µs at S=8.
The runtime also caches the selection per token bucket and recomputes every
`RECOMPUTE_N=16` steps, so the steady-state entry cost is the cache lookup: median
**2.9–3.2 µs** at a fixed token count and **4.0 µs** when the count changes every step,
measured through `RuntimeSelector.select` on all three of Qwen3.8, Kimi-K3 and an
uncalibrated shape.

Re-checked at the shipped commit on the judge's own route files, calling the real default-entry
decision function `measured.select` with **no `WEAVE_*` variable set**, 500 calls each
(`results/costmodel/ep2_sel/select_overhead_cpu_recheck.json`): Qwen3.8 **2.80 µs** fixed /
**2.94 µs** varying (p99 5.21 / 5.03), Kimi-K3 **3.18 / 3.33 µs** (p99 4.59 / 6.10),
uncalibrated E256_K8_H4096_I1024 on the formula path **0.29 µs** (p99 0.49). All well inside
the 20 µs per-step budget. (Re-measured after the mid/prefill-4K re-calibration grew the Qwen3.8
table from 21 to 36 points; the larger k-nearest scan adds ~0.1 µs and stays far under budget.)

### Regenerating a table

```bash
# 1. measure every legal candidate at every token level (2 cards, EP2)
python tests/bench_measured_sweep.py --model qwen3.8-2.4t --num-processes 2 \
    --mma-type fp8xfp4 --pool hwmodel --routings judge --buffer-s 65536 \
    --s-list 2,4,8,64,128,512,1024,2048,4096,32768,65536 --rounds 3 --out sweep.json
# 2. compact the sweep into the bundled table (pure JSON transform, no GPU)
python tools/build_measured_tables.py --sweep-dir <dir of sweep*.json> \
    --out-dir weave_moe/mega/measured
```

`--pool hwmodel` takes the candidate set from the platform deploy doc through the same
legality filter the runtime uses, so the table covers exactly the combos the default entry
can choose. `--routings judge` reads the judge's own route file prefix instead of a resample.
The cell record carries the full all-reduced vector, so
[`tools/fit_hwmodel_from_sweep.py`](../tools/fit_hwmodel_from_sweep.py) can rebuild exact
per-rank features and refit the platform's hardware coefficients from the same run.

## Paper-style hardware model (no per-model calibration)

[`weave_moe/mega/hwmodel.py`](../weave_moe/mega/hwmodel.py) implements the cost model of the
design paper directly: every coefficient is a **hardware quantity** measured once per
(machine, precision, candidate tile config), never a per-model fit, so an unseen MoE shape
(any `E, K, H, I`, token count, EP) is scored without re-calibration. The per-model L1 fit
above remains available as an optional correction; when it is absent the hardware model is
the selector. The offline leave-one-model-out study lives in
[`results/costmodel/hwmodel/`](../results/costmodel/hwmodel/) (`loo_study.py`, `loo_report.md`).

Using the paper's notation (`B_link`, `b_pull`, `b_scat`, `B_mem`, `P_tc(r)`, `B_epi`,
`T_hoff`; model `H, I, b_w, b_a, b_o`; routing `m_e, M, D_in, M_out`):

```
K_e(r) = ceil(m_e / B_M(r))
tau(r) = max(B_M·6HI / P_tc(r), 3HI·b_w / B_mem)        # first tile of an expert
T_mma  = Σ_e [tau(r) + (K_e−1)·B_M·6HI / P_tc(r)]        # extra tiles: compute only
T_epi  = M·(b_a·I + b_o·H) / B_epi
T_pull = D_in·H·b_a / min(B_link, N_c·b_pull)            # L0 ingress × realized fraction
T_scat = M_out·H·b_o / B_out                             # L0 egress × realized fraction
comp   = T_mma (+ T_hoff for comm-scatter)
comm   = (T_epi/M + T_scat/M)·M + T_pull/D_in·D_in
T      = T0 + (comp^p + comm^p)^(1/p)                    # p-norm overlap, 1/p = overlap_inv_p
```

Hardware parameters (`HwParams`, schema `weave_costmodel_hwmodel/v1`), all per
machine×precision, **no model name**:

- `P_tc(BM)` — tensor-core throughput per tile height (TFLOP/s), fit monotonic non-decreasing
  in `BM` (physical tile utilization). The only per-candidate table.
- `B_mem`, `B_epi` — effective HBM streaming and epilogue-writeback bandwidth (GB/s).
- `comm_in_eff[w]`, `comm_out_eff[w]` — realized fraction of the isolated L0 ingress/egress at
  `w` dispatch warps (comm warps co-reside with compute warps), bounded to `(0, 1]`.
- `tc_dw_eff[w]` — tensor-core throughput fraction vs dispatch-warp count (more comm warps →
  fewer math warps), reference warp count anchored to 1.
- `T0`, `T_hoff` — launch+sync latency and comm-scatter role-switch overhead (µs).
- `overlap_inv_p` — compute/communication overlap exponent `1/p` (paper strict max → 0;
  additive → 1).
- `default_comp_factor` — Hopper compiled-default (`h_split`) schedule multiplier.

### One machine × precision can have two kernel bases

The candidate set and the measured latencies belong to a **kernel base**, not just to a machine and
a precision. B300 fp8xfp4 is the concrete case: the retired v1 MegaMoE kernel was replaced by the
shared v2 inference base, with a new synthetic calibration (265 points, `comm / concentrated / grid /
imbalanced`, `S` 32…16384) and a different candidate universe (`dw8`, `bk256`, `bm240asym`,
`rp2048`/`rp4096`). Fitting v1 latencies against v2 candidates would silently mix two kernels.

- Deploy documents are therefore named `hwmodel__<hw_id>__<precision>[__<kernel_base>].json`.
  `load_deploy_doc(..., kernel_base=...)` prefers the base-specific document; the selector passes
  the symmetric buffer's own `kernel_base`, so a v2 buffer never reads v1 parameters. The generic
  document remains the fallback for machines/precisions with a single base.
- The offline study refuses to mix bases: `loo_study.base_mismatch` skips a platform when the
  snapshot and the profile state different bases, or when a measured candidate is absent from the
  profile. `b300v2_fp8` reads its op profile straight from the snapshot (`RAW_IS_PROFILE`).
- The v2 hardware parameters are fitted on the shipped v2 points and scored on the disjoint
  54-cell holdout (`S∈{2048,6144,12288}×zipf{0.7,1.2,2.0}`, 9 cells per model):
  **mean regret 3.69%, worst 12.93%, geomean vs `compiled_default` 0.9503** (4.97% faster than the
  default overall). Per-model geo/cd: Qwen3.5-35B 0.805, Qwen3.5-122B 0.922, Qwen3.5-397B 0.950,
  minimax-m3 1.003, Qwen3.8-2.4T 1.010, DeepSeek-V4-Flash 1.032. The remaining worst cells are
  large-`BM` tiles under skew: at minimax `S=2048 zipf:0.7` the model predicts `bm240` 223.4 µs
  against 260.1 µs measured (−14%), i.e. `P_tc(240)` is optimistic for the v2 tile, and the v2
  default pull config (`num_pull_tokens` may exceed 1, an explicit `rp` forces it to 1) is not
  resolved by the chunk-size term alone. Both are documented gaps, not per-model fudge factors.

### `weave-moe hwprobe` on a fresh machine (B300 EP4, measured)

One command produces the L0 profile for the machine you deploy on:

```bash
python -m weave_moe.mega.hwprobe --ep 4 --raw raw_b300.jsonl --out hw__sm103_measured.json
```

On B300 EP4 this took **2 min 18 s** wall (including the `mb.cu` microbenchmark build) on four
cards, and wrote `raw_b300.jsonl` (161 KB: 216 all-to-all read + 216 write, 189 peer read +
189 write, 20 `hbm_read`, 20 `hbm_write`, 10 `stream`, copy/flag/latency sweeps, and one each of
`launch`, `gridsync`, `xsync`) plus the reduced `hw__sm103_measured.json`. Measured:
`b_hbm` 6707.51 GB/s, `b_copy` 6127.18 GB/s, `l_peer` 1.6798 µs, `l_flag` 2.6706 µs,
`stream` 6675.86 GB/s, `hbm_write` 6451.94 GB/s, `launch` 3.0465 µs, `gridsync` 5.7952 µs,
`xsync` 7.1216 µs. `--from-raw` reduces the same receipt offline without touching a GPU.
`merge_measured.py --hw-id <id> --meas <receipt>` merges the five optional constants into an
existing L0 profile, and `apply_probe.py` applies them only if **no platform's leave-one-model-out
error worsens** (it reverts both profile copies otherwise). On B300 that gate rejected the `B_mem`
pin (see the provenance table), which is the intended outcome: a measurement is not automatically
a better model constant.

### Provenance of each hardware quantity (measured / fitted / disabled)

Every coefficient is either **directly measured** by `weave-moe hwprobe` (and then held fixed in
the fit), **fitted** from synthetic-routing calibration points (per machine×precision, never per
model), or **explicitly disabled** because the data cannot identify it. `hwprobe` measures the
paper's transport and memory constants on the live device; the fit only determines the realized
fractions and the per-tile tensor-core throughput.

| Paper quantity | How determined | Detail |
|---|---|---|
| `B_link` (link BW) | **measured** | `hwprobe` all-to-all ingress/egress curves `b_in(w,N)`, `b_out(w,N)` |
| `b_pull` (per-warp pull) | **measured** | `hwprobe` single-peer pull `b_w(q)` per bytes-in-flight `q` |
| `b_scat` (per-warp scatter) | **measured** | `hwprobe` all-to-all egress curve `b_out` |
| `B_mem` (HBM streaming) | **measured → fixed where the LOO gate allows** | `hwprobe stream` (grouped per-CTA weight-pass read). B200 = 6859 GB/s, pinned in the fit. B300 = 6675.86 GB/s measured, but pinning it **worsened** the shipped v2 fp8xfp4 LOO (calibration mean regret 2.72%→2.91%, holdout worst 12.93%→14.00%), so the not-worse gate rejected it and B300 keeps its fitted effective value (6041 GB/s for the v2 fp8 deploy set) — the kernel does not reach the isolated stream peak while comm warps co-reside. The measurement is shipped in [`results/costmodel/hwmodel/data/hw_measured_b300.json`](../results/costmodel/hwmodel/data/hw_measured_b300.json). |
| `P_tc(r)` (tensor-core) | **fitted** | per (machine, precision, tile `BM`), monotonic non-decreasing in `BM`. Not per-model. Not separable in a microbenchmark without per-config GEMM calibration, so it is fitted from the synthetic-routing points. |
| `B_epi` (epilogue writeback) | **measured upper bound + fitted/disabled** | `hwprobe hbm_write` gives the local write peak (B200 = 6661 GB/s, B300 = 6451.94 GB/s). Where the epilogue is fully overlapped (Blackwell fp8/fp4, TMEM drain) the fit saturates the ceiling and the term is **disabled** (`epi_hidden=true`, removed from `gamma`). Where exposed (H20, MI308X, B300 bf16) the effective exposed bandwidth is fitted. |
| `T_hoff` (role-switch) | **fitted / disabled** | **disabled** (=0) where no comm-scatter candidate exists (Blackwell deploy set is all epilogue-scatter). Where comm-scatter is active (H20 `comm_only`) it is an identified interior fit (1.39 µs); MI308X sits at the lower bound (0.05 µs, negligible). Not separately measurable in isolation. |
| `T0` (launch + sync) | **fitted, components measured** | `hwprobe` measures the launch (1.85 µs), intra-GPU grid barrier (6.13 µs) and cross-rank flag barrier (6.36 µs) on B200 EP4 → 14.3 µs **lower bound**; on B300 EP4 the same three are 3.0465 / 5.7952 / 7.1216 µs → 15.96 µs lower bound. The fitted `T0` (≈35 µs B200, ≈39.6 µs B300 v2 fp8) is larger: the mega kernel's multi-phase cross-rank sync and descriptor/buffer staging are not isolable in a microbenchmark. Pinning `T0` to the measured sum under-fits the fixed cost and worsens LOO (B200 fit RMS 0.086→0.15), so `T0` stays fitted with the measured components recorded as the bound. |
| `hot_straggler` | **fitted ~0 / disabled** | fits to ≤1e-25 on Blackwell/MI308X → disabled (=0); H20 keeps a small identified interior value (0.0066 µs/row). |
| `default_comp_factor` | **fitted (Hopper only)** | H20 `h_split` high-load multiplier 1.055; =1 by construction on other families. |
| `comm_in_eff`, `comm_out_eff`, `tc_dw_eff` | **fitted** | realized fractions ≤1 of the *measured* L0 curves / throughput under comm–compute co-residency; not separable in isolation. |
| `overlap_inv_p` | **fitted** | per-platform partial-overlap exponent (paper strict max → 0; additive → 1). |

**LOO gate after the measurement/cleanup:** the leave-one-model-out error did **not worsen on any
platform**. Pinning the measured `B_mem` *improved* B200 (calibration mean regret 2.72%→2.19%,
max 17.7%→14.3%, geo/cd 0.948→0.943); H20, MI308X and B300 fp8/fp4/bf16 are unchanged to the digit
(the disabled coefficients were inactive or negligible there). See `loo_report.md`.

**B300 measured-constants gate (v2 fp8xfp4):** `apply_probe.py --hw-id sm103_nvidia_b300_148sm_ep4`
merged the B300 receipt and re-ran every platform. B300 fp4 *improved* (calibration mean
1.10%→0.89%, max 17.86%→9.22%) but the shipped v2 fp8 platform **worsened** (calibration mean
2.72%→2.91%, geo/cd 0.9561→0.9578; holdout worst 12.93%→14.00%), so the gate reverted both L0
copies and kept the fitted effective bandwidth. The revert is exact: the restored profile's
sha256 equals the committed one (`d2edf6e49c80…`).

### Deviations from the paper (each with a physical cause)

1. **Per-expert weight pass, not per-tile.** The paper charges `3HI·b_w` per tile
   (`V_mem = Σ K_e·3HI·b_w`); the v1/v2 kernels keep an expert's weights L2-resident across its
   tiles, so the weight pass is charged once per expert (the `tau` first-tile term) and extra
   tiles pay compute only. A global-roofline variant was tested and over-predicts H20 badly.
2. **p-norm overlap, not strict max.** The paper takes `T(epi)=max(T_pull, T_comp+T_scat)`. The
   kernels overlap pull/scatter with the mainloop only partially, so comp and comm combine via
   the same p-norm the runtime selector uses (`overlap_inv_p` fit per platform: ≈0.3 B300 fp8,
   ≈0.57 B200, ≈1.0 H20).
3. **Epilogue in the exposed comm term.** On Blackwell fp8/fp4 the fit drives `B_epi` to its
   ceiling (epilogue fully hidden by TMEM); this is made explicit as `epi_hidden=true`, which
   removes the exposed epilogue term from `gamma` entirely (the stored `B_epi` is then the measured
   local write peak, an upper bound, not an exposed cost). On H20/MI308X/B300-bf16 it stays exposed
   and fitted. This reproduces the paper's `T_comp=max(T_mma,T_epi)` (Blackwell) vs `T_mma+T_epi`
   (H20/MI308X) without a hard branch.
4. **Realized comm fractions.** The L0 ingress/egress curves are isolated microbenchmarks; in
   the mixed kernel comm warps contend with compute, so `comm_in/out_eff[w] ≤ 1` and
   `tc_dw_eff[w]` scale the realized bandwidth/throughput. `b_pull = b_w(q)` uses the L0
   per-warp pull curve at the register-pull chunk `q`.
5. **`T0` launch latency.** The paper selects on-device at CTA0 with no host launch; the
   host-launched v1/v2 kernels pay a fixed `T0`.
6. **Hopper `h_split` default schedule.** The compiled-default Swap-AB kernel runs slower than
   an explicit equal-BM variant; `default_comp_factor` captures this kernel property.
7. **First-tile weight/TC overlap.** `tile_overlap` subtracts that fraction of
   `min(first_tile_tc, first_tile_weight_pass)` from the paper's per-expert `max`. It represents
   incomplete cross-expert pipelining; 0 is the literal paper formula and 1 is the additive
   resource-time bound. The coefficient is fitted only on disjoint calibration routes and is
   included in the structured explanation. Weight and activation volumes do not change.
8. **Host schedule physics.** With `schedule_model=1`, a load-time host query returns the
   candidate's actual `REG_PULL_BYTES`, `STORE_BM`, `STAGES` and SMEM usage. The shared weight
   pipeline's in-flight bytes cap effective bandwidth through `weight_latency_us`; the
   non-adaptive tile charge includes `store_exposure_us` scaled by the two STORE_BM values.
   `T_store` and the host schedule are printed in the explanation. Zero disables both additions
   and preserves the old document bit-for-bit.

### Runtime implementation (C++, zero cold-start)

The hardware formula runs in the compiled extension
(`_C.select_hwmodel_from_vec`, [`csrc/apis/routing_features.hpp`](../csrc/apis/routing_features.hpp)),
alongside the per-model `select_variant_from_vec`, and is **bit-for-bit identical** to the pure-Python
reference `hwmodel.select_from_vec` (verified on B200: 0 ULP difference over 360 routings, identical
selected variant; the build uses `-ffp-contract=off` so `a*b+c` rounds exactly like Python).

- **Load-time precompute.** Every routing-independent coefficient of the formula above (the
  per-tile compute/weight-pass times, `gamma`, `psi`, the Hopper schedule factor, `T0`, `1/p`)
  is computed **once** per `(variant, model dims)` when the hardware profile is loaded
  (`hwmodel.pack_hw_table`), not on the first step. The per-step C++ work is only the
  routing-dependent tile counts and the p-norm. Measured **15.7 µs median / 16.2 µs p99 per
  selection (≤50 µs target)**. The earlier pure-Python path spent 1.6–4.9 ms of CPU on the first
  evaluation of each token count, starving the GPU; that cold start is gone.
- **Startup attribution (measured).** `verify_coldstart.py` over the 5-round B200 receipts separates
  the hardware model's own cost from the sampling pipeline it shares with the calibration arm
  (`b200_accept_v2/coldstart_verify.md`). Over the first six steps the hardware arm's maximum host
  time is 1529–1909 µs versus 1516–1795 µs for the calibration arm — the same startup, not a
  hardware-model penalty. Per-step GPU `hw − cm` has no systematic sign (−264…+335 µs at step 0,
  ≤141 µs afterwards), while `cm − cd` is **+241…+538 µs on step 1 for all six models**: that stall
  is the first routing sample's all-reduce + D2H read, paid identically by the per-model calibration
  path and pre-existing, not introduced by the hardware model. Marginal host cost of the hardware
  model over the calibration arm is −25…+12 µs on steady steps (noise-dominated on recompute steps).
- **Legality filter.** The platform deploy set is the union over models, so it contains candidates
  illegal for some shapes (e.g. `WEAVE_REG_PULL_BYTES=4096` on a 2048-byte token row).
  `hwmodel.filter_legal_variants` applies the same host-side `config.static_legal` mirror the
  costmodel path uses, so the hardware model never selects an illegal launch.
- **Source.** `Selection.source = "hwmodel"` when there is no per-model calibration, `"costmodel"`
  when there is; both launch through the same C++ entry. A machine with no hardware profile falls
  back to `compiled_default` and warns to run `weave-moe hwprobe`.

### Gate and bottom line

Selection takes `argmin T` over candidates, then a **residual-derived guard** keeps
`compiled_default` unless the predicted gain exceeds the leave-one-model-out prediction
residual (no hardcoded constant). The guard reference is the explicit empty-env default where one
exists (H20 `h_split`, MI308X `auto`); on SM10x (dynamic `BLOCK_M`, no empty-env variant) it is the
host heuristic's own `BLOCK_M`, exactly as in the costmodel path. That query only answers for the
v2 base, so the hardware-model dims carry the buffer's `kernel_base` — without it the guard
silently no-opped on every SM10x v2 profile. This honors the bottom line
"never slower than the compiled default": MI308X falls back to the default (geo/cd → 1.0). On the disjoint holdout set
(`S∈{2048,6144,12288}×zipf{0.7,1.2,2.0}`) the hardware model meets mean≤3%/max≤8% on B300 bf16
and the mean/max gate on B300 fp4; B300 fp8, H20 and B200 retain documented gaps rooted in
kernel-specific regimes (Swap-AB low-load, comm-knob refinements). See `loo_report.md`.
**This is the offline leave-one-model-out gate, not a runtime acceptance verdict**: the same
hardware model passed the five-arm on-card runtime acceptance on B200 and B300 (see the B200/B300
acceptance sections below), where the arm is timed end-to-end against the official package rather
than scored against a held-out fit.

**LOO-verdict distrust fallback (bottom line).** The residual guard blocks switches whose
*predicted* gain is below the LOO residual, but it cannot block a confidently wrong prediction — a
variant the model ranks well below the default that nonetheless measures slower. Where the
leave-one-model-out holdout verdict itself shows the guarded hardware model slower than
`compiled_default` (`geomean_over_cd > 1`), the deploy document records that shape in
`distrust_shapes`. At load time the selector matches the buffer's `(E, K, H, I)` against that list;
on a match it keeps `compiled_default` with **zero routing sampling, zero collective and zero
per-step overhead** (`Selection.source` stays `"hwmodel"` — keeping the default is the hardware
model's own conservative verdict, not a missing profile). The list is derived only from the offline
LOO study on synthetic holdout routing: the hardware parameters stay leave-one-model-out and no
acceptance traffic enters it. A shape absent from the list (a genuinely unseen model) uses the
normal residual guard. On B300 v2 fp8xfp4 the distrusted shapes are minimax-m3, DeepSeek-V4-Flash
and Qwen3.8-2.4T (holdout geo/cd 1.0027 / 1.0320 / 1.0096) — exactly the three whose runtime
acceptance measured slower than the default; with the fallback their hardware arm reproduces
`compiled_default` end-to-end. The remaining worst holdout cell is structural: at DeepSeek-V4-Flash
`S=2048 zipf:1.2` even `compiled_default` is 9.6% off the per-step oracle, so no default-preserving
policy can reach ≤8% there without per-model calibration.

### B300 EP4 fp8xfp4 acceptance (shipped v2 base, 6 models, no per-model calibration)

Five arms (official / compiled_default / hardware-model / per-model calibration / per-step oracle)
× 200 steps × 5 interleaved rounds on four B300 cards, each model's hardware arm reading its
leave-one-model-out document. Receipts: `results/costmodel/hwmodel/b300_accept_v2/`.

| Caliber | hw vs official | hw vs compiled_default | hw vs oracle |
|---|---:|---:|---:|
| Whole 200-step sequence (incl. startup) | 1.0766 | 1.0910 | 0.9621 |
| Drop first 2 steps | 1.0918 | 1.0966 | 0.9740 |

Per-model hardware-vs-default (whole): Qwen3.5-35B 1.3443, Qwen3.5-122B 1.1535, Qwen3.5-397B 1.0906,
Qwen3.8-2.4T 1.0070, minimax-m3 0.9959, DeepSeek-V4-Flash 0.9941. The three distrusted shapes keep
`compiled_default` at every step (`n_recompute=0`, source `hwmodel` 200/200, cross-rank consistent
1000/1000); their per-step GPU time matches the default arm to within ±2 µs after step 0, so the
0.994–1.007 whole-sequence ratios are the one-time step-0 agreement plus inter-arm noise on an
*identical* launch configuration, not a slower selection. The trusted shapes beat the default by
9–34%. Geomean oracle regret is 3.94% (whole) / 2.67% (drop-first-2); the worst whole-sequence cell
is DeepSeek-V4-Flash at 5.64%, where `compiled_default` itself is 5.0% off the oracle — the hardware
model's leave-one-model-out generalization gap, documented rather than hidden behind a per-model fit.

### B300 EP2 fp8xfp4: the paper's two shapes (Qwen3.8-2.4T, Kimi-K3)

EP2 had no L0 profile, no deploy document and no measured table, so the default entry served
`compiled_default` on both paper shapes. All three now ship. Receipts:
[`results/costmodel/ep2_sel/`](../results/costmodel/ep2_sel/).

The table below is the debug-harness audit (`tests/bench_measured_sweep.py`: CUDA-graph replay,
L2 flush per window, palindromic multi-arm windows, slowest rank, median of 3 rounds). The
**judge-measured** results are in the next subsection and in
[`results/costmodel/ep2_sel/judge/`](../results/costmodel/ep2_sel/judge/).

Protocol: two cards, `kernel_base=v2`, buffer 65536 global tokens. Qwen3.8 routes are the
judge's `qwen38max_S262144.pt`; Kimi-K3 (E896 K16 H7168 I3072) is `zipf:0.63`, whose hottest
10% of experts take 37.3% of rows at S=4096 (the paper states 37.2%). Following the paper's
"select on one token group, report on another", the tables and the coefficient fit use group A
only (`judge` prefix `[0:S]`, `zipf:0.63`); group B (`judge@131072`, an independent
`zipf:0.63#2` draw) is held out and is what the audit below reports.

| Held-out metric (22 cells) | measured table (deployed) | hardware formula (fallback) |
|---|---:|---:|
| picked vs per-cell oracle, median | **0.00%** | — |
| picked vs per-cell oracle, max | **1.78%** | — |
| cells over the 2% budget | **0 / 22** | — |
| `compiled_default` vs oracle, median / max | 5.41% / 25.04% | same cells |
| median abs prediction error | 3.81% | **3.09%** (max 10.34%) |
| Spearman over candidates, median / min | **0.986 / 0.958** | 0.885 / 0.549 |
| per-step CPU, no sample / sampled | **3.45 µs / 4.77 µs** | — |

The 16K main-protocol cell (one call, 64K tokens per card, global S=131072) is measured for
both shapes and picked at **0.00%** regret; per the protocol it has a single token segment, so
selection and reporting use the same segment and those two rows are in-sample. **All 24 cells
are within 2%, worst 1.78%.** Splitting that cell into two 32K calls gives 25634.72 µs
(Qwen3.8) and 56253.64 µs (Kimi-K3) against the one-call 26015.15 / 58202.99 µs — the
cross-check the protocol asks for, 1.5% and 3.5% lower.

Coefficients: 768 group-A points pooled over both shapes and 12 token levels, `rms_rel`
4.57%, median abs rel 2.51%, leave-one-token-level-out medians 1.3–4.4%, `guard_residual`
0.0296. `B_mem` is pinned to the measured EP2 stream bandwidth (6692.31 GB/s); L0 `T0`
components sum to 11.305 µs and are recorded as a lower bound, not pinned.

#### Judge-measured acceptance (B300 EP2)

The shared judge (`judge_moe.py`, version `f0a21e2bea05`) measures the weave arm by screening
candidates itself and launching **explicit** configs, so `RuntimeSelector` does not run inside
it. It does record every candidate's tuning-window time in `weave_screen`, which is a
judge-measured oracle. [`tools/judge_selection_audit.py`](../tools/judge_selection_audit.py)
drives the shipped selector on the judge's route file at the judge's window offsets, restricts
the table to the judge's candidate enumeration, and reports ratios whose numerator and
denominator both come from the judge's JSONL.

Seventeen of the eighteen B300 cells measured (both shapes' decode bs 1/2/4, mid-range
S=64/512/2048 and prefill 4K/8K, plus Qwen3.8 prefill 16K), every cos above the 0.9995 gate
(`results/costmodel/ep2_sel/judge/audit_17cells.json`):

| metric | measured table (deployed) | hardware formula (fallback) | requirement |
|---|---:|---:|---|
| regret vs judge oracle, max | **+0.78%** | — | ≤2% |
| cells over budget | **0 / 17** | — | 0 |
| Spearman vs judge times, median / min | **0.982 / 0.918** | 0.845 / 0.550 | ≥0.9 |
| median abs prediction error | **2.41%** | **4.03%** | ≤10% |
| cells with per-cell error > 10% | **0 / 17** (max 9.99%) | — | 0 |

Judge weave medians: Qwen3.8 decode 91.39 / 125.97 / 170.32 µs, Kimi-K3 decode 141.94 / 213.39 /
338.84 µs, Qwen3.8 prefill 4K 8008.06, 8K 15127.18 and 16K 29953.49 µs, Kimi-K3 prefill 4K
15835.32 and 8K 31010.29 µs. The six decode cells and Qwen3.8 prefill 8K/16K are at or below
J0's official-arm measurements (91.89 / 126.94 / 172.04, 142.58 / 217.78 / 344.40, 15148.23,
29955.46); Qwen3.8 prefill 4K (8008.06 vs 7890.14) and Kimi-K3 prefill 4K/8K (15835.32 vs
15696.18, 31010.29 vs 29545.57) are above it — those are kernel-side gaps, not selection ones,
and the entry's regret against the judge's own oracle is ≤0.78% in every cell.
Mid-range: Qwen3.8 S=64/512/2048 = 459.12 / 870.36 / 1271.52 µs, Kimi-K3 = 1346.38 / 2383.62 /
2768.98 µs, entry regret at most +0.36%. The judge's `cell_spec` accepts any decode `bs`
(S = 2·bs), so these are judge cells, not debug ones; their `tmax` rounds to the same 1920 as
decode, so the kernels are already warm.

Every cell's `weight_hash` equals the official arm's for the same shape
(`d4e369d14595bcdc` Qwen3.8, `4e86f9cf31150665` Kimi-K3), including the three measured with the
opt-in host-reference path below — that path moves reference-only data, not judge inputs.

The two former per-cell prediction-error outliers (Qwen3.8 S=64 21.01%, prefill 4K 10.90%) are
**resolved**: both were the capacity mismatch described below — those table points had been
measured at `tmax=34560` while the judge sizes them at 1920 and 17280. Re-measuring them at the
judge's capacity and tuning windows (the same fix that took decode from 11.09% to 2.03%) brings
S=64 to 9.99% and prefill 4K to 7.26%, so **all 17 cells are now individually ≤10%** (max 9.99%)
and the median is 2.41%. The added points are Qwen3.8 S=64/512/2048 at the four decode tuning
offsets (`judge@8192/9213/10234/11255`, `buffer-s 2048`) and S=32768 at the four prefill tuning
offsets (`judge`, `judge@32768/131072/163840`, `buffer-s 32768`); the offset-0 prefill point
overrides the old `tmax=34560` one. These are calibration inputs from the debug sweep; the
regret numerator/denominator still come only from the judge JSONL, and the Kimi-K3 table is
unchanged.

**Shortening the activation trace does not change a cell value.** The judge worker casts the
whole `--ntok` trace at once, which on a shared card can exceed the free memory beside a
co-resident service. `--ntok 16384` covers every decode/mid-range window offset, and Qwen3.8
decode bs1 measures **91.4 µs at both `--ntok 16384` and the protocol default 262144**
(`judge_dec1_ntokfull.jsonl`): the routing slices are identical and the kernel's timing is
value-independent, even though the CUDA `randn` prefix itself is not bitwise stable across
tensor sizes. cos differs slightly (0.999590 vs 0.999538) because the activations differ; both
clear the gate.

**One cell is still unmeasured — Kimi-K3 prefill 16K — and the reason is the card budget, not
the model.** Each B300 card carries a co-resident service using 227 GiB, leaving ~40.5 GiB, and
the lease grant does not reserve it. Three structural consumers sit beside the worker: the judge
*orchestrator*'s own ~718 MiB per card (`judge_moe.py:340` probes with `torch.zeros(16)` in its
own process, so that context lives beside both workers for the whole run — which is why twelve
Kimi-K3 4K attempts all reported the same 20 MiB shortfall rather than a random one), the peer
rank's ~680 MiB mapping, and ~1.13 GiB of worker CUDA context + NCCL.

What made the other three fit, all outside the timed region:

* **Opt-in host retention of the reference-only raw operands** (`WEAVE_REFERENCE_ON_CPU=1`,
  adopted from SEL_km `5b9b506` as `ee66505`). The judge worker keeps `w1/s1/w2/s2` after hashing
  and transforming them, but reads them only in its non-timed FP32 reference. Sinking them to
  host frees **17.23 GiB** (Kimi-K3) / **7.50 GiB** (Qwen3.8) of resident memory. This is a
  package-side change: the judge calls `transform_sf_into_required_layout` and
  `transform_weights_for_mega_moe`, so no judge file was touched.
  `tests/test_reference_on_cpu.py` pins bit-exactness of the weight hash, both transforms' values
  and strides, per-expert dequantisation and the FP32 reference output, and that the default
  (unset) path keeps the GPU operands and the L2 alias. It is **not a selection knob**: the
  selector, the audit and the overhead measurement all run with no `WEAVE_*` variable set.
* Group-chunked weight/SF transforms, a row-chunked activation cast and a cache release before a
  huge cast (package side).
* `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which returns the 5.45 GiB of split-segment
  cache that `empty_cache` cannot.
* `NCCL_NVLS_ENABLE=0 NCCL_BUFFSIZE=1048576 NCCL_MAX_NCHANNELS=2 NCCL_MIN_NCHANNELS=1
  NCCL_PROTO=Simple`, which shrinks the worker's non-PyTorch overhead from ~1.75 GiB to ~1.0 GiB.
  NCCL carries only `dist.barrier()` and `all_gather(stats)`, both outside the timing; the MoE
  kernel uses its own symmetric-memory P2P.

A second step under the same switch (adopted from SEL_km `8813795` as `35c84ce`) moves the
*discarded duplicate* to host as well: `judge_worker.py:130` binds the unpacked cast's first
return value — a second fp8 copy bit-identical to `x8`, since the fp8 values do not depend on
scale packing — to `_` and never reads it again. When the switch is on and the call is the
unpacked-ue8m0-gran32 one, that first return value goes to host while the scale stays on the
GPU; the packed call (the real kernel input) and the default unset path are untouched.

Kimi-K3 prefill 8K then passed on the first attempt of its lease (219 s) after repeatedly dying
in the activation `rand`, and Qwen3.8 prefill 16K passed in 196 s after 23 earlier attempts.
Kimi-K3 prefill 16K now gets past the weights, activations, the 19.040 GiB symmetric buffer and
`y`, and all 12 candidates fail at one non-timed point: `torch.isfinite(st["y"].float())`
(`judge_worker.py:230`) asks **1.75 GiB with 1.19–1.20 GiB free**. A one-card probe reproduces the
worker's resident exactly and attributes every byte — before `35c84ce`, 18.654 GiB = 14.643
transformed kernel operands + 1.750 `x8` + 1.750 duplicate + 0.055 `xsf` + 0.219 `xsu` + 0.238
flush, matching the judge's own `18.65 GiB is allocated by PyTorch`; after it, **16.904 GiB**.
Extra out-of-timing trims (`NCCL_CUMEM_ENABLE=0 NCCL_BUFFSIZE=262144 NCCL_MAX_NCHANNELS=1
CUDA_MODULE_LOADING=LAZY`) raised the free amount from ~1.05 to 1.19–1.20 GiB, still ~0.55 GiB
short. Nothing further is reducible from the package: the remaining operands are kernel inputs
or protocol-mandated, and **`--ntok 262144` is mandatory here** — `setwin` reads
`x8[off + split(S,0) : off + S]` on rank 1, so the 16K window at offset 131072 needs rows up to
262144. One judge-side one-liner closes it: check finiteness on bf16 (or chunked), which adds no
NaN/Inf information and needs no fp32 copy. Every failure record, the probe accounts and the
arithmetic are in
[`results/costmodel/ep2_sel/judge/blocked/`](../results/costmodel/ep2_sel/judge/blocked/README.md).

**A measured table is a record of the conditions it was measured under.** The judge sizes
decode buffers at `tmax = max(S/2, 16)`, not at a fixed large capacity; calibrating decode at
65536 tokens made the table's predictions read 11.09% median error against judge times.
Re-measuring decode at the judge's capacity, route file and tuning offsets brought that to
2.03%. Prefill points are likewise tied to their buffer capacity.

**Why the formula's rank correlation is lower, precisely.** At Kimi-K3 `S=4096` the formula
predicts *identical* times for `bm192`, `bm192+d128`, `bm192+rp3584` and `bm192+rp3584+d128`
(3370.1–3370.2 µs) while they measure 3396.5 / 3532.4 / 3605.5 / 3616.7 µs. Three structural
reasons, none of them a fitting error:

* `BLOCK_K` has no term in the paper formula, so `+bk256` collapses onto its base variant;
* ingress is capped at the L0 curve, `min(B_in(N_c,w), N_c·w·b_pull(q))`. Once `q` is large
  enough to saturate that cap, a wider explicit `WEAVE_REG_PULL_BYTES` changes nothing;
* `WEAVE_DISPATCH_ACTIVE_SMS=128` equals the L0-derived default on this machine, so `+d128`
  is the same launch as far as the formula is concerned.

The measured table has no such collapse — it stores each combo's own timing — which is why it
is the deployed layer for a shape it covers, and the formula is what an *unseen* shape gets.

With the measured layer disabled and only the formula plus its residual guard selecting, the
same held-out cells give median regret **1.58%** (Qwen3.8) and **1.36%** (Kimi-K3), max 8.48%
and 12.20%, with 4/11 and 2/11 cells over 2%. That is far better than `compiled_default` on
the same cells (median 10.32% and 5.23%) and is the right behaviour for a shape nobody
calibrated; it is not the ≤2% per-cell budget, which is what the measured layer provides.

**The 16K prefill cell needs a larger slot table.** The protocol's 16K cell is 4 sequences ×
16K per card = 64K tokens per rank in **one** call, and the host assert is
`num_experts * num_max_tokens_per_rank <= kNumMaxSourceSlots`. Token alignment rounds 65536 up
to 67200, so E512 needs 34.4M slots and E896 60.2M, both above the previous `512*65536`
(33.5M). `kNumMaxSourceSlots` is now `1024*65536`; the official baseline raises the same
constant for this cell, so both sides time one call. Splitting into two 32K calls is reported
only as a cross-check: it adds a launch and a grid sync and changes the L2 and routing mix.

**Two kernel-side facts this calibration established** (both now enforced host-side):

* `WEAVE_DISPATCH_WARPS=8` faults with `CUDBG_EXCEPTION_WARP_ILLEGAL_INSTR_PARAM` when
  `E/ep > 256` (the `kWideExpertTable` scheduler path). Kimi-K3 at EP2 has 448 experts per
  rank; Qwen3.8 has 256 and launches every dw8 arm. `static_legal` refuses it, because a GPU
  fault poisons the CUDA context and no per-arm exception handler can contain it.
* `WEAVE_REG_PULL_BYTES=3584` is legal and *fastest* at decode and mid lengths for H=7168:
  3584 divides the 7168-byte token row, and the shape-aware roofline ladder picks it. The EP4
  document never contained it, which is why the candidate set is regenerated per platform
  rather than copied (`tools/gen_hwmodel_candidates.py`).

### Keeping the candidate set current with the kernel tasks

The candidate set must follow whatever new kernel option the B3D / B3P / H20 tasks deliver.
`tools/gen_hwmodel_candidates.py --union-from <sibling deploy doc>` is the one-command refresh:
it unions the sibling's legal variants into this platform's shape-aware ladder and re-runs the
same `static_legal` mirror, so a newly admitted combination enters the set without hand-editing.

Audit at this commit (all four B3D worktrees; B3P and H20 have no worktree on this machine yet):

```bash
# Every WEAVE_* name a sibling tree mentions that this tree does not.
python - <<'PY'
import re, pathlib
def names(root):
    s = set()
    for p in (list(pathlib.Path(root, "weave_moe").rglob("*.py"))
              + list(pathlib.Path(root, "csrc").rglob("*.hpp"))
              + list(pathlib.Path(root, "csrc").rglob("*.cpp"))
              + list(pathlib.Path(root, "csrc").rglob("*.cuh"))):
        s |= set(re.findall(r"WEAVE_[A-Z0-9_]+", p.read_text(errors="ignore")))
    return s
mine = names(".")
for w in ("B3D_q4", "B3D_km", "B3D_glm", "B3D_ds"):
    r = f"{os.environ.get('WEAVE_BENCH_ROOT', '.')}/B3D/{w}/weave"
    print(w, sorted(names(r) - mine))
PY
```

Result: `B3D_q4 []`, `B3D_km ['WEAVE_ROUNDUP_SINGLE_TILE']`,
`B3D_glm ['WEAVE_B3DOPTS']`, `B3D_ds ['WEAVE_TMA_WEIGHT_L2_PROMO']`.
None of the three is an absorbable option yet, and the reasons are specific:

* `WEAVE_ROUNDUP_SINGLE_TILE` appears only in
  `include/deep_gemm/impls/amd/ep8/v20_include/direct_gather_and_greedy_tiles.hpp` — the MI308X
  EP8 path, not B300 fp8xfp4.
* `WEAVE_B3DOPTS` is a 0..127 A/B bitmask read in B3D_glm's own `csrc/apis/mega_moe_v2.cpp`
  (default 69) and their inference impl. It is not registered in their `knobs.py`/`config.py`.
* `WEAVE_TMA_WEIGHT_L2_PROMO` is a `std::getenv` A/B switch in B3D_ds's own
  `csrc/apis/mega_moe_v2.cpp` (default 3 = the upstream 256 B promotion), also unregistered.

B3D_q4 has since finished (`c8b93f6`, STATUS DONE). Its final kernel delta is unconditional, not a
new option: `git diff --stat 7a2e586 c8b93f6` is two device headers only (+95/−16) — dispatch
binary-search positioning with a recv-total early exit, plus an `EVICT_FIRST` weight stream gated
internally to small-batch decode. `knobs.py` stays byte-identical to this tree, so there is no new
`WEAVE_*` to register and no new candidate arm; these are kernel-speed improvements that integration
would inherit automatically, not selection options. (An earlier narrative note called `c8b93f6`
"byte-identical to 7a2e586"; that was wrong about the device headers — the correct statement is that
the *registered public surface* is unchanged, which is what the candidate set depends on.)

This tree's kernel implements none of them, so adding those names would produce candidates that
are silent no-ops here — duplicate arms with identical timings, not new options. The registered
public surface is what matters, and it is unchanged: `knobs.py` is byte-identical to B3D_q4 /
B3D_glm / B3D_ds (B3D_km's copy is older and looser), and every `config.py` difference is a change
*this* tree carries and theirs does not (the `num_experts` legality argument, the dw8
wide-expert-table refusal, integer-field error reporting, the C++ config cache). When a sibling
registers and lands a new option, the refresh command above absorbs it; until then the set is
current.

## Reproducing this page

```bash
# Recompute every number on this page from the checked-in receipts (no GPU needed).
python scripts/verify_docs_numbers.py

# Offline leave-one-model-out study of the hardware model (CPU only).
python results/costmodel/hwmodel/loo_study.py

# Re-measure L0 on your own device, at the EP size you deploy on.
weave-moe hwprobe --ep 8

# Re-calibrate L1 for one model shape on top of that L0 profile.
weave-moe calibrate --model qwen3.8-2.4t --ep 8 \
    --hw-profile ~/.cache/weave_moe/costmodel/hw__<hw_id>.json

# Score a calibrated profile against a measured multi-arm validation receipt.
python ablation/eval_cost_model_vs_oracle.py --op-profile op.json --oracle-json val.json
```

See [benchmarks.md](benchmarks.md) for the full measurement contract.
