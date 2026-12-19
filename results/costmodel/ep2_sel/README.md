# B300 EP2 selection receipts (SEL_q4)

Machine `b300-node`, 8×B300 (compute capability 10.3, 148 SM), two cards per run through
`<bench-root>/bin/gpu2.sh`. `hw_id = sm103_nvidia_b300_148sm_ep2`, `kernel_base = v2`,
precision `fp8xfp4`. Shapes: Qwen3.8-2.4T (E512 K10 H8192 I2048) and Kimi-K3
(E896 K16 H7168 I3072).

**Measurement status.** The shared judge (`<bench-root>/judge/judge_moe.py`) was not built
while these runs were taken, so every number here is from the project's own debug harness
(`tests/bench_measured_sweep.py`: CUDA-graph replay, L2 flush before each timed window,
palindromic multi-arm windows, slowest rank per window via MAX, median over 3 rounds). These
are **not judge numbers**. They are the calibration input and the offline selection audit;
acceptance must be re-taken with the judge.

## Token groups

The paper protocol selects a plan on one token group and reports on another.

| | Qwen3.8 | Kimi-K3 |
|---|---|---|
| group A (builds the table and the fit) | judge route `qwen38max_S262144.pt` `[0:S]` | `zipf:0.63` |
| group B (held out, reported) | same trace `[131072:131072+S]` (`judge@131072`) | independent draw `zipf:0.63#2` |

`zipf:0.63` here puts 37.27% of rows on the hottest 10% of experts at S=4096 (37.60% at
S=65536); the paper states 37.2%.

## Judge-measured cells (authoritative caliber)

The shared judge became available partway through this work. Runs:
`judge_moe.py --impl weave --weave-root <this tree> --weave-venv <this tree>/../venv-weave`,
judge version `f0a21e2bea05`, EP2, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
`--ntok` must cover *max window offset + per-rank offset + per-rank rows*: 16384 for decode,
196608 for prefill 4K, 262144 for 8K/16K.

| cell | judge weave µs | paper µs | official µs (J0) | cos | gate |
|---|---|---|---|---|---|
| qwen38 decode bs1 | 91.4 | 91.7 | 91.885 | 0.999590 | pass |
| qwen38 decode bs2 | 126.0 | 126.8 | 126.945 | 0.999606 | pass |
| qwen38 decode bs4 | 170.3 | 172.3 | 172.042 | 0.999568 | pass |
| kimik3 decode bs1 | 141.9 | 144.2 | 142.577 | 0.999558 | pass |
| kimik3 decode bs2 | 213.4 | 218.6 | 217.785 | 0.999505 | pass |
| kimik3 decode bs4 | 338.8 | 345.5 | 344.402 | 0.999558 | pass |
| qwen38 prefill 4K | 8008.06 | 7988.0 | 7890.14 | 0.999689 | pass |
| qwen38 prefill 8K | 15127.18 | 14725.0 | 15148.23 | 0.999690 | pass |

Official numbers are J0's own runs (`<bench-root>/judge/results/official_12cells.jsonl`),
not re-measured here.

### Selector regret, both sides from the judge's output

The judge's weave arm launches **explicit** configs (`fp8_fp4_mega_moe(config=env or {})`;
`config is not None` is the explicit path), so `RuntimeSelector` never runs inside it, and
`--weave-only default` measures `compiled_default`, not the default entry. The judge does
record every candidate's tuning-window time in `weave_screen`, which is a judge-measured
oracle over its candidate set.

[`tools/judge_selection_audit.py`](../../../tools/judge_selection_audit.py) drives the shipped
selector on the judge's route file at the judge's window offsets, restricts the measured table
to the judge's candidate enumeration, and reports
`judge_time(picked) / min(judge_time) - 1`.

| cell | judge oracle | oracle µs | entry pick (judge set) | regret | entry pick (full set) |
|---|---|---|---|---|---|
| qwen38 decode bs1 | bm16 | 89.64 | bm16 | +0.00% | bm16+rp4096 |
| qwen38 decode bs2 | default | 121.98 | bm16 | +0.73% | bm16+rp4096 |
| qwen38 decode bs4 | bm16 | 169.99 | bm16 | +0.00% | bm16+rp4096 |
| kimik3 decode bs1 | default | 144.93 | bm16 | +0.04% | bm16+rp3584 |
| kimik3 decode bs2 | default | 208.38 | bm16 | +0.22% | compiled_default |
| kimik3 decode bs4 | default | 343.55 | bm16 | +0.02% | bm16+rp3584 |
| qwen38 prefill 4K | bm240 | 7809.75 | bm240asym | +0.33% | bm240asym |
| qwen38 prefill 8K | bm240 | 14919.80 | bm240 | +0.00% | bm240+rp4096+d128 |

**8/8 cells within 2%, max +0.73%.** The judge's candidate enumeration comes from this tree's
`variants_roofline(hwp=None, ...)`, which emits 12 candidates and no `+rp`/`+dw8`/`+d128`; the
deploy doc's set (42 / 22) is a superset, and the full-set pick is usually a register-pull
combo the judge does not time.

### Requirement 2 against judge times (deployed measured layer)

`weave_screen` is a per-candidate judge measurement, so error and rank correlation can be
judged against it too. Both shapes' decode points were re-measured at the judge's buffer
capacity (`tmax = max(S/2, 16) = 16`) on the judge's four tuning offsets (8192 / 9213 / 10234 /
11255), Kimi using the judge's own `kimi_k3_S262144_generated.pt`. Both tables are 21 points.

| metric (8 judge cells) | measured table (deployed) | hardware formula (fallback) | requirement |
|---|---:|---:|---|
| regret vs judge screen oracle, max | **+0.73%** | — | ≤2% |
| cells over 2% | **0 / 8** | — | 0 |
| Spearman vs judge times, median / min | **0.975 / 0.918** | 0.845 / 0.845 | ≥0.9 |
| median abs prediction error vs judge | **2.03%** | **4.47%** (max 14.4%) | ≤10% |

Before matching the judge's decode conditions the measured layer read 11.09% median error and
0.882 min rho against judge times — a conditions mismatch, not model error: the table had been
measured with a 65536-token buffer. The formula's decode rho stays at 0.845 because at 2–8
global tokens the twelve candidates are within a few percent of each other and its structural
collapse (no `BLOCK_K` term, saturated ingress cap, `d128` equal to the L0 default) cannot
order them; the measured layer stores each combo's own timing and does.

Note on prefill 4K: the judge's own short-list re-measure chose `default` (screen 7851.8)
although its screen shows `bm240` fastest (7809.8); the shipped selector picks `bm240asym`
(7835.4), i.e. closer to the oracle than the judge's own screening.

### Cells the judge could not run here

`kimik3` prefill and `qwen38` prefill 16K OOM inside the judge worker on this shared card.
Accounting for kimik3 prefill 4K: the worker holds `w1/s1/w2/s2/t1/t2` = 20.66 GiB and the
weave transform adds `l1_w/l1_sf/l2_sf` = 12.63 GiB (33.29 GiB, matching the observed 33.39),
then `xs = rand(77, NTOK, H)` needs another 5.25 GiB fp32 + 2.6 GiB bf16 ≈ 41.2 GiB against
~40.5 GiB free. In-place interleaving is not a way out: the judge hashes `w1[0]` *after* the
transform and requires both arms to agree. For qwen38 16K the shortfall was ~1 GiB and another
worker's processes took 1.4 GiB on the granted card mid-run. Both are reported to J0 on the SEL
BOARD with the accounting; the debug-harness measurements of those cells are above.

## Files

| file | what it is |
|---|---|
| `hwprobe_ep2_raw.jsonl` | raw L0 microbenchmark records, `hwprobe --ep 2` |
| `sweep_qwen38_ep2_groupA.json` | 11 token levels × 43 candidates, group A |
| `sweep_qwen38_ep2_groupB.json` | 11 token levels × 43 candidates, group B (held out) |
| `sweep_kimik3_ep2_both_groups.json` | 11 levels × 2 groups × 23 candidates |
| `sweep_qwen38_ep2_16k.json` | the 16K main-protocol cell, one call at S=131072 |
| `sweep_kimik3_ep2_16k.json` | same cell for Kimi-K3 |
| `fit_ep2_qwen38.json` | first fit, Qwen only (superseded) |
| `fit_ep2_both_models.json` | 704-point fit, 11 levels (superseded) |
| `fit_ep2_final.json` | **shipped fit**: 768 group-A points, 12 levels, both shapes |
| `report_holdout.json` / `.md` | **the audit**: 22 held-out cells |
| `report_16k.json` / `.md` | the two 16K cells (select and report on the same segment) |
| `report_all_33_cells.json` | the same audit over all 33 cells (group A included) |
| `report_qwen38_ep2.json` / `.md` | in-sample Qwen audit against the Qwen-only fit |
| `report_qwen38_ep2_provisional_coeffs.json` | Qwen audit with EP4 coefficients carried to EP2 |

## L0 (measured, `hwprobe --ep 2`)

`b_hbm` 6685.75, `b_stream` 6692.31, `b_write` 6595.06 GB/s;
`t_launch` 2.2832 + `t_gridsync` 5.9631 + `t_xsync` 3.059 = 11.305 µs (a lower bound on the
mega kernel's startup, recorded but not pinned in the fit);
`b_in`(148 SM, 4 warps) 589.29, `b_out`(148 SM, 4 warps) 693.99 GB/s.

## Held-out audit (22 cells; table and fit built from group A only)

Every pick comes from the real default-entry functions with **no `WEAVE_*` variable set**:
`periodic._synthetic` (no sample) and `measured.select` (sampled), falling back to
`periodic._select_vec`. `oracle` = fastest measured candidate of that cell.

| metric | measured table (deployed) | hardware formula (fallback) |
|---|---:|---:|
| picked vs oracle, median | **0.00%** | — |
| picked vs oracle, max | **1.78%** | — |
| picked vs oracle, geomean | 0.13% | — |
| cells over 2% | **0 / 22** | — |
| `compiled_default` vs oracle, median / max | 5.41% / 25.04% | same cells |
| median abs prediction error | 3.81% (max 22.17%) | **3.09%** (max 10.34%) |
| Spearman over candidates, median / min | **0.986 / 0.958** | 0.885 / 0.549 |
| per-step CPU, no sample / sampled (median) | **3.45 µs / 4.77 µs** | — |

Worst cells: Kimi-K3 S=65536 group B picks `bm240`, oracle `bm240asym`, **+1.78%**;
Kimi-K3 S=4 group B keeps `compiled_default`, oracle `bm16+rp3584`, **+0.92%**;
Qwen3.8 S=4/8/64 group B **+0.03%**; every other cell 0.00%.

The largest prediction error (22.17%, Qwen3.8 S=8 group B) is a routing shift, not a model
error: at 8 global tokens the two draws activate very different expert counts, the table
holds only group A's draw, and the distance has no active-expert-fraction term. The *pick*
on that cell is still within 0.03% of the oracle.

### Per-cell held-out picks

| model | S | oracle | oracle µs | default µs | default gap | picked | gap | mt ρ | hw ρ |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8 | 2 | bm16+rp4096 | 102.30 | 104.50 | +2.14% | bm16+rp4096 | 0.00% | 0.989 | 0.881 |
| Qwen3.8 | 4 | bm32+rp4096 | 135.18 | 137.20 | +1.50% | bm16+rp4096 | 0.03% | 0.983 | 0.894 |
| Qwen3.8 | 8 | bm16+rp2048 | 188.30 | 188.94 | +0.34% | bm16+rp4096 | 0.03% | 0.993 | 0.890 |
| Qwen3.8 | 64 | bm16+rp4096 | 421.98 | 425.57 | +0.85% | bm16+rp2048 | 0.03% | 0.985 | 0.862 |
| Qwen3.8 | 128 | bm32+rp4096 | 583.78 | 590.93 | +1.23% | bm32+rp4096 | 0.00% | 0.986 | 0.871 |
| Qwen3.8 | 512 | bm80+rp4096 | 873.74 | 997.20 | +14.13% | bm80+rp4096 | 0.00% | 0.990 | 0.924 |
| Qwen3.8 | 1024 | bm80+rp4096 | 1001.74 | 1140.77 | +13.88% | bm80+rp4096 | 0.00% | 0.992 | 0.899 |
| Qwen3.8 | 2048 | bm96+rp4096 | 1200.08 | 1328.16 | +10.67% | bm96+rp4096 | 0.00% | 0.986 | 0.786 |
| Qwen3.8 | 4096 | bm192+rp4096 | 1533.02 | 1704.56 | +11.19% | bm192+rp4096 | 0.00% | 0.958 | 0.843 |
| Qwen3.8 | 32768 | bm240asym | 6485.02 | 7718.32 | +19.02% | bm240asym | 0.00% | 0.990 | 0.936 |
| Qwen3.8 | 65536 | bm240+rp4096+d128 | 13324.30 | 14699.34 | +10.32% | bm240+rp4096+d128 | 0.00% | 0.995 | 0.971 |
| Kimi-K3 | 2 | bm16+rp3584 | 143.44 | 144.34 | +0.62% | bm16+rp3584 | 0.00% | 0.975 | 0.816 |
| Kimi-K3 | 4 | bm16+rp3584 | 221.21 | 223.25 | +0.92% | compiled_default | 0.92% | 0.965 | 0.744 |
| Kimi-K3 | 8 | bm16+rp3584 | 334.02 | 336.90 | +0.86% | bm16+rp3584 | 0.00% | 0.985 | 0.801 |
| Kimi-K3 | 64 | bm16+rp3584 | 1349.62 | 1356.98 | +0.55% | bm16+rp3584 | 0.00% | 0.991 | 0.725 |
| Kimi-K3 | 128 | bm16+rp3584 | 1776.64 | 1787.94 | +0.64% | bm16+rp3584 | 0.00% | 0.978 | 0.743 |
| Kimi-K3 | 512 | bm64+rp3584 | 2378.86 | 2503.22 | +5.23% | bm64+rp3584 | 0.00% | 0.983 | 0.919 |
| Kimi-K3 | 1024 | bm96+rp3584 | 2478.78 | 2627.60 | +6.00% | bm96 | 0.18% | 0.990 | 0.907 |
| Kimi-K3 | 2048 | bm96 | 2658.29 | 2806.75 | +5.58% | bm96 | 0.00% | 0.972 | 0.924 |
| Kimi-K3 | 4096 | bm96 | 3132.42 | 3573.81 | +14.09% | bm96 | 0.00% | 0.976 | 0.549 |
| Kimi-K3 | 32768 | bm240asym | 13005.89 | 16262.16 | +25.04% | bm240asym | 0.00% | 0.998 | 0.979 |
| Kimi-K3 | 65536 | bm240asym | 26910.59 | 29725.73 | +10.46% | bm240 | 1.78% | 0.991 | 0.990 |

### The 16K main-protocol cell (one call, 64K tokens per card)

`kNumMaxSourceSlots` is `1024*65536` for this cell; token alignment gives 67200 tokens/rank.
Per the protocol, 16K has a single token segment, so **selection and reporting use the same
segment** — these two rows are in-sample, unlike the 22 above.

| model | S | oracle | oracle µs | default µs | default gap | picked | gap | mt ρ | hw ρ |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8 | 131072 | bm240 | 26015.15 | 28924.37 | +11.18% | bm240 | 0.00% | 1.000 | 0.964 |
| Kimi-K3 | 131072 | bm240 | 58202.99 | 61523.57 | +5.71% | bm240 | 0.00% | 0.999 | 0.980 |

Cross-check by splitting into two 32K calls (2 × the measured S=65536 single-call time of the
same group): Qwen3.8 25634.72 µs, Kimi-K3 56253.64 µs — 1.5% and 3.5% below the one-call
numbers. Splitting removes one large-grid tail but adds a launch and a grid sync.

**All 24 cells (22 held-out + 2 same-segment 16K) are within 2% of their measured oracle;
the worst is 1.78%.**

(All times are measured medians rounded to 0.01 µs; `report_holdout.json` and
`report_holdout.md` carry the full-precision values and are the authority.)

## Coefficient fit (shipped document)

768 group-A points pooled over both shapes and all 12 token levels, 52 candidates in the
document (42 legal for Qwen3.8, 22 for Kimi-K3). `rms_rel` 4.57%, median abs rel 2.51%,
max 22.6%; leave-one-token-level-out medians 1.28%–4.43%, `guard_residual` 0.0296. `B_mem`
pinned to the measured EP2 stream bandwidth 6692.31 GB/s.

## Why a measured table and not the formula alone

Carrying the EP4 v2 coefficients to EP2 and selecting with the formula alone gave
**4.0%–19.8%** regret on the Qwen cells (`report_qwen38_ep2_provisional_coeffs.json`). The
EP4 document itself reports `fit_rms_rel` 8.9% and oracle-regret geomean 3.94%, and its
`distrust_shapes` already contains E512 K10 H8192 I2048. A 2% per-cell budget is not reachable
by extrapolating a fit; raw timings at the cell are.

The formula's lower rank correlation is structural, not a fitting error: `BLOCK_K` has no
term, ingress saturates the L0 cap so a wider explicit register-pull width predicts
identically, and `d128` equals the L0-derived default on this machine. See
`docs/cost-model.md`, "B300 EP2 fp8xfp4".

## Two kernel facts this calibration established

* `WEAVE_DISPATCH_WARPS=8` faults (`CUDBG_EXCEPTION_WARP_ILLEGAL_INSTR_PARAM`) when
  `E/ep > 256`. Measured: Kimi-K3 EP2 (epr 448) `bm64+dw8` and `bm128+dw8` both faulted;
  Qwen3.8 EP2 (epr 256) launched all 43 candidates including every dw8 arm. Now refused by
  `config.static_legal`, because a GPU fault poisons the CUDA context and a sweep's per-arm
  exception handler cannot contain it.
* `WEAVE_REG_PULL_BYTES=3584` is legal for H=7168 (3584 divides the 7168-byte token row) and
  is the fastest arm at decode and mid lengths. Widths 0/512/1024/3584 were each launched
  individually and all passed cos.

## Buffer capacity

All cells above use a 65536-global-token buffer (32768/rank, aligned to 34560). Re-measuring
the decode cells with an 8-token buffer moved the same arm by +0.05%…+2.06%, so absolute
times carry a small buffer-capacity dependence; the ranking, and therefore the regret, is
much more stable. A table is a record of the conditions it was measured under.

## Reproducing

```bash
python -m weave_moe.mega.hwprobe --ep 2 --out hw__sm103_nvidia_b300_148sm_ep2.json \
    --raw hwprobe_ep2_raw.jsonl
python tools/gen_hwmodel_candidates.py --ep 2 --mma fp8xfp4 --kernel-base v2 \
    --l0 hw__sm103_nvidia_b300_148sm_ep2.json \
    --shapes 512,10,8192,2048 896,16,7168,3072 \
    --union-from weave_moe/mega/profiles/hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4__v2.json \
    --params-from weave_moe/mega/profiles/hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4__v2.json \
    --out hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2.json
# group A (builds the table) and group B (held out), one command each
python tests/bench_measured_sweep.py --model qwen3.8-2.4t --num-processes 2 \
    --mma-type fp8xfp4 --pool hwmodel --hwmodel-doc <that doc> --routings judge \
    --buffer-s 65536 --s-list 2,4,8,64,128,512,1024,2048,4096,32768,65536 --rounds 3 \
    --out sweep_qwen38_ep2_groupA.json
python tests/bench_measured_sweep.py --model e896_k16_h7168_i3072 --num-processes 2 \
    --mma-type fp8xfp4 --pool hwmodel --hwmodel-doc <that doc> \
    --routings zipf:0.63,zipf:0.63#2 --buffer-s 65536 --raw-on-cpu \
    --s-list 2,4,8,64,128,512,1024,2048,4096,32768,65536 --rounds 3 \
    --out sweep_kimik3_ep2_both_groups.json
python tools/fit_hwmodel_from_sweep.py --l0 hw__...ep2.json --doc <that doc> \
    --sweep sweep_qwen38_ep2_groupA.json sweep_kimik3_ep2_both_groups.json \
    --routings judge,zipf:0.63 --out <fitted doc> --report fit_ep2_both_models.json
python tools/build_measured_tables.py --sweep-dir <dir> --routings judge,zipf:0.63 \
    --out-dir weave_moe/mega/measured
python tools/sel_report.py --l0 hw__...ep2.json --doc <fitted doc> \
    --sweep sweep_qwen38_ep2_groupB.json sweep_kimik3_ep2_both_groups.json \
    --routings judge@131072,zipf:0.63#2 --measured-dir weave_moe/mega/measured \
    --json report_holdout.json --md report_holdout.md
```
