# Benchmarks and reproduction

Every number in the published performance tables comes from a receipt checked into `results/`
or `data/`, and `scripts/verify_docs_numbers.py` recomputes them. The one exception is the
`WEAVE_COMBINE_MERGE` prototype section below, whose raw measurements are not shipped; it is
labelled as such. This page says what each receipt measures, how to recompute the published
numbers, and what you cannot reproduce from a clean clone.

Verify all quoted numbers at once, on any CPU-only host:

```bash
python scripts/verify_docs_numbers.py
```

## Measurement contract

All launchers in [`baselines/`](../baselines/) and [`ablation/`](../ablation/) hold to one
contract:

- Every rank checks its complete rank-local output against a same-precision reference before
  the first timed iteration. A missing dependency or a missing per-rank receipt is an error,
  never a zero.
- Timing excludes model loading, tokenization, routing generation and graph capture.
- Reported TFLOPS is per GPU, never a cluster aggregate.
- Cross-rank aggregation keeps both the cross-rank median and the slowest-rank median. The
  end-to-end tables below use the slowest rank, because a step finishes when its slowest rank
  finishes.
- Paired comparisons interleave arms in palindromic windows (ABBA / ABCCBA) so drift affects
  both arms equally.

A cell receipt contains `metadata.json` (shape, precision, world size, versions, hashes),
`rank_<r>.json` (correctness receipt and latency samples), `summary.json` (aggregates) and
`command.txt` (exact argv and environment).

## What is shipped, and what is not

| Artifact | Shipped | Notes |
|---|---|---|
| `results/bound_utilization_90cells_3hw.json` | yes | 90 cells, per-system latency and utilization for every cell |
| `results/ablation/*.json` | yes | H20 EP8 and MI308X EP8, 48 cells × 4 arms, per-cell |
| `results/costmodel/h20_ep8/*.json` | yes | H20 EP8 L0 profile, 6 L1 profiles (campaign-final calibration with synthetic `skew` points), 6 reference-grid validation receipts and 6 held-out gate receipts (`val_holdout_*`) |
| [`H20_RESULT.md`](../H20_RESULT.md) + `results/h20_ep8_sharegpt/` | yes | H20 EP8 30-cell token-level ShareGPT report from **one commit, one run** (`sharegpt_30cell.json`, measured on `perf-h20` `7dfa24c`, whose kernel/python code is byte-identical to `ed6d910`). The reference arm is this repository's own SM90 kernel with upstream-style settings, **not** the official DeepGEMM package. `tools/h20_sharegpt_report.py` regenerates every number in the report from that one receipt and the verifier recomputes all of them, including `best` / `% of bound`: here they are same-run quantities (the fastest arm of that cell's own palindromic pool), which the earlier stitched four-round table could not offer. The receipt is a size-budgeted projection — per-arm median latencies, per-arm cosines, the exact arm environments and the whole-cell retest audit are shipped; the raw 10-window samples behind each median and the discarded attempts' arm tables are not (the full receipt's sha256 is in its `shipped_projection` field). The superseded `sgpt_*` / `s16_*` / `sgptlag_*` / `weak_*` rounds stay on the source branch |
| `results/b300_v2_calib/` | yes | SM103 EP4 `fp8xfp4` **v2** recalibration evidence: L0 `hw__sm103_nvidia_b300_148sm_ep4.json` and `summary_{holdout,sharegpt}.json`, which carry the 54 held-out + 25 ShareGPT cells as a per-cell median table (per-variant `us`, cost-model/default speedups, pick, oracle, regret, minimum cosines, `stats_ok`) plus the aggregate rows, recomputed by `tests/verify_b300_v2_evidence.py`. That verifier's internal-name scan reads its comma-separated token list from `WEAVE_FORBIDDEN_PATTERNS` (kept outside the repository) and skips that one check when the variable is unset; every other check always runs. The six bundled `fp8xfp4` profiles are this calibration (`kernel_base=v2`); ShareGPT covers 5/6 models (minimax_m3 has no public per-expert counts at these lengths). The raw per-cell receipts (`v2_holdout_*` / `v2_sharegpt_*`) are **not** shipped: their per-round inputs (expert receive counts `recv_stats_*`, per-rank rows, per-variant env, full per-arm cosine tables) stay on `b300/calib-b300` (sha256 in each summary's `provenance`). `stats_ok` is the committed result of the receive-count comparison, so that one equality cannot be re-derived from a clean clone; every latency, speedup, cosine, regret and aggregate can |
| `results/mega_moe/*.json`, `results/legacy_k_grouped_tail_cuda_b300.json` | yes | Correctness evidence cited by the tests that pin the behaviour: the `fp8xfp4` intermediate-size alignment grids (`tests/test_costmodel_shape_legality.py`, `weave_moe/mega/precision.py`), the EP4 prefill/decode interleave runs before and after the periodic step-advance fix (`tests/test_mega_moe_interleave_ep4.py`), and the 50-case BF16 CUDA k-tail run (`tests/test_legacy_k_grouped_tail.py`) |
| `results/costmodel/knobs_b300/` | yes | SM103 EP4 `fp8xfp4` knob delta summary, README, hold9 + ref24 validation summary (`validation_summary.json`), and `val2_hold9_summary.json` — the 54 holdout cells as a per-cell projection the verifier recomputes from (the raw `val2_*_hold9.json` receipts stay on the calibration branch) |
| `results/costmodel/b300_ep4_fp4/` | yes | SM103 EP4 `fp4xfp4` (6 models) + `bf16` (2 models) holdout/ref validation summary (`metrics_final.json`), EP4/EP8 comparison (`readme_compare.md`), and the 8 per-cell `ho_*.json` holdout receipts |
| `results/costmodel/knobs_amd/` | yes | MI308X EP8 `fp8xfp8` knob delta summary, holdout + ref24 validation reports (`step9_*_report.json`) each carrying a per-cell projection of its 6 models (the raw `step9_{hold,val}_<model>.json` receipts stay on the calibration branch, sha256 recorded), and `knob_surface_summary.json` (verbatim projection of the unshipped raw sweeps' knob deltas and descent cells, with sha256 provenance). Both validation reports record `all_pass: false`; see [the MI308X EP8 section](#mi308x-ep8-cost-model-validation-does-not-pass-the-published-gates) |
| `results/costmodel/knobs_h20/` | partial | H20 EP8 `fp8xfp8` variant manifest, knob delta summary, and compact holdout/ref validation summary (`compact_val_summary.json`). The 6 per-model `val_*_ep8_holdout.json` files whose SHA-256 `knobs_h20_meta.json` records are **not** shipped, so those hashes cannot be re-verified from a clean clone |
| `results/gcmoe_same_precision_ep4.json` | yes | Matched-precision paired comparison |
| [`results/ep16_mi308x_v70_16gpu_champion.json`](../results/ep16_mi308x_v70_16gpu_champion.json) | yes | EP16 30-cell sweep and 6-model race for the `v70` champion build. Its arm labels have no shipped mapping to kernel configurations; see [the EP16 provenance section](#mi308x-ep16-the-30-published-cells-are-a-per-cell-best-of-across-three-kernel-builds) |
| [`results/mi308x_ep16_weave_best_30cells.csv`](../results/mi308x_ep16_weave_best_30cells.csv) | yes | MI308X EP16 30-cell four-arm table (CSV). **This is the source of the published 90-cell MI308X row**, and its `source_ver` column is mixed: 18 cells `v70`, 11 `v30`, 1 `v31`. See [the EP16 provenance section](#mi308x-ep16-the-30-published-cells-are-a-per-cell-best-of-across-three-kernel-builds) |
| [`results/mi308x_ep8_amd_merge_36cells.json`](../results/mi308x_ep8_amd_merge_36cells.json) | yes | MI308X EP8 unified comm/combine: 3-way baseline, component ablation, 36-cell gold parity and live AITER arms. All latency data is shipped; parts of its `build_and_isa_audit` / `source_commits` block cite artifacts that are **not** in this repository — see [the EP8 merge provenance note](#mi308x-ep8-merge-receipt-audit-references-that-a-clean-clone-cannot-resolve) |
| `results/mi308x_ep8_8gpu_r2x_ab_live.json` | yes | MI308X EP8 8-GPU R2X GEMM A/B, 42 cells, ISA audit and per-cell correctness cosines |
| `results/mi308x_ep8_1gpu_compute_vs_aiter.json` | yes | MI308X single-GPU compute-only comparison against AITER, 24 cells |
| `results/h20_table4_48cells_ablation_and_costmodel.json` | yes | H20 EP8 48-cell ablation and cost-model rows |
| `data/routing/**` | yes | Routing statistics and histograms, including EPLB |
| Upstream per-baseline CSVs and routing tensors (`paper_data/`) | **no** | 11 of the 12 entries in the ledger's `sources` list point here |
| `WEAVE_COMBINE_MERGE` prototype measurements | **no** | Evaluated and not merged; the knob is not in `weave_moe`. Latencies, traffic ratios and barrier attribution quoted below cannot be recomputed from a clean clone |

The 90-cell ledger is self-contained: it stores every system's latency per cell, so the
published speedup and utilization numbers recompute without the upstream files. The upstream
files are only needed to regenerate the ledger from raw measurements.

## End-to-end latency: 90 cells

3 hardware platforms × 6 MoE models × 5 global token counts `S ∈ {16, 128, 1024, 8192, 16384}`,
real ShareGPT routing. Receipt:
[`results/bound_utilization_90cells_3hw.json`](../results/bound_utilization_90cells_3hw.json).

**Precisions are not uniform across systems.** Read this table together with the precision
column; a speedup between different numeric formats is not a same-precision result.

| Platform | System | Precision | Role |
|---|---|---|---|
| SM103 (148-SM), EP8 | Weave | **NVFP4 × NVFP4** | `ours_nvfp4_geo_table_us` |
| SM103 (148-SM), EP8 | DeepGEMM-MegaMoE | **FP8 × FP4** | official arm, `--precision fp8xfp4` (the runner default) |
| SM103 (148-SM), EP8 | FlashInfer, SGLang, mKernel, FlashMoE, NanoFlow | not recorded in the shipped receipt | see caveat below |
| H20 (SM90), EP8 | Weave, DeepGEMM-MegaMoE, FlashInfer | FP8 × FP8 | SM90 native FP8 MegaMoE |
| MI308X (CDNA3), 2-node EP16 | Weave, AITER-1stage, vLLM | FP8 × FP8 | vLLM arm is RCCL + 2-stage CK |

Caveat: the shipped ledger records which column each latency was taken from, but does not
record a numeric format for FlashInfer, SGLang, mKernel, FlashMoE or NanoFlow on SM103. Those
columns are reported as measured, without a precision claim. The matched-precision comparison
is the GC-MoE table below.

Speedup is against the fastest baseline in the same cell. Utilization is Weave's bound-resource
utilization, defined in the next section.

| Platform | Cells | Speedup geomean | Speedup peak | Util. geomean | Util. peak | Cells where Weave is fastest |
|---|---:|---:|---:|---:|---:|---:|
| SM103 (148-SM), EP8 | 30 | 1.219× | 1.97× | 32.5% | 64.4% | 30 / 30 |
| H20 (SM90), EP8 | 30 | 1.212× | 1.61× | 53.6% | 85.5% | 30 / 30 |
| MI308X (CDNA3), 2-node EP16 | 30 | 1.875× | 2.87× | 16.1% | 81.5% | 30 / 30 |

AITER-1stage is excluded on MiniMax-M3: AITER 0.1.11 one-stage ASM fails FP64 verification
there, so that cell compares against vLLM only.

### MI308X EP16: the 30 published cells are a per-cell best-of across three kernel builds

The MI308X row above is **not a single-build result**. This was not stated anywhere before; the
numbers themselves are unchanged and still reproduce exactly from the shipped receipts.

What the receipts record, all recomputable from a clean clone:

- The ledger's MI308X `Weave` column is taken from
  [`results/mi308x_ep16_weave_best_30cells.csv`](../results/mi308x_ep16_weave_best_30cells.csv)
  (`latency_selection.MI308X`). All **30 / 30** ledger latencies equal that CSV's `weave_us`
  exactly, and the ledger's `sources` entry for the CSV matches its SHA-256.
- That CSV carries a `source_ver` column, and it is **not uniform**: **18** cells are labelled
  `v70`, **11** are `v30` and **1** is `v31`. So **12 of the 30** published cells were measured on
  an older kernel than the champion receipt
  [`results/ep16_mi308x_v70_16gpu_champion.json`](../results/ep16_mi308x_v70_16gpu_champion.json).
- For each of those 12 cells the CSV value equals the champion receipt's `weave_v33_old_us`, not
  its `weave_v70_us`. In **all 12** the champion `v70` kernel is the *slower* of the two:
  the receipt's own `gain_v70_vs_v33_pct` for those cells runs from **−40.31 %** to **−4.15 %**.
  The published table therefore keeps the older, faster number in exactly the cells where the
  champion lost. That is what `weave_best` in the filename means, and it is a per-cell selection
  across builds, not a property of one build.
- One row labelled `source_ver=v70` matches neither receipt value:
  `qwen35_35b_S8192_EP16` has `weave_us = 871.88`, while the champion receipt records
  `weave_v70_us = 1004.32` and its five arms for that cell are
  `1004.32 / 1019.64 / 2169.521 / 1157.52 / 1061.48`. No shipped receipt explains the 871.88.
- The champion receipt's `speedup_vs_fastest_baseline` is
  `min(aiter_1stage_us, vllm_2stage_us) / weave_v70_us` in **30 / 30** cells. It deliberately
  excludes the `rccl_aiter_same_run_us` column, which is *faster* than both official arms in
  **10 / 30** cells. Against that column the same cell would read lower — e.g. `qwen38max:16`
  is recorded as **1.245×** but is **1.092×** against `rccl_aiter_same_run_us`. `aiter_1stage_us`
  is `null` in 5 cells (the MiniMax-M3 exclusion above), where only vLLM remains.
- The arm labels in that receipt (`v70_champ_4_4`, `v70_bm64_fixed`, `v70_bm32_fixed`,
  `v70_cu_0_8`, `v70_cu_8_0`, `k16_dedup_0`) are the measurement harness's variant names. The
  repository ships **no mapping** from those labels to kernel configurations, and no `v70`,
  `v33`, `v30` or `v31` source file exists in the tree. The arm-level EP16 numbers can be read
  but cannot be re-derived or re-run from a clean clone.

Read the MI308X EP16 speedup as "best measured Weave build per cell, against the fastest official
arm recorded for that cell", not as "one Weave build is 1.875× faster". The single-node
MI308X **EP8** ablation below *is* a single unified 14-knob build, and it is slower than the
official baseline overall (0.977×).

### MI308X EP8 merge receipt: audit references that a clean clone cannot resolve

[`results/mi308x_ep8_amd_merge_36cells.json`](../results/mi308x_ep8_amd_merge_36cells.json) ships
all of its measurement data (3-way baseline, component ablation, 36-cell gold parity, live AITER
arms). Its `build_and_isa_audit` and `source_commits` blocks, however, cite evidence that is not in
this repository. Recorded values are left untouched; this is what does and does not resolve today:

- `host_regression_tests` names 5 files. **3 exist** in `tests/`; `test_ep16_v62_champion.py`
  ("53/53 PASS") and `test_ep16_v70_champion.py` ("23/23 PASS") **are not shipped**, so those 76
  claimed passing checks cannot be re-run. The aggregate `pytest_ep16_and_costmodel: "57/57 PASS"`
  records no file list either.
- Of the 3 that exist, 2 reproduce their recorded counts exactly on this tree:
  `check_kernel_policy_wiring.py` **9/9** and `test_cleanup_contracts.py` **5 passed**.
  `test_amd_build_knob_dry_run.py` now reports **56/56**, not the recorded **61/61** — the file has
  changed since the receipt was taken. That current count is what the `cpu-tests` CI lane runs and
  gates on (`python tests/test_amd_build_knob_dry_run.py`); it is the one figure in this note that
  `verify_docs_numbers.py` does not recompute, because counting it means executing the script.
- `source_commits` names 4 commits. `7c1addb` and `082d03f` resolve in this repository;
  `b0cbd99` (`amd_comm_branch`) and `cbc3d9d` (`merged_code_commit`) **are not objects here**.
- `modified_files` uses the pre-rename layout `deep_gemm/include/deep_gemm/impls/amd/...`, which
  does not exist in the shipped tree. The corresponding shipped files are
  `weave_moe/include/deep_gemm/impls/amd/ep8/megamoe_amd_ep8.hip` and
  `weave_moe/include/deep_gemm/impls/amd/ep8/include/weave_comm_4wave.hpp`
  (the receipt writes the second as `ep8/v20_include/...`).
- `removed_switches` checks out: all **5** `WEAVE_COMM_*` names are absent from `weave_moe/` and
  `csrc/`. `deleted_unused_functions` is scoped to the merged EP8 unit: **16 of the 17** names
  still occur in the sibling EP16 / legacy AMD copies (`impls/amd/megamoe_amd.hip`,
  `impls/amd/include/weave_comm_4wave.hpp`, `impls/amd/ep16/dual_cta/kernel/`), and one of
  those, `weave_comm_wait_ge_lane0`, also occurs in
  `impls/amd/ep8/include/direct_gather_and_greedy_tiles.hpp`. Only `v1988_copy_bucket_only_turbo`
  is gone from the whole tree.

The latency and ISA-audit numbers in this receipt are still shipped and still recompute; what
cannot be reproduced from a clean clone is the host-side test evidence and the two branch commits.

## Bound-resource utilization

```
util_pct[system] = 100 · T_bound_us / measured_latency_us[system]
T_bound_us       = max over ranks of max(T_compute_us, T_memory_us, T_interconnect_us)
```

One bound function for all three platforms:
[`scripts/weave_bound.py`](../scripts/weave_bound.py). It uses **theoretical peaks only** —
vendor datasheet values, or units × max clock × per-clock rate. No measured ceilings enter this
metric. (The cost model uses measured ceilings instead; see [cost-model.md](cost-model.md).)

- `T_compute_us = p[r] · 6 · H · I / F_peak`
- `T_memory_us = t[r] · 3 · H · I · w_bytes / B_hbm`, counting only expert weights actually
  touched on that rank.
- Interconnect counts only rows that leave the GPU: one dispatch row and one combine row per
  `(token, destination rank)`, which is the minimum any implementation must move. Per direction
  it takes `max(tx, rx)`. NVSwitch platforms use one per-GPU port; MI308X bounds the busiest
  xGMI GPU-pair link and the pooled node NICs separately.

| Platform | Compute peak | HBM | Interconnect |
|---|---|---|---|
| SM103 | 148 SM × 2032 MHz, NVFP4 | 8 TB/s | NVLink 900 GB/s per direction |
| H20 | 296 TFLOPS FP8 dense | 4.0 TB/s | NVLink4 450 GB/s per direction |
| MI308X | 80 CU × 1850 MHz, FP8 | 5.3 TB/s | 64 GB/s per intra-node xGMI pair; 4 × 400GbE per node inter-node |

The ledger also carries `T_bound_nodedup_us`, which counts every `(token, expert)` pair. That is
**not** a lower bound — an implementation that de-duplicates remote rows can beat it — and it
is kept for reference only.

## Four-arm progressive ablation

The arms progressively disable spatial scheduling (`-S`), temporal role overlap (`-S-T`) and
selective remote-pull deduplication (`-S-T-C`).

| Arm | Spatial | Temporal overlap | Selective dedup |
|---|---|---|---|
| `Weave` | on | on | on |
| `-S` | fixed default ratio | on | on |
| `-S-T` | fixed default ratio | off | on |
| `-S-T-C` | fixed default ratio | off | off |

Receipts, re-measured on the unified 14-knob codebase, 48 cells each (6 models × 8 per-rank
`S ∈ {32, 128, 1024, 2048, 4096, 8192, 16384, 20000}`), real ShareGPT true-prefix routes:

- [`results/ablation/h20_ep8_48cells_progressive_ablation.json`](../results/ablation/h20_ep8_48cells_progressive_ablation.json)
- [`results/ablation/mi308x_ep8_48cells_progressive_ablation.json`](../results/ablation/mi308x_ep8_48cells_progressive_ablation.json)

Geometric-mean speedup over each platform's official baseline, recomputed from the per-cell
rows:

| Platform | Cells | `Weave` | `-S` | `-S-T` | `-S-T-C` |
|---|---:|---:|---:|---:|---:|
| H20 EP8 | 48 | 1.091 | 1.036 | 1.022 | 1.059 |
| H20 EP8, `S ≤ 128` | 12 | 1.194 | 1.111 | 1.102 | 1.105 |
| MI308X EP8 (single node) | 48 | 0.977 | 0.930 | 0.877 | 0.828 |
| MI308X EP8, `S ≤ 128` | 12 | 1.768 | 1.501 | 1.387 | 1.348 |

Read these honestly:

- On single-node MI308X EP8 the unified build is **slower than the official baseline overall**
  (0.977×). Its advantage is concentrated at small batch: 1.768× at `S ≤ 128`. Single-node EP8
  runs over intra-node xGMI with no inter-node RDMA bottleneck, which removes much of the
  overlap opportunity Weave exploits. The 90-cell table above uses **2-node EP16**, a different
  configuration.
- On H20, `-S-T-C` (1.059) beats `-S-T` (1.022) on the full grid: at medium and large batch,
  disabling deduplication avoids intra-node dedup metadata overhead. The four arms are not
  monotonic on H20. They are monotonic on MI308X EP8 in every bucket.

Run the arms yourself:

```bash
python ablation/run_progressive_ablation.py --backend h20    --presets 0,1,2,3 --dry-run
python ablation/run_progressive_ablation.py --backend mi308x --presets 0,1,2,3 --dry-run
python ablation/run_progressive_ablation.py --backend sm103  --presets 0,1,2,3 --dry-run
```

Each arm uses an isolated `WEAVE_JIT_CACHE_DIR`. `--dry-run` prints the plan without a GPU.

## Matched-precision comparison (GC-MoE, EP4)

This is the comparison where both sides run the same numeric format, `num_shared_experts = 0`,
5-round palindromic ABBA/ABCCBA, CUDA Graph replay, 256 MiB L2 flush. Receipt:
[`results/gcmoe_same_precision_ep4.json`](../results/gcmoe_same_precision_ep4.json). The SM90
native-FP8 weight patch is bundled at
[`baselines/patches/gc_moe_sm90_native_fp8.patch`](../baselines/patches/gc_moe_sm90_native_fp8.patch).

| Platform | Precision | Workload | Speedup of Weave's best arm over GC-MoE |
|---|---|---|---:|
| H20 | FP8 × FP8 | Qwen3.8-Max, `S_rank=32` | 1.059× |
| H20 | FP8 × FP8 | Qwen3.8-Max, `S_rank=128` | 1.102× |
| H20 | FP8 × FP8 | Qwen3.8-Max, `S_rank=256` | 1.679× |
| H20 | FP8 × FP8 | Qwen3.8-Max, `S_rank=1024` | 2.276× |
| SM103 | FP8 × MXFP4 | Qwen3.8-Max, `S_rank=1024` | 1.055× |
| SM103 | FP8 × MXFP4 | `416E`, `S_rank=1024` | 1.042× |

The workload labels are the receipt's `model` field. `Qwen3.8-Max` is `E=512, K=10, H=8192,
I=2048`; `416E` is a shape label, not a product name — `E=416, K=6, H=5120, I=2304`.

Two caveats the receipt makes explicit. First, these are Weave's **best measured arm**, not
necessarily the arm the runtime selector picks. Second, the same receipt contains smaller-batch
SM103 cells where Weave is slower than GC-MoE (`S_rank=128`: 0.947× and 0.927×; `S_rank=256`:
0.957× and 0.934×). The table above is the large-batch subset, not the whole sweep.

## EPLB compatibility

Weave composes with expert-parallel load balancing. What is shipped is **routing statistics**,
not end-to-end latency: [`data/routing/ep8_eplb/`](../data/routing/ep8_eplb/).

Across the 22 workloads in
[`eplb/summary.json`](../data/routing/ep8_eplb/eplb/summary.json) (6 models × ShareGPT, plus
COIG / Dolly / MetaMath variants, 32 redundant experts), the mean per-workload rank imbalance
(`max routes / mean routes` across the 8 ranks):

| | Mean rank imbalance |
|---|---:|
| Original placement | 1.361 |
| With EPLB, 32 redundant experts | 1.001 |

`eplb/redundancy_sweep.json` sweeps +0 / +8 / +16 / +32 / +64 redundant experts. No end-to-end
latency receipt for EPLB is shipped, so this repository makes no EPLB speedup claim.

## Evaluated and not merged: NVFP4 local combine pre-reduction (`WEAVE_COMBINE_MERGE`)

> **No receipt is shipped for this section.** `WEAVE_COMBINE_MERGE` was a prototype that was
> never merged, so neither the knob nor its measurement files are in this repository. The
> numbers below are recorded from that evaluation for the design rationale only; they are not
> reproducible from a clean clone and `scripts/verify_docs_numbers.py` does not check them.
> Every other table on this page is backed by a shipped receipt.

We evaluated local sender-side BF16 pre-reduction before NVLink combine scatter for NVFP4 on
SM103 (`B300`, `WEAVE_COMBINE_MERGE=1`): when a token hits multiple experts on the same remote
rank, contributors pre-reduce into a local scratch buffer and send one merged row instead of
one per hit. Correctness passed on all six model shapes (`cos >= 0.999993` vs FP32 reference),
and NVLink combine row traffic dropped to `0.199x` (EP2 `qwen3.8-2.4t` S=16384: 41071 → 8187
rows/rank) and `0.378x` (EP4 `qwen3.8-2.4t` S=16384: 30666 → 11587 rows/rank), matching the
analytic traffic prediction.

However, **every single measured cell was slower** (+24% to +172% across all 10 measured EP2
and EP4 cells; CUDA-graph replay with L2 flush, palindromic windows):

- EP2 `qwen3.8-2.4t`: S=1024 +24% (1149.3 → 1427.1 µs), S=4096 +94% (1337.8 → 2602.0 µs),
  S=8192 +132% (1624.0 → 3765.1 µs), S=16384 +148% (2735.9 → 6798.1 µs);
- EP4 `qwen3.8-2.4t`: S=16384 +172% (1493.5 → 4062.3 µs);
- EP2 S=1024 across the other five models: +26% to +73% slower (`minimax-m3` +26%,
  `dskv4-flash` +31%, `qwen3.5-397b` +46%, `qwen3.5-122b` +64%, `qwen3.5-35b` +73%).

Overhead attribution on EP2 `qwen3.8-2.4t` S=16384 showed that `atom.acq_rel.gpu` barriers at
NVFP4's `BLOCK_N = 128` subtile granularity (64 rendezvous per H=8192 row) accounted for ~1330 µs,
and **even with all arrival barriers removed in an unsafe diagnostic probe, `merge=1` remained
+96% slower** (2785.6 → 5466.6 µs) due to 168M `bf16x2` global reduction ops per rank,
dependent leader read-back, and a 268 MB scratch buffer spilling L2. Because the NVLink combine
saving is smaller than the local pre-reduce cost at 128-column task granularity, this prototype
is **not merged** into `weave_moe`.

## Runtime vs offline selection on the holdout grids

The holdout metrics quoted in [README](../README.md) and
[TUNABLE_PARAMETERS.md](TUNABLE_PARAMETERS.md) score the arm the **offline** cost model picks
on a cell's own routing. The runtime selects on step `n - WEAVE_COSTMODEL_LAG` (default `1`),
so it can pick a different arm. Both receipts record the comparison per cell
(`cells[].runtime`); recomputed from the shipped files:

| Grid | Cells | `source == "costmodel"` | Launched config differs from offline pick | `runtime_check_failures` (config **or** predicted cost) | Config equals offline pick once the lag is invalidated | Launched arm measurably slower |
|---|---:|---:|---:|---:|---:|---:|
| SM103 EP4 `fp8xfp4` hold9 (`results/costmodel/knobs_b300/val2_hold9_summary.json`) | 54 | 54 / 54 | 0 | 0 | 54 / 54 | 0 |
| SM103 EP4 `fp4xfp4` + `bf16` holdout (`results/costmodel/b300_ep4_fp4/ho_*.json`) | 72 | 72 / 72 | 13 | 46 | 72 / 72 | 11 |

The two counts differ because the receipt's `ok` flag also requires `predicted_us` to match
exactly. Of the 46 flagged `fp4xfp4`/`bf16` cells, 13 launch a different variant/env and 33
launch the same variant with a different predicted cost. Per-set `runtime_check_failures` is
5, 4, 9, 4, 6, 6, 4, 8, and `metrics_final.json` reports `runtime_wiring_ok: false` for all
8 sets.

The disagreement is the lag window, not a wiring fault: in **72 of 72** cells
`runtime.invalidated_variant == runtime.expected_variant`, i.e. re-selecting on the current
step's exact features reproduces the offline pick every time, and `source_ok` is true in all
72. In 11 of the 72 cells the arm the runtime actually launched has a higher measured median
than the offline pick's arm, so the published offline geomean is not a guarantee about the
launched arm on those cells.

Recompute:

```bash
python scripts/verify_docs_numbers.py     # offline holdout metrics and the pass/fail criteria
```

## SM103 EP4 quantized modes: the reference grid is weaker than the holdout grid

[README](../README.md) quotes "8/8 holdout sets pass". That is true for the three gates
geomean ≤ 1.02, max regret ≤ 5% and not slower than `compiled_default` on the **holdout** grid
(9 cells per set). The same receipts also carry a 24-cell **reference** grid per set, and it is
not equivalent. Recomputed from `results/costmodel/b300_ep4_fp4/metrics_final.json`
(`holdout` and `reference` sections, 8 sets each):

| Grid | Cells | Sets passing all three gates | Sets with min per-cell Spearman < 0.8 | `runtime_check_failures` total |
|---|---:|---:|---:|---:|
| holdout (9 cells/set) | 72 | **8 / 8** | 3 / 8 | 46 |
| reference (24 cells/set) | 192 | **6 / 8** | 6 / 8 | 145 |

The two reference sets that fail the three gates:

| Set | geomean selected/oracle | max regret | geomean vs `compiled_default` |
|---|---:|---:|---:|
| `minimax-m3_fp4` | 1.00928 | **7.117%** (> 5%) | **1.00066** (slower) |
| `dskv4-flash_fp4` | 1.00614 | 4.815% | **1.00169** (slower) |

So on the reference grid those two selections are marginally slower than the compiled default
on geomean (0.07% and 0.17%), which the holdout grid does not show. The Spearman gate used for
MI308X below is also not met by 3 of 8 holdout sets and 6 of 8 reference sets; the lowest
reference value is 0.1636 (`dskv4-flash_fp4`). `bad_accuracy`, `skipped_arms`, `mismatches` and
`exact_feat_leakage` are 0 in all 16 sections, so this is a model-quality result, not a
measurement-integrity problem.

The holdout claim in the README is therefore accurate but narrow: it is the disjoint
`S ∈ {2048, 6144, 12288} × zipf{0.7, 1.2, 2.0}` grid, three gates, offline scoring. It is not a
claim that these profiles meet every gate on every grid.

## MI308X EP8 cost-model validation does not pass the published gates

The bundled MI308X EP8 `fp8xfp8` profiles are shipped and are discovered automatically, but
their validation receipts record a **failure**, and it is reported here rather than left in
the JSON. Source: `results/costmodel/knobs_amd/step9_hold_report.json` and
`step9_val_report.json` (`all_pass: false` in both; 6 models each).

| Grid | Cells | Per-model geomean selected/oracle | Max single-cell regret | Min per-cell Spearman | Cells slower than `compiled_default` | `all_pass` |
|---|---:|---|---:|---:|---:|---|
| holdout 9 (`step9_hold_report.json`) | 54 | 1.00661 – 1.01732 | 9.35% | 0.2727 | 0 | **false** |
| reference 24 (`step9_val_report.json`) | 144 | 1.01021 – 1.03284 | 17.69% | -0.3455 | 2 | **false** |

Which gates fail, counted over the 6 models:

| Gate | holdout 9 | reference 24 |
|---|---:|---:|
| `geomean_le_1_02` | 0 fail | 3 fail |
| `max_regret_le_5pct` | 3 fail | 6 fail |
| `not_slower_than_compiled_default` | 0 fail | 0 fail |
| `spearman_min_ge_0_8` | 6 fail | 6 fail |
| `variant_metrics` | 3 fail | 5 fail |

So the bottom line holds — no model is slower than `compiled_default` on geomean, and on the
holdout grid every model is within 2% of the measured oracle — but the model's *ranking* of
variants is not reliable on this platform: Spearman correlation between predicted and measured
order is below 0.8 on every model in both grids and is negative on one reference cell
(`qwen3.5-35b`, -0.3455). Single-cell regret reaches 9.35% on holdout and 17.69% on reference,
against the 5% gate. `integrity_pass` is true for all 12 reports: no device errors, no skipped
arms, no missing cells.

These profiles are still shipped because they are the measured candidate set for the platform
and never select a configuration slower than the compiled default on geomean. Treat MI308X EP8
automatic selection as **not yet meeting the accuracy bar** the NVIDIA grids meet, and
re-calibrate on your own device if ranking quality matters for your workload.

## Figures

| Figure | Script | Reproduces from a clean clone |
|---|---|---|
| `weave_eval_3hw_speedup.png` | `scripts/render_fig7_eval_speedup_3hw.py` | needs matplotlib + Arial |
| `weave_bound_utilization_3hw.png` | `scripts/render_fig7_bound_utilization_3hw.py` | needs matplotlib + Arial; only `--rebuild` additionally needs upstream `paper_data/` |
| `weaveprofiler_*_timeline.png` | `ablation/render_weaveprofiler_moe_timeline.py` | needs a fresh profiler capture |

Both figure scripts assert that the **Arial** font is installed and fail immediately otherwise.
On a host without Arial, install it or the render aborts with `AssertionError: Arial font
required`.

Both render from the shipped ledger by default and need no external path. Only the
utilization script's `--rebuild` mode regenerates the ledger from the upstream measurement
directory, which is not shipped; point it at your own copy with `WEAVE_PAPER_DATA_DIR`:

```bash
python scripts/render_fig7_eval_speedup_3hw.py                    # reads the shipped ledger
python scripts/render_fig7_bound_utilization_3hw.py               # reads the shipped ledger
WEAVE_PAPER_DATA_DIR=/path/to/paper_data \
    python scripts/render_fig7_bound_utilization_3hw.py --rebuild  # regenerates the ledger
```

## WeaveProfiler timelines

Capture paired cycle-accurate software traces and hardware counters in one execution:

```bash
# NVIDIA: nsys GPU metrics at 200 kHz plus WeaveProfiler
WEAVE_PROFILER_LEVEL=2 nsys profile --trace=cuda,nvtx,osrt --gpu-metrics-devices=all \
    -o results/profiler/run python tests/bench_b300_ep8.py

# AMD: rocprofiler-sdk PMC plus WeaveProfiler
WEAVE_PROFILER_LEVEL=2 rocprofv3 --hip-trace --kernel-trace \
    -o results/profiler/run -- python tests/bench_mi308x_ep8_ep16.py --ep 16

# Render the 4-panel figure
python ablation/capture_weaveprofiler_timeline.py \
    --trace results/profiler/run.sw_hw.perfetto.json.gz --out-png results/profiler/run.png
```

On MI308X, Panel A reports Matrix Core pipe duty in the cycle domain,
`100 · dSQ_VALU_MFMA_BUSY_CYCLES / (80 · dGRBM_GUI_ACTIVE)`, so a static datasheet denominator
does not distort the result under dynamic clocks. Inter-node RDMA NIC counters are omitted
rather than zero-filled when GPU-initiated rings bypass the host NIC path.

## Baseline installation

```bash
bash baselines/install_baselines.sh nvidia   # SM103 or H20 host
bash baselines/install_baselines.sh amd      # MI308X host
```

`weave-moe` (`weave_moe` / `weave_moe._C`) is isolated from upstream `deep_gemm`
(`~/.cache/weave_moe/jit`, `WEAVE_*` prefix, and Linux `-Wl,-Bsymbolic` + version script on
`weave_moe._C`), so it can coexist in the same Python environment as upstream DeepGEMM or
SGLang. See [`baselines/README.md`](../baselines/README.md) for per-platform arms and runners,
and [SGLANG_INTEGRATION.md](SGLANG_INTEGRATION.md) for coexistence details.
