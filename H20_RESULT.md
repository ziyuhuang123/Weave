# H20 (8x, EP8) - 30-cell token-level ShareGPT, one commit, one run

- commit: **`7dfa24cf85aefbbeaf11a6edb6af5cb2314a55bd`**
- kernel/python code built from: **`ed6d910e297cb7e0cacbc381766d4ce2c734b35b`** (byte-identical; see provenance below)
- measured: **2026-12-03T19:38:31Z .. 2026-12-04T03:07:29Z** (UTC, first/last cell completion), file written 2026-12-04T03:20:44Z
- device: **h20** (NVIDIA H20), 8 GPUs, EP8, fp8xfp8
- build: clean develop.sh rebuild of the recorded commit in a fresh directory; JIT cache, TORCH_EXTENSIONS_DIR and HOME created empty for this run
- extension sha256: `1a15bbd591444802599e2725a2a77759a26955b31eb502a70ee9e08068bf252d`
- toolchain: torch 2.12.1, CUDA 13.3, Cuda compilation tools, release 13.3, V13.3.73
- routing: token-level ShareGPT, one fixed file sliced to S tokens per cell (sha256 `12422dbbbb4ca72b6b7ea5b08ee4551891983d9a6077be1f8a091ee4f6de8401`), buffer S=16384, seed 42
- timing: palindromic A B C .. C B A per round over all arms of the cell, same 8 GPUs; slowest rank per window (all-reduce MAX), median of the 10 windows per arm; per cell: min(5, max(2, 8000/us)) launches per window, from a probe of the baseline arm; 5 rounds
- code edited during the run: **False**

## Baseline definition

The 'baseline' arm is THIS repository's own SM90 MegaMoE kernel with the weave knob spec disabled (WEAVE_FORCE_OFFICIAL=1, autotune and cost model off), i.e. the kernel running with official-style parameters in process. It is NOT a binary of the upstream DeepGEMM release. Every speedup in this file is a same-run ratio against that arm.

## Provenance

The extension was built from a pristine checkout of ed6d910 (608/608 tracked files sha256-verified). The measured commit additionally refreshes results/costmodel/h20_ep8 to the campaign's final calibration: the profiles committed at ed6d910 were created 2026-12-02T06:15..06:23Z, before the skew calibration points and before the taskq_lag default change, and selected a different variant in all 30 cells. git diff ed6d910..HEAD over csrc, deep_gemm, tests, scripts and setup.py is empty, so the measured kernel and python code are byte-identical to ed6d910.

All 30 cells were measured by one background driver against one clean build of the recorded commit, with no code edit and no rebuild in between. The driver was restarted several times for host-side reasons only: (a) the shared H20 host was continuously used by other sessions, so the queueing policy was tuned (wait for a quiet host, then take the shared GPU lock, re-confirm the 8 GPUs are idle, measure one cell under a 950 s bound so a lock hold stays under 20 min); (b) an external system-temp space cleanup deleted the run's temporary directory and every kernel.cubin in the JIT cache, after which the run tree was moved out of the system temp area and the incomplete cache entries were pruned so they recompiled from the same sources with the same compiler. Cells whose kept attempt still showed interference were deleted and re-measured as a whole until clean. Every cell records its own completion time, its per-attempt audit and the foreign processes it saw.

## Shipped projection

Shipped projection of the single-run receipt. Kept losslessly: every per-cell published scalar, the per-arm median latencies (all_us), the per-arm cosines (cos_mode + cos_other), the arm pool and its exact environment (env_tokens / env_legend / arm_env_base / arm_pools / cells[].arm_env), the excluded arms and the whole-cell retest audit (attempts). Dropped to meet the repository's per-file size budget: cells[].windows (the 10 raw per-window samples behind each median; all_us is their median rounded to 2 decimals, max deviation 0.005 us) and attempts[].all_us (the per-arm medians of the discarded attempts). The full receipt stays on branch perf-h20 (commit 336dcdb, sha256 363e372440fd5b93e5d4482eb306cd2e35d986f0fe51f3a7ae091f0d898461bb); nothing else was altered.

## Arms

- **baseline**: WEAVE_FORCE_OFFICIAL=1 (official-style parameters, this repo's SM90 kernel)
- **weave_default**: host shape fallback, WEAVE_SCATTER_OWNER=comm_only, WEAVE_SCATTER_STAGING=smem
- **weave_costmodel**: config chosen by deep_gemm.mega.costmodel from the committed op/hw profiles
- **weave_best**: fastest measured arm of the search pool recorded in arm_env per cell

`best` is the fastest arm of the search pool actually measured in that cell's own
palindromic set (the pool per cell is recorded in `cells[].arm_env`), so every ratio
below is a same-run ratio against the baseline arm measured on the same 8 GPUs.

## 30 cells

| model | S | baseline us | default us | costmodel us | best us | x default | x costmodel | x best | % of bound | best arm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen3.5-35b | 16 | 56.0 | 54.5 | 54.8 | 50.1 | 1.029 | 1.023 | **1.119** | 15.7% | h16x64+comm+dw8 |
| qwen3.5-35b | 128 | 86.7 | 76.8 | 76.3 | 71.7 | 1.129 | 1.136 | **1.208** | 26.3% | h16x64+comm+dw8 |
| qwen3.5-35b | 1024 | 148.8 | 146.0 | 135.8 | 130.6 | 1.019 | 1.095 | **1.139** | 25.7% | h64+lag24 |
| qwen3.5-35b | 8192 | 449.0 | 372.9 | 375.7 | 368.3 | 1.204 | 1.195 | **1.219** | 56.9% | h64+comm+lag16+r0 |
| qwen3.5-35b | 16384 | 819.6 | 679.2 | 685.0 | 679.2 | 1.207 | 1.196 | **1.207** | 63.0% | weave_default |
| qwen3.5-122b | 16 | 90.4 | 88.0 | 83.2 | 78.9 | 1.027 | 1.086 | **1.146** | 38.9% | h16x64+comm+dw8 |
| qwen3.5-122b | 128 | 155.3 | 133.5 | 134.6 | 126.3 | 1.164 | 1.154 | **1.230** | 50.5% | h32 |
| qwen3.5-122b | 1024 | 280.4 | 229.4 | 226.0 | 226.0 | 1.223 | 1.241 | **1.241** | 38.4% | weave_costmodel |
| qwen3.5-122b | 8192 | 958.2 | 890.1 | 890.4 | 889.9 | 1.077 | 1.076 | **1.077** | 73.7% | h64+comm+r0 |
| qwen3.5-122b | 16384 | 1692.6 | 1598.2 | 1596.9 | 1595.2 | 1.059 | 1.060 | **1.061** | 78.7% | h64+comm+lag8 |
| qwen3.5-397b | 16 | 123.1 | 121.6 | 119.0 | 99.6 | 1.013 | 1.035 | **1.236** | 41.1% | h16x64+comm+dw8 |
| qwen3.5-397b | 128 | 276.7 | 247.9 | 233.2 | 221.7 | 1.116 | 1.186 | **1.248** | 65.3% | h16x64+comm+dw8 |
| qwen3.5-397b | 1024 | 545.1 | 385.3 | 385.1 | 376.6 | 1.415 | 1.416 | **1.448** | 52.6% | h32x64+comm+dw8 |
| qwen3.5-397b | 8192 | 1516.3 | 1389.1 | 1390.8 | 1388.9 | 1.092 | 1.090 | **1.092** | 72.6% | h64+comm+r0 |
| qwen3.5-397b | 16384 | 2704.1 | 2583.0 | 2583.9 | 2538.8 | 1.047 | 1.046 | **1.065** | 77.2% | h64+comm+lag24 |
| dskv4-flash | 16 | 149.1 | 153.3 | 141.6 | 137.5 | 0.973 | 1.053 | **1.085** | 59.5% | h16x64+comm+dw8 |
| dskv4-flash | 128 | 301.8 | 278.3 | 280.6 | 269.7 | 1.084 | 1.076 | **1.119** | 74.7% | h16x32+comm |
| dskv4-flash | 1024 | 411.2 | 374.4 | 374.3 | 371.8 | 1.098 | 1.099 | **1.106** | 54.2% | h32x64 |
| dskv4-flash | 8192 | 1734.8 | 1636.7 | 1638.5 | 1636.2 | 1.060 | 1.059 | **1.060** | 76.8% | h64+comm+r0 |
| dskv4-flash | 16384 | 3051.6 | 2980.5 | 2980.3 | 2980.3 | 1.024 | 1.024 | **1.024** | 82.1% | weave_costmodel |
| minimax-m3 | 16 | 195.4 | 159.6 | 153.0 | 152.9 | 1.225 | 1.277 | **1.278** | 64.8% | h16 |
| minimax-m3 | 128 | 296.1 | 258.3 | 256.6 | 249.2 | 1.146 | 1.154 | **1.188** | 73.9% | h16 |
| minimax-m3 | 1024 | 662.9 | 519.5 | 515.5 | 507.1 | 1.276 | 1.286 | **1.307** | 60.3% | h64+comm+lag8 |
| minimax-m3 | 8192 | 2934.8 | 2823.6 | 2824.3 | 2823.6 | 1.039 | 1.039 | **1.039** | 84.9% | weave_default |
| minimax-m3 | 16384 | 5521.4 | 5432.5 | 5425.7 | 5422.7 | 1.016 | 1.018 | **1.018** | 87.8% | h64+comm+lag2 |
| qwen3.8-2.4t | 16 | 323.0 | 289.7 | 298.8 | 285.8 | 1.115 | 1.081 | **1.130** | 70.5% | h16x32+comm |
| qwen3.8-2.4t | 128 | 708.4 | 641.5 | 639.9 | 622.3 | 1.104 | 1.107 | **1.138** | 80.9% | h16x32+comm |
| qwen3.8-2.4t | 1024 | 1674.5 | 1160.4 | 1158.6 | 1156.9 | 1.443 | 1.445 | **1.447** | 65.3% | h32x64+comm+d66 |
| qwen3.8-2.4t | 8192 | 5548.7 | 5082.5 | 5077.1 | 5069.5 | 1.092 | 1.093 | **1.095** | 80.5% | h64+comm+lag16+rp2048 |
| qwen3.8-2.4t | 16384 | 10593.9 | 10093.1 | 10072.0 | 10062.7 | 1.050 | 1.052 | **1.053** | 85.8% | h64+comm+lag16+rp2048 |

`% of bound` = dedup-aware roofline bound / measured best time (`bound_dedup_us`,
resource `memory` etc. per cell in the JSON).

## Summary (n=30)

| arm | geomean | min | max | cells <1.05x | cells slower than baseline |
|---|---:|---:|---:|---:|---:|
| default | **1.1138** | 0.9727 | 1.4431 | 10 | 1 |
| costmodel | **1.1252** | 1.0176 | 1.4453 | 6 | 0 |
| best | **1.1559** | 1.0182 | 1.4475 | 3 | 0 |

## Per model (a total geomean can hide a whole shape class losing)

| model | arm | geomean | min | max | wins >=1.05x | not slower | slower |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen3.5-35b | default | 1.1144 | 1.0188 | 1.2066 | 3/5 | 5/5 | 0/5 |
| qwen3.5-35b | costmodel | 1.1272 | 1.0228 | 1.1965 | 4/5 | 5/5 | 0/5 |
| qwen3.5-35b | best | 1.1778 | 1.1192 | 1.2191 | 5/5 | 5/5 | 0/5 |
| qwen3.5-122b | default | 1.1074 | 1.0267 | 1.2228 | 4/5 | 5/5 | 0/5 |
| qwen3.5-122b | costmodel | 1.1215 | 1.0599 | 1.2411 | 5/5 | 5/5 | 0/5 |
| qwen3.5-122b | best | 1.1486 | 1.0610 | 1.2411 | 5/5 | 5/5 | 0/5 |
| qwen3.5-397b | default | 1.1282 | 1.0128 | 1.4148 | 3/5 | 5/5 | 0/5 |
| qwen3.5-397b | costmodel | 1.1467 | 1.0347 | 1.4158 | 3/5 | 5/5 | 0/5 |
| qwen3.5-397b | best | 1.2103 | 1.0651 | 1.4475 | 5/5 | 5/5 | 0/5 |
| dskv4-flash | default | 1.0468 | 0.9727 | 1.0983 | 3/5 | 4/5 | 1/5 |
| dskv4-flash | costmodel | 1.0617 | 1.0239 | 1.0986 | 4/5 | 5/5 | 0/5 |
| dskv4-flash | best | 1.0782 | 1.0239 | 1.1189 | 4/5 | 5/5 | 0/5 |
| minimax-m3 | default | 1.1361 | 1.0164 | 1.2760 | 3/5 | 5/5 | 0/5 |
| minimax-m3 | costmodel | 1.1491 | 1.0176 | 1.2859 | 3/5 | 5/5 | 0/5 |
| minimax-m3 | best | 1.1600 | 1.0182 | 1.3071 | 3/5 | 5/5 | 0/5 |
| qwen3.8-2.4t | default | 1.1527 | 1.0496 | 1.4431 | 4/5 | 5/5 | 0/5 |
| qwen3.8-2.4t | costmodel | 1.1473 | 1.0518 | 1.4453 | 5/5 | 5/5 | 0/5 |
| qwen3.8-2.4t | best | 1.1650 | 1.0528 | 1.4474 | 5/5 | 5/5 | 0/5 |

## Cells below the 1.05x goal (best arm)

| cell | x best | baseline us | needed <= | short by | % of bound |
|---|---:|---:|---:|---:|---:|
| dskv4-flash S=16384 | 1.0239 | 3051.6 | 2906.3 | 74.0 us | 82.1% |
| minimax-m3 S=8192 | 1.0394 | 2934.8 | 2795.1 | 28.6 us | 84.9% |
| minimax-m3 S=16384 | 1.0182 | 5521.4 | 5258.4 | 164.2 us | 87.8% |

## Cells where default or costmodel is slower than the baseline

| cell | x default | x costmodel | x best | costmodel picked |
|---|---:|---:|---:|---|
| dskv4-flash S=16 | 0.9727 | 1.0531 | 1.0845 | h32x64 |

These are reported as measured; no cell was re-measured to pick a nicer number.

## Correctness

- minimum cosine over every measured arm and cell: **0.999619** (goal >0.99)
- arms excluded for correctness/device errors: **18**

| cell | excluded arm | reason |
|---|---|---|
| qwen3.5-35b__S1024 | h64+comm+lag16+cs256 | illegal config for this shape (host legality assertion) |
| qwen3.5-35b__S8192 | h64+comm+lag16+cs256 | illegal config for this shape (host legality assertion) |
| qwen3.5-35b__S16384 | h64+comm+lag16+cs256 | illegal config for this shape (host legality assertion) |
| qwen3.5-122b__S1024 | h64+comm+lag16+cs256 | illegal config for this shape (host legality assertion) |
| qwen3.5-122b__S8192 | h64+comm+lag16+cs256 | illegal config for this shape (host legality assertion) |
| qwen3.5-122b__S16384 | h64+comm+lag16+cs256 | illegal config for this shape (host legality assertion) |
| qwen3.5-397b__S1024 | h64+comm+lag16+cs256 | illegal config for this shape (host legality assertion) |
| qwen3.5-397b__S8192 | h64+comm+lag16+cs256 | illegal config for this shape (host legality assertion) |
| qwen3.5-397b__S16384 | h64+comm+lag16+cs256 | illegal config for this shape (host legality assertion) |
| dskv4-flash__S1024 | h64+comm+lag16+cs256 | illegal config for this shape (host legality assertion) |
| dskv4-flash__S8192 | h64+comm+lag16+cs256 | illegal config for this shape (host legality assertion) |
| dskv4-flash__S16384 | h64+comm+lag16+cs256 | illegal config for this shape (host legality assertion) |
| minimax-m3__S1024 | h64+comm+lag16+cs256 | illegal config for this shape (host legality assertion) |
| minimax-m3__S8192 | h64+comm+lag16+cs256 | illegal config for this shape (host legality assertion) |
| minimax-m3__S16384 | h64+comm+lag16+cs256 | illegal config for this shape (host legality assertion) |
| qwen3.8-2.4t__S1024 | h64+comm+lag16+cs256 | illegal config for this shape (host legality assertion) |
| qwen3.8-2.4t__S8192 | h64+comm+lag16+cs256 | illegal config for this shape (host legality assertion) |
| qwen3.8-2.4t__S16384 | h64+comm+lag16+cs256 | illegal config for this shape (host legality assertion) |

These arms never produced a valid output, so they are excluded from timing and from
`best`; they are listed here rather than silently dropped.

## Interference audit (whole-cell retests)

Whole-cell retest (all arms together, never a single arm) when foreign compute apps are present before/after the cell, when the baseline arm's 10 windows spread by more than 20% max/min, or when any arm spreads by more than 35%. Up to 3 attempts; the attempt with no foreign apps and the smallest baseline spread is kept and every attempt is recorded in cells[].attempts.

- cells measured more than once: **14**; cells still flagged after the best of 3 attempts: **0**

| cell | attempts | kept attempt | baseline spread | reason |
|---|---:|---:|---:|---|
| qwen3.5-122b__S16 | 2 | 2 | 1.018 | clean |
| qwen3.5-122b__S1024 | 2 | 2 | 1.007 | clean |
| qwen3.5-122b__S8192 | 2 | 2 | 1.004 | clean |
| qwen3.5-122b__S16384 | 2 | 2 | 1.005 | clean |
| qwen3.5-397b__S1024 | 2 | 2 | 1.007 | clean |
| qwen3.5-397b__S16384 | 2 | 2 | 1.008 | clean |
| dskv4-flash__S128 | 2 | 2 | 1.011 | clean |
| dskv4-flash__S1024 | 2 | 2 | 1.011 | clean |
| minimax-m3__S128 | 2 | 2 | 1.006 | clean |
| minimax-m3__S1024 | 2 | 2 | 1.003 | clean |
| qwen3.8-2.4t__S16 | 2 | 2 | 1.010 | clean |
| qwen3.8-2.4t__S128 | 2 | 2 | 1.004 | clean |
| qwen3.8-2.4t__S1024 | 2 | 2 | 1.003 | clean |
| qwen3.8-2.4t__S8192 | 3 | 3 | 1.004 | clean |

## Cost-model acceptance is a separate measurement

The 30 cells above are real token-level ShareGPT traffic. The cost-model acceptance bars
(geomean vs compiled_default, max regret) are judged on the held-out set
S in {2048, 6144, 12288} x routing in {zipf:0.7, zipf:1.2, zipf:2.0}, which never appears
in calibration. Those numbers are NOT recomputed here; they live in
`results/costmodel/h20_ep8/val_holdout_*_ep8.json` (holdout),
`results/costmodel/h20_ep8/val_*_ep8.json` (24-cell reference, reported separately)
and `results/h20_ep8_sharegpt/validation_summaries.txt`, with the calibration point kinds
listed there. Every number in THIS file comes from sharegpt_30cell.json alone.

## Reproduce

```
python3 tools/h20_sharegpt_report.py --stdout
```

The report is a pure function of `results/h20_ep8_sharegpt/sharegpt_30cell.json`;
the loader also re-derives every speedup from `baseline_us / arm_us` and fails if a
stored ratio disagrees, so the table cannot drift from the raw times.
