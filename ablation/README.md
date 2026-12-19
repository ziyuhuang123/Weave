[English](README.md) | [简体中文](README_zh.md)

# Ablation and Cost-Model Reproduction

This directory contains executable scripts for the paper's progressive ablation, cost-model ranking study, EPLB compatibility evaluation, and WeaveProfiler timeline capture (all scripts support `--dry-run`).

## 1. Four-arm progressive ablation (Table IV)

The four arms progressively disable spatial scheduling (`-S`), temporal role overlap (`-S-T`), and selective remote-pull deduplication (`-S-T-C`):

| Preset | Arm | Spatial adaptation | Temporal overlap | Selective dedup |
|---:|---|---:|---:|---:|
| 0 | `Weave` | on | on | on |
| 1 | `-S` | fixed default ratio | on | on |
| 2 | `-S-T` | fixed default ratio | off | on |
| 3 | `-S-T-C` | fixed default ratio | off | off |

Key parameter deltas relative to full `Weave` (Arm 0):

| Arm | Parameter delta |
|---|---|
| `-S` | SM103: `WEAVE_SCATTER_WARPS=0`, `WEAVE_GEMM1_CONFIG=128`, `WEAVE_GEMM2_CONFIG=128`, `WEAVE_REG_PULL_BYTES=0`; H20: `WEAVE_GEMM1_CONFIG=0`, `WEAVE_GEMM2_CONFIG=0`; MI308X: `WEAVE_CU_WAVE_SPLIT=0-8` |
| `-T` | `WEAVE_V_HEAD=65536`, `WEAVE_READY_GROUP_SIZE=0` |
| `-C` | `WEAVE_DEDUP_MODE=0` |

Inspect or run all four arms:

```bash
python ablation/run_progressive_ablation.py --backend sm103 --presets 0,1,2,3 --dry-run
python ablation/run_progressive_ablation.py --backend h20 --presets 0,1,2,3 --dry-run
python ablation/run_progressive_ablation.py --backend mi308x --presets 0,1,2,3 --dry-run
```

Each arm uses an isolated `WEAVE_JIT_CACHE_DIR` under `results/ablation`.

Per-cell receipts re-measured on the unified 14-knob codebase are checked in for two
configurations. The geometric means below are recomputed from those per-cell rows by
[`../scripts/verify_docs_numbers.py`](../scripts/verify_docs_numbers.py):

| Platform | Cells | `Weave` | `-S` | `-S-T` | `-S-T-C` |
|---|---:|---:|---:|---:|---:|
| NVIDIA H20 EP8 | 48 | 1.091 | 1.036 | 1.022 | 1.059 |
| NVIDIA H20 EP8, `S <= 128` | 12 | 1.194 | 1.111 | 1.102 | 1.105 |
| AMD MI308X EP8 (1 node) | 48 | 0.977 | 0.930 | 0.877 | 0.828 |
| AMD MI308X EP8, `S <= 128` | 12 | 1.768 | 1.501 | 1.387 | 1.348 |

Receipts: [`results/ablation/h20_ep8_48cells_progressive_ablation.json`](../results/ablation/h20_ep8_48cells_progressive_ablation.json)
and [`results/ablation/mi308x_ep8_48cells_progressive_ablation.json`](../results/ablation/mi308x_ep8_48cells_progressive_ablation.json).
Both grids are 6 models x 8 per-rank `S in {32, 128, 1024, 2048, 4096, 8192, 16384, 20000}`,
real ShareGPT true-prefix routes.

Read these results honestly:

- Single-node MI308X EP8 is **slower than the official baseline overall** (0.977x). Its advantage
  is at small batch (1.768x at `S <= 128`). Single-node EP8 runs over intra-node xGMI with no
  inter-node RDMA bottleneck, which removes much of the overlap opportunity. The 90-cell
  end-to-end table in the README uses **2-node EP16**, a different configuration.
- The four arms are **not** monotonic on H20: `-S-T-C` (1.059) beats `-S-T` (1.022) on the full
  grid, because at medium and large batch disabling `WEAVE_DEDUP_MODE` avoids intra-node dedup
  metadata overhead. They are monotonic in every bucket on MI308X EP8.

No 48-cell four-arm receipt is shipped for SM103 or for MI308X EP16, so this page makes no
ablation claim for those configurations. See [../docs/benchmarks.md](../docs/benchmarks.md).

## 2. Cost-model candidate ranking

Evaluate a calibrated L1 `OpProfile` JSON against a measured multi-arm validation JSON (from `tests/bench_costmodel_e2e.py`):

```bash
python ablation/eval_cost_model_vs_oracle.py --op-profile op.json --oracle-json val.json
python ablation/eval_cost_model_vs_oracle.py --selftest
```

Reports exact oracle match rate, geomean/max selection regret, and per-cell latency prediction error directly from measured hardware runs.

## 3. EPLB compatibility

Weave composes with expert-parallel load balancing (EPLB). What is shipped is **routing
statistics**, not end-to-end latency: [`../data/routing/ep8_eplb/`](../data/routing/ep8_eplb/).

Across the 22 workloads in
[`eplb/summary.json`](../data/routing/ep8_eplb/eplb/summary.json) (6 models on ShareGPT plus
COIG / Dolly / MetaMath variants, 32 redundant experts), the mean per-workload rank imbalance
(`max routes / mean routes` over the 8 ranks):

| | Mean rank imbalance |
|---|---:|
| Original placement | 1.361 |
| With EPLB, 32 redundant experts | 1.001 |

[`eplb/redundancy_sweep.json`](../data/routing/ep8_eplb/eplb/redundancy_sweep.json) sweeps
+0 / +8 / +16 / +32 / +64 redundant experts.

No end-to-end latency receipt for EPLB is shipped in this repository, so no EPLB speedup is
claimed here.

## 4. WeaveProfiler SW+HW timeline capture

Capture paired cycle-accurate software traces and hardware counters with `WEAVE_PROFILER_LEVEL=2` and render the 4-panel overview figure:

```bash
# NVIDIA (nsys 200 kHz GPU metrics + WeaveProfiler)
WEAVE_PROFILER_LEVEL=2 nsys profile --trace=cuda,nvtx,osrt --gpu-metrics-devices=all \
    -o results/profiler/sm103_run1 python tests/bench_b300_ep8.py --dry-run

# AMD (rocprofiler-sdk PMC + WeaveProfiler)
WEAVE_PROFILER_LEVEL=2 rocprofv3 --hip-trace --kernel-trace \
    -o results/profiler/mi308x_run1 -- python tests/bench_mi308x_ep8_ep16.py --ep 16 --dry-run

# Pair the SW records with the HW counters of the SAME run.  SW_DUMP is the rank-0
# tile-profiler dump captured under WEAVE_PROFILER_LEVEL=2 (DG_MEGA_TILE_PROF);
# --sw-pt takes the torch.save({"buf", "meta"}) dump, --sqlite the nsys export.
SW_DUMP=rank0_tile_prof.pt
python ablation/merge_sm103_nsys_swhw.py \
    --sw-pt "$SW_DUMP" --sqlite results/profiler/sm103_run1.sqlite \
    --out results/profiler/run.sw_hw.perfetto.json.gz
# AMD counterpart: ablation/export_mi308x_pmc_swhw.py SW_DUMP_BIN \
#     --pmc-bin PMC_BIN --pmc-json PMC_JSON -o results/profiler/run.sw_hw.perfetto.json.gz

# Render 4-panel SW+HW timeline PNG (needs WEAVE_PROFILER_ROOT -> WeaveProfiler checkout)
python ablation/capture_weaveprofiler_timeline.py \
    --trace results/profiler/run.sw_hw.perfetto.json.gz \
    --out-png results/profiler/run.png
```

Checked-in publication timelines:
- `docs/figures/weaveprofiler_sm103_timeline.png`
- `docs/figures/weaveprofiler_h20_timeline.png`
- `docs/figures/weaveprofiler_mi308x_timeline.png`
