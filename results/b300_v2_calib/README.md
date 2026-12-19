# B300 EP4 fp8xfp4 v2 recalibration — measured evidence

Hardware: `sm103_nvidia_b300_148sm_ep4` (148 SM, EP4). Kernel base: **v2** (`v2_inference`).
Reference arm: upstream DeepGEMM **`09e7d8e`** ("Public release 26/11/26 (#525)"), package version 2.9.4,
built from source and imported under its real name from its own tree.

The previously shipped B300 fp8xfp4 profiles were measured on the retired **v1** MegaMoE kernel and are
replaced by the six profiles in `weave_moe/mega/profiles/`.

## Files
- `hw__sm103_nvidia_b300_148sm_ep4.json` — L0 curves measured for this calibration run.
- `summary_holdout.json` — the 54 held-out cells (6 models x `S in {2048, 6144, 12288}` x
  `zipf:{0.7,1.2,2.0}`): per-model metadata, the per-cell median table and the aggregate rows.
- `summary_sharegpt.json` — the 25 ShareGPT cells (5 models x `S in {16,128,1024,8192,16384}`),
  same layout.

Each shipped cell keeps its per-variant median latencies (`us`), the cost-model and
compiled-default speedups (other arms' speedups are `us[upstream]/us[arm]`), the cost-model
`pick`, `oracle`, `regret`, the per-cell minimum cosines and the derived `stats_ok` flag.
The raw per-cell receipts (`v2_holdout_<model>.json` / `v2_sharegpt_<model>.json`) are **not**
shipped: their per-round inputs — the per-variant cumulative expert receive counts
(`recv_stats_weave` / `recv_stats_upstream`), per-rank row counts (`rank_rows`), per-variant
env and the full per-arm cosine tables — accounted for ~200k lines and stay on the source
branch (`b300/calib-b300`, sha256 recorded in each summary's `provenance`). Re-running the
acceptance harness on the same hardware reproduces them. `stats_ok` is the committed result
of the receive-count comparison, so that one equality cannot be re-derived from a clean
clone; every latency, speedup, cosine, regret and aggregate below can be.

## Method
`weave_moe.mega.costmodel_calibrate --design roofline --ep 4 --buffer-s 16384 --rounds 3 --mma-type fp8xfp4`.
Calibration points are **purely synthetic** (`method.points[].kind` is only
`comm / concentrated / grid / imbalanced`); no zipf and no ShareGPT point is ever used for fitting.
265 points across the six models, `skipped=[]` for all.

Acceptance harness: `tests/bench_b300_v2_upstream.py`. Three arms share one operand set and one GPU set,
timed in palindromic alternating windows with CUDA-graph replay, an L2 flush per iteration and the
slowest rank per window. `--all-variants 1` additionally times every profile variant to report the
per-step oracle and regret. The `costmodel` arm launches exactly the config `RuntimeSelector` builds
(variant env merged with the CTA0 JIT env via `allow_extra=True`).

## ShareGPT routing provenance (important)
The ShareGPT capture tensors (`.pt`) are **not** part of this repository (see `data/routing/README.md`).
The routing here is **resampled from the shipped public per-expert ShareGPT counts**
(`data/routing/ep8_eplb/datasets/sharegpt/routing_per_expert_counts.csv`): the expert marginal histogram
is reproduced **exactly**, the token order is resampled (configuration model + degree-preserving swap
repair). `--selftest` verifies marginal exactness and duplicate-free rows for all 25 cells.

`minimax_m3` has no public ShareGPT per-expert counts at these lengths (only an S=262144 aggregate), so
its 5 ShareGPT cells are **not measured** — the ShareGPT grid covers 5 of 6 models (25 cells).

## Reproduce
```
python -m weave_moe.mega.hwprobe --ep 4 --out hw__sm103_nvidia_b300_148sm_ep4.json
python -m weave_moe.mega.costmodel_calibrate --model <preset> --mma-type fp8xfp4 --ep 4 \
    --design roofline --buffer-s 16384 --rounds 3 --hw-profile <L0.json> --out <op profile>
python tests/bench_b300_v2_upstream.py --model <preset> --num-processes 4 \
    --upstream-root <dir containing upstream deep_gemm at 09e7d8e> \
    --op-profile <op profile> --s-list 2048,6144,12288 --routings zipf:0.7,zipf:1.2,zipf:2.0 \
    --buffer-s 12288 --all-variants 1 --out r.json
python tests/bench_b300_v2_upstream.py --selftest      # CPU-only ShareGPT resample check
```
