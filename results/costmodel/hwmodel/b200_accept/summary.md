# B200 EP4 acceptance — hardware cost model as the runtime default (CORRECTED)

> **This file supersedes the earlier `summary.md` in this directory, whose central claim was wrong.**
> The earlier version attributed `sharegpt_1` being ~2× slower to the hardware model mis-selecting
> `dw8` at small token counts, and proposed re-fitting the `dw8` coefficient. The supervisor's
> step-by-step re-analysis of `run_hw3/Qwen3.5-397B-A17B.json` showed that diagnosis was incorrect:
> the extra time was almost entirely in steps 0/1/2/3/5, each spending **1.6–4.9 ms of CPU** on the
> first pure-Python evaluation of the hardware formula for a new token count, while the GPU waited.
> It was a **cold-start / host-overhead** problem, not a `dw8` coefficient problem. Dropping the first
> 6 steps, the hardware model was already 8.7% faster than official `09e7d8e` and 8.2% faster than the
> compile-time default. The fix is to move the formula into C++ and precompute its coefficients —
> not to touch `dw8`.

## What changed (HWMODEL2)

1. **C++ selector.** The paper formula now runs in `_C.select_hwmodel_from_vec`
   (`csrc/apis/routing_features.hpp`), bit-for-bit identical to the Python reference
   (`hwmodel.select_from_vec`). Verified on B200: 0 ULP difference over 360 routings, identical
   selected variant. The build uses `-ffp-contract=off` so `a*b+c` rounds exactly like Python.
2. **Load-time precompute.** All routing-independent coefficients are packed once per
   `(variant, model dims)` at profile load (`hwmodel.pack_hw_table`); the per-step work is only the
   routing-dependent tile counts and the p-norm. Measured **15.7 µs median / 16.2 µs p99 per selection**.
3. **Legality filter.** The platform deploy union contains candidates illegal for some shapes
   (e.g. `WEAVE_REG_PULL_BYTES=4096` on a 2048-byte row); `filter_legal_variants` removes them per shape.
4. **Residual guard** against the host heuristic's dynamic `BLOCK_M` (SM100 has no empty-env default).
5. **Five-arm acceptance**: official `09e7d8e`, compile-time default (cd), hardware model (hwmodel,
   **no per-model calibration**, leave-one-model-out hardware params fitted on synthetic routing only),
   per-model calibration (costmodel), and per-step oracle. 200 steps × 5 interleaved rounds, per model.

## Results (B200 EP4, fp8xfp4; receipts in `../b200_accept_v2/`)

Ratio = baseline / arm; **>1 means the arm is faster**. hwmodel uses LOO hardware params (the tested
model's data is excluded); costmodel uses the bundled per-model calibration.

### Whole 200-step sequence (including startup)

| Model | hw vs official | hw vs cd | hw vs oracle | cm vs official | cm vs cd | cm vs oracle |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek-V4-Flash | 1.0025 | 1.0098 | 0.9756 | 1.0189 | 1.0263 | 0.9915 |
| minimax_m3 | 1.0104 | 1.0201 | 0.9947 | 1.0037 | 1.0133 | 0.9880 |
| Qwen3.5-122B-A10B | 1.1152 | 1.1297 | 0.9698 | 1.1165 | 1.1310 | 0.9709 |
| Qwen3.5-35B-A3B | 1.3208 | 1.3611 | 0.9550 | 1.3179 | 1.3581 | 0.9529 |
| Qwen3.5-397B-A17B | 1.0659 | 1.0727 | 0.9760 | 1.0615 | 1.0682 | 0.9720 |
| qwen38max | 1.0368 | 1.0383 | 0.9938 | 1.0334 | 1.0348 | 0.9905 |
| **geomean** | **1.0869** | **1.0992** | **0.9774** | **1.0871** | **1.0994** | **0.9775** |

### Dropping the first 2 steps

| Model | hw vs official | hw vs cd | hw vs oracle | cm vs official | cm vs cd | cm vs oracle |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek-V4-Flash | 1.0216 | 1.0155 | 0.9926 | 1.0348 | 1.0286 | 1.0055 |
| minimax_m3 | 1.0246 | 1.0246 | 1.0077 | 1.0151 | 1.0152 | 0.9984 |
| Qwen3.5-122B-A10B | 1.1420 | 1.1398 | 0.9907 | 1.1432 | 1.1409 | 0.9917 |
| Qwen3.5-35B-A3B | 1.3716 | 1.3795 | 0.9868 | 1.3661 | 1.3740 | 0.9828 |
| Qwen3.5-397B-A17B | 1.0806 | 1.0779 | 0.9884 | 1.0790 | 1.0763 | 0.9869 |
| qwen38max | 1.0410 | 1.0395 | 0.9977 | 1.0378 | 1.0363 | 0.9947 |
| **geomean** | **1.1074** | **1.1063** | **0.9940** | **1.1067** | **1.1055** | **0.9933** |

**Bottom line met:** the hardware model with **no per-model calibration** is faster than **official
`09e7d8e`** on **every one of the 6 models** — whole-sequence geomean **+8.69%** (1.0869×), drop-first-2
**+10.74%** (1.1074×) — and faster than the compile-time default on every model (1.099× / 1.106×),
within **0.6%** of the per-step oracle once startup is excluded. It tracks the per-model-calibration
costmodel almost exactly (geomean difference < 0.1%), i.e. the hardware model recovers essentially all
of the calibration benefit without any per-model data.

> **Provenance note (measurement cleanup, after this acceptance):** these receipts were measured with
> the leave-one-model-out fits current at acceptance time. Subsequently `weave-moe hwprobe` was
> extended to measure `B_mem` (grouped stream), `B_epi` (local write peak) and the `T0` components
> (launch / grid barrier / cross-rank barrier) directly on B200, and the fit now holds the measured
> `B_mem` fixed and disables the unidentifiable coefficients (`T_hoff` where no comm-scatter candidate
> exists, `hot_straggler` where ~0, exposed `B_epi` where fully TMEM-overlapped). This **improved** the
> offline leave-one-model-out regret (B200 calibration mean 2.72%→2.19%, max 17.7%→14.3%) and left every
> other platform unchanged, so the runtime default is same-or-better; the acceptance was not re-run
> (supervisor: the +8.69% result stands). See `docs/cost-model.md` → "Provenance of each hardware quantity".

### Selection overhead & consistency

| Model | hw CPU µs/step | step0 µs | steady µs | recompute µs | hw consistent | hw source |
|---|---:|---:|---:|---:|---|---|
| DeepSeek-V4-Flash | 102.2 | 286 | 10.7 | 431 | 1000/1000 | hwmodel 199/200 |
| minimax_m3 | 98.5 | 267 | 9.6 | 697 | 1000/1000 | hwmodel 199/200 |
| Qwen3.5-122B-A10B | 80.5 | 197 | 8.3 | 363 | 1000/1000 | hwmodel 199/200 |
| Qwen3.5-35B-A3B | 77.8 | — | — | 364 | 1000/1000 | hwmodel 199/200 |
| Qwen3.5-397B-A17B | 77.3 | 177 | 4.6 | 368 | 1000/1000 | hwmodel 199/200 |
| qwen38max | 81.6 | 225 | 7.3 | 631 | 1000/1000 | hwmodel 199/200 |

The **steady-state selection is 4.6–10.7 µs/step** and the C++ select call itself is 15.7 µs median
(≤50 µs target). Step 0 is `compiled_default` (no routing sample yet); steps 1–199 are `hwmodel`.
The earlier 1.6–4.9 ms first-evaluation cold start is gone. The remaining per-recompute cost
(≈360–700 µs every 16 steps) is the cross-rank `agreement` all-reduce that re-synchronizes the
selected variant across ranks — a coordination cost shared with the costmodel path, not the
selection formula. All 1000 steps per model are cross-rank consistent and cos=1.0 vs official.

**Startup attribution (`../b200_accept_v2/coldstart_verify.md`, `verify_coldstart.py`).** Comparing
against `compiled_default` alone conflates the hardware model with the sampling pipeline it shares
with the calibration arm, so the receipts were also differenced against `runtime_costmodel`:
over the first six steps the hardware arm's peak host time is 1529–1909 µs versus 1516–1795 µs for
the calibration arm (the same startup), per-step GPU `hw − cm` has no systematic sign (−264…+335 µs
at step 0, ≤141 µs afterwards), and the marginal host cost of the hardware model over the calibration
arm is −25…+12 µs on steady steps. The one systematic startup stall — `cm − cd` = **+241…+538 µs on
step 1 for all six models** — is the first routing sample's all-reduce + D2H read, paid identically by
the per-model calibration path and pre-existing, not introduced by the hardware model.

## Unseen shapes (no calibration exists)

`../unseen_runtime/unseen_50step.json`: Kimi-K3 (E896 K16 H7168 I3072) and Qwen3-235B
(E128 K8 H4096 I1536), 50 runtime steps each, EP4. Both **select** (hwmodel 49/50 steps), are
**crash-free**, produce **identical output** to the compile-time default (norm ratio 1.0), and are
**not slower** than the compile-time default. (The total-time ratio is dominated by the cd arm's
inline JIT cold-start on these never-compiled shapes; steady-state steps are comparable.)

## Reproduce

```bash
# C++/Python bit-exact parity + selection overhead (GPU host, compiled _C):
python tests/test_hwmodel_cpp_parity.py
# 5-arm acceptance (per model, LOO hardware params):
python tests/bench_rt_accept_200step.py --mode run --models <M> --rounds 5 --oracle-repeats 3 \
    --skip-pinned-arm --hw-id sm100_nvidia_b200_152sm_ep4 --require-wheel ...
python results/costmodel/hwmodel/analyze_accept.py --out-dir <results>
```
