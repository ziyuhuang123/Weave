# v2 base: adding weave's advantages one at a time

Each v2 tuning extension gets a written prediction **before** it is measured, its own
commit, and a keep/drop decision.
Keep rule: at least one class of cells ≥1% faster, no other class slower. Kept
items become public `WEAVE_V2_*` knobs. With every knob unset the v2 path stays
faithful to upstream **except** one output-bit-identical, size-gated default: the SIMT
dispatch pull on NVFP4 (see "B200 NVFP4 defaults" below). A knob that changes the output
numeric format — the FP8 combine — is opt-in only and is never a default nor chosen by
the cost model.

## Baseline change: `release/v0.2.9` → `dev`

The fp4xfp4 base was upgraded from `sgl-project/DeepGEMM` `release/v0.2.9` (`a40e4ac`)
to `dev` (`6b106787ad0fb9463a1e524083ccbf65169ea929`). **From now on the fp4xfp4
control group is `dev` `6b10678`.** Everything below this section was measured
against `v0.2.9` and is kept as the historical record of how each item was judged;
the ratios are within-run weave/upstream ratios, so they remain valid statements
about that baseline, not about `dev`.

What the upgrade absorbed (upstream commits, all MIT):

| upstream | what it brings |
|---|---|
| `6697ec1` #179 | barrier-free dispatch (port of official #525): no global sync / NVLink barrier before the pull, rows chunked in even 16-row steps with no short tail, loads read only valid rows, whole-token batched pull, short L1 tail moved early |
| `ba39c5f` #157 | drain all of L1 before starting L2 when little L1 remains; shared-expert L2 last on large blocks |
| `a96d065` #160 | FP4 full-pool pull fix, combine-stage cache readiness, vectorized L1 FP4 tail |
| `bb94f52` #170 | NVFP4 prefill performance regression fix |
| `5121415` #163 | issue the scale-factor reads before the writes on the pull |
| `81651f7` #174 | **register-direct SIMT pull on B300 for NVFP4 with `BLOCK_M ≤ 128`** |
| `c7b056f` #165, `11f9132` #178, `400946a` #168, `6b10678` #188 | arch-policy refactor (`MegaMoEMainloop`, `get_sm10x_arch`), BF16, combine-stage normalization, new activations (`powlu_3p5`, non-gated `relu2`) |

**Deduplication with upstream.** `81651f7` #174 is the same feature as
weave's item 2 below: upstream now enables the SIMT dispatch pull by default on SM103
for NVFP4 with `BLOCK_M ≤ 128`. **Upstream's copy is the one that runs.**
`WEAVE_V2_SIMT_PULL` survives only as an override of upstream's decision, and as an
independent choice for `fp8xfp4`, which upstream still leaves off on SM103. The
fp4xfp4 gains recorded in item 2 are therefore **absorbed into the base**, not a weave
advantage any more.

Two upstream differences that matter for measurement, both verified from source:

* `dev` compiles B300 as `sm_103a` (`csrc/runtime/jit.hpp`), where `v0.2.9` used
  `sm_100f`. weave uses `sm_103f`. Since `get_sm10x_arch()` keys off the `103` prefix,
  **both arms now select the same SM103 arch policy**; the remaining difference is
  codegen only, as it was before.
* `dev` pins CUTLASS 4.8.1 / DeepJIT `6e4bba8`; weave pins CUTLASS 4.2.1 /
  DeepJIT `e5bdee2`. The v2 snapshot is compiled against weave's pins.

The upstream host/device snapshot under `csrc/v2/jit_kernels/` and
`weave_moe/include/deep_gemm/v2/` stays verbatim. weave tuning is expressed through
the offline hooks upstream already reads, translated in the weave-owned
`csrc/v2/apis/weave_v2_knobs.hpp`.

Reference arm for every measurement: the **real upstream package** (`import deep_gemm`),
same weights and staging bytes, same card, alternating rounds. Which upstream it
resolves to is recorded per row (`upstream_version` / `upstream_commit`);
`--reference-commit` fails the run if it is not the expected one.
Harness: `tests/bench_v2_vs_upstream.py`, which writes one JSONL record per cell
carrying every raw per-round time (`--json <path>`).

---

## B200 NVFP4 defaults

> **Scope: this section describes the opt-in `v2` base, not the product default.**
> `allocate_symm_buffer` defaults `fp4xfp4` to `WEAVE_KERNEL_BASE=v1`
> (`weave_moe/mega/__init__.py`: `default_kb = "v1" if canonical_precision == "fp4xfp4" else "v2"`).
> Selecting `v2` (env or `config=`) emits a `RuntimeWarning` because v2 has not been cleared
> end-to-end on a real quantized checkpoint; real models should stay on v1. Every "weave default"
> below therefore means *the default policy of the v2 path once the caller has opted into it*.
> `fp8xfp4` does default to the `v2` inference base (a different code path, `v2_inference`), and
> `WEAVE_KERNEL_BASE=v1` is rejected for that precision.

Measured on 4×B200 (SM100, 152 SM), EP4 and EP2, against the official `dev` `6b10678`
reference arm (its own CUTLASS 4.8.1 / DeepJIT pins), same weights and staging bytes,
same card, palindromic alternating windows, slowest-rank median. Both switches discussed
here are **upstream's own features**; weave's contribution is only the default policy and
the measurement, not the kernel code.

### `WEAVE_V2_FP8_COMBINE` — opt-in only, never a default

Upstream implements an FP8 combine (`DG_USE_FP8_COMBINE`): the expert output is quantized
to FP8 E4M3 (8 bytes per lane + one UE8M0 scale per 128 columns) for the cross-card
writeback and dequantized by the receiver. This roughly **halves the return traffic**, but
the output is **no longer bit-identical** to upstream's BF16 combine (measured
`cos ≈ 0.9996` against the BF16 result). Because it changes the numeric format of the
result, weave keeps upstream's default **OFF**:

* `WEAVE_V2_FP8_COMBINE` unset → no-op (upstream BF16 combine). `=1` enables it, `=0`
  forces BF16. An explicit `DG_USE_FP8_COMBINE` is honoured by upstream directly.
* It is **never enabled by default and never selected by the cost model**; the caller opts
  in explicitly, accepting the quantization error.
* It halves the combine region of the symmetric buffer (every later region is chained off
  its end), so the hook is applied at sizing, slicing and launch, and **every rank must
  agree** on it — the buffer rendezvous rejects ranks that size the buffer differently
  (`tests/test_v2_fp8_combine_default.py`, 2-rank case).

The earlier capacity/shape auto-default was retired: a speedup bought by changing the
output precision is not a free default, and the gain belongs to upstream's option, not to
weave (see the three-column comparison below).

### `WEAVE_V2_SIMT_PULL` — output-bit-identical, size-gated default

The SIMT dispatch pull is output-bit-identical to upstream's TMA pull (`cos_dg = 1.0` on
every measured cell), so a default is safe where it does not regress. weave enables it by
default on NVFP4 when the actual per-rank token count is `>= 1024` (off below that, where
it measured up to 1.7% slower). `WEAVE_V2_SIMT_PULL=0/1` forces off/on. The gate is kept
only on sizes proven not to regress by more than 1% on **both EP2 and EP4**, six models,
`S ∈ {16,128,1024,8192,16384}`; sizes that cannot be proven keep upstream's default.

**No-regression proof** (weave default vs official `dev` default, ShareGPT, 5 alternating
rounds, slowest-rank median; per-cell summary `results/fp4_opt_b200/summary.json`, `simt_proof`):
the gate turns on only at `S ∈ {8192,16384}` for both EP sizes (`S/EP >= 1024`).

| EP | gate-on cells | gate-on geomean | gate-on >1% regressions | gate-off cells | gate-off `cos_dg` |
|---|---:|---:|---:|---:|---|
| EP4 | 12 | 1.0284× | **0** | 18 | all 1.0 (bit-identical) |
| EP2 | 12 | 1.0373× | **0** | 18 | all 1.0 (bit-identical) |

Every gate-on cell's paired-window median is `>= 0.999` (the lowest, `qwen38max` EP2
`S=8192`, is 0.9991 with windows spanning 1, i.e. noise, not a regression). Every gate-off
cell is bit-identical to upstream (`cos_dg=1.0`), so its ratio is the same kernel path and
any deviation is measurement noise (the smallest, `122B` EP4 `S=16`, is 0.9720 on a ~60 µs
cell). The gate therefore introduces no >1% regression on any of the 60 cells.

### Three-column comparison: official's options vs weave's default

To attribute the gain correctly, four arms are measured in the same alternating windows
(B200 EP4, six models, `S ∈ {1024,8192,16384}`, ShareGPT, 5 rounds):

* **(a)** official `dev` default;
* **(b)** official `dev` with **both** upstream switches on (`DG_USE_FP8_COMBINE=1` +
  `DG_MEGA_MOE_SIMT_PULL=1`);
* **(c)** weave default (FP8 combine off, SIMT size-gated);
* **(d)** weave default + `WEAVE_V2_FP8_COMBINE=1`.

Reported ratios: **(c)/(a)** is weave's default-vs-official-default result; **(d)/(b)** is
weave-with-FP8 vs official-with-the-same-switches (apples-to-apples); **(b)/(a)** is the
gain of **official's own options** and is labelled as such, never as a weave advantage.
(d)/(a) mixes in official's FP8 option and is recorded for reference only.

**Measured** (B200 EP4, ShareGPT, 5 alternating rounds, slowest-rank median; each ratio is
its own 2-arm same-card run, per-cell summary `results/fp4_opt_b200/summary.json`, `fourway`
pairs ca/db/ba; `cos_dg=1.0` on every cell of (c)/(a) and (d)/(b)):

| model | S | (c)/(a) weave default | (d)/(b) weave-FP8 vs official-FP8 | (b)/(a) official's options |
|---|---:|---:|---:|---:|
| Qwen3.5-35B-A3B | 1024 | 0.9998 | 0.9970 | 0.9915 |
| Qwen3.5-35B-A3B | 8192 | 1.0698 | 0.9926 | 1.0997 |
| Qwen3.5-35B-A3B | 16384 | 1.0848 | 1.0027 | 1.1371 |
| Qwen3.5-122B-A10B | 1024 | 1.0022 | 0.9979 | 0.9693 |
| Qwen3.5-122B-A10B | 8192 | 1.0501 | 0.9987 | 1.1293 |
| Qwen3.5-122B-A10B | 16384 | 1.0399 | 0.9978 | 1.1630 |
| Qwen3.5-397B-A17B | 1024 | 0.9942 | 0.9964 | 0.9845 |
| Qwen3.5-397B-A17B | 8192 | 1.0339 | 0.9995 | 1.1222 |
| Qwen3.5-397B-A17B | 16384 | 1.0332 | 0.9983 | 1.1599 |
| qwen38max | 1024 | 0.9977 | 0.9990 | 1.0043 |
| qwen38max | 8192 | 1.0071 | 0.9835 | 1.0103 |
| qwen38max | 16384 | 1.0029 | 1.0112 | 1.0256 |
| DeepSeek-V4-Flash | 1024 | 1.0000 | 1.0068 | 0.9810 |
| DeepSeek-V4-Flash | 8192 | 1.0159 | 0.9994 | 0.9679 |
| DeepSeek-V4-Flash | 16384 | 1.0280 | 0.9996 | 0.9918 |
| minimax_m3 | 1024 | 1.0016 | 0.9991 | 1.0058 |
| minimax_m3 | 8192 | 1.0066 | 0.9995 | 0.9834 |
| minimax_m3 | 16384 | 1.0023 | 1.0029 | 0.9761 |
| **geomean** | 18 | **1.0202×** | **0.9990×** | **1.0367×** |

Reading the three columns honestly:

* **(c)/(a) = 1.0202× geomean** is weave's actual default advantage over official's default:
  it is entirely the output-bit-identical, size-gated SIMT pull (the FP8 combine is off).
  The comm-path models gain 3.3–8.5% at `S >= 8192`; the compute-path models are within
  ~0.7%. No cell regresses by more than 1% (the minimum 0.9942 is `397B S=1024`, gate off,
  bit-identical, noise).
* **(d)/(b) = 0.9990× geomean** ≈ 1: with the FP8 combine explicitly on, weave matches
  official running the same two switches (every cell bit-identical). weave adds nothing on
  top of official's FP8 option, and loses nothing.
* **(b)/(a) = 1.0367× geomean is the gain of official's OWN options, not a weave advantage.**
  It is positive only where the link binds: the comm-path models reach 1.10–1.16×, while the
  FP8 quantization **hurts** the compute-path models (`minimax_m3` 0.976–1.006×,
  `DeepSeek-V4-Flash` 0.968–0.992×). This is exactly why the FP8 combine is opt-in and never
  a default: enabling it blindly would regress the compute-path shapes, and the speedup it
  buys on the comm-path shapes belongs to upstream's option, with a precision cost.

### Cross-precision reference: official `09e7d8e` fp8xfp4

`tests/bench_v2_vs_upstream.py --upstream official` resolves to DeepSeek-AI/DeepGEMM
`09e7d8e`, which has **no NVFP4 mode** — it can only run `fp8xfp4`. Against our `fp4xfp4`
arm that comparison is **cross-precision by construction** (different numeric formats):
it is a timing comparison only, never a bitwise gate, and every record is labelled
`cross_precision=true` / `reference_precision="fp8xfp4"`. Any table quoting that column
must carry the precision-difference marker; it is not a same-precision speedup.

---

## Historical record — measured against `release/v0.2.9` (`a40e4ac`)

---

## Item 1 — `WEAVE_V2_BLOCK_M`: walk the tile the heuristic skips

**Status: measured against `v0.2.9`; prediction not met — kept as an explicitly experimental
hook, off by default (see the Decision below).**

### Observation (CPU, measured, `tools/analyze_v2_block_m.py`)

The v2 device snapshot accepts
`kCandidateBlockM = {8,16,32,64,96,128,192,240}`, but
`get_block_config_for_mega_moe` only ever walks `{64,128,192,240}` (plus 16/64 for
decode-sized loads). **96 is a legal tile the host never selects.**

At 1024 tokens/rank, 10 of the 24 acceptance cells pad fewer rows with 96:

| cells | covered rows/expert | upstream `BLOCK_M` | padding | `BLOCK_M=96` padding |
|---|---|---|---|---|
| EP2: 35B-A3B, 122B-A10B, minimax_m3 × {fp8xfp4, fp4xfp4} (6) | 72.0 | 128 | 43.8% | **25.0%** |
| EP4: qwen38max, 397B-A17B × {fp8xfp4, fp4xfp4} (4) | 88.9 | 128 | 30.5% | **7.3%** |

The other 14 cells already pick a tile that 96 cannot improve at the same block
count, so they are the "must not get slower" control group.

### Prediction

The mainloop issues MMAs over the padded tile, so cutting padded rows from 43.8%
to 25.0% (EP2) and 30.5% to 7.3% (EP4) should cut GEMM work on those 10 cells.
Predicted **≥3% faster** on the EP4 group (largest padding reduction) and
**≥1% faster** on the EP2 group, with the 14 control cells unchanged (they keep
upstream's tile when the knob is off, and are not targeted when it is on).

Risk: `BLOCK_M=96` gives `WG_BLOCK_M = 48`, and upstream's store-block mapping
yields 32, which does not divide 48 — the device static assert
`WG_BLOCK_M % STORE_BLOCK_M_L1 == 0` would fire. The knob therefore picks the
largest legal store block (48). Larger store blocks cost shared memory, so
`num_stages` may drop; that is the mechanism that could cancel the gain, and it is
what the measurement has to settle.

### Measurement (b300, 1024 tokens/rank, 9 rounds × 30 calls, min over alternating rounds)

All 10 predicted cells, `WEAVE_V2_BLOCK_M=96`, reference arm = installed upstream.
Raw per-round data: the `blockm96.jsonl` acceptance run; scored with
`tools/compare_v2_advantage.py` against the knob-off baseline
(`a3_tokens1024.jsonl` + the 21-round `outliers21.jsonl` re-measures).

`gain = ratio_baseline / ratio_experiment - 1`, where each ratio is the within-run
weave/upstream minimum. Absolute µs are **not** comparable across runs here: one
cell's upstream arm moved 2.14× between two runs of the identical shape, because
co-tenant load inflates both arms equally. The alternating ratio survives that.

| model | prec | EP | ratio base | ratio 96 | gain | verdict |
|---|---|---|---|---|---|---|
| Qwen3.5-122B-A10B | fp4xfp4 | 2 | 0.9930 | 0.9893 | +0.37% | neutral |
| Qwen3.5-122B-A10B | fp8xfp4 | 2 | 1.0002 | 0.9860 | +1.44% | win, but baseline drifted 53% |
| Qwen3.5-35B-A3B | fp4xfp4 | 2 | 0.9946 | 0.9980 | −0.34% | neutral |
| Qwen3.5-35B-A3B | fp8xfp4 | 2 | 0.9850 | 0.9804 | +0.47% | neutral |
| minimax_m3 | fp4xfp4 | 2 | 0.9982 | 0.9885 | +0.98% | neutral (ratio noise 15.8%) |
| minimax_m3 | fp8xfp4 | 2 | 0.9939 | 0.9912 | +0.28% | neutral |
| Qwen3.5-397B-A17B | fp4xfp4 | 4 | 0.9974 | 0.9932 | +0.42% | neutral |
| Qwen3.5-397B-A17B | fp8xfp4 | 4 | 0.9976 | 0.9903 | +0.74% | neutral |
| qwen38max | fp4xfp4 | 4 | 0.9944 | 0.9943 | +0.01% | neutral |
| qwen38max | fp8xfp4 | 4 | 0.9966 | 0.9986 | −0.19% | neutral |

- **10/10 bitwise identical to upstream** (bitwise=1.0, max_abs=0.0), weight
  transform and buffer byte counts identical. The tile change is correctness-safe.
- **0/10 slower than upstream.**
- 1 win / 9 neutral, and the single win is the cell whose baseline drifted 53%.

### Decision: **prediction not met — do not promote to a recommended knob.**

The ≥3% EP4 prediction failed outright (+0.42%, +0.74%, +0.01%, −0.19%), and the
≥1% EP2 prediction mostly failed. The padding arithmetic was right — 96 really does
cover those rows with less waste — but **padded MMA rows are not the bottleneck at
these shapes**, so removing them buys almost nothing. The larger store block (48 vs
32) also costs shared memory, which can reduce pipeline depth and give part of the
gain back.

Kept in the tree only as an explicitly experimental hook, off by default, because
it is correctness-safe and never slower; it is **not** a weave advantage and must
not be enabled by the selector on this evidence. The useful takeaway for the next
items: attack the **communication** path, not the tile arithmetic.

---

## Item 2 — `WEAVE_V2_SIMT_PULL`: register-direct dispatch pull on B300

**Status: measured against `v0.2.9`; prediction met — kept as a per-shape knob (see the Decision
below), and since absorbed into upstream's own size-gated NVFP4 default (`81651f7` #174), so it is
no longer a weave advantage on that path.**

### Observation

Upstream v2 already implements the SIMT dispatch pull (`kUseSimtPull`): each token
is fetched with one remote round trip straight into registers, instead of chunked
TMA copies staged through the SMEM send buffers. Its host heuristic enables it by
default **only on CC 10.7** with packed FP4 weight stages. B300 is CC 10.3, so it is
**off for both precisions** — the code is present and unused here.

This is the register-direct pull optimization, already present in the v2 base.

### Prediction

The dispatch pull is a communication path, which item 1 suggests is where the time
actually goes. Removing the SMEM staging round trip should cut dispatch latency and
free shared memory for deeper TMA pipelines. Predicted **≥1% faster on the
small-hidden shapes** (35B-A3B H2048, 122B-A10B H3072), where dispatch is a larger
fraction of the call, and neutral-to-faster elsewhere.

Risk: the SIMT pull changes the register budget (`kNumDispatchRegisters` 96 vs 48,
epilogue 184 vs 208) and needs `num_token_bytes % 512 == 0`, which holds for all six
shapes in both precisions. If it is slower on the large-hidden shapes it stays a
per-shape choice, not a default.

### Measurement — EP2 (b300, 1024 tokens/rank, 9 rounds × 30 calls)

`WEAVE_V2_SIMT_PULL=1`, reference arm = installed upstream. Raw per-round data:
the `simt.jsonl` acceptance run.

| model | prec | EP | ratio base | ratio SIMT | gain | verdict |
|---|---|---|---|---|---|---|
| Qwen3.5-122B-A10B | fp4xfp4 | 2 | 0.9930 | 0.9614 | **+3.28%** | **WIN** (drift −0.37%) |
| Qwen3.5-35B-A3B | fp8xfp4 | 2 | 0.9850 | 0.9676 | **+1.80%** | **WIN** (drift −0.85%) |
| Qwen3.5-35B-A3B | fp4xfp4 | 2 | 0.9946 | 0.9835 | **+1.13%** | **WIN** (drift +154%, ratio stable) |
| minimax_m3 | fp4xfp4 | 2 | 0.9982 | 0.9799 | +1.87% | neutral — baseline ratio noise 15.8% |
| Qwen3.5-122B-A10B | fp8xfp4 | 2 | 1.0002 | 0.9923 | +0.80% | neutral |
| minimax_m3 | fp8xfp4 | 2 | 0.9939 | 0.9884 | +0.56% | neutral |

- **6/6 bitwise identical to upstream** (bitwise=1.0, max_abs=0.0), weight transform
  and buffer byte counts identical.
- **0/6 slower than upstream**, and no cell's gain is negative.
- 3 credible wins, the largest **+3.28%** on a clean baseline (drift −0.37%).

The `drift` column is the upstream arm's absolute movement between runs, i.e. how
much the box was loaded; it does not invalidate the ratio. The 35B fp4xfp4 run sat
at ~276 µs instead of ~109 µs because a co-tenant held the cards, yet its nine
upstream rounds spanned only 276.2–277.7 µs and its nine weave rounds 271.7–272.2 µs,
so the ratio is tight even though the absolute time is not comparable.

### Measurement — EP4 (same conditions)

| model | prec | EP | ratio base | ratio SIMT | gain | verdict |
|---|---|---|---|---|---|---|
| Qwen3.5-35B-A3B | fp4xfp4 | 4 | 0.9952 | 0.9589 | **+3.78%** | **WIN** |
| qwen38max | fp4xfp4 | 4 | 0.9944 | 0.9731 | **+2.19%** | **WIN** (drift +0.13%) |

### Measurement — EP4 fp8xfp4 (completes the 10-cell set)

| model | prec | EP | ratio base | ratio SIMT | gain (min) | gain (median) | verdict |
|---|---|---|---|---|---|---|---|
| Qwen3.5-35B-A3B | fp8xfp4 | 4 | 0.9959 | 0.9344 | **+6.58%** | +6.18% | **WIN** (drift −0.34%) |
| qwen38max | fp8xfp4 | 4 | 0.9966 | 1.0038 | **−0.71%** | −0.75% | **slightly slower** |

### Decision: **keep as a per-shape knob — not a blanket default.**

All 10 cells: **10/10 bitwise identical to upstream**, 6 credible wins
(+1.13%, +1.80%, +2.19%, +3.28%, +3.78%, **+6.58%**), 3 neutral, 1 unclear.
The prediction (≥1% on the small-hidden shapes) is met and exceeded — the largest
gain is on the smallest model at EP4, exactly where dispatch is the biggest fraction
of the call, and both the min-based and median-based estimators agree on every win.

**The one regression, reported in full:** `qwen38max` (H8192) fp8xfp4 EP4 ends at
ratio **1.0038**, i.e. **0.38% slower than upstream**, a −0.71% gain against the
knob-off baseline. Both estimators agree (−0.71% / −0.75%), so this is not an
artifact of one contaminated round. Its nine rounds were heavily co-tenant-loaded
for the first five (~2750 µs) and clean for the last three (~1150 µs); the clean
rounds give per-round ratios 1.0038 / 0.997 / 0.998, so the effect is small and
borderline, but it is consistently on the wrong side of 1.

This is exactly the risk written into the prediction: the SIMT pull trades SMEM
staging for register pressure, and at the largest hidden size with FP8 activations
that trade stops paying. **So `WEAVE_V2_SIMT_PULL` must be selected per shape, not
enabled globally.** Recommended on the evidence: H2048/H3072 both precisions and
both EP sizes, plus fp4xfp4 at H8192. Not recommended: fp8xfp4 at H8192 EP4.
A clean re-measure of that one cell is the outstanding follow-up.

Update (B200): on B200 NVFP4 the pull is now a **size-gated default** rather
than a manual per-shape choice — it is output-bit-identical, so it turns on automatically
at `>= 1024` tokens/rank and stays off below, gated only on sizes proven not to regress on
EP2 and EP4. This is still not a blanket default (short sequences keep upstream's TMA
pull). See "B200 NVFP4 defaults" above. The B300 fp8xfp4 H8192 EP4 regression above is
unaffected: the default applies to `nvfp4xnvfp4` only.

`minimax_m3` fp4xfp4 EP2 is marked **unclear**: its knob-off baseline had a
contaminated round (745 µs against ~353 µs), so the min-based gain (+1.87%) and the
median-based gain (−11.74%) disagree in sign. It needs a clean baseline before it
can be counted either way; it is not claimed as a win.

Note on the `drift!` wins: their absolute times were inflated by a co-tenant (the
35B EP4 run sat near 2× its clean time), yet the alternating rounds of each arm
stayed tight, so the ratio — and therefore the gain — is sound. Absolute µs are
never compared across runs.
