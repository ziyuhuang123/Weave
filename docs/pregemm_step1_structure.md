# Large-prefill fp8xfp4 GEMM: structural comparison and measured efficiency

Step 1 of the large-prefill GEMM work. Base commit `5d0300d`. No kernel change yet — this
records the comparison, the measurements, and the estimate that gates the implementation step.

Reference kernel: a hand-written persistent 2-CTA MoE prefill megakernel for the same GPU
(b300, sm_103a, 148 SMs), fp8 inputs, per-row activation scales and per-tensor weight scales.
Our kernel: `v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh`, MXFP8 x MXFP4 with
1x32 UE8M0 block scales.

## 1. The reported utilization gap is mostly a clock-normalization artifact

The campaign's "43-45% tensor utilization" for large prefill is
`compute_roofline_us / measured_us`, where the roofline uses the **nominal** 2.032 GHz peak
(148 SM x 8192 fp8 MAC/cycle/SM = 4.927 PFLOP/s).

ncu on the actual kernel (single rank, no cross-rank traffic, Qwen3.8-Max shapes, S=32768,
real expert histogram, random data, cold L2):

| counter | value |
|---|---|
| `Duration` | 12411.6 us |
| `gpc__cycles_elapsed.avg.per_second` | **1.480 GHz** |
| `sm__cycles_elapsed.avg` | 18,344,942 cycles |
| `sm__pipe_tc_cycles_active.avg` | 14,189,911 cycles -> **77.35%** |
| `Compute (SM) Throughput` | 77.35% |
| `Issue Slots Busy` | 17.51% |
| `Memory Throughput` / `DRAM` / `L2` | 51.41% / 37.32% / 47.82% |
| `sm__inst_executed_pipe_tensor.sum` | 10,014,720 |
| `lts__t_bytes.sum` / `dram__bytes.sum` | 173.68 GB / 35.53 GB |
| local / shared spilling requests | 0 / 0 |

The instruction count matches the analytic UMMA count exactly
(26080 L1 tiles x 256 + 52160 L2 tiles x 64 = 10,014,720), which validates the tile accounting.

Analytic ideal elapsed cycles per SM = 1,018,183,680 / 74 = 13,759,239, so the kernel reaches
**75.0% of ideal tensor-core cycles**. Normalizing the roofline ratio to the measured clock
gives the same answer: 55.43% x 2.032 / 1.480 = 76.0%.

The reference kernel runs its GEMM phase at 1.36-1.50 GHz with 81-95% tensor-active, and its
whole layer at ~79% tensor-active and ~1.417 GHz mean clock. Comparing the clock-independent
product `tensor_active x clock` (useful MAC per second per SM):

- ours, single-rank GEMM: 0.7735 x 1.480 = **1.145**
- reference, whole layer: 0.790 x 1.417 = **1.119**
- reference, MoE plateau: 0.928 x 1.385 = **1.285**

So the two kernels are within ~12% of each other in the GEMM plateau, not a factor of two.
Low issue-slot occupancy (17.5%) is expected for an async-MMA kernel and is not itself a defect.

## 2. Structural comparison

Ideal MMA cycles per tile, both kernels: `(K/128) x 4 x (N_tokens/2) = K x N_tokens / 64`.

| item | ours (fp8 x fp4) | reference (fp8 x fp8) | verdict |
|---|---|---|---|
| scaling format | 1x32 UE8M0 block scales, SF staged into TMEM by UTCCP | per-row activation x per-tensor weight scale, applied in the epilogue; `kind::f8f6f4`, no SF operand | **cannot adopt** (precision must not change) |
| UTCCP per 128-K | 3 (SFA 2 + SFB 1) | 0 | consequence of the format; not counted by the tensor-instruction counter |
| TMEM | `BM*2 + SFA 8 + SFB 4`, BM=240 -> 492 of 512 | 512 columns, two 256-column accumulators, no SF | consequence of the format |
| token tile height | 240 (TMEM-limited) | 256 | worth 1-2% by prior measurement; 256 needs 1 epilogue stage, losing MMA/epilogue overlap |
| weight bytes | fp4, 0.5 B/elem (unpacked to 1 B in SMEM) | fp8, 1 B/elem | **ours is better**: 23% fewer global bytes/MAC |
| cluster / threads | 2 CTA, 512 threads | 2 CTA, 512 threads | same |
| warp roles | 4 dispatch + TMA-A + TMA-B + MMA + scheduler + 8 epilogue | TMA-A + TMA-B + MMA + scheduler + 8 epilogue + 4 guest ops | same GEMM skeleton |
| MMA issuer | leader CTA, one lane via `elect_one_sync` | rank 0, warp 2, lane 0 | same |
| ring | 6 stages x 1 k-block (33296 B/stage) | 3 stages x 2 k-blocks (65536 B/stage) | same 6 k-blocks in flight; halving barrier count via BLOCK_K=256 measured **+2.57% slower** |
| ring continuity across tiles | continuous (`stage_idx`/`phase` at kernel scope) | continuous | same |
| accumulator double buffer | 2 stages | 2 halves | same |
| early accumulator release | after last TMEM load | after last TMEM load | same, and already optimal in both |
| scheduler run-ahead | 2 slots | 16-slot queue throttled to depth 2 | same effective depth |
| operand multicast | activations multicast, each byte fetched once | both operands split, each byte fetched once | equivalent |
| ragged M | shrinks `UMMA_N` to `align(valid_m,16)` | computes all 256 rows, predicates stores | **ours is better** |
| L1:L2 claim order | strict 1:1 | 8 FC1 claims per FC2 step (priority) | already measured as a regression; do not repeat |
| **waiting on a dependency** | **hard spin** (per-tile token counter, per-k-block L2 mask) | **claims other independent tiles as filler**, `nanosleep` backoff | **live candidate** |
| **dependency flag polling** | **global counter read per tile / per k-block** | **bitmask cached per producer, polled once per m-block/wave** | **live candidate** |
| weight re-read across m-blocks | 2.32x re-read measured previously | N-group-outer / M-inner order, 4-tile groups | our N-outer swizzle group is already 4; **Dual-M weight reuse is unimplemented** |
| FC2 combine | separate pass through a combine buffer | fused bf16 atomic add in the epilogue | already measured as a regression on other models; do not repeat |

## 3. Per-tile memory accounting (cluster, per 128-K)

| quantity | ours (BM=240, fp4 weights) | reference (256 tokens, fp8 weights) |
|---|---|---|
| MAC | 7,864,320 | 8,388,608 |
| ideal cycles | 480 | 512 |
| global -> SMEM bytes | 47,104 | 65,536 |
| **global bytes / MAC** | **0.005990** | **0.0078125** |
| SMEM -> tensor bytes / MAC | 0.011979 | 0.011719 |
| extra SF SMEM -> TMEM | 1536 B | 0 |

Measured sensitivity on this GPU: BM 240 -> 128 raises global bytes/MAC by 30.4% and time by
20.4% (12078 -> 14541 us, same total ideal cycles), i.e. **d(time)/d(traffic) ~ 0.67**.

## 4. Estimate

Recoverable bubble = 100% - 77.35% = 22.65% of cycles. At the power wall, raising tensor
activity also lowers the clock, so time gain is smaller than the utilization gain:

- tensor-active 77.35% -> 90% with clock 1.480 -> 1.40 GHz: throughput +10.1%, **time -9.2%**
- same utilization gain with clock held at 1.480 GHz: throughput +16.3%, **time -14.0%**

Only three differences are both live and portable: filler work during dependency waits,
bitmask-cached dependency flags, and weight reuse across m-blocks. Prior per-phase attribution
on a different GPU put dependency waits and inter-task gaps at ~7% and weight re-read at ~5.6%
of runtime; those overlap and do not transfer directly to this GPU.

The matched-shape single-rank run (reference kernel's own H/I/E/top-k and rows-per-expert) and
the explicit warp-stall breakdown are the two measurements that decide whether the sum clears
the 10% gate. Until they land, the honest estimate is **9-14%, straddling the gate**.

## 5. Step-2 outcome: the phase-serialization lever was implemented and measured, and it loses

The nsys 200 kHz timeline (200 us bins, single rank, S=32768, BM240) splits the window as

| segment | duration | tensor active | HBM read | clock |
|---|---|---|---|---|
| dispatch + L1 | 0-4000 us | 72-88% | 26-36% | 1.35-1.50 GHz |
| L1/L2 plateau | 4000-9400 us | 85-93.5% | 14-27% | 1.40-1.46 GHz |
| L2 tail (L1 exhausted) | 9400-11400 us | 68-75% | 13-20% | 1.53-1.56 GHz |
| **combine (after grid sync)** | **11600-12450 us** | **0.0%** | **80-82%** | **2.032 GHz** |

so the GEMM main loop is already at ~97% of its ideal cycles and the remaining tensor idle is
the serial combine tail (~7%) plus dependency bubbles. Three candidates were built against that:

* **P1** - per-token publish counters replace the grid sync; each L2 epilogue releases its N block
  into the destination token's counter, the combine reduces a token when its count is reached.
* **p1d** - same, but the publish drops the per-thread `fence.acq_rel.sys` (the CTA barrier plus a
  cumulative release reduction is what the L1 notify already uses) and selects GPU scope when the
  counter lives on this rank, `.sys` only for peers.
* **p1c** - same publish, but the reduction runs on the dispatch warps, which are idle from the end
  of the pulls (~1/3 of the window) to the end of the kernel, using the freed send-buffer SMEM.

Same-card sandwich, one process per arm, real histogram, random data, CUDA graph, 256 MiB L2 flush
before every timed replay, 7 reps (min-of-mins is the statistic; medians carry co-tenant drift):

| arm | min us | vs base | output sha256 | hist | finite |
|---|---|---|---|---|---|
| base | 11946.00 | 1.000 | `b795089ab973feef...` | ok | ok |
| p1d | 13764.99 | **1.152** | identical | ok | ok |
| p1c | 15837.94 | **1.326** | identical | ok | ok |
| base (repeat) | 12488.56 | 1.045 | identical | ok | ok |

The first P1 version (system fence + `.sys` reductions everywhere) was **3.16x slower**; fixing the
scope brought it to 1.15x, still a regression. All candidates are **bitwise identical to base** and
stable across graph replays, so they are numerically inert; register/spill usage matches the
pristine base at the same shape and toolchain (BM240: 0 spill; BM128: 32 B, which the base also has).

Why it loses, with the arithmetic that matches the measurement:

1. **Publish cost.** 240 rows per L2 CTA-task means 8 release reductions from one warp, ~2400 cycles,
   times ~1057 L2 tasks per CTA = **~1.8 ms**, against a combine tail worth only **~0.9 ms**.
2. **Readiness is late.** With top-k=10 over 512 experts a token waits for its *slowest* expert, so
   readiness lands at ~90% of the GEMM window. The combine can only overlap the last ~10% (~1.1 ms),
   and its 5.37 GB of reads spread over that window is 4.9 TB/s on top of the GEMM's own ~2 TB/s,
   which exceeds HBM peak. The overlap is bandwidth-limited even before the publish cost.

**Conclusion: "overlap the combine tail" is not a free lunch in this kernel structure.** The
hand-written reference avoids the tail entirely by reducing into the output with atomics in the
epilogue, which is on the campaign's do-not-repeat list (it regressed other models). The tile
structure itself has ~3% left, not the 35 points the raw utilization numbers suggested.

## 6. The other predicted lever (L2 epilogue barrier back-pressure) is also neutral

The L2 epilogue issues `WG_BLOCK_M / STORE_BLOCK_M_L2` store blocks per warpgroup, each with two
warpgroup barriers, and `barrier` is 24.7% of the measured warp stalls. Raising the store height
should cut those barriers. It does not pay:

| arm | instance hash | stages | STORE_BLOCK_M_L2 | min us | vs default |
|---|---|---|---|---|---|
| default | `12ce8174...` | 6 | 48 | 7201.95 | 1.000 |
| 96 rows | `c69d2f44...` | **5** | 96 | 7398.01 | **1.0272** |
| 24 rows | `1f395a94...` | 6 | 24 | 7170.52 | 0.9956 |
| default repeat | `12ce8174...` | 6 | 48 | 7225.97 | 1.003 |

(qwen38max, S=16384, BM=192, one card, 9 reps, all four arms bitwise identical.)

Halving the barriers by doubling the store height costs a pipeline stage (6 -> 5) and loses 2.7%;
halving the store height doubles the barriers and gains 0.44%, which is inside the 0.33% spread
between the two default arms. **Barrier count is not the binding constraint; pipeline depth is.**

Measurement hygiene note: this entry point takes store heights only from the `WEAVE_GEMM1_CONFIG` /
`WEAVE_GEMM2_CONFIG` tuples passed through the **Python config dict** (`mega_moe_v2.cpp:202`).
Three earlier probes - `WEAVE_STORE_BLOCK_M_L2` in the environment, the same key in the config dict,
and `WEAVE_GEMM2_CONFIG` in the environment - all produced the *same* JIT instance hash on every arm,
i.e. no-op builds whose apparent differences were pure noise. Every arm now prints its instance hash
and full template argument list, and a knob verdict is only accepted when those differ.

## 7. Re-testing the combine tail: the publish cost was real but was not the binding constraint

Section 5 attributed the failed per-token combine overlap to its publish path: one counter per token
row meant `BLOCK_M/32` release reductions per L2 CTA task, ~1.8 ms against a ~0.9 ms tail. That cost
is avoidable, and avoiding it still does not produce a win. Three candidates were measured on
a single B300 card, qwen38max EP1 S=16384 (host picks BLOCK_M=192), 9 reps, same-card
`base -> cand -> base -> cand` sandwiches, two rounds each:

| candidate | mechanism | cand/base (min-of-mins) |
|---|---|---|
| E1 | per-**expert** publish + combine on the idle dispatch warps | **1.1963** |
| E1d | per-expert publish + combine kept on the epilogue warps, static stride | **1.0207** |
| E2 | E1d + batched **dynamic** combine work queue | **1.0105** |

E2 was also run on the GOAL's own large-prefill tile (kimi_hw E=64/K=8/H=7168/I=2048, S=16384 ->
2048 rows/expert -> host picks **BLOCK_M=240**): cand/base **1.0109** over 8 arms, same direction,
all bitwise identical (`9e17581affd82d26`), `STACK:56` and zero spill on both trees, cubin 222968 vs
218480.

All arms of all three candidates were **bitwise identical to the baseline** (`y_sha256` equal and
stable across graph replays), with `REG:128 STACK:88 LOCAL:0` and **zero spill**, matching the
pristine baseline instance for the same shape and toolchain. The binaries really differ (E1 cubin
357496 vs 356296; E1d/E2 374200/374064 vs 356296, and distinct JIT instance hashes), so none of these
is a no-op build. For E1 there is a stronger runtime proof: `kCombineOnDispatch` compiles the
epilogue combine out entirely, so the dispatch reduction is the *only* writer of `y` -- bitwise
correct output therefore proves the new path executed.

### What each step isolated

1. **Publish granularity.** One counter per expert instead of per row cuts the atomics from
   `rows x kHidden/128` (~21 M) to `L2 tasks x 2 CTAs` (~104 K), a 201x reduction, ~90 us on this
   shape. E1d confirms the publish path is no longer the problem: it is 1.0207, not 1.15-1.33.
2. **Where the reduction runs.** The dispatch warps are idle for ~2/3 of the window, but they own
   only the 16 KiB send buffer while GEMM holds `smem_a/smem_b`. Four warps x two stages forces a
   1 KiB chunk, i.e. 160 TMA loads of 1 KiB per token against the baseline's 20 of 8 KiB -- 8x the
   transactions and 16x the exposed per-chunk latency. Registers block the other escape: an 8 KiB
   chunk needs 128 accumulator registers and the dispatch budget is 96 (epilogue 160, non-epilogue
   88; the three sum to exactly the 64512 CTA cap). **Both SMEM and registers cap the chunk size, so
   the idle warps cannot reduce as efficiently as the busy ones.** That is the 17.6 points between
   E1 and E1d.
3. **Work distribution.** With a static token stride the critical path is `max(T_sm) + per-SM share`:
   an SM that finishes its GEMM early reduces its own share early and then waits, so starting early
   buys nothing. A batched dynamic cursor (one `atomic_add` per 4 token-chunks) lets early SMs absorb
   the late ones' share. It recovers ~1 point (1.0207 -> 1.0105), which shows the SM-finish dispersion
   is real and capturable -- but it is worth ~1%, less than the ~2% the per-expert readiness check costs.

### Correction to the earlier record

`Dual-M` was listed in the previous wrap-up as "measured and rejected". It was never implemented or
measured: the step-1 analysis calls it the only live structural lever, while the candidate table
rejects it **by analogy** to BN256, not by measurement. Its status is "not implemented, not measured".
The other three do-not-repeat entries are backed by earlier measurement and were not touched:
proportional L1:L2 scheduling (-8.10% on qwen38max S=16384 over 30 cells x 5 alternating rounds,
because L1's K is 4x L2's so a 1:2 coupling stalls L2 on the L1 feed mask), BN256 (structural
regression plus an unresolved race), and atomic combine.

### Bottom line

The combine tail is ~6% of the window and is the largest single piece of tensor idle time, but every
attempt to overlap it costs at least as much as it saves, for three independent and now-measured
reasons: the idle warps cannot stage large enough chunks (SMEM + registers), the busy warps must poll
per-expert readiness, and the capturable SM-finish dispersion is only ~1%. The kernel is restored to
the baseline; the exploration is preserved in git history and in the raw per-arm jsonl kept with this
task's measurement artifacts (runs `e1`, `e1d`, `e2`, `e2_bm240`).
