# SM10x_v2 (fp8xfp4) knob wiring

The public 14-knob surface (`weave_moe/mega/knobs.py`) is platform-generic. This file records
exactly what each knob does on the **v2_inference fp8xfp4** base (`csrc/apis/mega_moe_v2.cpp` →
`weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh`), which gears
are legal, and why the illegal ones are refused **before launch** instead of being dropped.

Every knob below is parsed and range-checked in `get_config_v2` / `get_block_config_v2` and then
forwarded as a kernel template argument, so a legal value change always produces a different
CUBIN. Nothing is read from `std::getenv` at launch time; all values come from `WeaveLaunchConfig`.

## Public knobs

| Knob | v2 gears | Default | Where it acts |
|---|---|---|---|
| `WEAVE_DISPATCH_ACTIVE_SMS` | `0=auto` (all SMs pull), `D=1..N-1` | `0` | `kActiveDispatchSMs`: which SMs run the remote pull loop |
| `WEAVE_DISPATCH_WARPS` | `0=auto` (4), `4`, `8` | `0` | `kNumDispatchThreads` |
| `WEAVE_REG_PULL_BYTES` | `0`, `512..4096` step 512, must divide the token row | `0` | `kRegPullBytes` register-direct pull |
| `WEAVE_V_HEAD` | `0=off`, `N=1..65536` | `0` | `kVHead`: head pull quota lent by the dispatch warps of SMs **outside** the pull set |
| `WEAVE_READY_GROUP_SIZE` | `0=full expert`, `1,2,4,8,16` | unset=`1` (native per tile) | `kReadyGroupSize`: L1 arrival readiness per N `BLOCK_M` tiles inside an expert |
| `WEAVE_DEDUP_MODE` | `0=off`, `1=on` | `0` | `kDedupMode`: per-warp 4-entry direct-mapped source-token cache; a hit copies payload+SF from the local ring slot |
| `WEAVE_GEMM1_CONFIG` | `BM[:STORE_BM[:BK[:STAGES[:EPI]]]]` | `0=auto` | tile shape, store height, pipeline depth, epilogue TMEM stages |
| `WEAVE_GEMM2_CONFIG` | same grammar | `0=auto` | L2 store height may differ; BM/BK/STAGES/EPI are shared |
| `WEAVE_SCATTER_OWNER` | `0` / `epilogue_only` only | `0` | native: the L2 epilogue warps issue the NVLink stores |
| `WEAVE_SCATTER_STAGING` | `1` / `smem` only | `1` | native: STSM shared-memory transpose before the row-contiguous store |
| `WEAVE_SCATTER_ACTIVE_SMS` | `0` only | `0` | no separate scatter SM subset exists |
| `WEAVE_SCATTER_WARPS` | `0` only | `0` | no separate scatter warp subset exists |
| `WEAVE_SCATTER_OWNER`/`STAGING` names | accepted as values | — | the runtime selector injects the names |
| `WEAVE_PRECISION_MODE` | `auto`, `fp8xfp4`/`0`, `fp8xfp8`/`2` | `auto` | the v2 base is chosen from the weight dtype; an explicit mode must name that dtype (`fp4xfp4` and `bf16` have no v2 kernel and are refused before launch) |
| `WEAVE_CU_WAVE_SPLIT` | `0` / `auto` / `off` only | `0` | SM10x has no CU wavefronts; any split request is refused before launch (MI308X/H20 only) |

### `WEAVE_V_HEAD`

`kVHead = N > 0` splits the received-token index space in two:

* helper warps — the `kNumDispatchWarps` dispatch warps of every SM with `sm_idx >= kActiveDispatchSMs`
  — interleave over the head region `[0, min(N * num_helper_warps, num_recv_tokens))` with stride
  `num_helper_warps`, so even a short head spreads across all helpers;
* the regular pull set keeps its strided order over `[head_end, num_recv_tokens)`.

Both use the same pull machinery (ring wait, batched pull, readiness publication), so the split is
purely an index partition. The non-dispatch SMs' MMA/epilogue warps still enter GEMM1 immediately;
only their otherwise-idle dispatch warps lend the quota.

**Legality gate:** `N > 0` requires `0 < WEAVE_DISPATCH_ACTIVE_SMS < num_sms`. With `0/auto` every SM
already pulls, so there is no idle dispatch warp to lend and the request is refused with that reason.

### `WEAVE_READY_GROUP_SIZE`

The v2 base already publishes arrival per `BLOCK_M` tile (`l1_full_count`, padded by the expert's
last token). An unset knob keeps that native `N=1` behavior. Explicit `0` is the public
**full-expert** gear. `N>1` makes a tile wait for the rest of its N-tile group **inside the same
expert** (bounded by `task_info.num_m_blocks`, so the wait can never run past the expert into a tile
that does not exist).

**Legality gate:** grouped/full-expert gears (`0,2,4,8,16`) require `num_shared_experts == 0`
(shared L1/L2 tasks are published by a separate mainloop that does not use the routed arrival
counters). Explicit `1` names the native per-tile gear.

### `WEAVE_DEDUP_MODE`

`1` enables a per-warp, 4-entry direct-mapped cache keyed by `(src_rank, src_token_idx)`. On a hit the
payload TMA load and the SF words are read from the **local** ring slot of the earlier pull instead of
crossing the interconnect again. The per-topk weight is still read from the source rank because it
differs per expert hit. A cached slot is only reused while it is in the same ring generation and
strictly below the current pool index, so it can never read a slot that a later generation overwrote.

Default is `0`: cross-GPU pull deduplication measured **−3.9%** (RACE_COMMON), so it is opt-in.

**Legality gate:** `1` requires `WEAVE_REG_PULL_BYTES=0` and a single-token pull batch
(`num_hidden_bytes > 4096`). The register-direct pull path and multi-token batches have no dedup
implementation and are refused rather than silently ignored.

### `WEAVE_GEMM1_CONFIG` / `WEAVE_GEMM2_CONFIG`

Grammar `BM[:STORE_BM[:BK[:STAGES[:EPI]]]]`, `0`/`auto`/empty fields keep the heuristic value.

* `BM` ∈ `{16,32,64,80,96,128,160,192,240}` (`layout::inference::kCandidateBlockM`).
* `STORE_BM % 8 == 0`, `STORE_BM <= BM`, `(BM/2) % STORE_BM == 0`. **L1 and L2 store heights may differ.**
* `BK` ∈ `{128, 256}`.
* `STAGES` ∈ `2..max_stages` (the SMEM budget); an explicit value above the budget is refused.
* `EPI` ∈ `0..4`, `0 = auto = 2`: number of TMEM accumulator stages the epilogue pipelines over.
  The UMMA accumulator owns `BLOCK_M` TMEM columns per stage (A/B are swapped) plus the SFA/SFB
  columns; the aligned total must fit 512, so large `BLOCK_M` caps `EPI` (e.g. `BM=240` allows
  `EPI<=2`, `BM=16` allows `EPI<=4`). Illegal combinations are refused before launch.

**Heterogeneous L1/L2 — evaluated and refused where the structure forbids it:**

* `BM` must match: L1 and L2 share one pool-block ring and one `l2_full_mask` per ring block, so both
  phases must tile M identically.
* `BK` must match: both phases share one SMEM stage ring (`smem_a/smem_b/smem_sfa/smem_sfb` are sized
  by a single `BLOCK_K`) and one UMMA instruction descriptor.
* `STAGES` must match: L1 and L2 tasks alternate through that one shared pipeline ring.
* `EPI` must match: both phases share the TMEM accumulator stage sequence and its full/empty barrier
  arrays; a phase-local depth would make their pipeline phases disagree.
* `STORE_BM` **is** independently settable and is the supported heterogeneous gear.

Each refusal names the constraining structure in the exception text.

### Scatter family — native gears only

The v2 fp8xfp4 L2 epilogue loads TMEM with `tcgen05.ld.16x256b`, whose per-lane layout is
column-major, then uses `stmatrix.trans` into shared memory so each lane can read a row-contiguous
`float4` and issue one NVLink store. Consequently:

* `WEAVE_SCATTER_OWNER=comm_only` is refused: there is no scatter queue, and the dispatch warps are
  committed to workspace cleanup plus the closing NVLink barrier after the pull phase.
* `WEAVE_SCATTER_STAGING=reg` is refused: skipping the STSM transpose would require a register/shuffle
  transpose of the TMEM load layout, which this base does not implement.
* `WEAVE_SCATTER_STAGING=hbm` is refused: HBM pre-accumulation of duplicate return rows is a measured
  regression (RACE_COMMON "在 HBM 里合并返回行").
* `WEAVE_SCATTER_ACTIVE_SMS>0` and `WEAVE_SCATTER_WARPS>0` are refused: they throttle a comm-warp
  scatter subset that only exists under `comm_only`.

The native gears (`epilogue_only`, `smem`, `0`, `0`) are accepted both as numbers and as names.

## Named configuration items (B3D/B3P optimizations, no private bitmask)

The B3D/B3P optimizations and diagnostic policies are exposed as named, host-validated items rather
than the retired `WEAVE_B3DOPTS` mask. Defaults are the measured-best automatic policies.

| Item | Values | Default | Effect |
|---|---|---|---|
| `WEAVE_PULL_LOCATE` | `0` walk expert slots, `1` prefix locate, `2` auto | `2` | auto uses the two-level prefix locate only when `num_recv_tokens <= kNumGlobalWarps` (decode), where the linear walk's dependent shuffle-add chain is not amortized |
| `WEAVE_PULL_CHAIN` | `0` serialized chunk chain, `1` all chunks in flight, `2` auto | `2` | auto enables the chain only when it costs no TMA pipeline stage (it needs one SMEM slot per payload chunk) |
| `WEAVE_WEIGHT_L2_HINT` | `0` EVICT_NORMAL, `1` EVICT_FIRST on decode tiles | `1` | decode tiles (`BLOCK_M<=32`, `num_tokens<=8`) stream weights/SF at EVICT_FIRST so the weight stream does not force write-back of the dirty lines the protocol's L2 flush left behind |
| `WEAVE_SCHED_SCAN_MODE` | `0` full scan, `1` stop at owner, `2` scan twice (diagnostic), `3` register-cached offsets, `4` SMEM-cached offsets | unset: 3 for <=256 experts/rank, else 4 | removes the per-task warp prefix sum from `create_task`; all five are bitwise equivalent |
| `WEAVE_SPIN_BACKOFF_NS` | `0..1000000` | `0` | optional `__nanosleep` in global-arrival polls; used for power-wall experiments, not a default speed claim |
