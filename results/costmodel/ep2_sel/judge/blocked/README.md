# Why one B300 EP2 judge cell is still unmeasured (Kimi-K3 prefill 16K)

Everything here is judge output (`judge_moe.py`, version `f0a21e2bea05`) or a one-card debug
probe. No number in this directory is a performance claim; they are failure records and memory
accounts. The **17 measured cells** and their audit are in the parent directory
(`audit_17cells.json`).

Three of the four cells this file used to describe are now measured. What unblocked them was
adopting SEL_km `5b9b506` (cherry-picked here as `ee66505`): the opt-in
`WEAVE_REFERENCE_ON_CPU=1` path sinks the raw operands that the judge worker only reads in its
**non-timed** FP32 reference to host memory. It is a package-side change — the judge calls
`transform_sf_into_required_layout` and `transform_weights_for_mega_moe`, so no judge file was
touched. `tests/test_reference_on_cpu.py` pins bit-exactness of the weight hash, both
transforms' values and strides, per-expert dequantisation and the FP32 SwiGLU reference output,
and that the default (unset) path keeps the GPU raw operands and the L2 alias.

| cell | before | after |
|---|---|---|
| kimik3 prefill 4K | 12 identical ~20 MiB shortfalls | measured 15835.32 µs, cos 0.999575 |
| kimik3 prefill 8K | `rand` OOM, 7.00 GiB requested / 3.49 free | measured 31010.29 µs, cos 0.999578, first attempt of its lease |
| qwen38 prefill 16K | 23 attempts, last at `isfinite(y.float())` | measured 29953.49 µs, cos 0.999690 |
| **kimik3 prefill 16K** | `rand` OOM | **still blocked**, now at the judge's own finite check |

A second package-side step (SEL_km `8813795`, cherry-picked as `35c84ce`) then moved the
*discarded duplicate* fp8 activation to host under the same opt-in switch: when
`WEAVE_REFERENCE_ON_CPU=1` and the call is the unpacked-ue8m0-gran32 one, the first return value
is `.cpu()` while the scale stays on the GPU. The packed call — the real kernel input — and the
default unset path are untouched. With both steps the worker gets past the weights, the
activations, the 19.040 GiB symmetric buffer **and** `y`; all 12 candidates now fail at the same
non-timed point, `torch.isfinite(st["y"].float())`, asking **1.75 GiB with 1.19–1.20 GiB free**
(`judge_prefill16k_kimi_dupfree.jsonl`, `kimi16k_dupfree.log`). Extra out-of-timing trims
(`NCCL_CUMEM_ENABLE=0 NCCL_BUFFSIZE=262144 NCCL_MAX_NCHANNELS=1 CUDA_MODULE_LOADING=LAZY`) raised
the free amount from ~1.05 to 1.19–1.20 GiB; **~0.55 GiB is still missing**.

## The card budget

Each B300 card carries a co-resident inference service using **227 GiB** of the 267.69 GiB
visible to a worker, leaving **~40.5 GiB** (card 7 ~41.1 GiB).

Two further consumers are structural, not transient neighbours:

* **The judge orchestrator holds ~718 MiB per card for the whole run.** `judge_moe.py:340`
  probes each card with `torch.cuda.set_device(loc); torch.zeros(16, device=cuda:loc)`, creating
  a CUDA context in the *orchestrator* process alongside both workers. Six consecutive Kimi-K3
  4K attempts in one lease all reported exactly one foreign process of `718.00 MiB` and exactly
  `5.23 GiB is free` against a `5.25 GiB` request — a systematic ~20 MiB shortfall, not luck.
* **The peer rank's mapping shows up as ~680 MiB on the local card.** In the Kimi-K3 16K failure
  record the second "foreign" process (`Process 1474696 has 680.00 MiB`) is this run's own
  rank-1 worker, not another race's counter job. EP2 symmetric memory always costs this.
  (This corrects the earlier reading of that line as a w2 counter job.)

`gpu_share.sh` grants a lease at ≥30 GiB free and does not reserve it, so a transient neighbour
can still land mid-lease; `work/run_judge_guarded.sh` waits (never kills) for foreign compute
processes and re-checks free memory before starting.

## Kimi-K3 prefill 16K: the measured account

One-card probe with `WEAVE_REFERENCE_ON_CPU=1`, `expandable_segments`, EP2 shape
E896 K16 H7168 I3072, `tmax=65536` (aligned 67200). Files:
`probe_mem_kimi16k_rawcpu_nt262144.json`, `probe_mem_kimi16k_rawcpu_nt196608.json`,
`probe_kimi16k_rawcpu.log`.

Resident after `del xs` + flush + `empty_cache`, i.e. exactly what the worker holds when the
judge asks for the symmetric buffer and `y`:

| component | before `35c84ce` | after `35c84ce` |
|---|---:|---:|
| transformed kernel operands (l1_w 9.19 + l1_sf 0.573 + l2_w 4.59 + l2_sf 0.287) | 14.643 | 14.643 |
| `x8` (fp8 activations, 1 B/elem) | 1.750 | 1.750 |
| **second cast's fp8 output, bound to `_` and never read again** | **1.750** | **0 (host)** |
| `xsf` (packed ue8m0 int32) | 0.055 | 0.055 |
| `xsu` (unpacked ue8m0 fp32) | 0.219 | 0.219 |
| `flush` (256 MiB L2 flush, protocol) | 0.238 | 0.238 |
| **PyTorch resident** | **18.654** | **16.904** |

Both columns are at the protocol `ntok=262144`; the probe files
`probe_mem_kimi16k_rawcpu_nt262144.json` / `…_nt196608.json` record the before-state at both
trace lengths (18.654 / 17.711 GiB).

18.654 GiB is exactly the `18.65 GiB is allocated by PyTorch` in the judge's own OOM text
(`judge_prefill16k_kimi_blocked.jsonl`, `kimi16k_rawcpu_r0_oom.log`), so the probe reproduces the
worker's state. With the raw operands on host, the transform peak is 29.285 GiB and the `rand`
peak 28.643 GiB — both fit; the cell no longer dies in the activations.

Then the judge asks for, in order: symmetric buffer **19.040 GiB**, `y` **0.875 GiB**, and per
candidate per window `torch.isfinite(st["y"].float())` — an fp32 copy of the bf16 output,
**1.750 GiB** (`judge_worker.py:230`).

Single-card headroom at that point (probe, before `35c84ce`): needed 21.665 GiB against 21.185
free → **−0.480 GiB**; with the duplicate freed, **+1.270 GiB**. In the real two-rank run the
worker also carries CUDA context + NCCL, the orchestrator 0.70 GiB and the peer mapping 0.66 GiB.

Observed progression, all with the unmodified shared judge:

| run | package state | failure point |
|---|---|---|
| `judge_prefill16k_kimi_blocked.jsonl` | `ee66505` (raw on host) | `y` (`:216`): 896.00 MiB requested, **417.31 MiB free**, worker 38.82 GiB |
| `judge_prefill16k_kimi_dupfree.jsonl` | `+35c84ce` (duplicate on host) + extra NCCL/context trim | `isfinite` (`:230`): **1.75 GiB requested, 1.19–1.20 GiB free**, 12/12 candidates |

**A further hypothesis was tested and falsified.** The peer rank's ~682 MiB on the local card
was assumed to be NCCL's P2P transport, so `NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=0` was added on
top of every other trim and the cell re-run twice (cards 0/1 and 2/3). The
`Process <rank1> has 682.00 MiB` line is **unchanged**, and all 12 candidates still fail at the
finite check asking 1.75 GiB with 1.04–1.05 GiB free
(`judge_prefill16k_kimi_nop2p.jsonl`, `kimi16k_nop2p.log`). So that footprint is not NCCL P2P —
most likely the context `symm_mem` rendezvous creates for the peer mapping. Stopped per the
plan's stop condition instead of stacking more environment variables. A control in the same
lease confirms these out-of-timing switches do not perturb a measured cell: Qwen3.8 decode bs1
with the same switches gives **90.87 µs, cos 0.9995895188** — cos identical to the no-switch run
(0.999590) and the median within 0.97% of its 90.0 µs (`judge_ctrl_nop2p_qwen_dec1.jsonl`).

**`--ntok 262144` is mandatory for this cell; shortening it is not available.** `setwin` uses
`a = off + (0 if rank == 0 else split(S, 0))`, so the 16K window at `off=131072` reads
`x8[196608:262144]` **on rank 1**. Per-rank requirements: off=0/rank0 → 65536, off=0/rank1 →
131072, off=131072/rank0 → 196608, off=131072/rank1 → **262144**. An attempt at `--ntok 196608`
was run and falsified the idea: rank 1 raised in `setwin`'s `copy_` (65536 rows vs 0) *before*
its `dist.barrier()`, rank 0 entered the barrier, and the orchestrator — which reads rank 0
first — hung for the whole 600 s lease with a 0-byte JSONL. So a too-small `--ntok` is not even
a clean failure. (The decode/4K/8K `--ntok` arithmetic in the parent directory is unaffected.)

**Nothing left on the package side is reducible.** The raw operands and the discarded duplicate
are already on host; the transformed operands, `x8`/`xsf`/`xsu`, the 256 MiB flush, the symmetric
buffer and `y` are all either kernel operands or protocol-mandated. The one remaining consumer
is judge code:

* `judge_worker.py:230` — `torch.isfinite(st["y"].float()).all()` materialises an fp32 copy of
  the whole bf16 output, **1.750 GiB** per candidate per window, against 1.19–1.20 GiB free.
  `torch.isfinite(st["y"]).all()` on bf16, or a chunked check, needs no extra memory:
  bf16 → fp32 adds no NaN/Inf information. SEL_km's candidate patch
  `SEL_km/judge/judge_worker_bf16_isfinite.patch` is exactly that one line; it is not applied to
  the shared judge (still SHA256 `87fa18f0…f22`), so this cell stays unmeasured.

The other judge-side waste, `judge_worker.py:130` binding the second cast's fp8 output to `_`,
is now handled from the package by `35c84ce` under the opt-in switch, so it no longer needs a
judge change.

## Package-side peaks that were fixed (all outside the timed region)

* `339a396` — the weight/SF transforms ran whole-table `torch.stack` / reshape, leaving
  **reserved 37.162 GiB with 28.137 live** and a transform peak of 36.463 GiB. Group-chunked
  (≤256 MiB transient, same values and strides): reserved **29.619**, peak **28.674**.
* `43ec568` / `503db62` — `per_token_cast_to_fp8` is row-chunked (8192 rows) and hands cached
  blocks back before a huge cast, so its outputs do not split the caller's freed fp32 segments.
* `ec3e607` — symmetric memory is a driver-level allocation and cannot draw on PyTorch's cached
  free blocks, so the multirank path releases the cache before the rendezvous.
* `ee66505` (from SEL_km `5b9b506`) — opt-in host retention of the reference-only raw operands:
  **17.227 GiB** (Kimi-K3) / **7.500 GiB** (Qwen3.8) of GPU resident released.
* `35c84ce` (from SEL_km `8813795`) — under the same switch, the unpacked-ue8m0-gran32 cast's
  first return value (the duplicate the judge binds to `_` and never reads) goes to host:
  a further **1.750 GiB**, taking the Kimi-K3 16K resident from 18.654 to **16.904 GiB**.
* `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` — with the plain caching allocator, `xs`
  and the cast outputs split each other's segments, so `empty_cache` could not return
  **5.45 GiB** (Qwen 16K) / **7.7 GiB** (Kimi 4K) even though it was free. Expandable segments
  unmap it: reserved-but-unallocated drops to **37.86–79.86 MiB**.
* `NCCL_NVLS_ENABLE=0 NCCL_BUFFSIZE=1048576 NCCL_MAX_NCHANNELS=2 NCCL_MIN_NCHANNELS=1
  NCCL_PROTO=Simple` — the worker's non-PyTorch overhead was ~1.75 GiB while a plain CUDA
  context is ~0.6 GiB, i.e. NCCL held ~1.15 GiB. NCCL carries only `dist.barrier()` /
  `all_gather(stats)`, both outside the timed region; the MoE kernel uses its own
  symmetric-memory P2P. Trimming it to ~1.0 GiB is what let Kimi-K3 prefill 4K through.

With `expandable_segments`, an allocation that does not fit becomes a long 20 MiB map-retry loop
rather than a clean OOM, which is what consumes a lease when a cell does not fit
(`kimi16k_rawcpu_r0_oom.log`).

## What would unblock the last cell

1. **Judge worker, one line**: `torch.isfinite(st["y"]).all()` instead of
   `torch.isfinite(st["y"].float()).all()` (or a chunked check). That removes the 1.750 GiB fp32
   copy against 1.19–1.20 GiB free, and leaves the timed launches, routing, candidates, buffer
   and graph capture untouched. SEL_km's `judge_worker_bf16_isfinite.patch` is this change;
   it needs J0 to adopt it, after which this cell can be re-run on the unmodified shared judge.
2. `gpu_share.sh`: reserve the granted memory, or release the queue lock during the 30 s retry
   sleep (a job that cannot acquire cards currently holds the lock and starves every other
   worker), and stop leaking card-lock fds into `nsys --start-agent`.

## Falsified: sinking the BF16 input `xs` inside the unpacked cast (SEL_km 00:56Z plan)

SEL_km proposed that the second `per_token_cast_to_fp8` call leaves the full BF16 `xs`
(262144x7168x2 = 3.50 GiB) on GPU until the worker's `del xs`, and sinking it to host inside
the cast would free ~3.5 GiB at the finite check (predicted 23 -> 24 cells). Implemented it
opt-in (`x.data = x.data.cpu()` in the `WEAVE_REFERENCE_ON_CPU` unpacked/ue8m0/gran32 branch),
GPU bit-exactness `test_reference_on_cpu` **2 passed**, then ran the **unmodified shared judge**
kimi 16K main caliber (cards 2/3, full out-of-timing trim). Result: **12/12 candidates still OOM
at `isfinite(y.float())`, "Tried to allocate 1.75 GiB ... 1.07 GiB is free"** — no improvement
(without the sink it was 1.19-1.20 GiB free; 1.07 here is run-to-run noise, not a gain).
Receipts: `judge_kimi_16k_xssink.jsonl`, `kimi16k_xssink.log`.

Why: the worker does `cast(packed) -> cast(unpacked) -> del xs -> flush -> empty_cache -> ... ->
size(symm) -> arm(isfinite)`. `del xs` is **before** the finite check, and the single-card probe
(`probe_mem_kimi16k_rawcpu_nt262144.json`) shows that at `del xs + flush + empty_cache` the
resident drops to 18.654 GiB (xs excluded) with reserved 18.730 ~= alloc, i.e. xs's 3.5 GiB is
already returned to the driver. Sinking xs a few microseconds earlier inside the cast cannot
change the finite-point budget. The change was reverted (bit-exact but ineffective; it also
relaxes input invariance in the opt-in branch for no benefit). The finite shortfall stays in the
judge's own fp32 correctness copy; only J0's one-line bf16 `isfinite` removes it.

## 2026-12-08 02:00Z — the ~682 MiB peer-rank footprint is the judge keepalive thread (NOT symm rendezvous)

The OOM text for kimi 16K lists, on rank0's card, a foreign `Process <rank1> has ~682 MiB`.
Earlier notes guessed this was a context created by the symmetric-memory rendezvous for the peer
mapping. Four locked probes falsify that and locate the true source:

- `probe_peer_ctx.log` — 2 ranks, snapshot after init_process_group / first all_reduce /
  symm_mem.empty+rendezvous(64 MiB) / free: **no peer footprint at any step** (each rank only on
  its home card, 1060 -> 1126 MiB). NCCL and symm rendezvous are innocent.
- `probe_peer_judgeworker.log` — drive the UNMODIFIED shared judge_worker op-by-op (qwen38 decode
  bs1): at the `ready` event (init+weights+casts, before size/arm) rank1 already holds **680 MiB
  on rank0's card**, while rank0 holds nothing on rank1's card. One-directional, present at ready.
- `probe_peer_weights.log` — replicate quant/transform_sf/transform_weights/xs/casts step by step:
  **no peer footprint**, so it is not a weight/activation function.
- `probe_peer_keepalive.log` — single process, home=device 1, bad/good: **bad** = a background
  thread creating `torch.cuda.Stream()` without set_device -> the pid gains **680 MiB on device 0**;
  **good** = the thread calls `torch.cuda.set_device(1)` first -> the pid stays only on the home
  card. Decisive.

Root cause: `judge_worker.py::_keepalive` starts with `s = torch.cuda.Stream()` and never calls
`torch.cuda.set_device(rank)`. A new Python thread's CUDA current device defaults to 0 (it does not
inherit the parent's), so rank1's keepalive thread builds a ~680 MiB context on device 0 (rank0's
card); rank0's thread uses device 0 = home and builds no peer context. This is one-directional,
appears at ready, and persists for the whole run. It is a judge-worker bug, not NCCL / symm_mem /
the weave package.

Candidate one-line fix (in this dir, `judge_worker_keepalive_setdevice.patch`; dry-run against the
shared file passes, patched copy py_compiles; shared judge SHA256 still `87fa18f0...f22`, unchanged):
add `torch.cuda.set_device(rank)` as the first line of `_keepalive`. Removing the peer context frees
680 MiB on exactly the card where the finite check fails (rank0's). Clean-window free 1.19-1.20 GiB
-> ~1.85-1.86 GiB >= the 1.75 GiB needed, so this one line alone may unlock the cell (tight); combined
with SEL_km's bf16 `isfinite` line it is robust. Both are judge-side; the shared judge is not modified
here. Probe scripts are kept alongside the logs for reproducibility.
