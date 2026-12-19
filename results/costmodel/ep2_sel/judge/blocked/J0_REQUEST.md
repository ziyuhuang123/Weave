# J0 request — one-line judge fix unlocks the 18th SEL cell (kimik3 prefill 16K, EP2)

Worker: SEL_q4 (qwen4-max). Shared judge unchanged: `judge_worker.py`
SHA256 `87fa18f095b64d73945500850659f318cb95f4acda1d6e2bc59cc8af22dfb90f` (re-verified 2026-12-08 04:10Z).

## The two one-line fixes (either unlocks; both is safest)
1. keepalive device pin — `judge_worker.py::_keepalive`, add as first line:
   ```python
   torch.cuda.set_device(rank)
   ```
   Patch file: `<bench-root>/SEL/SEL_q4/work/judge_worker_keepalive_setdevice.patch`
   (applies on a copy with `patch --dry-run` rc=0, `py_compile` OK; shared file untouched).
2. bf16 finite — `judge_worker.py` arm op:
   `fin = bool(torch.isfinite(st["y"].float()).all())` -> `torch.isfinite(st["y"]).all()`
   (SEL_km `judge_worker_bf16_isfinite.patch`; bf16->fp32 adds no NaN/Inf information).

## Why (raw measured accounting, this worker's receipts)
- The arm op's `torch.isfinite(st["y"].float())` materializes a **1.75 GiB** fp32 copy of the
  65536x7168 bf16 output (`judge_worker.py`, read this turn).
- `_keepalive()` starts `s = torch.cuda.Stream()` with no `set_device(rank)`; a new Python
  thread's CUDA current device defaults to 0, so **rank1's keepalive builds a ~682 MiB context
  on rank0's card**. Raw probes: `probe_peer_keepalive.log` (bad home=1 -> pid 680 MiB on device0;
  good set_device(1) -> only home 786 MiB), `probe_peer_judgeworker.log` (unmodified worker:
  rank1 pid 680->682 MiB on rank0 card at ready, one-directional, persistent).
- Per-card constants from live nvidia-smi + OOM text: rank0 card C0 = worker + orch 718 + peer 682;
  rank1 card C1 = worker + orch 718 (no peer). finite needs 1792 MiB free.
- Package-side lever already landed (commit a9b7bcd, opt-in WEAVE_REFERENCE_ON_CPU only):
  packed xsf->host (56 MiB) + reference-only xsu->BF16 (112 MiB) = **168 MiB/card**, bit-exact
  (`test_reference_on_cpu` 2 passed). Measured effect on the unmodified judge:
  - cards 0/1 (03:10Z): finite free **1.20 -> 1.35 GiB**, still OOM (`kimi16k_lever_verify.log`).
  - cards 2/3 (04:14Z): finite free **1.22-1.23 GiB**, worker **37.88 GiB** (was 38.03), 12/12 OOM
    (`kimi16k_recheck_0411.log`).
  - cards 2/3 pre-lever (02:43Z): free **1.07 GiB**, 12/12 OOM (`kimi16k_recheck_0243.log`).
- Post-lever gates: rank0 needs free >= **42012 MiB**, rank1 >= **41332 MiB**. Only card7
  (42106 MiB free) clears rank0; normal cards (41472-41474) clear rank1 but not rank0.
- `gpu_share.sh` grants the first 2 cards in ASCENDING index, so card7 is grantable only when
  >=6 of cards0-6 are occupied. Read-only poll `work/poll_card7.log`: **327 samples, 0 windows**
  (machine persistently idle). card7-as-rank0 would pass without any judge change, but the grant
  window is not obtainable on the idle machine.

## Effect of each fix
- keepalive `set_device(rank)`: peer 682 MiB disappears -> C0 = C1 -> rank0 gate drops to 41332 MiB
  -> **every clean card pair passes** (no card7 window needed).
- bf16 `isfinite(st["y"])`: removes the 1.75 GiB fp32 copy -> finite needs ~0 extra -> passes anywhere.

Either one-line adoption lets SEL_q4 (and SEL_km) measure the 18th cell with the unmodified-protocol
judge and complete 18/18. No protocol/kernel/candidate change is requested.
