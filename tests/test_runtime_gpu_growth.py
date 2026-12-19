"""GPU/NCCL half of GOAL_RUNTIME verification 2 and 3: resource growth on a real EP group.

The CPU multi-process test (`test_runtime_multiproc.py`) proves the *logic* with a
shared-memory sum.  This one runs the same properties against a real symmetric buffer,
real CUDA tensors and real NCCL collectives, so it also measures what the CPU test
cannot: device memory.

  * `random_tokens` - `--steps` steps whose token count is random per step AND per rank
    (including 0 and unequal ranks).  Must not hang; ring slots, selector cache entries
    and `torch.cuda.memory_allocated()` must not grow with the number of distinct token
    counts; every rank must make the same choice at every step.
  * `two_sites` - two call sites alternate on ONE buffer with very different routing;
    each site must keep its own choice, and per-site state must stay bounded.

The op profile must be named by `WEAVE_COSTMODEL_FILE` before the process starts.

Usage (EP4):
  WEAVE_COSTMODEL_FILE=op.json python tests/test_runtime_gpu_growth.py \
      --model qwen3.8-2.4t --num-processes 4 --steps 2000 --out growth.json
  pytest tests/test_runtime_gpu_growth.py     # skips without CUDA / a matching profile
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

REPO = Path(os.environ.get("WEAVE_REPO_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))


def _watchdog(seconds: float, tag: str):
    def run():
        time.sleep(seconds)
        print(f"WATCHDOG_TIMEOUT {tag} after {seconds}s", flush=True)
        os._exit(3)
    threading.Thread(target=run, daemon=True).start()


def _fill_routing(buf, n: int, num_experts: int, num_topk: int, gen, hot: bool):
    """Random routing straight into the symmetric buffer (no per-step allocation)."""
    import torch
    if n <= 0:
        return
    view = buf.topk_idx[:n]
    if hot:
        # A few hot experts, so `hot_rows` / `experts` actually move between steps.
        pool = torch.randint(0, max(2, num_experts // 16), (n, num_topk),
                             device=view.device, generator=gen, dtype=torch.int64)
    else:
        pool = torch.randint(0, num_experts, (n, num_topk),
                             device=view.device, generator=gen, dtype=torch.int64)
    view.copy_(pool)
    buf.topk_weights[:n].fill_(1.0 / num_topk)


def worker(local_rank: int, args) -> None:
    import torch
    import torch.distributed as dist
    from weave_moe.utils.dist import init_dist
    rank, world, group = init_dist(local_rank, args.num_processes)
    import weave_moe
    from weave_moe.mega import config as cfgmod
    from weave_moe.mega import fingerprint as fp
    from weave_moe.mega import selector as selmod

    _watchdog(args.timeout_s, f"rank{rank}")
    startup = cfgmod.get_startup_env()
    if startup.manual_keys:
        raise SystemExit(f"[gpu-growth] unset these WEAVE_* first: {startup.manual_keys}")
    if not startup.costmodel_enabled:
        # With the cost model off, select() returns compiled_default before any site
        # state exists, so the run below would "pass" 2000 steps and then fail with an
        # empty ring_slots / site_entries message that points at the wrong thing.
        raise SystemExit("[gpu-growth] WEAVE_COSTMODEL=0 disables runtime selection; "
                         "this test needs the cost model enabled")
    op_path = str(Path(args.op_profile).expanduser())
    if startup.costmodel_file != op_path:
        raise SystemExit("[gpu-growth] export WEAVE_COSTMODEL_FILE=<op profile> before starting "
                         f"python (got {startup.costmodel_file!r}, want {op_path!r})")

    hw = fp.query_fingerprint(world)
    e, k, h, i = fp.resolve_model_preset(args.model)
    mma = fp.default_mma_type(hw.family)
    max_tokens = args.buffer_s // world
    buf = weave_moe.get_symm_buffer_for_mega_moe(
        group, e, max_tokens, k, h, i, num_shared_experts=0, mma_type=mma)

    selector = selmod.get_runtime_selector()
    selector.clear()
    gen = torch.Generator(device="cuda")
    gen.manual_seed(args.seed + 7919 * rank)
    lag = startup.effective_lag

    def snapshot():
        bs = selector._buffer_sites.get(buf)
        sites = {} if bs is None else bs.sites
        return dict(
            selector_buffer_entries=len(selector._buffer_sites),
            site_entries=len(sites),
            ring_slots=sorted({st.tracker.num_slots for st in sites.values()
                               if st.tracker is not None}),
            cuda_bytes=int(torch.cuda.memory_allocated()),
            cuda_segments=int(torch.cuda.memory_stats().get("segment.all.current", 0)),
        )

    report = dict(schema="weave_runtime_gpu_growth/v1", model=args.model, ep=world,
                  hw_id=hw.hw_id, op_profile=op_path, lag=lag, steps=args.steps)

    # ---- phase 1: random per-step, per-rank token counts (including 0) ---------------
    torch.cuda.synchronize()
    dist.barrier(group=group)
    base = snapshot()
    steady_base = None
    picks, ages, seen = [], [], set()
    zero_steps = 0
    t0 = time.time()
    for step in range(args.steps):
        # Rank-local draw: the ranks deliberately disagree on num_tokens.
        n = int(torch.randint(0, max_tokens + 1, (1,), device="cuda", generator=gen).item())
        if step % 17 == 0:
            n = 0                      # guarantee empty ranks appear often
        if step % 23 == 0:
            n = max_tokens             # and full ones
        _fill_routing(buf, n, e, k, gen, hot=(step % 3 == 0))
        seen.add(n)
        zero_steps += int(n == 0)
        sel = selector.select(buf, n, mma, site=0)
        picks.append(sel.variant or "-")
        ages.append(-1 if sel.features_age is None else int(sel.features_age))
        if step == 1:
            torch.cuda.synchronize()
            steady_base = snapshot()
    torch.cuda.synchronize()
    after = snapshot()
    if steady_base is None:
        steady_base = after
    report["random_tokens"] = dict(
        wall_s=round(time.time() - t0, 2), distinct_token_counts=len(seen),
        zero_token_steps=zero_steps, before=base, steady_start=steady_base, after=after,
        cuda_bytes_growth=after["cuda_bytes"] - base["cuda_bytes"],
        steady_cuda_bytes_growth=after["cuda_bytes"] - steady_base["cuda_bytes"],
        cuda_segment_growth=after["cuda_segments"] - base["cuda_segments"],
        features_ages=sorted(set(ages)),
        distinct_picks=sorted(set(picks)),
    )

    # ---- phase 2: two sites, one buffer, very different routing ----------------------
    site_picks = {0: [], 1: []}
    for step in range(args.site_steps):
        for site, hot, n in ((0, False, max_tokens // 4), (1, True, max_tokens)):
            _fill_routing(buf, n, e, k, gen, hot=hot)
            sel = selector.select(buf, n, mma, site=site)
            site_picks[site].append(sel.variant or "-")
    torch.cuda.synchronize()
    final = snapshot()
    report["two_sites"] = dict(
        steps=args.site_steps, after=final,
        cuda_bytes_growth=final["cuda_bytes"] - after["cuda_bytes"],
        site0_picks=sorted(set(site_picks[0])), site1_picks=sorted(set(site_picks[1])),
        ring_slots=final["ring_slots"], site_entries=final["site_entries"],
    )

    # ---- cross-rank comparison: ONE collective, after all selection is done ----------
    gathered = [None] * world
    dist.all_gather_object(gathered, dict(rank=rank, picks=picks, ages=ages,
                                         site0=site_picks[0], site1=site_picks[1]))
    ref = gathered[0]
    mismatches = [g["rank"] for g in gathered
                  if g["picks"] != ref["picks"] or g["ages"] != ref["ages"]
                  or g["site0"] != ref["site0"] or g["site1"] != ref["site1"]]
    report["cross_rank_mismatches"] = mismatches

    # ---- assertions (every rank checks its own invariants) ---------------------------
    problems = []
    if mismatches:
        problems.append(f"ranks disagree step-by-step: {mismatches}")
    if len(seen) < 5:
        problems.append(f"only {len(seen)} distinct token counts exercised")
    if zero_steps == 0:
        problems.append("no zero-token step was exercised")
    if after["ring_slots"] != [lag + 1] or final["ring_slots"] != [lag + 1]:
        problems.append(f"ring slots grew: {after['ring_slots']} -> {final['ring_slots']}")
    if after["selector_buffer_entries"] != 1 or final["selector_buffer_entries"] != 1:
        problems.append("selector buffer entries grew")
    if final["site_entries"] != 2:
        problems.append(f"expected 2 sites, got {final['site_entries']}")
    if report["random_tokens"]["cuda_bytes_growth"] > args.max_growth_bytes:
        problems.append(f"device memory grew {report['random_tokens']['cuda_bytes_growth']} B "
                        f"over {len(seen)} distinct token counts")
    if report["random_tokens"]["steady_cuda_bytes_growth"] > 0:
        problems.append(f"steady-state device memory grew {report['random_tokens']['steady_cuda_bytes_growth']} B "
                        f"over steps 2..{args.steps}")
    if report["two_sites"]["cuda_bytes_growth"] > args.max_growth_bytes:
        problems.append(f"device memory grew {report['two_sites']['cuda_bytes_growth']} B "
                        "across the two-site phase")
    if set(ages) - {-1, lag}:
        problems.append(f"features_age must be exactly {lag} (or unset), got {sorted(set(ages))}")
    report["problems"] = problems
    report["pass"] = not problems

    if rank == 0:
        print("[gpu-growth] SUMMARY " + json.dumps(report, sort_keys=True), flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
            print("WROTE", args.out, flush=True)
    dist.barrier(group=group)
    selector.clear()
    buf.destroy()
    del buf
    dist.destroy_process_group()
    if problems:
        raise SystemExit("[gpu-growth] FAIL: " + "; ".join(problems))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen3.8-2.4t")
    ap.add_argument("--num-processes", type=int, default=4)
    ap.add_argument("--op-profile", default=os.environ.get("WEAVE_COSTMODEL_FILE", ""))
    ap.add_argument("--buffer-s", type=int, default=8192)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--site-steps", type=int, default=200)
    ap.add_argument("--max-growth-bytes", type=int, default=1 << 20)
    ap.add_argument("--timeout-s", type=float, default=600.0)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if not args.op_profile:
        ap.error("--op-profile (or WEAVE_COSTMODEL_FILE) is required")
    if args.buffer_s % args.num_processes:
        ap.error("--buffer-s must be divisible by --num-processes")
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=args.num_processes)
    return 0


def test_gpu_resource_growth():
    """pytest entry point: only runs when a matching profile is exported."""
    import pytest
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required", allow_module_level=True)
    op = os.environ.get("WEAVE_COSTMODEL_FILE", "")
    if not op or not Path(op).exists():
        pytest.skip("export WEAVE_COSTMODEL_FILE=<op profile for this hw/model> to run")
    n = min(4, torch.cuda.device_count())
    rc = main(["--num-processes", str(n), "--op-profile", op, "--steps", "500",
               "--site-steps", "50", "--timeout-s", "300"])
    assert rc == 0


if __name__ == "__main__":
    sys.exit(main())
