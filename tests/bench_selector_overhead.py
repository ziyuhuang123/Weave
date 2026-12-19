#!/usr/bin/env python3
"""Measure runtime-selector overhead and its end-to-end cost on B300 / H20 (GOAL verification 5).

Reports, for one EP group:
  * `fixed_s_select_us`   - steady-state `RuntimeSelector.select` at a fixed token count;
  * `random_s_select_us`  - the same call when the token count changes every step (SGLang prefill);
  * `no_select_us`        - the explicit-config path (`config=` given), i.e. "no selection";
  * `e2e_select_us` / `e2e_no_select_us` - paired palindromic eager end-to-end latency of
    `weave_mega_moe` with selection vs. the identical kernel launched with an explicit config;
  * resource growth: distinct token counts seen vs. ring slots / selector cache entries /
    CUDA bytes allocated, so a per-shape graph cache would be visible immediately.

The op profile must be named by `WEAVE_COSTMODEL_FILE` **before** the process starts:
the runtime reads the environment exactly once and never writes it.

Usage (B300 EP4):
  WEAVE_COSTMODEL_FILE=profiles/op_q38_ep4.json \
  python tests/bench_selector_overhead.py --model qwen3.8-2.4t --num-processes 4 \
      --op-profile profiles/op_q38_ep4.json --s 4096 --calls 200 --out ovh.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get("WEAVE_REPO_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))


def _time_calls(fn, calls: int):
    samples = []
    for _ in range(calls):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e6)
    return samples


def _max_rank(value: float, group) -> float:
    import torch
    import torch.distributed as dist
    t = torch.tensor([float(value)], dtype=torch.float64, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    return float(t.item())


def _paired_e2e(wl, launch_a, launch_b, rounds: int, iters: int):
    """ABBA palindromic eager timing of two launch callables; slowest rank per window."""
    import torch
    import torch.distributed as dist
    from weave_moe.mega.workload import EAGER_HEAD_START_CYCLES
    flush = torch.empty(int(2 * max(wl.hw.l2_bytes, 64 << 20) // 4), dtype=torch.int32, device="cuda")
    tok = torch.ones((1,), dtype=torch.int32, device="cuda")

    def slot(fn):
        vals = []
        for _ in range(iters):
            st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            flush.zero_()
            torch.cuda.synchronize()
            dist.barrier(group=wl.group)
            torch.cuda._sleep(EAGER_HEAD_START_CYCLES)
            dist.all_reduce(tok, group=wl.group)
            st.record()
            fn()
            en.record()
            en.synchronize()
            vals.append(st.elapsed_time(en) * 1e3)
        return statistics.median(vals)

    slots = []
    for _ in range(rounds):
        for which in ("a", "b", "b", "a"):
            slots.append((which, slot(launch_a if which == "a" else launch_b)))
    t = torch.tensor([v for _, v in slots], dtype=torch.float64, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=wl.group)
    vals = t.tolist()
    a = [v for (w, _), v in zip(slots, vals) if w == "a"]
    b = [v for (w, _), v in zip(slots, vals) if w == "b"]
    del flush
    return statistics.median(a), statistics.median(b)


def worker(local_rank: int, args) -> None:
    import torch
    import torch.distributed as dist
    from weave_moe.utils.dist import init_dist
    rank, world, group = init_dist(local_rank, args.num_processes)
    from weave_moe.mega import config as cfgmod
    from weave_moe.mega import costmodel as cm
    from weave_moe.mega import fingerprint as fp
    from weave_moe.mega import selector as selmod
    from weave_moe.mega import workload as wlmod

    startup = cfgmod.get_startup_env()
    if startup.manual_keys:
        raise SystemExit(f"[selector-overhead] unset these WEAVE_* first: {startup.manual_keys}")
    op_path = str(Path(args.op_profile).expanduser())
    if startup.costmodel_file != op_path:
        raise SystemExit("[selector-overhead] export WEAVE_COSTMODEL_FILE=<op profile> before "
                         f"starting python (got {startup.costmodel_file!r}, want {op_path!r})")

    hw = fp.query_fingerprint(world)
    e, k, h, i = fp.resolve_model_preset(args.model)
    mma = fp.default_mma_type(hw.family)
    prof = cm.load_op_profile(op_path)
    bms = prof.block_ms()

    s_list = sorted({int(x) for x in str(args.random_s).split(",") if x.strip()})
    buf_s = max([args.s] + s_list)
    tokens = args.s // world
    wl = wlmod.MoEWorkload(group, hw, e, k, h, i, mma, (buf_s + world - 1) // world, seed=args.seed)
    wl.set_inputs(args.s, "uniform")
    selector = selmod.get_runtime_selector()
    selector.clear()

    # ---- fixed S -----------------------------------------------------------------
    for _ in range(args.warmup):
        selected = selector.select(wl.buffer, tokens, mma, site=0)
    fixed = _time_calls(lambda: selector.select(wl.buffer, tokens, mma, site=0), args.calls)
    fixed_us = statistics.median(fixed)
    ages_fixed = {selector.select(wl.buffer, tokens, mma, site=0).features_age}

    # ---- random S (a new token count and a new routing every step) ------------------
    torch.cuda.synchronize()
    mem_before = int(torch.cuda.memory_allocated())
    rng_tables = {}
    for s in s_list:
        tk, wts = wlmod.make_routing("uniform", s, e, k, world, args.seed + s)
        rng_tables[s] = (tk, wts)
    random_samples, random_ages, seen_tokens = [], [], set()
    last = None
    for i in range(args.calls):
        s = s_list[i % len(s_list)]
        tk, wts = rng_tables[s]
        n = s // world
        lo, hi = rank * n, (rank + 1) * n
        wl.buffer.topk_idx[:n].copy_(tk[lo:hi].to(wl.buffer.topk_idx.dtype))
        wl.buffer.topk_weights[:n].copy_(wts[lo:hi].to(wl.buffer.topk_weights.dtype))
        seen_tokens.add(n)
        t0 = time.perf_counter()
        last = selector.select(wl.buffer, n, mma, site=0)
        random_samples.append((time.perf_counter() - t0) * 1e6)
        random_ages.append(last.features_age)
    torch.cuda.synchronize()
    mem_after = int(torch.cuda.memory_allocated())
    random_us = statistics.median(random_samples)

    # ---- no selection (explicit config) --------------------------------------------
    explicit = selected.config if selected.variant else cfgmod.COMPILED_DEFAULT_CONFIG
    no_select = _time_calls(
        lambda: selector.select(wl.buffer, tokens, mma, site=0, config=explicit), args.calls)
    no_select_us = statistics.median(no_select)

    # ---- resource growth ------------------------------------------------------------
    slots = max(st.tracker.num_slots for st in selector._buffer_sites[wl.buffer].sites.values()
                if st.tracker is not None)
    entries = len(selector._buffer_sites)

    # ---- end-to-end: selection vs the identical kernel with an explicit config -------
    wl.set_inputs(args.s, "uniform")
    e2e_sel_us = e2e_no_us = None
    if args.e2e:
        cfg = explicit

        def launch_select():
            wl.launch(use_weave_entry=True, site=0)

        def launch_no_select():
            wl.launch(config=cfg)

        for _ in range(3):
            launch_select()
            launch_no_select()
        torch.cuda.synchronize()
        e2e_no_us, e2e_sel_us = _paired_e2e(wl, launch_no_select, launch_select,
                                            rounds=args.rounds, iters=args.e2e_iters)

    fixed_max = _max_rank(fixed_us, group)
    random_max = _max_rank(random_us, group)
    result = dict(
        schema="weave_selector_overhead/v3", model=args.model, ep=world, hw_id=hw.hw_id,
        s_global=args.s, tokens_per_rank=tokens, random_s_list=s_list,
        calls=args.calls, warmup=args.warmup, op_profile=op_path, bms=bms,
        lag=startup.effective_lag,
        source=selected.source, variant=selected.variant,
        fixed_s_select_us=round(fixed_us, 3), fixed_s_select_max_rank_us=round(fixed_max, 3),
        random_s_select_us=round(random_us, 3), random_s_select_max_rank_us=round(random_max, 3),
        no_select_us=round(no_select_us, 3),
        selector_net_cost_fixed_us=round(fixed_us - no_select_us, 3),
        selector_net_cost_random_us=round(random_us - no_select_us, 3),
        distinct_token_counts=len(seen_tokens), ring_slots=slots, selector_buffer_entries=entries,
        cuda_bytes_growth=mem_after - mem_before,
        features_age_fixed=sorted(a for a in ages_fixed if a is not None),
        features_age_random=sorted({a for a in random_ages if a is not None}),
        random_s_last_variant=None if last is None else last.variant,
        e2e_no_select_us=None if e2e_no_us is None else round(e2e_no_us, 3),
        e2e_select_us=None if e2e_sel_us is None else round(e2e_sel_us, 3),
        e2e_select_overhead_us=(None if e2e_no_us is None else round(e2e_sel_us - e2e_no_us, 3)),
        e2e_select_overhead_pct=(None if e2e_no_us is None
                                 else round(100.0 * (e2e_sel_us / e2e_no_us - 1.0), 3)),
        no_graph_capture_per_shape=not hasattr(selmod, "_get_routing_features_graph"),
    )
    if rank == 0:
        print("[selector-overhead] SUMMARY " + json.dumps(result, sort_keys=True), flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
            print("WROTE", args.out, flush=True)
    dist.barrier(group=group)
    selector.clear()
    del wl
    dist.destroy_process_group()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen3.8-2.4t")
    ap.add_argument("--num-processes", type=int, default=1)
    ap.add_argument("--op-profile", required=True)
    ap.add_argument("--s", type=int, default=4096)
    ap.add_argument("--random-s", default="256,512,1024,2048,3072,4096,6144,8192")
    ap.add_argument("--calls", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--e2e", type=int, default=1)
    ap.add_argument("--e2e-iters", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    for name in ("s", "calls", "num_processes"):
        if getattr(args, name) <= 0:
            ap.error(f"--{name.replace('_', '-')} must be positive")
    if args.s % args.num_processes:
        ap.error("--s must be divisible by --num-processes")
    for x in str(args.random_s).split(","):
        if x.strip() and int(x) % args.num_processes:
            ap.error("--random-s entries must be divisible by --num-processes")
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=args.num_processes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
