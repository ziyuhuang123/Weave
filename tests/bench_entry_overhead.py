#!/usr/bin/env python3
"""Per-call overhead of the default public ``weave_mega_moe`` entry (GOAL_ENTRYFIX).

Four modes on one EP group, same kernel, same routing, same buffer:

  default_deployed : no ``WEAVE_*`` env at all -> the bundled cost-model profile,
                     ``WEAVE_COSTMODEL_SYNC`` unset (=0) -> deferred periodic sampling.
  sync1            : ``WEAVE_COSTMODEL_SYNC=1`` -> lag 0, synchronous extract on sample steps.
  costmodel0       : ``WEAVE_COSTMODEL=0`` -> compiled defaults, no selection.
  as_shipped       : ``WEAVE_COSTMODEL_DIR`` pointing at profiles whose ``hw_id`` does not
                     match this machine -> the selector rejects them and falls back.
  pinned (opt-in)  : the same entry with ``config=`` set to what the default entry
                     resolved -> the identical kernel with selection pre-resolved, so
                     ``default_deployed - pinned`` is the pure per-call selection cost.

For every timed entry call the harness counts, per rank: routing-feature extraction
passes, cross-rank ``all_reduce`` calls, D2H copies (one per pipeline flush) and host
reads of the copied sample.  It also checks that every rank resolved the *same*
(source, variant, config) on every call, and reports the head-start-timed latency
(slowest rank per window, median over windows).

Steady state must amortize the sample over ``periodic.RECOMPUTE_N`` steps: the median
call does zero extraction, zero collective and zero D2H, and ``default_deployed``
must land within a few percent of ``sync1``.

Usage (H20 EP8):
  python tests/bench_entry_overhead.py --model qwen3.5-35b --s 16 --num-processes 8 \
      --routes data/sharegpt_s16384.pt --out cells/qwen3.5-35b__S16.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

REPO = Path(os.environ.get("WEAVE_REPO_ROOT", Path(__file__).resolve().parents[1]))
# Prefer the source tree only when it actually carries a compiled extension; otherwise
# (wheel-only venv) importing it would shadow the installed package with a _C-less copy.
if any((REPO / "weave_moe").glob("_C*.so")):
    sys.path.insert(0, str(REPO))

SEED = 42
MAX_TOKENS_PER_RANK = 16384 // 8


def _install_counters(feat, dist_mod):
    """Count the GPU-side selection ops; return (counters, restore)."""
    cnt = {"feat": 0, "ar": 0, "d2h": 0, "read": 0}
    orig_extract = feat.BatchedFeaturePipeline.extract
    orig_cpu_slice = feat.BatchedFeaturePipeline.cpu_slice
    flush_names = ("flush", "flush_async", "flush_slice")
    orig_flush = {n: getattr(feat.BatchedFeaturePipeline, n) for n in flush_names}
    orig_ar = dist_mod.all_reduce

    def extract(self, idx, sym_buffer, num_tokens, *a, **k):
        cnt["feat"] += 1
        return orig_extract(self, idx, sym_buffer, num_tokens, *a, **k)

    def cpu_slice(self, idx):
        cnt["read"] += 1
        return orig_cpu_slice(self, idx)

    def make_flush(name, orig):
        def flush(self, *a, **k):
            cnt["d2h"] += 1
            return orig(self, *a, **k)
        return flush

    def all_reduce(*a, **k):
        cnt["ar"] += 1
        return orig_ar(*a, **k)

    feat.BatchedFeaturePipeline.extract = extract
    feat.BatchedFeaturePipeline.cpu_slice = cpu_slice
    for n in flush_names:
        setattr(feat.BatchedFeaturePipeline, n, make_flush(n, orig_flush[n]))
    dist_mod.all_reduce = all_reduce

    def restore():
        feat.BatchedFeaturePipeline.extract = orig_extract
        feat.BatchedFeaturePipeline.cpu_slice = orig_cpu_slice
        for n in flush_names:
            setattr(feat.BatchedFeaturePipeline, n, orig_flush[n])
        dist_mod.all_reduce = orig_ar

    return cnt, restore, orig_ar


def worker(local_rank: int, args) -> None:
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp  # noqa: F401  (spawn context)
    from weave_moe.utils.dist import init_dist
    rank, world, group = init_dist(local_rank, args.num_processes)

    import weave_moe
    from weave_moe.mega import config as cfgmod
    from weave_moe.mega import features as feat
    from weave_moe.mega import fingerprint as fp
    from weave_moe.mega import periodic as per
    from weave_moe.mega import selector as selmod
    from weave_moe.mega import workload as wlmod

    root = os.path.realpath(str(REPO))
    weave_file = os.path.realpath(weave_moe.__file__)
    # Either the source tree under test or an installed wheel of it; anything else
    # means the harness is measuring a different package than intended.
    assert weave_file.startswith(root) or "site-packages" in weave_file, weave_file
    hw = fp.query_fingerprint(world)
    e, k, h, i = fp.resolve_model_preset(args.model)
    mma = fp.default_mma_type(hw.family)

    if args.routes:
        rt = torch.load(args.routes, map_location="cpu", weights_only=False)[args.model]
        ti = rt["topk_idx"].to(torch.int64)[:args.s].contiguous()
        tw = rt["topk_weights"].to(torch.float32)[:args.s].contiguous()
        routing = f"sharegpt:{args.model}"
    else:
        ti, tw = wlmod.make_routing(args.routing, args.s, e, k, world, SEED)
        routing = args.routing
    assert ti.shape[0] == args.s, (ti.shape, args.s)

    wl = wlmod.MoEWorkload(group, hw, e, k, h, i, mma, MAX_TOKENS_PER_RANK, seed=SEED)
    wl.set_inputs(args.s, f"{args.model}__S{args.s}", topk=ti, weights=tw)
    sync_tok = torch.ones((1,), dtype=torch.int32, device="cuda")
    st = torch.cuda.Event(enable_timing=True)
    en = torch.cuda.Event(enable_timing=True)

    cnt, restore, orig_ar = _install_counters(feat, dist)

    def max_rank(value):
        t = torch.tensor([float(value)], dtype=torch.float64, device="cuda")
        orig_ar(t, op=dist.ReduceOp.MAX, group=group)
        return float(t.item())

    def agree_keys(key):
        gathered = [None] * world
        dist.all_gather_object(gathered, key, group=group)
        return gathered

    modes = {
        "default_deployed": {},
        "sync1": {"WEAVE_COSTMODEL_SYNC": "1"},
        "costmodel0": {"WEAVE_COSTMODEL": "0"},
        "as_shipped": {"WEAVE_COSTMODEL_DIR": args.as_shipped_dir} if args.as_shipped_dir else None,
        # Same kernel, same routing, selection pre-resolved: isolates the per-call
        # selection overhead from the variant gain.  Opt-in via --modes.
        "pinned": {},
    }
    out = {}
    try:
        for mname in args.modes.split(","):
            env = modes.get(mname)
            if env is None:
                raise SystemExit(f"mode {mname!r} needs --as-shipped-dir")
            # A fresh selector is exactly a fresh process startup snapshot: the runtime
            # never re-reads os.environ, so no env var is written here.
            selector = selmod.RuntimeSelector(startup_env=cfgmod.capture_startup_env(env))
            selmod._SELECTOR = selector
            if args.probe_site:
                # One-off selection under a *different* site key, as a warmup/probe path
                # would do; the entry itself keeps using site=None afterwards.
                selmod.select_launch_config(wl.buffer, wl.tokens, mma, site=args.probe_site)
            # Same site key the entry itself uses (None): registering a different key
            # first would make it the buffer's first site and freeze the step counter.
            first = selmod.select_launch_config(wl.buffer, wl.tokens, mma)
            first_source = first.source
            for _ in range(args.warmup):
                wl.launch(use_weave_entry=True)
            torch.cuda.synchronize()
            pinned_cfg = None
            if mname == "pinned":
                # Replay exactly what the default entry resolved, through the same entry
                # with config= given, so the kernel and the launch path are identical.
                pinned_cfg = wl.buffer.last_selection.config
            us_list, per_call, keys, variants, sources = [], [], [], [], []
            shas, cos_list, mad_list = [], [], []
            ref_y = None
            for _ in range(args.iters):
                torch.cuda.synchronize()
                dist.barrier(group=group)
                torch.cuda._sleep(wlmod.EAGER_HEAD_START_CYCLES)
                orig_ar(sync_tok, group=group)
                f0, a0, d0, r0 = cnt["feat"], cnt["ar"], cnt["d2h"], cnt["read"]
                st.record()
                wl.launch(config=pinned_cfg, use_weave_entry=True)
                en.record()
                en.synchronize()
                per_call.append((cnt["feat"] - f0, cnt["ar"] - a0,
                                 cnt["d2h"] - d0, cnt["read"] - r0))
                us_list.append(st.elapsed_time(en) * 1e3)
                sel = wl.buffer.last_selection
                key = (sel.source, sel.variant, sel.config.cache_key())
                keys.append(key)
                variants.append(sel.variant)
                sources.append(sel.source)
                gathered = agree_keys(key)
                assert all(g == key for g in gathered), \
                    f"ranks diverged on {mname}: {gathered}"
                if args.sha:
                    # Outside the timed window: hash this rank's output rows so a
                    # before/after run can be compared bit for bit.  bf16 has no numpy
                    # scalar type, so hash the raw bytes through a uint8 view.
                    y_cpu = wl.y.detach().cpu().contiguous()
                    shas.append(hashlib.sha256(
                        y_cpu.view(torch.uint8).numpy().tobytes()).hexdigest())
                    cur = y_cpu.float()
                    if ref_y is None:
                        ref_y = cur.clone()
                    else:
                        cos_list.append(float(torch.nn.functional.cosine_similarity(
                            cur.flatten(), ref_y.flatten(), dim=0, eps=1e-30)))
                        mad_list.append(float((cur - ref_y).abs().max()))
            us_max = [max_rank(u) for u in us_list]
            out[mname] = {
                "source": sources[-1] if sources else first_source,
                "first_call_source": first_source,
                "sources_per_call": sources,
                "env": env,
                "median_us": round(statistics.median(us_max), 3),
                "samples_us": [round(x, 2) for x in us_max],
                "spread": round((max(us_max) - min(us_max)) / max(1e-9, statistics.median(us_max)), 4),
                "feat_per_call": [p[0] for p in per_call],
                "ar_per_call": [p[1] for p in per_call],
                "d2h_per_call": [p[2] for p in per_call],
                "read_per_call": [p[3] for p in per_call],
                "feat_total": sum(p[0] for p in per_call),
                "ar_total": sum(p[1] for p in per_call),
                "d2h_total": sum(p[2] for p in per_call),
                "variants": variants,
                "ranks_agreed_every_call": True,
            }
            if args.sha:
                out[mname]["y_sha256_per_call"] = shas
                out[mname]["cos_vs_first_window"] = [round(c, 9) for c in cos_list]
                out[mname]["max_abs_diff_vs_first_window"] = mad_list
            if rank == 0:
                print(f"[{args.model} S{args.s}] {mname}: source={out[mname]['source']} "
                      f"median={out[mname]['median_us']}us feat={out[mname]['feat_per_call']} "
                      f"ar={out[mname]['ar_per_call']} d2h={out[mname]['d2h_per_call']}", flush=True)
    finally:
        restore()
        selmod._SELECTOR = None

    if args.sha and args.out:
        sha_path = Path(args.out).with_suffix(f".rank{rank}.sha.json")
        sha_path.parent.mkdir(parents=True, exist_ok=True)
        sha_path.write_text(json.dumps(
            {"model": args.model, "s_global": args.s, "rank": rank, "ep": world,
             "hw_id": hw.hw_id, "weave_commit": os.environ.get("WV_COMMIT", ""),
             "modes": {m: out[m].get("y_sha256_per_call", []) for m in out}},
            indent=1, sort_keys=True) + "\n", encoding="utf-8")

    if rank == 0:
        rec = {
            "schema": "weave_entry_overhead/v1", "model": args.model, "s_global": args.s,
            "ep": world, "hw_id": hw.hw_id, "device": hw.device_name, "mma_type": mma,
            "routing": routing, "seed": SEED, "max_tokens_per_rank": MAX_TOKENS_PER_RANK,
            "weave_file": os.path.realpath(weave_moe.__file__),
            "weave_commit": os.environ.get("WV_COMMIT", ""),
            "recompute_n": per.RECOMPUTE_N, "consume_lag": per.CONSUME_LAG,
            "warmup": args.warmup, "iters": args.iters, "modes": out,
            "probe_site": args.probe_site,
        }
        if "default_deployed" in out and "sync1" in out:
            a, b = out["default_deployed"]["median_us"], out["sync1"]["median_us"]
            rec["default_vs_sync1_pct"] = round(100.0 * (a / b - 1.0), 3)
        if "default_deployed" in out and "pinned" in out:
            a, b = out["default_deployed"]["median_us"], out["pinned"]["median_us"]
            rec["default_vs_pinned_pct"] = round(100.0 * (a / b - 1.0), 3)
            rec["default_vs_pinned_us"] = round(a - b, 3)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            print("ENTRY_JSON " + str(args.out), flush=True)
    dist.barrier(group=group)
    dist.destroy_process_group()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--s", type=int, required=True)
    ap.add_argument("--num-processes", type=int, default=8)
    ap.add_argument("--routes", default="", help="optional ShareGPT routing .pt keyed by model")
    ap.add_argument("--routing", default="uniform", help="synthetic routing kind without --routes")
    ap.add_argument("--modes", default="default_deployed,sync1,costmodel0,as_shipped")
    ap.add_argument("--as-shipped-dir", default="", help="profile dir whose hw_id mismatches this host")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", default="")
    ap.add_argument("--sha", action="store_true",
                    help="also write per-rank sha256 of y for every timed call")
    ap.add_argument("--probe-site", default="",
                    help="do a one-off select under this site key before the entry calls")
    args = ap.parse_args(argv)
    if args.s % args.num_processes:
        ap.error("--s must be divisible by --num-processes")
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=args.num_processes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
