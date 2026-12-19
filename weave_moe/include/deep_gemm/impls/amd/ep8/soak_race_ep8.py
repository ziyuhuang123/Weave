#!/usr/bin/env python3
"""Continuous 8-rank variable-routing soak for the MI308X default EP8 entry.

GOAL#1 requires a 1000-step varying-route soak.  Design follows AMD8_km's
soak_race_ep8.py (fetched 685fca1), adapted to this tree's WeaveArm/reference API:
five real-route windows are cycled step-by-step through the *public* default entry
``weave_mega_moe(config=None)`` -- so the periodic selector re-extracts and
re-consumes routing samples exactly as in serving -- and every step's output is
retained and FP64-checked afterwards, not just the last one.  ``set_cell``
allocates a fresh ``y`` per step, so the retained outputs do not alias.

No official arm and no aiter import: this is a weave-only correctness soak.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve()
EP8 = _HERE.parent
REPO = _HERE.parents[6]
for _p in (str(REPO), str(EP8), str(EP8 / "support")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bench_ep8 as B  # noqa: E402
from bench_race_ep8 import WeaveArm, save_json  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-processes", type=int, default=8)
    ap.add_argument("--model", default="qwen38max", choices=sorted(B.MODEL_SPECS))
    ap.add_argument("--seqlen", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--routes-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--route-offsets", default="0,1024,4096,16384,65536")
    ap.add_argument("--weight-seed", type=int, default=20261104)
    ap.add_argument("--act-seed", type=int, default=20261114)
    ap.add_argument("--cos-gate", type=float, default=0.999)
    return ap.parse_args()


def worker(local_rank, args):
    import torch
    import torch.distributed as dist
    from weave_moe.utils.dist import init_dist
    from weave_moe.mega import weave_mega_moe
    from actual_input_reference import compute as compute_reference

    rank, world, group = init_dist(local_rank, args.num_processes)
    if args.steps < 1000:
        raise ValueError("soak requires >=1000 steps")
    if args.seqlen % world:
        raise ValueError("soak requires a world-divisible seqlen")
    device = torch.device("cuda", local_rank)
    torch.set_num_threads(1)
    spec = B.MODEL_SPECS[args.model]

    topk_full, weight_full, route_sha = B.load_route_table_cpu(args.routes_dir, spec, torch)
    offsets = [int(v) for v in args.route_offsets.split(",") if v.strip()]
    if len(offsets) < 2:
        raise ValueError("a varying-route soak needs at least two route windows")
    states = []
    for offset in offsets:
        if offset + args.seqlen > topk_full.shape[0]:
            raise ValueError(f"route window {offset}+{args.seqlen} exceeds {topk_full.shape[0]}")
        dyn = B.slice_cell_dynamic_cpu(spec, args.seqlen, rank, world,
                                       topk_full[offset:offset + args.seqlen],
                                       weight_full[offset:offset + args.seqlen],
                                       args.act_seed + offset, torch)
        states.append(dyn)

    wb = B.generate_model_weights(spec, rank, world, args.weight_seed, torch, "cpu")
    natural = {k: wb[k].to(device).contiguous() for k in ("w13_u8", "w2_u8", "sf13", "sf2")}
    ck = (wb["ck_w1_u8"].to(device).contiguous(), natural["sf13"],
          wb["ck_w2_u8"].to(device).contiguous(), natural["sf2"])
    weave = WeaveArm(torch, dist, group, rank, world, spec, natural, ck,
                     args.seqlen // world, device)

    def entry(dyn):
        weave.set_cell(dyn, args.seqlen)
        weave_mega_moe(weave.y, weave.l1, weave.l2, weave.buf, mma_type="fp8xfp8",
                       config=None, num_global_tokens=args.seqlen)
        return weave.buf.last_selection

    def compare(actual, target):
        chk = B.full_compare_f64(actual, target, rank, None, None)
        ok = bool(chk["rel_l2"] <= 0.02 and chk["cosine"] >= args.cos_gate
                  and chk["max_row_rel_l2"] <= 0.05)
        return chk, ok

    # Per-window FP64 reference, and a pre-soak check that the default entry is
    # already correct on every window before 1000 steps of state accumulation.
    expected, pre = [], []
    for i, dyn in enumerate(states):
        sel = entry(dyn)
        torch.cuda.synchronize(device)
        sources = [None] * world
        dist.all_gather_object(sources, {k: dyn[k] for k in ("x_bf16", "topk_ids", "topk_weights")},
                               group=group)
        ref, _, _ = compute_reference(sources=sources, natural=natural, rank=rank, world=world,
                                      spec=spec, device=device, rccl_group=group,
                                      save_route_stages=False)
        ref = ref.float()
        chk, ok = compare(weave.y.float(), ref)
        g = [None] * world
        dist.all_gather_object(g, {"ok": ok, "rel_l2": chk["rel_l2"], "cosine": chk["cosine"]},
                               group=group)
        pre.append({"state": i, "offset": offsets[i], "ok": all(x["ok"] for x in g),
                    "min_cosine": min(x["cosine"] for x in g),
                    "max_rel_l2": max(x["rel_l2"] for x in g),
                    "selection": [getattr(sel, "source", None), getattr(sel, "variant", None)]})
        expected.append(ref)
    if weave.device_error() != 0 or not all(x["ok"] for x in pre):
        raise RuntimeError(f"pre-soak validation failed: device_error={weave.device_error()} pre={pre}")

    outputs = [[] for _ in states]
    selections = set()
    per_step_source = []
    t0 = time.perf_counter()
    for step in range(args.steps):
        i = step % len(states)
        sel = entry(states[i])
        outputs[i].append(weave.y)
        src = (getattr(sel, "source", None), getattr(sel, "variant", None))
        selections.add(src)
        per_step_source.append(src[0])
    torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0
    device_error = weave.device_error()

    post, all_ok = [], device_error == 0
    for i, rows in enumerate(outputs):
        actual = torch.stack(rows).reshape(-1, spec.hidden).float()
        target = expected[i].expand(len(rows), -1, -1).reshape(-1, spec.hidden)
        chk, ok = compare(actual, target)
        g = [None] * world
        dist.all_gather_object(g, {"ok": ok, "rel_l2": chk["rel_l2"], "cosine": chk["cosine"],
                                   "max_row": chk["max_row_rel_l2"],
                                   "checked": chk["all_elements_checked"]}, group=group)
        state_ok = all(x["ok"] for x in g)
        all_ok = all_ok and state_ok
        post.append({"state": i, "offset": offsets[i], "steps": len(rows), "ok": state_ok,
                     "max_rel_l2": max(x["rel_l2"] for x in g),
                     "min_cosine": min(x["cosine"] for x in g),
                     "max_row_rel_l2": max(x["max_row"] for x in g),
                     "all_elements_checked": all(x["checked"] for x in g)})
        del actual, target
    result = {"model": args.model, "S": args.seqlen, "steps": args.steps,
              "route_offsets": offsets, "route_sha256": route_sha, "world": world,
              "elapsed_s": round(elapsed_s, 3), "device_error": device_error,
              "selections": sorted(selections),
              "selection_source_changes": sum(1 for a, b in zip(per_step_source, per_step_source[1:])
                                              if a != b),
              "pre": pre, "post": post, "all_outputs_checked": True, "ok": bool(all_ok)}
    if rank == 0:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save_json(args.out, result)
        print(f"[soak] {args.model} S={args.seqlen} steps={args.steps} ok={all_ok} "
              f"elapsed={elapsed_s:.2f}s device_error={device_error} "
              f"selections={sorted(selections)}", flush=True)
    weave.destroy()
    dist.destroy_process_group()
    if not all_ok:
        raise RuntimeError("soak output/device validation failed")


def main():
    args = parse_args()
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=args.num_processes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
