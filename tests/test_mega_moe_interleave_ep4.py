#!/usr/bin/env python3
"""EP4 real-run check: prefill and decode interleaved 1:1 must still use the cost model.

Before the ``sel-fix`` change a routing sample was only consumed when the very next
forward step was also above the decode threshold, and sampling only happened when a
multiple of ``RECOMPUTE_N`` landed on such a step. With prefill/decode alternating 1:1
every prefill step therefore ran the compiled default.

This harness drives the framework-facing entry point (``weave_moe.weave_mega_moe`` with
``num_global_tokens``) on a real EP group for ``--steps`` steps, alternating
``--prefill-s`` global tokens (prefill) and ``--decode-s`` global tokens (decode), and
records the selection each step:

  * every rank must report the same (source, variant, config key) at every step;
  * from the second prefill step on the source must be ``costmodel``;
  * decode steps must take the collective-free ``decode_fixed`` path;
  * the run must finish (no deadlock) and every output must stay finite.

    python tests/test_mega_moe_interleave_ep4.py --num-processes 4 --steps 200 \
        --model qwen3.5-35b --mma fp8xfp4 --out interleave.json

Shipped EP4 receipts: ``results/mega_moe/interleave_ep4_prefill_decode.json`` (first
measurement) and ``results/mega_moe/interleave_ep4_post_periodic_fix_summary.json`` (re-run
after the periodic step-advance fix, so a decode-sized first site no longer starves the other
sites on the buffer). Both keep the verdicts and the per-step (source, variant) trace; the
post-fix raw per-step receipt (config keys, predicted_us, profile paths) stays on the source
branch.

Requires a clean tuning environment (no WEAVE_* manual knobs, no WEAVE_COSTMODEL*).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FORBIDDEN_ENV_PREFIXES = ("WEAVE_COSTMODEL", "WEAVE_AUTOTUNE", "DG_COSTMODEL", "DG_AUTOTUNE")

REPO = Path(__file__).resolve().parents[1]


def _public_path(p) -> str:
    """Repo-relative path, so committed evidence carries no host-specific prefix."""
    if not p:
        return p
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return Path(p).name


def _check_clean_env():
    from weave_moe.mega.config import MANUAL_TUNING_KEYS
    bad = [k for k in os.environ
           if (k.startswith(FORBIDDEN_ENV_PREFIXES) or k in MANUAL_TUNING_KEYS)
           and k != "WEAVE_KERNEL_BASE"]
    if bad:
        raise SystemExit(f"interleave check requires a clean environment; unset: {sorted(bad)}")


def _worker(local_rank: int, num_ranks: int, args):
    import torch
    import torch.distributed as dist
    import weave_moe
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG
    from weave_moe.mega.fingerprint import query_fingerprint, resolve_model_preset
    from weave_moe.mega.workload import MoEWorkload, make_routing, _cos, _all_reduce_scalar
    from weave_moe.ops import BaseSymmBuffer
    from weave_moe.utils.dist import init_dist

    rank, world, group = init_dist(local_rank, num_ranks)
    hw = query_fingerprint(world)
    E, K, H, I = resolve_model_preset(args.model)
    mma = args.mma
    wl = MoEWorkload(group, hw, E, K, H, I, mma,
                     (args.prefill_s + world - 1) // world, seed=args.seed)
    outer = BaseSymmBuffer(wl.buffer, "sm100" if hw.family == "blackwell" else "sm90", mma)
    default_key = COMPILED_DEFAULT_CONFIG.cache_key()

    steps = []
    mismatches = []
    cos_checks = []
    try:
        for step in range(args.steps):
            is_prefill = (step % 2 == 0)
            S = args.prefill_s if is_prefill else args.decode_s
            kind = args.routing if is_prefill else args.decode_routing
            topk, weights = make_routing(kind, S, E, K, world, seed=args.seed + step)
            wl.set_inputs(S, routing=kind, topk=topk, weights=weights)
            weave_moe.weave_mega_moe(
                wl.y, wl.l1, wl.l2, outer, mma,
                activation_clamp=wl.clamp, num_global_tokens=S, site=args.model,
            )
            sel = outer.last_selection
            if sel is None:
                raise RuntimeError(f"step {step}: last_selection was not populated")
            key = sel.config.cache_key()
            torch.cuda.synchronize()
            rec = dict(step=step, phase="prefill" if is_prefill else "decode",
                       global_tokens=S, tokens_per_rank=wl.tokens, routing=kind,
                       source=sel.source, variant=sel.variant,
                       predicted_us=(None if sel.predicted_us is None
                                     else round(float(sel.predicted_us), 6)),
                       features_age=sel.features_age, config_key=key,
                       is_default=(key == default_key),
                       profile_path=_public_path(sel.profile_path),
                       finite=bool(torch.isfinite(wl.y).all().item()))
            gathered = [None] * world
            dist.all_gather_object(gathered, (rank, sel.source, sel.variant, key,
                                              rec["predicted_us"]))
            if len({g[1:] for g in gathered}) != 1:
                mismatches.append(dict(step=step, ranks=gathered))
            if step in (2, args.steps - 2):
                rows = torch.linspace(0, wl.tokens - 1, min(wl.tokens, 256)).long()
                ref = wl.reference_rows(rows)
                c = _all_reduce_scalar(_cos(wl.y[rows], ref), "min", group)
                rec["cos"] = c
                cos_checks.append(c)
            steps.append(rec)
            if rank == 0:
                print(f"[ILV {args.model}/{mma}] " + json.dumps(rec), flush=True)
            dist.barrier(group)
    finally:
        try:
            outer.destroy()
        except Exception:
            pass
        del wl
        torch.cuda.empty_cache()

    if rank == 0:
        prefill = [s for s in steps if s["phase"] == "prefill"]
        decode = [s for s in steps if s["phase"] == "decode"]
        late_prefill = prefill[1:]
        verdict = dict(
            schema="weave_mega_moe_interleave_ep4/v1",
            model=args.model, mma=mma, ep=world, hw_id=hw.hw_id,
            kernel_base=args.kernel_base, expect_late_source=args.expect_late_source,
            weave_moe_file=_public_path(weave_moe.__file__),
            steps=len(steps), prefill_steps=len(prefill), decode_steps=len(decode),
            prefill_global_tokens=args.prefill_s, decode_global_tokens=args.decode_s,
            sources=dict(Counter(s["source"] for s in steps)),
            prefill_sources=dict(Counter(s["source"] for s in prefill)),
            decode_sources=dict(Counter(s["source"] for s in decode)),
            prefill_variants=dict(Counter(s["variant"] for s in prefill if s["variant"])),
            first_prefill_source=prefill[0]["source"] if prefill else None,
            late_prefill_costmodel=all(s["source"] == args.expect_late_source
                                       for s in late_prefill),
            decode_all_fixed=all(s["source"] == "decode_fixed" for s in decode),
            # decode_fixed is a profile-backed decision; with no usable profile every
            # step (decode included) is compiled_default, which is the expected outcome.
            decode_ok=(all(s["source"] == "decode_fixed" for s in decode)
                       if args.expect_late_source == "costmodel"
                       else all(s["source"] == "compiled_default" for s in decode)),
            cross_rank_mismatches=mismatches,
            all_finite=all(s["finite"] for s in steps),
            cos_min=min(cos_checks) if cos_checks else None,
            profile_paths=sorted({_public_path(s["profile_path"]) for s in steps
                                  if s.get("profile_path")}),
        )
        verdict["ok"] = bool(
            verdict["late_prefill_costmodel"]
            and verdict["decode_ok"]
            and not mismatches
            and verdict["all_finite"]
            and (verdict["cos_min"] is None or verdict["cos_min"] > args.cos_gate)
        )
        Path(args.out).write_text(json.dumps(dict(verdict=verdict, steps=steps), indent=1),
                                  encoding="utf-8")
        print("[ILV-VERDICT] " + json.dumps(verdict), flush=True)
    dist.barrier(group)
    dist.destroy_process_group()
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3.5-35b")
    p.add_argument("--mma", default="fp8xfp4")
    p.add_argument("--num-processes", type=int, default=4)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--prefill-s", type=int, default=2048)
    p.add_argument("--decode-s", type=int, default=64)
    p.add_argument("--routing", default="zipf:1.5")
    p.add_argument("--decode-routing", default="uniform")
    p.add_argument("--seed", type=int, default=20261123)
    p.add_argument("--cos-gate", type=float, default=0.99)
    p.add_argument("--kernel-base", default="v1",
                   help="WEAVE_KERNEL_BASE for the run; the bundled profiles were measured "
                        "on the v1 base, so v1 is the default here")
    p.add_argument("--expect-late-source", default="costmodel",
                   help="required selection source from the second prefill step on")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    _check_clean_env()
    os.environ["WEAVE_KERNEL_BASE"] = args.kernel_base
    import torch
    torch.multiprocessing.spawn(_worker, args=(args.num_processes, args),
                                nprocs=args.num_processes)
    doc = json.loads(Path(args.out).read_text(encoding="utf-8"))
    return 0 if doc["verdict"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
