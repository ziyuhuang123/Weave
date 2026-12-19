#!/usr/bin/env python3
"""GOAL_ITEST step 4: prove the runtime selector actually selects on real GPUs.

Drives ``selector.RuntimeSelector`` through several routing phases on a real EP
group and checks, per step:
  * every rank chooses the same branch / variant / immutable config (all_gather_object);
  * the selector leaves ``compiled_default`` once fixed-lag features are available;
  * the chosen config is the one actually launched (and stays numerically correct);
  * changing the routing (kind and/or S) changes the selected variant.

The L1 op profile is passed explicitly through ``StartupEnv``; no process
environment variable is written.  The profile's ``hw_id`` must match the runtime
fingerprint (``sm103_nvidia_b300_148sm_ep4`` on B300 EP4); a mismatch is reported
as a failure, not silently ignored.

    python tests/test_itest_selector.py --model qwen3.5-35b --mma-type fp8xfp4 \
        --num-processes 4 --op-profile /path/op_profile.json --out sel.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

REPO = Path(os.environ.get("WEAVE_REPO_ROOT", Path(__file__).resolve().parents[1]))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _worker(local_rank: int, num_ranks: int, args):
    import torch
    import torch.distributed as dist
    import weave_moe
    from weave_moe.mega import costmodel as cm
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG, StartupEnv
    from weave_moe.mega.fingerprint import query_fingerprint
    from weave_moe.mega.selector import RuntimeSelector
    from weave_moe.mega.workload import MoEWorkload, make_routing
    from weave_moe.mega.fingerprint import resolve_model_preset
    from weave_moe.utils.dist import init_dist

    rank, world, group = init_dist(local_rank, num_ranks)
    E, K, H, I = resolve_model_preset(args.model)
    hw = query_fingerprint(world)
    mma = args.mma_type
    offline = cm.load_op_profile(args.op_profile)
    offline_bms = offline.block_ms()
    wl = MoEWorkload(group, hw, E, K, H, I, mma,
                     (args.buffer_s + world - 1) // world, seed=args.seed)
    env = StartupEnv(costmodel_file=str(Path(args.op_profile).resolve()),
                     costmodel_lag=args.lag)
    selector = RuntimeSelector(startup_env=env)
    default_key = COMPILED_DEFAULT_CONFIG.cache_key()

    phases = []
    for spec in args.phases.split(","):
        s, kind = spec.split(":", 1)
        phases.append((int(s), kind))

    steps, mismatches = [], []
    cos_checks = []
    step_id = 0
    for pi, (S, kind) in enumerate(phases):
        for it in range(args.steps_per_phase):
            # Constant routing within a phase: after `lag` steps the fixed-lag
            # features equal this phase's routing, so the runtime choice must equal
            # the offline oracle.  The first `lag` steps still see the previous
            # phase and are marked as transitions (excluded from the match gate).
            topk, weights = make_routing(kind, S, E, K, world, seed=args.seed + 1000 * pi)
            wl.set_inputs(S, routing=kind, topk=topk, weights=weights)
            sel = selector.select(wl.buffer, wl.tokens, mma, site=args.site)
            key = sel.config.cache_key()
            feats = cm.features_from_topk(wl.topk_global.tolist(), E, world, offline_bms)
            rows = [[f["experts"], f["rows"], *[f["k_tiles"][bm] for bm in offline_bms],
                     f["r_in"], f["u_in"], f["hot_rows"]] for f in feats]
            _, expected, _ = cm.select_matrix(offline, rows, offline_bms)
            transition = it < args.lag
            rec = dict(step=step_id, phase=pi, seqlen=S, routing=kind,
                       source=sel.source, variant=sel.variant, expected_variant=expected,
                       transition=transition,
                       matches_offline=(None if transition else sel.variant == expected),
                       predicted_us=sel.predicted_us, features_age=sel.features_age,
                       config_key=key, is_default=(key == default_key))
            gathered = [None] * world
            dist.all_gather_object(gathered, (rank, sel.source, sel.variant, key,
                                              None if sel.predicted_us is None
                                              else round(float(sel.predicted_us), 6)))
            if len({g[1:] for g in gathered}) != 1:
                mismatches.append(dict(step=step_id, ranks=gathered))
            wl.launch(config=sel.config)
            torch.cuda.synchronize()
            rec["finite"] = bool(torch.isfinite(wl.y).all().item())
            if it == args.steps_per_phase - 1:
                rows = torch.linspace(0, wl.tokens - 1, min(wl.tokens, 512)).long()
                ref = wl.reference_rows(rows)
                from weave_moe.mega.workload import _cos, _all_reduce_scalar
                c = _all_reduce_scalar(_cos(wl.y[rows], ref), "min", group)
                rec["cos"] = c
                cos_checks.append(c)
            steps.append(rec)
            if rank == 0:
                print("[SEL] " + json.dumps(rec), flush=True)
            step_id += 1
            dist.barrier(group)

    verdict = {}
    if rank == 0:
        cm_steps = [s for s in steps if s["source"] == "costmodel"]
        per_phase = {}
        for pi in range(len(phases)):
            vs = [s["variant"] for s in steps if s["phase"] == pi and s["source"] == "costmodel"]
            es = [s["expected_variant"] for s in steps if s["phase"] == pi]
            per_phase[pi] = dict(phase=f"{phases[pi][0]}:{phases[pi][1]}",
                                 variants=dict(Counter(vs)),
                                 modal=Counter(vs).most_common(1)[0][0] if vs else None,
                                 offline_modal=Counter(es).most_common(1)[0][0] if es else None)
        modals = [p["modal"] for p in per_phase.values() if p["modal"]]
        off_modals = [p["offline_modal"] for p in per_phase.values() if p["offline_modal"]]
        settled = [s for s in cm_steps if not s["transition"]]
        n_match = sum(1 for s in settled if s["matches_offline"])
        verdict = dict(
            schema="weave_itest_selector/v1", model=args.model, mma=mma, ep=world,
            hw_id=hw.hw_id, profile_hw_id=json.loads(Path(args.op_profile).read_text()).get("hw_id"),
            n_steps=len(steps), n_costmodel_steps=len(cm_steps),
            n_default_steps=sum(1 for s in steps if s["is_default"]),
            distinct_variants=sorted({s["variant"] for s in cm_steps if s["variant"]}),
            per_phase=per_phase,
            routing_changes_variant=len(set(modals)) > 1,
            offline_changes_variant=len(set(off_modals)) > 1,
            n_matches_offline=n_match, n_settled_costmodel_steps=len(settled),
            cross_rank_mismatches=mismatches,
            all_finite=all(s["finite"] for s in steps),
            cos_min=min(cos_checks) if cos_checks else None,
            sources=dict(Counter(s["source"] for s in steps)),
        )
        # The choice must track the offline oracle; it only has to *change* across
        # phases when the oracle itself changes (a model whose optimum is constant
        # legitimately keeps one variant).
        verdict["ok"] = bool(
            verdict["n_costmodel_steps"] > 0
            and verdict["distinct_variants"]
            and settled and n_match == len(settled)
            and (verdict["routing_changes_variant"] or not verdict["offline_changes_variant"])
            and not mismatches
            and verdict["all_finite"]
            and (verdict["cos_min"] is None or verdict["cos_min"] > args.cos_gate)
            and verdict["hw_id"] == verdict["profile_hw_id"])
        Path(args.out).write_text(json.dumps(dict(verdict=verdict, steps=steps), indent=1),
                                  encoding="utf-8")
        print("[SEL-VERDICT] " + json.dumps(verdict), flush=True)
    dist.barrier(group)
    wl.buffer.destroy()
    dist.destroy_process_group()
    if rank == 0:
        return 0 if verdict.get("ok") else 1
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3.5-35b")
    p.add_argument("--mma-type", default="fp8xfp4")
    p.add_argument("--num-processes", type=int, default=4)
    p.add_argument("--op-profile", required=True)
    p.add_argument("--buffer-s", type=int, default=16384)
    p.add_argument("--phases", default="4096:uniform,4096:zipf:2.0,1024:uniform,16384:zipf:1.5")
    p.add_argument("--steps-per-phase", type=int, default=8)
    p.add_argument("--lag", type=int, default=1)
    p.add_argument("--site", default="layer0")
    p.add_argument("--seed", type=int, default=20261123)
    p.add_argument("--cos-gate", type=float, default=0.99)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    import torch
    torch.multiprocessing.spawn(_worker, args=(args.num_processes, args), nprocs=args.num_processes)
    doc = json.loads(Path(args.out).read_text(encoding="utf-8"))
    return 0 if doc["verdict"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
