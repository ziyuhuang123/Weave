#!/usr/bin/env python3
"""GOAL_ITEST2 item 3: bundled B300 EP4 profiles drive selection with NO env vars.

Unlike test_itest_selector.py (which passes an explicit --op-profile), this
harness constructs ``RuntimeSelector()`` with the import-time StartupEnv and
requires the profile to be *discovered* from the package's bundled profiles
directory.  It is meant to run against the installed wheel, away from the
source tree (the script's own directory is the only sys.path entry).

Per (model, mma) combo on a real EP group it checks:
  * the bundled op profile is found (path inside weave_moe/mega/profiles);
  * every settled step equals the offline oracle for that profile;
  * all ranks choose the same source/variant/config every step;
  * routing phases change the selected variant whenever the oracle changes;
  * the selector is not stuck on compiled_default (only the fixed-lag warmup);
  * launched outputs stay finite and cos>0.99 against the BF16 reference.

    python tests/test_itest2_bundled_selector.py --models qwen3.5-35b \
        --mma-types fp8xfp4,fp4xfp4 --num-processes 4 --out sel.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

FORBIDDEN_ENV_PREFIXES = ("WEAVE_COSTMODEL", "WEAVE_AUTOTUNE", "DG_COSTMODEL", "DG_AUTOTUNE")


def _check_clean_env():
    from weave_moe.mega.config import MANUAL_TUNING_KEYS
    bad = [k for k in os.environ
           if k.startswith(FORBIDDEN_ENV_PREFIXES) or k in MANUAL_TUNING_KEYS]
    if bad:
        raise SystemExit(f"item3 requires a clean environment; unset: {sorted(bad)}")


def _worker(local_rank: int, num_ranks: int, args):
    import torch
    import torch.distributed as dist
    import weave_moe
    from weave_moe.mega import costmodel as cm
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG
    from weave_moe.mega.fingerprint import query_fingerprint, resolve_model_preset
    from weave_moe.mega.selector import RuntimeSelector
    from weave_moe.mega.workload import MoEWorkload, make_routing, _cos, _all_reduce_scalar
    from weave_moe.utils.dist import init_dist

    rank, world, group = init_dist(local_rank, num_ranks)
    hw = query_fingerprint(world)
    bundled_dir = Path(cm.bundled_dir()).resolve()
    selector = RuntimeSelector()  # import-time StartupEnv; no overrides
    default_key = COMPILED_DEFAULT_CONFIG.cache_key()

    phases = []
    for spec in args.phases.split(","):
        s, kind = spec.split(":", 1)
        phases.append((int(s), kind))

    combos = []
    models = [m for m in args.models.split(",") if m]
    mmas = [m for m in args.mma_types.split(",") if m]
    bf16_models = [m for m in args.bf16_models.split(",") if m]
    plan = [(m, t) for m in models for t in mmas] + [(m, "bf16") for m in bf16_models]
    for model, mma in plan:
        E, K, H, I = resolve_model_preset(model)
        wl = MoEWorkload(group, hw, E, K, H, I, mma,
                         (args.buffer_s + world - 1) // world, seed=args.seed)
        resolved = Path(cm.resolve_op_profile_path(hw.hw_id, E, K, H, I, 0, mma)).resolve()
        found_bundled = resolved.is_file() and bundled_dir in resolved.parents
        offline = cm.load_op_profile(resolved) if resolved.is_file() else None
        offline_bms = offline.block_ms() if offline else ()
        steps, mismatches, cos_checks = [], [], []
        step_id = 0
        try:
            for pi, (S, kind) in enumerate(phases):
                for it in range(args.steps_per_phase):
                    topk, weights = make_routing(kind, S, E, K, world, seed=args.seed + 1000 * pi)
                    wl.set_inputs(S, routing=kind, topk=topk, weights=weights)
                    sel = selector.select(wl.buffer, wl.tokens, mma, site=model)
                    key = sel.config.cache_key()
                    expected = None
                    if offline is not None:
                        feats = cm.features_from_topk(wl.topk_global.tolist(), E, world, offline_bms)
                        rows = [[f["experts"], f["rows"], *[f["k_tiles"][bm] for bm in offline_bms],
                                 f["r_in"], f["u_in"], f["hot_rows"],
                                 f.get("flat_rows", 0), f.get("plan_pad", 0), f.get("plan_tiles", 0)]
                                for f in feats]
                        _, expected, _ = cm.select_matrix(offline, rows, offline_bms)
                    transition = it < args.lag
                    rec = dict(step=step_id, phase=pi, seqlen=S, routing=kind,
                               source=sel.source, variant=sel.variant, expected_variant=expected,
                               transition=transition,
                               matches_offline=(None if transition or expected is None
                                                else sel.variant == expected),
                               predicted_us=sel.predicted_us, features_age=sel.features_age,
                               profile_path=sel.profile_path,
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
                        c = _all_reduce_scalar(_cos(wl.y[rows], ref), "min", group)
                        rec["cos"] = c
                        cos_checks.append(c)
                    steps.append(rec)
                    if rank == 0:
                        print(f"[SEL2 {model}/{mma}] " + json.dumps(rec), flush=True)
                    step_id += 1
                    dist.barrier(group)
        finally:
            try:
                wl.buffer.destroy()
            except Exception:
                pass
            del wl
            torch.cuda.empty_cache()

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
            profile_paths = {s["profile_path"] for s in cm_steps if s["profile_path"]}
            verdict = dict(
                schema="weave_itest2_bundled_selector/v1", model=model, mma=mma, ep=world,
                weave_moe_file=weave_moe.__file__,
                hw_id=hw.hw_id, profile_hw_id=(offline.hw_id if offline else None),
                resolved_profile=str(resolved), found_bundled=found_bundled,
                bundled_dir=str(bundled_dir),
                selection_profile_paths=sorted(profile_paths),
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
            verdict["ok"] = bool(
                found_bundled
                and verdict["n_costmodel_steps"] >= len(steps) - 2
                and verdict["distinct_variants"]
                and settled and n_match == len(settled)
                and (verdict["routing_changes_variant"] or not verdict["offline_changes_variant"])
                and not mismatches
                and verdict["all_finite"]
                and (verdict["cos_min"] is None or verdict["cos_min"] > args.cos_gate)
                and verdict["hw_id"] == verdict["profile_hw_id"]
                and {str(Path(p).resolve()) for p in profile_paths} == {str(resolved)}
            )
            combos.append(dict(verdict=verdict, steps=steps))
            print(f"[SEL2-VERDICT {model}/{mma}] " + json.dumps(verdict), flush=True)
        dist.barrier(group)

    if rank == 0:
        doc = dict(schema="weave_itest2_bundled_selector_run/v1",
                   overall_ok=all(c["verdict"]["ok"] for c in combos), combos=combos)
        Path(args.out).write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(f"[SEL2-RUN] overall_ok={doc['overall_ok']} combos={len(combos)}", flush=True)
    dist.barrier(group)
    dist.destroy_process_group()
    if rank == 0:
        return 0 if doc["overall_ok"] else 1
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="qwen3.8-2.4t,qwen3.5-397b,qwen3.5-122b,"
                                       "qwen3.5-35b,minimax-m3,dskv4-flash")
    p.add_argument("--mma-types", default="fp8xfp4,fp4xfp4")
    p.add_argument("--bf16-models", default="", help="models with bundled bf16 profiles")
    p.add_argument("--num-processes", type=int, default=4)
    p.add_argument("--buffer-s", type=int, default=16384)
    p.add_argument("--phases", default="4096:uniform,4096:zipf:2.0,1024:uniform,16384:zipf:1.5")
    p.add_argument("--steps-per-phase", type=int, default=6)
    p.add_argument("--lag", type=int, default=1)
    p.add_argument("--seed", type=int, default=20261123)
    p.add_argument("--cos-gate", type=float, default=0.99)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    _check_clean_env()
    import torch
    torch.multiprocessing.spawn(_worker, args=(args.num_processes, args),
                                nprocs=args.num_processes)
    doc = json.loads(Path(args.out).read_text(encoding="utf-8"))
    return 0 if doc["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
