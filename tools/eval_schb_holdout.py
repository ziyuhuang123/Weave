#!/usr/bin/env python3
"""Scheme B / Route A acceptance evaluation on the shared measured EP2 holdout cells.

Data: /tmp/wvrace_ts_b300/shared/work/sweep__<hw_id>__<model>.json (read-only pool).
Each file carries 66 calibration cells and 24 **strictly disjoint unseen-routing** holdout
cells, each with the full routing vector and the measured microseconds of every arm.
7 models x 24 = 168 holdout cells.

Regret is defined exactly as tools/calibrate_twostage_measured.evaluate_holdout_cells:
    regret_pct = (picked_us / oracle_us - 1) * 100,  oracle = min over ALL measured arms.
The selector may only pick from the GOAL_SCHB legal knob set, so arms carrying
WEAVE_REG_PULL_BYTES are excluded from the *search space* (they stay in the oracle).

Modes
-----
scheme_b : tau from the measured tools/gemm_probe.py curve of each (H, I).
route_a  : tau from the single-P_peak first-principles fallback for EVERY shape
           (hwmodel.ROUTE_A_ONLY), i.e. no probe file is read at all.
lomo     : leave-one-model-out.  For each held-out model, fit the hardware coefficients on
           the other six models' calibration cells only, then score its 24 holdout cells
           with Route A forced -- the strict unseen-model proof.

Usage:
    python tools/eval_schb_holdout.py --mode scheme_b --fit --out work/eval_scheme_b.json
    python tools/eval_schb_holdout.py --mode lomo --out work/eval_lomo.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

SHARED = Path("/tmp/wvrace_ts_b300/shared/work")
HW_ID = "sm103_nvidia_b300_148sm_ep2"
LEGAL_EXCLUDE = ("WEAVE_REG_PULL_BYTES",)


def legal(env: Dict[str, str]) -> bool:
    return not any(k in env for k in LEGAL_EXCLUDE)


def load_hw():
    from weave_moe.mega.costmodel import HwProfile
    p = REPO / "weave_moe" / "mega" / "profiles" / f"hw__{HW_ID}.json"
    return HwProfile.from_dict(json.loads(p.read_text()))


def load_sweeps() -> Dict[str, Any]:
    out = {}
    for f in sorted(SHARED.glob(f"sweep__{HW_ID}__*.json")):
        d = json.loads(f.read_text())
        out[d["model"]] = d
    return out


def build_variants(cell: Dict[str, Any], dims: Dict[str, Any]):
    """Legal candidates only, with the tile height the env pins (host default otherwise)."""
    from weave_moe.mega.costmodel import Variant, tuple_block_m
    from weave_moe.mega import hwmodel as hm
    vs = []
    for a in cell["arms"]:
        env = dict(a.get("env") or {})
        if not legal(env):
            continue
        g1 = env.get("WEAVE_GEMM1_CONFIG", "")
        bm = tuple_block_m(g1) if g1 and g1 != "0" else 16
        vs.append(Variant(name=a["n"], env=env, block_m=int(bm)))
    return vs


HOST_BMS = (16, 32, 64, 128, 192, 240)


def ladder_bms(vs) -> Tuple[int, ...]:
    """Reduction ladder = candidate tile heights UNION the host's adaptive candidates.

    The compiled-default candidate's BM is chosen per routing by the host heuristic, so its
    exact per-expert tile count must be available even when no explicit bm128/bm192 arm was
    measured for this model.
    """
    return tuple(sorted({int(v.block_m) for v in vs} | {int(v.bm2()) for v in vs}
                        | set(HOST_BMS)))


def feat_from_row(row: Sequence[int], bms: Sequence[int]) -> Dict[str, Any]:
    n_bm = len(bms)
    return dict(experts=int(row[0]), rows=int(row[1]),
                k_tiles={int(b): int(row[2 + i]) for i, b in enumerate(bms)},
                r_in=int(row[2 + n_bm]), u_in=int(row[3 + n_bm]),
                hot_rows=int(row[4 + n_bm]), flat_rows=int(row[5 + n_bm]),
                plan_pad=int(row[6 + n_bm]), plan_tiles=int(row[7 + n_bm]))


def calib_points(sweeps: Dict[str, Any], exclude: Optional[str] = None) -> List[Dict[str, Any]]:
    """Pooled calibration rows: every legal arm of every calibration cell, bottleneck rank."""
    from weave_moe.mega.features import reduce_routing_vec
    pts = []
    for model, d in sweeps.items():
        if model == exclude:
            continue
        dims = dict(d["dims"]); dims["ep"] = 2; dims["mma_type"] = "fp8xfp4"
        dims["kernel_base"] = "v2"
        for c in d["cells"]:
            vs = build_variants(c, dims)
            bms = ladder_bms(vs)
            rows = reduce_routing_vec(c["vec"], dims["E"], 2, bms)
            # The measured us is the slowest rank (the timer all-reduces MAX); the heavier
            # rank is the bottleneck proxy, chosen without reference to the fitted params.
            worst = max(rows, key=lambda r: (r[1], r[0]))
            for v in vs:
                us = c["us"].get(v.name)
                if us is None:
                    continue
                pts.append(dict(variant=v.name, feat=feat_from_row(worst, bms),
                                dims=dims, us=float(us)))
    return pts


def fit_hp(sweeps, hw, exclude=None, max_nfev=250):
    from weave_moe.mega import hwmodel as hm
    from weave_moe.mega.costmodel import Variant
    pts = calib_points(sweeps, exclude)
    # one variant list per shape is needed for the warp-count blocks; union over all shapes
    allv: Dict[str, Variant] = {}
    for model, d in sweeps.items():
        if model == exclude:
            continue
        dims = dict(d["dims"]); dims["ep"] = 2
        for c in d["cells"]:
            for v in build_variants(c, dims):
                allv.setdefault(v.name, v)
    hp, stats = hm.fit_hwparams(pts, list(allv.values()), hw, "fp8xfp4",
                                max_nfev=max_nfev, l2_bytes=int(hw.l2_bytes or 0))
    hp.kernel_base = "v2"
    return hp, stats


def score_cells(sweeps, hw, hp, models=None, guard_residual=0.0,
                key: str = "holdout_cells") -> Dict[str, Any]:
    from weave_moe.mega import hwmodel as hm
    from weave_moe.mega.features import reduce_routing_vec
    per_model = {}
    all_regrets: List[float] = []
    all_rows: List[Dict[str, Any]] = []
    for model, d in sweeps.items():
        if models is not None and model not in models:
            continue
        dims = dict(d["dims"]); dims["ep"] = 2; dims["mma_type"] = "fp8xfp4"
        dims["kernel_base"] = "v2"
        regrets = []
        recs = []
        for c in d[key]:
            us = {k: float(v) for k, v in c["us"].items() if v is not None}
            vs = build_variants(c, dims)
            bms = ladder_bms(vs)
            rows = reduce_routing_vec(c["vec"], dims["E"], 2, bms)
            table = hm.pack_hw_table(hp, hw, vs, dims)
            idx, pred, margin = hm.select_hw_table_rows(table, rows, None, guard_residual)
            picked = vs[idx].name
            oracle_name = min(us, key=us.get)
            oracle_us = us[oracle_name]
            sel_us = us[picked]
            def_us = us.get("compiled_default", oracle_us)
            reg = (sel_us / oracle_us - 1.0) * 100.0
            regrets.append(reg)
            recs.append(dict(S=c["S"], rt=c["rt"], picked=picked, picked_us=round(sel_us, 3),
                             oracle=oracle_name, oracle_us=round(oracle_us, 3),
                             default_us=round(def_us, 3), regret_pct=round(reg, 4),
                             predicted_us=round(pred, 3),
                             speedup_vs_default=round(def_us / sel_us, 5)))
        n = len(regrets)
        per_model[model] = dict(
            n_cells=n, median_regret_pct=round(statistics.median(regrets), 4),
            mean_regret_pct=round(statistics.mean(regrets), 4),
            max_regret_pct=round(max(regrets), 4),
            within_1pct_rate=round(sum(1 for r in regrets if r <= 1.0) / n, 4),
            within_2pct_rate=round(sum(1 for r in regrets if r <= 2.0) / n, 4),
            top1_hit_rate=round(sum(1 for r in recs if r["picked"] == r["oracle"]) / n, 4),
            geomean_speedup_vs_default=round(math.exp(sum(
                math.log(max(1e-9, r["speedup_vs_default"])) for r in recs) / n), 5),
            cells=recs)
        all_regrets += regrets
        all_rows += [dict(model=model, **r) for r in recs]
    n = len(all_regrets)
    agg = dict(n_cells=n, median_regret_pct=round(statistics.median(all_regrets), 4),
               mean_regret_pct=round(statistics.mean(all_regrets), 4),
               max_regret_pct=round(max(all_regrets), 4),
               within_1pct_rate=round(sum(1 for r in all_regrets if r <= 1.0) / n, 4),
               within_2pct_rate=round(sum(1 for r in all_regrets if r <= 2.0) / n, 4),
               top1_hit_rate=round(sum(1 for r in all_rows if r["picked"] == r["oracle"]) / n, 4),
               geomean_speedup_vs_default=round(math.exp(sum(
                   math.log(max(1e-9, r["speedup_vs_default"])) for r in all_rows) / n), 5))
    return dict(aggregate=agg, per_model=per_model)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("scheme_b", "route_a", "lomo"), default="scheme_b")
    ap.add_argument("--fit", action="store_true", help="fit hardware coefficients on calib cells")
    ap.add_argument("--guard", type=float, default=0.0)
    ap.add_argument("--max-nfev", type=int, default=250)
    ap.add_argument("--out", required=True)
    ap.add_argument("--doc", default=str(REPO / "weave_moe" / "mega" / "profiles" /
                                         f"hwmodel__{HW_ID}__fp8xfp4__v2.json"))
    args = ap.parse_args()
    from weave_moe.mega import hwmodel as hm

    hw = load_hw()
    sweeps = load_sweeps()
    out: Dict[str, Any] = dict(mode=args.mode, hw_id=HW_ID, guard_residual=args.guard)

    if args.mode == "lomo":
        folds = {}
        for held in sweeps:
            hm.ROUTE_A_ONLY = True
            hm._CURVE_CACHE.clear()
            hp, st = fit_hp(sweeps, hw, exclude=held, max_nfev=args.max_nfev)
            res = score_cells(sweeps, hw, hp, models=[held], guard_residual=args.guard)
            folds[held] = dict(fit=st, hwparams=hp.to_dict(), **res)
            a = res["aggregate"]
            print(f"[lomo] held={held:16s} n={a['n_cells']} median={a['median_regret_pct']:.3f}% "
                  f"mean={a['mean_regret_pct']:.3f}% <=2%={a['within_2pct_rate']*100:.1f}% "
                  f"fit_rms={st['rms_rel']*100:.2f}%", flush=True)
        hm.ROUTE_A_ONLY = False
        regs = [c["regret_pct"] for f in folds.values() for c in f["per_model"][
            next(iter(f["per_model"]))]["cells"]]
        n = len(regs)
        out["folds"] = folds
        out["aggregate"] = dict(
            n_cells=n, median_regret_pct=round(statistics.median(regs), 4),
            mean_regret_pct=round(statistics.mean(regs), 4),
            max_regret_pct=round(max(regs), 4),
            within_2pct_rate=round(sum(1 for r in regs if r <= 2.0) / n, 4))
    else:
        hm.ROUTE_A_ONLY = (args.mode == "route_a")
        hm._CURVE_CACHE.clear()
        if args.fit:
            hp, st = fit_hp(sweeps, hw, max_nfev=args.max_nfev)
            out["fit"] = st
            out["hwparams"] = hp.to_dict()
            print(f"[fit] n={st['n']} rms={st['rms_rel']*100:.2f}% "
                  f"median={st['median_abs_rel']*100:.2f}%", flush=True)
        else:
            hp = hm.HwParams.from_dict(json.loads(Path(args.doc).read_text()))
            hp.kernel_base = "v2"
            out["hwparams"] = hp.to_dict()
        res = score_cells(sweeps, hw, hp, guard_residual=args.guard)
        out.update(res)
        hm.ROUTE_A_ONLY = False
    a = out["aggregate"]
    print(f"TOTAL n={a['n_cells']} median={a['median_regret_pct']:.3f}% "
          f"mean={a['mean_regret_pct']:.3f}% <=2%={a['within_2pct_rate']*100:.2f}% "
          f"max={a['max_regret_pct']:.3f}%")
    if "per_model" in out:
        for m, r in out["per_model"].items():
            print(f"  {m:16s} median={r['median_regret_pct']:6.3f}% mean={r['mean_regret_pct']:6.3f}% "
                  f"<=2%={r['within_2pct_rate']*100:5.1f}% top1={r['top1_hit_rate']*100:5.1f}% "
                  f"spd={r['geomean_speedup_vs_default']:.4f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
