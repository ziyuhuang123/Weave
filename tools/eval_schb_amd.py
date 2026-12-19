#!/usr/bin/env python3
"""SCHB_q4 AMD: fit shared physical coefficients, evaluate the 144-cell unseen-routing
holdout and the strict leave-one-new-model-out (LOMO) Route A fallback, and emit the
v2 deploy document + SCHB_REPORT_amd.json.

Scheme B GEMM curves come from tools/gemm_probe.py (real machine).  Calibration uses the
shared read-only pool's 66 calib cells/model; the 24 holdout cells/model use different
routing seeds and are NEVER fitted.  LOMO drops the held-out model's curves entirely and
refits the shared coefficients without it, so Route A must price a completely unseen (H,I)
from the nearest measured shape by the FLOPs/weight-byte HI ratio.

    python tools/eval_schb_amd.py [--fit-only] [--no-lomo] [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve()
REPO = _HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from weave_moe.mega import costmodel as cm, hwmodel as hm  # noqa: E402
from weave_moe.mega.features import reduce_routing_vec, rows_to_feature_dicts  # noqa: E402
from ep8_race_configs import MODEL_MAP, ARMS  # noqa: E402

HW_ID = "gfx942_amd_instinct_mi308x_80cu_ep8"
PREC = "fp8xfp8"
SHARED = Path("/var/tmp/wvrace_ts_amd/shared/work")
PROFILE_DIR = REPO / "weave_moe" / "mega" / "profiles"


def _variant(name, env):
    adaptive = str(env.get("WEAVE_ADAPT_BM", "1")) != "0"
    if adaptive:
        bm = 64
    else:
        bm = int(str(env.get("WEAVE_GEMM1_CONFIG", "64")).split(":")[0])
    bm2 = int(str(env.get("WEAVE_GEMM2_CONFIG", str(bm))).split(":")[0]) if not adaptive else bm
    return cm.Variant(name=name, env=dict(env), block_m=bm, block_m2=bm2, adaptive_plan=adaptive)


def arm_variants():
    return [_variant(n, e) for n, e in ARMS.items()]


def load_sweeps():
    out = {}
    for paper, kern in MODEL_MAP.items():
        p = SHARED / f"sweep__{HW_ID}__{paper}.json"
        out[paper] = json.loads(p.read_text(encoding="utf-8"))
    return out


def cell_feats(cell, dims, bms):
    rows = reduce_routing_vec(cell["vec"], int(dims["E"]), 8, tuple(bms))
    feats = rows_to_feature_dicts(rows, tuple(bms))
    # bottleneck rank = most received rows (the synchronized kernel is bottleneck-bound)
    bi = max(range(len(rows)), key=lambda r: rows[r][1])
    return feats, feats[bi], rows


def calib_points(sweeps, variants, models=None):
    bms = hm._distinct_bms(variants)
    pts = []
    for paper, sw in sweeps.items():
        if models is not None and paper not in models:
            continue
        dims = dict(sw["dims"], mma_type=PREC, ep=8)
        for cell in sw["cells"]:
            _, feat, _ = cell_feats(cell, dims, bms)
            for v in variants:
                us = cell["us"].get(v.name)
                if us is None or us <= 0:
                    continue
                pts.append(dict(variant=v.name, feat=feat, dims=dims, us=float(us)))
    return pts


def fit(sweeps, variants, hw, models=None, max_nfev=300):
    pts = calib_points(sweeps, variants, models)
    hp, stats = hm.fit_hwparams(pts, variants, hw, PREC, max_nfev=max_nfev)
    return hp, stats


def evaluate(sweeps, variants, hp, hw, cells_key="holdout_cells", models=None):
    """Per-cell selection regret vs the fastest measured arm + speedup vs the auto default.

    Each model only measures its shape-legal arm subset (the shared pool skips illegal
    combos, e.g. no f64+* on dskv4-flash, no a16* on qwen3.5-397b), so candidates are
    restricted per model to the arms present in every cell -- mirroring the runtime
    ``filter_legal_variants`` gate.  Regret is measured against the fastest legal arm.
    """
    regrets, speedups, picks = [], [], []
    per_model = {}
    for paper, sw in sweeps.items():
        if models is not None and paper not in models:
            continue
        dims = dict(sw["dims"], mma_type=PREC, ep=8)
        cells = sw[cells_key]
        if not cells:
            continue
        legal = set(cells[0]["us"].keys())
        for cell in cells:
            legal &= set(cell["us"].keys())
        mvars = [v for v in variants if v.name in legal]
        bms = hm._distinct_bms(mvars)
        names = [v.name for v in mvars]
        table = hm.pack_hw_table(hp, hw, mvars, dims)
        mr, ms = [], []
        for cell in cells:
            rows = reduce_routing_vec(cell["vec"], int(dims["E"]), 8, tuple(bms))
            idx, pred, _ = hm._select_hw_rows_py(table, rows, -1, 0.0)
            us = cell["us"]
            best = min(us[n] for n in names)
            pick_us = us[names[idx]]
            regret = pick_us / best - 1.0
            speedup = us["auto"] / pick_us
            regrets.append(regret); speedups.append(speedup)
            mr.append(regret); ms.append(speedup)
            picks.append(dict(model=paper, S=cell["S"], rt=cell["rt"],
                              pick=names[idx], regret=regret, speedup=speedup))
        per_model[paper] = dict(n=len(mr), median_regret=_median(mr), mean_regret=_mean(mr),
                                geomean_speedup=_geomean(ms))
    return dict(n=len(regrets), median_regret=_median(regrets), mean_regret=_mean(regrets),
                max_regret=max(regrets) if regrets else 0.0,
                hit_2pct=sum(1 for r in regrets if r <= 0.02) / max(1, len(regrets)),
                geomean_speedup=_geomean(speedups), per_model=per_model, picks=picks)


def _median(a):
    if not a: return 0.0
    s = sorted(a); n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _mean(a):
    return sum(a) / len(a) if a else 0.0


def _geomean(a):
    a = [x for x in a if x > 0]
    return math.exp(sum(math.log(x) for x in a) / len(a)) if a else 0.0


def lomo(sweeps, variants, hw):
    """Strict leave-one-new-model-out: drop the model's curves AND refit without it."""
    ck = f"{HW_ID}|{PREC}"
    full_pool = hm.load_curve_pool(HW_ID, PREC)
    folds = []
    for paper, sw in sweeps.items():
        dims = sw["dims"]
        HI = (int(dims["H"]), int(dims["I"]))
        saved = dict(full_pool)
        reduced = {hi: doc for hi, doc in full_pool.items() if hi != HI}
        hm._CURVE_POOL[ck] = reduced
        try:
            others = [p for p in sweeps if p != paper]
            hp, stats = fit(sweeps, variants, hw, models=others, max_nfev=200)
            ev = evaluate(sweeps, variants, hp, hw, "holdout_cells", models=[paper])
            cal = evaluate(sweeps, variants, hp, hw, "cells", models=[paper])
            folds.append(dict(held_out=paper, HI=list(HI), fit_rms=stats["rms_rel"],
                              holdout=ev, calib=cal,
                              route_a="nearest-HI-ratio" if reduced else "first-principles"))
        finally:
            hm._CURVE_POOL[ck] = saved
    return folds


def write_doc(hp, variants, guard_residual=0.0):
    doc = hp.to_dict()
    doc["default_preferred"] = True
    doc["guard_residual"] = guard_residual
    doc["gemm_curves"] = f"gemm__{HW_ID}__<H>_<I>_{PREC}.json (tools/gemm_probe.py, real machine)"
    doc["variants"] = [dict(name=v.name, env=dict(v.env), block_m=int(v.block_m),
                            block_m2=int(v.bm2()), adaptive_plan=bool(v.adaptive_plan))
                       for v in variants]
    p = PROFILE_DIR / f"hwmodel__{HW_ID}__{PREC}.json"
    p.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-only", action="store_true")
    ap.add_argument("--no-lomo", action="store_true")
    ap.add_argument("--max-nfev", type=int, default=300)
    ap.add_argument("--out", default=str(REPO.parent / "SCHB_REPORT_amd.json"))
    args = ap.parse_args()

    hw = cm.find_hw_profile(HW_ID)
    assert hw is not None, "missing L0 hw profile"
    sweeps = load_sweeps()
    variants = arm_variants()
    pool = hm.load_curve_pool(HW_ID, PREC)
    print(f"[eval] {len(sweeps)} models, {len(variants)} arms, {len(pool)} measured GEMM curves", flush=True)
    if not pool:
        print("[eval] WARNING: no Scheme B curves found -- run tools/gemm_probe.py first", flush=True)

    t0 = time.perf_counter()
    hp, stats = fit(sweeps, variants, hw, max_nfev=args.max_nfev)
    print(f"[eval] fit rms_rel={stats['rms_rel']:.4f} median={stats['median_abs_rel']:.4f} "
          f"n={stats['n']} ({time.perf_counter()-t0:.1f}s)", flush=True)
    doc_path = write_doc(hp, variants)
    print(f"[eval] wrote deploy doc {doc_path}", flush=True)

    holdout = evaluate(sweeps, variants, hp, hw, "holdout_cells")
    calib = evaluate(sweeps, variants, hp, hw, "cells")
    print(f"[eval] HOLDOUT n={holdout['n']} median_regret={holdout['median_regret']*100:.3f}% "
          f"mean={holdout['mean_regret']*100:.3f}% geomean_speedup={holdout['geomean_speedup']:.4f}", flush=True)
    print(f"[eval] CALIB   median_regret={calib['median_regret']*100:.3f}% "
          f"mean={calib['mean_regret']*100:.3f}%", flush=True)

    folds = [] if args.no_lomo else lomo(sweeps, variants, hw)
    for f in folds:
        print(f"[eval] LOMO {f['held_out']}: holdout median={f['holdout']['median_regret']*100:.3f}% "
              f"mean={f['holdout']['mean_regret']*100:.3f}% speedup={f['holdout']['geomean_speedup']:.4f} "
              f"({f['route_a']})", flush=True)

    report = dict(schema="schb_report_amd/v1", hw_id=HW_ID, precision=PREC,
                  scheme="B (real-machine GEMM curves) + Route A (LOMO fallback)",
                  fit=stats, holdout=holdout, calib=calib, lomo=folds,
                  acceptance=dict(holdout_median_le=0.008, holdout_mean_le=0.018,
                                  holdout_speedup_ge=1.015,
                                  holdout_pass=(holdout["median_regret"] <= 0.008
                                                and holdout["mean_regret"] <= 0.018
                                                and holdout["geomean_speedup"] >= 1.015)),
                  hp=hp.to_dict())
    Path(args.out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"[eval] wrote report {args.out}", flush=True)
    print(f"[eval] ACCEPTANCE holdout_pass={report['acceptance']['holdout_pass']}", flush=True)


if __name__ == "__main__":
    main()
