#!/usr/bin/env python3
"""Fit a platform's hardware-model coefficients from measured sweep cells (no GPU).

Input: ``weave_measured_sweep/v1`` files (tests/bench_measured_sweep.py) whose cells carry
the full all-reduced routing vector ``vec``.  The per-rank features the paper formula needs
(experts / rows / k_tiles / hot_rows / r_in / u_in) are rebuilt from that vector exactly as
``costmodel.features_from_topk`` would, and the bottleneck rank is picked with the same key
``costmodel_calibrate`` uses, so the fit sees the same quantities a calibration run records.

The coefficients are hardware-only: no model identity enters them, only (H, I, byte widths)
through dims and the routing counts through the features.  ``guard_residual`` is the median
leave-one-token-level-out residual, the same construction the shipped deploy docs use (they
take the median leave-one-model-out residual); a shape whose predicted gain does not clear
that guard keeps compiled_default.

    python tools/fit_hwmodel_from_sweep.py --l0 work/hw__...ep2.json \
        --doc work/hwmodel__...ep2__fp8xfp4__v2.json \
        --sweep work/sweep_q38_all.json work/sweep_kimi_all.json \
        --out work/hwmodel__...ep2__fp8xfp4__v2.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def cell_features(vec, E, world, bms):
    """Bottleneck-rank feature dict of one cell, rebuilt from the all-reduced vector."""
    from weave_moe.mega import costmodel as cm
    epr = E // world
    hist = [int(x) for x in vec[:E]]
    r_in = [int(x) for x in vec[E:E + world]]
    u_in = [int(x) for x in vec[E + world:E + 2 * world]]
    hists = [hist[d * epr:(d + 1) * epr] for d in range(world)]
    feats = cm.features_from_hists(hists, bms)
    for d, f in enumerate(feats):
        f["r_in"] = r_in[d]
        f["u_in"] = u_in[d]
    return max(feats, key=lambda f: (f["rows"], f.get("r_in", 0), f.get("hot_rows", 0),
                                     sum(f["k_tiles"].values())))


def collect(sweeps, variants, only_routings=frozenset()):
    """(points, levels) pooled over every measured cell and every doc variant."""
    from weave_moe.mega import hwmodel as hm
    vmap = {v.name: v for v in variants}
    bms = hm._distinct_bms(variants)
    points, levels = [], []
    for sw in sweeps:
        dims0 = sw["dims"]
        for c in sw["cells"]:
            if "us" not in c or "vec" not in c:
                continue
            if only_routings and c.get("rt") not in only_routings:
                continue
            dims = dict(E=int(dims0["E"]), K=int(dims0["K"]), H=int(dims0["H"]),
                        I=int(dims0["I"]), shared=0, mma_type=sw["mma_type"],
                        ep=int(sw["world"]), kernel_base=sw.get("kernel_base", "v1"))
            feat = cell_features(c["vec"], dims["E"], dims["ep"], bms)
            lvl = int(c["S"])
            for name, us in c["us"].items():
                if name not in vmap or us is None:
                    continue
                points.append(dict(feat=feat, us=float(us), dims=dims, variant=name,
                                   S=lvl, model=sw["model"], rt=c["rt"]))
            levels.append(lvl)
    return points, sorted(set(levels))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--l0", required=True)
    ap.add_argument("--doc", required=True, help="deploy doc supplying the candidate set")
    ap.add_argument("--sweep", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-nfev", type=int, default=400)
    ap.add_argument("--fit-tile-overlap", action="store_true",
                    help="fit the first-tile weight/TC overlap coefficient (default keeps 0)")
    ap.add_argument("--fit-schedule", action="store_true",
                    help="fit host STAGES/SMEM/STORE_BM physical terms (default keeps them off)")
    ap.add_argument("--report", default="", help="also write the fit/holdout report JSON here")
    ap.add_argument("--routings", default="",
                    help="comma-separated routing labels to fit on (default: all). Keep the "
                         "held-out token group out of the fit as well as out of the table.")
    args = ap.parse_args(argv)
    only = frozenset(x.strip() for x in args.routings.split(",") if x.strip())

    from weave_moe.mega import costmodel as cm
    from weave_moe.mega import hwmodel as hm

    hw = cm.load_hw_profile(Path(args.l0))
    doc = json.loads(Path(args.doc).read_text(encoding="utf-8"))
    variants = hm.variants_from_doc(doc)
    sweeps = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.sweep]
    points, levels = collect(sweeps, variants, only)
    if not points:
        raise SystemExit("no measured points (cells need both 'us' and 'vec')")
    mma = sweeps[0]["mma_type"]
    print(f"[fit] {len(points)} points, {len(levels)} token levels, {len(variants)} candidates")

    hp, st = hm.fit_hwparams(points, variants, hw, mma, max_nfev=args.max_nfev,
                             fit_tile_overlap=args.fit_tile_overlap, fit_schedule=args.fit_schedule)
    print(f"[fit] whole: rms_rel={st['rms_rel']:.4f} median_abs_rel={st['median_abs_rel']:.4f} "
          f"max_abs_rel={st['max_abs_rel']:.4f} nfev={st['nfev']}")

    # Leave-one-token-level-out: the guard must reflect generalization to an unmeasured token
    # level, not the in-sample residual of the levels the fit already saw.
    residuals, folds = [], []
    for lvl in levels:
        cal = [p for p in points if p["S"] != lvl]
        hold = [p for p in points if p["S"] == lvl]
        if not cal or not hold:
            continue
        hpf, _ = hm.fit_hwparams(cal, variants, hw, mma, max_nfev=args.max_nfev,
                                 fit_tile_overlap=args.fit_tile_overlap, fit_schedule=args.fit_schedule)
        rel = [abs(hm.predict_rank_us(next(v for v in variants if v.name == p["variant"]),
                                      p["feat"], p["dims"], hpf, hw) - p["us"]) / p["us"]
               for p in hold]
        rel.sort()
        med = rel[len(rel) // 2]
        residuals.append(med)
        folds.append(dict(held_out_S=lvl, n_holdout=len(hold), median_abs_rel=med,
                          max_abs_rel=max(rel)))
        print(f"[loo] hold S={lvl:6d}: n={len(hold):4d} median_abs_rel={med:.4f} max={max(rel):.4f}")
    residuals.sort()
    guard = residuals[len(residuals) // 2] if residuals else 0.0

    out = hp.to_dict()
    for k in ("kernel_base", "variants", "candidate_shapes", "provenance"):
        if k in doc:
            out[k] = doc[k]
    out.update(hw_id=doc["hw_id"], precision=mma, family=hw.family, num_sms=hw.num_sms,
               guard_residual=guard, fit_rms_rel=st["rms_rel"],
               fit_models=sorted({p["model"] for p in points}),
               params_state="fitted on this platform's measured EP2 sweep cells",
               distrust_shapes=[],
               fit_stats={k: st[k] for k in ("n", "rms_rel", "median_abs_rel", "max_abs_rel",
                                             "nfev", "measured", "measured_fixed", "epi_hidden",
                                             "t_hoff_active", "disabled", "fit_tile_overlap",
                                             "tile_overlap", "fit_schedule", "weight_latency_us",
                                             "store_exposure_us")},
               loo_token_levels=folds)
    out["provenance"] = dict(doc.get("provenance") or {},
                             fit_sweeps=[Path(p).name for p in args.sweep],
                             fitter="tools/fit_hwmodel_from_sweep.py")
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"[fit] wrote {p} guard_residual={guard:.4f}")
    if args.report:
        Path(args.report).write_text(json.dumps(
            dict(whole=st, guard_residual=guard, folds=folds, n_points=len(points),
                 levels=levels), indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
