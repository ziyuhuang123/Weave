#!/usr/bin/env python3
"""Fit deployment hardware params on ALL reference models per platform×precision and store
them as weave_costmodel_hwmodel/v1 documents under weave_moe/mega/profiles/.  These are the
no-calibration fallback the runtime selector uses for unseen shapes (Selection.source=hwmodel).
Also records the leave-one-model-out residual used as the compiled_default guard threshold.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from weave_moe.mega import hwmodel as hm  # noqa: E402
import loo_study as L  # noqa: E402

PROFILES = REPO / "weave_moe" / "mega" / "profiles"


def _loo_folds(plat: str):
    """Folds of the authoritative guarded LOO study for ``plat`` (report + per-platform files)."""
    rep = json.loads((HERE / "loo_report.json").read_text(encoding="utf-8"))
    for p in sorted(HERE.glob("loo_*.json")):
        if p.name in ("loo_report.json", "loo_guard02.json"):
            continue
        rep.update(json.loads(p.read_text(encoding="utf-8")))
    return (rep.get(plat) or {}).get("folds", [])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="", help="fit only this study platform (default: all)")
    args = ap.parse_args()
    mf_path = HERE / "deploy_manifest.json"
    manifest = json.loads(mf_path.read_text(encoding="utf-8")) if mf_path.exists() else {}
    plats = [args.platform] if args.platform else list(L.PLATFORMS)
    for plat in plats:
        prec, hw_id = L.PLATFORMS[plat]
        mp = L.MANIFEST_PLAT[plat]
        hw = L.hw_profile(hw_id)
        models = [k.split("/")[-1] for k in L.MANIFEST["raw"] if k.startswith(f"{mp}/{prec}/")]
        raws = {m: L.load_raw(mp, prec, m) for m in models}
        L.require_snapshots(*raws.values())
        profs = {m: L.study_profile(mp, prec, m, hw_id) for m in models}
        bad = [m for m in models if L.base_mismatch(raws[m], profs[m])]
        if bad:
            print(f"[deploy] {plat}: SKIPPED kernel_base mismatch for {bad}")
            continue
        pts = {m: L.points_of(raws[m]) for m in models}
        vmap = {}
        for m in models:
            for v in profs[m].variants:
                vmap.setdefault(v.name, v)
        variants = list(vmap.values())
        train = [p for m in models for p in pts[m]]
        hp, st = hm.fit_hwparams(train, variants, hw, prec, max_nfev=400)
        # LOO residual for the guard threshold (median over folds).
        resids = []
        for held in models:
            tr = [p for m in models if m != held for p in pts[m]]
            hpf, _ = hm.fit_hwparams(tr, variants, hw, prec, max_nfev=300)
            cal = L.eval_calib_points(raws[held], hpf, hw, profs[held], 0.0)
            val = L.load_val(mp, prec, held)
            hold = L.eval_holdout(val, hpf, hw, profs[held], 0.0) if val else []
            resids.append(L.loo_residual(cal + hold))
        resids.sort()
        guard = resids[len(resids) // 2] if resids else 0.0
        doc = hp.to_dict()
        doc["guard_residual"] = guard
        doc["fit_models"] = models
        doc["fit_rms_rel"] = st["rms_rel"]
        # Distrust envelope from the authoritative guarded LOO study (same source gen_loo_docs
        # uses), so the deploy doc and every LOO doc carry the identical validated shape list.
        doc["distrust_shapes"] = hm.distrust_shapes_from_folds(
            _loo_folds(plat), lambda held: raws[held]["model"])
        doc["variants"] = [dict(name=v.name, env=dict(v.env), block_m=int(v.block_m),
                                block_m2=v.bm2(), adaptive_plan=bool(getattr(v, "adaptive_plan", False)))
                           for v in variants]
        fn = f"hwmodel__{hw_id}__{prec}{L.DOC_SUFFIX.get(plat, '')}.json"
        (PROFILES / fn).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        manifest[f"{plat}/{hw_id}/{prec}"] = dict(file=fn, guard_residual=guard, fit_rms_rel=st["rms_rel"])
        print(f"[deploy] {plat}: {fn} guard={guard:.4f} rms={st['rms_rel']:.4f}")
    (HERE / "deploy_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print("WROTE deploy_manifest.json")


if __name__ == "__main__":
    main()
