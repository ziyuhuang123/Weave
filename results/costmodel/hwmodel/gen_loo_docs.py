#!/usr/bin/env python3
"""Build per-model leave-one-model-out (LOO) hardware-model deploy docs for runtime acceptance.

For each acceptance model M, the hardware parameters are the LOO fold that EXCLUDES M
(fitted on the other models' synthetic-routing calibration points only).  The candidate
variant set is the full platform deploy set (a property of the kernel, not calibration data),
and the compiled_default guard threshold is M's LOO prediction residual.  No tested-model
data enters the parameters.  Pure CPU; reuses the fits already stored in loo_report.json.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from weave_moe.mega import costmodel as cm, hwmodel as hm  # noqa: E402
import loo_study as L  # noqa: E402

PROFILES = REPO / "weave_moe" / "mega" / "profiles"
LOO = json.loads((HERE / "loo_report.json").read_text(encoding="utf-8"))
# per-platform reports (e.g. loo_b300v2.json) extend the main one without rewriting it
for _p in sorted(HERE.glob("loo_*.json")):
    if _p.name in ("loo_report.json", "loo_guard02.json"):
        continue
    LOO.update(json.loads(_p.read_text(encoding="utf-8")))

# harness model name -> (E, K, H, I)
HARNESS_MODELS = {
    "minimax_m3": (128, 4, 6144, 3072),
    "qwen38max": (512, 10, 8192, 2048),
    "DeepSeek-V4-Flash": (256, 6, 4096, 2048),
    "Qwen3.5-35B-A3B": (256, 8, 2048, 512),
    "Qwen3.5-122B-A10B": (256, 8, 3072, 1024),
    "Qwen3.5-397B-A17B": (512, 10, 4096, 1024),
}
# study platform -> (prec, hw_id, out subdir)
TARGETS = {
    "b200": ("fp8xfp4", "sm100_nvidia_b200_152sm_ep4", "b200"),
    "b300_fp8": ("fp8xfp4", "sm103_nvidia_b300_148sm_ep4", "b300_fp8"),
    "b300v2_fp8": ("fp8xfp4", "sm103_nvidia_b300_148sm_ep4", "b300v2_fp8"),
}


def _dims_key(m):
    return (int(m["E"]), int(m["K"]), int(m["H"]), int(m["I"]))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="", help="only this study platform (default: all targets)")
    args = ap.parse_args()
    out_root = HERE / "loo_docs"
    for plat, (prec, hw_id, sub) in TARGETS.items():
        if args.platform and plat != args.platform:
            continue
        if plat not in LOO:
            print(f"[{plat}] no LOO report yet, skipped")
            continue
        suf = L.DOC_SUFFIX.get(plat, "")
        mp = L.MANIFEST_PLAT[plat]
        folds = LOO[plat]["folds"]
        # map each fold's held-out model to dims via its raw calib file
        fold_by_dims = {}
        for f in folds:
            held = f["held_out"]
            raw = L.load_raw(mp, prec, held)
            fold_by_dims[_dims_key(raw["model"])] = f
        deploy = json.loads((PROFILES / f"hwmodel__{hw_id}__{prec}{suf}.json").read_text(encoding="utf-8"))
        full_variants = deploy["variants"]
        full_names = {v["name"] for v in full_variants}
        # Shapes whose LOO holdout verdict loses to compiled_default keep the default at
        # runtime (rule 6 bottom line).  Same validated envelope on every fold's doc.
        distrust = hm.distrust_shapes_from_folds(
            folds, lambda held: L.load_raw(mp, prec, held)["model"])
        for hname, dims in HARNESS_MODELS.items():
            f = fold_by_dims.get(dims)
            assert f is not None, f"no LOO fold for {hname} {dims} on {plat}"
            doc = dict(f["hwparams"])
            doc["variants"] = full_variants
            doc["guard_residual"] = float(f["loo_residual"])
            doc["fit_rms_rel"] = float(f["fit"].get("rms_rel", 0.0))
            doc["fit_models"] = [m for m in LOO[plat]["models"] if m != f["held_out"]]
            doc["held_out_model"] = f["held_out"]
            doc["distrust_shapes"] = distrust
            doc["loo_note"] = "hardware params fitted excluding the tested model; synthetic routing only"
            d = out_root / sub / hname
            d.mkdir(parents=True, exist_ok=True)
            (d / f"hwmodel__{hw_id}__{prec}{suf}.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
            # verify the model's op-profile variants are a subset of the full deploy set
            E, K, H, I = dims
            hname_key = next((m for m in LOO[plat]["models"]
                              if _dims_key(L.load_raw(mp, prec, m)["model"]) == dims), None)
            subset = "n/a"
            if hname_key is not None:
                snap = L.load_raw(mp, prec, hname_key)
                if snap.get("pruned") and mp in L.RAW_IS_PROFILE:
                    # The v2 study evaluates against its own snapshot so the kernel base matches
                    # the measured points; that snapshot is not shipped (supervisor 04:00).
                    subset = "n/a (snapshot not shipped)"
                else:
                    op = (L.bundled_profile(hw_id, snap["model"]) if snap.get("pruned")
                          else L.study_profile(mp, prec, hname_key, hw_id))
                    missing = [v.name for v in op.variants if v.name not in full_names]
                    subset = "OK" if not missing else f"MISSING {missing}"
            print(f"[{plat}] {hname:22s} held={f['held_out']:16s} guard={doc['guard_residual']:.4f} "
                  f"rms={doc['fit_rms_rel']:.4f} op_subset={subset}")
    print("WROTE", out_root)


if __name__ == "__main__":
    main()
