#!/usr/bin/env python3
"""GOAL step 4: select for repo-external shapes with NO calibration for those shapes.

Fits hardware params on all 6 reference models per platform, then scores the platform's
candidate ladder for Kimi-K3 (E896 K16 H7168 I3072) and Qwen3-235B (E128 K8 H4096 I1536)
on synthetic routing at several S.  Demonstrates the hardware model generalizes to unseen
(E, K, H, I, token count, EP) without re-calibration (the paper's central claim).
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
from weave_moe.mega import costmodel as cm, hwmodel as hm, workload as wl  # noqa: E402
import loo_study as L  # noqa: E402

SHAPES = {
    "Kimi-K3": dict(E=896, K=16, H=7168, I=3072),
    "Qwen3-235B": dict(E=128, K=8, H=4096, I=1536),
}
S_LIST = [512, 2048, 8192]
ROUTINGS = ["uniform", "zipf:1.2"]


def fit_full(plat):
    prec, hw_id = L.PLATFORMS[plat]
    mp = L.MANIFEST_PLAT[plat]
    hw = L.hw_profile(hw_id)
    models = [k.split("/")[-1] for k in L.MANIFEST["raw"] if k.startswith(f"{mp}/{prec}/")]
    raws = {m: L.load_raw(mp, prec, m) for m in models}
    L.require_snapshots(*raws.values())
    profs = {m: L.bundled_profile(hw_id, raws[m]["model"]) for m in models}
    pts = {m: L.points_of(raws[m]) for m in models}
    vmap = {}
    for m in models:
        for v in profs[m].variants:
            vmap.setdefault(v.name, v)
    train = [p for m in models for p in pts[m]]
    hp, st = hm.fit_hwparams(train, list(vmap.values()), hw, prec, max_nfev=300)
    return hp, hw, list(vmap.values()), prec


def main():
    out = ["# Unseen-shape selection (no calibration for these shapes)", ""]
    for plat in ["b200", "h20", "b300_fp8"]:
        hp, hw, variants, prec = fit_full(plat)
        ep = hw.num_sms and int(L.PLATFORMS[plat][0] and 0)  # placeholder
        ep = 4 if plat.startswith("b") else 8
        out += [f"## {plat} ({prec}, EP{ep})", ""]
        for name, dims in SHAPES.items():
            if dims["E"] % ep:
                continue
            d = dict(dims, mma_type=prec, shared=0, ep=ep)
            out += [f"### {name} E{dims['E']} K{dims['K']} H{dims['H']} I{dims['I']}",
                    "| S | routing | hw pick | pred µs | runner-up | margin |",
                    "|---|---|---|---|---|---|"]
            for S in S_LIST:
                for rt in ROUTINGS:
                    topk, _ = wl.make_routing(rt, S, dims["E"], dims["K"], ep, 20261126)
                    bms = sorted({v.block_m for v in variants} | {v.bm2() for v in variants})
                    feats = cm.features_from_topk(topk.tolist(), dims["E"], ep, bms)
                    preds = {v.name: hm.predict_features(v, feats, d, hp, hw) for v in variants}
                    order = sorted(preds, key=preds.get)
                    pick = order[0]
                    ru = order[1] if len(order) > 1 else pick
                    margin = (preds[ru] - preds[pick]) / preds[pick] if preds[pick] else 0
                    out.append(f"| {S} | {rt} | {pick} | {preds[pick]:.1f} | {ru} | {margin*100:.1f}% |")
            out.append("")
    (HERE / "unseen_shapes.md").write_text("\n".join(out), encoding="utf-8")
    print("WROTE", HERE / "unseen_shapes.md")


if __name__ == "__main__":
    main()
