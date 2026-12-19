#!/usr/bin/env python3
"""Supervisor 2026-12-03 11:00 item 1: worst-10 cells, per-candidate measured vs predicted,
and which hardware quantity is mis-estimated.  Refits each platform's worst held-out fold."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from weave_moe.mega import costmodel as cm, hwmodel as hm  # noqa: E402
import loo_study as L  # noqa: E402

R = json.loads((HERE / "loo_report.json").read_text(encoding="utf-8"))
# Refits from the measured snapshots and ranks individual cells: both are regeneration-only
# inputs, not shipped (supervisor 04:00).  worst_cells.md is the shipped result.
L.require_snapshots()

# collect worst cells across platforms (holdout preferred, else calib)
worst = []
for plat, rep in R.items():
    for f in rep["folds"]:
        cells = f["holdout"] or f["calib"]
        tag = "hold" if f["holdout"] else "calib"
        for c in cells:
            worst.append((c["regret"], plat, f["held_out"], tag, c))
worst.sort(key=lambda t: t[0], reverse=True)

out = ["# Worst-10 cells: per-candidate measured vs predicted (hw model)", ""]
seen = set()
shown = 0
for reg, plat, held, tag, c in worst:
    key = (plat, held, c.get("S"), c.get("routing", c.get("kind")))
    if key in seen:
        continue
    seen.add(key)
    prec, hw_id = L.PLATFORMS[plat]
    mp = L.MANIFEST_PLAT[plat]
    hw = L.hw_profile(hw_id)
    models = [k.split("/")[-1] for k in L.MANIFEST["raw"] if k.startswith(f"{mp}/{prec}/")]
    raws = {m: L.load_raw(mp, prec, m) for m in models}
    profs = {m: L.bundled_profile(hw_id, raws[m]["model"]) for m in models}
    pts = {m: L.points_of(raws[m]) for m in models}
    train = [p for m in models if m != held for p in pts[m]]
    vmap = {}
    for m in models:
        if m == held:
            continue
        for v in profs[m].variants:
            vmap.setdefault(v.name, v)
    hp, st = hm.fit_hwparams(train, list(vmap.values()), hw, prec, max_nfev=300)
    prof = profs[held]
    dims = dict(raws[held]["model"])
    # find the matching point/cell to get per-candidate measured + feat
    if tag == "calib":
        pt = next(p for p in raws[held]["method"]["points"]
                  if p.get("S") == c.get("S") and p.get("kind") == c.get("kind"))
        f = pt["feat"]
        measured = pt["us"]
        feats = [f]
        label = f"S={c.get('S')} kind={c.get('kind')}"
    else:
        val = L.load_val(mp, prec, held)
        cell = next(x for x in val["cells"] if x["S"] == c.get("S") and x["routing"] == c.get("routing"))
        topk, _ = L.wl.make_routing(cell["routing"], int(cell["S"]), dims["E"], dims["K"],
                                    int(val["world"]), int(val.get("seed", 20261126)))
        feats = cm.features_from_topk(topk.tolist(), dims["E"], int(val["world"]), tuple(prof.block_ms()))
        measured = {n: a["median_us"] for n, a in cell["arms"].items()
                    if isinstance(a, dict) and a.get("median_us") is not None}
        label = f"S={c.get('S')} routing={c.get('routing')}"
    preds = {v.name: hm.predict_features(v, feats, dims, hp, hw) for v in prof.variants}
    out += [f"## {plat} / {held} / {tag} / {label}  (regret {reg*100:.1f}%)",
            f"pick={c['pick']} oracle={c['oracle']}; LOO residual={f['loo_residual']*100:.2f}% "
            f"guard={f['guard_margin']*100:.2f}%",
            "", "| candidate | measured µs | predicted µs | rel err |", "|---|---|---|---|"]
    for n, u in sorted(measured.items(), key=lambda kv: kv[1])[:10]:
        p = preds.get(n)
        err = f"{(p-u)/u*100:+.1f}%" if p else "—"
        out.append(f"| {n} | {u:.1f} | {p:.1f} | {err} |" if p else f"| {n} | {u:.1f} | — | — |")
    out.append("")
    shown += 1
    if shown >= 10:
        break

(HERE / "worst_cells.md").write_text("\n".join(out), encoding="utf-8")
print("WROTE", HERE / "worst_cells.md")
print("\n".join(out[:40]))
