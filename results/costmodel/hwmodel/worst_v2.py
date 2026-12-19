#!/usr/bin/env python3
"""Diagnostic for the B300 v2 fp8xfp4 LOO folds: which hardware quantity is mis-estimated.

Prints, for the worst holdout / calibration cells, the measured and predicted time of every
candidate so the mis-ranking can be attributed to a physical term (pull chunk q, dispatch
warps, active SMs, asym BM2, bk) instead of a per-model fudge factor.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from weave_moe.mega import costmodel as cm, hwmodel as hm, workload as wl
import loo_study as L

PLAT = "b300v2_fp8"
MP = "b300v2"
PREC, HW_ID = L.PLATFORMS[PLAT]
REPORT = json.loads((HERE / "loo_b300v2.json").read_text(encoding="utf-8"))[PLAT]
hw = L.hw_profile(HW_ID)
# Per-cell measured-vs-predicted attribution needs the measured snapshots (not shipped).
L.require_snapshots()


def rows_for_cell(cell, dims, bms, world, seed):
    topk, _ = wl.make_routing(cell["routing"], int(cell["S"]), dims["E"], dims["K"], world, seed)
    return cm.features_from_topk(topk.tolist(), dims["E"], world, bms)


def main():
    for f in REPORT["folds"]:
        held = f["held_out"]
        hp = hm.HwParams.from_dict(f["hwparams"])
        raw = L.load_raw(MP, PREC, held)
        prof = L.study_profile(MP, PREC, held, HW_ID)
        dims = dict(raw["model"])
        val = L.load_val(MP, PREC, held)
        bms = tuple(prof.block_ms())
        dname = cm.default_variant_name(prof)
        print(f"\n########## held={held} guard={f['guard_margin']:.4f} default={dname}")
        print("  hp:", json.dumps({k: v for k, v in f["hwparams"].items()
                                   if k in ("b_mem", "b_epi", "t0", "t_hoff", "epi_hidden", "overlap_inv_p",
                                            "comm_in_eff", "comm_out_eff", "tc_dw_eff", "hot_straggler")})[:600])
        worst = []
        for cell in val["cells"]:
            meas = {n: u for n, u in cell["us"].items() if isinstance(u, (int, float))}
            feats = rows_for_cell(cell, dims, bms, int(val["world"]), int(val["seed"]))
            preds = {v.name: hm.predict_features(v, feats, dims, hp, hw) for v in prof.variants}
            pick = min(preds, key=preds.get)
            oracle = min(meas, key=meas.get)
            reg = meas[pick] / meas[oracle] - 1.0
            worst.append((reg, cell, meas, preds, pick, oracle, feats))
        worst.sort(key=lambda t: -t[0])
        for reg, cell, meas, preds, pick, oracle, feats in worst[:3]:
            print(f"  -- S={cell['S']} {cell['routing']} regret={reg*100:.2f}% pick={pick} oracle={oracle} "
                  f"cd={meas.get('compiled_default')} rows={[x['rows'] for x in feats]}")
            names = sorted(meas, key=lambda n: meas[n])
            for n in names[:14]:
                if n in ("upstream", "costmodel"):
                    continue
                p = preds.get(n)
                ps = "-" if p is None else f"{p:.2f}"
                es = "-" if p is None else f"{(p-meas[n])/meas[n]*100:+.1f}%"
                print(f"     {n:28s} meas={meas[n]:9.2f} pred={ps:>9} err={es}")
            print(f"     pick pred={preds[pick]:.2f} vs meas={meas[pick]:.2f}; "
                  f"oracle pred={preds.get(oracle)} vs meas={meas[oracle]:.2f}")


if __name__ == "__main__":
    main()
