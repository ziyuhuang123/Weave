"""Independent recomputation + integrity/leakage audit of the B300 EP4 fp4/bf16 cost-model runs.

Two groups are reported separately (calibration and validation must stay disjoint):
  reference : val_<model>_<mma>_ep4.json  S=1024/4096/8192/16384 x 6 routings  (24 cells)
  holdout   : ho_<model>_<mma>_ep4.json   S=2048/6144/12288 x zipf:0.7/1.2/2.0 (9 cells)
The pass/fail verdict is taken from the HOLDOUT group only.

Usage: python tests/audit_costmodel_fp4_holdout.py <results_dir> [<out_json>]
       python tests/audit_costmodel_fp4_holdout.py --selftest
"""
import json
import math
import pathlib
import sys

HOLDOUT_S = {2048, 6144, 12288}
HOLDOUT_ROUTINGS = {"zipf:0.7", "zipf:1.2", "zipf:2.0"}
NATURAL_KINDS = {"real", "natural", "routing"}
NAME_MAP = {"qwen3.8-2.4t": "Qwen3.8-2.4T", "qwen3.5-35b": "Qwen3.5-35B",
            "qwen3.5-122b": "Qwen3.5-122B", "qwen3.5-397b": "Qwen3.5-397B",
            "minimax-m3": "MiniMax-M3", "dskv4-flash": "DSKv4-Flash"}


def geomean(xs):
    xs = [x for x in xs if x is not None and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def recompute(val):
    """Recompute every metric from the raw per-arm medians; never trust summary."""
    cells = val.get("cells", [])
    mo, mr, mcd, mhw = [], [], [], []
    mismatch, skipped, bad_acc, rt_fail, errs = [], 0, 0, 0, []
    spear = []
    for c in cells:
        arms = c.get("arms", {})
        meas = {n: a["median_us"] for n, a in arms.items() if a.get("median_us") is not None}
        skipped += sum(1 for a in arms.values() if a.get("status") == "skipped")
        bad_acc += sum(1 for a in arms.values() if a.get("status") == "accuracy_failed")
        rt = c.get("runtime")
        if isinstance(rt, dict) and not rt.get("ok"):
            rt_fail += 1
        for v in (c.get("predicted_rel_err") or {}).values():
            if v is not None:
                errs.append(abs(v))
        if c.get("spearman") is not None:
            spear.append(c["spearman"])
        mu = (c.get("model") or {}).get("us")
        pick = (c.get("model") or {}).get("pick")
        if mu is None or not meas:
            mismatch.append(dict(S=c.get("S"), routing=c.get("routing"), why="no model us / no measured arm",
                                 error=c.get("error")))
            continue
        if pick not in meas or abs(meas[pick] - mu) > 1e-6:
            mismatch.append(dict(S=c.get("S"), routing=c.get("routing"), why="model.us != arms[pick].median_us"))
        best = min(meas, key=meas.get)
        if (c.get("oracle") or {}).get("arm") != best:
            mismatch.append(dict(S=c.get("S"), routing=c.get("routing"), why="oracle.arm != argmin(measured)"))
        mo.append(mu / meas[best])
        mr.append(mu / meas[best] - 1.0)
        if meas.get("compiled_default"):
            mcd.append(mu / meas["compiled_default"])
        if meas.get("hw_default"):
            mhw.append(mu / meas["hw_default"])
    errs.sort()
    return dict(n_cells=len(cells), n=len(mo), geomean_oracle=geomean(mo),
                max_regret=max(mr) if mr else None, geomean_cd=geomean(mcd), geomean_hw=geomean(mhw),
                pred_abs_rel_err_median=errs[len(errs) // 2] if errs else None,
                spearman_min=min(spear) if spear else None,
                mismatches=mismatch, skipped_arms=skipped, bad_accuracy=bad_acc,
                runtime_check_failures=rt_fail, runtime_wiring_ok=(rt_fail == 0))


def verdict(r):
    """The GOAL's three bars plus measurement integrity.

    The runtime-selector wiring check is reported separately (`runtime_wiring_ok`): it compares
    RuntimeSelector against the offline model and is not one of the pass/fail bars.
    """
    return bool(r["geomean_oracle"] is not None and r["geomean_oracle"] <= 1.02
                and r["max_regret"] is not None and r["max_regret"] <= 0.05
                and r["geomean_cd"] is not None and r["geomean_cd"] <= 1.0
                and not r["mismatches"] and r["bad_accuracy"] == 0)


def cell_feat_sigs(val, bms):
    """(S, rows, r_in, u_in, k_tiles...) signature of every rank of every cell."""
    sigs = []
    for c in val.get("cells", []):
        rs = c.get("routing_stats") or {}
        rows, r_in, u_in = rs.get("rank_rows") or [], rs.get("r_in") or [], rs.get("u_in") or []
        kt = rs.get("k_tiles_by_bm") or {}
        for j in range(len(rows)):
            sigs.append((c["S"], rows[j], r_in[j] if j < len(r_in) else 0,
                         u_in[j] if j < len(u_in) else 0,
                         tuple(tuple(kt.get(str(b), []))[j] if j < len(kt.get(str(b), [])) else 0
                               for b in bms)))
    return sigs


def calib_info(op):
    pts = (op.get("method") or {}).get("points") or []
    kinds = sorted({p.get("kind", "?") for p in pts})
    bms = sorted({int(v["block_m"]) for v in op.get("variants", [])}
                 | {int(v.get("block_m2") or v["block_m"]) for v in op.get("variants", [])})
    sigs = set()
    for p in pts:
        f = p.get("feat") or {}
        kt = f.get("k_tiles") or {}
        sigs.add((p.get("S"), f.get("rows"), f.get("r_in", 0), f.get("u_in", 0),
                  tuple(kt.get(str(b), kt.get(b, 0)) for b in bms)))
    return dict(n_points=len(pts), kinds=kinds, skipped=(op.get("method") or {}).get("skipped") or [],
                natural=any(k in NATURAL_KINDS for k in kinds),
                has_routing_field=any("routing" in p for p in pts),
                holdout_S_in_calib=sorted({p.get("S") for p in pts} & HOLDOUT_S),
                sigs=sigs, bms=bms)


def audit_pair(op, val, group):
    ci = calib_info(op) if op else None
    r = recompute(val)
    leak = 0
    if ci:
        sigs = set(cell_feat_sigs(val, ci["bms"]))
        leak = len(sigs & ci["sigs"])
    r["exact_feat_leakage"] = leak
    r["group"] = group
    return r, ci


def find(res, prefix, model, mma):
    """Accept both the archive naming (_fp4_) and the remote queue naming (_fp4xfp4_)."""
    for suffix in (mma, {"fp4": "fp4xfp4", "bf16": "bf16"}[mma]):
        p = res / f"{prefix}_{model}_{suffix}_ep4.json"
        if p.is_file():
            return p
    return None


def selftest():
    """Check the recomputation against a hand-built fixture with a known answer."""
    arms = {"bm64": {"median_us": 100.0, "status": "ok"},
            "bm128": {"median_us": 120.0, "status": "ok"},
            "compiled_default": {"median_us": 110.0, "status": "ok"},
            "hw_default": {"median_us": 110.0, "status": "ok"},
            "bm192": {"median_us": None, "status": "skipped"}}
    val = {"cells": [
        {"S": 2048, "routing": "zipf:0.7", "arms": arms, "model": {"pick": "bm64", "us": 100.0},
         "oracle": {"arm": "bm64", "us": 100.0},
         "routing_stats": {"rank_rows": [100, 100, 100, 100], "r_in": [0, 0, 0, 0],
                           "u_in": [0, 0, 0, 0], "k_tiles_by_bm": {"64": [1, 1, 1, 1]}}},
        {"S": 6144, "routing": "zipf:1.2", "arms": arms, "model": {"pick": "bm128", "us": 120.0},
         "oracle": {"arm": "bm64", "us": 100.0},
         "routing_stats": {"rank_rows": [100, 100, 100, 100], "r_in": [0, 0, 0, 0],
                           "u_in": [0, 0, 0, 0], "k_tiles_by_bm": {"64": [1, 1, 1, 1]}}},
    ]}
    r = recompute(val)
    assert r["n"] == 2 and r["skipped_arms"] == 2, r
    assert abs(r["geomean_oracle"] - math.sqrt(1.0 * 1.2)) < 1e-9, r
    assert abs(r["max_regret"] - 0.2) < 1e-9, r
    assert abs(r["geomean_cd"] - math.sqrt((100 / 110) * (120 / 110))) < 1e-9, r
    assert not r["mismatches"], r
    assert not verdict(r), "20% regret must fail the 5% bar"
    # a tampered model.us must be caught by the integrity check
    bad = json.loads(json.dumps(val))
    bad["cells"][0]["model"]["us"] = 999.0
    assert recompute(bad)["mismatches"], "integrity check missed a tampered model.us"
    # calibration-side leakage detection: identical (S, rows, r_in, u_in, k_tiles) signature
    op = {"variants": [{"block_m": 64}],
          "method": {"points": [{"kind": "grid", "S": 2048,
                                 "feat": {"rows": 100, "r_in": 0, "u_in": 0, "k_tiles": {"64": 1}}},
                                {"kind": "imbalanced", "S": 4096,
                                 "feat": {"rows": 900, "r_in": 0, "u_in": 0, "k_tiles": {"64": 9}}}],
                     "skipped": []}}
    rr, ci = audit_pair(op, val, "holdout")
    assert ci["kinds"] == ["grid", "imbalanced"] and not ci["natural"], ci
    assert rr["exact_feat_leakage"] == 1, rr
    assert ci["holdout_S_in_calib"] == [2048], ci
    leaky = json.loads(json.dumps(op))
    leaky["method"]["points"][0]["kind"] = "real"
    leaky["method"]["points"][0]["routing"] = "zipf:1.2"
    assert calib_info(leaky)["natural"], "natural-routing calibration must be flagged"
    print("[selftest] audit_costmodel_fp4_holdout OK")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        selftest()
        return
    default_dir = pathlib.Path(__file__).resolve().parents[1] / "results" / "costmodel" / "b300_ep4_fp4"
    res = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else default_dir
    out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None
    tasks = [("qwen3.8-2.4t", "fp4"), ("qwen3.5-397b", "fp4"), ("qwen3.5-122b", "fp4"),
             ("qwen3.5-35b", "fp4"), ("minimax-m3", "fp4"), ("dskv4-flash", "fp4"),
             ("qwen3.8-2.4t", "bf16"), ("minimax-m3", "bf16")]
    print(f"{'model':16s} {'mma':5s} {'group':9s} {'n':>3s} {'gm/oracle':>10s} {'maxreg%':>8s} "
          f"{'gm/cd':>8s} {'leak':>4s} {'pass':>5s} {'rt_wiring':>9s}")
    report = {}
    for model, mma in tasks:
        tag = f"{model}_{mma}"
        opf = find(res, "op", model, mma)
        op = json.loads(opf.read_text(encoding="utf-8")) if opf else None
        entry = {"calib": None}
        for group, prefix in (("holdout", "ho"), ("reference", "val")):
            vf = find(res, prefix, model, mma)
            if vf is None:
                print(f"{model:16s} {mma:5s} {group:9s}  -- MISSING {prefix}_{tag}_ep4.json")
                entry[group] = None
                continue
            val = json.loads(vf.read_text(encoding="utf-8"))
            r, ci = audit_pair(op, val, group)
            if ci and entry["calib"] is None:
                entry["calib"] = {k: v for k, v in ci.items() if k != "sigs"}
            ok = verdict(r)
            gm = f"{r['geomean_oracle']:10.5f}" if r["geomean_oracle"] else "      None"
            rg = f"{100 * r['max_regret']:8.3f}" if r["max_regret"] is not None else "    None"
            cd = f"{r['geomean_cd']:8.5f}" if r["geomean_cd"] else "    None"
            print(f"{model:16s} {mma:5s} {group:9s} {r['n']:3d} {gm} {rg} {cd} "
                  f"{r['exact_feat_leakage']:4d} {'YES' if ok else 'NO':>5s} "
                  f"{('ok' if r['runtime_wiring_ok'] else str(r['runtime_check_failures']) + ' fail'):>9s}")
            entry[group] = r
        report[tag] = entry
    if out is not None:
        out.write_text(json.dumps(report, indent=1), encoding="utf-8")
        print("WROTE", out)


if __name__ == "__main__":
    main()
