"""Independent recomputation of the B300 knobs validation metrics (no bench code reused).

Reads the raw per-cell arm measurements written by tests/bench_costmodel_e2e.py and recomputes
geomean(model/oracle), max regret and model/compiled_default, separately for the two disjoint
grids (calibration is synthetic-only and shares no routing with either):

  hold9  S 2048/6144/12288 x zipf:0.7/1.2/2.0   <- pass/fail is judged here
  ref24  S 1024/4096/8192/16384 x uniform/skew/zipf:1.0/zipf:1.5/concentrated/spread

The raw per-model receipts are not shipped (raw-data rule). For hold9 the tool falls back to
the shipped per-cell projection ``val2_hold9_summary.json``; ref24 raw stays on the calibration
source branch and is reported missing when absent.

Also reports the speedup over the W3 selection, defined as the cost-model argmin restricted to
the W3 candidate set (the BM ladder + its L0 register-pull rungs), and audits that the operator
profile was calibrated on synthetic points only.

    python tools/analyze_val_knobs_b300.py --results results/costmodel/knobs_b300 [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

MODELS = ("qwen3.8-2.4t", "qwen3.5-397b", "qwen3.5-122b", "qwen3.5-35b", "minimax-m3", "dskv4-flash")
HOLD_S = (2048, 6144, 12288)
HOLD_ROUTING = ("zipf:0.7", "zipf:1.2", "zipf:2.0")
REF_S = (1024, 4096, 8192, 16384)
REF_ROUTING = ("uniform", "skew", "zipf:1.0", "zipf:1.5", "concentrated", "spread")
W3_NAMES = {"bm16", "bm32", "bm64", "bm80", "bm96", "bm128", "bm192", "bm240"}
SYNTHETIC_KINDS = {"grid", "comm", "concentrated", "hotrank", "skew"}


def geomean(xs: List[float]) -> Optional[float]:
    xs = [x for x in xs if x and x > 0]
    if not xs:
        return None
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def is_w3(name: str) -> bool:
    return name in W3_NAMES or (name.startswith("bm") and "+rp" in name and name.count("+") == 1)


def cell_metrics(cell: Dict) -> Optional[Dict]:
    arms = cell.get("arms") or {}
    measured = {n: a["median_us"] for n, a in arms.items()
                if a.get("median_us") and a.get("status") == "ok"}
    model = cell.get("model") or {}
    pick, mu = model.get("pick"), model.get("us")
    if not measured or pick is None or not mu:
        return None
    oracle_arm = min(measured, key=measured.get)
    oracle_us = measured[oracle_arm]
    pred = cell.get("predicted_us") or {}
    w3_cand = [n for n in measured if is_w3(n) and n in pred]
    w3_pick = min(w3_cand, key=lambda n: pred[n]) if w3_cand else None
    cd = measured.get("compiled_default")
    return dict(
        S=cell["S"], routing=cell["routing"], pick=pick, us=mu,
        oracle_arm=oracle_arm, oracle_us=oracle_us,
        ratio=mu / oracle_us, regret=mu / oracle_us - 1.0,
        cd_us=cd, over_cd=(mu / cd if cd else None),
        w3_pick=w3_pick, w3_us=(measured[w3_pick] if w3_pick else None),
        over_w3=(mu / measured[w3_pick] if w3_pick else None),
        cos=model.get("accuracy_cos"),
    )


def _expand_summary_cell(c: Dict) -> Dict:
    """Expand a shipped hold9 summary cell into the raw cell shape cell_metrics reads."""
    arms = {n: dict(median_us=v, status=c.get("arms_bad", {}).get(n, "ok"))
            for n, v in c["arms_us"].items()}
    return dict(S=c["S"], routing=c["routing"], arms=arms,
                model=dict(pick=c["pick"], us=c["model_us"], accuracy_cos=c["accuracy_cos"]),
                predicted_us=c.get("predicted_us"))


def summarize(rows: List[Dict]) -> Dict:
    ok = [r for r in rows if r]
    if not ok:
        return dict(n=0)
    return dict(
        n=len(ok),
        geomean_model_over_oracle=round(geomean([r["ratio"] for r in ok]), 5),
        max_regret_pct=round(100 * max(r["regret"] for r in ok), 3),
        worst_cell=max(ok, key=lambda r: r["regret"])["S"],
        worst_routing=max(ok, key=lambda r: r["regret"])["routing"],
        geomean_model_over_cd=round(geomean([r["over_cd"] for r in ok if r["over_cd"]]), 5),
        max_model_over_cd=round(max(r["over_cd"] for r in ok if r["over_cd"]), 5),
        n_slower_than_cd=sum(1 for r in ok if r["over_cd"] and r["over_cd"] > 1.0),
        geomean_model_over_w3=round(geomean([r["over_w3"] for r in ok if r["over_w3"]]), 5),
        w3_speedup=round(1.0 / geomean([r["over_w3"] for r in ok if r["over_w3"]]), 5),
        oracle_pick_frac=round(sum(1 for r in ok if r["pick"] == r["oracle_arm"]) / len(ok), 4),
        min_cos=min(r["cos"] for r in ok if r["cos"] is not None),
    )


def audit_calibration(op: Dict) -> Dict:
    method = op.get("method") or {}
    pts = method.get("points") or []
    kinds = sorted({p.get("kind", "grid") for p in pts})
    names = [v["name"] for v in op.get("variants", [])]
    bad = [v["name"] for v in op.get("variants", [])
           if int(v.get("block_m", 0)) != int(v.get("block_m2") or v.get("block_m", 0))
           or v.get("env", {}).get("WEAVE_DISPATCH_WARPS") == "8"
           or v.get("env", {}).get("WEAVE_SCATTER_WARPS") == "8"
           or v.get("env", {}).get("WEAVE_READY_GROUP_SIZE", "0") not in ("0", "", None)]
    # Calibration must cover a rank carrying >= 2x the mean row count, built synthetically.
    pm = op.get("model") or {}
    K, world = int(pm.get("K", 0)), int(pm.get("ep", 0))
    hot = []
    for p in pts:
        f, s = p.get("feat") or {}, int(p.get("S", 0))
        if f.get("rows") and s and K and world:
            hot.append(f["rows"] * world / (s * K))
    return dict(design=method.get("design"), n_points=len(pts), kinds=kinds,
                synthetic_only=all(k in SYNTHETIC_KINDS for k in kinds),
                max_hot_rank_ratio=(round(max(hot), 3) if hot else None),
                n_points_over_2x_mean=sum(1 for r in hot if r >= 2.0),
                n_variants=len(names), unsafe_variants=bad,
                skipped=[s.get("variant") for s in method.get("skipped", [])],
                hw_id=op.get("hw_id"))


def selftest() -> int:
    """Check the recomputation against hand-computed values and the W3-restricted argmin."""
    def cell(S, routing, pick, us, arms, pred):
        return dict(S=S, routing=routing, model=dict(pick=pick, us=us, accuracy_cos=0.999),
                    predicted_us=pred,
                    arms={n: dict(median_us=v, status="ok") for n, v in arms.items()})
    # model picks bm192 (100us); oracle is bm64 (95us); compiled default 110us; W3 argmin bm128
    c = cell(1024, "uniform", "bm192+dedup1", 100.0,
             {"bm192+dedup1": 100.0, "bm64+bk256": 95.0, "bm128": 102.0, "bm192": 101.0,
              "compiled_default": 110.0},
             {"bm192+dedup1": 90.0, "bm64+bk256": 99.0, "bm128": 94.0, "bm192": 96.0})
    m = cell_metrics(c)
    assert m["oracle_arm"] == "bm64+bk256", m
    assert abs(m["ratio"] - 100 / 95) < 1e-12
    assert abs(m["over_cd"] - 100 / 110) < 1e-12
    assert m["w3_pick"] == "bm128" and abs(m["over_w3"] - 100 / 102) < 1e-12
    s = summarize([m, m])
    assert abs(s["geomean_model_over_oracle"] - 100 / 95) < 1e-5
    assert abs(s["max_regret_pct"] - 100 * (100 / 95 - 1)) < 1e-3
    assert s["n_slower_than_cd"] == 0 and s["oracle_pick_frac"] == 0.0
    assert is_w3("bm192+rp2048") and not is_w3("bm192+rp2048+d128") and not is_w3("bm64+bk256")
    assert geomean([2.0, 8.0]) == 4.0 and geomean([]) is None
    # a failed arm must not become the oracle
    c2 = cell(2048, "zipf:0.7", "bm64", 100.0, {"bm64": 100.0, "compiled_default": 110.0},
              {"bm64": 99.0})
    c2["arms"]["bm32"] = dict(median_us=1.0, status="accuracy_failed")
    assert cell_metrics(c2)["oracle_arm"] == "bm64"
    print("[selftest] analyze_val_knobs_b300 OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/costmodel/knobs_b300")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--json", default="")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    root = Path(args.results)
    report: Dict = dict(grids={}, calibration={}, missing=[])
    for grid, s_exp, r_exp in (("hold9", HOLD_S, HOLD_ROUTING), ("ref24", REF_S, REF_ROUTING)):
        per_model, all_rows = {}, []
        for m in args.models.split(","):
            p = root / f"val2_{m}_{grid}.json"
            if p.is_file():
                doc = json.loads(p.read_text(encoding="utf-8"))
                cells = doc.get("cells") or []
                hw_id = (doc.get("hw") or {}).get("hw_id")
                device = (doc.get("hw") or {}).get("device_name")
            elif grid == "hold9" and (root / "val2_hold9_summary.json").is_file():
                # The raw per-model hold9 receipts are not shipped (raw-data rule); the
                # per-cell summary projection carries the same medians/predictions.
                summ = json.loads((root / "val2_hold9_summary.json").read_text(encoding="utf-8"))
                cells = [_expand_summary_cell(c) for c in summ["cells"] if c["model"] == m]
                hw_id = (summ.get("per_model") or {}).get(m, {}).get("hw_id")
                device = (summ.get("per_model") or {}).get(m, {}).get("device")
            else:
                report["missing"].append(str(p))
                continue
            rows = [cell_metrics(c) for c in cells]
            got = {(r["S"], r["routing"]) for r in rows if r}
            want = {(s, r) for s in s_exp for r in r_exp}
            per_model[m] = dict(summary=summarize(rows), n_cells=len(cells),
                                failed_cells=[dict(S=c["S"], routing=c["routing"], error=c.get("error"))
                                              for c in cells if c.get("error")],
                                missing_cells=sorted(want - got),
                                hw_id=hw_id, device=device)
            all_rows.extend(rows)
        report["grids"][grid] = dict(per_model=per_model, overall=summarize(all_rows))
    for m in args.models.split(","):
        p = root / f"op2_{m}_ep4.json"
        if p.is_file():
            report["calibration"][m] = audit_calibration(json.loads(p.read_text(encoding="utf-8")))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for grid in ("hold9", "ref24"):
        g = report["grids"][grid]
        print(f"== {grid} ==")
        for m, d in g["per_model"].items():
            s = d["summary"]
            print(f"  {m:16s} n={s.get('n', 0):2d} geo={s.get('geomean_model_over_oracle')} "
                  f"maxreg={s.get('max_regret_pct')}% m/cd={s.get('geomean_model_over_cd')} "
                  f"slow_cd={s.get('n_slower_than_cd')} w3x={s.get('w3_speedup')} "
                  f"missing={len(d['missing_cells'])} failed={len(d['failed_cells'])}")
        o = g["overall"]
        print(f"  OVERALL n={o.get('n')} geo={o.get('geomean_model_over_oracle')} "
              f"maxreg={o.get('max_regret_pct')}% m/cd={o.get('geomean_model_over_cd')} "
              f"max_m/cd={o.get('max_model_over_cd')} slow_cd={o.get('n_slower_than_cd')} "
              f"w3x={o.get('w3_speedup')} min_cos={o.get('min_cos')}")
    print("== calibration audit ==")
    for m, d in report["calibration"].items():
        print(f"  {m:16s} design={d['design']} points={d['n_points']} kinds={d['kinds']} "
              f"synthetic_only={d['synthetic_only']} hot_max={d['max_hot_rank_ratio']}x "
              f"pts>=2x={d['n_points_over_2x_mean']} variants={d['n_variants']} "
              f"unsafe={d['unsafe_variants']} skipped={d['skipped']}")
    if report["missing"]:
        print("MISSING:", report["missing"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
