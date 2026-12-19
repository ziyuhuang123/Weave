#!/usr/bin/env python3
"""Re-score recorded multi-arm measurements with the CURRENT cost model (GOAL verification 6).

`tests/bench_costmodel_e2e.py` records, for every (S, routing) cell, the measured median of
every variant arm plus the routing that produced it.  This script replays the *selection*
half of that benchmark offline against the current `costmodel.select_matrix` code path --
the exact integer-feature path the runtime selector uses -- and recomputes the summary
metrics, so a regression in the formula, the fit or the feature layout shows up without
needing a GPU.

The routing is regenerated deterministically from (kind, S, E, K, world, seed) and checked
against the recorded `routing_stats` before it is used; a mismatch aborts the cell.

Usage:
  python tests/revalidate_costmodel_offline.py --op-profile op.json --val val.json [--out r.json]
  python tests/revalidate_costmodel_offline.py --pairs-dir <dir> --out summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

try:
    from weave_moe.mega import costmodel as cm  # noqa: E402
    from weave_moe.mega import workload as wlmod  # noqa: E402
except ImportError:
    sys.path.insert(0, str(REPO / "tests"))
    from weave_test_doubles import load_mega  # noqa: E402
    _mega = load_mega()
    cm, wlmod = _mega["costmodel"], _mega["workload"]

TOL = 1e-9


def _geomean(xs):
    import math
    vals = [float(x) for x in xs if x is not None and float(x) > 0.0]
    return math.exp(sum(math.log(v) for v in vals) / len(vals)) if vals else None


def _features_for_cell(cell, dims, world, seed, bms):
    topk, _ = wlmod.make_routing(cell["routing"], int(cell["S"]), dims["E"], dims["K"],
                                 world, seed)
    rows = topk.tolist()
    feats = cm.features_from_topk(rows, dims["E"], world, bms)
    stats = cell.get("routing_stats") or {}
    checks = {
        "rank_rows": [int(f["rows"]) for f in feats],
        "r_in": [int(f.get("r_in", 0)) for f in feats],
        "u_in": [int(f.get("u_in", 0)) for f in feats],
        "hot_expert_rows": [int(f.get("hot_rows", 0)) for f in feats],
    }
    for key, got in checks.items():
        want = stats.get(key)
        if want is not None and list(want) != got:
            raise AssertionError(f"routing replay mismatch on {key}: {got} != {want}")
    for bm in bms:
        want = (stats.get("k_tiles_by_bm") or {}).get(str(bm))
        got = [int(f["k_tiles"][bm]) for f in feats]
        if want is not None and list(want) != got:
            raise AssertionError(f"routing replay mismatch on k_tiles[{bm}]: {got} != {want}")
    return feats


def revalidate(op_path: Path, val_path: Path) -> dict:
    prof = cm.load_op_profile(op_path)
    val = json.loads(val_path.read_text(encoding="utf-8"))
    dims = val["dims"]
    world = int(val["world"])
    seed = int(val.get("seed", 20261126))
    bms = tuple(prof.block_ms())
    base_env = dict(prof.base_env)

    cells, skipped = [], []
    for cell in val["cells"]:
        if "arms" not in cell or "routing_stats" not in cell:
            skipped.append(dict(S=cell.get("S"), routing=cell.get("routing"), reason="no arms/stats"))
            continue
        measured = {n: a["median_us"] for n, a in cell["arms"].items()
                    if isinstance(a, dict) and a.get("median_us") is not None
                    and a.get("status") == "ok"}
        if not measured:
            skipped.append(dict(S=cell.get("S"), routing=cell.get("routing"), reason="no timed arm"))
            continue
        feats = _features_for_cell(cell, dims, world, seed, bms)
        rows = [[f["experts"], f["rows"], *[f["k_tiles"][bm] for bm in bms],
                 f.get("r_in", 0), f.get("u_in", 0), f.get("hot_rows", 0),
                 f.get("flat_rows", 0), f.get("plan_pad", 0), f.get("plan_tiles", 0)] for f in feats]
        env, name, pred_us = cm.select_matrix(prof, rows, bms)
        var_names = {v.name for v in prof.variants}
        viable = [n for n in var_names if n in measured]
        pick = name if name in measured else None
        if pick is None:
            # mirror the bench: fall back to the cheapest predicted variant that was timed
            order = sorted(((cm.predict_features(v, feats).us, v.name) for v in prof.variants
                            if v.name in measured), key=lambda t: t[0])
            pick = order[0][1] if order else None
        if pick is None:
            skipped.append(dict(S=cell.get("S"), routing=cell.get("routing"), reason="no viable pick"))
            continue
        oracle = min(measured, key=measured.get)
        mu = measured[pick]
        var_meas = {n: measured[n] for n in measured if n in var_names}
        cells.append(dict(
            S=cell["S"], routing=cell["routing"], pick=pick, oracle=oracle,
            selected_us=mu, oracle_us=measured[oracle],
            predicted_us=round(pred_us, 3),
            model_over_oracle=round(mu / measured[oracle], 5),
            regret=round(mu / measured[oracle] - 1.0, 5),
            model_over_compiled_default=(round(mu / measured["compiled_default"], 5)
                                         if "compiled_default" in measured else None),
            model_over_hw_default=(round(mu / measured["hw_default"], 5)
                                   if "hw_default" in measured else None),
            picked_best_variant=bool(var_meas and pick == min(var_meas, key=var_meas.get)),
            picked_oracle=bool(pick == oracle),
            env_matches_recorded=(
                None if not isinstance(cell.get("model"), dict) else
                sorted(env.items()) == sorted((cell["model"].get("env") or {}).items())),
            recorded_pick=(cell.get("model") or {}).get("pick"),
        ))

    def col(k):
        return [c[k] for c in cells if c.get(k) is not None]

    summary = dict(
        n_cells=len(cells),
        geomean_model_over_oracle=_geomean(col("model_over_oracle")),
        max_regret=max(col("regret")) if col("regret") else None,
        geomean_model_over_compiled_default=_geomean(col("model_over_compiled_default")),
        geomean_model_over_hw_default=_geomean(col("model_over_hw_default")),
        model_best_variant_frac=(sum(c["picked_best_variant"] for c in cells) / len(cells)
                                 if cells else None),
        model_oracle_frac=(sum(c["picked_oracle"] for c in cells) / len(cells) if cells else None),
        picks_changed_vs_recorded=sum(1 for c in cells
                                      if c["recorded_pick"] is not None
                                      and c["pick"] != c["recorded_pick"]),
    )
    old = val.get("summary") or {}
    deltas = {}
    for k in ("geomean_model_over_oracle", "max_regret", "geomean_model_over_compiled_default",
              "model_best_variant_frac", "model_oracle_frac"):
        a, b = summary.get(k), old.get(k)
        deltas[k] = None if (a is None or b is None) else round(a - b, 6)
    return dict(
        schema="weave_costmodel_offline_revalidation/v1",
        op_profile=str(op_path), val=str(val_path), model=val.get("model"),
        hw_id=val.get("hw", {}).get("hw_id"), world=world,
        summary=summary, recorded_summary={k: old.get(k) for k in deltas},
        delta_vs_recorded=deltas, skipped=skipped, cells=cells,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--op-profile")
    ap.add_argument("--val")
    ap.add_argument("--pairs-dir", help="dir with op_<model>_ep<N>.json / val_<model>_ep<N>.json")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    reports = []
    if args.pairs_dir:
        d = Path(args.pairs_dir)
        for val_path in sorted(d.glob("val_*.json")):
            op_path = d / val_path.name.replace("val_", "op_", 1)
            if not op_path.exists():
                print(f"[skip] no op profile for {val_path.name}")
                continue
            reports.append(revalidate(op_path, val_path))
    else:
        if not args.op_profile or not args.val:
            ap.error("--op-profile and --val are required (or --pairs-dir)")
        reports.append(revalidate(Path(args.op_profile), Path(args.val)))

    worst_regret = 0.0
    worst_cd = 0.0
    for r in reports:
        s = r["summary"]
        print(f"[reval] {r['model']:>18s} EP{r['world']} cells={s['n_cells']:3d} "
              f"geomean/oracle={s['geomean_model_over_oracle']:.5f} "
              f"max_regret={s['max_regret']:.5f} "
              f"geomean/cd={s['geomean_model_over_compiled_default']} "
              f"best_frac={s['model_best_variant_frac']} "
              f"changed={s['picks_changed_vs_recorded']} "
              f"delta={r['delta_vs_recorded']}")
        worst_regret = max(worst_regret, s["max_regret"] or 0.0)
        worst_cd = max(worst_cd, s["geomean_model_over_compiled_default"] or 0.0)
    out = dict(schema="weave_costmodel_offline_revalidation_set/v1", reports=reports,
               worst_max_regret=worst_regret, worst_geomean_over_compiled_default=worst_cd)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        print("WROTE", args.out)
    ok = worst_regret <= 0.05 and worst_cd <= 1.0
    print("GATE", "PASS" if ok else "FAIL",
          f"worst_max_regret={worst_regret:.5f} worst_geomean_over_cd={worst_cd:.5f}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
