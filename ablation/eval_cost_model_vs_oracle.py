#!/usr/bin/env python3
"""Evaluate the measured Weave cost model (weave_moe/mega/costmodel.py) against an oracle JSON.

Reads a measured L1 ``OpProfile`` JSON (produced by ``weave_moe.mega.costmodel_calibrate``)
and a measured multi-arm validation JSON (produced by ``tests/bench_costmodel_e2e.py`` or
supplying ``cells`` with ``measured_us`` / ``routing_hists``), then computes selection regret,
exact oracle match rate, and prediction error without any hardcoded hardware constants.

Usage:
    python ablation/eval_cost_model_vs_oracle.py --op-profile op.json --oracle-json val.json
    python ablation/eval_cost_model_vs_oracle.py --selftest
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_MODEL_PATH = ROOT / "weave_moe" / "mega" / "costmodel.py"
_spec = importlib.util.spec_from_file_location("weave_measured_costmodel", _MODEL_PATH)
if _spec is None or _spec.loader is None:
    raise RuntimeError(f"cannot load measured cost model from {_MODEL_PATH}")
CM = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = CM
_spec.loader.exec_module(CM)


def evaluate_oracle_cells(prof: CM.OpProfile, cells: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluate ``prof`` over measured validation cells."""
    exact = 0
    regrets: List[float] = []
    abs_errors: List[float] = []
    rows: List[Dict[str, Any]] = []

    for cell in cells:
        measured = cell.get("measured_us") or cell.get("arm_medians_us") or {}
        if not measured and isinstance(cell.get("arms"), dict):
            measured = {
                k: float(v["median_us"])
                for k, v in cell["arms"].items()
                if isinstance(v, dict) and v.get("median_us") is not None
            }
        if not measured:
            continue
        # Restrict oracle comparison to calibrated variants present in `measured`.
        cand_measured = {v.name: float(measured[v.name]) for v in prof.variants if v.name in measured}
        if not cand_measured:
            continue
        oracle_name, oracle_us = min(cand_measured.items(), key=lambda kv: kv[1])

        model_info = cell.get("model") if isinstance(cell.get("model"), dict) else {}
        selected_name: Optional[str] = (
            cell.get("selected") or cell.get("model_variant") or model_info.get("pick")
        )
        predicted_us: Optional[float] = (
            cell.get("predicted_us")
            or cell.get("model_predicted_us")
            or model_info.get("predicted_us_pick")
            or model_info.get("predicted_us")
        )
        if not isinstance(predicted_us, (int, float)):
            predicted_us = None
        if cell.get("rank_hists") is not None:
            feats = CM.features_from_hists(cell["rank_hists"], prof.block_ms())
            for idx_r, f in enumerate(feats):
                if cell.get("r_ins") is not None:
                    f["r_in"] = int(cell["r_ins"][idx_r])
                if cell.get("u_ins") is not None:
                    f["u_in"] = int(cell["u_ins"][idx_r])
            _, preds = CM.select_features(prof, feats)
            selected_name = preds[0].variant
            predicted_us = preds[0].us

        if selected_name is None or selected_name not in cand_measured:
            continue
        sel_us = cand_measured[selected_name]
        regret = sel_us / oracle_us - 1.0
        exact += int(selected_name == oracle_name)
        regrets.append(regret)
        if predicted_us is not None:
            abs_errors.append(abs(float(predicted_us) - sel_us) / sel_us)
        rows.append({
            "S": cell.get("S"),
            "routing": cell.get("routing"),
            "selected": selected_name,
            "oracle": oracle_name,
            "selected_us": round(sel_us, 4),
            "oracle_us": round(oracle_us, 4),
            "predicted_us": round(float(predicted_us), 4) if predicted_us is not None else None,
            "regret_pct": round(100.0 * regret, 4),
        })

    n = len(regrets)
    return {
        "cells": n,
        "exact_oracle_matches": exact,
        "geomean_selection_regret_pct": (
            round(100.0 * math.exp(sum(math.log1p(x) for x in regrets) / n) - 100.0, 5)
            if n else None),
        "max_selection_regret_pct": round(100.0 * max(regrets), 5) if n else None,
        "mean_absolute_latency_error_pct": (
            round(100.0 * sum(abs_errors) / len(abs_errors), 5) if abs_errors else None),
        "rows": rows,
    }


def run_selftest() -> int:
    """Pure-Python self-test using a synthetic measured OpProfile (no GPU/torch)."""
    prof = CM.OpProfile(
        hw_id="selftest_hw",
        model={"E": 8, "K": 2, "H": 1024, "I": 512, "shared": 0, "mma_type": "fp8xfp4", "ep": 2},
        base_env={},
        variants=[
            CM.Variant("bm32", {"WEAVE_GEMM1_CONFIG": "32:16:128", "WEAVE_GEMM2_CONFIG": "32:16:128"},
                       32, t0_us=20.0, tau_us=1.0, tau_extra_us=0.5, gamma_us=0.05),
            CM.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "64:16:128"},
                       64, t0_us=22.0, tau_us=1.2, tau_extra_us=0.55, gamma_us=0.04),
        ],
    )
    cells = [
        {"S": 32, "routing": "uniform", "rank_hists": [[8, 8, 8, 8], [8, 8, 8, 8]],
         "measured_us": {"bm32": 25.6, "bm64": 28.1}},
        {"S": 512, "routing": "uniform", "rank_hists": [[128, 128, 128, 128], [128, 128, 128, 128]],
         "measured_us": {"bm32": 60.0, "bm64": 54.0}},
    ]
    res = evaluate_oracle_cells(prof, cells)
    assert res["cells"] == 2, res
    assert res["exact_oracle_matches"] == 2, res
    assert res["geomean_selection_regret_pct"] == 0.0, res
    print("[PASS] eval_cost_model_vs_oracle selftest: 2/2 exact oracle matches, 0.0% regret")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--op-profile", type=Path, help="measured L1 OpProfile JSON")
    ap.add_argument("--oracle-json", type=Path, help="measured multi-arm validation JSON")
    ap.add_argument("--out", type=Path, default=None, help="optional output JSON path")
    ap.add_argument("--selftest", action="store_true", help="run pure-Python self-test")
    args = ap.parse_args(argv)

    if args.selftest:
        return run_selftest()
    if not args.op_profile or not args.oracle_json:
        ap.error("--op-profile and --oracle-json are required (or pass --selftest)")

    prof = CM.load_op_profile(args.op_profile)
    oracle = json.loads(args.oracle_json.read_text(encoding="utf-8"))
    cells = oracle.get("cells", [])
    metrics = evaluate_oracle_cells(prof, cells)
    report = {
        "schema": "weave-costmodel-vs-oracle/v2",
        "op_profile": str(args.op_profile),
        "oracle_json": str(args.oracle_json),
        "metrics": metrics,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] cells={metrics['cells']} exact={metrics['exact_oracle_matches']}/{metrics['cells']} "
          f"geomean_regret={metrics['geomean_selection_regret_pct']}% "
          f"max_regret={metrics['max_selection_regret_pct']}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
