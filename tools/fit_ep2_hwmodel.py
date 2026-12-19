#!/usr/bin/env python3
"""Fit and validate the B300 EP2 pure hardware formula on disjoint routing offsets.

Calibration and validation inputs are both unmodified judge_moe JSONL rows, with disjoint
tuning offsets. Validation values are never used for fitting or for choosing the guard.
The guard is derived only from the two cross-model leave-one-out calibration residuals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from weave_moe.mega import costmodel as cm  # noqa: E402
from weave_moe.mega import hwmodel as hm  # noqa: E402
from weave_moe.mega import periodic as pe  # noqa: E402


def _clean_judge(row: Dict[str, Any]) -> bool:
    arm = (row.get("arms") or {}).get("weave") or {}
    try:
        cos = float(arm["cos"])
        median = float(arm["median_us"])
    except (KeyError, TypeError, ValueError):
        return False
    return bool(not row.get("interrupted") and not row.get("contaminated")
                and not row.get("error") and math.isfinite(cos) and cos >= 0.9995
                and math.isfinite(median) and median > 0 and row.get("weave_screen"))


def _buffer_capacity(S: int) -> int:
    from weave_moe import _C
    cap = max(S // 2, 16)
    alignment = int(_C.get_token_alignment_for_mega_moe())
    return (cap + alignment - 1) // alignment * alignment


def _features(vec: List[int], dims: Dict[str, Any], bms: List[int]) -> List[Dict[str, Any]]:
    E, W = int(dims["E"]), int(dims.get("ep", 2))
    epr = E // W
    hist = vec[:E]
    feats = cm.features_from_hists([hist[r * epr:(r + 1) * epr] for r in range(W)], bms)
    for r, feat in enumerate(feats):
        feat["r_in"] = int(vec[E + r])
        feat["u_in"] = int(vec[E + W + r])
    return feats


def _load_judge(paths: List[Path], judge_dir: Path,
                route_shift: int = 0) -> Dict[str, List[Dict[str, Any]]]:
    import torch
    sys.path.insert(0, str(judge_dir))
    import judge_common as jc
    from bench_measured_sweep import vec_from_topk_global

    grouped = defaultdict(list)
    route_cache = {}
    seen = set()
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not _clean_judge(row):
                raise ValueError(f"unclean judge row: {path}")
            cell = row["cell"]
            model = str(cell["model"])
            key = (model, str(cell["phase"]), int(cell["size"]))
            if key in seen:
                raise ValueError(f"duplicate judge cell {key}")
            seen.add(key)
            spec = jc.MODELS[model]
            dims = {x: int(spec[x]) for x in ("E", "K", "H", "I")}
            dims.update(shared=0, mma_type="fp8xfp4", ep=2, kernel_base="v2")
            S = int(cell["S_total"])
            route_path = Path(row["route"]["file"])
            if route_path not in route_cache:
                route_cache[route_path] = torch.load(route_path, map_location="cpu",
                                                     weights_only=False)["topk_idx"]
            topk_idx = route_cache[route_path]
            for name, values in row["weave_screen"].items():
                for offset, value in values.items():
                    off = int(offset)
                    value = float(value)
                    if not math.isfinite(value) or value <= 0:
                        raise ValueError(f"invalid judge screen {key} {name}@{off}: {value}")
                    topk = topk_idx[off:off + S].tolist()
                    if len(topk) != S:
                        raise ValueError(f"short judge route {key}@{off}")
                    grouped[model].append({
                        "model": model, "phase": str(cell["phase"]), "size": int(cell["size"]),
                        "S": S, "offset": off, "source_offset": off + route_shift, "dims": dims,
                        "vec": vec_from_topk_global(topk, dims["E"], 2),
                        "measured": {}, "source": str(path), "sha256": digest,
                        "_screen_name": name, "_screen_us": float(value),
                    })
    # Convert candidate x offset records into one cell per offset.
    for model, records in grouped.items():
        by_cell = {}
        for rec in records:
            key = (rec["phase"], rec["size"], rec["offset"])
            if key not in by_cell:
                by_cell[key] = rec
                rec["measured"] = {}
            target = by_cell[key]
            if target["vec"] != rec["vec"]:
                raise ValueError(f"candidate vectors disagree for {model} {key}")
            target["measured"][rec["_screen_name"]] = rec["_screen_us"]
        grouped[model] = list(by_cell.values())
    return dict(grouped)


def _variants(doc: Dict[str, Any], dims: Dict[str, Any]) -> List[Any]:
    return hm.filter_legal_variants(hm.variants_from_doc(doc), dims, "blackwell")


def _fit_points(cells: List[Dict[str, Any]], variants: List[Any], hp: hm.HwParams,
                hw: cm.HwProfile) -> List[Dict[str, Any]]:
    bms = hm._distinct_bms(variants)
    out = []
    for cell in cells:
        dims = cell["dims"]
        feats = _features(cell["vec"], dims, bms)
        for variant in variants:
            if variant.name not in cell["measured"]:
                raise ValueError(f"missing {variant.name} in calibration {cell['model']} "
                                 f"S={cell['S']} {cell['offset']}")
            worst = max(range(len(feats)),
                        key=lambda r: hm.predict_rank_us(variant, feats[r], dims, hp, hw))
            out.append({"variant": variant.name, "feat": feats[worst], "dims": dims,
                        "us": cell["measured"][variant.name]})
    return out


def evaluate(cells: List[Dict[str, Any]], doc: Dict[str, Any], hp: hm.HwParams,
             hw: cm.HwProfile, guard_margin: float) -> Dict[str, Any]:
    from scipy.stats import spearmanr

    all_errors = []
    all_rhos = []
    all_regrets = []
    records = []
    for cell in cells:
        dims = cell["dims"]
        variants = _variants(doc, dims)
        names = {v.name for v in variants}
        missing = names - set(cell["measured"])
        if missing:
            raise ValueError(f"incomplete measured candidate set for {cell['model']} "
                             f"S={cell['S']}: {sorted(missing)}")
        feats = _features(cell["vec"], dims, hm._distinct_bms(variants))
        preds = {v.name: hm.predict_features(v, feats, dims, hp, hw) for v in variants}
        measured = {v.name: float(cell["measured"][v.name]) for v in variants}
        pairs = [(preds[n], measured[n]) for n in sorted(names)]
        rho = float(spearmanr([p[0] for p in pairs], [p[1] for p in pairs]).statistic)
        errors = [abs(p - m) / m for p, m in pairs]
        unguarded = min(preds, key=preds.get)
        pick = unguarded
        default = cell["measured"].get("default", cell["measured"].get("compiled_default"))
        if default is None:
            raise ValueError(f"compiled default missing for {cell['model']} S={cell['S']}")
        if guard_margin > 0:
            # The compiled default launches the host-BM schedule. Compare against the
            # formula's fastest variant with that BM, exactly as the runtime guard does.
            def_bm = pe._cpp_default_block_m("fp8xfp4", "v2", int(dims["E"]), int(dims["K"]),
                                             2, float(cell["S"]), _buffer_capacity(cell["S"]))
            refs = [v.name for v in variants if def_bm is not None and int(v.block_m) == def_bm]
            if refs:
                ref = min(refs, key=lambda n: preds[n])
                if preds[pick] > preds[ref] * (1.0 - guard_margin):
                    pick = ref
        oracle = min(float(u) for u in cell["measured"].values())
        picked_us = float(cell["measured"].get(pick, default)) if pick == "compiled_default" \
            else float(cell["measured"][pick])
        regret = picked_us / oracle - 1.0
        selected_error = abs(preds[pick] - picked_us) / picked_us
        all_errors.extend(errors)
        all_rhos.append(rho)
        all_regrets.append(regret)
        records.append({
            "model": cell["model"], "phase": cell["phase"], "size": cell["size"],
            "S": cell["S"], "offset": cell["offset"], "unguarded": unguarded, "pick": pick,
            "oracle": min(cell["measured"], key=cell["measured"].get),
            "regret": regret, "selected_abs_err": selected_error,
            "candidate_median_abs_err": statistics.median(errors),
            "candidate_max_abs_err": max(errors), "rho": rho,
            "source": cell["source"], "sha256": cell["sha256"],
        })
    summary = {
        "n_windows": len(records), "candidate_median_abs_err": statistics.median(all_errors),
        "candidate_rho_median": statistics.median(all_rhos),
        "candidate_rho_min": min(all_rhos), "regret_mean": statistics.mean(all_regrets),
        "regret_max": max(all_regrets), "guard_residual": guard_margin,
    }
    summary["pass"] = bool(summary["candidate_median_abs_err"] <= 0.10
                           and summary["candidate_rho_min"] >= 0.9
                           and summary["regret_max"] <= 0.02)
    return {"summary": summary, "windows": records}


def write_measured_tables(calib: Dict[str, List[Dict[str, Any]]], doc: Dict[str, Any],
                          output_dir: Path) -> Dict[str, str]:
    import build_measured_tables as bt
    from weave_moe.mega import measured as ms

    written = {}
    for model, cells in calib.items():
        dims = cells[0]["dims"]
        variants = _variants(doc, dims)
        arms = [{"n": v.name, "env": dict(v.env)} for v in variants]
        arms.append({"n": "compiled_default", "env": {}})
        sweep_cells = []
        raw_hashes = {}
        for cell in cells:
            measured = dict(cell["measured"])
            measured["compiled_default"] = measured.pop("default")
            sweep_cells.append({
                "S": cell["S"], "rt": f"judge@{cell['source_offset']}",
                "f": list(ms.routing_summary(cell["vec"], dims["E"], 2)),
                "us": measured, "arms": arms,
            })
            raw_hashes[cell["source"]] = cell["sha256"]
        sweep = {"schema": "weave_measured_sweep/v1", "model": model, "dims": dims,
                 "mma_type": "fp8xfp4", "world": 2, "kernel_base": "v2",
                 "hw_id": doc["hw_id"], "timing": "unmodified judge tuning windows",
                 "rounds": 2, "cells": sweep_cells}
        table = bt.build_one(sweep, dict(ms.DEFAULT_POLICY))
        table["provenance"].update({
            "calibration_offsets": sorted({int(c["source_offset"]) for c in cells}),
            "calibration_route_shift": int(cells[0]["source_offset"]) - int(cells[0]["offset"]),
            "validation": "disjoint source-trace offsets; no validation values in this table",
            "raw_sha256": raw_hashes,
        })
        filename = f"mt__{doc['hw_id']}__{bt.model_key(dims, 'fp8xfp4')}__v2.json"
        output_dir.mkdir(parents=True, exist_ok=True)
        destination = output_dir / filename
        destination.write_text(json.dumps(table, indent=1, allow_nan=False) + "\n")
        written[model] = str(destination)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--calib", nargs="+", required=True)
    ap.add_argument("--judge-jsonl", nargs="+", required=True)
    ap.add_argument("--judge-dir", default="judge")
    ap.add_argument("--calib-route-shift", type=int, default=0,
                    help="source-trace shift of the calibration route files")
    ap.add_argument("--l0", default=str(REPO / "weave_moe/mega/profiles/hw__sm103_nvidia_b300_148sm_ep2.json"))
    ap.add_argument("--doc", default=str(REPO / "weave_moe/mega/profiles/hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2.json"))
    ap.add_argument("--max-nfev", type=int, default=400)
    ap.add_argument("--output", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--measured-out", default="",
                    help="also build measured tables from calibration rows into this directory")
    args = ap.parse_args(argv)

    doc = json.loads(Path(args.doc).read_text(encoding="utf-8"))
    hw = cm.load_hw_profile(args.l0)
    base_hp = hm.HwParams.from_dict(doc)
    calib = _load_judge([Path(p) for p in args.calib], Path(args.judge_dir),
                        route_shift=args.calib_route_shift)
    judge = _load_judge([Path(p) for p in args.judge_jsonl], Path(args.judge_dir))
    if set(calib) != {"qwen38", "kimik3"} or set(judge) != {"qwen38", "kimik3"}:
        raise ValueError(f"need both models in calibration and validation, got "
                         f"calib={sorted(calib)} judge={sorted(judge)}")
    expected_s = {2, 4, 8, 64, 512, 2048, 32768, 65536, 131072}
    for model in ("qwen38", "kimik3"):
        if len(calib[model]) != 36 or {c["S"] for c in calib[model]} != expected_s:
            raise ValueError(f"calibration {model} must have 9 S levels x 4 offsets")
        if len(judge[model]) != 36 or {c["S"] for c in judge[model]} != expected_s:
            raise ValueError(f"validation {model} must have 9 cells x 4 offsets")
        calib_offsets = {int(c["source_offset"]) for c in calib[model]}
        judge_offsets = {int(c["source_offset"]) for c in judge[model]}
        if calib_offsets & judge_offsets:
            raise ValueError(f"calibration/validation offsets overlap for {model}: "
                             f"{sorted(calib_offsets & judge_offsets)}")
    all_variants = hm.variants_from_doc(doc)

    loo = {}
    loo_residuals = []
    for train_model, held_model in (("qwen38", "kimik3"), ("kimik3", "qwen38")):
        train_variants = _variants(doc, calib[train_model][0]["dims"])
        points = _fit_points(calib[train_model], train_variants, base_hp, hw)
        hp, fit_stats = hm.fit_hwparams(points, all_variants, hw, "fp8xfp4",
                                        max_nfev=args.max_nfev, fit_tile_overlap=True, fit_schedule=True)
        evaluated = evaluate(calib[held_model], doc, hp, hw, 0.0)
        residual = math.sqrt(statistics.mean(w["selected_abs_err"] ** 2
                                             for w in evaluated["windows"]))
        loo_residuals.append(residual)
        loo[train_model + "->" + held_model] = {
            "fit": fit_stats, "held_out": evaluated, "loo_residual": residual,
            "hwparams": hp.to_dict(),
        }
        print("LOO", train_model, "->", held_model,
              json.dumps(evaluated["summary"]), flush=True)

    points = []
    for model in ("qwen38", "kimik3"):
        variants = _variants(doc, calib[model][0]["dims"])
        points.extend(_fit_points(calib[model], variants, base_hp, hw))
    final_hp, final_fit = hm.fit_hwparams(points, all_variants, hw, "fp8xfp4",
                                          max_nfev=args.max_nfev, fit_tile_overlap=True, fit_schedule=True)
    guard = max(loo_residuals)
    final = {model: evaluate(judge.get(model, []), doc, final_hp, hw, guard)
             for model in ("qwen38", "kimik3")}
    combined_cells = judge.get("qwen38", []) + judge.get("kimik3", [])
    final["combined"] = evaluate(combined_cells, doc, final_hp, hw, guard)
    print("FINAL", json.dumps(final["combined"]["summary"]), flush=True)
    measured_written = (write_measured_tables(calib, doc, Path(args.measured_out))
                        if args.measured_out else {})

    out_doc = dict(doc)
    out_doc.update(final_hp.to_dict())
    out_doc.update({
        "guard_residual": guard, "fit_rms_rel": final_fit["rms_rel"],
        "fit_models": ["qwen38", "kimik3"], "fit_stats": final_fit,
        "params_state": "independent-offset calibration; cross-model LOO guard",
        "provenance": {
            "calibration_offsets": sorted({int(c["source_offset"]) for cells in calib.values()
                                           for c in cells}),
            "calibration_route_shift": args.calib_route_shift,
            "validation": "unmodified judge tuning screens; never used in fit or guard",
            "calibration_sha256": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                   for p in args.calib},
            "validation_sha256": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                  for p in args.judge_jsonl},
            "loo_residuals": loo_residuals,
        },
    })
    Path(args.output).write_text(json.dumps(out_doc, indent=1, allow_nan=False) + "\n")
    report = {"loo": loo, "final": final, "combined_pass": final["combined"]["summary"]["pass"],
              "calibration_offsets": sorted({int(c["source_offset"]) for cells in calib.values()
                                              for c in cells}),
              "calibration_route_shift": args.calib_route_shift,
              "output": args.output, "measured_tables": measured_written}
    Path(args.report).write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    return 0 if report["combined_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
