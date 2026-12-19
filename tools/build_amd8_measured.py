#!/usr/bin/env python3
"""Build gfx942 EP8 measured-selector tables from FP64-verified pin ablations."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "weave_moe" / "include" / "deep_gemm" / "impls" / "amd" / "ep8"))

import weave_moe.mega.costmodel as cm  # noqa: E402
import weave_moe.mega.measured as measured  # noqa: E402
import bench_ep8 as B  # noqa: E402

HW_ID = "gfx942_amd_instinct_mi308x_80cu_ep8"


def cell_features(spec, routes_dir: Path, s: int, world: int, torch) -> list[float]:
    """Summarize the exact first-S paper-route histogram used by the kernel."""
    idx, _weights, _sha = B.load_route_table_cpu(routes_dir, spec, torch)
    ids = idx[:s].to(torch.int64)
    if ids.shape[0] != s:
        raise ValueError(f"{spec.name}: route table has only {ids.shape[0]} rows for S={s}")
    hist = torch.bincount(ids.reshape(-1), minlength=spec.experts).to(torch.int64).tolist()
    rows = sum(hist)
    epr = max(1, spec.experts // world)
    recv = [sum(hist[j * epr:(j + 1) * epr]) for j in range(world)]
    vec = list(hist) + list(recv) + [0] * world
    return [round(float(x), 6) for x in measured.routing_summary(vec, spec.experts, world)]


def collect_results(paths):
    out = []
    for value in paths:
        path = Path(value)
        out.extend(sorted((path / "cells").glob("*/result.json")) if path.is_dir() else [path])
    return out


def canonical_variant(name: str) -> str:
    return name.replace("_w0_8", "+w0-8").replace("_", "+")


def build_model(model, cells, routes_dir: Path, world: int, out: Path | None, torch):
    spec = B.MODEL_SPECS[model]
    profile_path = cm.find_op_profile_path(HW_ID, spec.experts, spec.topk, spec.hidden,
                                           spec.intermediate, 0, "fp8xfp8")
    if profile_path is None:
        raise ValueError(f"no op profile for {model}")
    profile = cm.load_op_profile(profile_path)
    variants = {v.name: dict(v.env) for v in profile.variants}
    for cell in cells.values():
        for raw_name, record in (cell.get("pin_ablation") or {}).items():
            if record.get("verify_ok"):
                variants.setdefault(canonical_variant(raw_name), dict(record.get("env") or {}))
    names = list(variants)
    points = []
    for s, cell in sorted(cells.items()):
        pins = {canonical_variant(name): record
                for name, record in (cell.get("pin_ablation") or {}).items()}
        us = [None if name not in pins or not pins[name].get("verify_ok")
              else round(float(pins[name]["us"]), 3) for name in names]
        if all(u is None for u in us):
            continue
        points.append({"S": int(s), "rt": "paper",
                       "f": cell_features(spec, routes_dir, s, world, torch), "us": us})
    if not points:
        raise ValueError(f"{model}: no verified pin points")
    doc = {"schema": measured.SCHEMA, "hw_id": HW_ID, "model": dict(profile.model),
           "kernel_base": cm.profile_kernel_base(profile.model),
           "variants": [{"n": name, "env": variants[name]} for name in names],
           "points": points, "policy": {},
           "source": "bench_race_ep8 FP64-verified pin ablation on paper routing"}
    key = cm.model_key(spec.experts, spec.topk, spec.hidden, spec.intermediate, 0, "fp8xfp8")
    target = out or (REPO / "weave_moe" / "mega" / "measured" /
                     f"mt__{HW_ID}__{key}__{cm.profile_kernel_base(profile.model)}.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    for point in points:
        best = min((u, name) for u, name in zip(point["us"], names) if u is not None)
        print(f"{model} S={point['S']}: best={best[1]} {best[0]:.3f}us")
    print(target)
    return target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--routes-dir", type=Path, required=True)
    ap.add_argument("--world", type=int, default=8)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    import torch
    by_model = {}
    for path in collect_results(args.results):
        doc = json.loads(path.read_text())
        if doc.get("model") not in B.MODEL_SPECS:
            continue
        cell = by_model.setdefault(doc["model"], {}).setdefault(
            int(doc["S"]), {"model": doc["model"], "S": int(doc["S"]),
                            "pin_ablation": {}, "_samples": {}})
        for raw_name, record in (doc.get("pin_ablation") or {}).items():
            name = canonical_variant(raw_name)
            samples = cell["_samples"].setdefault(name, [])
            samples.append(record)
            cell["pin_ablation"][name] = {
                "env": dict(record.get("env") or {}),
                "us": statistics.median(float(x["us"]) for x in samples),
                "verify_ok": all(x.get("verify_ok") for x in samples),
            }
    if not by_model:
        raise ValueError("no usable race cells")
    if args.out and len(by_model) != 1:
        raise ValueError("--out requires exactly one model")
    for model, cells in sorted(by_model.items()):
        build_model(model, cells, args.routes_dir, args.world, args.out, torch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
