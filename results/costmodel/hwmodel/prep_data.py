#!/usr/bin/env python3
"""Snapshot the raw calibration points + holdout cells used by the hwmodel LOO study.

Copies the exact raw files (matched to the bundled op profiles by created_utc) into
results/costmodel/hwmodel/data/ so the offline study is self-contained and reproducible.
Every source is named by a repository-relative path; provenance (source path + sha256) is
recorded in manifest.json.  When the raw files live in another checkout of this repository,
pass --source-root <checkout>: the files are read from there, but the recorded source stays
the repository-relative path, so no local directory names ever enter committed files.
No internal host names / device model strings are introduced: hw_id and device fields
already use public names (b200 / b300 / h20 / mi308x).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
REPO = HERE.parents[2]

# (platform, precision) -> list of (model_label, repository-relative source path)
MODELS = ["minimax-m3", "dskv4-flash", "qwen3.5-35b", "qwen3.5-122b", "qwen3.5-397b", "qwen3.8-2.4t"]

RAW_SOURCES = {
    ("b200", "fp8xfp4"): [
        (m, f"weave_moe/mega/profiles/op__sm100_nvidia_b200_152sm_ep4__{shape}_S0_fp8xfp4.json")
        for m, shape in [
            ("minimax-m3", "E128_K4_H6144_I3072"), ("dskv4-flash", "E256_K6_H4096_I2048"),
            ("qwen3.5-35b", "E256_K8_H2048_I512"), ("qwen3.5-122b", "E256_K8_H3072_I1024"),
            ("qwen3.5-397b", "E512_K10_H4096_I1024"), ("qwen3.8-2.4t", "E512_K10_H8192_I2048")]],
    ("h20", "fp8xfp8"): [
        (m, f"results/costmodel/h20_ep8/op_{m}_ep8.json")
        for m in MODELS],
    ("mi308x", "fp8xfp8"): [
        (m, f"results/costmodel/knobs_amd/step9_compact_opg_{m}.json")
        for m in MODELS],
    ("b300", "fp8xfp4"): [
        (m, f"results/costmodel/knobs_b300/op2_{m}_ep4.json")
        for m in MODELS],
    ("b300", "fp4xfp4"): [
        (m, f"results/costmodel/b300_ep4_fp4/round_b/op_{m}_fp4xfp4_ep4.json") for m in MODELS],
    ("b300", "bf16"): [
        ("minimax-m3", "results/costmodel/b300_ep4_fp4/op_minimax-m3_bf16_ep4.json"),
        ("qwen3.8-2.4t", "results/costmodel/b300_ep4_fp4/op_qwen3.8-2.4t_bf16_ep4.json")],
}

# Holdout / reference val cells (raw measured arms + routing_stats), where available locally.
VAL_SOURCES = {
    ("b300", "fp8xfp4"): ("hold9", [
        (m, f"results/costmodel/knobs_b300/val2_{m}_hold9.json") for m in MODELS]),
    ("b300", "fp4xfp4"): ("ho", [
        (m, f"results/costmodel/b300_ep4_fp4/ho_{m}_fp4xfp4_ep4.json") for m in MODELS]),
    ("b300", "bf16"): ("ho", [
        ("minimax-m3", "results/costmodel/b300_ep4_fp4/ho_minimax-m3_bf16_ep4.json"),
        ("qwen3.8-2.4t", "results/costmodel/b300_ep4_fp4/ho_qwen3.8-2.4t_bf16_ep4.json")]),
    ("mi308x", "fp8xfp8"): ("hold", [
        (m, f"results/costmodel/knobs_amd/step9_hold_{m}.json") for m in MODELS]),
    ("h20", "fp8xfp8"): ("ref24", [
        (m, f"results/costmodel/h20_ep8/val_{m}_ep8.json") for m in MODELS]),
}


HW_SOURCES = {
    "sm100_nvidia_b200_152sm_ep4": "weave_moe/mega/profiles/hw__sm100_nvidia_b200_152sm_ep4.json",
    "sm103_nvidia_b300_148sm_ep4": "weave_moe/mega/profiles/hw__sm103_nvidia_b300_148sm_ep4.json",
    "sm90_nvidia_h20_78sm_ep8": "weave_moe/mega/profiles/hw__sm90_nvidia_h20_78sm_ep8.json",
    "gfx942_amd_instinct_mi308x_80cu_ep8": "amd/hwprobe_result/mi308x_ep8.hw.json",
}
# internal PCI / clock provenance must not enter committed files: strip it from every snapshot
HW_STRIP_SOURCE = ("pci_bdf", "pci_bdf_by_dev", "wall_clock_khz")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Snapshot the hwmodel LOO raw/val/hw sources.")
    ap.add_argument("--source-root", type=Path, default=REPO,
                    help="checkout of this repository to read the sources from (default: "
                         "this repository).  Manifest sources are always recorded as "
                         "repository-relative paths, never local directory names.")
    args = ap.parse_args()
    root = args.source_root.resolve()
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = {"raw": {}, "val": {}}
    for (plat, prec), items in RAW_SOURCES.items():
        for m, rel in items:
            src = root / rel
            if not src.exists():
                print(f"[MISSING raw] {plat}/{prec}/{m}: {rel}")
                continue
            dst = DATA / f"raw__{plat}__{prec}__{m}.json"
            shutil.copyfile(src, dst)
            d = json.loads(dst.read_text(encoding="utf-8"))
            npts = len((d.get("method") or {}).get("points") or [])
            manifest["raw"][f"{plat}/{prec}/{m}"] = dict(
                file=dst.name, sha256=sha256(dst), source=rel, n_points=npts,
                hw_id=d.get("hw_id"), model=d.get("model"),
                created_utc=(d.get("method") or {}).get("created_utc"))
            print(f"[raw] {plat}/{prec}/{m}: {npts} points")
    for (plat, prec), (kind, items) in VAL_SOURCES.items():
        for m, rel in items:
            src = root / rel
            if not src.exists():
                print(f"[MISSING val] {plat}/{prec}/{m}: {rel}")
                continue
            dst = DATA / f"val__{plat}__{prec}__{m}__{kind}.json"
            shutil.copyfile(src, dst)
            d = json.loads(dst.read_text(encoding="utf-8"))
            ncells = len(d.get("cells") or [])
            manifest["val"][f"{plat}/{prec}/{m}"] = dict(
                file=dst.name, sha256=sha256(dst), source=rel, kind=kind, n_cells=ncells,
                seed=d.get("seed"), world=d.get("world"), dims=d.get("dims"))
            print(f"[val] {plat}/{prec}/{m}: {ncells} cells ({kind})")
    manifest["hw"] = {}
    for hw_id, rel in HW_SOURCES.items():
        src = root / rel
        if not src.exists():
            print(f"[MISSING hw] {hw_id}: {rel}")
            continue
        d = json.loads(src.read_text(encoding="utf-8"))
        srcinfo = d.get("source") or {}
        for k in HW_STRIP_SOURCE:
            srcinfo.pop(k, None)
        d["source"] = srcinfo
        dst = DATA / f"hw__{hw_id}.json"
        dst.write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
        manifest["hw"][hw_id] = dict(file=dst.name, sha256=sha256(dst), source=rel)
        print(f"[hw] {hw_id}")
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print("WROTE", HERE / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
