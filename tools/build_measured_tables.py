#!/usr/bin/env python3
"""Build compact measured tables from sweep outputs (pure JSON transform, no GPU).

Input: one or more weave_measured_sweep/v1 JSON files (tests/bench_measured_sweep.py).
Output: weave_moe/mega/measured/mt__<hw_id>__<model_key>__<kernel_base>.json

Compaction: times rounded to 0.01 us, features rounded, no whitespace.  Only
fields the selector needs are kept; raw sweep files stay in the task results dir.

    python tools/build_measured_tables.py --sweep-dir <dir> --out-dir weave_moe/mega/measured
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SCHEMA = "weave_measured/v1"
MODEL_PRESETS = {
    "qwen3.8-2.4t": (512, 10, 8192, 2048),
    "qwen3.5-35b": (256, 8, 2048, 512),
    "qwen3.5-122b": (256, 8, 3072, 1024),
    "qwen3.5-397b": (512, 10, 4096, 1024),
    "minimax-m3": (128, 4, 6144, 3072),
    "dskv4-flash": (256, 6, 4096, 2048),
}
ALIASES = {
    "qwen38max": "qwen3.8-2.4t", "qwen3.8-max": "qwen3.8-2.4t",
    "deepseek-v4-flash": "dskv4-flash", "dskv4_flash": "dskv4-flash",
    "minimax_m3": "minimax-m3",
    "qwen3.5-35b-a3b": "qwen3.5-35b", "qwen3.5-122b-a10b": "qwen3.5-122b",
    "qwen3.5-397b-a17b": "qwen3.5-397b",
}


def canon_model(name: str) -> str:
    n = str(name).strip().lower()
    return ALIASES.get(n, n)


def model_key(dims, mma):
    return (f"E{int(dims['E'])}_K{int(dims['K'])}_H{int(dims['H'])}"
            f"_I{int(dims['I'])}_S0_{mma}")


def build_one(sweep: dict, policy: dict, only_routings: frozenset = frozenset()) -> dict:
    model = canon_model(sweep["model"])
    dims = sweep["dims"]
    mma = sweep["mma_type"]
    # The paper protocol selects on one token group and reports on another, so a sweep can
    # carry both; only the selection group belongs in the shipped table.
    cells = [c for c in sweep["cells"]
             if not only_routings or c.get("rt") in only_routings]
    # union of arms across cells, stable order: first-seen
    names, envs = [], {}
    for c in cells:
        for a in c.get("arms", []):
            if a["n"] not in envs:
                names.append(a["n"])
                envs[a["n"]] = a.get("env", {})
    points = []
    for c in cells:
        if "us" not in c or "f" not in c:
            continue
        us = [None if c["us"].get(n) is None else round(c["us"][n], 2) for n in names]
        f = c["f"]
        fr = [int(f[0]), round(f[1], 5), round(f[2], 4), round(f[3], 4),
              round(f[4], 4), round(f[5], 4), round(f[6], 4)]
        points.append({"S": int(c["S"]), "rt": c["rt"], "f": fr, "us": us})
    points.sort(key=lambda p: (p["S"], p["rt"]))
    return {
        "schema": SCHEMA,
        "hw_id": sweep["hw_id"],
        "model": {"E": dims["E"], "K": dims["K"], "H": dims["H"], "I": dims["I"],
                  "shared": 0, "mma_type": mma, "ep": sweep["world"]},
        "kernel_base": sweep.get("kernel_base", "v1"),
        "variants": [{"n": n, "env": envs[n]} for n in names],
        "points": points,
        "policy": policy,
        "provenance": {"source": "bench_measured_sweep", "timing": sweep.get("timing", ""),
                       "rounds": sweep.get("rounds"), "seed": sweep.get("seed")},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--policy", default="{}")
    ap.add_argument("--routings", default="",
                    help="comma-separated routing labels to include (default: all). Use this "
                         "to keep the held-out token group out of the shipped table.")
    args = ap.parse_args()
    policy = json.loads(args.policy)
    only = frozenset(x.strip() for x in args.routings.split(",") if x.strip())
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    # One table per (hw_id, shape, precision, base). Several sweep files can share that key
    # -- a token level measured in a later segment, or a second routing group -- so group by
    # key and merge their cells instead of letting the last file silently overwrite the rest.
    groups: dict = {}
    for p in sorted(Path(args.sweep_dir).glob("sweep_*.json")):
        sweep = json.loads(p.read_text(encoding="utf-8"))
        if sweep.get("schema") != "weave_measured_sweep/v1":
            continue
        d = sweep["dims"]
        key = (sweep["hw_id"], int(d["E"]), int(d["K"]), int(d["H"]), int(d["I"]),
               sweep["mma_type"], sweep.get("kernel_base", "v1"))
        if key not in groups:
            groups[key] = dict(sweep, cells=[], sources=[])
        g = groups[key]
        seen = {(c.get("S"), c.get("rt")) for c in g["cells"]}
        for c in sweep["cells"]:
            ck = (c.get("S"), c.get("rt"))
            if ck in seen:
                g["cells"] = [x for x in g["cells"] if (x.get("S"), x.get("rt")) != ck]
            g["cells"].append(c)
            seen.add(ck)
        g["sources"].append(p.name)
    for key, sweep in groups.items():
        doc = build_one(sweep, policy, only)
        if only:
            doc["provenance"]["routings"] = sorted(only)
        doc["provenance"]["sweeps"] = sweep["sources"]
        mk = model_key(doc["model"], doc["model"]["mma_type"])
        fname = f"mt__{doc['hw_id']}__{mk}__{doc['kernel_base']}.json"
        text = json.dumps(doc, separators=(",", ":"), ensure_ascii=False)
        (out / fname).write_text(text + "\n", encoding="utf-8")
        total += len(text)
        npts = len(doc["points"])
        nvar = len(doc["variants"])
        print(f"{fname}: {npts} points x {nvar} variants, {len(text)} bytes")
    print(f"TOTAL {total} bytes ({total/1024:.1f} KB)")


if __name__ == "__main__":
    main()
