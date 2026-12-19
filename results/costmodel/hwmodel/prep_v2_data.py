#!/usr/bin/env python3
"""Snapshot the B300 fp8xfp4 **v2** calibration points and holdout receipts.

The shipped B300 fp8xfp4 kernel base is v2 (`v2_inference`); the retired v1 profiles have no
calibration points.  This adds a `b300v2` platform to the LOO study using

  * raw points  : the six bundled v2 op profiles at public main ``d022616``
                  (265 purely synthetic points: comm / concentrated / grid / imbalanced),
  * holdout     : the six ``v2_holdout_<model>.json`` receipts on ``b300/calib-b300``
                  (9 cells per model = S in {2048, 6144, 12288} x zipf:{0.7, 1.2, 2.0}),

both read straight out of this repository's git objects, so the snapshot is reproducible
from a clean clone without sibling worktrees.  Provenance (rev + path + sha256) goes into
manifest.json.  No internal host / device names are introduced.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
REPO = HERE.parents[2]

MAIN_REV = "d022616"
CALIB_REV = "b300/calib-b300"
HW_ID = "sm103_nvidia_b300_148sm_ep4"
PREC = "fp8xfp4"

# study label -> (shape, holdout receipt model name)
MODELS = {
    "minimax-m3": ("E128_K4_H6144_I3072", "minimax_m3"),
    "dskv4-flash": ("E256_K6_H4096_I2048", "deepseek-v4-flash"),
    "qwen3.5-35b": ("E256_K8_H2048_I512", "qwen3.5-35b-a3b"),
    "qwen3.5-122b": ("E256_K8_H3072_I1024", "qwen3.5-122b-a10b"),
    "qwen3.5-397b": ("E512_K10_H4096_I1024", "qwen3.5-397b-a17b"),
    "qwen3.8-2.4t": ("E512_K10_H8192_I2048", "qwen38max"),
}


def git_bytes(rev: str, path: str) -> bytes:
    p = subprocess.run(["git", "-C", str(REPO), "show", f"{rev}:{path}"],
                       capture_output=True, check=True)
    return p.stdout


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    for label, (shape, rname) in MODELS.items():
        rel = f"weave_moe/mega/profiles/op__{HW_ID}__{shape}_S0_{PREC}.json"
        buf = git_bytes(MAIN_REV, rel)
        dst = DATA / f"raw__b300v2__{PREC}__{label}.json"
        dst.write_bytes(buf)
        d = json.loads(buf.decode("utf-8"))
        pts = d["method"]["points"]
        assert d["model"]["kernel_base"] == "v2", d["model"]
        kinds = sorted({p.get("kind") for p in pts})
        assert not ({"natural", "zipf", "uniform", "sharegpt"} & set(kinds)), kinds
        manifest["raw"][f"b300v2/{PREC}/{label}"] = dict(
            file=dst.name, sha256=hashlib.sha256(buf).hexdigest(),
            source=f"git:{MAIN_REV}/{rel}", n_points=len(pts),
            hw_id=d.get("hw_id"), model=d.get("model"),
            created_utc=d["method"].get("created_utc"))
        print(f"[raw] b300v2/{label}: {len(pts)} points, {len(d['variants'])} variants, kinds={kinds}")

        rel = f"results/b300_v2_calib/v2_holdout_{rname}.json"
        buf = git_bytes(CALIB_REV, rel)
        dst = DATA / f"val__b300v2__{PREC}__{label}__hold9.json"
        dst.write_bytes(buf)
        v = json.loads(buf.decode("utf-8"))
        cells = v["cells"]
        manifest["val"][f"b300v2/{PREC}/{label}"] = dict(
            file=dst.name, sha256=hashlib.sha256(buf).hexdigest(),
            source=f"git:{CALIB_REV}/{rel}", kind="hold9", n_cells=len(cells),
            seed=v.get("seed"), world=v.get("world"), dims=v.get("dims"),
            format="weave_b300_v2_upstream/v1")
        c0 = cells[0]
        print(f"[val] b300v2/{label}: {len(cells)} cells, us keys={len(c0['us'])}, "
              f"rank_rows={c0.get('rank_rows')}, S/routing={[(c['S'], c['routing']) for c in cells]}")
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print("WROTE", HERE / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
