#!/usr/bin/env python3
"""Generate a deterministic, balanced EP8 route table for repository-only runs."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from weave_moe.backends.amd.ep8_runtime import MODEL_SPECS, file_sha256


def make_balanced_route(model: str, rows: int, out_dir: Path, force: bool = False) -> Path:
    spec = MODEL_SPECS[model]
    if rows <= 0:
        raise ValueError("rows must be positive")
    token = torch.arange(rows, dtype=torch.int64).unsqueeze(1)
    offset = torch.arange(spec.topk, dtype=torch.int64).unsqueeze(0)
    topk_idx = ((token * spec.topk + offset) % spec.experts).to(torch.int32).contiguous()
    topk_weights = torch.full((rows, spec.topk), 1.0 / spec.topk, dtype=torch.float32)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / spec.route_file
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists; pass --force to replace it")
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"topk_idx": topk_idx, "topk_weights": topk_weights}, tmp)
    tmp.replace(path)
    print(f"route={path} rows={rows} topk={spec.topk} experts={spec.experts} sha256={file_sha256(path)}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=tuple(MODEL_SPECS))
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    make_balanced_route(args.model, args.rows, args.out_dir, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
