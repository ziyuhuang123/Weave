"""Where does the upstream v2 `BLOCK_M` heuristic leave padded rows on the table?

The v2 device snapshot accepts `kCandidateBlockM = {8,16,32,64,96,128,192,240}`,
but `get_block_config_for_mega_moe` only ever selects from {16,64,128,192,240}.
This dumps the real host choice (via `_C.v2`, no GPU) for the acceptance matrix and
reports the row padding each candidate would cost, so a tile override can be aimed
at the cells that actually have room instead of guessed at.

    python tools/analyze_v2_block_m.py --tokens 1024 --ep 2 4
"""
from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from weave_moe.mega.v2 import get_block_m_for_mega_moe_v2  # noqa: E402

MODELS = {
    "minimax_m3": dict(experts=128, topk=4, hidden=6144, intermediate=3072),
    "qwen38max": dict(experts=512, topk=10, hidden=8192, intermediate=2048),
    "DeepSeek-V4-Flash": dict(experts=256, topk=6, hidden=4096, intermediate=2048),
    "Qwen3.5-35B-A3B": dict(experts=256, topk=8, hidden=2048, intermediate=512),
    "Qwen3.5-122B-A10B": dict(experts=256, topk=8, hidden=3072, intermediate=1024),
    "Qwen3.5-397B-A17B": dict(experts=512, topk=10, hidden=4096, intermediate=1024),
}

# Mirrors layout::kCandidateBlockM in the v2 device snapshot.
CANDIDATES = (8, 16, 32, 64, 96, 128, 192, 240)
# The subset the upstream heuristic actually walks.
UPSTREAM_WALKED = (64, 128, 192, 240)


def covered_rows(num_tokens: int, ep: int, experts: int, topk: int) -> float:
    expected = num_tokens * ep * topk / experts
    return expected + math.sqrt(expected)


def blocks_for(covered: float, experts_per_rank: int) -> int:
    n = math.ceil(covered / 240)
    if n == 1 and covered > 192 and experts_per_rank < 14:
        n = 2
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="+", default=[1024])
    ap.add_argument("--ep", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--precision", nargs="+", default=["fp8xfp4", "fp4xfp4"])
    args = ap.parse_args()

    print(f"{'model':22s} {'prec':9s} {'EP':>2s} {'tok':>6s} {'cover':>8s} "
          f"{'blk':>4s} {'pad':>7s} {'pad%':>6s}  better candidates (pad%)")
    opportunities = 0
    for tokens in args.tokens:
        for ep in args.ep:
            for prec in args.precision:
                mma = "nvfp4xnvfp4" if prec == "fp4xfp4" else "fp8xfp4"
                for name, spec in MODELS.items():
                    e, k = spec["experts"], spec["topk"]
                    bm = get_block_m_for_mega_moe_v2(
                        ep, e, tokens, tokens, k, mma)
                    cov = covered_rows(tokens, ep, e, k)
                    nb = blocks_for(cov, e // ep)
                    rows = nb * bm
                    pad = rows - cov
                    pad_pct = 100.0 * pad / rows if rows else 0.0

                    alts = []
                    for cand in CANDIDATES:
                        if cand in UPSTREAM_WALKED or cand == bm:
                            continue
                        # keep the same block count the heuristic derived
                        if nb * cand < cov:
                            continue
                        a_rows = nb * cand
                        a_pct = 100.0 * (a_rows - cov) / a_rows
                        if a_pct < pad_pct - 1e-9:
                            alts.append(f"{cand}({a_pct:.1f}%)")
                    if alts:
                        opportunities += 1
                    print(f"{name:22s} {prec:9s} {ep:2d} {tokens:6d} {cov:8.1f} "
                          f"{bm:4d} {pad:7.1f} {pad_pct:5.1f}%  {', '.join(alts) or '-'}")
    print(f"\ncells where an un-walked candidate would pad less: {opportunities}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
