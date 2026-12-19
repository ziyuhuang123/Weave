"""Summarize the v2 acceptance JSONL produced by tests/bench_v2_vs_upstream.py.

Every record carries the raw per-round times, so the contention-robust (minimum over
alternating rounds) ratio can be recomputed for cells recorded by an older harness too.

    python tools/summarize_v2_acceptance.py results.jsonl [--min-cos 0.99999] [--max-delta 0.01]
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", nargs="+")
    ap.add_argument("--min-cos", type=float, default=0.99999)
    ap.add_argument("--max-delta", type=float, default=0.01)
    args = ap.parse_args()

    rows = []
    for path in args.jsonl:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))

    print(f"{'model':22s} {'prec':8s} {'EP':>3s} {'bitwise':>8s} {'cos':>12s} "
          f"{'up_us':>9s} {'wv_us':>9s} {'ratio':>7s} {'direct':>7s} {'noisy':>6s} {'verdict':>8s}")
    n_pass = 0
    for r in rows:
        up, wv = min(r["rounds_up"]), min(r["rounds_weave"])
        direct = min(r["rounds_weave_direct"]) if r.get("rounds_weave_direct") else None
        ratio = wv / up
        rd = direct / up if direct else float("nan")
        noisy = max(max(r["rounds_up"]) / up, max(r["rounds_weave"]) / wv) > 1.2
        ok = (r["cos"] > args.min_cos and abs(ratio - 1.0) <= args.max_delta
              and r.get("transform_identical", True) and r.get("buffer_bytes_match", True))
        n_pass += ok
        print(f"{r['model']:22s} {r['precision']:8s} {r['ep']:3d} {r['bitwise']:8.4f} {r['cos']:12.8f} "
              f"{up:9.2f} {wv:9.2f} {ratio:7.4f} {rd:7.4f} {str(noisy):>6s} {'PASS' if ok else 'FAIL':>8s}")
    print(f"\n{n_pass}/{len(rows)} cells pass "
          f"(cos > {args.min_cos}, |ratio - 1| <= {args.max_delta}, min over alternating rounds)")
    worst = max((abs(min(r["rounds_weave"]) / min(r["rounds_up"]) - 1.0) for r in rows), default=0.0)
    print(f"worst |ratio - 1| = {worst:.4f}")
    bit = [r["bitwise"] for r in rows]
    print(f"bitwise-identical cells: {sum(b == 1.0 for b in bit)}/{len(bit)}")


if __name__ == "__main__":
    main()
