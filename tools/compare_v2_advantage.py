"""Score one v2 advantage against the knob-off acceptance baseline.

Absolute microseconds are NOT comparable across runs on this shared box: a cell can
be measured under heavy co-tenant load in one run and clean in the next, inflating
*both* arms equally.  What survives that is the within-run ratio weave/upstream,
because the harness alternates the two arms round by round on the same card.

So the knob's effect is measured as

    gain = ratio_baseline / ratio_experiment - 1

and a gain only counts when it exceeds both the requested gate and the ratio's own
round-to-round instability (min-based vs median-based ratio) in either run.  Rows
whose upstream arm moved a lot between runs are flagged `drift!`: their absolute
times are context only, never evidence.

Baselines merge in the order given, later files winning, so a longer re-measure of a
noisy cell supersedes the original short run.  The last file is the experiment:

    python tools/compare_v2_advantage.py a3.jsonl outliers21.jsonl experiment.jsonl
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def load(paths: list[str]) -> dict:
    out = {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[(r["model"], r["precision"], r["ep"])] = r
    return out


def ratios(r: dict) -> tuple[float, float]:
    """(min-based, median-based) weave/upstream ratio for one run."""
    up, wv = r["rounds_up"], r["rounds_weave"]
    return min(wv) / min(up), statistics.median(wv) / statistics.median(up)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", nargs="+", help="baseline files..., then the experiment file")
    ap.add_argument("--gate", type=float, default=0.01,
                    help="minimum credible gain to call a win (default 1%%)")
    args = ap.parse_args()
    if len(args.jsonl) < 2:
        raise SystemExit("need at least one baseline and one experiment file")

    base, exp = load(args.jsonl[:-1]), load([args.jsonl[-1]])
    keys = [k for k in exp if k in base]
    missing = [k for k in exp if k not in base]

    print(f"{'model':22s} {'prec':8s} {'EP':>3s} {'bit':>5s} {'r_base':>7s} {'r_exp':>7s} "
          f"{'gain':>7s} {'g_med':>7s} {'noise':>6s} {'up_drift':>8s} {'verdict':>9s}")
    wins = losses = neutral = flips = 0
    for k in sorted(keys):
        b, e = base[k], exp[k]
        b_min, b_med = ratios(b)
        e_min, e_med = ratios(e)
        gain = b_min / e_min - 1.0
        gain_med = b_med / e_med - 1.0
        noise = max(abs(b_min / b_med - 1.0), abs(e_min / e_med - 1.0))
        drift = min(e["rounds_up"]) / min(b["rounds_up"]) - 1.0
        bar = max(args.gate, noise)
        # The min-based and median-based estimators disagreeing in sign means the cell
        # is noise-dominated (typically a co-tenant arriving mid-run), not a real effect.
        flip = (gain > 0) != (gain_med > 0) and min(abs(gain), abs(gain_med)) > 0.001
        if e["bitwise"] < 1.0:
            verdict = "BITWISE!"
        elif flip:
            verdict, flips = "unclear", flips + 1
        elif gain > bar:
            verdict, wins = "WIN", wins + 1
        elif gain < -bar:
            verdict, losses = "SLOWER", losses + 1
        else:
            verdict, neutral = "neutral", neutral + 1
        flag = " drift!" if abs(drift) > 0.20 else ""
        print(f"{k[0]:22s} {k[1]:8s} {k[2]:3d} {e['bitwise']:5.2f} {b_min:7.4f} {e_min:7.4f} "
              f"{gain:+6.2%} {gain_med:+6.2%} {noise:5.2%} {drift:+7.2%}{flag} {verdict:>9s}")

    print(f"\n{len(keys)} cells: {wins} win, {losses} slower, {neutral} neutral, "
          f"{flips} unclear (min/median estimators disagree in sign)")
    print(f"gain must exceed max(gate {args.gate:.1%}, ratio noise); "
          f"g_med is the same gain from median-based ratios")
    if missing:
        print(f"no baseline for: {missing}")
    bad = [k for k in keys if exp[k]["bitwise"] < 1.0]
    print(f"bitwise-identical to upstream: {len(keys) - len(bad)}/{len(keys)}")
    if bad:
        print(f"NOT bitwise identical: {bad}")
    slower = [k for k in keys if min(exp[k]["rounds_weave"]) > min(exp[k]["rounds_up"])]
    print(f"cells slower than upstream in the experiment run: {len(slower)} {slower if slower else ''}")


if __name__ == "__main__":
    main()
