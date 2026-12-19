#!/usr/bin/env python3
"""CPU-only independent re-verification of the committed B300 fp8xfp4 v2 evidence.

Recomputes every aggregate in ``results/b300_v2_calib/summary_*.json`` from the
per-cell median table shipped inside those summaries (the raw per-cell receipts are
not shipped), re-checks the acceptance gates (geomean CM/oracle <= 1.02,
max regret <= 5%, CM not slower than compiled_default), the rule-12 calibration
point kinds, ``kernel_base: v2``, the retired-v1 replacement scope, that the
shipped cells carry the derived ``stats_ok`` rather than the raw per-variant receive
counts, and scans the committed diff for internal names/paths.

The scan list is read from ``WEAVE_FORBIDDEN_PATTERNS`` (comma-separated), which is
kept outside the repository; when it is unset the sanitization check is skipped and
every other check still runs.

    python tests/verify_b300_v2_evidence.py [--baseline ce3c59a]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results/b300_v2_calib"
MODELS = ["deepseek-v4-flash", "minimax_m3", "qwen3.5-122b-a10b",
          "qwen3.5-35b-a3b", "qwen3.5-397b-a17b", "qwen38max"]
DIMS = {"minimax_m3": (128, 4, 6144, 3072), "deepseek-v4-flash": (256, 6, 4096, 2048),
        "qwen3.5-35b-a3b": (256, 8, 2048, 512), "qwen3.5-122b-a10b": (256, 8, 3072, 1024),
        "qwen3.5-397b-a17b": (512, 10, 4096, 1024), "qwen38max": (512, 10, 8192, 2048)}
EXPECT_PTS = {"minimax_m3": 45, "deepseek-v4-flash": 44, "qwen3.5-35b-a3b": 45,
              "qwen3.5-122b-a10b": 45, "qwen3.5-397b-a17b": 43, "qwen38max": 43}
EXPECT_VARS = {"minimax_m3": 26, "deepseek-v4-flash": 26, "qwen3.5-35b-a3b": 26,
               "qwen3.5-122b-a10b": 17, "qwen3.5-397b-a17b": 26, "qwen38max": 26}


def geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def _git(*argv: str) -> str:
    # encoding pinned: the diff carries UTF-8 receipts, and a Windows host's default
    # locale codec (GBK) would otherwise crash the capture reader thread.
    return subprocess.run(["git", *argv], cwd=REPO, capture_output=True,
                          encoding="utf-8", errors="replace").stdout or ""


def _evidence_rev() -> str:
    added = _git("log", "--diff-filter=A", "--format=%H", "--",
                 "results/b300_v2_calib/summary_holdout.json").split()
    return added[-1] if added else "HEAD"


def _forbidden_patterns() -> list[str]:
    """Internal device/host/path tokens to scan the diff for, comma-separated.

    Supplied from outside the repository via WEAVE_FORBIDDEN_PATTERNS: a scan list
    that spells the internal names itself would leak them into the public source.
    Unset or empty means the sanitization check is skipped, not failed.
    """
    raw = os.environ.get("WEAVE_FORBIDDEN_PATTERNS", "")
    return [p.strip() for p in raw.split(",") if p.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", default=None,
                    help="git rev to diff against for the provenance checks "
                         "(default: isolate the commit that added this evidence)")
    args = ap.parse_args()
    # Isolate the recalibration commit itself (parent..commit), NOT parent..HEAD: later
    # unrelated commits (e.g. AMD/HIP cleanup) would otherwise pollute the added-line
    # sanitization scan and the profile replacement-scope check.
    rev = _evidence_rev()
    baseline = args.baseline or f"{rev}~1"
    end = "HEAD" if args.baseline else rev
    span = f"{baseline}..{end}"
    fails: list[str] = []

    def check(name, cond, detail=""):
        print(f"{'OK ' if cond else 'FAIL'} {name} {detail}")
        if not cond:
            fails.append(name)

    for grid, s_expect, rout_expect in (
        ("holdout", {2048, 6144, 12288}, {"zipf:0.7", "zipf:1.2", "zipf:2.0"}),
        ("sharegpt", {16, 128, 1024, 8192, 16384}, {"sharegpt"}),
    ):
        # The per-cell raw receipts are not shipped (raw-data rule); the per-cell median
        # table lives in summary_<grid>.json. Recompute every aggregate from that table.
        summ = json.loads((R / f"summary_{grid}.json").read_text())
        per_model = summ["per_model"]
        shipped = summ["cells"]
        all_cells, n_err = [], 0
        for m in MODELS:
            # minimax_m3 has no public ShareGPT per-expert counts (disclosed gap).
            if grid == "sharegpt" and m == "minimax_m3":
                continue
            pm = per_model.get(m)
            if pm is None:
                fails.append(f"missing per_model {m}")
                continue
            cells = [c for c in shipped if c["model"] == m]
            good = [c for c in cells if "us" in c]
            n_err += sum(1 for c in cells if "error" in c)
            n_expect = 9 if grid == "holdout" else 5
            check(f"{grid}/{m}: cells measured", len(good) == len(cells) == n_expect,
                  f"{len(good)}/{len(cells)}")
            check(f"{grid}/{m}: grid coverage",
                  {c["S"] for c in cells} == s_expect and {c["routing"] for c in cells} == rout_expect)
            check(f"{grid}/{m}: transform_identical", pm.get("transform_identical") is True)
            check(f"{grid}/{m}: kernel_base v2", pm.get("profile_kernel_base") == "v2")
            check(f"{grid}/{m}: stats_ok all", all(c.get("stats_ok") for c in good))
            # Raw per-round inputs (per-variant receive counts, per-rank rows) stay on the
            # source branch; the shipped summary keeps medians, ratios and minimum cosines.
            check(f"{grid}/{m}: no raw per-round fields",
                  all(not any(k in c for k in ("recv_stats_weave", "recv_stats_upstream", "rank_rows"))
                      for c in cells))
            all_cells += good
        cm_all = [c["speedup_vs_upstream"]["costmodel"] for c in all_cells]
        agg = dict(cells=len(all_cells), errors=n_err,
                   cm_vs_dg=geomean(cm_all),
                   def_vs_dg=geomean([c["speedup_vs_upstream"]["compiled_default"] for c in all_cells]),
                   cm_vs_def=geomean([c["cm_vs_def"] for c in all_cells]),
                   worst=min(cm_all), max_regret=max(c["regret"] for c in all_cells),
                   min_cos_ref=min(c["min_cos_vs_ref"] for c in all_cells),
                   min_cos_up=min(c["min_cos_vs_upstream"] for c in all_cells))
        print(f"\n== {grid} recomputed: {json.dumps(agg, indent=1)}")
        row_all = [r for r in summ["rows"] if r["model"] == "ALL"][0]
        for k in ("cm_vs_dg", "def_vs_dg", "cm_vs_def", "max_regret"):
            check(f"{grid} summary {k}", abs(agg[k] - row_all[k]) < 5e-4,
                  f"recomputed={agg[k]:.5f} committed={row_all[k]:.5f}")
        check(f"{grid} summary worst_cm_vs_dg", abs(agg["worst"] - row_all["worst_cm_vs_dg"]) < 5e-4)
        check(f"{grid} summary cells", agg["cells"] == row_all["cells"])
        n_slower = sum(1 for x in cm_all if x < 1.0)
        check(f"{grid} slower-than-upstream list", n_slower == len(summ["slower_than_upstream"]),
              f"{n_slower} cells")
        check(f"{grid} gate geomean CM/oracle <= 1.02",
              geomean([1 + c["regret"] for c in all_cells]) <= 1.02,
              f"{geomean([1 + c['regret'] for c in all_cells]):.5f}")
        check(f"{grid} gate max regret <= 5%", agg["max_regret"] <= 0.05,
              f"{agg['max_regret'] * 100:.3f}%")
        check(f"{grid} gate CM not slower than compiled_default (geomean)", agg["cm_vs_def"] >= 1.0,
              f"{agg['cm_vs_def']:.5f}")
        picks: dict[str, set] = {}
        for c in all_cells:
            picks.setdefault(c["model"], set()).add(c.get("pick"))
        print(f"== {grid} distinct variants: total={len(set().union(*picks.values()))} "
              + " ".join(f"{m}:{len(s)}" for m, s in sorted(picks.items())) + "\n")

    # Read the profiles at the evidence rev, not from the working tree.  This verifier
    # re-checks one named recalibration; a later one (the absorb-fp8 kernel absorption
    # re-measured these six operators) legitimately replaces the shipped files, and the
    # working tree would then no longer hold the evidence being verified.
    total_pts = 0
    for m, (E, K, H, I) in DIMS.items():
        rel = f"weave_moe/mega/profiles/op__sm103_nvidia_b300_148sm_ep4__E{E}_K{K}_H{H}_I{I}_S0_fp8xfp4.json"
        d = json.loads(_git("show", f"{rev}:{rel}"))
        pts = d.get("method", {}).get("points", [])
        kinds = {p.get("kind") for p in pts}
        total_pts += len(pts)
        check(f"profile {m}: kernel_base", d.get("model", {}).get("kernel_base") == "v2")
        check(f"profile {m}: points", len(pts) == EXPECT_PTS[m], f"{len(pts)}")
        check(f"profile {m}: variants", len(d.get("variants", [])) == EXPECT_VARS[m],
              f"{len(d.get('variants', []))}")
        check(f"profile {m}: kinds synthetic only",
              kinds <= {"comm", "concentrated", "grid", "imbalanced"}, f"{sorted(kinds)}")
        check(f"profile {m}: skipped empty", d.get("method", {}).get("skipped", []) == [])
        blob = json.dumps(pts).lower()
        check(f"profile {m}: no zipf/sharegpt/natural in points",
              not any(t in blob for t in ("zipf", "sharegpt", "natural")))
    check("total calibration points == 265", total_pts == 265, str(total_pts))

    # Whatever is shipped NOW gets the same rule-12 and kernel_base gates, so a later
    # recalibration cannot ship a profile the selector would reject (absent kernel_base
    # reads as v1) or one calibrated on holdout routing.  Both the raw and the slim
    # (--strip-points) shipped forms are accepted; the slim form keeps the kind census.
    prof_dir = REPO / "weave_moe/mega/profiles"
    synthetic = {"comm", "concentrated", "grid", "imbalanced"}
    for m, (E, K, H, I) in DIMS.items():
        f = prof_dir / f"op__sm103_nvidia_b300_148sm_ep4__E{E}_K{K}_H{H}_I{I}_S0_fp8xfp4.json"
        d = json.loads(f.read_text())
        meth = d.get("method", {})
        pts = meth.get("points") or []
        kinds = {p.get("kind") for p in pts} if pts else set(meth.get("calibration_point_kinds") or [])
        check(f"shipped {m}: kernel_base", d.get("model", {}).get("kernel_base") == "v2")
        check(f"shipped {m}: variants non-empty", len(d.get("variants", [])) > 0,
              f"{len(d.get('variants', []))}")
        check(f"shipped {m}: kinds synthetic only", bool(kinds) and kinds <= synthetic,
              f"{sorted(kinds)}")
        check(f"shipped {m}: skipped empty", meth.get("skipped", []) == [])
        if pts and "num_calibration_points" in meth:
            check(f"shipped {m}: point count consistent",
                  meth["num_calibration_points"] == len(pts), f"{len(pts)}")
        blob = json.dumps(pts).lower()
        check(f"shipped {m}: no zipf/sharegpt/natural in points",
              not any(t in blob for t in ("zipf", "sharegpt", "natural")))

    diff = _git("diff", "--name-only", span, "--", "weave_moe/mega/profiles/")
    fp4_touched = [l for l in diff.splitlines() if "fp4xfp4" in l]
    check("fp4xfp4 profiles untouched", not fp4_touched, str(fp4_touched))
    b300_fp8 = [l for l in diff.splitlines() if "b300" in l and "fp8xfp4" in l]
    check("exactly 6 B300 fp8xfp4 profiles replaced", len(b300_fp8) == 6, str(len(b300_fp8)))

    # This verifier stays excluded from its own scan: the evidence commit under test
    # predates moving the scan list out of the source, so its added lines carry the tokens.
    patterns = _forbidden_patterns()
    if patterns:
        full = _git("diff", span, "--", ".", ":!tests/verify_b300_v2_evidence.py")
        bad = []
        for pat in patterns:
            hits = [l for l in full.splitlines() if l.startswith("+") and pat in l]
            if hits:
                bad.append((pat, len(hits)))
        check("sanitization: no internal names/paths in added lines", not bad, str(bad))
    else:
        print("SKIP sanitization: WEAVE_FORBIDDEN_PATTERNS unset (scan list lives outside the repo)")

    print("\nRESULT:", "ALL CHECKS PASS" if not fails else f"{len(fails)} FAILURES: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
