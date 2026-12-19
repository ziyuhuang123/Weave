#!/usr/bin/env python3
"""Apply a machine's directly-measured hwprobe constants, gated on "LOO must not get worse".

Supervisor 15:25 item 1: quantities that can be measured directly are measured by `weave-moe
hwprobe` and then held fixed in the fit; after the change the leave-one-model-out error must not
worsen.  This runs that gate for one machine and only regenerates the deployment profiles / LOO
docs when every platform is unchanged-or-better.  On a regression it reverts the two hardware
profile files (they are committed, so the revert is exact) and says which metric moved.

    python apply_probe.py --hw-id sm103_nvidia_b300_148sm_ep4 --meas <reduced.json> [--apply]

Without --apply it only reports the verdict (the merge is still written, then reverted).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PY = sys.executable
METRICS = ("mean_regret", "max_regret", "geomean_over_cd")
SECTIONS = ("calib_summary", "holdout_summary")
TOL = 1e-4


def run(script, *args):
    cmd = [PY, str(HERE / script), *args]
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = (r.stdout or "").strip().splitlines()
    for line in tail[-6:]:
        print("   ", line)
    if r.returncode != 0:
        print((r.stderr or "")[-2000:])
        raise SystemExit(f"{script} failed rc={r.returncode}")


def regressions(old, new):
    bad = []
    for plat, o in old.items():
        n = new.get(plat, {})
        for sec in SECTIONS:
            os_, ns_ = o.get(sec) or {}, n.get(sec) or {}
            for m in METRICS:
                ov, nv = os_.get(m), ns_.get(m)
                if ov is None or nv is None:
                    continue
                if nv - ov > TOL:
                    bad.append((plat, sec, m, ov, nv))
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hw-id", required=True)
    ap.add_argument("--meas", required=True)
    ap.add_argument("--apply", action="store_true", help="regenerate deploy profiles + LOO docs if the gate passes")
    args = ap.parse_args()

    targets = [HERE / "data" / f"hw__{args.hw_id}.json",
               REPO / "weave_moe" / "mega" / "profiles" / f"hw__{args.hw_id}.json"]
    before = {p: p.read_text(encoding="utf-8") for p in targets}
    old = json.loads((HERE / "loo_report.json").read_text(encoding="utf-8"))

    run("merge_measured.py", "--hw-id", args.hw_id, "--meas", args.meas)
    run("loo_study.py", "--out", str(HERE / "loo_new_all.json"))
    new = json.loads((HERE / "loo_new_all.json").read_text(encoding="utf-8"))
    bad = regressions(old, new)
    for plat, sec, m, ov, nv in bad:
        print(f"WORSE {plat} {sec} {m}: {ov} -> {nv}")
    if bad:
        for p, text in before.items():
            p.write_text(text, encoding="utf-8")
        print(f"GATE_FAIL reverted {len(targets)} hardware profiles; keeping the fitted values")
        return 1
    print("GATE_PASS no platform worsened")
    if args.apply:
        run("fit_deploy.py")
        run("gen_loo_docs.py")
        run("loo_study.py", "--out", str(HERE / "loo_report.json"))
        run("gen_report.py")
        print("APPLIED deploy profiles + loo_docs + loo_report regenerated")
    else:
        for p, text in before.items():
            p.write_text(text, encoding="utf-8")
        print("DRY_RUN hardware profiles restored; re-run with --apply to keep the measurement")
    return 0


if __name__ == "__main__":
    sys.exit(main())
