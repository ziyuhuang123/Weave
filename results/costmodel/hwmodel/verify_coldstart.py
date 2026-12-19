#!/usr/bin/env python3
"""GOAL_HWMODEL2 item 1 verification: per-selection cost and first-step GPU wait.

`analyze_accept.py` reports the hwmodel arm's CPU overhead against `compiled_default`, which pays
no periodic selection at all.  That number therefore contains the whole sampling/agreement pipeline
shared with the per-model calibration arm.  This script isolates the hardware model's own marginal
cost (runtime_auto vs runtime_costmodel) and checks the two item-1 targets directly:

  * single selection <= 50 us  -> steady-step and recompute-step marginal CPU
  * no extra GPU wait on the first step -> per-step GPU time of step 0..5, hw vs cd vs official

Reads the same per-model JSONs as analyze_accept.py (5 arms x 200 steps x N rounds).
"""
import argparse
import json
import statistics
from pathlib import Path

TOTAL = 200


def _med(arm, key):
    rounds = arm["rounds"]
    return [statistics.median(rounds[r][key][t] for r in range(len(rounds))) for t in range(TOTAL)]


def _recompute_steps(arm):
    meta = arm["rounds"][0].get("steps_meta", [])
    return [t for t in range(1, TOTAL)
            if meta[t].get("sample_step") != meta[t - 1].get("sample_step")]


def verify_model(doc):
    arms = doc["arms"]
    need = ("compiled_default", "runtime_auto", "runtime_costmodel", "official")
    if not all(a in arms for a in need):
        return None
    cpu = {a: _med(arms[a], "cpu_max_us") for a in need}
    gpu = {a: _med(arms[a], "gpu_us") for a in need}
    recomp = _recompute_steps(arms["runtime_auto"])
    steady = [t for t in range(1, TOTAL) if t not in recomp]

    def marg(a, b, ts):
        return round(statistics.median(cpu[a][t] - cpu[b][t] for t in ts), 2) if ts else None

    out = {
        "model": doc["model"],
        "rounds": doc.get("rounds"),
        "n_recompute": len(recomp),
        # marginal cost of the hardware model over the per-model calibration arm
        "hw_over_cm_steady_us": marg("runtime_auto", "runtime_costmodel", steady),
        "hw_over_cm_recompute_us": marg("runtime_auto", "runtime_costmodel", recomp),
        "hw_over_cm_step0_us": round(cpu["runtime_auto"][0] - cpu["runtime_costmodel"][0], 2),
        # shared pipeline cost (both selecting arms pay it, cd does not)
        "cm_over_cd_steady_us": marg("runtime_costmodel", "compiled_default", steady),
        "cm_over_cd_recompute_us": marg("runtime_costmodel", "compiled_default", recomp),
        "hw_over_cd_steady_us": marg("runtime_auto", "compiled_default", steady),
        "hw_over_cd_recompute_us": marg("runtime_auto", "compiled_default", recomp),
        # first-step GPU wait: hw minus cd / official, per step 0..5
        "gpu_step0_hw_minus_cd_us": round(gpu["runtime_auto"][0] - gpu["compiled_default"][0], 2),
        "gpu_step0_hw_minus_official_us": round(gpu["runtime_auto"][0] - gpu["official"][0], 2),
        "gpu_first6_hw_minus_cd_us": [round(gpu["runtime_auto"][t] - gpu["compiled_default"][t], 2)
                                      for t in range(6)],
        "gpu_first6_cm_minus_cd_us": [round(gpu["runtime_costmodel"][t] - gpu["compiled_default"][t], 2)
                                      for t in range(6)],
        "gpu_first6_hw_minus_cm_us": [round(gpu["runtime_auto"][t] - gpu["runtime_costmodel"][t], 2)
                                      for t in range(6)],
        "cpu_first6_hw_us": [round(cpu["runtime_auto"][t], 2) for t in range(6)],
        "cpu_first6_cd_us": [round(cpu["compiled_default"][t], 2) for t in range(6)],
        "cpu_max_first6_hw_us": round(max(cpu["runtime_auto"][:6]), 2),
        "cpu_max_first6_cm_us": round(max(cpu["runtime_costmodel"][:6]), 2),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--write-md", default="")
    args = ap.parse_args()
    od = Path(args.out_dir)
    rows = []
    for p in sorted(od.glob("*.json")):
        if p.name.startswith("summary"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if "arms" in d and "model" in d:
            r = verify_model(d)
            if r:
                rows.append(r)
    if not rows:
        raise SystemExit(
            f"{od}: no per-step acceptance receipts found. They are not shipped (supervisor "
            "04:00 raw-data budget); coldstart_verify.json / .md are the shipped startup "
            "attribution and every documented number recomputes from them. Fetch the receipts "
            "from branch hwmodel to regenerate. Nothing was written.")
    lines = ["# Item-1 verification: selection cost and first-step GPU wait\n",
             "All numbers are medians across rounds, in microseconds. `hw over cm` isolates the",
             "hardware model's own marginal cost against the per-model calibration arm (both run the",
             "same sampling/agreement pipeline); `cm over cd` is that shared pipeline cost.\n",
             "\n## Marginal CPU cost per step\n",
             "| Model | hw over cm steady | hw over cm recompute | hw over cm step0 | cm over cd steady | cm over cd recompute |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['hw_over_cm_steady_us']} | {r['hw_over_cm_recompute_us']} | "
                     f"{r['hw_over_cm_step0_us']} | {r['cm_over_cd_steady_us']} | {r['cm_over_cd_recompute_us']} |")
    lines += ["\n## First-step GPU wait (hw minus cd, per step)\n",
              "| Model | step0 GPU hw-cd | step0 GPU hw-official | steps 0..5 GPU hw-cd | max CPU first 6 hw | max CPU first 6 cm |",
              "|---|---:|---:|---|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['gpu_step0_hw_minus_cd_us']} | {r['gpu_step0_hw_minus_official_us']} | "
                     f"{r['gpu_first6_hw_minus_cd_us']} | {r['cpu_max_first6_hw_us']} | {r['cpu_max_first6_cm_us']} |")
    lines += ["\n## Startup GPU wait attributable to the hardware model itself (hw minus cm)\n",
              "The calibration arm runs the identical sampling/agreement pipeline, so `hw - cm` is the",
              "part the hardware model adds. `cm - cd` is the shared pipeline's own startup cost.\n",
              "| Model | steps 0..5 GPU hw-cm | steps 0..5 GPU cm-cd |",
              "|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['gpu_first6_hw_minus_cm_us']} | {r['gpu_first6_cm_minus_cd_us']} |")
    md = "\n".join(lines) + "\n"
    print(md)
    (od / "coldstart_verify.json").write_text(json.dumps({"models": rows}, indent=1) + "\n", encoding="utf-8")
    if args.write_md:
        Path(args.write_md).write_text(md, encoding="utf-8")
    print("WROTE", od / "coldstart_verify.json")


if __name__ == "__main__":
    main()
