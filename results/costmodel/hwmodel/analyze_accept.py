#!/usr/bin/env python3
"""GOAL_HWMODEL2 acceptance analysis: 5 arms x (full sequence / drop-first-2) x overhead.

Reads per-model JSONs produced by bench_rt_accept_200step.py (5-arm).  Reports, per model and
geomean across models, the GPU-time ratios of the hardware model (runtime_auto) and the per-model
calibration (runtime_costmodel) against official / compiled_default / per-step oracle, in BOTH
calibers (whole 200-step sequence including startup, and dropping the first 2 steps).  Also reports
the selection CPU/GPU overhead and cross-rank consistency / selection-source confirmation.
"""
import argparse
import json
import math
import statistics
from pathlib import Path

ARMS = ["official", "compiled_default", "runtime_auto", "runtime_costmodel", "offline_oracle"]
LABEL = {"official": "official", "compiled_default": "cd", "runtime_auto": "hwmodel",
         "runtime_costmodel": "costmodel", "offline_oracle": "oracle"}
TOTAL = 200


def _geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def _step_medians(rounds, key):
    n = len(rounds)
    return [statistics.median(rounds[r][key][t] for r in range(n)) for t in range(TOTAL)]


def analyze_model(doc):
    arms = doc["arms"]
    present = [a for a in ARMS if a in arms]
    gpu = {a: _step_medians(arms[a]["rounds"], "gpu_us") for a in present}
    cpu = {a: _step_medians(arms[a]["rounds"], "cpu_max_us") for a in present}
    gsum = {a: statistics.median(r["gpu_sum_us"] for r in arms[a]["rounds"]) for a in present}
    # drop-first-2 caliber: sum of per-step medians from step 2 onward
    gsum_d2 = {a: sum(gpu[a][2:]) for a in present}
    gsum_full = {a: sum(gpu[a]) for a in present}
    out = {"model": doc["model"], "rounds": doc.get("rounds"), "arms": {}}
    for a in present:
        rounds = arms[a]["rounds"]
        consistent = sum(r.get("consistent_steps", 0) for r in rounds)
        checked = TOTAL * len(rounds)
        meta0 = rounds[0].get("steps_meta", [])
        srcs = {}
        for m in meta0:
            srcs[m.get("source", "?")] = srcs.get(m.get("source", "?"), 0) + 1
        out["arms"][a] = {
            "gpu_sum_full": round(gsum_full[a], 1),
            "gpu_sum_drop2": round(gsum_d2[a], 1),
            "gpu_sum_reported": round(gsum[a], 1),
            "cpu_us_per_step": round(sum(cpu[a]) / TOTAL, 2),
            "cpu_step0": round(cpu[a][0], 2),
            "consistent": f"{consistent}/{checked}",
            "sources": srcs,
        }
    # ratios (baseline / arm; >1 means arm faster)
    def ratio(base, arm, caliber):
        if base not in present or arm not in present:
            return None
        b = gsum_full[base] if caliber == "full" else gsum_d2[base]
        a = gsum_full[arm] if caliber == "full" else gsum_d2[arm]
        return round(b / a, 4) if a > 0 else None
    out["ratios"] = {}
    for caliber in ("full", "drop2"):
        out["ratios"][caliber] = {
            "hwmodel_vs_official": ratio("official", "runtime_auto", caliber),
            "hwmodel_vs_cd": ratio("compiled_default", "runtime_auto", caliber),
            "hwmodel_vs_oracle": ratio("offline_oracle", "runtime_auto", caliber),
            "costmodel_vs_official": ratio("official", "runtime_costmodel", caliber),
            "costmodel_vs_cd": ratio("compiled_default", "runtime_costmodel", caliber),
            "costmodel_vs_oracle": ratio("offline_oracle", "runtime_costmodel", caliber),
            "cd_vs_official": ratio("official", "compiled_default", caliber),
        }
    # selection CPU overhead of hwmodel vs cd baseline (per-step), steady vs recompute
    if "runtime_auto" in present and "compiled_default" in present:
        meta0 = arms["runtime_auto"]["rounds"][0].get("steps_meta", [])
        recomp = [t for t in range(1, TOTAL) if meta0[t].get("sample_step") != meta0[t - 1].get("sample_step")]
        steady = [t for t in range(1, TOTAL) if t not in recomp and t % 16 != 0]
        ca, cc = cpu["runtime_auto"], cpu["compiled_default"]
        out["sel_cpu_overhead"] = {
            "step0_us": round(ca[0] - cc[0], 2),
            "steady_med_us": round(statistics.median(ca[t] - cc[t] for t in steady), 2) if steady else None,
            "recompute_med_us": round(statistics.median(ca[t] - cc[t] for t in recomp), 2) if recomp else None,
            "mean_us": round(sum(ca[t] - cc[t] for t in range(TOTAL)) / TOTAL, 2),
        }
    out["micro"] = doc.get("micro_overhead", {})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--write-md", default="")
    args = ap.parse_args()
    od = Path(args.out_dir)
    docs = []
    for p in sorted(od.glob("*.json")):
        if p.name in ("summary.json",):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if "arms" in d and "model" in d:
            docs.append(d)
    if not docs:
        raise SystemExit(
            f"{od}: no per-step acceptance receipts found. They are not shipped (supervisor "
            "04:00 raw-data budget); summary_hwmodel2.json / .md are the shipped per-cell "
            "summaries and every documented number recomputes from them. Fetch the receipts "
            "from branch hwmodel to regenerate. Nothing was written.")
    results = [analyze_model(d) for d in docs]
    # geomean across models
    geo = {}
    for caliber in ("full", "drop2"):
        geo[caliber] = {}
        for k in results[0]["ratios"][caliber]:
            geo[caliber][k] = round(_geomean([r["ratios"][caliber][k] for r in results]), 4)
    summary = {"models": results, "geomean": geo}
    (od / "summary_hwmodel2.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    lines = ["# HWMODEL2 acceptance (5 arms; full sequence / drop-first-2)\n"]
    lines.append("Ratio = baseline/arm; >1 means the arm is faster. hwmodel=runtime_auto (no calibration, LOO params); costmodel=runtime_costmodel (per-model calibration).\n")
    for caliber, title in (("full", "Whole 200-step sequence (incl. startup)"), ("drop2", "Drop first 2 steps")):
        lines.append(f"\n## {title}\n")
        lines.append("| Model | hw vs official | hw vs cd | hw vs oracle | cm vs official | cm vs cd | cm vs oracle | cd vs official |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in results:
            x = r["ratios"][caliber]
            lines.append(f"| {r['model']} | {x['hwmodel_vs_official']} | {x['hwmodel_vs_cd']} | {x['hwmodel_vs_oracle']} | "
                         f"{x['costmodel_vs_official']} | {x['costmodel_vs_cd']} | {x['costmodel_vs_oracle']} | {x['cd_vs_official']} |")
        g = geo[caliber]
        lines.append(f"| **geomean** | **{g['hwmodel_vs_official']}** | **{g['hwmodel_vs_cd']}** | **{g['hwmodel_vs_oracle']}** | "
                     f"**{g['costmodel_vs_official']}** | **{g['costmodel_vs_cd']}** | **{g['costmodel_vs_oracle']}** | **{g['cd_vs_official']}** |")
    lines.append("\n## Selection overhead & consistency\n")
    lines.append("| Model | hw CPU µs/step | step0 µs | steady µs | recompute µs | hw consistent | hw sources | cm consistent |")
    lines.append("|---|---:|---:|---:|---:|---|---|---|")
    for r in results:
        ov = r.get("sel_cpu_overhead", {})
        hw = r["arms"].get("runtime_auto", {})
        cm = r["arms"].get("runtime_costmodel", {})
        lines.append(f"| {r['model']} | {hw.get('cpu_us_per_step')} | {ov.get('step0_us')} | {ov.get('steady_med_us')} | "
                     f"{ov.get('recompute_med_us')} | {hw.get('consistent')} | {hw.get('sources')} | {cm.get('consistent')} |")
    md = "\n".join(lines) + "\n"
    print(md)
    if args.write_md:
        Path(args.write_md).write_text(md, encoding="utf-8")
    print("WROTE", od / "summary_hwmodel2.json")


if __name__ == "__main__":
    main()
