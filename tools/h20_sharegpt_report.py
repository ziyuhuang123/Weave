#!/usr/bin/env python3
"""Regenerate H20_RESULT.md from the single-run 30-cell ShareGPT measurement.

Every number in the report is computed here from
results/h20_ep8_sharegpt/sharegpt_30cell.json -- nothing is typed in by hand.

    python3 tools/h20_sharegpt_report.py            # rewrite H20_RESULT.md
    python3 tools/h20_sharegpt_report.py --stdout   # print it instead

The shipped receipt is a size-budgeted projection of the raw one (it says so in
`shipped_projection`): per-arm environments are stored as a token legend and
per-arm cosines as a per-cell mode plus exceptions. `load()` expands those back
into the raw schema, so this tool renders the same report from the shipped
projection and from the full receipt kept on the calibration branch.
"""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["qwen3.5-35b", "qwen3.5-122b", "qwen3.5-397b", "dskv4-flash", "minimax-m3", "qwen3.8-2.4t"]
S_LIST = [16, 128, 1024, 8192, 16384]
ARMS = [("default", "weave_default_us", "speedup_default"),
        ("costmodel", "weave_costmodel_us", "speedup_costmodel"),
        ("best", "weave_best_us", "speedup_best")]


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def expand_projection(d):
    """Undo the shipped projection; a full raw receipt passes through unchanged."""
    if "env_legend" not in d:
        return d
    tokens = d["env_tokens"]
    env_of = {int(i): ";".join(tokens[t] for t in tl) for i, tl in d["env_legend"].items()}
    base = {nm: env_of[i] for nm, i in d["arm_env_base"].items()}
    out = {k: v for k, v in d.items()
           if k not in ("env_tokens", "env_legend", "arm_env_base", "arm_pools")}
    cells = {}
    for key, cell in d["cells"].items():
        c = dict(cell)
        pool = d["arm_pools"][c.pop("arm_pool")]
        env = dict(base)
        env.update({nm: env_of[i] for nm, i in c.pop("arm_env").items()})
        # measurement order is positional: failed_arms[].arm_idx indexes into it
        c["arm_env"] = {nm: env[nm] for nm in pool}
        mode = c.pop("cos_mode")
        other = c.pop("cos_other", {})
        c["all_cos"] = {a: other.get(a, mode) for a in pool}
        c["commit"] = d["commit"]
        c["data_sha256"] = d["measurement"]["routing_sha256"]
        c["hw_id"] = d["hw_id"]
        c["device"] = d["device"]
        cells[key] = c
    out["cells"] = cells
    return out


def load(path):
    d = expand_projection(json.loads(Path(path).read_text(encoding="utf-8")))
    cells = d["cells"]
    missing = [f"{m}__S{s}" for m in MODELS for s in S_LIST if f"{m}__S{s}" not in cells]
    if missing:
        raise SystemExit(f"missing cells: {missing}")
    for k, v in cells.items():
        for _, us_key, sp_key in ARMS:
            recomputed = v["baseline_us"] / v[us_key]
            if abs(recomputed - v[sp_key]) > 5e-4:
                raise SystemExit(f"{k}: stored {sp_key}={v[sp_key]} != baseline/us={recomputed:.4f}")
    return d


def ordered(cells):
    return [cells[f"{m}__S{s}"] for m in MODELS for s in S_LIST]


def render(d):
    cells = d["cells"]
    rows = ordered(cells)
    m = d["measurement"]
    L = []
    A = L.append
    A("# H20 (8x, EP8) - 30-cell token-level ShareGPT, one commit, one run")
    A("")
    A(f"- commit: **`{d['commit']}`**")
    if d.get("code_built_from"):
        A(f"- kernel/python code built from: **`{d['code_built_from']}`** (byte-identical; see provenance below)")
    A(f"- measured: **{d['first_cell_completed_utc']} .. {d['last_cell_completed_utc']}** (UTC, first/last cell completion), file written {d['date_utc']}")
    A(f"- device: **{d['device']}** ({m['gpu_name']}), {m['world']} GPUs, EP{m['ep']}, {m['mma']}")
    A(f"- build: {m['build']}")
    A(f"- extension sha256: `{m['so_sha256']}`")
    A(f"- toolchain: torch {m['torch']}, CUDA {m['cuda']}, {m['nvcc']}")
    A(f"- routing: {m['routing']} (sha256 `{m['routing_sha256']}`), buffer S={m['buffer_s']}, seed {m['seed']}")
    A(f"- timing: {m['ordering']}; {m['statistic']}; {m['iters']}; {m['rounds']} rounds")
    A(f"- code edited during the run: **{m['code_edited_during_run']}**")
    A("")
    A("## Baseline definition")
    A("")
    A(d["baseline_definition"])
    A("")
    if d.get("provenance_note"):
        A("## Provenance")
        A("")
        A(d["provenance_note"])
        A("")
    if d.get("campaign_note"):
        A(d["campaign_note"])
        A("")
    if d.get("shipped_projection"):
        A("## Shipped projection")
        A("")
        A(d["shipped_projection"])
        A("")
    A("## Arms")
    A("")
    for k, v in d["arms"].items():
        A(f"- **{k}**: {v}")
    A("")
    A("`best` is the fastest arm of the search pool actually measured in that cell's own")
    A("palindromic set (the pool per cell is recorded in `cells[].arm_env`), so every ratio")
    A("below is a same-run ratio against the baseline arm measured on the same 8 GPUs.")
    A("")
    A("## 30 cells")
    A("")
    A("| model | S | baseline us | default us | costmodel us | best us | x default | x costmodel | x best | % of bound | best arm |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for v in rows:
        A(f"| {v['model']} | {v['S']} | {v['baseline_us']:.1f} | {v['weave_default_us']:.1f} | "
          f"{v['weave_costmodel_us']:.1f} | {v['weave_best_us']:.1f} | {v['speedup_default']:.3f} | "
          f"{v['speedup_costmodel']:.3f} | **{v['speedup_best']:.3f}** | {v['pct_bound_dedup_best']:.1f}% | "
          f"{v['weave_best_variant']} |")
    A("")
    A("`% of bound` = dedup-aware roofline bound / measured best time (`bound_dedup_us`,")
    A(f"resource `{rows[0]['bound_dedup_res']}` etc. per cell in the JSON).")
    A("")
    A("## Summary (n=30)")
    A("")
    A("| arm | geomean | min | max | cells <1.05x | cells slower than baseline |")
    A("|---|---:|---:|---:|---:|---:|")
    for name, _, sp in ARMS:
        xs = [v[sp] for v in rows]
        A(f"| {name} | **{geomean(xs):.4f}** | {min(xs):.4f} | {max(xs):.4f} | "
          f"{sum(1 for x in xs if x < 1.05)} | {sum(1 for x in xs if x < 1.0)} |")
    A("")
    A("## Per model (a total geomean can hide a whole shape class losing)")
    A("")
    A("| model | arm | geomean | min | max | wins >=1.05x | not slower | slower |")
    A("|---|---|---:|---:|---:|---:|---:|---:|")
    for mo in MODELS:
        sub = [v for v in rows if v["model"] == mo]
        for name, _, sp in ARMS:
            xs = [v[sp] for v in sub]
            A(f"| {mo} | {name} | {geomean(xs):.4f} | {min(xs):.4f} | {max(xs):.4f} | "
              f"{sum(1 for x in xs if x >= 1.05)}/5 | {sum(1 for x in xs if x >= 1.0)}/5 | "
              f"{sum(1 for x in xs if x < 1.0)}/5 |")
    A("")
    A("## Cells below the 1.05x goal (best arm)")
    A("")
    weak = [v for v in rows if v["speedup_best"] < 1.05]
    if weak:
        A("| cell | x best | baseline us | needed <= | short by | % of bound |")
        A("|---|---:|---:|---:|---:|---:|")
        for v in weak:
            need = v["baseline_us"] / 1.05
            A(f"| {v['model']} S={v['S']} | {v['speedup_best']:.4f} | {v['baseline_us']:.1f} | "
              f"{need:.1f} | {v['weave_best_us'] - need:.1f} us | {v['pct_bound_dedup_best']:.1f}% |")
    else:
        A("None.")
    A("")
    A("## Cells where default or costmodel is slower than the baseline")
    A("")
    slow = [v for v in rows if v["speedup_default"] < 1.0 or v["speedup_costmodel"] < 1.0]
    if slow:
        A("| cell | x default | x costmodel | x best | costmodel picked |")
        A("|---|---:|---:|---:|---|")
        for v in slow:
            A(f"| {v['model']} S={v['S']} | {v['speedup_default']:.4f} | {v['speedup_costmodel']:.4f} | "
              f"{v['speedup_best']:.4f} | {v['weave_costmodel_variant']} |")
        A("")
        A("These are reported as measured; no cell was re-measured to pick a nicer number.")
    else:
        A("None: both default and costmodel are >= 1.0x in all 30 cells.")
    A("")
    A("## Correctness")
    A("")
    cos_all = [v["cos_min"] for v in rows]
    fails = [(v, v["failed_arms"]) for v in rows if v["failed_arms"]]
    A(f"- minimum cosine over every measured arm and cell: **{min(cos_all):.6f}** (goal >0.99)")
    A(f"- arms excluded for correctness/device errors: **{sum(len(v['failed_arms']) for v in rows)}**")
    if fails:
        A("")
        A("| cell | excluded arm | reason |")
        A("|---|---|---|")
        for c, f in fails:
            names, seen = [], {}
            for nm, env in c["arm_env"].items():
                if env not in seen:
                    seen[env] = len(seen)
                names.append((nm, seen[env]))
            idx2name = {}
            for nm, i in names:
                idx2name.setdefault(i, nm)
            for fa in f:
                why = "illegal config for this shape (host legality assertion)" if "Assertion error" in str(fa["error"]) else str(fa["error"])
                A(f"| {c['cell']} | {idx2name.get(fa['arm_idx'], fa['arm_idx'])} | {why} |")
        A("")
        A("These arms never produced a valid output, so they are excluded from timing and from")
        A("`best`; they are listed here rather than silently dropped.")
    A("")
    A("## Interference audit (whole-cell retests)")
    A("")
    A(d["interference_policy"])
    A("")
    retested = [v for v in rows if len(v["attempts"]) > 1]
    dirty = [v for v in rows if v["interference"]]
    A(f"- cells measured more than once: **{len(retested)}**; cells still flagged after the best "
      f"of 3 attempts: **{len(dirty)}**")
    if retested:
        A("")
        A("| cell | attempts | kept attempt | baseline spread | reason |")
        A("|---|---:|---:|---:|---|")
        for v in retested:
            kept = min(v["attempts"], key=lambda a: (len(a["reasons"]), a["baseline_spread"]))
            A(f"| {v['cell']} | {len(v['attempts'])} | {kept['attempt']} | {kept['baseline_spread']:.3f} | "
              f"{'; '.join(kept['reasons']) or 'clean'} |")
    if dirty:
        A("")
        A("Cells whose kept attempt still shows interference (numbers below are kept as measured):")
        for v in dirty:
            A(f"- {v['cell']}: {v['retest_reason']}")
    A("")
    A("## Cost-model acceptance is a separate measurement")
    A("")
    A("The 30 cells above are real token-level ShareGPT traffic. The cost-model acceptance bars")
    A("(geomean vs compiled_default, max regret) are judged on the held-out set")
    A("S in {2048, 6144, 12288} x routing in {zipf:0.7, zipf:1.2, zipf:2.0}, which never appears")
    A("in calibration. Those numbers are NOT recomputed here; they live in")
    A("`results/costmodel/h20_ep8/val_holdout_*_ep8.json` (holdout),")
    A("`results/costmodel/h20_ep8/val_*_ep8.json` (24-cell reference, reported separately)")
    A("and `results/h20_ep8_sharegpt/validation_summaries.txt`, with the calibration point kinds")
    A("listed there. Every number in THIS file comes from sharegpt_30cell.json alone.")
    A("")
    A("## Reproduce")
    A("")
    A("```")
    A("python3 tools/h20_sharegpt_report.py --stdout")
    A("```")
    A("")
    A("The report is a pure function of `results/h20_ep8_sharegpt/sharegpt_30cell.json`;")
    A("the loader also re-derives every speedup from `baseline_us / arm_us` and fails if a")
    A("stored ratio disagrees, so the table cannot drift from the raw times.")
    A("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(ROOT / "results" / "h20_ep8_sharegpt" / "sharegpt_30cell.json"))
    ap.add_argument("--out", default=str(ROOT / "H20_RESULT.md"))
    ap.add_argument("--stdout", action="store_true")
    a = ap.parse_args()
    text = render(load(a.json))
    if a.stdout:
        print(text)
    else:
        Path(a.out).write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {a.out} ({len(text)} chars)")


if __name__ == "__main__":
    main()
