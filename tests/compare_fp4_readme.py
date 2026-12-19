"""Compare the B300 EP4 nvfp4 cost-model picks against the README's B300 nvfp4 numbers.

The two columns are NOT the same measurement setup, and the table says so on every row:
  README (results/bound_utilization_90cells_3hw.json, hardware.SM103)
      ep=8, world=8, compute_dtype = NVFP4 x NVFP4,
      bound_source = scripts/weave_bound.py on ShareGPT S262144 routing sliced to [:S],
      latency_us.Weave = ours_nvfp4_geo_table_us.
  This run (results/costmodel/b300_ep4_fp4/val_*_fp4_ep4.json)
      ep=4, synthetic routings (uniform/skew/zipf:1.0/zipf:1.5/concentrated/spread),
      latency = the median of the arm the cost model selected.
EP8 -> EP4 doubles the rows each rank must process at the same global S, so this run is
expected to be slower; the ratio is a setup difference, not a speedup claim.

Usage: python tests/compare_fp4_readme.py <results_dir> <out_md> <out_json>
       python tests/compare_fp4_readme.py --selftest
"""
import json
import math
import pathlib
import sys

NAME_MAP = {"qwen3.8-2.4t": "Qwen3.8-2.4T", "qwen3.5-397b": "Qwen3.5-397B",
            "qwen3.5-122b": "Qwen3.5-122B", "qwen3.5-35b": "Qwen3.5-35B",
            "minimax-m3": "MiniMax-M3", "dskv4-flash": "DSKv4-Flash"}
MODELS = list(NAME_MAP)


def reference_rows(doc):
    """(model, S) -> README nvfp4 reference cell, SM103 only."""
    out = {}
    for c in doc.get("cells", []):
        if c.get("hardware") != "SM103":
            continue
        w = (c.get("latency_us") or {}).get("Weave")
        if w is None:
            continue
        out[(c["model"], int(c["S"]))] = dict(
            weave_us=float(w), S=int(c["S"]),
            E=c["E"], K=c["K"], H=c["H"], I=c["I"],
            megamoe_us=(c.get("latency_us") or {}).get("DeepGEMM-MegaMoE"))
    return out


def build(results_dir, ref_doc):
    ref = reference_rows(ref_doc)
    hw = ref_doc["hardware"]["SM103"]
    rows, per_model = [], {}
    for model in MODELS:
        pretty = NAME_MAP[model]
        vf = None
        for suffix in ("fp4", "fp4xfp4"):
            p = pathlib.Path(results_dir) / f"val_{model}_{suffix}_ep4.json"
            if p.is_file():
                vf = p
                break
        if vf is None:
            continue
        val = json.loads(vf.read_text(encoding="utf-8"))
        ratios = []
        for c in val.get("cells", []):
            key = (pretty, int(c["S"]))
            if key not in ref:
                continue
            r = ref[key]
            mu = (c.get("model") or {}).get("us")
            if mu is None:
                continue
            ratio = mu / r["weave_us"]
            ratios.append(ratio)
            rows.append(dict(
                model=model, readme_model=pretty, S=int(c["S"]), routing=c["routing"],
                pick=(c.get("model") or {}).get("pick"),
                ep4_selected_us=round(float(mu), 3), readme_ep8_weave_us=r["weave_us"],
                ratio_ep4_over_ep8=round(ratio, 4),
                readme_megamoe_us=r["megamoe_us"],
                ep4_rows_per_rank_balanced=int(c["S"]) * r["K"] // 4,
                ep8_rows_per_rank_balanced=int(c["S"]) * r["K"] // 8,
                ep4_bottleneck_rows=max((c.get("routing_stats") or {}).get("rank_rows") or [0]),
                source_file=vf.name))
        if ratios:
            per_model[model] = dict(
                n=len(ratios), geomean_ratio=math.exp(sum(math.log(x) for x in ratios) / len(ratios)),
                min_ratio=min(ratios), max_ratio=max(ratios))
    meta = dict(
        readme_ep=hw["ep"], readme_world=hw["world"], readme_compute_dtype=hw["compute_dtype"],
        readme_bound_source=hw["bound_source"], readme_label=hw["label"],
        this_ep=4, this_routings="uniform,skew,zipf:1.0,zipf:1.5,concentrated,spread",
        caveat="EP8->EP4 doubles per-rank rows at the same global S; README uses ShareGPT "
               "routing, this run uses synthetic routings. The ratio is a setup difference, "
               "not a same-setup speedup.")
    return dict(meta=meta, per_model=per_model, rows=rows)


def render(doc):
    m = doc["meta"]
    out = ["# B300 nvfp4: cost-model selection (EP4) vs README (EP8)", "",
           f"- README column: `{m['readme_label']}`, **ep={m['readme_ep']} / world={m['readme_world']}**, "
           f"`{m['readme_compute_dtype']}`, {m['readme_bound_source']}.",
           f"- This run: **ep={m['this_ep']}**, synthetic routings `{m['this_routings']}`, "
           "latency = median of the arm the cost model selected.",
           f"- **{m['caveat']}**", "",
           "| model | S | routing | pick | EP4 selected us | README EP8 Weave us | ratio | "
           "EP4 rows/rank (balanced) | EP8 rows/rank (balanced) | EP4 bottleneck rows |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in doc["rows"]:
        out.append(f"| {r['model']} | {r['S']} | {r['routing']} | {r['pick']} | "
                   f"{r['ep4_selected_us']:.3f} | {r['readme_ep8_weave_us']:.3f} | "
                   f"{r['ratio_ep4_over_ep8']:.3f} | {r['ep4_rows_per_rank_balanced']} | "
                   f"{r['ep8_rows_per_rank_balanced']} | {r['ep4_bottleneck_rows']} |")
    out += ["", "## Per-model summary", "",
            "| model | n cells | geomean ratio | min | max |", "|---|---|---|---|---|"]
    for k, v in doc["per_model"].items():
        out.append(f"| {k} | {v['n']} | {v['geomean_ratio']:.3f} | {v['min_ratio']:.3f} | "
                   f"{v['max_ratio']:.3f} |")
    out.append("")
    return "\n".join(out)


def selftest():
    ref = {"hardware": {"SM103": dict(ep=8, world=8, label="SM103 (148-SM)",
                                      compute_dtype="NVFP4 x NVFP4", bound_source="synthetic")},
           "cells": [dict(hardware="SM103", model="MiniMax-M3", S=1024, E=128, K=4, H=6144, I=3072,
                          latency_us={"Weave": 100.0, "DeepGEMM-MegaMoE": 150.0}),
                     dict(hardware="H20", model="MiniMax-M3", S=1024, E=128, K=4, H=6144, I=3072,
                          latency_us={"Weave": 999.0})]}
    val = {"cells": [dict(S=1024, routing="uniform", model=dict(pick="bm128", us=200.0),
                          routing_stats=dict(rank_rows=[1024, 1024, 1024, 1024])),
                     dict(S=16, routing="uniform", model=dict(pick="bm16", us=50.0),
                          routing_stats=dict(rank_rows=[16, 16, 16, 16]))]}
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "val_minimax-m3_fp4_ep4.json"
        p.write_text(json.dumps(val), encoding="utf-8")
        doc = build(d, ref)
    assert len(doc["rows"]) == 1, doc["rows"]          # S=16 has no README row
    r = doc["rows"][0]
    assert r["ratio_ep4_over_ep8"] == 2.0, r
    assert r["ep4_rows_per_rank_balanced"] == 1024 and r["ep8_rows_per_rank_balanced"] == 512, r
    assert doc["per_model"]["minimax-m3"]["geomean_ratio"] == 2.0
    assert "ep=8" in render(doc) and "not a same-setup speedup" in render(doc)
    print("[selftest] compare_fp4_readme OK")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        selftest()
        return
    res = pathlib.Path(sys.argv[1])
    out_md = pathlib.Path(sys.argv[2])
    out_json = pathlib.Path(sys.argv[3])
    ref_doc = json.loads((pathlib.Path(__file__).resolve().parent.parent
                          / "results" / "bound_utilization_90cells_3hw.json").read_text(encoding="utf-8"))
    doc = build(res, ref_doc)
    out_md.write_text(render(doc), encoding="utf-8")
    out_json.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"WROTE {out_md} ({len(doc['rows'])} rows) and {out_json}")
    for k, v in doc["per_model"].items():
        print(f"  {k:16s} n={v['n']:3d} geomean={v['geomean_ratio']:.3f} "
              f"min={v['min_ratio']:.3f} max={v['max_ratio']:.3f}")


if __name__ == "__main__":
    main()
