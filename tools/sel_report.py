#!/usr/bin/env python3
"""Per-cell selection report: selected / oracle / gap, prediction error, rank correlation, CPU cost.

Drives the *real* default-entry selection code (no environment variable is set): the plan is
resolved by ``planload.hwmodel_plan`` exactly as ``RuntimeSelector`` resolves it, and the pick
comes from ``measured.no_sample`` / ``measured.select`` / ``periodic._select_vec`` -- the same
three functions the periodic engine calls.  Nothing here re-implements the selection rule.

Two picks are reported per cell because the runtime takes both in its lifetime:
  nosample  the first steps, before any routing sample exists (decode contract, zero collective)
  sampled   a steady step whose sample is this cell's own routing vector (scale 1.0)

``oracle`` is the fastest measured arm of the cell, ``gap`` = picked_us / oracle_us - 1.
Prediction error is against the *measured* time of the picked arm.  Rank correlation is
Spearman over the candidate set, predicted order vs measured order, for whichever model
produced the pick (hardware formula, or the measured table's distance-weighted scores).

CPU cost is measured on the same calls, per step, with the plan already loaded (the runtime
loads it once per buffer/mma_type, not per step).

    python tools/sel_report.py --l0 work/hw__...ep2.json \
        --doc weave_moe/mega/profiles/hwmodel__...ep2__fp8xfp4__v2.json \
        --sweep work/sweep_q38_all.json --json work/report_q38.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import threading
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def stub_buffer(E, K, H, I, world, kb):
    return types.SimpleNamespace(
        num_experts=E, num_topk=K, hidden=H, intermediate_hidden=I,
        num_shared_experts=0, kernel_base=kb, upstream_v2_base=(kb == "v2_sgl"),
        group=types.SimpleNamespace(size=lambda: world))


def spearman(pred, meas):
    from scipy.stats import spearmanr
    if len(pred) < 3:
        return None
    r = spearmanr(pred, meas).statistic
    return None if r != r else float(r)


def hw_predictions(loaded, vec, E, W, bms):
    """Per-candidate whole-op prediction (max over ranks) of the hardware formula."""
    from weave_moe.mega import costmodel as cm
    from weave_moe.mega import hwmodel as hm
    hwm = loaded.hwmodel
    epr = E // W
    hist = [int(x) for x in vec[:E]]
    feats = cm.features_from_hists([hist[d * epr:(d + 1) * epr] for d in range(W)], bms)
    for d, f in enumerate(feats):
        f["r_in"] = int(vec[E + d])
        f["u_in"] = int(vec[E + W + d])
    return {v.name: hm.predict_features(v, feats, hwm["dims"], hwm["hp"], hwm["hw"])
            for v in hwm["variants"]}


def measured_scores(loaded, vec, E, W, tokens):
    """The measured table's own distance-weighted score per eligible candidate."""
    from weave_moe.mega import measured as ms
    tab = ms.table_for(loaded)
    if tab is None:
        return {}
    pol = tab.policy
    f = ms.routing_summary(vec, E, W)
    order = sorted((ms._distance(f, tokens, p, pol), i) for i, p in enumerate(tab.points))
    if not order or order[0][0] > pol["dmax"]:
        return {}
    eligible = {v for v, u in enumerate(tab.points[order[0][1]][3]) if u is not None}
    acc = {}
    for d, i in order[:int(pol["k"])]:
        w = math.exp(-(d / pol["bw"]) ** 2)
        for v, u in enumerate(tab.points[i][3]):
            if u is not None and v in eligible:
                a = acc.setdefault(v, [0.0, 0.0])
                a[0] += w * u
                a[1] += w
    return {tab.names[v]: a[0] / a[1] for v, a in acc.items() if a[1] > 0}


def pick(loaded, vec, E, W, S, mode, K=1):
    from weave_moe.mega import measured as ms
    from weave_moe.mega import periodic as pe
    if mode == "nosample":
        # The decode contract itself: measured table first, then the engine's synthetic
        # (balanced or sample-scaled) routing through the formula, then compiled_default.
        cfg, src, name, pred, _age, _s = pe.PeriodicEngine._synthetic(
            None, loaded, int(S), E, K, W, 0)
        return src, name, pred
    m = ms.select(loaded, vec, E, W, float(S), 0, scale=1.0)
    if m is not None:
        cfg, name, pred = ms.unwrap(m)
        return ("measured" if cfg is not None else "measured_default"), name, pred
    idx, pred, name = pe._select_vec(loaded, vec, E, W, float(S), 0)
    src = "hwmodel" if getattr(loaded, "hwmodel", None) is not None else "costmodel"
    return src, name, pred


def cpu_us(fn, repeats):
    fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    return dict(median=ts[len(ts) // 2], p90=ts[int(0.9 * (len(ts) - 1))], max=ts[-1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--l0", required=True)
    ap.add_argument("--doc", required=True)
    ap.add_argument("--sweep", nargs="+", required=True)
    ap.add_argument("--measured-dir", default="", help="extra measured-table directory")
    ap.add_argument("--cpu-repeats", type=int, default=200)
    ap.add_argument("--routings", default="",
                    help="comma-separated routing labels to report (default: all). Use this "
                         "to report only the held-out token group.")
    ap.add_argument("--json", default="")
    ap.add_argument("--md", default="")
    args = ap.parse_args(argv)

    from weave_moe.mega import costmodel as cm
    from weave_moe.mega import hwmodel as hm
    from weave_moe.mega import measured as ms
    from weave_moe.mega.config import WeaveConfig, get_startup_env

    if args.measured_dir:
        ms.set_search_dirs((args.measured_dir,))
    env = get_startup_env()
    lock = threading.Lock()
    cache = {}
    rows = []
    for sp in args.sweep:
        sw = json.loads(Path(sp).read_text(encoding="utf-8"))
        d = sw["dims"]
        E, K, H, I = int(d["E"]), int(d["K"]), int(d["H"]), int(d["I"])
        W = int(sw["world"])
        mma, kb = sw["mma_type"], sw.get("kernel_base", "v1")
        hw = cm.load_hw_profile(Path(args.l0))
        buf = stub_buffer(E, K, H, I, W, kb)
        doc = json.loads(Path(args.doc).read_text(encoding="utf-8"))
        hp = hm.HwParams.from_dict(doc)
        dims = dict(E=E, K=K, H=H, I=I, shared=0, mma_type=mma, ep=W, kernel_base=kb)
        variants = hm.filter_legal_variants(hm.variants_from_doc(doc), dims, hw.family)
        cfgs = {v.name: WeaveConfig.from_env(dict(v.env)) for v in variants}
        loaded = types.SimpleNamespace(
            profile=cm.OpProfile(hw.hw_id, dims, {}, variants, {}),
            variant_configs=cfgs, variant_list=tuple(cfgs[v.name] for v in variants),
            hwmodel=dict(hp=hp, hw=hw, variants=variants, dims=dims,
                         guard_residual=float(doc.get("guard_residual", 0.0)), table=None),
            path_str=str(Path(args.doc)))
        bms = hm._distinct_bms(variants)
        only = frozenset(x.strip() for x in args.routings.split(",") if x.strip())
        for c in sw["cells"]:
            if "us" not in c or "vec" not in c:
                continue
            if only and c.get("rt") not in only:
                continue
            S = int(c["S"])
            us = {n: float(t) for n, t in c["us"].items() if t is not None}
            oracle_name = min(us, key=us.get)
            oracle = us[oracle_name]
            vec = c["vec"]
            # The runtime hands the selector an int32 CPU tensor (the all-reduced slice, or
            # _scaled_vec's tensor). Passing a list would make every call build a tensor and
            # measure ~36 us instead of the ~8 us the real path costs.
            import torch
            tvec = torch.tensor(vec, dtype=torch.int32)
            row = dict(model=sw["model"], S=S, rt=c["rt"], n_arms=len(us),
                       oracle=oracle_name, oracle_us=oracle,
                       default_us=us.get("compiled_default"))
            if row["default_us"] is not None:
                row["default_gap"] = row["default_us"] / oracle - 1.0
            preds = hw_predictions(loaded, vec, E, W, bms)
            common = [n for n in preds if n in us]
            row["hw_spearman"] = spearman([preds[n] for n in common], [us[n] for n in common])
            row["hw_median_abs_rel"] = (statistics.median(
                abs(preds[n] - us[n]) / us[n] for n in common) if common else None)
            for mode in ("nosample", "sampled"):
                src, name, pred = pick(loaded, tvec, E, W, S, mode, K=K)
                got = us.get(name) if name else us.get("compiled_default")
                row[f"{mode}_source"] = src
                row[f"{mode}_pick"] = name or "compiled_default"
                row[f"{mode}_us"] = got
                row[f"{mode}_gap"] = (got / oracle - 1.0) if got else None
                row[f"{mode}_pred_us"] = pred
                row[f"{mode}_pred_err"] = (abs(pred - got) / got) if (pred and got) else None
                if mode == "sampled":
                    sc = measured_scores(loaded, tvec, E, W, float(S))
                    cmn = [n for n in sc if n in us]
                    row["mt_spearman"] = spearman([sc[n] for n in cmn], [us[n] for n in cmn])
                    row["mt_median_abs_rel"] = (statistics.median(
                        abs(sc[n] - us[n]) / us[n] for n in cmn) if cmn else None)
                    row["cpu_sampled_us"] = cpu_us(
                        lambda: pick(loaded, tvec, E, W, S, "sampled", K=K), args.cpu_repeats)
                    row["cpu_sampled_median"] = row["cpu_sampled_us"]["median"]
                else:
                    row["cpu_nosample_us"] = cpu_us(
                        lambda: pick(loaded, tvec, E, W, S, "nosample", K=K), args.cpu_repeats)
                    row["cpu_nosample_median"] = row["cpu_nosample_us"]["median"]
            rows.append(row)

    def agg(key):
        v = [r[key] for r in rows if r.get(key) is not None]
        return dict(n=len(v), median=statistics.median(v) if v else None,
                    max=max(v) if v else None,
                    geomean=(math.exp(statistics.mean(math.log(1.0 + x) for x in v)) - 1.0)
                    if v else None)

    summary = dict(
        n_cells=len(rows),
        nosample_gap=agg("nosample_gap"), sampled_gap=agg("sampled_gap"),
        default_gap=agg("default_gap"),
        nosample_over_2pct=sum(1 for r in rows if (r.get("nosample_gap") or 0) > 0.02),
        sampled_over_2pct=sum(1 for r in rows if (r.get("sampled_gap") or 0) > 0.02),
        hw_median_abs_rel=agg("hw_median_abs_rel"), mt_median_abs_rel=agg("mt_median_abs_rel"),
        hw_spearman=agg("hw_spearman"), mt_spearman=agg("mt_spearman"),
        cpu_nosample_us=agg("cpu_nosample_median"),
        cpu_sampled_us=agg("cpu_sampled_median"),
        cpu_nosample_max=max((r["cpu_nosample_us"]["max"] for r in rows
                              if r.get("cpu_nosample_us")), default=None),
        cpu_sampled_max=max((r["cpu_sampled_us"]["max"] for r in rows
                             if r.get("cpu_sampled_us")), default=None))
    out = dict(summary=summary, cells=rows)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    lines = ["| model | S | rt | arms | oracle | oracle us | nosample pick | gap | sampled pick | gap | hw rho | mt rho | cpu ns us | cpu s us |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda x, p=2: ("n/a" if x is None else f"{x:.{p}f}")
        pc = lambda x: ("n/a" if x is None else f"{100*x:+.2f}%")
        lines.append(
            f"| {r['model']} | {r['S']} | {r['rt']} | {r['n_arms']} | {r['oracle']} | "
            f"{f(r['oracle_us'])} | {r['nosample_pick']} | {pc(r['nosample_gap'])} | "
            f"{r['sampled_pick']} | {pc(r['sampled_gap'])} | {f(r['hw_spearman'],3)} | "
            f"{f(r['mt_spearman'],3)} | {f(r.get('cpu_nosample_us',{}).get('median'))} | "
            f"{f(r.get('cpu_sampled_us',{}).get('median'))} |")
    text = "\n".join(lines) + "\n\n" + json.dumps(summary, indent=1) + "\n"
    if args.md:
        Path(args.md).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
