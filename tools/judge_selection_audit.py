#!/usr/bin/env python3
"""Audit the runtime selector against JUDGE-measured candidate times.

The judge screens the weave arm's candidates itself (`judge_moe.py::candidates`, a port of
moe2e) and records every candidate's time on the tuning windows in `weave_screen`. That is a
judge-measured oracle over the judge's candidate set. This tool asks the *shipped* selector
what it would pick on those same windows, restricted to the same candidate set, and reports

    regret = judge_time(picked) / min(judge_time over the set) - 1

so both sides of the ratio come from the judge's own output file. The selector is driven
through the real default-entry functions with no WEAVE_* variable set; the routing vector is
rebuilt from the judge's route file at the judge's window offsets.

It also reports the unrestricted pick (the full deploy-doc candidate set, which is a superset
of the judge's) so the reader can see when the entry chooses a combo the judge does not
enumerate.

    python tools/judge_selection_audit.py --judge-dir ./judge \
        --jsonl work/judge_decode.jsonl --out work/judge_audit.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))


def load_route(judge_dir: Path, stem: str):
    import torch
    rd = judge_dir / "routes"
    for name in (f"{stem}_S262144.pt", f"{stem}_S262144_generated.pt"):
        p = rd / name
        if p.is_file():
            return torch.load(p, map_location="cpu", weights_only=False), name
    raise SystemExit(f"no route file for {stem} in {rd}")


def plan_for(hw_id, E, K, H, I, mma, kb, names, l0_path, doc_path):
    """A loaded plan whose candidate set is exactly `names` (the judge's enumeration)."""
    from weave_moe.mega import costmodel as cm
    from weave_moe.mega import hwmodel as hm
    from weave_moe.mega.config import WeaveConfig
    hw = cm.load_hw_profile(Path(l0_path))
    doc = json.loads(Path(doc_path).read_text(encoding="utf-8"))
    dims = dict(E=E, K=K, H=H, I=I, shared=0, mma_type=mma, ep=2, kernel_base=kb)
    allv = hm.filter_legal_variants(hm.variants_from_doc(doc), dims, hw.family)
    by_name = {v.name: v for v in allv}
    variants = [by_name[n] for n in names if n in by_name]
    cfgs = {v.name: WeaveConfig.from_env(dict(v.env)) for v in variants}
    return types.SimpleNamespace(
        profile=cm.OpProfile(hw.hw_id, dims, {}, variants, {}),
        variant_configs=cfgs, variant_list=tuple(cfgs[v.name] for v in variants),
        hwmodel=dict(hp=hm.HwParams.from_dict(doc), hw=hw, variants=variants, dims=dims,
                     guard_residual=float(doc.get("guard_residual", 0.0)), table=None),
        path_str=str(doc_path)), variants, dims


def restrict_table(loaded, names, measured_dir):
    """Attach a measured table holding only `names`, so the pick is judge-enumerable.

    The shipped table covers a superset of the judge's candidates; without this the selector
    would choose a combo the judge never timed and the ratio would have no judge numerator.
    """
    from weave_moe.mega import measured as ms
    tab = ms.table_for(loaded)
    if tab is None:
        return None
    keep = [i for i, n in enumerate(tab.names) if n in names]
    doc = dict(schema=ms.SCHEMA, hw_id=tab.hw_id, model=tab.model,
               kernel_base=tab.kernel_base, policy=dict(tab.policy),
               variants=[dict(n=tab.names[i], env=tab.envs[i]) for i in keep],
               points=[dict(S=p[0], rt=p[1], f=list(p[2]),
                            us=[p[3][i] for i in keep]) for p in tab.points])
    sub = ms.MeasuredTable(doc, Path(tab.path))
    loaded._measured_table = sub
    return sub


def _judge_names(scores):
    """Rename the table's empty-env combo to the judge's spelling of the same launch."""
    return {("default" if n == "compiled_default" else n): v for n, v in scores.items()}


def _pick_name(m):
    """Normalize a measured.select / no_sample return to the judge's candidate name."""
    from weave_moe.mega import measured as _ms
    if m is None or m is _ms.DEFAULT:
        return "default"
    n = _ms.unwrap(m)[1]
    return "default" if n == "compiled_default" else n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge-dir", default="judge")
    ap.add_argument("--jsonl", nargs="+", required=True)
    ap.add_argument("--l0", default=str(REPO / "weave_moe/mega/profiles/hw__sm103_nvidia_b300_148sm_ep2.json"))
    ap.add_argument("--doc", default=str(REPO / "weave_moe/mega/profiles/hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2.json"))
    ap.add_argument("--out", default="")
    ap.add_argument("--measured-dir", default="", help="override the measured-table search dir")
    args = ap.parse_args(argv)
    if args.measured_dir:
        from weave_moe.mega import measured as _ms
        _ms.set_search_dirs((args.measured_dir,))

    import torch
    from bench_measured_sweep import vec_from_topk_global
    from weave_moe.mega import costmodel as cm
    from weave_moe.mega import measured as ms
    from weave_moe.mega import periodic as pe
    cm_features = cm.features_from_hists
    jd = Path(args.judge_dir)
    sys.path.insert(0, str(jd))
    import judge_common as jc

    specs = jc.MODELS
    rows = []
    for p in args.jsonl:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("interrupted") or r.get("error"):
                continue
            screen = r.get("weave_screen") or {}
            good = {k: statistics.mean(v.values()) for k, v in screen.items() if v}
            if not good:
                continue
            cell = r["cell"]
            model, S = cell["model"], int(cell["S_total"])
            spec = specs[model]
            E, K, H, I = int(spec["E"]), int(spec["K"]), int(spec["H"]), int(spec["I"])
            route, rname = load_route(jd, jc.FILE_NAME[model])
            idx = route["topk_idx"]
            folds = jc.windows(S)
            tuning = sorted({o for tw, _ in folds for o in tw})
            names = [n for n in good if n != "default"]
            loaded, variants, dims = plan_for(
                json.loads(Path(args.l0).read_text())["hw_id"], E, K, H, I,
                "fp8xfp4", "v2", names, args.l0, args.doc)
            oracle = min(good.values())
            oracle_name = min(good, key=good.get)
            # What the real default entry does, over its full (superset) candidate set.
            full_picks = []
            for off in tuning:
                topk = idx[off:off + S].tolist()
                vec = torch.tensor(vec_from_topk_global(topk, E, 2), dtype=torch.int32)
                m = ms.select(loaded, vec, E, 2, float(S), 0, scale=1.0)
                full_picks.append(_pick_name(m))
            # Requirement 2, judge-sourced: the hardware formula's prediction of each screened
            # candidate against the judge's own measured time for it.
            from weave_moe.mega import hwmodel as hm
            from scipy.stats import spearmanr
            hwm = loaded.hwmodel
            bms = hm._distinct_bms(hwm["variants"])
            rho_list, err_list = [], []
            for off in tuning:
                topk = idx[off:off + S].tolist()
                vec = vec_from_topk_global(topk, E, 2)
                hist = vec[:E]
                feats = cm_features([hist[d * (E // 2):(d + 1) * (E // 2)] for d in range(2)], bms)
                for d, f in enumerate(feats):
                    f["r_in"] = vec[E + d]
                    f["u_in"] = vec[E + 2 + d]
                pairs = []
                for v in hwm["variants"]:
                    if v.name not in good:
                        continue
                    pred = hm.predict_features(v, feats, hwm["dims"], hwm["hp"], hwm["hw"])
                    pairs.append((pred, good[v.name]))
                if len(pairs) >= 3:
                    rho = spearmanr([p for p, _ in pairs], [m for _, m in pairs]).statistic
                    if rho == rho:
                        rho_list.append(float(rho))
                    err_list.extend(abs(p - m) / m for p, m in pairs)
            # The judge calls the empty-env candidate "default"; the measured table calls the
            # same launch "compiled_default". Keep both spellings so the restriction does not
            # silently drop the default candidate from the correlation and the regret.
            restrict_table(loaded, set(names) | {"default", "compiled_default"}, None)
            # The deployed layer is the measured table, not the formula: correlate its own
            # distance-weighted scores with the judge's measured times too.
            from sel_report import measured_scores
            mt_rho, mt_err = [], []
            for off in tuning:
                topk = idx[off:off + S].tolist()
                vec = torch.tensor(vec_from_topk_global(topk, E, 2), dtype=torch.int32)
                sc = measured_scores(loaded, vec, E, 2, float(S))
                sc = _judge_names(sc)
                pairs = [(sc[n], good[n]) for n in sc if n in good]
                if len(pairs) >= 3:
                    rho = spearmanr([p for p, _ in pairs], [m for _, m in pairs]).statistic
                    if rho == rho:
                        mt_rho.append(float(rho))
                    mt_err.extend(abs(p - m) / m for p, m in pairs)
            per_win, picks = [], []
            for off in tuning:
                topk = idx[off:off + S].tolist()
                vec = torch.tensor(vec_from_topk_global(topk, E, 2), dtype=torch.int32)
                m = ms.select(loaded, vec, E, 2, float(S), 0, scale=1.0)
                nm = _pick_name(m)
                picks.append(nm)
                if nm in good:
                    per_win.append(good[nm] / oracle - 1.0)
            # The decode contract: no sample at all, token level only.
            m = ms.no_sample(loaded, float(S), E, 2)
            ns = _pick_name(m)
            rows.append(dict(
                model=model, S=S, phase=cell["phase"], size=cell["size"],
                route_file=rname, tuning=tuning, n_candidates=len(good),
                judge_oracle=oracle_name, judge_oracle_us=oracle,
                judge_chosen=r.get("weave_chosen"),
                judge_reported_us=r["arms"]["weave"]["median_us"],
                entry_picks=picks, entry_nosample_pick=ns, entry_full_set_picks=full_picks,
                regret_sampled_max=max(per_win) if per_win else None,
                regret_sampled_mean=statistics.mean(per_win) if per_win else None,
                regret_nosample=(good[ns] / oracle - 1.0) if ns in good else None,
                cos=r["arms"]["weave"]["cos"],
                cos_gate=r["arms"]["weave"].get("cos_gate_pass"),
                hw_rho_vs_judge=(statistics.median(rho_list) if rho_list else None),
                hw_rho_vs_judge_min=(min(rho_list) if rho_list else None),
                hw_abs_err_vs_judge=(statistics.median(err_list) if err_list else None),
                hw_abs_err_vs_judge_max=(max(err_list) if err_list else None),
                mt_rho_vs_judge=(statistics.median(mt_rho) if mt_rho else None),
                mt_rho_vs_judge_min=(min(mt_rho) if mt_rho else None),
                mt_abs_err_vs_judge=(statistics.median(mt_err) if mt_err else None)))
    over = [x for x in rows if (x["regret_sampled_max"] or 0) > 0.02]
    summary = dict(n_cells=len(rows), n_over_2pct=len(over),
                   regret_sampled_max=max((x["regret_sampled_max"] for x in rows
                                           if x["regret_sampled_max"] is not None), default=None),
                   regret_nosample_max=max((x["regret_nosample"] for x in rows
                                            if x["regret_nosample"] is not None), default=None),
                   hw_rho_vs_judge_median=statistics.median(
                       [x["hw_rho_vs_judge"] for x in rows
                        if x["hw_rho_vs_judge"] is not None]) if rows else None,
                   hw_rho_vs_judge_min=min((x["hw_rho_vs_judge_min"] for x in rows
                                            if x["hw_rho_vs_judge_min"] is not None), default=None),
                   hw_abs_err_vs_judge_median=statistics.median(
                       [x["hw_abs_err_vs_judge"] for x in rows
                        if x["hw_abs_err_vs_judge"] is not None]) if rows else None,
                   hw_abs_err_vs_judge_max=max((x["hw_abs_err_vs_judge_max"] for x in rows
                                                if x["hw_abs_err_vs_judge_max"] is not None),
                                               default=None),
                   mt_rho_vs_judge_median=statistics.median(
                       [x["mt_rho_vs_judge"] for x in rows
                        if x["mt_rho_vs_judge"] is not None]) if rows else None,
                   mt_rho_vs_judge_min=min((x["mt_rho_vs_judge_min"] for x in rows
                                            if x["mt_rho_vs_judge_min"] is not None), default=None),
                   mt_abs_err_vs_judge_median=statistics.median(
                       [x["mt_abs_err_vs_judge"] for x in rows
                        if x["mt_abs_err_vs_judge"] is not None]) if rows else None)
    out = dict(summary=summary, cells=rows)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("| model | phase | size | S | judge oracle | oracle us | entry pick (judge set) | full-set pick | regret max | hw rho | hw err | mt rho | mt err | cos |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for x in rows:
        rm = x["regret_sampled_max"]
        f = lambda v, p=3: "n/a" if v is None else f"{v:.{p}f}"
        pc = lambda v: "n/a" if v is None else f"{100*v:.2f}%"
        print(f"| {x['model']} | {x['phase']} | {x['size']} | {x['S']} | {x['judge_oracle']} | "
              f"{x['judge_oracle_us']:.2f} | {','.join(sorted(set(x['entry_picks'])))} | "
              f"{','.join(sorted(set(x['entry_full_set_picks'])))} | "
              f"{'n/a' if rm is None else f'{100*rm:+.2f}%'} | {f(x['hw_rho_vs_judge'])} | "
              f"{pc(x['hw_abs_err_vs_judge'])} | {f(x['mt_rho_vs_judge'])} | "
              f"{pc(x['mt_abs_err_vs_judge'])} | {x['cos']:.6f} |")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
