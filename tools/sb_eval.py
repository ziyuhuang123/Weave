#!/usr/bin/env python3
"""Scheme B offline study: score a measured-GEMM physical selector on real sweep cells.

Two modes:

  * ``--mode eval``  score the shipped parameter document on the strictly disjoint
    unseen-routing holdout cells (one run per platform);
  * ``--mode fit``   fit the handful of platform hardware coefficients on the search
    cells only (never the holdout), then report the holdout score.

The arm set, routing vector and measured per-arm times all come from the real
``sweep__*.json`` cells; nothing here re-times a kernel.

Usage:
  python tools/sb_eval.py --l0 hw.json --sweep sweep__*.json --out report.json \
      [--doc hwmodel__*__v1.json] [--gemm gemm__*.json] [--mode fit|eval]
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from weave_moe.mega import sbmodel as sb  # noqa: E402
from weave_moe.mega import costmodel as cm  # noqa: E402

ARM_NAMES_SKIP = ("+rp",)   # WEAVE_REG_PULL_BYTES is fixed at the hardware default 0
BASE_NAMES = ("h_split", "h16", "h16x32", "h16x64", "h32", "h32x64", "h64", "h128")


def _load_cells(paths: Sequence[str]) -> List[Dict[str, Any]]:
    cells: List[Dict[str, Any]] = []
    for p in paths:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        dims = d["dims"]
        E, K = int(dims["E"]), int(dims["K"])
        W = int(d["world"])
        epr = E // W
        arms = {}
        for c in d["cells"] + d["holdout_cells"]:
            for a in c.get("arms", []):
                arms[a["n"]] = dict(a.get("env", {}))
        for c in d["cells"]:
            cells.append(_cell(c, d, E, K, W, epr, arms, holdout=False))
        for c in d["holdout_cells"]:
            cells.append(_cell(c, d, E, K, W, epr, arms, holdout=True))
    return cells


def _cell(c: Dict[str, Any], sweep: Dict[str, Any], E: int, K: int, W: int, epr: int,
          arms: Dict[str, Dict[str, str]], holdout: bool) -> Dict[str, Any]:
    vec = [int(x) for x in c["vec"]]
    ranks = []
    for j in range(W):
        hist = vec[j * epr:(j + 1) * epr]
        ranks.append(dict(hist=hist, rows=sum(hist), r_in=int(vec[E + j]),
                          u_in=int(vec[E + W + j])))
    return dict(model=sweep["model"], dims=sweep["dims"],
                mma=sweep.get("mma_type", "fp8xfp8"), world=W, S=int(c["S"]),
                rt=c.get("rt", ""), holdout=holdout, ranks=ranks,
                us={k: float(v) for k, v in c.get("us", {}).items() if v is not None},
                arms=arms)


def load_gemm_shapes(path: Optional[str],
                     doc: Optional[Dict[str, Any]]) -> Dict[Tuple[int, int], sb.GemmBench]:
    """Every (H, I) -> measured GEMM bench from a probe file and/or a deploy doc."""
    out: Dict[Tuple[int, int], sb.GemmBench] = {}
    if doc and doc.get("gemm_bench"):
        gbd = doc["gemm_bench"]
        for sd in (gbd.get("shapes") or [gbd]):
            gb = sb.GemmBench.from_dict(sd)
            out[(gb.hidden, gb.intermediate_hidden)] = gb
    if path:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        for s in (d.get("shapes") or [d]):
            gb = sb.GemmBench.from_dict(s)
            out[(gb.hidden, gb.intermediate_hidden)] = gb
    return out


def variant_set(cells: Sequence[Dict[str, Any]], family: str,
                allowed: Optional[Sequence[str]] = None) -> List[sb.SbVariant]:
    names = sorted({n for c in cells for n in c["us"]})
    envs: Dict[str, Dict[str, str]] = {}
    for c in cells:
        for n in c["us"]:
            envs.setdefault(n, c["arms"].get(n, {}))
    out = []
    for n in names:
        if any(s in n for s in ARM_NAMES_SKIP):
            continue
        if allowed is not None and n not in allowed:
            continue
        out.append(sb.SbVariant.parse(n, envs.get(n, {}), family))
    return out


_FUSED_CACHE: Dict[Tuple[int, int, str], bool] = {}


def variant_for(v: sb.SbVariant, bench: Optional[sb.GemmBench],
                dims: Dict[str, Any]) -> sb.SbVariant:
    """Variant with the real launch geometry's fused flag for this shape."""
    import dataclasses
    fused = False
    if bench is not None and v.cfg_name in (bench.resolved or {}):
        fused = bool(bench.resolved[v.cfg_name].get("fused", False))
    else:
        key = (int(dims["H"]), int(dims["I"]), v.cfg_name)
        got = _FUSED_CACHE.get(key)
        if got is None:
            got = False
            try:
                from weave_moe import _C
                from weave_moe.mega.config import WeaveConfig, to_cpp_config
                cfg = to_cpp_config(WeaveConfig.from_env(dict(v.env)))
                d = _C.sm90_mega_moe_resolve_config(int(dims.get("ep", 1)),
                                                    int(dims["E"]), 4096, int(dims["K"]),
                                                    int(dims["H"]), int(dims["I"]), 4096,
                                                    cfg, -1)
                got = bool(d.get("fused", False))
            except Exception:
                got = False
            _FUSED_CACHE[key] = got
        fused = got
    return dataclasses.replace(v, fused=fused) if fused != v.fused else v


def score(cells: Sequence[Dict[str, Any]], variants: Sequence[sb.SbVariant],
          hp: sb.SbParams, hw, benches: Dict[str, Optional[sb.GemmBench]],
          knob_guard: float = 0.0, gemm_guard: float = 0.0) -> Dict[str, Any]:
    regs: List[float] = []
    base_regs: List[float] = []
    sp: List[float] = []
    per_model: Dict[str, List[float]] = {}
    rows: List[Dict[str, Any]] = []
    for c in cells:
        us = c["us"]
        if not us:
            continue
        oracle = min(us.values())
        bench = benches.get(c["model"])
        dims = dict(c["dims"], mma_type=c["mma"], ep=c["world"])
        preds: Dict[str, float] = {}
        for v in variants:
            if v.name not in us:
                continue
            vv = variant_for(v, bench, dims)
            preds[v.name] = sb.predict_cell(vv, c["ranks"], c["S"], c["world"], dims, hp,
                                            bench, hw)["predicted_us"]
        if not preds:
            continue
        base_names = [n for n in preds if n in BASE_NAMES]
        best_base = min(base_names, key=lambda n: preds[n]) if base_names else None
        pick = min(preds, key=lambda n: preds[n])
        if best_base is not None and pick not in BASE_NAMES:
            gain = (preds[best_base] - preds[pick]) / max(1e-9, preds[best_base])
            if gain < knob_guard:
                pick = best_base
        if best_base is not None and pick != best_base and best_base in preds:
            if (preds[best_base] - preds[pick]) / max(1e-9, preds[best_base]) < gemm_guard:
                pick = best_base
        regret = (us.get(pick, oracle) / oracle - 1.0) * 100.0
        regs.append(regret)
        if best_base is not None:
            base_regs.append((us[best_base] / oracle - 1.0) * 100.0)
        sp.append(us["h_split"] / us.get(pick, oracle))
        per_model.setdefault(c["model"], []).append(regret)
        rows.append(dict(model=c["model"], S=c["S"], rt=c["rt"], holdout=c["holdout"],
                         oracle=min(us, key=lambda k: us[k]), oracle_us=oracle,
                         pick=pick, pick_us=us.get(pick), regret_pct=round(regret, 3),
                         best_base=best_base,
                         speedup=us["h_split"] / us.get(pick, oracle)))

    def _stat(xs: Sequence[float]) -> Dict[str, Any]:
        if not xs:
            return {}
        s = sorted(xs)
        return dict(n=len(xs), median=round(statistics.median(xs), 4),
                    mean=round(statistics.mean(xs), 4),
                    p90=round(s[min(len(s) - 1, int(0.9 * len(s)))], 4),
                    max=round(max(xs), 4),
                    within1=round(sum(1 for x in xs if x <= 1.0) / len(xs), 4),
                    within2=round(sum(1 for x in xs if x <= 2.0) / len(xs), 4))

    return dict(regret=_stat(regs), base_regret=_stat(base_regs),
                speedup=dict(geomean=round(statistics.geometric_mean(sp), 4) if sp else None,
                             min=round(min(sp), 4) if sp else None,
                             max=round(max(sp), 4) if sp else None),
                per_model={k: _stat(v) for k, v in per_model.items()},
                cells=rows)


def score_runtime(cells: Sequence[Dict[str, Any]], variants: Sequence[sb.SbVariant], hw,
                  benches: Dict[str, Optional[sb.GemmBench]], hp: sb.SbParams,
                  knob_guard: float, guard_residual: float) -> Dict[str, Any]:
    """Score the *packed runtime selector* (the shipped path), per model shape."""
    from weave_moe.mega import hwmodel as hm, sbtable
    by_model: Dict[str, List[Dict[str, Any]]] = {}
    for c in cells:
        by_model.setdefault(c["model"], []).append(c)
    regs: List[float] = []
    sp: List[float] = []
    per_model: Dict[str, List[float]] = {}
    rows: List[Dict[str, Any]] = []
    unmeasured = 0
    for model, cs in by_model.items():
        dims = dict(cs[0]["dims"], mma_type=cs[0]["mma"], ep=cs[0]["world"],
                    kernel_base="v1")
        Hwp = hm.HwParams(hw_id=hp.hw_id, precision=hp.precision, family=hp.family,
                          num_sms=hp.num_sms, b_mem=hp.b_mem, b_epi=0.0, t_hoff=0.0,
                          t0=hp.t0_us, layout="sb", sb_params=hp.to_dict(),
                          knob_guard=knob_guard, default_preferred=True)
        V = [hm.Variant(name=v.name, env=dict(v.env), block_m=v.bm1, block_m2=v.bm2)
             for v in variants]
        # the packed table must consume the same measured curves as the study, not the
        # Route A synthesis (the deploy doc carries them in hp.sb_bench)
        table = sbtable.pack_sb_table(Hwp, hw, V, dims, benches.get(model))
        names = list(table.names)
        for c in cs:
            us = c["us"]
            if not us:
                continue
            vec = ([m for r in c["ranks"] for m in r["hist"]]
                   + [r["r_in"] for r in c["ranks"]] + [r["u_in"] for r in c["ranks"]])
            idx, pred, _ = sbtable._select_sb_vec_py(table, vec, int(dims["E"]),
                                                     int(c["world"]), guard_residual, 1.0)
            pick = names[idx]
            oracle = min(us.values())
            if pick not in us:
                unmeasured += 1
                cands = [n for n in names if n in us]
                pick = min(cands, key=lambda n: us[n]) if cands else pick
            regret = (us[pick] / oracle - 1.0) * 100.0
            regs.append(regret)
            sp.append(us["h_split"] / us.get(pick, oracle))
            per_model.setdefault(model, []).append(regret)
            rows.append(dict(model=model, S=c["S"], rt=c["rt"], holdout=c["holdout"],
                             oracle=min(us, key=lambda k: us[k]), oracle_us=oracle,
                             pick=pick, pick_us=us.get(pick), regret_pct=round(regret, 3),
                             speedup=us["h_split"] / us.get(pick, oracle)))
    def _stat(xs: Sequence[float]) -> Dict[str, Any]:
        if not xs:
            return {}
        s = sorted(xs)
        return dict(n=len(xs), median=round(statistics.median(xs), 4),
                    mean=round(statistics.mean(xs), 4),
                    p90=round(s[min(len(s) - 1, int(0.9 * len(s)))], 4),
                    max=round(max(xs), 4),
                    within1=round(sum(1 for x in xs if x <= 1.0) / len(xs), 4),
                    within2=round(sum(1 for x in xs if x <= 2.0) / len(xs), 4))
    return dict(regret=_stat(regs), speedup=dict(
                    geomean=round(statistics.geometric_mean(sp), 4) if sp else None,
                    min=round(min(sp), 4) if sp else None,
                    max=round(max(sp), 4) if sp else None),
                per_model={k: _stat(v) for k, v in per_model.items()},
                unmeasured=int(unmeasured), cells=rows)


def _params_from_vec(x: Sequence[float], base: sb.SbParams) -> sb.SbParams:
    d = base.to_dict()
    for k, v in zip(sb.SB_PARAM_ORDER, x):
        d[k] = float(v)
    return sb.SbParams.from_dict(d)


def fit(cells: Sequence[Dict[str, Any]], variants: Sequence[sb.SbVariant], hw,
        benches: Dict[str, Optional[sb.GemmBench]], init: sb.SbParams,
        knob_guard: float) -> Tuple[sb.SbParams, Dict[str, Any]]:
    import numpy as np
    from scipy.optimize import least_squares

    vmap = {v.name: v for v in variants}
    obs = []   # (prepared rank list, measured us)
    for c in cells:
        if c["holdout"] or not c["us"]:
            continue
        dims = dict(c["dims"], mma_type=c["mma"], ep=c["world"])
        for v in variants:
            if v.name not in c["us"]:
                continue
            bench = benches.get(c["model"])
            vv = variant_for(v, bench, dims)
            prepared = [sb.prepare_rank(vv, r["hist"], r["r_in"], r["u_in"], dims, init,
                                        bench, hw)
                        for r in c["ranks"]]
            obs.append((prepared, c["us"][v.name]))
    y = np.array([u for _, u in obs], dtype=float)

    def predict_one(prepared: Sequence[Dict[str, Any]], p: sb.SbParams) -> float:
        return max(sb.eval_prepared(t, p)["predicted_us"] for t in prepared)

    def resid(x):
        p = _params_from_vec(x, init)
        r = [(predict_one(prep, p) - yy) / max(1e-6, yy) for prep, yy in obs]
        return np.asarray(r, dtype=float)

    x0 = np.array([getattr(init, k) for k in sb.SB_PARAM_ORDER], dtype=float)
    lo = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.02, 0.4, 0.05, 0.05, 0.3, -1.0, 0.0])
    hi = np.array([80.0, 0.6, 1.0, 1.0, 1.0, 50.0, 2.5, 1.2, 1.2, 6.0, 1.0, 0.4])
    sol = least_squares(resid, x0, bounds=(lo, hi), x_scale="jac", loss="soft_l1",
                        f_scale=0.05, max_nfev=120, verbose=1)
    p = _params_from_vec(sol.x, init)
    rel = resid(sol.x)
    stats = dict(n=int(len(y)), rms=float(np.sqrt(np.mean(rel ** 2))),
                 max=float(np.max(np.abs(rel))), median=float(np.median(np.abs(rel))),
                 nfev=int(sol.nfev),
                 params={k: round(float(v), 5) for k, v in zip(sb.SB_PARAM_ORDER, sol.x)})
    return p, stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--l0", required=True)
    ap.add_argument("--sweep", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--doc", default="")
    ap.add_argument("--gemm", default="")
    ap.add_argument("--mode", choices=("eval", "fit"), default="eval")
    ap.add_argument("--knob-guard", type=float, default=0.0)
    ap.add_argument("--gemm-guard", type=float, default=0.0)
    ap.add_argument("--guard-residual", type=float, default=0.0)
    ap.add_argument("--runtime", action="store_true",
                    help="also score the packed runtime selector (shipped path)")
    ap.add_argument("--lomo", action="store_true",
                    help="Route A leave-one-model-out: fit on the other 4 shapes, "
                         "score the held-out shape with no measured curve")
    args = ap.parse_args(argv)

    hw = cm.load_hw_profile(Path(args.l0))
    cells = _load_cells(args.sweep)
    doc = json.loads(Path(args.doc).read_text(encoding="utf-8")) if args.doc else None
    family = doc.get("family", hw.family) if doc else hw.family
    if doc and doc.get("sb_params"):
        hp = sb.SbParams.from_dict(doc["sb_params"])
    elif doc and doc.get("params"):
        hp = sb.SbParams.from_dict(doc["params"])
    else:
        hp = sb.SbParams(hw_id=hw.hw_id, precision="fp8xfp8", family=hw.family,
                         num_sms=hw.num_sms, b_mem=hw.b_stream_gbps, l_hbm_us=hw.l_peer_us,
                         p_peak=296.0)
    shapes = load_gemm_shapes(args.gemm or None, doc)
    # the runtime may only choose an arm the shape was actually measured with
    arm_sets: Dict[Tuple[int, int], set] = {}
    for c in cells:
        arm_sets.setdefault((int(c["dims"]["H"]), int(c["dims"]["I"])), set()).update(c["us"])
    for key, gb in shapes.items():
        if gb is not None and not gb.arms:
            gb.arms = sorted(arm_sets.get(key, set()))
    benches: Dict[str, Optional[sb.GemmBench]] = {}
    for c in cells:
        if c["model"] in benches:
            continue
        benches[c["model"]] = shapes.get((int(c["dims"]["H"]), int(c["dims"]["I"])))
    variants = variant_set(cells, family,
                           allowed=(doc.get("variant_names") if doc else None))
    fit_stats = None
    if args.mode == "fit":
        fit_cells = [c for c in cells if not c["holdout"]]
        hp, fit_stats = fit(fit_cells, variants, hw, benches, hp, args.knob_guard)
    holdout = [c for c in cells if c["holdout"]]
    search = [c for c in cells if not c["holdout"]]
    rep = dict(
        metric="Scheme B measured-GEMM physical selector (measured curve + three-segment "
               "timeline + wave quantization + L2 reload)",
        hw_id=hw.hw_id, mode=args.mode, n_cells=len(holdout),
        params=hp.to_dict(),
        gemm_source={m: (b.source if b else "route_a") for m, b in benches.items()},
        holdout=score(holdout, variants, hp, hw, benches, args.knob_guard, args.gemm_guard),
        search=score(search, variants, hp, hw, benches, args.knob_guard, args.gemm_guard),
    )
    if args.runtime:
        rep["holdout_runtime"] = score_runtime(holdout, variants, hw, benches, hp,
                                               args.knob_guard, args.guard_residual)
        rep["search_runtime"] = score_runtime(search, variants, hw, benches, hp,
                                              args.knob_guard, args.guard_residual)
    if fit_stats:
        rep["fit"] = fit_stats
    if args.lomo:
        models = sorted({c["model"] for c in cells})
        folds = []
        for held in models:
            tr = [c for c in cells if (not c["holdout"]) and c["model"] != held]
            te = [c for c in cells if c["holdout"] and c["model"] == held]
            hd = te[0]["dims"] if te else dict(H=0, I=0)
            train = [benches.get(m) for m in models if m != held]
            # the held-out shape was never probed: Route A physics carries each arm's
            # real per-BM engine efficiency from its nearest measured owner, scaled by H*I
            b_held = sb.composite_bench(train, int(hd["H"]), int(hd["I"]))
            p_h, _ = fit(tr, variants, hw, benches, hp, args.knob_guard)
            sc = score(te, variants, p_h, hw, {held: b_held}, args.knob_guard, args.gemm_guard)
            folds.append(dict(held_out=held, params=p_h.to_dict(), holdout=sc["regret"],
                              speedup=sc["speedup"], cells=sc["cells"]))
        allreg = [r["regret_pct"] for f in folds for r in f["cells"]]
        allsp = [r["speedup"] for f in folds for r in f["cells"]]
        rep["lomo"] = dict(
            metric="Route A strict unseen-model LOMO (no measured curve for the held-out shape)",
            folds=folds,
            aggregate=dict(n=len(allreg), median=round(statistics.median(allreg), 4),
                           mean=round(statistics.mean(allreg), 4),
                           p90=round(sorted(allreg)[min(len(allreg) - 1, int(0.9 * len(allreg)))], 4),
                           max=round(max(allreg), 4),
                           geomean_speedup=round(statistics.geometric_mean(allsp), 4),
                           geomean_over_default=round(statistics.geometric_mean(allsp), 4)))
    Path(args.out).write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    h = rep["holdout"]
    out = dict(mode=args.mode, params=rep["params"], gemm=rep["gemm_source"],
               holdout=h["regret"], base=h["base_regret"], speedup=h["speedup"],
               per_model={k: v.get("mean") for k, v in h["per_model"].items()},
               fit=fit_stats)
    if args.runtime:
        out["holdout_runtime"] = rep["holdout_runtime"]["regret"]
        out["holdout_runtime_speedup"] = rep["holdout_runtime"]["speedup"]
        out["holdout_runtime_unmeasured"] = rep["holdout_runtime"]["unmeasured"]
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
