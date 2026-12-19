#!/usr/bin/env python3
"""Offline leave-one-model-out (LOO) study of the paper-style hardware cost model.

For each (platform, precision): fit hardware coefficients on 5 models' pooled raw
calibration points, predict the 6th (held-out) model, rotate through all models.  Report,
on the held-out model's cells, how much slower the hw-model's pick is than the per-cell
oracle (mean / worst regret), how it compares to compiled_default, and how it compares to
the current per-model fitted cost model.  Evaluated on (a) the held-out model's own raw
calibration points and (b) the disjoint holdout cells where measured locally.

Only raw calibration points + holdout cells are used; no ShareGPT / production routing.
Pure offline (CPU torch for deterministic routing replay).  Run:

  set KMP_DUPLICATE_LIB_OK=TRUE
  python results/costmodel/hwmodel/loo_study.py [--platform b200] [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

from weave_moe.mega import costmodel as cm          # noqa: E402
from weave_moe.mega import hwmodel as hm            # noqa: E402
from weave_moe.mega import workload as wl           # noqa: E402

DATA = HERE / "data"
MANIFEST = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))

# platform -> (precision, hw_id, L0 hw profile basename, bundled-profile subdir)
PLATFORMS = {
    "b200": ("fp8xfp4", "sm100_nvidia_b200_152sm_ep4"),
    "h20": ("fp8xfp8", "sm90_nvidia_h20_78sm_ep8"),
    "mi308x": ("fp8xfp8", "gfx942_amd_instinct_mi308x_80cu_ep8"),
    "b300_fp8": ("fp8xfp4", "sm103_nvidia_b300_148sm_ep4"),
    "b300_fp4": ("fp4xfp4", "sm103_nvidia_b300_148sm_ep4"),
    "b300_bf16": ("bf16", "sm103_nvidia_b300_148sm_ep4"),
    # shipped B300 fp8xfp4 kernel base is v2; b300_fp8 above is the retired v1 study.
    "b300v2_fp8": ("fp8xfp4", "sm103_nvidia_b300_148sm_ep4"),
}
# manifest keys use (plat, prec); map study platform -> manifest plat
MANIFEST_PLAT = {"b200": "b200", "h20": "h20", "mi308x": "mi308x",
                 "b300_fp8": "b300", "b300_fp4": "b300", "b300_bf16": "b300",
                 "b300v2_fp8": "b300v2"}
# platforms whose raw snapshot IS the bundled op profile (variants + fitted coefficients),
# so the study must not read the worktree's profiles (which may be a different kernel base).
RAW_IS_PROFILE = {"b300v2"}
# deploy-doc filename suffix per study platform: one hw_id x precision can serve two kernel
# bases (B300 fp8xfp4 v1 retired on main, v2 shipped), so the v2 parameters live in their own
# document and hwmodel.load_deploy_doc prefers it when the buffer reports kernel_base=v2.
DOC_SUFFIX = {"b300v2_fp8": "__v2"}
# Platforms whose acceptance traffic (zipf / production-like) is a different distribution from
# the purely synthetic calibration design.  Pooling the two cell sets lets the many balanced
# calibration points dilute the error measured on the traffic the guard actually has to survive,
# so the threshold is the LARGER of the two LOO residuals instead of the pooled one.
GUARD_MAX_RESIDUAL = {"b300v2_fp8"}


def _geomean(xs):
    v = [float(x) for x in xs if x is not None and float(x) > 0]
    return math.exp(sum(math.log(t) for t in v) / len(v)) if v else None


def load_raw(plat_key: str, prec: str, model: str):
    e = MANIFEST["raw"][f"{plat_key}/{prec}/{model}"]
    p = DATA / e["file"]
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    # The measured snapshots are not shipped (supervisor 04:00 raw-data budget); manifest.json
    # keeps their dims, sha256 and point count.  Shape-only contracts read the dims from there;
    # anything needing measured points must call require_snapshots() first.
    return dict(schema="weave_costmodel_raw/v1", hw_id=e.get("hw_id"), model=dict(e["model"]),
                n_points=e.get("n_points"), sha256=e.get("sha256"), pruned=True)


def load_val(plat_key: str, prec: str, model: str):
    k = f"{plat_key}/{prec}/{model}"
    if k not in MANIFEST["val"]:
        return None
    e = MANIFEST["val"][k]
    p = DATA / e["file"]
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return dict(dims=dict(e["dims"]), world=e.get("world"), seed=e.get("seed"),
                n_cells=e.get("n_cells"), sha256=e.get("sha256"), pruned=True)


def snapshots_shipped() -> bool:
    return all((DATA / e["file"]).is_file() for e in MANIFEST["raw"].values())


def require_snapshots(*objs) -> None:
    """Abort a regeneration that would otherwise run on dims-only (pruned) snapshots."""
    bad = [o for o in objs if o is None or o.get("pruned")]
    if bad or (not objs and not snapshots_shipped()):
        raise SystemExit(
            "The raw calibration / holdout snapshots are not shipped in this tree (supervisor "
            "04:00 raw-data budget: results/costmodel keeps summaries, not per-measurement "
            "JSON). manifest.json carries every snapshot's dims, sha256 and cell count; fetch "
            "the full snapshots from branch hwmodel (results/costmodel/hwmodel/data/) to "
            "regenerate. Shipped summaries and deploy docs are unaffected.")


def bundled_profile(hw_id: str, model: dict):
    E, K, H, I = model["E"], model["K"], model["H"], model["I"]
    mma = model["mma_type"]
    fn = f"op__{hw_id}__E{E}_K{K}_H{H}_I{I}_S0_{mma}.json"
    p = REPO / "weave_moe" / "mega" / "profiles" / fn
    return cm.load_op_profile(p) if p.exists() else None


PSEUDO_ARMS = {"compiled_default", "hw_default", "upstream", "costmodel"}


def base_mismatch(raw: dict, prof) -> bool:
    """True when the snapshot's points cannot be evaluated against this profile.

    Measured v1 latencies cannot be fitted against a v2 candidate set (different knobs, different
    tiles), so such a platform is skipped rather than silently mixed.  This happens when the
    study runs against a tree whose bundled B300 fp8xfp4 profile is the shipped v2 one while the
    snapshot is the retired v1 calibration.  Older snapshots predate the kernel_base field, so
    the decisive test is whether every measured candidate exists in the profile.
    """
    a = (raw.get("model") or {}).get("kernel_base")
    b = (prof.model or {}).get("kernel_base")
    if a is not None and b is not None and str(a) != str(b):
        return True
    names = {v.name for v in prof.variants}
    used = set()
    for pt in (raw.get("method") or {}).get("points") or []:
        used |= set((pt.get("us") or {}).keys())
    return bool(used - names - PSEUDO_ARMS)


def study_profile(mp: str, prec: str, model: str, hw_id: str):
    """Op profile the study evaluates against: the snapshot itself for RAW_IS_PROFILE
    platforms (kernel base must match the measured points), else the worktree's bundled one."""
    if mp in RAW_IS_PROFILE:
        return cm.load_op_profile(DATA / MANIFEST["raw"][f"{mp}/{prec}/{model}"]["file"])
    return bundled_profile(hw_id, load_raw(mp, prec, model)["model"])


def hw_profile(hw_id: str):
    p = DATA / f"hw__{hw_id}.json"
    if not p.exists():
        p = REPO / "weave_moe" / "mega" / "profiles" / f"hw__{hw_id}.json"
    return cm.load_hw_profile(p)


def points_of(raw: dict):
    """(variant, feat, dims, us) rows from a raw profile's method.points."""
    dims = dict(raw["model"])
    out = []
    for pt in raw["method"]["points"]:
        f = pt["feat"]
        for name, us in pt["us"].items():
            out.append(dict(variant=name, feat=f, dims=dims, us=us, kind=pt.get("kind"), S=pt.get("S")))
    return out


def _default_name(prof: cm.OpProfile):
    return cm.default_variant_name(prof)


# per-rank token capacity of the acceptance / calibration symmetric buffer (--buffer-s 16384, EP4)
STUDY_CAP = 4096


def _default_ref(prof: cm.OpProfile, preds: Dict[str, float], S: float, world: int,
                 cap: int = STUDY_CAP):
    """compiled_default reference variant, exactly as the runtime guard picks it.

    Profiles with an explicit empty-env default use it.  SM10x dynamic-BLOCK_M profiles have
    none, so the reference is the host heuristic's own BLOCK_M (queried through _C, the same
    call periodic._select_vec makes) and, among the variants carrying that BLOCK_M, the one
    the model predicts fastest -- identical to _select_hw_rows_py's ref_idx rule.
    """
    dname = _default_name(prof)
    if dname is not None:
        return dname
    from weave_moe.mega import periodic
    m = prof.model
    def_bm = periodic._cpp_default_block_m(str(m.get("mma_type", "")).strip().lower(),
                                           str(m.get("kernel_base", "v1")),
                                           int(m["E"]), int(m["K"]), int(world), float(S), int(cap))
    if def_bm is None:
        return None
    cands = [v.name for v in prof.variants if int(v.block_m) == int(def_bm) and v.name in preds]
    return min(cands, key=lambda n: preds[n]) if cands else None


def _guard(pick, preds, dname, margin):
    """Bottom-line guard: keep compiled_default unless predicted gain clears margin."""
    if margin <= 0 or dname is None or pick == dname or dname not in preds:
        return pick
    if preds[pick] > preds[dname] * (1.0 - margin):
        return dname
    return pick


def eval_calib_points(raw: dict, hp: hm.HwParams, hw: cm.HwProfile, prof: cm.OpProfile,
                      guard_margin: float = 0.0):
    """LOO evaluation on the held-out model's own calibration points (bottleneck-rank feat)."""
    dims = dict(raw["model"])
    variants = prof.variants
    vnames = {v.name for v in variants}
    cells = []
    for pt in raw["method"]["points"]:
        f = pt["feat"]
        measured = {n: u for n, u in pt["us"].items() if u is not None}
        viable = {n: u for n, u in measured.items() if n in vnames}
        if not viable:
            continue
        preds = {v.name: hm.predict_rank_us(v, f, dims, hp, hw) for v in variants}
        dref = _default_ref(prof, preds, pt.get("S", 0), int(dims.get("ep", 4)))
        pick = _guard(min(preds, key=preds.get), preds, dref, guard_margin)
        if pick not in measured:
            continue
        oracle = min(measured, key=measured.get)
        mu = measured[pick]
        # per-model fitted reference (in-sample on its own calibration points)
        fpick = min(variants, key=lambda v: cm.predict_features(v, [f]).us).name
        fmu = measured.get(fpick, mu)
        cd = measured.get("compiled_default")
        cells.append(dict(
            S=pt.get("S"), kind=pt.get("kind"), pick=pick, oracle=oracle,
            regret=mu / measured[oracle] - 1.0,
            over_cd=(mu / cd if cd else None),
            pred_us=preds[pick], sel_us=mu,
            fitted_pick=fpick, fitted_regret=fmu / measured[oracle] - 1.0,
            fitted_over_cd=(fmu / cd if cd else None)))
    return cells


def eval_holdout(val: dict, hp: hm.HwParams, hw: cm.HwProfile, prof: cm.OpProfile,
                 guard_margin: float = 0.0):
    dims = val["dims"]; world = int(val["world"]); seed = int(val.get("seed", 20261126))
    bms = tuple(prof.block_ms())
    variants = prof.variants
    vnames = {v.name for v in variants}
    cells = []
    for cell in val["cells"]:
        if "arms" in cell and "routing_stats" in cell:
            measured = {n: a["median_us"] for n, a in cell["arms"].items()
                        if isinstance(a, dict) and a.get("median_us") is not None and a.get("status") == "ok"}
            rank_rows = list(cell["routing_stats"].get("rank_rows", []))
        elif "us" in cell and "rank_rows" in cell:
            # weave_b300_v2_upstream/v1 receipt: per-arm median latencies in `us`
            measured = {n: u for n, u in cell["us"].items() if isinstance(u, (int, float))}
            rank_rows = list(cell["rank_rows"])
        else:
            continue
        viable = {n: u for n, u in measured.items() if n in vnames}
        if not viable:
            continue
        topk, _ = wl.make_routing(cell["routing"], int(cell["S"]), dims["E"], dims["K"], world, seed)
        feats = cm.features_from_topk(topk.tolist(), dims["E"], world, bms)
        if rank_rows != [f["rows"] for f in feats]:
            raise AssertionError(f"routing replay mismatch {cell['S']} {cell['routing']}")
        preds = {v.name: hm.predict_features(v, feats, dims, hp, hw) for v in variants}
        dref = _default_ref(prof, preds, cell["S"], world)
        pick = _guard(min(preds, key=preds.get), preds, dref, guard_margin)
        if pick not in measured:
            continue
        oracle = min(measured, key=measured.get)
        mu = measured[pick]
        rows = [[f["experts"], f["rows"], *[f["k_tiles"][bm] for bm in bms],
                 f.get("r_in", 0), f.get("u_in", 0), f.get("hot_rows", 0),
                 f.get("flat_rows", 0), f.get("plan_pad", 0), f.get("plan_tiles", 0)] for f in feats]
        _env, fpick, _pu = cm.select_matrix(prof, rows, bms)
        fmu = measured.get(fpick, mu)
        cd = measured.get("compiled_default")
        cells.append(dict(
            S=cell["S"], routing=cell["routing"], pick=pick, oracle=oracle,
            regret=mu / measured[oracle] - 1.0, over_cd=(mu / cd if cd else None),
            pred_us=preds[pick], sel_us=mu,
            fitted_pick=fpick, fitted_regret=fmu / measured[oracle] - 1.0,
            fitted_over_cd=(fmu / cd if cd else None)))
    return cells


def loo_residual(cells):
    """Median absolute relative prediction error of the selected variant (LOO model error).

    Used as the compiled_default guard threshold: switch away from the default only when the
    predicted gain exceeds this residual (supervisor 2026-12-03 11:00 item 2 -- no constant).
    """
    errs = [abs(c["pred_us"] - c["sel_us"]) / c["sel_us"] for c in cells
            if c.get("pred_us") and c.get("sel_us")]
    if not errs:
        return 0.0
    # RMS (>= median): a conservative error-clearing threshold so uncertain small-token steps
    # keep compiled_default rather than switching on a confidently-wrong prediction.
    return math.sqrt(sum(e * e for e in errs) / len(errs))


def summarize(cells):
    if not cells:
        return {}
    reg = [c["regret"] for c in cells]
    freg = [c["fitted_regret"] for c in cells]
    ocd = [c["over_cd"] for c in cells if c.get("over_cd")]
    focd = [c["fitted_over_cd"] for c in cells if c.get("fitted_over_cd")]
    return dict(
        n=len(cells),
        mean_regret=sum(reg) / len(reg), max_regret=max(reg),
        geomean_over_oracle=_geomean([1 + r for r in reg]),
        geomean_over_cd=_geomean(ocd),
        fitted_mean_regret=sum(freg) / len(freg), fitted_max_regret=max(freg),
        fitted_geomean_over_cd=_geomean(focd),
        hw_beats_cd_frac=sum(1 for x in ocd if x < 1.0) / len(ocd) if ocd else None)


def run_platform(study_plat: str, max_nfev: int, guard_margin: float = -1.0):
    prec, hw_id = PLATFORMS[study_plat]
    mp = MANIFEST_PLAT[study_plat]
    hw = hw_profile(hw_id)
    models = [k.split("/")[-1] for k in MANIFEST["raw"] if k.startswith(f"{mp}/{prec}/")]
    raws = {m: load_raw(mp, prec, m) for m in models}
    require_snapshots(*raws.values())
    profs = {m: study_profile(mp, prec, m, hw_id) for m in models}
    bad = [m for m in models if base_mismatch(raws[m], profs[m])]
    if bad:
        print(f"[{study_plat}] SKIPPED: snapshot kernel_base != bundled profile kernel_base for {bad}")
        return None
    pts = {m: points_of(raws[m]) for m in models}
    folds = []
    for held in models:
        train = [p for m in models if m != held for p in pts[m]]
        # variants union across train models (same candidate set on a platform)
        vmap = {}
        for m in models:
            if m == held:
                continue
            for v in profs[m].variants:
                vmap.setdefault(v.name, v)
        variants = list(vmap.values())
        hp, stats = hm.fit_hwparams(train, variants, hw, prec, max_nfev=max_nfev)
        prof = profs[held]
        val = load_val(mp, prec, held)
        # pass 1 (no guard): measure the LOO prediction residual on the held-out model.
        calib0 = eval_calib_points(raws[held], hp, hw, prof, 0.0)
        hold0 = eval_holdout(val, hp, hw, prof, 0.0) if val else []
        if study_plat in GUARD_MAX_RESIDUAL and hold0:
            resid = max(loo_residual(calib0), loo_residual(hold0))
        else:
            resid = loo_residual(calib0 + hold0)
        # guard threshold = LOO residual (auto) unless an explicit margin is given.
        margin = resid if guard_margin < 0 else guard_margin
        calib = eval_calib_points(raws[held], hp, hw, prof, margin)
        hold = eval_holdout(val, hp, hw, prof, margin) if val else []
        folds.append(dict(held_out=held, fit=stats, hwparams=hp.to_dict(),
                          loo_residual=resid, guard_margin=margin,
                          calib=calib, calib_summary=summarize(calib),
                          holdout=hold, holdout_summary=summarize(hold)))
        cs = summarize(calib); hs = summarize(hold)
        print(f"[{study_plat}] held={held:16s} fit_rms={stats['rms_rel']:.3f} "
              f"calib n={cs.get('n',0)} mean_reg={cs.get('mean_regret',0):.4f} "
              f"max_reg={cs.get('max_regret',0):.4f} geo/cd={cs.get('geomean_over_cd')} "
              f"| hold n={hs.get('n',0)} mean_reg={hs.get('mean_regret',0):.4f} "
              f"max_reg={hs.get('max_regret',0):.4f} geo/cd={hs.get('geomean_over_cd')}")
    # aggregate across folds
    allc = [c for f in folds for c in f["calib"]]
    allh = [c for f in folds for c in f["holdout"]]
    return dict(platform=study_plat, precision=prec, hw_id=hw_id,
                models=models, folds=folds,
                calib_summary=summarize(allc), holdout_summary=summarize(allh))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="")
    ap.add_argument("--max-nfev", type=int, default=200)
    ap.add_argument("--guard-margin", type=float, default=-1.0,
                    help="keep compiled_default unless predicted gain clears this fraction; "
                         "<0 (default) derives it from the LOO prediction residual")
    ap.add_argument("--out", default=str(HERE / "loo_report.json"))
    args = ap.parse_args(argv)
    plats = [args.platform] if args.platform else list(PLATFORMS)
    report = {}
    for p in plats:
        r = run_platform(p, args.max_nfev, args.guard_margin)
        if r is not None:
            report[p] = r
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print("WROTE", args.out)
    # console table
    print("\n=== LOO summary (calibration points | holdout) ===")
    for p, r in report.items():
        cs, hs = r["calib_summary"], r["holdout_summary"]
        print(f"{p:12s} calib mean_reg={cs.get('mean_regret',0):.4f} max={cs.get('max_regret',0):.4f} "
              f"geo/cd={cs.get('geomean_over_cd')} | hold mean_reg={hs.get('mean_regret',0):.4f} "
              f"max={hs.get('max_regret',0):.4f} geo/cd={hs.get('geomean_over_cd')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
