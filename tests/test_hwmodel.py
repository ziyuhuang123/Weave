"""CPU contracts for the paper-style hardware cost model and its runtime fallback.

Pure Python (no torch / GPU): exercises hwmodel.select_from_vec, the residual-derived
compiled_default guard, the periodic._select_vec dispatch (costmodel vs hwmodel source),
and selection for a repo-external shape with no per-model calibration.
"""
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from weave_moe.mega import costmodel as cm, hwmodel as hm, periodic  # noqa: E402

HW_ID = "sm100_nvidia_b200_152sm_ep4"
PREC = "fp8xfp4"


def _load():
    doc = hm.load_deploy_doc(HW_ID, PREC)
    assert doc is not None, "deployment hwmodel doc missing"
    hp = hm.HwParams.from_dict(doc)
    hw = cm.find_hw_profile(HW_ID)
    variants = hm.variants_from_doc(doc)
    return doc, hp, hw, variants


def _vec(E, W, per_expert, r_in=None, u_in=None):
    v = [per_expert] * E + [0] * W + [0] * W
    if r_in is not None:
        for j in range(W):
            v[E + j] = r_in
            v[E + W + j] = u_in if u_in is not None else r_in
    return v


def test_select_from_vec_deterministic():
    doc, hp, hw, variants = _load()
    dims = dict(E=256, K=8, H=3072, I=1024, mma_type=PREC, ep=4)
    vec = _vec(256, 4, 64, r_in=400, u_in=300)
    a = hm.select_from_vec(vec, 256, 4, hp, hw, variants, dims, guard_residual=0.0)
    b = hm.select_from_vec(vec, 256, 4, hp, hw, variants, dims, guard_residual=0.0)
    assert a == b
    idx, pred, name = a
    assert 0 <= idx < len(variants) and pred > 0 and name == variants[idx].name


def test_guard_keeps_default_on_small_gain():
    # H20 has an explicit empty-env compiled default (h_split).
    doc = hm.load_deploy_doc("sm90_nvidia_h20_78sm_ep8", "fp8xfp8")
    hp = hm.HwParams.from_dict(doc)
    hw = cm.find_hw_profile("sm90_nvidia_h20_78sm_ep8")
    variants = hm.variants_from_doc(doc)
    dims = dict(E=256, K=8, H=3072, I=1024, mma_type="fp8xfp8", ep=8)
    vec = _vec(256, 8, 64, r_in=400, u_in=300)
    free = hm.select_from_vec(vec, 256, 8, hp, hw, variants, dims, guard_residual=0.0)
    guarded = hm.select_from_vec(vec, 256, 8, hp, hw, variants, dims, guard_residual=0.99)
    dname = next(v.name for v in variants if not v.env)
    # a 99% margin forces the compiled default regardless of predicted gain
    assert guarded[2] == dname
    assert free[1] <= guarded[1] + 1e-6


def test_unseen_shape_no_calibration():
    doc, hp, hw, variants = _load()
    # Kimi-K3: E896 K16 H7168 I3072, EP4 — not in any calibration profile.
    dims = dict(E=896, K=16, H=7168, I=3072, mma_type=PREC, ep=4)
    vec = _vec(896, 4, 32, r_in=2000, u_in=1500)
    idx, pred, name = hm.select_from_vec(vec, 896, 4, hp, hw, variants, dims,
                                         guard_residual=doc.get("guard_residual", 0.0))
    assert pred > 0 and name == variants[idx].name


def test_periodic_dispatch_hwmodel_source():
    doc, hp, hw, variants = _load()
    dims = dict(E=256, K=8, H=3072, I=1024, mma_type=PREC, ep=4, kernel_base="v2")
    var_cfgs = {v.name: cm.Variant(v.name, dict(v.env), v.block_m) for v in variants}
    from weave_moe.mega.config import WeaveConfig
    cfgs = {v.name: WeaveConfig.from_env(dict(v.env)) for v in variants}
    prof = cm.OpProfile(HW_ID, dict(dims), {}, variants, {})
    from weave_moe.mega.selector import _LoadedProfile
    lp = _LoadedProfile(profile=prof, path=Path("hwmodel.json"),
                        bms=tuple(hm._distinct_bms(variants)), variant_configs=cfgs,
                        digest="d", coeff_table=None,
                        variant_list=tuple(cfgs[v.name] for v in variants),
                        hwmodel=dict(hp=hp, hw=hw, variants=variants, dims=dims,
                                     guard_residual=doc.get("guard_residual", 0.0)))
    vec = _vec(256, 4, 64, r_in=400, u_in=300)
    idx, pred, name = periodic._select_vec(lp, vec, 256, 4, 2048, 0)
    assert name == variants[idx].name and pred > 0


def test_scale_hist_preserves_rows_and_active():
    # small token count must not collapse to an empty routing
    h = periodic._scale_hist([1] * 256, 16 * 8, 256)
    assert sum(h) == 128 and sum(1 for x in h if x > 0) == 128
    # concentrated heat stays concentrated
    assert periodic._scale_hist([100, 1, 1, 0], 8, 4) == [8, 0, 0, 0]
    assert periodic._scale_hist([0, 0], 8, 2) == [0, 0]


def test_decode_uses_sampled_heat():
    doc, hp, hw, variants = _load()
    dims = dict(E=256, K=8, H=3072, I=1024, mma_type=PREC, ep=4, kernel_base="v2")
    from weave_moe.mega.config import WeaveConfig
    from weave_moe.mega.selector import _LoadedProfile
    cfgs = {v.name: WeaveConfig.from_env(dict(v.env)) for v in variants}
    prof = cm.OpProfile(HW_ID, dict(dims), {}, variants, {})
    lp = _LoadedProfile(profile=prof, path=Path("hwmodel.json"),
                        bms=tuple(hm._distinct_bms(variants)), variant_configs=cfgs,
                        digest="d", coeff_table=None,
                        variant_list=tuple(cfgs[v.name] for v in variants),
                        hwmodel=dict(hp=hp, hw=hw, variants=variants, dims=dims,
                                     guard_residual=doc.get("guard_residual", 0.0)))
    eng = periodic.PeriodicEngine()
    # a hot prior sample at 2048 tokens: expert 0 dominates
    sv = [0] * (256 + 8)
    sv[0] = 2048 * 8
    balanced = eng._synthetic(lp, 64, 256, 8, 4, 0)
    sampled = eng._synthetic(lp, 64, 256, 8, 4, 0, sample_vec=sv, sample_tokens=2048)
    assert balanced[0] is not None and sampled[0] is not None
    # deterministic
    assert sampled == eng._synthetic(lp, 64, 256, 8, 4, 0, sample_vec=sv, sample_tokens=2048)


def test_deploy_provenance_b200():
    """Directly-measured B_mem is held fixed; unidentifiable coefficients are disabled."""
    doc, hp, hw, variants = _load()
    # B_mem == the measured grouped-stream bandwidth (hwprobe), pinned in the fit.
    assert hw.b_stream_gbps > 0
    assert abs(hp.b_mem - hw.b_stream_gbps) < 1e-3   # pinned to measured (vs fitted ~6272)
    # No comm-scatter candidate on Blackwell -> T_hoff inactive (zeroed).
    assert hp.t_hoff == 0.0
    # Epilogue fully hidden under TMEM drain -> exposed B_epi term inactive.
    assert hp.epi_hidden is True
    assert hp.hot_straggler == 0.0
    # T0 components measured directly (launch + grid barrier + cross-rank barrier); their sum
    # is a documented lower bound on the fitted T0 (the mega kernel pays more startup sync).
    assert hw.t_launch_us > 0 and hw.t_gridsync_us > 0 and hw.t_xsync_us > 0
    assert hp.t0 > hw.t_launch_us + hw.t_gridsync_us + hw.t_xsync_us


def test_h20_keeps_identified_comm_and_hot():
    doc = hm.load_deploy_doc("sm90_nvidia_h20_78sm_ep8", "fp8xfp8")
    hp = hm.HwParams.from_dict(doc)
    # H20 has comm-scatter candidates -> T_hoff is an identified interior fit, kept (not zeroed).
    assert hp.t_hoff > 0
    # Strictly unified V5: H20 uses real single-card measured curves (epilogue included -> epi_hidden=True).
    assert hp.epi_hidden is True
    # GOAL_SCHB: the per-config Hopper h_split multiplier is gone; the middle stage is the
    # three-stage timeline's single contention coefficient, bounded to [0, 0.5].
    assert 0.0 <= hp.c_cont <= 0.5


def test_epi_hidden_drops_exposed_term():
    import dataclasses
    doc, hp, hw, variants = _load()
    dims = dict(E=256, K=8, H=3072, I=1024, mma_type=PREC, ep=4)
    bms = hm._distinct_bms(variants)
    f = dict(experts=64, rows=4096, k_tiles={bm: 64 for bm in bms},
             u_in=3000, r_in=4000, hot_rows=0)
    v = variants[0]
    t_hidden = hm.predict_rank_us(v, f, dims, dataclasses.replace(hp, epi_hidden=True), hw)
    t_exposed = hm.predict_rank_us(v, f, dims,
                                   dataclasses.replace(hp, epi_hidden=False, b_epi=500.0), hw)
    assert t_exposed > t_hidden  # an exposed epilogue adds per-row writeback cost


def test_fit_fixes_measured_bmem():
    doc, hp, hw, variants = _load()
    dims = dict(E=256, K=8, H=3072, I=1024, mma_type=PREC, ep=4)
    bms = hm._distinct_bms(variants)
    pts = []
    for rows in (512, 4096, 16384):
        f = dict(experts=64, rows=rows, k_tiles={bm: max(1, rows // bm) for bm in bms},
                 u_in=rows, r_in=rows, hot_rows=0)
        for v in variants[:4]:
            pts.append(dict(variant=v.name, feat=f, dims=dims,
                            us=hm.predict_rank_us(v, f, dims, hp, hw)))
    hp2, stats = hm.fit_hwparams(pts, variants, hw, PREC, max_nfev=40)
    # GOAL_SCHB: B_mem is an EFFECTIVE streaming bandwidth anchored on the hwprobe grouped
    # stream read, searched in a bounded band around it (the mega kernel's weight pass does
    # not achieve exactly the microbenchmark's fraction).  The measurement is recorded.
    assert 0.5 * hw.b_stream_gbps <= hp2.b_mem <= 2.0 * hw.b_stream_gbps
    assert abs(stats["measured"]["b_stream_gbps"] - hw.b_stream_gbps) < 1e-6
    assert hp2.t_hoff == 0.0                          # disabled (no comm-scatter)
    assert 0 in stats["measured_fixed"]


def test_every_deploy_doc_has_a_runtime_resolvable_l0_profile():
    """A deploy doc whose hw_id has no L0 profile in the *package* search path is dead weight.

    selector._load_hwmodel() warns and falls back to compiled_default, so the platform silently
    keeps the old behaviour while the LOO receipts (loo_study.hw_profile prefers
    results/costmodel/hwmodel/data/) still report hardware-model numbers.  Pin the runtime
    lookup itself, with no data/ fallback, so a staged-only profile cannot ship.
    """
    import json
    prof_dir = Path(cm.__file__).resolve().parent / "profiles"
    docs = sorted(prof_dir.glob("hwmodel__*.json"))
    assert docs, "no shipped hardware-model deploy docs"
    for p in docs:
        doc = json.loads(p.read_text(encoding="utf-8"))
        hw_id = doc["hw_id"]
        assert (prof_dir / f"hw__{hw_id}.json").is_file(), (
            f"{p.name}: L0 profile hw__{hw_id}.json is not in the package profiles dir")
        assert cm.find_hw_profile(hw_id) is not None, (
            f"{p.name}: costmodel.find_hw_profile({hw_id!r}) is None at runtime")
    # the manifest's hw section must describe exactly the profiles the package ships
    man = json.loads((REPO / "results" / "costmodel" / "hwmodel" / "manifest.json")
                     .read_text(encoding="utf-8"))
    listed = {v["file"] for v in man["hw"].values()}
    shipped = {p.name for p in prof_dir.glob("hw__*.json")}
    assert listed == shipped, f"manifest hw files {sorted(listed)} != shipped {sorted(shipped)}"


def test_deploy_doc_selected_by_kernel_base():
    """One hw_id x precision can serve two kernel bases; the base-specific doc must win."""
    import json
    import tempfile
    generic = {"schema": hm.HW_MODEL_SCHEMA, "precision": PREC, "variants": [], "tag": "generic"}
    with tempfile.TemporaryDirectory() as td:
        p_gen = Path(td) / f"hwmodel__{HW_ID}__{PREC}.json"
        p_v2 = Path(td) / f"hwmodel__{HW_ID}__{PREC}__v2.json"
        p_gen.write_text(json.dumps(generic), encoding="utf-8")
        assert hm.load_deploy_doc(HW_ID, PREC, override_dir=td)["tag"] == "generic"
        assert hm.load_deploy_doc(HW_ID, PREC, override_dir=td, kernel_base="v1")["tag"] == "generic"
        assert hm.deploy_doc_path(HW_ID, PREC, override_dir=td, kernel_base="v2") == p_gen
        p_v2.write_text(json.dumps(dict(generic, tag="v2")), encoding="utf-8")
        assert hm.load_deploy_doc(HW_ID, PREC, override_dir=td, kernel_base="v2")["tag"] == "v2"
        assert hm.load_deploy_doc(HW_ID, PREC, override_dir=td, kernel_base="v1")["tag"] == "generic"
        assert hm.load_deploy_doc(HW_ID, PREC, override_dir=td)["tag"] == "generic"
        assert hm.deploy_doc_path(HW_ID, PREC, override_dir=td, kernel_base="v2") == p_v2


def test_hwmodel_dims_carry_kernel_base():
    """The residual guard asks the host heuristic for BLOCK_M; that query only answers for v2,
    so the hw-model dims must carry the buffer's kernel_base (else the guard silently no-ops).

    The base comes from ``buffer_kernel_base`` -- the single mapping the costmodel loader uses.
    A raw ``getattr(sym_buffer, "kernel_base", "v1")`` reads an upstream-v2 buffer as v1, which
    both mis-queries the guard and resolves the retired v1 document for it.
    """
    import inspect
    from types import SimpleNamespace
    from weave_moe.mega import selector
    src = inspect.getsource(selector.RuntimeSelector._load_hwmodel)
    assert "kernel_base" in src
    assert "buffer_kernel_base(sym_buffer)" in src
    sel = selector.RuntimeSelector()
    hw = SimpleNamespace(hw_id="sm103_nvidia_b300_148sm_ep4", family="blackwell", ep=4)
    shape = dict(num_experts=256, num_topk=8, hidden=2048, intermediate_hidden=512,
                 num_shared_experts=0)
    loaded, _ = sel._load_hwmodel(hw, SimpleNamespace(**shape, kernel_base="v2"), "fp8xfp4")
    assert loaded is not None and loaded.hwmodel["dims"]["kernel_base"] == "v2"
    # v2_sgl has no study of its own for B300 fp8xfp4, and the generic doc there is the
    # retired v1 study, so an upstream-v2 buffer must keep compiled_default.  Reusing the
    # same selector also pins the plan cache being keyed by base (the v2 plan above must
    # not be handed to a v2_sgl buffer).
    loaded_sgl, distrust_sgl = sel._load_hwmodel(
        hw, SimpleNamespace(**shape, upstream_v2_base=True), "fp8xfp4")
    assert loaded_sgl is None and distrust_sgl is None


def test_generic_deploy_doc_never_steers_another_kernel_base():
    """The generic doc is the only study for most hw_id x precision pairs, so it serves every
    base; once a base-specific sibling exists it is another kernel's measurements instead."""
    import json
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        generic = {"schema": hm.HW_MODEL_SCHEMA, "precision": PREC, "variants": [], "tag": "generic"}
        (Path(td) / f"hwmodel__{HW_ID}__{PREC}.json").write_text(json.dumps(generic), encoding="utf-8")
        assert hm.load_deploy_doc(HW_ID, PREC, override_dir=td, kernel_base="v2")["tag"] == "generic"
        assert hm.load_deploy_doc(HW_ID, PREC, override_dir=td, kernel_base="v2_sgl")["tag"] == "generic"
        (Path(td) / f"hwmodel__{HW_ID}__{PREC}__v2.json").write_text(
            json.dumps(dict(generic, tag="v2")), encoding="utf-8")
        assert hm.load_deploy_doc(HW_ID, PREC, override_dir=td, kernel_base="v2")["tag"] == "v2"
        assert hm.load_deploy_doc(HW_ID, PREC, override_dir=td, kernel_base="v2_sgl") is None
        assert hm.deploy_doc_path(HW_ID, PREC, override_dir=td, kernel_base="v2_sgl").name == (
            f"hwmodel__{HW_ID}__{PREC}__v2_sgl.json")
        # v1 is the generic document's own base, so it still resolves.
        assert hm.load_deploy_doc(HW_ID, PREC, override_dir=td, kernel_base="v1")["tag"] == "generic"


def test_distrust_evidence_matching():
    doc = {"distrust_shapes": [dict(E=256, K=6, H=4096, I=2048, holdout_over_cd=1.032)]}
    assert hm.distrust_evidence(doc, dict(E=256, K=6, H=4096, I=2048))["holdout_over_cd"] == 1.032
    # any of E/K/H/I differing -> no match (normal residual guard applies)
    for d in (dict(E=256, K=8, H=4096, I=2048), dict(E=256, K=6, H=2048, I=2048),
              dict(E=256, K=6, H=4096, I=1024), dict(E=128, K=6, H=4096, I=2048)):
        assert hm.distrust_evidence(doc, d) is None
    assert hm.distrust_evidence({}, dict(E=256, K=6, H=4096, I=2048)) is None
    assert hm.distrust_evidence({"distrust_shapes": []}, dict(E=256, K=6, H=4096, I=2048)) is None


def test_distrust_shapes_from_folds():
    folds = [
        dict(held_out="a", holdout_summary=dict(geomean_over_cd=0.95)),   # beats cd -> trusted
        dict(held_out="b", holdout_summary=dict(geomean_over_cd=1.03)),   # loses -> distrusted
        dict(held_out="c", holdout_summary=dict(geomean_over_cd=None)),   # no holdout -> trusted
        dict(held_out="d", holdout_summary=dict(geomean_over_cd=1.001)),  # marginal loss -> distrusted
    ]
    dims = {"a": dict(E=1, K=1, H=1, I=1), "b": dict(E=2, K=2, H=2, I=2),
            "c": dict(E=3, K=3, H=3, I=3), "d": dict(E=4, K=4, H=4, I=4)}
    out = hm.distrust_shapes_from_folds(folds, lambda h: dims[h])
    assert [s["held_out"] for s in out] == ["b", "d"]
    assert out[0]["E"] == 2 and out[0]["holdout_over_cd"] == 1.03


def test_selector_distrust_keeps_default_zero_overhead():
    """A distrusted shape returns no plan (loaded=None) + evidence, so the selector keeps
    compiled_default with zero routing sampling; a trusted shape still builds a plan."""
    import json
    import tempfile
    from types import SimpleNamespace
    from weave_moe.mega import config as cfgmod, selector
    hw = SimpleNamespace(hw_id="sm103_nvidia_b300_148sm_ep4", family="blackwell", ep=4)
    base_doc = hm.load_deploy_doc(hw.hw_id, "fp8xfp4", kernel_base="v2")
    assert base_doc is not None
    # Synthesize a deploy doc with one distrusted shape in an isolated override dir so the
    # distrust mechanism stays locked even after B300 EP4 upgraded to Scheme B (0 distrusted).
    with tempfile.TemporaryDirectory() as td:
        d_doc = dict(base_doc, distrust_shapes=[
            dict(E=256, K=6, H=4096, I=2048, held_out="dskv4-flash", holdout_over_cd=1.032)
        ])
        (Path(td) / "hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4__v2.json").write_text(
            json.dumps(d_doc), encoding="utf-8")
        sel = selector.RuntimeSelector(startup_env=cfgmod.StartupEnv(costmodel_dir=td, costmodel_lag=0))
        buf_d = SimpleNamespace(num_experts=256, num_topk=6, hidden=4096, intermediate_hidden=2048,
                                num_shared_experts=0, kernel_base="v2")
        loaded, distrust = sel._load_hwmodel(hw, buf_d, "fp8xfp4")
        assert loaded is None and distrust is not None and distrust["E"] == 256
        # Qwen3.5-35B (256,8,2048,512) is trusted -> a real plan is built.
        buf_t = SimpleNamespace(num_experts=256, num_topk=8, hidden=2048, intermediate_hidden=512,
                                num_shared_experts=0, kernel_base="v2")
        loaded_t, distrust_t = sel._load_hwmodel(hw, buf_t, "fp8xfp4")
        assert loaded_t is not None and distrust_t is None
        sel._get_hw = lambda sb: hw
        sel._load_profile = lambda *a, **k: None
        src, digest, lp = sel._plan(buf_d, "fp8xfp4")
        assert src == "hwmodel" and lp is None and digest.endswith(":hwmodel-distrust")
        src_t, _, lp_t = sel._plan(buf_t, "fp8xfp4")
        assert src_t == "hwmodel" and lp_t is not None


def test_loo_docs_carry_distrust_envelope():
    """Deploy + LOO docs carry the distrust list derived from the guarded LOO holdout verdict."""
    import json
    hwdir = REPO / "results" / "costmodel" / "hwmodel"
    study = json.loads((hwdir / "loo_report.json").read_text(encoding="utf-8"))
    for p in sorted(hwdir.glob("loo_*.json")):
        if p.name in ("loo_report.json", "loo_guard02.json"):
            continue
        study.update(json.loads(p.read_text(encoding="utf-8")))
    sys.path.insert(0, str(hwdir))
    import loo_study as L
    for sub, plat, fn in (("b200", "b200", f"hwmodel__sm100_nvidia_b200_152sm_ep4__{PREC}.json"),
                          ("b300v2_fp8", "b300v2_fp8", f"hwmodel__sm103_nvidia_b300_148sm_ep4__{PREC}__v2.json")):
        mp = L.MANIFEST_PLAT[plat]
        prec, hw_id = L.PLATFORMS[plat]
        expect = hm.distrust_shapes_from_folds(
            study[plat]["folds"], lambda held: L.load_raw(mp, prec, held)["model"])
        deploy = json.loads((REPO / "weave_moe" / "mega" / "profiles" / fn).read_text(encoding="utf-8"))
        if plat == "b200":
            assert deploy.get("distrust_shapes") == expect, (plat, "deploy")
        else:
            # B300 EP4 v2 upgraded to Scheme B (no legacy p_tc/overlap_inv_p, 0 distrusted).
            assert deploy.get("default_preferred") is True
            assert deploy.get("distrust_shapes") == []
            assert "p_tc" not in deploy and "overlap_inv_p" not in deploy
        for d in sorted((hwdir / "loo_docs" / sub).iterdir()):
            doc = json.loads((d / fn).read_text(encoding="utf-8"))
            assert doc.get("distrust_shapes") == expect, (plat, d.name)


def test_loo_docs_match_their_study():
    """Every shipped LOO doc must be the fold of the study it claims to come from.

    apply_probe reverts the L0 profiles when the measured-constants gate rejects a pin, but the
    per-model docs are generated separately: a doc left over from the rejected fit would ship
    parameters the gate refused (this happened to the B300 v2 set, whose b_mem was the rejected
    measured pin).  Regenerating is `gen_loo_docs.py`; this contract keeps the two in step.
    """
    import json
    hwdir = REPO / "results" / "costmodel" / "hwmodel"
    study = json.loads((hwdir / "loo_report.json").read_text(encoding="utf-8"))
    for p in sorted(hwdir.glob("loo_*.json")):
        if p.name in ("loo_report.json", "loo_guard02.json"):
            continue
        study.update(json.loads(p.read_text(encoding="utf-8")))
    sys.path.insert(0, str(hwdir))
    import loo_study as L  # noqa: F401  (platform tables keep the doc naming in one place)
    checked = 0
    for sub, plat, fn in (("b200", "b200", f"hwmodel__sm100_nvidia_b200_152sm_ep4__{PREC}.json"),
                          ("b300_fp8", "b300_fp8", f"hwmodel__sm103_nvidia_b300_148sm_ep4__{PREC}.json"),
                          ("b300v2_fp8", "b300v2_fp8", f"hwmodel__sm103_nvidia_b300_148sm_ep4__{PREC}__v2.json")):
        folds = {f["held_out"]: f for f in study[plat]["folds"]}
        for d in sorted((hwdir / "loo_docs" / sub).iterdir()):
            doc = json.loads((d / fn).read_text(encoding="utf-8"))
            f = folds[doc["held_out_model"]]
            assert doc["guard_residual"] == f["loo_residual"], (sub, d.name, "guard")
            assert doc["fit_rms_rel"] == f["fit"]["rms_rel"], (sub, d.name, "rms")
            for k, v in f["hwparams"].items():
                assert doc[k] == v, (sub, d.name, k)
            assert doc["held_out_model"] not in doc["fit_models"], (sub, d.name)
            checked += 1
    assert checked >= 18, checked


if __name__ == "__main__":
    for fn in [test_select_from_vec_deterministic, test_guard_keeps_default_on_small_gain,
               test_unseen_shape_no_calibration, test_periodic_dispatch_hwmodel_source,
               test_scale_hist_preserves_rows_and_active, test_decode_uses_sampled_heat,
               test_deploy_provenance_b200, test_h20_keeps_identified_comm_and_hot,
               test_epi_hidden_drops_exposed_term, test_fit_fixes_measured_bmem,
               test_deploy_doc_selected_by_kernel_base, test_hwmodel_dims_carry_kernel_base,
               test_distrust_evidence_matching, test_distrust_shapes_from_folds,
               test_selector_distrust_keeps_default_zero_overhead, test_loo_docs_carry_distrust_envelope,
               test_loo_docs_match_their_study,
               test_every_deploy_doc_has_a_runtime_resolvable_l0_profile,
               test_generic_deploy_doc_never_steers_another_kernel_base]:
        fn()
        print("PASS", fn.__name__)
