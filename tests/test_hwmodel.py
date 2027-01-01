"""CPU contracts for the paper-style hardware cost model and its runtime fallback.

Pure Python (no torch / GPU): exercises hwmodel.select_from_vec, the residual-derived
compiled_default guard, the periodic._select_vec dispatch (costmodel vs hwmodel source),
and selection for a repo-external shape with no per-model calibration.
"""
import math
from dataclasses import replace

import pytest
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
    """Bundled hardware-model docs carry canonical ids and a well-formed distrust list."""
    import json
    prof_dir = Path(cm.__file__).resolve().parent / "profiles"
    docs = sorted(prof_dir.glob("hwmodel__*.json"))
    assert docs
    for p in docs:
        doc = json.loads(p.read_text(encoding="utf-8"))
        assert doc["schema"] == hm.HW_MODEL_SCHEMA, p.name
        assert "hw_id" in doc and doc["hw_id"] in p.name, p.name
        if "distrust_shapes" in doc:
            assert isinstance(doc["distrust_shapes"], list), p.name
            for entry in doc["distrust_shapes"]:
                assert set(("E", "K", "H", "I")) <= set(entry), p.name
                assert "holdout_over_cd" in entry, p.name
        if p.name.startswith("hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4__v2"):
            assert doc.get("default_preferred") is True
            assert doc.get("distrust_shapes") == []
            assert "p_tc" not in doc and "overlap_inv_p" not in doc


def test_loo_docs_match_their_study():
    """Every bundled deploy document is self-consistent with its L0 profile and curves."""
    import json
    prof_dir = Path(cm.__file__).resolve().parent / "profiles"
    docs = sorted(prof_dir.glob("hwmodel__*.json"))
    assert len(docs) >= 11
    for p in docs:
        doc = json.loads(p.read_text(encoding="utf-8"))
        assert doc.get("hw_id") and (prof_dir / f"hw__{doc['hw_id']}.json").is_file(), p.name
        variants = doc.get("variants") or []
        assert variants, p.name
        names = [v["name"] for v in variants]
        assert len(names) == len(set(names)), p.name
        for v in variants:
            assert int(v.get("block_m", 0)) > 0, (p.name, v.get("name"))
        hp = hm.HwParams.from_dict(doc)
        assert hp.hw_id == doc["hw_id"]


def test_amd_fast_py_selector_exact_zero_bit_parity():
    """Pre-unpacked _select_amd_rows_py matches exact predict_features to 0 bits."""
    from weave_moe.mega.features import reduce_routing_vec, rows_to_feature_dicts

    prof = Path(cm.__file__).resolve().parent / "profiles"
    doc = hm.load_deploy_doc("gfx942_amd_instinct_mi308x_80cu_ep8", "fp8xfp8")
    hw = hm.load_hw_profile(prof / "hw__gfx942_amd_instinct_mi308x_80cu_ep8.json")
    hp = hm.HwParams.from_dict(doc)
    dims = {"E": 256, "K": 8, "H": 2048, "I": 512, "ep": 8, "mma_type": "fp8xfp8"}
    variants = hm.filter_legal_variants(hm.variants_from_doc(doc), dims, "cdna3")
    table = hm.pack_hw_table(hp, hw, variants, dims)

    vec_u = [32] * 256 + [896] * 8 + [112] * 8
    vec_s = [200 if i % 8 == 0 else 4 for i in range(256)] + [700] * 8 + [96] * 8
    for vec in (vec_u, vec_s):
        idx_fast, pred_fast, elapsed_s = hm.select_hw_table_vec(table, vec, 256, 8)
        rows = reduce_routing_vec(vec, 256, 8, table.bms)
        feats = rows_to_feature_dicts(rows, table.bms)
        ref_preds = [hm.predict_features(v, feats, dims, hp, hw) for v in variants]
        ref_idx = min(range(len(ref_preds)), key=lambda i: ref_preds[i])
        assert idx_fast == ref_idx
        assert abs(pred_fast - ref_preds[ref_idx]) == 0.0
        assert elapsed_s >= 0.0


def test_amd_kernarg_strong_ref_cache_contract():
    """AMD kernarg cache keeps strong object references (no bare id() reuse)."""
    import types
    from weave_moe.backends.amd.runtime import AMDEP8Runtime

    rt = AMDEP8Runtime.__new__(AMDEP8Runtime)
    rt._last_kernarg_state = None
    calls = []
    rt.pool = types.SimpleNamespace(set_kernarg=lambda e, k: calls.append((e, k)))
    entry_a, entry_b = {"co_sha256": "aaa"}, {"co_sha256": "bbb"}
    ka1, ka2 = bytearray(64), bytearray(64)

    def maybe_install(entry, kernarg, ctx_key):
        prev = getattr(rt, "_last_kernarg_state", None)
        if not (prev is not None and prev[0] is entry
                and prev[1] == entry["co_sha256"]
                and prev[2] is kernarg and prev[3] == ctx_key):
            rt.pool.set_kernarg(entry, kernarg)
            rt._last_kernarg_state = (entry, entry["co_sha256"], kernarg, ctx_key)

    maybe_install(entry_a, ka1, ("k1",))
    maybe_install(entry_a, ka1, ("k1",))
    assert len(calls) == 1
    maybe_install(entry_a, ka2, ("k1",))
    assert len(calls) == 2
    maybe_install(entry_b, ka2, ("k1",))
    assert len(calls) == 3
    maybe_install(entry_b, ka2, ("k2",))
    assert len(calls) == 4


def test_sparse_decode_only_on_non_adaptive_hwmodel_default():
    """Cold sparse decode (0 < S*K < E) evaluates sparse uniform routing only when the
    hwmodel's compiled default is fixed-BM (Hopper h_split), never overriding Blackwell
    dynamic hostbm or CDNA3 5-tier adaptive defaults."""
    import types
    from weave_moe.mega import periodic

    hist, r_in, u_in = periodic._sparse_uniform_vec(16, 256, 8, 8)
    assert sum(hist) == 128
    assert sum(1 for x in hist[:32] if x > 0) == 13
    assert r_in == [14] * 8
    assert u_in == [9] * 8

    hopper_loaded = types.SimpleNamespace(hwmodel={
        "variants": [types.SimpleNamespace(env={}, adaptive_plan=False)]
    })
    blackwell_loaded = types.SimpleNamespace(hwmodel={
        "variants": [types.SimpleNamespace(env={"WEAVE_GEMM1_CONFIG": "16:8:128"}, adaptive_plan=False)]
    })
    cdna3_loaded = types.SimpleNamespace(hwmodel={
        "variants": [types.SimpleNamespace(env={}, adaptive_plan=True)]
    })
    assert periodic._hwmodel_has_adaptive_default(hopper_loaded) is False
    assert periodic._hwmodel_has_adaptive_default(blackwell_loaded) is True
    assert periodic._hwmodel_has_adaptive_default(cdna3_loaded) is True
    assert periodic._hwmodel_has_adaptive_default(types.SimpleNamespace(hwmodel=None)) is True


def test_h20_cold_decode_conserves_rows_with_per_expert_remainder(monkeypatch):
    """S=127 must pass all 1016 rows to selection, not floor to 3 rows/expert (768)."""
    import types

    doc = hm.load_deploy_doc("sm90_nvidia_h20_78sm_ep8", "fp8xfp8")
    variants = hm.variants_from_doc(doc)
    cfg = object()
    loaded = types.SimpleNamespace(hwmodel={"variants": variants}, variant_list=(cfg,))
    seen = []

    def capture_select_vec(_loaded, vec, E, W, global_tokens, cap):
        seen.append(list(vec))
        return 0, 1.0, "captured"

    monkeypatch.setattr(periodic, "_select_vec", capture_select_vec)
    res = periodic.PeriodicEngine()._synthetic(loaded, 127, 256, 8, 8, 0)

    assert res[0] is cfg and len(seen) == 1
    hist, r_in, u_in = periodic._sparse_uniform_vec(127, 256, 8, 8)
    assert seen[0] == hist + r_in + u_in
    assert sum(seen[0][:256]) == 127 * 8
    assert all(0 < u < r for u, r in zip(u_in, r_in))
    # Exact divisibility does not imply that every assignment needs a
    # distinct token transfer. Price unique owners on both sides of the boundary.
    periodic.PeriodicEngine()._synthetic(loaded, 128, 256, 8, 8, 0)
    assert sum(seen[1][:256]) == 1024
    assert seen[1][256:264] == [112] * 8
    assert all(0 < u < 112 for u in seen[1][264:])


def test_b200_adaptive_cold_sparse_decode_stays_default(monkeypatch):
    """The remainder fix must not make adaptive sparse decode override the host default."""
    import types

    _doc, _hp, _hw, variants = _load()
    loaded = types.SimpleNamespace(hwmodel={"variants": variants}, variant_list=(None,))

    def unexpected_select_vec(*args):
        raise AssertionError("adaptive sparse decode must not select a variant")

    monkeypatch.setattr(periodic, "_select_vec", unexpected_select_vec)
    res = periodic.PeriodicEngine()._synthetic(loaded, 16, 256, 8, 4, 0)
    assert res[:2] == (None, "hwmodel")


def _hopper_mixed_dedup_case():
    hw_id = "sm90_nvidia_h20_78sm_ep8"
    doc = hm.load_deploy_doc(hw_id, "fp8xfp8", kernel_base="v1")
    assert doc is not None
    hp = hm.HwParams.from_dict(doc)
    hw = cm.find_hw_profile(hw_id)
    dims = dict(E=256, K=8, H=2048, I=512, mma_type="fp8xfp8", ep=8)
    candidates = [v for v in hm.variants_from_doc(doc)
                  if v.name == "h16x32+comm+dw8"]
    assert len(candidates) == 1
    return hp, hw, candidates[0], dims


def test_hopper_overlay_is_opt_in_and_never_replaces_a_profile(tmp_path):
    from weave_moe.costmodel.hopper_profile import calibrated_profile, export_profile

    hw_id = "sm90_nvidia_h20_78sm_ep8"
    original = hm.load_deploy_doc(hw_id, "fp8xfp8", kernel_base="v1")
    directory = tmp_path / "h20"
    path = export_profile(directory)
    actual = hm.load_deploy_doc(hw_id, "fp8xfp8", override_dir=str(directory), kernel_base="v1")
    assert actual == calibrated_profile()
    assert actual["variants"][:len(original["variants"])] == original["variants"]
    assert len(actual["variants"]) == len(original["variants"]) + 10
    assert actual["guard_residual"] == original["guard_residual"]
    for term in ("t_fused_us", "t_split_us"):
        assert actual["t0"] + actual[term] == pytest.approx(original["t0"] + original[term])
    assert hm.load_deploy_doc(hw_id, "fp8xfp8", kernel_base="v1") == original
    path.write_bytes(b"operator profile")
    with pytest.raises(FileExistsError):
        export_profile(directory)
    assert path.read_bytes() == b"operator profile"


def test_hopper_overlay_packed_and_direct_prices_agree():
    from weave_moe.costmodel.hopper_profile import calibrated_profile

    doc = calibrated_profile()
    _, hw, _, dims = _hopper_mixed_dedup_case()
    dims["kernel_base"] = "v1"
    hp = hm.HwParams.from_dict(doc)
    legal = hm.filter_legal_variants(hm.variants_from_doc(doc), dims, hp.family)
    table = hm.pack_hw_table(hp, hw, legal, dims)
    assert "h32x64+comm+dw8+dd0" in table.names
    assert len(set(table.names)) == len(table.names)
    for counts in ([32] * 256, [64, 0] * 128, [96, 32, 0, 0] * 64):
        vec = counts + [896] * 16
        idx, time, name = hm.select_from_vec(vec, 256, 8, hp, hw, legal, dims)
        other, predicted, _ = hm.select_hw_table_vec(table, vec, 256, 8)
        assert (idx, name) == (other, table.names[other])
        assert time == pytest.approx(predicted, rel=1e-12, abs=1e-12)


def test_dispatch_setup_mixed_hopper_w8_dedup_and_nonnegative():
    import dataclasses
    from weave_moe.costmodel._model_rank_coeffs import rank_coeffs
    hp, hw, v, dims = _hopper_mixed_dedup_case()
    empty_hp = dataclasses.replace(hp, split_dispatch_setup_us={})
    base = rank_coeffs(v, dims, empty_hp, hw)
    costs = {"w4": 1.0, "w4_dedup": 2.0, "w8": 4.0, "w8_dedup": 8.0}
    calibrated = rank_coeffs(
        v, dims, dataclasses.replace(hp, split_dispatch_setup_us=costs), hw)
    assert calibrated["t_head_fixed"] == base["t_head_fixed"] + 8.0
    import pytest
    for invalid in ({"w8_dedup": -8.0}, {"w4": math.inf}, {"w8": math.nan}, {"w2": 1.}, {"w8": True}):
        with pytest.raises(ValueError, match="split_dispatch_setup_us"):
            dataclasses.replace(hp, split_dispatch_setup_us=invalid)
    assert hm.HwParams.from_dict(dataclasses.replace(hp, split_dispatch_setup_us=costs).to_dict()).split_dispatch_setup_us == costs
    assert rank_coeffs(v, dims, dataclasses.replace(hp, split_dispatch_setup_us={"w8": 4.0}), hw) == base


def test_dispatch_setup_explicit_overrides_select_effective_key():
    import dataclasses
    from weave_moe.costmodel._model_rank_coeffs import rank_coeffs
    hp, hw, v, dims = _hopper_mixed_dedup_case()
    empty_hp = dataclasses.replace(hp, split_dispatch_setup_us={})
    costs = {"w4": 1.0, "w4_dedup": 2.0, "w8": 4.0, "w8_dedup": 8.0}
    from weave_moe.costmodel._model_hwparams import _comm_warps, _effective_dedup
    cases = (
        ({"WEAVE_DEDUP_MODE": "0"}, 8, "w8"),
        ({"WEAVE_DISPATCH_WARPS": "4"}, 4, "w4_dedup"),
        ({"WEAVE_DISPATCH_WARPS": "4", "WEAVE_DEDUP_MODE": "0"}, 4, "w4"),
    )
    for extra, warps, key in cases:
        variant = dataclasses.replace(v, env=dict(v.env, **extra))
        dedup = 0.0 if extra.get("WEAVE_DEDUP_MODE") == "0" else 1.0
        assert _comm_warps(variant, dims, hp) == warps
        assert _effective_dedup(variant, dims, hp) == dedup
        base = rank_coeffs(variant, dims, empty_hp, hw)["t_head_fixed"]
        got = rank_coeffs(
            variant, dims, dataclasses.replace(hp, split_dispatch_setup_us=costs), hw)
        assert got["t_head_fixed"] == base + costs[key]


def test_dispatch_setup_old_doc_roundtrip_and_rank_coeffs_equivalence():
    import dataclasses
    from weave_moe.costmodel._model_rank_coeffs import rank_coeffs
    hp, hw, v, dims = _hopper_mixed_dedup_case()
    old_doc = dict(hp.raw_doc)
    old_doc.pop("split_dispatch_setup_us", None)
    old_hp = hm.HwParams.from_dict(old_doc)
    assert old_hp.split_dispatch_setup_us == {}
    payload = old_hp.to_dict()
    assert "split_dispatch_setup_us" not in payload
    restored = hm.HwParams.from_dict(payload)
    assert restored.split_dispatch_setup_us == {}
    assert restored.to_dict() == payload
    assert rank_coeffs(v, dims, old_hp, hw) == rank_coeffs(v, dims, restored, hw)


def test_mixed_dispatch_setup_does_not_change_equal_tiles_or_default():
    import dataclasses
    from weave_moe.costmodel._model_rank_coeffs import rank_coeffs

    hp, hw, _, dims = _hopper_mixed_dedup_case()
    base = dataclasses.replace(hp, split_dispatch_setup_us={})
    adjusted = dataclasses.replace(base, split_dispatch_setup_us={
        "w4": 1.0, "w4_dedup": 2.0, "w8": 4.0, "w8_dedup": 8.0,
    })
    variants = [v for v in hm.variants_from_doc(hp.raw_doc) if v.block_m == v.bm2()]
    assert any(not v.env for v in variants) and any(v.env for v in variants)
    for v in variants:
        assert rank_coeffs(v, dims, base, hw) == rank_coeffs(v, dims, adjusted, hw)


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


@pytest.mark.parametrize(
    "value",
    [True, False, -0.1, 2.1, float("nan"), float("inf"), float("-inf"), "0.5", None],
)
def test_split_start_weight_passes_rejects_invalid(value):
    hp, _, _, _ = _hopper_mixed_dedup_case()
    with pytest.raises(ValueError):
        replace(hp, split_start_weight_passes=value)


def test_split_start_weight_passes_serialization():
    hp, _, _, _ = _hopper_mixed_dedup_case()

    assert hp.split_start_weight_passes == 0.0
    assert "split_start_weight_passes" not in hp.to_dict()

    configured = replace(hp, split_start_weight_passes=2.0)
    payload = configured.to_dict()
    assert payload["split_start_weight_passes"] == 2.0
    assert type(hp).from_dict(payload).split_start_weight_passes == 2.0


def test_split_start_weight_passes_linear_and_capped():
    from weave_moe.costmodel._model_rank_coeffs import rank_coeffs
    hp, hw, v, dims = _hopper_mixed_dedup_case()

    linear_hp = replace(hp, split_dispatch_setup_us={"w8_dedup": 1.0}, t_fused_us=100.0, split_start_weight_passes=0.0)
    linear_base = rank_coeffs(v, dims, linear_hp, hw)
    linear = rank_coeffs(
        v, dims, replace(linear_hp, split_start_weight_passes=0.25), hw
    )
    increment = linear_base["wpass_us"] * 0.25
    assert increment < 2.0 * linear_hp.t_fused_us
    assert linear["t_head_fixed"] - linear_base["t_head_fixed"] == pytest.approx(
        increment
    )

    capped_hp = replace(hp, split_dispatch_setup_us={"w8_dedup": 1.0}, t_fused_us=1e-4, split_start_weight_passes=0.0)
    capped_base = rank_coeffs(v, dims, capped_hp, hw)
    capped = rank_coeffs(
        v, dims, replace(capped_hp, split_start_weight_passes=2.0), hw
    )
    assert capped_base["wpass_us"] * 2.0 > 2e-4
    assert capped["t_head_fixed"] - capped_base["t_head_fixed"] == pytest.approx(
        2e-4
    )


@pytest.mark.parametrize(
    "case", ["no_setup", "zero_fused", "non_hopper", "equal_bm", "compiled_default"]
)
def test_split_start_weight_passes_gating(case):
    from weave_moe.costmodel._model_rank_coeffs import rank_coeffs
    hp, hw, v, dims = _hopper_mixed_dedup_case()
    hp = replace(hp, split_dispatch_setup_us={"w8_dedup": 1.0}, t_fused_us=1.0, split_start_weight_passes=0.0)

    if case == "no_setup":
        hp = replace(hp, split_dispatch_setup_us={})
    elif case == "zero_fused":
        hp = replace(hp, t_fused_us=0.0)
    elif case == "non_hopper":
        hp = replace(hp, family="blackwell")
    elif case == "equal_bm":
        v = replace(v, block_m=v.bm2())
    else:
        v = replace(v, name="compiled_default", env={})

    baseline = rank_coeffs(v, dims, hp, hw)["t_head_fixed"]
    enabled = rank_coeffs(
        v, dims, replace(hp, split_start_weight_passes=2.0), hw
    )["t_head_fixed"]
    assert enabled == baseline
