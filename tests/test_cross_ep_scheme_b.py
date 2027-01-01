"""Cross-EP (EP2 / EP4 / EP8) and Opus-audit regression locks for Scheme B."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from weave_moe.mega import costmodel as cm, gemmcurve as gc, hwmodel as hm, sb_amd  # noqa: E402
from weave_test_doubles import FakeBuffer, install, load_mega  # noqa: E402

PROFILES = REPO / "weave_moe" / "costmodel" / "profiles"


def test_gemmcurve_is_ep_agnostic_across_ep2_ep4_ep8():
    for ep in (2, 4, 8):
        hid = f"sm103_nvidia_b300_148sm_ep{ep}"
        c = gc.GemmCurve.load(hid, 6144, 3072, "fp8xfp4")
        assert c is not None, f"missing single-card curve for {hid}"
        assert c.doc["probe"]["mode"] == "ep1_zero_comm"


def test_amd_curve_pool_is_ep_agnostic():
    for ep in (2, 4, 8):
        pool = sb_amd.load_curve_pool(f"gfx942_amd_instinct_mi308x_80cu_ep{ep}", "fp8xfp8")
        assert (6144, 3072) in pool, f"AMD curve pool missed (6144,3072) for EP{ep}"


def test_route_a_single_task_weighted_k_no_2x_overcount():
    # For H=6144, I=3072 -> n1=24 (K=6144), n2=24 (K=3072), k_avg=4608 (NOT H+I=9216).
    cfg = dict(BM=128, BN=128, BK=128, MAIN_STAGES=6, EPI_M=32, EPI_STAGES=2)
    r = gc.route_a_tau_us(6144, 3072, cfg, 148, 1500.0, 6692.0, 6595.0, 0.53125, 1.03125, 2.0)
    # 128 * 256 * 2 * 4608 = 301,989,888 FLOPs on 1 cluster (20.27 TFLOP/s, util=0.5) => ~29.8 us
    assert 20.0 < r["t_tc_us"] < 40.0, f"unexpected single-task Route A t_tc_us={r['t_tc_us']}"


def test_scheme_b_b300_h20_deploy_docs_cover_ep2_ep4_ep8():
    # B300 EP2 & EP4 have direct refitted v2 docs; EP8 resolves via silicon sibling fallback.
    # R26-3/5/6 restored explicit legal WEAVE_REG_PULL_BYTES arms alongside SMEM arms:
    # every RP arm must obey Blackwell legality (dw8 -> rp <= 2048; dedup=1 -> rp == 0).
    for ep in (2, 4, 8):
        hid = f"sm103_nvidia_b300_148sm_ep{ep}"
        doc = hm.load_deploy_doc(hid, "fp8xfp4", kernel_base="v2")
        assert doc is not None and doc.get("default_preferred") is True, hid
        assert "p_tc" not in doc and "overlap_inv_p" not in doc, hid
        rp_variants = [v for v in doc["variants"] if "WEAVE_REG_PULL_BYTES" in (v.get("env") or {})]
        assert rp_variants, f"{hid}: expected explicit legal WEAVE_REG_PULL_BYTES arms"
        for v in rp_variants:
            env = v["env"]
            rp = int(env["WEAVE_REG_PULL_BYTES"])
            dw = int(env.get("WEAVE_DISPATCH_WARPS", 4))
            dedup = int(env.get("WEAVE_DEDUP_MODE", 0))
            assert rp > 0 and (dw != 8 or rp <= 2048) and (dedup != 1), (hid, v["name"], env)
        assert any(v["name"] == "bm256" for v in doc["variants"]), hid
        # v2_sgl must remain strictly isolated (never steered by v1 generic or v2 doc).
        assert hm.load_deploy_doc(hid, "fp8xfp4", kernel_base="v2_sgl") is None, hid
    # H20 EP2/EP4 keep Scheme B layout="sb"; H20 EP8 uses strictly unified V5 (measured gemm__sm90_* curves).
    for ep in (2, 4, 8):
        hid = f"sm90_nvidia_h20_78sm_ep{ep}"
        doc = hm.load_deploy_doc(hid, "fp8xfp8", kernel_base="v1")
        assert doc is not None and doc.get("default_preferred") is True, hid
        if ep == 8:
            assert doc.get("unified_tile") is True and doc.get("epi_hidden") is True
            assert (PROFILES / "gemm__sm90_nvidia_h20_78sm_ep8__8192_2048_fp8xfp8.json").is_file()
        else:
            assert doc.get("layout") == "sb"
            assert "measured_pool_derived" in doc["evidence"]["gemm_source"]
        hw = cm.find_hw_profile(hid)
        assert hw is not None, f"missing L0 hw profile for {hid}"


def test_amd_xgmi_hwprobe_scaling_ep2_ep4_ep8_and_explicit_l2():
    b_ins = []
    for ep in (2, 4, 8):
        hw = cm.find_hw_profile(f"gfx942_amd_instinct_mi308x_80cu_ep{ep}")
        assert hw is not None, f"missing AMD EP{ep} hwprobe"
        b_ins.append(hw.b_in(80, 4))
    assert b_ins[0] < b_ins[1] < b_ins[2], f"expected xGMI b_in scaling EP2<EP4<EP8, got {b_ins}"
    doc = hm.load_deploy_doc("gfx942_amd_instinct_mi308x_80cu_ep8", "fp8xfp8")
    assert doc is not None and int(doc["l2_bytes"]) == 256 * 1024 * 1024
    # No broken _HOST_SELECTOR import in sb_amd
    assert "_HOST_SELECTOR" not in (REPO / "weave_moe" / "costmodel" / "model.py").read_text(encoding="utf-8")
    assert "_HOST_SELECTOR" not in (REPO / "weave_moe" / "costmodel" / "tiles.py").read_text(encoding="utf-8")


def _fingerprint_for(hw_id: str):
    fpmod = load_mega()["fingerprint"]
    ep = int(hw_id.rsplit("_ep", 1)[1])
    for maj, mnr, name, sms, gcn in (
        (9, 0, "NVIDIA H20", 78, ""),
        (10, 0, "NVIDIA B200", 152, ""),
        (10, 3, "NVIDIA B300", 148, ""),
        (9, 4, "AMD Instinct MI308X", 80, "gfx942"),
    ):
        hw = fpmod.HardwareFingerprint(maj, mnr, name, sms, 232448, 52428800, ep, gcn)
        if hw.hw_id == hw_id:
            return hw
    return None


def test_runtime_selector_clean_install_b300_ep4_and_h20_ep4_ep8():
    M = load_mega()
    cfgmod = M["config"]
    sel = M["selector"]

    cases = [
        ("sm103_nvidia_b300_148sm_ep4", "fp8xfp4", "v2", 128, 4, 6144, 3072),
        ("sm90_nvidia_h20_78sm_ep4", "fp8xfp8", "v1", 128, 4, 6144, 3072),
        ("sm90_nvidia_h20_78sm_ep8", "fp8xfp8", "v1", 512, 10, 4096, 1024),
    ]
    for hid, mma, kb, E, K, H, I in cases:
        hw = _fingerprint_for(hid)
        assert hw is not None
        with tempfile.TemporaryDirectory() as empty:
            startup = cfgmod.StartupEnv(costmodel_dir=empty, costmodel_lag=0)
            s = sel.RuntimeSelector(startup_env=startup, hw_querier=lambda ep, dev=None: hw)
            topk = [[(t * 7 + j) % E for j in range(K)] for t in range(128)]
            buf = FakeBuffer(topk, E, hw.ep, 0, hidden=H, intermediate_hidden=I, num_shared_experts=0)
            buf.kernel_base = kb
            with install(all_reduce=lambda v, op=None, group=None: None):
                res = s.select(buf, 128, mma, site=f"cross-ep-{hid}")
            assert res.source == "hwmodel", (hid, res)
            assert res.variant is not None and res.predicted_us is not None and res.predicted_us > 0


def test_b300_per_expert_tau_unbiased_bm16_and_dedup_scatter():
    import struct
    for ep in (2, 4):
        hid = f"sm103_nvidia_b300_148sm_ep{ep}"
        doc = hm.load_deploy_doc(hid, "fp8xfp4", kernel_base="v2")
        assert doc is not None
        assert doc.get("per_expert_tau") is True and doc.get("additive_reload") is True
        assert float(doc.get("hot_straggler", 0.0)) == 0.0
        assert float(doc.get("kappa_l2", 0.0)) >= 0.25
        assert 0.0 <= float(doc.get("s_sm", 0.0)) <= 0.15
        assert float(doc.get("guard_residual", 0.0)) == 0.0
    # compiled_default must never shadow bm16 in by_partial!
    c8 = gc.GemmCurve.load("sm103_nvidia_b300_148sm_ep2", 8192, 2048, "fp8xfp4")
    assert c8 is not None
    assert not c8.by_partial["16:128:128:8:2"].get("shape_adaptive_bm", False)
    # Per-expert exact sum_e ceil(m_e/BM)*tau(m_e) distinguishes skewed vs uniform with same rows & K
    doc = hm.load_deploy_doc("sm103_nvidia_b300_148sm_ep2", "fp8xfp4", kernel_base="v2")
    hp = hm.HwParams.from_dict(doc)
    hw = cm.find_hw_profile("sm103_nvidia_b300_148sm_ep2")
    v240 = cm.Variant("bm240", {"WEAVE_GEMM1_CONFIG": "240:40:128", "WEAVE_GEMM2_CONFIG": "240:40:128"}, 240)
    dims = dict(E=512, K=10, H=8192, I=2048, ep=2, mma_type="fp8xfp4", kernel_base="v2")
    tbl = hm.pack_hw_table(hp, hw, [v240], dims)
    # Uniform: 20 active experts * 120 rows = 2400 rows, K=20 tiles (all m_e=120)
    h_uni = [120] * 20 + [0] * (512 - 20) + [500, 0, 500, 0]
    # Skewed: 10 experts * 239 rows + 10 experts * 1 row = 2400 rows, K=20 tiles!
    h_skw = [239] * 10 + [1] * 10 + [0] * (512 - 20) + [500, 0, 500, 0]
    u_vec = hm.select_hw_table_vec(tbl, h_uni, 512, 2, guard_residual=0.0)
    s_vec = hm.select_hw_table_vec(tbl, h_skw, 512, 2, guard_residual=0.0)
    assert u_vec[1] != s_vec[1], "per-expert tau must distinguish skewed vs uniform routing"
    s_ref = hm.select_from_vec(h_skw, 512, 2, hp, hw, [v240], dims, guard_residual=0.0)
    assert struct.pack("<d", s_vec[1]) == struct.pack("<d", s_ref[1])
    # Dedup=1 must reduce T_pull (u_in) without reducing T_scat (r_in)!
    v_dd0 = cm.Variant("bm80", {"WEAVE_GEMM1_CONFIG": "80:8:128", "WEAVE_GEMM2_CONFIG": "80:8:128"}, 80)
    v_dd1 = cm.Variant("bm80+dd1", {"WEAVE_GEMM1_CONFIG": "80:8:128", "WEAVE_GEMM2_CONFIG": "80:8:128",
                                    "WEAVE_DEDUP_MODE": "1"}, 80)
    f = dict(experts=100, rows=2000, k_tiles={80: 100}, r_in=1600, u_in=200, hot_rows=40,
             hist=[20] * 100 + [0] * 156)
    t0 = hm.predict_rank_terms(v_dd0, f, dims, hp, hw)
    t1 = hm.predict_rank_terms(v_dd1, f, dims, hp, hw)
    assert t1["T_pull"] < t0["T_pull"]
    assert abs(t1["T_scat"] - t0["T_scat"]) < 1e-12


def test_amd_mi308x_physical_params_and_monotonic_5tier_curves():
    import struct
    hid = "gfx942_amd_instinct_mi308x_80cu_ep8"
    doc = hm.load_deploy_doc(hid, "fp8xfp8")
    assert doc is not None
    hw = cm.find_hw_profile(hid)
    assert 0.0 < float(doc["b_mem"]) <= hw.b_hbm_gbps * 1.001
    assert 100.0 <= float(doc["b_combine"]) <= 600.0
    assert float(doc["w_stream_eff"]) == 1.0
    assert float(doc["t_tail"]) == 0.0
    assert 0.10 <= float(doc["kappa_l2"]) <= 1.00
    assert float(doc["alpha_wave"]) >= 0.01
    assert float(doc["default_comp_factor"]) == 1.0
    assert int(doc["l2_bytes"]) == 256 * 1024 * 1024
    for sp, val in doc["cu_comp_eff"].items():
        assert 0.35 <= float(val) <= 1.5, (sp, val)
    for sp, val in doc["cu_out_eff"].items():
        assert 0.05 <= float(val) <= 1.0, (sp, val)
    hp = sb_amd.HwParams.from_dict(doc)
    v_auto = cm.Variant("auto", {}, 64, 64, adaptive_plan=True)
    _, _, (af1, ae1, af2, ae2) = sb_amd._resolve_gemm(v_auto, dict(H=8192, I=2048), hp, hw)
    assert all(ae1[i] <= ae1[i + 1] for i in range(4)), ae1
    assert all(ae2[i] <= ae2[i + 1] for i in range(4)), ae2
    vs = sb_amd.variants_from_doc(doc)
    dims = dict(E=256, K=8, H=2048, I=512, ep=8, mma_type="fp8xfp8")
    tbl = sb_amd.pack_hw_table(hp, hw, vs, dims)
    vec = [12] * 256 + [200] * 8 + [120] * 8
    a = sb_amd.select_hw_table_vec(tbl, vec, 256, 8, guard_residual=0.0)
    b = sb_amd.select_from_vec(vec, 256, 8, hp, hw, vs, dims, guard_residual=0.0)
    assert a[0] == b[0] and struct.pack("<d", a[1]) == struct.pack("<d", b[1])


def test_amd_big_tier_corr_clamps_extremes_nan_and_preserves_5tier_invariants():
    """_big_tier_corr must clamp to [0.25, 1.0], guard NaN/nonpositive, and keep both monotonicity laws."""
    import math
    hid = "gfx942_amd_instinct_mi308x_80cu_ep8"
    hw = cm.find_hw_profile(hid)
    hp = sb_amd.HwParams.from_dict(hm.load_deploy_doc(hid, "fp8xfp8"))
    # Extreme high spike (corr >> 1), extreme low (corr < 0.25), and NaN/nonpositive measurements.
    for big_us, expected_lo, expected_hi in (
        (9999.0, 1.0, 1.0),
        (50.5, 0.25, 0.25),
        (float("nan"), 1.0, 1.0),
        (-10.0, 1.0, 1.0),
    ):
        cfg = {
            "n_blk1": 4, "num_sms": 80,
            "points": [
                {"n_act": 1, "m": 64, "tiles": 1, "tiers": {"16": 0, "32": 0, "64": 1, "128": 0, "256": 0}, "gemm1_us": 50.0},
                {"n_act": 1, "m": 4096, "tiles": 16, "tiers": {"16": 0, "32": 0, "64": 0, "128": 0, "256": 16}, "gemm1_us": big_us},
            ],
        }
        c = sb_amd._big_tier_corr(cfg, "gemm1_us", 4.0, 80.0, 10.0, 15.0, 20.0, 0.01)
        assert math.isfinite(c) and expected_lo <= c <= expected_hi, (big_us, c)
    # Simultaneous 5-tier invariants across ALL 6 shipped MI308X shapes (non-decreasing tile time
    # and non-increasing per-row cost for big tiers, plus independent f64 not backward-amplified).
    v_auto = cm.Variant("auto", {}, 64, 64, adaptive_plan=True)
    v_f64 = cm.Variant("f64", {"WEAVE_ADAPT_BM": "0", "WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64"}, 64, 64)
    for H, I in ((2048, 512), (3072, 1024), (4096, 1024), (4096, 2048), (6144, 3072), (8192, 2048)):
        _, _, (af1, ae1, af2, ae2) = sb_amd._resolve_gemm(v_auto, dict(H=H, I=I), hp, hw)
        _, (tf1, te1, tf2, te2), _ = sb_amd._resolve_gemm(v_f64, dict(H=H, I=I), hp, hw)
        for ae in (ae1, ae2):
            assert all(ae[i] <= ae[i + 1] + 1e-12 for i in range(4)), (H, I, ae)
            assert ae[4] / 256.0 <= ae[3] / 128.0 + 1e-12 <= ae[2] / 64.0 + 1e-12, (H, I, ae)
        assert te2 <= ae2[2] * 1.05, (H, I, te2, ae2)


def test_amd_canonical_8wave_curve_preserves_ctas_comm_eff_and_fallback(monkeypatch):
    """0-8 and 8-0 share canonical 8-wave GEMM curves while keeping C=64, cu_in/out_eff, +w4-4, +bn2, and fallback."""
    hid = "gfx942_amd_instinct_mi308x_80cu_ep8"
    hw = cm.find_hw_profile(hid)
    hp = sb_amd.HwParams.from_dict(hm.load_deploy_doc(hid, "fp8xfp8"))
    v_auto = cm.Variant("auto", {}, 64, 64, adaptive_plan=True)
    v_08 = cm.Variant("auto+w0-8", {"WEAVE_CU_WAVE_SPLIT": "0-8", "WEAVE_DISPATCH_ACTIVE_SMS": "48"}, 64, 64, adaptive_plan=True)
    v_80 = cm.Variant("auto+ws8-0", {"WEAVE_CU_WAVE_SPLIT": "8-0"}, 64, 64, adaptive_plan=True)
    v_44 = cm.Variant("auto+ws4-4", {"WEAVE_CU_WAVE_SPLIT": "4-4"}, 64, 64, adaptive_plan=True)
    v_bn2 = cm.Variant("auto+bn2+w0-8", {"WEAVE_BN2_MODE": "128", "WEAVE_S2_NGROUP_MODE": "4", "WEAVE_CU_WAVE_SPLIT": "0-8"}, 64, 64, adaptive_plan=True)
    assert sb_amd._gemm_cfg_key(v_auto) == "auto"
    assert sb_amd._gemm_cfg_key(v_08) == "auto"
    assert sb_amd._gemm_cfg_key(v_80) == "auto"
    assert sb_amd._gemm_cfg_key(v_44) == "auto+w4-4"
    assert sb_amd._gemm_cfg_key(v_bn2) == "auto+bn2"
    # Synthetic curve with contradictory split slopes and reversed insertion order.
    def _mk_pts(te1, te2):
        return [{"n_act": 1, "m": 64 * t, "tiles": t, "tiers": {"16": 0, "32": 0, "64": t, "128": 0, "256": 0},
                 "gemm1_us": 40.0 + te1 * t * 4.0 / 80.0, "gemm2_us": 40.0 + te2 * t * 8.0 / 80.0}
                for t in (1, 16, 32, 64)]
    synth_curves = {
        "auto+w8-0": {"n_blk1": 4, "n_blk2": 8, "num_sms": 64, "te1": 5.0, "te2": 2.0},
        "a64+w8-0": {"n_blk1": 4, "n_blk2": 8, "num_sms": 64, "te1": 5.0, "te2": 2.0},
        "auto+w0-8": {"n_blk1": 4, "n_blk2": 8, "num_sms": 80, "te1": 99.0, "te2": 99.0},
        "a64+w0-8": {"n_blk1": 4, "n_blk2": 8, "num_sms": 80, "te1": 99.0, "te2": 99.0},
        "auto": {"n_blk1": 4, "n_blk2": 8, "num_sms": 80, "points": _mk_pts(20.0, 6.0)},
        "a16": {"n_blk1": 4, "n_blk2": 8, "num_sms": 80, "te1": 12.0, "te2": 4.0},
        "a32": {"n_blk1": 4, "n_blk2": 8, "num_sms": 80, "te1": 16.0, "te2": 5.0},
        "a64": {"n_blk1": 4, "n_blk2": 8, "num_sms": 80, "te1": 20.0, "te2": 6.0},
    }
    monkeypatch.setattr(sb_amd, "load_curve_pool", lambda _hid, _p: {(2048, 512): {"H": 2048, "I": 512, "curves": synth_curves}})
    dims = dict(E=256, K=8, H=2048, I=512, ep=8, mma_type="fp8xfp8")
    c_auto = sb_amd._variant_constants(v_auto, dims, hp, hw)
    c_08 = sb_amd._variant_constants(v_08, dims, hp, hw)
    c_80 = sb_amd._variant_constants(v_80, dims, hp, hw)
    assert c_auto["ad_lut"] == c_08["ad_lut"] == c_80["ad_lut"]
    assert c_auto["C"] == 80.0 and c_08["C"] == 80.0 and c_80["C"] == 64.0
    assert c_08["split"] == "0-8" and c_80["split"] == "8-0"
    assert c_08["b_in"] != c_auto["b_in"] or hp.cu_in_for("0-8") != 1.0
    # Fallback when canonical 'auto' is absent and only split-specific entry exists.
    split_only = {k: v for k, v in synth_curves.items() if k not in ("auto", "a16", "a32", "a64")}
    monkeypatch.setattr(sb_amd, "load_curve_pool", lambda _hid, _p: {(2048, 512): {"H": 2048, "I": 512, "curves": split_only}})
    _, _, (_, ae1_fb, _, _) = sb_amd._resolve_gemm(v_08, dims, hp, hw)
    assert ae1_fb[2] == 99.0


def test_cdna3_ep8_cta_drain_wave_and_fitter_bw_parity():
    """Verify M2 CDNA3 dispatch/scatter CTA & drain-wave schedule plus fitter/runtime parity."""
    import struct
    import pytest

    hid = "gfx942_amd_instinct_mi308x_80cu_ep8"
    hw = cm.find_hw_profile(hid)
    doc = hm.load_deploy_doc(hid, "fp8xfp8")
    hp = sb_amd.HwParams.from_dict(doc)
    variants = {v.name: v for v in sb_amd.variants_from_doc(doc)}
    expected = {
        "auto": (80, 80, 8),
        "auto+d64": (64, 80, 8),
        "auto+w0-8+d48": (48, 80, 8),
        "auto+w0-8+d48+vh8+epi": (48, 80, 4),
        "auto+w0-8+d48+vh8+comm": (48, 80, 4),
        "sw4": (80, 80, 4),
        "f64+sm0+d16": (16, 64, 8),
        "auto+ws8-0": (16, 80, 8),
    }
    for name, (exp_d, exp_s, exp_sw) in expected.items():
        v = variants[name]
        w = sb_amd._comm_warps(v)
        d_sms = sb_amd._active_sms(v, hw, w)
        s_sms = sb_amd._scatter_sms(v, hw, d_sms)
        s_warps = sb_amd._scatter_warps(v, hw, w)
        assert (d_sms, s_sms, s_warps) == (exp_d, exp_s, exp_sw), (name, d_sms, s_sms, s_warps)

    illegal = cm.Variant("illegal", {"WEAVE_SCATTER_WARPS": "4", "WEAVE_SCATTER_OWNER": "comm_only"}, 64, 64)
    with pytest.raises(ValueError, match="empty CDNA3 scatter wave intersection"):
        sb_amd._scatter_warps(illegal, hw, 4)

    # Non-CDNA3 (Hopper) dispatch/scatter rules remain untouched.
    hw_h20 = cm.find_hw_profile("sm90_nvidia_h20_78sm_ep8")
    v_h = cm.Variant("h_split", {}, 64, 64)
    w_h = sb_amd._comm_warps(v_h)
    exp_dh = hw_h20.dispatch_active_sms(w_h)
    assert sb_amd._active_sms(v_h, hw_h20, w_h) == (hw_h20.num_sms if exp_dh <= 0 else min(exp_dh, hw_h20.num_sms))
    assert sb_amd._scatter_sms(cm.Variant("d32", {"WEAVE_DISPATCH_ACTIVE_SMS": "32"}, 64, 64), hw_h20, 32) == 32
    assert sb_amd._scatter_warps(v_h, hw_h20, w_h) == w_h

    # Distinct 4-wave vs 8-wave comm_out_eff and non-unit v_head_in_eff must agree across
    # _variant_constants, packed select_hw_table_vec, and _fit_hwparams_amd.
    hp.comm_out_eff = {"4": 0.72, "8": 1.0}
    hp.v_head_in_eff = {"0": 1.0, "8": 0.85}
    dims = dict(E=256, K=6, H=4096, I=2048, ep=8, mma_type="fp8xfp8", kernel_base="v1")
    cand = [variants[k] for k in ("auto", "auto+d64", "auto+w0-8+d48",
                                  "auto+w0-8+d48+vh8+epi", "auto+w0-8+d48+vh8+comm", "sw4")]
    assert sb_amd._variant_constants(variants["sw4"], dims, hp, hw)["b_out"] < \
        sb_amd._variant_constants(variants["auto"], dims, hp, hw)["b_out"] * 0.8
    vec = [24] * 256 + [600] * 8 + [400] * 8
    tbl = sb_amd.pack_hw_table(hp, hw, cand, dims)
    idx_p, us_p, _ = sb_amd.select_hw_table_vec(tbl, vec, 256, 8, guard_residual=0.0)
    idx_r, us_r, _ = sb_amd.select_from_vec(vec, 256, 8, hp, hw, cand, dims, guard_residual=0.0)
    assert idx_p == idx_r and struct.pack("<d", us_p) == struct.pack("<d", us_r)

    feat = dict(experts=32, rows=768, k_tiles={64: 32}, r_in=600, u_in=400, hot_rows=32,
                mean_rows=768.0, tiers=[0, 32, 0, 0, 0], firsts=[0, 32, 0, 0, 0])
    pts = [{"variant": v.name, "ranks": [feat], "dims": dims,
            "us": sb_amd.predict_features(v, [feat], dims, hp, hw)} for v in cand]
    hp_fit, stats = sb_amd._fit_hwparams_amd(pts, cand, hw, "fp8xfp8", max_nfev=20, epi_hidden=True)
    assert set(hp_fit.comm_out_eff.keys()) == {"4", "8"}
    rels = [(sb_amd.predict_features(v, [feat], dims, hp_fit, hw) - pt["us"]) / pt["us"]
            for v, pt in zip(cand, pts)]
    rms = (sum(r * r for r in rels) / len(rels)) ** 0.5
    assert abs(rms - stats["rms_rel"]) < 1e-6, (rms, stats["rms_rel"])


def test_cdna3_kbatch_head_rows_boundaries_and_fitter_parity():
    """Astra R29 Item 3A: boundary checks for v_head in {0, 8, 63, 64, 65}, zero rows, head_rows=0."""
    import struct
    import pytest

    hw = cm.find_hw_profile("gfx942_amd_instinct_mi308x_80cu_ep8")
    doc = cm.load_deploy_doc(hw.hw_id, "fp8xfp8")
    hp = cm.HwParams.from_dict(doc)
    dims = dict(E=256, K=8, H=4096, I=2048, ep=8, mma_type="fp8xfp8", kernel_base="v1")

    # 1. Exact kBatch proportionality for v_head in {0, 8, 63, 64, 65} when head_rows > 0.
    hp.head_rows = 64.0
    for vh, want in ((0, 64.0), (8, 8.0), (63, 63.0), (64, 64.0), (65, 64.0)):
        env = {"WEAVE_V_HEAD": str(vh)} if vh > 0 else {}
        v = cm.Variant(f"v_vh{vh}", env, 64, 64, adaptive_plan=True)
        c = cm._variant_constants(v, dims, hp, hw)
        assert c["head_rows"] == pytest.approx(want), (vh, c["head_rows"], want)
        assert c["psi_head"] == pytest.approx(c["psi"]), (vh, c["psi_head"], c["psi"])

    # 2. Zero-row routing must stay finite and match packed table 0-bit.
    cand = [cm.Variant("auto", {}, 64, 64, adaptive_plan=True),
            cm.Variant("vh8", {"WEAVE_V_HEAD": "8"}, 64, 64, adaptive_plan=True)]
    zero_vec = [0] * (256 + 16)
    tbl = cm._pack_amd_table(hp, hw, cand, dims)
    idx_p, us_p, _ = cm.select_hw_table_vec(tbl, zero_vec, 256, 8, guard_residual=0.0)
    idx_r, us_r, _ = cm.select_from_vec(zero_vec, 256, 8, hp, hw, cand, dims, guard_residual=0.0)
    assert idx_p == idx_r and struct.pack("<d", us_p) == struct.pack("<d", us_r)
    assert us_p > 0.0

    # 3. Disabled calibration fallback (head_rows=0) preserves legacy v_head * num_sms behavior.
    hp_off = cm.HwParams.from_dict({**doc, "head_rows": 0.0})
    c0 = cm._variant_constants(cand[0], dims, hp_off, hw)
    c8 = cm._variant_constants(cand[1], dims, hp_off, hw)
    assert c0["head_rows"] == 0.0
    assert c8["head_rows"] == pytest.approx(float(8 * hw.num_sms))


def test_route_a_swap_ab_uses_umma_n_granularity_not_m_atom():
    import pytest

    H, I, num_sms = 256, 128, 8
    n1, n2 = gc.task_counts(H, I)
    k_avg = (n1 * H + n2 * I) / (n1 + n2)
    p_peak = 1000.0
    p_cluster = p_peak * 1e12 * gc.CLUSTER_SIZE / num_sms

    # Exercise narrow and non-power-of-two heights through the full M atom.
    for bm, legacy_util in ((16, 16 / 256), (128, 128 / 256),
                            (240, 240 / 256), (256, 1.0)):
        cfg = dict(BM=bm, BN=128, BK=128, MAIN_STAGES=6,
                   EPI_M=32, EPI_STAGES=2)
        args = (H, I, cfg, num_sms, p_peak, 4000.0, 4000.0,
                0.53125, 1.03125, 2.0)
        legacy = gc.route_a_tau_us(*args)

        swapped_cfg = dict(cfg, UMMA_N_GRANULARITY=16)
        swapped_args = (H, I, swapped_cfg, num_sms, p_peak, 4000.0, 4000.0,
                        0.53125, 1.03125, 2.0)
        swapped = gc.route_a_tau_us(*swapped_args)

        assert legacy["util"] == pytest.approx(legacy_util)
        assert swapped["util"] == 1.0

        expected_floor = bm * gc.CLUSTER_N * 2.0 * k_avg / p_cluster * 1e6
        assert swapped["t_tc_us"] == pytest.approx(expected_floor, rel=1e-12)
        assert swapped["t_tc_us"] == pytest.approx(
            legacy["t_tc_us"] * legacy_util, rel=1e-12
        )

        # Memory and epilogue terms are independent of the tensor-core quantum.
        for key in ("t_mem_us", "b_eff_gbps", "epi_serial_us", "clusters"):
            assert swapped[key] == legacy[key]


def test_scheme_b_measured_hit_is_exact_and_only_miss_uses_swap_ab_floor():
    cfg = dict(BM=128, BN=128, BK=128, MAIN_STAGES=6,
               EPI_M=32, EPI_STAGES=2)
    curve = gc.GemmCurve(dict(
        schema=gc.SCHEMA,
        hw_id="synthetic",
        H=256,
        I=128,
        precision="fp8xfp4",
        num_sms=8,
        clusters=4,
        l2_bytes=0,
        curves={"measured": {"cfg": cfg, "tau_task_us": 7.25}},
    ))
    kwargs = dict(p_peak_tflops=1000.0, b_mem_gbps=4000.0,
                  b_epi_gbps=4000.0, b_w=0.53125, b_a=1.03125, b_o=2.0)

    plain_hit = curve.tau(cfg, **kwargs)
    marked_hit = curve.tau(dict(cfg, UMMA_N_GRANULARITY=16), **kwargs)
    assert plain_hit.source == marked_hit.source == "scheme_b_measured"
    assert plain_hit.tau_us == marked_hit.tau_us == 7.25

    # A nonzero, unmatched MAIN_STAGES cannot use partial measured lookup.
    miss = curve.tau(dict(cfg, MAIN_STAGES=5, UMMA_N_GRANULARITY=16), **kwargs)
    assert miss.source == "route_a_first_principles"
    assert miss.detail["util"] == 1.0

    legacy_miss = curve.tau(dict(cfg, MAIN_STAGES=5), **kwargs)
    assert legacy_miss.source == "route_a_first_principles"
    assert legacy_miss.detail["util"] == 0.5


def test_tau_us_marks_only_the_v2_fp8fp4_compiled_abi(monkeypatch):
    from types import SimpleNamespace
    from weave_moe.costmodel import _model_hw_curve as mhc

    class CaptureCurve:
        def tau(self, cfg, **kwargs):
            self.cfg = dict(cfg)
            return gc.TauEntry(
                1.0, "route_a_first_principles", dict(cfg), {}
            )

    monkeypatch.setattr(mhc, "_comm_warps", lambda *args: 0)
    hp = SimpleNamespace(
        raw_doc={"route_a_swap_ab": True},
        hw_id="sm100_test",
        precision="fp8xfp4",
        p_peak=1000.0,
        b_mem=4000.0,
        b_epi=4000.0,
        tc_dw_eff=1.0,
        _eff_for=lambda *args: 1.0,
    )
    variant = cm.Variant(
        "bm128", {"WEAVE_GEMM1_CONFIG": "128:32:128:6:2"}, 128
    )

    for kernel_base, mma_type, expected in (
        ("v2", "fp8xfp4", 16),
        ("v1", "fp8xfp4", None),
        ("v2_sgl", "fp8xfp4", None),
        ("v2", "fp8xfp8", None),
    ):
        dims = dict(E=8, K=2, ep=1, H=256, I=128,
                    kernel_base=kernel_base, mma_type=mma_type)
        curve = CaptureCurve()
        tau, source = mhc._tau_us(
            variant, 128, dims, hp, None, curve
        )
        assert tau == 1.0
        assert source == "route_a_first_principles"
        if expected is None:
            assert "UMMA_N_GRANULARITY" not in curve.cfg
        else:
            assert curve.cfg["UMMA_N_GRANULARITY"] == expected

    dims.update(kernel_base="v2", mma_type="fp8xfp4")
    for hw_id, doc in (("sm100_test", {}), ("sm100_test", {"route_a_swap_ab": False}),
                       ("other", {"route_a_swap_ab": True})):
        hp.hw_id, hp.raw_doc = hw_id, doc
        curve = CaptureCurve()
        mhc._tau_us(variant, 128, dims, hp, None, curve)
        assert "UMMA_N_GRANULARITY" not in curve.cfg


def test_swapped_geometry_is_explicit_per_calibrated_profile():
    import pytest

    p = PROFILES / "hwmodel__sm100_nvidia_b200_152sm_ep4__fp8xfp4.json"
    legacy = json.loads(p.read_bytes())
    assert "route_a_swap_ab" not in cm.HwParams.from_dict(legacy).to_dict()
    for flag in (True, False):
        hp = cm.HwParams.from_dict(dict(legacy, route_a_swap_ab=flag))
        assert cm.HwParams.from_dict(hp.to_dict()).raw_doc["route_a_swap_ab"] is flag
    for bad in ("false", 1, None):
        with pytest.raises(ValueError, match="route_a_swap_ab"):
            cm.HwParams.from_dict(dict(legacy, route_a_swap_ab=bad))
