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

PROFILES = REPO / "weave_moe" / "mega" / "profiles"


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
    # B300 EP2 & EP4 have direct Scheme B docs; EP8 resolves via silicon sibling fallback.
    for ep in (2, 4, 8):
        hid = f"sm103_nvidia_b300_148sm_ep{ep}"
        doc = hm.load_deploy_doc(hid, "fp8xfp4", kernel_base="v2")
        assert doc is not None and doc.get("default_preferred") is True, hid
        assert "p_tc" not in doc and "overlap_inv_p" not in doc, hid
        assert not any("WEAVE_REG_PULL_BYTES" in (v.get("env") or {}) for v in doc["variants"]), hid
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
    assert "_HOST_SELECTOR" not in (REPO / "weave_moe" / "mega" / "sb_amd.py").read_text(encoding="utf-8")


def test_runtime_selector_clean_install_b300_ep4_and_h20_ep4_ep8():
    M = load_mega()
    cfgmod = M["config"]
    sel = M["selector"]
    from test_clean_install_profile_loading import fingerprint_for

    cases = [
        ("sm103_nvidia_b300_148sm_ep4", "fp8xfp4", "v2", 128, 4, 6144, 3072),
        ("sm90_nvidia_h20_78sm_ep4", "fp8xfp8", "v1", 128, 4, 6144, 3072),
        ("sm90_nvidia_h20_78sm_ep8", "fp8xfp8", "v1", 512, 10, 4096, 1024),
    ]
    for hid, mma, kb, E, K, H, I in cases:
        hw = fingerprint_for(hid)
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
