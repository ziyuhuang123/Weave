"""Unified Physical Cost Model V5 contracts & edge-case locks.

Host-only (no GPU required):
  1. 0-bit exact IEEE-754 parity between eval_timeline (predict_rank_us) and packed
     _select_hw_rows_py across Blackwell (B300v2, FP4, BF16) and Hopper (H20 EP8,
     including split bm1!=bm2 h32x64 and 2-kernel h_split).
  2. Edge cases from adversarial audit:
       - Empty rank (n_act=0, rows=0, J=0): finite prediction, zero division impossible.
       - Exact BM multiples (r = m_e % BM == 0): skips remainder lookup (never lut[-1]).
       - Large expert rows (m_e > 256): strictly scales with q*i_hot (no m>256 LUT clamp).
       - Legacy flag-off safety: missing unified flags with gamma_epi=0 still executes
         legacy blocking scatter (comp = t_gemm*phi + t_epi + t_scat).
  3. Strict monotonicity of sanitized L0 B_in and B_out across active SM counts.
  4. Strict physical bounds on all 4 landed Unified V5 deploy profiles (no p-norm, no
     per-BM P_tc dict, kappa_l2 <= 1.0, 0 <= c_cont <= 0.45, b_combine <= B_HBM_L0,
     tc_dw_eff["8"] >= tc_dw_eff["4"]).
"""
from __future__ import annotations

import json
import math
import random
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from weave_moe.mega import costmodel as cm, hwmodel as hm
from weave_moe.mega.features import reduce_routing_vec

PROFILES = REPO / "weave_moe" / "mega" / "profiles"


def _bits(x: float) -> bytes:
    return struct.pack("<d", float(x))


def test_strict_monotonic_bw():
    for fn in ("hw__sm103_nvidia_b300_148sm_ep4.json",
               "hw__sm103_nvidia_b300_148sm_ep2.json",
               "hw__sm90_nvidia_h20_78sm_ep8.json",
               "hw__gfx942_amd_instinct_mi308x_80cu_ep8.json"):
        hw = cm.load_hw_profile(PROFILES / fn)
        b_warp, b_fab_in, b_out_mono = hm._monotonic_hw_bw(hw)
        assert b_warp > 0.0 and b_fab_in > 0.0
        for w in (4, 8):
            prev_in = 0.0
            prev_out = 0.0
            for s in (16, 32, 64, 96, 128, hw.num_sms):
                if s > hw.num_sms:
                    continue
                cur_in = min(float(s * w) * b_warp, b_fab_in)
                cur_out = hm._lookup_mono_out(b_out_mono, s, w)
                assert cur_in >= prev_in - 1e-12, (fn, w, s, cur_in, prev_in)
                assert cur_out >= prev_out - 1e-12, (fn, w, s, cur_out, prev_out)
                prev_in = cur_in
                prev_out = cur_out


def test_edge_cases_empty_exact_mult_and_large_m():
    hw = cm.load_hw_profile(PROFILES / "hw__sm103_nvidia_b300_148sm_ep4.json")
    doc = json.loads((PROFILES / "hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4__v2.json").read_text())
    hp = hm.HwParams.from_dict(doc)
    dims = dict(E=128, K=4, H=6144, I=3072, ep=4, mma_type="fp8xfp4", kernel_base="v2")
    vs = [
        cm.Variant("bm96", {"WEAVE_GEMM1_CONFIG": "96:16:128", "WEAVE_GEMM2_CONFIG": "96:8:128"}, 96),
        cm.Variant("bm240", {"WEAVE_GEMM1_CONFIG": "240:40:128", "WEAVE_GEMM2_CONFIG": "240:40:128"}, 240),
        cm.Variant("compiled_default", {}, 16),
    ]
    table = hm.pack_hw_table(hp, hw, vs, dims)

    # 1. Empty rank (all zeros on rank 0, non-empty on rank 1)
    hist_empty = [0] * 32 + [96, 192, 0] + [0] * 29 + [0] * 64
    vec_empty = hist_empty + [0, 200, 0, 0] + [0, 150, 0, 0]
    idx, us, _ = hm.select_hw_table_vec(table, vec_empty, 128, 4)
    assert math.isfinite(us) and us > 0.0

    # 2. Exact multiples (m_e = 96, 192, 480, 960 -> r_e == 0) & large m_e > 256 (no clamp!)
    rows = reduce_routing_vec(vec_empty, 128, 4, table.bms)
    for m_large in (240, 480, 960):
        h_test = [m_large] + [0] * 31
        v_test = h_test + [0] * 96 + [m_large // 2, 0, 0, 0] + [m_large // 2, 0, 0, 0]
        r_test = reduce_routing_vec(v_test, 128, 4, table.bms)
        idx_v, us_v, _ = hm.select_hw_table_vec(table, v_test, 128, 4)
        # Verify 0-bit parity with predict_rank_us
        preds = []
        for v in vs:
            rk_f = dict(experts=int(r_test[0][0]), rows=int(r_test[0][1]),
                        k_tiles={bm: int(r_test[0][2 + bi]) for bi, bm in enumerate(table.bms)},
                        r_in=m_large // 2, u_in=m_large // 2, hot_rows=m_large,
                        plan_pad=int(r_test[0][6 + len(table.bms)]),
                        plan_tiles=int(r_test[0][7 + len(table.bms)]),
                        hist=h_test)
            preds.append(hm.predict_rank_us(v, rk_f, dims, hp, hw))
        assert _bits(us_v) == _bits(min(preds))

    # Confirm m_e=960 produces strictly larger T_gemm_wave than m_e=480 (no m>256 clamp!)
    c96 = hm.rank_coeffs(vs[0], dims, hp, hw)
    t480 = hm.eval_timeline(c96, dict(n_act=1.0, rows=480.0, rin=0.0, uin=0.0, hot=480.0,
                                      k1=5.0, k2=5.0, plan_tiles=0.0, plan_pad=0.0,
                                      k_by_bm={96: 5.0}, hist=[480] + [0] * 31))
    t960 = hm.eval_timeline(c96, dict(n_act=1.0, rows=960.0, rin=0.0, uin=0.0, hot=960.0,
                                      k1=10.0, k2=10.0, plan_tiles=0.0, plan_pad=0.0,
                                      k_by_bm={96: 10.0}, hist=[960] + [0] * 31))
    assert t960["T_gemm_wave"] > 1.8 * t480["T_gemm_wave"]


def test_h20_split_bm_0bit_parity():
    hw = cm.load_hw_profile(PROFILES / "hw__sm90_nvidia_h20_78sm_ep8.json")
    doc = json.loads((PROFILES / "hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8__v1.json").read_text())
    hp = hm.HwParams.from_dict(doc)
    dims = dict(E=256, K=8, H=4096, I=1024, ep=8, mma_type="fp8xfp8", kernel_base="v1")
    vs = [
        cm.Variant("h_split", {}, 64),
        cm.Variant("h32x64", {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64"}, 32, 64),
        cm.Variant("h32x64+comm", {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64",
                                   "WEAVE_SCATTER_OWNER": "comm_only"}, 32, 64),
        cm.Variant("h64", {"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64"}, 64),
        cm.Variant("h64+comm", {"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64",
                                "WEAVE_SCATTER_OWNER": "comm_only"}, 64),
        cm.Variant("h128", {"WEAVE_GEMM1_CONFIG": "128", "WEAVE_GEMM2_CONFIG": "128"}, 128),
    ]
    table = hm.pack_hw_table(hp, hw, vs, dims)
    rng = random.Random(123)
    hist = [rng.choice([0, 7, 32, 64, 128, 300]) for _ in range(256)]
    vec = hist + [rng.randint(50, 500) for _ in range(8)] + [rng.randint(20, 400) for _ in range(8)]
    rows = reduce_routing_vec(vec, 256, 8, table.bms)
    idx_v, us_v, _ = hm.select_hw_table_vec(table, vec, 256, 8)
    best_us = math.inf
    for v in vs:
        rk_max = 0.0
        for j in range(8):
            f = dict(experts=int(rows[j][0]), rows=int(rows[j][1]),
                     k_tiles={bm: int(rows[j][2 + bi]) for bi, bm in enumerate(table.bms)},
                     r_in=int(rows[j][2 + len(table.bms)]), u_in=int(rows[j][3 + len(table.bms)]),
                     hot_rows=int(rows[j][4 + len(table.bms)]),
                     plan_pad=int(rows[j][6 + len(table.bms)]),
                     plan_tiles=int(rows[j][7 + len(table.bms)]),
                     hist=hist[j * 32:(j + 1) * 32])
            rk_max = max(rk_max, hm.predict_rank_us(v, f, dims, hp, hw))
        best_us = min(best_us, rk_max)
    assert _bits(us_v) == _bits(best_us)


def test_legacy_flag_off_safety():
    """Legacy profile with unified_tile=False, sym_epi_overlap=False, gamma_epi=0 MUST stay blocking."""
    hw = cm.load_hw_profile(PROFILES / "hw__sm103_nvidia_b300_148sm_ep4.json")
    hp = hm.HwParams(hw_id=hw.hw_id, precision="fp8xfp4", family="blackwell", num_sms=148,
                     b_mem=6000.0, b_epi=6000.0, t_hoff=0.0, t0=35.0,
                     unified_tile=False, sym_epi_overlap=False, gamma_epi=0.0)
    dims = dict(E=128, K=4, H=6144, I=3072, ep=4, mma_type="fp8xfp4", kernel_base="v2")
    v = cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "64:16:128"}, 64)
    c = hm.rank_coeffs(v, dims, hp, hw)
    t = hm.eval_timeline(c, dict(n_act=16.0, rows=1024.0, rin=500.0, uin=400.0, hot=128.0,
                                 k1=16.0, k2=16.0, plan_tiles=0.0, plan_pad=0.0,
                                 k_by_bm={64: 16.0}, hist=[64] * 16 + [0] * 16))
    assert math.isclose(t["T_comp_pipe"], t["T_GEMM"] * c["phi"] + t["T_epi"] + t["T_scat"], rel_tol=1e-12)


def test_landed_v5_profiles_strict_physical_bounds():
    checks = [
        ("hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4__v2.json", 6692.47),
        ("hwmodel__sm103_nvidia_b300_148sm_ep4__fp4xfp4.json", 6692.47),
        ("hwmodel__sm103_nvidia_b300_148sm_ep4__bf16.json", 6692.47),
        ("hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2.json", 6692.31),
        ("hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8__v1.json", 2665.64),
        ("hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8.json", 2665.64),
    ]
    for fn, b_hbm_l0 in checks:
        d = json.loads((PROFILES / fn).read_text())
        assert "p_tc" not in d and "overlap_inv_p" not in d and "bm_half" not in d, fn
        assert d["unified_tile"] is True and d["sym_epi_overlap"] is True and d["monotonic_bw"] is True
        assert d["epi_hidden"] is True, (fn, d.get("epi_hidden"))
        assert 0.10 <= float(d["kappa_l2"]) <= 1.00, (fn, d["kappa_l2"])
        assert 0.0 <= float(d["c_cont"]) <= 0.45, (fn, d["c_cont"])
        assert 0.0 <= float(d["s_sm"]) <= 0.05, (fn, d["s_sm"])
        assert float(d["b_mem"]) <= b_hbm_l0 * 1.001, (fn, d["b_mem"])
        assert float(d["b_combine"]) <= b_hbm_l0 * 1.001, (fn, d["b_combine"])
        assert 0.05 <= float(d["gamma_epi"]) <= 1.00, (fn, d["gamma_epi"])
        dw = d.get("tc_dw_eff") or {}
        if "4" in dw and "8" in dw:
            assert float(dw["8"]) >= float(dw["4"]), (fn, dw)


def test_b300_ep2_bm240asym_curves_and_epim2_lookup():
    """All 7 B300 EP2 shapes carry measured bm240asym (EPI_M=24, EPI_M2=8) resolved distinctly from bm240s24."""
    from weave_moe.mega import gemmcurve as gc

    shapes = [
        (2048, 512), (3072, 1024), (4096, 1024), (4096, 2048),
        (6144, 3072), (7168, 3072), (8192, 2048),
    ]
    hw = cm.load_hw_profile(PROFILES / "hw__sm103_nvidia_b300_148sm_ep2.json")
    doc = json.loads((PROFILES / "hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2.json").read_text())
    hp = hm.HwParams.from_dict(doc)
    v_asym = cm.Variant("bm240asym", {"WEAVE_GEMM1_CONFIG": "240:24:128", "WEAVE_GEMM2_CONFIG": "240:8:128"}, 240)
    v_s24 = cm.Variant("bm240s24", {"WEAVE_GEMM1_CONFIG": "240:24:128", "WEAVE_GEMM2_CONFIG": "240:24:128"}, 240)
    for H, I in shapes:
        gp = PROFILES / f"gemm__sm103_nvidia_b300_148sm_ep2__{H}_{I}_fp8xfp4.json"
        assert gp.is_file(), gp
        gdoc = json.loads(gp.read_text())
        assert "bm240asym" in gdoc["curves"], gp
        c_asym = gdoc["curves"]["bm240asym"]
        assert c_asym["cfg"]["EPI_M"] == 24 and c_asym["cfg"]["EPI_M2"] == 8
        assert len(c_asym["points"]) >= 50
        curve = gc.GemmCurve(gdoc)
        dims = dict(E=256, K=8, H=H, I=I, ep=2, mma_type="fp8xfp4", kernel_base="v2")
        ca = hm.rank_coeffs(v_asym, dims, hp, hw)
        cs = hm.rank_coeffs(v_s24, dims, hp, hw)
        assert ca["tau_source"] == "scheme_b_measured"
        assert cs["tau_source"] == "scheme_b_measured"
        assert ca["tau"] != cs["tau"], (H, I, ca["tau"], cs["tau"])


def test_h20_ep8_spatial_variants_present():
    """H20 EP8 __v1 and base profiles include spatial+temporal variants and resolve real measured single-card curves."""
    required = {"h_split", "h32", "h32x64", "h64", "h128", "h32x64+comm", "h64+comm",
                "h128+comm", "h32x64+comm+dw8", "h64+comm+dw8", "h32x64+comm+d64",
                "h64+comm+d64", "h64+comm+d64+vh256"}
    hw = cm.load_hw_profile(PROFILES / "hw__sm90_nvidia_h20_78sm_ep8.json")
    for fn in ("hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8__v1.json",
               "hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8.json"):
        doc = json.loads((PROFILES / fn).read_text())
        names = {v["name"] for v in doc["variants"]}
        assert required.issubset(names), (fn, required - names)
        assert doc["epi_hidden"] is True
    doc = json.loads((PROFILES / "hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8__v1.json").read_text())
    hp = hm.HwParams.from_dict(doc)
    v_h64 = cm.Variant("h64", {"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64"}, 64)
    v_h32x64 = cm.Variant("h32x64", {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64"}, 32, 64)
    v_split = cm.Variant("h_split", {}, 64)
    for H, I in ((2048, 512), (3072, 1024), (4096, 1024), (4096, 2048), (6144, 3072), (8192, 2048)):
        gp = PROFILES / f"gemm__sm90_nvidia_h20_78sm_ep8__{H}_{I}_fp8xfp8.json"
        assert gp.is_file(), gp
        dims = dict(E=256, K=8, H=H, I=I, ep=8, mma_type="fp8xfp8", kernel_base="v1")
        for v in (v_h64, v_h32x64, v_split):
            c = hm.rank_coeffs(v, dims, hp, hw)
            assert c["tau_source"] == "scheme_b_measured", (H, I, v.name, c["tau_source"])


def test_mi308x_ep8_unified_v5_bounds_and_w80_curves():
    """MI308X EP8 uses the exact same strictly unified 4-step V5 formula as B300 & H20."""
    from weave_moe.mega import sb_amd as sb

    d = json.loads((PROFILES / "hwmodel__gfx942_amd_instinct_mi308x_80cu_ep8__fp8xfp8.json").read_text())
    assert d["epi_hidden"] is True
    assert float(d["w_stream_eff"]) == 1.0
    assert float(d["t_tail"]) == 0.0
    assert float(d["head_rows"]) == 0.0
    assert float(d["b_mem"]) <= 4392.34 * 1.001
    assert 0.0 < float(d["b_combine"]) <= float(d["b_mem"])
    assert 0.10 <= float(d["kappa_l2"]) <= 1.00
    assert 0.0 <= float(d["s_sm"]) <= 0.05
    assert 0.05 <= float(d["gamma_epi"]) <= 1.0
    assert 0.0 <= float(d["c_cont"]) <= 0.45
    assert 0.5 <= float(d["cu_comp_eff"]["auto"]) <= 1.5
    for H, I in ((2048, 512), (3072, 1024), (4096, 1024), (4096, 2048), (6144, 3072), (8192, 2048)):
        gp = PROFILES / f"gemm__gfx942_amd_instinct_mi308x_80cu_ep8__{H}_{I}_fp8xfp8.json"
        gdoc = json.loads(gp.read_text())
        assert "auto+w8-0" in gdoc["curves"], gp
    hp = sb.HwParams.from_dict(d)
    hw = cm.load_hw_profile(PROFILES / "hw__gfx942_amd_instinct_mi308x_80cu_ep8.json")
    vs = sb.variants_from_doc(d)
    dims = dict(E=256, K=6, H=4096, I=2048, ep=8, mma_type="fp8xfp8")
    table = sb.pack_hw_table(hp, hw, vs, dims)
    rng = random.Random(7)
    hist = [rng.choice([0, 12, 64, 160]) for _ in range(256)]
    vec = hist + [rng.randint(100, 600) for _ in range(8)] + [rng.randint(50, 400) for _ in range(8)]
    idx_v, us_v, _ = sb.select_hw_table_vec(table, vec, 256, 8)
    idx_r, us_r, _ = sb.select_from_vec(vec, 256, 8, hp, hw, vs, dims)
    assert idx_v == idx_r and _bits(us_v) == _bits(us_r)
    assert math.isfinite(us_v) and us_v > 0.0 and 0 <= idx_v < len(vs)
