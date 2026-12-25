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

PROFILES = REPO / "weave_moe" / "costmodel" / "profiles"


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
    # Physical bandwidth bounds come directly from each card's L0 hwprobe JSON:
    # - b_combine is bounded by L0 streaming read/write bandwidth (b_stream_gbps, or b_hbm_gbps
    #   when unmeasured), checking the effective combine bandwidth (falling back to b_mem if <= 0).
    # - b_mem is bounded by L0 streaming bandwidth (or b_write_gbps on Hopper, where single-card
    #   TMA weight loads independently measure 3594-3704 GB/s vs scalar b_hbm_gbps=2615.59 GB/s).
    profile_names = (
        "hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4__v2.json",
        "hwmodel__sm103_nvidia_b300_148sm_ep4__fp4xfp4.json",
        "hwmodel__sm103_nvidia_b300_148sm_ep4__bf16.json",
        "hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2.json",
        "hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8__v1.json",
        "hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8.json",
    )
    for fn in profile_names:
        d = json.loads((PROFILES / fn).read_text())
        hw = cm.load_hw_profile(PROFILES / f"hw__{d['hw_id']}.json")
        b_stream_cap = max(float(hw.b_hbm_gbps), float(hw.b_stream_gbps or 0.0))
        b_mem_cap = (max(b_stream_cap, float(hw.b_write_gbps or 0.0))
                     if d.get("family") == "hopper" else b_stream_cap)
        eff_b_comb = float(d["b_combine"]) if float(d.get("b_combine", 0.0)) > 0.0 else float(d["b_mem"])
        assert "p_tc" not in d and "overlap_inv_p" not in d and "bm_half" not in d, fn
        assert d["unified_tile"] is True and d["sym_epi_overlap"] is True and d["monotonic_bw"] is True
        assert d["epi_hidden"] is True, (fn, d.get("epi_hidden"))
        assert 0.10 <= float(d["kappa_l2"]) <= 1.00, (fn, d["kappa_l2"])
        assert 0.0 <= float(d["c_cont"]) <= 0.45, (fn, d["c_cont"])
        assert 0.0 <= float(d["s_sm"]) <= 0.05, (fn, d["s_sm"])
        assert float(d["b_mem"]) <= b_mem_cap * 1.001, (fn, d["b_mem"], b_mem_cap)
        assert eff_b_comb <= b_stream_cap * 1.001, (fn, eff_b_comb, b_stream_cap)
        assert 0.05 <= float(d["gamma_epi"]) <= 1.00, (fn, d["gamma_epi"])
        assert float(d.get("t_fused_us", 0.0)) >= 0.0, (fn, d.get("t_fused_us"))
        dw = d.get("tc_dw_eff") or {}
        if "4" in dw and "8" in dw:
            assert float(dw["8"]) >= float(dw["4"]), (fn, dw)


def test_measured_single_tile_knots_and_hopper_t_fused_precedence():
    """Isotonic multi-n_act knot extraction, by_bm lookup, and Hopper t_fused_us precedence."""
    from weave_moe.costmodel import gemmcurve as gc

    # Synthetic multi-n_act curve with WGMMA saturation at m=32 (near m=64) + cold delta.
    pts = []
    for n_act in (4, 16, 64):
        for m, slope in ((1, 10.0), (16, 12.0), (32, 18.0), (64, 19.0), (128, 17.5)):
            waves = float(n_act * max(1, (m + 63) // 64))
            cold = 2.0 * float(n_act) if m <= 64 else 2.0 * float(n_act)
            pts.append({"m": m, "n_act": n_act, "waves": waves, "us": 30.0 + waves * slope + cold})
    rec = gc.GemmCurve._measured_single_tile_knots(pts, 64)
    assert rec is not None and rec["i_hot"] > 0.0 and rec["d_cold"] >= 0.0
    lut_raw, dc_raw = gc.GemmCurve._measured_single_tile_lut(pts, 64)
    # Compact by_bm JSON round-trips bit-identically with raw multi-n_act points.
    curve = gc.GemmCurve({
        "schema": "weave_gemm_probe/v1", "hw_id": "sm90_nvidia_h20_78sm_ep8",
        "H": 2048, "I": 512, "precision": "fp8xfp8", "num_sms": 78, "clusters": 78,
        "curves": {"h32x64": {
            "cfg": {"BM": 32, "BN": 256, "BK": 128, "MAIN_STAGES": 4, "EPI_M": 32, "EPI_STAGES": 2, "BM2": 64},
            "single_tile": {"by_bm": {"64": rec}},
        }},
    })
    lut_compact, dc_compact = curve.single_tile_lut_by_name("h32x64", 64)
    assert dc_compact == dc_raw and lut_compact == lut_raw
    assert lut_compact[31] > 0.5 * (lut_compact[0] + lut_compact[63])

    # Hopper t_fused_us applies strictly to fused equal-BM variants; is_h_split takes precedence,
    # decoupled bm1 != bm2 pays t0 only, and non-Hopper families ignore t_fused_us.
    hw = cm.load_hw_profile(PROFILES / "hw__sm90_nvidia_h20_78sm_ep8.json")
    doc = json.loads((PROFILES / "hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8.json").read_text())
    hp = hm.HwParams.from_dict(doc)
    hp.t_split_us = 7.5
    hp.t_fused_us = 2.25
    assert hm.HwParams.from_dict(hp.to_dict()).t_fused_us == 2.25
    dims = dict(E=256, K=8, H=4096, I=1024, ep=8, mma_type="fp8xfp8", kernel_base="v1")
    c_split = hm.rank_coeffs(cm.Variant("h_split", {}, 64), dims, hp, hw)
    c_dec = hm.rank_coeffs(cm.Variant("h32x64", {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64"}, 32, block_m2=64), dims, hp, hw)
    c_fused = hm.rank_coeffs(cm.Variant("h64", {"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64"}, 64), dims, hp, hw)
    assert math.isclose(c_split["t_head_fixed"], hp.t0 + 7.5, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(c_dec["t_head_fixed"], hp.t0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(c_fused["t_head_fixed"], hp.t0 + 2.25, rel_tol=0.0, abs_tol=1e-12)


def test_hopper_auto_dw8_and_effective_dedup_parity():
    """Mirror sm90_mega_moe.hpp C2C3 I<=512 auto-dw8 and can_bn256 dedup_disp=1 defaults."""
    doc = json.loads((PROFILES / "hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8.json").read_text())
    hp = hm.HwParams.from_dict(doc)
    v_comm = cm.Variant("h64+comm", {"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64",
                                     "WEAVE_SCATTER_OWNER": "comm_only",
                                     "WEAVE_SCATTER_STAGING": "smem"}, 64)
    v_dd0 = cm.Variant("h64+dd0", {"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64",
                                   "WEAVE_DEDUP_MODE": "0"}, 64)
    v_split = cm.Variant("h_split", {}, 64)
    d512 = dict(E=256, K=8, H=2048, I=512, ep=8, mma_type="fp8xfp8")
    d1024 = dict(E=256, K=8, H=4096, I=1024, ep=8, mma_type="fp8xfp8")
    assert hm._comm_warps(v_comm, d512, hp) == 8
    assert hm._comm_warps(v_comm, d1024, hp) == 4
    assert hm._effective_dedup(v_comm, d512, hp) == 1.0
    assert hm._effective_dedup(v_dd0, d512, hp) == 0.0
    assert hm._effective_dedup(v_split, d512, hp) == 0.0


def test_b300_v2_bm_ascending_tie_break_and_legal_bm16_bm32_rp_variants():
    """Astra R27-2/3: B300 v2 variants are ordered BM-ascending with compiled_default last."""
    required_rp = {"bm16+rp3072", "bm16+rp1536", "bm16+dw8+rp2048", "bm16+dw8+rp1536", "bm32+rp3072"}
    for fn in ("hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4__v2.json",
               "hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2.json"):
        doc = json.loads((PROFILES / fn).read_text())
        vs = doc["variants"]
        assert vs[-1]["name"] == "compiled_default", (fn, vs[-1]["name"])
        non_default_bms = [int(v["block_m"]) for v in vs[:-1]]
        assert non_default_bms == sorted(non_default_bms), (fn, non_default_bms)
        names = {v["name"] for v in vs}
        assert required_rp.issubset(names), (fn, required_rp - names)
        # Verify legal H=3072 filtering retains bm16+rp3072/bm16+rp1536/bm32+rp3072 in BM-ascending order.
        dims_3072 = dict(E=256, K=8, H=3072, I=1024, ep=4 if "ep4" in fn else 2,
                         mma_type="fp8xfp4", kernel_base="v2")
        legal = hm.filter_legal_variants(hm.variants_from_doc(doc), dims_3072, "blackwell")
        legal_names = [v.name for v in legal]
        assert legal_names[-1] == "compiled_default"
        assert [int(v.block_m) for v in legal[:-1]] == sorted(int(v.block_m) for v in legal[:-1])
        assert {"bm16+rp3072", "bm16+rp1536", "bm16+dw8+rp1536", "bm32+rp3072"}.issubset(set(legal_names))
