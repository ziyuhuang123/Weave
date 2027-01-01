"""Astra R30 contracts for vendor-neutral GemmCurve single-tile extraction.

Locks all seven regression groups required by Astra R30:
  1. Exact canonical byte_widths L2 footprint accounting and L2-overflow exclusion.
  2. Deterministic L2/sparse fallback hierarchy and non-negative cold decomposition.
  3. Measured single-tile knots + pre-PAV bounds + PAV monotonicity + interpolation.
  4. Short-span (max_single_dw <= 6.0) shared-t0 WLS regression & censoring edges.
  5. Per-config robust probe-wide launch floor (order/duplication invariant, clamped, isolated).
  6. Shared single_tile_params / single_tile_lut contract, EPI_M2 separation, cache immutability.
  7. Pre-summarized legacy precedence and shipped B300 probe regressions (no clamp activation).
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from weave_moe.costmodel import gemmcurve as gc  # noqa: E402
from weave_moe.costmodel import model as cm  # noqa: E402

PROFILES = ROOT / "weave_moe" / "costmodel" / "profiles"


def _make_curve_doc(curves, *, H=4096, I=2048, precision="fp8xfp4",
                    l2_bytes=132644864, hw_id="sm103_synthetic"):
    return {
        "schema": gc.SCHEMA,
        "hw_id": hw_id,
        "H": H,
        "I": I,
        "precision": precision,
        "num_sms": 148,
        "clusters": 74,
        "l2_bytes": l2_bytes,
        "curves": curves,
    }


def _synth_points(bm, nacts, slope_by_nact, warm_by_m, d_cold=1.0, t0=30.0, waves_per_nact=1.0):
    pts = []
    for na in nacts:
        i_hot_na = slope_by_nact[na]
        w1 = float(na) * waves_per_nact
        for m, warm_m in warm_by_m.items():
            pts.append({"m": m, "n_act": na, "waves": w1, "us": t0 + (warm_m + d_cold) * w1})
        for mult in (2, 3):
            wm = w1 * float(mult)
            # First wave pays (i_hot + d_cold); subsequent waves pay i_hot_na.
            u = t0 + (warm_by_m[bm] + d_cold) * w1 + i_hot_na * (wm - w1)
            pts.append({"m": bm * mult, "n_act": na, "waves": wm, "us": u})
    return pts


# ---------------------------------------------------------------------- Test 1
@pytest.mark.parametrize("prec", ("fp8xfp4", "fp4xfp4", "bf16", "fp8xfp8"))
def test_single_tile_hot_excludes_l2_overflow_exact_weight_bytes(prec):
    H, I = 4096, 2048
    b_w, _, _ = cm.byte_widths(prec)
    exp_w = 3.0 * H * I * b_w
    curve_probe = gc.GemmCurve(_make_curve_doc({}, H=H, I=I, precision=prec))
    assert curve_probe._expert_weight_bytes() == pytest.approx(exp_w, rel=0.0, abs=1e-9)

    if prec == "fp8xfp4":
        assert exp_w == pytest.approx(13_369_344.0, rel=0.0, abs=1e-9)
        l2 = 132_644_864.0
        assert 9.0 * exp_w <= l2 < 10.0 * exp_w
        pts = _synth_points(
            bm=64,
            nacts=(9, 10),
            slope_by_nact={9: 2.0, 10: 5.0},
            warm_by_m={1: 1.2, 32: 1.7, 64: 2.0},
            d_cold=0.5,
            t0=30.0,
            waves_per_nact=1.0,
        )
        cfg = {"BM": 64, "BN": 128, "BK": 128, "MAIN_STAGES": 4, "EPI_M": 16, "EPI_STAGES": 2}
        # n_act=9 fits in 132,644,864 B, n_act=10 overflows -> i_hot must equal 2.0 exactly.
        c_l2 = gc.GemmCurve(_make_curve_doc({"bm64": {"cfg": cfg, "points": pts}},
                                            H=H, I=I, precision=prec, l2_bytes=l2))
        core_l2 = gc.GemmCurve._extract_single_tile_core(
            pts, 64, l2_bytes=l2, expert_weight_bytes=exp_w, probe_t0=30.0)
        assert core_l2["l2_mode"] == "in_l2"
        assert core_l2["i_hot"] == pytest.approx(2.0, abs=1e-12)
        assert c_l2.single_tile_params(cfg)["i_hot"] == pytest.approx(2.0, abs=1e-12)

        # At exact boundary 10 * exp_w, n_act=10 becomes eligible -> median([2,2,5,5]) == 3.5.
        exact_10 = 10.0 * exp_w
        core_10 = gc.GemmCurve._extract_single_tile_core(
            pts, 64, l2_bytes=exact_10, expert_weight_bytes=exp_w, probe_t0=30.0)
        assert core_10["l2_mode"] == "in_l2"
        assert core_10["i_hot"] == pytest.approx(3.5, abs=1e-12)


# ---------------------------------------------------------------------- Test 2
def test_single_tile_hot_sparse_l2_fallback_and_cold_contract():
    pts = _synth_points(
        bm=64, nacts=(6, 12), slope_by_nact={6: 2.0, 12: 4.0},
        warm_by_m={1: 1.0, 64: 2.0}, d_cold=0.6, t0=30.0, waves_per_nact=1.0,
    )
    # Missing / zero / invalid / nonfinite l2_bytes or footprint -> pooled extraction (median 3.0).
    for bad_l2, bad_w in (
        (0.0, 10e6), (-1.0, 10e6), (float("nan"), 10e6), (float("inf"), 10e6), (100e6, 0.0),
    ):
        core = gc.GemmCurve._extract_single_tile_core(
            pts, 64, l2_bytes=bad_l2, expert_weight_bytes=bad_w)
        assert core["l2_mode"] == "pooled"
        assert core["i_hot"] == pytest.approx(3.0, abs=1e-12)

    # No eligible n_act -> min_nact fallback (uses smallest n_act=6 -> 2.0).
    core_min = gc.GemmCurve._extract_single_tile_core(
        pts, 64, l2_bytes=1e6, expert_weight_bytes=10e6)
    assert core_min["l2_mode"] == "min_nact"
    assert core_min["i_hot"] == pytest.approx(2.0, abs=1e-12)

    # Eligible n_act has dw < 4.0 -> falls back cleanly to pooled_fallback.
    pts_short_l2 = [
        {"m": 64, "n_act": 1, "waves": 1.0, "us": 33.0},
        {"m": 128, "n_act": 1, "waves": 2.0, "us": 35.0},  # dw=1 < 4
        {"m": 64, "n_act": 10, "waves": 10.0, "us": 60.0},
        {"m": 128, "n_act": 10, "waves": 20.0, "us": 100.0},  # slope=4.0
    ]
    core_pf = gc.GemmCurve._extract_single_tile_core(
        pts_short_l2, 64, l2_bytes=20e6, expert_weight_bytes=10e6)
    assert core_pf["l2_mode"] == "pooled_fallback"
    assert core_pf["i_hot"] == pytest.approx(4.0, abs=1e-12)

    # No qualifying repeat pairs anywhere -> fallback_tau, or None when fallback_tau <= 0.
    pts_no_rep = [{"m": 64, "n_act": 4, "waves": 4.0, "us": 40.0}]
    core_fb = gc.GemmCurve._extract_single_tile_core(pts_no_rep, 64, fallback_tau=2.5)
    assert core_fb["l2_mode"] == "fallback_tau" and core_fb["i_hot"] == pytest.approx(2.5)
    assert gc.GemmCurve._extract_single_tile_core(pts_no_rep, 64, fallback_tau=0.0) is None

    # Shuffled input order invariance.
    shuffled = list(pts)
    random.Random(42).shuffle(shuffled)
    c_ord = gc.GemmCurve._measured_single_tile_knots(pts, 64, l2_bytes=70e6, expert_weight_bytes=10e6)
    c_shf = gc.GemmCurve._measured_single_tile_knots(shuffled, 64, l2_bytes=70e6, expert_weight_bytes=10e6)
    assert c_ord == c_shf

    # Cold decomposition contract: d_cold = max(0, s_bm - i_hot) >= 0, so i_hot + d_cold == max(i_hot, s_bm).
    core_pos = gc.GemmCurve._extract_single_tile_core(pts, 64, l2_bytes=70e6, expert_weight_bytes=10e6)
    assert core_pos["d_cold"] >= 0.0
    assert core_pos["i_hot"] + core_pos["d_cold"] == pytest.approx(max(core_pos["i_hot"], core_pos["s_bm"]))

    pts_noisy = _synth_points(
        bm=64, nacts=(6, 12), slope_by_nact={6: 3.2, 12: 3.2},
        warm_by_m={1: 2.0, 64: 3.0}, d_cold=0.0, t0=30.0, waves_per_nact=1.0,
    )
    core_neg = gc.GemmCurve._extract_single_tile_core(pts_noisy, 64, l2_bytes=70e6, expert_weight_bytes=10e6)
    assert core_neg["s_bm"] < core_neg["i_hot"]
    assert core_neg["d_cold"] == 0.0
    assert core_neg["i_hot"] + core_neg["d_cold"] == pytest.approx(max(core_neg["i_hot"], core_neg["s_bm"]))


# ---------------------------------------------------------------------- Test 3
def test_cfg_single_tile_lut_uses_measured_isotonic_knots():
    # Pre-PAV warm slopes at m=1,16,32,64: [0.40, 0.90, 0.60, 1.00] -> PAV [0.40, 0.75, 0.75, 1.00].
    # Also verify an interior overshoot (e.g. 1.50 > i_hot=1.00) is clipped to i_hot pre-PAV.
    pts = _synth_points(
        bm=64, nacts=(4, 16), slope_by_nact={4: 1.0, 16: 1.0},
        warm_by_m={1: 0.40, 16: 0.90, 32: 0.60, 64: 1.00},
        d_cold=0.25, t0=30.0, waves_per_nact=1.0,
    )
    cfg = {"BM": 64, "BN": 128, "BK": 128, "MAIN_STAGES": 4, "EPI_M": 16, "EPI_STAGES": 2}
    curve = gc.GemmCurve(_make_curve_doc({"bm64": {"cfg": cfg, "points": pts}}, l2_bytes=0))
    lut, d_cold = curve.single_tile_lut(cfg)
    assert len(lut) == 256
    assert d_cold == pytest.approx(0.25, abs=1e-12)
    assert lut[0] == pytest.approx(0.40, abs=1e-12)
    assert lut[15] == pytest.approx(0.75, abs=1e-12)
    assert lut[31] == pytest.approx(0.75, abs=1e-12)
    # Linear interpolation at non-knot row m=8 between (1, 0.40) and (16, 0.75).
    assert lut[7] == pytest.approx(0.40 + (8 - 1) / (16 - 1) * (0.75 - 0.40), abs=1e-12)
    assert all(a <= b + 1e-15 for a, b in zip(lut, lut[1:]))
    assert all(x == pytest.approx(1.00, abs=1e-12) for x in lut[63:])

    # Interior point exceeding i_hot must be clipped before PAV so endpoint stays monotone.
    pts_over = _synth_points(
        bm=64, nacts=(4, 16), slope_by_nact={4: 1.0, 16: 1.0},
        warm_by_m={1: 0.50, 32: 1.80, 64: 1.00},
        d_cold=0.20, t0=30.0, waves_per_nact=1.0,
    )
    lut_o, _ = gc.GemmCurve._measured_single_tile_lut(pts_over, 64)
    assert lut_o[31] == pytest.approx(1.00, abs=1e-12)
    assert all(a <= b + 1e-15 for a, b in zip(lut_o, lut_o[1:]))

    # Sparse raw data with NO 1 <= m < bm points preserves 0.65 * i_hot floor (not flat i_hot).
    pts_sparse = [
        {"m": 64, "n_act": 8, "waves": 8.0, "us": 50.0},
        {"m": 128, "n_act": 8, "waves": 16.0, "us": 66.0},
    ]
    lut_s, dc_s = gc.GemmCurve._measured_single_tile_lut(pts_sparse, 64)
    assert lut_s[0] == pytest.approx(0.65 * 2.0, abs=1e-12)
    assert lut_s[63] == pytest.approx(2.0, abs=1e-12)
    assert dc_s == pytest.approx(0.25 * 2.0, abs=1e-12)


# ---------------------------------------------------------------------- Test 4
def test_single_tile_short_span_shared_t0_regression():
    # Exact Astra R30 numerical test: waves=[2,3,6], times=[38,39,44.048], t0=36.0 -> 61.288/49.
    pts = [
        {"m": 32, "n_act": 8, "waves": 2.0, "us": 38.0},
        {"m": 32, "n_act": 16, "waves": 3.0, "us": 39.0},
        {"m": 32, "n_act": 32, "waves": 6.0, "us": 44.048},
        {"m": 64, "n_act": 8, "waves": 2.0, "us": 38.5},
        {"m": 64, "n_act": 32, "waves": 6.0, "us": 44.5},
        {"m": 128, "n_act": 32, "waves": 12.0, "us": 50.5},
    ]
    core_wls = gc.GemmCurve._extract_single_tile_core(pts, 64, probe_t0=36.0)
    assert core_wls["used_wls"] is True
    assert core_wls["max_single_dw"] == pytest.approx(4.0)
    assert core_wls["raw_single_slopes"][32] == pytest.approx(61.288 / 49.0, rel=0.0, abs=1e-12)

    # At exact boundary max_single_dw == 6.0 -> WLS activates; at > 6.0 -> Theil-Sen activates.
    pts_dw6 = [dict(p, waves=(p["waves"] if p["m"] > 64 else {2.0: 2.0, 3.0: 4.0, 6.0: 8.0}[p["waves"]]))
               for p in pts]
    c_dw6 = gc.GemmCurve._extract_single_tile_core(pts_dw6, 64, probe_t0=36.0)
    assert c_dw6["max_single_dw"] == pytest.approx(6.0) and c_dw6["used_wls"] is True

    pts_dw7 = [dict(p, waves=(18.0 if p["m"] > 64 else {2.0: 2.0, 3.0: 4.0, 6.0: 9.0}[p["waves"]]))
               for p in pts]
    c_dw7 = gc.GemmCurve._extract_single_tile_core(pts_dw7, 64, probe_t0=36.0)
    assert c_dw7 is not None
    assert c_dw7["max_single_dw"] == pytest.approx(7.0) and c_dw7["used_wls"] is False

    # probe_t0=None -> falls back to Theil-Sen (endpoint slope = (44.048 - 38.0) / 4 = 1.512).
    c_none = gc.GemmCurve._extract_single_tile_core(pts, 64, probe_t0=None)
    assert c_none["used_wls"] is False
    assert c_none["raw_single_slopes"][32] == pytest.approx((44.048 - 38.0) / 4.0, abs=1e-12)

    # Observations <= probe_t0 are excluded from WLS; when none survive, falls back to Theil-Sen.
    pts_floor = [
        {"m": 32, "n_act": 8, "waves": 2.0, "us": 36.0},    # == probe_t0 (excluded)
        {"m": 32, "n_act": 16, "waves": 3.0, "us": 35.0},   # < probe_t0 (excluded)
        {"m": 32, "n_act": 32, "waves": 6.0, "us": 42.0},   # > probe_t0 -> (6*6)/36 = 1.0
        {"m": 64, "n_act": 32, "waves": 6.0, "us": 42.0},
        {"m": 128, "n_act": 32, "waves": 12.0, "us": 48.0},
    ]
    c_fl = gc.GemmCurve._extract_single_tile_core(pts_floor, 64, probe_t0=36.0)
    assert c_fl["raw_single_slopes"][32] == pytest.approx(1.0, abs=1e-12)

    pts_all_below = [
        {"m": 32, "n_act": 8, "waves": 2.0, "us": 30.0},
        {"m": 32, "n_act": 32, "waves": 6.0, "us": 34.0},
        {"m": 64, "n_act": 32, "waves": 6.0, "us": 42.0},
        {"m": 128, "n_act": 32, "waves": 12.0, "us": 48.0},
        {"m": 32, "n_act": 1, "waves": float("nan"), "us": 99.0},
        {"m": 32, "n_act": 2, "waves": -1.0, "us": 99.0},
    ]
    c_ab = gc.GemmCurve._extract_single_tile_core(pts_all_below, 64, probe_t0=36.0)
    # All m=32 points <= 36 -> WLS den==0 -> falls back cleanly to Theil-Sen (34-30)/4 = 1.0.
    assert c_ab["raw_single_slopes"][32] == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------- Test 5
def test_probe_launch_floor_is_robust_shared_and_deterministic():
    def _cfg_pts(t0, n_m=1, dw=6.0):
        pts = []
        for mi in range(n_m):
            m = 16 * (mi + 1)
            pts.append({"m": m, "n_act": 4, "waves": 2.0, "us": t0 + 2.0 * 1.5})
            pts.append({"m": m, "n_act": 16, "waves": 2.0 + dw, "us": t0 + (2.0 + dw) * 1.5})
        return pts

    # 3 normal configs at t0=28,30,32, 1 heavy outlier at t0=55 with 20 m-levels (must get ONLY 1 vote!),
    # 1 insufficient-span config (dw=2 < 4, excluded).
    curves_dict = {
        "c1": {"cfg": {"BM": 16, "BN": 128, "BK": 128, "MAIN_STAGES": 4, "EPI_M": 8, "EPI_STAGES": 2},
               "points": _cfg_pts(28.0)},
        "c2": {"cfg": {"BM": 32, "BN": 128, "BK": 128, "MAIN_STAGES": 4, "EPI_M": 16, "EPI_STAGES": 2},
               "points": _cfg_pts(30.0)},
        "c3": {"cfg": {"BM": 64, "BN": 128, "BK": 128, "MAIN_STAGES": 4, "EPI_M": 16, "EPI_STAGES": 2},
               "points": _cfg_pts(32.0)},
        "c_outlier_dense": {
            "cfg": {"BM": 128, "BN": 128, "BK": 128, "MAIN_STAGES": 4, "EPI_M": 32, "EPI_STAGES": 2},
            "points": _cfg_pts(55.0, n_m=20),
        },
        "c_short": {"cfg": {"BM": 192, "BN": 128, "BK": 128, "MAIN_STAGES": 4, "EPI_M": 32, "EPI_STAGES": 2},
                    "points": _cfg_pts(60.0, dw=2.0)},
    }
    c_fwd = gc.GemmCurve(_make_curve_doc(curves_dict))
    c_rev = gc.GemmCurve(_make_curve_doc(dict(reversed(list(curves_dict.items())))))
    info_f = c_fwd.probe_t0_info()
    info_r = c_rev.probe_t0_info()
    # 4 qualifying configs -> median([28, 30, 32, 55]) = 31.0 (NOT dominated by dense 20x 55.0!).
    assert info_f == info_r
    assert info_f["n_configs"] == 4
    assert info_f["raw_t0_us"] == pytest.approx(31.0, abs=1e-12)
    assert info_f["t0_us"] == pytest.approx(31.0, abs=1e-12)
    assert info_f["clamped"] is False

    # Lower (<15) and upper (>65) clamp behavior and instance isolation.
    c_lo = gc.GemmCurve(_make_curve_doc({
        "c1": {"cfg": {"BM": 16, "BN": 128, "BK": 128, "MAIN_STAGES": 4, "EPI_M": 8, "EPI_STAGES": 2},
               "points": _cfg_pts(8.0)},
    }))
    c_hi = gc.GemmCurve(_make_curve_doc({
        "c1": {"cfg": {"BM": 16, "BN": 128, "BK": 128, "MAIN_STAGES": 4, "EPI_M": 8, "EPI_STAGES": 2},
               "points": _cfg_pts(80.0)},
    }))
    c_empty = gc.GemmCurve(_make_curve_doc({}))
    assert c_lo.probe_t0_info()["t0_us"] == 15.0 and c_lo.probe_t0_info()["clamped"] is True
    assert c_hi.probe_t0_info()["t0_us"] == 65.0 and c_hi.probe_t0_info()["clamped"] is True
    assert c_empty.probe_t0_info()["t0_us"] is None
    # Instance isolation: c_fwd unchanged after constructing c_lo/c_hi/c_empty.
    assert c_fwd.probe_t0_info()["t0_us"] == pytest.approx(31.0, abs=1e-12)


# ---------------------------------------------------------------------- Test 6
def test_single_tile_params_lut_and_curve_cache_are_consistent():
    cfg_asym = {"BM": 240, "BN": 128, "BK": 128, "MAIN_STAGES": 0, "EPI_M": 24, "EPI_M2": 8, "EPI_STAGES": 2}
    cfg_s24 = {"BM": 240, "BN": 128, "BK": 128, "MAIN_STAGES": 0, "EPI_M": 24, "EPI_M2": 24, "EPI_STAGES": 2}
    # Give bm240asym a decreasing first pair (m=1 > m=16) so PAV adjusts the FIRST measured knot!
    pts_asym = _synth_points(
        bm=240, nacts=(4, 16), slope_by_nact={4: 4.0, 16: 4.0},
        warm_by_m={1: 3.0, 16: 2.0, 128: 3.2, 240: 4.0}, d_cold=0.5, t0=30.0,
    )
    pts_s24 = _synth_points(
        bm=240, nacts=(4, 16), slope_by_nact={4: 5.0, 16: 5.0},
        warm_by_m={1: 2.5, 16: 3.5, 128: 4.2, 240: 5.0}, d_cold=0.8, t0=30.0,
    )
    doc = _make_curve_doc({
        "bm240asym": {"cfg": cfg_asym, "points": pts_asym},
        "bm240s24": {"cfg": cfg_s24, "points": pts_s24},
    }, l2_bytes=0)
    for order in ((cfg_asym, cfg_s24), (cfg_s24, cfg_asym)):
        curve = gc.GemmCurve(doc)
        seen = {}
        for cfg in order:
            p = curve.single_tile_params(cfg)
            lut, dc = curve.single_tile_lut(cfg)
            assert p["i_hot"] == lut[239]
            assert p["i_min"] == lut[0]
            assert p["d_cold"] == dc
            seen[cfg["EPI_M2"]] = (p, list(lut), dc)
            # Caller mutation must NOT corrupt subsequent cached reads.
            lut[0] = -999.0
            lut2, dc2 = curve.single_tile_lut(cfg)
            assert lut2[0] == p["i_min"] and dc2 == dc
        # PAV merged (1: 3.0, 16: 2.0) -> 2.5 for bm240asym; distinct from bm240s24.
        assert seen[8][0]["i_min"] == pytest.approx(2.5, abs=1e-12)
        assert seen[8][0]["i_hot"] == pytest.approx(4.0, abs=1e-12)
        assert seen[24][0]["i_hot"] == pytest.approx(5.0, abs=1e-12)
        assert seen[8][1] != seen[24][1]


# ---------------------------------------------------------------------- Test 7
def test_single_tile_legacy_and_b300_probe_regressions():
    # Pre-summarized single_tile precedence over raw points and no-points fallback.
    cfg64 = {"BM": 64, "BN": 128, "BK": 128, "MAIN_STAGES": 4, "EPI_M": 16, "EPI_STAGES": 2}
    curve_st = gc.GemmCurve(_make_curve_doc({
        "bm64": {
            "cfg": cfg64,
            "single_tile": {"i_hot": 2.0, "i_min": 1.0, "d_cold": 0.3},
            "points": _synth_points(64, (4, 16), {4: 9.0, 16: 9.0}, {1: 8.0, 64: 9.0}),
        },
        "empty": {"cfg": {"BM": 32, "BN": 128, "BK": 128, "MAIN_STAGES": 4, "EPI_M": 16, "EPI_STAGES": 2}},
    }))
    lut_st, dc_st = curve_st.single_tile_lut(cfg64)
    p_st = curve_st.single_tile_params(cfg64)
    assert p_st == {"i_hot": 2.0, "i_min": 1.0, "d_cold": 0.3}
    assert dc_st == 0.3 and lut_st[63] == 2.0
    cfg_empty = {"BM": 32, "BN": 128, "BK": 128, "MAIN_STAGES": 4, "EPI_M": 16, "EPI_STAGES": 2}
    assert curve_st.single_tile_lut(cfg_empty) is None

    # All 7 shipped B300 gemm__sm103 probe files: shared launch floor never clamps.
    b300_probes = sorted(PROFILES.glob("gemm__sm103*.json"))
    assert len(b300_probes) == 7
    for p in b300_probes:
        c = gc.GemmCurve(json.loads(p.read_text(encoding="utf-8")))
        info = c.probe_t0_info()
        assert info["t0_us"] is not None and info["clamped"] is False, (p.name, info)

    # B300 4096_2048: bm240 measured intermediate knots at m=64,128 are strictly below 2-point line.
    c4096 = gc.GemmCurve.load("sm103_nvidia_b300_148sm_ep2", 4096, 2048, "fp8xfp4")
    assert c4096 is not None
    cfg240 = {"BM": 240, "BN": 128, "BK": 128, "MAIN_STAGES": 0, "EPI_M": 40, "EPI_M2": 40, "EPI_STAGES": 2}
    lut240, dc240 = c4096.single_tile_lut(cfg240)
    p240 = c4096.single_tile_params(cfg240)
    assert p240["i_hot"] == lut240[239] and p240["i_min"] == lut240[0] and p240["d_cold"] == dc240
    # Intermediate measured knots at m=64, 128 are strictly below 2-point linear interpolation.
    for r_mid in (64, 128):
        lin_mid = p240["i_min"] + (p240["i_hot"] - p240["i_min"]) * (r_mid / 240.0)
        assert lut240[r_mid - 1] < lin_mid - 0.30, (r_mid, lut240[r_mid - 1], lin_mid)
    # Distinct bm240asym vs bm240s24 LUTs on shipped B300 4096_2048 probe.
    lut_asym, _ = c4096.single_tile_lut(
        {"BM": 240, "BN": 128, "BK": 128, "MAIN_STAGES": 0, "EPI_M": 24, "EPI_M2": 8, "EPI_STAGES": 2})
    lut_s24, _ = c4096.single_tile_lut(
        {"BM": 240, "BN": 128, "BK": 128, "MAIN_STAGES": 0, "EPI_M": 24, "EPI_M2": 24, "EPI_STAGES": 2})
    assert lut_asym != lut_s24

    # B300 2048_512: shared-t0 WLS yields monotone per-config LUTs and eliminates bm80 < bm64
    # inversion on first-tile total cost (lut[r-1] + d_cold) at m=1 and m=32.
    c2048 = gc.GemmCurve.load("sm103_nvidia_b300_148sm_ep2", 2048, 512, "fp8xfp4")
    assert c2048 is not None
    bms = (16, 32, 64, 80)
    store_by_bm = {16: 8, 32: 16, 64: 16, 80: 8}
    totals_m1, totals_m32 = {}, {}
    for bm in bms:
        cfg = {"BM": bm, "BN": 128, "BK": 128, "MAIN_STAGES": 0,
               "EPI_M": store_by_bm[bm], "EPI_M2": store_by_bm[bm], "EPI_STAGES": 2}
        lut, dc = c2048.single_tile_lut(cfg)
        assert all(a <= b + 1e-15 for a, b in zip(lut, lut[1:]))
        totals_m1[bm] = lut[0] + dc
        totals_m32[bm] = lut[31] + dc
    assert totals_m1[16] < totals_m1[64] < totals_m1[80]
    assert totals_m32[16] < totals_m32[64] < totals_m32[80]


def test_gemmcurve_no_builtin_float_sum_version_drift():
    """AST guard: gemmcurve.py must use model._fsum, never builtin sum() on floats."""
    import ast

    src = (ROOT / "weave_moe" / "costmodel" / "gemmcurve.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    sum_calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "sum"
    ]
    assert sum_calls == [], f"builtin sum() breaks Python 3.10 vs 3.12+ 0-bit parity at lines {sum_calls}"


def _m2_cfg(m2=None, stages=4):
    cfg = {
        "BM": 240, "BN": 128, "BK": 128, "MAIN_STAGES": stages,
        "EPI_M": 24, "EPI_STAGES": 2,
    }
    if m2 is not None:
        cfg["EPI_M2"] = m2
    return cfg


def _m2_curve(m2, i_hot):
    return {
        "cfg": _m2_cfg(m2),
        "tau_task_us": 10.0,
        "single_tile": {"i_hot": i_hot, "i_min": i_hot / 2.0, "d_cold": 0.1},
    }


@pytest.mark.parametrize("query_stages", (4, 0))
def test_epi_m2_mismatch_rejects_exact_partial_and_single_tile_fallback(query_stages):
    s24 = _m2_curve(24, 5.0)
    curve = gc.GemmCurve(_make_curve_doc({"bm240s24": s24}, l2_bytes=0))

    mismatch = _m2_cfg(8, query_stages)
    assert curve._lookup(mismatch) is None
    price = curve.tau(mismatch, p_peak_tflops=2500., b_mem_gbps=6000.,
                      b_epi_gbps=6000., b_w=.5, b_a=1., b_o=2.)
    assert price.source == "route_a_first_principles"
    assert curve.single_tile_params(mismatch) is None
    assert curve.single_tile_lut(mismatch) is None

    # Qualified matches and legacy unqualified requests retain their old behavior.
    assert curve._lookup(_m2_cfg(24, query_stages)) is s24
    plain = _m2_cfg(None, query_stages)
    assert curve._lookup(plain) is s24
    assert curve.single_tile_params(plain)["i_hot"] == 5.0


@pytest.mark.parametrize("query_stages", (4, 0))
def test_epi_m2_legacy_fallback_requires_no_colliding_measured_conflict(query_stages):
    legacy = _m2_curve(None, 3.0)
    legacy_only = gc.GemmCurve(_make_curve_doc({"legacy": legacy}, l2_bytes=0))
    query = _m2_cfg(8, query_stages)
    assert legacy_only._lookup(query) is legacy
    assert legacy_only.single_tile_params(query)["i_hot"] == 3.0

    s24 = _m2_curve(24, 5.0)
    for entries in ((("legacy", legacy), ("s24", s24)),
                    (("s24", s24), ("legacy", legacy))):
        curve = gc.GemmCurve(_make_curve_doc(dict(entries), l2_bytes=0))
        assert curve._lookup(query) is None
        assert curve.single_tile_params(query) is None
        assert curve.single_tile_lut(query) is None

        # A request that does not pin EPI_M2 keeps the original first-entry collision rule.
        plain = _m2_cfg(None, query_stages)
        assert curve._lookup(plain) is entries[0][1]
        # The explicitly requested, measured EPI_M2=24 body remains available.
        assert curve._lookup(_m2_cfg(24, query_stages)) is s24


def test_compiled_default_neither_shadows_legacy_nor_loses_host_path():
    legacy = _m2_curve(None, 3.0)
    default = _m2_curve(24, 99.0)
    default["shape_adaptive_bm"] = True
    default["tau_by_bm"] = {"240": {"tau_task_us": 12.5}}

    curve = gc.GemmCurve(
        _make_curve_doc({"compiled_default": default, "legacy": legacy}, l2_bytes=0))
    query = _m2_cfg(8, 0)
    assert curve._lookup(query) is legacy
    assert curve.single_tile_params(query)["i_hot"] == 3.0
    assert curve.host_bm_tau(240) == 12.5

    default_only = gc.GemmCurve(
        _make_curve_doc({"compiled_default": default}, l2_bytes=0))
    assert default_only._lookup(query) is None
    assert default_only.single_tile_params(query) is None
    assert default_only.host_bm_tau(240) == 12.5
