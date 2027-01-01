"""Warm measurements of adaptive GEMM tiles with mixed heights."""
import math

import pytest

from weave_moe.costmodel import _model_amd_eval as amd


GK = "gemm1_us"
NB, C = 1.0, 2.0
E16, E32, E64 = 8.0, 12.0, 16.0
ALPHA = 0.5
FLOOR = 40.0
RATIO = 0.375


def _point(tiers, ratio=1.0, big_residual=None):
    nt = [float(tiers.get(str(t), 0)) for t in (16, 32, 64, 128, 256)]
    tiles = sum(nt)
    x = tiles * NB / C
    fw = 1.0 + ALPHA * (math.ceil(x) / x - 1.0)
    small = (nt[0] * E16 + nt[1] * E32 + nt[2] * E64) * (NB / C)
    big = 2.0 * nt[3] + 4.0 * nt[4]
    big_us = (
        ratio * big * E64 * (NB / C) * fw
        if big_residual is None else big_residual
    )
    return {
        "n_act": 1,
        "tiles": tiles,
        "tiers": tiers,
        GK: FLOOR + small * fw + big_us,
    }


def _floor_anchors():
    return [_point({"16": 1}), _point({"32": 1})]


def _corr(points):
    return amd._big_tier_corr(
        {"points": points}, GK, NB, C, E16, E32, E64, ALPHA,
        mixed_tier_cost="residual_v1",
    )


def test_mixed_anchors_recover_known_ratio_and_prefer_high_purity():
    points = _floor_anchors() + [
        _point({"64": 1, "128": 1}, RATIO),       # purity 2/3
        _point({"32": 1, "256": 1}, RATIO),       # purity 8/9
        _point({"64": 3, "128": 1}, 0.875),       # purity 2/5: excluded
        _point({"64": 5, "256": 1}, 0.875),       # purity 4/9: excluded
    ]
    assert _corr(points) == RATIO


def test_pure_big_behavior_is_unchanged():
    points = _floor_anchors() + [
        _point({"128": 1}, RATIO),
        _point({"256": 1}, RATIO),
    ]
    assert _corr(points) == RATIO


def test_low_purity_anchors_remain_the_fallback():
    points = _floor_anchors() + [
        _point({"64": 3, "128": 1}, RATIO),
        _point({"64": 5, "256": 1}, RATIO),
    ]
    assert _corr(points) == RATIO


def test_nonpositive_big_residuals_are_skipped():
    zero = _point({"16": 1, "128": 1}, big_residual=0.0)
    negative = _point({"16": 1, "128": 1}, big_residual=-2.0)

    assert _corr(_floor_anchors() + [zero, negative]) == 1.0
    assert _corr(
        _floor_anchors()
        + [zero, negative, _point({"64": 1, "128": 1}, RATIO)]
    ) == RATIO


@pytest.mark.parametrize("stage", ["g1", "g2"])
def test_only_new_curve_documents_opt_in_to_the_residual_fit(stage):
    hp = amd.HwParams(
        hw_id="synthetic", precision="fp8xfp8", family="cdna3", num_sms=2,
        b_mem=800.0, b_epi=800.0, t_hoff=0.0, t0=0.0, alpha_wave=ALPHA,
    )
    points = _floor_anchors() + [_point({"64": 1, "128": 1}, ratio=0.75)]
    for p in points:
        p["gemm2_us"] = p[GK]
    curve = {"curves": {
        "a16": {"te1": E16, "te2": E16},
        "a32": {"te1": E32, "te2": E32},
        "a64": {"te1": E64, "te2": E64},
        "auto": {"points": points, "n_blk1": 1, "n_blk2": 1},
    }}

    def warm(doc):
        rates = amd._curve_tile_times(doc, "auto", stage, True, 64, 256, 128, hp, 1.0)
        return [te for _, te in rates]

    # At one full wave the measured work beyond the floor is 8 + 12 us.
    # Treating all 20 us as large-tile work saturates the legacy ratio at 1.
    assert warm(curve) == [E16, E32, E64, 32.0, 64.0]
    assert warm(dict(curve, mixed_tier_cost="legacy")) == warm(curve)
    assert warm(dict(curve, mixed_tier_cost="residual_v1")) == [E16, E32, E64, 24.0, 48.0]
    with pytest.raises(ValueError, match="mixed_tier_cost"):
        warm(dict(curve, mixed_tier_cost="unknown"))
