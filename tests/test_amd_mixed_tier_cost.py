"""Warm measurements of adaptive GEMM tiles with mixed heights."""
import math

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
        {"points": points}, GK, NB, C, E16, E32, E64, ALPHA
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
