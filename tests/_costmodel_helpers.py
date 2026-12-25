"""Shared setup and fixtures for the cost-model tests."""

from __future__ import annotations

import sys
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
_REPO = _TESTS_DIR.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_TESTS_DIR))

from weave_test_doubles import load_mega  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
M = load_mega()
cm, cc, cfgmod, fp, feat = (M["costmodel"], M["costmodel_calibrate"], M["config"],
                            M["fingerprint"], M["features"])

B300 = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, 4)
H20 = fp.HardwareFingerprint(9, 0, "NVIDIA H20", 78, 232448, 52428800, 8)

__all__ = [
    "B300", "H20", "M", "REPO", "cc", "cfgmod", "cm", "feat", "fp", "op_profile",
    "routing_for", "variants",
]


def variants():
    return [
        cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "64:16:128"},
                   64, t0_us=4.0, tau_us=10.0, gamma_us=0.05),
        cm.Variant("bm96", {"WEAVE_GEMM1_CONFIG": "96:16", "WEAVE_GEMM2_CONFIG": "96:8"},
                   96, t0_us=4.0, tau_us=12.0, gamma_us=0.05),
    ]


def op_profile():
    return cm.OpProfile(
        B300.hw_id,
        {"E": 8, "K": 2, "H": 64, "I": 32, "shared": 0, "mma_type": "fp8xfp4", "ep": 4},
        {"WEAVE_REG_PULL_BYTES": "2048"}, variants())


def routing_for(p, E, K, world):
    topk, s, _, _ = cc.build_calibration_topk(p, E, K, world)
    return topk, s
