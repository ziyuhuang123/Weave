"""Regression gate for NV capability limits: top_k<=32, ep<=72, FP8 v2 16384B hidden budget (Astra R6 GO)."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from weave_moe import ops


def test_nv_rejects_top_k_gt_32():
    for backend, prec in (("sm100", "fp8xfp4"), ("sm90", "fp8xfp8")):
        rep = ops.supports_moe_config(
            num_experts=64, top_k=33, hidden_size=2048, intermediate_size=512,
            ep_size=4, precision_mode=prec, backend_override=backend,
        )
        assert not rep.supported and "top_k <= 32" in rep.reason


def test_nv_enforces_kNumMaxRanks_72_boundary():
    for backend, prec in (("sm100", "fp8xfp4"), ("sm90", "fp8xfp8")):
        ok = ops.supports_moe_config(
            num_experts=144, top_k=2, hidden_size=2048, intermediate_size=1024,
            ep_size=72, precision_mode=prec, backend_override=backend,
        )
        assert ok.supported, ok.reason
        bad = ops.supports_moe_config(
            num_experts=146, top_k=2, hidden_size=2048, intermediate_size=1024,
            ep_size=73, precision_mode=prec, backend_override=backend,
        )
        assert not bad.supported and "72" in bad.reason


def test_sm100_fp8xfp4_v2_hidden_byte_budget():
    # Default v2 base pulls 1B FP8 activations: H=10240 (10240B <= 16384B) must pass,
    # while H=16896 (16896B > 16384B) must fail.
    ok = ops.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=10240, intermediate_size=1024,
        ep_size=4, precision_mode="fp8xfp4", backend_override="sm100",
    )
    assert ok.supported, ok.reason
    bad = ops.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=16896, intermediate_size=1024,
        ep_size=4, precision_mode="fp8xfp4", backend_override="sm100",
    )
    assert not bad.supported and "16384" in bad.reason
