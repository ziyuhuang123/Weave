"""Regression gate: public ops API must reject unsupported shared experts instead of silently dropping them."""
from __future__ import annotations

from pathlib import Path
import sys
import types
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from weave_moe import ops


def test_supports_moe_config_rejects_shared_experts():
    for backend, ep, prec in (("sm100", 4, "fp8xfp4"), ("sm90", 8, "fp8xfp8"), ("gfx942", 8, "fp8xfp8")):
        rep = ops.supports_moe_config(
            num_experts=256,
            top_k=8,
            hidden_size=2048,
            intermediate_size=512,
            ep_size=ep,
            precision_mode=prec,
            num_shared_experts=1,
            backend_override=backend,
        )
        assert not rep.supported
        assert "shared experts" in rep.reason.lower()


def test_transform_moe_weights_rejects_shared_weights():
    w13 = torch.randn(4, 512, 256, dtype=torch.bfloat16)
    w2 = torch.randn(4, 256, 256, dtype=torch.bfloat16)
    sw13 = torch.randn(1, 512, 256, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="shared experts"):
        ops.transform_moe_weights(w13, w2, precision_mode="bf16", shared_w13=sw13)


def test_weave_mega_moe_rejects_shared_experts_buffer_and_weights():
    y = torch.zeros(4, 256, dtype=torch.bfloat16)
    buf_with_shared = types.SimpleNamespace(num_shared_experts=1)
    with pytest.raises(NotImplementedError, match="shared experts"):
        ops.weave_mega_moe(y, None, sym_buffer=buf_with_shared)

    buf_clean = types.SimpleNamespace(num_shared_experts=0)
    tw = ops.TransformedMoEWeights(
        l1_weights=None,
        l2_weights=None,
        precision_mode="bf16",
        backend_name="sm100",
        shared_l1_weights=torch.zeros(1),
    )
    with pytest.raises(NotImplementedError, match="shared experts"):
        ops.weave_mega_moe(y, tw, sym_buffer=buf_clean)
