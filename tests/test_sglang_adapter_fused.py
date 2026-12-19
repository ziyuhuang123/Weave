"""Unit tests for thin SGLang adapter Part 4: in-place weight prep and fused runner."""
from __future__ import annotations

import types
from unittest import mock

import pytest
import torch

from integrations.sglang import weave_moe_backend as sgl


class _Param:
    def __init__(self, data):
        self.data = data


def test_prepare_moe_weights_rebinds_weights_and_scales_and_rejects_bias():
    layer = types.SimpleNamespace(
        w13_weight=_Param("raw13"),
        w2_weight=_Param("raw2"),
        w13_scale=_Param("s13_raw"),
        w2_scale=_Param("s2_raw"),
        moe_runner_config=types.SimpleNamespace(activation="silu"),
    )
    with pytest.raises(ValueError, match="bias"):
        sgl.prepare_moe_weights_for_weave(layer, precision_mode="fp8xfp8", has_bias=True)

    fake_transformed = types.SimpleNamespace(
        l1_weights=("packed13", "packed_s13"),
        l2_weights=("packed2", "packed_s2"),
    )
    with mock.patch.object(sgl.weave_ops, "transform_moe_weights", return_value=fake_transformed):
        out = sgl.prepare_moe_weights_for_weave(
            layer,
            precision_mode="fp8xfp8",
            w13_scale="s13_raw",
            w2_scale="s2_raw",
            scale_names=("w13_scale", "w2_scale"),
        )
    assert out is fake_transformed
    assert layer.w13_weight.data == "packed13" and layer.w13_scale.data == "packed_s13"
    assert layer.w2_weight.data == "packed2" and layer.w2_scale.data == "packed_s2"
    assert layer._weave_weights is fake_transformed
    assert layer._weave_precision == "fp8xfp8"
    assert layer._weave_buffer is None


def test_run_weave_moe_fused_strict_dp_capacity_and_v0_safe():
    buf = types.SimpleNamespace(num_max_tokens_per_rank=16, ep_size=4)
    layer = types.SimpleNamespace(
        layer_id=7,
        hidden_size=8,
        _weave_weights="W",
        _weave_buffer=buf,
        should_fuse_routed_scaling_factor_in_topk=False,
    )
    qinfo = sgl.weave_quant_info(layer)
    rcfg = types.SimpleNamespace(activation="swiglu", swiglu_limit=None, routed_scaling_factor=2.5)
    x = torch.zeros((3, 8), dtype=torch.bfloat16)
    topk = types.SimpleNamespace(topk_ids=torch.zeros((3, 2), dtype=torch.int64),
                                 topk_weights=torch.ones((3, 2), dtype=torch.float32))
    disp = types.SimpleNamespace(hidden_states=x, topk_output=topk)

    with pytest.raises(TypeError, match="quant_info"):
        sgl.run_weave_moe_fused(disp, object(), rcfg)

    layer._weave_buffer = None
    with pytest.raises(RuntimeError, match="no symmetric buffer"):
        sgl.run_weave_moe_fused(disp, qinfo, rcfg)
    layer._weave_buffer = buf

    big_disp = types.SimpleNamespace(hidden_states=torch.zeros((17, 8), dtype=torch.bfloat16), topk_output=topk)
    with pytest.raises(ValueError, match="exceeds the per-rank capacity"):
        sgl.run_weave_moe_fused(big_disp, qinfo, rcfg)

    with mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False), \
         mock.patch.object(sgl, "_dp_global_tokens", return_value=(None, False)):
        with pytest.raises(ValueError, match="cannot derive num_global_tokens"):
            sgl.run_weave_moe_fused(disp, qinfo, rcfg)

    seen = []

    def v0_mega(y, l1, l2, sym_buffer, **kwargs):
        seen.append(dict(kwargs))
        y.fill_(1.0)
        return y

    sgl._NAMED_KWARG_CACHE.clear()
    with mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False), \
         mock.patch.object(sgl, "_dp_global_tokens", return_value=(16, False)), \
         mock.patch.object(sgl.weave_ops, "weave_mega_moe", v0_mega):
        out = sgl.run_weave_moe_fused(disp, qinfo, rcfg)
    assert out.shape == (3, 8) and out.dtype == torch.bfloat16
    assert seen[-1]["num_global_tokens"] == 16 and seen[-1]["tokens_uniform"] is False
    assert seen[-1]["routed_scaling_factor"] == 2.5
    assert "is_capturing" not in seen[-1]
    assert len(sgl.__all__) == len(set(sgl.__all__))
