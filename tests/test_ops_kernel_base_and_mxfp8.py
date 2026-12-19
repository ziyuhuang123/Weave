"""Verify explicit kernel_base forwarding & native per-32 MXFP8->MXFP4 rejection across all scale dtypes (Astra R8 PR 12)."""
from __future__ import annotations

import types
from unittest import mock

import pytest

from weave_moe import ops


def test_explicit_kernel_base_overrides_env_in_supports_and_allocate(monkeypatch):
    monkeypatch.setenv("WEAVE_KERNEL_BASE", "v1")
    # Env v1 rejects fp8xfp4 when kernel_base is omitted...
    r_env = ops.supports_moe_config(
        num_experts=64, top_k=4, hidden_size=2048, intermediate_size=512,
        ep_size=4, precision_mode="fp8xfp4", backend_override="sm100",
    )
    assert r_env.supported is False

    # ...but explicit kernel_base='v2' succeeds in BOTH supports_moe_config and allocate_symm_buffer!
    r_exp = ops.supports_moe_config(
        num_experts=64, top_k=4, hidden_size=2048, intermediate_size=512,
        ep_size=4, precision_mode="fp8xfp4", backend_override="sm100", kernel_base="v2",
    )
    assert r_exp.supported is True

    fake_group = types.SimpleNamespace(size=lambda: 4, rank=lambda: 0)
    captured = {}

    def fake_create(*a, **kw):
        captured["kernel_base"] = kw.get("kernel_base")
        return types.SimpleNamespace(kernel_base=kw.get("kernel_base"))

    with mock.patch.object(ops, "_detect_backend", return_value=("sm100", "sm100")), \
            mock.patch("weave_moe.mega.create_sm100_symm_buffer", side_effect=fake_create):
        buf = ops.allocate_symm_buffer(
            fake_group, num_experts=64, num_max_tokens_per_rank=64, num_topk=4,
            hidden_size=2048, intermediate_size=512, precision_mode="fp8xfp4", kernel_base="v2",
        )
    assert buf.kernel_base == "v2"
    assert captured["kernel_base"] == "v2"


@pytest.mark.parametrize("scale_kind", ["uint8", "float32", "float8_e8m0fnu"])
def test_native_per32_mxfp8_to_mxfp4_compression_refused_upfront_all_dtypes(scale_kind):
    torch = pytest.importorskip("torch")
    if scale_kind == "float8_e8m0fnu" and not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("torch.float8_e8m0fnu not present in this torch build")

    E, H, I = 2, 512, 512
    w13 = torch.randn((E, 2 * I, H)).to(torch.float8_e4m3fn)
    w2 = torch.randn((E, H, I)).to(torch.float8_e4m3fn)
    if scale_kind == "uint8":
        s13 = torch.full((E, 2 * I, H // 32), 127, dtype=torch.uint8)
        s2 = torch.full((E, H, I // 32), 127, dtype=torch.uint8)
    elif scale_kind == "float32":
        s13 = torch.ones((E, 2 * I, H // 32), dtype=torch.float32)
        s2 = torch.ones((E, H, I // 32), dtype=torch.float32)
    else:
        dt = getattr(torch, "float8_e8m0fnu")
        s13 = torch.ones((E, 2 * I, H // 32), dtype=torch.float32).to(dt)
        s2 = torch.ones((E, H, I // 32), dtype=torch.float32).to(dt)

    dequant_calls = []
    with mock.patch.object(ops, "_detect_backend", return_value=("sm100", "sm100")), \
            mock.patch.object(ops, "_dequant_block_fp8_2d", side_effect=lambda *a, **k: dequant_calls.append(1)):
        with pytest.raises(NotImplementedError, match="Native per-32 MXFP8"):
            ops.transform_moe_weights(
                w13, w2, w13_scale=s13, w2_scale=s2,
                precision_mode="fp8xfp4", weight_format="mxfp4",
            )
    assert dequant_calls == [], "must fail upfront before entering block-FP8 dequantization"
