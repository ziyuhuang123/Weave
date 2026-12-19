"""Unit tests for thin SGLang adapter Part 3: model layer scan, buffer allocation, and envs."""
from __future__ import annotations

import types
from unittest import mock

import pytest

from integrations.sglang import weave_moe_backend as sgl


def _group(size: int = 4):
    return types.SimpleNamespace(size=lambda: size, rank=lambda: 0)


def _runner_backend(name: str):
    return types.SimpleNamespace(value=name, is_weave=lambda: name == "weave")


def _layer(layer_id: int, *, precision=None, weights=None, backend_name: str = "weave"):
    runner = types.SimpleNamespace(runner_backend=_runner_backend(backend_name))
    m = types.SimpleNamespace(
        layer_id=layer_id,
        num_experts=128,
        hidden_size=2048,
        intermediate_size_per_partition=1024,
        moe_runner_config=types.SimpleNamespace(top_k=8, activation="swiglu"),
        quant_method=types.SimpleNamespace(runner=runner),
    )
    if precision is not None:
        m._weave_precision = precision
    if weights is not None:
        m._weave_weights = weights
    return m


def _model(*layers):
    return types.SimpleNamespace(modules=lambda: list(layers))


def test_scan_filters_real_triton_runner_and_rejects_missing_weights():
    triton_unprepared = _layer(0, precision=None, weights=None, backend_name="triton")
    weave_ok = _layer(1, precision="fp8xfp8", weights=object(), backend_name="weave")
    scanned = sgl._scan_model_layers(_model(triton_unprepared, weave_ok))
    assert len(scanned) == 1 and scanned[0]["layer_id"] == 1

    # Precision marker without converted weights must be rejected.
    weave_prec_only = _layer(2, precision="bf16", weights=None, backend_name="weave")
    with pytest.raises(ValueError, match="prepare_moe_weights_for_weave"):
        sgl._scan_model_layers(_model(weave_prec_only))


def test_allocate_weave_moe_buffers_isolates_mixed_precision_and_forwards_kernel_base(monkeypatch):
    sgl.clear_buffer_pool(destroy=False)
    monkeypatch.setenv("WEAVE_KERNEL_BASE", "v1")
    seen_kbs = []

    def fake_alloc(*a, **k):
        seen_kbs.append(k.get("kernel_base"))
        return types.SimpleNamespace(tag=len(seen_kbs), destroy=lambda: None)

    l0 = _layer(0, precision="fp8xfp4", weights=object())
    l1 = _layer(1, precision="bf16", weights=object())
    with mock.patch.object(sgl.weave_ops, "_detect_backend", return_value=("sm100", "sm103")), \
         mock.patch.object(sgl.weave_ops, "allocate_symm_buffer", side_effect=fake_alloc):
        be = sgl.allocate_weave_moe_buffers(
            _model(l0, l1),
            ep_group=_group(4),
            max_tokens_per_rank=64,
            kernel_base="v2",
            layer_configs=[],
        )
    # Two distinct precision pools allocated, both bound to their layers, kernel_base="v2" honored.
    assert len(seen_kbs) == 2 and seen_kbs == ["v2", "v2"]
    assert l0._weave_buffer is not l1._weave_buffer
    be.destroy()


def test_validate_weave_envs_and_capacity(monkeypatch):
    monkeypatch.setenv("SGLANG_WEAVE_MAX_TOKENS_PER_RANK", "256")
    monkeypatch.setenv("SGLANG_WEAVE_PRECISION", "fp8xfp4")
    sgl.validate_weave_envs()
    assert sgl.resolve_weave_max_tokens_per_rank() == 256

    monkeypatch.setenv("SGLANG_WEAVE_MAX_TOKENS_PER_RANK", "-1")
    with pytest.raises(ValueError, match="must be 0"):
        sgl.validate_weave_envs()

    monkeypatch.setenv("SGLANG_WEAVE_MAX_TOKENS_PER_RANK", "0")
    monkeypatch.setenv("SGLANG_WEAVE_PRECISION", "bogus_fp9")
    with pytest.raises(ValueError, match="SGLANG_WEAVE_PRECISION"):
        sgl.validate_weave_envs()
