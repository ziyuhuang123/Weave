"""Unit tests for thin SGLang adapter Part 1: BufferSpec, SharedBufferPool, and V0 guard."""
from __future__ import annotations

import types
from unittest import mock

import pytest

from integrations.sglang import weave_moe_backend as sgl


def _group(size: int = 4):
    return types.SimpleNamespace(size=lambda: size, rank=lambda: 0)


def test_is_capturing_kwargs_ignores_var_keyword_for_frozen_v0():
    """Astra R8 R7 fix: V0 ops.weave_mega_moe(**kwargs) must NOT receive is_capturing."""
    def v0_like(y, l1, l2, sym_buffer, **kwargs):
        return (y, kwargs)

    def new_like(y, l1, l2, sym_buffer, *, is_capturing=None, **kwargs):
        return (y, is_capturing)

    sgl._NAMED_KWARG_CACHE.clear()
    with mock.patch.object(sgl.weave_ops, "weave_mega_moe", v0_like):
        assert sgl._is_capturing_kwargs(False) == {}
        assert sgl._is_capturing_kwargs(True) == {}

    sgl._NAMED_KWARG_CACHE.clear()
    with mock.patch.object(sgl.weave_ops, "weave_mega_moe", new_like):
        assert sgl._is_capturing_kwargs(False) == {"is_capturing": False}
        assert sgl._is_capturing_kwargs(True) == {"is_capturing": True}


def test_shared_buffer_pool_dedup_refcount_and_eviction():
    sgl.clear_buffer_pool(destroy=False)
    destroyed = [0]
    allocs = [0]

    def fake_alloc(*a, **k):
        allocs[0] += 1
        return types.SimpleNamespace(destroy=lambda: destroyed.__setitem__(0, destroyed[0] + 1))

    grp = _group(4)
    spec = sgl.BufferSpec(
        num_experts=128, num_max_tokens_per_rank=64, num_topk=8,
        hidden_size=2048, intermediate_size=512, precision_mode="fp8xfp4",
    )
    with mock.patch.object(sgl.weave_ops, "allocate_symm_buffer", side_effect=fake_alloc):
        p1 = sgl.get_shared_buffer(grp, spec).acquire()
        p2 = sgl.get_shared_buffer(grp, spec).acquire()
        assert p1 is p2 and allocs[0] == 1 and p1.refcount == 2
        assert p1.release() == 1 and destroyed[0] == 0
        assert p2.release() == 0 and destroyed[0] == 1
        assert len(sgl._BUFFER_POOL) == 0


def test_decode_bucket_normalization_and_bounds():
    assert sgl.normalize_decode_buckets([16, 4, 4, 8]) == (4, 8, 16)
    assert sgl.decode_bucket_for(5, [4, 8, 16]) == 8
    with pytest.raises(ValueError, match="exceed the largest"):
        sgl.decode_bucket_for(17, [4, 8, 16])
    with pytest.raises(ValueError, match="positive"):
        sgl.decode_bucket_for(0, [4, 8, 16])


def test_supports_and_validate_weave_layer_forward_kernel_base(monkeypatch):
    grp = _group(4)
    monkeypatch.setenv("WEAVE_KERNEL_BASE", "v1")
    rep_ok = sgl.validate_weave_layer(
        grp, num_experts=128, num_topk=8, hidden_size=2048, intermediate_size=1024,
        precision_mode="fp8xfp4", kernel_base="v2", backend_override="sm100",
    )
    assert rep_ok.supported
    with pytest.raises(ValueError, match="does not support"):
        sgl.validate_weave_layer(
            grp, num_experts=128, num_topk=8, hidden_size=2048, intermediate_size=1024,
            precision_mode="fp8xfp4", kernel_base="v1", backend_override="sm100",
        )

    def v0_supports(num_experts, top_k, hidden_size, intermediate_size, ep_size,
                    precision_mode="auto", num_shared_experts=0, activation="swiglu",
                    backend_override=None):
        return types.SimpleNamespace(supported=True, reason="v0")

    sgl._NAMED_KWARG_CACHE.clear()
    with mock.patch.object(sgl.weave_ops, "supports_moe_config", v0_supports):
        rep_v0 = sgl.supports_weave_layer(
            grp, num_experts=128, num_topk=8, hidden_size=2048, intermediate_size=1024,
            precision_mode="fp8xfp4", kernel_base="v2",
        )
        assert rep_v0.supported
