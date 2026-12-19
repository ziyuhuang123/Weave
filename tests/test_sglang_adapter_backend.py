"""Unit tests for thin SGLang adapter Part 2: WeaveMoEBackend lifecycle and dispatch."""
from __future__ import annotations

import types
from unittest import mock

import pytest

from integrations.sglang import weave_moe_backend as sgl


def _group(size: int = 4):
    return types.SimpleNamespace(size=lambda: size, rank=lambda: 0)


def _tensor_stub(rows: int, cols: int = 16):
    return types.SimpleNamespace(shape=(rows, cols))


def test_backend_duplicate_layers_single_pool_and_clean_destroy():
    sgl.clear_buffer_pool(destroy=False)
    destroyed = [0]
    allocs = [0]
    transforms = [0]

    def fake_alloc(*a, **k):
        allocs[0] += 1
        return types.SimpleNamespace(destroy=lambda: destroyed.__setitem__(0, destroyed[0] + 1))

    def fake_transform(*a, **k):
        transforms[0] += 1
        return types.SimpleNamespace(tag=transforms[0])

    grp = _group(4)
    be = sgl.WeaveMoEBackend(grp, max_tokens_per_rank=64, precision_mode="fp8xfp4", kernel_base="v2")
    with mock.patch.object(sgl.weave_ops, "supports_moe_config",
                           return_value=types.SimpleNamespace(supported=True, reason="ok")), \
         mock.patch.object(sgl.weave_ops, "allocate_symm_buffer", side_effect=fake_alloc), \
         mock.patch.object(sgl.weave_ops, "transform_moe_weights", side_effect=fake_transform):
        s0 = be.build_layer(0, "w13", "w2", num_experts=128, num_topk=8, hidden_size=2048, intermediate_size=1024)
        s0_dup = be.build_layer(0, "w13", "w2", num_experts=128, num_topk=8, hidden_size=2048, intermediate_size=1024)
        s1 = be.build_layer(1, "w13", "w2", num_experts=128, num_topk=8, hidden_size=2048, intermediate_size=1024)
        assert s0 is s0_dup
        assert s0.pool is s1.pool
        assert allocs[0] == 1 and transforms[0] == 2 and s0.pool.refcount == 1
        be.destroy()
        assert destroyed[0] == 1 and s0.pool.refcount == 0 and len(sgl._BUFFER_POOL) == 0


def test_backend_check_supported_forwards_explicit_kernel_base(monkeypatch):
    monkeypatch.setenv("WEAVE_KERNEL_BASE", "v1")
    be = sgl.WeaveMoEBackend(_group(4), max_tokens_per_rank=64, precision_mode="fp8xfp4", kernel_base="v2")
    rep = be.check_supported(
        num_experts=128, num_topk=8, hidden_size=2048, intermediate_size=1024, backend_override="sm100"
    )
    assert rep.supported


def test_backend_forward_strict_dp_tokens_and_decode_bucket_v0_safe():
    sgl.clear_buffer_pool(destroy=False)
    calls = []

    def v0_mega(y, l1, l2, sym_buffer, **kwargs):
        calls.append(dict(kwargs))
        return y

    be = sgl.WeaveMoEBackend(_group(4), max_tokens_per_rank=64, precision_mode="fp8xfp4", decode_buckets=[4, 8, 16])
    with mock.patch.object(sgl.weave_ops, "supports_moe_config",
                           return_value=types.SimpleNamespace(supported=True, reason="ok")), \
         mock.patch.object(sgl.weave_ops, "allocate_symm_buffer", return_value=types.SimpleNamespace()), \
         mock.patch.object(sgl.weave_ops, "transform_moe_weights", return_value="W"), \
         mock.patch.object(sgl.weave_ops, "weave_mega_moe", v0_mega):
        sgl._NAMED_KWARG_CACHE.clear()
        be.build_layer(0, "w13", "w2", num_experts=128, num_topk=8, hidden_size=2048, intermediate_size=1024)
        # Missing DP counts and unconfirmed tokens_uniform must raise (never fabricate local * ep).
        with mock.patch.object(sgl, "_dp_global_tokens", return_value=(None, False)):
            with pytest.raises(ValueError, match="cannot derive num_global_tokens"):
                be.forward("Y", layer_id=0, hidden_states=_tensor_stub(3), topk_idx="I", topk_weights="W")
        # Real DP counts [3, 5] over EP=4 -> global=16, uniform=False.
        with mock.patch.object(sgl, "_dp_global_tokens", return_value=(16, False)):
            be.forward("Y", layer_id=0, hidden_states=_tensor_stub(3), topk_idx="I", topk_weights="W")
            assert calls[-1]["num_global_tokens"] == 16 and calls[-1]["tokens_uniform"] is False
            assert "is_capturing" not in calls[-1]
        # CUDA Graph capture picks decode bucket 8 -> global=32, uniform=True, V0 gets no is_capturing.
        be.forward("Y", layer_id=0, hidden_states=_tensor_stub(5), topk_idx="I", topk_weights="W", is_capturing=True)
        assert calls[-1]["num_global_tokens"] == 32 and calls[-1]["tokens_uniform"] is True
        assert calls[-1]["cuda_graph_safe"] is True and "is_capturing" not in calls[-1]
