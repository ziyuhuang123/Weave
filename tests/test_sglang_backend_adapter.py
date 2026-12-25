"""CPU unit tests for the thin SGLang adapter.

Verifies the adapter only touches the five stable ``weave_moe.ops`` APIs and covers:
weight transform, single shared buffer pool, precompile once per pool, Prefill dynamic
selection (global token count forwarded), and Decode CUDA Graph batch bucketing.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from weave_moe import ops  # noqa: E402
from integrations.sglang import weave_moe_backend as wb  # noqa: E402


class FakeGroup:
    def __init__(self, size: int = 4):
        self._size = size

    def size(self) -> int:
        return self._size

    def rank(self) -> int:
        return 0


class FakeBuffer:
    def __init__(self, group, kwargs):
        self.group = group
        self.kwargs = kwargs
        self.destroyed = 0
        self.last_selection = {"variant": "bm64"}

    def destroy(self):
        self.destroyed += 1


class FakeWeights:
    def __init__(self, payload):
        self.payload = payload


@pytest.fixture(autouse=True)
def _clear_pool():
    wb.clear_buffer_pool(destroy=True)
    yield
    wb.clear_buffer_pool(destroy=True)


def _install_mocks(monkeypatch):
    calls = {"supports": [], "allocate": [], "transform": [], "precompile": [], "forward": []}

    def supports_moe_config(**kwargs):
        calls["supports"].append(kwargs)
        return types.SimpleNamespace(supported=True, backend="sm100", canonical_precision="fp8xfp4", reason="ok")

    def allocate_symm_buffer(group, **kwargs):
        calls["allocate"].append((group, kwargs))
        return FakeBuffer(group, kwargs)

    def transform_moe_weights(w13, w2, **kwargs):
        calls["transform"].append((w13, w2, kwargs))
        return FakeWeights((w13, w2, kwargs))

    def precompile_mega_moe_variants(buf, w, w2=None, **kwargs):
        calls["precompile"].append((buf, w, w2, kwargs))
        return 7

    def weave_mega_moe(*args, is_capturing=None, **kwargs):
        if is_capturing is not None:
            kwargs["is_capturing"] = is_capturing
        calls["forward"].append((args, kwargs))
        return args[0]

    monkeypatch.setattr(ops, "supports_moe_config", supports_moe_config)
    monkeypatch.setattr(ops, "allocate_symm_buffer", allocate_symm_buffer)
    monkeypatch.setattr(ops, "transform_moe_weights", transform_moe_weights)
    monkeypatch.setattr(ops, "precompile_mega_moe_variants", precompile_mega_moe_variants)
    monkeypatch.setattr(ops, "weave_mega_moe", weave_mega_moe)
    return calls


def test_weight_transform_and_support_probe_use_stable_ops(monkeypatch):
    calls = _install_mocks(monkeypatch)
    group = FakeGroup(4)
    assert wb.supports_weave_layer(
        group, num_experts=128, num_topk=8, hidden_size=2048, intermediate_size=768,
        precision_mode="fp8xfp4", activation="silu").supported
    assert calls["supports"][0]["ep_size"] == 4
    assert calls["supports"][0]["activation"] == "swiglu"

    w = wb.prepare_weights_for_weave("w13", "w2", w13_scale="s1", w2_scale="s2",
                                     precision_mode="fp8xfp4", activation="silu")
    assert isinstance(w, FakeWeights)
    assert calls["transform"][0][0] == "w13"
    assert calls["transform"][0][1] == "w2"
    assert calls["transform"][0][2]["w13_scale"] == "s1"
    assert calls["transform"][0][2]["activation"] == "swiglu"


def test_single_shared_buffer_pool_across_same_shape_layers(monkeypatch):
    calls = _install_mocks(monkeypatch)
    group = FakeGroup(4)
    backend = wb.WeaveMoEBackend(group, max_tokens_per_rank=256,
                                 precision_mode="fp8xfp4", activation="swiglu")
    common = dict(num_experts=128, num_topk=8, hidden_size=2048, intermediate_size=768)
    s0 = backend.build_layer(0, "w13a", "w2a", **common)
    s1 = backend.build_layer(1, "w13b", "w2b", **common)
    assert s0.pool is s1.pool
    assert s0.pool.buffer is s1.pool.buffer
    assert len(calls["allocate"]) == 1
    assert len(calls["transform"]) == 2
    assert calls["transform"][0][2]["sym_buffer"] is s0.pool.buffer
    # A different shape gets a second distinct pool.
    s2 = backend.build_layer(2, "w13c", "w2c", num_experts=256, num_topk=8,
                             hidden_size=4096, intermediate_size=1024)
    assert s2.pool is not s0.pool
    assert len(calls["allocate"]) == 2
    # Destruction is idempotent across shared layers.
    backend.destroy()
    assert s0.pool.buffer.destroyed == 1
    assert s2.pool.buffer.destroyed == 1


def test_precompile_runs_once_per_pool(monkeypatch):
    calls = _install_mocks(monkeypatch)
    group = FakeGroup(4)
    backend = wb.WeaveMoEBackend(group, max_tokens_per_rank=256,
                                 precision_mode="fp8xfp4", precompile=False)
    common = dict(num_experts=128, num_topk=8, hidden_size=2048, intermediate_size=768)
    backend.build_layer(0, "w13a", "w2a", **common)
    backend.build_layer(1, "w13b", "w2b", **common)
    assert calls["precompile"] == []
    assert backend.precompile_all_layers() == 7
    assert backend.precompile_all_layers() == 0  # cached per pool
    assert len(calls["precompile"]) == 1
    assert calls["precompile"][0][0] is backend._layers[0].pool.buffer


def test_prefill_forwards_global_tokens_for_dynamic_selection(monkeypatch):
    calls = _install_mocks(monkeypatch)
    group = FakeGroup(4)
    backend = wb.WeaveMoEBackend(group, max_tokens_per_rank=512, precision_mode="fp8xfp4")
    backend.build_layer("L0", "w13", "w2", num_experts=128, num_topk=8,
                        hidden_size=2048, intermediate_size=768)
    hs = types.SimpleNamespace(shape=(300, 2048))
    # ASTRA R6 P0-F: with no DP stats the adapter only derives local*ep when the caller
    # confirms tokens_uniform=True; an unconfirmed hint is refused (see the R6 suite).
    out = backend.forward(
        "y", layer_id="L0", hidden_states=hs, topk_idx="idx", topk_weights="tw",
        is_capturing=False, tokens_uniform=True)
    assert out == "y"
    args, kwargs = calls["forward"][-1]
    assert kwargs["hidden_states"] is hs
    assert kwargs["num_global_tokens"] == 300 * 4
    assert kwargs["is_capturing"] is False
    assert kwargs["cuda_graph_safe"] is False
    assert kwargs["site"] == "L0"
    assert kwargs["sym_buffer"] is backend._layers["L0"].pool.buffer


def test_decode_cuda_graph_bucketing_and_capture_args(monkeypatch):
    calls = _install_mocks(monkeypatch)
    buckets = [1, 2, 4, 8, 16, 32, 64, 128]
    assert wb.normalize_decode_buckets(buckets) == tuple(buckets)
    assert wb.decode_bucket_for(1, buckets) == 1
    assert wb.decode_bucket_for(9, buckets) == 16
    assert wb.decode_bucket_for(128, buckets) == 128
    with pytest.raises(ValueError):
        wb.decode_bucket_for(129, buckets)

    group = FakeGroup(4)
    backend = wb.WeaveMoEBackend(group, max_tokens_per_rank=512,
                                 precision_mode="fp8xfp4", decode_buckets=buckets)
    backend.build_layer("L0", "w13", "w2", num_experts=128, num_topk=8,
                        hidden_size=2048, intermediate_size=768)
    hs = types.SimpleNamespace(shape=(9, 2048))
    backend.forward("y", layer_id="L0", hidden_states=hs, topk_idx="idx",
                    topk_weights="tw", is_capturing=True)
    args, kwargs = calls["forward"][-1]
    assert kwargs["is_capturing"] is True
    assert kwargs["cuda_graph_safe"] is True
    assert kwargs["tokens_uniform"] is True
    assert kwargs["num_global_tokens"] == 16 * 4
    assert backend._layers["L0"].last_bucket == 16

    # Replay with the explicit captured bucket stays static.
    backend.forward("y", layer_id="L0", hidden_states=hs, topk_idx="idx",
                    topk_weights="tw", is_capturing=True, cuda_graph_bucket=32)
    _, kwargs2 = calls["forward"][-1]
    assert kwargs2["num_global_tokens"] == 32 * 4
    with pytest.raises(ValueError):
        backend.forward("y", layer_id="L0", hidden_states=hs, topk_idx="idx",
                        topk_weights="tw", is_capturing=True, cuda_graph_bucket=8)
