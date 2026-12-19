"""AMD EP8 weight cache must stay safe and byte-exact under torch.inference_mode()."""
from __future__ import annotations

import types
from collections import OrderedDict

import pytest

from weave_moe.mega.amd_ep8 import AMDEP8Runtime


def _make_runtime_double(torch, *, experts: int = 32, hidden: int = 256, inter: int = 128):
    class _Bench:
        def __init__(self):
            self.calls = 0

        def shuffle_weight_16x16(self, w):
            self.calls += 1
            return w.clone()

    rt = AMDEP8Runtime.__new__(AMDEP8Runtime)
    rt.spec = types.SimpleNamespace(experts=experts, hidden=hidden, intermediate=inter)
    rt.buffer = types.SimpleNamespace(device=torch.device("cpu"))
    rt.bench = _Bench()
    rt._weight_key = None
    rt._ck_weights = None
    rt._ctx_key = None
    rt._weight_cache = OrderedDict()
    rt._weight_refs = {}
    rt._weight_generation = 0
    rt.trust_weight_generation = False
    return rt


def _bytes_like(torch, shape):
    return (torch.randn(shape) * 64.0).round().clamp(-128, 127).to(torch.int8).view(torch.uint8)


def _weight_pair(torch, shape):
    return (
        _bytes_like(torch, shape),
        torch.rand((shape[0], shape[1] // 128, shape[2] // 128), dtype=torch.float32),
    )


def test_inference_tensor_inplace_copy_reshuffles_with_zero_stale_bytes():
    torch = pytest.importorskip("torch")
    epr, hidden, inter = 4, 256, 128
    l1_shape, l2_shape = (epr, 2 * inter, hidden), (epr, hidden, inter)

    with torch.inference_mode():
        l1, l2 = _weight_pair(torch, l1_shape), _weight_pair(torch, l2_shape)
        assert l1[0].is_inference()
        rt = _make_runtime_double(torch, experts=epr * 8, hidden=hidden, inter=inter)

        before = [t.clone() for t in rt._weights(l1, l2)]
        assert rt.bench.calls == 2
        # Cache hit when bytes have not changed.
        same = rt._weights(l1, l2)
        assert rt.bench.calls == 2
        assert torch.equal(same[0], before[0])

        # In-place rebind: id / data_ptr / shape / dtype / device all stay unchanged.
        ptr = l1[0].data_ptr()
        l1[0].copy_(_bytes_like(torch, l1_shape))
        l2[0].copy_(_bytes_like(torch, l2_shape))
        assert l1[0].data_ptr() == ptr

        after = rt._weights(l1, l2)
        assert rt.bench.calls == 4
        for out, src in ((after[0], l1[0]), (after[2], l2[0])):
            assert torch.equal(out, src)
        assert not torch.equal(before[0], after[0])


def test_normal_tensor_uses_version_counter_without_copying_bytes():
    torch = pytest.importorskip("torch")
    epr, hidden, inter = 4, 256, 128
    l1, l2 = _weight_pair(torch, (epr, 2 * inter, hidden)), _weight_pair(torch, (epr, hidden, inter))
    rt = _make_runtime_double(torch, experts=epr * 8, hidden=hidden, inter=inter)

    rt._weights(l1, l2)
    assert rt.bench.calls == 2
    rt._weights(l1, l2)
    assert rt.bench.calls == 2
    l1[0].copy_(_bytes_like(torch, l1[0].shape))
    after = rt._weights(l1, l2)
    assert rt.bench.calls == 4
    assert torch.equal(after[0], l1[0])


def test_invalidate_weight_cache_and_trust_weight_generation():
    torch = pytest.importorskip("torch")
    rt = _make_runtime_double(torch)
    rt.trust_weight_generation = True
    with torch.inference_mode():
        t = _bytes_like(torch, (4, 8))
        k1 = rt._tensor_generation(t)
        t.copy_(_bytes_like(torch, (4, 8)))
        k2 = rt._tensor_generation(t)
    assert k1 == k2
    assert rt.weight_generation == 0
    assert rt.invalidate_weight_cache() == 1
    assert rt.weight_generation == 1
    assert rt._tensor_generation(t) != k2
    assert not rt._weight_cache and not rt._weight_refs
    assert rt._weight_key is None and rt._ck_weights is None
