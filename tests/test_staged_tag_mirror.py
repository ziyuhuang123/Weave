"""Exercise the cross-rank tag check with real CPU tensors and a device-read guard."""
from pathlib import Path
import importlib.util
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
spec = importlib.util.spec_from_file_location(
    "_staged_tag_features", Path(__file__).resolve().parents[1] / "weave_moe/mega/features.py")
features = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = features
spec.loader.exec_module(features)


def make_pipe(monkeypatch, size=2):
    group = SimpleNamespace(size=lambda: 4, rank=lambda: 1)
    buf = SimpleNamespace(num_experts=16, group=group, topk_idx=torch.zeros(8, 2, dtype=torch.long))
    monkeypatch.setattr(features, "extract_routing_vec", lambda *args: args[-1].zero_())
    return buf, features.BatchedFeaturePipeline(buf, capacity=size, auto_grow=True)


def lane(pipe, i):
    return pipe._tag_base() + i * features.TAG_LANES


def reduced(pipe, i, tag):
    start = lane(pipe, i)
    pipe._cpu[start:start + features.IDENTITY_LANES] = torch.tensor(tag, dtype=torch.int32)


def flag(pipe, i):
    return int(pipe._gpu[lane(pipe, i) + features.IDENTITY_LANES])


def test_mixed_tag_grow_restore(monkeypatch):
    buf, p = make_pipe(monkeypatch)
    p.extract(0, buf, 8, tag=(11, 13))
    p.extract(1, buf, 8, tag=(17, 19))
    reduced(p, 0, (22, 26))
    reduced(p, 1, (34, 39))
    p._stage_impure_flags()
    assert [flag(p, i) for i in range(2)] == [0, 1]
    p.extract(5, buf, 8, tag=(6, 9))
    reduced(p, 0, (33, 40))
    reduced(p, 1, (51, 57))
    reduced(p, 5, (12, 18))
    p._stage_impure_flags()
    assert [flag(p, i) for i in range(8)] == [1, 0, 0, 0, 0, 0, 0, 0]
    p.extract(0, buf, 8, tag=(0, 0))
    p.extract(5, buf, 8, tag=(6, 10))
    p._stage_impure_flags()
    assert [flag(p, i) for i in range(8)] == [0, 0, 0, 0, 0, 1, 0, 0]


def test_no_device_readback(monkeypatch):
    buf, p = make_pipe(monkeypatch)
    p.extract(0, buf, 8, tag=(11, 13))
    reduced(p, 0, (22, 25))
    original = torch.Tensor.tolist
    device_store = p._gpu.untyped_storage().data_ptr()

    def guarded(t):
        assert t.untyped_storage().data_ptr() != device_store
        return original(t)

    monkeypatch.setattr(torch.Tensor, "tolist", guarded)
    p._stage_impure_flags()
    assert flag(p, 0) == 1


@pytest.mark.parametrize("tag,combined,expected", [
    ((0, 0), (2, 9), 0), ((1, 2), (0, 0), 0), ((0, 7), (0, 28), 0),
    ((0, 7), (1, 28), 1), ((3, 4), (9, 16), 1), ((4,), (8, 12), 1),
])
def test_all_lanes(monkeypatch, tag, combined, expected):
    buf, p = make_pipe(monkeypatch)
    p._stage_impure_flags()
    p.extract(0, buf, 8, tag=tag)
    reduced(p, 0, combined)
    p._stage_impure_flags()
    assert flag(p, 0) == expected
    assert flag(p, 1) == 0
