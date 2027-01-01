from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from weave_moe.mega.features import (  # noqa: E402
    _extract_routing_vec_fallback as extract,
)


class ListVec(list):
    def zero_(self):
        self[:] = [0] * len(self)

    def copy_(self, src):
        self[:] = list(src)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_tensor_and_mock_paths_match_exactly(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or HIP device required")
    rows = [
        [-1, 0, 0, 3, 4, 4, 31, 32, 7, 8, -9, 15],
        [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
        [30, 30, -2, 33, 12, 12, 0, 31, 6, 6, 6, 1],
    ]
    for dtype in (torch.int32, torch.int64):
        # A sliced routing table need not be contiguous.
        ids = torch.tensor(rows, dtype=dtype, device=device).t().contiguous().t()
        buf = SimpleNamespace(topk_idx=ids)
        for world in (1, 8):
            for rank in range(world):
                got = torch.empty(32 + 2 * world, dtype=torch.int32, device=device)
                want = ListVec([0] * (32 + 2 * world))
                extract(buf, 2, 32, world, rank, got)
                extract(buf, 2, 32, world, rank, want)
                assert got.tolist() == want
                got.fill_(7)
                extract(buf, 0, 32, world, rank, got)
                assert got.eq(0).all()


@pytest.mark.parametrize("hip,capture,expected", [
    (None, False, []), ("6.4", True, []), ("6.4", False, ["_features_triton"]),
])
def test_optional_hip_backend_is_lazy_and_can_decline(monkeypatch, hip, capture, expected):
    from weave_moe.mega import features

    imports, calls = [], []
    out = SimpleNamespace(is_cuda=True)
    buf = SimpleNamespace(topk_idx=SimpleNamespace(is_cuda=True))

    def load(name):
        imports.append(name)
        return SimpleNamespace(extract_routing_vec=lambda *args: False)

    monkeypatch.setattr(features, "_CPP_EXTRACT", None)
    monkeypatch.setattr(features, "_load_sibling", load)
    monkeypatch.setattr(torch.version, "hip", hip, raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capture)
    monkeypatch.setattr(features, "_extract_routing_vec_fallback",
                        lambda *args: calls.append(args))
    features.extract_routing_vec(buf, 3, 16, 8, 0, out)
    assert imports == expected
    assert calls == [(buf, 3, 16, 8, 0, out)]


def test_dispatch_failure_does_not_retry_in_eager_mode(monkeypatch):
    from weave_moe.mega import features

    def fail(*args):
        raise RuntimeError("launch failed")

    monkeypatch.setattr(features, "_CPP_EXTRACT", None)
    monkeypatch.setattr(features, "_load_sibling",
                        lambda name: SimpleNamespace(extract_routing_vec=fail))
    monkeypatch.setattr(torch.version, "hip", "6.4", raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    tensor = SimpleNamespace(is_cuda=True)
    with pytest.raises(RuntimeError, match="launch failed"):
        features.extract_routing_vec(SimpleNamespace(topk_idx=tensor), 1, 8, 8, 0, tensor)
