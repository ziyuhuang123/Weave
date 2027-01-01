from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is None:
    pytest.skip("requires ROCm", allow_module_level=True)
pytest.importorskip("triton")

from weave_moe.mega import _features_triton as backend
from weave_moe.mega import features


def _reference(rows, n, num_experts, rank):
    out = [0] * (num_experts + 16)
    experts_per_rank = num_experts // 8
    for row in rows[:n]:
        seen = set()
        for expert in row:
            if 0 <= expert < num_experts:
                out[expert] += 1
                destination = expert // experts_per_rank
                if destination != rank:
                    out[num_experts + destination] += 1
                    seen.add(destination)
        for destination in seen:
            out[num_experts + 8 + destination] += 1
    return out


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("transposed", [False, True])
def test_arbitrary_strides_and_expert_ids(dtype, transposed):
    huge = 1 << (40 if dtype == torch.int64 else 30)
    rows = [
        [0, 0, 1, 2, 3, 15, -1, 16],
        [4, 4, 4, 5, 6, 7, 8, huge],
        [15, 15, 14, -huge, 2, 2, 9, 10],
        [0, 1, 2, 3, 4, 5, 6, 7],
        [8, 8, 9, 9, 10, 11, 12, 13],
    ]
    if transposed:
        storage = torch.empty((8, len(rows)), dtype=dtype, device="cuda")
        topk = storage.t()
    else:
        storage = torch.empty((len(rows), 16), dtype=dtype, device="cuda")
        topk = storage[:, ::2]
    topk.copy_(torch.tensor(rows, dtype=dtype, device="cuda"))
    out = torch.full((32,), 7, dtype=torch.int32, device="cuda")

    assert backend.extract_routing_vec(topk, 4, 16, 8, 1, out)
    assert out.cpu().tolist() == _reference(rows, 4, 16, 1)


def test_full_width_zero_tokens_and_zero_topk():
    rows = [list(range(16))]
    topk = torch.tensor(rows, dtype=torch.int64, device="cuda")
    out = torch.full((32,), 7, dtype=torch.int32, device="cuda")
    assert backend.extract_routing_vec(topk, 1, 16, 8, 0, out)
    assert out.cpu().tolist() == _reference(rows, 1, 16, 0)

    out.fill_(7)
    assert backend.extract_routing_vec(topk, 0, 16, 8, 0, out)
    assert out.cpu().tolist() == [0] * 32

    empty = torch.empty((3, 0), dtype=torch.int32, device="cuda")
    out.fill_(7)
    assert backend.extract_routing_vec(empty, 3, 16, 8, 0, out)
    assert out.cpu().tolist() == [0] * 32


def test_capture_returns_to_eager_before_launch(monkeypatch):
    class NoLaunch:
        def __getitem__(self, grid):
            raise AssertionError("Triton launch during capture")

    topk = torch.zeros((1, 1), dtype=torch.int32, device="cuda")
    out = torch.full((24,), 7, dtype=torch.int32, device="cuda")
    monkeypatch.setattr(backend, "_routing_counts", NoLaunch())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not backend.extract_routing_vec(topk, 1, 8, 8, 0, out)
    assert out.cpu().tolist() == [7] * 24


def test_public_dispatch_uses_triton(monkeypatch):
    monkeypatch.setattr(features, "_CPP_EXTRACT", None)

    def unexpected_fallback(*args):
        raise AssertionError("eager fallback used for supported ROCm input")

    monkeypatch.setattr(features, "_extract_routing_vec_fallback", unexpected_fallback)
    rows = [[0, 1, 1, -1]]
    topk = torch.tensor(rows, dtype=torch.int32, device="cuda")
    out = torch.empty(24, dtype=torch.int32, device="cuda")
    features.extract_routing_vec(SimpleNamespace(topk_idx=topk), 1, 8, 8, 0, out)
    assert out.cpu().tolist() == _reference(rows, 1, 8, 0)
