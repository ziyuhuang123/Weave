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
