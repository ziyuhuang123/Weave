"""GPU cross-check of `_C.extract_routing_vec` / `_C.reduce_routing_vec`.

The CUDA kernel and the pure-Python fallback in `weave_moe/mega/features.py` must
produce byte-identical vectors, and the C++ integer reduction must match
`costmodel.features_from_hists`.  Covers the cases the runtime actually hits:
variable and zero token counts, a sliced (non-zero row stride) routing table,
both index dtypes, invalid expert ids, and both the `world <= 64` bitmask path
and the `world > 64` rescan path.

Skipped when torch / CUDA / the built extension are unavailable.
Run: pytest tests/test_routing_features_cuda.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA is required", allow_module_level=True)
_C = pytest.importorskip("weave_moe._C")
if not hasattr(_C, "extract_routing_vec") or not hasattr(_C, "reduce_routing_vec"):
    pytest.skip("extension lacks the routing feature entry points", allow_module_level=True)

from weave_moe.mega import costmodel as cm  # noqa: E402
from weave_moe.mega import features as feat  # noqa: E402


class _Buf:
    def __init__(self, topk):
        self.topk_idx = topk


def _reference(topk, num_tokens, num_experts, world, rank):
    vec = torch.zeros(num_experts + 2 * world, dtype=torch.int32, device="cuda")
    feat._extract_routing_vec_fallback(_Buf(topk), num_tokens, num_experts, world, rank, vec)
    return vec


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("world", [1, 2, 4, 8])
def test_extract_matches_python_fallback(dtype, world):
    rng = random.Random(20261202 + world)
    num_experts = 8 * world
    capacity = 512
    num_topk = 4
    table = torch.tensor(
        [[rng.randrange(-1, num_experts) for _ in range(num_topk)] for _ in range(capacity)],
        dtype=dtype, device="cuda")
    for num_tokens in (0, 1, 7, 63, 64, 255, 256, 511, 512):
        for rank in range(world):
            got = torch.zeros(num_experts + 2 * world, dtype=torch.int32, device="cuda")
            _C.extract_routing_vec(table, num_tokens, num_experts, world, rank, got)
            want = _reference(table, num_tokens, num_experts, world, rank)
            assert torch.equal(got, want), (dtype, world, num_tokens, rank)


def test_extract_respects_row_stride_of_a_slice():
    world, num_experts, num_topk = 4, 32, 4
    full = torch.arange(1024 * num_topk, dtype=torch.int64, device="cuda").reshape(1024, num_topk)
    full = full % (num_experts + 3) - 1
    view = full[128:640]
    assert view.stride(0) == num_topk and view.data_ptr() != full.data_ptr()
    for rank in range(world):
        got = torch.zeros(num_experts + 2 * world, dtype=torch.int32, device="cuda")
        _C.extract_routing_vec(view, 512, num_experts, world, rank, got)
        want = _reference(view, 512, num_experts, world, rank)
        assert torch.equal(got, want)


def test_extract_large_world_rescan_path():
    # world > 64 takes the per-slot rescan branch instead of the 64-bit seen mask.
    world, num_topk = 128, 4
    num_experts = 2 * world
    rng = random.Random(7)
    table = torch.tensor(
        [[rng.randrange(num_experts) for _ in range(num_topk)] for _ in range(300)],
        dtype=torch.int64, device="cuda")
    for rank in (0, 1, 63, 64, 127):
        got = torch.zeros(num_experts + 2 * world, dtype=torch.int32, device="cuda")
        _C.extract_routing_vec(table, 300, num_experts, world, rank, got)
        want = _reference(table, 300, num_experts, world, rank)
        assert torch.equal(got, want), rank


@pytest.mark.parametrize("world", [1, 2, 4, 8])
def test_reduce_matches_costmodel(world):
    rng = random.Random(99 + world)
    num_experts = 16 * world
    bms = (16, 32, 64, 96, 128)
    for _ in range(20):
        vec = [rng.randrange(0, 400) for _ in range(num_experts)]
        vec += [rng.randrange(0, 200) for _ in range(2 * world)]
        cpu = torch.tensor(vec, dtype=torch.int32)
        rows = _C.reduce_routing_vec(cpu, num_experts, world, list(bms))
        got = feat.rows_to_feature_dicts(rows, bms)
        hists = cm.rank_histograms_from_global(vec[:num_experts], world)
        want = cm.features_from_hists(hists, bms)
        for j in range(world):
            want[j]["r_in"] = vec[num_experts + j]
            want[j]["u_in"] = vec[num_experts + world + j]
        assert got == want, (world, vec)


def test_zero_tokens_still_zeroes_the_vector():
    world, num_experts = 4, 32
    table = torch.zeros(64, 4, dtype=torch.int64, device="cuda")
    got = torch.full((num_experts + 2 * world,), 7, dtype=torch.int32, device="cuda")
    _C.extract_routing_vec(table, 0, num_experts, world, 0, got)
    assert torch.all(got == 0)
