"""Group-chunked weight/SF transforms must stay bit-identical to the whole-table form.

The judge calls ``transform_weights_for_mega_moe`` on a card shared with a co-resident
service, so the transient has to be bounded by a chunk instead of by the whole table.
Values, strides and input immutability are all contracts: the kernel asserts the SF
stride layout and the judge hashes the weights after the transform.
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

torch = pytest.importorskip("torch")

from weave_moe import mega  # noqa: E402


def _interleave_reference(t, gran=8):
    """The whole-table implementation, kept here as the oracle."""
    squeeze = t.dim() == 2
    if squeeze:
        t = t.unsqueeze(0)
    g, n, *rest = t.shape
    half = n // 2
    gate = t[:, :half].reshape(g, half // gran, gran, *rest)
    up = t[:, half:].reshape(g, half // gran, gran, *rest)
    r = torch.empty_like(t).copy_(torch.stack([gate, up], dim=2).reshape(g, n, *rest))
    return r.squeeze(0) if squeeze else r


def _sf_reference(sf):
    squeeze = sf.dim() == 2
    if squeeze:
        sf = sf.unsqueeze(0)
    g, mn, k = sf.shape
    r = sf.reshape(g, -1, 4, 32, k).transpose(2, 3).reshape(g, mn, k)
    r = torch.empty_like(sf).copy_(r)
    return r.squeeze(0) if squeeze else r


def _dense_transposed(x):
    g, n, k = x.shape
    return torch.randint(-100, 100, (g, k, n), dtype=x.dtype).transpose(1, 2)


def _wide_then_slice(x):
    g, n, k = x.shape
    wide = torch.randint(-100, 100, (g, n, k * 2), dtype=x.dtype)
    return wide[:, :, :k]


# budget=1 forces one group per chunk; 4096 forces several groups per chunk and a ragged tail;
# the shipped budget keeps small tensors on the single-chunk path.
@pytest.mark.parametrize("budget", [1, 4096, mega._TRANSFORM_CHUNK_BYTES])
@pytest.mark.parametrize("shape", [(1, 32, 8), (2, 32, 8), (7, 32, 8), (8, 32, 8), (9, 32, 8), (64, 32, 8)])
@pytest.mark.parametrize("dtype", [torch.int8, torch.float32, torch.bfloat16])
def test_interleave_matches_reference_values_and_strides(budget, shape, dtype, monkeypatch):
    monkeypatch.setattr(mega, "_TRANSFORM_CHUNK_BYTES", budget)
    torch.manual_seed(0)
    x = torch.randint(-100, 100, shape).to(dtype)
    got, want = mega._interleave_weights(x), _interleave_reference(x)
    assert got.shape == want.shape and got.stride() == want.stride()
    assert torch.equal(got, want)


@pytest.mark.parametrize("budget", [1, 4096])
@pytest.mark.parametrize("make_noncontig", [_dense_transposed, _wide_then_slice])
def test_interleave_preserves_a_noncontiguous_inputs_stride_layout(budget, make_noncontig, monkeypatch):
    monkeypatch.setattr(mega, "_TRANSFORM_CHUNK_BYTES", budget)
    torch.manual_seed(4)
    base = torch.randint(-100, 100, (7, 32, 8), dtype=torch.int8)
    x = make_noncontig(base)
    if x.is_contiguous():
        pytest.skip("this construction stayed contiguous")
    got, want = mega._interleave_weights(x), _interleave_reference(x)
    assert got.stride() == want.stride()
    assert torch.equal(got, want)


@pytest.mark.parametrize("shape", [(32, 8), (64, 16)])
def test_interleave_2d_input_keeps_group_dim_squeezed(shape):
    torch.manual_seed(1)
    x = torch.randint(-100, 100, shape, dtype=torch.int8)
    got, want = mega._interleave_weights(x), _interleave_reference(x)
    assert got.dim() == 2
    assert got.shape == want.shape and got.stride() == want.stride()
    assert torch.equal(got, want)


@pytest.mark.parametrize("budget", [1, 4096, mega._TRANSFORM_CHUNK_BYTES])
@pytest.mark.parametrize("shape", [(1, 128, 4), (3, 256, 8), (7, 384, 16), (64, 1024, 32)])
def test_sf_transpose_matches_reference_values_and_strides(budget, shape, monkeypatch):
    monkeypatch.setattr(mega, "_TRANSFORM_CHUNK_BYTES", budget)
    torch.manual_seed(0)
    x = torch.randint(-100, 100, shape, dtype=torch.int32)
    got, want = mega._transpose_sf_for_utccp(x), _sf_reference(x)
    assert got.shape == want.shape and got.stride() == want.stride()
    assert torch.equal(got, want)


@pytest.mark.parametrize("budget", [1, 4096])
@pytest.mark.parametrize("make_noncontig", [_dense_transposed, _wide_then_slice])
def test_sf_transpose_preserves_a_noncontiguous_inputs_stride_layout(budget, make_noncontig, monkeypatch):
    monkeypatch.setattr(mega, "_TRANSFORM_CHUNK_BYTES", budget)
    torch.manual_seed(4)
    base = torch.randint(-100, 100, (7, 256, 8), dtype=torch.int32)
    x = make_noncontig(base)
    if x.is_contiguous():
        pytest.skip("this construction stayed contiguous")
    got, want = mega._transpose_sf_for_utccp(x), _sf_reference(x)
    assert got.stride() == want.stride()
    assert torch.equal(got, want)


@pytest.mark.parametrize("budget", [1, 4096])
def test_transforms_do_not_mutate_their_inputs(budget, monkeypatch):
    monkeypatch.setattr(mega, "_TRANSFORM_CHUNK_BYTES", budget)
    torch.manual_seed(2)
    w = torch.randint(-100, 100, (9, 32, 8), dtype=torch.int8)
    sf = torch.randint(-100, 100, (9, 256, 8), dtype=torch.int32)
    w_before, sf_before = w.clone(), sf.clone()
    mega._interleave_weights(w)
    mega._transpose_sf_for_utccp(sf)
    assert torch.equal(w, w_before), "the judge hashes weights after the transform"
    assert torch.equal(sf, sf_before)


def test_shipped_budget_chunks_a_kimi_sized_l1_table(monkeypatch):
    """The chunk arithmetic must actually split the shape that OOMed the shared card."""
    per_group = 6144 * 3584  # Kimi-K3 EP2 L1 packed FP4 weight, one expert
    chunk = max(1, mega._TRANSFORM_CHUNK_BYTES // per_group)
    assert 1 < chunk < 448
    assert chunk * per_group <= mega._TRANSFORM_CHUNK_BYTES
