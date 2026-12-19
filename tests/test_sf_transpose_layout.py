"""The UTCCP scale-factor transpose must keep values, shape and strides, without a second copy.

The kernel asserts on the SF stride layout, and the judge hashes weights after the transform,
so this is a layout contract, not just a value contract. The closing reshape already
materializes a contiguous tensor (it acts on a transposed view); the extra
``empty_like().copy_()`` it used to be followed by doubled the transient, which on a shared
card is the difference between a large prefill cell fitting and not.
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

torch = pytest.importorskip("torch")

from weave_moe.mega import _transpose_sf_for_utccp  # noqa: E402


def _reference(sf):
    """The previous implementation, kept here as the layout oracle."""
    squeeze = sf.dim() == 2
    if squeeze:
        sf = sf.unsqueeze(0)
    g, mn, k = sf.shape
    r = sf.reshape(g, -1, 4, 32, k).transpose(2, 3).reshape(g, mn, k)
    r = torch.empty_like(sf).copy_(r)
    return r.squeeze(0) if squeeze else r


@pytest.mark.parametrize("shape", [(4, 256, 8), (1, 128, 4), (7, 384, 16), (64, 1024, 32)])
def test_transpose_matches_reference_values_and_strides(shape):
    torch.manual_seed(0)
    x = torch.randint(-100, 100, shape, dtype=torch.int32)
    got, want = _transpose_sf_for_utccp(x), _reference(x)
    assert got.shape == want.shape
    assert got.stride() == want.stride()
    assert torch.equal(got, want)


@pytest.mark.parametrize("shape", [(256, 8), (128, 4), (384, 16)])
def test_transpose_2d_input_keeps_group_dim_squeezed(shape):
    torch.manual_seed(1)
    x = torch.randint(-100, 100, shape, dtype=torch.int32)
    got, want = _transpose_sf_for_utccp(x), _reference(x)
    assert got.dim() == 2
    assert got.shape == want.shape and got.stride() == want.stride()
    assert torch.equal(got, want)


def _dense_transposed(x):
    g, mn, k = x.shape
    return torch.randint(-100, 100, (g, k, mn), dtype=torch.int32).transpose(1, 2)


def _wide_then_slice(x):
    # Same shape, row stride larger than the row length: non-contiguous and non-dense.
    wide = torch.randint(-100, 100, (x.shape[0], x.shape[1], x.shape[2] * 2), dtype=torch.int32)
    return wide[:, :, :x.shape[2]]


@pytest.mark.parametrize("make_noncontig", [_dense_transposed, _wide_then_slice])
def test_transpose_preserves_a_noncontiguous_inputs_stride_layout(make_noncontig):
    """The kernel asserts the SF strides match the input's; a contiguous result is not enough.

    Regression guard: dropping the empty_like().copy_() looked like removing a redundant copy
    (the closing reshape already materializes) but returns a contiguous tensor, which fails
    every launch whose scale input came in non-contiguous.
    """
    torch.manual_seed(4)
    base = torch.randint(-100, 100, (4, 256, 8), dtype=torch.int32)
    x = make_noncontig(base)
    if x.is_contiguous():
        pytest.skip("this construction stayed contiguous")
    got, want = _transpose_sf_for_utccp(x), _reference(x)
    assert got.stride() == want.stride()
    assert torch.equal(got, want)


def test_transpose_does_not_mutate_its_input():
    torch.manual_seed(2)
    x = torch.randint(-100, 100, (4, 256, 8), dtype=torch.int32)
    before = x.clone()
    _transpose_sf_for_utccp(x)
    assert torch.equal(x, before), "the judge hashes weights after the transform"