"""Row-chunked per_token_cast_to_fp8 must be bit-identical to the whole-batch cast.

The judge casts the entire routing trace's activations in one call; at 262144 x 8192 the
float32 temporaries are ~8 GiB each and do not fit beside a co-resident service. Chunking is
only safe because every step is row-independent, so this pins values, dtypes and shapes
against the unchunked path for both the plain and the packed-ue8m0 scale layouts.
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

torch = pytest.importorskip("torch")

from weave_moe.utils import math as wm  # noqa: E402


@pytest.mark.parametrize("gran_k", [32, 128])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("n", [8192, 7168, 2048, 32])
def test_chunked_cast_matches_whole_batch(gran_k, packed, n):
    if packed and gran_k != 32:
        pytest.skip("packed ue8m0 is used with gran_k=32")
    torch.manual_seed(7)
    m = 20000  # > the 8192-row chunk, and not a multiple of it
    x = (torch.randn(m, n, dtype=torch.float32) * 0.5).bfloat16()
    got_q, got_s = wm.per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=gran_k,
                                            use_packed_ue8m0=packed)
    want_q, want_s = wm._per_token_cast_to_fp8_rows(x, True, gran_k, packed)
    assert got_q.shape == want_q.shape and got_q.dtype == want_q.dtype
    assert got_s.shape == want_s.shape and got_s.dtype == want_s.dtype
    assert torch.equal(got_q.view(torch.uint8), want_q.view(torch.uint8))
    assert torch.equal(got_s, want_s)


def test_small_batch_takes_the_unchunked_path():
    torch.manual_seed(3)
    x = (torch.randn(64, 2048, dtype=torch.float32) * 0.5).bfloat16()
    q, s = wm.per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    q2, s2 = wm._per_token_cast_to_fp8_rows(x, True, 32, True)
    assert torch.equal(q.view(torch.uint8), q2.view(torch.uint8))
    assert torch.equal(s, s2)


def test_chunked_cast_does_not_mutate_its_input():
    torch.manual_seed(5)
    x = (torch.randn(20000, 2048, dtype=torch.float32) * 0.5).bfloat16()
    before = x.clone()
    wm.per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    assert torch.equal(x, before)