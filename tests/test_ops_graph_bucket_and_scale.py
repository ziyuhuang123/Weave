"""Public ops.weave_mega_moe Graph bucket valid rows, [t:bucket] tail scrub, and strict x_scale checks (Astra R8 PR 10)."""
from __future__ import annotations

import types
from unittest import mock

import pytest

from weave_moe import ops


def _make_buf(torch, *, backend="sm90", precision="fp8xfp8", capacity=32, hidden=256, topk=4):
    scale_cols = hidden // 128
    x_dtype = torch.bfloat16 if precision == "bf16" else torch.float8_e4m3fn
    inner = types.SimpleNamespace(
        group=types.SimpleNamespace(size=lambda: 4, rank=lambda: 0),
        num_experts=16,
        num_topk=topk,
        hidden=hidden,
        intermediate_hidden=128,
        num_shared_experts=0,
        num_max_tokens_per_rank=capacity,
        mma_type=precision,
        x=torch.full((capacity, hidden), 3.0, dtype=torch.float32).to(x_dtype),
        x_sf=torch.full((capacity, scale_cols), 7.5, dtype=torch.float32),
        topk_idx=torch.full((capacity, topk), 5, dtype=torch.int32),
        topk_weights=torch.full((capacity, topk), 2.5, dtype=torch.float32),
    )
    return ops.BaseSymmBuffer(
        inner,
        backend_name=backend,
        precision_mode=precision,
        kernel_base="v1",
    )


@pytest.mark.parametrize("capacity", [16, 32])
@pytest.mark.parametrize("idx_rows", [9, 16])
def test_public_ops_graph_bucket_valid_rows_scrubs_only_t_to_bucket(capacity, idx_rows):
    torch = pytest.importorskip("torch")
    buf = _make_buf(torch, backend="sm90", precision="fp8xfp8", capacity=capacity, hidden=256, topk=4)
    sentinel_x = buf.x[16:].clone()
    sentinel_sf = buf.x_sf[16:].clone()
    sentinel_idx = buf.topk_idx[16:].clone()
    sentinel_w = buf.topk_weights[16:].clone()

    t, bucket = 9, 16
    x_fp8 = torch.randn((t, 256), dtype=torch.float32).to(torch.float8_e4m3fn)
    x_sf = torch.rand((t, 2), dtype=torch.float32) + 0.1
    topk_idx = torch.randint(0, 16, (idx_rows, 4), dtype=torch.int32)
    topk_w = torch.rand((idx_rows, 4), dtype=torch.float32)
    y = torch.full((bucket, 256), 9.0, dtype=torch.bfloat16)

    dispatched = []
    with mock.patch.object(ops, "_MEGA_DISPATCH", side_effect=lambda *a, **k: dispatched.append(a) or a[0]):
        out = ops.weave_mega_moe(
            y, None, None,
            sym_buffer=buf,
            hidden_states=x_fp8,
            x_scale=x_sf,
            topk_idx=topk_idx,
            topk_weights=topk_w,
            cuda_graph_safe=True,
        )

    assert len(dispatched) == 1
    assert out is y
    assert torch.equal(buf.x[:t].view(torch.uint8), x_fp8.view(torch.uint8))
    assert torch.equal(buf.x_sf[:t], x_sf)
    assert torch.equal(buf.topk_idx[:t], topk_idx[:t])
    assert torch.equal(buf.topk_weights[:t], topk_w[:t])

    # [t:bucket] strictly scrubbed
    assert torch.equal(buf.x[t:bucket].view(torch.uint8), torch.zeros((bucket - t, 256), dtype=torch.uint8))
    assert torch.equal(buf.x_sf[t:bucket], torch.zeros((bucket - t, 2), dtype=torch.float32))
    assert torch.equal(buf.topk_idx[t:bucket], torch.full((bucket - t, 4), -1, dtype=torch.int32))
    assert torch.equal(buf.topk_weights[t:bucket], torch.zeros((bucket - t, 4), dtype=torch.float32))
    assert torch.equal(y[t:bucket], torch.zeros((bucket - t, 256), dtype=torch.bfloat16))

    # [bucket:capacity] strictly untouched
    if capacity > bucket:
        assert torch.equal(buf.x[bucket:].view(torch.uint8), sentinel_x.view(torch.uint8))
        assert torch.equal(buf.x_sf[bucket:], sentinel_sf)
        assert torch.equal(buf.topk_idx[bucket:], sentinel_idx)
        assert torch.equal(buf.topk_weights[bucket:], sentinel_w)


def test_public_ops_zero_valid_tokens_in_bucket_scrubs_full_bucket():
    torch = pytest.importorskip("torch")
    buf = _make_buf(torch, backend="sm90", precision="fp8xfp8", capacity=32, hidden=256, topk=4)
    sentinel_idx = buf.topk_idx[16:].clone()
    y = torch.full((16, 256), 5.0, dtype=torch.bfloat16)
    x_fp8 = torch.empty((0, 256), dtype=torch.float8_e4m3fn)
    topk_idx = torch.zeros((16, 4), dtype=torch.int32)
    topk_w = torch.ones((16, 4), dtype=torch.float32)

    with mock.patch.object(ops, "_MEGA_DISPATCH", side_effect=lambda *a, **k: a[0]):
        ops.weave_mega_moe(y, None, None, sym_buffer=buf, hidden_states=x_fp8, topk_idx=topk_idx, topk_weights=topk_w)

    assert torch.equal(buf.topk_idx[:16], torch.full((16, 4), -1, dtype=torch.int32))
    assert torch.equal(y[:16], torch.zeros((16, 256), dtype=torch.bfloat16))
    assert torch.equal(buf.topk_idx[16:], sentinel_idx)


def test_stage_inputs_rejects_1d_broadcast_width_mismatch_and_bf16_float64_scale():
    torch = pytest.importorskip("torch")
    buf = _make_buf(torch, backend="sm90", precision="fp8xfp8", capacity=16, hidden=256, topk=4)
    x_fp8 = torch.randn((9, 256)).to(torch.float8_e4m3fn)
    x_bf16 = torch.randn((9, 256), dtype=torch.bfloat16)
    idx = torch.zeros((9, 4), dtype=torch.int32)
    w = torch.ones((9, 4), dtype=torch.float32)

    # [9, 1] broadcast into [9, 2] rejected
    with pytest.raises(ValueError, match="width mismatch"):
        buf.stage_inputs(x_fp8, idx, w, x_scale=torch.ones((9, 1), dtype=torch.float32))

    # 1D [2] broadcast into [2, 2] rejected
    with pytest.raises(ValueError, match="must be 2D"):
        buf.stage_inputs(x_fp8[:2], idx[:2], w[:2], x_scale=torch.ones((2,), dtype=torch.float32))

    # BF16 + float64 [9, 2] scale rejected (never silently ignored)
    with pytest.raises(ValueError, match="BF16"):
        buf.stage_inputs(x_bf16, idx, w, x_scale=torch.ones((9, 2), dtype=torch.float64))

    # FP8 + float64 [9, 2] scale rejected (dtype mismatch)
    with pytest.raises(ValueError, match="dtype mismatch"):
        buf.stage_inputs(x_fp8, idx, w, x_scale=torch.ones((9, 2), dtype=torch.float64))
