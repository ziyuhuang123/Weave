#!/usr/bin/env python3
"""Public ``hidden_states=`` staging of NVFP4 activations vs an FP32 reference.

A real quantized checkpoint carries per-token activation scales.  The v1 NVFP4
base folds one global scale into the per-16 block scales when it stages
``hidden_states=``, which reproduces the reference.  The verbatim upstream v2
base instead multiplies the activations by a per-token ``x_scales`` tensor.
Staging used not to write that slot, so a checkpoint with activation scales came
out wrong on v2 (Qwen3-235B NVFP4 in SGLang: GSM8K 0.000 on v2 vs 0.980 on v1,
measured before the fix).  The fused pre-dispatch now writes it, and fp4xfp4
still defaults to v1 with v2 a loud opt-in.

Both arms drive the *public* entry ``weave_mega_moe(..., hidden_states=x_bf16)``
so the staging under test is the one a caller actually hits -- not a manual
``buffer.x.copy_`` that would bypass it.  Single GPU, EP1.  Skipped without CUDA.

The v2 arm keeps its ``xfail`` until v2 is cleared end-to-end on a real quantized
checkpoint; this file asserts the same correctness bar as v1 against an FP32
reference, while the staging recipe itself is pinned separately by
tests/test_v2_per_token_pre_dispatch.py and tests/test_v2_nvfp4_outer_scale.py
(both GPU-only).  ``strict=False`` so an xpass stays visible.
"""
import os

import pytest

torch = pytest.importorskip("torch")
weave_moe = pytest.importorskip("weave_moe")

from weave_moe.testing import calc_diff  # noqa: E402
from weave_moe.utils import cast_back_from_fp4  # noqa: E402
from weave_moe.utils.dist import init_dist  # noqa: E402

# Reuse the proven NVFP4 quantization + FP32 reference from the sibling contract test.
from test_nvfp4_mega_moe import (  # noqa: E402
    _cast_to_nvfp4, _unpack_sf, _quantize_weights_to_nvfp4, _reference_expert_ffn,
)

# SM10x NVFP4 requires hidden%512==0 and intermediate%512==0 (ops.py /
# mega/precision.py); I=256 was rejected at allocation, so this CUDA-only test
# never reached the staging path it is meant to cover.
E, K, H, I = 8, 2, 512, 512
S = 64


def _operands():
    import torch.nn.functional as F
    torch.manual_seed(20261203)
    # Per-token varying magnitude: a single global scale cannot represent every row,
    # so the per-token / per-block scaling the kernel does actually matters here.
    row_scale = torch.linspace(0.25, 4.0, S, device="cuda").unsqueeze(1)
    x = (torch.randn((S, H), dtype=torch.bfloat16, device="cuda") * row_scale.bfloat16())
    l1_bf16 = 0.1 * torch.randn((E, 2 * I, H), dtype=torch.bfloat16, device="cuda")
    l2_bf16 = 0.1 * torch.randn((E, H, I), dtype=torch.bfloat16, device="cuda")
    (l1_w, l1_sf), l1_dq = _quantize_weights_to_nvfp4(l1_bf16)
    (l2_w, l2_sf), l2_dq = _quantize_weights_to_nvfp4(l2_bf16)
    x_packed, x_sf = _cast_to_nvfp4(x, pack_sf=True)
    x_dq = cast_back_from_fp4(x_packed, _unpack_sf(x_sf).view(S, H // 16), gran_k=16)
    scores = torch.randn((S, E), dtype=torch.float, device="cuda")
    tw, ti = torch.topk(scores, K, dim=-1)
    tw = tw.softmax(dim=-1)
    return x, l1_w, l1_sf, l2_w, l2_sf, l1_dq, l2_dq, x_dq, ti, tw


def _reference(x_dq, l1_dq, l2_dq, ti, tw):
    import torch.nn.functional as F
    out = torch.zeros((S, H), device="cuda", dtype=torch.float32)
    ones2 = torch.ones(2, device="cuda")
    for e in range(E):
        tok, slot = (ti == e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        partial, _ = _reference_expert_ffn(
            x_dq[tok], l1_dq[e], l2_dq[e], tw[tok, slot], I,
            float("inf"), ones2, ones2[0], use_l2_input_scale=False)
        out.index_add_(0, tok, partial.float())
    return out.bfloat16()


def _run(kernel_base):
    import torch.distributed as dist
    rank, world, group = init_dist(0, 1)
    os.environ["WEAVE_COSTMODEL"] = "0"
    os.environ["WEAVE_AUTOTUNE"] = "0"
    try:
        x, l1_w, l1_sf, l2_w, l2_sf, l1_dq, l2_dq, x_dq, ti, tw = _operands()
        buf = weave_moe.allocate_symm_buffer(
            group, num_experts=E, num_max_tokens_per_rank=S, num_topk=K,
            hidden_size=H, intermediate_size=I, precision_mode="fp4xfp4",
            activation="swiglu", kernel_base=kernel_base)
        w = weave_moe.transform_moe_weights(
            l1_w, l2_w, w13_scale=l1_sf, w2_scale=l2_sf,
            precision_mode="fp4xfp4", sym_buffer=buf)
        y = torch.empty((S, H), dtype=torch.bfloat16, device="cuda")
        weave_moe.weave_mega_moe(
            y, w, sym_buffer=buf, hidden_states=x, topk_idx=ti.to(torch.int32),
            topk_weights=tw, mma_type="fp4xfp4", activation="swiglu", site=0)
        torch.cuda.synchronize()
        # The reference must consume the activations the kernel actually staged.
        # The fused pre-dispatch quantizer folds a global scale into the per-16
        # block SFs, so its output is not bit-identical to the standalone Python
        # quantizer in _operands(); assuming that one made the reference differ
        # from the kernel's input by ~1% rel L2 and the output by ~4%.
        x_dq_staged = cast_back_from_fp4(
            buf.x[:S].contiguous(),
            _unpack_sf(buf.x_sf[:S].contiguous()).view(S, H // 16), gran_k=16)
        staging_rel_l2 = (torch.linalg.vector_norm(x_dq_staged - x.float())
                          / torch.linalg.vector_norm(x.float()).clamp_min(1e-12)).item()
        ref = _reference(x_dq_staged, l1_dq, l2_dq, ti, tw)
        diff = calc_diff(y, ref)
        err = y.float() - ref.float()
        rel_l2 = (torch.linalg.vector_norm(err)
                  / torch.linalg.vector_norm(ref.float()).clamp_min(1e-12)).item()
        buf.destroy()
        return diff, rel_l2, staging_rel_l2
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fp4_hidden_states_v1_matches_fp32_reference():
    diff, rel_l2, staging_rel_l2 = _run("v1")
    # Staging must still represent the BF16 input to NVFP4 precision; this is what
    # catches a staging path that drops or miswrites the activation scales.
    assert staging_rel_l2 < 0.15, f"v1 hidden_states= staging rel L2 {staging_rel_l2} too large"
    assert diff < 1e-3, f"v1 hidden_states= diff {diff} too large (rel L2 {rel_l2})"
    assert rel_l2 < 2e-2, f"v1 hidden_states= relative L2 {rel_l2} too large"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.xfail(reason=(
    "v2 NVFP4 input staging now writes the per-token x_scales the kernel reads, but v2 "
    "has not been cleared end-to-end on a real quantized checkpoint, so fp4xfp4 still "
    "defaults to v1. Remove this xfail once that clearance lands."), strict=False)
def test_fp4_hidden_states_v2_per_token_x_scales():
    diff, rel_l2, staging_rel_l2 = _run("v2")
    assert staging_rel_l2 < 0.15, f"v2 hidden_states= staging rel L2 {staging_rel_l2} too large"
    assert diff < 1e-3, f"v2 hidden_states= diff {diff} too large (rel L2 {rel_l2})"
    assert rel_l2 < 2e-2, f"v2 hidden_states= relative L2 {rel_l2} too large"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))