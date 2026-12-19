import hashlib

import pytest
import torch

import weave_moe
from weave_moe import mega
from weave_moe.utils import cast_back_from_fp4, per_token_cast_to_fp8


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not weave_moe._HAS_CUDA_EXT,
    reason="requires the CUDA extension",
)


def _raw_inputs():
    torch.manual_seed(90210)
    shape = (2, 128, 32)
    weights = [torch.randint(-128, 127, shape, dtype=torch.int8, device="cuda") for _ in range(2)]
    scales = [
        torch.exp2(torch.randint(-4, 5, (2, 128, 2), device="cuda").float())
        for _ in range(2)
    ]
    return weights[0], scales[0], weights[1], scales[1]


def _weight_hash(w1, w2):
    return hashlib.sha256(w1[0].cpu().numpy().tobytes() + w2[0].cpu().numpy().tobytes()).hexdigest()


def _reference(w1, s1, w2, s2):
    torch.backends.cuda.matmul.allow_tf32 = False
    x = torch.randn(8, 64, dtype=torch.float32, device="cuda")
    h = x @ cast_back_from_fp4(w1, s1, gran_k=32).t()
    gate, up = h[:, :64].clamp_max(10.0), h[:, 64:].clamp(-10.0, 10.0)
    act = torch.nn.functional.silu(gate) * up
    return act @ cast_back_from_fp4(w2, s2, gran_k=32).t()


def _transform(monkeypatch, enabled):
    if enabled:
        monkeypatch.setenv("WEAVE_REFERENCE_ON_CPU", "1")
    else:
        monkeypatch.delenv("WEAVE_REFERENCE_ON_CPU", raising=False)
    w1, s1, w2, s2 = _raw_inputs()
    t1 = weave_moe.transform_sf_into_required_layout(s1, 128, 64, (1, 32), 2)
    t2 = weave_moe.transform_sf_into_required_layout(s2, 128, 64, (1, 32), 2)
    l1, l2 = mega.transform_weights_for_mega_moe((w1, t1), (w2, t2))
    return (w1, s1, w2, s2, t1, t2), (l1, l2)


def test_opt_in_reference_on_cpu_is_bit_exact(monkeypatch):
    default_raw, default_transformed = _transform(monkeypatch, False)
    for tensor in default_raw:
        assert tensor.is_cuda
    assert default_transformed[1][0].data_ptr() == default_raw[2].data_ptr()
    default_hash = _weight_hash(default_raw[0], default_raw[2])
    default_reference = [
        _reference(default_raw[0][i], default_raw[1][i], default_raw[2][i], default_raw[3][i])
        for i in range(2)
    ]

    host_raw, host_transformed = _transform(monkeypatch, True)
    for tensor in host_raw:
        assert tensor.device.type == "cpu"
    assert _weight_hash(host_raw[0], host_raw[2]) == default_hash
    for default_pair, host_pair in zip(default_transformed, host_transformed):
        for want, got in zip(default_pair, host_pair):
            assert got.is_cuda
            assert got.shape == want.shape and got.stride() == want.stride()
            assert torch.equal(got, want)

    for i in range(2):
        got = _reference(host_raw[0][i], host_raw[1][i], host_raw[2][i], host_raw[3][i])
        assert got.is_cuda
        assert torch.equal(got, default_reference[i])


def test_unpacked_duplicate_activation_moves_without_changing_kernel_inputs(monkeypatch):
    # Every UE8M0 scale is a power of two with zero mantissa (ceil_to_ue8m0 clamps the
    # exponent to 1..254); BF16 shares FP32's 8-bit exponent, so the round trip is exact.
    ue8m0 = (torch.arange(1, 255, dtype=torch.int32) << 23).view(torch.float)
    assert torch.equal(ue8m0.bfloat16().float(), ue8m0)

    # m=32 exercises the single-chunk path, m=8193 the row-chunked path.
    for m in (32, 8193):
        x = torch.randn(m, 32, dtype=torch.bfloat16, device="cuda")
        monkeypatch.delenv("WEAVE_REFERENCE_ON_CPU", raising=False)
        default_packed = per_token_cast_to_fp8(x, True, 32, use_packed_ue8m0=True)
        default_reference = per_token_cast_to_fp8(x, True, 32, use_packed_ue8m0=False)

        monkeypatch.setenv("WEAVE_REFERENCE_ON_CPU", "1")
        host_packed = per_token_cast_to_fp8(x, True, 32, use_packed_ue8m0=True)
        host_reference = per_token_cast_to_fp8(x, True, 32, use_packed_ue8m0=False)

        # x8 (the packed FP8 kernel input) stays on GPU, bit-identical.
        assert host_packed[0].is_cuda and torch.equal(host_packed[0], default_packed[0])
        # The packed int32 scale moves to host; setwin's same-dtype copy_ reproduces it.
        assert host_packed[1].device.type == "cpu"
        assert host_packed[1].dtype == default_packed[1].dtype
        assert torch.equal(host_packed[1], default_packed[1].cpu())
        staged = torch.empty_like(default_packed[1])
        staged.copy_(host_packed[1])
        assert torch.equal(staged, default_packed[1])
        # The discarded unpacked FP8 duplicate moves to host unchanged.
        assert host_reference[0].device.type == "cpu"
        assert torch.equal(host_reference[0], default_reference[0].cpu())
        # The reference-only unpacked scale is stored BF16; the worker's .float() restores
        # it bit-for-bit, so the dequantised activation the reference reads is unchanged.
        assert host_reference[1].is_cuda and host_reference[1].dtype == torch.bfloat16
        assert torch.equal(host_reference[1].float(), default_reference[1])
        a, b = 7, m
        xdq_default = (default_packed[0][a:b].float().view(b - a, 1, 32)
                       * default_reference[1][a:b].float().unsqueeze(-1)).view(b - a, 32)
        xdq_host = (host_packed[0][a:b].float().view(b - a, 1, 32)
                    * host_reference[1][a:b].float().unsqueeze(-1)).view(b - a, 32)
        assert torch.equal(xdq_host, xdq_default)
