"""SM90 startup precompile must use _C.fp8_mega_moe_compile_only with +inf default clamp."""
from __future__ import annotations

import math
import os
import types
from unittest import mock

import weave_moe.mega as mega
from weave_moe.mega import config as cfgmod


def _make_sm90_buffer(ep: int = 8):
    buf = mega.SM90SymmBuffer.__new__(mega.SM90SymmBuffer)
    buf.group = types.SimpleNamespace(size=lambda: ep, rank=lambda: 0)
    buf.num_experts = 256
    buf.num_topk = 8
    buf.num_max_tokens_per_rank = 64
    buf.hidden = 2048
    buf.intermediate_hidden = 512
    buf.buffer = types.SimpleNamespace(device="cuda:0")
    return buf


def _fake_torch():
    return types.SimpleNamespace(
        empty=lambda *a, **k: (_ for _ in ()).throw(AssertionError("SM90 compile-only needs no dummy tensors")),
        bfloat16="bfloat16",
        cuda=types.SimpleNamespace(set_device=lambda dev: None),
    )


def test_sm90_precompile_uses_compile_only_and_positive_inf_clamp(monkeypatch):
    buf = _make_sm90_buffer(ep=8)
    cfg = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})
    compiled, launched = [], []
    fake_c = types.SimpleNamespace(
        fp8_mega_moe_compile_only=lambda *a, **k: compiled.append((a, k)))
    monkeypatch.delenv("WEAVE_JIT_COMPILE_ONLY", raising=False)

    with mock.patch.object(mega, "torch", _fake_torch()), \
            mock.patch.object(mega, "_C", fake_c), \
            mock.patch.object(mega, "selectable_variant_configs", return_value={"v": cfg}), \
            mock.patch.object(mega._precision, "current_gpu_arch", return_value="sm90"), \
            mock.patch.object(mega._precision, "resolve_weave_precision", return_value="fp8xfp8"), \
            mock.patch.object(mega, "weave_mega_moe",
                              side_effect=lambda *a, **k: launched.append((a, k))):
        n = mega.precompile_mega_moe_variants(buf, None, None, mma_type="fp8xfp8")

    assert n > 0
    assert len(compiled) == n
    assert launched == []
    assert "WEAVE_JIT_COMPILE_ONLY" not in os.environ
    for args, kwargs in compiled:
        assert kwargs == {}
        ep, E, cap, K, H, inter, nt, clamp, fast_math, cpp_cfg, global_tokens = args
        assert (ep, E, cap, K, H, inter) == (8, 256, 64, 8, 2048, 512)
        assert math.isinf(clamp) and clamp > 0.0
        assert fast_math is True
        assert global_tokens == nt * ep


def test_sm90_precompile_forwards_explicit_activation_clamp():
    buf = _make_sm90_buffer(ep=4)
    cfg = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})
    compiled = []
    fake_c = types.SimpleNamespace(
        fp8_mega_moe_compile_only=lambda *a, **k: compiled.append(a))

    with mock.patch.object(mega, "torch", _fake_torch()), \
            mock.patch.object(mega, "_C", fake_c), \
            mock.patch.object(mega, "selectable_variant_configs", return_value={"v": cfg}), \
            mock.patch.object(mega._precision, "current_gpu_arch", return_value="sm90"), \
            mock.patch.object(mega._precision, "resolve_weave_precision", return_value="fp8xfp8"):
        n = mega.precompile_mega_moe_variants(
            buf, None, None, mma_type="fp8xfp8", activation_clamp=7.0)

    assert n == len(compiled) > 0
    assert all(args[7] == 7.0 for args in compiled)
