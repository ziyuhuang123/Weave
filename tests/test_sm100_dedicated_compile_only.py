"""SM100 startup precompile must bypass selector/collectives/caches and require dual TLS ABI (Astra R8 PR 06)."""
from __future__ import annotations

import os
import threading
import types
from unittest import mock

import pytest

import weave_moe.mega as mega
from weave_moe.mega import config as cfgmod


def _make_sm100_buffer(ep: int = 4):
    buf = mega.SymmBuffer.__new__(mega.SymmBuffer)
    buf.group = types.SimpleNamespace(size=lambda: ep, rank=lambda: 0)
    buf.num_experts = 256
    buf.num_topk = 8
    buf.num_max_tokens_per_rank = 1024
    buf.hidden = 2048
    buf.intermediate_hidden = 512
    buf.kernel_base = "v2"
    buf.mma_type = "fp8xfp4"
    buf.buffer = types.SimpleNamespace(device="cuda:0")
    buf.handle = types.SimpleNamespace(buffer_ptrs=0)
    buf.topk_idx = types.SimpleNamespace(is_cuda=False, device=types.SimpleNamespace(type="cuda", index=0))
    return buf


def _fake_torch():
    class _Y:
        def __init__(self, shape):
            self.shape = shape
            self.device = "cuda:0"

    return types.SimpleNamespace(
        Tensor=_Y,
        empty=lambda shape, **kw: _Y(shape),
        bfloat16="bfloat16",
        cuda=types.SimpleNamespace(set_device=lambda dev: None),
    )


def _make_variants(n: int = 21):
    return {
        f"v{i}": cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": f"{64 + (i % 4) * 32}:16:{128 + i}"})
        for i in range(n)
    }


def test_sm100_precompile_264_calls_zero_collectives_zero_sampling_zero_cache_pollution(monkeypatch):
    buf = _make_sm100_buffer(ep=4)
    tls = threading.local()
    transitions = []
    dispatches = []
    sel_calls = []
    rec_calls = []

    def setter(val):
        tls.flag = bool(val)
        transitions.append(bool(val))

    def getter():
        return bool(getattr(tls, "flag", False))

    fake_c = types.SimpleNamespace(
        set_thread_compile_only=setter,
        thread_compile_only_enabled=getter,
        fp8_fp4_mega_moe=lambda *a, **k: dispatches.append((a, k)),
    )
    fake_sel = types.SimpleNamespace(
        record_sample=lambda *a, **k: rec_calls.append((a, k)),
    )
    monkeypatch.delenv("WEAVE_JIT_COMPILE_ONLY", raising=False)

    with mock.patch.object(mega, "torch", _fake_torch()), \
            mock.patch.object(mega, "_C", fake_c), \
            mock.patch.object(mega, "to_cpp_config", side_effect=lambda c: c), \
            mock.patch.object(mega, "selectable_variant_configs", return_value=_make_variants(21)), \
            mock.patch.object(mega._precision, "current_gpu_arch", return_value="sm100"), \
            mock.patch.object(mega._precision, "resolve_weave_precision", return_value="fp8xfp4"), \
            mock.patch.object(mega._selector, "select_launch_config",
                              side_effect=lambda *a, **k: sel_calls.append((a, k))), \
            mock.patch.object(mega._selector, "get_runtime_selector", return_value=fake_sel):
        n = mega.precompile_mega_moe_variants(buf, None, None, mma_type="fp8xfp4", max_workers=4)

    assert n == 264  # 22 unique configs x 12 token buckets
    assert len(dispatches) == 264
    assert sel_calls == []
    assert rec_calls == []
    assert not hasattr(buf, "last_selection")
    assert not hasattr(buf, "_weave_lc")
    assert "WEAVE_JIT_COMPILE_ONLY" not in os.environ
    assert transitions.count(True) == 264 and transitions.count(False) == 264
    assert mega._precompile_active() is False


def test_sm100_precompile_preserves_initial_true_and_recovers_on_exception():
    buf = _make_sm100_buffer(ep=4)
    state = {"flag": True}
    calls = 0

    def setter(val):
        state["flag"] = bool(val)

    def getter():
        return state["flag"]

    def boom(*a, **k):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("compile failed")

    fake_c = types.SimpleNamespace(
        set_thread_compile_only=setter,
        thread_compile_only_enabled=getter,
        fp8_fp4_mega_moe=boom,
    )
    with mock.patch.object(mega, "torch", _fake_torch()), \
            mock.patch.object(mega, "_C", fake_c), \
            mock.patch.object(mega, "to_cpp_config", side_effect=lambda c: c), \
            mock.patch.object(mega, "selectable_variant_configs", return_value=_make_variants(1)), \
            mock.patch.object(mega._precision, "current_gpu_arch", return_value="sm100"), \
            mock.patch.object(mega._precision, "resolve_weave_precision", return_value="fp8xfp4"):
        with pytest.raises(RuntimeError, match="compile failed"):
            mega.precompile_mega_moe_variants(buf, None, None, mma_type="fp8xfp4", max_workers=1)

    assert state["flag"] is True
    assert mega._precompile_active() is False


@pytest.mark.parametrize("missing", ["setter", "getter"])
def test_sm100_precompile_fails_closed_if_setter_or_getter_missing(missing):
    buf = _make_sm100_buffer(ep=4)
    dispatches = []
    attrs = {"fp8_fp4_mega_moe": lambda *a, **k: dispatches.append(1)}
    if missing != "setter":
        attrs["set_thread_compile_only"] = lambda val: None
    if missing != "getter":
        attrs["thread_compile_only_enabled"] = lambda: False

    with mock.patch.object(mega, "torch", _fake_torch()), \
            mock.patch.object(mega, "_C", types.SimpleNamespace(**attrs)), \
            mock.patch.object(mega, "selectable_variant_configs", return_value=_make_variants(1)), \
            mock.patch.object(mega._precision, "current_gpu_arch", return_value="sm100"), \
            mock.patch.object(mega._precision, "resolve_weave_precision", return_value="fp8xfp4"):
        with pytest.raises(RuntimeError, match="requires both _C.set_thread_compile_only"):
            mega.precompile_mega_moe_variants(buf, None, None, mma_type="fp8xfp4", max_workers=1)

    assert dispatches == []
