"""AMD EP8 runtime close() must release arena and pool via nested try/finally and surface unload errors (Astra R8 PR 08)."""
from __future__ import annotations

import ctypes
import importlib.util
import sys
from pathlib import Path

import pytest

from weave_moe.mega.amd_ep8 import AMDEP8Runtime

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER_CPP = ROOT / "weave_moe" / "include" / "deep_gemm" / "impls" / "amd" / "ep8" / "runtime" / "frozen_host_launcher.cpp"
BENCH_EP8 = ROOT / "weave_moe" / "include" / "deep_gemm" / "impls" / "amd" / "ep8" / "bench_ep8.py"


def _make_rt(arena_err=None, pool_err=None):
    events = []

    class _Res:
        def __init__(self, name, err):
            self.name = name
            self.err = err
            self.calls = 0

        def close(self):
            self.calls += 1
            events.append(self.name)
            if self.err is not None:
                raise self.err

    rt = AMDEP8Runtime.__new__(AMDEP8Runtime)
    rt._ctx = {"x": 1}
    rt._ctx_key = ("k",)
    rt.arena = _Res("arena", arena_err)
    rt.pool = _Res("pool", pool_err)
    return rt, rt.arena, rt.pool, events


def test_amd_close_releases_both_and_is_idempotent():
    rt, arena, pool, events = _make_rt()
    rt.close()
    assert events == ["arena", "pool"]
    assert rt.arena is None and rt.pool is None and rt._ctx is None
    rt.close()
    assert arena.calls == 1 and pool.calls == 1


def test_amd_close_releases_pool_even_when_arena_raises():
    rt, arena, pool, events = _make_rt(arena_err=RuntimeError("arena boom"))
    with pytest.raises(RuntimeError, match="arena boom"):
        rt.close()
    assert events == ["arena", "pool"]
    assert arena.calls == 1 and pool.calls == 1
    assert rt.arena is None and rt.pool is None
    rt.close()
    assert arena.calls == 1 and pool.calls == 1


def test_amd_close_surfaces_pool_error_and_handles_both_raising():
    rt1, a1, p1, e1 = _make_rt(pool_err=RuntimeError("pool boom"))
    with pytest.raises(RuntimeError, match="pool boom"):
        rt1.close()
    assert e1 == ["arena", "pool"] and a1.calls == 1 and p1.calls == 1
    assert rt1.arena is None and rt1.pool is None

    rt2, a2, p2, e2 = _make_rt(arena_err=RuntimeError("arena boom"), pool_err=RuntimeError("pool boom"))
    with pytest.raises(RuntimeError, match="pool boom"):
        rt2.close()
    assert e2 == ["arena", "pool"] and a2.calls == 1 and p2.calls == 1
    assert rt2.arena is None and rt2.pool is None


def test_launcher_cpp_exports_megakernel_unload_and_pool_close_surfaces_nonzero_rc():
    src = LAUNCHER_CPP.read_text(encoding="utf-8")
    assert 'extern "C" int megakernel_unload(char* err, size_t err_cap)' in src
    assert "hipModuleUnload(g_mod)" in src

    spec = importlib.util.spec_from_file_location("_bench_ep8_unload_test", BENCH_EP8)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    unloaded = []

    class _Lib:
        def __init__(self, tag, rc):
            self.tag = tag
            self.rc = rc

        def megakernel_unload(self, err, cap):
            unloaded.append(self.tag)
            if self.rc != 0:
                err.value = b"hipModuleUnload failed"
            return self.rc

    pool = mod.PersistentLauncherPool.__new__(mod.PersistentLauncherPool)
    pool._handles = {
        ("a.co", "sym", "sha1"): {"lib": _Lib("a", -1), "err": ctypes.create_string_buffer(128)},
        ("b.co", "sym", "sha2"): {"lib": _Lib("b", 0), "err": ctypes.create_string_buffer(128)},
    }
    with pytest.raises(RuntimeError, match=r"megakernel_unload\(a\.co\) rc=-1"):
        pool.close()
    assert unloaded == ["a", "b"], "failure on handle a must still unload handle b"
    assert pool._handles == {}
