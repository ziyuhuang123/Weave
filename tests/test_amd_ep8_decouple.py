"""Unit tests for AMD EP8 runtime Part 3: PersistentLauncherPool unload check and bench_ep8 decoupling."""
from __future__ import annotations

import ast
import ctypes
from pathlib import Path

import pytest

from weave_moe.mega import amd_ep8, ep8_runtime as rt


def test_amd_ep8_runtime_does_not_load_or_reference_bench_ep8():
    src = Path(amd_ep8.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert "bench_ep8" not in node.value
    assert amd_ep8._bench_module() is rt


def test_persistent_launcher_pool_close_checks_unload_rc_and_clears_all(tmp_path: Path):
    pool = object.__new__(rt.PersistentLauncherPool)
    pool._closed = False
    pool.work_dir = tmp_path / "work"
    pool.work_dir.mkdir()
    calls = []

    def make_entry(idx: int, rc: int):
        def _unload(err, n):
            calls.append(idx)
            if rc != 0 and err is not None:
                err.value = b"hipModuleUnload injected"
            return rc

        lib = type("_FakeLib", (), {"_handle": None, "megakernel_unload": staticmethod(_unload)})()
        lib.megakernel_unload = _unload
        return {"lib": lib, "err": ctypes.create_string_buffer(128), "packet": object()}

    pool._handles = {
        ("a", "s", "1"): make_entry(0, 0),
        ("b", "s", "2"): make_entry(1, -1),
        ("c", "s", "3"): make_entry(2, 0),
    }
    with pytest.raises(RuntimeError, match="megakernel_unload rc=-1: hipModuleUnload injected"):
        pool.close()
    assert calls == [0, 1, 2]
    assert len(pool._handles) == 0
    # Second close must be a no-op (idempotent).
    pool.close()
    assert calls == [0, 1, 2]
