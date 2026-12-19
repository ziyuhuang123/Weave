"""Regression: process exit must not double-free cuBLASLt's context.

Root cause this guards against
------------------------------
``DeviceRuntime`` (``csrc/jit/device_runtime.hpp``) and ``Runtime``
(``csrc/runtime/runtime.hpp``) are namespace-scope ``LazyInit`` singletons that
each create their own cuBLASLt handle and used to destroy it in their
destructor.  cuBLASLt registers its exit handlers lazily *inside*
``cublasLtCreate()``, i.e. after the ``__cxa_atexit`` entries for those
singletons were registered when the extension was loaded.  Exit handlers run in
reverse registration order, so cuBLASLt freed its context first and our
exit-time ``cublasLtDestroy()`` freed it again:

    __run_exit_handlers -> LazyInit<DeviceRuntime>::~LazyInit
      -> DeviceRuntime::~DeviceRuntime -> cublasLtDestroy
        -> cublasLtShutdownCtx -> __libc_free
          -> "double free or corruption (!prev)" / "(out)" -> SIGABRT

Every computed result was already correct; only process exit died.

Why this test drives the MegaMoE harness instead of a bare handle
-----------------------------------------------------------------
Creating both handles and exiting is *not* enough to trigger the bug (measured:
a child doing only ``get_num_sms()`` + ``extract_routing_vec()`` + a bf16 matmul
exits cleanly even on the pre-fix extension).  The cheapest invocation measured
to abort on the pre-fix extension is one card, one cell, four MegaMoE launches
-- and it aborts with ``WEAVE_COSTMODEL=0`` too, so no op profile is needed.

With the default glibc tcache the abort is intermittent (2 of 3 runs); with
``glibc.malloc.tcache_count=0`` the freed chunk is consolidated immediately and
the double free is detected on every run, which is what this test uses.

Skipped when torch / CUDA / the built extension are unavailable.
Run: pytest tests/test_heapfix_exit_teardown.py
Soak (20 consecutive clean exits):
    WEAVE_HEAPFIX_SOAK=20 pytest tests/test_heapfix_exit_teardown.py -k repeated
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA is required", allow_module_level=True)
pytest.importorskip("weave_moe._C")

HEAP_ERRORS = ("double free", "corruption", "free(): invalid", "SIGABRT",
               "AddressSanitizer", "Aborted", "ProcessExitedException")


def _run_moe_exit(costmodel: str, out_dir: Path, timeout: int = 300):
    """One card, one cell, then a normal interpreter exit (no os._exit)."""
    env = dict(os.environ)
    # Force the non-tcache free path so an exit-time double free is detected
    # deterministically instead of hiding in a per-thread cache.
    env["GLIBC_TUNABLES"] = "glibc.malloc.tcache_count=0"
    env["MALLOC_CHECK_"] = "3"
    env["MALLOC_PERTURB_"] = "165"
    env["PYTHONUNBUFFERED"] = "1"
    env["WEAVE_COSTMODEL"] = costmodel
    env["WEAVE_AUTOTUNE"] = "0"
    env.pop("PYTHONFAULTHANDLER", None)
    env.pop("WEAVE_COSTMODEL_FILE", None)
    cells = out_dir / "cells.json"
    return subprocess.run(
        [sys.executable, "tests/test_itest_ab.py", "--worker",
         "--num-processes", "1", "--iters", "0",
         "--s-list", "1024", "--routings", "uniform",
         "--models", "qwen3.5-35b", "--mma-types", "fp8xfp4",
         "--entry", "weave", "--out", str(cells)],
        cwd=str(REPO), env=env, capture_output=True, text=True, timeout=timeout)


def _assert_clean_exit(proc, out_dir: Path) -> None:
    combined = proc.stdout + proc.stderr
    hits = [m for m in HEAP_ERRORS if m in combined]
    assert not hits, f"heap/abort markers {hits} (rc={proc.returncode})\n{combined[-6000:]}"
    assert proc.returncode == 0, f"exited rc={proc.returncode}\n{combined[-6000:]}"
    cells = json.loads((out_dir / "cells.json").read_text())
    assert len(cells) == 1 and cells[0]["ok"] is True, f"cell not ok: {cells}"
    assert cells[0]["cos"] > 0.99, f"cos regression: {cells[0]['cos']}"


@pytest.mark.parametrize("costmodel", ["0", "1"])
def test_single_card_moe_exit_is_clean(costmodel, tmp_path):
    _assert_clean_exit(_run_moe_exit(costmodel, tmp_path), tmp_path)


def test_repeated_exits_do_not_abort(tmp_path):
    """The originally crashing exit path, run consecutively.

    Defaults to 3 reps so the unit suite stays quick; set WEAVE_HEAPFIX_SOAK=20
    for the release gate.
    """
    reps = int(os.environ.get("WEAVE_HEAPFIX_SOAK", "3"))
    for i in range(reps):
        out_dir = tmp_path / f"rep{i}"
        out_dir.mkdir()
        proc = _run_moe_exit("1", out_dir)
        try:
            _assert_clean_exit(proc, out_dir)
        except AssertionError as exc:
            raise AssertionError(f"rep {i + 1}/{reps} failed: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
