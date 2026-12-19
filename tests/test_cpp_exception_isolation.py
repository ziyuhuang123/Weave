"""Regression gate for C++ exception macro qualification & pybind module_local isolation.

Covers Astra R2/R4 Batch-1 GO items:
- P0-06: DG_HOST_ASSERT / DG_*_CHECK macros in exception.hpp must fully qualify
  ::deep_gemm::DGException so headers expanded outside namespace deep_gemm compile cleanly.
- P1-11 (PR 08): WeaveLaunchConfig pybind11 registration must pass py::module_local()
  so weave_moe._C and upstream deep_gemm._C can coexist in the same Python process.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXCEPTION_HPP = REPO / "csrc" / "utils" / "exception.hpp"
KNOBS_HPP = REPO / "csrc" / "apis" / "weave_knobs.hpp"
HOST_STUBS = REPO / "tests" / "weave_surface_host"


def test_exception_macros_are_fully_qualified():
    text = EXCEPTION_HPP.read_text(encoding="utf-8")
    assert "throw DGException(" not in text, "unqualified throw DGException() breaks global-namespace callers"
    assert text.count("throw ::deep_gemm::DGException(") == 6


def test_weave_launch_config_is_pybind_module_local():
    text = KNOBS_HPP.read_text(encoding="utf-8")
    idx = text.index('py::class_<WeaveLaunchConfig>')
    snippet = text[idx:idx + 220]
    assert "py::module_local()" in snippet, snippet


def test_exception_macro_expands_outside_deep_gemm_namespace():
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        return  # Linux CI executes full g++ -std=c++20 syntax compile
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "global_ns_check.cpp"
        src.write_text(
            '#include "csrc/utils/exception.hpp"\n'
            'void check_global_expansion(bool ok) { DG_HOST_ASSERT(ok); }\n'
            'int main() { return 0; }\n',
            encoding="utf-8",
        )
        cmd = [
            cxx, "-std=c++20", "-fsyntax-only",
            "-I", str(REPO), "-I", str(REPO / "csrc"),
            "-I", str(HOST_STUBS), str(src),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        assert p.returncode == 0, p.stdout + p.stderr
