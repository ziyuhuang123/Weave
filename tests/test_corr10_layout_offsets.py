#!/usr/bin/env python3
"""CORR-10 numeric regression: compile and run tests/test_corr10_layout_offsets.cu.

Host-only (no GPU / no PyTorch).  Needs nvcc plus a populated
``third-party/cutlass`` checkout; when either is missing the test skips with the
reason printed, so the pure-Python host suite stays runnable everywhere.

    python tests/test_corr10_layout_offsets.py [--build-dir DIR]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tests" / "test_corr10_layout_offsets.cu"

# (case, expected exit code)
CASES = [
    ("nv_moe_src_token", 0),
    ("nv_moe_scatter_chunks", 0),
    ("sm100_src_token", 0),
    ("d7_capacity_ok", 0),
    ("d7_capacity_guard", 3),
]


def _toolchain():
    nvcc = os.environ.get("WEAVE_NVCC") or shutil.which("nvcc")
    if not nvcc:
        return None, "nvcc not found"
    if not (ROOT / "third-party" / "cutlass" / "include" / "cute").is_dir():
        return None, "third-party/cutlass is not populated (git submodule update --init)"
    return nvcc, ""


def _build(nvcc: str, build_dir: Path) -> Path:
    exe = build_dir / ("corr10_layout_offsets.exe" if os.name == "nt" else "corr10_layout_offsets")
    cuda_root = Path(nvcc).resolve().parent.parent
    inc = [
        ROOT / "weave_moe" / "include",
        ROOT / "third-party" / "cutlass" / "include",
        ROOT / "third-party" / "deep_jit" / "include",
        cuda_root / "include",
    ]
    cccl = cuda_root / "include" / "cccl"
    if cccl.is_dir():
        inc.append(cccl)
    cmd = [nvcc, "-std=c++20", "-O1", "-x", "cu", "--expt-relaxed-constexpr",
           "-diag-suppress=20011,20012,20014"]
    for d in inc:
        cmd += ["-I", str(d)]
    cmd += [str(SRC), "-o", str(exe)]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=1800)
    if r.returncode != 0:
        raise AssertionError(f"nvcc failed ({r.returncode}):\n{r.stdout}\n{r.stderr}")
    return exe


def run_all(build_dir: Path | None = None) -> list[str]:
    nvcc, why = _toolchain()
    if nvcc is None:
        raise pytest.skip.Exception(why, allow_module_level=True)
    tmp = build_dir or Path(tempfile.mkdtemp(prefix="corr10_"))
    tmp.mkdir(parents=True, exist_ok=True)
    exe = _build(nvcc, tmp)
    lines = []
    for case, want_rc in CASES:
        r = subprocess.run([str(exe), case], capture_output=True, text=True, errors="replace", timeout=120)
        lines.append(f"[{case}] rc={r.returncode} (want {want_rc}) {r.stdout.strip()} {r.stderr.strip()}".rstrip())
        assert r.returncode == want_rc, "\n".join(lines)
    return lines


def test_corr10_layout_offsets_do_not_wrap():
    run_all()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--build-dir", type=Path, default=None)
    args = p.parse_args()
    try:
        for line in run_all(args.build_dir):
            print(line, flush=True)
    except pytest.skip.Exception as e:
        print(f"SKIP: {e}")
        return 0
    print("CORR-10 layout offset gate PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
