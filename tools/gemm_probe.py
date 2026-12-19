#!/usr/bin/env python3
"""Unified Scheme B standalone single-GEMM microbenchmark probe across B300, H20, and MI308X.

Measures real zero-communication single-expert GEMM latency curves t(m; cfg) directly on
target silicon (no All-to-All communication) for Scheme B physical cost modeling:
  - NVIDIA B300 (SM103 / Blackwell 2SM): tools/gemm_probe_b300.py
  - NVIDIA H20  (SM90  / Hopper):        tools/gemm_probe_h20.py
  - AMD MI308X  (gfx942 / CDNA3):        tools/gemm_probe_amd.py
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _detect_platform() -> str:
    try:
        import torch
        if hasattr(torch.version, "hip") and torch.version.hip:
            return "amd"
        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            return "b300" if major >= 10 else "h20"
    except Exception:
        pass
    return "b300"


def main(argv: list[str]) -> int:
    plat = None
    rest: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == "--platform" and i + 1 < len(argv):
            plat = argv[i + 1].lower()
            i += 2
        elif argv[i].startswith("--platform="):
            plat = argv[i].split("=", 1)[1].lower()
            i += 1
        else:
            rest.append(argv[i])
            i += 1
    plat = plat or _detect_platform()
    here = Path(__file__).resolve().parent
    targets = {
        "b300": here / "gemm_probe_b300.py",
        "sm103": here / "gemm_probe_b300.py",
        "h20": here / "gemm_probe_h20.py",
        "sm90": here / "gemm_probe_h20.py",
        "amd": here / "gemm_probe_amd.py",
        "mi308x": here / "gemm_probe_amd.py",
        "gfx942": here / "gemm_probe_amd.py",
    }
    target = targets.get(plat)
    if target is None or not target.exists():
        print(f"Unknown or missing probe script for platform={plat!r}", file=sys.stderr)
        return 2
    return subprocess.call([sys.executable, str(target), *rest], env=os.environ.copy())


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
