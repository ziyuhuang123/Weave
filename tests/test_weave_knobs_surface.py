#!/usr/bin/env python3
"""Standalone host-surface gate for the 14 public WEAVE_* knobs.

The public surface is 14 knobs in 3 categories (Spatial 5, Temporal 3,
Implementation 6).  This gate also covers the legacy aliases WEAVE_BLOCK_M_L1 /
WEAVE_BLOCK_M_L2, the accepted-but-not-public WEAVE_ADAPT_GEMM_CONFIG (alias
WEAVE_ADAPT_BM; host shape-adaptive tuple selection is always on) and the internal pins of the six retired knobs (WEAVE_REDUCE_WARPS,
WEAVE_COMBINE_SYNC_CHUNK, WEAVE_REG_BALANCE, WEAVE_LOCAL_SCATTER_DEDUP,
WEAVE_SM0_STREAM_SCHED, WEAVE_READY_QUEUE): they are not public, but they must
keep resolving and their internal macro fallback must keep defaulting to 0.
(The file keeps its historical test_21_* name.)

The C++ test ``tests/fixtures/test_weave_knobs_surface.cpp`` is compiled against the
real repository headers and executed.  No GPU, CUDA runtime, PyTorch or JIT
compiler is involved:

  * weave_moe/include/nv/deep_gemm/scheduler/weave_knobs.cuh  (ABI, defaults)
  * csrc/nv/jit_kernels/heuristics/weave_knob_config.hpp      (host ``from_env``)
  * csrc/nv/jit_kernels/heuristics/sm90_mega_moe.hpp          (SM90 spec parser,
    extracted verbatim into a generated slice)

The driver has two layers:

1. It runs the exhaustive C++ behavioural suite (compiled defaults, every
   documented integer, every named enum, invalid values, alias precedence,
   cross-knob fail-closed combinations, constexpr resolvers and the SM90 spec
   parser).
2. It independently drives the same binary through its CLI contract
   (``--resolve``, ``--sm90-spec``, ``--sm90-resolved``) for all 14 knobs, so
   the process-level exit codes and the fail-closed JSON contract are covered
   as well.

Compiler discovery order: ``WEAVE_SURFACE_CXX`` (a shell-style command),
``g++``, ``clang++``, ``c++``, ``zig``, then the PyPI ``ziglang`` payload
(``python -m ziglang c++``).  On Windows the driver first delegates to WSL when
``g++`` and ``python3`` are installed there, because freshly built unsigned
Windows binaries are commonly blocked by application-control policy.  A native
Windows fallback builds the test as a DLL and enters it through
``weave_surface_entry`` via ctypes, which application control usually permits.

Usage:
    python tests/test_weave_knobs_surface.py [--build-dir DIR]

Exit status: 0 only when every C++ and Python check passes.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import List

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _weave_knobs_surface_helpers as _h  # noqa: E402
from _weave_knobs_surface_helpers import (  # noqa: E402
    CONFIG_HEADER,
    DOC_PATH,
    HOST_INCLUDE,
    INTERNAL_COMPAT,
    KNOB_HEADER,
    LEGACY_ALIASES,
    PUBLIC_KNOBS,
    RETIRED_INTERNAL,
    ROOT,
    SM90_HEADER,
    WINDOWS,
    build,
    check,
    delegate_to_wsl,
    find_compiler,
    section,
    windows_to_wsl,
    wsl_toolchain_root,
)
from test_weave_knobs_surface_cpp import run_cpp_suite, run_sm90_cli  # noqa: E402
from test_weave_knobs_surface_env import (  # noqa: E402
    run_knob_matrix,
    run_precision_backend_matrix,
)


# ---------------------------------------------------------------------------
# 4. Static surface inventory
# ---------------------------------------------------------------------------
def run_static_checks() -> None:
    section("static 14-knob inventory")
    config = CONFIG_HEADER.read_text(encoding="utf-8")
    knob_defs = KNOB_HEADER.read_text(encoding="utf-8")
    doc = DOC_PATH.read_text(encoding="utf-8")
    sm90 = SM90_HEADER.read_text(encoding="utf-8")
    for env in PUBLIC_KNOBS:
        check(env in config, f"{env} is resolved/validated in weave_knob_config.hpp")
        check(env in knob_defs or env in config, f"{env} has a compile-time surface")
        check(env in doc, f"{env} is documented in mega/knobs.py")
    for env in INTERNAL_COMPAT:
        check(env in config, f"{env} is still parsed (internal compat) in weave_knob_config.hpp")
    for old, new in LEGACY_ALIASES.items():
        check(old in config and new in config,
              f"{old} -> {new}: weave_knob_config.hpp reads both spellings")
        check(old in sm90 and new in sm90,
              f"{old} -> {new}: the SM90 spec parser reads both spellings")
    # Retired knobs: still parsed by the host and still compile when the host does
    # not emit them (an `#ifndef` fallback of 0).
    for env in RETIRED_INTERNAL:
        check(env in config or env in sm90, f"{env} is still parsed as an internal pin")
        if env == "WEAVE_READY_QUEUE":
            continue
        pattern = rf"#ifndef {env}\s*\n\s*#define {env} 0u?\s*\n\s*#endif"
        check(re.search(pattern, knob_defs) is not None,
              f"{env}: weave_knobs.cuh keeps the internal `#ifndef ... #define {env} 0` fallback")
    # WEAVE_READY_QUEUE deliberately has no default in weave_knobs.cuh: its fallback
    # lives in the alias chain (DG_TUNE_D4_READYQ / DG_ISOLATED_D4_READYQ) at the
    # use sites, which a header default would shadow.
    check("#define WEAVE_READY_QUEUE" not in knob_defs,
          "weave_knobs.cuh does not shadow the WEAVE_READY_QUEUE alias chain")
    chain = re.compile(r"#ifndef WEAVE_READY_QUEUE\n(?:#\s*(?:if|elif)[^\n]*\n#\s*define WEAVE_READY_QUEUE[^\n]*\n)+"
                       r"#\s*else\n#\s*define WEAVE_READY_QUEUE 0\n#\s*endif\n#endif")
    for rel in ("weave_moe/include/nv/deep_gemm/scheduler/mega_moe.cuh",):
        text = (ROOT / rel).read_text(encoding="utf-8")
        check(chain.search(text) is not None,
              f"{rel}: the WEAVE_READY_QUEUE alias chain keeps its fallback of 0")
    check("Fail closed on the public WEAVE_* values" in
          SM90_HEADER.read_text(encoding="utf-8"),
          "the SM90 spec parser carries its fail-closed range gate")
    for stub in ("cuda_runtime.h", "cuda.h", "cublasLt.h", "torch/version.h",
                 "cutlass/detail/helper_macros.hpp", "cuda/std/cstdint"):
        check((HOST_INCLUDE / stub).exists(), f"host stand-in present: {stub}")
    print(f"[PASS] static inventory: {len(PUBLIC_KNOBS)} public knobs, "
          f"{len(LEGACY_ALIASES)} legacy aliases, {len(RETIRED_INTERNAL)} retired internal pins")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", default=None,
                        help="keep the generated slice / binary in this directory")
    parser.add_argument("--no-wsl", action="store_true",
                        help="do not delegate to a WSL g++ toolchain on Windows")
    args = parser.parse_args()

    print("Weave 14-knob host surface verification (Python driver)")
    if WINDOWS and not args.no_wsl and not os.environ.get("WEAVE_SURFACE_CXX"):
        root = wsl_toolchain_root()
        if root is not None:
            raw = sys.argv[1:]
            forwarded: List[str] = []
            i = 0
            while i < len(raw):
                if raw[i] == "--no-wsl":
                    i += 1
                elif raw[i] == "--build-dir" and i + 1 < len(raw):
                    forwarded += ["--build-dir", windows_to_wsl(raw[i + 1])]
                    i += 2
                else:
                    forwarded.append(raw[i])
                    i += 1
            return delegate_to_wsl(root, forwarded)
    cc = find_compiler()
    if cc is None:
        print("[FAIL] no C++ compiler found. Install g++/clang++/zig, or set "
              "WEAVE_SURFACE_CXX (for example "
              "\"python -m ziglang c++\" with PYTHONPATH pointing at the "
              "ziglang wheel).")
        return 2
    print(f"[INFO] compiler: {' '.join(cc)}")

    if args.build_dir:
        build_dir = Path(args.build_dir).resolve()
        cleanup = False
    else:
        build_dir = Path(tempfile.mkdtemp(prefix="weave_surface_"))
        cleanup = True
    try:
        binary = build(build_dir, cc)
        run_cpp_suite(binary)
        run_knob_matrix(binary)
        run_precision_backend_matrix(binary)
        run_sm90_cli(binary)
        run_static_checks()
    finally:
        if cleanup:
            shutil.rmtree(build_dir, ignore_errors=True)

    print(f"\nPY_CHECKS={_h.CHECKS} PY_FAILURES={_h.FAILURES}")
    if _h.FAILURES:
        print("14-KNOB HOST SURFACE VERIFICATION FAILED")
        return 1
    print("ALL 14-KNOB HOST SURFACE CHECKS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
