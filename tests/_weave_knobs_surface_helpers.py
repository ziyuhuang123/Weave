"""Shared build, compiler and CLI infrastructure for tests/test_weave_knobs_surface*.py."""
from __future__ import annotations

import importlib.util
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
TEST_SRC = HERE / "fixtures" / "test_weave_knobs_surface.cpp"
HOST_INCLUDE = HERE / "fixtures" / "weave_surface_host"
SM90_HEADER = ROOT / "csrc" / "nv" / "jit_kernels" / "heuristics" / "sm90_mega_moe.hpp"
KNOB_HEADER = ROOT / "weave_moe" / "include" / "nv" / "deep_gemm" / "scheduler" / "weave_knobs.cuh"
CONFIG_HEADER = ROOT / "csrc" / "nv" / "jit_kernels" / "heuristics" / "weave_knob_config.hpp"
DOC_PATH = ROOT / "weave_moe" / "mega" / "knobs.py"

# The 14 public knobs in contract order: Spatial 5, Temporal 3, Implementation 6.
PUBLIC_KNOBS = [
    "WEAVE_DISPATCH_ACTIVE_SMS", "WEAVE_SCATTER_ACTIVE_SMS",
    "WEAVE_DISPATCH_WARPS", "WEAVE_SCATTER_WARPS", "WEAVE_CU_WAVE_SPLIT",
    "WEAVE_V_HEAD", "WEAVE_READY_GROUP_SIZE", "WEAVE_SCATTER_OWNER",
    "WEAVE_PRECISION_MODE", "WEAVE_GEMM1_CONFIG",
    "WEAVE_GEMM2_CONFIG", "WEAVE_REG_PULL_BYTES", "WEAVE_DEDUP_MODE",
    "WEAVE_SCATTER_STAGING",
]
# Accepted by the host for backward compatibility but NOT public: host shape-adaptive
# GEMM tuple selection is always on; `WEAVE_ADAPT_GEMM_CONFIG=0` (alias
# `WEAVE_ADAPT_BM=0`) forces the fixed canonical tuple (internal legacy/diagnostic).
INTERNAL_COMPAT = ["WEAVE_ADAPT_GEMM_CONFIG"]
# Retired from the public surface: internal compile-time macros (fallback 0) and
# internal environment diagnostics of the host parsers.
RETIRED_INTERNAL = [
    "WEAVE_REDUCE_WARPS", "WEAVE_COMBINE_SYNC_CHUNK", "WEAVE_REG_BALANCE",
    "WEAVE_LOCAL_SCATTER_DEDUP", "WEAVE_SM0_STREAM_SCHED", "WEAVE_READY_QUEUE",
]
# Legacy environment spelling -> accepted name (transparent aliases, new name wins).
# WEAVE_ADAPT_BM aliases the internal compat name WEAVE_ADAPT_GEMM_CONFIG (not public);
# the other two alias the public WEAVE_GEMM1_CONFIG / WEAVE_GEMM2_CONFIG.
LEGACY_ALIASES = {
    "WEAVE_ADAPT_BM": "WEAVE_ADAPT_GEMM_CONFIG",
    "WEAVE_BLOCK_M_L1": "WEAVE_GEMM1_CONFIG",
    "WEAVE_BLOCK_M_L2": "WEAVE_GEMM2_CONFIG",
}

AUTO = 0xFFFFFFFF
WINDOWS = platform.system() == "Windows"

CHECKS = 0
FAILURES = 0


def check(ok: bool, label: str) -> None:
    global CHECKS, FAILURES
    CHECKS += 1
    if not ok:
        FAILURES += 1
        print(f"  [FAIL] {label}")


def section(name: str) -> None:
    print(f"\n== {name} ==")


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def windows_to_wsl(path: str) -> str:
    resolved = Path(path).resolve()
    drive = resolved.drive.rstrip(":").lower()
    if not drive:
        raise ValueError(f"not an absolute Windows path: {path}")
    tail = str(resolved)[len(resolved.drive):].lstrip("\\/").replace("\\", "/")
    return f"/mnt/{drive}/{tail}"


def wsl_toolchain_root() -> Optional[str]:
    """Return the repository path inside WSL when g++ and python3 are present."""
    if not WINDOWS:
        return None
    wsl = shutil.which("wsl")
    if wsl is None:
        return None
    try:
        root = windows_to_wsl(str(ROOT))
    except (ValueError, OSError):
        return None
    probe = subprocess.run(
        [wsl, "-e", "bash", "-lc",
         f"cd {shlex.quote(root)} && command -v g++ >/dev/null 2>&1 "
         "&& command -v python3 >/dev/null 2>&1"],
        capture_output=True, text=True, timeout=30,
    )
    return root if probe.returncode == 0 else None


def delegate_to_wsl(root: str, forwarded: Sequence[str]) -> int:
    args = ["python3", "tests/test_weave_knobs_surface.py", *forwarded]
    command = " ".join(shlex.quote(a) for a in args)
    cmd = ["wsl", "-e", "bash", "-lc",
           f"cd {shlex.quote(root)} && PYTHONUNBUFFERED=1 "
           f"PYTHONIOENCODING=utf-8 {command}"]
    print("[INFO] delegating to WSL: g++ + python3 "
          "(fresh Windows binaries are blocked by application control)", flush=True)
    return subprocess.run(cmd).returncode


def find_compiler() -> Optional[List[str]]:
    override = os.environ.get("WEAVE_SURFACE_CXX")
    if override:
        return shlex.split(override)
    for name in ("g++", "clang++", "c++"):
        path = shutil.which(name)
        if path:
            return [path]
    zig = shutil.which("zig")
    if zig:
        return [zig, "c++"]
    try:
        if importlib.util.find_spec("ziglang") is not None:
            return [sys.executable, "-m", "ziglang", "c++"]
    except (ImportError, ValueError):
        pass
    return None


def write_sm90_slice(build_dir: Path) -> Path:
    """Extract the SM90 spec parser verbatim so the test exercises real code."""
    text = SM90_HEADER.read_text(encoding="utf-8")

    input_start = text.index("struct Sm90MoeHeuristicInput {")
    input_end = text.index("};", input_start) + 2
    input_struct = text[input_start:input_end]

    body_start = text.index("struct WeaveSm90KnobSpec {")
    end_marker = (
        "static WeaveSm90KnobSpec get_weave_sm90_spec("
        "const Sm90MoeHeuristicInput& input) {\n"
        "    return get_weave_sm90_spec(&input);\n"
        "}"
    )
    if text.count("struct WeaveSm90KnobSpec {") != 1:
        raise SystemExit("SM90 slice: WeaveSm90KnobSpec marker is not unique")
    if text.count(end_marker) != 1:
        raise SystemExit("SM90 slice: get_weave_sm90_spec end marker is not unique")
    body_end = text.index(end_marker) + len(end_marker)
    body = text[body_start:body_end]

    for needle in (
        "Fail closed on the public WEAVE_* values",
        "has_any_public_weave_sm90_env",
        "resolved_scatter_staging",
        "resolved_scatter_owner",
    ):
        if needle not in body:
            raise SystemExit(f"SM90 slice lost required marker: {needle}")

    out = build_dir / "weave_sm90_spec_slice.hpp"
    out.write_text(
        "#pragma once\n"
        "// Generated by tests/test_weave_knobs_surface.py from\n"
        "// csrc/jit_kernels/heuristics/sm90_mega_moe.hpp -- do not edit.\n"
        "#include <cstdint>\n"
        "#include <cstdlib>\n"
        "#include <cstring>\n"
        "#include <initializer_list>\n"
        "#include <string>\n"
        "#include <utility>\n"
        "#include <vector>\n"
        "#include <utils/exception.hpp>\n"
        "\n"
        "namespace deep_gemm {\n\n"
        f"{input_struct}\n\n{body}\n\n"
        "}  // namespace deep_gemm\n",
        encoding="utf-8",
        newline="\n",
    )
    return out


def build(build_dir: Path, cc: List[str]) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    write_sm90_slice(build_dir)
    out = build_dir / ("weave_surface.dll" if WINDOWS else "weave_surface")
    cmd = [
        *cc, "-std=c++20", "-O1", "-DWEAVE_SURFACE_SM90_SPEC_SLICE",
        "-I", str(ROOT / "weave_moe" / "include" / "nv"),
        "-I", str(ROOT / "csrc" / "nv"),
        "-I", str(ROOT / "third-party" / "cutlass" / "include"),
        "-I", str(ROOT / "third-party" / "deep_jit" / "include"),
        "-I", str(build_dir),
        "-I", str(HOST_INCLUDE),
    ]
    if WINDOWS:
        cmd += ["-shared", "-DWEAVE_SURFACE_SHARED"]
    else:
        cmd += ["-pthread"]
    cmd += [str(TEST_SRC), "-o", str(out)]

    print("[BUILD] " + " ".join(cmd))
    proc = subprocess.run(
        cmd, cwd=ROOT, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=300,
    )
    if proc.stdout.strip():
        print(proc.stdout.rstrip())
    if proc.stderr.strip():
        print(proc.stderr.rstrip())
    if proc.returncode != 0:
        print(f"[FAIL] C++ build exited with {proc.returncode}")
        raise SystemExit(1)
    return out


LOADER = textwrap.dedent(
    """
    import ctypes
    import os
    import sys

    lib = ctypes.CDLL(sys.argv[1])
    entry = lib.weave_surface_entry
    entry.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    entry.restype = ctypes.c_int
    args = [os.fsencode(a) for a in sys.argv[2:]]
    argv = (ctypes.c_char_p * (len(args) + 1))()
    argv[0] = b"weave_surface"
    for i, arg in enumerate(args, 1):
        argv[i] = arg
    raise SystemExit(entry(len(args) + 1, argv))
    """
).strip()


def run_entry(binary: Path, args: Sequence[str]) -> subprocess.CompletedProcess:
    if WINDOWS:
        cmd = [sys.executable, "-c", LOADER, str(binary), *args]
    else:
        cmd = [str(binary), *args]
    return subprocess.run(
        cmd, cwd=ROOT, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=180,
    )


def last_json(stdout: str) -> Dict:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise AssertionError(f"no JSON object in output: {stdout!r}")


def show_failure(proc: subprocess.CompletedProcess) -> None:
    if proc.stdout.strip():
        print("    stdout:", proc.stdout.strip().replace("\n", "\n    "))
    if proc.stderr.strip():
        print("    stderr:", proc.stderr.strip().replace("\n", "\n    "))


def resolve(binary: Path, pairs: Sequence[Tuple[str, str]],
            arch: str = "sm103", prec: str = "fp8xfp4") -> subprocess.CompletedProcess:
    args = ["--resolve", arch, prec]
    args += [f"{key}={value}" for key, value in pairs]
    return run_entry(binary, args)


def sm90_spec(binary: Path, pairs: Sequence[Tuple[str, str]]) -> subprocess.CompletedProcess:
    args = ["--sm90-spec"] + [f"{key}={value}" for key, value in pairs]
    return run_entry(binary, args)


def sm90_resolved(binary: Path, pairs: Sequence[Tuple[str, str]]) -> subprocess.CompletedProcess:
    args = ["--sm90-resolved"] + [f"{key}={value}" for key, value in pairs]
    return run_entry(binary, args)
