"""Constants and sanitization/include helpers shared by tools/ci/guard.py."""
from __future__ import annotations

import re
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[2]

ERRORS: List[str] = []

# Approved clean blueprint: exactly four top-level content trees plus the CI/test plumbing.
TOP_LEVEL_DIRS = {".github", "weave_moe", "csrc", "integrations", "tools", "tests", "third-party"}
TOP_LEVEL_FILES = {
    ".gitattributes", ".gitignore", ".gitmodules",
    "LICENSE", "NOTICE", "README.md", "README_zh.md",
    "pyproject.toml", "setup.py", "MANIFEST.in", "CMakeLists.txt",
    # Per-arm audit notes are allowed working files (excluded from sdist/wheel).
    "ARM_REPORT.md", "arm_summary.json",
}
# Local build/test caches may appear at the root; they are not repository content.
ROOT_IGNORED_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
                     "build", "dist", ".eggs", "node_modules", ".venv", "venv"}

KEEP_TESTS = {
    "test_costmodel_golden_0bit.py", "test_costmodel_holdout_gate.py", "test_costmodel.py",
    "test_hwmodel.py", "test_hwmodel_sb_contract.py", "test_schb_physics.py",
    "test_cross_ep_scheme_b.py", "test_shipped_profile_hw_id.py",
    "test_unified_v5_contracts.py", "test_gemmcurve_r30_contracts.py",
    "test_cost_core_include_order.py", "test_cuda_routing_picker.py",
    "test_runtime_selector.py", "test_sm90_global_token_agreement.py",
    "test_weave_moe_site_config.py", "test_entry_overhead_contracts.py",
    "test_hostopt_capture_hint.py", "test_weave_knobs_surface.py",
    "test_staged_tag_mirror.py", "test_fp8_fp4_launch_cache.py",
    "test_weave_moe_packaging.py", "test_weave_moe_coexistence.py",
    "test_jit_include_closure.py", "test_nv_symbol_closure.py",
    "test_precompile_coverage.py", "test_stage_inputs_dispatch.py",
    "test_b3v2_v2_knob_contracts.py", "test_amd_ep8_co_registry.py",
    "test_amd_ep8_timer.py", "test_amd_ep8_host_caching.py",
    "test_amd_ep8_repo_runtime.py", "test_amd_knob_build_matrix.py",
    "test_sglang_backend_adapter.py", "test_astra_r2_regressions.py",
    "test_astra_r4_regressions.py", "test_astra_r6_regressions.py",
    "test_astra_r8_regressions.py", "test_astra_r10_regressions.py",
    "test_astra_r11_regressions.py", "test_astra_r12_regressions.py",
    "test_check_pr_size.py",
    "_costmodel_helpers.py",
    "_entry_overhead_helpers.py",
    "_runtime_selector_helpers.py",
    "_weave_knobs_surface_helpers.py",
    "test_astra_r10_regressions_part2.py",
    "test_astra_r10_regressions_part3.py",
    "test_astra_r11_regressions_part2.py",
    "test_astra_r11_regressions_part3.py",
    "test_astra_r12_regressions_part2.py",
    "test_astra_r12_regressions_part3.py",
    "test_astra_r2_regressions_part2.py",
    "test_astra_r4_regressions_part2.py",
    "test_astra_r4_regressions_part3.py",
    "test_astra_r6_regressions_part2.py",
    "test_astra_r6_regressions_part3.py",
    "test_astra_r8_regressions_part2.py",
    "test_astra_r8_regressions_part3.py",
    "test_costmodel_amd.py",
    "test_costmodel_fit.py",
    "test_costmodel_variants.py",
    "test_entry_overhead_dispatch.py",
    "test_runtime_selector_cpp.py",
    "test_runtime_selector_guards.py",
    "test_runtime_selector_hostfast.py",
    "test_runtime_selector_invariants.py",
    "test_runtime_selector_periodic.py", "test_periodic_cuda_picker.py", "test_periodic_hip_picker.py",
    "test_runtime_selector_profiles.py",
    "test_runtime_selector_tables.py",
    "test_unified_v5_artifacts.py",
    "test_weave_knobs_surface_cpp.py",
    "test_weave_knobs_surface_env.py",
}
TOOLS_CI_FILES = {
    "guard.py", "verify_dist.py", "check_pr_size.py", "verify_pkg.py", "generate_pyi.py",
    "_guard_rules.py", "_verify_pkg_math.py", "_generate_pyi_cpp.py",
}
# Exact blueprint private GPU CD files, allowed ONLY with --allow-private-cd
# (weave_private CI).  Public Weave keeps rejecting all of them by default.
PRIVATE_CD_TOOLS_CI = {"agentmail_gpu_bridge.py", "check_ptxas.py", "gpu_gate.sh"}
PRIVATE_CD_GPU_FILES = {
    "run_b300_ci.py", "run_h20_ci.py", "run_amd_ci.py", "run_sglang_ci.py",
    "run_sglang_e2e.py", "run_coexist_ci.py", "arm_runtime.py",
    "common_abba.py", "runner_common.py",
    "amd_sclk_sysfs.py", "amd_sclk_guard.py", "amd_sclk_validators.py",
    "amd_cgroup.py", "amd_active_leadin.py", "amd_runner_r31.py",
}
PRIVATE_CD_GPU_TESTS = {
    "test_sm103_quant_reference.py", "test_perf_selector_identity.py",
    "test_gpu_ci_bridge.py", "test_gpu_ci_r7_closure.py",
    "test_gpu_ci_r9_closure.py", "test_gpu_ci_r11_closure.py",
    "test_gpu_ci_r12_closure.py", "test_gpu_ci_r13_closure.py",
    "test_gpu_ci_r31_sclk_guard.py", "test_gpu_ci_r31_8_readiness.py",
    "test_gpu_ci_r31_8_cgroup.py", "test_gpu_ci_r31_8_prebuild_order.py",
    "test_gpu_ci_r31_8_gloo_leadin.py", "test_gpu_ci_r31_8_active_leadin.py",
    "test_gpu_ci_r31_9_counterbalance.py",
}
FORBIDDEN_RESEARCH_NAMES = {
    "make_real_routes.py", "run_turbo512_vs_rccl.py",
    "bench_ep8.py", "bench_race_ep8.py", "soak_race_ep8.py",
}
FORBIDDEN_RESEARCH_PATTERNS = (
    "bench_*.py", "soak_*.py", "*_bench_*.py",
    "sm120_*.py", "test_sm120_*.py", "hostfast2_*.py", "hostmerge_*.py",
)
LEGACY_RESEARCH_SCRIPTS = (
    "weave_moe/include/amd/gfx942/ep8/bench_ep8.py",
    "weave_moe/include/amd/gfx942/ep8/bench_race_ep8.py",
    "weave_moe/include/amd/gfx942/ep8/soak_race_ep8.py",
    "weave_moe/include/amd/gfx942/ep8/make_real_routes.py",
    "weave_moe/include/amd/gfx942/ep16/host/run_turbo512_vs_rccl.py",
)

PRIVATE_IP_RE = re.compile(
    r"(?<![\d.])(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3})(?![\d.])"
)
# Anchored at a path start: `/opt/rh/gcc-toolset-15/root/usr/bin` is a public toolchain
# path, not a private home directory.
HOST_PATH_RE = re.compile(
    r"(?<![\w./-])(?:/home/(?!user\b)[A-Za-z0-9._-]+/|/root/[A-Za-z0-9._-]+/)")
WINDOWS_USER_PATH_RE = re.compile(
    r"(?<![\w./-])[A-Za-z]:[\\/]Users[\\/](?!Public\b)[A-Za-z0-9._-]+[\\/]")
SECRET_RE = re.compile(r"(?:ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})")
# Compiled artifacts are never text; every other tracked file is scanned regardless of
# suffix (a whitelist silently skipped .jsonl/.inc/extensionless files).
BINARY_SUFFIXES = {".pyc", ".pyo", ".so", ".o", ".a", ".co", ".cubin", ".fatbin", ".ptx.bin",
                   ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".pdf", ".zip",
                   ".gz", ".bz2", ".xz", ".tar", ".whl", ".egg", ".npy", ".npz", ".pt", ".bin"}
MAX_BYTES = 5 * 1024 * 1024
# Directories that are never part of the release set and may hold local scratch state.
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
             "build", "dist", ".eggs", "node_modules", ".venv", "venv"}
PACKAGE_ROOTS = ("weave_moe", "csrc", "integrations")


def fail(msg: str) -> None:
    ERRORS.append(msg)


def _tracked_files() -> List[Path]:
    """Every Git-tracked file, so tests/, tools/ and other repo files are scanned too.

    Falls back to a full walk when the snapshot has no Git metadata (sdist / wheel unpack).
    """
    import subprocess
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True,
                             timeout=60, check=True).stdout.decode("utf-8", "surrogateescape")
        names = [n for n in out.split("\0") if n]
    except (OSError, subprocess.SubprocessError):
        names = []
    if names:
        return [ROOT / n for n in names]
    files: List[Path] = []
    for p in ROOT.rglob("*"):
        if p.is_file() and not (SKIP_DIRS & set(p.relative_to(ROOT).parts)):
            files.append(p)
    return files


def _is_binary(p: Path) -> bool:
    if p.suffix.lower() in BINARY_SUFFIXES:
        return True
    with p.open("rb") as fh:
        return b"\x00" in fh.read(8192)


def _bench_ep8_code_refs(text: str) -> List[str]:
    """Import statements and non-docstring literals that name ``bench_ep8``.

    Docstrings may describe the bench -> runtime dependency direction without
    creating it, so they are excluded from the scan.
    """
    import ast
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return ["bench_ep8"] if "bench_ep8" in text else []

    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                docstrings.add(id(body[0].value))

    refs: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "bench_ep8" in alias.name:
                    refs.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if "bench_ep8" in (node.module or ""):
                refs.append(f"from {node.module}")
        elif (isinstance(node, ast.Constant) and isinstance(node.value, str)
              and id(node) not in docstrings and "bench_ep8" in node.value):
            refs.append(f"literal {node.value!r}")
    return refs


def _run_sanitization(patterns: List[re.Pattern], tracked_files) -> int:
    import stat as _stat
    scanned = 0
    for p in tracked_files():
        parts = p.relative_to(ROOT).parts
        if SKIP_DIRS & set(parts):
            continue
        rel = p.relative_to(ROOT).as_posix()
        try:
            st = p.stat()
        except FileNotFoundError:
            continue  # deleted in the working tree but still listed in the index
        except OSError as exc:
            fail(f"cannot stat scanned file {rel}: {exc}")
            continue
        if not _stat.S_ISREG(st.st_mode):
            continue
        in_package = parts[0] in PACKAGE_ROOTS
        size = st.st_size
        if in_package and size > MAX_BYTES:
            fail(f"package file exceeds 5 MiB: {rel} ({size} bytes)")
        try:
            is_bin = _is_binary(p)
        except OSError as exc:
            fail(f"cannot read scanned file {rel}: {exc}")
            continue
        if is_bin:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:
            fail(f"cannot read scanned file {rel}: {exc}")
            continue
        scanned += 1
        for pat in patterns:
            if pat.search(text):
                fail(f"denylisted private identity in {rel}")
        if HOST_PATH_RE.search(text):
            fail(f"hardcoded host home path in {rel}")
        if WINDOWS_USER_PATH_RE.search(text):
            fail(f"hardcoded Windows user path in {rel}")
        m = PRIVATE_IP_RE.search(text)
        if m:
            fail(f"private IP literal {m.group(0)!r} in {rel}")
        if SECRET_RE.search(text):
            fail(f"possible secret token in {rel}")
        if in_package and ".co" in rel and "\x7fELF" in text:
            fail(f"binary artifact in package tree: {rel}")
    return scanned


INCLUDE_RE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', re.MULTILINE)
SYSTEM_PREFIXES = (
    "torch/", "ATen/", "c10/", "cuda", "cute/", "cutlass/", "deep_jit/", "pybind11/",
    "hip/", "format", "elfutils/", "thrust/", "cub/", "nvrtc", "cublas", "curand",
    "cudnn", "mpi", "omp", "sys/", "linux/", "unistd", "fcntl", "dlfcn", "pthread",
    "std", "string", "vector", "array", "map", "unordered", "set", "tuple", "utility",
    "algorithm", "cmath", "cstdint", "cstddef", "cstdio", "cstdlib", "cstring",
    "cassert", "cctype", "chrono", "fstream", "iostream", "limits", "memory", "numeric",
    "optional", "queue", "random", "sstream", "stdexcept", "type_traits", "variant",
    "atomic", "bitset", "functional", "iomanip", "iterator", "mutex", "new", "ratio",
    "regex", "thread", "typeinfo", "valarray",
)


def check_includes() -> None:
    nv_root = ROOT / "weave_moe" / "include" / "nv"
    amd_root = ROOT / "weave_moe" / "include" / "amd"
    for tree in (ROOT / "csrc" / "nv", nv_root):
        if not tree.is_dir():
            continue
        for p in tree.rglob("*"):
            if not p.is_file() or p.suffix not in (".h", ".hpp", ".cuh", ".cu", ".cpp", ".inl"):
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except OSError as exc:
                fail(f"cannot read include-scanned file {p.relative_to(ROOT)}: {exc}")
                continue
            for delim, inc in INCLUDE_RE.findall(text):
                if inc.startswith("deep_gemm/"):
                    if not (nv_root / inc).is_file():
                        fail(f"unresolved NVIDIA include <{inc}> in {p.relative_to(ROOT)}")
                elif inc.startswith("amd/"):
                    if not (amd_root / inc).is_file():
                        fail(f"unresolved AMD include <{inc}> in {p.relative_to(ROOT)}")
                elif delim == '"':
                    if inc.startswith(SYSTEM_PREFIXES):
                        continue
                    candidates = [p.parent / inc, ROOT / "csrc" / "nv" / inc, ROOT / "csrc" / inc]
                    if not any(c.is_file() for c in candidates):
                        # ignore quoted system C headers e.g. <unistd.h> written with quotes
                        if "/" not in inc and (ROOT / "csrc" / "nv").rglob(inc):
                            pass
                        if not any(c.is_file() for c in candidates) and (
                                "/" in inc or inc.endswith((".hpp", ".h", ".cuh", ".inl"))):
                            fail(f"unresolved quoted include \"{inc}\" in {p.relative_to(ROOT)}")
