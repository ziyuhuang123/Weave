#!/usr/bin/env python3
"""L1 Gate 1: repository structure, parity contract and sanitization guard.

Enforces vendor-first header separation, one unified V5 cost model plus its pure
C++17 core, AMD runtime decoupling from bench_ep8.py, tracked-file sanitization and
include closure for weave_moe/include/nv and csrc/nv.
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path
from typing import List

_CI_DIR = Path(__file__).resolve().parent
if str(_CI_DIR) not in sys.path:
    sys.path.insert(0, str(_CI_DIR))
from _guard_rules import (  # noqa: E402, F401
    TOP_LEVEL_DIRS, TOP_LEVEL_FILES, ROOT_IGNORED_DIRS, KEEP_TESTS, TOOLS_CI_FILES,
    PRIVATE_CD_TOOLS_CI, PRIVATE_CD_GPU_FILES, PRIVATE_CD_GPU_TESTS,
    FORBIDDEN_RESEARCH_NAMES, FORBIDDEN_RESEARCH_PATTERNS, LEGACY_RESEARCH_SCRIPTS,
    PRIVATE_IP_RE, HOST_PATH_RE, WINDOWS_USER_PATH_RE, SECRET_RE, BINARY_SUFFIXES,
    MAX_BYTES, SKIP_DIRS, PACKAGE_ROOTS, INCLUDE_RE, SYSTEM_PREFIXES, ROOT, ERRORS,
    fail, _tracked_files, _is_binary, _bench_ep8_code_refs, _run_sanitization,
    check_includes,
)


def must_exist(rel: str, kind: str = "any") -> bool:
    p = ROOT / rel
    ok = p.is_dir() if kind == "dir" else p.is_file() if kind == "file" else p.exists()
    if not ok:
        fail(f"missing required {kind}: {rel}")
    return ok


def must_not_exist(rel: str) -> None:
    p = ROOT / rel
    if p.exists() or p.is_symlink():
        fail(f"legacy path still exists: {rel}")


def check_blueprint_tree(allow_private_cd: bool = False) -> None:
    """Enforce the strict zero-clutter 4-directory blueprint at the repository root.

    ``allow_private_cd=True`` is the explicit weave_private CI opt-in: it permits
    ONLY the exact blueprint private GPU CD files under tools/ci/, tests/gpu/ and
    the exact ``PRIVATE_CD_GPU_TESTS`` allowlist (no wildcard) while still rejecting
    every other stray file.  The default public mode rejects all of them.
    """
    for entry in sorted(ROOT.iterdir(), key=lambda p: p.name):
        name = entry.name
        if entry.is_dir():
            if name in ROOT_IGNORED_DIRS or name.endswith(".egg-info"):
                continue
            if name not in TOP_LEVEL_DIRS:
                fail(f"top-level directory outside 4-directory blueprint: {name}/")
        elif entry.is_file():
            # A git worktree uses a `.git` file pointing to the main repo; allow it.
            if name == ".git":
                continue
            if name not in TOP_LEVEL_FILES:
                fail(f"top-level file outside 4-directory blueprint: {name}")

    for rel in ("H20_RESULT.md", "CHANGELOG.md", "CONTRIBUTING.md",
                "build.sh", "develop.sh", "install.sh",
                "docs", "examples", "scripts", "ablation", "baselines", "data", "results",
                "weave_moe/legacy", "weave_moe/testing"):
        must_not_exist(rel)

    # tools/ holds CI gates only, flat under tools/ci/.
    tools_dir = ROOT / "tools"
    if tools_dir.is_dir():
        for entry in sorted(tools_dir.iterdir(), key=lambda p: p.name):
            if entry.name == "__pycache__":
                continue
            if entry.name != "ci" or not entry.is_dir():
                fail(f"file/directory directly under tools/ outside tools/ci/: {entry.name}")
        ci_dir = tools_dir / "ci"
        if ci_dir.is_dir():
            allowed_ci = TOOLS_CI_FILES | (PRIVATE_CD_TOOLS_CI if allow_private_cd else set())
            for entry in sorted(ci_dir.iterdir(), key=lambda p: p.name):
                if entry.name == "__pycache__":
                    continue
                if entry.is_file() and entry.name not in allowed_ci:
                    fail(f"unexpected file in tools/ci/: {entry.name}")
                elif entry.is_dir():
                    fail(f"unexpected directory in tools/ci/: {entry.name}")

    # tests/ keeps only the canonical unit tests, weave_test_doubles.py and fixtures/.
    tests_dir = ROOT / "tests"
    if tests_dir.is_dir():
        allowed_files = KEEP_TESTS | {"weave_test_doubles.py"}
        for entry in sorted(tests_dir.iterdir(), key=lambda p: p.name):
            if entry.name == "__pycache__":
                continue
            if entry.is_dir():
                if entry.name == "fixtures":
                    continue
                if allow_private_cd and entry.name == "gpu":
                    for g in sorted(entry.rglob("*")):
                        if g.is_dir():
                            if g.name != "__pycache__":
                                fail(f"unexpected directory in tests/gpu/: {g.name}/")
                        elif g.suffix != ".pyc" and g.name not in PRIVATE_CD_GPU_FILES:
                            fail(f"unexpected file in tests/gpu/: {g.name}")
                    continue
                fail(f"unexpected directory in tests/: {entry.name}/")
            elif entry.name not in allowed_files:
                if allow_private_cd and entry.name in PRIVATE_CD_GPU_TESTS:
                    continue
                fail(f"stray file in tests/: {entry.name}")
        # Recursive across tests/ and weave_moe/: injected fixtures such as
        # make_real_routes.py / run_turbo512_vs_rccl.py / bench_*.py / soak_*.py
        # must be rejected anywhere in those trees, not just top-level names.
        for tree_name in ("tests", "weave_moe"):
            tree = ROOT / tree_name
            if not tree.is_dir():
                continue
            for p in sorted(tree.rglob("*.py")):
                rel = p.relative_to(ROOT).as_posix()
                if p.name in FORBIDDEN_RESEARCH_NAMES:
                    fail(f"forbidden research script remains in {tree_name}/: {rel}")
                    continue
                for pattern in FORBIDDEN_RESEARCH_PATTERNS:
                    if p.match(pattern):
                        fail(f"legacy benchmark/research script remains in {tree_name}/: {rel}")
                        break


def check_layout(allow_private_cd: bool = False) -> None:
    check_blueprint_tree(allow_private_cd=allow_private_cd)
    # ---- vendor-first includes ----
    must_exist("weave_moe/include/nv/deep_gemm", "dir")
    for sub in ("common", "comm", "epilogue", "layout", "mma", "ptx", "scheduler", "impls"):
        must_exist(f"weave_moe/include/nv/deep_gemm/{sub}", "dir")
    must_exist("weave_moe/include/amd/common", "dir")
    must_exist("weave_moe/include/amd/gfx942", "dir")
    must_exist("weave_moe/include/amd/gfx942/ep8", "dir")
    must_exist("weave_moe/include/amd/gfx942/ep16", "dir")
    must_not_exist("weave_moe/include/deep_gemm")
    must_not_exist("weave_moe/mega/profiles")
    must_not_exist("weave_moe/mega/measured")
    must_not_exist("weave_moe/mega/measured.py")
    must_not_exist("weave_moe/mega/hwprobe")
    # NV tree must be strictly AMD-free and have no duplicate v1/v2 snapshots.
    nv_root = ROOT / "weave_moe" / "include" / "nv"
    if nv_root.is_dir():
        for p in nv_root.rglob("*"):
            rel = p.relative_to(ROOT).as_posix()
            if p.is_dir() and p.name in ("v2", "v2_inference", "v1"):
                fail(f"duplicate versioned NVIDIA header directory remains: {rel}")
            if p.is_file():
                if "amd" in p.name.lower() or "/amd/" in f"/{rel.lower()}/":
                    fail(f"AMD artifact found under include/nv: {rel}")
                try:
                    text = p.read_text(encoding="utf-8", errors="ignore")
                except OSError as exc:
                    fail(f"cannot read NV header {rel}: {exc}")
                    continue
                if "deep_gemm/v2" in text or "deep_gemm/impls/amd" in text:
                    fail(f"stale v2/AMD include reference in NV header: {rel}")

    # ---- csrc vendor layout ----
    must_exist("csrc/common/routing_cost_core.hpp", "file")
    must_exist("csrc/nv/python_api.cpp", "file")
    must_exist("csrc/nv/weave_moe.map", "file")
    for sub in ("apis", "compat", "indexing", "jit", "jit_kernels", "runtime", "utils"):
        must_exist(f"csrc/nv/{sub}", "dir")
    must_exist("csrc/amd/host_launcher.cpp", "file")
    must_exist("csrc/amd/ipc_driver.cpp", "file")
    must_not_exist("csrc/v2")
    must_not_exist("weave_moe/include/amd/gfx942/ep8/runtime/frozen_host_launcher.cpp")
    must_not_exist("weave_moe/include/amd/gfx942/ep8/support/ep8_ipc_driver.cpp")
    for rel in LEGACY_RESEARCH_SCRIPTS:
        must_not_exist(rel)

    total_nv = 0
    nv_gemm = ROOT / "weave_moe" / "include" / "nv"
    if nv_gemm.is_dir():
        total_nv = sum(1 for p in nv_gemm.rglob("*") if p.is_file())
    total_amd = 0
    amd_gemm = ROOT / "weave_moe" / "include" / "amd"
    if amd_gemm.is_dir():
        total_amd = sum(1 for p in amd_gemm.rglob("*") if p.is_file())
    if total_nv == 0:
        fail("no files under weave_moe/include/nv")
    if total_amd == 0:
        fail("no files under weave_moe/include/amd")


def check_costmodel() -> None:
    required = [
        "weave_moe/costmodel/__init__.py",
        "weave_moe/costmodel/hwprobe.py",
        "weave_moe/costmodel/gemmcurve.py",
        "weave_moe/costmodel/tiles.py",
        "weave_moe/costmodel/model.py",
        "weave_moe/costmodel/calibrate.py",
        "weave_moe/costmodel/selector.py",
        "weave_moe/costmodel/explain.py",
        "weave_moe/costmodel/profiles",
        "weave_moe/costmodel/hwprobe/mb.cu",
        "weave_moe/costmodel/hwprobe/mb.hip",
    ]
    for rel, kind in [(r, "dir" if r.endswith(("profiles", "hwprobe.py")) and r.endswith("profiles") else "file")
                      for r in required]:
        must_exist(rel, kind)
    for legacy in (
        "weave_moe/mega/sb_amd.py", "weave_moe/mega/sbmodel.py",
        "weave_moe/mega/sbtable.py", "weave_moe/mega/measured.py",
        "weave_moe/mega/costmodel.py", "weave_moe/mega/costmodel_calibrate.py",
        "weave_moe/mega/explain_op.py", "weave_moe/mega/recalibrate.py",
        "csrc/apis/routing_sb_amd.hpp", "csrc/nv/apis/routing_sb_amd.hpp",
        "csrc/nv/apis/routing_cost_core.hpp",
    ):
        must_not_exist(legacy)

    # Profiles directory must contain ONLY clean per-card JSONs.
    pdir = ROOT / "weave_moe" / "costmodel" / "profiles"
    if pdir.is_dir():
        for p in pdir.iterdir():
            if p.is_file() and p.suffix == ".json":
                if not p.name.startswith(("hw__", "gemm__", "hwmodel__")):
                    fail(f"legacy/non-clean profile in costmodel/profiles: {p.name}")
            elif p.is_dir():
                fail(f"unexpected directory in costmodel/profiles: {p.name}")

    # Header / tiles / model contracts.
    tiles = ROOT / "weave_moe" / "costmodel" / "tiles.py"
    model = ROOT / "weave_moe" / "costmodel" / "model.py"
    if tiles.is_file():
        ts = tiles.read_text(encoding="utf-8")
        for name in ("FixedBM", "Tiered5"):
            if f"class {name}" not in ts:
                fail(f"tiles.py missing TileKind plugin class {name}")
    if model.is_file():
        ms = model.read_text(encoding="utf-8")
        for sym in ("def eval_rank_timeline", "def pack_hw_table", "def select_hw_table_vec"):
            if sym not in ms:
                fail(f"model.py missing {sym}")
        # The unified four-step formula must not branch on card family.
        tree = ast.parse(ms)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "eval_rank_timeline":
                src = ast.get_source_segment(ms, node) or ""
                if re.search(r"\bfamily\s*(==|!=|in\b)", src) or "cdna3" in src or "blackwell" in src:
                    fail("eval_rank_timeline contains per-card family branching")

    # Pure C++17 core checks.
    core = ROOT / "csrc" / "common" / "routing_cost_core.hpp"
    if core.is_file():
        cs = core.read_text(encoding="utf-8")
        for forbidden in ("#include <cuda", "#include <hip", "#include <torch",
                          "#include <ATen", "#include <c10", "#include <pybind11"):
            if forbidden in cs:
                fail(f"routing_cost_core.hpp has forbidden dependency {forbidden}")
        for sym in ("select_variant_core", "select_hwmodel_core", "sb_rank_total",
                    "select_sb_amd_core", "weave_select_hw_terms", "weave_select_sb_terms"):
            if sym not in cs:
                fail(f"routing_cost_core.hpp missing core symbol {sym}")
    rf = ROOT / "csrc" / "nv" / "apis" / "routing_features.hpp"
    if rf.is_file():
        if "../../common/routing_cost_core.hpp" not in rf.read_text(encoding="utf-8"):
            fail("csrc/nv/apis/routing_features.hpp does not include ../../common/routing_cost_core.hpp")
    jit = ROOT / "csrc" / "nv" / "runtime" / "jit.hpp"
    if jit.is_file():
        js = jit.read_text(encoding="utf-8")
        if '"include" / "nv"' not in js and 'include/nv' not in js:
            fail("csrc/nv/runtime/jit.hpp does not add include/nv to the include path")

    # Knob documentation source paths must resolve to the refactored vendor-first tree.
    knobs = ROOT / "weave_moe" / "mega" / "knobs.py"
    if knobs.is_file():
        try:
            ktree = ast.parse(knobs.read_text(encoding="utf-8"))
        except SyntaxError as exc:
            fail(f"knobs.py failed to parse: {exc}")
        else:
            for node in ast.walk(ktree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    val = node.value
                    if val.startswith(("weave_moe/include/", "csrc/")) and not (ROOT / val).exists():
                        fail(f"knobs.py references missing source path: {val}")
                    if "weave_moe/include/deep_gemm" in val or "/v2_inference/" in val:
                        fail(f"knobs.py retains stale pre-refactor path: {val}")


def check_amd_backend() -> None:
    amd = ROOT / "weave_moe" / "backends" / "amd"
    must_exist("weave_moe/backends/amd/amd_co.py", "file")
    must_exist("weave_moe/backends/amd/runtime.py", "file")
    if amd.is_dir():
        for p in amd.rglob("*.py"):
            text = p.read_text(encoding="utf-8", errors="ignore")
            # The dependency must point bench_ep8.py -> ep8_runtime.py.  A prose
            # mention of that direction is fine; an import or a path literal is not.
            for ref in _bench_ep8_code_refs(text):
                fail(f"AMD backend references legacy bench_ep8.py ({ref}): {p.relative_to(ROOT)}")
            if "spec_from_file_location" in text and ".py" in text:
                fail(f"AMD backend dynamically loads a source script: {p.relative_to(ROOT)}")
        all_txt = "\n".join(p.read_text(encoding="utf-8", errors="ignore")
                            for p in amd.glob("*.py"))
        if "MODEL_SPECS" not in all_txt:
            fail("AMD backend does not define native MODEL_SPECS")
    # Ensure vendored bench script does not stay in the package include tree as a runtime dependency.
    for p in (ROOT / "weave_moe" / "backends" / "amd").glob("*.py"):
        if p.name == "bench_ep8.py":
            fail("bench_ep8.py must not exist under backends/amd")


def _denylist(extra_file: str = "") -> List[re.Pattern]:
    """Load private denylist literals from files/CI env; missing files fail closed.

    File sources (``--denylist-file``, ``WEAVE_GUARD_DENYLIST_FILE`` and
    ``WEAVE_GUARD_DENYLIST``) are always file paths regardless of suffix; inline
    literals belong exclusively in ``WEAVE_GUARD_DENYLIST_INLINE``.
    """
    import os
    raw: List[str] = []

    def load_file(path: str, source: str) -> None:
        p = Path(path)
        try:
            raw.extend(p.read_text(encoding="utf-8").splitlines())
        except OSError as exc:
            fail(f"denylist file from {source} is missing or unreadable: {path} ({exc})")

    path = extra_file or os.environ.get("WEAVE_GUARD_DENYLIST_FILE", "")
    if path:
        load_file(path, "--denylist-file" if extra_file else "WEAVE_GUARD_DENYLIST_FILE")
    legacy_path = os.environ.get("WEAVE_GUARD_DENYLIST", "")
    if legacy_path:
        load_file(legacy_path, "WEAVE_GUARD_DENYLIST")
    explicit_inline = os.environ.get("WEAVE_GUARD_DENYLIST_INLINE", "")
    if explicit_inline:
        for line in explicit_inline.splitlines():
            raw.extend(line.split(":"))
    pats = []
    for line in raw:
        term = line.strip()
        if term and not term.startswith("#"):
            pats.append(re.compile(re.escape(term), re.IGNORECASE))
    return pats


def check_sanitization(denylist_file: str = "") -> int:
    return _run_sanitization(_denylist(denylist_file), _tracked_files)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Weave clean-blueprint CI gate 1 guard")
    ap.add_argument("--check", action="store_true", help="run all checks (default)")
    ap.add_argument("--denylist-file", default="",
                    help="file of private identity literals to reject (kept outside the public repo)")
    ap.add_argument("--allow-private-cd", action="store_true",
                    help="allow ONLY the exact blueprint private GPU CD files (weave_private CI)")
    args = ap.parse_args(argv)
    ERRORS.clear()
    check_layout(allow_private_cd=args.allow_private_cd)
    check_costmodel()
    check_amd_backend()
    scanned = check_sanitization(args.denylist_file)
    check_includes()
    if ERRORS:
        print(f"guard: FAIL ({len(ERRORS)} issue(s))")
        for e in ERRORS:
            print(f"  - {e}")
        return 1
    print(f"guard: PASS (vendor-first layout, single V5 cost model, AMD decoupled, "
          f"sanitized {scanned} tracked text files, include closure ok)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
