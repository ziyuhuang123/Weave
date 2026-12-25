"""Discovery, environment normalization, and hashing for AMD code objects."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import site
import sys
import sysconfig
import uuid
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

SCHEMA = "amd-ep8-co/v1"
SYMBOL = "v1864_ov1_runtime_roles"
ABI = "ep8-800B-v1"

# Only variables that build_one.sh actually consumes as EP8 compile knobs are
# admitted.  In particular, cost-model/runtime selection variables and internal
# DG_/V_ macro spellings are not silently promoted to public build knobs.
EP8_COMPILE_ENV = frozenset({
    "WEAVE_ABLATION_PRESET",
    "WEAVE_SCATTER_OWNER",
    "WEAVE_SCATTER_MODE",
    "WEAVE_ADAPT_BM",
    "WEAVE_DEDUP_MODE",
    "WEAVE_DUALGROUP_MIN_TOKENS",
    "WEAVE_AMD_8WAVE_MIN_TOK",
    "WEAVE_CU_WAVE_SPLIT",
    "WEAVE_SCATTER_ACTIVE_SMS",
    "WEAVE_DISPATCH_ACTIVE_SMS",
    "WEAVE_GEMM1_CONFIG",
    "WEAVE_GEMM2_CONFIG",
    "WEAVE_V_HEAD",
    "WEAVE_PRECISION_MODE",
    "WEAVE_LOCALITY_DOMAINS",
    "WEAVE_SM0_STREAM_SCHED",
    "WEAVE_L2_KBLOCK_DEP",
    "WEAVE_RING_BLOCKS",
    "WEAVE_EARLY_STREAM_REDUCE",
    "WEAVE_LOCAL_SCATTER_DEDUP",
    "WEAVE_SCATTER_STAGING",
    "WEAVE_DISPATCH_WARPS",
    "WEAVE_SCATTER_WARPS",
    "WEAVE_READY_GROUP_SIZE",
    "WEAVE_REG_PULL_BYTES",
    "WEAVE_COMBINE_SYNC_CHUNK",
    "WEAVE_REDUCE_WARPS",
    "WEAVE_OVERLAP_PIPELINE",
    "WEAVE_ALL_WAVE_COMBINE",
    "WEAVE_BN2_MODE",
    "WEAVE_S2_NGROUP_MODE",
    "WEAVE_PARALLEL_ROUTE_PLAN",
})
LEGACY_EP8_ENV = {
    "WEAVE_BLOCK_M_L1": "WEAVE_GEMM1_CONFIG",
    "WEAVE_BLOCK_M_L2": "WEAVE_GEMM2_CONFIG",
}
TOOLCHAIN_ENV = frozenset({
    "WEAVE_SNAP_DIR", "WEAVE_V3225_DIR", "WEAVE_AITER_SITE", "WEAVE_PY_SITE",
    "WEAVE_CLANG", "WEAVE_LLD", "WEAVE_PY", "WEAVE_HIPCC",
})
CONTROL_ENV = frozenset({
    "WEAVE_DRY_RUN", "WEAVE_BUILD_DIR", "WEAVE_AMD_CO_CACHE", "WEAVE_SKIP_RUNTIME_BUILD",
})


def cache_root() -> Path:
    """Base directory for weave's AMD caches.

    Explicit per-purpose env vars win over this; the default follows the XDG base-directory
    spec (``~/.cache/weave_moe``) rather than a dotdir in HOME, matching the JIT cache root.
    """
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    return (Path(xdg) if xdg else Path.home() / ".cache") / "weave_moe"


PROFILER_LEVEL = "0"
TH64 = "16"
TH128 = "96"
EXTRA_FLAGS = ""
ADVISORY = "0"

# Fixed flags other than -D definitions.  build_one.sh itself is source-hashed,
# so any change to the assemble/link pipeline also changes the cache key.
FIXED_FLAGS = [
    "-x", "hip", "--offload-arch=gfx942", "--cuda-device-only", "-O3", "-S",
    "-std=c++20",
    "-mllvm", "-amdgpu-opt-vgpr-liverange=true",
    "-mllvm", "-sink-insts-to-avoid-spills=true",
    "-w", "-fno-offload-uniform-block", "-fgpu-flush-denormals-to-zero",
    "-mllvm", "-amdgpu-early-inline-all=true",
    "-mllvm", "-amdgpu-function-calls=false",
]
FIXED_DEFINES = [
    "-DKITTENS_CDNA3",
    "-DV1098_FORCE_M=0",
    "-DFI_LEVEL=0",
    "-DFI_TIMER=0",
    "-DFI_GRAN=0",
    "-DWEAVE_PAR_RP=1",
    "-DWEAVE_CK_G2_LDS_ONLY=0",
    "-DWEAVE_TILE_TRACE_ONLY=1",
    "-DWEAVE_ADAPTIVE_POST_TIMEOUT=1",
    "-DWEAVE_S16_PLAN_CAP=0",
    "-DWEAVE_S16_STATIC_DISPATCH=0",
    "-DWEAVE_OPT_RELAXED_SPIN=1",
    "-DWEAVE_OPT_LOCAL_SCOPE=1",
    "-DWEAVE_CO_PROFILE=0",
    "-DWEAVE_TH_BM64=16u",
    "-DWEAVE_TH_BM128=96u",
]
PROFILER_FLAGS = {
    "PROF": "0",
    "FI_LEVEL": "0",
    "WEAVE_CO_PROFILE": "0",
    "WEAVE_PROFILER_LEVEL": "0",
}

_DEFINE_RE = re.compile(r"^-D([A-Za-z_][A-Za-z0-9_]*)=([^\s]*)$")
_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class _ArtifactShaMismatch(RuntimeError):
    pass


def sha256_file(path: os.PathLike[str] | str) -> str:
    """Return the SHA256 of a file's exact bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_ep8_env(env: Optional[Mapping[str, str]]) -> Dict[str, str]:
    """Return a sorted, canonical EP8 compile-knob mapping.

    Legacy block-M aliases are accepted, but only WEAVE_GEMM{1,2}_CONFIG are
    emitted.  Supplying both spellings with different non-empty values fails
    closed.  Unknown/non-compile settings are intentionally filtered out;
    toolchain paths are fingerprinted separately by AMDCoRegistry.
    """
    if env is None:
        return {}
    if not isinstance(env, Mapping):
        raise TypeError("EP8 environment must be a mapping of strings to strings")
    result: Dict[str, str] = {}
    origins: Dict[str, str] = {}
    for name, value in env.items():
        if not isinstance(name, str) or not isinstance(value, str):
            raise TypeError("EP8 environment keys and values must be strings")
        canonical = LEGACY_EP8_ENV.get(name, name)
        if canonical not in EP8_COMPILE_ENV:
            continue
        # Empty and unset have the same meaning throughout build_one.sh.
        if value == "":
            continue
        # Unquoted shell expansion in build_one.sh must never turn one public
        # value into additional compiler arguments.
        if any(char.isspace() for char in value):
            raise ValueError(f"{name} contains whitespace; refusing ambiguous EP8 build flags")
        if canonical in result and result[canonical] != value:
            previous = origins[canonical]
            raise ValueError(
                f"conflicting EP8 settings: {previous}={result[canonical]!r} "
                f"and {name}={value!r}"
            )
        result[canonical] = value
        origins[canonical] = name
    return dict(sorted(result.items()))


def _absolute(path: os.PathLike[str] | str, base: Optional[Path] = None) -> Path:
    value = Path(path).expanduser()
    if not value.is_absolute():
        value = (base or Path.cwd()) / value
    return value.resolve(strict=False)


def _atomic_json(path: Path, document: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid():x}.{uuid.uuid4().hex[:12]}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(document, stream, ensure_ascii=False, indent=2,
                      sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _candidate_site_dirs() -> List[Path]:
    """Ordered candidate Python site-packages directories without importing torch."""
    candidates: List[Path] = []

    def _add(p: Optional[os.PathLike[str] | str]) -> None:
        if not p:
            return
        path = Path(p)
        if path not in candidates:
            candidates.append(path)

    for pkg in ("torch", "pybind11"):
        try:
            spec = importlib.util.find_spec(pkg)
        except Exception:
            spec = None
        if spec is None:
            continue
        if spec.origin:
            _add(Path(spec.origin).resolve().parent.parent)
        if spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                _add(Path(loc).resolve().parent)

    try:
        for p in site.getsitepackages():
            _add(p)
    except Exception:
        pass
    try:
        _add(site.getusersitepackages())
    except Exception:
        pass
    for key in ("purelib", "platlib"):
        try:
            _add(sysconfig.get_paths().get(key))
        except Exception:
            pass
    for entry in sys.path:
        if entry:
            _add(entry)
    return candidates


def _find_py_site() -> Path:
    cands = _candidate_site_dirs()
    for base in cands:
        if (base / "torch" / "include").is_dir():
            return base
    for base in cands:
        if (base / "torch").is_dir():
            return base
    return Path(sysconfig.get_paths()["purelib"])


def _find_aiter_site(py_site: Path) -> Path:
    for base in _candidate_site_dirs():
        cand = base / "aiter_meta"
        if cand.is_dir():
            return cand
    return py_site / "aiter_meta"


def _find_pybind11_include(py_site: Path) -> Path:
    for base in _candidate_site_dirs():
        cand = base / "pybind11" / "include"
        if cand.is_dir():
            return cand
    return py_site / "pybind11" / "include"


def _find_rocm_tool(rocm: Path, rel: Tuple[str, ...], fallback_exe: str) -> Path:
    cand = rocm.joinpath(*rel)
    if cand.is_file():
        return cand
    found = shutil.which(fallback_exe)
    if found:
        return Path(found)
    return cand
