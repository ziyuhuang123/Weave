"""Content-addressed AMD EP8 code-object registry.

This module is independent of torch and ROCm Python packages. GPU initialization
belongs to the caller that loads the returned code object.
"""
from __future__ import annotations

import hashlib
import importlib.util  # noqa: F401
import json
import os
import re  # noqa: F401
import shutil
import site  # noqa: F401
import subprocess
import sys
import sysconfig
import time
import uuid  # noqa: F401
from contextlib import contextmanager
from contextlib import suppress as suppress
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Tuple

if __package__:
    from . import _amd_co_build as _build_ops
    from . import _amd_co_discovery as _discovery
else:
    from weave_moe.backends.amd import _amd_co_build as _build_ops
    from weave_moe.backends.amd import _amd_co_discovery as _discovery

SCHEMA = _discovery.SCHEMA
SYMBOL = _discovery.SYMBOL
ABI = _discovery.ABI
EP8_COMPILE_ENV = _discovery.EP8_COMPILE_ENV
LEGACY_EP8_ENV = _discovery.LEGACY_EP8_ENV
TOOLCHAIN_ENV = _discovery.TOOLCHAIN_ENV
CONTROL_ENV = _discovery.CONTROL_ENV
PROFILER_LEVEL = _discovery.PROFILER_LEVEL
TH64 = _discovery.TH64
TH128 = _discovery.TH128
EXTRA_FLAGS = _discovery.EXTRA_FLAGS
ADVISORY = _discovery.ADVISORY
FIXED_FLAGS = _discovery.FIXED_FLAGS
FIXED_DEFINES = _discovery.FIXED_DEFINES
PROFILER_FLAGS = _discovery.PROFILER_FLAGS
_DEFINE_RE = _discovery._DEFINE_RE
_INCLUDE_RE = _discovery._INCLUDE_RE
_SHA256_RE = _discovery._SHA256_RE
_ArtifactShaMismatch = _discovery._ArtifactShaMismatch
cache_root = _discovery.cache_root
sha256_file = _discovery.sha256_file
normalize_ep8_env = _discovery.normalize_ep8_env
_absolute = _discovery._absolute
_atomic_json = _discovery._atomic_json
_candidate_site_dirs = _discovery._candidate_site_dirs
_find_py_site = _discovery._find_py_site
_find_aiter_site = _discovery._find_aiter_site
_find_pybind11_include = _discovery._find_pybind11_include
_find_rocm_tool = _discovery._find_rocm_tool


class AMDCoRegistry(_build_ops._AMDCoBuild):
    """Build, publish and resolve EP8 P.co artifacts without implicit builds."""

    def __init__(self, source_root: Optional[Path] = None,
                 cache_dir: Optional[Path] = None):
        module_root = Path(__file__).resolve().parents[3]
        self.source_root = _absolute(source_root or module_root)
        self.amd = self.source_root / "weave_moe" / "include" / "amd"
        self.ep8 = self.amd / "gfx942" / "ep8"
        default_cache = os.environ.get("WEAVE_AMD_CO_CACHE")
        self.cache_dir = _absolute(cache_dir or default_cache or
                                   (cache_root() / "weave_amd_co"))

    def _csrc_amd(self) -> Path:
        direct = self.source_root / "csrc" / "amd"
        if direct.is_dir():
            return direct
        return self.source_root / "weave_moe" / "csrc" / "amd"

    def _paths(self, env: Mapping[str, str]) -> Dict[str, Path]:
        py_site = _find_py_site()
        rocm = Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
        defaults = {
            "WEAVE_SNAP_DIR": self.amd / "common" / "third_party_overlay",
            "WEAVE_V3225_DIR": self.amd / "common" / "third_party_overlay",
            "WEAVE_AITER_SITE": _find_aiter_site(py_site),
            "WEAVE_PY_SITE": py_site,
            "WEAVE_CLANG": _find_rocm_tool(rocm, ("lib", "llvm", "bin", "clang"), "clang"),
            "WEAVE_LLD": _find_rocm_tool(rocm, ("lib", "llvm", "bin", "ld.lld"), "ld.lld"),
            "WEAVE_PY": Path(sys.executable),
            "WEAVE_HIPCC": _find_rocm_tool(rocm, ("bin", "hipcc"), "hipcc"),
        }
        result: Dict[str, Path] = {}
        for name, default in defaults.items():
            raw = env[name] if name in env else os.environ.get(name, "")
            result[name] = _absolute(raw, self.ep8) if raw else _absolute(default, self.ep8)
        return result

    def _include_dirs(self, paths: Mapping[str, Path]) -> List[Path]:
        site_dir = paths["WEAVE_AITER_SITE"]
        py_site = paths["WEAVE_PY_SITE"]
        snap = paths["WEAVE_SNAP_DIR"]
        rocm = Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
        pyb_inc = _find_pybind11_include(py_site)
        values = [
            self.ep8 / "include",
            self.amd / "common",
            self.amd / "gfx942",
            self.source_root / "weave_moe" / "include",
            self.source_root / "weave_moe" / "include" / "nv",
            snap / "overlay_gemm2",
            snap,
            paths["WEAVE_V3225_DIR"],
            site_dir / "3rdparty" / "ck_helper",
            site_dir / "3rdparty" / "composable_kernel" / "include",
            site_dir / "3rdparty" / "composable_kernel" / "library" / "include",
            site_dir / "csrc" / "include",
            site_dir / "csrc" / "ck_gemm_moe_2stages_codegen",
            site_dir / "csrc" / "include" / "torch",
            py_site / "pybind11" / "include",
            pyb_inc,
            py_site / "torch" / "include",
            py_site / "torch" / "include" / "torch" / "csrc" / "api" / "include",
            py_site / "torch" / "include" / "THH",
            _absolute(rocm / "include", self.ep8),
            _absolute(sysconfig.get_path("include"), self.ep8),
            _absolute(rocm / "include" / "hip", self.ep8),
        ]
        out: List[Path] = []
        for path in values:
            resolved = _absolute(path, self.ep8)
            if resolved not in out:
                out.append(resolved)
        return out

    def _build_environment(self, env: Mapping[str, str]) -> Dict[str, str]:
        # Ambient shell knobs must not leak into a content-addressed build.
        excluded = EP8_COMPILE_ENV | set(LEGACY_EP8_ENV) | TOOLCHAIN_ENV | CONTROL_ENV
        result = {key: value for key, value in os.environ.items() if key not in excluded}
        result.update(normalize_ep8_env(env))
        resolved_paths = self._paths(env)
        for name in TOOLCHAIN_ENV:
            value = env[name] if name in env else os.environ.get(name, "")
            result[name] = value if value else str(resolved_paths[name])
        if "WEAVE_PY_INC" not in result or not result["WEAVE_PY_INC"]:
            py_inc = sysconfig.get_path("include")
            if py_inc:
                result["WEAVE_PY_INC"] = str(_absolute(py_inc, self.ep8))
        return result

    def _bash(self) -> str:
        if os.name == "nt":
            git_bash = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git" / "bin" / "bash.exe"
            if git_bash.is_file():
                return str(git_bash)
        bash = shutil.which("bash")
        if not bash:
            raise RuntimeError("AMD EP8 artifact builds require bash for build_one.sh")
        return bash

    def _run(self, argv: List[str], *, env: Mapping[str, str], cwd: Path,
             timeout: int, log_path: Optional[Path] = None) -> subprocess.CompletedProcess[str]:
        try:
            process = subprocess.run(
                argv, cwd=str(cwd), env=dict(env), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                errors="replace", timeout=timeout,
            )
        except Exception as exc:
            if log_path is not None:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.write_text(f"failed to execute {argv!r}: {exc}\n", encoding="utf-8")
                raise RuntimeError(f"AMD EP8 command failed: {exc}; build log: {log_path}") from exc
            raise RuntimeError(f"AMD EP8 command failed: {exc}: {argv!r}") from exc
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(process.stdout or "", encoding="utf-8")
        return process

    def _build_argv(self) -> List[str]:
        return [self._bash(), str(self.ep8 / "build_one.sh"), "P",
                PROFILER_LEVEL, TH64, TH128, EXTRA_FLAGS, ADVISORY]

    def _source_sha256(self, paths: Mapping[str, Path]) -> Dict[str, str]:
        required = [
            self.ep8 / "build_one.sh",
            self.ep8 / "build_runtime.sh",
            self.ep8 / "megamoe_amd_ep8.hip",
            self._csrc_amd() / "host_launcher.cpp",
            self._csrc_amd() / "ipc_driver.cpp",
            self.amd / "tools" / "relax_amdgpu_inline_branches_v1.py",
            self.amd / "tools" / "audit_isa.py",
        ]
        files = {_absolute(path): path for path in required}
        missing = [str(path) for path in files.values() if not path.is_file()]
        if missing:
            raise RuntimeError("missing required AMD EP8 build sources: " + ", ".join(missing))

        include_dirs = self._include_dirs(paths)
        # Only share lookups within this scan. A new key (including the
        # post-build check) must see added headers and working-tree edits.
        candidates: Dict[Path, Optional[Path]] = {}
        shared: Dict[str, Optional[Path]] = {}

        def probe(path: Path) -> Optional[Path]:
            if path not in candidates:
                candidates[path] = _absolute(path) if path.is_file() else None
            return candidates[path]

        def resolve_include(parent: Path, include: str) -> Optional[Path]:
            # The source-local directory has priority even for a spelling
            # already found (or missed) on the shared include path.
            local = probe(parent / include)
            if local is not None:
                return local
            if include not in shared:
                for directory in include_dirs:
                    path = probe(directory / include)
                    if path is not None:
                        shared[include] = path
                        break
                else:
                    shared[include] = None
            return shared[include]

        pending = [self.ep8 / "megamoe_amd_ep8.hip"]
        while pending:
            source = pending.pop()
            try:
                text = source.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                raise RuntimeError(f"cannot read AMD EP8 source {source}: {exc}") from exc
            for include in _INCLUDE_RE.findall(text):
                resolved = resolve_include(source.parent, include)
                if resolved is not None and resolved not in files:
                    files[resolved] = resolved
                    pending.append(resolved)

        # Hash working-tree bytes so explicit builds capture uncommitted edits.
        return {str(path): sha256_file(path) for path in sorted(files, key=lambda item: str(item))}

    @staticmethod
    def _merge_defines(dry_run: List[str], canonical_env: Mapping[str, str]) -> List[str]:
        result = list(dry_run)
        # Fixed definitions include value-less switches such as -DKITTENS_CDNA3.
        present = {item[2:].partition("=")[0] for item in result}
        dynamic = [f"-DWEAVE_PARALLEL_ROUTE_PLAN={canonical_env.get('WEAVE_PARALLEL_ROUTE_PLAN', '1')}"]
        for item in dynamic + FIXED_DEFINES:
            name = item[2:].partition("=")[0]
            if name not in present:
                result.append(item)
                present.add(name)
        return result

    def _key_material(self, model: str, env: Mapping[str, str]) -> Dict[str, object]:
        if not isinstance(model, str) or not model:
            raise ValueError("AMD EP8 artifact model must be a non-empty string")
        canonical = normalize_ep8_env(env)
        paths = self._paths(env)
        build_env = self._build_environment(env)
        dry_defines = self._dry_run_defines(build_env)
        source_sha256 = self._source_sha256(paths)
        toolchain = self._toolchain_info(paths)
        build = {
            "fixed_flags": list(FIXED_FLAGS),
            "extra_flags": EXTRA_FLAGS,
            "profiler_flags": dict(PROFILER_FLAGS),
            "th64": TH64,
            "th128": TH128,
            "advisory": ADVISORY,
            "include_dirs": [str(path) for path in self._include_dirs(paths)],
        }
        return {
            "schema": SCHEMA,
            "model": model,
            "env": canonical,
            "defines": self._merge_defines(dry_defines, canonical),
            "build": build,
            "symbol": SYMBOL,
            "abi": ABI,
            "source_sha256": source_sha256,
            "toolchain": toolchain,
        }

    @staticmethod
    def _cache_key(material: Mapping[str, object]) -> str:
        encoded = json.dumps(material, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @contextmanager
    def _lock(self, key: str) -> Iterator[None]:
        lock_path = self.cache_dir / "locks" / f"{key}.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+b") as stream:
            if os.name == "nt":
                import msvcrt
                stream.seek(0, os.SEEK_END)
                if stream.tell() == 0:
                    stream.write(b"\0")
                    stream.flush()
                while True:
                    try:
                        stream.seek(0)
                        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        time.sleep(0.05)
                try:
                    yield
                finally:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _validate_artifact(artifact: object) -> Dict[str, object]:
        if not isinstance(artifact, dict):
            raise RuntimeError("AMD EP8 artifact entry must be a JSON object")
        result: Dict[str, object] = dict(artifact)
        if result.get("schema") != SCHEMA:
            raise RuntimeError(f"unsupported AMD EP8 artifact schema: {result.get('schema')!r}")
        if result.get("abi") != ABI:
            raise RuntimeError(f"AMD EP8 artifact ABI mismatch: expected {ABI}, got {result.get('abi')!r}")
        if result.get("symbol") != SYMBOL:
            raise RuntimeError(f"AMD EP8 artifact symbol mismatch: {result.get('symbol')!r}")
        co_value = result.get("co")
        if not isinstance(co_value, str) or not co_value:
            raise RuntimeError("AMD EP8 artifact has no co path")
        co = Path(co_value).expanduser()
        if not co.is_absolute():
            raise RuntimeError(f"AMD EP8 artifact co path must be absolute: {co_value!r}")
        co = co.resolve(strict=False)
        expected_sha = result.get("co_sha256")
        if not isinstance(expected_sha, str) or not _SHA256_RE.fullmatch(expected_sha):
            raise RuntimeError("AMD EP8 artifact has an invalid co_sha256")
        if not co.is_file():
            raise RuntimeError(f"AMD EP8 code object is missing: {co}")
        actual_sha = sha256_file(co)
        if actual_sha != expected_sha:
            raise _ArtifactShaMismatch(
                f"AMD EP8 code object SHA256 mismatch at {co}: "
                f"manifest={expected_sha}, actual={actual_sha}"
            )
        result["co"] = str(co)
        return result

    def _read_cache(self, key: str, material: Mapping[str, object],
                    missing_ok: bool) -> Optional[Dict[str, object]]:
        directory = self.cache_dir / key
        manifest = directory / "artifact.json"
        if not manifest.is_file():
            if missing_ok and not directory.exists():
                return None
            raise RuntimeError(f"incomplete AMD EP8 cache entry (missing {manifest})")
        try:
            with manifest.open("r", encoding="utf-8") as stream:
                artifact = json.load(stream)
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"cannot read AMD EP8 artifact manifest {manifest}: {exc}") from exc
        artifact = self._validate_artifact(artifact)
        if artifact.get("cache_key") != key:
            raise RuntimeError(f"AMD EP8 cache key mismatch in {manifest}")
        stored_material = {name: artifact.get(name) for name in material}
        if stored_material != dict(material):
            raise RuntimeError(f"AMD EP8 cache fingerprint mismatch in {manifest}")
        expected_co = (directory / "P.co").resolve(strict=False)
        if Path(str(artifact["co"])).resolve(strict=False) != expected_co:
            raise RuntimeError(f"AMD EP8 cache co path escapes its content-key directory: {artifact['co']}")
        return artifact

    @staticmethod
    def _prebuild_error(model: str, key: str) -> RuntimeError:
        return RuntimeError(
            f"AMD EP8 artifact for model {model!r} is not published (cache key {key}); "
            "run explicit prebuild/calibrate with AMDCoRegistry.ensure() first"
        )

    def resolve_manual(self, model: str, env: Mapping[str, str]) -> Dict[str, object]:
        """Resolve the current fingerprint from published cache; never compile."""
        material = self._key_material(model, env)
        key = self._cache_key(material)
        artifact = self._read_cache(key, material, missing_ok=True)
        if artifact is None:
            raise self._prebuild_error(model, key)
        return artifact

    def resolve_profile(self, profile_path: str | Path, variant: str) -> Dict[str, object]:
        """Read method.amd_artifacts[variant] and validate it; never compile."""
        path = _absolute(profile_path)
        try:
            with path.open("r", encoding="utf-8") as stream:
                profile = json.load(stream)
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"cannot read AMD EP8 op profile {path}: {exc}") from exc
        try:
            artifacts = profile["method"]["amd_artifacts"]
        except (KeyError, TypeError) as exc:
            raise RuntimeError(f"AMD EP8 op profile {path} has no method.amd_artifacts") from exc
        if not isinstance(artifacts, dict) or variant not in artifacts:
            raise RuntimeError(f"AMD EP8 op profile {path} has no artifact variant {variant!r}")
        return self._validate_artifact(artifacts[variant])

    def ensure_runtime_libs(self, env: Optional[Mapping[str, str]] = None) -> Tuple[Path, Path]:
        """Locate or build frozen_host_launcher.so and libep8_ipc_driver.so.

        Wheels do not ship prebuilt ROCm libraries; build them once in the user cache.
        """
        env_map: Mapping[str, str] = env or {}
        explicit_launcher = env_map.get("WEAVE_EP8_LAUNCHER") or os.environ.get("WEAVE_EP8_LAUNCHER", "")
        explicit_ipc = env_map.get("WEAVE_EP8_IPC_LIB") or os.environ.get("WEAVE_EP8_IPC_LIB", "")
        if explicit_launcher and explicit_ipc:
            launcher, ipc_lib = Path(explicit_launcher), Path(explicit_ipc)
            for path, label in ((launcher, "launcher"), (ipc_lib, "IPC driver")):
                if not path.is_file():
                    raise FileNotFoundError(
                        f"gfx942 EP8 {label} not found: {path}; run bash {self.ep8 / 'build_runtime.sh'}"
                    )
            return launcher.resolve(), ipc_lib.resolve()

        cached_launcher, cached_ipc = self._cached_runtime_libs(env_map)
        launcher = Path(explicit_launcher) if explicit_launcher else cached_launcher
        ipc_lib = Path(explicit_ipc) if explicit_ipc else cached_ipc
        for path, label in ((launcher, "launcher"), (ipc_lib, "IPC driver")):
            if not path.is_file():
                raise FileNotFoundError(
                    f"gfx942 EP8 {label} not found: {path}; run bash {self.ep8 / 'build_runtime.sh'}"
                )
        return launcher.resolve(), ipc_lib.resolve()
