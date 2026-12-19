"""Content-addressed AMD EP8 code-object registry.

This module is deliberately independent of torch and ROCm Python packages.  The
only subprocesses it uses are ``build_one.sh`` and CPU toolchain version probes;
GPU initialisation belongs to the caller that loads the returned code object.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import site
import subprocess
import sys
import sysconfig
import time
import uuid
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Tuple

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
CONTROL_ENV = frozenset({"WEAVE_DRY_RUN", "WEAVE_BUILD_DIR", "WEAVE_AMD_CO_CACHE"})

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


class AMDCoRegistry:
    """Build, publish and resolve EP8 P.co artifacts without implicit builds."""

    def __init__(self, source_root: Optional[Path] = None,
                 cache_dir: Optional[Path] = None):
        module_root = Path(__file__).resolve().parents[2]
        self.source_root = _absolute(source_root or module_root)
        self.amd = self.source_root / "weave_moe" / "include" / "deep_gemm" / "impls" / "amd"
        self.ep8 = self.amd / "ep8"
        default_cache = os.environ.get("WEAVE_AMD_CO_CACHE")
        self.cache_dir = _absolute(cache_dir or default_cache or
                                   (Path.home() / ".weave_moe" / "weave_amd_co"))

    # ------------------------------------------------------------------ env/build
    def _paths(self, env: Mapping[str, str]) -> Dict[str, Path]:
        py_site = _find_py_site()
        rocm = Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
        defaults = {
            "WEAVE_SNAP_DIR": self.amd / "third_party_overlay",
            "WEAVE_V3225_DIR": self.amd / "third_party_overlay",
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
            self.amd / "include",
            self.source_root / "weave_moe" / "include",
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
        # The explicit mapping is the complete knob configuration.  Ambient
        # shell knobs must not leak into a supposedly content-addressed build.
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

    def _dry_run_defines(self, build_env: Mapping[str, str]) -> List[str]:
        env = dict(build_env)
        env["WEAVE_DRY_RUN"] = "1"
        env.pop("WEAVE_BUILD_DIR", None)
        process = self._run(self._build_argv(), env=env, cwd=self.ep8, timeout=120)
        if process.returncode != 0:
            detail = (process.stdout or "")[-4000:]
            raise RuntimeError(f"AMD EP8 build_one.sh dry-run failed (rc={process.returncode}): {detail}")
        defines: List[str] = []
        seen = set()
        for raw_line in (process.stdout or "").splitlines():
            line = raw_line.strip()
            if not line.startswith("-D"):
                continue
            match = _DEFINE_RE.fullmatch(line)
            if match is None:
                raise RuntimeError(f"malformed EP8 dry-run define: {line!r}")
            if match.group(1) in seen:
                raise RuntimeError(f"duplicate EP8 dry-run define: {match.group(1)}")
            seen.add(match.group(1))
            defines.append(line)
        if not any(line.startswith("-DWEAVE_BLOCK_M_L1=") for line in defines) or \
                not any(line.startswith("-DWEAVE_BLOCK_M_L2=") for line in defines):
            raise RuntimeError("EP8 dry-run did not report both GEMM block-M definitions")
        return defines

    def _toolchain_info(self, paths: Mapping[str, Path]) -> Dict[str, object]:
        hipcc = paths["WEAVE_HIPCC"]
        if not hipcc.is_file():
            discovered = shutil.which("hipcc")
            if discovered:
                hipcc = _absolute(discovered, self.ep8)
        commands = {
            "clang": [str(paths["WEAVE_CLANG"]), "--version"],
            "lld": [str(paths["WEAVE_LLD"]), "-flavor", "gnu", "--version"],
            "hipcc": [str(hipcc), "--version"],
            "python": [str(paths["WEAVE_PY"]), "-c",
                       "import sys; print(sys.version); print(sys.executable)"],
        }
        result: Dict[str, object] = {}
        for name, argv in commands.items():
            process = self._run(argv, env=dict(os.environ), cwd=self.ep8, timeout=60)
            output = (process.stdout or "").strip()
            if process.returncode != 0 or not output:
                raise RuntimeError(
                    f"AMD EP8 toolchain probe failed for {name} (rc={process.returncode}): {output[-2000:]}"
                )
            result[name] = {"path": argv[0], "version": output}
        result["paths"] = {name: str(path) for name, path in sorted(paths.items())}
        return result

    # -------------------------------------------------------------- source digest
    def _source_sha256(self, paths: Mapping[str, Path]) -> Dict[str, str]:
        required = [
            self.ep8 / "build_one.sh",
            self.ep8 / "build_runtime.sh",
            self.ep8 / "megamoe_amd_ep8.hip",
            self.ep8 / "runtime" / "frozen_host_launcher.cpp",
            self.ep8 / "support" / "ep8_ipc_driver.cpp",
            self.amd / "tools" / "relax_amdgpu_inline_branches_v1.py",
            self.amd / "tools" / "audit_isa.py",
        ]
        files = {_absolute(path): path for path in required}
        missing = [str(path) for path in files.values() if not path.is_file()]
        if missing:
            raise RuntimeError("missing required AMD EP8 build sources: " + ", ".join(missing))

        include_dirs = self._include_dirs(paths)
        pending = [self.ep8 / "megamoe_amd_ep8.hip"]
        while pending:
            source = pending.pop()
            try:
                text = source.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                raise RuntimeError(f"cannot read AMD EP8 source {source}: {exc}") from exc
            for include in _INCLUDE_RE.findall(text):
                candidates = [source.parent / include]
                candidates.extend(directory / include for directory in include_dirs)
                resolved = next((_absolute(candidate) for candidate in candidates if candidate.is_file()), None)
                if resolved is not None and resolved not in files:
                    files[resolved] = resolved
                    pending.append(resolved)

        # Hash live working-tree bytes, never a git revision: uncommitted source
        # edits are exactly what explicit prebuild/calibrate is meant to capture.
        return {str(path): sha256_file(path) for path in sorted(files, key=lambda item: str(item))}

    @staticmethod
    def _merge_defines(dry_run: List[str], canonical_env: Mapping[str, str]) -> List[str]:
        result = list(dry_run)
        # Dry-run definitions always carry '=value'; fixed definitions also
        # include value-less switches such as -DKITTENS_CDNA3.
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

    # --------------------------------------------------------------------- locking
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

    # -------------------------------------------------------------------- resolve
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

    # ----------------------------------------------------------------------- build
    def ensure_runtime_libs(self, env: Optional[Mapping[str, str]] = None) -> Tuple[Path, Path]:
        """Locate or build frozen_host_launcher.so and libep8_ipc_driver.so.

        Installed wheels/sdists do not ship prebuilt ROCm .so binaries inside
        site-packages; build them once into the content-addressed user cache.
        """
        env_map: Mapping[str, str] = env or {}
        explicit_launcher = env_map.get("WEAVE_EP8_LAUNCHER") or os.environ.get("WEAVE_EP8_LAUNCHER", "")
        explicit_ipc = env_map.get("WEAVE_EP8_IPC_LIB") or os.environ.get("WEAVE_EP8_IPC_LIB", "")
        if explicit_launcher or explicit_ipc:
            launcher = Path(explicit_launcher) if explicit_launcher else (self.ep8 / "runtime" / "frozen_host_launcher.so")
            ipc_lib = Path(explicit_ipc) if explicit_ipc else (self.ep8 / "support" / "libep8_ipc_driver.so")
            for path, label in ((launcher, "launcher"), (ipc_lib, "IPC driver")):
                if not path.is_file():
                    raise FileNotFoundError(
                        f"gfx942 EP8 {label} not found: {path}; run bash {self.ep8 / 'build_runtime.sh'}"
                    )
            return launcher.resolve(), ipc_lib.resolve()

        in_tree_launcher = self.ep8 / "runtime" / "frozen_host_launcher.so"
        in_tree_ipc = self.ep8 / "support" / "libep8_ipc_driver.so"
        if in_tree_launcher.is_file() and in_tree_ipc.is_file():
            return in_tree_launcher.resolve(), in_tree_ipc.resolve()

        paths = self._paths(env_map)
        hipcc = paths["WEAVE_HIPCC"]
        if not hipcc.is_file():
            discovered = shutil.which("hipcc")
            if discovered:
                hipcc = _absolute(discovered, self.ep8)
        ver_proc = self._run([str(hipcc), "--version"], env=dict(os.environ), cwd=self.ep8, timeout=60)
        if ver_proc.returncode != 0 or not (ver_proc.stdout or "").strip():
            raise RuntimeError(
                f"AMD EP8 runtime build requires hipcc (probe rc={ver_proc.returncode}): "
                f"{(ver_proc.stdout or '')[-1000:]}"
            )
        sources = (
            self.ep8 / "build_runtime.sh",
            self.ep8 / "runtime" / "frozen_host_launcher.cpp",
            self.ep8 / "support" / "ep8_ipc_driver.cpp",
        )
        missing = [str(p) for p in sources if not p.is_file()]
        if missing:
            raise FileNotFoundError("missing AMD EP8 runtime sources: " + ", ".join(missing))
        rt_material = {
            "hipcc": str(hipcc),
            "hipcc_version": (ver_proc.stdout or "").strip(),
            "sources": {p.name: sha256_file(p) for p in sources},
        }
        rt_key = self._cache_key(rt_material)[:32]
        out_dir = self.cache_dir / "runtime" / rt_key
        launcher = out_dir / "runtime" / "frozen_host_launcher.so"
        ipc_lib = out_dir / "support" / "libep8_ipc_driver.so"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with self._lock(f"runtime_{rt_key}"):
            if not (launcher.is_file() and ipc_lib.is_file()):
                build_env = dict(os.environ)
                build_env["WEAVE_HIPCC"] = str(hipcc)
                log_path = out_dir / "build_runtime.log"
                proc = self._run(
                    [self._bash(), str(self.ep8 / "build_runtime.sh"), str(out_dir)],
                    env=build_env,
                    cwd=self.ep8,
                    timeout=300,
                    log_path=log_path,
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"AMD EP8 build_runtime.sh failed (rc={proc.returncode}); log: {log_path}\n"
                        f"{(proc.stdout or '')[-2000:]}"
                    )
                if not (launcher.is_file() and ipc_lib.is_file()):
                    raise RuntimeError(
                        f"AMD EP8 build_runtime.sh did not produce runtime libs under {out_dir}; log: {log_path}"
                    )
        return launcher.resolve(), ipc_lib.resolve()

    @staticmethod
    def _discard_failed_build(work: Path, logs: Path) -> None:
        """Drop a failed build's objects but keep the log its error message cites."""
        keep = {logs, *logs.parents}
        for path in sorted(work.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            if path in keep or logs in path.parents:
                continue
            with suppress(OSError):
                if path.is_dir() and not path.is_symlink():
                    path.rmdir()
                else:
                    path.unlink(missing_ok=True)

    def _build(self, object_root: Path, build_env: Mapping[str, str], logs: Path) -> Tuple[Path, Path]:
        output = object_root / "P"
        log_path = logs / "build_one.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(build_env)
        env["WEAVE_DRY_RUN"] = "0"
        env["WEAVE_BUILD_DIR"] = str(object_root)
        process = self._run(self._build_argv(), env=env, cwd=self.ep8,
                            timeout=3600, log_path=log_path)
        if process.returncode != 0:
            raise RuntimeError(
                f"AMD EP8 build_one.sh failed (rc={process.returncode}); build log: {log_path}"
            )
        return output, log_path

    def ensure(self, model: str, env: Mapping[str, str], name: str = "") -> Dict[str, object]:
        """Return a validated artifact, explicitly building it only on a miss."""
        material = self._key_material(model, env)
        key = self._cache_key(material)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with self._lock(key):
            try:
                cached = self._read_cache(key, material, missing_ok=True)
            except _ArtifactShaMismatch:
                cached = None
            if cached is not None:
                if cached.get("name") != name:
                    cached = dict(cached)
                    cached["name"] = name
                return cached

            work = self.cache_dir / "work" / f"{key[:16]}.{os.getpid():x}.{uuid.uuid4().hex[:12]}"
            object_root = work / "objects"
            object_root.mkdir(parents=True, exist_ok=False)
            logs = object_root / "P" / "logs"
            try:
                output, log_path = self._build(object_root, self._build_environment(env), logs)
                staged_co = output / "P.co"
                staged_audit = output / "logs" / "isa_audit.json"
                if not staged_co.is_file() or not staged_audit.is_file():
                    raise RuntimeError(
                        f"AMD EP8 build did not produce P.co and logs/isa_audit.json; build log: {log_path}"
                    )
                try:
                    with staged_audit.open("r", encoding="utf-8") as stream:
                        audit = json.load(stream)
                except (OSError, json.JSONDecodeError) as exc:
                    raise RuntimeError(f"invalid AMD EP8 ISA audit {staged_audit}: {exc}; build log: {log_path}") from exc
                if audit.get("passed") is not True:
                    raise RuntimeError(f"AMD EP8 ISA audit did not pass: {staged_audit}; build log: {log_path}")

                # Do not publish a binary under a stale key if a live source changed
                # while clang was running.
                if self._source_sha256(self._paths(env)) != material["source_sha256"]:
                    raise RuntimeError(f"AMD EP8 sources changed during build; build log: {log_path}")
                co_sha256 = sha256_file(staged_co)
                final = self.cache_dir / key
                artifact: Dict[str, object] = dict(material)
                artifact.update({
                    "name": name,
                    "cache_key": key,
                    "co": str((final / "P.co").resolve(strict=False)),
                    "co_sha256": co_sha256,
                    "isa_audit": str((final / "logs" / "isa_audit.json").resolve(strict=False)),
                    "build_log": str((final / "logs" / "build_one.log").resolve(strict=False)),
                })
                _atomic_json(output / "artifact.json", artifact)
                stale = None
                if final.exists():
                    stale = (self.cache_dir / "invalid" /
                             f"{key}.{os.getpid():x}.{uuid.uuid4().hex[:12]}")
                    stale.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(final, stale)
                try:
                    os.replace(output, final)
                except OSError as exc:
                    if stale is not None and not final.exists():
                        os.replace(stale, final)
                    raise RuntimeError(f"cannot atomically publish AMD EP8 artifact {final}: {exc}; build log: {log_path}") from exc
                published = self._read_cache(key, material, missing_ok=False)
                assert published is not None
                shutil.rmtree(work, ignore_errors=True)
                return published
            except BaseException:
                # Every failure path used to leave the whole object tree behind under
                # a fresh uuid, so retries grew the user's cache without bound.
                self._discard_failed_build(work, logs)
                raise
