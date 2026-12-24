"""Build, runtime-library, and artifact-publication operations for AMDCoRegistry."""
from __future__ import annotations

import json
import os
import shutil
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Dict, List, Mapping, Tuple

from ._amd_co_discovery import (
    _DEFINE_RE,
    _ArtifactShaMismatch,
    _absolute,
    _atomic_json,
    sha256_file,
)


class _AMDCoBuild:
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

    def _cached_runtime_libs(self, env_map: Mapping[str, str]) -> Tuple[Path, Path]:
        """Build/resolve the runtime pair in the content-addressed user cache."""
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
            self._csrc_amd() / "host_launcher.cpp",
            self._csrc_amd() / "ipc_driver.cpp",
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

    def _build(self, object_root: Path, build_env: Mapping[str, str], logs: Path,
               *, skip_runtime_build: bool = False) -> Tuple[Path, Path]:
        output = object_root / "P"
        log_path = logs / "build_one.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(build_env)
        env["WEAVE_DRY_RUN"] = "0"
        env["WEAVE_BUILD_DIR"] = str(object_root)
        if skip_runtime_build:
            env["WEAVE_SKIP_RUNTIME_BUILD"] = "1"
        else:
            env.pop("WEAVE_SKIP_RUNTIME_BUILD", None)
        process = self._run(self._build_argv(), env=env, cwd=self.ep8,
                            timeout=3600, log_path=log_path)
        if process.returncode != 0:
            raise RuntimeError(
                f"AMD EP8 build_one.sh failed (rc={process.returncode}); build log: {log_path}"
            )
        return output, log_path

    def ensure(self, model: str, env: Mapping[str, str], name: str = "",
               *, skip_runtime_build: bool = False) -> Dict[str, object]:
        """Return a validated artifact, explicitly building it only on a miss."""
        if skip_runtime_build:
            # Fail closed: skipping build_runtime.sh requires verified runtime libs.
            launcher, ipc_lib = self.ensure_runtime_libs(env)
            if not (launcher.is_file() and ipc_lib.is_file()):
                raise RuntimeError(
                    f"AMD EP8 runtime libraries missing before skip_runtime_build: {launcher}, {ipc_lib}"
                )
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
                output, log_path = self._build(
                    object_root, self._build_environment(env), logs,
                    skip_runtime_build=skip_runtime_build,
                )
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
