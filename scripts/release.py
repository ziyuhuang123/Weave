#!/usr/bin/env python3
"""Single-command release build, audit, and multi-platform verification tool for ``weave-moe``.

Examples
--------
1. Build sdist + platform wheel, audit archives, and verify in fresh venvs locally on a GPU host:

   python scripts/release.py --build --check --verify --target local \
       --python /path/to/python \
       --gpu-lock /tmp/weave_gpu.lock

2. Build sdist + check locally (works on CPU-only/Windows/Linux hosts without PyTorch):

   python scripts/release.py --build --sdist-only --check --outdir dist

3. Build sdist, audit it, upload to a remote GPU host over SSH, build the platform wheel
   there, and verify fresh sdist + wheel venvs end-to-end:

   python scripts/release.py --build --sdist-only --check --verify \
       --target ssh:user@gpu-host \
       --remote-python /path/to/python \
       --remote-build-wheel \
       --gpu-lock /tmp/weave_gpu.lock

This script never runs ``git push`` and never uploads to PyPI.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
VERIFY_SCRIPT = Path(__file__).resolve().parent / "verify_pkg.py"

# Home paths must start at a path boundary and name a user directory, so the public
# Red Hat toolset path /opt/rh/gcc-toolset-NN/root/usr/bin/g++ and this project's own
# sanitizer regex source (which spells the pattern with a character class) do not match.
FORBIDDEN_TEXT_RE = re.compile(
    "(" + "L" + r"20[a-zA-Z0-9_-]*"
    + r"|(?<![A-Za-z0-9_./-])/" + "root/[A-Za-z0-9._-]+"
    + r"|(?<![A-Za-z0-9_./-])/" + "home/[A-Za-z0-9._-]+"
    + "|C:" + r"\\Users|" + "/" + "opt/conda|agent_" + "mail"
    # Internal planning documents and tooling must not be cited from shipped files.
    # Split across literals so this source line does not match itself, and spelled out in
    # full: a prefix like REMOTE_ would also hit legitimate REMOTE_PEER / REMOTE_RANK.
    + "|COMMON_" + "RULES|REMOTE_" + "RULES|GOAL_" + "SPRINT|GOAL_" + "REVIEW"
    + "|OSS_RELEASE_" + "PLAN|mbx_" + "fast|wv_" + "agents"
    # Prose citations spell the same document names with spaces, which the underscore
    # forms above never match; both spellings are forbidden in shipped files.
    + "|OSS Release " + "Plan|publication " + "rule)"
)
EXCLUDED_DIRS = (
    "/tests/",
    "/data/",
    "/results/",
    "/docs/",
    "/ablation/",
    "/baselines/",
    "/examples/",
    "/third-party/cutlass/python/",
    "/third-party/tilelang_ops/",
)
EXCLUDED_SDIST_EXT = (".so", ".co", ".cubin", ".o", ".pyc", ".pyo")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _has_files(directory: Path) -> bool:
    return directory.is_dir() and any(p.is_file() for p in directory.rglob("*"))


def _stage_source(
    repo: Path,
    stage_dir: Path,
    *,
    ref: Optional[str] = "HEAD",
    submodules_from: Optional[Path] = None,
) -> Path:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    if ref:
        with tempfile.NamedTemporaryFile(suffix=".tar", delete=False) as tmp:
            tar_path = Path(tmp.name)
        try:
            subprocess.run(
                ["git", "-C", str(repo), "archive", "--format=tar", "-o", str(tar_path), ref],
                check=True,
            )
            with tarfile.open(tar_path, "r") as tf:
                if sys.version_info >= (3, 12):
                    tf.extractall(stage_dir, filter="data")
                else:
                    tf.extractall(stage_dir)
        finally:
            tar_path.unlink(missing_ok=True)
    else:
        ignore = shutil.ignore_patterns(
            ".git", "__pycache__", "*.pyc", "*.pyo", "*.so", "*.co", "*.cubin",
            "*.o", "dist", "build", "stubs", "*.egg-info", "compiler_work",
        )
        shutil.copytree(repo, stage_dir, dirs_exist_ok=True, ignore=ignore)

    # Populate third-party headers from repo submodules or explicit --submodules-from.
    sub_candidates = [repo / "third-party"]
    if submodules_from is not None:
        sub_candidates.append(submodules_from)
        if (submodules_from / "third-party").is_dir():
            sub_candidates.append(submodules_from / "third-party")

    def _copy_if_missing(rel_sub: str, is_file: bool = False) -> None:
        dst = stage_dir / "third-party" / rel_sub
        if (dst.is_file() if is_file else _has_files(dst)):
            return
        for cand_root in sub_candidates:
            src = cand_root / rel_sub
            if is_file and src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                return
            if not is_file and _has_files(src):
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src, dst, dirs_exist_ok=True)
                return

    _copy_if_missing("cutlass/include/cute")
    _copy_if_missing("cutlass/include/cutlass")
    _copy_if_missing("cutlass/LICENSE.txt", is_file=True)
    _copy_if_missing("deep_jit/include")
    return stage_dir


def build_artifacts(
    *,
    repo: Path,
    outdir: Path,
    python_exe: str,
    ref: Optional[str],
    submodules_from: Optional[Path],
    build_sdist: bool,
    build_wheel: bool,
    wheel_target: str,
) -> Dict[str, Any]:
    outdir.mkdir(parents=True, exist_ok=True)
    built: List[Path] = []
    with tempfile.TemporaryDirectory(prefix="wv_rel_") as td:
        stage_dir = _stage_source(repo, Path(td) / "s", ref=ref, submodules_from=submodules_from)
        if build_sdist:
            for old in outdir.glob("weave_moe-*.tar.gz"):
                old.unlink()
            subprocess.run(
                [python_exe, "-m", "build", "--sdist", "--no-isolation", "--outdir", str(outdir), str(stage_dir)],
                check=True,
            )
            built.extend(sorted(outdir.glob("weave_moe-*.tar.gz")))
        if build_wheel:
            env = dict(os.environ)
            if wheel_target != "auto":
                env["WEAVE_TARGET"] = wheel_target
                if wheel_target in ("rocm", "cpu"):
                    env["WEAVE_SKIP_CUDA_BUILD"] = "1"
            subprocess.run(
                [python_exe, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(outdir), str(stage_dir)],
                check=True,
                env=env,
            )
            built.extend(sorted(outdir.glob("weave_moe-*.whl")))

    unique = sorted({p.resolve() for p in built})
    sums = {p.name: {"bytes": p.stat().st_size, "sha256": _sha256(p)} for p in unique}
    sha_file = outdir / "SHA256SUMS.txt"
    sha_lines = [f"{info['sha256']}  {name}" for name, info in sums.items()]
    sha_file.write_text("\n".join(sha_lines) + ("\n" if sha_lines else ""), encoding="utf-8")
    return {"outdir": str(outdir), "artifacts": sums}


def check_sdist(sdist_path: Path) -> Dict[str, Any]:
    counts = {
        "total": 0, "cute": 0, "cutlass": 0, "deep_jit": 0,
        "deep_gemm": 0, "profiles": 0, "amd_ep8": 0, "amd_ep16": 0,
        "hwprobe": 0, "csrc": 0,
    }
    # THIRD_PARTY_LICENSES and _C.pyi are generated by build_py, so they exist in the
    # wheel only; the sdist carries their sources (NOTICE, scripts/generate_pyi.py).
    required_suffixes = {
        "/LICENSE", "/NOTICE", "/README.md", "/pyproject.toml",
        "/setup.py", "/MANIFEST.in", "/scripts/generate_pyi.py",
        "/third-party/cutlass/LICENSE.txt",
        "/weave_moe/mega/hwprobe/mb.cu", "/weave_moe/mega/hwprobe/mb.hip",
    }
    found_suffixes = set()
    bad_paths: List[str] = []
    crlf_sh: List[str] = []
    sanitize_hits: List[Tuple[str, str]] = []

    with tarfile.open(sdist_path, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            counts["total"] += 1
            n = m.name
            for suf in required_suffixes:
                if n.endswith(suf):
                    found_suffixes.add(suf)
            if any(b in n for b in EXCLUDED_DIRS) or n.endswith(EXCLUDED_SDIST_EXT):
                bad_paths.append(n)
            if "/third-party/cutlass/include/cute/" in n:
                counts["cute"] += 1
            if "/third-party/cutlass/include/cutlass/" in n:
                counts["cutlass"] += 1
            if "/third-party/deep_jit/include/" in n:
                counts["deep_jit"] += 1
            if "/weave_moe/include/deep_gemm/" in n:
                counts["deep_gemm"] += 1
            if "/weave_moe/mega/profiles/" in n:
                counts["profiles"] += 1
            if "/weave_moe/include/deep_gemm/impls/amd/ep8/" in n:
                counts["amd_ep8"] += 1
            if "/weave_moe/include/deep_gemm/impls/amd/ep16/" in n:
                counts["amd_ep16"] += 1
            if "/weave_moe/mega/hwprobe/" in n:
                counts["hwprobe"] += 1
            if "/csrc/" in n:
                counts["csrc"] += 1
            if not n.endswith((".png", ".pdf", ".jpg", ".gz")):
                f = tf.extractfile(m)
                if f is not None:
                    raw = f.read()
                    if n.endswith(".sh") and b"\r" in raw:
                        crlf_sh.append(n)
                    txt = raw.decode("utf-8", errors="ignore")
                    for hit in FORBIDDEN_TEXT_RE.findall(txt):
                        sanitize_hits.append((n, hit))

    missing_req = sorted(required_suffixes - found_suffixes)
    ok = (
        not missing_req
        and not bad_paths
        and not crlf_sh
        and not sanitize_hits
        and counts["cute"] >= 100
        and counts["cutlass"] >= 600
        and counts["deep_jit"] >= 20
        and counts["profiles"] >= 28
        and counts["hwprobe"] >= 2
        and counts["amd_ep8"] >= 15
        and counts["amd_ep16"] >= 40
    )
    return {
        "ok": ok,
        "path": str(sdist_path),
        "bytes": sdist_path.stat().st_size,
        "sha256": _sha256(sdist_path),
        "counts": counts,
        "missing_required": missing_req,
        "bad_paths": bad_paths[:20],
        "crlf_sh": crlf_sh[:20],
        "sanitize_hits": sanitize_hits[:20],
    }


def check_wheel(wheel_path: Path) -> Dict[str, Any]:
    counts = {
        "total": 0, "cute": 0, "cutlass": 0, "deep_gemm": 0,
        "profiles": 0, "amd_ep8": 0, "amd_ep16": 0,
        "hwprobe": 0, "ext": 0, "pyi": 0, "licenses": 0,
    }
    # NOTICE promises the installed package carries the third-party notices under this
    # name, and `weave-moe hwprobe` compiles these two sources at run time.
    required_suffixes = {
        "weave_moe/THIRD_PARTY_LICENSES",
        "weave_moe/mega/hwprobe/mb.cu", "weave_moe/mega/hwprobe/mb.hip",
    }
    found_suffixes = set()
    sanitize_hits: List[Tuple[str, str]] = []
    crlf_sh: List[str] = []
    ext_name: Optional[str] = None
    ext_exports: Optional[List[str]] = None

    with zipfile.ZipFile(wheel_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            counts["total"] += 1
            n = info.filename
            for suf in required_suffixes:
                if n.endswith(suf):
                    found_suffixes.add(suf)
            if "weave_moe/include/cute/" in n:
                counts["cute"] += 1
            if "weave_moe/include/cutlass/" in n:
                counts["cutlass"] += 1
            if "weave_moe/include/deep_gemm/" in n:
                counts["deep_gemm"] += 1
            if "weave_moe/mega/profiles/" in n:
                counts["profiles"] += 1
            if "weave_moe/include/deep_gemm/impls/amd/ep8/" in n:
                counts["amd_ep8"] += 1
            if "weave_moe/include/deep_gemm/impls/amd/ep16/" in n:
                counts["amd_ep16"] += 1
            if "weave_moe/mega/hwprobe/" in n:
                counts["hwprobe"] += 1
            if n.endswith("_C.pyi"):
                counts["pyi"] += 1
            if n.endswith(("THIRD_PARTY_LICENSES", "LICENSE", "NOTICE", "LICENSE.txt")):
                counts["licenses"] += 1
            if re.search(r"weave_moe/_C.*\.so$", n):
                counts["ext"] += 1
                ext_name = n
            elif not n.endswith((".so", ".png", ".pdf", ".jpg", ".gz")):
                raw = zf.read(info)
                if n.endswith(".sh") and b"\r" in raw:
                    crlf_sh.append(n)
                txt = raw.decode("utf-8", errors="ignore")
                if n.endswith(".dist-info/RECORD"):
                    # RECORD rows are "path,sha256=<urlsafe base64>,size"; the digest can
                    # start with any letters, so scan the path column only.
                    txt = "\n".join(ln.split(",")[0] for ln in txt.splitlines())
                for hit in FORBIDDEN_TEXT_RE.findall(txt):
                    sanitize_hits.append((n, hit))

        if ext_name and shutil.which("nm"):
            with tempfile.TemporaryDirectory() as td:
                so_path = Path(td) / "_C.so"
                so_path.write_bytes(zf.read(ext_name))
                nm = subprocess.check_output(["nm", "-D", "--defined-only", str(so_path)], text=True)
                ext_exports = [ln.split()[-1] for ln in nm.splitlines() if ln.strip() and " T " in ln]

    is_cuda_wheel = counts["ext"] > 0
    exports_ok = True if ext_exports is None else (ext_exports == ["PyInit__C"])
    headers_ok = (counts["cute"] >= 100 and counts["cutlass"] >= 600) if is_cuda_wheel else True
    missing_req = sorted(required_suffixes - found_suffixes)
    ok = (
        not missing_req
        and not sanitize_hits
        and not crlf_sh
        and exports_ok
        and headers_ok
        and counts["profiles"] >= 28
        and counts["hwprobe"] >= 2
        and counts["amd_ep8"] >= 15
        and counts["amd_ep16"] >= 40
        and counts["pyi"] >= 1
        and counts["licenses"] >= 2
    )
    return {
        "ok": ok,
        "path": str(wheel_path),
        "bytes": wheel_path.stat().st_size,
        "sha256": _sha256(wheel_path),
        "is_cuda_wheel": is_cuda_wheel,
        "ext_name": ext_name,
        "ext_exports": ext_exports,
        "counts": counts,
        "missing_required": missing_req,
        "crlf_sh": crlf_sh[:20],
        "sanitize_hits": sanitize_hits[:20],
    }


def check_outdir(outdir: Path, python_exe: str) -> Dict[str, Any]:
    sdists = sorted(outdir.glob("weave_moe-*.tar.gz"))
    wheels = sorted(outdir.glob("weave_moe-*.whl"))
    if not sdists and not wheels:
        raise RuntimeError(f"No weave_moe sdist or wheel found under {outdir}")

    results: Dict[str, Any] = {"sdists": [], "wheels": [], "twine": "skipped"}
    for p in sdists:
        results["sdists"].append(check_sdist(p))
    for p in wheels:
        results["wheels"].append(check_wheel(p))

    # Run `twine check` when twine is installed in the active Python.
    twine_probe = subprocess.run(
        [python_exe, "-c", "import twine"], capture_output=True, text=True,
    )
    if twine_probe.returncode == 0:
        targets = [str(p) for p in (*sdists, *wheels)]
        p = subprocess.run([python_exe, "-m", "twine", "check", *targets], capture_output=True, text=True)
        results["twine"] = {
            "ok": p.returncode == 0,
            "stdout": p.stdout[-2000:],
            "stderr": p.stderr[-2000:],
        }
        twine_ok = p.returncode == 0
    else:
        twine_ok = True

    results["ok"] = (
        all(r["ok"] for r in results["sdists"])
        and all(r["ok"] for r in results["wheels"])
        and twine_ok
    )
    return results


def _render_verify_driver_sh(
    *,
    remote_dir: str,
    remote_python: str,
    platform: str,
    ep: int,
    build_wheel_on_host: bool,
    gpu_lock: Optional[str],
    gpu_wrapper: Optional[str],
    timeout_s: int,
    skip_hwprobe: bool,
    skip_gpu: bool,
) -> str:
    extra_flags = []
    if ep > 0:
        extra_flags += ["--ep", str(ep)]
    if skip_hwprobe:
        extra_flags.append("--skip-hwprobe")
    if skip_gpu:
        extra_flags.append("--skip-gpu")
    extra_str = " ".join(shlex.quote(x) for x in extra_flags)

    if gpu_wrapper:
        run_prefix = f"{gpu_wrapper} "
    elif gpu_lock:
        run_prefix = f"flock -w 1200 {shlex.quote(gpu_lock)} "
    else:
        run_prefix = ""

    return f"""#!/bin/bash
set -euo pipefail
ROOT={shlex.quote(remote_dir)}
PY={shlex.quote(remote_python)}
export AITER_JIT_DIR="$ROOT/aiter_jit"
mkdir -p "$ROOT/dist" "$ROOT/results" "$AITER_JIT_DIR"
if [ -d /usr/local/cuda/bin ]; then
  export CUDA_HOME="${{CUDA_HOME:-/usr/local/cuda}}"
  export PATH="$CUDA_HOME/bin:$PATH"
fi

SDIST="$(ls -1 "$ROOT"/weave_moe-*.tar.gz "$ROOT/dist"/weave_moe-*.tar.gz 2>/dev/null | head -n 1 || true)"
WHL="$(ls -1 "$ROOT"/weave_moe-*.whl "$ROOT/dist"/weave_moe-*.whl 2>/dev/null | head -n 1 || true)"
if [ -n "$SDIST" ] && [ "$SDIST" != "$ROOT/dist/$(basename "$SDIST")" ]; then
  cp -f "$SDIST" "$ROOT/dist/$(basename "$SDIST")"
  SDIST="$ROOT/dist/$(basename "$SDIST")"
fi
if [ -n "$WHL" ] && [ "$WHL" != "$ROOT/dist/$(basename "$WHL")" ]; then
  cp -f "$WHL" "$ROOT/dist/$(basename "$WHL")"
  WHL="$ROOT/dist/$(basename "$WHL")"
fi

if [ "{1 if build_wheel_on_host else 0}" = "1" ] && [ -n "$SDIST" ]; then
  echo "=== Building platform wheel from sdist on target host ==="
  rm -rf "$ROOT/sdist_unpack"
  mkdir -p "$ROOT/sdist_unpack"
  tar -xzf "$SDIST" -C "$ROOT/sdist_unpack"
  SRC_DIR="$(echo "$ROOT/sdist_unpack"/weave_moe-*)"
  rm -f "$ROOT/dist"/weave_moe-*.whl
  MAX_JOBS="${{MAX_JOBS:-8}}" "$PY" -m build --wheel --no-isolation --outdir "$ROOT/dist" "$SRC_DIR"
  WHL="$(ls -1 "$ROOT/dist"/weave_moe-*.whl | tail -n 1)"
fi

BASE_SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
make_venv() {{
  local VENV="$1"
  rm -rf "$VENV"
  "$PY" -m venv --system-site-packages "$VENV"
  if ! "$VENV/bin/python" -c "import torch" 2>/dev/null; then
    local VSITE
    VSITE="$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
    echo "$BASE_SITE" > "$VSITE/_host_torch_site.pth"
  fi
}}

for MODE in sdist wheel; do
  PKG=""
  [ "$MODE" = "sdist" ] && PKG="$SDIST"
  [ "$MODE" = "wheel" ] && PKG="$WHL"
  [ -n "$PKG" ] || continue
  VENV="$ROOT/venv_${{MODE}}"
  echo "=== Installing $MODE into fresh venv $VENV ==="
  make_venv "$VENV"
  MAX_JOBS="${{MAX_JOBS:-8}}" "$VENV/bin/pip" install --no-build-isolation --no-deps "$PKG"

  echo "=== Verifying $MODE outside source directory ==="
  rm -rf "$ROOT/jit_${{MODE}}" "$ROOT/co_${{MODE}}"
  {run_prefix}bash -lc "
    set -euo pipefail
    export AITER_JIT_DIR='$ROOT/aiter_jit'
    export WEAVE_JIT_CACHE_DIR='$ROOT/jit_${{MODE}}'
    export WEAVE_AMD_CO_CACHE='$ROOT/co_${{MODE}}'
    if [ -d /usr/local/cuda/bin ]; then
      export CUDA_HOME='${{CUDA_HOME:-/usr/local/cuda}}'
      export PATH=\\"\\$CUDA_HOME/bin:\\$PATH\\"
    fi
    cd /tmp
    timeout {int(timeout_s)} '$VENV/bin/python' '$ROOT/verify_pkg.py' \
      --platform {shlex.quote(platform)} \
      --venv-root '$VENV' \
      --label 'release_${{MODE}}' \
      --hw-out '$ROOT/results/hw_${{MODE}}.json' \
      --out '$ROOT/results/verify_${{MODE}}.json' \
      {extra_str}
  "
done

echo "RELEASE_VERIFY_ALL_PASS"
"""


def run_verify(
    *,
    target: str,
    outdir: Path,
    remote_dir: str,
    remote_python: str,
    platform: str,
    ep: int,
    remote_build_wheel: bool,
    gpu_lock: Optional[str],
    gpu_wrapper: Optional[str],
    timeout_s: int,
    skip_hwprobe: bool,
    skip_gpu: bool,
) -> Dict[str, Any]:
    sdists = sorted(outdir.glob("weave_moe-*.tar.gz"))
    wheels = sorted(outdir.glob("weave_moe-*.whl"))
    if not sdists and not wheels:
        raise RuntimeError(f"No sdist or wheel found in {outdir} to verify")

    driver_sh = _render_verify_driver_sh(
        remote_dir=remote_dir,
        remote_python=remote_python,
        platform=platform,
        ep=ep,
        build_wheel_on_host=remote_build_wheel,
        gpu_lock=gpu_lock,
        gpu_wrapper=gpu_wrapper,
        timeout_s=timeout_s,
        skip_hwprobe=skip_hwprobe,
        skip_gpu=skip_gpu,
    )

    if target == "local":
        work = Path(remote_dir)
        work.mkdir(parents=True, exist_ok=True)
        shutil.copy2(VERIFY_SCRIPT, work / "verify_pkg.py")
        for p in (*sdists, *wheels):
            dst = work / p.name
            if p.resolve() != dst.resolve():
                shutil.copy2(p, dst)
        script_path = work / "run_release_verify.sh"
        script_path.write_bytes(driver_sh.encode("utf-8"))
        subprocess.run(["bash", str(script_path)], check=True)
        reports = {}
        for mode in ("sdist", "wheel"):
            rp = work / "results" / f"verify_{mode}.json"
            if rp.is_file():
                reports[mode] = json.loads(rp.read_text(encoding="utf-8"))
        return {"ok": all(r.get("ok") for r in reports.values()) and bool(reports), "reports": reports}

    if target.startswith("ssh:"):
        host = target[len("ssh:"):]
        with tempfile.TemporaryDirectory(prefix="weave_ssh_bundle_") as td:
            bundle = Path(td)
            shutil.copy2(VERIFY_SCRIPT, bundle / "verify_pkg.py")
            for p in (*sdists, *wheels):
                shutil.copy2(p, bundle / p.name)
            script_path = bundle / "run_release_verify.sh"
            script_path.write_bytes(driver_sh.encode("utf-8"))
            subprocess.run(["ssh", host, f"mkdir -p {shlex.quote(remote_dir)}"], check=True)
            scp_files = [str(bundle / "verify_pkg.py"), str(script_path)] + [str(bundle / p.name) for p in (*sdists, *wheels)]
            subprocess.run(["scp", *scp_files, f"{host}:{remote_dir}/"], check=True)
            subprocess.run(["ssh", host, f"bash {shlex.quote(remote_dir + '/run_release_verify.sh')}"], check=True)
            local_res = outdir / f"verify_{re.sub(r'[^a-zA-Z0-9_-]+', '_', host)}"
            local_res.mkdir(parents=True, exist_ok=True)
            subprocess.run(["scp", f"{host}:{remote_dir}/results/verify_*.json", str(local_res)], check=True)
            reports = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(local_res.glob("verify_*.json"))}
            return {"ok": all(r.get("ok") for r in reports.values()) and bool(reports), "reports": reports}

    raise ValueError(f"Unsupported --target {target!r} (expected local or ssh:<host>)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true", help="Build sdist and/or wheel into --outdir")
    ap.add_argument("--check", action="store_true", help="Audit sdist/wheel contents, licenses, _C symbols, and sanitization")
    ap.add_argument("--verify", action="store_true", help="Install into fresh venvs and run post-install verification")
    ap.add_argument("--outdir", type=Path, default=REPO_ROOT / "dist", help="Output directory for built artifacts")
    ap.add_argument("--ref", default="HEAD", help="Git ref to archive for build (use '' with --working-tree)")
    ap.add_argument("--working-tree", action="store_true", help="Build from current working tree instead of git archive")
    ap.add_argument("--submodules-from", type=Path, default=None, help="Fallback directory containing populated third-party submodules")
    ap.add_argument("--python", default=sys.executable, help="Python executable for local build/check")
    ap.add_argument("--sdist-only", action="store_true", help="Only build sdist during --build")
    ap.add_argument("--wheel-only", action="store_true", help="Only build wheel during --build")
    ap.add_argument("--wheel-target", choices=("auto", "cuda", "rocm", "cpu"), default="auto")
    ap.add_argument("--target", default="local", help="Verification target: local | ssh:<host>")
    ap.add_argument("--remote-dir", default="/tmp/weave_release_verify", help="Working directory on the verification target")
    ap.add_argument("--remote-python", default=None, help="Python executable on the verification target (defaults to --python)")
    ap.add_argument("--remote-build-wheel", action="store_true", help="Build platform wheel from sdist on the target host before verifying")
    ap.add_argument("--platform", choices=("auto", "sm100", "sm90", "gfx942", "h20", "amd"), default="auto")
    ap.add_argument("--ep", type=int, default=0, help="EP size override (0 = platform default: 4 on sm100, 8 on sm90/gfx942)")
    ap.add_argument("--gpu-lock", default=None, help="Optional flock lockfile path on target host")
    ap.add_argument("--gpu-wrapper", default=None, help="Optional GPU scheduling wrapper command prefix on target host")
    ap.add_argument("--timeout", type=int, default=900, help="Per-venv GPU verification timeout in seconds")
    ap.add_argument("--skip-hwprobe", action="store_true")
    ap.add_argument("--skip-gpu", action="store_true")
    ap.add_argument("--report", type=Path, default=None, help="Optional JSON summary output path")
    args = ap.parse_args(argv)

    if not (args.build or args.check or args.verify):
        args.build = True
        args.check = True

    summary: Dict[str, Any] = {"ok": True}
    if args.build:
        summary["build"] = build_artifacts(
            repo=REPO_ROOT,
            outdir=args.outdir.resolve(),
            python_exe=args.python,
            ref=None if args.working_tree else (args.ref or "HEAD"),
            submodules_from=args.submodules_from,
            build_sdist=not args.wheel_only,
            build_wheel=not args.sdist_only,
            wheel_target=args.wheel_target,
        )

    if args.check:
        summary["check"] = check_outdir(args.outdir.resolve(), args.python)
        if not summary["check"]["ok"]:
            summary["ok"] = False

    if args.verify and summary["ok"]:
        summary["verify"] = run_verify(
            target=args.target,
            outdir=args.outdir.resolve(),
            remote_dir=args.remote_dir,
            remote_python=args.remote_python or args.python,
            platform=args.platform,
            ep=args.ep,
            remote_build_wheel=args.remote_build_wheel,
            gpu_lock=args.gpu_lock,
            gpu_wrapper=args.gpu_wrapper,
            timeout_s=args.timeout,
            skip_hwprobe=args.skip_hwprobe,
            skip_gpu=args.skip_gpu,
        )
        if not summary["verify"]["ok"]:
            summary["ok"] = False

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
