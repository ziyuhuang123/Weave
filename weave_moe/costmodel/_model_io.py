from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import os
from ._model_profiles import HwProfile, OpProfile, profile_kernel_base

def default_cache_root() -> Path:
    """Default Weave cache root (``~/.cache/weave_moe``); never reads ``os.environ``."""
    return Path.home() / ".cache" / "weave_moe"

def default_dir(override_dir: Optional[str] = None) -> Path:
    """Profile directory.  Callers pass the startup snapshot; nothing here reads the env."""
    return Path(override_dir).expanduser() if override_dir else default_cache_root() / "costmodel"

def bundled_dir() -> Path:
    """Package-bundled calibration profile directory (shipped with the wheel/package)."""
    return Path(__file__).resolve().parent / "profiles"

def search_dirs(override_dir: Optional[str] = None) -> List[Path]:
    """Ordered profile search directories: user dir(s) first, then package-bundled profiles.

    When ``override_dir`` is explicitly provided, only ``override_dir`` and the
    package-bundled directory are searched (legacy home directories are skipped
    for isolation).  Never reads ``os.environ``.
    """
    raw: List[Path] = [default_dir(override_dir)]
    if override_dir is None:
        raw.append(Path.home() / ".weave_moe" / "costmodel")
        raw.append(Path.home() / ".deep_gemm" / "weave_costmodel")
    raw.append(bundled_dir())
    out: List[Path] = []
    seen: set = set()
    for d in raw:
        key = str(d)
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out

def model_key(e: int, k: int, h: int, i: int, shared: int, mma: str) -> str:
    return f"E{int(e)}_K{int(k)}_H{int(h)}_I{int(i)}_S{int(shared)}_{mma}"

def op_profile_path(hw_id: str, e: int, k: int, h: int, i: int, shared: int, mma: str,
                    *, override_file: Optional[str] = None,
                    override_dir: Optional[str] = None) -> Path:
    if override_file:
        return Path(override_file).expanduser()
    return default_dir(override_dir) / f"op__{hw_id}__{model_key(e, k, h, i, shared, mma)}.json"

def resolve_op_profile_path(hw_id: str, e: int, k: int, h: int, i: int, shared: int, mma: str,
                            *, override_file: Optional[str] = None,
                            override_dir: Optional[str] = None) -> Path:
    """Resolve an OpProfile: explicit file -> user directory -> package-bundled profiles."""
    if override_file:
        return Path(override_file).expanduser()
    fname = f"op__{hw_id}__{model_key(e, k, h, i, shared, mma)}.json"
    dirs = search_dirs(override_dir)
    for d in dirs:
        cand = d / fname
        if cand.is_file():
            return cand
    return dirs[0] / fname

def find_op_profile_path(hw_id: str, e: int, k: int, h: int, i: int, shared: int, mma: str,
                         *, override_file: Optional[str] = None,
                         override_dir: Optional[str] = None) -> Optional[Path]:
    """Return the first existing OpProfile path across ``search_dirs``, or ``None``."""
    p = resolve_op_profile_path(hw_id, e, k, h, i, shared, mma,
                                override_file=override_file, override_dir=override_dir)
    return p if p.is_file() else None

def hw_profile_path(hw_id: str, *, override_dir: Optional[str] = None) -> Path:
    return default_dir(override_dir) / f"hw__{hw_id}.json"

def resolve_hw_profile_path(hw_id: str, *, override_dir: Optional[str] = None) -> Path:
    """Resolve an HwProfile: user directory -> package-bundled profiles."""
    fname = f"hw__{hw_id}.json"
    dirs = search_dirs(override_dir)
    for d in dirs:
        cand = d / fname
        if cand.is_file():
            return cand
    return dirs[0] / fname

def find_hw_profile(hw_id: str, *, override_dir: Optional[str] = None) -> Optional[HwProfile]:
    """Load the first matching ``HwProfile`` across ``search_dirs``, or ``None``."""
    p = resolve_hw_profile_path(hw_id, override_dir=override_dir)
    return load_hw_profile(p) if p.is_file() else None

def missing_profile_warning(hw_id: str, e: int, k: int, h: int, i: int, shared: int,
                            mma: str, ep: int, expected_path: Path,
                            kernel_base: str = "") -> str:
    """Actionable startup warning when neither user nor bundled calibration profiles match.

    The fallback named here must be the one the resolver actually takes: a platform
    hardware-model document for this (hw_id, precision, kernel_base) selects without a
    per-model calibration, so claiming "compiled defaults" while that document is bundled
    would send the user to calibrate a model the machine already serves.
    """
    mk = model_key(e, k, h, i, shared, mma)
    pkg_dir = bundled_dir()
    bundled_hws = sorted({
        p.name.split("__", 2)[1]
        for p in (pkg_dir.glob("op__*.json") if pkg_dir.is_dir() else ())
        if p.name.count("__") >= 2
    })
    avail = f" Bundled hardware/EP sets: {', '.join(bundled_hws)}." if bundled_hws else ""
    kb = str(kernel_base or "").strip().lower()
    hw_docs = sorted(p.name for p in (pkg_dir.glob(f"hwmodel__{hw_id}__{mma}*.json")
                                      if pkg_dir.is_dir() else ()))
    if kb:
        hw_docs = [n for n in hw_docs
                   if n in (f"hwmodel__{hw_id}__{mma}.json",
                            f"hwmodel__{hw_id}__{mma}__{kb}.json")]
    if hw_docs:
        fallback = (f"falling back to the bundled hardware-model document {hw_docs[0]}"
                    f" (plus any measured table for this shape)")
        bundled_hw_hws = sorted({n.split("__", 2)[1] for n in hw_docs})
        avail += f" Hardware-model documents cover: {', '.join(bundled_hw_hws)}."
    else:
        fallback = "falling back to compiled defaults"
    return (
        f"Weave cost-model profile not found for hw_id={hw_id}, model={mk}, ep={ep} "
        f"(checked {expected_path} and bundled {pkg_dir}); {fallback}.{avail} "
        f"To calibrate: weave-moe calibrate --num-experts {e} --top-k {k} "
        f"--hidden-size {h} --intermediate-size {i} --ep {ep} --precision {mma} "
        f"(or python -m weave_moe.mega.costmodel_calibrate --model E{e}_K{k}_H{h}_I{i} "
        f"--num-processes {ep} --mma-type {mma})"
    )

def kernel_base_mismatch_warning(path: os.PathLike, model: Dict[str, Any], actual: str) -> str:
    return (
        f"Weave cost-model profile {path} was measured on kernel_base={profile_kernel_base(model)}, "
        f"but this buffer launches on {actual}; using compiled defaults. Re-calibrate with "
        f"WEAVE_KERNEL_BASE={actual} (python -m weave_moe.mega.costmodel_calibrate)."
    )

def save_json(doc: Dict[str, Any], path: os.PathLike) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return p

def load_op_profile(path: os.PathLike) -> OpProfile:
    return OpProfile.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

def load_hw_profile(path: os.PathLike) -> HwProfile:
    return HwProfile.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
