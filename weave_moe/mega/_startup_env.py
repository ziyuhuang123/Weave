"""Process-startup environment parsing for :mod:`weave_moe.mega.config`."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Mapping, Optional, Tuple

from .config import (
    COMPILED_DEFAULT_CONFIG,
    MANUAL_TUNING_KEYS,
    WeaveConfig,
    _OFF_STRS,
    _ON_STRS,
)


def manual_env_keys(environ: Optional[Mapping[str, str]] = None) -> List[str]:
    """Explicit tuning knob keys present in ``environ`` (ignores tool/control WEAVE_* vars)."""
    env = os.environ if environ is None else environ
    return sorted(
        k for k, v in env.items()
        if k in MANUAL_TUNING_KEYS and str(v).strip() != ""
    )


@dataclass(frozen=True)
class StartupEnv:
    """Immutable snapshot of Weave environment settings captured once at process startup."""
    manual_keys: Tuple[str, ...] = ()
    manual_config: WeaveConfig = COMPILED_DEFAULT_CONFIG
    costmodel_enabled: bool = True
    costmodel_file: Optional[str] = None
    costmodel_dir: Optional[str] = None
    costmodel_lag: int = 1
    costmodel_sync: bool = False
    costmodel_force_hwmodel: bool = False
    cuda_picker: bool = False
    hip_picker: bool = False

    @property
    def effective_lag(self) -> int:
        return 0 if self.costmodel_sync else max(0, int(self.costmodel_lag))


def capture_startup_env(environ: Optional[Mapping[str, str]] = None) -> StartupEnv:
    """Snapshot process environment variables into an immutable ``StartupEnv``."""
    env = os.environ if environ is None else environ
    m_keys = tuple(manual_env_keys(env))
    manual_map = {k: str(env[k]).strip() for k in m_keys}
    manual_cfg = WeaveConfig.from_env(manual_map, allow_extra=True, allow_precision=True)

    cm_raw = str(env.get("WEAVE_COSTMODEL", "1")).strip().lower()
    cm_enabled = cm_raw not in _OFF_STRS

    cm_file = str(env.get("WEAVE_COSTMODEL_FILE", "")).strip() or None
    cm_dir = str(env.get("WEAVE_COSTMODEL_DIR", "")).strip() or None

    sync_raw = str(env.get("WEAVE_COSTMODEL_SYNC", "0")).strip().lower()
    cm_sync = sync_raw in _ON_STRS

    force_hw_raw = str(env.get("WEAVE_COSTMODEL_FORCE_HWMODEL", "0")).strip().lower()
    cm_force_hw = force_hw_raw in _ON_STRS

    lag_raw = str(env.get("WEAVE_COSTMODEL_LAG", "1")).strip()
    try:
        cm_lag = max(0, int(lag_raw)) if lag_raw else 1
    except ValueError as exc:
        raise ValueError(f"invalid WEAVE_COSTMODEL_LAG={lag_raw!r}: expected non-negative int") from exc

    return StartupEnv(
        manual_keys=m_keys,
        manual_config=manual_cfg,
        costmodel_enabled=cm_enabled,
        costmodel_file=cm_file,
        costmodel_dir=cm_dir,
        costmodel_lag=cm_lag,
        costmodel_sync=cm_sync,
        costmodel_force_hwmodel=cm_force_hw,
        hip_picker=str(env.get("WEAVE_HIP_PICKER", "0")).strip().lower() in _ON_STRS,
        cuda_picker=str(env.get("WEAVE_CUDA_PICKER", "0")).strip().lower() in _ON_STRS,
    )


def get_startup_env() -> StartupEnv:
    """Return the single snapshot owned by the public configuration facade."""
    from . import config
    return config._STARTUP_ENV
