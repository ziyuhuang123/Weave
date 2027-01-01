"""Explicit immutable launch configuration for Weave MegaMoE.

Design invariants:
  1. ``WeaveConfig`` is frozen, hashable, and passed explicitly from Python to C++
     via ``_C.WeaveLaunchConfig``; runtime code NEVER writes ``os.environ`` and
     NEVER monkeypatches ``os.environ``.
  2. Process environment variables are read ONCE at import time into an immutable
     ``StartupEnv`` snapshot (unit tests can construct ``StartupEnv`` explicitly
     via ``capture_startup_env(...)`` without touching ``os.environ``).
  3. Profile/variant configs accept only the 13 injectable public tuning knobs
     (plus optional ``WEAVE_PRECISION_MODE`` on explicit user configs); internal
     switches cannot be smuggled through a profile JSON.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

# Every public WEAVE_* tuning knob the runtime selector may emit from a profile.
INJECTABLE_KNOBS: Tuple[str, ...] = (
    "WEAVE_DISPATCH_ACTIVE_SMS",
    "WEAVE_SCATTER_ACTIVE_SMS",
    "WEAVE_DISPATCH_WARPS",
    "WEAVE_SCATTER_WARPS",
    "WEAVE_CU_WAVE_SPLIT",
    "WEAVE_V_HEAD",
    "WEAVE_READY_GROUP_SIZE",
    "WEAVE_SCATTER_OWNER",
    "WEAVE_GEMM1_CONFIG",
    "WEAVE_GEMM2_CONFIG",
    "WEAVE_REG_PULL_BYTES",
    "WEAVE_DEDUP_MODE",
    "WEAVE_SCATTER_STAGING",
)

PUBLIC_KNOBS: Tuple[str, ...] = INJECTABLE_KNOBS + ("WEAVE_PRECISION_MODE",)

# Platform-specific measured knobs allowed in CDNA3 EP8 calibrated OpProfiles.
CDNA3_EP8_PROFILE_KNOBS: frozenset = frozenset({
    "WEAVE_ADAPT_BM",
    "WEAVE_SM0_STREAM_SCHED",
    "WEAVE_BN2_MODE",
    "WEAVE_S2_NGROUP_MODE",
})

# Tuning knobs that put the runtime selector into explicit manual-override mode.
# Tool/build/control variables (e.g. WEAVE_NVCC, WEAVE_JIT_CACHE_DIR, WEAVE_COSTMODEL_*)
# are NOT in this set and never silently disable automatic cost-model selection.
MANUAL_TUNING_KEYS: frozenset = (
    frozenset(INJECTABLE_KNOBS)
    | CDNA3_EP8_PROFILE_KNOBS
    | frozenset({"WEAVE_BLOCK_M_L1", "WEAVE_BLOCK_M_L2", "WEAVE_SCATTER_MODE",
                 "WEAVE_WARP_SPLIT"})
)

# Non-tuning WEAVE_* runtime/tool control variables (do NOT trigger manual-override mode).
NON_TUNING_ENV: frozenset = frozenset({
    "WEAVE_KERNEL_BASE",
    "WEAVE_PRECISION_MODE",
    "WEAVE_KNOB_PRECISION_MODE",
    "WEAVE_REPO_ROOT",
    "WEAVE_VALIDATE_ROUTING",
    "WEAVE_COSTMODEL",
    "WEAVE_COSTMODEL_DIR",
    "WEAVE_COSTMODEL_FILE",
    "WEAVE_COSTMODEL_LAG",
    "WEAVE_COSTMODEL_SYNC",
    "WEAVE_COSTMODEL_FORCE_HWMODEL",
    "WEAVE_PROFILER_LEVEL",
    "WEAVE_PROFILER_SKIP_AUTO_CLEAR",
    "WEAVE_ABLATION_PRESET",
    "WEAVE_MI308X_BENCH_RUNNER",
    "WEAVE_EP8_LAUNCHER",
    "WEAVE_EP8_IPC_LIB",
    "WEAVE_AMD_CO_CACHE",
    "WEAVE_AMD_RUNTIME_DIR",
    "WEAVE_AITER_SITE",
    "WEAVE_PY",
    "WEAVE_HIPCC",
    "WEAVE_BUILD_DIR",
    "WEAVE_WORK_DIR",
    "WEAVE_SAVE",
    "WEAVE_CO_PROFILE",
    "WEAVE_CTA0_ENABLE",
    "WEAVE_CTA0_B_HBM_GBPS",
    "WEAVE_CTA0_B_COPY_GBPS",
    "WEAVE_CTA0_B_IN_FULL_GBPS",
    "WEAVE_CTA0_B_IN_MID_GBPS",
    "WEAVE_CTA0_MID_WARPS",
    "WEAVE_CTA0_L_PEER_US",
    "WEAVE_CTA0_L_FLAG_US",
    "WEAVE_CTA0_TAU_US",
    "WEAVE_CTA0_TAU_EXTRA_US",
    "WEAVE_CTA0_GAMMA_US",
    "WEAVE_CTA0_T0_US",
})

SCATTER_EPI: Dict[str, str] = {
    "WEAVE_SCATTER_OWNER": "epilogue_only",
    "WEAVE_SCATTER_STAGING": "reg_2stage",
}
SCATTER_COMM: Dict[str, str] = {
    "WEAVE_SCATTER_OWNER": "comm_only",
    "WEAVE_SCATTER_STAGING": "smem",
}

_FIELD_TO_ENV: Tuple[Tuple[str, str], ...] = (
    ("dispatch_active_sms", "WEAVE_DISPATCH_ACTIVE_SMS"),
    ("scatter_active_sms", "WEAVE_SCATTER_ACTIVE_SMS"),
    ("dispatch_warps", "WEAVE_DISPATCH_WARPS"),
    ("scatter_warps", "WEAVE_SCATTER_WARPS"),
    ("cu_wave_split", "WEAVE_CU_WAVE_SPLIT"),
    ("v_head", "WEAVE_V_HEAD"),
    ("ready_group_size", "WEAVE_READY_GROUP_SIZE"),
    ("scatter_owner", "WEAVE_SCATTER_OWNER"),
    ("precision_mode", "WEAVE_PRECISION_MODE"),
    ("gemm1_config", "WEAVE_GEMM1_CONFIG"),
    ("gemm2_config", "WEAVE_GEMM2_CONFIG"),
    ("reg_pull_bytes", "WEAVE_REG_PULL_BYTES"),
    ("dedup_mode", "WEAVE_DEDUP_MODE"),
    ("scatter_staging", "WEAVE_SCATTER_STAGING"),
)
_ENV_TO_FIELD: Dict[str, str] = {env_k: field for field, env_k in _FIELD_TO_ENV}
_INT_FIELDS: frozenset = frozenset({
    "dispatch_active_sms",
    "scatter_active_sms",
    "dispatch_warps",
    "scatter_warps",
    "v_head",
    "ready_group_size",
    "reg_pull_bytes",
    "dedup_mode",
})
_OFF_STRS: frozenset = frozenset({"0", "off", "false", "no"})
_ON_STRS: frozenset = frozenset({"1", "on", "true", "yes"})


def env_key(env: Mapping[str, Any]) -> str:
    return ";".join(f"{k}={env[k]}" for k in sorted(env))


def normalize_env(env: Mapping[str, Any]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for k, v in env.items():
        if k not in INJECTABLE_KNOBS:
            raise ValueError(f"{k} is not an injectable public Weave knob")
        if v is not None and str(v) != "":
            out[k] = str(v)
    return out


def act_row_bytes(hidden: int, mma_type: str) -> int:
    """Bytes of one dispatched token row (the unit WEAVE_REG_PULL_BYTES must divide)."""
    per_elem = {"fp4xfp4": 0.5, "nvfp4": 0.5, "bf16xbf16": 2.0, "bf16": 2.0}.get(mma_type, 1.0)
    return int(hidden * per_elem)


def sm_fraction(frac: float, hw) -> int:
    """Round ``frac * hw.num_sms`` to ``hw.sm_align`` within ``[sm_align, num_sms]``."""
    align = max(1, int(getattr(hw, "sm_align", 1)))
    nsm = int(hw.num_sms)
    val = int(round(float(frac) * nsm / align)) * align
    return max(align, min(nsm, val))


def _canon_mma_simple(mma_type: str) -> str:
    k = str(mma_type or "").strip().lower()
    return {"0": "fp8xfp4", "fp8xfp4": "fp8xfp4",
            "1": "fp4xfp4", "fp4xfp4": "fp4xfp4", "nvfp4": "fp4xfp4",
            "2": "fp8xfp8", "fp8xfp8": "fp8xfp8", "fp8": "fp8xfp8",
            "3": "bf16", "bf16": "bf16", "bf16xbf16": "bf16"}.get(k, k)


def _parse_gemm_bm_store(val: str) -> Tuple[int, int]:
    parts = [p.strip() for p in str(val or "0").split(":") if p.strip()]
    try:
        bm = int(parts[0]) if len(parts) >= 1 else 0
    except ValueError:
        bm = 0
    try:
        sbm = int(parts[1]) if len(parts) >= 2 else 0
    except ValueError:
        sbm = 0
    return bm, sbm


def static_legal(env: Mapping[str, str], family: str, ep: Optional[int] = None,
                 row_bytes: int = 0, mma_type: str = "",
                 num_experts: int = 0, intermediate_hidden: int = 0) -> Optional[str]:
    """Python mirror of cheap host DG_HOST_ASSERT checks.

    Returns a reason string when ``env`` is rejected up front, else ``None``.
    ``num_experts`` enables the checks that depend on experts-per-rank; 0 skips them.
    """
    warp_split = env.get("WEAVE_WARP_SPLIT")
    if warp_split is not None and warp_split not in ("auto", "0", "0-8", "4-4", "8-0"):
        return "WEAVE_WARP_SPLIT must be auto, 0-8, 4-4, or 8-0"
    owner = env.get("WEAVE_SCATTER_OWNER")
    staging = env.get("WEAVE_SCATTER_STAGING")
    scatter_active = int(env.get("WEAVE_SCATTER_ACTIVE_SMS", "0") or 0)
    scatter_warps = int(env.get("WEAVE_SCATTER_WARPS", "0") or 0)
    mma = _canon_mma_simple(mma_type)
    if family == "blackwell" and mma == "fp8xfp4":
        # plan_v2.hpp shares M and K across both GEMMs. Empty tuple fields
        # are positional ("16::256" sets BK, not STORE_BLOCK_M).
        block_m = block_k = 0
        stores = []
        for key in ("WEAVE_GEMM1_CONFIG", "WEAVE_GEMM2_CONFIG"):
            raw = str(env.get(key, "") or "")
            if raw in ("", "0", "auto"):
                continue
            fields = [0, 0, 0]
            for idx, token in enumerate(raw.split(":")[:3]):
                if not token:
                    continue
                # Match from_chars rather than accepting '+', whitespace or '_'.
                digits = token.removeprefix("-")
                if not (digits.isascii() and digits.isdecimal() and len(digits.lstrip("0")) <= 10):
                    return f"{key} requires an integer {('BLOCK_M', 'STORE_BLOCK_M', 'BLOCK_K')[idx]}"
                value = int(digits.lstrip("0") or "0") * (-1 if token.startswith("-") else 1)
                if not -(1 << 31) <= value < (1 << 31):
                    return f"{key} field {idx} exceeds the host int range"
                fields[idx] = value
            bm, store, bk = fields
            if bm > 0:
                # layout/mega_moe_inference.cuh::kCandidateBlockM
                if bm not in (16, 32, 64, 80, 96, 128, 160, 192, 240, 256):
                    return f"{key} has unsupported BLOCK_M={bm}"
                if block_m and bm != block_m:
                    return "fp8xfp4 requires matching BLOCK_M for both GEMMs"
                block_m = bm
            if store > 0:
                stores.append(store)
            if bk not in (0, 128, 256):
                return f"{key} has unsupported BLOCK_K={bk}"
            if block_k and bk and block_k != bk:
                return "fp8xfp4 requires matching BLOCK_K for both GEMMs"
            block_k = bk or block_k
        # Defaults are legal by construction. Both explicit stores must
        # divide the resolved warp-group tile, even if only GEMM2 sets M.
        for store in stores:
            if store % 8 or (block_m and (block_m // 2) % store):
                return f"STORE_BLOCK_M={store} must be a multiple of 8 and divide BLOCK_M/2"
        # FP8 dispatch uses one byte per hidden element. Zero means unknown.
        if block_k and (row_bytes % block_k or intermediate_hidden % block_k):
            return f"BLOCK_K={block_k} must divide hidden={row_bytes} and intermediate_hidden={intermediate_hidden}"
        if owner not in (None, "0", "epilogue_only"):
            return "v2 fp8xfp4 scatter is epilogue-owned; comm_only has no queue"
        if staging not in (None, "1", "smem"):
            return "v2 fp8xfp4 scatter requires the SMEM transpose"
        if scatter_active != 0 or scatter_warps != 0:
            return "v2 fp8xfp4 has no separate scatter SM/warp subset"
    else:
        if staging in ("smem", "hbm_dedup", "1", "2") and owner in ("epilogue_only", "0"):
            return "staged scatter requires comm_only owner"
        if scatter_active > 0 and owner in ("epilogue_only", "0"):
            return "scatter SM throttle requires comm_only owner"
    rp = int(env.get("WEAVE_REG_PULL_BYTES", "0") or 0)
    if mma == "fp4xfp4" and rp > 0:
        return "WEAVE_REG_PULL_BYTES is not supported by the fp4xfp4 backend"
    allow_8192 = family == "cdna3" and (ep is None or int(ep) >= 16)
    if allow_8192:
        legal_rp = (0, 1024, 2048, 4096, 8192)
    elif family == "blackwell":
        # v2_inference (#174/#135): any 512B multiple in [512, 4096] dividing the token row.
        legal_rp = (0, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096)
    else:
        legal_rp = (0, 1024, 2048, 4096)
    if rp not in legal_rp:
        return "illegal WEAVE_REG_PULL_BYTES"
    if rp and row_bytes and row_bytes % rp:
        return f"WEAVE_REG_PULL_BYTES={rp} does not divide the {row_bytes}-byte token row"
    if family == "blackwell" and mma == "fp8xfp4" and rp > 0:
        dw_rp = int(env.get("WEAVE_DISPATCH_WARPS", "0") or 0)
        if dw_rp == 8 and rp > 2048:
            return f"WEAVE_DISPATCH_WARPS=8 caps WEAVE_REG_PULL_BYTES at 2048 (got {rp})"
        if int(env.get("WEAVE_DEDUP_MODE", "0") or 0) == 1:
            return "WEAVE_DEDUP_MODE=1 requires WEAVE_REG_PULL_BYTES=0 (SMEM-staged pull only)"
    if mma in ("fp4xfp4", "bf16"):
        bm1, sbm1 = _parse_gemm_bm_store(env.get("WEAVE_GEMM1_CONFIG", "0"))
        bm2, sbm2 = _parse_gemm_bm_store(env.get("WEAVE_GEMM2_CONFIG", "0"))
        s1_env = int(env.get("WEAVE_STORE_BLOCK_M_L1", "0") or 0)
        s2_env = int(env.get("WEAVE_STORE_BLOCK_M_L2", "0") or 0)
        sbm1 = s1_env or sbm1
        sbm2 = s2_env or sbm2
        if sbm1 > 0 and sbm2 > 0 and sbm1 != sbm2:
            return f"{mma} requires symmetric STORE_BLOCK_M (got {sbm1} vs {sbm2})"
        b1_env = int(env.get("WEAVE_BLOCK_M_L1", "0") or 0)
        b2_env = int(env.get("WEAVE_BLOCK_M_L2", "0") or 0)
        bm1 = b1_env or bm1
        bm2 = b2_env or bm2
        if mma == "bf16" and bm1 > 0 and bm2 > 0 and bm1 != bm2:
            return f"bf16 does not support decoupled WEAVE_BLOCK_M_L1/L2 ({bm1} vs {bm2})"
        if mma == "fp4xfp4":
            for bm in (bm1, bm2):
                if bm > 0 and bm not in (16, 32, 64, 96, 128, 192):
                    return f"fp4xfp4 BLOCK_M={bm} not in legal set (16, 32, 64, 96, 128, 192)"
        if int(env.get("WEAVE_DISPATCH_WARPS", "0") or 0) == 8:
            return f"{mma} does not support WEAVE_DISPATCH_WARPS=8 (exceeds 64512-register static assert with 2 epilogue warpgroups)"
    for k in ("WEAVE_DISPATCH_WARPS", "WEAVE_SCATTER_WARPS"):
        if int(env.get(k, "0") or 0) not in (0, 4, 8):
            return f"illegal {k}"
    if (family == "blackwell" and mma not in ("fp4xfp4", "bf16")
            and int(env.get("WEAVE_DISPATCH_WARPS", "0") or 0) == 8
            and num_experts and ep and num_experts // ep > 256):
        # Measured, not derived: at E/ep > 256 the kernel takes the kWideExpertTable
        # scheduler path (104 non-epilogue registers instead of 72) and 8 dispatch warps
        # fault with CUDBG_EXCEPTION_WARP_ILLEGAL_INSTR_PARAM. B300 EP2 Kimi-K3
        # (E896, epr 448): bm64+dw8 and bm128+dw8 both faulted; the same knobs at
        # E512 EP2 (epr 256) launched and passed cos on all 43 candidates.
        # Receipt: results/costmodel/ep2_sel/README.md, SEL BOARD 2026-12-07 20:58Z.
        return (f"WEAVE_DISPATCH_WARPS=8 faults on the wide-expert-table scheduler "
                f"(E/ep={num_experts // ep} > 256)")
    if int(env.get("WEAVE_READY_GROUP_SIZE", "0") or 0) not in (0, 1, 2, 4, 8, 16):
        return "illegal WEAVE_READY_GROUP_SIZE"
    if family in ("hopper", "cdna3"):
        g1 = env.get("WEAVE_GEMM1_CONFIG", "0")
        g2 = env.get("WEAVE_GEMM2_CONFIG", "0")
        if ":" in g1 or ":" in g2 or "," in g1 or "," in g2:
            return "SM90/CDNA3 accepts bare BM GEMM configs only"
    if family == "cdna3":
        ws = env.get("WEAVE_CU_WAVE_SPLIT")
        if ws is not None and ws not in ("0", "1", "2", "3", "auto", "0-8", "4-4", "8-0"):
            return "CDNA3 WEAVE_CU_WAVE_SPLIT must be auto, 0-8, 4-4, or 8-0"
    return None


@dataclass(frozen=True)
class WeaveConfig:
    """Immutable per-launch MegaMoE knob configuration."""
    dispatch_active_sms: Optional[int] = None
    scatter_active_sms: Optional[int] = None
    dispatch_warps: Optional[int] = None
    scatter_warps: Optional[int] = None
    cu_wave_split: Optional[str] = None
    v_head: Optional[int] = None
    ready_group_size: Optional[int] = None
    scatter_owner: Optional[str] = None
    precision_mode: Optional[str] = None
    gemm1_config: Optional[str] = None
    gemm2_config: Optional[str] = None
    reg_pull_bytes: Optional[int] = None
    dedup_mode: Optional[int] = None
    scatter_staging: Optional[str] = None
    extra: Tuple[Tuple[str, str], ...] = ()

    @classmethod
    def from_env(cls, mapping: Optional[Mapping[str, Any]], *,
                 allow_extra: bool = False,
                 allow_precision: bool = False,
                 extra_allowed: frozenset = frozenset()) -> "WeaveConfig":
        if not mapping:
            return COMPILED_DEFAULT_CONFIG if cls is WeaveConfig else cls()
        kwargs: Dict[str, Any] = {}
        extra_items: List[Tuple[str, str]] = []
        allowed = PUBLIC_KNOBS if allow_precision else INJECTABLE_KNOBS
        for k, raw in mapping.items():
            if raw is None:
                continue
            val = str(raw).strip()
            if not val:
                continue
            if k == "WEAVE_WARP_SPLIT" and val not in ("auto", "0", "0-8", "4-4", "8-0"):
                raise ValueError("WEAVE_WARP_SPLIT must be auto, 0-8, 4-4, or 8-0")
            field = _ENV_TO_FIELD.get(k)
            if field is not None and (k in allowed or allow_extra):
                if field in _INT_FIELDS:
                    try:
                        kwargs[field] = int(val)
                    except ValueError:
                        raise ValueError(f"{k}={val!r} is not an integer") from None
                else:
                    kwargs[field] = val
            elif allow_extra or k in extra_allowed or k == "WEAVE_WARP_SPLIT":
                extra_items.append((str(k), val))
            else:
                raise ValueError(f"{k} is not an injectable public Weave knob")
        if extra_items:
            extra_items.sort()
            kwargs["extra"] = tuple(extra_items)
        return cls(**kwargs)

    def to_env_dict(self) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for field, env_k in _FIELD_TO_ENV:
            val = getattr(self, field)
            if val is not None:
                out[env_k] = str(val)
        for k, v in self.extra:
            out[k] = v
        return out

    def cache_key(self) -> str:
        return env_key(self.to_env_dict())

    def is_empty(self) -> bool:
        return self is COMPILED_DEFAULT_CONFIG or self == COMPILED_DEFAULT_CONFIG

    def merge(self, override: "WeaveConfig") -> "WeaveConfig":
        if override.is_empty():
            return self
        if self.is_empty():
            return override
        merged = self.to_env_dict()
        merged.update(override.to_env_dict())
        return WeaveConfig.from_env(merged, allow_extra=True, allow_precision=True)

    def to_cpp_config(self):
        return to_cpp_config(self)


COMPILED_DEFAULT_CONFIG = WeaveConfig()

_EXPLICIT_DICT_CACHE: Dict[Tuple[Tuple[Any, Any], ...], WeaveConfig] = {}


def intern_env_config(mapping: Mapping[str, Any]) -> WeaveConfig:
    """Return a cached immutable ``WeaveConfig`` for repeated explicit dict configs.

    Avoids rebuilding ``WeaveConfig`` / ``WeaveLaunchConfig`` / ``Selection`` on every
    explicit launch (e.g. ``config={}`` or candidate sweeps) while staying bounded.
    """
    if not mapping:
        return COMPILED_DEFAULT_CONFIG
    if type(mapping) is dict:
        items = tuple(sorted(mapping.items()))
        try:
            cached = _EXPLICIT_DICT_CACHE.get(items)
        except TypeError:
            cached = None
        else:
            if cached is not None:
                return cached
            built = WeaveConfig.from_env(mapping, allow_extra=True, allow_precision=True)
            if len(_EXPLICIT_DICT_CACHE) >= 256:
                _EXPLICIT_DICT_CACHE.clear()
            _EXPLICIT_DICT_CACHE[items] = built
            return built
    return WeaveConfig.from_env(mapping, allow_extra=True, allow_precision=True)


_CPP_CFG_LOCK = threading.Lock()
_CPP_CFG_CACHE: Dict[WeaveConfig, Any] = {}


def to_cpp_config(cfg: Optional[Any]):
    """Convert ``WeaveConfig`` (or dict / ``_C.WeaveLaunchConfig`` / None) to ``_C.WeaveLaunchConfig``."""
    if type(cfg) is WeaveConfig:
        cached = _CPP_CFG_CACHE.get(cfg)
        if cached is not None:
            return cached
    from .. import _C
    cpp_cls = getattr(_C, "WeaveLaunchConfig", None)
    # The ROCm ``_C`` stub answers every attribute with a raiser function, so "absent"
    # must be decided by type, not by ``is None`` (isinstance() on it raises TypeError).
    if not isinstance(cpp_cls, type):
        return None
    if cfg is None:
        return cpp_cls.startup_env()
    if isinstance(cfg, cpp_cls):
        return cfg
    if not isinstance(cfg, WeaveConfig):
        if isinstance(cfg, Mapping):
            cfg = WeaveConfig.from_env(cfg, allow_extra=True, allow_precision=True)
        else:
            raise TypeError(f"expected WeaveConfig, dict, or _C.WeaveLaunchConfig; got {type(cfg).__name__}")
    with _CPP_CFG_LOCK:
        cached = _CPP_CFG_CACHE.get(cfg)
        if cached is not None:
            return cached
        built = cpp_cls() if cfg.is_empty() else cpp_cls(cfg.to_env_dict())
        _CPP_CFG_CACHE[cfg] = built
        return built


from ._startup_env import StartupEnv, capture_startup_env, get_startup_env, manual_env_keys, os  # noqa: E402,F401


# Captured ONCE at import time; runtime selection never re-reads or mutates the environment.
_STARTUP_ENV: StartupEnv = capture_startup_env()
