"""Cross-rank-consistent runtime variant selector (cost model only).

Invariants: cost-model only (no threshold rules/cold-start); returns immutable ``WeaveConfig``
(never mutates ``os.environ``); per-(buffer, site) state in ``WeakKeyDictionary`` (GC-safe);
fixed-lag all-reduced features (independent of rank-local tokens/clock); cross-rank branch
agreement before collectives; CUDA graph capture uses pinned config only.
"""
from __future__ import annotations

import threading
import warnings
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from . import agreement, costmodel, planload
try:
    from . import hostfast
except ImportError:
    hostfast = None
from .config import COMPILED_DEFAULT_CONFIG, StartupEnv, WeaveConfig, get_startup_env
from .hwmodel import SelectionExplanation  # noqa: F401
from .fingerprint import HardwareFingerprint, query_fingerprint
from .periodic import PeriodicEngine
from .v2 import buffer_kernel_base  # re-exported: the single mapping both sides must use


def explain_selection(*a, **kw):
    from . import explain as _e; return _e.explain_selection(*a, **kw)
def explain_last_selection(*a, **kw):
    from . import explain as _e; return _e.explain_last_selection(*a, **kw)
try:
    from ..exceptions import WeaveCalibrationWarning
except ImportError:
    WeaveCalibrationWarning = RuntimeWarning  # type: ignore[misc,assignment]


@dataclass(frozen=True)
class Selection:
    config: WeaveConfig
    source: str
    profile_path: Optional[str] = None
    variant: Optional[str] = None
    predicted_us: Optional[float] = None
    features_age: Optional[int] = None
    sample_step: Optional[int] = None


@dataclass
class _LoadedProfile:
    profile: costmodel.OpProfile
    path: Path
    bms: Tuple[int, ...]
    variant_configs: Dict[str, WeaveConfig]
    digest: str
    coeff_table: costmodel.CoeffTable
    variant_list: Tuple[WeaveConfig, ...]
    # dict(hp=HwParams, hw=HwProfile, variants=[Variant], dims={...}, guard_residual=float).
    hwmodel: Optional[Dict[str, Any]] = None
    path_str: str = ""
    default_preferred: bool = False     # GOAL_SCHB: owns the zero-env default vs op__/mt__


@dataclass
class _SiteState:
    pinned: Optional[Selection] = None
    pinned_mma_type: Optional[str] = None
    pinned_global_tokens: Optional[int] = None


@dataclass
class _BufferState:
    sites: Dict[Any, _SiteState]
    # mma_type -> the plan every rank agreed on (one collective per buffer/mma_type)
    agreed: Dict[str, str]
    # mma_type -> (source, loaded) cached once agreement succeeds
    resolved: Dict[str, Tuple[str, Optional[_LoadedProfile]]]
    # mma_type -> immutable selection mode ("auto" | "explicit") bound on first eager call
    modes: Dict[str, str] = field(default_factory=dict)

_WARNED: set = set()
_IS_CAPTURING_FN: Any = None

def _warn_once(msg: str) -> None:
    if msg not in _WARNED:
        _WARNED.add(msg); warnings.warn(msg, WeaveCalibrationWarning, stacklevel=3)

def _is_stream_capturing(sym_buffer) -> bool:
    global _IS_CAPTURING_FN
    if not getattr(getattr(sym_buffer, "topk_idx", None), "is_cuda", False):
        return False
    if _IS_CAPTURING_FN is None:
        import torch
        _IS_CAPTURING_FN = getattr(getattr(torch, "cuda", None), "is_current_stream_capturing", False)
    return bool(_IS_CAPTURING_FN()) if _IS_CAPTURING_FN else False

def _device_index(sym_buffer) -> Optional[int]:
    dev = getattr(getattr(sym_buffer, "topk_idx", None), "device", None)
    idx = getattr(dev, "index", None) if getattr(dev, "type", None) == "cuda" else None
    return None if idx is None else int(idx)


class RuntimeSelector:
    """Per-process cost-model selector managing per-(buffer, site) state."""

    def __init__(self, startup_env: Optional[StartupEnv] = None, hw_querier=None):
        self._env = startup_env if startup_env is not None else get_startup_env()
        self._hw_querier = query_fingerprint if hw_querier is None else hw_querier
        self._lock = threading.Lock()
        self._hw_cache: Dict[Tuple[int, Optional[int]], HardwareFingerprint] = {}
        self._profiles: Dict[Tuple[Any, ...], Optional[_LoadedProfile]] = {}
        # hwmodel plans cache (loaded plan, LOO distrust evidence) separately from costmodel.
        self._hw_plans: Dict[Tuple[Any, ...], Tuple[Optional[_LoadedProfile], Optional[Dict[str, Any]]]] = {}
        self._no_profile_digest: Dict[Tuple[str, int], str] = {}
        self._manual_plan = self._env.manual_config.cache_key()
        self._buffer_sites: "weakref.WeakKeyDictionary[Any, _BufferState]" = weakref.WeakKeyDictionary()
        self._periodic = PeriodicEngine()
        self._hf_bufs: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()

    @property
    def startup_env(self) -> StartupEnv: return self._env

    def clear(self) -> None:
        with self._lock:
            self._hw_cache.clear(); self._profiles.clear(); self._hw_plans.clear()
            self._no_profile_digest.clear(); self._buffer_sites.clear(); self._periodic.clear()
            if hostfast is not None:
                hostfast.drop_selector(self)

    def _get_hw(self, sym_buffer) -> HardwareFingerprint:
        ep, dev_idx = int(sym_buffer.group.size()), _device_index(sym_buffer)
        key = (ep, dev_idx)
        with self._lock:
            hw = self._hw_cache.get(key)
        if hw is None:
            hw = self._hw_querier(ep, dev_idx) if dev_idx is not None else self._hw_querier(ep)
            with self._lock:
                self._hw_cache[key] = hw
        return hw

    def _get_buffer_state(self, sym_buffer, *, create: bool) -> Optional[_BufferState]:
        bs = self._buffer_sites.get(sym_buffer)
        if bs is not None or not create:
            return bs
        with self._lock:
            bs = self._buffer_sites.get(sym_buffer)
            if bs is None:
                bs = _BufferState(sites={}, agreed={}, resolved={})
                self._buffer_sites[sym_buffer] = bs
            return bs

    def _get_site_state(self, sym_buffer, site: Any, *, create: bool) -> Optional[_SiteState]:
        bs = self._get_buffer_state(sym_buffer, create=create)
        if bs is None:
            return None
        state = bs.sites.get(site)
        if state is not None or not create:
            return state
        with self._lock:
            return bs.sites.setdefault(site, _SiteState())

    def pin(self, sym_buffer, config: WeaveConfig, *, site: Any = None,
            variant: Optional[str] = None, mma_type: Optional[str] = None,
            num_global_tokens: Optional[int] = None) -> Selection:
        sel = Selection(config=config, source="explicit", variant=variant)
        state = self._get_site_state(sym_buffer, site, create=True)
        assert state is not None
        state.pinned, state.pinned_mma_type = sel, mma_type
        state.pinned_global_tokens = None if num_global_tokens is None else int(num_global_tokens)
        return sel

    def _load_profile(self, hw: HardwareFingerprint, sym_buffer, mma_type: str) -> Optional[_LoadedProfile]:
        return planload.costmodel_plan(self._env, hw, sym_buffer, mma_type,
                                       self._lock, self._profiles)

    def _plan(self, sym_buffer, mma_type: str) -> Tuple[str, str, Optional[_LoadedProfile]]:
        """What this rank would do, decided without touching any collective."""
        if self._env.manual_keys:
            return "manual", self._manual_plan, None
        if not self._env.costmodel_enabled:
            return "disabled", "", None
        try:
            hw = self._get_hw(sym_buffer)
            loaded = None if self._env.costmodel_force_hwmodel else self._load_profile(hw, sym_buffer, mma_type)
        except Exception as exc:
            return "error", f"{type(exc).__name__}: {exc}", None
        if loaded is not None:
            return "costmodel", loaded.digest, loaded
        return planload.fallback_plan(self._env, hw, sym_buffer, mma_type, self._lock,
                                      self._hw_plans, self._no_profile_digest)

    def _load_hwmodel(self, hw: HardwareFingerprint, sym_buffer, mma_type: str
                      ) -> Tuple[Optional[_LoadedProfile], Optional[Dict[str, Any]]]:
        kb = buffer_kernel_base(sym_buffer)
        return planload.hwmodel_plan(self._env, hw, sym_buffer, mma_type, kb, self._lock, self._hw_plans)

    def select(self, sym_buffer, num_tokens: int, mma_type: str, *,
               site: Any = None, config: Optional[WeaveConfig] = None,
               num_global_tokens: Optional[int] = None,
               defer_sample: bool = False, is_capturing: Optional[bool] = None) -> Selection:
        """Choose the immutable ``WeaveConfig`` for one MegaMoE step."""
        capturing = _is_stream_capturing(sym_buffer) if is_capturing is None else is_capturing
        bs_peek = self._get_buffer_state(sym_buffer, create=False)
        if hostfast is not None and config is None and not capturing:
            if bs_peek is None or bs_peek.modes.get(mma_type) != "explicit":
                fast = hostfast.try_fast(self, sym_buffer, site, num_tokens, num_global_tokens, mma_type)
                if fast is not None:
                    return fast
        if config is not None:
            if not capturing:
                bs = self._get_buffer_state(sym_buffer, create=True)
                assert bs is not None
                self._periodic.wait_if_side_inflight(sym_buffer)
                agreement.verify_explicit_eager(
                    sym_buffer, mma_type, config, bs, buffer_kernel_base(sym_buffer), num_global_tokens)
                sel = Selection(config=config, source="explicit")
                self.pin(sym_buffer, config, site=site, mma_type=mma_type, num_global_tokens=num_global_tokens)
                return sel
            agreement.verify_capture_explicit(sym_buffer, mma_type, site, config, bs_peek)
            return Selection(config=config, source="explicit")
        if capturing:
            bs = self._get_buffer_state(sym_buffer, create=False)
            state = bs.sites.get(site) if bs is not None else None
            if state is not None and state.pinned is not None:
                agreement.verify_capture_pinned(state, mma_type, site, num_global_tokens)
                p = state.pinned
                return Selection(config=p.config, source="graph_pinned", profile_path=p.profile_path,
                                 variant=p.variant, predicted_us=p.predicted_us)
            if self._env.manual_keys:
                return Selection(config=self._env.manual_config, source="manual")
            if (int(sym_buffer.group.size()) > 1 and self._env.costmodel_enabled
                    and (bs is None or mma_type not in bs.agreed)):
                raise RuntimeError(
                    "CUDA graph capture on a multi-rank buffer before any eager warmup or pin() "
                    "is disallowed (would deadlock if another rank is not capturing); "
                    "run at least one eager step or call selector.pin() on all ranks first")
            return Selection(config=COMPILED_DEFAULT_CONFIG, source="compiled_default")
        bs = self._get_buffer_state(sym_buffer, create=True)
        assert bs is not None
        if bs.modes.get(mma_type) == "explicit":
            agreement.reject_explicit_to_auto_switch(sym_buffer, mma_type, bs, num_global_tokens)
        hit = bs.resolved.get(mma_type)
        if hit is None:
            source, digest, loaded = self._plan(sym_buffer, mma_type)
            agreement.agree(sym_buffer, mma_type, source, digest, bs.agreed, global_tokens=num_global_tokens)
            if source == "error":
                raise RuntimeError(f"Weave runtime selection failed identically on all ranks: {digest}")
            dpath = (planload.distrust_doc_path(self._env, self._get_hw(sym_buffer), sym_buffer, mma_type)
                     if source == "hwmodel" and loaded is None else "")
            hit = (source, loaded, dpath)
            bs.resolved[mma_type] = hit
            bs.modes[mma_type] = "auto"
        source, loaded, dpath = hit
        if source == "manual":
            self._periodic.wait_if_side_inflight(sym_buffer)
            return Selection(config=self._env.manual_config, source="manual")
        if loaded is None:
            self._periodic.wait_if_side_inflight(sym_buffer)
            return Selection(config=COMPILED_DEFAULT_CONFIG, source=source, profile_path=dpath or None)
        state = bs.sites.get(site) or self._get_site_state(sym_buffer, site, create=True)
        assert state is not None
        cfg, src, var_name, pred_us, age, sstep = self._periodic.select(
            sym_buffer, site, int(num_tokens), num_global_tokens, loaded,
            lag=self._env.effective_lag, defer_sample=defer_sample)
        sel = Selection(COMPILED_DEFAULT_CONFIG if cfg is None else cfg, src, loaded.path_str,
                        var_name, pred_us, age, sstep)
        state.pinned, state.pinned_mma_type = sel, mma_type
        state.pinned_global_tokens = None if num_global_tokens is None else int(num_global_tokens)
        if hostfast is not None:
            hostfast.sync_after_select(self, sym_buffer, site, mma_type, sel, loaded, state)
        return sel

    def record_sample(self, sym_buffer, num_tokens: int, *, site: Any = None) -> None:
        """Complete deferred post-kernel routing sample for ``(sym_buffer, site)``."""
        b = self._periodic._bufs.get(sym_buffer)
        pending = b is not None and site in b.pending_sites
        self._periodic.record_sample(sym_buffer, site, int(num_tokens))
        if pending and hostfast is not None:
            hostfast.sync_after_record(self, sym_buffer, site)


_SELECTOR: Optional[RuntimeSelector] = None


def get_runtime_selector() -> RuntimeSelector:
    global _SELECTOR
    if _SELECTOR is None:
        _SELECTOR = RuntimeSelector()
    return _SELECTOR


def select_launch_config(sym_buffer, num_tokens: int, mma_type: str, *,
                         site: Any = None, config: Optional[WeaveConfig] = None,
                         num_global_tokens: Optional[int] = None,
                         defer_sample: bool = False, is_capturing: Optional[bool] = None) -> Selection:
    return get_runtime_selector().select(sym_buffer, num_tokens, mma_type, site=site,
                                         config=config, num_global_tokens=num_global_tokens,
                                         defer_sample=defer_sample, is_capturing=is_capturing)
