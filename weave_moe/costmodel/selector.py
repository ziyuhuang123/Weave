# ==============================================================================
# Cost Model 运行时选参入口（weave_moe/costmodel/selector.py）
# - 根据真实路由直方图和跨卡数据量，调用统一 4 步公式选出最快核配置
# - 优先走纯 C++ 选参核，结果与 Python 参考实现逐 bit 一致
# ==============================================================================
"""Cross-rank-consistent runtime variant selector (cost-model only, no thresholds/cold-start).

Invariants: every eager call exchanges lockstep identity before using a decision; CUDA-graph
capture issues zero collectives and only replays an eagerly pre-validated pin; caches are weak
per-buffer maps so a freed buffer address can never inherit another buffer's plan.
"""
from __future__ import annotations

import threading
import warnings
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from ..mega import agreement, planload
from . import model as costmodel
try:
    from ..mega import hostfast
except ImportError:
    # hostfast is optional (synthetic test fixtures may omit it); hooks no-op when absent.
    hostfast = None
from ..mega.config import COMPILED_DEFAULT_CONFIG, StartupEnv, WeaveConfig, get_startup_env
from .model import SelectionExplanation  # noqa: F401
from ..mega.fingerprint import HardwareFingerprint, query_fingerprint
from ..mega.periodic import PeriodicEngine
from ..backends.nv.v2 import buffer_kernel_base  # re-exported: the single mapping both sides must use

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
    hwmodel: Optional[Dict[str, Any]] = None  # hwmodel bundle: hp/hw/variants/dims/guard_residual
    path_str: str = ""
    default_preferred: bool = False  # owns zero-env default vs op__/mt__
@dataclass
class _SiteState:
    pinned: Optional[Selection] = None
    pinned_meta: Optional[Tuple[Any, ...]] = None
    eager_ready: bool = False
    pinned_verified: bool = False
    _pin_fast: Any = None
@dataclass
class _BufferState:
    sites: Dict[Any, _SiteState]
    agreed: Dict[str, str]  # mma_type -> plan agreed across ranks (one collective per buffer/mma_type)
    resolved: Dict[str, Tuple[str, Optional[_LoadedProfile], str]]  # cached after agreement succeeds
    protocol: Dict[str, str] = field(default_factory=dict)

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
        self._no_profile_digest: Dict[Tuple[Any, ...], str] = {}
        self._manual_plan = self._env.manual_config.cache_key()
        self._lockstep_verify = agreement.lockstep_verify_enabled()
        self._buffer_sites: "weakref.WeakKeyDictionary[Any, _BufferState]" = weakref.WeakKeyDictionary()
        self._periodic = PeriodicEngine()
        self._hf_bufs: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()
        self._clear_gen = 0

    @property
    def startup_env(self) -> StartupEnv: return self._env

    def clear(self) -> None:
        with self._lock:
            self._hw_cache.clear(); self._profiles.clear(); self._hw_plans.clear()
            self._no_profile_digest.clear(); self._buffer_sites.clear()
            self._periodic.clear()
            self._clear_gen += 1
            if hostfast is not None: hostfast.drop_selector(self)

    def _get_hw(self, sym_buffer) -> HardwareFingerprint:
        ep = int(sym_buffer.group.size())
        dev_idx = _device_index(sym_buffer)
        key = (ep, dev_idx)
        with self._lock:
            hw = self._hw_cache.get(key)
        if hw is None:
            hw = self._hw_querier(ep, dev_idx) if dev_idx is not None else self._hw_querier(ep)
            with self._lock: self._hw_cache[key] = hw
        return hw

    def _get_buffer_state(self, sym_buffer, *, create: bool) -> Optional[_BufferState]:
        c = getattr(sym_buffer, "_weave_sel_bs", None)
        if c is not None and c[0] is self and c[1] == self._clear_gen: return c[2]
        bs = self._buffer_sites.get(sym_buffer)
        if bs is None:
            if not create: return None
            with self._lock:
                bs = self._buffer_sites.get(sym_buffer)
                if bs is None: bs = _BufferState({}, {}, {}, {}); self._buffer_sites[sym_buffer] = bs
        try: sym_buffer._weave_sel_bs = (self, self._clear_gen, bs)
        except (AttributeError, TypeError): pass
        return bs

    def _get_site_state(self, sym_buffer, site: Any, *, create: bool) -> Optional[_SiteState]:
        bs = self._get_buffer_state(sym_buffer, create=create)
        if bs is None: return None
        state = bs.sites.get(site)
        if state is not None or not create: return state
        with self._lock:
            state = bs.sites.get(site)
            if state is None: state = _SiteState(); bs.sites[site] = state
            return state

    def pin(self, sym_buffer, config: WeaveConfig, *, site: Any = None, variant: Optional[str] = None,
            bucket: Optional[int] = None, precision: Optional[str] = None, mma_type: Optional[str] = None,
            num_global_tokens: Optional[int] = None, global_tokens: Optional[int] = None,
            S: Optional[int] = None) -> Selection:
        """Bind the exact (site, bucket, precision, config, S) tuple that capture verifies."""
        # Partial pins cannot guard CUDA-graph replay (no collective runs inside capture).
        prec = precision if precision is not None else mma_type
        gt = num_global_tokens if num_global_tokens is not None else (global_tokens if global_tokens is not None else S)
        if (bucket is None or prec is None or gt is None or isinstance(gt, bool)
                or not isinstance(gt, int) or gt <= 0):
            raise RuntimeError("Incomplete graph selection metadata: pin() must bind bucket, precision and positive integer S")
        state = self._get_site_state(sym_buffer, site, create=True); assert state is not None
        state.pinned = sel = Selection(config=config, source="explicit", variant=variant)
        state.pinned_meta = agreement.pin_meta(site, bucket, prec, config, gt)
        state.eager_ready = state.pinned_verified = False  # manual pins require verify_pins() before capture
        state._pin_fast = None
        return sel
    def verify_pins(self, sym_buffer=None, group=None, *, dist=None) -> None:
        agreement.verify_pins(self, sym_buffer, group, dist=dist)
    def _load_profile(self, hw: HardwareFingerprint, sym_buffer, mma_type: str) -> Optional[_LoadedProfile]:
        return planload.costmodel_plan(self._env, hw, sym_buffer, mma_type, self._lock, self._profiles)

    def _plan(self, sym_buffer, mma_type: str) -> Tuple[str, str, Optional[_LoadedProfile]]:
        """Decide rank-local plan without collectives (local errors become agreed 'error' plans)."""
        if self._env.manual_keys:
            return "manual", f"{self._manual_plan}|kb={buffer_kernel_base(sym_buffer)}|mma={mma_type}", None
        if not self._env.costmodel_enabled:
            return "disabled", f"kb={buffer_kernel_base(sym_buffer)}|mma={mma_type}", None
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
        """Hardware-model plan (no per-model calibration) plus LOO distrust evidence."""
        return planload.hwmodel_plan(self._env, hw, sym_buffer, mma_type,
                                     buffer_kernel_base(sym_buffer), self._lock, self._hw_plans)

    def select(self, sym_buffer, num_tokens: int, mma_type: str, *,
               site: Any = None, config: Optional[WeaveConfig] = None,
               num_global_tokens: Optional[int] = None, tokens_uniform: Optional[bool] = None,
               defer_sample: bool = False, is_capturing: Optional[bool] = None) -> Selection:
        """Choose the immutable ``WeaveConfig`` for one MegaMoE step."""
        # Production (WEAVE_LOCKSTEP_VERIFY=0): capture 0, explicit 0, cached auto 0, first auto 1.
        # Debug (WEAVE_LOCKSTEP_VERIFY=1): capture 0, explicit/cached auto 1, first auto 2.
        if num_global_tokens is None or (type(num_global_tokens) is int and num_global_tokens > 0):
            _e = None
        else:
            _s, _e = agreement.coerce_global_tokens(num_global_tokens)
            if _e is None: num_global_tokens = _s
        capturing = _is_stream_capturing(sym_buffer) if is_capturing is None else is_capturing
        if capturing:
            return agreement.select_capturing(self, sym_buffer, num_tokens, mma_type, site=site,
                config=config, num_global_tokens=num_global_tokens, selection_cls=Selection,
                default_config=COMPILED_DEFAULT_CONFIG)
        lockstep = self._lockstep_verify
        if config is not None:
            if hostfast is not None: hostfast.pull_if_pending(self, sym_buffer)
            self._periodic.wait_if_side_inflight(sym_buffer)
            bs = self._get_buffer_state(sym_buffer, create=True); assert bs is not None
            if lockstep:
                digest = agreement.config_plan_digest(config, kernel_base=buffer_kernel_base(sym_buffer))
                agreement.agree_lockstep(sym_buffer, mma_type, "explicit", digest, bs.agreed, site=site,
                    bucket=int(num_tokens), precision=mma_type, global_tokens=num_global_tokens, tokens_uniform=tokens_uniform)
            elif _e is not None:
                raise RuntimeError(f"Weave runtime selection rejected num_global_tokens: {_e}")
            sel = agreement.cached_explicit_selection(Selection, config)
            sp = bs.sites.get(site)
            if sp is None or sp._pin_fast != (sel, int(num_tokens), mma_type, num_global_tokens, lockstep):
                agreement.record_pin(self, sym_buffer, site, sel, int(num_tokens), mma_type, num_global_tokens, verified=lockstep)
            return sel
        bs = self._get_buffer_state(sym_buffer, create=True); assert bs is not None
        hit = bs.resolved.get(mma_type)
        if hit is not None:
            if lockstep:
                agreement.agree_lockstep(sym_buffer, mma_type, "auto",
                    agreement.protocol_plan(bs, mma_type, hit), site=site,
                    bucket=int(num_tokens), precision=mma_type,
                    global_tokens=num_global_tokens, tokens_uniform=tokens_uniform)
            elif _e is not None:
                raise RuntimeError(f"Weave runtime selection rejected num_global_tokens: {_e}")
            if hostfast is not None:
                fast = hostfast.try_fast(self, sym_buffer, site, num_tokens, num_global_tokens, mma_type)
                if fast is not None:
                    sp = bs.sites.get(site)
                    if sp is None or sp._pin_fast != (fast, num_tokens, mma_type, num_global_tokens, lockstep):
                        agreement.record_pin(self, sym_buffer, site, fast, int(num_tokens), mma_type,
                                             num_global_tokens, verified=lockstep)
                    return fast
        else:
            source, digest, loaded = self._plan(sym_buffer, mma_type)
            agreement.agree(sym_buffer, mma_type, source, digest, bs.agreed, global_tokens=num_global_tokens)
            if source == "error":
                raise RuntimeError(f"Weave runtime selection failed identically on all ranks: {digest}")
            plan_id = f"{source}|{digest}"; bs.protocol[mma_type] = plan_id
            if lockstep:
                agreement.agree_lockstep(sym_buffer, mma_type, "auto", plan_id, site=site,
                    bucket=int(num_tokens), precision=mma_type,
                    global_tokens=num_global_tokens, tokens_uniform=tokens_uniform)
            dpath = (planload.distrust_doc_path(self._env, self._get_hw(sym_buffer), sym_buffer, mma_type)
                     if source == "hwmodel" and loaded is None else "")
            hit = (source, loaded, dpath); bs.resolved[mma_type] = hit
        source, loaded, dpath = hit
        if hostfast is not None: hostfast.pull_if_pending(self, sym_buffer)
        if source == "manual" or loaded is None:
            self._periodic.wait_if_side_inflight(sym_buffer)
            sel = (Selection(config=self._env.manual_config, source="manual") if source == "manual"
                   else Selection(config=COMPILED_DEFAULT_CONFIG, source=source, profile_path=dpath or None))
            agreement.record_pin(self, sym_buffer, site, sel, int(num_tokens), mma_type,
                                 num_global_tokens, verified=lockstep)
            return sel
        state = bs.sites.get(site) or self._get_site_state(sym_buffer, site, create=True); assert state is not None
        cfg, src, var_name, pred_us, age, sstep = self._periodic.select(
            sym_buffer, site, int(num_tokens), num_global_tokens, loaded,
            lag=self._env.effective_lag, defer_sample=defer_sample)
        sel = Selection(COMPILED_DEFAULT_CONFIG if cfg is None else cfg, src, loaded.path_str,
                        var_name, pred_us, age, sstep)
        agreement.record_pin(self, sym_buffer, site, sel, int(num_tokens), mma_type,
                             num_global_tokens, verified=lockstep)
        if hostfast is not None: hostfast.sync_after_select(self, sym_buffer, site, mma_type, sel, loaded, state)
        return sel

    def record_sample(self, sym_buffer, num_tokens: int, *, site: Any = None) -> None:
        """Complete deferred post-kernel routing sample for ``(sym_buffer, site)``."""
        b = self._periodic._get_existing_buf(sym_buffer)
        if b is None or not b.pending_sites or site not in b.pending_sites: return
        if hostfast is not None: hostfast.pull_if_pending(self, sym_buffer)
        self._periodic.record_sample(sym_buffer, site, int(num_tokens))
        if hostfast is not None: hostfast.sync_after_record(self, sym_buffer, site)
_SELECTOR: Optional[RuntimeSelector] = None
def get_runtime_selector() -> RuntimeSelector:
    global _SELECTOR; _SELECTOR = _SELECTOR or RuntimeSelector()
    return _SELECTOR
def select_launch_config(sym_buffer, num_tokens: int, mma_type: str, *, site: Any = None,
                         config: Optional[WeaveConfig] = None, num_global_tokens: Optional[int] = None,
                         defer_sample: bool = False, is_capturing: Optional[bool] = None,
                         tokens_uniform: Optional[bool] = None) -> Selection:
    return get_runtime_selector().select(sym_buffer, num_tokens, mma_type, site=site, config=config,
                                         num_global_tokens=num_global_tokens, defer_sample=defer_sample,
                                         is_capturing=is_capturing, tokens_uniform=tokens_uniform)
