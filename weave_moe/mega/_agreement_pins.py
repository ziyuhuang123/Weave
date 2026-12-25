"""Plan digests and pin-verification helpers for cross-rank selection agreement."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any, Dict, Optional, Tuple


def plan_digest(profile: Optional[Any], hw_id: str, lag: int) -> str:
    """Canonical identity of everything that steers selection on this rank.

    Called once per loaded profile (the result is stored on ``_LoadedProfile``),
    never per step: serialising the whole profile is far too slow for that.
    """
    body = "no-profile" if profile is None else json.dumps(profile.to_dict(), sort_keys=True)
    return hashlib.sha256(f"{hw_id}|lag={int(lag)}|{body}".encode("utf-8")).hexdigest()[:32]


def no_plan_digest(hw_id: str, lag: int, dims: Dict[str, Any], kernel_base: str,
                   suffix: str = "") -> str:
    """Shape-aware identity for the plans that load no document.

    A distrust fallback or a bare compiled default still launches a shape-specific
    collective kernel, so its digest must not collapse every shape onto one constant.
    """
    shape = {k: dims[k] for k in ("E", "K", "H", "I", "shared", "mma_type", "ep") if k in dims}
    body = {"kind": "no-plan", "hw_id": str(hw_id), "lag": int(lag),
            "kernel_base": str(kernel_base), "shape": shape}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32] + suffix


def config_plan_digest(config: Any, *, kernel_base: str = "") -> str:
    """Canonical identity of an explicit / manual / pinned ``WeaveConfig``.

    An explicit config bypassed agreement entirely, so two ranks could pass different
    pinned knobs and launch different collective kernels with no diagnostic.
    """
    if config is None:
        body: Dict[str, Any] = {"kind": "config", "config": None}
    elif isinstance(config, Mapping):
        body = {"kind": "config", "config": dict(config), "kernel_base": str(kernel_base)}
    else:
        key = getattr(config, "cache_key", None)
        body = {"kind": "config",
                "config": key() if callable(key) else dict(getattr(config, "env", {}) or {}),
                "kernel_base": str(kernel_base)}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def agree_config(sym_buffer, mma_type: str, source: str, config: Any, cache: Dict[str, str],
                 *, kernel_base: str = "", global_tokens: Optional[int] = None) -> None:
    """Cross-rank identity exchange for an explicit / manual / pinned launch config.

    An explicit config is supplied per call and may change after warmup, so it is
    verified in lockstep on EVERY eager call (``mutable=True``) rather than skipped on
    a local cache hit.  This is only reached in eager mode (the selector guards it with
    ``not capturing``), so it never issues a collective during CUDA-graph capture.
    """
    from .agreement import agree
    agree(sym_buffer, mma_type, source, config_plan_digest(config, kernel_base=kernel_base),
          cache, global_tokens=global_tokens, key=f"{source}:{mma_type}",
          mutable=(source == "explicit"))


def _buf_digest(buf: Any) -> str:
    """Binary identity of a packed coefficient buffer (exact bytes, no float repr drift)."""
    if buf is None:
        return ""
    try:
        raw = memoryview(buf).tobytes()
    except (TypeError, ValueError):
        raw = json.dumps(list(buf), sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def hwmodel_plan_digest(*, hw_id: str, lag: int, dims: Dict[str, Any],
                        doc: Dict[str, Any], l0: Optional[Any],
                        curve_docs: Any, candidates: Any,
                        guard_residual: float, default_preferred: bool,
                        kernel_base: str, table: Optional[Any] = None) -> str:
    """Canonical identity of a *hardware-model* plan.

    ``plan_digest(None, ...)`` collapses every hwmodel plan onto one constant, so five
    different B300 EP4 shapes agreed on the same string while launching different
    collective kernels.  This covers everything that actually steers the choice:
    the model shape, the effective hwmodel document, the L0 hardware profile, the
    measured GEMM curves, the ordered candidate list with its configs, the guard
    parameters, the kernel base and the lag.
    """
    shape = {k: dims[k] for k in ("E", "K", "H", "I", "shared", "mma_type", "ep") if k in dims}
    body: Dict[str, Any] = {
        "kind": "hwmodel",
        "hw_id": str(hw_id),
        "lag": int(lag),
        "kernel_base": str(kernel_base),
        "shape": shape,
        "hwmodel_doc": doc,
        "l0": None if l0 is None else l0.to_dict(),
        "curves": list(curve_docs),
        "candidates": [[str(name), dict(cfg)] for name, cfg in candidates],
        "guard_residual": float(guard_residual),
        "default_preferred": bool(default_preferred),
    }
    if table is not None:
        body["table"] = {
            "layout": str(getattr(table, "layout", "")),
            "names": list(getattr(table, "names", ())),
            "bms": list(getattr(table, "bms", ())),
            "default_idx": int(getattr(table, "default_idx", -1)),
            "guards": list(getattr(table, "guards", ())),
            "params": _buf_digest(getattr(table, "params_buf", None)),
            "meta": _buf_digest(getattr(table, "meta_buf", None)),
            "adtab": _buf_digest(getattr(table, "adtab_buf", None)),
            "curve": _buf_digest(getattr(table, "curve_buf", None)),
        }
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def config_key(config: Any) -> str:
    if config is None:
        return "none"
    key = getattr(config, "cache_key", None)
    if callable(key):
        try:
            return str(key())
        except Exception:
            pass
    return repr(config)


_EXPLICIT_SEL_CACHE: Dict[Tuple[type, Any], Any] = {}


def cached_explicit_selection(selection_cls: type, config: Any) -> Any:
    """Return a cached immutable ``Selection`` for repeated explicit configs."""
    key = (selection_cls, config)
    try:
        hit = _EXPLICIT_SEL_CACHE.get(key)
    except TypeError:
        return selection_cls(config=config, source="explicit")
    if hit is not None:
        return hit
    sel = selection_cls(config=config, source="explicit")
    if len(_EXPLICIT_SEL_CACHE) >= 256:
        _EXPLICIT_SEL_CACHE.clear()
    _EXPLICIT_SEL_CACHE[key] = sel
    return sel


def same_config(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is b
    key = getattr(a, "cache_key", None)
    if callable(key):
        try:
            return config_key(a) == config_key(b)
        except Exception:
            pass
    return a == b


def pin_meta(site: Any, num_tokens: Any, mma_type: str, config: Any,
             num_global_tokens: Optional[int],
             *, partial: bool = False) -> Optional[Tuple[Any, ...]]:
    if partial:
        return (
            site,
            None if num_tokens is None else int(num_tokens),
            None if mma_type is None else str(mma_type),
            config_key(config),
            None if num_global_tokens is None else int(num_global_tokens),
        )
    return (site, int(num_tokens), str(mma_type), config_key(config),
            None if num_global_tokens is None else int(num_global_tokens))


def record_pin(selector, sym_buffer, site: Any, sel: Any, num_tokens: int,
               mma_type: str, num_global_tokens: Optional[int], *,
               verified: bool = False) -> None:
    from .agreement import coerce_global_tokens
    state = selector._get_site_state(sym_buffer, site, create=True)
    if state is None:
        return
    fast_key = (sel, num_tokens, mma_type, num_global_tokens, bool(verified))
    if getattr(state, "_pin_fast", None) == fast_key:
        return
    # pin_meta depends only on (site, bucket, precision, sel.config, S) — not on
    # sample_step / predicted_us. Reuse it across H3 identical-routing refreshes.
    meta_key = (sel.config, num_tokens, mma_type, num_global_tokens, bool(verified))
    if (getattr(state, "_pin_meta_fast", None) == meta_key
            and state._pin_fast is not None
            and state.pinned_meta is not None):
        state.pinned = sel
        state._pin_fast = fast_key
        return
    s_val, s_err = coerce_global_tokens(num_global_tokens)
    s_norm = s_val if s_err is None else num_global_tokens
    state.pinned = sel
    state.pinned_meta = pin_meta(site, num_tokens, mma_type, sel.config, s_norm)
    # Two distinct pin readiness states:
    #   * eager_ready: completed eager warmup with full metadata + positive integer S.
    #   * pinned_verified: cross-rank verified (via verify_pins() or lockstep mode).
    # Manual selector.pin() sets both False and still requires verify_pins() before capture.
    ready = s_err is None and s_val is not None
    state.eager_ready = ready
    state.pinned_verified = bool(verified) and ready
    state._pin_fast = fast_key
    state._pin_meta_fast = meta_key


def verify_pins(selector, sym_buffer=None, group=None, *, dist=None) -> None:
    """Cross-rank verification of every manually pinned tuple on this buffer.

    Callable as ``selector.verify_pins(buf)`` / ``selector.verify_pins(dist, group)``.
    ``selector.pin()`` entries start unverified and capture refuses them until this
    collective (or an eager lockstep step at the same tuple) confirms every rank holds
    the identical site map.  Every rank joins the single exchange even when it has no
    buffer state or no pinned sites; any missing entry or mismatched tuple is rejected
    identically on every rank after the gather (zero ``BrokenBarrierError``).  Site
    keys use type-preserving identities so ``10`` and ``"10"`` cannot collide.
    """
    from .agreement import site_identity
    if sym_buffer is not None and hasattr(sym_buffer, "all_gather_object"):
        dist, sym_buffer = sym_buffer, None
    local_error = None
    if sym_buffer is None:
        keys = list(selector._buffer_sites.keys())
        if len(keys) == 1:
            sym_buffer = keys[0]
        elif len(keys) > 1:
            local_error = (
                "verify_pins requires a sym_buffer when the selector tracks multiple buffers")
        else:
            local_error = "verify_pins: no pinned sites registered for this buffer"
    if group is None and sym_buffer is not None:
        group = getattr(sym_buffer, "group", None)
    if group is None and dist is not None:
        group = getattr(getattr(dist, "group", None), "WORLD", None)
    if group is None:
        try:
            import torch.distributed as _td
            if _td.is_available() and _td.is_initialized():
                group = _td.group.WORLD
                if dist is None:
                    dist = _td
        except Exception:
            pass
    pins = []
    bs = None
    if sym_buffer is not None:
        bs = selector._get_buffer_state(sym_buffer, create=False)
        if bs is None:
            local_error = local_error or "verify_pins: no pinned sites registered for this buffer"
        else:
            for site, st in sorted(bs.sites.items(), key=lambda kv: site_identity(kv[0])):
                if st.pinned is None or st.pinned_meta is None:
                    continue
                meta = st.pinned_meta
                if (len(meta) < 5 or isinstance(meta[4], bool)
                        or not isinstance(meta[4], int) or meta[4] <= 0):
                    local_error = (
                        "verify_pins: pinned selection must bind a positive integer S "
                        "(num_global_tokens)")
                    pins = []
                    break
                pins.append((site_identity(site), site_identity(meta[0]), meta[1],
                             meta[2], meta[3], meta[4]))
    payload = (local_error, tuple(pins))
    world = int(group.size()) if group is not None else 1
    if world > 1:
        if dist is None:
            import torch.distributed as dist
        gathered = [None] * world
        dist.all_gather_object(gathered, payload, group=group)
        errs = []
        for r, entry in enumerate(gathered):
            if not (isinstance(entry, tuple) and len(entry) == 2):
                errs.append(f"rank{r}: missing or malformed verification payload")
            elif entry[0] is not None:
                errs.append(f"rank{r}: {entry[0]}")
        if errs:
            raise RuntimeError(
                "Weave pinned capture verification failed uniformly: " + "; ".join(errs))
        base = gathered[0][1]
        bad = [f"rank{r}" for r, entry in enumerate(gathered) if entry[1] != base]
        if bad:
            raise RuntimeError(
                "Weave pinned capture selections differ across ranks: " + ", ".join(bad)
                + ". Call selector.pin() with the same (site, bucket, precision, config, S) on every rank.")
    elif local_error is not None:
        raise RuntimeError(local_error)
    if bs is not None:
        for st in bs.sites.values():
            if st.pinned is not None:
                st.pinned_verified = True
