"""One-time cross-rank agreement on *whether* and *how* this buffer selects.

Every rank must take the same branch before any rank enters the feature
tracker's ``all_reduce``: a rank that skips selection while another one joins the
collective deadlocks the EP group.  The first non-capturing call for a
``(sym_buffer, mma_type)`` pair therefore exchanges a canonical plan string
covering the selection source, the hardware id, the lag and the full op-profile
content (base_env, variants, coefficients).  A mismatch raises on **every** rank
with the offending ranks named; it never silently downgrades one rank.

The result is cached per buffer, so steady-state selection pays nothing.
"""
from __future__ import annotations

import hashlib
import json
import weakref
from typing import Any, Dict, Optional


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
    """Canonical identity of a hardware-model plan.

    Covers every parameter that steers collective kernel selection: model shape,
    effective hwmodel document, L0 hardware profile, measured GEMM curves,
    ordered candidate list with configs, guard parameters, kernel base, and lag.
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


# GC-safe per-buffer cache (same convention as selector.py): keying on id() would
# let a freed buffer's address be reused by a new one and inherit a stale count.
_SM90_GLOBAL_TOKENS_CACHE: "weakref.WeakKeyDictionary[Any, Dict[int, int]]" = (
    weakref.WeakKeyDictionary())


def agree_sm90_global_tokens(sym_buffer, cpp_cfg, *, num_tokens: int, num_experts: int,
                             num_topk: int, hidden: int, intermediate_hidden: int,
                             num_max_tokens_per_rank: int,
                             num_global_tokens: Optional[int] = None) -> int:
    """Rank-consistent global token count for one SM90 MegaMoE launch.

    The SM90 heuristic picks swap-AB / experts-per-wave / the auto regime from a
    tokens-per-expert load estimate. Built from the *local* share, that estimate
    differs across ranks whenever the shares are uneven (global S=1 on EP2 ->
    [1, 0]): the idle rank resolved a different kernel than the busy rank, and the
    collective launch hung at 100% GPU (or one rank raised while the other waited).
    The estimate is therefore built from the global count, which every rank shares.

    ``num_global_tokens`` from the caller is used verbatim: it is globally consistent
    by contract (``weave_mega_moe`` forwards the same hint the selector agrees on).
    Without it, the ranks exchange their local shares once per (buffer, config) and
    reuse the agreed sum, so steady-state launches pay nothing and the geometry stays
    identical on every rank for any later token distribution. Callers whose token
    count varies over the lifetime of one buffer should pass ``num_global_tokens`` to
    keep the load estimate exact instead of pinned to the first call's scale.

    An illegal resolved combination raises the *same* clear error on every rank
    before any rank launches. Skipped during CUDA-graph capture (no collectives):
    with no cached agreement and no caller hint, capture returns -1 and C++
    estimates the global count from the local share, which stays rank-consistent
    only for uniform or idle-rank shares. Warm up once eagerly, or pass
    ``num_global_tokens``, before capturing on more than one rank.
    """
    if num_global_tokens is not None:
        return int(num_global_tokens)
    # Cache first: importing torch and asking the process group for its size on every
    # launch is host work the steady state must not pay (an empty-queue event window
    # counts it as GPU time). Only a miss needs the group.
    cfg_hash = int(cpp_cfg.key_hash) if cpp_cfg is not None else 0
    per_buf = _SM90_GLOBAL_TOKENS_CACHE.get(sym_buffer)
    if per_buf is not None:
        cached = per_buf.get(cfg_hash)
        if cached is not None:
            return cached
    import torch
    group = sym_buffer.group
    world = int(group.size())
    if world <= 1:
        return int(num_tokens)
    if per_buf is None:
        per_buf = {}
        _SM90_GLOBAL_TOKENS_CACHE[sym_buffer] = per_buf
    if torch.cuda.is_current_stream_capturing():
        # No collective during capture; the C++ uniform-share estimate keeps the
        # geometry rank-consistent for uniform and idle-rank distributions.
        return -1
    import torch.distributed as dist
    gathered = [None] * world
    dist.all_gather_object(gathered, (int(group.rank()), int(num_tokens)), group=group)
    shares = [int(g[1]) for g in gathered]
    global_tokens = sum(shares)
    from .. import _C
    info = _C.sm90_mega_moe_resolve_config(
        world, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden, num_tokens, cpp_cfg, global_tokens)
    if not info["legal"]:
        import re
        detail = ", ".join(f"rank{g[0]}={g[1]}" for g in gathered)

        def fld(name):
            m = re.search(name + r"=([^,)]+)", info["key"])
            return m.group(1) if m else "?"

        wgs = int(fld("num_epilogue_threads")) // 128
        raise RuntimeError(
            "This WEAVE_H20_CONFIG (or the compiled default) resolves to an illegal "
            f"SM90 MegaMoE launch for shape (num_experts={num_experts}, "
            f"num_topk={num_topk}, hidden={hidden}, "
            f"intermediate_hidden={intermediate_hidden}, num_ranks={world}, "
            f"num_max_tokens_per_rank={num_max_tokens_per_rank}) at "
            f"global_tokens={global_tokens} (per-rank shares: {detail}). "
            f"l1_legal={int(info['l1_legal'])} l2_legal={int(info['l2_legal'])}. "
            f"Resolved tile: BLOCK_M={fld('block_m')}, BLOCK_N={fld('block_n')}, "
            f"epilogue_warpgroups={wgs}, swap_ab={fld('swap_ab')}. Swap-AB requires "
            "(bn=128, wgs=2) or the wide (bn=256, wgs=4); without swap-AB, bm=64 with "
            "bn=256 requires wgs=2. Knobs the config does not pin are inherited from "
            "the tokens-per-expert load, so a config tuned for a large global token "
            "count can resolve the decode swap-AB tile at a small one. Pin the "
            "geometry for this shape (swap=, bm=, wgs=) or use a config validated for "
            "it. Every rank resolved the same illegal launch and none started a kernel.")
    per_buf[cfg_hash] = global_tokens
    return global_tokens


def agree_config(sym_buffer, mma_type: str, source: str, config: Any, cache: Dict[str, str],
                 *, kernel_base: str = "", global_tokens: Optional[int] = None,
                 key: Optional[str] = None, mutable: bool = True) -> None:
    """Lockstep cross-rank agreement for an explicit or manual ``WeaveConfig``."""
    cfg_key = config.cache_key() if hasattr(config, "cache_key") else repr(config)
    digest = hashlib.sha256(f"{cfg_key}|kb={kernel_base}".encode("utf-8")).hexdigest()[:32]
    agree(sym_buffer, mma_type, source, digest, cache,
          global_tokens=global_tokens, key=key, mutable=mutable)


def verify_explicit_eager(sym_buffer, mma_type: str, config: Any, bs: Any,
                          kernel_base: str, global_tokens: Optional[int]) -> None:
    """Enforce immutable auto/explicit mode lock and lockstep explicit config agreement."""
    if bs.modes.get(mma_type) == "auto":
        raise RuntimeError(
            f"Cannot switch (buffer, mma_type={mma_type}) from auto selection mode to "
            "explicit config after warmup without selector.clear() on all ranks "
            "(prevents [0, 1] collective divergence).")
    agree_config(sym_buffer, mma_type, "explicit", config, bs.agreed,
                 kernel_base=kernel_base, global_tokens=global_tokens,
                 key=f"{mma_type}|explicit", mutable=True)
    bs.modes[mma_type] = "explicit"


def verify_capture_explicit(sym_buffer, mma_type: str, site: Any, config: Any, bs: Any) -> None:
    """Reject unagreed or mismatched explicit configs during multi-rank CUDA graph capture."""
    if int(sym_buffer.group.size()) <= 1:
        return
    state = bs.sites.get(site) if bs is not None else None
    if state is not None and state.pinned is not None:
        if state.pinned.config.cache_key() != config.cache_key():
            raise RuntimeError(
                f"Explicit config during CUDA graph capture mismatches pinned config for "
                f"(site={site!r}, mma_type={mma_type}).")
        if state.pinned_mma_type is not None and state.pinned_mma_type != mma_type:
            raise RuntimeError(
                f"Explicit config during CUDA graph capture precision mismatch for "
                f"(site={site!r}, pinned={state.pinned_mma_type}, got={mma_type}).")
        return
    if bs is None or f"{mma_type}|explicit" not in bs.agreed:
        raise RuntimeError(
            f"Explicit config during CUDA graph capture on multi-rank buffer requires "
            f"prior eager warmup or selector.pin() for (site={site!r}, mma_type={mma_type}).")


def verify_capture_pinned(state: Any, mma_type: str, site: Any,
                          global_tokens: Optional[int]) -> None:
    """Ensure graph-pinned selection matches the captured precision and global token count."""
    if state.pinned_mma_type is not None and state.pinned_mma_type != mma_type:
        raise RuntimeError(
            f"CUDA graph capture precision mismatch for site={site!r}: "
            f"pinned {state.pinned_mma_type}, got {mma_type}.")
    if (global_tokens is not None and state.pinned_global_tokens is not None
            and int(global_tokens) != int(state.pinned_global_tokens)):
        raise RuntimeError(
            f"CUDA graph capture num_global_tokens mismatch for site={site!r}: "
            f"pinned {state.pinned_global_tokens}, got {int(global_tokens)}.")


def reject_explicit_to_auto_switch(sym_buffer, mma_type: str, bs: Any,
                                   global_tokens: Optional[int]) -> None:
    """Lockstep rejection if a rank drops explicit config after explicit mode was bound."""
    agree(sym_buffer, mma_type, "auto", "", bs.agreed,
          global_tokens=global_tokens, key=f"{mma_type}|explicit", mutable=True)
    raise RuntimeError(
        f"Cannot switch (buffer, mma_type={mma_type}) from explicit config mode to "
        "auto selection without selector.clear() on all ranks.")


def agree(sym_buffer, mma_type: str, source: str, digest: str, cache: Dict[str, str],
          *, global_tokens: Optional[int] = None, key: Optional[str] = None,
          mutable: bool = False) -> None:
    """``global_tokens`` rides along in the same exchange, at no extra collective cost.

    Ranks that disagree on it scale the sampled features differently and can launch
    different variants of a collective kernel, so refuse instead of diverging.
    ``mutable=False`` (startup auto plans) caches the first agreement per ``(buffer, key)``
    for zero steady-state overhead; ``mutable=True`` (explicit per-call configs) exchanges
    in lockstep on every call.
    """
    hint = "" if global_tokens is None else f"global_tokens={int(global_tokens)}"
    plan = f"{source}|{digest}" + (f"|{hint}" if hint else "")
    slot = str(mma_type) if key is None else str(key)
    if not mutable and cache.get(slot) == plan:
        return
    group = sym_buffer.group
    world = int(group.size())
    if world > 1:
        import torch.distributed as dist
        gathered = [None] * world
        dist.all_gather_object(gathered, plan, group=group)
        bad = [f"rank{r}={p}" for r, p in enumerate(gathered) if p != plan]
        if bad:
            raise RuntimeError(
                f"Weave runtime selection differs across ranks for (buffer, mma_type={mma_type}): "
                f"local rank{int(group.rank())}={plan}; " + ", ".join(bad)
                + ". Every rank must start with the same WEAVE_* overrides, the same "
                  "WEAVE_COSTMODEL* settings and the same op-profile file, and pass the "
                  "same num_global_tokens (the global token count, not this rank's share).")
    cache[slot] = plan
