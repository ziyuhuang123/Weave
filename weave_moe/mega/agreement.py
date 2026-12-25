"""One-time cross-rank agreement on *whether* and *how* this buffer selects.

Every rank must take the same branch before any rank enters the feature
tracker's ``all_reduce``: a rank that skips selection while another one joins the
collective deadlocks the EP group.  The first non-capturing call for a
``(sym_buffer, mma_type)`` pair therefore exchanges a canonical plan string
covering the selection source, the hardware id, the lag and the full op-profile
content (base_env, variants, coefficients).  A mismatch raises on **every** rank
with the offending ranks named; it never silently downgrades one rank.

The plan result is cached per buffer, but the *mode / plan / global-S* identity is
re-verified in lockstep on EVERY eager call (``agree_lockstep``): a local cache hit
that skipped the exchange let one rank change branch and issue a different number
of collectives ([0, 1]).  Steady-state eager selection therefore costs exactly one
``all_gather_object`` per call (an auto first call costs two: plan agreement plus
lockstep).  CUDA-graph capture issues none, which is why it may only replay a
complete, pre-validated pinned tuple.
"""
from __future__ import annotations

import os
import weakref
from collections.abc import Mapping
from typing import Any, Dict, Optional, Tuple

from ._agreement_pins import (  # noqa: F401
    _EXPLICIT_SEL_CACHE, _buf_digest, agree_config, cached_explicit_selection, config_key,
    config_plan_digest, hwmodel_plan_digest, no_plan_digest, pin_meta, plan_digest,
    record_pin, same_config, verify_pins,
)

# verify_pins joins every rank even with no buffer state or no pinned sites.


def lockstep_verify_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    """Return True when per-step cross-rank lockstep verification is opted in.

    Default is ``False`` (production zero-overhead hot path): startup plan agreement
    still runs once per ``(buffer, mma_type)`` and CUDA-graph capture still validates
    all pinned metadata locally, while steady-state eager steps issue zero extra
    ``all_gather_object`` collectives.  Set ``WEAVE_LOCKSTEP_VERIFY=1`` before
    creating the selector/runtime to enable per-step cross-rank diagnostics.
    """
    src = os.environ if env is None else env
    raw = str(src.get("WEAVE_LOCKSTEP_VERIFY", "0") or "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def site_identity(site: Any) -> str:
    """Canonical, Python-type-preserving identity for a selection site."""
    return f"{type(site).__module__}.{type(site).__qualname__}:{site!r}"


def coerce_global_tokens(global_tokens: Any) -> Tuple[Optional[int], Optional[str]]:
    """Validate an optional global token count without raising before a collective.

    Returns ``(value, error)``.  ``None`` means no hint; every other value must be a
    non-bool positive integer (or an integer-valued string/number).  Errors are
    returned so callers can carry them in the synchronized payload instead of
    raising rank-locally before ``all_gather_object``.
    """
    if global_tokens is None:
        return None, None
    if isinstance(global_tokens, bool):
        return None, f"num_global_tokens must be a positive integer, got bool {global_tokens!r}"
    try:
        value = int(global_tokens)
    except (TypeError, ValueError, OverflowError):
        return None, f"num_global_tokens must be a positive integer, got {global_tokens!r}"
    if isinstance(global_tokens, float) and global_tokens != value:
        return None, f"num_global_tokens must be a positive integer, got {global_tokens!r}"
    if value <= 0:
        return None, f"num_global_tokens must be a positive integer, got {global_tokens!r}"
    return value, None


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
        val, err = coerce_global_tokens(num_global_tokens)
        if err is not None:
            raise ValueError(err)
        return val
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
    # One all_gather per (buffer, config) cache miss; the agreed sum is cached so steady
    # launches never pay a collective even as per-rank token shares change.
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


def protocol_plan(bs: Any, mma_type: str, hit: Any) -> str:
    plan = bs.protocol.get(mma_type)
    if plan is not None:
        return plan
    agreed = bs.agreed.get(mma_type)
    if agreed:
        return agreed.rsplit("|global_tokens=", 1)[0]
    source, loaded, _dpath = hit
    digest = getattr(loaded, "digest", "") or ""
    return f"{source}|{digest}"


def select_capturing(selector, sym_buffer, num_tokens: int, mma_type: str, *,
                     site: Any, config: Any,
                     num_global_tokens: Optional[int],
                     selection_cls: Any, default_config: Any) -> Any:
    """Resolve a CUDA-graph capture call with zero collectives.

    A pinned selection is accepted only for the exact ``(site, bucket, precision,
    config, positive S)`` tuple recorded by an eager lockstep (type-preserving site
    identity, precision, plan and S; bucket additionally only when tokens are uniform)
    or an explicit ``selector.verify_pins(...)`` collective.  Manual ``selector.pin()``
    entries start unverified and are refused at capture until verified; auto pins
    with a missing/non-positive S are refused too.  Because capture issues zero
    collectives, any un-warmed site, unverified/ incomplete pin or mismatched
    metadata raises loudly instead of risking different kernels per rank.
    ``default_config`` is kept for call-signature compatibility and never returned.
    """
    bs = selector._get_buffer_state(sym_buffer, create=False)
    state = bs.sites.get(site) if bs is not None else None
    if state is None or state.pinned is None:
        # Never fall back to compiled_default here: another rank capturing a *warmed*
        # site would replay its pinned kernel while this one replayed the default, and
        # capture issues no collective that could detect the divergence ([0, 0]).
        if config is not None:
            raise RuntimeError(
                "CUDA graph capture cannot accept an explicit config that was not "
                "pre-validated by an eager lockstep agreement or selector.pin() for "
                f"(buffer, site={site}, mma_type={mma_type}); warm up eagerly or pin the "
                "same (site, bucket, precision, config, S) on every rank first")
        raise RuntimeError(
            "No pinned selection for this capture site; warm up this site eagerly before "
            f"CUDA graph capture (buffer, site={site}, mma_type={mma_type}); an eager "
            "warmup or a complete selector.pin() is required on every rank")
    p = state.pinned
    meta = state.pinned_meta
    if meta is None or len(meta) < 5 or meta[1] is None or meta[2] is None:
        raise RuntimeError(
            "Incomplete graph selection metadata for "
            f"(buffer, site={site}, mma_type={mma_type}): a capture pin must bind "
            "bucket, precision, config and the global token count (S); warm up eagerly "
            "or call selector.pin() with the full tuple on every rank")
    m_site, m_bucket, m_prec, m_cfg, m_s = meta
    if isinstance(m_s, bool) or not isinstance(m_s, int) or m_s <= 0:
        raise RuntimeError(
            "Incomplete graph selection metadata for "
            f"(buffer, site={site}, mma_type={mma_type}): S (num_global_tokens) must be "
            f"a positive integer, got {m_s!r}; warm up eagerly with an explicit global "
            "token count before capture")
    if not (getattr(state, "eager_ready", False) or getattr(state, "pinned_verified", False)):
        raise RuntimeError(
            "CUDA graph capture cannot accept an unverified pin for "
            f"(buffer, site={site}, mma_type={mma_type}): capture pins must be verified "
            "across ranks by an eager lockstep step at the same (site, bucket, precision, "
            "config, S) or by selector.verify_pins() before capture")
    # Capture cannot issue a collective to detect divergence, so validate every field
    # of the pinned tuple locally and raise before a mismatched kernel can be recorded.
    mismatches = []
    if m_site is not None and site_identity(m_site) != site_identity(site):
        mismatches.append(f"site: warmup={m_site!r} capture={site!r}")
    if m_bucket is not None and int(num_tokens) != int(m_bucket):
        mismatches.append(
            f"bucket: warmup={m_bucket} capture={int(num_tokens)}")
    if m_prec is not None and str(mma_type) != str(m_prec):
        mismatches.append(
            f"precision: warmup={m_prec} capture={mma_type}")
    if m_cfg is not None and config_key(p.config) != m_cfg:
        mismatches.append("config: pinned selection does not match warmup digest")
    cur_s, cur_s_err = coerce_global_tokens(num_global_tokens)
    if cur_s_err is not None or cur_s is None or m_s != cur_s:
        mismatches.append(
            f"num_global_tokens: warmup={m_s} capture={num_global_tokens!r}")
    if config is not None and config_key(config) != m_cfg:
        mismatches.append("config: explicit capture config differs from pinned config")
    if mismatches:
        raise RuntimeError(
            "CUDA graph capture does not match the pre-validated pinned selection "
            f"for (buffer, site={site}, mma_type={mma_type}): "
            + "; ".join(mismatches)
            + ". Warm up eagerly with the same site/bucket/precision/global token "
              "count (or pin the same tuple) before capturing.")
    return selection_cls(config=p.config, source="graph_pinned",
                         profile_path=p.profile_path, variant=p.variant,
                         predicted_us=p.predicted_us)


def agree_lockstep(sym_buffer, mma_type: str, mode: str, plan: str,
                   cache: Optional[Dict[str, str]] = None, *,
                   global_tokens: Optional[int] = None, site: Any = None,
                   bucket: Optional[int] = None, precision: Any = None,
                   tokens_uniform: Optional[bool] = None) -> str:
    """Per-call lockstep agreement on mode, site, capture metadata and plan identity.

    Auto cache hits, explicit configs and hostfast quiet steps used to return
    without exchanging anything (a local cache hit = 0 collectives, an explicit
    config = 1, an auto recompute = 1).  One rank switching branch then issued a
    different number of collectives and deadlocked ([0, 1]).  Every eager call
    therefore performs this single exchange before returning: the payload binds
    the selection mode (``auto`` / ``explicit``), the type-preserving call-site
    identity, precision, the plan/config digest and the global token count, so a
    cross-rank site swap (``10`` vs ``"10"`` included), mode change or config/S
    mismatch is rejected uniformly on all ranks instead of desynchronising.  The
    local token bucket is compared only when the caller guarantees uniform shares
    (``tokens_uniform=True``); uneven-token eager shares remain legal.  Invalid
    global-token values ride in the payload so ``int(...)`` never raises before
    ``all_gather_object``.
    """
    s_val, s_err = coerce_global_tokens(global_tokens)
    if s_err is not None:
        s = f"invalid:{s_err}"
    else:
        s = "none" if s_val is None else str(s_val)
    site_key = site_identity(site)
    core = (f"mode={mode}|site={site_key}|precision={precision}"
            f"|plan={plan}|num_global_tokens={s}")
    payload = core + (f"|bucket={bucket}" if tokens_uniform is True else "")
    group = sym_buffer.group
    world = int(group.size())
    if world > 1:
        import torch.distributed as dist
        gathered = [None] * world
        # Exactly one exchange on every eager call: no rank may return early on a local
        # cache hit while a peer enters this all_gather, or the group deadlocks.
        dist.all_gather_object(gathered, payload, group=group)
        bad = [f"rank{r}={p}" for r, p in enumerate(gathered) if p != payload]
        if bad and tokens_uniform is True:
            # A negative local bucket comes from an invalid rank-local token tensor
            # (e.g. 0-dim output). Keep every rank together so the backend's first-round
            # local_error exchange rejects uniformly before _weights instead of a
            # bucket-mismatch exit that would strand that deferred error.
            prefix = core + "|bucket="
            buckets = []
            same_base = all(isinstance(p, str) and p.startswith(prefix) for p in gathered)
            if same_base:
                try:
                    buckets = [int(p[len(prefix):]) for p in gathered]
                except ValueError:
                    same_base = False
            if same_base and any(b < 0 for b in buckets):
                bad = []
        if bad:
            raise RuntimeError(
                f"Weave runtime selection mode/plan/num_global_tokens differs across ranks "
                f"for (buffer, mma_type={mma_type}): local rank{int(group.rank())}={payload}; "
                + ", ".join(bad)
                + ". Every rank must use the same selection mode (auto/explicit), the "
                  "same config/plan digest, and the same num_global_tokens (the global "
                  "token count, not this rank's share).")
    if s_err is not None:
        raise RuntimeError(
            f"Weave runtime selection rejected num_global_tokens on all ranks: {s_err}")
    if cache is not None:
        cache[f"{mode}:{mma_type}"] = payload
    return payload


def agree(sym_buffer, mma_type: str, source: str, digest: str, cache: Dict[str, str],
          *, global_tokens: Optional[int] = None, key: Optional[str] = None,
          mutable: bool = False) -> None:
    """``global_tokens`` rides along in the same exchange, at no extra collective cost.

    Ranks that disagree on it scale the sampled features differently and can launch
    different variants of a collective kernel, so refuse instead of diverging.
    Only the first call per (buffer, mma_type) is exchanged, so this catches a
    systematically wrong hint, not one that starts correct and changes later.

    ``key`` separates the agreement slots of the profile path from the explicit /
    manual / pinned paths, which share one ``mma_type`` but not one plan identity.

    ``mutable=True`` marks a per-call explicit config in eager mode.  The caller can
    change that config (or the global token hint) after warmup, so a local
    ``cache.get(key) == plan`` hit must NOT skip the exchange: skipping it diverges the
    collective counts ([0, 1]) the moment one rank changes its config while a peer's
    cache still matches its own unchanged plan.  Mutable plans verify in lockstep on
    EVERY call; immutable startup plans (costmodel/hwmodel digests) keep the one-time
    cache.  Invalid/ non-positive hints are encoded into the exchanged payload so no
    rank calls ``int(...)`` before ``all_gather_object``.
    """
    hinted, hint_error = coerce_global_tokens(global_tokens)
    if global_tokens is None:
        hint = ""
    elif hint_error is not None:
        hint = f"global_tokens=INVALID:{hint_error}"
    else:
        hint = f"global_tokens={hinted}"
    plan = f"{source}|{digest}" + (f"|{hint}" if hint else "")
    key = str(mma_type) if key is None else str(key)
    if not mutable and hint_error is None and cache.get(key) == plan:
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
    if hint_error is not None:
        raise RuntimeError(
            f"Weave runtime selection rejected num_global_tokens on all ranks: {hint_error}")
    cache[key] = plan
