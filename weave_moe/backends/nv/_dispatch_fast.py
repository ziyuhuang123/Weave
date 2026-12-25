"""NVIDIA backend dispatch: precision resolution, site snapshots and fast paths."""
from __future__ import annotations

import os
import sys
from typing import Any, Optional

from ...mega.config import WeaveConfig
from ._sm100_buffer import _MISS, _UNSET

_nv = sys.modules[__package__]
torch = _nv.torch  # annotation-evaluation global


def _precision_mode_from_env() -> Optional[str]:
    """Canonical precision from WEAVE_PRECISION_MODE (then WEAVE_KNOB_PRECISION_MODE), or None."""
    found = _nv._precision.precision_from_env()
    return None if found is None else found[0]


def _normalize_mma_type(mma_type: str) -> str:
    """Canonical precision name: 'fp8xfp4', 'fp4xfp4', 'fp8xfp8' or 'bf16'."""
    return _nv._precision.canonical_precision(mma_type)


def _record_site_snapshot(sym_buffer, outer_buf, site, selection, *,
                          per_buf: Any = _UNSET,
                          precompiling: Optional[bool] = None) -> None:
    """Freeze the immutable ``(selection, routing features)`` pair for ``(buffer, site)``."""

    if _nv._precompile_active() if precompiling is None else precompiling:
        # A precompile launch never ran the kernel; publishing its selection would
        # overwrite the real forward's explanation state for this site.
        return
    if per_buf is _UNSET:
        try:
            per_eng = _nv._selector.get_runtime_selector()._periodic
            b = per_eng._get_existing_buf(sym_buffer)
        except Exception:
            b = None
    else:
        b = per_buf
    st = b.sites.get(site) if b is not None else None
    # Fast path over per-site immutable snapshot_payload; still catches vec/vec_bin edits.
    if st is None:
        vec: Any = None
        vec_tokens = 0.0
        vec_bin = -999999
    else:
        pl = getattr(st, "snapshot_payload", None)
        if (pl is not None and pl[0] is st.vec
                and pl[1] == st.vec_tokens and pl[2] == st.vec_bin):
            vec, vec_tokens, vec_bin = pl
        else:
            raw = getattr(st, "vec", None)
            if raw is None:
                raw = getattr(st, "frozen_vec", None)
            if raw is None or isinstance(raw, tuple):
                vec = raw
            elif hasattr(raw, "tolist") and hasattr(raw, "scatter_add_"):
                vec = raw
            else:
                vec = tuple(int(x) for x in (raw.tolist() if hasattr(raw, "tolist") else raw))
            vec_tokens = float(getattr(st, "vec_tokens", 0.0))
            vec_bin = int(getattr(st, "vec_bin", -999999))
            if vec is raw:
                try:
                    st.snapshot_payload = (vec, vec_tokens, vec_bin)
                except AttributeError:
                    pass
    # Steady-state idempotency skip when (selection, vec, vec_tokens, vec_bin) is unchanged.
    store0 = getattr(sym_buffer, "_weave_site_snapshots", None)
    if store0 is not None:
        prev = store0.get(site)
        if (prev is not None and prev[0] is selection and prev[1] is vec
                and prev[2] == vec_tokens and prev[3] == vec_bin):
            if outer_buf is None:
                return
            store1 = getattr(outer_buf, "_weave_site_snapshots", None)
            if store1 is not None and store1.get(site) is prev:
                return
            if store1 is None:
                try:
                    outer_buf._weave_site_snapshots = {site: prev}
                except AttributeError:
                    pass
            else:
                store1[site] = prev
            return
    snap = (selection, vec, vec_tokens, vec_bin)
    for target in (sym_buffer, outer_buf):
        if target is None:
            continue
        store = getattr(target, "_weave_site_snapshots", None)
        if store is None:
            store = {}
            try:
                target._weave_site_snapshots = store
            except AttributeError:
                continue
        store[site] = snap


def _buffer_precision(sym_buffer) -> Optional[str]:
    """Backend precision a symmetric buffer was built for (None if unknown)."""
    if isinstance(sym_buffer, _nv.Gfx942Ep8Buffer):
        return "fp8xfp8"
    if isinstance(sym_buffer, _nv.SM90SymmBuffer):
        return "fp8xfp8"
    if isinstance(sym_buffer, _nv.SymmBufferV2):
        return sym_buffer.weave_precision
    if isinstance(sym_buffer, _nv.SymmBuffer):
        buf_prec = getattr(sym_buffer, "_cached_precision", None)
        if buf_prec is None:
            buf_prec = _nv._precision.symm_buffer_precision(sym_buffer.mma_type)
            sym_buffer._cached_precision = buf_prec
        return buf_prec
    # Framework wrapper (ops.BaseSymmBuffer): prefer inner, then its declared precision.
    inner = getattr(sym_buffer, "_inner", None)
    if inner is not None and inner is not sym_buffer:
        found = _buffer_precision(inner)
        if found is not None:
            return found
    declared = getattr(sym_buffer, "precision_mode", None)
    if declared is not None and not _nv._precision.is_auto(declared):
        return _nv._precision.canonical_precision(declared, source="BaseSymmBuffer.precision_mode")
    return None


def _weave_dispatch(mode, y, l1_weights, l2_weights, sym_buffer, config, kwargs):
    if isinstance(sym_buffer, _nv.SymmBufferV2):
        if mode not in ("fp8xfp4", "fp4xfp4"):
            raise ValueError(f"The v2 MegaMoE base supports fp8xfp4 / fp4xfp4, got {mode!r}")
        v2_kwargs = dict(kwargs)
        # Legacy NVFP4 fuses BF16 shared experts + routed scaling; upstream v2 does
        # neither, so refuse rather than silently drop them and return wrong numbers.
        if v2_kwargs.get("x_bf16") is not None:
            raise ValueError(
                "The v2 MegaMoE base has no fused BF16 shared-expert path; pass quantized "
                "`shared_l1_weights` / `shared_l2_weights` instead"
                + ("" if mode == "fp8xfp4" else ", or use WEAVE_KERNEL_BASE=v1"))
        if float(v2_kwargs.get("routed_scaling_factor", 1.0)) != 1.0:
            raise ValueError(
                "The v2 MegaMoE base applies no in-kernel routed scaling; fold "
                "`routed_scaling_factor` into `topk_weights` when staging inputs")
        v2_kwargs.pop("x_bf16", None)
        v2_kwargs.pop("routed_scaling_factor", None)
        if "a2_scales" in v2_kwargs:
            v2_kwargs.setdefault("l2_act_scales", v2_kwargs.pop("a2_scales"))
        if mode == "fp4xfp4":
            # Staging writes x_scales; upstream defaults use_x_scales to False, which
            # would silently drop the per-token outer scales.
            v2_kwargs.setdefault("use_x_scales", True)
            return _nv.nvfp4_mega_moe_v2(y, l1_weights, l2_weights, sym_buffer, **v2_kwargs)
        return _nv.fp8_fp4_mega_moe_v2(y, l1_weights, l2_weights, sym_buffer, **v2_kwargs)
    if mode == "fp8xfp4":
        if not isinstance(sym_buffer, _nv.SymmBuffer):
            raise ValueError("fp8xfp4 requires a SymmBuffer")
        return _nv.fp8_fp4_mega_moe(y, l1_weights, l2_weights, sym_buffer, config=config, **kwargs)
    if mode == "fp4xfp4":
        if not isinstance(sym_buffer, _nv.SymmBuffer) or sym_buffer.mma_type != "fp4xfp4":
            raise ValueError("fp4xfp4/NVFP4 requires an fp4xfp4 SymmBuffer")
        return _nv.fp4_fp4_mega_moe(y, l1_weights, l2_weights, sym_buffer, config=config, **kwargs)
    if mode == "fp8xfp8":
        if not isinstance(sym_buffer, _nv.SM90SymmBuffer):
            raise ValueError("fp8xfp8 (SM90) requires an SM90SymmBuffer")
        return _nv.fp8_mega_moe(y, l1_weights, l2_weights, sym_buffer, config=config, **kwargs)
    if not isinstance(sym_buffer, _nv.SymmBuffer) or sym_buffer.mma_type != "bf16xbf16":
        raise ValueError("bf16 requires a bf16xbf16 SymmBuffer")
    return _nv.bf16_mega_moe(y, l1_weights, l2_weights, sym_buffer, config=config, **kwargs)


_DEFAULT_WEAVE_DISPATCH = _weave_dispatch
_DEFAULT_FP8_MEGA_MOE = _nv.fp8_mega_moe
_DEFAULT_FP8_FP4_MEGA_MOE = _nv.fp8_fp4_mega_moe
_DEFAULT_BF16_MEGA_MOE = _nv.bf16_mega_moe
_DEFAULT_FP4_FP4_MEGA_MOE = _nv.fp4_fp4_mega_moe
_SM90_FAST_MISS = object()
_SM100_FAST_MISS = object()
_SM90_RECIPE = (128, 128, 128)
_SM100_FP8_RECIPE = (1, 1, 32)


def _weave_sm90_fast(
    y: torch.Tensor, l1_weights: Any, l2_weights: Any, outer_buf: Any, inner: Any,
    num_global_tokens: int, activation_clamp: Optional[float], fast_math: bool,
    site: Any, tokens_uniform: Optional[bool], is_capturing: Optional[bool],
):
    """Exact-type pre-staged SM90 fast path: monkeypatch, capture and precompile safe."""
    if (_nv._weave_dispatch is not _DEFAULT_WEAVE_DISPATCH
            or _nv.fp8_mega_moe is not _DEFAULT_FP8_MEGA_MOE
            or type(inner) is not _nv.SM90SymmBuffer
            or _nv._precompile_active()):
        return _SM90_FAST_MISS
    if getattr(y, "ndim", 0) < 1:
        return _SM90_FAST_MISS
    arch_cache = getattr(inner, "_weave_arch_cache", None)
    torch = _nv.torch
    device = y.device if (torch is not None and isinstance(y, torch.Tensor)) else None
    if (arch_cache is None or arch_cache[0] is not _nv._precision.current_gpu_arch
            or arch_cache[1] != device):
        return _SM90_FAST_MISS
    mode_cache = getattr(inner, "_weave_mode_cache", None)
    if (mode_cache is None
            or mode_cache.get(("fp8xfp8", None, "fp8xfp8", arch_cache[2])) != "fp8xfp8"):
        return _SM90_FAST_MISS

    num_tokens = int(y.shape[0])
    # Authoritative capture check: caller is_capturing=False must NEVER mask a live capture.
    capturing = bool(is_capturing) or _nv._selector._is_stream_capturing(inner)
    selection = _nv._selector.select_launch_config(
        inner, num_tokens, "fp8xfp8", site=site, config=None,
        num_global_tokens=num_global_tokens, defer_sample=True,
        is_capturing=capturing, tokens_uniform=tokens_uniform)
    launch_cfg = selection.config

    cpp_cfg = _MISS
    if type(launch_cfg) is WeaveConfig:
        lc = getattr(inner, "_weave_lc90", None)
        if lc is None:
            lc = inner._weave_lc90 = {}
        ent = lc.get(id(launch_cfg))
        if ent is not None and ent[0] is launch_cfg:
            cpp_cfg = ent[1]
        else:
            cpp_cfg = _nv.to_cpp_config(launch_cfg)
            if len(lc) < 256:
                lc[id(launch_cfg)] = (launch_cfg, cpp_cfg)
    if cpp_cfg is _MISS:
        cpp_cfg = _nv.to_cpp_config(launch_cfg)

    if os.environ.get("WEAVE_VALIDATE_ROUTING") == "1":
        _nv._validate_sm90_topk_distinct(
            inner.topk_idx, num_tokens, inner.num_experts, group=inner.group)
    rank = getattr(inner, "_cached_rank", None)
    if rank is None:
        rank = inner._cached_rank = inner.group.rank()

    _nv._C.fp8_mega_moe(
        y,
        l1_weights, l2_weights,
        None,
        inner.buffer,
        inner.handle.buffer_ptrs, rank,
        inner.num_max_tokens_per_rank,
        inner.num_experts, inner.num_topk,
        _SM90_RECIPE,
        "swiglu", activation_clamp,
        fast_math,
        config=cpp_cfg,
        num_global_tokens=num_global_tokens,
    )

    sel_eng = _nv._selector.get_runtime_selector()
    per_eng = getattr(sel_eng, "_periodic", None)
    per_buf = per_eng._get_existing_buf(inner) if per_eng is not None else None
    inner.last_selection = selection
    outer_buf.last_selection = selection
    _nv._record_site_snapshot(inner, outer_buf, site, selection, per_buf=per_buf, precompiling=False)
    if not capturing:
        if per_eng is None or (per_buf is not None and per_buf.pending_sites and site in per_buf.pending_sites):
            sel_eng.record_sample(inner, num_tokens, site=site)
    return y


def _weave_sm100_fast(
    y: torch.Tensor, tw: Any, outer_buf: Any, inner: Any, mode: str,
    num_global_tokens: int, activation_clamp: Optional[float], fast_math: bool,
    site: Any, tokens_uniform: Optional[bool], is_capturing: Optional[bool],
):
    """Exact-type pre-staged SM100 fast path for fp8xfp4, bf16 and fp4xfp4."""
    if (_nv._weave_dispatch is not _DEFAULT_WEAVE_DISPATCH
            or type(inner) is not _nv.SymmBuffer
            or _nv._precompile_active()):
        return _SM100_FAST_MISS
    if mode == "fp8xfp4":
        if (_nv.fp8_fp4_mega_moe is not _DEFAULT_FP8_FP4_MEGA_MOE
                or inner.mma_type != "fp8xfp4"
                or getattr(inner, "kernel_base", None) != "v2"):
            return _SM100_FAST_MISS
    elif mode == "bf16":
        if (_nv.bf16_mega_moe is not _DEFAULT_BF16_MEGA_MOE
                or inner.mma_type != "bf16xbf16"
                or getattr(inner, "kernel_base", None) != "v1"):
            return _SM100_FAST_MISS
    elif mode == "fp4xfp4":
        if (_nv.fp4_fp4_mega_moe is not _DEFAULT_FP4_FP4_MEGA_MOE
                or inner.mma_type != "fp4xfp4"
                or getattr(inner, "kernel_base", None) != "v1"):
            return _SM100_FAST_MISS
    else:
        return _SM100_FAST_MISS
    if getattr(y, "ndim", 0) < 1:
        return _SM100_FAST_MISS
    arch_cache = getattr(inner, "_weave_arch_cache", None)
    torch = _nv.torch
    device = y.device if (torch is not None and isinstance(y, torch.Tensor)) else None
    if (arch_cache is None or arch_cache[0] is not _nv._precision.current_gpu_arch
            or arch_cache[1] != device):
        return _SM100_FAST_MISS
    mode_cache = getattr(inner, "_weave_mode_cache", None)
    if (mode_cache is None
            or mode_cache.get((mode, None, mode, arch_cache[2])) != mode):
        return _SM100_FAST_MISS

    num_tokens = int(y.shape[0])
    # Authoritative capture check: caller is_capturing=False must NEVER mask live capture.
    capturing = bool(is_capturing) or _nv._selector._is_stream_capturing(inner)
    selection = _nv._selector.select_launch_config(
        inner, num_tokens, mode, site=site, config=None,
        num_global_tokens=num_global_tokens, defer_sample=True,
        is_capturing=capturing, tokens_uniform=tokens_uniform)
    launch_cfg = selection.config

    if mode == "fp8xfp4":
        cpp_cfg = _MISS
        if type(launch_cfg) is WeaveConfig:
            lc = getattr(inner, "_weave_lc", None)
            ent = lc.get(id(launch_cfg)) if lc is not None else None
            if ent is not None and ent[0] is launch_cfg and ent[1] == "v2":
                cpp_cfg = ent[3]
            else:
                merged = launch_cfg
                if "WEAVE_KERNEL_BASE" not in launch_cfg.to_env_dict():
                    merged = launch_cfg.merge(
                        WeaveConfig.from_env({"WEAVE_KERNEL_BASE": "v2"}, allow_extra=True)
                    )
                cpp_cfg = _nv.to_cpp_config(merged)
                if lc is None:
                    lc = inner._weave_lc = {}
                if len(lc) < 256:
                    lc[id(launch_cfg)] = (launch_cfg, "v2", merged, cpp_cfg)
        if cpp_cfg is _MISS:
            eff_cfg = launch_cfg
            if isinstance(eff_cfg, WeaveConfig) and "WEAVE_KERNEL_BASE" not in eff_cfg.to_env_dict():
                eff_cfg = eff_cfg.merge(WeaveConfig.from_env({"WEAVE_KERNEL_BASE": "v2"}, allow_extra=True))
            cpp_cfg = _nv.to_cpp_config(eff_cfg)
        grp = inner.group
        rc = getattr(inner, "_cached_rank_pair", None)
        if rc is not None and rc[0] is grp:
            rank = rc[1]
        else:
            rank = grp.rank()
            inner._cached_rank_pair = (grp, rank)
        n_ring = getattr(inner, "num_ring_tokens", None)
        if n_ring is not None:
            _nv._C.fp8_fp4_mega_moe(
                y, tw.l1_weights, tw.l2_weights, None, None, None,
                inner.buffer, inner.handle.buffer_ptrs, rank,
                inner.num_max_tokens_per_rank, inner.num_experts, inner.num_topk,
                _SM100_FP8_RECIPE, "swiglu", activation_clamp, fast_math, None, None,
                profiler_buf=None, profiler_max_records=0, config=cpp_cfg,
                num_ring_tokens=n_ring,
                num_sf_ring_tokens=getattr(inner, "num_sf_ring_tokens", None),
            )
        else:
            _nv._C.fp8_fp4_mega_moe(
                y, tw.l1_weights, tw.l2_weights, None, None, None,
                inner.buffer, inner.handle.buffer_ptrs, rank,
                inner.num_max_tokens_per_rank, inner.num_experts, inner.num_topk,
                _SM100_FP8_RECIPE, "swiglu", activation_clamp, fast_math, None, None,
                profiler_buf=None, profiler_max_records=0, config=cpp_cfg,
            )
    elif mode == "bf16":
        cpp_cfg = _MISS
        if type(launch_cfg) is WeaveConfig:
            lc = getattr(inner, "_weave_lc_bf16", None)
            if lc is None:
                lc = inner._weave_lc_bf16 = {}
            ent = lc.get(id(launch_cfg))
            if ent is not None and ent[0] is launch_cfg:
                cpp_cfg = ent[1]
            else:
                cpp_cfg = _nv.to_cpp_config(launch_cfg)
                if len(lc) < 256:
                    lc[id(launch_cfg)] = (launch_cfg, cpp_cfg)
        if cpp_cfg is _MISS:
            cpp_cfg = _nv.to_cpp_config(launch_cfg)
        grp = inner.group
        rc = getattr(inner, "_cached_rank_pair", None)
        if rc is not None and rc[0] is grp:
            rank = rc[1]
        else:
            rank = grp.rank()
            inner._cached_rank_pair = (grp, rank)
        n_ring = getattr(inner, "num_ring_tokens", None)
        if n_ring is not None:
            _nv._C.bf16_mega_moe(
                y, tw.l1_weights, tw.l2_weights, None, None, None,
                inner.buffer, inner.handle.buffer_ptrs, rank,
                inner.num_max_tokens_per_rank, inner.num_experts, inner.num_topk,
                "swiglu", activation_clamp, fast_math,
                config=cpp_cfg, num_ring_tokens=n_ring,
            )
        else:
            _nv._C.bf16_mega_moe(
                y, tw.l1_weights, tw.l2_weights, None, None, None,
                inner.buffer, inner.handle.buffer_ptrs, rank,
                inner.num_max_tokens_per_rank, inner.num_experts, inner.num_topk,
                "swiglu", activation_clamp, fast_math, config=cpp_cfg,
            )
    else:
        # Delegate so every live NVFP4 layout/weight/output validation contract applies.
        _nv.fp4_fp4_mega_moe(
            y, tw.l1_weights, tw.l2_weights, inner,
            activation="swiglu", activation_clamp=activation_clamp, fast_math=fast_math,
            l1_alphas=tw.l1_alphas, l2_alphas=tw.l2_alphas, a2_scales=tw.a2_scales,
            config=launch_cfg,
        )

    sel_eng = _nv._selector.get_runtime_selector()
    per_eng = getattr(sel_eng, "_periodic", None)
    per_buf = per_eng._get_existing_buf(inner) if per_eng is not None else None
    inner.last_selection = selection
    outer_buf.last_selection = selection
    _nv._record_site_snapshot(inner, outer_buf, site, selection, per_buf=per_buf, precompiling=False)
    if not capturing:
        if per_eng is None or (per_buf is not None and per_buf.pending_sites and site in per_buf.pending_sites):
            sel_eng.record_sample(inner, num_tokens, site=site)
    return y
