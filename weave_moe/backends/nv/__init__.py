"""NVIDIA backend: v1/v2 symmetric buffers, JIT precompile and unified dispatch.

``SymmBuffer`` binds the SM10x v2 inference base (fp8xfp4) or v1 (fp4xfp4/bf16) and
SM90 H20; ``SymmBufferV2`` owns the verbatim upstream v2_sgl base.  All launch paths
route through the runtime selector, and precompile uses a thread-scoped compile-only
guard so concurrent real forwards never observe a build-only branch.
"""
from __future__ import annotations

import os  # noqa: F401  (historical star-import surface)
import threading  # noqa: F401
import types  # noqa: F401
import warnings  # noqa: F401
from typing import Any, Optional, Tuple, Union

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

symm_mem = None
dist = None
if torch is not None:
    try:
        # noinspection PyProtectedMember
        import torch.distributed._symmetric_memory as symm_mem
        import torch.distributed as dist
    except Exception:
        symm_mem = None
        dist = None

from ... import _C
from ...mega import precision as _precision
from ...costmodel import selector as _selector
from ..amd import runtime as _amd_ep8
from . import kernel_base as _v2
from . import v2 as v2  # noqa: F401  (historical import surface)
from .kernel_base import (  # noqa: F401
    SymmBufferV2, kernel_base as weave_kernel_base,
    normalize_kernel_base as _normalize_kernel_base,
    sm100_precision_base_legality, use_v2 as weave_use_v2,
    transform_weights_for_mega_moe_v2, transform_scales_for_mega_moe_v2,
    fp8_fp4_mega_moe_v2, nvfp4_mega_moe_v2,
    get_block_m_for_mega_moe_v2,
)
from ..amd.runtime import (
    Gfx942Ep8Buffer, get_symm_buffer_for_gfx942_ep8,
    get_symm_buffer_for_gfx942_mega_moe, gfx942_fp8_mega_moe,
    transform_weights_for_mega_moe_gfx942,
)
from ...mega.config import (
    WeaveConfig, StartupEnv, COMPILED_DEFAULT_CONFIG,
    capture_startup_env, get_startup_env, intern_env_config, to_cpp_config,
)
from ...mega.fingerprint import HardwareFingerprint
from ...costmodel.selector import (
    Selection, SelectionExplanation, RuntimeSelector, explain_last_selection,
    explain_selection, get_runtime_selector, select_launch_config,
)

from ._sm100_buffer import (
    align, SymmBuffer, get_symm_buffer_for_mega_moe, create_sm100_symm_buffer,
    transform_sm100_mega_moe_weights, uses_v2_fp4_layout, _TRANSFORM_CHUNK_BYTES,
    _interleave_weights, _transpose_sf_for_utccp, transform_weights_for_mega_moe,
    _nvfp4_layout_key, _validate_weight_pair, _validate_shared_weights,
    _validate_nvfp4_weights, _MISS, _UNSET,
)
from ._sm100_ops import fp8_fp4_mega_moe, bf16_mega_moe, fp4_fp4_mega_moe, _EFF_CFG_CACHE
from ._sm90_ops import (
    SM90SymmBuffer, get_symm_buffer_for_sm90_mega_moe, transform_weights_for_mega_moe_sm90,
    _validate_sm90_topk_distinct, fp8_mega_moe as _sm90_fp8_mega_moe,
)

# The v2 base reads no knobs and always reports the same immutable Selection.
_V2_FIXED_SEL = Selection(config=COMPILED_DEFAULT_CONFIG, source="v2_fixed")


def fp8_mega_moe(y: torch.Tensor,
                 l1_weights: Tuple[torch.Tensor, torch.Tensor],
                 l2_weights: Tuple[torch.Tensor, torch.Tensor],
                 sym_buffer: SM90SymmBuffer,
                 cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                 recipe: Tuple[int, int, int] = (128, 128, 128),
                 activation: str = 'swiglu',
                 activation_clamp: Optional[float] = None,
                 fast_math: bool = True,
                 config: Optional[Union[WeaveConfig, dict]] = None,
                 num_global_tokens: Optional[int] = None,
                 phase_only: str = ""):
    """SM90 (Hopper) MegaMoE entry point.

    Expects FP8 e4m3 weights and block-(128, 128) float scale factors. The
    weight SF layout matches the convention used by ``DeepSeekV4FlashFp8`` /
    DeepEP, so the same SF tensors can be physically shared between the
    DeepEP path and this kernel.

    For split-kernel profiling, ``phase_only`` selects a single phase (``"l1"``
    or ``"l2"``). Leave it empty for a complete forward pass.

    ``num_global_tokens`` is the token count summed over all ranks (the same value
    on every rank). The launch geometry is chosen from it so that every rank
    launches the identical collective kernel even when the per-rank shares are
    uneven; without it the ranks agree on the sum once per (buffer, config).

    Capturing a CUDA graph on more than one rank needs one eager warm-up call
    first, or ``num_global_tokens`` on every captured call. No collective is
    possible during capture, so a first captured call with no cached agreement
    falls back to the C++ uniform-share estimate, which keeps the geometry
    rank-consistent only for uniform or idle-rank shares; uneven non-zero shares
    can resolve a different kernel per rank and hang the group. ``weave_mega_moe``
    warms up through the selector before capture, this low-level entry does not.
    """
    return _sm90_fp8_mega_moe(
        y, l1_weights, l2_weights, sym_buffer, cumulative_local_expert_recv_stats,
        recipe, activation, activation_clamp, fast_math, config, num_global_tokens, phase_only)


# Every accepted WEAVE_PRECISION_MODE / mma_type spelling (superset of the historical tuple).
WEAVE_PRECISION_MODES = _precision.ACCEPTED_SPELLINGS

from ._dispatch_fast import (  # noqa: E402
    _precision_mode_from_env, _normalize_mma_type, _record_site_snapshot, _buffer_precision,
    _weave_dispatch, _weave_sm90_fast, _weave_sm100_fast, _DEFAULT_WEAVE_DISPATCH,
    _DEFAULT_FP8_MEGA_MOE, _DEFAULT_FP8_FP4_MEGA_MOE, _DEFAULT_BF16_MEGA_MOE,
    _DEFAULT_FP4_FP4_MEGA_MOE, _SM90_FAST_MISS, _SM100_FAST_MISS, _SM90_RECIPE,
    _SM100_FP8_RECIPE,
)
from ._precompile_knobs import (  # noqa: E402
    _PRECOMPILE_ENV_LOCK, _PRECOMPILE_TLS, _precompile_active,
    selectable_variant_configs, precompile_mega_moe_variants,
    get_weave_knob_schema, get_weave_knob_names, get_weave_knob_defaults,
    WEAVE_KNOBS, WEAVE_KNOB_REQUIRED, WEAVE_KNOB_CATEGORIES,
    WEAVE_KNOB_RETIRED_INTERNAL, WEAVE_KNOB_LEGACY_ALIASES,
    weave_knob_by_name, weave_knob_dicts, WeaveHwProfile, WeaveOpProfile,
    WeaveCostModelVariant, WeaveCostModelPrediction, load_weave_hw_profile,
    load_weave_op_profile, weave_select_costmodel, weave_select_costmodel_features,
)

# The SM90 compile-only path clamps an unset activation clamp to +inf to match the real
# launch default: clamp = float("inf") if activation_clamp is None else float(activation_clamp)
# Precompile fail-closed guards (in _precompile_knobs.py): if not callable(set_compile_only):
# and if not callable(read_state):.


def weave_mega_moe(y: torch.Tensor,
                   l1_weights,
                   l2_weights=None,
                   sym_buffer=None,
                   mma_type: Optional[str] = None,
                   *,
                   precision_mode: Optional[str] = None,
                   site=None,
                   config: Optional[Union[WeaveConfig, dict]] = None,
                   routing_stats: Optional[Any] = None,
                   num_global_tokens: Optional[int] = None,
                   cuda_graph_safe: Optional[bool] = None,
                   tokens_uniform: Optional[bool] = None,
                   is_capturing: Optional[bool] = None,
                   **kwargs):
    """Unified MegaMoE entry point for B300 / H20 / MI308X.

    ``mma_type`` is the single first-class precision switch (``WEAVE_PRECISION_MODE``
    codes in brackets; spellings are case-insensitive):

    =====================  =====================================================
    mma_type               dispatched kernel
    =====================  =====================================================
    ``fp8xfp4`` [0]        SM10x (SM100 / SM103) ``sm100_fp8_fp4_mega_moe_inference.cuh``
    ``fp4xfp4`` [1]        SM10x NVFP4 ``sm100_fp4_fp4_mega_moe.cuh`` (alias ``nvfp4``)
    ``fp8xfp8`` [2]        H20 SM90 ``sm90_fp8_mega_moe.cuh`` / gfx942 EP8 ``.co``
    ``bf16`` [3]           SM10x BF16 ``sm100_bf16_mega_moe.cuh`` (alias ``bf16xbf16``)
    =====================  =====================================================

    Runtime variant selection (``weave_moe/costmodel/selector.py``):
      * Explicit ``config`` (a ``WeaveConfig`` or dict of ``WEAVE_*`` knobs)
        bypasses selection and is passed directly to the C++ dispatcher.
      * During CUDA graph capture, selection issues zero collectives and accepts only
        a pre-capture pinned config for ``(sym_buffer, site)`` whose
        ``(site, bucket, precision, config, positive S)`` tuple was recorded locally
        after an eager lockstep or ``selector.verify_pins()``. The eager lockstep
        binds the type-preserving site identity, precision, plan and positive S across
        ranks (and the local token bucket only when ``tokens_uniform=True``); capture
        additionally requires the local bucket to match. An un-warmed, incomplete or
        unverified pin fails closed instead of falling back to compiled defaults.
      * Startup ``WEAVE_*`` tuning overrides win verbatim; ``WEAVE_COSTMODEL=0``
        uses compiled defaults.
      * Otherwise the unified four-step hardware cost model selects a variant from
        fixed-lag all-reduced routing features (independent per ``(sym_buffer, site)``)
        and passes the resulting immutable ``WeaveConfig`` directly to C++ without
        ever mutating ``os.environ``.

    ``num_global_tokens`` (the token count summed over all ranks, identical on every
    rank) rescales the periodic routing sample to the current step, so a token-count
    change takes effect immediately instead of at the next extract (up to
    ``RECOMPUTE_N=16`` steps later). Without it, multi-rank cost-model selection warns
    once when this rank's token count drifts >20% from the sampled step. Never pass a
    rank-local count as ``num_global_tokens``: ranks would select different variants
    and the first-call agreement check raises. ``tokens_uniform=True`` derives the hint
    as ``local x world`` under the caller's guarantee that all ranks hold the same local
    count; a wrong guarantee fails that same check.

    ``is_capturing`` is the caller's already-known CUDA-graph capture state. A framework
    that queries it once per layer (SGLang does) passes it here so the selector does not
    issue a second ``cudaStreamIsCapturing`` driver call for the same fact.
    """
    # routing_stats / cuda_graph_safe are accepted for API compatibility.
    # num_global_tokens (globally consistent across ranks) drives the collective-free
    # fixed decode config in periodic.py and rescales the periodic routing sample to the
    # current step; without it, selection can lag up to RECOMPUTE_N=16 steps behind a
    # token-count change (a one-time warning fires when the drift exceeds 20%).
    _ = (routing_stats, cuda_graph_safe)

    # Unwrap high-level BaseSymmBuffer / TransformedMoEWeights from weave_moe.ops if passed.
    outer_buf = None
    if hasattr(sym_buffer, "_inner") and hasattr(sym_buffer, "backend_name"):
        outer_buf = sym_buffer
        sym_buffer = sym_buffer._inner
    if hasattr(l1_weights, "l1_weights") and hasattr(l1_weights, "l2_weights"):
        w = l1_weights
        l1_weights = w.l1_weights
        l2_weights = w.l2_weights
        if getattr(w, "shared_l1_weights", None) is not None:
            kwargs.setdefault("shared_l1_weights", w.shared_l1_weights)
        if getattr(w, "shared_l2_weights", None) is not None:
            kwargs.setdefault("shared_l2_weights", w.shared_l2_weights)
        if getattr(w, "precision_mode", "") == "fp4xfp4":
            if getattr(w, "l1_alphas", None) is not None:
                kwargs.setdefault("l1_alphas", w.l1_alphas)
            if getattr(w, "l2_alphas", None) is not None:
                kwargs.setdefault("l2_alphas", w.l2_alphas)
            if getattr(w, "a2_scales", None) is not None:
                kwargs.setdefault("a2_scales", w.a2_scales)

    if isinstance(sym_buffer, SymmBufferV2):
        # The verbatim upstream v2 kernel fixes precision at allocation and reads no
        # WEAVE_* knobs, so precision re-resolution and the selector are pure overhead.
        mode = sym_buffer.weave_precision
        if mode is None:
            raise ValueError(f"The v2 MegaMoE base cannot dispatch mma_type={sym_buffer.mma_type!r}")
        if mma_type is not None and mma_type not in (mode, sym_buffer.mma_type):
            if _precision.canonical_precision(mma_type) != mode:
                raise ValueError(
                    f"mma_type={mma_type!r} conflicts with the v2 buffer's {sym_buffer.mma_type!r}; "
                    f"the precision is fixed when the buffer is allocated")
        # fp4xfp4 still has a tunable v1 base; fp8xfp4's was removed, so the only
        # way to run it is without knobs.
        tune_hint = ("drop the config; fp8xfp4 has no tunable v1 base any more."
                     if mode == "fp8xfp4" else
                     "allocate the buffer with WEAVE_KERNEL_BASE=v1 to tune this layer.")
        if config is not None:
            req = (config if isinstance(config, WeaveConfig) else
                   WeaveConfig.from_env(config, allow_extra=True, allow_precision=True))
            if not req.is_empty():
                raise ValueError(
                    "The v2 MegaMoE base (SymmBufferV2) reads no WEAVE_* knobs, so "
                    f"config={sorted(req.to_env_dict())} cannot be honored; {tune_hint}")
        startup_keys = get_startup_env().manual_keys
        if startup_keys:
            _selector._warn_once(
                "WEAVE_* tuning knobs " + ", ".join(sorted(startup_keys)) + " are ignored by "
                "the v2 MegaMoE base (SymmBufferV2), which reads no WEAVE_* environment; "
                + tune_hint)
        if outer_buf is not None:
            outer_buf.last_selection = _V2_FIXED_SEL
        _weave_dispatch(mode, y, l1_weights, l2_weights, sym_buffer, None, kwargs)
        return y

    # Guard a 0-dim/malformed output before any indexing: rank-local IndexError here
    # used to exit before the selector/AMD first-round exchange and strand peers.
    num_tokens = int(y.shape[0]) if getattr(y, "ndim", 0) >= 1 else -1
    if num_tokens < 0 and isinstance(sym_buffer, Gfx942Ep8Buffer):
        _y_err = (f"ValueError: y must be at least 1-D [tokens, hidden], "
                  f"got shape {tuple(getattr(y, 'shape', ()))}")
        _prev = kwargs.get("_amd_local_error")
        kwargs["_amd_local_error"] = f"{_prev}; {_y_err}" if _prev else _y_err
    # tokens_uniform=True is the caller's guarantee that every rank holds the same local
    # token count; derive the globally consistent hint from it (local x world). An explicit
    # num_global_tokens always wins. If the guarantee is wrong, the derived hints differ
    # across ranks and the first-call cross-rank agreement check raises RuntimeError rather
    # than letting ranks launch different variants.
    if num_global_tokens is None and tokens_uniform and num_tokens >= 0:
        world = getattr(sym_buffer, "_cached_world", None)
        if world is None:
            world = int(sym_buffer.group.size())
            try:
                sym_buffer._cached_world = world
            except (AttributeError, TypeError):
                pass
        num_global_tokens = int(num_tokens) * world

    cfg = (
        None if config is None else
        config if type(config) is WeaveConfig or isinstance(config, WeaveConfig) else
        intern_env_config(config)
    )
    eff_precision = precision_mode
    if eff_precision is None and mma_type is None and cfg is not None and cfg.precision_mode is not None:
        eff_precision = cfg.precision_mode
    device = y.device if (torch is not None and isinstance(y, torch.Tensor)) else None
    buf_prec = _buffer_precision(sym_buffer)
    if buf_prec is None and outer_buf is not None:
        # The inner buffer can be opaque (foreign backend, test double); the wrapper
        # still carries the precision the caller built it for.
        buf_prec = _buffer_precision(outer_buf)
    # Cache device arch per buffer keyed by (current_gpu_arch fn, device) so test
    # monkeypatches still take effect while steady state skips torch/CUDA probing.
    arch_fn = _precision.current_gpu_arch
    arch_cache = getattr(sym_buffer, "_weave_arch_cache", None)
    if arch_cache is not None and arch_cache[0] is arch_fn and arch_cache[1] == device:
        arch = arch_cache[2]
    else:
        arch = arch_fn(device)
        try:
            sym_buffer._weave_arch_cache = (arch_fn, device, arch)
        except (AttributeError, TypeError):
            pass
    if mma_type is None and eff_precision is None:
        # Env-sensitive branch (WEAVE_PRECISION_MODE / WEAVE_KNOB_PRECISION_MODE): the
        # answer can change with the process environment, so resolve fresh, never cache.
        mode = _precision.resolve_weave_precision(
            mma_type, eff_precision, buffer_precision=buf_prec, arch=arch)
    else:
        # An explicit mma_type / precision_mode wins over the environment, so the result
        # is a pure function of these four inputs; cache it per buffer for the quiet step.
        mk = (mma_type, eff_precision, buf_prec, arch)
        mc = getattr(sym_buffer, "_weave_mode_cache", None)
        if mc is None:
            mc = sym_buffer._weave_mode_cache = {}
        mode = mc.get(mk)
        if mode is None:
            mode = _precision.resolve_weave_precision(
                mma_type, eff_precision, buffer_precision=buf_prec, arch=arch)
            if len(mc) < 64:
                mc[mk] = mode
    selection = None
    # Single read per call (honors monkeypatching _precompile_active in tests).
    precompiling = _precompile_active()
    # An explicit is_capturing=False must never mask a live stream capture: the driver
    # query is authoritative, the caller's hint can only add a capture, not remove one.
    capturing = bool(is_capturing) or _selector._is_stream_capturing(sym_buffer)
    if isinstance(sym_buffer, Gfx942Ep8Buffer):
        selection = _selector.select_launch_config(
            sym_buffer, num_tokens, mode, site=site, config=cfg,
            num_global_tokens=num_global_tokens, defer_sample=True,
            is_capturing=capturing, tokens_uniform=tokens_uniform)
        if tokens_uniform is False:
            kwargs["_amd_uneven_total"] = num_global_tokens
        out = _amd_ep8.weave_mega_moe(
            y, l1_weights, l2_weights, sym_buffer, selection, **kwargs)
        sel_eng = _selector.get_runtime_selector()
        per_eng = getattr(sel_eng, "_periodic", None)
        per_buf = per_eng._get_existing_buf(sym_buffer) if per_eng is not None else None
        if not precompiling:
            sym_buffer.last_selection = selection
            if outer_buf is not None:
                outer_buf.last_selection = selection
            _record_site_snapshot(sym_buffer, outer_buf, site, selection,
                                  per_buf=per_buf, precompiling=False)
        if not capturing:
            # The selector owns the pending-sample state machine.  Gating this on
            # selection.source froze periodic sampling for the v5 default ("hwmodel").
            if per_eng is None or (per_buf is not None and per_buf.pending_sites and site in per_buf.pending_sites):
                sel_eng.record_sample(sym_buffer, num_tokens, site=site)
        return out
    if precompiling:
        # Dedicated compile-only path: build the supplied variant directly with NO
        # runtime selector, NO cross-rank agreement collective and NO sampling.  The
        # config IS the variant being precompiled; selection state is never published
        # (gated below) and the launch cache is bypassed in the precision dispatch.
        selection = None
        launch_cfg = cfg
    elif isinstance(sym_buffer, (SymmBuffer, SM90SymmBuffer)):
        selection = _selector.select_launch_config(
            sym_buffer, num_tokens, mode, site=site, config=cfg,
            num_global_tokens=num_global_tokens, defer_sample=True,
            is_capturing=capturing, tokens_uniform=tokens_uniform)
        launch_cfg = selection.config
    else:
        launch_cfg = cfg
    if isinstance(sym_buffer, SM90SymmBuffer) and num_global_tokens is not None:
        # The SM90 launch geometry is chosen from the global token count so every
        # rank launches the identical collective kernel; forward the caller's hint
        # instead of letting each rank estimate it from its own share. kwargs is this
        # call's own dict, so set it in place rather than copying it on every launch.
        kwargs["num_global_tokens"] = int(num_global_tokens)
    out = _weave_dispatch(mode, y, l1_weights, l2_weights, sym_buffer, launch_cfg, kwargs)
    if not precompiling:
        # Resolve selector and periodic buffer state ONCE for both snapshot
        # publication and authoritative pending-sample dispatch.
        sel_eng = _selector.get_runtime_selector()
        per_eng = getattr(sel_eng, "_periodic", None)
        per_buf = per_eng._get_existing_buf(sym_buffer) if per_eng is not None else None
        if selection is not None:
            # Publish only after the dispatch succeeded: a failed launch must not leave a
            # selection that explain() would pair with this site's routing features.
            sym_buffer.last_selection = selection
            if outer_buf is not None:
                outer_buf.last_selection = selection
            _record_site_snapshot(sym_buffer, outer_buf, site, selection,
                                  per_buf=per_buf, precompiling=False)
        if not capturing:
            if per_eng is None or (per_buf is not None and per_buf.pending_sites and site in per_buf.pending_sites):
                sel_eng.record_sample(sym_buffer, num_tokens, site=site)
    return out
