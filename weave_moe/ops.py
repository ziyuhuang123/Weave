"""Framework-facing stable public API for ``weave_moe``.

Inference framework integrations (such as SGLang's ``weave_moe_backend``) call only
the symbols exported here and never reach into backend or mega internals:
:class:`CapabilityReport`, :func:`supports_moe_config`, :class:`BaseSymmBuffer`,
:func:`allocate_symm_buffer`, :class:`TransformedMoEWeights`,
:func:`transform_moe_weights`, :func:`precompile_mega_moe_variants`, :func:`weave_mega_moe`.
The boundary keeps CPU-only imports safe and lets the CUDA/HIP backends evolve without
breaking framework adapters.
"""
from __future__ import annotations

import os
from dataclasses import dataclass  # noqa: F401  (historical module surface)
from typing import TYPE_CHECKING, Any, Optional, Tuple, Union

from .exceptions import WeaveIPCError, WeaveUnsupportedConfigError  # noqa: F401
from .mega import precision as _precision
from .mega.agreement import coerce_global_tokens as _coerce_gt

# Implementation modules.  They resolve API symbols back through this facade, so
# monkeypatching ``weave_moe.ops`` keeps working exactly as it did before the split.
from ._ops_buffer import BaseSymmBuffer, allocate_symm_buffer  # noqa: F401
from ._ops_capability import (  # noqa: F401
    CapabilityReport, _detect_backend, _quantize_to_fp4_e2m1_rne,
    mega_moe_pre_dispatch, quantize_nvfp4, supports_moe_config,
)
from ._ops_weights import TransformedMoEWeights, _dequant_block_fp8_2d, transform_moe_weights  # noqa: F401

if TYPE_CHECKING:
    import torch  # noqa: F401  (annotations are strings; torch is imported lazily at runtime)


def _get_torch():
    import torch
    return torch


def _is_stream_capturing() -> bool:
    """Authoritative CUDA-graph capture state (a caller's ``False`` cannot mask it)."""
    try:
        torch = _get_torch()
        fn = getattr(getattr(torch, "cuda", None), "is_current_stream_capturing", None)
        return bool(fn()) if fn is not None else False
    except Exception:
        return False


def _resolve_precision_for_backend(backend: str, precision_mode: str) -> Tuple[Optional[str], Optional[str]]:
    raw = str(precision_mode or "auto").strip().lower()
    if raw in ("", "auto"):
        return ("fp8xfp4", None) if backend == "sm100" else ("fp8xfp8", None)
    if backend == "sm100" and raw in ("fp8xfp8", "fp8", "mxfp8"):
        # SM10x Weave has no FP8xFP8 compute path: the mega MoE heuristics only accept
        # fp8xfp4 / fp4xfp4 / bf16xbf16; an fp8xfp8 symmetric buffer trips
        # DG_HOST_ASSERT(mma_type_str == "fp8xfp4").
        return None, (
            "fp8xfp8 (FP8 weights) is not available on SM10x; use fp8xfp4 (MXFP4 weights, "
            "FP8 activations), fp4xfp4 (NVFP4) or bf16"
        )
    try:
        canon = _precision.canonical_precision(raw, source="precision_mode")
    except ValueError as exc:
        return None, str(exc)
    if backend == "sm100" and canon not in ("fp8xfp4", "fp4xfp4", "bf16"):
        return None, f"precision_mode={precision_mode!r} is unsupported on SM10x (expected fp8xfp4/fp4xfp4/bf16)"
    if backend in ("sm90", "gfx942") and canon != "fp8xfp8":
        return None, f"precision_mode={precision_mode!r} is unsupported on {backend} (expected fp8xfp8)"
    return canon, None


def precompile_mega_moe_variants(
    sym_buffer: Any,
    l1_weights: Any,
    l2_weights: Any = None,
    *,
    mma_type: Optional[str] = None,
    precision_mode: Optional[str] = None,
    activation: str = "swiglu",
    activation_clamp: Optional[float] = None,
    max_workers: int = 8,
) -> int:
    """Startup-only JIT precompile for every selectable variant/token bucket."""
    from .mega import precompile_mega_moe_variants as _precompile
    return int(_precompile(
        sym_buffer, l1_weights, l2_weights, mma_type=mma_type,
        precision_mode=precision_mode, activation=activation,
        activation_clamp=activation_clamp, max_workers=max_workers))


_MEGA_DISPATCH = None
_MEGA_MOD = None
_DEFAULT_MEGA_DISPATCH = None
_SM90_FAST_FN = None
_SM90_FAST_MISS = None
_SM100_FAST_FN = None
_SM100_FAST_MISS = None


def weave_mega_moe(
    y: "torch.Tensor",
    l1_weights: Any,
    l2_weights: Any = None,
    sym_buffer: Any = None,
    mma_type: Optional[str] = None,
    *,
    hidden_states: Optional["torch.Tensor"] = None,
    x_scale: Optional["torch.Tensor"] = None,
    topk_idx: Optional["torch.Tensor"] = None,
    topk_weights: Optional["torch.Tensor"] = None,
    precision_mode: Optional[str] = None,
    activation: str = "swiglu",
    activation_clamp: Optional[float] = None,
    fast_math: bool = True,
    routing_stats: Optional[Any] = None,
    num_global_tokens: Optional[int] = None,
    cuda_graph_safe: Optional[bool] = None,
    tokens_uniform: Optional[bool] = None,
    routed_scaling_factor: float = 1.0,
    input_scale_quant: Optional[Union[float, "torch.Tensor"]] = None,
    site: Optional[Any] = None,
    config: Optional[Any] = None,
    is_capturing: Optional[bool] = None,
    **kwargs,
) -> "torch.Tensor":
    """Unified fused MoE execution entry point.

    ``site`` is the caller's call-site id (SGLang passes ``layer_id``): layers
    sharing one symmetric buffer keep independent fixed-lag selector state keyed
    by ``(sym_buffer, site)``. ``config`` is an explicit ``WeaveConfig`` or knob
    mapping that bypasses selection and is passed directly to C++ (no ``os.environ``
    mutation). ``is_capturing`` forwards the caller's already-known CUDA-graph capture
    state so the selector skips a redundant driver query for the same fact.

    ``num_global_tokens`` is the token count summed over all ranks (globally
    consistent). It lets runtime selection rescale its periodic routing sample to
    the current step immediately; without it, a token-count change is only picked
    up at the next extract (up to 16 steps later). ``tokens_uniform=True`` is the
    caller's guarantee that every rank holds the same local token count, deriving
    the hint as ``local x world``; if the guarantee is wrong the first-call
    cross-rank agreement check raises instead of launching mismatched variants.
    """
    global _MEGA_DISPATCH, _MEGA_MOD, _DEFAULT_MEGA_DISPATCH
    global _SM90_FAST_FN, _SM90_FAST_MISS, _SM100_FAST_FN, _SM100_FAST_MISS
    # Exact-type steady-state pre-staged NV fast paths (H2 SM90 / B1a SM100):
    # skip kwargs dict creation and intermediate dispatch frames when unpatched.
    if (hidden_states is None and not kwargs and config is None
            and precision_mode is None and tokens_uniform is not False
            and type(sym_buffer) is BaseSymmBuffer
            and not sym_buffer.num_shared_experts
            and activation in ("swiglu", "silu")
            and type(num_global_tokens) is int and num_global_tokens > 0
            and type(l1_weights) is TransformedMoEWeights and l2_weights is None
            and l1_weights.shared_l1_weights is None
            and l1_weights.shared_l2_weights is None):
        _bname = sym_buffer.backend_name
        if _bname == "sm90" and mma_type == "fp8xfp8":
            if _MEGA_MOD is None:
                from . import mega as _mega_mod
                from .backends import nv as _nv_mod
                _MEGA_MOD = _mega_mod
                _DEFAULT_MEGA_DISPATCH = _nv_mod.weave_mega_moe
                _SM90_FAST_FN = _nv_mod._weave_sm90_fast
                _SM90_FAST_MISS = _nv_mod._SM90_FAST_MISS
                _SM100_FAST_FN = _nv_mod._weave_sm100_fast
                _SM100_FAST_MISS = _nv_mod._SM100_FAST_MISS
            if (_MEGA_DISPATCH is None
                    and _MEGA_MOD.weave_mega_moe is _DEFAULT_MEGA_DISPATCH
                    and _SM90_FAST_FN is not None):
                _fast_out = _SM90_FAST_FN(
                    y, l1_weights.l1_weights, l1_weights.l2_weights,
                    sym_buffer, sym_buffer._inner, num_global_tokens,
                    activation_clamp, fast_math, site, tokens_uniform, is_capturing,
                )
                if _fast_out is not _SM90_FAST_MISS:
                    return _fast_out
        elif (_bname == "sm100" and routed_scaling_factor == 1.0
              and mma_type in ("fp8xfp4", "bf16", "fp4xfp4")):
            if _MEGA_MOD is None:
                from . import mega as _mega_mod
                from .backends import nv as _nv_mod
                _MEGA_MOD = _mega_mod
                _DEFAULT_MEGA_DISPATCH = _nv_mod.weave_mega_moe
                _SM90_FAST_FN = _nv_mod._weave_sm90_fast
                _SM90_FAST_MISS = _nv_mod._SM90_FAST_MISS
                _SM100_FAST_FN = _nv_mod._weave_sm100_fast
                _SM100_FAST_MISS = _nv_mod._SM100_FAST_MISS
            if (_MEGA_DISPATCH is None
                    and _MEGA_MOD.weave_mega_moe is _DEFAULT_MEGA_DISPATCH
                    and _SM100_FAST_FN is not None):
                _fast_out = _SM100_FAST_FN(
                    y, l1_weights, sym_buffer, sym_buffer._inner, mma_type,
                    num_global_tokens, activation_clamp, fast_math,
                    site, tokens_uniform, is_capturing,
                )
                if _fast_out is not _SM100_FAST_MISS:
                    return _fast_out
    # Fast path for steady-state pre-staged NV and gfx942 launches: skips repeated
    # hidden_states/shared/str-normalisation checks and routes straight to the
    # single _MEGA_DISPATCH call below (preserving all validation invariants).
    if (hidden_states is None and not kwargs
            and tokens_uniform is not False
            and type(sym_buffer) is BaseSymmBuffer
            and not sym_buffer.num_shared_experts
            and activation in ("swiglu", "silu")
            and (sym_buffer.backend_name != "gfx942"
                 or (activation_clamp is None and fast_math is True
                     and (num_global_tokens is None
                          or (type(num_global_tokens) is int and num_global_tokens > 0))))
            and (type(l1_weights) is not TransformedMoEWeights
                 or (l1_weights.shared_l1_weights is None
                     and l1_weights.shared_l2_weights is None
                     and (l1_weights.precision_mode != "fp4xfp4"
                          or routed_scaling_factor == 1.0)))):
        if num_global_tokens is not None and not (type(num_global_tokens) is int and num_global_tokens > 0):
            _gt_val, _gt_err = _coerce_gt(num_global_tokens)
            if _gt_err is None:
                num_global_tokens = _gt_val
        if sym_buffer.backend_name == "gfx942":
            kwargs = {}
        else:
            kwargs = {"activation": "swiglu", "fast_math": fast_math}
            if activation_clamp is not None:
                kwargs["activation_clamp"] = activation_clamp
    else:
        if sym_buffer is None:
            raise WeaveUnsupportedConfigError("sym_buffer must be provided to weave_mega_moe")
        if int(getattr(sym_buffer, "num_shared_experts", 0) or 0) > 0:
            raise NotImplementedError(
                "weave_mega_moe does not fuse shared experts yet "
                f"(buffer num_shared_experts={sym_buffer.num_shared_experts}); "
                "run them as a separate dense path")
        if isinstance(l1_weights, TransformedMoEWeights) and (
                l1_weights.shared_l1_weights is not None or l1_weights.shared_l2_weights is not None):
            raise NotImplementedError(
                "weave_mega_moe does not fuse shared experts yet (shared weights were provided); "
                "run them as a separate dense path")
        # A 0-token local rank is NOT rejected here: every EP rank must enter the
        # coordinated runtime protocol together.  The gfx942 EP8 gate refuses empty
        # ranks uniformly inside AMDEP8Runtime._resolve (after the first lockstep
        # collective), so an idle rank raises on ALL ranks instead of exiting locally
        # and leaving its peers blocked in a collective it never joined.

        # Unpack TransformedMoEWeights metadata when passed as the 2nd argument.
        eff_input_scale_quant = input_scale_quant
        if isinstance(l1_weights, TransformedMoEWeights):
            if eff_input_scale_quant is None:
                eff_input_scale_quant = l1_weights.input_scale_quant
            if (l1_weights.precision_mode == "fp4xfp4" and routed_scaling_factor != 1.0
                    and not (isinstance(sym_buffer, BaseSymmBuffer)
                             and sym_buffer.kernel_base == "v2"
                             and hidden_states is not None)):
                kwargs.setdefault("routed_scaling_factor", float(routed_scaling_factor))

        # Optional input staging (when caller passes raw hidden_states/topk_idx/topk_weights).
        # gfx942 EP8 is a collective: a rank-local staging/shape refusal must not exit
        # before the group's first exchange, so it travels to AMDEP8Runtime.prepare() as
        # ``_amd_local_error`` and rejects on EVERY rank there.
        _amd_local_error: Optional[str] = None
        _amd_ep8 = isinstance(sym_buffer, BaseSymmBuffer) and sym_buffer.backend_name == "gfx942"
        if hidden_states is not None:
            try:
                if topk_idx is None or topk_weights is None:
                    raise WeaveUnsupportedConfigError(
                        "topk_idx and topk_weights are required when hidden_states is passed")
                if not isinstance(sym_buffer, BaseSymmBuffer):
                    raise WeaveUnsupportedConfigError(
                        "Passing hidden_states directly requires a BaseSymmBuffer from allocate_symm_buffer()"
                    )
                n_hidden, n_y, n_idx, n_w = (int(hidden_states.shape[0]), int(y.shape[0]),
                                             int(topk_idx.shape[0]), int(topk_weights.shape[0]))
                if y.ndim != 2 or int(y.shape[1]) != sym_buffer.hidden:
                    raise WeaveUnsupportedConfigError(
                        f"y must be 2-D [tokens, {sym_buffer.hidden}], got shape {tuple(y.shape)}")
                capturing = bool(is_capturing) or _is_stream_capturing()
                is_capturing = capturing
                if capturing:
                    # Graph/bucket mode replays a fixed bucket of height n_y = y.shape[0]:
                    # 0 <= t <= bucket <= capacity.  The routing tensors may carry either the
                    # valid height t or the full bucket height; staging slices them to [:t] and
                    # scrubs the [t:bucket] tail so a replay never dispatches stale rows.
                    cap = int(sym_buffer.num_max_tokens_per_rank)
                    if not (0 <= n_hidden <= n_y <= cap):
                        raise WeaveUnsupportedConfigError(
                            f"graph bucket requires 0 <= hidden_states rows ({n_hidden}) <= y rows "
                            f"({n_y}) <= capacity ({cap})")
                    if n_idx not in (n_hidden, n_y) or n_w not in (n_hidden, n_y):
                        raise WeaveUnsupportedConfigError(
                            f"graph bucket requires topk_idx/topk_weights rows == hidden_states rows "
                            f"({n_hidden}) or the bucket height ({n_y}), got {n_idx}/{n_w}")
                elif not (n_hidden == n_y == n_idx == n_w):
                    raise WeaveUnsupportedConfigError(
                        f"eager row counts must match: hidden_states={n_hidden}, y={n_y}, "
                        f"topk_idx={n_idx}, topk_weights={n_w} "
                        f"(stale rows from a previous layer would be dispatched)")
                # Nothing is written before stage_inputs() validated the scales: it scrubs the
                # [t:bucket] tail itself, so an invalid input leaves all five buffers untouched.
                sym_buffer.stage_inputs(
                    hidden_states,
                    topk_idx,
                    topk_weights,
                    x_scale=x_scale,
                    routed_scaling_factor=routed_scaling_factor,
                    input_scale_quant=eff_input_scale_quant,
                    padded_bucket=capturing,
                    bucket=n_y,
                )
                if capturing and n_hidden < n_y:
                    # The kernel only writes the valid rows, so the bucket tail of the output
                    # would otherwise keep the previous replay's results.
                    y[n_hidden:n_y].zero_()
            except Exception as exc:
                if not _amd_ep8:
                    raise
                _amd_local_error = f"{type(exc).__name__}: {exc}"

        # SGLang staged-input SM100 fast path: once inputs are staged into BaseSymmBuffer,
        # route steady-state unpatched launches (including DP attention with explicit
        # num_global_tokens and tokens_uniform=False) straight into _weave_sm100_fast so
        # every MoE layer skips slow-path dict packing, duplicate capture checks, and
        # precision env re-parsing.  Any WEAVE_PRECISION_MODE env override bypasses this
        # path so dynamic precision overrides keep exact slow-path semantics.
        if (hidden_states is not None and not kwargs and config is None
                and precision_mode is None and routed_scaling_factor == 1.0
                and type(sym_buffer) is BaseSymmBuffer
                and sym_buffer.backend_name == "sm100"
                and not sym_buffer.num_shared_experts
                and activation in ("swiglu", "silu")
                and type(num_global_tokens) is int and num_global_tokens > 0
                and type(l1_weights) is TransformedMoEWeights and l2_weights is None
                and l1_weights.shared_l1_weights is None
                and l1_weights.shared_l2_weights is None):
            _fast_mode = mma_type
            if (_fast_mode is None
                    and not os.environ.get("WEAVE_PRECISION_MODE")
                    and not os.environ.get("WEAVE_KNOB_PRECISION_MODE")):
                _fast_mode = sym_buffer.precision_mode
            if _fast_mode in ("fp8xfp4", "bf16", "fp4xfp4"):
                if _MEGA_MOD is None:
                    from . import mega as _mega_mod
                    from .backends import nv as _nv_mod
                    _MEGA_MOD = _mega_mod
                    _DEFAULT_MEGA_DISPATCH = _nv_mod.weave_mega_moe
                    _SM90_FAST_FN = _nv_mod._weave_sm90_fast
                    _SM90_FAST_MISS = _nv_mod._SM90_FAST_MISS
                    _SM100_FAST_FN = _nv_mod._weave_sm100_fast
                    _SM100_FAST_MISS = _nv_mod._SM100_FAST_MISS
                if (_MEGA_DISPATCH is None
                        and _MEGA_MOD.weave_mega_moe is _DEFAULT_MEGA_DISPATCH
                        and _SM100_FAST_FN is not None):
                    _fast_out = _SM100_FAST_FN(
                        y, l1_weights, sym_buffer, sym_buffer._inner, _fast_mode,
                        num_global_tokens, activation_clamp, fast_math,
                        site, tokens_uniform, is_capturing,
                    )
                    if _fast_out is not _SM100_FAST_MISS:
                        return _fast_out
                    # Warm _weave_mode_cache on the first call when mma_type was omitted
                    # and no env precision override is active, so call #2+ hits fast path.
                    if mma_type is None:
                        mma_type = _fast_mode

        if tokens_uniform is False and num_global_tokens is None:
            # local * ep_size would be a fabricated global count: ranks would scale the
            # sampled features differently and could launch different collective variants.
            _msg = (
                "tokens_uniform=False requires an explicit num_global_tokens (the token count "
                "summed over all ranks); Weave cannot derive it from this rank's local share")
            if not _amd_ep8:
                raise ValueError(_msg)
            if _amd_local_error is None:
                _amd_local_error = f"ValueError: {_msg}"
        if num_global_tokens is not None:
            _gt_val, _gt_err = _coerce_gt(num_global_tokens)
            if _gt_err is not None and _amd_ep8:
                _gt_msg = f"ValueError: {_gt_err}"
                _amd_local_error = (f"{_amd_local_error}; {_gt_msg}"
                                    if _amd_local_error else _gt_msg)
            elif _gt_err is None:
                num_global_tokens = _gt_val
        if _amd_local_error is not None:
            # Deferral is deliberate: the error rides AMDEP8Runtime's first collective status
            # exchange so every rank rejects with the same message instead of one rank exiting.
            kwargs["_amd_local_error"] = _amd_local_error

        act = str(activation).strip().lower()
        if act in ("swiglu", "silu"):
            act = "swiglu"
        if activation_clamp is not None:
            kwargs["activation_clamp"] = activation_clamp
        if not isinstance(sym_buffer, BaseSymmBuffer) or sym_buffer.backend_name != "gfx942":
            kwargs.setdefault("activation", act)
            kwargs.setdefault("fast_math", fast_math)

    dispatch_fn = _MEGA_DISPATCH
    if dispatch_fn is None:
        if _MEGA_MOD is None:
            from . import mega as _mega_mod
            from .backends import nv as _nv_mod
            _MEGA_MOD = _mega_mod
            _DEFAULT_MEGA_DISPATCH = _nv_mod.weave_mega_moe
            _SM90_FAST_FN = _nv_mod._weave_sm90_fast
            _SM90_FAST_MISS = _nv_mod._SM90_FAST_MISS
            _SM100_FAST_FN = _nv_mod._weave_sm100_fast
            _SM100_FAST_MISS = _nv_mod._SM100_FAST_MISS
        dispatch_fn = _MEGA_MOD.weave_mega_moe

    return dispatch_fn(
        y,
        l1_weights,
        l2_weights,
        sym_buffer,
        mma_type,
        precision_mode=precision_mode,
        routing_stats=routing_stats,
        num_global_tokens=num_global_tokens,
        cuda_graph_safe=cuda_graph_safe,
        tokens_uniform=tokens_uniform,
        site=site,
        config=config,
        is_capturing=is_capturing,
        **kwargs,
    )


__all__ = [
    "CapabilityReport", "supports_moe_config", "quantize_nvfp4", "mega_moe_pre_dispatch",
    "BaseSymmBuffer", "allocate_symm_buffer", "TransformedMoEWeights", "transform_moe_weights",
    "precompile_mega_moe_variants", "weave_mega_moe",
]
