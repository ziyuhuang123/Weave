"""Framework-facing symmetric buffer wrapper and its hardware-aware allocator."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Union

from . import ops as _ops  # API symbols resolve through the facade: ops stays the patch point
from .exceptions import WeaveIPCError, WeaveUnsupportedConfigError

if TYPE_CHECKING:
    import torch  # noqa: F401  (annotations are strings; torch is imported lazily at runtime)


class BaseSymmBuffer:
    """Unified framework-facing wrapper over SM10x, SM90, and MI308X symmetric buffers."""

    def __init__(self, inner: Any, backend_name: str, precision_mode: str,
                 kernel_base: Optional[str] = None):
        self._inner = inner
        self.backend_name = backend_name
        self.precision_mode = precision_mode
        self.kernel_base = kernel_base if kernel_base is not None else getattr(inner, "kernel_base", "v1")
        self.last_selection: Any = None
        self._destroyed = False

    @property
    def group(self):
        return self._inner.group

    @property
    def ep_size(self) -> int:
        return int(self._inner.group.size()) if self._inner.group is not None else 0

    @property
    def rank(self) -> int:
        return int(self._inner.group.rank()) if self._inner.group is not None else 0

    @property
    def num_experts(self) -> int:
        return int(self._inner.num_experts)

    @property
    def num_topk(self) -> int:
        return int(self._inner.num_topk)

    @property
    def hidden(self) -> int:
        return int(self._inner.hidden)

    @property
    def intermediate_hidden(self) -> int:
        return int(self._inner.intermediate_hidden)

    @property
    def num_shared_experts(self) -> int:
        return int(getattr(self._inner, "num_shared_experts", 0) or 0)

    @property
    def num_max_tokens_per_rank(self) -> int:
        return int(self._inner.num_max_tokens_per_rank)

    @property
    def mma_type(self) -> str:
        return str(getattr(self._inner, "mma_type", self.precision_mode))

    @property
    def x(self):
        return self._inner.x

    def invalidate_rows(self, start: int, stop: int) -> None:
        """Mark rows ``[start:stop]`` of a fixed graph bucket as unused.

        A captured bucket is replayed at its full height.  Clearing only the routing
        left the previous layer's activations and scales in ``x``/``x_sf``, so the tail
        must be scrubbed alongside the expert ids and weights.
        """
        if self._destroyed:
            raise WeaveIPCError("Symmetric buffer has already been destroyed")
        if stop <= start:
            return
        inner = self._inner
        idx = getattr(inner, "topk_idx", None)
        if idx is not None:
            # Expert id -1 is the kernel's inactive sentinel; zeroed weights/scales ensure
            # stale activations cannot contribute even if a consumer ignores the sentinel.
            idx[start:stop].fill_(-1)
        w = getattr(inner, "topk_weights", None)
        if w is not None:
            w[start:stop].zero_()
        for name in ("x", "x_sf"):
            t = getattr(inner, name, None)
            if t is not None:
                t[start:stop].zero_()

    @property
    def x_sf(self):
        return self._inner.x_sf

    @property
    def topk_idx(self):
        return self._inner.topk_idx

    @property
    def topk_weights(self):
        return self._inner.topk_weights

    def _validate_stage_shapes(self, hidden_states, topk_idx, topk_weights, x_scale,
                               t: int, bucket: int, padded_bucket: bool) -> None:
        """Reject mismatched/broadcastable inputs before any ``copy_`` can widen them.

        ``copy_`` broadcasts a 1-row ``topk_weights`` across every token, which silently
        turns per-token routing into a constant.  Row counts must therefore be exact in
        eager mode; a padded Graph bucket may additionally carry full-height routing.
        """
        torch = _ops._get_torch()
        allowed = (t, bucket) if padded_bucket else (t,)
        if hidden_states.ndim != 2:
            raise WeaveUnsupportedConfigError(
                f"hidden_states must be 2-D [tokens, hidden], got shape {tuple(hidden_states.shape)}")
        packed = hidden_states.dtype in (torch.uint8, torch.int8)
        want_h = self.hidden // 2 if packed else self.hidden
        if int(hidden_states.shape[1]) != want_h:
            raise WeaveUnsupportedConfigError(
                f"hidden_states width {int(hidden_states.shape[1])} != buffer hidden "
                f"{want_h} ({'packed FP4 bytes' if packed else 'elements'})")
        for name, tensor in (("topk_idx", topk_idx), ("topk_weights", topk_weights)):
            if tensor.ndim != 2 or int(tensor.shape[1]) != self.num_topk:
                raise WeaveUnsupportedConfigError(
                    f"{name} must be 2-D [tokens, {self.num_topk}], got shape {tuple(tensor.shape)}")
            if int(tensor.shape[0]) not in allowed:
                raise WeaveUnsupportedConfigError(
                    f"{name} rows {int(tensor.shape[0])} must be {t}"
                    + (f" or the bucket height {bucket}" if padded_bucket else "")
                    + " (broadcasting a 1-row routing tensor is not allowed)")
        if x_scale is not None:
            if getattr(x_scale, "ndim", None) != 2:
                raise WeaveUnsupportedConfigError(
                    f"x_scale must be 2-D [tokens, scale_cols], got shape "
                    f"{tuple(getattr(x_scale, 'shape', ()))} (1-D/broadcastable per-token "
                    "scales are not allowed)")
            if int(x_scale.shape[0]) not in allowed:
                raise WeaveUnsupportedConfigError(
                    f"x_scale rows {int(x_scale.shape[0])} must be {t}"
                    + (f" or the bucket height {bucket}" if padded_bucket else ""))
            # Reject a broadcastable/mismatched scale: copy_ would silently widen a
            # [t, 1] or [t, 2] scale into the buffer's scale slot with the wrong dtype,
            # corrupting the dequant recipe.  Width and dtype must match the buffer's
            # scale slot exactly.
            sf = getattr(self._inner, "x_sf", None)
            if sf is not None:
                if getattr(sf, "ndim", 0) == 2 and int(x_scale.shape[1]) != int(sf.shape[1]):
                    raise WeaveUnsupportedConfigError(
                        f"x_scale width {int(x_scale.shape[1])} != buffer scale width "
                        f"{int(sf.shape[1])}; broadcasting a per-token scale is not allowed")
                sf_dtype = getattr(sf, "dtype", None)
                xs_dtype = getattr(x_scale, "dtype", None)
                if sf_dtype is not None and xs_dtype is not None and xs_dtype != sf_dtype:
                    raise WeaveUnsupportedConfigError(
                        f"x_scale dtype {xs_dtype} != buffer scale dtype {sf_dtype}; "
                        "pass the exact per-token scale dtype expected by the buffer")

    def stage_inputs(
        self,
        hidden_states: "torch.Tensor",
        topk_idx: "torch.Tensor",
        topk_weights: "torch.Tensor",
        *,
        x_scale: Optional["torch.Tensor"] = None,
        routed_scaling_factor: float = 1.0,
        input_scale_quant: Optional[Union[float, "torch.Tensor"]] = None,
        padded_bucket: bool = False,
        bucket: Optional[int] = None,
    ) -> int:
        """Stage ``hidden_states`` rows into the symmetric slots (CUDA-graph-safe).

        ``bucket`` is the explicit graph bucket height (``y.shape[0]``): only
        ``[:t]`` is copied and the ``[t:bucket]`` tail of ``x``, ``x_sf`` and the
        routing tensors is scrubbed.  Rows ``[bucket:capacity]`` are left untouched
        so a smaller captured bucket cannot clobber sentinel/unused capacity rows.
        ``padded_bucket=True`` without an explicit ``bucket`` keeps the legacy
        bucket=capacity behaviour.
        """
        if self._destroyed:
            raise WeaveIPCError("Symmetric buffer has already been destroyed")
        t = int(hidden_states.shape[0])
        capacity = int(self.num_max_tokens_per_rank)
        if t > capacity:
            raise WeaveUnsupportedConfigError(
                f"num_tokens ({t}) exceeds buffer num_max_tokens_per_rank ({capacity})"
            )
        if bucket is None:
            eff_bucket = capacity if padded_bucket else t
        else:
            eff_bucket = int(bucket)
            if t < 0 or eff_bucket < t or eff_bucket > capacity:
                raise WeaveUnsupportedConfigError(
                    f"bucket height {eff_bucket} must satisfy 0 <= num_tokens ({t}) <= "
                    f"bucket <= capacity ({capacity})")
        graph_mode = bool(padded_bucket or eff_bucket > t)
        self._validate_stage_shapes(hidden_states, topk_idx, topk_weights, x_scale,
                                    t, eff_bucket, graph_mode)
        staged = self._stage_rows(
            hidden_states, topk_idx, topk_weights,
            x_scale=x_scale, routed_scaling_factor=routed_scaling_factor,
            input_scale_quant=input_scale_quant,
        )
        if graph_mode and t < eff_bucket:
            # Scrub only the replayed bucket's unused tail [t:bucket); rows above the bucket
            # height are untouched so a smaller captured graph cannot clobber capacity rows.
            self.invalidate_rows(t, eff_bucket)
        return staged

    def _stage_rows(
        self,
        hidden_states: "torch.Tensor",
        topk_idx: "torch.Tensor",
        topk_weights: "torch.Tensor",
        *,
        x_scale: Optional["torch.Tensor"] = None,
        routed_scaling_factor: float = 1.0,
        input_scale_quant: Optional[Union[float, "torch.Tensor"]] = None,
    ) -> int:
        """Stage input activations and routing metadata into symmetric slots (CUDA-graph-safe)."""
        if self._destroyed:
            raise WeaveIPCError("Symmetric buffer has already been destroyed")
        torch = _ops._get_torch()
        t = int(hidden_states.shape[0])
        if t > self.num_max_tokens_per_rank:
            raise WeaveUnsupportedConfigError(
                f"num_tokens ({t}) exceeds buffer num_max_tokens_per_rank ({self.num_max_tokens_per_rank})"
            )
        if t == 0:
            # A 0-row copy still bumps topk_idx._version so version-tracking callers
            # stay in lockstep across busy and idle (0-token) EP ranks. The unified
            # fixed-lag RuntimeSelector also runs agreement + all_reduce unconditionally
            # on 0-token steps so every rank issues identical collective counts.
            inner = self._inner
            inner.topk_idx[:0].copy_(topk_idx[:0].to(inner.topk_idx.dtype))
            return 0

        # In Graph/bucket mode the routing tensors may carry the full bucket height;
        # only the valid [:t] rows are staged (the [t:bucket] tail is scrubbed by
        # invalidate_rows).  Slicing here keeps copy_ from broadcasting or mismatching.
        topk_idx = topk_idx[:t]
        topk_weights = topk_weights[:t]
        if x_scale is not None:
            x_scale = x_scale[:t]

        inner = self._inner
        fold_routed = (self.precision_mode != "fp4xfp4" or self.kernel_base == "v2")
        # The v2 (upstream) NVFP4 kernel dequantizes activations as
        # e2m1 * e4m3(sf) * x_scales[token]: the outer scale is per token and lives
        # in the buffer, so staging must write that slot too (per_token_scale).
        v2_nvfp4 = (self.kernel_base == "v2" and self.precision_mode == "fp4xfp4")
        if (self.backend_name == "sm100" and self.precision_mode in ("fp4xfp4", "fp8xfp4")
                and x_scale is None
                and (v2_nvfp4
                     or (hidden_states.dtype == torch.bfloat16
                         and (input_scale_quant is None
                              or (self.precision_mode == "fp4xfp4"
                                  and isinstance(input_scale_quant, float)))))):
            # One fused CUDA launch quantizes into the symmetric slots and copies
            # the routing metadata, avoiding ~40 separate elementwise launches.
            # The global input_scale_quant does not apply to the per-token recipe.
            inv_g = (float(input_scale_quant)
                     if not v2_nvfp4 and self.precision_mode == "fp4xfp4"
                     and input_scale_quant is not None
                     else 1.0)
            return _ops.mega_moe_pre_dispatch(
                hidden_states, topk_idx, topk_weights, inner,
                mma_type=self.precision_mode,
                weight_scale=float(routed_scaling_factor) if fold_routed else 1.0,
                inv_global_scale=inv_g,
                per_token_scale=v2_nvfp4,
            )
        if self.backend_name == "sm100":
            if self.precision_mode == "bf16":
                x_bf16 = hidden_states if hidden_states.dtype == torch.bfloat16 else hidden_states.to(torch.bfloat16)
                inner.x[:t].copy_(x_bf16)
            elif self.precision_mode == "fp4xfp4":
                if hidden_states.dtype in (torch.uint8, torch.int8) and x_scale is not None:
                    inner.x[:t].copy_(hidden_states.view(torch.uint8))
                    inner.x_sf[:t].copy_(x_scale.view(torch.int32))
                else:
                    x_q, x_sf = _ops.quantize_nvfp4(hidden_states, inv_global_scale=input_scale_quant, pack_sf=True)
                    inner.x[:t].copy_(x_q.view(torch.uint8))
                    inner.x_sf[:t].copy_(x_sf)
            else:
                # SM10x fp8xfp4 (MXFP8 per-32 packed UE8M0 activations)
                if hidden_states.dtype == torch.float8_e4m3fn and x_scale is not None and x_scale.dtype == torch.int32:
                    inner.x[:t].copy_(hidden_states)
                    inner.x_sf[:t].copy_(x_scale)
                else:
                    from .utils.math import per_token_cast_to_fp8
                    x_fp8, x_sf = per_token_cast_to_fp8(
                        hidden_states, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True
                    )
                    inner.x[:t].copy_(x_fp8)
                    inner.x_sf[:t].copy_(x_sf)
        elif self.backend_name == "sm90":
            if hidden_states.dtype == torch.float8_e4m3fn and x_scale is not None and x_scale.dtype == torch.float32:
                inner.x[:t].copy_(hidden_states)
                inner.x_sf[:t].copy_(x_scale)
            else:
                from .utils.math import per_token_cast_to_fp8
                x_fp8, x_sf = per_token_cast_to_fp8(hidden_states, use_ue8m0=False, gran_k=128)
                inner.x[:t].copy_(x_fp8)
                inner.x_sf[:t].copy_(x_sf)
        elif self.backend_name == "gfx942":
            fp8_dtype = getattr(torch, "float8_e4m3fnuz", torch.float8_e4m3fn)
            if hidden_states.dtype == fp8_dtype and x_scale is not None and x_scale.dtype == torch.float32:
                inner.x[:t].copy_(hidden_states)
                inner.x_sf[:t].copy_(x_scale)
            else:
                h = hidden_states.shape[1]
                blocks = hidden_states.float().view(t, h // 128, 128)
                sf = (blocks.abs().amax(dim=2) / 240.0).clamp_min(1e-4)
                x_q = (blocks / sf.unsqueeze(2)).to(fp8_dtype).view(t, h)
                inner.x[:t].copy_(x_q)
                inner.x_sf[:t].copy_(sf)
        else:
            raise WeaveUnsupportedConfigError(f"Unsupported backend {self.backend_name!r}")

        # Skip redundant dtype casts on the hot SGLang staging path when callers already pass
        # matching dtypes (avoids extra PyTorch dispatcher checks across every MoE layer).
        ti_src = topk_idx if topk_idx.dtype == inner.topk_idx.dtype else topk_idx.to(inner.topk_idx.dtype)
        inner.topk_idx[:t].copy_(ti_src)
        tw = (topk_weights if topk_weights.dtype == inner.topk_weights.dtype
              else topk_weights.to(inner.topk_weights.dtype))
        if routed_scaling_factor != 1.0 and fold_routed:
            tw = tw * float(routed_scaling_factor)
        inner.topk_weights[:t].copy_(tw)
        return t

    def destroy(self) -> None:
        """Idempotently release underlying symmetric / IPC memory handles."""
        if self._destroyed:
            return
        self._destroyed = True
        if hasattr(self._inner, "destroy"):
            self._inner.destroy()


def allocate_symm_buffer(
    group: Any,
    *,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden_size: int,
    intermediate_size: int,
    precision_mode: str = "auto",
    num_shared_experts: int = 0,
    activation: str = "swiglu",
    base: Optional[BaseSymmBuffer] = None,
    kernel_base: Optional[str] = None,
) -> BaseSymmBuffer:
    """Allocate a hardware-appropriate symmetric communication buffer for Weave MoE.

    On SM10x, ``kernel_base`` (or ``WEAVE_KERNEL_BASE``) selects
    the shared v2 base across ``fp8xfp4`` (v2_inference) and ``fp4xfp4``
    (``SymmBufferV2``). ``'v1'`` (or ``'legacy'``) selects the v1 fallback for
    ``fp4xfp4`` and ``bf16``; ``fp8xfp4`` rejects it because its v1 kernel was removed.
    """
    ep_size = int(group.size())
    report = _ops.supports_moe_config(
        num_experts=num_experts,
        top_k=num_topk,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        ep_size=ep_size,
        precision_mode=precision_mode,
        num_shared_experts=num_shared_experts,
        activation=activation,
        kernel_base=kernel_base,
    )
    if not report.supported or report.backend is None or report.canonical_precision is None:
        raise WeaveUnsupportedConfigError(report.reason)

    act = "swiglu" if str(activation).strip().lower() == "silu" else str(activation).strip().lower()
    from .mega import (
        Gfx942Ep8Buffer,
        create_sm100_symm_buffer,
        get_symm_buffer_for_sm90_mega_moe,
    )

    try:
        if report.backend == "sm100":
            base_inner = base._inner if isinstance(base, _ops.BaseSymmBuffer) else base
            inner = create_sm100_symm_buffer(
                group,
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                hidden_size,
                intermediate_size,
                num_shared_experts=num_shared_experts,
                canonical_precision=report.canonical_precision,
                activation=act,
                base=base_inner,
                kernel_base=kernel_base,
            )
            return _ops.BaseSymmBuffer(inner, "sm100", report.canonical_precision,
                                       kernel_base=getattr(inner, "kernel_base", "v1"))

        if report.backend == "sm90":
            inner = get_symm_buffer_for_sm90_mega_moe(
                group,
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                hidden_size,
                intermediate_size,
                use_fp8_dispatch=True,
                activation=act,
            )
            return _ops.BaseSymmBuffer(inner, "sm90", "fp8xfp8")

        if report.backend == "gfx942":
            inner = Gfx942Ep8Buffer(
                group,
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                hidden_size,
                intermediate_size,
                num_shared_experts=num_shared_experts,
                mma_type="fp8xfp8",
                activation=act,
            )
            return _ops.BaseSymmBuffer(inner, "gfx942", "fp8xfp8")
    except WeaveUnsupportedConfigError:
        raise
    except Exception as exc:
        raise WeaveIPCError(f"Failed to allocate Weave symmetric buffer on {report.backend}: {exc}") from exc

    raise WeaveUnsupportedConfigError(f"Unsupported backend {report.backend!r}")
