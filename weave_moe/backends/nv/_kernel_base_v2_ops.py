"""Verbatim-upstream v2 MegaMoE buffer marker, weight transforms and launch wrappers."""
from __future__ import annotations

from typing import Any, Optional, Tuple, Union

from . import kernel_base as _kb  # facade owns the constants, lazy torch and retired ABI


class SymmBufferV2:
    """Retired upstream v2 layout.  Kept only as a calibration-identity marker.

    ``_C`` ships no ``v2`` submodule, so this buffer cannot be constructed.  The type
    survives because ``v2_sgl`` remains a distinct profile/calibration identity: a
    profile measured on the upstream base must never be handed to a Weave inference
    buffer.  Constructing one raises instead of reaching a missing ABI.
    """

    kernel_base = "v2"
    # Distinguishes the verbatim upstream base from SymmBuffer(kernel_base="v2"),
    # which is Weave's own v2_inference kernel: different timings, different profile.
    upstream_v2_base = True

    @property
    def weave_precision(self) -> Optional[str]:
        """Weave's canonical precision name for this buffer's upstream ``mma_type``."""
        return _kb._WEAVE_PRECISION.get(self.mma_type)

    def __init__(self, group: Any, num_experts: int, num_max_tokens_per_rank: int,
                 num_topk: int, hidden: int, intermediate_hidden: int,
                 num_shared_experts: int = 0, mma_type: str = "fp8xfp4",
                 activation: str = "swiglu", recipe: Optional[Tuple[int, int, int]] = None,
                 recipe_a: Optional[Tuple[int, int]] = None, recipe_b: Optional[Tuple[int, int]] = None,
                 base: Optional["SymmBufferV2"] = None, gather_output: bool = False):
        raise NotImplementedError(_kb._RETIRED_ABI)

    def destroy(self):
        """Release this rank's symmetric buffer and its views.

        Must be called on **every** rank of the group, after that rank's last MegaMoE
        launch has completed. Peers map this allocation, so freeing it while another
        rank is still launching reads freed memory. Only the local device is
        synchronized here; there is no cross-rank barrier, because a rank that never
        calls destroy would then hang the ones that do.
        """
        if self.buffer is not None and getattr(self.buffer, "is_cuda", False):
            _kb.torch.cuda.synchronize()
        self.handle = None
        for name in (
            "x", "x_sf", "topk_idx", "topk_weights",
            "shared_l1_acts", "shared_l1_acts_sf",
            "shared_l2_acts", "shared_l2_acts_sf",
            "l1_acts", "l1_acts_sf", "l2_acts", "l2_acts_sf",
            "x_scales", "gathered_y",
        ):
            setattr(self, name, None)
        self.buffer = None
        self.group = None


def _interleave_weights(t, gran: int = 8):
    """[gate: 0..7, up: 0..7, gate: 8..15, up: 8..15, ...] instead of [gate | up]."""
    _kb._ensure_torch()
    assert t.dim() in (2, 3)
    squeeze_group_dim = t.dim() == 2
    if squeeze_group_dim:
        t = t.unsqueeze(0)
    g, n, *rest = t.shape
    half = n // 2
    gate = t[:, :half].reshape(g, half // gran, gran, *rest)
    up = t[:, half:].reshape(g, half // gran, gran, *rest)
    result = _kb.torch.empty_like(t).copy_(_kb.torch.stack([gate, up], dim=2).reshape(g, n, *rest))
    return result.squeeze(0) if squeeze_group_dim else result


def _interleave_weights_packed_fp4(t):
    """Dense ``kind::mxf4`` gate/up interleave: two packed FP4 values per byte."""
    _kb._ensure_torch()
    assert t.dim() in (2, 3)
    squeeze_group_dim = t.dim() == 2
    if squeeze_group_dim:
        t = t.unsqueeze(0)
    g, n, *rest = t.shape
    half = n // 2
    assert half % 16 == 0
    gate = t[:, :half].reshape(g, half // 16, 16, *rest)
    up = t[:, half:].reshape(g, half // 16, 16, *rest)
    result = _kb.torch.cat([gate[:, :, 0::2], up[:, :, 0::2], gate[:, :, 1::2], up[:, :, 1::2]], dim=2)
    result = _kb.torch.empty_like(t).copy_(result.reshape(g, n, *rest))
    return result.squeeze(0) if squeeze_group_dim else result


def _transpose_sf_for_utccp(sf):
    _kb._ensure_torch()
    assert sf.dtype == _kb.torch.int and sf.dim() in (2, 3)
    squeeze_group_dim = sf.dim() == 2
    if squeeze_group_dim:
        sf = sf.unsqueeze(0)
    num_groups, mn, packed_sf_k = sf.shape
    assert mn % 128 == 0
    result = (sf.reshape(num_groups, -1, 4, 32, packed_sf_k)
                .transpose(2, 3)
                .reshape(num_groups, mn, packed_sf_k))
    result = _kb.torch.empty_like(sf).copy_(result)
    return result.squeeze(0) if squeeze_group_dim else result


def transform_weights_for_mega_moe_v2(
    l1_weights: Union[Any, Tuple[Any, Any]],
    l2_weights: Union[Any, Tuple[Any, Any]],
    activation: str = "swiglu",
    mma_type: str = "fp8xfp4",
):
    """Upstream weight transform.  ``mma_type`` must match the buffer's."""
    assert activation in _kb._MEGA_MOE_ACTIVATIONS, f"Unsupported activation `{activation}`"
    if activation == "powlu_3p5":
        assert mma_type == "fp8xfp4" and isinstance(l1_weights, tuple) and isinstance(l2_weights, tuple), \
            "`powlu_3p5` requires quantized FP8 x FP4 MegaMoE weights"
    assert activation != "situ" or (
        isinstance(l1_weights, tuple) and isinstance(l2_weights, tuple)
    ), "`situ` activation needs quantized (weight, sf) MegaMoE weights"
    if activation == "relu2":
        assert isinstance(l1_weights, tuple) and isinstance(l2_weights, tuple) and mma_type in ("fp8xfp4", "fp8xfp8"), \
            "`relu2` activation needs quantized (weight, sf) `fp8xfp4` or `fp8xfp8` MegaMoE weights"
        return ((l1_weights[0], _kb._transpose_sf_for_utccp(l1_weights[1])),
                (l2_weights[0], _kb._transpose_sf_for_utccp(l2_weights[1])))
    if isinstance(l1_weights, tuple):
        interleave = _kb._interleave_weights_packed_fp4 if mma_type in ("mxf4xmxf4", "nvfp4xnvfp4") \
            else _kb._interleave_weights
        l1_transformed = (interleave(l1_weights[0]), _kb._transpose_sf_for_utccp(interleave(l1_weights[1])))
        l2_transformed = (l2_weights[0], _kb._transpose_sf_for_utccp(l2_weights[1]))
    else:
        l1_transformed = _kb._interleave_weights(l1_weights)
        l2_transformed = l2_weights
    return l1_transformed, l2_transformed


def transform_scales_for_mega_moe_v2(l1_scales, l2_scales):
    """Canonical [gate; up] packed MN-major NVFP4 scales -> MegaMoE layout."""
    return (_kb._transpose_sf_for_utccp(_kb._interleave_weights_packed_fp4(l1_scales)),
            _kb._transpose_sf_for_utccp(l2_scales))


def _validate_weight_layout(weight_layout, shared_l1_weights, shared_l2_weights) -> str:
    if weight_layout not in _kb._WEIGHT_LAYOUTS:
        raise ValueError(f"Unsupported MegaMoE weight layout: {weight_layout!r}")
    weight_layout = _kb._WEIGHT_LAYOUTS[weight_layout]
    if weight_layout != "gate_up_block8" and (shared_l1_weights is not None or shared_l2_weights is not None):
        raise ValueError(f"{weight_layout} weight layout does not support shared experts")
    return weight_layout


def _validate_global_num_tokens(global_num_tokens, num_ranks, num_max_tokens_per_rank) -> None:
    if global_num_tokens is None:
        return
    if not 0 <= global_num_tokens <= num_ranks * num_max_tokens_per_rank:
        raise ValueError(
            f"`global_num_tokens` must be in [0, {num_ranks * num_max_tokens_per_rank}] "
            f"(EP ranks x num_max_tokens_per_rank); got {global_num_tokens}"
        )


def fp8_fp4_mega_moe_v2(y,
                        l1_weights: Tuple[Any, Any],
                        l2_weights: Tuple[Any, Any],
                        sym_buffer: SymmBufferV2,
                        shared_l1_weights: Optional[Tuple[Any, Any]] = None,
                        shared_l2_weights: Optional[Tuple[Any, Any]] = None,
                        cumulative_local_expert_recv_stats=None,
                        recipe: Optional[Tuple[int, int, int]] = None,
                        recipe_a: Optional[Tuple[int, int]] = None,
                        recipe_b: Optional[Tuple[int, int]] = None,
                        activation: Optional[str] = None,
                        activation_clamp: Optional[float] = None,
                        fast_math: Optional[bool] = None,
                        use_x_scales: bool = False,
                        l1_alphas=None,
                        l2_alphas=None,
                        l2_act_scales=None,
                        weight_layout: str = "gate_up_block8",
                        global_num_tokens: Optional[int] = None,
                        post_expert_norm: bool = False,
                        post_expert_norm_weight=None,
                        post_expert_norm_eps: float = 1e-6,
                        post_expert_norm_weight_first: bool = False,
                        broadcast_y: bool = False,
                        rms_weights=None,
                        rms_eps: Optional[float] = None):
    """Upstream unified MegaMoE: ``fp8xfp4`` / ``mxf4xmxf4`` / ``nvfp4xnvfp4``.

    Defaults to the buffer's activation and activation-specific math.  ``y`` may be
    BF16 or FP32 (not FP32 with ``broadcast_y``); ``rms_weights`` (``y.dtype``, with an
    explicit ``rms_eps``) applies an RMSNorm to the combined output.
    """
    _kb._ensure_torch()
    if not isinstance(sym_buffer, _kb.SymmBufferV2):
        raise ValueError("The v2 MegaMoE base requires a SymmBufferV2")
    buffer_activation = sym_buffer.activation
    if activation is None:
        activation = buffer_activation
    assert activation in _kb._MEGA_MOE_ACTIVATIONS, f"Unsupported activation `{activation}`"
    if activation != buffer_activation and ("powlu_3p5" in (activation, buffer_activation) or
                                            "relu2" in (activation, buffer_activation)):
        raise ValueError(f"MegaMoE activation {activation!r} "
                         f"does not match buffer activation {buffer_activation!r}")
    use_powlu = activation == "powlu_3p5"
    if fast_math is None:
        fast_math = not use_powlu
    elif use_powlu and fast_math:
        raise ValueError("`powlu_3p5` requires fast_math=False")
    weight_layout = _kb._validate_weight_layout(weight_layout, shared_l1_weights, shared_l2_weights)
    if broadcast_y:
        gathered_y = sym_buffer.gathered_y
        assert gathered_y is not None and y.dtype == gathered_y.dtype and \
            y.untyped_storage().data_ptr() == gathered_y.untyped_storage().data_ptr() and \
            y.storage_offset() == gathered_y.storage_offset(), \
            "`broadcast_y` needs `y` to be a leading slice of `sym_buffer.gathered_y`"
    _kb._validate_global_num_tokens(global_num_tokens, sym_buffer.group.size(), sym_buffer.num_max_tokens_per_rank)
    if activation == "relu2" and weight_layout != "gate_up_block8":
        raise ValueError("ReLU2 requires gate_up_block8 weight layout")
    if weight_layout == "row_shuffled" and sym_buffer.mma_type != "nvfp4xnvfp4":
        raise ValueError("Row-shuffled (TRT-LLM) weights require NVFP4 MMA")
    if weight_layout in ("gate_up_interleaved", "up_gate_block16") and \
            sym_buffer.mma_type not in ("nvfp4xnvfp4", "fp8xfp8"):
        raise ValueError("Gate/up interleaved weights require NVFP4 or FP8xFP8 MMA")
    if post_expert_norm_weight is not None and post_expert_norm_weight.dim() == 2:
        num_experts_per_rank = sym_buffer.num_experts // sym_buffer.group.size()
        if post_expert_norm_weight.shape != (num_experts_per_rank, sym_buffer.hidden) or post_expert_norm_weight_first:
            raise ValueError(
                f"2D per-expert `post_expert_norm_weight` must have shape "
                f"{(num_experts_per_rank, sym_buffer.hidden)} with post_expert_norm_weight_first=False; "
                f"got shape={tuple(post_expert_norm_weight.shape)}, weight_first={post_expert_norm_weight_first}"
            )
    if use_x_scales and sym_buffer.mma_type != "nvfp4xnvfp4":
        raise ValueError(
            "`use_x_scales` is only supported for `nvfp4xnvfp4`; "
            f"got mma_type={sym_buffer.mma_type!r}"
        )

    if recipe is None and recipe_a is None and recipe_b is None:
        recipe, recipe_a, recipe_b = sym_buffer.recipe, sym_buffer.recipe_a, sym_buffer.recipe_b
    else:
        buffer_gran_k = _kb._recipe_gran_k(sym_buffer.recipe, sym_buffer.recipe_a, sym_buffer.mma_type)
        assert recipe is None or recipe[2] == buffer_gran_k, \
            f"recipe K granularity {recipe[2]} does not match the buffer layout gran_k {buffer_gran_k}"
        assert recipe_a is None or recipe_a[1] == buffer_gran_k, \
            f"recipe_a K granularity {recipe_a[1]} does not match the buffer layout gran_k {buffer_gran_k}"
        assert recipe_b is None or recipe_b[1] == buffer_gran_k, \
            f"recipe_b K granularity {recipe_b[1]} does not match the buffer layout gran_k {buffer_gran_k}"

    l1_weights_data, l1_weights_sf = l1_weights
    l2_weights_data, l2_weights_sf = l2_weights
    shared_l1_data, shared_l1_sf = shared_l1_weights if shared_l1_weights is not None else (None, None)
    shared_l2_data, shared_l2_sf = shared_l2_weights if shared_l2_weights is not None else (None, None)
    # Positional: pybind's keyword matching over 30+ arguments is measurable per call.
    _kb._c().fp8_fp4_mega_moe(
        y,
        l1_weights_data, l1_weights_sf,
        l2_weights_data, l2_weights_sf,
        sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        recipe, recipe_a, recipe_b, sym_buffer.mma_type,
        activation,
        shared_l1_data, shared_l1_sf,
        shared_l2_data, shared_l2_sf,
        cumulative_local_expert_recv_stats,
        activation_clamp,
        fast_math, use_x_scales,
        l1_alphas, l2_alphas, l2_act_scales,
        post_expert_norm, post_expert_norm_weight,
        post_expert_norm_eps,
        post_expert_norm_weight_first,
        weight_layout, global_num_tokens,
        broadcast_y,
        rms_weights, rms_eps,
    )


def nvfp4_mega_moe_v2(y, l1_weights: Tuple[Any, Any], l2_weights: Tuple[Any, Any],
                      sym_buffer: SymmBufferV2,
                      shared_l1_weights: Optional[Tuple[Any, Any]] = None,
                      shared_l2_weights: Optional[Tuple[Any, Any]] = None,
                      cumulative_local_expert_recv_stats=None, activation: str = "swiglu",
                      activation_clamp: Optional[float] = None, fast_math: bool = True,
                      use_x_scales: bool = False, l1_alphas=None, l2_alphas=None, l2_act_scales=None,
                      weight_layout: str = "gate_up_block8", global_num_tokens: Optional[int] = None,
                      post_expert_norm: bool = False, post_expert_norm_weight=None,
                      post_expert_norm_eps: float = 1e-6, post_expert_norm_weight_first: bool = False,
                      rms_weights=None, rms_eps: Optional[float] = None):
    """NVFP4 (per-16 E4M3 scales) convenience wrapper: same kernel, ``recipe=(1, 1, 16)``."""
    # Positional forwarding: building a ~20-key keyword dict per quiet launch is measurable
    # next to the host-path budget. Argument order matches fp8_fp4_mega_moe_v2 exactly;
    # recipe_a/recipe_b/broadcast_y keep their defaults (None/None/False) as before.
    _kb.fp8_fp4_mega_moe_v2(
        y, l1_weights, l2_weights, sym_buffer,
        shared_l1_weights, shared_l2_weights,
        cumulative_local_expert_recv_stats,
        (1, 1, 16), None, None,
        activation, activation_clamp,
        fast_math, use_x_scales,
        l1_alphas, l2_alphas, l2_act_scales,
        weight_layout, global_num_tokens,
        post_expert_norm, post_expert_norm_weight,
        post_expert_norm_eps, post_expert_norm_weight_first,
        False, rms_weights, rms_eps,
    )


def get_block_m_for_mega_moe_v2(num_ranks: int, num_experts: int,
                                num_max_tokens_per_rank: int, num_tokens: int,
                                num_topk: int, mma_type: str = "fp8xfp4",
                                global_num_tokens: Optional[int] = None) -> int:
    """``BLOCK_M`` the v2 kernel will pick; callers need it to lay out shared-expert SFs."""
    _kb._validate_global_num_tokens(global_num_tokens, num_ranks, num_max_tokens_per_rank)
    return int(_kb._c().get_block_m_for_mega_moe(
        num_ranks, num_experts, num_max_tokens_per_rank, num_tokens, num_topk,
        mma_type, global_num_tokens))
