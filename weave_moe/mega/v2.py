"""Upstream MegaMoE base (``WEAVE_KERNEL_BASE=v2``).

Python side of the v2 snapshot.  The kernel, its host heuristics and its buffer layout
are verbatim upstream: ``sgl-project/DeepGEMM`` branch ``dev`` (commit ``6b10678``),
MIT License.  The classes and functions below mirror that commit's
``deep_gemm/mega/__init__.py``; the only weave-side changes are the lazy ``torch``
import (weave must stay importable without CUDA), the ``_C.v2`` namespace, and dropping
the BF16 / SM90 / pre-dispatch entry points that weave already has its own newer
versions of.

One kernel serves both precisions: ``mma_type`` is passed straight through to the host,
which turns it into the ``MmaKind`` template argument (``fp8xfp4`` -> ``MXFP8FP4``,
``nvfp4xnvfp4`` -> ``NVFP4``, ``mxf4xmxf4`` -> ``MXFP4``).

The v2 buffer layout differs from weave's legacy one: it adds ``x_scales`` (per-token
FP32 global scales for NVFP4) and an optional ``gathered_y`` tail for ``broadcast_y``.
A v2 buffer therefore cannot be reused as a legacy base, or vice versa.  ``dev`` also
sizes the SF views from the recipe's K granularity (``gran_k``), so a blockwise-128
FP8 buffer is a different layout from the default per-32 one.

Measured against the installed ``release/v0.2.9`` wheel on B300 (6 model shapes x
EP{1,2,4} x both precisions): outputs are bit-identical, and weave is consistently
0.3-1.3% *faster*.  The kernel source is byte-identical; the difference is the compile
target.  weave's JIT builds SM103 as ``sm_103f`` (see csrc/runtime/jit.hpp) while that
wheel builds it as ``sm_100f``, which costs a 192 B stack frame plus 180 local loads.
The snapshot shipped here has since been upgraded to ``dev`` (6b10678, see NOTICE), so
that stack-frame note describes the older reference, not the current base.  On ``dev``
the arch string also selects the mainloop / dispatch-pull policy (``get_sm10x_arch``),
so the compile target is no longer a codegen-only difference.

Tuning knobs (all unset by default, so the default path stays faithful to upstream).
They are translated into the offline hooks the verbatim upstream host already reads,
scoped to one call, in ``csrc/v2/apis/weave_v2_knobs.hpp``:

``WEAVE_V2_SIMT_PULL``
    ``1`` forces the register-direct SIMT dispatch pull (one remote round trip per
    token, no SMEM send buffer); ``0`` forces it off; unset applies weave's size-gated
    NVFP4 default (on when the actual per-rank token count is >= 1024, off otherwise).
    The pull is output-bit-identical to upstream, so the default only flips it on where
    it was measured not to regress (B200, EP2 and EP4, six models, S in
    {16,128,1024,8192,16384}); short sequences keep upstream's TMA pull.  Upstream
    ``dev`` (#174) already enables it by default on SM103 for NVFP4 with
    ``BLOCK_M <= 128``, so for fp4xfp4 this is **upstream's feature, not ours** -- the
    knob only overrides it.  It remains an independent choice for fp8xfp4, which
    upstream still leaves off on SM103.  See ``docs/v2_advantages.md``.
``WEAVE_V2_FP8_COMBINE``
    Opt-in only; unset keeps upstream's OFF.  ``1`` enables upstream's FP8 combine:
    the expert output is quantized to FP8 (8 bytes per lane + one UE8M0 scale per 128
    columns) for the cross-card writeback and dequantized by the receiver, roughly
    halving the return traffic.  The output is then **no longer bit-identical** to
    upstream's BF16 combine, so this knob changes the numeric format of the result and
    is never enabled by default nor chosen by the cost model -- the caller opts in.
    It also halves the combine region of the symmetric buffer, so it must be set before
    the buffer is built and every rank must agree on it (the rendezvous enforces equal
    buffer sizes).  ``0`` forces upstream's BF16 path; an explicit ``DG_USE_FP8_COMBINE``
    is honoured directly by upstream.
``WEAVE_V2_BLOCK_M``
    Forces a tile from the device's candidate set {8,16,32,64,96,128,192,240},
    including 96, which the upstream heuristic never walks.  Experimental: measured
    on the 10 cells where 96 pads fewer rows, it was bit-identical and never slower
    but gained only +0.0-1.4%, below the bar, so it is not recommended.
    **On fp4xfp4 this knob can undo an upstream measurement.**  The shipped ``dev``
    heuristic caps NVFP4 at 192 rows because 192 measured faster than 240 at uniform
    and skewed routing (``csrc/v2/jit_kernels/heuristics/mega_moe.hpp``, the
    ``block_m = std::min(block_m, 192)`` arm).  The cap runs inside the heuristic,
    before the tile override, so ``WEAVE_V2_BLOCK_M=240`` still returns 240 on fp4xfp4.
    That is intended override semantics, not a bug, but it discards that measurement,
    so do not set 240 on fp4xfp4 expecting a win.  fp8xfp4 is uncapped.
"""
from __future__ import annotations

import os
import types
from typing import Any, Optional, Tuple, Union

torch = None  # type: ignore[assignment]
symm_mem = None  # type: ignore[assignment]
dist = None  # type: ignore[assignment]

KERNEL_BASE_ENV = "WEAVE_KERNEL_BASE"


def normalize_kernel_base(raw: Optional[Any], default: str = "v2", *, allow_sgl: bool = False) -> str:
    """Normalize ``WEAVE_KERNEL_BASE``: ``v2`` (default) or ``v1`` (alias ``legacy``)."""
    if raw is None:
        return default
    val = str(raw).strip().lower()
    if not val:
        return default
    if val in ("v2", "2"):
        return "v2"
    if val in ("v1", "1", "legacy"):
        return "v1"
    if allow_sgl and val == "v2_sgl":
        return "v2_sgl"
    raise ValueError(f"Invalid WEAVE_KERNEL_BASE={raw!r} (expected 'v2' or 'v1')")


def kernel_base(default: str = "v2") -> str:
    """``WEAVE_KERNEL_BASE``: ``v2`` selects the upstream v2 base (default), ``v1``/``legacy`` falls back."""
    return normalize_kernel_base(os.environ.get(KERNEL_BASE_ENV), default=default)


def use_v2() -> bool:
    return kernel_base() == "v2"


def buffer_kernel_base(sym_buffer: Any) -> str:
    """Calibration identity of the kernel base a buffer actually launches on.

    ``SymmBufferV2`` is the verbatim upstream base (``v2_sgl``); a ``SymmBuffer``
    carries its own ``kernel_base`` (``v1``, or Weave's ``v2`` inference base). SM90 /
    gfx942 buffers have no v2 path. Objects without the attribute (test doubles) are
    ``v1``, which is what profiles written before the field existed were measured on.
    """
    if getattr(sym_buffer, "upstream_v2_base", False):
        return "v2_sgl"
    return normalize_kernel_base(getattr(sym_buffer, "kernel_base", "v1"), default="v1")


def _ensure_torch():
    global torch, symm_mem, dist
    if torch is None:
        import torch as _torch
        torch = _torch
        try:
            import torch.distributed._symmetric_memory as _symm_mem
            import torch.distributed as _dist
            symm_mem = _symm_mem
            dist = _dist
        except Exception:
            pass
    return torch


def _align(x: int, y: int) -> int:
    return ((x + y - 1) // y) * y


_C_V2 = None


def _c():
    # Cached: this sits on the per-call path, and re-importing plus a hasattr check on
    # every launch is measurable next to a ~180us kernel.
    global _C_V2
    if _C_V2 is None:
        from .. import _C
        if not hasattr(_C, "v2"):
            raise RuntimeError(
                "weave_moe._C has no `v2` submodule; the extension was built without "
                "csrc/v2/python_api_v2.cpp. Rebuild with `python setup.py build_ext --inplace`."
            )
        _C_V2 = _C.v2
    return _C_V2


# Upstream refuses the fork's retired FP4 env vars rather than silently remapping them:
# honouring them would hand packed-layout kernels unpacked weights.
def _check_legacy_fp4_acts_env() -> None:
    for name in ("DG_USE_FP4_ACTS", "DG_USE_MXF4_KIND"):
        if int(os.environ.get(name, "0")) != 0:
            raise RuntimeError(
                f"`{name}` is no longer supported; it is replaced by the symmetric buffer's "
                f"`mma_type`. Pass mma_type='mxf4xmxf4' (per-32 UE8M0 scales) or "
                f"'nvfp4xnvfp4' (per-16 UE4M3) to the v2 buffer, and the SAME mma_type to "
                f"transform_weights_for_mega_moe_v2()."
            )


# Upstream spells the MMA kinds differently from weave's canonical precision names.
_WEAVE_PRECISION = {"fp8xfp4": "fp8xfp4", "nvfp4xnvfp4": "fp4xfp4"}

_MEGA_MOE_ACTIVATIONS = frozenset(("swiglu", "swigluoai", "situ", "powlu_3p5", "relu2"))

_DEFAULT_SF_GRAN_K = {"fp8xfp4": 32, "fp8xfp8": 32, "mxf4xmxf4": 32, "nvfp4xnvfp4": 16, "bf16xbf16": 0}


def _recipe_gran_k(recipe, recipe_a, mma_type: str) -> int:
    if recipe_a is not None:
        return recipe_a[1]
    if recipe is not None:
        return recipe[2]
    return _DEFAULT_SF_GRAN_K[mma_type]


class SymmBufferV2:
    """Symmetric buffer in the upstream v2 layout (adds ``x_scales`` / ``gathered_y``)."""

    kernel_base = "v2"
    # Distinguishes the verbatim upstream base from SymmBuffer(kernel_base="v2"),
    # which is Weave's own v2_inference kernel: different timings, different profile.
    upstream_v2_base = True

    @property
    def weave_precision(self) -> Optional[str]:
        """Weave's canonical precision name for this buffer's upstream ``mma_type``."""
        return _WEAVE_PRECISION.get(self.mma_type)

    def __init__(self, group: Any,
                 num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int,
                 num_shared_experts: int = 0,
                 mma_type: str = "fp8xfp4",
                 activation: str = "swiglu",
                 recipe: Optional[Tuple[int, int, int]] = None,
                 recipe_a: Optional[Tuple[int, int]] = None,
                 recipe_b: Optional[Tuple[int, int]] = None,
                 base: Optional["SymmBufferV2"] = None,
                 gather_output: bool = False):
        _ensure_torch()
        _c()
        num_max_tokens_per_rank = _align(num_max_tokens_per_rank,
                                         _c().get_token_alignment_for_mega_moe())
        assert activation in _MEGA_MOE_ACTIVATIONS, f"Unsupported activation `{activation}`"
        if activation == "powlu_3p5":
            assert mma_type == "fp8xfp4" and num_shared_experts == 0, \
                "`powlu_3p5` requires routed FP8 x FP4 experts"
        assert activation != "situ" or mma_type in ("fp8xfp4", "fp8xfp8", "nvfp4xnvfp4"), \
            "`situ` activation is supported only for `fp8xfp4`, `fp8xfp8` and `nvfp4xnvfp4` MegaMoE"
        assert activation != "relu2" or (mma_type in ("fp8xfp4", "fp8xfp8") and num_shared_experts == 0), \
            "`relu2` activation is supported only for `fp8xfp4` and `fp8xfp8` MegaMoE without shared experts"
        _check_legacy_fp4_acts_env()
        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.mma_type = mma_type
        self.activation = activation

        layout_args = (group.size(), num_experts,
                       num_max_tokens_per_rank, num_topk,
                       hidden, intermediate_hidden,
                       mma_type, activation,
                       num_shared_experts, recipe, recipe_a, recipe_b)
        num_bytes = _c().get_symm_buffer_size_for_mega_moe(*layout_args)
        # `gather_output` appends every rank's output rows at the end for `broadcast_y`
        num_gathered_bytes = group.size() * num_max_tokens_per_rank * hidden * 2 if gather_output else 0
        num_bytes = _align(num_bytes, 128) + num_gathered_bytes
        if base is None:
            allocator = torch if group.size() == 1 else symm_mem
            self.buffer = allocator.empty(num_bytes, dtype=torch.int8, device="cuda")
            self.handle = (
                types.SimpleNamespace(buffer_ptrs=[self.buffer.data_ptr()])
                if group.size() == 1
                else symm_mem.rendezvous(self.buffer, group=group)
            )
            self.buffer.zero_()
            torch.cuda.synchronize()
            self.group.barrier()
        else:
            if not isinstance(base, SymmBufferV2):
                raise ValueError("v2 base reuse requires a SymmBufferV2 (the layouts differ)")
            assert base.buffer is not None and base.handle is not None and base.group is group, \
                "Cannot reuse an invalid symmetric buffer"
            assert num_bytes <= base.buffer.nbytes, \
                (f"The reused Mega MoE config requires {num_bytes} bytes, "
                 f"but the symmetric buffer only has {base.buffer.nbytes} bytes")
            assert num_gathered_bytes == 0 or base.gathered_y is not None, \
                "The reused buffer has no gathered output"
            # SM100 dispatch polls source slots that must start zeroed; a different slot
            # extent would overlap another config's per-call metadata
            assert torch.cuda.get_device_capability()[0] < 10 or \
                num_experts * num_max_tokens_per_rank == base.num_experts * base.num_max_tokens_per_rank, \
                (f"The reused Mega MoE config needs `num_experts * num_max_tokens_per_rank` "
                 f"({num_experts} x {num_max_tokens_per_rank}) equal to the base buffer's "
                 f"({base.num_experts} x {base.num_max_tokens_per_rank})")
            self.buffer = base.buffer
            self.handle = base.handle
        self.gathered_y = (
            self.buffer[self.buffer.nbytes - num_gathered_bytes:].view(torch.bfloat16).view(-1, hidden)
            if gather_output else None)

        (self.x, self.x_sf,
         self.topk_idx, self.topk_weights,
         self.shared_l1_acts, self.shared_l1_acts_sf,
         self.shared_l2_acts, self.shared_l2_acts_sf,
         self.l1_acts, self.l1_acts_sf,
         self.l2_acts, self.l2_acts_sf,
         self.x_scales) = _c().slice_symm_buffer_for_mega_moe(self.buffer, *layout_args)
        self.recipe = recipe
        self.recipe_a = recipe_a
        self.recipe_b = recipe_b

    def destroy(self):
        """Release this rank's symmetric buffer and its views.

        Must be called on **every** rank of the group, after that rank's last MegaMoE
        launch has completed. Peers map this allocation, so freeing it while another
        rank is still launching reads freed memory. Only the local device is
        synchronized here; there is no cross-rank barrier, because a rank that never
        calls destroy would then hang the ones that do.
        """
        if self.buffer is not None and getattr(self.buffer, "is_cuda", False):
            torch.cuda.synchronize()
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
    _ensure_torch()
    assert t.dim() in (2, 3)
    squeeze_group_dim = t.dim() == 2
    if squeeze_group_dim:
        t = t.unsqueeze(0)
    g, n, *rest = t.shape
    half = n // 2
    gate = t[:, :half].reshape(g, half // gran, gran, *rest)
    up = t[:, half:].reshape(g, half // gran, gran, *rest)
    result = torch.empty_like(t).copy_(torch.stack([gate, up], dim=2).reshape(g, n, *rest))
    return result.squeeze(0) if squeeze_group_dim else result


def _interleave_weights_packed_fp4(t):
    """Dense ``kind::mxf4`` gate/up interleave: two packed FP4 values per byte."""
    _ensure_torch()
    assert t.dim() in (2, 3)
    squeeze_group_dim = t.dim() == 2
    if squeeze_group_dim:
        t = t.unsqueeze(0)
    g, n, *rest = t.shape
    half = n // 2
    assert half % 16 == 0
    gate = t[:, :half].reshape(g, half // 16, 16, *rest)
    up = t[:, half:].reshape(g, half // 16, 16, *rest)
    result = torch.cat([gate[:, :, 0::2], up[:, :, 0::2], gate[:, :, 1::2], up[:, :, 1::2]], dim=2)
    result = torch.empty_like(t).copy_(result.reshape(g, n, *rest))
    return result.squeeze(0) if squeeze_group_dim else result


def _transpose_sf_for_utccp(sf):
    _ensure_torch()
    assert sf.dtype == torch.int and sf.dim() in (2, 3)
    squeeze_group_dim = sf.dim() == 2
    if squeeze_group_dim:
        sf = sf.unsqueeze(0)
    num_groups, mn, packed_sf_k = sf.shape
    assert mn % 128 == 0
    result = (sf.reshape(num_groups, -1, 4, 32, packed_sf_k)
                .transpose(2, 3)
                .reshape(num_groups, mn, packed_sf_k))
    result = torch.empty_like(sf).copy_(result)
    return result.squeeze(0) if squeeze_group_dim else result


def transform_weights_for_mega_moe_v2(
    l1_weights: Union[Any, Tuple[Any, Any]],
    l2_weights: Union[Any, Tuple[Any, Any]],
    activation: str = "swiglu",
    mma_type: str = "fp8xfp4",
):
    """Upstream weight transform.  ``mma_type`` must match the buffer's."""
    assert activation in _MEGA_MOE_ACTIVATIONS, f"Unsupported activation `{activation}`"
    if activation == "powlu_3p5":
        assert mma_type == "fp8xfp4" and isinstance(l1_weights, tuple) and isinstance(l2_weights, tuple), \
            "`powlu_3p5` requires quantized FP8 x FP4 MegaMoE weights"
    assert activation != "situ" or (
        isinstance(l1_weights, tuple) and isinstance(l2_weights, tuple)
    ), "`situ` activation needs quantized (weight, sf) MegaMoE weights"
    if activation == "relu2":
        assert isinstance(l1_weights, tuple) and isinstance(l2_weights, tuple) and mma_type in ("fp8xfp4", "fp8xfp8"), \
            "`relu2` activation needs quantized (weight, sf) `fp8xfp4` or `fp8xfp8` MegaMoE weights"
        return ((l1_weights[0], _transpose_sf_for_utccp(l1_weights[1])),
                (l2_weights[0], _transpose_sf_for_utccp(l2_weights[1])))
    if isinstance(l1_weights, tuple):
        interleave = _interleave_weights_packed_fp4 if mma_type in ("mxf4xmxf4", "nvfp4xnvfp4") \
            else _interleave_weights
        l1_transformed = (interleave(l1_weights[0]), _transpose_sf_for_utccp(interleave(l1_weights[1])))
        l2_transformed = (l2_weights[0], _transpose_sf_for_utccp(l2_weights[1]))
    else:
        l1_transformed = _interleave_weights(l1_weights)
        l2_transformed = l2_weights
    return l1_transformed, l2_transformed


def transform_scales_for_mega_moe_v2(l1_scales, l2_scales):
    """Canonical [gate; up] packed MN-major NVFP4 scales -> MegaMoE layout."""
    return (_transpose_sf_for_utccp(_interleave_weights_packed_fp4(l1_scales)),
            _transpose_sf_for_utccp(l2_scales))


_WEIGHT_LAYOUTS = {
    "gate_up_block8": "gate_up_block8", "megamoe": "gate_up_block8",
    "row_shuffled": "row_shuffled", "trtllm": "row_shuffled",
    "gate_up_interleaved": "gate_up_interleaved",
    "up_gate_block16": "up_gate_block16",
}


def _validate_weight_layout(weight_layout, shared_l1_weights, shared_l2_weights) -> str:
    if weight_layout not in _WEIGHT_LAYOUTS:
        raise ValueError(f"Unsupported MegaMoE weight layout: {weight_layout!r}")
    weight_layout = _WEIGHT_LAYOUTS[weight_layout]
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
    _ensure_torch()
    if not isinstance(sym_buffer, SymmBufferV2):
        raise ValueError("The v2 MegaMoE base requires a SymmBufferV2")
    buffer_activation = sym_buffer.activation
    if activation is None:
        activation = buffer_activation
    assert activation in _MEGA_MOE_ACTIVATIONS, f"Unsupported activation `{activation}`"
    if activation != buffer_activation and ("powlu_3p5" in (activation, buffer_activation) or
                                            "relu2" in (activation, buffer_activation)):
        raise ValueError(f"MegaMoE activation {activation!r} "
                         f"does not match buffer activation {buffer_activation!r}")
    use_powlu = activation == "powlu_3p5"
    if fast_math is None:
        fast_math = not use_powlu
    elif use_powlu and fast_math:
        raise ValueError("`powlu_3p5` requires fast_math=False")
    weight_layout = _validate_weight_layout(weight_layout, shared_l1_weights, shared_l2_weights)
    if broadcast_y:
        gathered_y = sym_buffer.gathered_y
        assert gathered_y is not None and y.dtype == gathered_y.dtype and \
            y.untyped_storage().data_ptr() == gathered_y.untyped_storage().data_ptr() and \
            y.storage_offset() == gathered_y.storage_offset(), \
            "`broadcast_y` needs `y` to be a leading slice of `sym_buffer.gathered_y`"
    _validate_global_num_tokens(global_num_tokens, sym_buffer.group.size(), sym_buffer.num_max_tokens_per_rank)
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
        buffer_gran_k = _recipe_gran_k(sym_buffer.recipe, sym_buffer.recipe_a, sym_buffer.mma_type)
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
    _c().fp8_fp4_mega_moe(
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


def nvfp4_mega_moe_v2(y,
                      l1_weights: Tuple[Any, Any],
                      l2_weights: Tuple[Any, Any],
                      sym_buffer: SymmBufferV2,
                      shared_l1_weights: Optional[Tuple[Any, Any]] = None,
                      shared_l2_weights: Optional[Tuple[Any, Any]] = None,
                      cumulative_local_expert_recv_stats=None,
                      activation: str = "swiglu",
                      activation_clamp: Optional[float] = None,
                      fast_math: bool = True,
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
                      rms_weights=None,
                      rms_eps: Optional[float] = None):
    """NVFP4 (per-16 E4M3 scales) convenience wrapper: same kernel, ``recipe=(1, 1, 16)``."""
    # Positional forwarding: building a ~20-key keyword dict per quiet launch is measurable
    # next to the host-path budget. Argument order matches fp8_fp4_mega_moe_v2 exactly;
    # recipe_a/recipe_b/broadcast_y keep their defaults (None/None/False) as before.
    fp8_fp4_mega_moe_v2(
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
    _validate_global_num_tokens(global_num_tokens, num_ranks, num_max_tokens_per_rank)
    return int(_c().get_block_m_for_mega_moe(
        num_ranks, num_experts, num_max_tokens_per_rank, num_tokens, num_topk,
        mma_type, global_num_tokens))
