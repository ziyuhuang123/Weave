"""SM10x symmetric buffer, weight transforms and NVFP4 validation helpers."""
from __future__ import annotations

import os
import sys
import types
import warnings
from typing import Any, Optional, Tuple, Union

from ...mega.config import WeaveConfig
from .kernel_base import (
    SymmBufferV2,
    kernel_base as weave_kernel_base,
    normalize_kernel_base as _normalize_kernel_base,
    sm100_precision_base_legality,
    transform_weights_for_mega_moe_v2,
)

_nv = sys.modules[__package__]
# Annotation-evaluation globals (runtime reads `_nv.torch` / `_nv.dist` dynamically).
torch = _nv.torch
dist = _nv.dist
_MISS = object()
_UNSET = object()

def align(x: int, y: int) -> int:
    return ((x + y - 1) // y) * y

class SymmBuffer:
    def __init__(self, group: dist.ProcessGroup, num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int,
                 num_shared_experts: int = 0,
                 mma_type: Optional[str] = None,
                 activation: str = 'swiglu',
                 base: Optional['SymmBuffer'] = None,
                 config: Optional[Union[WeaveConfig, dict]] = None):
        # Precision: explicit `mma_type` > WEAVE_PRECISION_MODE > 'fp8xfp4' (`None`/`auto` =
        # unspecified), validated against the current GPU before anything is allocated.
        mma_type = _nv._precision.resolve_symm_buffer_mma_type(
            mma_type, _nv._precision.current_gpu_arch())

        if activation == 'situ':
            raise NotImplementedError("activation='situ' is not implemented in MegaMoE kernels; only 'swiglu' is supported")
        if activation != 'swiglu':
            raise ValueError(f"Only 'swiglu' activation is supported, got `{activation}`")

        cpp_cfg = _nv.to_cpp_config(config) if config is not None else None
        explicit_kb = None
        if isinstance(config, dict):
            explicit_kb = config.get("WEAVE_KERNEL_BASE")
        elif isinstance(config, WeaveConfig):
            explicit_kb = config.to_env_dict().get("WEAVE_KERNEL_BASE")
        self._explicit_kernel_base = explicit_kb is not None and str(explicit_kb).strip() != ""
        raw_kb = explicit_kb if self._explicit_kernel_base else os.environ.get("WEAVE_KERNEL_BASE", "v2")
        resolved_kb = _normalize_kernel_base(raw_kb, default="v2")
        if mma_type == "fp8xfp4" and resolved_kb == "v1":
            raise ValueError(
                "WEAVE_KERNEL_BASE=v1 is no longer supported for fp8xfp4: the legacy "
                "sm100_fp8_fp4_mega_moe kernel was removed after the v2 inference base beat it "
                "on all 30 B200 EP4 ShareGPT cells. Use WEAVE_KERNEL_BASE=v2 (the default). "
                "fp4xfp4 and bf16 still accept v1.")
        # Only fp8xfp4 / fp8xfp8 route through mega_v2; bf16 and direct fp4xfp4 use v1.
        self.kernel_base = resolved_kb if mma_type in ("fp8xfp4", "fp8xfp8") else "v1"

        # Align token count
        if cpp_cfg is not None:
            num_max_tokens_per_rank = align(
                num_max_tokens_per_rank,
                _nv._C.get_token_alignment_for_mega_moe(mma_type, config=cpp_cfg))
        else:
            num_max_tokens_per_rank = align(
                num_max_tokens_per_rank, _nv._C.get_token_alignment_for_mega_moe(mma_type))

        # Init
        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.mma_type = mma_type
        self.activation = activation
        if mma_type == 'fp4xfp4':
            self._nvfp4_layout_key = _nv._nvfp4_layout_key(self)
        if base is not None:
            if not isinstance(base, _nv.SymmBuffer):
                raise ValueError('Main MegaMoE base reuse requires a SymmBuffer')
            if (mma_type == 'fp4xfp4') != (base.mma_type == 'fp4xfp4'):
                raise ValueError('Cannot reuse a symmetric buffer across NVFP4 and main MegaMoE protocols')
            if mma_type == 'fp4xfp4' and self._nvfp4_layout_key != base._nvfp4_layout_key:
                raise ValueError('NVFP4 base reuse requires an identical buffer configuration')

        # Allocate or reuse a symmetric buffer
        if cpp_cfg is not None:
            num_bytes, slice_input_buffers = _nv._C.get_symm_buffer_size_for_mega_moe(
                group.size(), num_experts,
                num_max_tokens_per_rank, num_topk,
                hidden, intermediate_hidden,
                mma_type, activation,
                num_shared_experts,
                config=cpp_cfg,
            )
        else:
            num_bytes, slice_input_buffers = _nv._C.get_symm_buffer_size_for_mega_moe(
                group.size(), num_experts,
                num_max_tokens_per_rank, num_topk,
                hidden, intermediate_hidden,
                mma_type, activation,
                num_shared_experts
            )
        torch = _nv.torch
        if base is None:
            allocator = torch if group.size() == 1 else _nv.symm_mem
            if group.size() > 1:
                # Symmetric memory is a driver-level allocation that cannot draw on the
                # blocks PyTorch's caching allocator holds free; release those first.
                torch.cuda.empty_cache()
            self.buffer = allocator.empty(num_bytes, dtype=torch.int8, device='cuda')
            self.handle = (
                types.SimpleNamespace(buffer_ptrs=[self.buffer.data_ptr()])
                if group.size() == 1
                else _nv.symm_mem.rendezvous(self.buffer, group=group)
            )
            self.buffer.zero_()
            torch.cuda.synchronize()
            self.group.barrier()
        else:
            assert base.buffer is not None and base.handle is not None and base.group is group, \
                'Cannot reuse an invalid symmetric buffer'
            assert num_bytes <= base.buffer.nbytes, \
                (f'The reused Mega MoE config requires {num_bytes} bytes, '
                 f'but the symmetric buffer only has {base.buffer.nbytes} bytes')
            self.buffer = base.buffer
            self.handle = base.handle

        # Create input buffer views
        (self.x, self.x_sf,
         self.topk_idx, self.topk_weights,
         self.shared_l1_acts, self.shared_l1_acts_sf,
         self.shared_l2_acts, self.shared_l2_acts_sf,
         self.l1_acts, self.l1_acts_sf,
         self.l2_acts, self.l2_acts_sf) = slice_input_buffers(self.buffer)

        ring_tokens = int(self.l1_acts.size(0)) if (self.l1_acts is not None and self.l1_acts.dim() > 0) else 0
        sf_ring_tokens = (
            int(self.l1_acts_sf.size(0))
            if (self.l1_acts_sf is not None and self.l1_acts_sf.dim() > 0)
            else 0
        )
        self.num_ring_tokens = ring_tokens
        self.num_sf_ring_tokens = sf_ring_tokens
        self._layout_fingerprint = (
            group.size(), num_experts, num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden, num_shared_experts, mma_type, activation,
            ring_tokens, sf_ring_tokens, num_bytes, self.kernel_base,
        )
        if base is not None and getattr(base, '_layout_fingerprint', None) != self._layout_fingerprint:
            # Sync across ranks before clearing old-layout workspace, then release peers.
            if getattr(self.buffer, 'is_cuda', False):
                torch.cuda.synchronize()
            if hasattr(self.group, 'barrier'):
                self.group.barrier()
            self.buffer.zero_()
            if getattr(self.buffer, 'is_cuda', False):
                torch.cuda.synchronize()
            if hasattr(self.group, 'barrier'):
                self.group.barrier()

    def destroy(self):
        """Release this rank's symmetric buffer and its views.

        Must be called on **every** rank after that rank's last MegaMoE launch; peers map
        this allocation, so freeing it early reads freed memory. There is no cross-rank
        barrier because a rank that never calls destroy would hang the ones that do.
        """
        if self.buffer is not None and getattr(self.buffer, 'is_cuda', False):
            _nv.torch.cuda.synchronize()
        self.handle = None
        for name in (
            'x', 'x_sf', 'topk_idx', 'topk_weights',
            'shared_l1_acts', 'shared_l1_acts_sf',
            'shared_l2_acts', 'shared_l2_acts_sf',
            'l1_acts', 'l1_acts_sf', 'l2_acts', 'l2_acts_sf',
        ):
            setattr(self, name, None)
        self.buffer = None
        self.group = None

# Legacy entry point: derives `mma_type` from the deprecated `use_fp8_dispatch` flag
# and forwards to SymmBuffer; prefer SymmBuffer or create_sm100_symm_buffer.
def get_symm_buffer_for_mega_moe(group: dist.ProcessGroup,
                                 num_experts: int,
                                 num_max_tokens_per_rank: int, num_topk: int,
                                 hidden: int, intermediate_hidden: int,
                                 num_shared_experts: int = 0,
                                 use_fp8_dispatch: Union[bool, None] = None,
                                 mma_type: Optional[str] = None,
                                 activation: str = 'swiglu',
                                 config: Optional[Union[WeaveConfig, dict]] = None) -> SymmBuffer:
    # Resolve first so the legacy `use_fp8_dispatch` check sees the effective precision
    mma_type = _nv._precision.resolve_symm_buffer_mma_type(
        mma_type, _nv._precision.current_gpu_arch())

    # Backward compat: derive `mma_type` from `use_fp8_dispatch` if provided
    if use_fp8_dispatch is not None:
        assert use_fp8_dispatch == (mma_type.split('x')[0] == 'fp8')
        warnings.warn(
            f'`use_fp8_dispatch` will be deprecated in the future, please use `mma_type`',
            DeprecationWarning, stacklevel=3
        )

    return _nv.SymmBuffer(
        group, num_experts,
        num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden,
        num_shared_experts,
        mma_type=mma_type, activation=activation, config=config
    )

def create_sm100_symm_buffer(
    group: Any,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    *,
    num_shared_experts: int = 0,
    canonical_precision: str = "fp8xfp4",
    activation: str = "swiglu",
    base: Optional[Any] = None,
    kernel_base: Optional[str] = None,
    config: Optional[Union[WeaveConfig, dict]] = None,
) -> Union[SymmBuffer, SymmBufferV2]:
    """Unified SM10x buffer factory sharing ``WEAVE_KERNEL_BASE`` across precisions.

    - ``fp8xfp4``: ``v2`` (default) -> ``SymmBuffer`` on the v2_inference base;
      ``v2_sgl`` -> ``SymmBufferV2`` (sgl_deep_gemm parity base); ``v1`` is rejected.
    - ``fp4xfp4``: ``v1`` (default) -> ``SymmBuffer(mma_type='fp4xfp4')``; ``v2`` ->
      ``SymmBufferV2`` (``nvfp4xnvfp4`` on ``_C.v2``), still opt-in.
    - ``bf16``: always ``SymmBuffer(mma_type='bf16xbf16')`` on v1.
    """
    # ONE shared (precision, kernel_base) legality predicate, also used by
    # ops.supports_moe_config, so capability never advertises a base the factory rejects.
    kb, base_err = sm100_precision_base_legality(canonical_precision, kernel_base, config)
    if base_err is not None:
        raise base_err

    if canonical_precision == "bf16":
        return _nv.SymmBuffer(
            group, num_experts, num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden,
            num_shared_experts=num_shared_experts,
            mma_type="bf16xbf16", activation=activation, base=base, config=config,
        )

    eff_cfg = config
    if kernel_base is not None:
        eff_kb = "v2" if kb in ("v2", "v2_sgl") else "v1"
        if eff_cfg is None:
            eff_cfg = {"WEAVE_KERNEL_BASE": eff_kb}
        elif isinstance(eff_cfg, dict):
            eff_cfg = {**eff_cfg, "WEAVE_KERNEL_BASE": eff_kb}
        elif isinstance(eff_cfg, WeaveConfig):
            eff_cfg = eff_cfg.merge(WeaveConfig.from_env({"WEAVE_KERNEL_BASE": eff_kb}, allow_extra=True))
    return _nv.SymmBuffer(
        group, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden,
        num_shared_experts=num_shared_experts,
        mma_type=canonical_precision, activation=activation, base=base, config=eff_cfg,
    )

def transform_sm100_mega_moe_weights(
    l1_weights: Union[Any, Tuple[Any, Any]],
    l2_weights: Union[Any, Tuple[Any, Any]],
    *,
    sym_buffer: Optional[Any] = None,
    canonical_precision: Optional[str] = None,
    activation: str = "swiglu",
):
    """Route SM10x weight transforms to match the buffer's kernel base.

    ``fp4xfp4`` on v2 uses the 16-row packed-FP4 gate/up interleave; ``fp8xfp4`` and
    ``bf16`` use the legacy gran-8 interleave.
    """
    if canonical_precision == "fp4xfp4" and uses_v2_fp4_layout(sym_buffer):
        return transform_weights_for_mega_moe_v2(
            l1_weights, l2_weights, activation=activation, mma_type="nvfp4xnvfp4"
        )
    return transform_weights_for_mega_moe(l1_weights, l2_weights, activation=activation)

def uses_v2_fp4_layout(sym_buffer: Any) -> bool:
    """Whether NVFP4 weights/activations follow the v2 contract for this buffer.

    The weight interleave and alpha/outer-scale contract both switch on this decision:
    the buffer's own base when there is one, the env default only without a buffer.
    """
    inner = getattr(sym_buffer, "_inner", sym_buffer) if sym_buffer is not None else None
    if isinstance(inner, SymmBufferV2):
        return True
    if sym_buffer is not None:
        kb = getattr(sym_buffer, "kernel_base", None)
        if kb is None and inner is not None:
            kb = getattr(inner, "kernel_base", None)
        return _normalize_kernel_base(kb, default="v1", allow_sgl=True) in ("v2", "v2_sgl")
    return weave_kernel_base(default="v1") == "v2"

# Both transforms below are independent per group (expert), so they run in chunks bounded by
# this budget instead of a whole-table 9.2 GiB transient for Kimi-K3 EP2 L1 weights.
_TRANSFORM_CHUNK_BYTES = 256 * 1024 * 1024

def _interleave_weights(t: torch.Tensor, gran: int = 8) -> torch.Tensor:
    # [gate: 0..7, up: 0..7, gate: 8..15, up: 8..15, ...] instead of [gate | up]
    torch = _nv.torch
    # Unsqueeze for 2D
    assert t.dim() in (2, 3)
    squeeze_group_dim = t.dim() == 2
    if squeeze_group_dim:
        t = t.unsqueeze(0)

    # Transpose
    g, n, *rest = t.shape
    half = n // 2
    result = torch.empty_like(t)
    per_group = t[0].numel() * t.element_size()
    chunk = max(1, _TRANSFORM_CHUNK_BYTES // max(1, per_group))
    for s0 in range(0, g, chunk):
        cnt = min(chunk, g - s0)
        blk = t[s0:s0 + cnt]
        gate = blk[:, :half].reshape(cnt, half // gran, gran, *rest)
        up = blk[:, half:].reshape(cnt, half // gran, gran, *rest)
        result[s0:s0 + cnt].copy_(torch.stack([gate, up], dim=2).reshape(cnt, n, *rest))
    return result.squeeze(0) if squeeze_group_dim else result

def _transpose_sf_for_utccp(sf: torch.Tensor) -> torch.Tensor:
    # Unsqueeze for 2D
    torch = _nv.torch
    assert sf.dtype == torch.int and sf.dim() in (2, 3)
    squeeze_group_dim = sf.dim() == 2
    if squeeze_group_dim:
        sf = sf.unsqueeze(0)

    # Transpose
    num_groups, mn, packed_sf_k = sf.shape
    assert mn % 128 == 0
    # NOT a redundant copy: the closing reshape yields a *contiguous* tensor, while the kernel
    # asserts the scale layout matches the input's strides (csrc/utils/layout.hpp); empty_like
    # preserves those strides, so dropping the copy fails non-contiguous SF inputs.
    result = torch.empty_like(sf)
    per_group = mn * packed_sf_k * sf.element_size()
    chunk = max(1, _TRANSFORM_CHUNK_BYTES // max(1, per_group))
    for s0 in range(0, num_groups, chunk):
        cnt = min(chunk, num_groups - s0)
        blk = sf[s0:s0 + cnt]
        result[s0:s0 + cnt].copy_(
            blk.reshape(cnt, -1, 4, 32, packed_sf_k).transpose(2, 3).reshape(cnt, mn, packed_sf_k))
    return result.squeeze(0) if squeeze_group_dim else result

def transform_weights_for_mega_moe(
    l1_weights: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    l2_weights: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    activation: str = 'swiglu'
) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
           Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]:
    if activation == 'situ':
        raise NotImplementedError("activation='situ' is not implemented in MegaMoE kernels; only 'swiglu' is supported")
    if activation != 'swiglu':
        raise ValueError(f"Only 'swiglu' activation is supported, got `{activation}`")
    if isinstance(l1_weights, tuple):
        # FP8/FP4: interleave gate/up for weight and SF, then transpose L1 SF for UTCCP
        l1_w = _interleave_weights(l1_weights[0])
        l1_sf = _transpose_sf_for_utccp(_interleave_weights(l1_weights[1]))
        l1_transformed = (l1_w, l1_sf)
        # L2: only transpose SF for UTCCP
        l2_transformed = (l2_weights[0], _transpose_sf_for_utccp(l2_weights[1]))
        if os.environ.get("WEAVE_REFERENCE_ON_CPU") == "1" and l1_weights[0].is_cuda:
            # The non-timed FP32 reference still needs the originals; L2 aliases its input,
            # so preserve an independent GPU operand before moving them to the host.
            l2_transformed = (l2_weights[0].clone(), l2_transformed[1])
            for raw in (*l1_weights, *l2_weights):
                raw.data = raw.data.cpu()
            _nv.torch.cuda.empty_cache()
    else:
        # BF16: L1 interleave gate/up, L2 unchanged
        l1_transformed = _interleave_weights(l1_weights)
        l2_transformed = l2_weights
    return l1_transformed, l2_transformed

def _nvfp4_layout_key(buffer):
    return (buffer.group.size(), buffer.num_experts, buffer.num_max_tokens_per_rank,
            buffer.num_topk, buffer.hidden, buffer.intermediate_hidden,
            buffer.num_shared_experts, buffer.mma_type, buffer.activation, _nv._C.get_num_sms())

def _validate_weight_pair(name, pair):
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        raise TypeError(f'{name} must be a (weight, scale-factor) pair')
    if not all(isinstance(t, _nv.torch.Tensor) for t in pair):
        raise TypeError(f'{name} weight and scale factor must both be tensors')
    return pair

def _validate_shared_weights(buffer, l1, l2, scaled=False):
    if (l1 is None) != (l2 is None):
        raise ValueError('Shared L1 and L2 weights must be provided together')
    if l1 is None:
        count = 0
    else:
        if scaled:
            l1, _ = _validate_weight_pair('shared_l1_weights', l1)
            l2, _ = _validate_weight_pair('shared_l2_weights', l2)
        if not isinstance(l1, _nv.torch.Tensor) or not isinstance(l2, _nv.torch.Tensor):
            raise TypeError('Shared L1 and L2 weights must be tensors')
        if l1.dim() != 2 or l2.dim() != 2:
            raise ValueError('Shared L1 and L2 weights must be rank-2 tensors')
        width = l2.size(1)
        if (width <= 0 or width % buffer.intermediate_hidden != 0 or
            l1.shape != (2 * width, buffer.hidden) or l2.size(0) != buffer.hidden):
            raise ValueError('Shared-expert weights do not match the symmetric buffer layout')
        count = width // buffer.intermediate_hidden
    if buffer.mma_type == 'fp4xfp4' and buffer.num_shared_experts != count:
        raise ValueError(
            f'Shared-expert layout mismatch: buffer={buffer.num_shared_experts}, call={count}')

def _validate_nvfp4_weights(buffer, l1, l2):
    torch = _nv.torch
    experts = buffer.num_experts // buffer.group.size()
    for name, pair, n, k in (
        ('l1_weights', l1, 2 * buffer.intermediate_hidden, buffer.hidden),
        ('l2_weights', l2, buffer.hidden, buffer.intermediate_hidden),
    ):
        weight, sf = _validate_weight_pair(name, pair)
        if weight.dtype != torch.int8 or sf.dtype != torch.int32:
            raise TypeError(f'{name} requires packed INT8 weights and INT32-packed E4M3 scale factors')
        if weight.shape != (experts, n, k // 2) or sf.shape != (experts, n, k // 64):
            raise ValueError(f'{name} shapes do not match the NVFP4 symmetric buffer layout')
        if not weight.is_contiguous() or sf.stride() != (n * (k // 64), 1, n):
            raise ValueError(f'{name} requires contiguous weights and MN-major packed scale factors')
        if weight.device != buffer.buffer.device or sf.device != buffer.buffer.device:
            raise ValueError(f'{name} must be on the symmetric buffer device')
