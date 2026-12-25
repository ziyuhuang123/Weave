"""SM100 MegaMoE launch entry points (FP8xFP4, BF16 and NVFP4)."""
from __future__ import annotations

import sys
from typing import Optional, Tuple, Union

from ...mega.config import WeaveConfig
from ._sm100_buffer import (
    SymmBuffer,
    _MISS,
    _nvfp4_layout_key,
    _validate_nvfp4_weights,
    _validate_shared_weights,
)

_nv = sys.modules[__package__]
torch = _nv.torch

_EFF_CFG_CACHE: dict = {}


def fp8_fp4_mega_moe(y: torch.Tensor,
                     l1_weights: Tuple[torch.Tensor, torch.Tensor],
                     l2_weights: Tuple[torch.Tensor, torch.Tensor],
                     sym_buffer: SymmBuffer,
                     shared_l1_weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                     shared_l2_weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                     cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                     recipe: Tuple[int, int, int] = (1, 1, 32),
                     activation: str = 'swiglu',
                     activation_clamp: Optional[float] = None,
                     fast_math: bool = True,
                     situ_beta: Optional[float] = None,
                     situ_linear_beta: Optional[float] = None,
                     profiler_buf: Optional[torch.Tensor] = None,
                     profiler_max_records: int = 0,
                     config: Optional[Union[WeaveConfig, dict]] = None):
    if not isinstance(sym_buffer, _nv.SymmBuffer):
        raise ValueError('Main MegaMoE requires a SymmBuffer')
    if sym_buffer.mma_type == 'fp4xfp4':
        raise ValueError('FP8/FP4 MegaMoE cannot use an NVFP4 symmetric buffer')
    if activation != 'swiglu':
        if activation == 'situ':
            raise NotImplementedError("activation='situ' is not implemented in MegaMoE kernels; only 'swiglu' is supported")
        raise ValueError(f"Only 'swiglu' activation is supported, got `{activation}`")
    if situ_beta is not None or situ_linear_beta is not None:
        raise NotImplementedError("situ_beta/situ_linear_beta are not supported; only 'swiglu' is implemented")
    if shared_l1_weights is not None or shared_l2_weights is not None:
        _validate_shared_weights(sym_buffer, shared_l1_weights, shared_l2_weights, scaled=True)
    eff_config = config
    buf_kb = getattr(sym_buffer, 'kernel_base', None)
    cpp_cfg = _MISS
    if buf_kb in ('v1', 'v2'):
        if type(eff_config) is WeaveConfig:
            # Probe by immutable config identity before serializing and merging.
            # Compile-only workers must neither read nor populate the runtime cache.
            compiling = _nv._precompile_active()
            lc = None if compiling else getattr(sym_buffer, '_weave_lc', None)
            ent = lc.get(id(eff_config)) if lc is not None else None
            if ent is not None and ent[0] is eff_config and ent[1] == buf_kb:
                eff_config, cpp_cfg = ent[2], ent[3]
            else:
                merged = eff_config
                if 'WEAVE_KERNEL_BASE' not in eff_config.to_env_dict():
                    merged = eff_config.merge(
                        WeaveConfig.from_env({'WEAVE_KERNEL_BASE': buf_kb}, allow_extra=True)
                    )
                cpp_cfg = _nv.to_cpp_config(merged)
                if not compiling:
                    if lc is None:
                        lc = sym_buffer._weave_lc = {}
                    if len(lc) < 256:
                        lc[id(eff_config)] = (eff_config, buf_kb, merged, cpp_cfg)
                eff_config = merged
        elif eff_config is None:
            if getattr(sym_buffer, '_explicit_kernel_base', False):
                eff_config = _nv.get_startup_env().manual_config.merge(
                    WeaveConfig.from_env({'WEAVE_KERNEL_BASE': buf_kb}, allow_extra=True)
                )
        elif isinstance(eff_config, dict) and 'WEAVE_KERNEL_BASE' not in eff_config:
            eff_config = {**eff_config, 'WEAVE_KERNEL_BASE': buf_kb}
        elif isinstance(eff_config, WeaveConfig) and 'WEAVE_KERNEL_BASE' not in eff_config.to_env_dict():
            eff_config = eff_config.merge(WeaveConfig.from_env({'WEAVE_KERNEL_BASE': buf_kb}, allow_extra=True))
    if cpp_cfg is _MISS:
        cpp_cfg = _nv.to_cpp_config(eff_config)
    grp = sym_buffer.group
    rc = getattr(sym_buffer, '_cached_rank_pair', None)
    if rc is not None and rc[0] is grp:
        rank = rc[1]
    else:
        rank = grp.rank()
        sym_buffer._cached_rank_pair = (grp, rank)
    n_ring = getattr(sym_buffer, 'num_ring_tokens', None)
    if n_ring is not None:
        _nv._C.fp8_fp4_mega_moe(
            y,
            l1_weights, l2_weights,
            shared_l1_weights, shared_l2_weights,
            cumulative_local_expert_recv_stats,
            sym_buffer.buffer,
            sym_buffer.handle.buffer_ptrs, rank,
            sym_buffer.num_max_tokens_per_rank,
            sym_buffer.num_experts, sym_buffer.num_topk,
            recipe,
            activation, activation_clamp,
            fast_math, situ_beta, situ_linear_beta,
            profiler_buf=profiler_buf,
            profiler_max_records=profiler_max_records,
            config=cpp_cfg,
            num_ring_tokens=n_ring,
            num_sf_ring_tokens=getattr(sym_buffer, 'num_sf_ring_tokens', None),
        )
    else:
        _nv._C.fp8_fp4_mega_moe(
            y,
            l1_weights, l2_weights,
            shared_l1_weights, shared_l2_weights,
            cumulative_local_expert_recv_stats,
            sym_buffer.buffer,
            sym_buffer.handle.buffer_ptrs, rank,
            sym_buffer.num_max_tokens_per_rank,
            sym_buffer.num_experts, sym_buffer.num_topk,
            recipe,
            activation, activation_clamp,
            fast_math, situ_beta, situ_linear_beta,
            profiler_buf=profiler_buf,
            profiler_max_records=profiler_max_records,
            config=cpp_cfg,
        )


def bf16_mega_moe(y: torch.Tensor,
                  l1_weights: torch.Tensor,
                  l2_weights: torch.Tensor,
                  sym_buffer: SymmBuffer,
                  shared_l1_weights: Optional[torch.Tensor] = None,
                  shared_l2_weights: Optional[torch.Tensor] = None,
                  cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                  activation: str = 'swiglu',
                  activation_clamp: Optional[float] = None,
                  fast_math: bool = True,
                  config: Optional[Union[WeaveConfig, dict]] = None):
    if not isinstance(sym_buffer, _nv.SymmBuffer):
        raise ValueError('Main MegaMoE requires a SymmBuffer')
    if sym_buffer.mma_type == 'fp4xfp4':
        raise ValueError('BF16 MegaMoE cannot use an NVFP4 symmetric buffer')
    if activation == 'situ':
        raise NotImplementedError("activation='situ' is not implemented in MegaMoE kernels; only 'swiglu' is supported")
    if activation != 'swiglu':
        raise ValueError(f"Only 'swiglu' activation is supported, got `{activation}`")
    _validate_shared_weights(sym_buffer, shared_l1_weights, shared_l2_weights)
    cpp_cfg = _MISS
    if type(config) is WeaveConfig:
        lc = getattr(sym_buffer, '_weave_lc_bf16', None)
        if lc is None:
            lc = sym_buffer._weave_lc_bf16 = {}
        ent = lc.get(id(config))
        if ent is not None and ent[0] is config:
            cpp_cfg = ent[1]
        else:
            cpp_cfg = _nv.to_cpp_config(config)
            if len(lc) < 256:
                lc[id(config)] = (config, cpp_cfg)
    if cpp_cfg is _MISS:
        cpp_cfg = _nv.to_cpp_config(config)
    rank = getattr(sym_buffer, '_cached_rank', None)
    if rank is None:
        rank = sym_buffer._cached_rank = sym_buffer.group.rank()
    n_ring = getattr(sym_buffer, 'num_ring_tokens', None)
    if n_ring is not None:
        _nv._C.bf16_mega_moe(
            y, l1_weights, l2_weights,
            shared_l1_weights, shared_l2_weights,
            cumulative_local_expert_recv_stats,
            sym_buffer.buffer, sym_buffer.handle.buffer_ptrs, rank,
            sym_buffer.num_max_tokens_per_rank,
            sym_buffer.num_experts, sym_buffer.num_topk,
            activation, activation_clamp, fast_math,
            config=cpp_cfg, num_ring_tokens=n_ring,
        )
    else:
        _nv._C.bf16_mega_moe(
            y, l1_weights, l2_weights,
            shared_l1_weights, shared_l2_weights,
            cumulative_local_expert_recv_stats,
            sym_buffer.buffer, sym_buffer.handle.buffer_ptrs, rank,
            sym_buffer.num_max_tokens_per_rank,
            sym_buffer.num_experts, sym_buffer.num_topk,
            activation, activation_clamp, fast_math,
            config=cpp_cfg,
        )


def fp4_fp4_mega_moe(y: torch.Tensor,
                     l1_weights: Tuple[torch.Tensor, torch.Tensor],
                     l2_weights: Tuple[torch.Tensor, torch.Tensor],
                     sym_buffer: SymmBuffer,
                     shared_l1_weights: Optional[torch.Tensor] = None,
                     shared_l2_weights: Optional[torch.Tensor] = None,
                     x_bf16: Optional[torch.Tensor] = None,
                     cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                     recipe: Tuple[int, int, int] = (1, 1, 16),
                     activation: str = 'swiglu',
                     activation_clamp: Optional[float] = None,
                     fast_math: bool = True,
                     l1_alphas: Optional[torch.Tensor] = None,
                     l2_alphas: Optional[torch.Tensor] = None,
                     a2_scales: Optional[torch.Tensor] = None,
                     routed_scaling_factor: float = 1.0,
                     config: Optional[Union[WeaveConfig, dict]] = None):
    """Run NVFP4 routed experts, optionally fused with BF16 shared experts.

    NVFP4 operands use packed E2M1 values and per-16-element E4M3 scales.
    ``l1_alphas`` and ``l2_alphas`` carry optional per-expert model scales.
    The caller must fold the FC1 input global scale into ``l1_alphas``;
    ``a2_scales`` is separate because the FC2 input is produced and requantized
    inside this kernel; when provided, every entry must be finite and strictly
    positive. Shared weights and ``x_bf16`` must be provided together;
    ``routed_scaling_factor`` is applied before adding their BF16 output.

    CUDA Graph replay must reuse the captured ``x_bf16`` allocation and token
    count because both are encoded in the captured shared-input tensor map.
    """
    if not isinstance(sym_buffer, _nv.SymmBuffer) or sym_buffer.mma_type != 'fp4xfp4':
        raise ValueError(
            'NVFP4 MegaMoE requires an fp4xfp4 symmetric buffer, '
            f"got {getattr(sym_buffer, 'mma_type', None)!r}")
    if _nvfp4_layout_key(sym_buffer) != sym_buffer._nvfp4_layout_key:
        raise ValueError('NVFP4 buffer configuration or configured SM count has changed')
    if sym_buffer.activation != activation:
        raise ValueError(
            f'Activation mismatch: buffer={sym_buffer.activation!r}, call={activation!r}')
    _validate_nvfp4_weights(sym_buffer, l1_weights, l2_weights)
    torch = _nv.torch
    if not isinstance(y, torch.Tensor) or y.dtype != torch.bfloat16:
        raise TypeError('NVFP4 output must be a BF16 tensor')
    if (y.dim() != 2 or y.size(1) != sym_buffer.hidden or
        y.size(0) > sym_buffer.num_max_tokens_per_rank or not y.is_contiguous() or
        y.device != sym_buffer.buffer.device):
        raise ValueError('NVFP4 output does not match the symmetric buffer layout')
    if not ((shared_l1_weights is None) == (shared_l2_weights is None) == (x_bf16 is None)):
        raise ValueError('Shared L1 weights, shared L2 weights, and x_bf16 must be provided together')
    _validate_shared_weights(sym_buffer, shared_l1_weights, shared_l2_weights)
    if x_bf16 is not None:
        for name, tensor in (('shared_l1_weights', shared_l1_weights),
                             ('shared_l2_weights', shared_l2_weights), ('x_bf16', x_bf16)):
            if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.bfloat16:
                raise TypeError(f'{name} must be a BF16 tensor')
            if not tensor.is_contiguous() or tensor.device != y.device:
                raise ValueError(f'{name} must be contiguous and on the output device')
        if x_bf16.dim() != 2 or x_bf16.size(0) < y.size(0) or x_bf16.size(1) != sym_buffer.hidden:
            raise ValueError('x_bf16 must cover the output tokens and match the buffer hidden size')
    cpp_cfg = _MISS
    if type(config) is WeaveConfig:
        lc = getattr(sym_buffer, '_weave_lc_fp4', None)
        if lc is None:
            lc = sym_buffer._weave_lc_fp4 = {}
        ent = lc.get(id(config))
        if ent is not None and ent[0] is config:
            cpp_cfg = ent[1]
        else:
            cpp_cfg = _nv.to_cpp_config(config)
            if len(lc) < 256:
                lc[id(config)] = (config, cpp_cfg)
    if cpp_cfg is _MISS:
        cpp_cfg = _nv.to_cpp_config(config)
    rank = getattr(sym_buffer, '_cached_rank', None)
    if rank is None:
        rank = sym_buffer._cached_rank = sym_buffer.group.rank()
    n_ring = getattr(sym_buffer, 'num_ring_tokens', None)
    if n_ring is not None:
        _nv._C.fp4_fp4_mega_moe(
            y, l1_weights, l2_weights,
            shared_l1_weights, shared_l2_weights, x_bf16,
            cumulative_local_expert_recv_stats,
            sym_buffer.buffer, sym_buffer.handle.buffer_ptrs, rank,
            sym_buffer.num_max_tokens_per_rank,
            sym_buffer.num_experts, sym_buffer.num_topk,
            recipe, activation, activation_clamp, fast_math,
            l1_alphas, l2_alphas, a2_scales, routed_scaling_factor,
            config=cpp_cfg,
            num_ring_tokens=n_ring,
            num_sf_ring_tokens=getattr(sym_buffer, 'num_sf_ring_tokens', None),
        )
    else:
        _nv._C.fp4_fp4_mega_moe(
            y, l1_weights, l2_weights,
            shared_l1_weights, shared_l2_weights, x_bf16,
            cumulative_local_expert_recv_stats,
            sym_buffer.buffer, sym_buffer.handle.buffer_ptrs, rank,
            sym_buffer.num_max_tokens_per_rank,
            sym_buffer.num_experts, sym_buffer.num_topk,
            recipe, activation, activation_clamp, fast_math,
            l1_alphas, l2_alphas, a2_scales, routed_scaling_factor,
            config=cpp_cfg,
        )
