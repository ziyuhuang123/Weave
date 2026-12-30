"""SM90 (Hopper) symmetric buffer, weight transform and FP8 MegaMoE entry."""
from __future__ import annotations

import os
import sys
import types
from typing import Optional, Tuple, Union

from ...mega.config import WeaveConfig
from ._sm100_buffer import _MISS, _interleave_weights, align

_nv = sys.modules[__package__]
# Annotation-evaluation globals (runtime reads `_nv.torch` / `_nv.dist` dynamically).
torch = _nv.torch
dist = _nv.dist


class SM90SymmBuffer:
    mma_type = "fp8xfp8"

    def __init__(self, group: dist.ProcessGroup, num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int,
                 use_fp8_dispatch: bool = True,
                 activation: str = 'swiglu'):
        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden

        num_bytes, slice_input_buffers = _nv._C.get_symm_buffer_size_for_sm90_mega_moe(
            group.size(), num_experts,
            num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden,
            use_fp8_dispatch, activation,
        )
        torch = _nv.torch
        allocator = torch if group.size() == 1 else _nv.symm_mem
        self.buffer = allocator.empty(num_bytes, dtype=torch.int8, device='cuda')
        self.handle = (
            types.SimpleNamespace(buffer_ptrs=[self.buffer.data_ptr()])
            if group.size() == 1
            else _nv.symm_mem.rendezvous(self.buffer, group=group)
        )
        self.buffer.zero_()
        torch.cuda.synchronize()
        self.group.barrier()

        (self.x, self.x_sf,
         self.topk_idx, self.topk_weights,
         self.l1_acts, self.l1_acts_sf,
         self.l2_acts, self.l2_acts_sf) = slice_input_buffers(self.buffer)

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
            'l1_acts', 'l1_acts_sf', 'l2_acts', 'l2_acts_sf',
        ):
            setattr(self, name, None)
        self.buffer = None
        self.group = None


def get_symm_buffer_for_sm90_mega_moe(group: dist.ProcessGroup,
                                      num_experts: int,
                                      num_max_tokens_per_rank: int, num_topk: int,
                                      hidden: int, intermediate_hidden: int,
                                      use_fp8_dispatch: bool = True,
                                      activation: str = 'swiglu') -> SM90SymmBuffer:
    num_max_tokens_per_rank = align(
        num_max_tokens_per_rank, _nv._C.get_token_alignment_for_sm90_mega_moe())
    return _nv.SM90SymmBuffer(
        group, num_experts,
        num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden,
        use_fp8_dispatch, activation,
    )


def transform_weights_for_mega_moe_sm90(
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor]
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    """SM90 (Hopper) variant of `transform_weights_for_mega_moe`.

    SM90 has no TMEM / UTCCP path, so the SF tensors are consumed directly by
    WGMMA promote and don't need the 4x32 transpose. With block (128, 128)
    weight quantization, weight SFs are read by the math warpgroup directly
    from global memory in their natural ``(E, N/128, K/128)`` MN-major layout
    and require no transformation. Only L1's gate/up FP8 weight interleave is
    preserved.
    """
    torch = _nv.torch

    def validate_pair(name, pair):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise TypeError(f'{name} must be a (FP8 weight, FP32 scale-factor) pair')
        weight, sf = pair
        if not isinstance(weight, torch.Tensor) or not isinstance(sf, torch.Tensor):
            raise TypeError(f'{name} weight and scale factor must both be tensors')
        if weight.ndim != 3 or sf.ndim != 3:
            raise ValueError(f'{name} weight and scale factor must both be rank-3 tensors')
        if weight.dtype != torch.float8_e4m3fn or sf.dtype != torch.float32:
            raise TypeError(f'{name} requires an FP8 E4M3 weight and an FP32 scale factor')
        if weight.device != sf.device:
            raise ValueError(f'{name} weight and scale factor must be on the same device')
        if not weight.is_contiguous() or not sf.is_contiguous():
            raise ValueError(f'{name} weight and scale factor must use contiguous natural layouts')
        num_experts, n, k = weight.shape
        if num_experts <= 0 or n <= 0 or k <= 0 or n % 128 != 0 or k % 128 != 0:
            raise ValueError(
                f'{name} expert count must be positive and N/K must be positive multiples of 128')
        expected_sf_shape = (num_experts, n // 128, k // 128)
        if tuple(sf.shape) != expected_sf_shape:
            raise ValueError(
                f'{name} scale-factor shape must be {expected_sf_shape}, got {tuple(sf.shape)}')
        return weight, sf

    l1_fp8, l1_sf = validate_pair('l1_weights', l1_weights)
    l2_fp8, l2_sf = validate_pair('l2_weights', l2_weights)
    if (l1_fp8.shape[0] != l2_fp8.shape[0] or
        l1_fp8.shape[1] != 2 * l2_fp8.shape[2] or
        l1_fp8.shape[2] != l2_fp8.shape[1]):
        raise ValueError(
            'SM90 MegaMoE weights must have shapes (E, 2*IH, H) and (E, H, IH)')
    if l2_fp8.shape[1] % 256 != 0:
        raise ValueError('SM90 MegaMoE hidden must be a multiple of 256 for combine vectorization')
    if l1_fp8.device != l2_fp8.device:
        raise ValueError('L1 and L2 SM90 MegaMoE weights must be on the same device')

    l1_transformed = (_interleave_weights(l1_fp8), l1_sf)
    l2_transformed = (l2_fp8, l2_sf)
    return l1_transformed, l2_transformed


def _validate_sm90_topk_distinct(topk_idx: torch.Tensor, num_tokens: int, num_experts: int,
                                 group=None) -> None:
    """Debug-only routing check, enabled by ``WEAVE_VALIDATE_ROUTING=1`` (default off).

    The SM90 MegaMoE contract requires the expert ids in each token's top-k slots to
    be **distinct** (as produced by a real top-k). A token that repeats an expert id
    sends more rows to that expert than the per-(expert, src_rank) dispatch metadata
    slice holds (``num_ranks * num_max_tokens_per_rank``); the excess overflows into
    the neighbouring expert's slice and silently corrupts combine (non-deterministic
    wrong output). This is an upstream usage convention shared with the official
    DeepGEMM SM90 MegaMoE, not a weave-specific defect.

    The check is off by default because it adds a device-to-host sync; enable it only
    for debugging routing issues. It never changes kernel behaviour or output.

    ``group`` is the buffer's EP group. With more than one rank the verdict is exchanged
    once so that **every** rank raises the same error and none launches: raising only on
    the rank whose routing is bad would leave the others waiting inside the collective
    kernel forever. An idle rank (zero live rows) still joins the exchange. During
    CUDA-graph capture no collective is possible, so the check is skipped there and is
    eager-only.
    """
    torch = _nv.torch
    world = int(group.size()) if group is not None else 1
    idx = topk_idx[:num_tokens]
    # Capture is only meaningful for a device routing table (same guard as
    # selector._is_stream_capturing); a CPU-only torch build has no capture query.
    if world > 1 and getattr(idx, 'is_cuda', False) and torch.cuda.is_current_stream_capturing():
        return
    code = 0
    if idx.numel() > 0:
        valid = idx >= 0
        if bool(((idx >= num_experts) & valid).any().item()):
            code = 1
        else:
            ordered, _ = idx.sort(dim=-1)
            dup = (ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)
            if bool(dup.any().item()):
                code = 2
    detail = ''
    if world > 1:
        import torch.distributed as dist
        gathered = [None] * world
        dist.all_gather_object(gathered, (int(group.rank()), code), group=group)
        code = max(int(g[1]) for g in gathered)
        bad = ', '.join(f'rank{int(g[0])}' for g in gathered if int(g[1]))
        detail = (' This verdict is group-wide, so every rank refuses and none launches '
                  f'(ranks with invalid routing: {bad}).')
    if code == 1:
        raise ValueError(
            f'SM90 MegaMoE topk_idx contains an expert id >= num_experts ({num_experts})' + detail)
    if code == 2:
        raise ValueError(
            "SM90 MegaMoE topk_idx has duplicate expert ids within a token; each token's "
            'top-k experts must be distinct (duplicate ids overflow the per-expert dispatch '
            'metadata slice and silently corrupt the output)' + detail)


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
    """SM90 (Hopper) FP8 MegaMoE implementation behind the facade entry point.

    See ``weave_moe.backends.nv.fp8_mega_moe`` for the full launch contract,
    including the ``num_global_tokens`` warm-up requirement for graph capture.
    """
    if not isinstance(sym_buffer, _nv.SM90SymmBuffer):
        raise ValueError('SM90 FP8 MegaMoE requires an SM90SymmBuffer')
    if phase_only not in ("", "l1", "l2"):
        raise ValueError("phase_only must be empty, 'l1' or 'l2'")
    cpp_cfg = _MISS
    if type(config) is WeaveConfig:
        # Per-buffer id-keyed cpp-config cache (hostpath-py): a quiet step reuses the
        # same immutable WeaveConfig object, so skip the to_cpp_config rebuild.
        lc = getattr(sym_buffer, '_weave_lc90', None)
        if lc is None:
            lc = sym_buffer._weave_lc90 = {}
        ent = lc.get(id(config))
        if ent is not None and ent[0] is config:
            cpp_cfg = ent[1]
        else:
            cpp_cfg = _nv.to_cpp_config(config)
            if len(lc) < 256:
                lc[id(config)] = (config, cpp_cfg)
    if cpp_cfg is _MISS:
        cpp_cfg = _nv.to_cpp_config(config)
    # A caller hint is globally consistent by contract and agreement returns it verbatim
    # without exchanging anything, so the steady state skips the agreement machinery
    # entirely: importing it, reading the group size and hashing the config on every
    # launch cost ~7us of host time, which an empty-queue event window counts as GPU time.
    if num_global_tokens is not None:
        global_tokens = int(num_global_tokens)
    else:
        from ...mega.agreement import agree_sm90_global_tokens
        global_tokens = agree_sm90_global_tokens(
            sym_buffer, cpp_cfg, num_tokens=int(y.shape[0]),
            num_experts=sym_buffer.num_experts, num_topk=sym_buffer.num_topk,
            hidden=sym_buffer.hidden,
            intermediate_hidden=sym_buffer.intermediate_hidden,
            num_max_tokens_per_rank=sym_buffer.num_max_tokens_per_rank)
    if os.environ.get('WEAVE_VALIDATE_ROUTING') == '1':
        _nv._validate_sm90_topk_distinct(
            sym_buffer.topk_idx, int(y.shape[0]), sym_buffer.num_experts,
            group=sym_buffer.group)
    rank = getattr(sym_buffer, '_cached_rank', None)
    if rank is None:
        rank = sym_buffer._cached_rank = sym_buffer.group.rank()
    _nv._C.fp8_mega_moe(
        y,
        l1_weights, l2_weights,
        cumulative_local_expert_recv_stats,
        sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs, rank,
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        recipe,
        activation, activation_clamp,
        fast_math,
        config=cpp_cfg,
        num_global_tokens=global_tokens,
        phase_only=phase_only,
    )
