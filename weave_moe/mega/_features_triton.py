"""Optional ROCm Triton backend for routing feature extraction.

topk_idx is a strided [capacity, K] expert-id matrix, one row per token.
Histogram and remote counts include duplicates; distinct counts add at most one
per token and remote destination. Requires E > 0, E % 8 == 0, world == 8,
0 <= rank < 8, 0 <= K <= 16, and counts representable by int32.
"""
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is None or not hasattr(tl, 'reduce') or not hasattr(triton, 'jit'):
    _routing_counts = None
else:
    @triton.jit
    def _or_reduce(a, b):
        return a | b


    @triton.jit
    def _ep8_count_kernel(
        topk_ptr,
        out_ptr,
        n,
        k,
        num_experts,
        rank,
        stride_token,
        stride_k,
        BLOCK_K: tl.constexpr,
    ):
        tokens = tl.program_id(0) * 64 + tl.arange(0, 64)
        ks = tl.arange(0, BLOCK_K)

        token_valid = tokens < n
        k_valid = ks < k
        load_mask = token_valid[:, None] & k_valid[None, :]

        offsets = (
            tokens[:, None] * stride_token
            + ks[None, :] * stride_k
        )
        expert_ids = tl.load(topk_ptr + offsets, mask=load_mask, other=-1)

        valid = (
            load_mask
            & (expert_ids >= 0)
            & (expert_ids < num_experts)
        )
        safe_ids = tl.where(valid, expert_ids, 0).to(tl.int32)

        tl.atomic_add(
            out_ptr + safe_ids,
            1,
            mask=valid,
            sem="relaxed",
        )

        owners = safe_ids // (num_experts // 8)
        remote = valid & (owners != rank)

        encoded_owners = tl.where(remote, 1 << owners, 0)
        token_owner_masks = tl.reduce(
            encoded_owners,
            axis=1,
            combine_fn=_or_reduce,
        )

        for owner in tl.static_range(0, 8):
            owner_matches = remote & (owners == owner)
            assignment_count = tl.sum(
                tl.sum(owner_matches.to(tl.int32), axis=1),
                axis=0,
            )
            tl.atomic_add(
                out_ptr + num_experts + owner,
                assignment_count,
                mask=assignment_count > 0,
                sem="relaxed",
            )

            unique_tokens = (token_owner_masks & (1 << owner)) != 0
            unique_count = tl.sum(unique_tokens.to(tl.int32), axis=0)
            tl.atomic_add(
                out_ptr + num_experts + 8 + owner,
                unique_count,
                mask=unique_count > 0,
                sem="relaxed",
            )


    def launch(topk_idx, out_vec, n, k, num_experts, rank):
        stride_token, stride_k = topk_idx.stride()
        grid = ((n + 63) // 64,)
        _ep8_count_kernel[grid](
            topk_idx,
            out_vec,
            n,
            k,
            num_experts,
            rank,
            stride_token,
            stride_k,
            BLOCK_K=triton.next_power_of_2(k),
            num_warps=4,
        )
        return out_vec
    _routing_counts = launch


def extract_routing_vec(topk_idx, num_tokens: int, num_experts: int,
                        world: int, rank: int, out_vec) -> bool:
    """Return False for inputs that must use the existing eager fallback."""
    if _routing_counts is None:
        return False

    import torch

    if getattr(torch.version, "hip", None) is None:
        return False
    if not topk_idx.is_cuda or not out_vec.is_cuda:
        return False
    if topk_idx.device != out_vec.device:
        return False
    if topk_idx.layout != torch.strided or out_vec.layout != torch.strided:
        return False
    if topk_idx.dtype not in (torch.int32, torch.int64):
        return False
    if out_vec.dtype != torch.int32:
        return False
    if world != 8 or not 0 <= rank < world:
        return False
    if num_experts <= 0 or num_experts % 8:
        return False
    if topk_idx.ndim != 2 or out_vec.ndim != 1:
        return False
    if out_vec.shape[0] != num_experts + 16 or not out_vec.is_contiguous():
        return False

    k = topk_idx.shape[1]
    if k > 16:
        return False

    n = min(max(int(num_tokens), 0), topk_idx.shape[0])
    # The CTA indexes rows and lanes in int32. Keep the tensor fallback
    # for enormous views even when only a small prefix is active.
    if n and k:
        stride_row, stride_col = topk_idx.stride()
        if ((n + 63) * stride_row + 15 * stride_col >= 2**31
                or n * k >= 2**31 or num_experts + 16 >= 2**31):
            return False
    with torch.cuda.device(topk_idx.device):
        # Compilation during capture is illegal; use the capture-safe eager path.
        if torch.cuda.is_current_stream_capturing():
            return False
        out_vec.zero_()
        if n and k:
            _routing_counts(topk_idx, out_vec, n, k, num_experts, rank)
    return True
