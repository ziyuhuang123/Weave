#!/usr/bin/env python3
"""B300 EP4 GPU regression test for CORR-05 (WEAVE_READY_GROUP_SIZE > 0 / D1).

Reproduces and verifies fixes for both D1 token-drop bugs:
  1. Multi-group crossing: a single CTA spans > 2 D1 groups (BM=16, RGS=1,
     concentrated routing -> local_cnt=64 crosses 4 groups of 16 tokens).
  2. Multi-word bitmap truncation: an expert receives > 64 * RGS * BM tokens
     (BM=64, RGS=1, S_global=16384 concentrated -> 16384 tokens = 256 groups =
     4 bitmap words; word-0-only read drops 12288 tokens).
  3. Combined case (BM=16, RGS=1, S_global=16384 concentrated).

`cos` is measured against a BF16 SwiGLU reference built from the *dequantized*
operands (`cast_back_from_fp4` / `cast_back_from_fp8`), the repo-wide convention:
FP4/FP8 quantization error is not kernel error.  Against raw BF16 weights every
cell sits at a ~0.978 floor and the 0.99 gate cannot distinguish a token drop.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import weave_moe
from weave_moe.utils import per_token_cast_to_fp4, per_token_cast_to_fp8
from weave_moe.utils.math import cast_back_from_fp4, cast_back_from_fp8
from weave_moe.utils.dist import init_dist


def _cast_weights_to_fp4(bf16_w: torch.Tensor):
    """Quantize every expert and return (packed weights, packed SF, dequantized BF16).

    The dequantized copy is what the reference must use: comparing against the
    raw BF16 weights folds FP4 quantization error into `cos` and puts a ~0.978
    floor under every cell, which hides the token-drop signal this test targets.
    """
    g, n, k = bf16_w.shape
    w = torch.empty((g, n, k // 2), device="cuda", dtype=torch.int8)
    sf = torch.empty((g, n, k // 32), device="cuda", dtype=torch.float32)
    dq = torch.empty((g, n, k), device="cuda", dtype=torch.bfloat16)
    for i in range(g):
        w[i], sf[i] = per_token_cast_to_fp4(bf16_w[i], use_ue8m0=True, gran_k=32)
        dq[i] = cast_back_from_fp4(w[i], sf[i], gran_k=32).to(torch.bfloat16)
    return w, sf, dq


def _ref_moe_rank(
    x_bf16: torch.Tensor,
    l1_bf16_all: torch.Tensor,
    l2_bf16_all: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    # Exact BF16->FP32 SwiGLU reference for concentrated routing (only active experts).
    s, h = x_bf16.shape
    out = torch.zeros((s, h), device="cuda", dtype=torch.float32)
    x_f = x_bf16.float()
    unique_experts = torch.unique(topk_idx[topk_idx >= 0]).tolist()
    for e in unique_experts:
        mask = topk_idx == e
        tok_ids, k_ids = torch.nonzero(mask, as_tuple=True)
        if tok_ids.numel() == 0:
            continue
        w1 = l1_bf16_all[e].float()
        w2 = l2_bf16_all[e].float()
        h1 = x_f[tok_ids] @ w1.t()
        gate, up = h1.chunk(2, dim=-1)
        act = F.silu(gate) * up
        y_e = act @ w2.t()
        w = topk_weights[tok_ids, k_ids].unsqueeze(-1)
        out.index_add_(0, tok_ids, y_e * w)
    return out


def _run_case(
    rank_idx: int,
    num_ranks: int,
    group,
    *,
    name: str,
    s_per_rank: int,
    block_m: int,
    rgs: int,
    num_experts: int,
    num_topk: int,
    hidden: int,
    intermediate: int,
) -> float:
    os.environ["WEAVE_READY_GROUP_SIZE"] = str(rgs)
    os.environ["WEAVE_BLOCK_M"] = str(block_m)
    os.environ["WEAVE_AUTOTUNE"] = "0"

    torch.manual_seed(1234)
    l1_all = torch.randn((num_experts, 2 * intermediate, hidden), dtype=torch.bfloat16, device="cuda") * 0.04
    l2_all = torch.randn((num_experts, hidden, intermediate), dtype=torch.bfloat16, device="cuda") * 0.04

    el = num_experts // num_ranks
    # Quantize *all* experts: the reference needs the dequantized weights of the
    # experts owned by peer ranks too, because y is the combined top-k output.
    l1_w, l1_sf, l1_dq = _cast_weights_to_fp4(l1_all)
    l2_w, l2_sf, l2_dq = _cast_weights_to_fp4(l2_all)
    del l1_all, l2_all
    lo, hi = rank_idx * el, (rank_idx + 1) * el
    l1_local = (l1_w[lo:hi].contiguous(), weave_moe.transform_sf_into_required_layout(
        l1_sf[lo:hi].contiguous(), 2 * intermediate, hidden, (1, 32), el))
    l2_local = (l2_w[lo:hi].contiguous(), weave_moe.transform_sf_into_required_layout(
        l2_sf[lo:hi].contiguous(), hidden, intermediate, (1, 32), el))
    l1_t, l2_t = weave_moe.transform_weights_for_mega_moe(l1_local, l2_local)
    del l1_w, l1_sf, l2_w, l2_sf, l1_local, l2_local

    torch.manual_seed(4321 + rank_idx)
    x_bf16 = torch.randn((s_per_rank, hidden), dtype=torch.bfloat16, device="cuda") * 0.5
    x_fp8, x_sf = per_token_cast_to_fp8(x_bf16, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    x_dq = cast_back_from_fp8(x_fp8, x_sf, gran_k=32, use_packed_ue8m0=True)

    # Concentrated routing: every token across all ranks routes to experts [0, 1] (on rank 0).
    topk_idx = torch.arange(num_topk, device="cuda", dtype=torch.int64).unsqueeze(0).expand(s_per_rank, -1).contiguous()
    topk_weights = torch.full((s_per_rank, num_topk), 1.0 / num_topk, device="cuda", dtype=torch.float32)

    buf = weave_moe.SymmBuffer(
        group, num_experts, s_per_rank, num_topk, hidden, intermediate,
        num_shared_experts=0, mma_type="fp8xfp4", activation="swiglu",
    )
    try:
        buf.x[:s_per_rank].copy_(x_fp8)
        buf.x_sf[:s_per_rank].copy_(x_sf)
        buf.topk_idx[:s_per_rank].copy_(topk_idx)
        buf.topk_weights[:s_per_rank].copy_(topk_weights)

        y = torch.empty((s_per_rank, hidden), dtype=torch.bfloat16, device="cuda")
        # Run twice to also verify D1 cleanup across repeated launches.
        for _ in range(2):
            y.zero_()
            weave_moe.fp8_fp4_mega_moe(y, l1_t, l2_t, buf, activation_clamp=10.0)
        torch.cuda.synchronize()
        dist.barrier(group)

        ref = _ref_moe_rank(x_dq, l1_dq, l2_dq, topk_idx, topk_weights)
        cos = F.cosine_similarity(y.float().flatten(), ref.flatten(), dim=0).item()
        cos_t = torch.tensor([cos], device="cuda", dtype=torch.float32)
        dist.all_reduce(cos_t, op=dist.ReduceOp.MIN, group=group)
        min_cos = float(cos_t.item())
        if rank_idx == 0:
            print(f"[CORR-05] {name}: S_global={s_per_rank * num_ranks} BM={block_m} RGS={rgs} min_cos={min_cos:.6f}", flush=True)
        return min_cos
    finally:
        dist.barrier(group)
        buf.destroy()


def _worker(local_rank: int, num_ranks: int, args):
    rank_idx, world, group = init_dist(local_rank, num_ranks)
    cases = [
        ("multi_group_crossing_bm16_s1024", 256, 16, 1),
        ("multi_word_bitmap_bm64_s16384", 4096, 64, 1),
        ("combined_bm16_s16384", 4096, 16, 1),
    ]
    failures = []
    for name, s_per_rank, bm, rgs in cases:
        if args.case and args.case != name:
            continue
        min_cos = _run_case(
            rank_idx, world, group,
            name=name, s_per_rank=s_per_rank, block_m=bm, rgs=rgs,
            num_experts=16, num_topk=2, hidden=2048, intermediate=1024,
        )
        if not (min_cos > 0.99):
            failures.append((name, min_cos))
    dist.barrier(group)
    dist.destroy_process_group()
    if failures:
        raise AssertionError(f"CORR-05 failed cases: {failures}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-processes", type=int, default=4)
    p.add_argument("--case", type=str, default="")
    args = p.parse_args()
    torch.multiprocessing.spawn(_worker, args=(args.num_processes, args), nprocs=args.num_processes)


if __name__ == "__main__":
    main()
