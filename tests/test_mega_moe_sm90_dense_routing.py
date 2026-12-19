"""Regression tests for SM90 (Hopper) FP8 MegaMoE dense routing.

Covers the ``h20_dense`` correctness investigation:

*   **Dense distinct-topk routing** (every token hits all ``num_experts`` experts
    exactly once, ``num_topk == num_experts``) must produce the correct routed
    result at token counts equal to the buffer capacity (128/128, 256/256,
    1024/1024) and at a non-aligned tail (1000/1024), on 1 and 2 ranks. This is
    the legitimate "dense" case and is bitwise-correct (matches official DeepGEMM).
*   **The optional routing validator** (``WEAVE_VALIDATE_ROUTING=1``, default off)
    must reject duplicate expert ids within a token with a clear error. Duplicate
    ids are invalid per the MegaMoE contract: they overflow the per-(expert,
    src_rank) dispatch metadata slice and silently corrupt combine. With the
    validator off (default) the entry adds no overhead and does not check.

Run (H20 / SM90 only, skips elsewhere)::

    python tests/test_mega_moe_sm90_dense_routing.py --num-processes 1
    python tests/test_mega_moe_sm90_dense_routing.py --num-processes 2
"""

import argparse
import os
import sys
from typing import List, Tuple, Dict, Any

import torch
import torch.distributed as dist

import weave_moe
from weave_moe.utils import per_token_cast_to_fp8
from weave_moe.utils.dist import dist_print, init_dist
from weave_moe.testing import calc_diff, get_arch_major

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_mega_moe_sm90 import (  # noqa: E402
    _quantize_grouped_fp8_block_128_128,
    _reference_fused,
)


def _make_inputs(num_tokens, hidden, intermediate_hidden, num_experts_per_rank,
                 num_experts, num_topk, routing, rank_idx, seed):
    torch.manual_seed(seed + rank_idx * 1000)
    x_bf = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
    l1_bf = torch.randn((num_experts_per_rank, intermediate_hidden * 2, hidden),
                        dtype=torch.bfloat16, device='cuda') * 0.05
    l2_bf = torch.randn((num_experts_per_rank, hidden, intermediate_hidden),
                        dtype=torch.bfloat16, device='cuda') * 0.05
    g = torch.Generator(device='cpu').manual_seed(seed + 7777)
    if routing == 'distinct':
        scores = torch.randn(num_tokens, num_experts, generator=g, device='cpu')
        _, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
    elif routing == 'all':
        assert num_topk == num_experts
        topk_idx = torch.arange(num_experts, dtype=torch.int64, device='cpu').expand(num_tokens, num_experts).clone()
    elif routing == 'randint':
        topk_idx = torch.randint(0, num_experts, (num_tokens, num_topk), generator=g, device='cpu')
    else:
        raise ValueError(routing)
    topk_w = torch.rand((num_tokens, num_topk), generator=g, dtype=torch.float32, device='cpu')
    topk_w = topk_w / topk_w.sum(dim=1, keepdim=True)
    topk_idx = topk_idx.to('cuda', torch.int64)
    topk_w = topk_w.to('cuda')
    x_fp8, x_sf = per_token_cast_to_fp8(x_bf, use_ue8m0=False, gran_k=128, use_packed_ue8m0=False)
    l1_fp8, l1_sf = _quantize_grouped_fp8_block_128_128(l1_bf)
    l2_fp8, l2_sf = _quantize_grouped_fp8_block_128_128(l2_bf)
    return dict(x_fp8=x_fp8, x_sf=x_sf, topk_idx=topk_idx, topk_w=topk_w,
                l1_fp8=l1_fp8, l1_sf=l1_sf, l2_fp8=l2_fp8, l2_sf=l2_sf)


def _stage(buffer, inp, num_tokens):
    buffer.x[:num_tokens].copy_(inp['x_fp8'])
    buffer.x_sf[:num_tokens].copy_(inp['x_sf'])
    buffer.topk_idx[:num_tokens].copy_(inp['topk_idx'])
    buffer.topk_weights[:num_tokens].copy_(inp['topk_w'])


def _run_valid(name, cfg, rank_idx, num_ranks, group, diff_tol):
    num_max = cfg['num_max_tokens_per_rank']
    num_tokens = cfg.get('num_tokens', num_max)
    hidden, intermediate_hidden = cfg['hidden'], cfg['intermediate_hidden']
    num_experts, num_topk = cfg['num_experts'], cfg['num_topk']
    num_experts_per_rank = num_experts // num_ranks
    inp = _make_inputs(num_tokens, hidden, intermediate_hidden, num_experts_per_rank,
                       num_experts, num_topk, cfg['routing'], rank_idx, cfg['seed'])
    l1t, l2t = weave_moe.transform_weights_for_mega_moe_sm90(
        (inp['l1_fp8'], inp['l1_sf']), (inp['l2_fp8'], inp['l2_sf']))
    buffer = weave_moe.get_symm_buffer_for_sm90_mega_moe(
        group, num_experts, num_max, num_topk, hidden, intermediate_hidden)
    cum_stats = torch.zeros(num_experts_per_rank, dtype=torch.int, device='cuda')
    _stage(buffer, inp, num_tokens)
    y = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
    weave_moe.fp8_mega_moe(y, l1t, l2t, buffer,
                           cumulative_local_expert_recv_stats=cum_stats,
                           recipe=(128, 128, 128), activation='swiglu',
                           activation_clamp=10.0, fast_math=False)
    torch.cuda.synchronize()
    y_ref = _reference_fused(
        inp['x_fp8'], inp['x_sf'], inp['topk_idx'], inp['topk_w'],
        inp['l1_fp8'], inp['l1_sf'], inp['l2_fp8'], inp['l2_sf'],
        rank_idx, num_ranks, group, num_experts, num_topk,
        hidden, intermediate_hidden, 10.0)
    diff = calc_diff(y, y_ref)
    ok = bool(torch.isfinite(y).all().item()) and diff < diff_tol
    failed = torch.tensor([not ok], dtype=torch.int, device='cuda')
    dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=group)
    any_failed = bool(failed.item())
    dist_print(f'  [{name:<36}] diff={diff:.4f} (tol={diff_tol:.2f}) '
               f'{"OK" if not any_failed else "FAIL"}', once_in_node=True)
    buffer.destroy()
    dist.barrier()
    assert not any_failed, f'{name}: dense routing diff {diff} exceeds {diff_tol}'


def _run_validator(cfg, rank_idx, num_ranks, group):
    """WEAVE_VALIDATE_ROUTING=1 must reject duplicate ids; distinct ids pass."""
    num_max = cfg['num_max_tokens_per_rank']
    hidden, intermediate_hidden = cfg['hidden'], cfg['intermediate_hidden']
    num_experts, num_topk = cfg['num_experts'], cfg['num_topk']
    num_experts_per_rank = num_experts // num_ranks
    prev = os.environ.get('WEAVE_VALIDATE_ROUTING')
    os.environ['WEAVE_VALIDATE_ROUTING'] = '1'
    try:
        # duplicate ids -> clear ValueError before any launch
        inp = _make_inputs(num_max, hidden, intermediate_hidden, num_experts_per_rank,
                           num_experts, num_topk, 'randint', rank_idx, cfg['seed'])
        l1t, l2t = weave_moe.transform_weights_for_mega_moe_sm90(
            (inp['l1_fp8'], inp['l1_sf']), (inp['l2_fp8'], inp['l2_sf']))
        buffer = weave_moe.get_symm_buffer_for_sm90_mega_moe(
            group, num_experts, num_max, num_topk, hidden, intermediate_hidden)
        _stage(buffer, inp, num_max)
        y = torch.empty((num_max, hidden), dtype=torch.bfloat16, device='cuda')
        refused = False
        try:
            weave_moe.fp8_mega_moe(y, l1t, l2t, buffer, recipe=(128, 128, 128),
                                   activation='swiglu', activation_clamp=10.0, fast_math=False)
            torch.cuda.synchronize()
        except ValueError as ex:
            refused = 'duplicate' in str(ex)
        buffer.destroy()
        dist.barrier()
        assert refused, 'WEAVE_VALIDATE_ROUTING=1 must reject duplicate expert ids with a clear error'
        dist_print('  [validator_duplicates] rejected duplicate ids as expected', once_in_node=True)

        # distinct ids -> validator passes (no error)
        inp2 = _make_inputs(num_max, hidden, intermediate_hidden, num_experts_per_rank,
                            num_experts, num_topk, 'distinct', rank_idx, cfg['seed'] + 1)
        buffer2 = weave_moe.get_symm_buffer_for_sm90_mega_moe(
            group, num_experts, num_max, num_topk, hidden, intermediate_hidden)
        _stage(buffer2, inp2, num_max)
        l1t2, l2t2 = weave_moe.transform_weights_for_mega_moe_sm90(
            (inp2['l1_fp8'], inp2['l1_sf']), (inp2['l2_fp8'], inp2['l2_sf']))
        y2 = torch.empty((num_max, hidden), dtype=torch.bfloat16, device='cuda')
        weave_moe.fp8_mega_moe(y2, l1t2, l2t2, buffer2, recipe=(128, 128, 128),
                               activation='swiglu', activation_clamp=10.0, fast_math=False)
        torch.cuda.synchronize()
        buffer2.destroy()
        dist.barrier()
        dist_print('  [validator_distinct] distinct ids accepted', once_in_node=True)
    finally:
        if prev is None:
            os.environ.pop('WEAVE_VALIDATE_ROUTING', None)
        else:
            os.environ['WEAVE_VALIDATE_ROUTING'] = prev


def _valid_scenarios(num_ranks: int) -> List[Tuple[str, Dict[str, Any]]]:
    out = []
    e_local = 8
    num_experts = e_local * num_ranks
    for cap in (128, 256, 1024):
        out.append((f'dense_all_t{cap}', dict(
            num_max_tokens_per_rank=cap, num_tokens=cap, hidden=2048,
            intermediate_hidden=512, num_experts=num_experts, num_topk=num_experts,
            routing='all', seed=3100 + cap)))
    out.append(('dense_tail_t1000', dict(
        num_max_tokens_per_rank=1024, num_tokens=1000, hidden=2048,
        intermediate_hidden=512, num_experts=num_experts, num_topk=num_experts,
        routing='distinct', seed=3200)))
    out.append(('dense_topk8_t128', dict(
        num_max_tokens_per_rank=128, num_tokens=128, hidden=2048,
        intermediate_hidden=512, num_experts=num_experts, num_topk=min(8, num_experts),
        routing='distinct', seed=3300)))
    return out


def _test_worker(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank_idx, num_ranks, group = init_dist(local_rank, num_local_ranks)
    if get_arch_major() != 9:
        dist_print(f'[SKIP] dense-routing test requires SM90; got SM{get_arch_major()}0',
                   once_in_node=True)
        dist.destroy_process_group()
        return
    failures = []
    for name, cfg in _valid_scenarios(num_ranks):
        try:
            _run_valid(name, cfg, rank_idx, num_ranks, group, args.diff_tol)
        except AssertionError as ex:
            dist_print(f'  [{name}] FAIL: {ex}', once_in_node=True)
            failures.append(name)
    dist_print(f'valid dense scenarios: {"PASSED" if not failures else "FAILED " + str(failures)}',
               once_in_node=True)
    dist.barrier()
    if failures:
        dist.destroy_process_group()
        sys.exit(1)
    if not args.skip_validator:
        _run_validator(dict(num_max_tokens_per_rank=128, hidden=2048, intermediate_hidden=512,
                            num_experts=8 * num_ranks, num_topk=min(8, 8 * num_ranks), seed=3400),
                       rank_idx, num_ranks, group)
        dist_print('routing validator: PASSED', once_in_node=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SM90 MegaMoE dense-routing regression')
    parser.add_argument('--num-processes', type=int, default=1)
    parser.add_argument('--diff-tol', type=float, default=0.01)
    parser.add_argument('--skip-validator', action='store_true')
    args = parser.parse_args()
    torch.multiprocessing.spawn(_test_worker, args=(args.num_processes, args),
                                nprocs=args.num_processes)
