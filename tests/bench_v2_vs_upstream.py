#!/usr/bin/env python3
"""Acceptance harness for the v2 MegaMoE base: weave `WEAVE_KERNEL_BASE=v2` vs upstream.

The reference arm is the *real* upstream package (`import deep_gemm`), not a
re-implementation, so "same as upstream" is measured against the real thing.  Which
upstream it is depends on `sys.path`: put the `sgl-project/DeepGEMM` `dev` checkout
first on `PYTHONPATH` to compare against `dev` (6b10678), which is the fp4xfp4 control
group from GOAL_ABSORB onwards; otherwise the installed `sgl_deep_gemm` 0.2.9 wheel is
used.  The resolved identity is recorded in every row (`upstream_version` /
`upstream_path`) so a run can never be mistaken for the other baseline.

Both arms get byte-identical weights and byte-identical staged inputs; only the host
path differs (weave's `csrc/v2` snapshot vs upstream's own).

Reports, per (model, precision, EP, tokens):
  * `bitwise`  -- fraction of output elements that are bit-identical
  * `cos`      -- cosine similarity of the two BF16 outputs
  * `max_abs`  -- largest absolute difference
  * `us_upstream` / `us_weave` -- median per-call time over `--rounds` alternating
    rounds on the same GPUs (order flips each round to cancel drift)

    python tests/bench_v2_vs_upstream.py --model Qwen3.5-35B-A3B --precision fp4xfp4 \
        --num-processes 4 --num-tokens 1024 --json out.json
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import statistics
import sys

import torch
import torch.distributed as dist

# Load the external installed upstream DeepGEMM package dynamically as the reference arm.
deep_gemm = importlib.import_module("deep_gemm")
_dg_utils = importlib.import_module("deep_gemm.utils")
_dg_dist = importlib.import_module("deep_gemm.utils.dist")
_dg_math = importlib.import_module("deep_gemm.utils.math")
per_token_cast_to_fp8 = _dg_utils.per_token_cast_to_fp8
per_token_cast_to_nvfp4 = _dg_utils.per_token_cast_to_nvfp4
dist_print = _dg_dist.dist_print
init_dist = _dg_dist.init_dist
transform_ue4m3_sf_into_required_layout = _dg_math.transform_ue4m3_sf_into_required_layout

MODELS = {
    "minimax_m3": dict(experts=128, topk=4, hidden=6144, intermediate=3072),
    "qwen38max": dict(experts=512, topk=10, hidden=8192, intermediate=2048),
    "DeepSeek-V4-Flash": dict(experts=256, topk=6, hidden=4096, intermediate=2048),
    "Qwen3.5-35B-A3B": dict(experts=256, topk=8, hidden=2048, intermediate=512),
    "Qwen3.5-122B-A10B": dict(experts=256, topk=8, hidden=3072, intermediate=1024),
    "Qwen3.5-397B-A17B": dict(experts=512, topk=10, hidden=4096, intermediate=1024),
}


def _public_gpu_name() -> str:
    """Public hardware name only: internal sample-card names must never reach a report."""
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) == (10, 3):
        return "b300"
    if (major, minor) == (10, 0):
        return "b200"
    if (major, minor) == (9, 0):
        return "h20"
    return f"sm{major}{minor}"


def _reference_identity() -> dict:
    """Which upstream the reference arm actually resolved to (never an internal path)."""
    path = os.path.dirname(os.path.abspath(deep_gemm.__file__))
    # A source checkout is identified by its git HEAD; an installed wheel by its version.
    commit = ""
    try:
        import subprocess
        commit = subprocess.check_output(
            ["git", "-C", path, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        pass
    return dict(upstream_version=str(getattr(deep_gemm, "__version__", "?")),
                upstream_commit=commit,
                upstream_source=("checkout" if commit else "wheel"))


def _stage(buf, x_q, x_sf, topk_idx, topk_weights, num_tokens: int) -> None:
    """Write identical bytes into both arms' symmetric slots."""
    buf.x[:num_tokens].copy_(x_q)
    buf.x_sf[:num_tokens].copy_(x_sf)
    buf.topk_idx[:num_tokens].copy_(topk_idx)
    buf.topk_weights[:num_tokens].copy_(topk_weights)


def _quantize_weights(bf16: torch.Tensor, precision: str):
    num_groups, n, k = bf16.shape
    if precision == "fp8xfp4":
        w = torch.empty((num_groups, n, k), device="cuda", dtype=torch.float8_e4m3fn)
        sf = torch.empty((num_groups, n, k // 32), device="cuda", dtype=torch.float)
        for i in range(num_groups):
            w[i], sf[i] = per_token_cast_to_fp8(bf16[i], use_ue8m0=True, gran_k=32)
        sf = deep_gemm.transform_sf_into_required_layout(sf, n, k, (1, 32), num_groups)
        return w, sf
    w = torch.empty((num_groups, n, k // 2), device="cuda", dtype=torch.int8)
    # keep the SFs unpacked here: transform_ue4m3_sf_into_required_layout does the
    # int32 packing itself, so packing twice would shrink K by another factor of 4
    sf = torch.empty((num_groups, n, k // 16), device="cuda", dtype=torch.float)
    for i in range(num_groups):
        w[i], sf[i] = per_token_cast_to_nvfp4(bf16[i], gran_k=16, use_packed_ue4m3=False)
    return w, transform_ue4m3_sf_into_required_layout(sf, n)


def _reference_api(upstream: str):
    """Entry-point names differ between the two upstreams.

    sgl-project/DeepGEMM (v0.2.9 and dev) spells them `*_mega_moe`; official
    DeepSeek-AI/DeepGEMM 09e7d8e spells them `*_mega_moe_inference`, takes no
    `mma_type` in the weight transform, and has no NVFP4 mode at all -- so it can
    only ever be an fp8xfp4 reference, and a comparison against our fp4xfp4 arm is
    cross-precision (timing only, never a bitwise gate).
    """
    if upstream == "official":
        return dict(
            buffer=deep_gemm.get_symm_buffer_for_mega_moe_inference,
            transform=lambda l1, l2, mma_type: deep_gemm.transform_weights_for_mega_moe_inference(l1, l2),
            launch=deep_gemm.fp8_fp4_mega_moe_inference,
            precisions=("fp8xfp4",))
    return dict(
        buffer=deep_gemm.get_symm_buffer_for_mega_moe,
        transform=lambda l1, l2, mma_type: deep_gemm.transform_weights_for_mega_moe(l1, l2, mma_type=mma_type),
        launch=deep_gemm.fp8_fp4_mega_moe,
        precisions=("fp8xfp4", "fp4xfp4"))


def _time_call(fn, num_iters: int) -> float:
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    torch.cuda.synchronize()
    dist.barrier()
    start.record()
    for _ in range(num_iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / num_iters


def run(local_rank: int, num_local_ranks: int, args: argparse.Namespace) -> None:
    rank, num_ranks, group = init_dist(local_rank, num_local_ranks)
    torch.manual_seed(1234 + rank)

    import weave_moe

    spec = MODELS[args.model]
    num_experts, num_topk = spec["experts"], spec["topk"]
    hidden, intermediate = spec["hidden"], spec["intermediate"]
    num_experts_per_rank = num_experts // num_ranks
    num_tokens = args.num_tokens
    num_max_tokens_per_rank = args.num_max_tokens_per_rank or num_tokens
    precision = args.precision
    mma_type = "nvfp4xnvfp4" if precision == "fp4xfp4" else "fp8xfp4"
    recipe = (1, 1, 16) if precision == "fp4xfp4" else (1, 1, 32)
    api = _reference_api(args.upstream)
    if precision not in api["precisions"] and args.upstream == "official":
        # Official has no NVFP4: keep our arm at the requested precision and run the
        # reference at fp8xfp4.  The comparison is then cross-precision by construction.
        ref_precision = "fp8xfp4"
    else:
        ref_precision = precision
    cross_precision = ref_precision != precision
    ref_mma_type = "nvfp4xnvfp4" if ref_precision == "fp4xfp4" else "fp8xfp4"
    ref_recipe = (1, 1, 16) if ref_precision == "fp4xfp4" else (1, 1, 32)

    # One set of operands, shared by both arms
    x = torch.randn((num_tokens, hidden), device="cuda", dtype=torch.bfloat16) * 0.1
    l1_bf16 = torch.randn((num_experts_per_rank, 2 * intermediate, hidden), device="cuda", dtype=torch.bfloat16) * 0.05
    l2_bf16 = torch.randn((num_experts_per_rank, hidden, intermediate), device="cuda", dtype=torch.bfloat16) * 0.05
    if precision == "fp4xfp4":
        x_q, x_sf = per_token_cast_to_nvfp4(x, gran_k=16, use_packed_ue4m3=True)
        x_q = x_q.view(torch.uint8)
    else:
        x_q, x_sf = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    l1_weights = _quantize_weights(l1_bf16, precision)
    l2_weights = _quantize_weights(l2_bf16, precision)
    l1_t, l2_t = api["transform"](l1_weights, l2_weights, mma_type)
    if cross_precision:
        # The reference needs its own precision's operands; the BF16 source is the same.
        if ref_precision == "fp4xfp4":
            ref_x_q, ref_x_sf = per_token_cast_to_nvfp4(x, gran_k=16, use_packed_ue4m3=True)
            ref_x_q = ref_x_q.view(torch.uint8)
        else:
            ref_x_q, ref_x_sf = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
        ref_l1_t, ref_l2_t = api["transform"](
            _quantize_weights(l1_bf16, ref_precision), _quantize_weights(l2_bf16, ref_precision), ref_mma_type)
    else:
        ref_x_q, ref_x_sf, ref_l1_t, ref_l2_t = x_q, x_sf, l1_t, l2_t

    topk_idx = torch.topk(torch.rand((num_tokens, num_experts), device="cuda"), num_topk, dim=-1).indices.to(torch.int64)
    topk_weights = torch.rand((num_tokens, num_topk), device="cuda", dtype=torch.float32)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

    # Reference arm: the real upstream package
    up_buf = api["buffer"](
        group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate,
        num_shared_experts=0, mma_type=ref_mma_type)
    # weave arm: the public entry with WEAVE_KERNEL_BASE=v2
    # (fp4xfp4 uses SymmBufferV2 by default under v2; fp8xfp4 defaults to the v2_inference
    # base, so pass kernel_base="v2_sgl" here when comparing sgl_deep_gemm fp8 parity).
    os.environ["WEAVE_KERNEL_BASE"] = "v2"
    wv_buf = weave_moe.allocate_symm_buffer(
        group, num_experts=num_experts, num_max_tokens_per_rank=num_max_tokens_per_rank,
        num_topk=num_topk, hidden_size=hidden, intermediate_size=intermediate,
        precision_mode=precision, num_shared_experts=0,
        kernel_base="v2" if precision == "fp4xfp4" else "v2_sgl")
    assert wv_buf.kernel_base == "v2", wv_buf.kernel_base
    assert isinstance(wv_buf._inner, weave_moe.SymmBufferV2), type(wv_buf._inner)
    # The v2 layout must be sized exactly like upstream's (it adds x_scales / gathered_y)
    buffer_bytes_up = up_buf.buffer.nbytes
    buffer_bytes_wv = wv_buf._inner.buffer.nbytes

    # The v2 weight transform is a verbatim port; check it really is byte-identical
    wv_l1, wv_l2 = weave_moe.transform_weights_for_mega_moe_v2(l1_weights, l2_weights, mma_type=mma_type)
    # MN-major SF tensors are not contiguous, so compare values and strides rather than
    # reinterpreting bytes (a dtype view requires stride(-1) == 1)
    transform_identical = all(
        a.shape == b.shape and a.stride() == b.stride() and a.dtype == b.dtype and torch.equal(a, b)
        for a, b in ((wv_l1[0], l1_t[0]), (wv_l1[1], l1_t[1]), (wv_l2[0], l2_t[0]), (wv_l2[1], l2_t[1])))

    _stage(up_buf, ref_x_q, ref_x_sf, topk_idx, topk_weights, num_tokens)
    _stage(wv_buf, x_q, x_sf, topk_idx, topk_weights, num_tokens)
    y_up = torch.empty((num_tokens, hidden), device="cuda", dtype=torch.bfloat16)
    y_wv = torch.empty((num_tokens, hidden), device="cuda", dtype=torch.bfloat16)

    def call_upstream():
        api["launch"](
            y_up, ref_l1_t, ref_l2_t, up_buf, recipe=ref_recipe, activation="swiglu", fast_math=True)

    def call_weave():
        weave_moe.weave_mega_moe(
            y_wv, wv_l1, wv_l2, sym_buffer=wv_buf, mma_type=precision, activation="swiglu", fast_math=True)

    # Thin v2 entry, comparable to upstream's thin entry: separates the v2 host path from
    # the overhead of weave's unified public wrapper.
    v2_entry = weave_moe.nvfp4_mega_moe_v2 if precision == "fp4xfp4" else weave_moe.fp8_fp4_mega_moe_v2

    def call_weave_direct():
        v2_entry(y_wv, wv_l1, wv_l2, wv_buf._inner, activation="swiglu", fast_math=True)

    # Warmup (also triggers both JIT builds)
    for _ in range(args.warmup):
        call_upstream()
        call_weave()
    torch.cuda.synchronize()
    dist.barrier()

    call_upstream()
    call_weave()
    torch.cuda.synchronize()
    a, b = y_up.float(), y_wv.float()
    bitwise = (y_up.view(torch.int16) == y_wv.view(torch.int16)).float().mean().item()
    cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
    max_abs = (a - b).abs().max().item()

    t_up, t_wv, t_direct = [], [], []
    for r in range(args.rounds):
        # Rotate the order so a warm/cold drift cannot favour one arm
        order = [(call_upstream, t_up), (call_weave, t_wv), (call_weave_direct, t_direct)]
        for fn, sink in order[r % 3:] + order[:r % 3]:
            sink.append(_time_call(fn, args.iters))
    med_up, med_wv = statistics.median(t_up), statistics.median(t_wv)
    med_direct = statistics.median(t_direct)
    # This box runs many co-tenant GPU jobs, so a round can be inflated 2x for one arm
    # and not the other (measured: 353us -> 745us within one cell). The minimum over the
    # alternating rounds is the least-contended sample and is the fair comparison; the
    # median and every raw round stay in the record so the noise is visible.
    min_up, min_wv, min_direct = min(t_up), min(t_wv), min(t_direct)
    noisy = max(max(t_up) / min_up, max(t_wv) / min_wv) > 1.2

    record = dict(
        model=args.model, precision=precision, ep=num_ranks, num_tokens=num_tokens,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        experts=num_experts, topk=num_topk, hidden=hidden, intermediate=intermediate,
        gpu=_public_gpu_name(),
        **_reference_identity(),
        upstream=args.upstream, reference_precision=ref_precision,
        cross_precision=bool(cross_precision),
        transform_identical=bool(transform_identical),
        buffer_bytes_upstream=buffer_bytes_up, buffer_bytes_weave=buffer_bytes_wv,
        buffer_bytes_match=bool(buffer_bytes_up == buffer_bytes_wv),
        bitwise=bitwise, cos=cos, max_abs=max_abs,
        us_upstream=med_up, us_weave=med_wv, ratio_median=med_wv / med_up,
        us_weave_direct=med_direct, ratio_direct_median=med_direct / med_up,
        us_upstream_min=min_up, us_weave_min=min_wv, us_weave_direct_min=min_direct,
        ratio=min_wv / min_up, ratio_direct=min_direct / min_up,
        noisy=bool(noisy), rounds=args.rounds, iters=args.iters,
        rounds_up=t_up, rounds_weave=t_wv, rounds_weave_direct=t_direct,
    )
    # Cross-precision (our fp4xfp4 vs official's fp8xfp4) is a timing comparison only:
    # the two arms quantize differently, so bitwise / transform / buffer-size equality
    # are not meaningful and must not gate the verdict.  cos is still reported.
    ok = abs(record["ratio"] - 1.0) <= args.max_time_delta if cross_precision else \
        (cos > args.min_cos and abs(record["ratio"] - 1.0) <= args.max_time_delta)
    record["pass"] = bool(ok)
    if args.reference_commit and not record["upstream_commit"].startswith(args.reference_commit):
        raise SystemExit(
            f"FAIL: reference arm is {record['upstream_version']} "
            f"({record['upstream_commit'] or 'wheel'}), expected {args.reference_commit}; "
            f"point PYTHONPATH at that checkout")
    dist_print(json.dumps(record), once_in_node=True)
    if args.json and rank == 0:
        with open(args.json, "a") as f:
            f.write(json.dumps(record) + "\n")
    # The record is rank 0's measurement, so the verdict must be rank 0's too: deciding
    # per rank let a noisier rank abort a cell that rank 0 had already recorded as passing.
    verdict = torch.tensor([1 if ok else 0], device="cuda")
    dist.broadcast(verdict, src=0)
    dist.barrier()
    if verdict.item() == 0:
        raise SystemExit(f"FAIL: {args.model} {precision} EP{num_ranks} cos={cos:.8f} ratio={record['ratio']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3.5-35B-A3B", choices=tuple(MODELS))
    ap.add_argument("--precision", default="fp4xfp4", choices=("fp8xfp4", "fp4xfp4"))
    ap.add_argument("--upstream", default="sgl", choices=("sgl", "official"),
                    help="sgl = sgl-project/DeepGEMM (v0.2.9 wheel or dev checkout); "
                         "official = DeepSeek-AI/DeepGEMM 09e7d8e (fp8xfp4 only, so a "
                         "fp4xfp4 arm is compared cross-precision)")
    ap.add_argument("--num-processes", type=int, default=4)
    ap.add_argument("--num-tokens", type=int, default=1024)
    ap.add_argument("--num-max-tokens-per-rank", type=int, default=0)
    # 9 rounds: on a co-tenant box a 5-round minimum still jittered ~1.2% on the smallest
    # (~110us) cell, which is the same order as the 1% gate.
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--min-cos", type=float, default=0.99999)
    ap.add_argument("--max-time-delta", type=float, default=0.01)
    ap.add_argument("--reference-commit", default="",
                    help="fail unless the reference arm resolves to this upstream commit "
                         "(e.g. 6b10678 for sgl-project/DeepGEMM dev)")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    torch.multiprocessing.spawn(run, args=(args.num_processes, args), nprocs=args.num_processes)
