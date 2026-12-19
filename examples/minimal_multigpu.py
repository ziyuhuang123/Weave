"""Minimal single-node multi-GPU Weave MoE example.

One process per GPU; the expert-parallel (EP) size is the process-group world size.
Every rank builds the same full expert weight set from a fixed seed, keeps its own
slice for the kernel, and uses the full set to compute a PyTorch reference. The
example checks the kernel output against that reference and prints the cosine
similarity, so a successful run is a correctness check and not just a smoke test.

Targets NVIDIA SM100 / SM103 in ``bf16`` (no weight quantization, so the reference
is exact up to accumulation order). For H20 (SM90) and MI308X, and for the
quantized ``fp8xfp4`` / ``fp4xfp4`` modes, use the platform presets in this
directory or the harnesses under ``tests/``.

Run (4 GPUs)::

    torchrun --nproc_per_node=4 examples/minimal_multigpu.py

Useful flags::

    torchrun --nproc_per_node=2 examples/minimal_multigpu.py --tokens 128
    torchrun --nproc_per_node=4 examples/minimal_multigpu.py --steps 5 --site-count 2
"""

from __future__ import annotations

import argparse

import torch
import torch.distributed as dist
import torch.nn.functional as F

import weave_moe


def _reference(x, w13_all, w2_all, topk_idx, topk_w):
    """Plain PyTorch MoE: y = sum_k topk_w[k] * ((silu(gate) * up) @ W2^T)."""
    out = torch.zeros((x.shape[0], x.shape[1]), device=x.device, dtype=torch.float32)
    xf = x.float()
    for e in range(w13_all.shape[0]):
        hit = (topk_idx == e).nonzero(as_tuple=False)
        if hit.numel() == 0:
            continue
        tok, kid = hit[:, 0], hit[:, 1]
        gate, up = (xf[tok] @ w13_all[e].float().t()).chunk(2, dim=-1)
        y_e = (F.silu(gate) * up) @ w2_all[e].float().t()
        out.index_add_(0, tok, y_e * topk_w[tok, kid].float().unsqueeze(-1))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--num-experts", type=int, default=8, help="total experts across all ranks (default: 8)")
    ap.add_argument("--top-k", type=int, default=2, help="experts per token (default: 2)")
    ap.add_argument("--hidden", type=int, default=512, help="hidden size H (default: 512)")
    ap.add_argument("--intermediate", type=int, default=512, help="intermediate size I (default: 512)")
    ap.add_argument("--tokens", type=int, default=64, help="tokens per rank (default: 64)")
    ap.add_argument("--steps", type=int, default=3, help="forward steps to run (default: 3)")
    ap.add_argument("--site-count", type=int, default=1, help="distinct layer sites sharing the buffer (default: 1)")
    ap.add_argument("--seed", type=int, default=0, help="base random seed (default: 0)")
    args = ap.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    dev = torch.device("cuda")

    major, minor = torch.cuda.get_device_capability(rank)
    if (major, minor) not in ((10, 0), (10, 3)):
        if rank == 0:
            print(
                f"This example targets SM100/SM103 bf16; this device is sm_{major}{minor}.\n"
                "Use the platform presets in examples/ or the harnesses under tests/ instead.",
                flush=True,
            )
        dist.destroy_process_group()
        return 2

    E, K, H, I = args.num_experts, args.top_k, args.hidden, args.intermediate
    if E % world:
        raise SystemExit(f"--num-experts ({E}) must be divisible by the world size ({world})")
    epr = E // world

    # Same seed on every rank => one globally consistent expert weight set.
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    w13_all = torch.randn((E, 2 * I, H), generator=gen, device=dev, dtype=torch.bfloat16) * 0.05
    w2_all = torch.randn((E, H, I), generator=gen, device=dev, dtype=torch.bfloat16) * 0.05
    local = slice(rank * epr, (rank + 1) * epr)
    weights = weave_moe.transform_moe_weights(
        w13_all[local].contiguous(),
        w2_all[local].contiguous(),
        precision_mode="bf16",
        weight_format="auto",
        activation="swiglu",
    )

    buf = weave_moe.allocate_symm_buffer(
        dist.group.WORLD,
        num_experts=E,
        num_max_tokens_per_rank=args.tokens,
        num_topk=K,
        hidden_size=H,
        intermediate_size=I,
        precision_mode="bf16",
        activation="swiglu",
    )

    worst_cos, worst_maxdiff = 1.0, 0.0
    passed = False
    try:
        for step in range(args.steps):
            sgen = torch.Generator(device=dev).manual_seed(args.seed + 1000 * step + rank)
            x = torch.randn((args.tokens, H), generator=sgen, device=dev, dtype=torch.bfloat16) * 0.5
            scores = torch.rand((args.tokens, E), generator=sgen, device=dev)
            tw, ti = torch.topk(scores, K, dim=-1)
            tw = torch.softmax(tw.float(), dim=-1).to(torch.bfloat16)
            ti = ti.to(torch.int32)

            buf.stage_inputs(x, ti, tw)
            ref = _reference(x, w13_all, w2_all, ti.long(), tw)

            for site in range(args.site_count):
                y = torch.empty((args.tokens, H), device=dev, dtype=torch.bfloat16)
                weave_moe.weave_mega_moe(
                    y,
                    weights,
                    sym_buffer=buf,
                    hidden_states=x,
                    topk_idx=ti,
                    topk_weights=tw,
                    activation="swiglu",
                    num_global_tokens=args.tokens * world,
                    site=site,
                )
                torch.cuda.synchronize()
                yf = y.float()
                cos = F.cosine_similarity(yf.flatten(), ref.flatten(), dim=0).item()
                maxdiff = (yf - ref).abs().max().item()
                worst_cos = min(worst_cos, cos)
                worst_maxdiff = max(worst_maxdiff, maxdiff)
                if rank == 0:
                    sel = getattr(buf, "last_selection", None)
                    src = getattr(sel, "source", "n/a") if sel is not None else "n/a"
                    print(
                        f"step {step} site {site}: cos={cos:.6f} max_abs_diff={maxdiff:.4f} " f"selection.source={src}",
                        flush=True,
                    )
            dist.barrier()

        # Every rank must pass, not just rank 0.
        local_ok = torch.tensor([1.0 if worst_cos > 0.99 else 0.0], device=dev)
        dist.all_reduce(local_ok, op=dist.ReduceOp.MIN)
        passed = bool(local_ok.item() > 0.0)
        if rank == 0:
            print(f"\nworst cos={worst_cos:.6f} worst max_abs_diff={worst_maxdiff:.4f}", flush=True)
            print("PASS" if passed else "FAIL", flush=True)
    finally:
        buf.destroy()
        dist.destroy_process_group()

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
