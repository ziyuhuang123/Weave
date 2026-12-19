"""Framework-integration example: drive Weave through its stable public facade.

This mirrors how an inference framework (for example SGLang) wires Weave in as a
fused-MoE backend, using only the stable top-level API:

    supports_moe_config      -> capability gate before allocating anything
    allocate_symm_buffer     -> one symmetric buffer per EP group, reused across layers
    transform_moe_weights    -> once at load time, per layer
    weave_mega_moe           -> per forward step

It also shows the two serving paths:

* **Prefill** — a normal eager forward with a fresh routing every step. The cost
  model selects a configuration per step from the live routing.
* **Decode** — CUDA-graph capture per batch-size bucket, then replay. Capture
  pins one configuration per ``(buffer, site)`` and issues zero collectives;
  replay adapts inside the graph via the on-device CTA-0 policy.

Targets NVIDIA SM100 / SM103 in ``bf16``. Run (4 GPUs)::

    torchrun --nproc_per_node=4 examples/framework_integration.py

See docs/SGLANG_INTEGRATION.md for the full backend contract.
"""

from __future__ import annotations

import argparse

import torch
import torch.distributed as dist

import weave_moe


class WeaveMoEBackend:
    """The thin adapter a framework keeps; everything else is Weave's public API."""

    def __init__(
        self, group, *, num_experts, top_k, hidden_size, intermediate_size, max_tokens_per_rank, precision_mode="bf16"
    ):
        report = weave_moe.supports_moe_config(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            ep_size=dist.get_world_size(group),
            precision_mode=precision_mode,
        )
        if not report.supported:
            raise RuntimeError(f"Weave cannot serve this config: {report.reason}")
        self.report = report
        self.precision = report.canonical_precision
        self.buf = weave_moe.allocate_symm_buffer(
            group,
            num_experts=num_experts,
            num_max_tokens_per_rank=max_tokens_per_rank,
            num_topk=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            precision_mode=self.precision,
            activation="swiglu",
        )
        self.layers: dict[int, object] = {}

    def load_layer(self, site: int, w13_local, w2_local):
        """Called once at model load; the transformed weights are reused every step."""
        self.layers[site] = weave_moe.transform_moe_weights(
            w13_local,
            w2_local,
            precision_mode=self.precision,
            weight_format="auto",
            activation="swiglu",
        )

    def forward(self, site, x, topk_idx, topk_weights, *, num_global_tokens, tokens_uniform=True):
        self.buf.stage_inputs(x, topk_idx, topk_weights)
        y = torch.empty_like(x)
        weave_moe.weave_mega_moe(
            y,
            self.layers[site],
            sym_buffer=self.buf,
            hidden_states=x,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            activation="swiglu",
            num_global_tokens=num_global_tokens,
            tokens_uniform=tokens_uniform,
            site=site,
        )
        return y

    def close(self):
        self.buf.destroy()


def _routing(x, num_experts, top_k, gen):
    scores = torch.rand((x.shape[0], num_experts), generator=gen, device=x.device)
    tw, ti = torch.topk(scores, top_k, dim=-1)
    return ti.to(torch.int32), torch.softmax(tw.float(), dim=-1).to(x.dtype)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--num-experts", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--intermediate", type=int, default=512)
    ap.add_argument("--tokens", type=int, default=64, help="prefill tokens per rank")
    ap.add_argument("--decode-bs", type=int, default=8, help="decode batch-size bucket to capture")
    ap.add_argument("--replays", type=int, default=3)
    args = ap.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    dev = torch.device("cuda")

    major, minor = torch.cuda.get_device_capability(rank)
    if (major, minor) not in ((10, 0), (10, 3)):
        if rank == 0:
            print(f"This example targets SM100/SM103 bf16; this device is sm_{major}{minor}.")
        dist.destroy_process_group()
        return 2

    E, K, H, I = args.num_experts, args.top_k, args.hidden, args.intermediate
    if E % world:
        raise SystemExit(f"--num-experts ({E}) must be divisible by world size ({world})")
    epr = E // world

    backend = WeaveMoEBackend(
        dist.group.WORLD,
        num_experts=E,
        top_k=K,
        hidden_size=H,
        intermediate_size=I,
        max_tokens_per_rank=max(args.tokens, args.decode_bs),
    )
    if rank == 0:
        print(f"capability: {backend.report}", flush=True)

    gen = torch.Generator(device=dev).manual_seed(0)
    w13_all = torch.randn((E, 2 * I, H), generator=gen, device=dev, dtype=torch.bfloat16) * 0.05
    w2_all = torch.randn((E, H, I), generator=gen, device=dev, dtype=torch.bfloat16) * 0.05
    lo, hi = rank * epr, (rank + 1) * epr
    for site in range(2):
        backend.load_layer(site, w13_all[lo:hi].contiguous(), w2_all[lo:hi].contiguous())

    finite = True
    try:
        # --- Prefill: eager, fresh routing each step, cost model selects per step.
        for step in range(3):
            sgen = torch.Generator(device=dev).manual_seed(100 + step + rank)
            x = torch.randn((args.tokens, H), generator=sgen, device=dev, dtype=torch.bfloat16) * 0.5
            ti, tw = _routing(x, E, K, sgen)
            y = backend.forward(0, x, ti, tw, num_global_tokens=args.tokens * world)
            torch.cuda.synchronize()
            finite &= bool(torch.isfinite(y).all())
            if rank == 0:
                sel = getattr(backend.buf, "last_selection", None)
                print(
                    f"prefill step {step}: source={getattr(sel, 'source', 'n/a')} "
                    f"variant={getattr(sel, 'variant', 'n/a')}",
                    flush=True,
                )
            dist.barrier()

        # --- Decode: capture one graph for a fixed batch-size bucket, then replay.
        bs = args.decode_bs
        x = torch.randn((bs, H), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5
        ti, tw = _routing(x, E, K, gen)
        backend.buf.stage_inputs(x, ti, tw)
        y = torch.empty_like(x)

        # Warm up on a side stream before capture (JIT compile must not happen inside capture).
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                weave_moe.weave_mega_moe(
                    y,
                    backend.layers[1],
                    sym_buffer=backend.buf,
                    hidden_states=x,
                    topk_idx=ti,
                    topk_weights=tw,
                    activation="swiglu",
                    num_global_tokens=bs * world,
                    site=1,
                )
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        dist.barrier()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            weave_moe.weave_mega_moe(
                y,
                backend.layers[1],
                sym_buffer=backend.buf,
                hidden_states=x,
                topk_idx=ti,
                topk_weights=tw,
                activation="swiglu",
                num_global_tokens=bs * world,
                site=1,
            )
        if rank == 0:
            sel = getattr(backend.buf, "last_selection", None)
            print(f"decode capture: source={getattr(sel, 'source', 'n/a')}", flush=True)

        for r in range(args.replays):
            # New routing for the same bucket: write into the staged tensors in place.
            sgen = torch.Generator(device=dev).manual_seed(500 + r + rank)
            ti_new, tw_new = _routing(x, E, K, sgen)
            ti.copy_(ti_new)
            tw.copy_(tw_new)
            graph.replay()
            torch.cuda.synchronize()
            finite &= bool(torch.isfinite(y).all())
            if rank == 0:
                print(f"decode replay {r}: finite={bool(torch.isfinite(y).all())}", flush=True)
            dist.barrier()
    finally:
        backend.close()
        dist.destroy_process_group()

    if rank == 0:
        print("PASS" if finite else "FAIL", flush=True)
    return 0 if finite else 1


if __name__ == "__main__":
    raise SystemExit(main())
