#!/usr/bin/env python3
"""hostmerge SymmBufferV2 (fp4xfp4, v2_sgl/upstream base) correctness.

Drives the SERVING path: weave_moe.allocate_symm_buffer(kernel_base="v2",
precision_mode="fp4xfp4") -> quantize_nvfp4(randn weights) ->
transform_moe_weights -> stage_inputs(randn activations + randn-score topk
routing) -> weave_moe.weave_mega_moe. Dumps per-step output sha256 for
cross-arm bit-identity, plus CUDA-graph capture/replay bit-identity within
each arm and >=5 deliberate bad-input cases.

Usage: python hostmerge_v2_correctness.py --out <prefix> [--steps 24] [--world 2]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy  # noqa: F401
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
_REPO = Path(__file__).resolve().parents[1]
try:
    import weave_moe as _probe  # noqa: F401
    _installed = True
except ImportError:
    _installed = False
if not _installed or any((_REPO / "weave_moe").glob("_C*.so")):
    sys.path.insert(0, str(_REPO))

E, K, H, I = 256, 8, 2048, 512
SEED = 20261205


def sha_t(t):
    b = t.detach().cpu().contiguous()
    if b.dtype in (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2):
        b = b.view(torch.uint8)
    return hashlib.sha256(b.numpy().tobytes()).hexdigest()


def worker(local_rank, args):
    from weave_moe.utils.dist import init_dist
    rank, world, group = init_dist(local_rank, args.world)
    import weave_moe
    from weave_moe import ops as wops

    cap = 2048 * args.world
    buf = weave_moe.allocate_symm_buffer(
        group, num_experts=E, num_max_tokens_per_rank=cap, num_topk=K,
        hidden_size=H, intermediate_size=I, precision_mode="fp4xfp4",
        activation="silu", kernel_base="v2")
    cap = int(buf.num_max_tokens_per_rank)
    if rank == 0:
        print(f"V2_CAPACITY world={world} requested={2048 * args.world} actual={cap}", flush=True)
    epr = E // world
    g = torch.Generator(device="cuda").manual_seed(SEED + 7919 * rank)
    w13 = 0.1 * torch.randn((epr, 2 * I, H), dtype=torch.bfloat16, device="cuda", generator=g)
    w2 = 0.1 * torch.randn((epr, H, I), dtype=torch.bfloat16, device="cuda", generator=g)
    q13, s13, q2, s2 = [], [], [], []
    for e in range(epr):
        a, b = weave_moe.quantize_nvfp4(w13[e], pack_sf=True)
        q13.append(a); s13.append(b)
        a, b = weave_moe.quantize_nvfp4(w2[e], pack_sf=True)
        q2.append(a); s2.append(b)
    q13 = torch.stack(q13); s13 = torch.stack(s13)
    q2 = torch.stack(q2); s2 = torch.stack(s2)
    del w13, w2
    # Fixed positive alphas (identical constants in every arm); the randn data
    # goes through the real quantization + serving weight transform.
    g1 = torch.full((epr,), 0.7, dtype=torch.float32, device="cuda")
    g2 = torch.full((epr,), 0.3, dtype=torch.float32, device="cuda")
    inv1 = torch.full((epr,), 2.0, dtype=torch.float32, device="cuda")
    inv2 = torch.full((epr,), 4.0, dtype=torch.float32, device="cuda")
    tw = weave_moe.transform_moe_weights(
        q13, q2, w13_scale=s13, w2_scale=s2, sym_buffer=buf,
        g1_alphas=g1, g2_alphas=g2,
        w13_input_scale_quant=inv1, w2_input_scale_quant=inv2)

    def call(y, s_global):
        return weave_moe.weave_mega_moe(
            y, tw.l1_weights, tw.l2_weights, buf, mma_type="fp4xfp4",
            activation="swiglu", fast_math=True,
            l1_alphas=tw.l1_alphas, l2_alphas=tw.l2_alphas, a2_scales=tw.a2_scales,
            site=0, num_global_tokens=s_global)

    seq = [s for s in [512, 1024, 2048, 1024, 512, 256, 1024, 2048, 4096, 1024]
           if s // world <= cap]
    steps = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for it in range(args.steps):
            s_global = seq[it % len(seq)]
            tokens = s_global // world
            gs = torch.Generator(device="cuda").manual_seed(SEED + 104729 * it)
            x = torch.randn((tokens, H), dtype=torch.bfloat16, device="cuda", generator=gs)
            scores = torch.randn((tokens, E), dtype=torch.float32, device="cuda", generator=gs)
            w_, i_ = torch.topk(scores, K, dim=-1, largest=True, sorted=False)
            w_ = w_.softmax(dim=-1)
            buf.stage_inputs(x, i_.contiguous(), w_.contiguous())
            y = torch.empty((tokens, H), dtype=torch.bfloat16, device="cuda")
            call(y, s_global)
            torch.cuda.synchronize()
            inner = getattr(buf, "_inner", buf)
            sel = getattr(inner, "last_selection", None) or getattr(buf, "last_selection", None)
            steps.append({"it": it, "s": s_global, "sha": sha_t(y),
                          "sel": None if sel is None else [sel.config.cache_key(), sel.source]})

        # ---- CUDA graph: capture the launch on pre-staged inputs, replay, compare ----
        tokens = 512 // world if world > 1 else 512
        s_global = tokens * world
        gs = torch.Generator(device="cuda").manual_seed(SEED + 7)
        x = torch.randn((tokens, H), dtype=torch.bfloat16, device="cuda", generator=gs)
        scores = torch.randn((tokens, E), dtype=torch.float32, device="cuda", generator=gs)
        w_, i_ = torch.topk(scores, K, dim=-1, largest=True, sorted=False)
        w_ = w_.softmax(dim=-1)
        buf.stage_inputs(x, i_.contiguous(), w_.contiguous())
        y = torch.empty((tokens, H), dtype=torch.bfloat16, device="cuda")
        call(y, s_global)
        torch.cuda.synchronize()
        y_want = y.clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                call(y, s_global)
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call(y, s_global)
        y.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        graph_bitwise = bool(torch.equal(y, y_want))
        graph_sha = sha_t(y)

        # ---- deliberate bad inputs (>=5), after the caches are warm ----
        cases = []

        def expect_raise(name, fn):
            try:
                fn()
                torch.cuda.synchronize()
                cases.append({"case": name, "raised": False})
            except Exception as ex:
                cases.append({"case": name, "raised": True,
                              "type": type(ex).__name__, "msg": str(ex)[:160]})

        # Cases through the MEGA entry with the inner SymmBufferV2: these hit the
        # library's own rejection paths (_weave_dispatch / v2 validation). The ops
        # wrapper folds routed_scaling_factor into topk_weights and ignores the
        # num_global_tokens hint on the v2 path, so those are not errors there.
        import weave_moe.mega as mega
        inner = getattr(buf, "_inner", buf)

        def mcall(**kw):
            base = dict(mma_type="fp4xfp4", activation="swiglu", fast_math=True,
                        l1_alphas=tw.l1_alphas, l2_alphas=tw.l2_alphas,
                        a2_scales=tw.a2_scales, site=0)
            base.update(kw)
            return mega.weave_mega_moe(y, tw.l1_weights, tw.l2_weights, inner, **base)

        expect_raise("v2m_routed_scaling_2", lambda: mcall(routed_scaling_factor=2.0))
        expect_raise("v2m_x_bf16_present", lambda: mcall(x_bf16=x))
        expect_raise("v2m_config_knobs", lambda: mcall(
            config={"WEAVE_GEMM1_CONFIG": "64:16:128"}))
        expect_raise("v2m_mma_conflict", lambda: mcall(mma_type="fp8xfp8"))
        expect_raise("v2m_global_num_tokens_over_cap", lambda: mcall(
            global_num_tokens=(cap + 1) * world))
        # Cases the ops (serving) wrapper itself rejects.
        expect_raise("v2ops_x_bf16_present", lambda: weave_moe.weave_mega_moe(
            y, tw.l1_weights, tw.l2_weights, buf, mma_type="fp4xfp4",
            l1_alphas=tw.l1_alphas, l2_alphas=tw.l2_alphas, a2_scales=tw.a2_scales,
            x_bf16=x, site=0, num_global_tokens=s_global))
        expect_raise("v2ops_config_knobs", lambda: weave_moe.weave_mega_moe(
            y, tw.l1_weights, tw.l2_weights, buf, mma_type="fp4xfp4",
            l1_alphas=tw.l1_alphas, l2_alphas=tw.l2_alphas, a2_scales=tw.a2_scales,
            config={"WEAVE_GEMM1_CONFIG": "64:16:128"}, site=0, num_global_tokens=s_global))
        expect_raise("v2ops_wrong_mma_type", lambda: weave_moe.weave_mega_moe(
            y, tw.l1_weights, tw.l2_weights, buf, mma_type="fp8xfp8",
            l1_alphas=tw.l1_alphas, l2_alphas=tw.l2_alphas, a2_scales=tw.a2_scales,
            site=0, num_global_tokens=s_global))

    out = {"rank": rank, "world": world, "weave_file": str(weave_moe.__file__),
           "has_fast": hasattr(weave_moe._C, "weave_hostfast_step"),
           "steps": steps, "graph_bitwise": graph_bitwise, "graph_sha": graph_sha,
           "errors": cases}
    Path(args.out + f".rank{rank}").write_text(json.dumps(out), encoding="utf-8")
    if rank == 0:
        print(f"V2_DUMPED {len(steps)} steps world={world} graph_bitwise={graph_bitwise} "
              f"errors_raised={sum(1 for c in cases if c['raised'])}/{len(cases)}", flush=True)
    buf.destroy()
    dist.barrier(group=group)
    dist.destroy_process_group()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--world", type=int, default=2, choices=[1, 2])
    args = ap.parse_args(argv)
    mp.spawn(worker, args=(args,), nprocs=args.world)
    return 0


if __name__ == "__main__":
    sys.exit(main())
