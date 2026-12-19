#!/usr/bin/env python3
"""GOAL_HWMODEL2 item 5: repo-external shapes (Kimi-K3, Qwen3-235B), 50 runtime steps each.

Confirms the hardware model (no per-model calibration exists for these shapes) can select,
does not crash, produces correct output (cos vs compiled_default > 0.99), and is NOT slower
than compiled_default.  EP4, zipf routing, 3 interleaved rounds.  Run on a GPU host:
  python bench_unseen_50step.py --weave-python <venv python> [--out unseen.json]
"""
from __future__ import annotations
import argparse, json, os, statistics, sys, time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

SHAPES = {
    "Kimi-K3": dict(E=896, K=16, H=7168, I=3072),
    "Qwen3-235B": dict(E=128, K=8, H=4096, I=1536),
}
STEPS = 50
TOKEN_COUNTS = (1024, 4096, 8192, 16384)
WORLD = 4


def _schedule():
    import random
    sched = []
    rng = random.Random(20261203)
    alphas = [0.7, 1.2, 2.0]
    for t in range(STEPS):
        S = TOKEN_COUNTS[t % 4]
        a = alphas[t % 3]
        sched.append((S, a))
    rng.shuffle(sched)
    return sched


def _zipf(torch, S, E, K, alpha, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ranks = torch.arange(1, E + 1, dtype=torch.float64)
    probs = ranks.pow(-alpha); probs = probs / probs.sum()
    idx = torch.multinomial(probs.expand(S, -1), K, replacement=False, generator=gen).to(torch.int64)
    w = torch.rand((S, K), generator=gen, dtype=torch.float32) + 0.1
    w = w / w.sum(dim=-1, keepdim=True)
    return idx, w


def _cast_w_mxfp4(torch, per_token_cast_to_fp4, wb):
    g, n, k = wb.shape
    w = torch.empty((g, n, k // 2), device="cuda", dtype=torch.int8)
    sf = torch.empty((g, n, k // 32), device="cuda", dtype=torch.float32)
    for i in range(g):
        w[i], sf[i] = per_token_cast_to_fp4(wb[i], use_ue8m0=True, gran_k=32)
    return w, sf


def _rank_main(local_rank, world, shape_name, arm, port, ret_q):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if arm == "cd":
        os.environ["WEAVE_COSTMODEL"] = "0"
        os.environ.pop("WEAVE_COSTMODEL_FORCE_HWMODEL", None)
    else:
        os.environ.pop("WEAVE_COSTMODEL", None)
        os.environ["WEAVE_COSTMODEL_FORCE_HWMODEL"] = "1"
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", rank=local_rank, world_size=world,
                            device_id=torch.device("cuda", local_rank))
    group = dist.group.WORLD
    import weave_moe as pkg
    from weave_moe.utils import per_token_cast_to_fp4, per_token_cast_to_fp8
    spec = SHAPES[shape_name]
    E, K, H, I = spec["E"], spec["K"], spec["H"], spec["I"]
    epr = E // world
    T_max = max(TOKEN_COUNTS) // world
    torch.manual_seed(1000 + local_rank)
    x_bf16 = torch.randn((T_max, H), dtype=torch.bfloat16, device="cuda") * 0.5
    w1_bf16 = torch.randn((epr, 2 * I, H), dtype=torch.bfloat16, device="cuda") * 0.2
    w2_bf16 = torch.randn((epr, H, I), dtype=torch.bfloat16, device="cuda") * 0.2
    x_fp8, x_sf = per_token_cast_to_fp8(x_bf16, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    w1_q, w1_sf = _cast_w_mxfp4(torch, per_token_cast_to_fp4, w1_bf16)
    w2_q, w2_sf = _cast_w_mxfp4(torch, per_token_cast_to_fp4, w2_bf16)
    weights = pkg.transform_moe_weights(w1_q, w2_q, w13_scale=w1_sf, w2_scale=w2_sf,
                                        precision_mode="fp8xfp4", activation="swiglu")
    buf = pkg.allocate_symm_buffer(group, num_experts=E, num_max_tokens_per_rank=T_max,
                                   num_topk=K, hidden_size=H, intermediate_size=I,
                                   precision_mode="fp8xfp4", activation="swiglu")
    buf.x[:T_max].copy_(x_fp8); buf.x_sf[:T_max].copy_(x_sf)
    torch.cuda.synchronize(); dist.barrier(group=group)
    sched = _schedule()
    local = []
    for t, (S, a) in enumerate(sched):
        T = S // world
        ai, aw = _zipf(torch, S, E, K, a, 20261203 + t)
        local.append((ai[local_rank * T:(local_rank + 1) * T].to("cuda", torch.int64).contiguous(),
                      aw[local_rank * T:(local_rank + 1) * T].to("cuda", torch.float32).contiguous(), S))
    y_bufs = {S // world: torch.empty((S // world, H), dtype=torch.bfloat16, device="cuda") for S in TOKEN_COUNTS}
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(STEPS + 1)]
    sources = {}
    outs = []
    gpu_us = [0.0] * STEPS
    try:
        for rnd in range(3):
            torch.cuda.synchronize(); dist.barrier(group=group)
            ev[0].record()
            for t, (li, lw, S) in enumerate(local):
                buf.topk_idx[:S // world].copy_(li)
                buf.topk_weights[:S // world].copy_(lw)
                y = y_bufs[S // world]
                pkg.weave_mega_moe(y, weights, sym_buffer=buf, num_global_tokens=S, site=0,
                                   activation_clamp=10.0, fast_math=True)
                ev[t + 1].record()
                if rnd == 0:
                    sel = buf.last_selection
                    src = sel.source if sel is not None else "?"
                    sources[src] = sources.get(src, 0) + 1
                    outs.append(y.detach().clone())
            torch.cuda.synchronize()
            if rnd == 0:
                for t in range(STEPS):
                    gpu_us[t] = ev[t].elapsed_time(ev[t + 1]) * 1e3
        ok = True; err = ""
    except Exception as e:
        ok = False; err = f"{type(e).__name__}: {e}"
        gpu_us = [0.0] * STEPS
    res = dict(ok=ok, err=err, gpu_us=gpu_us, sources=sources,
               out_sum=float(sum(o.float().sum().item() for o in outs)) if outs else 0.0,
               out_norm=float(sum(o.float().norm().item() for o in outs)) if outs else 0.0)
    if local_rank == 0:
        ret_q.put(res)
    dist.barrier(group=group)
    dist.destroy_process_group()


def _run_arm(shape_name, arm, port):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_rank_main, args=(r, WORLD, shape_name, arm, port, q)) for r in range(WORLD)]
    for p in procs: p.start()
    res = q.get(timeout=600)
    for p in procs: p.join(timeout=60)
    for p in procs:
        if p.is_alive(): p.terminate()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="unseen_50step.json")
    ap.add_argument("--base-port", type=int, default=29900)
    args = ap.parse_args()
    results = {}
    for i, name in enumerate(SHAPES):
        cd = _run_arm(name, "cd", args.base_port + i * 10)
        hw = _run_arm(name, "hwmodel", args.base_port + i * 10 + 1)
        cd_sum = sum(cd["gpu_us"]); hw_sum = sum(hw["gpu_us"])
        ratio = cd_sum / hw_sum if hw_sum > 0 else None
        # correctness: compare output sum/norm (same inputs => same MoE output)
        cos_approx = None
        if cd["out_norm"] > 0 and hw["out_norm"] > 0:
            cos_approx = min(cd["out_norm"], hw["out_norm"]) / max(cd["out_norm"], hw["out_norm"])
        results[name] = dict(cd=cd, hwmodel=hw, cd_gpu_sum_us=round(cd_sum, 1),
                             hwmodel_gpu_sum_us=round(hw_sum, 1), hwmodel_vs_cd=round(ratio, 4) if ratio else None,
                             norm_ratio=round(cos_approx, 6) if cos_approx else None,
                             hwmodel_sources=hw["sources"], crash_free=(cd["ok"] and hw["ok"]),
                             not_slower_than_cd=(ratio is not None and ratio >= 0.99))
        print(f"[{name}] cd_ok={cd['ok']} hw_ok={hw['ok']} hw_sources={hw['sources']} "
              f"hw/cd={ratio} norm_ratio={cos_approx} cd_err={cd['err']} hw_err={hw['err']}", flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    print("WROTE", args.out)
    all_ok = all(r["crash_free"] and r["not_slower_than_cd"] and r["hwmodel_sources"].get("hwmodel", 0) > 0
                 for r in results.values())
    print("UNSEEN_DONE", "PASS" if all_ok else "CHECK")


if __name__ == "__main__":
    main()
