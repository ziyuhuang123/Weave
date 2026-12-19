#!/usr/bin/env python3
"""B300 EP4 end-to-end gate for GOAL_CORRECTNESS.

Two models x S in {1024, 16384} x {uniform, concentrated}.  Each cell reports
`cos` against a BF16 SwiGLU reference built from the *dequantized* operands
(same convention as the rest of the repo: quantization error is not kernel
error) and the pure kernel time from `bench_kineto`.

The driver alternates two source trees (pre-fix / post-fix) on the *same* GPUs,
so the latency comparison is paired per round; the gate uses the median of the
per-round fixed/base ratios, not a pooled median across rounds.

    # single arm (used by the driver, or standalone)
    python tests/test_corr_ep4_ab.py --arm fixed --out /tmp/fixed.json

    # paired A/B driver (run inside the GPU lock)
    python tests/test_corr_ep4_ab.py --ab --base-dir /path/to/weave_base \
        --fixed-dir /path/to/weave --rounds 3 --out /tmp/ep4_ab.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

MODELS = {
    "qwen3.5-35b": dict(experts=256, topk=8, hidden=2048, intermediate=512),
    "minimax-m3": dict(experts=128, topk=4, hidden=6144, intermediate=3072),
}
SEQLENS = (1024, 16384)
ROUTINGS = ("uniform", "concentrated")


# ---------------------------------------------------------------------------
# Worker: one process per arm, all cells measured inside it.
# ---------------------------------------------------------------------------
def _worker(local_rank: int, num_ranks: int, args):
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import weave_moe
    from weave_moe.testing import bench_kineto
    from weave_moe.utils import per_token_cast_to_fp4, per_token_cast_to_fp8
    from weave_moe.utils.math import cast_back_from_fp4, cast_back_from_fp8
    from weave_moe.utils.dist import init_dist

    rank_idx, world, group = init_dist(local_rank, num_ranks)
    barrier = lambda: dist.barrier(group)

    def reference(x_dq, l1_dq, l2_dq, topk_idx, topk_w):
        s, h = x_dq.shape
        out = torch.zeros((s, h), device="cuda", dtype=torch.float32)
        flat_e = topk_idx.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e[order]
        counts = torch.bincount(sorted_e, minlength=l1_dq.shape[0]).tolist()
        start = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            sel = order[start:start + cnt]
            start += cnt
            tok = sel // topk_idx.shape[1]
            kid = sel % topk_idx.shape[1]
            h1 = x_dq[tok] @ l1_dq[e].float().t()
            gate, up = h1.chunk(2, dim=-1)
            y_e = (F.silu(gate) * up) @ l2_dq[e].float().t()
            out.index_add_(0, tok, y_e * topk_w[tok, kid].unsqueeze(-1))
        return out

    results = []
    for model, spec in MODELS.items():
        E, K = spec["experts"], spec["topk"]
        H, I = spec["hidden"], spec["intermediate"]
        el = E // num_ranks
        lo, hi = rank_idx * el, (rank_idx + 1) * el

        # Quantize every expert once; keep the dequantized copy for the reference
        # and the packed copy of the local experts for the kernel.
        torch.manual_seed(1234)
        l1_dq = torch.empty((E, 2 * I, H), dtype=torch.bfloat16, device="cuda")
        l2_dq = torch.empty((E, H, I), dtype=torch.bfloat16, device="cuda")
        l1_w, l1_sf, l2_w, l2_sf = [], [], [], []
        for e in range(E):
            raw1 = torch.randn((2 * I, H), dtype=torch.bfloat16, device="cuda") * 0.04
            raw2 = torch.randn((H, I), dtype=torch.bfloat16, device="cuda") * 0.04
            w1, s1 = per_token_cast_to_fp4(raw1, use_ue8m0=True, gran_k=32)
            w2, s2 = per_token_cast_to_fp4(raw2, use_ue8m0=True, gran_k=32)
            l1_dq[e] = cast_back_from_fp4(w1, s1, gran_k=32).to(torch.bfloat16)
            l2_dq[e] = cast_back_from_fp4(w2, s2, gran_k=32).to(torch.bfloat16)
            if lo <= e < hi:
                l1_w.append(w1); l1_sf.append(s1)
                l2_w.append(w2); l2_sf.append(s2)
            del raw1, raw2, w1, s1, w2, s2
        l1_local = (torch.stack(l1_w), weave_moe.transform_sf_into_required_layout(
            torch.stack(l1_sf), 2 * I, H, (1, 32), el))
        l2_local = (torch.stack(l2_w), weave_moe.transform_sf_into_required_layout(
            torch.stack(l2_sf), H, I, (1, 32), el))
        del l1_w, l1_sf, l2_w, l2_sf
        l1_t, l2_t = weave_moe.transform_weights_for_mega_moe(l1_local, l2_local)
        del l1_local, l2_local
        torch.cuda.empty_cache()

        for S in SEQLENS:
            for routing in ROUTINGS:
                torch.manual_seed(4321 + rank_idx)
                x_bf16 = torch.randn((S, H), dtype=torch.bfloat16, device="cuda") * 0.5
                x_fp8, x_sf = per_token_cast_to_fp8(x_bf16, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
                x_dq = cast_back_from_fp8(x_fp8, x_sf, gran_k=32, use_packed_ue8m0=True)
                if routing == "uniform":
                    scores = torch.rand((S, E), device="cuda")
                    topk_idx = scores.topk(K, dim=-1).indices.to(torch.int64).contiguous()
                else:
                    topk_idx = torch.arange(K, device="cuda", dtype=torch.int64).unsqueeze(0).expand(S, -1).contiguous()
                topk_w = torch.full((S, K), 1.0 / K, device="cuda", dtype=torch.float32)

                buf = weave_moe.SymmBuffer(group, E, S, K, H, I, num_shared_experts=0,
                                           mma_type="fp8xfp4", activation="swiglu")
                y = torch.empty((S, H), dtype=torch.bfloat16, device="cuda")
                try:
                    buf.x[:S].copy_(x_fp8)
                    buf.x_sf[:S].copy_(x_sf)
                    buf.topk_idx[:S].copy_(topk_idx)
                    buf.topk_weights[:S].copy_(topk_w)

                    def run():
                        weave_moe.fp8_fp4_mega_moe(y, l1_t, l2_t, buf, activation_clamp=10.0)

                    for _ in range(10):
                        run()
                    torch.cuda.synchronize()
                    barrier()

                    t_s = bench_kineto(run, "mega_moe", num_tests=args.iters,
                                       suppress_kineto_output=True, barrier=barrier)
                    us = float(t_s) * 1e6
                    us_t = torch.tensor([us], device="cuda", dtype=torch.float64)
                    dist.all_reduce(us_t, op=dist.ReduceOp.MAX, group=group)

                    y.zero_()
                    run()
                    torch.cuda.synchronize()
                    ref = reference(x_dq, l1_dq, l2_dq, topk_idx, topk_w)
                    cos = F.cosine_similarity(y.float().flatten(), ref.flatten(), dim=0).item()
                    cos_t = torch.tensor([cos], device="cuda", dtype=torch.float32)
                    dist.all_reduce(cos_t, op=dist.ReduceOp.MIN, group=group)
                    del ref

                    rec = dict(model=model, seqlen=S, routing=routing, arm=args.arm,
                               cos=float(cos_t.item()), us=float(us_t.item()))
                    results.append(rec)
                    if rank_idx == 0:
                        print("[AB] " + json.dumps(rec), flush=True)
                    barrier()
                finally:
                    buf.destroy()
                    del y
                    torch.cuda.empty_cache()
        del l1_dq, l2_dq, l1_t, l2_t
        torch.cuda.empty_cache()

    if rank_idx == 0 and args.out:
        Path(args.out).write_text(json.dumps(results, indent=1), encoding="utf-8")
    barrier()
    dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def _run_arm(python: str, tree: Path, arm: str, out: Path, port: int, args) -> list[dict]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tree) + os.pathsep + env.get("PYTHONPATH", "")
    env["MASTER_PORT"] = str(port)
    env.setdefault("WEAVE_COSTMODEL", "0")
    jit_dir = out.parent / f"jit_cache_{arm}"
    jit_dir.mkdir(parents=True, exist_ok=True)
    env["WEAVE_JIT_CACHE_DIR"] = str(jit_dir)
    env["DG_JIT_CACHE_DIR"] = str(jit_dir)
    cmd = [python, str(tree / "tests" / "test_corr_ep4_ab.py"),
           "--arm", arm, "--out", str(out), "--num-processes", str(args.num_processes),
           "--iters", str(args.iters)]
    print(f"[driver] {arm} tree={tree} port={port} jit_cache={jit_dir}", flush=True)
    r = subprocess.run(cmd, cwd=str(tree), env=env, timeout=args.arm_timeout)
    if r.returncode != 0:
        raise SystemExit(f"arm {arm} failed rc={r.returncode}")
    return json.loads(out.read_text(encoding="utf-8"))


def _ab(args) -> int:
    base, fixed = Path(args.base_dir), Path(args.fixed_dir)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    rounds: list[dict[tuple, dict[str, dict]]] = []
    for rnd in range(args.rounds):
        cell: dict[tuple, dict[str, dict]] = {}
        # Alternate which arm goes first so a monotonic drift cannot bias one arm.
        order = (("base", base), ("fixed", fixed)) if rnd % 2 == 0 else (("fixed", fixed), ("base", base))
        for arm, tree in order:
            out = Path(args.out).with_name(f"ab_{arm}_r{rnd}.json")
            recs = _run_arm(sys.executable, tree, arm, out, 29700 + rnd * 8 + (0 if arm == "base" else 4), args)
            for rec in recs:
                cell.setdefault((rec["model"], rec["seqlen"], rec["routing"]), {})[arm] = rec
        rounds.append(cell)

    summary, ok = [], True
    keys = sorted({k for cell in rounds for k in cell})
    for key in keys:
        ratios, b_us, f_us, b_cos, f_cos = [], [], [], [], []
        for cell in rounds:
            pair = cell.get(key, {})
            if "base" not in pair or "fixed" not in pair:
                continue
            b, f = pair["base"], pair["fixed"]
            b_us.append(b["us"]); f_us.append(f["us"])
            b_cos.append(b["cos"]); f_cos.append(f["cos"])
            ratios.append(f["us"] / b["us"])
        med_ratio = statistics.median(ratios)
        cf = min(f_cos)
        passed = cf > 0.99 and med_ratio <= 1.02
        ok = ok and passed
        summary.append(dict(model=key[0], seqlen=key[1], routing=key[2],
                            base_us=statistics.median(b_us), fixed_us=statistics.median(f_us),
                            per_round_ratio=ratios, median_ratio=med_ratio,
                            delta_pct=(med_ratio - 1.0) * 100.0,
                            base_min_cos=min(b_cos), fixed_min_cos=cf, pass_=passed))
    Path(args.out).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for s in summary:
        print("[AB-SUMMARY] " + json.dumps(s), flush=True)
    print(f"[AB] overall {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ab", action="store_true")
    p.add_argument("--arm", default="fixed")
    p.add_argument("--base-dir", default="")
    p.add_argument("--fixed-dir", default="")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--num-processes", type=int, default=4)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--arm-timeout", type=int, default=3600)
    p.add_argument("--out", default="")
    args = p.parse_args()

    if args.ab:
        return _ab(args)

    os.environ.setdefault("WEAVE_AUTOTUNE", "0")
    import torch
    torch.multiprocessing.spawn(_worker, args=(args.num_processes, args), nprocs=args.num_processes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
