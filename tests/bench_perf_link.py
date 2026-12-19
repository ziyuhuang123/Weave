#!/usr/bin/env python3
"""NVFP4 per-row link benchmark and A/B harness for ``WEAVE_PULL_EARLY_WEIGHT``.

Routing modes (kept separate on purpose, so calibration never sees a holdout routing):
  synth      exactly `a` active local experts x `r` *received* rows each, built as a
             synthetic grid (calibration-legal, never the holdout generator)
  zipf:x     natural Zipf routing from weave_moe.mega.workload.make_routing (holdout)

Timing: pipelined eager launches with an L2 flush before each slot, slowest rank per
window, median over iters; variants are compared in palindromic (A B B A) order over
`--rounds` rounds so drift cancels.  Inputs are real random data, never constants.

Examples:
  # per-row slope A/B for C1 (WEAVE_PULL_EARLY_WEIGHT=0 vs 1), 2 cards
  python tests/bench_perf_link.py --num-processes 2 --model qwen35_35b \
      --active-experts 64 --rows 128,256,512 --bm 128 \
      --envs "WEAVE_PULL_EARLY_WEIGHT=0;WEAVE_PULL_EARLY_WEIGHT=1" --out c1_35b.json
  # holdout validation, baseline vs C1
  python tests/bench_perf_link.py --num-processes 4 --model qwen35_35b \
      --routing zipf:0.7,zipf:1.2,zipf:2.0 --seqlens 2048,6144,12288 \
      --envs "WEAVE_PULL_EARLY_WEIGHT=0;WEAVE_PULL_EARLY_WEIGHT=1" --out holdout.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

MODELS = {
    "minimax_m3": dict(experts=128, topk=4, hidden=6144, intermediate=3072),
    "qwen38max": dict(experts=512, topk=10, hidden=8192, intermediate=2048),
    "dskv4_flash": dict(experts=256, topk=6, hidden=4096, intermediate=2048),
    "qwen35_35b": dict(experts=256, topk=8, hidden=2048, intermediate=512),
    "qwen35_122b": dict(experts=256, topk=8, hidden=3072, intermediate=1024),
    "qwen35_397b": dict(experts=512, topk=10, hidden=4096, intermediate=1024),
}


def parse_envs(spec: str) -> list[dict[str, str]]:
    """'A=1,B=2;A=0' -> [{'A':'1','B':'2'}, {'A':'0'}]"""
    out = []
    for arm in spec.split(";"):
        env = {}
        for kv in arm.split(","):
            if not kv.strip():
                continue
            k, v = kv.split("=", 1)
            env[k.strip()] = v.strip()
        out.append(env)
    return out


def synth_routing(num_tokens: int, num_topk: int, num_experts: int, world: int,
                  active: int, rows: int, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`active` local experts per rank, `rows` received rows each (rows % world == 0).

    Slot idx = t*K + j is mapped to (expert e = idx % active, rank d = (idx//active) % world),
    so every (source rank, destination expert) pair contributes rows/world rows and every
    token's K slots land on distinct experts when active >= K.
    """
    epr = num_experts // world
    assert active <= epr and rows % world == 0
    assert num_tokens * num_topk == active * rows, (num_tokens, num_topk, active, rows)
    idx = torch.arange(num_tokens * num_topk, dtype=torch.int64)
    e = idx % active
    d = (idx // active) % world
    topk_idx = (d * epr + e).view(num_tokens, num_topk)
    g = torch.Generator(device="cpu").manual_seed(1234 + rank)
    topk_w = torch.softmax(torch.randn((num_tokens, num_topk), generator=g, device="cpu"), dim=-1)
    return topk_idx.contiguous(), topk_w.float().contiguous()


def quantize_weights(bf16: torch.Tensor, keep_dq: bool):
    """Per-expert NVFP4 quantization; optionally keep the FP32 dequant for a reference."""
    from weave_moe.utils import cast_back_from_fp4
    from test_nvfp4_mega_moe import _cast_to_nvfp4, _unpack_sf

    num_groups, n, k = bf16.shape
    w = torch.empty((num_groups, n, k // 2), device="cuda", dtype=torch.int8)
    w_sf = torch.empty((num_groups, n, k // 64), device="cuda", dtype=torch.int32)
    dq = torch.empty((num_groups, n, k), device="cuda", dtype=torch.float) if keep_dq else None
    for i in range(num_groups):
        w[i], w_sf[i] = _cast_to_nvfp4(bf16[i], pack_sf=True)
        if keep_dq:
            dq[i] = cast_back_from_fp4(w[i], _unpack_sf(w_sf[i]).view(n, k // 16), gran_k=16)
    w_sf = w_sf.transpose(-1, -2).contiguous().transpose(-1, -2)
    return (w, w_sf), dq


class Cell:
    """One (routing, size) measurement cell."""

    def __init__(self, label: str, num_tokens: int, topk_idx: torch.Tensor, topk_w: torch.Tensor,
                 rows_per_expert: float, active_experts: int):
        self.label = label
        self.num_tokens = num_tokens
        self.topk_idx = topk_idx
        self.topk_w = topk_w
        self.rows_per_expert = rows_per_expert
        self.active_experts = active_experts
        self.received_rows = num_tokens * topk_idx.size(1)


class Runner:
    def __init__(self, args, rank: int, world: int, group):
        import weave_moe
        from weave_moe.utils import cast_back_from_fp4
        from test_nvfp4_mega_moe import _cast_to_nvfp4, _unpack_sf

        self._weave = weave_moe
        self.args, self.rank, self.world, self.group = args, rank, world, group
        spec = MODELS[args.model]
        self.E, self.K = spec["experts"], spec["topk"]
        self.H, self.I = spec["hidden"], spec["intermediate"]
        self.epr = self.E // world
        torch.manual_seed(args.seed + rank)
        self.buffer = weave_moe.get_symm_buffer_for_mega_moe(
            group, self.E, args.max_tokens, self.K, self.H, self.I,
            num_shared_experts=0, mma_type="fp4xfp4")
        keep = args.check
        l1_bf16 = 0.1 * torch.randn((self.epr, self.I * 2, self.H), dtype=torch.bfloat16, device="cuda")
        l2_bf16 = 0.1 * torch.randn((self.epr, self.H, self.I), dtype=torch.bfloat16, device="cuda")
        self.l1, self.l1_dq = quantize_weights(l1_bf16, keep)
        self.l2, self.l2_dq = quantize_weights(l2_bf16, keep)
        del l1_bf16, l2_bf16
        self.l1_t, self.l2_t = weave_moe.transform_weights_for_mega_moe(self.l1, self.l2)
        self.x = torch.randn((args.max_tokens, self.H), dtype=torch.bfloat16, device="cuda")
        self.x_packed, self.x_sf = _cast_to_nvfp4(self.x, pack_sf=True)
        self.x_dq = cast_back_from_fp4(
            self.x_packed, _unpack_sf(self.x_sf).view(args.max_tokens, self.H // 16), gran_k=16) if keep else None
        self.y = torch.empty((args.max_tokens, self.H), dtype=torch.bfloat16, device="cuda")
        self.stats = torch.zeros((self.epr,), dtype=torch.int, device="cuda")
        l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size
        self.flush = torch.empty(int(2 * max(l2_bytes, 64 << 20) // 4), dtype=torch.int32, device="cuda")
        self.failed: set[tuple] = set()

    def load_cell(self, cell: Cell):
        n = cell.num_tokens
        self.buffer.x[:n].copy_(self.x_packed[:n].view(torch.uint8))
        self.buffer.x_sf[:n].copy_(self.x_sf[:n])
        self.buffer.topk_idx[:n].copy_(cell.topk_idx)
        self.buffer.topk_weights[:n].copy_(cell.topk_w)
        self.y_view = self.y[:n]
        self.cell_key = cell.label

    def launch(self, env: dict | None = None):
        self._weave.fp4_fp4_mega_moe(
            y=self.y_view, l1_weights=self.l1_t, l2_weights=self.l2_t, sym_buffer=self.buffer,
            cumulative_local_expert_recv_stats=self.stats,
            activation_clamp=10.0, fast_math=True, routed_scaling_factor=1.0,
            config=env if env is not None else {})

    def slot(self, env: dict, iters: int) -> float:
        # Pipelined eager launches (no CUDA graph: capture deadlocked across ranks here).
        # One barrier aligns the ranks, then iters launches are enqueued back-to-back so
        # host launch gaps are hidden; the cross-rank kernel barriers pair them up.
        key = (self.cell_key, tuple(sorted(env.items())))
        if key in self.failed:
            return float("nan")
        try:
            # Phase 1: compile-only on every rank (builds the cubin, never launches), then
            # agree via all_reduce. A compile failure on one rank must not strand the other
            # in the kernel's cross-rank barrier, so no kernel runs until all ranks compiled.
            os.environ["WEAVE_JIT_COMPILE_ONLY"] = "1"
            ok = 1
            try:
                self.launch(env)
            except Exception:
                ok = 0
            finally:
                os.environ.pop("WEAVE_JIT_COMPILE_ONLY", None)
            flag = torch.tensor([ok], dtype=torch.int32, device="cuda")
            dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.group)
            if flag.item() == 0:
                raise RuntimeError("arm failed to compile on at least one rank")
            # Phase 2: real warmup + timed launches (all ranks share the same cubin now).
            self.launch(env)
            torch.cuda.synchronize()
            dist.barrier(group=self.group)
            self.flush.zero_()
            ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
            for i in range(iters):
                ev[i][0].record()
                self.launch(env)
                ev[i][1].record()
            torch.cuda.synchronize()
            return statistics.median(a.elapsed_time(b) * 1e3 for a, b in ev)
        except Exception as exc:
            self.failed.add(key)
            if self.rank == 0:
                print(json.dumps({"arm_failed": env, "error": str(exc)[:300]}), flush=True)
            return float("nan")

    def iters_for(self, env: dict) -> int:
        if self.args.iters:
            return self.args.iters
        t = self.slot(env, 1)
        t = all_reduce_scalar(t, "max", self.group)
        if not (t == t) or t <= 0:  # NaN from a failed arm
            return 5
        return int(min(20, max(5, 20000.0 / max(t, 1.0))))

    def compare(self, envs: list[dict], rounds: int) -> list[float]:
        iters = self.iters_for(envs[0])
        slots = []
        for _ in range(rounds):
            for order in (list(range(len(envs))), list(reversed(range(len(envs))))):
                for i in order:
                    slots.append((i, self.slot(envs[i], iters)))
        t = torch.tensor([v for _, v in slots], dtype=torch.float64, device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.group)
        vals = t.tolist()
        return [statistics.median(v for (j, _), v in zip(slots, vals) if j == i) for i in range(len(envs))]

    def reference(self, cell: Cell):
        from test_nvfp4_mega_moe import _reference_expert_ffn

        n = cell.num_tokens
        counts = torch.zeros(self.world, dtype=torch.long, device="cuda")
        counts[self.rank] = n
        dist.all_reduce(counts, group=self.group)
        counts = counts.tolist()
        offsets = [0]
        for c in counts:
            offsets.append(offsets[-1] + c)

        def gather(t):
            pad = max(counts)
            padded = torch.zeros((pad,) + tuple(t.shape[1:]), dtype=t.dtype, device="cuda")
            padded[:t.size(0)] = t
            outs = [torch.empty_like(padded) for _ in range(self.world)]
            dist.all_gather(outs, padded, group=self.group)
            return torch.cat([o[:counts[i]] for i, o in enumerate(outs)], dim=0)

        g_x = gather(self.x_dq[:n])
        g_idx = gather(cell.topk_idx)
        g_w = gather(cell.topk_w)
        partials = torch.zeros((offsets[-1], self.K, self.H), dtype=torch.float, device="cuda")
        ones2 = torch.ones(2, device="cuda")
        for le in range(self.epr):
            ge = self.rank * self.epr + le
            t, k = (g_idx == ge).nonzero(as_tuple=True)
            if t.numel() == 0:
                continue
            partial, _ = _reference_expert_ffn(
                g_x[t], self.l1_dq[le], self.l2_dq[le], g_w[t, k],
                self.I, 10.0, ones2, ones2[0], use_l2_input_scale=False)
            partials[t, k] = partial.float()
        dist.all_reduce(partials, group=self.group)
        return partials[offsets[self.rank]:offsets[self.rank] + n].sum(dim=1).bfloat16()


def all_reduce_scalar(value: float, op: str, group) -> float:
    t = torch.tensor([float(value)], dtype=torch.float64, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX if op == "max" else dist.ReduceOp.MIN, group=group)
    return float(t.item())


def build_cells(args, rank: int, world: int) -> list[Cell]:
    spec = MODELS[args.model]
    E, K = spec["experts"], spec["topk"]
    epr = E // world
    active = args.active_experts or epr
    cells = []
    if args.rows:
        for r in [int(x) for x in args.rows.split(",")]:
            n = active * r // K
            assert active * r % K == 0 and n <= args.max_tokens, (active, r, K, n)
            idx, w = synth_routing(n, K, E, world, active, r, rank)
            cells.append(Cell(f"synth_a{active}_r{r}", n, idx.cuda(), w.cuda(), r, active))
    for kind in (args.routing.split(",") if args.routing else []):
        from weave_moe.mega.workload import make_routing
        for s in [int(x) for x in args.seqlens.split(",")]:
            g_idx, g_w = make_routing(kind, s * world, E, K, world, seed=args.seed)
            lo, hi = rank * s, (rank + 1) * s
            idx, w = g_idx[lo:hi].cuda(), g_w[lo:hi].cuda()
            recv = torch.bincount(idx.flatten(), minlength=E)[rank * epr:(rank + 1) * epr]
            cells.append(Cell(f"{kind}_S{s}", s, idx, w,
                              float(recv.float().mean().item()), int((recv > 0).sum().item())))
    return cells


def worker(rank: int, world: int, args, envs: list[dict]):
    import weave_moe
    from weave_moe.testing import calc_diff
    from weave_moe.utils.dist import init_dist

    rank_idx, num_ranks, group = init_dist(rank, world)
    weave_moe.set_pdl(False)
    runner = Runner(args, rank_idx, num_ranks, group)
    cells = build_cells(args, rank_idx, num_ranks)
    results = []
    for cell in cells:
        runner.load_cell(cell)
        times = runner.compare(envs, args.rounds)
        rec = dict(cell=cell.label, num_tokens=cell.num_tokens,
                   received_rows=cell.received_rows, rows_per_expert=cell.rows_per_expert,
                   active_experts=cell.active_experts,
                   arms=[{k: v for k, v in e.items()} for e in envs], us=times)
        if args.check:
            ref = runner.reference(cell)
            runner.launch(envs[-1])
            torch.cuda.synchronize()
            got = runner.y_view.clone()
            cos = torch.nn.functional.cosine_similarity(
                got.float().flatten(), ref.float().flatten(), dim=0, eps=1e-30).item()
            rec["cos"] = cos
            rec["diff"] = float(calc_diff(got, ref))
        if rank_idx == 0:
            print(json.dumps(rec), flush=True)
        results.append(rec)
        dist.barrier(group=group)
    if args.out and rank_idx == 0:
        Path(args.out).write_text(json.dumps(dict(
            model=args.model, world=num_ranks, seed=args.seed,
            hidden=runner.H, intermediate=runner.I, experts=runner.E, topk=runner.K,
            rounds=args.rounds, cells=results), indent=1) + "\n", encoding="utf-8")
    dist.barrier(group=group)
    runner.buffer.destroy()
    dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-processes", type=int, default=2)
    ap.add_argument("--model", default="qwen35_35b", choices=tuple(MODELS))
    ap.add_argument("--active-experts", type=int, default=0, help="synth: active local experts (0 = all)")
    ap.add_argument("--rows", default="", help="synth: comma list of received rows per expert")
    ap.add_argument("--routing", default="", help="natural kinds, e.g. zipf:0.7,zipf:1.2")
    ap.add_argument("--seqlens", default="2048", help="natural: per-rank token counts")
    ap.add_argument("--max-tokens", type=int, default=0, help="buffer capacity (0 = auto)")
    ap.add_argument("--envs", default="", help="semicolon-separated config arms, e.g. 'WEAVE_PULL_EARLY_WEIGHT=0;WEAVE_PULL_EARLY_WEIGHT=1'")
    ap.add_argument("--bm", type=int, default=0, help="pin BLOCK_M (WEAVE_BLOCK_M_L1/L2) for every arm")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--check", action="store_true", help="also compute cos/diff vs an FP32 reference")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    spec = MODELS[args.model]
    if args.max_tokens == 0:
        cands = []
        if args.rows:
            a = args.active_experts or spec["experts"] // args.num_processes
            cands += [a * int(r) // spec["topk"] for r in args.rows.split(",")]
        if args.routing:
            cands += [int(s) for s in args.seqlens.split(",")]
        args.max_tokens = max(cands) if cands else 2048

    envs = parse_envs(args.envs) if args.envs else [{}]
    if args.bm:
        for e in envs:
            e.setdefault("WEAVE_BLOCK_M_L1", str(args.bm))
            e.setdefault("WEAVE_BLOCK_M_L2", str(args.bm))

    torch.multiprocessing.spawn(worker, args=(args.num_processes, args, envs), nprocs=args.num_processes)


if __name__ == "__main__":
    main()
