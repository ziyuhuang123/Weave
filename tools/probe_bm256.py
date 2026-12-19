#!/usr/bin/env python3
"""Two-rank correctness and same-workload BM240/BM256 A/B for B300 v2_inference."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import calibrate_twostage_measured as cal
from weave_moe.mega.fingerprint import query_fingerprint
from weave_moe.mega.workload import MoEWorkload, Timer, _cos


def worker(rank: int, port: int, out_path: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    group = dist.group.WORLD
    hw = query_fingerprint(2, rank)
    E, K, H, I = cal.ALL_MODELS["qwen3.8-2.4t"]
    wl = MoEWorkload(group, hw, E, K, H, I, "fp8xfp4", 16384,
                     seed=20261209, raw_on_cpu=True)
    timer = Timer(wl, "graph", iters=0, rounds=4)
    arms = [
        ("bm240", {"WEAVE_GEMM1_CONFIG": "240:40:128", "WEAVE_GEMM2_CONFIG": "240:40:128"}),
        ("bm256", {"WEAVE_GEMM1_CONFIG": "256:32:128", "WEAVE_GEMM2_CONFIG": "256:8:128"}),
    ]
    log = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    gated = cal._accuracy_gate_arms(wl, "blackwell", group, arms, 0.985, log)
    if len(gated) != 2:
        raise RuntimeError(f"BM256 accuracy gate failed: retained={[n for n, _ in gated]}")
    wl.set_inputs(4096, "zipf:1.4")
    outputs = {}
    for name, env in gated:
        wl.launch(env)
        torch.cuda.synchronize()
        outputs[name] = wl.y.clone()
    pair_cos = _cos(outputs["bm240"], outputs["bm256"])
    cos_t = torch.tensor([pair_cos], dtype=torch.float64, device="cuda")
    dist.all_reduce(cos_t, op=dist.ReduceOp.MIN, group=group)
    pair_cos = float(cos_t.item())
    log(f"BM256_PAIR_COS {pair_cos:.9f}")
    if pair_cos <= 0.998:
        raise RuntimeError(f"BM240/BM256 output mismatch: cos={pair_cos}")
    rows = []
    for S in (4096, 8192, 16384):
        for rt in ("uniform", "zipf:1.4"):
            cell = cal._measure_arms_on_cell(
                wl, timer, "blackwell", gated, S, rt, 20261209, "", "qwen3.8-2.4t", 2)
            row = {"S": S, "rt": rt, "us": cell["us"]}
            rows.append(row)
            log(f"BM256_AB {json.dumps(row, sort_keys=True)}")
    dist.barrier(group=group)
    if rank == 0:
        Path(out_path).write_text(json.dumps({
            "hw_id": hw.hw_id,
            "model": "qwen3.8-2.4t",
            "accuracy_gate_cos": 0.985,
            "pair_cos_bm240_bm256": pair_cos,
            "arms_passed": [n for n, _ in gated],
            "rounds": 4,
            "cells": rows,
        }, indent=2) + "\n", encoding="utf-8")
    dist.destroy_process_group()


def main() -> None:
    port = cal.free_tcp_port()
    out = os.environ.get("BM256_OUT", str(REPO.parent / "bm256_ab.json"))
    mp.spawn(worker, args=(port, out), nprocs=2)


if __name__ == "__main__":
    main()
