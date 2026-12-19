#!/usr/bin/env python3
"""Verify WEAVE_WARP_SPLIT aliases against explicit NVIDIA dispatch-warp gears."""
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
from weave_moe.mega.workload import MoEWorkload, _cos


def worker(rank: int, port: int, out_path: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    group = dist.group.WORLD
    hw = query_fingerprint(2, rank)
    E, K, H, I = cal.ALL_MODELS["qwen3.5-35b"]
    wl = MoEWorkload(group, hw, E, K, H, I, "fp8xfp4", 256,
                     seed=20261209, raw_on_cpu=True)
    arms = [
        ("default", {}),
        ("alias_auto", {"WEAVE_WARP_SPLIT": "auto"}),
        ("alias_0_8", {"WEAVE_WARP_SPLIT": "0-8"}),
        ("alias_4_4", {"WEAVE_WARP_SPLIT": "4-4"}),
        ("alias_8_0", {"WEAVE_WARP_SPLIT": "8-0"}),
        ("explicit_4", {"WEAVE_DISPATCH_WARPS": "4"}),
        ("explicit_8", {"WEAVE_DISPATCH_WARPS": "8"}),
    ]
    log = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    gated = cal._accuracy_gate_arms(wl, "blackwell", group, arms, 0.985, log)
    if len(gated) != len(arms):
        raise RuntimeError(f"alias accuracy gate failed: retained={[n for n, _ in gated]}")
    wl.set_inputs(256, "uniform")
    outputs = {}
    for name, env in gated:
        wl.launch(env)
        torch.cuda.synchronize()
        outputs[name] = wl.y.clone()
    pairs = {}
    for alias, explicit in (("alias_auto", "default"), ("alias_0_8", "explicit_4"),
                            ("alias_4_4", "explicit_4"), ("alias_8_0", "explicit_8")):
        value = _cos(outputs[alias], outputs[explicit])
        t = torch.tensor([value], dtype=torch.float64, device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group)
        pairs[f"{alias}_vs_{explicit}"] = float(t.item())
    log(f"WARP_SPLIT_COS {json.dumps(pairs, sort_keys=True)}")
    if min(pairs.values()) <= 0.998:
        raise RuntimeError(f"WARP_SPLIT alias mismatch: {pairs}")
    dist.barrier(group=group)
    if rank == 0:
        Path(out_path).write_text(json.dumps({
            "hw_id": hw.hw_id, "model": "qwen3.5-35b", "S": 256,
            "accuracy_gate_cos": 0.985, "pair_cos": pairs,
        }, indent=2) + "\n", encoding="utf-8")
    dist.destroy_process_group()


def main() -> None:
    port = cal.free_tcp_port()
    out = os.environ.get("WARP_SPLIT_OUT", str(REPO.parent / "warp_split_probe.json"))
    mp.spawn(worker, args=(port, out), nprocs=2)


if __name__ == "__main__":
    main()
