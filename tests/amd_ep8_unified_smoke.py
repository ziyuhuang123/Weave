#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import torch
import torch.distributed as dist

from weave_moe.mega import config as cfgmod
from weave_moe.mega import fingerprint as fp
from weave_moe.mega import selector as selmod
from weave_moe.mega import workload as wlmod
from weave_moe.mega import weave_mega_moe
from weave_moe.mega.amd_ep8 import AMDEP8Workload
from weave_moe.utils.dist import init_dist


def worker(local_rank: int, args) -> None:
    rank, world, group = init_dist(local_rank, args.num_processes)
    hw = fp.query_fingerprint(world)
    wl = AMDEP8Workload(group, hw, 512, 10, 8192, 2048, "fp8xfp8", 128)
    wl.set_inputs(1024, "uniform")
    variants = [
        ("default", {"WEAVE_ADAPT_BM": "0"}),
        ("bm32", {"WEAVE_ADAPT_BM": "0", "WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "32"}),
    ]
    wl.prebuild([env for _, env in variants], [name for name, _ in variants])
    rows = torch.arange(wl.tokens, device="cuda")
    expected = wl.reference_rows(rows)
    records = []
    for name, env in variants + [("bm32_cache", variants[1][1])]:
        if name == "bm32":
            if rank == 0:
                build_runtime = (Path(__file__).resolve().parents[1] / "weave_moe" / "include" /
                                 "deep_gemm" / "impls" / "amd" / "ep8" / "build_runtime.sh")
                subprocess.run(["bash", str(build_runtime)], check=True)
            dist.barrier(group=group)
        selmod.get_runtime_selector().clear()
        cfg = cfgmod.WeaveConfig.from_env(env, allow_extra=True)
        wl.y.zero_()
        weave_mega_moe(wl.y, wl.l1, wl.l2, wl.buffer, mma_type="fp8xfp8", config=cfg)
        torch.cuda.synchronize()
        launched_art = wl.buffer.runtime.last_artifact or {}
        expected_artifact = wl.artifacts["bm32" if name == "bm32_cache" else name]
        cosine = wlmod._cos(wl.y, expected)
        cosine = wlmod._all_reduce_scalar(cosine, "min", group)
        device_error = wl.device_error()
        errors = [None] * world
        dist.all_gather_object(errors, device_error, group=group)
        record = {
            "name": name,
            "source": "explicit",
            "artifact_co": launched_art.get("co"),
            "artifact_sha256": launched_art.get("co_sha256"),
            "expected_sha256": expected_artifact["co_sha256"],
            "cosine": cosine,
            "device_errors": errors,
        }
        record["ok"] = bool(
            record["artifact_sha256"] == expected_artifact["co_sha256"]
            and cosine > 0.99 and all(error == 0 for error in errors))
        records.append(record)
        if rank == 0:
            print(json.dumps(record, sort_keys=True), flush=True)
    ok = all(record["ok"] for record in records)
    if rank == 0:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"ok": ok, "records": records}, indent=2) + "\n", encoding="utf-8")
    del wl
    dist.destroy_process_group()
    if not ok:
        raise RuntimeError("one or more AMD EP8 unified-entry checks failed")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-processes", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=args.num_processes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
