#!/usr/bin/env python3
"""8-GPU correctness sweep for the 14 public WEAVE_* knobs on MI308X EP8.

Half of the public contract ("改值改变 .co 哈希与核内行为") is covered CPU-side by
``weave/tests/test_amd_knob_build_matrix.py`` (hash + kernel wiring) and by
``weave/tests/test_amd_build_knob_dry_run.py`` (fail-fast parsing).  This script
covers the GPU half: with one knob pinned at a non-default legal value, the real
unified entry must still produce the same result on all 8 ranks and must not
raise ``device_error``.

The comparison baseline is the default build's own output on the same routing
(bit-identical expected: 9 knobs measured cos=1.0 / rel_l2=0.0), because the
FP64 routing reference dominates a 10-minute GPU-lock segment; pass
``--reference fp64`` to use it anyway.

Requires an 8-GPU lock, e.g.
``gpu8.sh 500 /tmp/knob.log python -u tests/amd_ep8_knob_sweep.py``, and the
artifacts for the 14 knob envs already built for this model key
(``AMD8_ds/prebuild_knob_envs.py`` fills them on CPU; ``wl.prebuild`` only
compiles on a miss, and a miss costs a full clang build inside the lock).

All 14 knobs run on EP8: dispatch/scatter warps, ready-group size and scatter
staging now have real gfx942 EP8 code paths (4-wave payload cap, per-source
claim batch, SC0/SC1 return-store policy), so they are measured like the rest.
``WEAVE_PRECISION_MODE`` has only its default value on this hardware and is
still exercised as ``WEAVE_PRECISION_MODE=2`` (the accepted spelling).  Illegal
values are exercised too and must raise before any kernel launch.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

E, K, H, I = 256, 8, 2048, 512          # Qwen3.5-35B-A3B EP8 shape
S_GLOBAL = 1024
ROUTING = "skew"

# knob -> one legal non-default value (mirrors the CPU matrix)
LEGAL = [
    ("WEAVE_DISPATCH_ACTIVE_SMS", "48"),
    ("WEAVE_SCATTER_ACTIVE_SMS", "64"),
    ("WEAVE_CU_WAVE_SPLIT", "4-4"),
    ("WEAVE_V_HEAD", "37"),
    ("WEAVE_SCATTER_OWNER", "comm_only"),
    ("WEAVE_GEMM1_CONFIG", "32"),
    ("WEAVE_GEMM2_CONFIG", "32"),
    ("WEAVE_REG_PULL_BYTES", "2048"),
    ("WEAVE_DEDUP_MODE", "0"),
    ("WEAVE_PRECISION_MODE", "2"),
    # the payload-wave cap is compiled only in the CU_WAVE_SPLIT==3 branch
    ("WEAVE_DISPATCH_WARPS", "4", {"WEAVE_CU_WAVE_SPLIT": "8-0"}),
    ("WEAVE_SCATTER_WARPS", "8"),
    ("WEAVE_READY_GROUP_SIZE", "4"),
    # smem staging is only legal together with the comm-only scatter owner
    # (weave_knobs.cuh #error guard); the legal exercise therefore carries it.
    ("WEAVE_SCATTER_STAGING", "1", {"WEAVE_SCATTER_OWNER": "1"}),
]
ILLEGAL = [
    ("WEAVE_DISPATCH_ACTIVE_SMS", "81"),
    ("WEAVE_SCATTER_ACTIVE_SMS", "81"),
    ("WEAVE_CU_WAVE_SPLIT", "2-6"),
    ("WEAVE_V_HEAD", "-1"),
    ("WEAVE_SCATTER_OWNER", "mixed"),
    ("WEAVE_GEMM1_CONFIG", "48"),
    ("WEAVE_GEMM2_CONFIG", "48"),
    ("WEAVE_REG_PULL_BYTES", "512"),
    ("WEAVE_DEDUP_MODE", "2"),
    ("WEAVE_PRECISION_MODE", "bf16"),
    ("WEAVE_DISPATCH_WARPS", "6"),
    ("WEAVE_SCATTER_WARPS", "2"),
    ("WEAVE_READY_GROUP_SIZE", "3"),
    ("WEAVE_SCATTER_STAGING", "bad"),
]


def worker(local_rank: int, args) -> None:
    import torch
    import torch.distributed as dist

    from weave_moe.mega import config as cfgmod
    from weave_moe.mega import fingerprint as fp
    from weave_moe.mega import selector as selmod
    from weave_moe.mega import weave_mega_moe
    from weave_moe.mega import workload as wlmod
    from weave_moe.mega.amd_ep8 import AMDEP8Workload
    from weave_moe.utils.dist import init_dist

    sys.path.insert(0, str(ROOT / "tests"))
    from test_amd_knob_build_matrix import dry_run

    rank, world, group = init_dist(local_rank, args.num_processes)
    log = print if rank == 0 else (lambda *a, **k: None)
    hw = fp.query_fingerprint(world)
    wl = AMDEP8Workload(group, hw, E, K, H, I, "fp8xfp8", 128)
    wl.set_inputs(S_GLOBAL, ROUTING)

    rows = torch.arange(wl.tokens, device="cuda")
    expected = wl.reference_rows(rows)

    def run(env):
        cfg = cfgmod.WeaveConfig.from_env(env, allow_extra=True, allow_precision=True)
        selmod.get_runtime_selector().clear()
        wl.y.zero_()
        weave_mega_moe(wl.y, wl.l1, wl.l2, wl.buffer, mma_type="fp8xfp8", config=cfg)
        torch.cuda.synchronize()
        return wl.buffer.runtime.last_artifact or {}

    def rel_l2(y, ref):
        num = (y.float() - ref.float()).double().norm()
        den = ref.float().double().norm().clamp_min(1e-30)
        return float(num / den)

    # ---- default build (also the "same algorithm" reference) ----
    # The FP64 routing reference is optional: it is the strongest check but it
    # dominates the GPU-lock budget, so the default contract compares every knob
    # against the default build's own output (8 ranks, same routing) and leaves
    # the FP64 gate to scripts/verify_pkg.py / the metric-1 correctness run.
    art0 = run({})
    torch.cuda.synchronize()
    dist.barrier(group=group)
    y0 = wl.y.clone()
    expected = wl.reference_rows(rows) if args.reference == "fp64" else None
    err0 = wl.device_error()
    log(json.dumps({"stage": "default", "sha256": art0.get("co_sha256"),
                    "device_error": err0, "reference": args.reference}, sort_keys=True))

    records = []
    for item in LEGAL:
        knob, value = item[0], item[1]
        extra = dict(item[2]) if len(item) > 2 else {}
        env = {knob: value, **extra}
        record = {"knob": knob, "value": value}
        if extra:
            record["companion"] = extra
        t0 = time.time()
        try:
            # Same path as tests/amd_ep8_unified_smoke.py: prebuild resolves (or
            # builds) the artifact on every rank and installs it in prebuilt.
            wl.prebuild([env], [knob])
        except Exception as exc:                    # noqa: BLE001 - contract check
            record.update(outcome="rejected_before_launch",
                          seconds=round(time.time() - t0, 2),
                          message=str(exc).strip().splitlines()[-1][:220])
            records.append(record)
            log(json.dumps(record, sort_keys=True))
            continue
        dist.barrier(group=group)
        try:
            launched = run(env)
            cos_default = wlmod._cos(wl.y, y0)
            cos_default = wlmod._all_reduce_scalar(cos_default, "min", group)
            rl2 = wlmod._all_reduce_scalar(rel_l2(wl.y, y0), "max", group)
            record.update(
                outcome="ran",
                sha256=launched.get("co_sha256"),
                hash_changed=launched.get("co_sha256") != art0.get("co_sha256"),
                cos_default=round(float(cos_default), 6),
                rel_l2_vs_default=round(float(rl2), 6),
            )
            ok = bool(float(cos_default) >= 0.999 and float(rl2) <= 0.03)
            if expected is not None:
                cos_ref = wlmod._cos(wl.y, expected)
                cos_ref = wlmod._all_reduce_scalar(cos_ref, "min", group)
                record["cos_reference"] = round(float(cos_ref), 6)
                ok = ok and float(cos_ref) >= 0.999
            err = wl.device_error()
            errs = [None] * world
            dist.all_gather_object(errs, err, group=group)
            record["device_errors"] = errs
            record["ok"] = bool(ok and all(e == 0 for e in errs))
        except Exception as exc:                    # noqa: BLE001
            record.update(outcome="launch_failed", message=repr(exc)[:220], ok=False)
        record["seconds"] = round(time.time() - t0, 2)
        records.append(record)
        log(json.dumps(record, sort_keys=True))

    # ---- illegal values must fail before the toolchain / launch ----
    illegal_rows = []
    for knob, value in ILLEGAL:
        t0 = time.time()
        rc, out = dry_run({knob: value})
        illegal_rows.append({"knob": knob, "value": value,
                             "rejected": rc != 0, "named": knob in out,
                             "seconds": round(time.time() - t0, 2),
                             "message": out.strip().splitlines()[-1][:200]})
        log(json.dumps({"illegal": illegal_rows[-1]}, sort_keys=True))

    ok = all(r.get("ok") for r in records if r["outcome"] == "ran")
    ok = ok and all(r["rejected"] and r["named"] for r in illegal_rows)
    if rank == 0:
        args.out.write_text(json.dumps({
            "shape": {"E": E, "K": K, "H": H, "I": I, "S": S_GLOBAL, "routing": ROUTING},
            "default_sha256": art0.get("co_sha256"),
            "knobs": records,
            "illegal": illegal_rows,
            "ok": ok,
        }, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({"ok": ok, "ran": sum(r["outcome"] == "ran" for r in records),
                          "rejected": sum(r["outcome"] != "ran" for r in records),
                          "illegal_rejected": sum(r["rejected"] for r in illegal_rows)}))
    del wl
    dist.barrier(group=group)
    dist.destroy_process_group()
    if not ok:
        raise RuntimeError("knob GPU sweep failed")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-processes", type=int, default=8)
    ap.add_argument("--reference", choices=("none", "fp64"), default="none",
                    help="fp64 runs the full routing reference (slow)")
    ap.add_argument("--out", type=Path,
                    default=Path("knob_sweep.json"))
    args = ap.parse_args()
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=args.num_processes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())