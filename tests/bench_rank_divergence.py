#!/usr/bin/env python3
"""What actually happens when one rank picks a different variant?  (GOAL verification 4)

Runs ONE arm per process invocation on a real EP group (B300 EP4):

  * `agree`   - every rank launches the same variant (control);
  * `bm`      - rank 0 uses a different GEMM block-M tuple than ranks 1..N-1;
  * `scatter` - rank 0 uses `WEAVE_SCATTER_OWNER=comm_only` + `WEAVE_SCATTER_STAGING=smem`
                while the others keep the epilogue-owned register path.

Each arm compares the kernel output against an FP32 reference of the same rows and reports
`ok` / `wrong_result` / `hang` / `error`.  A daemon watchdog turns a stuck collective into a
bounded `hang` verdict instead of an infinite wait, and the caller additionally wraps the
whole invocation in `timeout`.

Usage (one process per arm, never several arms in one process):
  python tests/bench_rank_divergence.py --arm bm --num-processes 4 \
      --model qwen3.8-2.4t --op-profile profiles/op_q38_ep4.json --s 4096 \
      --timeout-s 180 --out-dir div_out
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

REPO = Path(os.environ.get("WEAVE_REPO_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))


def _watchdog(seconds: float, tag: str, out_file: Path | None = None,
              hang_payload: dict | None = None):
    def run():
        time.sleep(seconds)
        if out_file is not None and hang_payload is not None and not out_file.exists():
            try:
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_text(json.dumps(hang_payload, indent=1) + "\n", encoding="utf-8")
            except OSError:
                pass
        print(f"WATCHDOG_TIMEOUT {tag} after {seconds}s", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def worker(local_rank: int, args) -> None:
    import torch
    import torch.distributed as dist
    from weave_moe.utils.dist import init_dist
    rank, world, group = init_dist(local_rank, args.num_processes)
    from weave_moe.mega import config as cfgmod
    from weave_moe.mega import costmodel as cm
    from weave_moe.mega import fingerprint as fp
    from weave_moe.mega import workload as wlmod

    out_dir = Path(args.out_dir)
    out_file = out_dir / f"{args.arm}_rank{rank}.json"
    hw = fp.query_fingerprint(world)
    e, k, h, i = fp.resolve_model_preset(args.model)
    mma = fp.default_mma_type(hw.family)
    prof = cm.load_op_profile(args.op_profile)
    names = [v.name for v in prof.variants]
    if args.variant_a not in names or args.variant_b not in names:
        raise SystemExit(f"[divergence] variants must come from {names}")

    def cfg_of(name):
        v = prof.variant(name)
        return cfgmod.WeaveConfig.from_env({**prof.base_env, **v.env})

    a, b = cfg_of(args.variant_a), cfg_of(args.variant_b)
    if args.arm == "agree":
        cfg = a
    elif args.arm == "bm":
        cfg = a if rank == 0 else b
    elif args.arm == "scatter":
        base = a.to_env_dict()
        if rank == 0:
            base = {**base, "WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "smem"}
        cfg = cfgmod.WeaveConfig.from_env(base)
    else:
        raise SystemExit(f"[divergence] unknown arm {args.arm!r}")

    _watchdog(
        args.timeout_s,
        f"rank{rank}",
        out_file=out_file,
        hang_payload=dict(rank=rank, arm=args.arm, hw_id=hw.hw_id, config=cfg.cache_key(),
                          status="hang", error=f"watchdog timeout after {args.timeout_s}s",
                          cos_vs_ref=0.0, finite=False, wall_s=round(float(args.timeout_s), 3)),
    )

    wl = wlmod.MoEWorkload(group, hw, e, k, h, i, mma,
                           (args.s + world - 1) // world, seed=args.seed)
    wl.set_inputs(args.s, args.routing)
    tokens = int(wl.tokens)
    rows = torch.arange(min(64, tokens), device="cuda")
    ref = wl.reference_rows(rows)

    t0 = time.time()
    status, err, cos, fin = "ok", "", 0.0, False
    try:
        wl.y.zero_()
        wl.launch(config=cfg)
        torch.cuda.synchronize()
        y = wl.y.clone()
        fin = bool(torch.isfinite(y).all())
        cos = wlmod._cos(y[rows], ref)
        if not fin or cos < 0.99:
            status = "wrong_result"
            err = f"non-finite or low cosine (finite={fin}, cos={cos:.6f})"
    except Exception as exc:                    # noqa: BLE001 - recorded as the arm verdict
        status, err = "error", f"{type(exc).__name__}: {str(exc)[:300]}"
    wall = time.time() - t0

    # Gather every rank's verdict WITHOUT another collective on the failure path: a rank
    # that already desynced must not be asked to join a second all_reduce.
    payload = dict(rank=rank, arm=args.arm, hw_id=hw.hw_id, config=cfg.cache_key(),
                   status=status, error=err, cos_vs_ref=round(cos, 6),
                   finite=fin, wall_s=round(wall, 3))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    if rank == 0:
        print("[divergence] " + json.dumps(payload, sort_keys=True), flush=True)
    if status == "error":
        # A kernel timeout/assert leaves the CUDA context poisoned with a sticky
        # error; running CUDASymmetricMemory::~CUDASymmetricMemory() during `del wl`
        # or interpreter teardown throws inside a noexcept destructor (SIGABRT).
        # Exit immediately now that this rank's JSON verdict is written to disk.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    del wl
    dist.destroy_process_group()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=("agree", "bm", "scatter"))
    ap.add_argument("--model", default="qwen3.8-2.4t")
    ap.add_argument("--num-processes", type=int, default=4)
    ap.add_argument("--op-profile", required=True)
    ap.add_argument("--variant-a", default="bm64")
    ap.add_argument("--variant-b", default="bm128")
    ap.add_argument("--s", type=int, default=4096)
    ap.add_argument("--routing", default="uniform")
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--timeout-s", type=float, default=180.0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    if args.s % args.num_processes:
        ap.error("--s must be divisible by --num-processes")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in range(args.num_processes):
        (out_dir / f"{args.arm}_rank{r}.json").unlink(missing_ok=True)
    (out_dir / f"{args.arm}_summary.json").unlink(missing_ok=True)

    import torch.multiprocessing as mp
    spawn_error = ""
    watchdog_hit = False
    try:
        mp.spawn(worker, args=(args,), nprocs=args.num_processes)
    except mp.ProcessExitedException as exc:
        if getattr(exc, "exit_code", None) == 3:
            watchdog_hit = True
        else:
            spawn_error = f"{type(exc).__name__}: {exc}"

    ranks = []
    for r in range(args.num_processes):
        p = out_dir / f"{args.arm}_rank{r}.json"
        if p.exists():
            ranks.append(json.loads(p.read_text(encoding="utf-8")))
        elif watchdog_hit:
            rec = dict(rank=r, arm=args.arm, hw_id="", config="", status="hang",
                       error=f"watchdog timeout after {args.timeout_s}s",
                       cos_vs_ref=0.0, finite=False, wall_s=round(float(args.timeout_s), 3))
            p.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
            ranks.append(rec)

    statuses = [r.get("status", "unknown") for r in ranks]
    if len(ranks) != args.num_processes:
        verdict = "incomplete"
    elif "hang" in statuses:
        verdict = "hang"
    elif "error" in statuses:
        verdict = "error"
    elif "wrong_result" in statuses:
        verdict = "wrong_result"
    elif all(s == "ok" for s in statuses):
        verdict = "ok"
    else:
        verdict = "incomplete"

    summary = dict(
        schema="weave_rank_divergence/v1",
        arm=args.arm, model=args.model, ep=args.num_processes,
        s=args.s, routing=args.routing,
        hw_id=next((r.get("hw_id", "") for r in ranks if r.get("hw_id")), ""),
        verdict=verdict,
        min_cos_vs_ref=(min(r["cos_vs_ref"] for r in ranks) if ranks else 0.0),
        max_wall_s=(max(r["wall_s"] for r in ranks) if ranks else 0.0),
        spawn_error=spawn_error,
        ranks=ranks,
    )
    (out_dir / f"{args.arm}_summary.json").write_text(
        json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print("[divergence-summary] " + json.dumps({
        k: summary[k] for k in ("arm", "ep", "hw_id", "verdict", "min_cos_vs_ref", "max_wall_s", "spawn_error")
    }, sort_keys=True), flush=True)

    if spawn_error or len(ranks) != args.num_processes:
        return 1
    if args.arm == "agree" and verdict != "ok":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
