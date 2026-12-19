#!/usr/bin/env python3
"""hostmerge multi-rank / single-rank correctness via the public weave_mega_moe entry.

Parameterized descendant of hostfast2_ep2_correctness.py: same deterministic
token sequence and synthetic cost-model profile (identical bytes in every arm),
but --mma selects fp8xfp4 (SymmBuffer, v2 inference base), fp4xfp4 (SymmBuffer,
weave NVFP4 v1 base) or fp8xfp8 (SM90SymmBuffer, Hopper only), and --world
selects EP1 or EP2. Inputs come from MoEWorkload (torch.randn activations,
weights and routing scores, fixed seed). Dumps each rank's per-step output
sha256 + Selection key; run under the baseline and merged packages on the same
cards and compare the dumps (must be bit-identical).

Usage: python hostmerge_ep2_correctness.py --out <prefix> [--steps 48]
                                          [--mma fp8xfp4] [--world 2]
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


def worker(local_rank, args):
    from weave_moe.utils.dist import init_dist
    rank, world, group = init_dist(local_rank, args.world)
    import weave_moe
    from weave_moe.mega import config as cfgmod, costmodel as cm, fingerprint as fp
    from weave_moe.mega import selector as selmod, workload as wlmod
    from weave_moe.mega import weave_mega_moe

    max_tokens = 2048 * args.world
    hw = fp.query_fingerprint(world)
    variants = [
        cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "64:16:128"},
                   64, t0_us=4.0, tau_us=10.0, gamma_us=0.05),
        cm.Variant("bm96", {"WEAVE_GEMM1_CONFIG": "96:16", "WEAVE_GEMM2_CONFIG": "96:8"},
                   96, t0_us=4.0, tau_us=12.0, gamma_us=0.05),
    ]
    prof = cm.OpProfile(hw.hw_id, {"E": E, "K": K, "H": H, "I": I, "shared": 0,
                                   "mma_type": args.mma, "ep": world}, {}, variants)
    ppath = Path(args.out).resolve().parent / f"hm_corr_profile_{args.mma}_w{args.world}.json"
    if rank == 0:
        cm.save_json(prof.to_dict(), ppath)
    dist.barrier(group=group)
    # The synthetic bm64/bm96 variants carry fp8xfp4-legal GEMM tiles (bk=128).
    # NVFP4 v1 requires block_k % 256 == 0 at launch, so for fp4xfp4 (and fp8xfp8,
    # whose SM90 heuristic has its own tile envelope) select via compiled_default
    # instead -- the same default-knob launch bench_hostpath.py verified bitwise.
    use_cm = args.mma == "fp8xfp4"
    env = cfgmod.capture_startup_env({})
    env = cfgmod.StartupEnv(manual_keys=env.manual_keys, manual_config=env.manual_config,
                            costmodel_enabled=use_cm,
                            costmodel_file=str(ppath) if use_cm else None, costmodel_dir=None,
                            costmodel_lag=1, costmodel_sync=False)
    selmod._SELECTOR = selmod.RuntimeSelector(startup_env=env, hw_querier=lambda ep, device=None: hw)

    wl = wlmod.MoEWorkload(group, hw, E, K, H, I, args.mma, max_tokens, seed=SEED)
    if rank == 0:
        print(f"CAPACITY mma={args.mma} world={world} requested={max_tokens} "
              f"actual={wl.max_tokens}", flush=True)
    seq = [s for s in [512, 1024, 2048, 1024, 512, 256, 1024, 2048, 4096, 1024]
           if s // world <= wl.max_tokens]
    steps = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for it in range(args.steps):
            s_global = seq[it % len(seq)]
            wl.set_inputs(s_global, routing="uniform")
            weave_mega_moe(wl.y, wl.l1, wl.l2, wl.buffer, site=0,
                           num_global_tokens=s_global, activation_clamp=wl.clamp, fast_math=True)
            torch.cuda.synchronize()
            sel = wl.buffer.last_selection
            yb = wl.y.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            steps.append({"it": it, "s": s_global,
                          "sha": hashlib.sha256(yb).hexdigest(),
                          "sel": [sel.config.cache_key(), sel.source, sel.variant, sel.profile_path]})
    out = {"rank": rank, "world": world, "mma": args.mma, "hw_id": hw.hw_id,
           "weave_file": str(weave_moe.__file__),
           "has_fast": hasattr(weave_moe._C, "weave_hostfast_step"),
           "steps": steps}
    Path(args.out + f".rank{rank}").write_text(json.dumps(out), encoding="utf-8")
    if rank == 0:
        print(f"CORR_DUMPED {len(steps)} steps mma={args.mma} world={world} "
              f"has_fast={out['has_fast']}", flush=True)
    dist.barrier(group=group)
    dist.destroy_process_group()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--mma", default="fp8xfp4", choices=["fp8xfp4", "fp4xfp4", "fp8xfp8"])
    ap.add_argument("--world", type=int, default=2, choices=[1, 2, 4])
    args = ap.parse_args(argv)
    mp.spawn(worker, args=(args,), nprocs=args.world)
    return 0


if __name__ == "__main__":
    sys.exit(main())
