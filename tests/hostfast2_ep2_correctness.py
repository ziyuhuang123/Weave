#!/usr/bin/env python3
"""EP2 single-layer correctness: real fp8xfp4 MegaMoE kernel on 2 GPUs.

Drives the public weave_mega_moe entry over a fixed deterministic sequence of
token counts with a synthetic cost-model profile (so the quiet-step fast path is
active), and dumps each rank's per-step output sha256 + Selection key. Run under
the OLD (integration) and NEW (hostfast2) wheels on the same 2 cards; the dumps
must be bit-identical (same kernel, same selection -> same output).

Usage: python hostfast2_ep2_correctness.py --out <json> [--steps 48]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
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
MAX_TOKENS = 2048
SEED = 20261205


def worker(local_rank, args):
    from weave_moe.utils.dist import init_dist
    rank, world, group = init_dist(local_rank, 2)
    import weave_moe
    from weave_moe.mega import config as cfgmod, costmodel as cm, fingerprint as fp
    from weave_moe.mega import selector as selmod, workload as wlmod
    from weave_moe.mega import weave_mega_moe

    hw = fp.query_fingerprint(world)
    # Synthetic profile matching this EP2 hardware so a cost-model plan loads and
    # the quiet-step fast path is exercised (identical profile in both arms).
    variants = [
        cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "64:16:128"},
                   64, t0_us=4.0, tau_us=10.0, gamma_us=0.05),
        cm.Variant("bm96", {"WEAVE_GEMM1_CONFIG": "96:16", "WEAVE_GEMM2_CONFIG": "96:8"},
                   96, t0_us=4.0, tau_us=12.0, gamma_us=0.05),
    ]
    prof = cm.OpProfile(hw.hw_id, {"E": E, "K": K, "H": H, "I": I, "shared": 0,
                                   "mma_type": "fp8xfp4", "ep": world}, {}, variants)
    # Stable profile path shared by both arms and both ranks (rank 0 writes, then barrier).
    ppath = Path(args.out).resolve().parent / "hf2_corr_profile.json"
    if rank == 0:
        cm.save_json(prof.to_dict(), ppath)
    dist.barrier(group=group)
    env = cfgmod.capture_startup_env({})
    env = cfgmod.StartupEnv(manual_keys=env.manual_keys, manual_config=env.manual_config,
                            costmodel_enabled=True, costmodel_file=str(ppath), costmodel_dir=None,
                            costmodel_lag=1, costmodel_sync=False)
    selmod._SELECTOR = selmod.RuntimeSelector(startup_env=env, hw_querier=lambda ep, device=None: hw)

    wl = wlmod.MoEWorkload(group, hw, E, K, H, I, "fp8xfp4", MAX_TOKENS, seed=SEED)
    # Token-count sequence (global), varied to cross extract/recompute/quiet boundaries.
    seq = [512, 1024, 2048, 1024, 512, 256, 1024, 2048, 4096, 1024]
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
    out = {"rank": rank, "world": world, "hw_id": hw.hw_id,
           "weave_file": str(weave_moe.__file__),
           "has_fast": hasattr(weave_moe._C, "weave_hostfast_step"),
           "steps": steps}
    Path(args.out + f".rank{rank}").write_text(json.dumps(out), encoding="utf-8")
    if rank == 0:
        print(f"CORR_DUMPED {len(steps)} steps has_fast={out['has_fast']}", flush=True)
    dist.barrier(group=group)
    dist.destroy_process_group()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=48)
    args = ap.parse_args(argv)
    mp.spawn(worker, args=(args,), nprocs=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
