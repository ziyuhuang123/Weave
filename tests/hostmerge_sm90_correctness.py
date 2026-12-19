#!/usr/bin/env python3
"""hostmerge SM90 (fp8xfp8, SM90SymmBuffer) correctness -- Hopper only (h20).

Multi-step bitwise dump through the public weave_mega_moe entry (MoEWorkload:
torch.randn activations/weights/routing, fixed seed), CUDA-graph capture/replay
bit-identity, and >=5 deliberate bad-input cases on the fp8_mega_moe entry.
Run under the baseline and merged packages on the same cards; compare dumps.

Usage: python hostmerge_sm90_correctness.py --out <prefix> [--steps 48] [--world 2]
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


def sha_t(t):
    b = t.detach().cpu().contiguous()
    if b.dtype in (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2):
        b = b.view(torch.uint8)
    return hashlib.sha256(b.numpy().tobytes()).hexdigest()


def worker(local_rank, args):
    from weave_moe.utils.dist import init_dist
    rank, world, group = init_dist(local_rank, args.world)
    import weave_moe
    from weave_moe import _C
    from weave_moe.mega import config as cfgmod, costmodel as cm, fingerprint as fp
    from weave_moe.mega import selector as selmod, workload as wlmod
    from weave_moe.mega import weave_mega_moe
    import weave_moe.mega as mega

    max_tokens = 2048 * args.world
    hw = fp.query_fingerprint(world)
    variants = [
        cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "64:16:128"},
                   64, t0_us=4.0, tau_us=10.0, gamma_us=0.05),
        cm.Variant("bm96", {"WEAVE_GEMM1_CONFIG": "96:16", "WEAVE_GEMM2_CONFIG": "96:8"},
                   96, t0_us=4.0, tau_us=12.0, gamma_us=0.05),
    ]
    prof = cm.OpProfile(hw.hw_id, {"E": E, "K": K, "H": H, "I": I, "shared": 0,
                                   "mma_type": "fp8xfp8", "ep": world}, {}, variants)
    ppath = Path(args.out).resolve().parent / f"hm_sm90_profile_w{args.world}.json"
    if rank == 0:
        cm.save_json(prof.to_dict(), ppath)
    dist.barrier(group=group)
    env = cfgmod.capture_startup_env({})
    # compiled_default selection (default knobs): the synthetic fp8xfp4-style GEMM
    # tiles are not guaranteed legal for the SM90 heuristic envelope; output
    # bit-identity does not require a cost-model plan.
    env = cfgmod.StartupEnv(manual_keys=env.manual_keys, manual_config=env.manual_config,
                            costmodel_enabled=False, costmodel_file=None, costmodel_dir=None,
                            costmodel_lag=1, costmodel_sync=False)
    selmod._SELECTOR = selmod.RuntimeSelector(startup_env=env, hw_querier=lambda ep, device=None: hw)

    wl = wlmod.MoEWorkload(group, hw, E, K, H, I, "fp8xfp8", max_tokens, seed=SEED)
    if rank == 0:
        print(f"SM90_CAPACITY world={world} requested={max_tokens} actual={wl.max_tokens}", flush=True)
    seq = [s for s in [512, 1024, 2048, 1024, 512, 256, 1024, 2048, 4096, 1024]
           if s // world <= wl.max_tokens]
    steps = []
    ys = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for it in range(args.steps):
            s_global = seq[it % len(seq)]
            wl.set_inputs(s_global, routing="uniform")
            weave_mega_moe(wl.y, wl.l1, wl.l2, wl.buffer, site=0,
                           num_global_tokens=s_global, activation_clamp=wl.clamp, fast_math=True)
            torch.cuda.synchronize()
            sel = wl.buffer.last_selection
            steps.append({"it": it, "s": s_global, "sha": sha_t(wl.y),
                          "sel": [sel.config.cache_key(), sel.source, sel.variant, sel.profile_path]})
            ys.append(wl.y.detach().cpu().clone())

        # ---- CUDA graph on pre-staged inputs ----
        s_global = 512
        wl.set_inputs(s_global, routing="uniform")
        weave_mega_moe(wl.y, wl.l1, wl.l2, wl.buffer, site=0,
                       num_global_tokens=s_global, activation_clamp=wl.clamp, fast_math=True)
        torch.cuda.synchronize()
        y_want = wl.y.clone()

        def launch():
            weave_mega_moe(wl.y, wl.l1, wl.l2, wl.buffer, site=0,
                           num_global_tokens=s_global, activation_clamp=wl.clamp, fast_math=True)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                launch()
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
        wl.y.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        graph_bitwise = bool(torch.equal(wl.y, y_want))
        graph_sha = sha_t(wl.y)

        # ---- deliberate bad inputs on the fp8_mega_moe entry (caches warm) ----
        b = wl.buffer
        cfg = cfgmod.to_cpp_config({})
        cases = []

        def expect_raise(name, fn):
            try:
                fn()
                torch.cuda.synchronize()
                cases.append({"case": name, "raised": False})
            except Exception as ex:
                cases.append({"case": name, "raised": True,
                              "type": type(ex).__name__, "msg": str(ex)[:160]})

        def ccall(y, l1, l2, buf_tensor, ptrs, nexp, clamp):
            _C.fp8_mega_moe(
                y, l1, l2, None, buf_tensor, ptrs, b.group.rank(),
                b.num_max_tokens_per_rank, nexp, b.num_topk,
                (128, 128, 128), "swiglu", clamp, True,
                config=cfg, num_global_tokens=512)

        expect_raise("sm90_y_1dim", lambda: ccall(
            wl.y.view(-1), wl.l1, wl.l2, b.buffer, b.handle.buffer_ptrs, b.num_experts, wl.clamp))
        expect_raise("sm90_clamp_negative", lambda: ccall(
            wl.y, wl.l1, wl.l2, b.buffer, b.handle.buffer_ptrs, b.num_experts, -1.0))
        bad_l1 = (torch.zeros_like(wl.l1[0], dtype=torch.bfloat16), wl.l1[1])
        expect_raise("sm90_l1_dtype_bf16", lambda: ccall(
            wl.y, bad_l1, wl.l2, b.buffer, b.handle.buffer_ptrs, b.num_experts, wl.clamp))
        expect_raise("sm90_num_experts_mismatch", lambda: ccall(
            wl.y, wl.l1, wl.l2, b.buffer, b.handle.buffer_ptrs, 255, wl.clamp))
        small_buf = torch.zeros(8, dtype=torch.int8, device="cuda")
        expect_raise("sm90_buffer_too_small", lambda: ccall(
            wl.y, wl.l1, wl.l2, small_buf, b.handle.buffer_ptrs, b.num_experts, wl.clamp))
        expect_raise("sm90_wrapper_wrong_buffer", lambda: mega.fp8_mega_moe(
            wl.y, wl.l1, wl.l2, object(), num_global_tokens=512))

    out = {"rank": rank, "world": world, "hw_id": hw.hw_id,
           "weave_file": str(weave_moe.__file__),
           "has_fast": hasattr(weave_moe._C, "weave_hostfast_step"),
           "steps": steps, "graph_bitwise": graph_bitwise, "graph_sha": graph_sha,
           "errors": cases}
    Path(args.out + f".rank{rank}").write_text(json.dumps(out), encoding="utf-8")
    torch.save(ys, args.out + f".rank{rank}.pt")
    if rank == 0:
        print(f"SM90_DUMPED {len(steps)} steps world={world} graph_bitwise={graph_bitwise} "
              f"errors_raised={sum(1 for c in cases if c['raised'])}/{len(cases)}", flush=True)
    dist.barrier(group=group)
    dist.destroy_process_group()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--world", type=int, default=2, choices=[1, 2])
    args = ap.parse_args(argv)
    mp.spawn(worker, args=(args,), nprocs=args.world)
    return 0


if __name__ == "__main__":
    sys.exit(main())
