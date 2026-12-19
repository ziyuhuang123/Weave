#!/usr/bin/env python3
"""hostmerge CUDA-graph sampling audit (coordinator add-on).

Captures weave_mega_moe graphs on QUIET vs SAMPLING steps, with capture
auto-detection (is_capturing=None) vs explicit is_capturing=False, exports the
kernel list inside each graph (torch.profiler CUDA activity on replay AND
CUDAGraph.debug_dump node labels), and measures per-replay GPU time.
Verification only -- no library changes.

NVFP4 (fp4xfp4 SymmBuffer, v1 base) + synthetic cost-model profile so the
periodic sampler is active. EP2. Sizes: decode 64 global (step counter frozen,
sampler never fires by design) and small prefill 512 global (extract every 16
steps). Run under baseline and merged packages on the same cards.

Usage: python hostmerge_graph_audit.py --out <json> [--world 2]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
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

    hw = fp.query_fingerprint(world)
    # NVFP4 v1 requires block_k % 256 == 0 (knob bk is in elements); fp8xfp4 v2
    # accepts bk=128. Use legal synthetic tiles per precision so the cost-model
    # plan loads AND the kernel launches (the sampler needs a loaded profile).
    bk = 256 if args.mma == "fp4xfp4" else 128
    variants = [
        cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": f"64:16:{bk}", "WEAVE_GEMM2_CONFIG": f"64:16:{bk}"},
                   64, t0_us=4.0, tau_us=10.0, gamma_us=0.05),
        cm.Variant("bm96", {"WEAVE_GEMM1_CONFIG": f"96:16:{bk}", "WEAVE_GEMM2_CONFIG": f"96:16:{bk}"},
                   96, t0_us=4.0, tau_us=12.0, gamma_us=0.05),
    ]
    prof = cm.OpProfile(hw.hw_id, {"E": E, "K": K, "H": H, "I": I, "shared": 0,
                                   "mma_type": args.mma, "ep": world}, {}, variants)
    ppath = Path(args.out).resolve().parent / f"hm_audit_profile_{args.mma}_w{args.world}.json"
    if rank == 0:
        cm.save_json(prof.to_dict(), ppath)
    dist.barrier(group=group)
    env = cfgmod.capture_startup_env({})
    env = cfgmod.StartupEnv(manual_keys=env.manual_keys, manual_config=env.manual_config,
                            costmodel_enabled=True, costmodel_file=str(ppath), costmodel_dir=None,
                            costmodel_lag=1, costmodel_sync=False)
    selmod._SELECTOR = selmod.RuntimeSelector(startup_env=env, hw_querier=lambda ep, device=None: hw)
    selector = selmod._SELECTOR

    wl = wlmod.MoEWorkload(group, hw, E, K, H, I, args.mma, 2048, seed=SEED)

    def call(s_global, is_capturing=None):
        weave_mega_moe(wl.y, wl.l1, wl.l2, wl.buffer, site=0,
                       num_global_tokens=s_global, activation_clamp=wl.clamp,
                       fast_math=True, is_capturing=is_capturing)

    results = {"rank": rank, "world": world, "mma": args.mma,
               "weave_file": str(weave_moe.__file__), "cases": {}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # eager warmup: cross several extract boundaries, pin the selection
        for _ in range(40):
            wl.set_inputs(512, routing="uniform")
            call(512)
        torch.cuda.synchronize()
        b = selector._periodic._bufs.get(wl.buffer)
        if b is None:
            raise RuntimeError("no periodic buffer state after warmup")

        def align(target_mod):
            # single site, non-decode: each eager call advances step by 1
            for _ in range(40):
                if (b.step + 1) % 16 == target_mod:
                    return
                wl.set_inputs(512, routing="uniform")
                call(512)
                torch.cuda.synchronize()
            raise RuntimeError("align failed")

        def run_case(name, s_global, target_mod, is_capturing):
            rec = {"s_global": s_global, "is_capturing_arg": is_capturing}
            try:
                if target_mod is not None:
                    align(target_mod)
                rec["step_at_capture"] = b.step + 1
                wl.set_inputs(s_global, routing="uniform")
                torch.cuda.synchronize()
                # side-stream warmup (decode-size calls do not advance the step
                # counter; prefill-size warmup would, so warm with the same size
                # BEFORE alignment instead -- here we re-align after warmup).
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        call(s_global, is_capturing)
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()
                if target_mod is not None:
                    align(target_mod)
                    wl.set_inputs(s_global, routing="uniform")
                    torch.cuda.synchronize()
                # Both ranks must enter capture together: a forced-false capture
                # on a sampling step contains a collective, and NCCL requires
                # every rank to capture the same collective in the same order.
                dist.barrier(group=group)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    call(s_global, is_capturing)
                torch.cuda.synchronize()
                dist.barrier(group=group)
                # kernel list via graph debug dump
                dot = str(Path(args.out).resolve().parent / f"graph_{args.mma}_{name}_rank{rank}.dot")
                try:
                    g.debug_dump(dot)
                    txt = Path(dot).read_text(errors="replace")
                    labels = re.findall(r'label="([^"]+)"', txt)
                    kern_labels = [l for l in labels if l and not l.startswith(("graph", "node"))]
                    rec["dump_labels"] = sorted(set(kern_labels))[:40]
                    rec["dump_has_extract"] = any("extract" in l.lower() for l in labels)
                    rec["dump_has_nccl"] = any("nccl" in l.lower() for l in labels)
                except Exception as ex:
                    rec["dump_error"] = str(ex)[:200]
                # kernel list via profiler on replay (replays of a graph that
                # contains a collective must stay rank-synchronized)
                from torch.profiler import profile, ProfilerActivity
                from torch.autograd import DeviceType
                dist.barrier(group=group)
                with profile(activities=[ProfilerActivity.CUDA]) as p:
                    for _ in range(10):
                        g.replay()
                    torch.cuda.synchronize()
                dist.barrier(group=group)
                kern = {}
                for e in p.key_averages():
                    if e.device_type == DeviceType.CUDA and e.count > 0:
                        kern[e.key] = {"count_per_replay": e.count / 10.0,
                                       "cuda_us_total": round(e.device_time_total, 1)}
                rec["replay_kernels"] = kern
                rec["replay_has_extract"] = any("extract" in k.lower() for k in kern)
                rec["replay_has_nccl"] = any("nccl" in k.lower() for k in kern)
                rec["replay_has_dtoh"] = any("dtoh" in k.lower() or "memcpy" in k.lower() for k in kern)
                # per-replay GPU time on an idle queue
                dist.barrier(group=group)
                times = []
                for _ in range(50):
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    g.replay()
                    e1.record()
                    e1.synchronize()
                    times.append(e0.elapsed_time(e1) * 1000.0)
                dist.barrier(group=group)
                rec["replay_gpu_us_p50"] = round(statistics.median(times), 2)
                rec["replay_gpu_us_min"] = round(min(times), 2)
                rec["ok"] = True
            except Exception as ex:
                rec["ok"] = False
                rec["error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
                torch.cuda.synchronize()
            results["cases"][name] = rec
            if rank == 0:
                print(f"[audit] {name}: ok={rec.get('ok')} "
                      f"extract={rec.get('replay_has_extract')} nccl={rec.get('replay_has_nccl')} "
                      f"gpu_us={rec.get('replay_gpu_us_p50')}", flush=True)

        # decode size: step counter frozen -> sampler never fires (by design)
        run_case("decode64_auto", 64, None, None)
        run_case("decode64_forced_false", 64, None, False)
        # prefill size: quiet step (step%16 != 0) vs sampling step (step%16 == 0)
        run_case("prefill512_quiet_auto", 512, 1, None)
        run_case("prefill512_sample_auto", 512, 0, None)
        run_case("prefill512_quiet_forced_false", 512, 1, False)
        run_case("prefill512_sample_forced_false", 512, 0, False)

    Path(args.out + f".rank{rank}").write_text(json.dumps(results, indent=1), encoding="utf-8")
    dist.barrier(group=group)
    dist.destroy_process_group()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--world", type=int, default=2, choices=[1, 2])
    ap.add_argument("--mma", default="fp4xfp4", choices=["fp4xfp4", "fp8xfp4"])
    args = ap.parse_args(argv)
    mp.spawn(worker, args=(args,), nprocs=args.world)
    return 0


if __name__ == "__main__":
    sys.exit(main())
