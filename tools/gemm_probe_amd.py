#!/usr/bin/env python3
"""Scheme B: real-machine pure zero-communication GEMM curves on MI308X EP8.

Every rank routes ALL of its local tokens to its OWN first local expert(s), so the
all-to-all pull/scatter is empty (r_in = u_in = 0) and the trace ``gemm1_us`` /
``gemm2_us`` landmarks isolate the grouped-GEMM mainloop+epilogue makespan.  Sweeping
the local row count m = T*K over a dense grid yields, per (model H,I, GEMM config),
the cold first-tile and warm extra-tile times the physical cost model needs -- measured
on real hardware, never fitted per model.

Output: weave_moe/mega/profiles/gemm__gfx942_amd_instinct_mi308x_80cu_ep8__<H>_<I>_fp8xfp8.json
with, per probe config, the raw curve (m, plan tiers, gemm1_us, gemm2_us) plus the
extracted per-stage cold/warm tile times (tf/te) used by hwmodel v2 Scheme B.

    WEAVE_AMD_CO_CACHE=/var/tmp/wvrace_schb_amd/SCHB/SCHB_q4/wv_co_cache \
    WEAVE_AMD_RUNTIME_DIR=/var/tmp/wvrace_schb_amd/SCHB/SCHB_q4/wv_runtime \
        python tools/gemm_probe.py [--models ...] [--iters 7] [--out-dir ...]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve()
REPO = _HERE.parents[1]
EP8 = REPO / "weave_moe" / "include" / "deep_gemm" / "impls" / "amd" / "ep8"
for _p in (str(REPO), str(REPO / "tools"), str(EP8), str(EP8 / "support")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

HW_ID = "gfx942_amd_instinct_mi308x_80cu_ep8"
NUM_SMS = 80
DEFAULT_CACHE = "/var/tmp/wvrace_schb_amd/SCHB/SCHB_q4/wv_co_cache"
DEFAULT_RUNTIME = "/var/tmp/wvrace_schb_amd/SCHB/SCHB_q4/wv_runtime"

# Local row counts m = T*K to probe.  Single-tile adaptive points (16/32/64/128/256)
# give the cold first-tile time tf; the large-m tail (1024/2048/4096) gives the warm
# extra-tile slope te in the many-wave (load-balanced) regime.  Fixed-BM configs use
# the same m grid (their plan is ceil(m/BM) identical tiles).
M_GRID = [16, 32, 48, 64, 96, 128, 192, 256, 272, 288, 320, 384, 512, 768, 1024, 2048, 4096]


def _plan_tiers(m: int, adaptive: bool, bm: int):
    from weave_moe.mega.costmodel import greedy_plan_counts, cap64_plan_counts
    if not adaptive:
        k = (m + bm - 1) // bm
        # fixed BM: all tiles are the same height; report under the matching tier slot
        tiers = {16: 0, 32: 0, 64: 0, 128: 0, 256: 0}
        tiers[bm] = k
        return tiers, k
    wsum = ((m + 15) // 16) * 16
    counts = cap64_plan_counts(m) if wsum < 2560 else greedy_plan_counts(m)
    n256, n128, n64, n32, n16 = counts
    return {256: n256, 128: n128, 64: n64, 32: n32, 16: n16}, sum(counts)


def _gemm_width(env: dict) -> int:
    return 128 if str(env.get("WEAVE_BN2_MODE", "")) == "128" else 256


def _extract_tf_te(curve, stage: str, adaptive: bool, bm: int, n_blk: int, c: int):
    """Cold first-tile tf and warm extra-tile te from the measured makespan curve.

    Physics: J = K*n_blk blocks over C CTAs; in the many-wave regime the makespan is
    S_g*n_blk/C with S_g = tf + (K-1)*te for a single active expert (first tile cold,
    rest L2-warm).  tf is read at the single-tile point (J<=C, one wave); te is the
    large-K slope dt/dK * C/n_blk.  Robust median over the tail marginals.
    """
    key = "gemm1_us" if stage == "g1" else "gemm2_us"
    pts = [(p["m"], p["tiles"], p[key]) for p in curve if p.get(key) and p["tiles"] > 0]
    if not pts:
        return None, None
    pts.sort()
    # cold: smallest single-tile measurement (one wave -> makespan == tf)
    single = [t for (m, k, t) in pts if k == 1]
    tf = min(single) if single else pts[0][2]
    # warm slope from consecutive large-K points (K>=4 so J>C, f_wave~1)
    slopes = []
    big = [(k, t) for (m, k, t) in pts if k >= 4]
    for i in range(1, len(big)):
        dk = big[i][0] - big[i - 1][0]
        dt = big[i][1] - big[i - 1][1]
        if dk > 0 and dt > 0:
            slopes.append(dt / dk * c / n_blk)
    if slopes:
        slopes.sort()
        te = slopes[len(slopes) // 2]
    else:
        te = tf
    te = min(te, tf)  # a warm tile cannot cost more than the cold first tile
    return float(tf), float(te)


def _worker(rank, world, args, models, cfgs, out_dir):
    os.environ.setdefault("WEAVE_AMD_CO_CACHE", args.cache)
    os.environ.setdefault("WEAVE_AMD_RUNTIME_DIR", args.runtime)
    os.environ["WEAVE_AMD_CO_CACHE"] = args.cache
    os.environ["WEAVE_AMD_RUNTIME_DIR"] = args.runtime
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    group = dist.group.WORLD
    import bench_ep8 as B
    from weave_moe.mega.amd_ep8 import Gfx942Ep8Buffer
    from weave_moe.mega.config import WeaveConfig
    from weave_moe.mega import selector as _sel
    sys.path.insert(0, str(EP8))
    from bench_race_ep8 import phase_view

    device = torch.device("cuda", rank)
    log = print if rank == 0 else (lambda *a, **k: None)
    results = {}
    for mname in models:
        spec = B.MODEL_SPECS[mname]
        E, K, H, I = spec.experts, spec.topk, spec.hidden, spec.intermediate
        natural = B.generate_model_weights(spec, rank, world, args.weight_seed, torch,
                                           weight_device="cuda")
        buf = Gfx942Ep8Buffer(group, E, 4096, K, H, I, mma_type="fp8xfp8")
        rt = buf.runtime
        rt._ck_weights = (natural["ck_w1_u8"], natural["ck_w1_scale"],
                          natural["ck_w2_u8"], natural["ck_w2_scale"])
        l1 = (natural["w13_u8"], natural["sf13"])
        l2 = (natural["w2_u8"], natural["sf2"])
        rt._weight_key = tuple((int(w.data_ptr()), int(getattr(w, "_version", 0)),
                                int(s.data_ptr()), int(getattr(s, "_version", 0)))
                               for pair in (l1, l2) for w, s in [pair])
        local0 = rank * (E // world)
        n_blk1 = I // 128
        model_curves = {}
        for cname, env in cfgs.items():
            adaptive = str(env.get("WEAVE_ADAPT_BM", "1")) != "0"
            bm = 64
            if not adaptive:
                bm = int(str(env.get("WEAVE_GEMM1_CONFIG", "64")).split(":")[0])
            n_blk2 = H // _gemm_width(env)
            cfg_curve = {"env": dict(env), "adaptive": adaptive, "bm": bm,
                         "n_blk1": n_blk1, "n_blk2": n_blk2, "num_sms": NUM_SMS,
                         "points": []}
            cfg = WeaveConfig.from_env(dict(env), allow_extra=True, allow_precision=True)
            for n_act in (1, 2):
                for m_target in M_GRID:
                    T = max(1, round(m_target / K))
                    m = T * K
                    if m > 4096 * K:
                        continue
                    ids = torch.full((T, K), local0, dtype=torch.int32)
                    if n_act == 2:
                        ids[:, K // 2:] = local0 + 1
                    wts = torch.full((T, K), 1.0 / K, dtype=torch.float32)
                    x = B.make_activation_cpu(T, rank, H, args.act_seed, torch).to(device)
                    xf, xs = B.quantize_activation(x, torch)
                    buf.x[:T].copy_(xf)
                    buf.x_sf[:T].copy_(xs)
                    buf.topk_idx[:T].copy_(ids.to(device))
                    buf.topk_weights[:T].copy_(wts.to(device))
                    y = torch.zeros((T, H), dtype=torch.bfloat16, device=device)
                    s_global = T * world
                    selection = _sel.select_launch_config(
                        buf, T, "fp8xfp8", site=None, config=cfg,
                        num_global_tokens=s_global, defer_sample=True)
                    buf.last_selection = selection
                    rt.prepare(y, l1, l2, selection)
                    # warmup (JIT / first-launch) then timed iters
                    for _ in range(2):
                        rt._ctx["zero_sync_only"](in_stream=False)
                        rt.launch_prepared()
                    torch.cuda.synchronize(device)
                    if rt.device_error() != 0:
                        log(f"[probe] {mname} {cname} m={m} device_error={rt.device_error()}")
                        continue
                    g1s, g2s, tots = [], [], []
                    for _ in range(args.iters):
                        rt._ctx["zero_sync_only"](in_stream=False)
                        rt.launch_prepared()
                        torch.cuda.synchronize(device)
                        tr = rt._ctx["trace"][:2896].cpu().tolist()
                        pv = phase_view(tr)
                        if pv:
                            g1s.append(pv["gemm1_us"]); g2s.append(pv["gemm2_us"])
                            tots.append(pv["total_us"])
                    if not g1s:
                        continue
                    g1s.sort(); g2s.sort(); tots.sort()
                    med = lambda a: a[len(a) // 2]
                    tiers, tiles = _plan_tiers(m, adaptive, bm)
                    cfg_curve["points"].append({
                        "m": m, "n_act": n_act, "tiles": tiles, "tiers": tiers,
                        "gemm1_us": med(g1s), "gemm2_us": med(g2s), "total_us": med(tots),
                    })
            # extract per-stage cold/warm tile times (N_act=1 single-expert curve)
            c1 = [p for p in cfg_curve["points"] if p["n_act"] == 1]
            tf1, te1 = _extract_tf_te(c1, "g1", adaptive, bm, n_blk1, NUM_SMS)
            tf2, te2 = _extract_tf_te(c1, "g2", adaptive, bm, n_blk2, NUM_SMS)
            cfg_curve["tf1"], cfg_curve["te1"] = tf1, te1
            cfg_curve["tf2"], cfg_curve["te2"] = tf2, te2
            model_curves[cname] = cfg_curve
            log(f"[probe] {mname} {cname}: tf1={tf1} te1={te1} tf2={tf2} te2={te2} "
                f"({len(cfg_curve['points'])} pts)")
        if rank == 0:
            doc = {"schema": "weave_gemm_probe/v1", "hw_id": HW_ID, "model": mname,
                   "E": E, "K": K, "H": H, "I": I, "precision": "fp8xfp8",
                   "num_sms": NUM_SMS, "weight_seed": args.weight_seed,
                   "act_seed": args.act_seed, "iters": args.iters,
                   "curves": model_curves}
            out = Path(out_dir) / f"gemm__{HW_ID}__{H}_{I}_fp8xfp8.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
            log(f"[probe] wrote {out}")
        results[mname] = model_curves
        buf.destroy()
    dist.barrier()
    dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="")
    ap.add_argument("--cfgs", default="", help="comma list of probe cfg names (default all)")
    ap.add_argument("--iters", type=int, default=7)
    ap.add_argument("--weight-seed", type=int, default=20261104)
    ap.add_argument("--act-seed", type=int, default=20261114)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--runtime", default=DEFAULT_RUNTIME)
    ap.add_argument("--out-dir", default=str(REPO / "weave_moe" / "mega" / "profiles"))
    args = ap.parse_args()

    import torch.multiprocessing as mp
    from ep8_race_configs import MODEL_MAP, PROBE_CFGS
    models = [m.strip() for m in args.models.split(",") if m.strip()] or list(MODEL_MAP.values())
    cfgs = dict(PROBE_CFGS)
    if args.cfgs:
        keep = {s.strip() for s in args.cfgs.split(",")}
        cfgs = {k: v for k, v in cfgs.items() if k in keep}
    os.environ["WEAVE_AMD_CO_CACHE"] = args.cache
    os.environ["WEAVE_AMD_RUNTIME_DIR"] = args.runtime
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29577")
    print(f"[probe] {len(models)} models x {len(cfgs)} cfgs, iters={args.iters}, "
          f"cache={args.cache}", flush=True)
    t0 = time.perf_counter()
    mp.spawn(_worker, args=(8, args, models, cfgs, args.out_dir), nprocs=8, join=True)
    print(f"[probe] DONE wall={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
