#!/usr/bin/env python3
"""Real-card single-GEMM probe for the Scheme B cost model.

Measures the actual MegaMoE GEMM engine (the exact kernel, config and pipeline the
runtime launches) for **one expert** and a sweep of token counts, with no remote
communication and no routing sweep:

  * ``num_ranks = 1``  -> no peer traffic at all;
  * ``num_experts = 1``, ``topk = 1`` -> one uniform expert, one dispatch group;
  * loop over token counts m: one expert with m rows is exactly ``ceil(m/BM)``
    row-blocks of the real GEMM, i.e. the measured ``t(m; cfg)`` curve.

Each cfg is timed as one **whole two-phase GEMM** launch (the split L1/L2 kernels
run back-to-back in the real launch; a fused-profile cfg runs its fused kernel).
Both cases are stored as one ``fused|cfg`` curve with ``fused: true`` for the model;
``kernel_fused`` records whether the kernel itself was the fused profile.  The
``phase_only`` hook is not used because the split kernels handshake on a device flag
and a lone phase deadlocks.

Each curve point is the median of ``--reps`` CUDA-event windows after an L2 flush,
minus the same-config ``m = 0`` launch floor (the fixed cost the timeline charges
once, not per expert).  Nothing in this file fits or extrapolates: it only records
real measured microseconds.

Usage:
  python tools/gemm_probe.py --out gemm__h20.json [--shapes default|H,I;...] \
      [--cfgs h16=16:16,h16x32=16:32,...] [--device 0] [--reps 5]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# The five H20 campaign shapes (E, K, H, I); the probe itself uses E=1,K=1.
DEFAULT_SHAPES = (
    (6144, 3072),
    (3072, 1024),
    (2048, 512),
    (4096, 1024),
    (8192, 2048),
)

DEFAULT_CFGS = {
    "default": ("", ""),
    "h16": ("16", "16"),
    "h16x32": ("16", "32"),
    "h16x64": ("16", "64"),
    "h32": ("32", "32"),
    "h32x64": ("32", "64"),
    "h64": ("64", "64"),
}

DEFAULT_MS = (0, 1, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 240, 256, 384, 512,
              768, 1024, 1536, 2048, 3072, 4096)


def _parse_shapes(arg: str) -> List[Tuple[int, int]]:
    if not arg or arg == "default":
        return list(DEFAULT_SHAPES)
    out = []
    for part in arg.split(";"):
        part = part.strip()
        if not part:
            continue
        h, i = part.split(",")
        out.append((int(h), int(i)))
    return out


def _parse_cfgs(arg: str) -> Dict[str, Tuple[str, str]]:
    if not arg or arg == "default":
        return dict(DEFAULT_CFGS)
    out = {}
    for part in arg.split(","):
        part = part.strip()
        if not part:
            continue
        name, _, pair = part.partition("=")
        g1, _, g2 = pair.partition(":")
        out[name] = (g1, g2)
    return out


def _env(cfg: Tuple[str, str], staging: str = "smem") -> Dict[str, str]:
    env: Dict[str, str] = {}
    g1, g2 = cfg
    if g1:
        env["WEAVE_GEMM1_CONFIG"] = g1
        env["WEAVE_GEMM2_CONFIG"] = g2
    if staging and staging != "smem":
        env["WEAVE_SCATTER_STAGING"] = staging
    return env


def _median_us(fn, reps: int, flush=None, warm: int = 1, phase_only: str = "") -> float:
    import torch
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    vals = []
    for _ in range(reps):
        if flush is not None:
            flush.zero_()
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        a.record()
        fn()
        b.record()
        b.synchronize()
        vals.append(a.elapsed_time(b) * 1e3)
    return float(statistics.median(vals))


def run_shape(hw, group, hidden: int, intermediate: int, cfgs: Dict[str, Tuple[str, str]],
              ms: Sequence[int], reps: int, log, compile_only: bool = False) -> Dict[str, Any]:
    import torch
    from weave_moe.mega.workload import MoEWorkload
    from weave_moe.mega.config import WeaveConfig
    from weave_moe import _C

    max_m = max(list(ms) + [4096])
    max_tok = ((max_m + 127) // 128) * 128
    t0 = time.time()
    wl = MoEWorkload(group, hw, 1, 1, hidden, intermediate, "fp8xfp8", max_tok,
                     seed=20261209, raw_on_cpu=False)
    log(f"  workload ready in {time.time()-t0:.1f}s max_tok={wl.buffer.num_max_tokens_per_rank}")
    if compile_only:
        wl.set_inputs(int(max_m), "uniform")
    l2_bytes = max(int(hw.l2_bytes), 64 << 20)
    flush = torch.empty(int(2 * l2_bytes // 4), dtype=torch.int32, device="cuda")

    curves: Dict[str, Any] = {}
    resolved: Dict[str, Any] = {}
    for name, cfg in cfgs.items():
        env = _env(cfg, "smem")
        env_hbm = _env(cfg, "hbm")
        wc = WeaveConfig.from_env(env)
        wc_hbm = WeaveConfig.from_env(env_hbm)
        if compile_only:
            for wcx in (wc, wc_hbm):
                try:
                    wl.compile_only(wcx)
                    log(f"  compiled {name} {wcx.cache_key()}")
                except Exception as exc:
                    log(f"  [warn] compile {name} failed: {exc!r}")
            continue
        # resolve the real launch geometry the probe will use (fused decides the
        # probe shape: split phases get two curves, a fused profile gets one).
        cpp = None
        try:
            from weave_moe.mega.config import to_cpp_config
            cpp = to_cpp_config(wc)
            res = _C.sm90_mega_moe_resolve_config(1, 1, max_tok, 1, hidden, intermediate,
                                                 max_m, cpp, -1)
        except Exception as exc:  # pragma: no cover - diagnostics only
            log(f"  [warn] resolve failed for {name}: {exc!r}")
            res = {}
        fused = bool(res.get("fused", False))
        resolved[name] = {k: res.get(k) for k in
                          ("l1_bm", "l1_bn", "l1_bk", "l1_stages", "l1_swap_ab",
                           "l2_bm", "l2_bn", "l2_bk", "l2_stages", "l2_swap_ab")}
        # the curve is the whole two-phase GEMM, so the model must consume it as one
        # fused curve even when the launch path is two split kernels
        resolved[name]["kernel_fused"] = bool(res.get("fused", False))
        resolved[name]["fused"] = True
        log(f"  cfg {name}: fused={fused} l1={res.get('l1_bm')}x{res.get('l1_bn')}x{res.get('l1_bk')}"
            f"@{res.get('l1_stages')} l2={res.get('l2_bm')}x{res.get('l2_bn')}x{res.get('l2_bk')}"
            f"@{res.get('l2_stages')}")

        # One measurement per cfg: the *whole* two-phase GEMM of one expert (the split
        # L1/L2 kernels run back-to-back in one launch; a fused-profile cfg runs its
        # single kernel).  Splitting the phases through the phase_only hook deadlocks
        # because the two split kernels handshake on a device flag, so the probe records
        # the physically meaningful whole-expert GEMM curve instead of half of it.
        for staging in ("smem", "hbm"):
            cfg_use = wc_hbm if staging == "hbm" else wc
            key = f"fused|{name}" + ("|hbm" if staging == "hbm" else "")
            pts: List[Tuple[float, float]] = []
            floor = 0.0
            try:
                wl.set_inputs(0, "uniform")
                floor = _median_us(lambda: wl.launch(config=cfg_use), reps, flush)
                if floor > 120.0:
                    raise RuntimeError(
                        f"contended GPU: {key} launch floor {floor:.1f}us > 120us; "
                        "refusing to record a shared-run curve")
                for m in ms:
                    if m > max_tok:
                        continue
                    wl.set_inputs(int(m), "uniform")
                    t = _median_us(lambda: wl.launch(config=cfg_use), reps, flush)
                    net = max(0.0, t - floor)
                    pts.append((float(m), float(net)))
                    log(f"    {key} m={m:<5d} {t:9.2f}us  net {net:9.2f}us")
            except Exception as exc:
                log(f"  [warn] {name}/{staging} failed: {exc!r}")
                pts = []
            bm = int(res.get("l1_bm", 0) or 0)
            bn = int(res.get("l1_bn", 256) or 256)
            bk = int(res.get("l1_bk", 128) or 128)
            stg = int(res.get("l1_stages", 0) or 0)
            sw = bool(res.get("l1_swap_ab", False))
            curves[key] = dict(
                points=[list(p) for p in pts] if pts else [],
                bm=bm, bn=bn, bk=bk, stages=stg,
                epi_m=bm, epi_stages=0, swap_ab=sw,
                staging=staging, source="measured", n_cols=0,
                floor_us=float(floor) if pts else 0.0)
    torch.cuda.empty_cache()
    return dict(hw_id=hw.hw_id, hidden=int(hidden), intermediate_hidden=int(intermediate),
                precision="fp8xfp8",
                source="tools/gemm_probe.py real H20 single-expert whole two-phase GEMM launch",
                measured_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                probe_version=1, resolved=resolved, curves=curves)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shapes", default="default")
    ap.add_argument("--cfgs", default="default")
    ap.add_argument("--ms", default=",".join(str(m) for m in DEFAULT_MS))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--merge", default="", help="existing probe JSON to merge shapes into")
    ap.add_argument("--compile-only", action="store_true",
                    help="only build (JIT) every probe kernel; no timing launches")
    args = ap.parse_args(argv)

    shapes = _parse_shapes(args.shapes)
    cfgs = _parse_cfgs(args.cfgs)
    ms = tuple(sorted({int(x) for x in args.ms.split(",") if x.strip()}))
    import torch
    import torch.distributed as dist
    from weave_moe.mega.fingerprint import query_fingerprint

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29577")
    dist.init_process_group(backend="nccl", rank=0, world_size=1)
    torch.cuda.set_device(args.device)
    hw = query_fingerprint(1, args.device)
    log = lambda *a: print(*a, flush=True)
    log(f"[gemm_probe] {hw.hw_id} on {torch.cuda.get_device_name(args.device)} "
        f"sm={hw.num_sms} shapes={shapes}")
    out = {"schema": "weave_costmodel_gemm_bench/v1", "hw_id": hw.hw_id,
           "precision": "fp8xfp8", "shapes": []}
    if args.merge and Path(args.merge).is_file():
        prev = json.loads(Path(args.merge).read_text(encoding="utf-8"))
        out["shapes"] = [s for s in prev.get("shapes", [])
                         if (int(s["hidden"]), int(s["intermediate_hidden"])) not in set(shapes)]
    for (H, I) in shapes:
        log(f"== shape H={H} I={I}")
        rec = run_shape(hw, dist.group.WORLD, H, I, cfgs, ms, args.reps, log,
                        compile_only=args.compile_only)
        if args.compile_only:
            log(f"  compiled shape H={H} I={I}")
            continue
        out["shapes"].append(rec)
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        log(f"  wrote {args.out}")
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
