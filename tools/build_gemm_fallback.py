#!/usr/bin/env python3
"""Fallback Scheme B curve extraction from the shared real measured pool.

When the shared 8-GPU queue never leaves a clean window for ``tools/gemm_probe.py``,
GOAL_SCHB explicitly allows extracting the single-block baseline from the pool's
minimum-communication measurements.  This tool does exactly that and labels every
curve ``source="measured_pool_derived"``:

  * use only the uniform-routing cells (minimal pull/scatter) of each shape;
  * for each pure GEMM arm take the real measured whole-op time at every S;
  * subtract the Scheme B head/pull/scatter timeline (L0 bandwidths) and the launch
    term, divide by the number of active experts -> one measured per-expert GEMM
    point ``t(m)`` at ``m = rows / active_experts``;
  * the resulting per-arm curve is the *whole* two-phase GEMM (L1+L2) per expert, so
    it is stored as a fused curve and carries its real BM/BN.

Nothing here fits a throughput table: the points are real measured microseconds
minus a modelled communication term, and the report records the provenance.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from weave_moe.mega import sbmodel as sb, costmodel as cm  # noqa: E402

BASES = {"h_split": 64, "h16": 16, "h16x32": (16, 32), "h16x64": (16, 64),
         "h32": 32, "h32x64": (32, 64), "h64": 64}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", nargs="+", required=True)
    ap.add_argument("--l0", required=True)
    ap.add_argument("--params", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dims-ep", type=int, default=2)
    args = ap.parse_args(argv)
    hw = cm.load_hw_profile(Path(args.l0))
    p = sb.SbParams(hw_id=hw.hw_id, precision="fp8xfp8", family=hw.family,
                    num_sms=hw.num_sms, b_mem=hw.b_stream_gbps, l_hbm_us=hw.l_peer_us,
                    p_peak=296.0, t0_us=8.0, b_in_eff=0.6, b_out_eff=0.85,
                    c_cont=0.15)
    if args.params:
        rep = json.loads(Path(args.params).read_text(encoding="utf-8"))
        p = sb.SbParams.from_dict(rep.get("params", rep))
    p_peak = p.p_peak
    shapes: List[Dict[str, Any]] = []
    for f in args.sweep:
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        E, K = int(d["dims"]["E"]), int(d["dims"]["K"])
        H, I = int(d["dims"]["H"]), int(d["dims"]["I"])
        W = int(d["world"])
        dims = dict(H=H, I=I, E=E, K=K, mma_type=d.get("mma_type", "fp8xfp8"), ep=W)
        curves: Dict[str, List[List[float]]] = {}
        resolved: Dict[str, Any] = {}
        for c in d["cells"]:
            if str(c.get("rt")) != "uniform":
                continue
            vec = [int(x) for x in c["vec"]]
            epr = E // W
            ranks = []
            for j in range(W):
                hist = vec[j * epr:(j + 1) * epr]
                ranks.append(dict(hist=hist, rows=sum(hist), r_in=int(vec[E + j]),
                                  u_in=int(vec[E + W + j])))
            # The op time is the max over ranks, so the per-expert point must come from
            # the rank that dominates: its own active experts, its own rows, its own
            # communication.  Using the global active count would halve the block cost.
            v0 = sb.SbVariant.parse("h_split", {}, hw.family)
            terms = [sb.predict_rank(v0, r["hist"], r["r_in"], r["u_in"], r["rows"],
                                     int(c["S"] // W), dims, p, None, hw) for r in ranks]
            tot = [t["T_head"] + t["T_pull"] + t["T_scat"] for t in terms]
            worst = max(range(len(ranks)), key=lambda i: ranks[i]["rows"])
            n_act = float(sum(1 for m in ranks[worst]["hist"] if m > 0))
            rows = float(ranks[worst]["rows"])
            if n_act <= 0 or rows <= 0:
                continue
            m = rows / n_act
            comm = tot[worst]
            for name, bm in BASES.items():
                u = c.get("us", {}).get(name)
                if u is None:
                    continue
                t_gemm = max(0.0, float(u) - comm)
                t_exp = t_gemm / n_act
                cname = "default" if name == "h_split" else name
                curves.setdefault(f"fused|{cname}", []).append([round(m, 3), round(t_exp, 3)])
                bm1, bm2 = (bm, bm) if isinstance(bm, int) else bm
                resolved[cname] = dict(fused=True, l1_bm=bm1, l2_bm=bm2,
                                       l1_bn=256, l2_bn=256, l1_stages=4, l2_stages=4)
        # collapse duplicate m points and keep only positive, monotone-ish points
        out_curves = {}
        for key, pts in curves.items():
            by_m: Dict[float, List[float]] = {}
            for m, t in pts:
                if t > 0:
                    by_m.setdefault(m, []).append(t)
            merged = sorted((m, statistics.median(ts)) for m, ts in by_m.items())
            if len(merged) < 3:
                continue
            out_curves[key] = dict(points=merged, bm=resolved[key.split("|")[1]]["l1_bm"],
                                   bn=256, bk=128, stages=4, epi_m=0, epi_stages=0,
                                   swap_ab=False, staging="smem", n_cols=0, floor_us=0.0,
                                   source="measured_pool_derived")
        shapes.append(dict(hw_id=hw.hw_id, hidden=H, intermediate_hidden=I,
                           precision="fp8xfp8", resolved=resolved, curves=out_curves,
                           source="shared measured pool: uniform-routing whole-op anchors "
                                  "minus the Scheme B communication timeline",
                           measured_utc=d.get("provenance", {}).get("measured_utc", ""),
                           probe_version=1))
        print(f"{d['model']}: {len(out_curves)} curves, "
              f"{sum(len(c['points']) for c in out_curves.values())} points")
    Path(args.out).write_text(json.dumps(dict(
        schema="weave_costmodel_gemm_bench/v1", hw_id=hw.hw_id, precision="fp8xfp8",
        source="tools/build_gemm_fallback.py (measured pool anchors)", shapes=shapes),
        indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
