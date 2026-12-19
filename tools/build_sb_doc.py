#!/usr/bin/env python3
"""Assemble the Scheme B deploy document from the real probe + fitted coefficients.

The document is the runtime's entire Scheme B state: one platform coefficient set
(``sb_params``), the legal arm list, and the per-shape measured GEMM curves.  Nothing
in it is per-model fitted: the curves are raw real-card timings and the coefficients
are one set for the whole platform.

Usage:
  python tools/build_sb_doc.py --gemm gemm__h20.json --params fit.json \
      --sweep sweep__*.json --out profiles/hwmodel__...__v1.json \
      [--knob-guard 0.5] [--guard-residual 0.01] [--no-default-preferred]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from weave_moe.mega import sbmodel as sb  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gemm", default="", help="probe JSON (shapes:[...])")
    ap.add_argument("--params", required=True, help="sb_eval --mode fit report (or params dict)")
    ap.add_argument("--sweep", nargs="+", required=True)
    ap.add_argument("--l0", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hw-id", default="")
    ap.add_argument("--knob-guard", type=float, default=0.5)
    ap.add_argument("--guard-residual", type=float, default=0.0)
    ap.add_argument("--no-default-preferred", action="store_true")
    ap.add_argument("--allow-rp", action="store_true")
    args = ap.parse_args(argv)

    l0 = json.loads(Path(args.l0).read_text(encoding="utf-8"))
    rep = json.loads(Path(args.params).read_text(encoding="utf-8"))
    p = rep.get("params", rep)
    fam = l0["family"]
    hw_id = args.hw_id or l0["hw_id"]

    # Arm set: the union of the real measured arms, minus the forbidden reg-pull knob.
    envs: Dict[str, Dict[str, str]] = {}
    for f in args.sweep:
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        for c in d["cells"] + d["holdout_cells"]:
            for a in c.get("arms", []):
                envs.setdefault(a["n"], dict(a.get("env", {})))
    variants: List[Dict[str, Any]] = []
    for name in sorted(envs):
        if ("+rp" in name) and not args.allow_rp:
            continue
        sv = sb.SbVariant.parse(name, envs[name], fam)
        variants.append(dict(name=name, env=dict(sv.env), block_m=int(sv.bm1),
                             block_m2=int(sv.bm2)))
    # ensure the empty-env default is present even if a sweep never timed it
    if not any(not v["env"] for v in variants):
        variants.insert(0, dict(name="h_split", env={}, block_m=64, block_m2=64))

    bench: Dict[str, Any] = {"shapes": []}
    if args.gemm:
        g = json.loads(Path(args.gemm).read_text(encoding="utf-8"))
        bench["shapes"] = g.get("shapes", [g])
    # attach the arms the campaign actually validated for each shape: the runtime
    # must never invent an arm for a shape that was not measured with it.
    shape_arms: Dict[Any, List[str]] = {}
    for f in args.sweep:
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        key = (int(d["dims"]["H"]), int(d["dims"]["I"]))
        names = {a["n"] for c in d["cells"] + d["holdout_cells"] for a in c.get("arms", [])}
        shape_arms.setdefault(key, [])
        shape_arms[key] = sorted(set(shape_arms[key]) | names)
    for sh in bench["shapes"]:
        key = (int(sh["hidden"]), int(sh["intermediate_hidden"]))
        if key in shape_arms:
            sh["arms"] = [n for n in shape_arms[key] if ("+rp" not in n or args.allow_rp)]
    doc: Dict[str, Any] = dict(
        schema="weave_costmodel_hwmodel/v1",
        layout="sb",
        hw_id=hw_id,
        precision="fp8xfp8",
        family=fam,
        num_sms=int(l0["num_sms"]),
        b_mem=float(l0.get("b_stream_gbps") or l0.get("b_hbm_gbps") or 0.0),
        b_epi=float(l0.get("b_write_gbps") or 0.0),
        t_hoff=0.0,
        t0=float(p.get("t0_us", 8.0)),
        p_peak=float(p.get("p_peak", 296.0)),
        bm_half=64.0,
        layout_note=("measured single-GEMM curves + T_head/max/c_cont*min/T_tail timeline; "
                     "no p-norm and no fitted per-config P_tc table"),
        sb_params={k: p[k] for k in sb.SB_PARAM_ORDER if k in p},
        knob_guard=float(args.knob_guard),
        guard_residual=float(args.guard_residual),
        default_preferred=not args.no_default_preferred,
        variants=variants,
        gemm_bench=bench,
        measured_utc=rep.get("fit", {}).get("measured_utc", ""),
        evidence=dict(
            gemm_source=("tools/gemm_probe.py real H20 single-expert launch" if args.gemm
                         else "none (Route A only)"),
            fit=rep.get("fit"),
            holdout=rep.get("holdout", {}).get("regret"),
            speedup=rep.get("holdout", {}).get("speedup"),
            n_cells=rep.get("n_cells"),
        ),
    )
    Path(args.out).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(dict(out=args.out, variants=len(variants), shapes=len(bench["shapes"]),
                          params=doc["sb_params"], knob_guard=doc["knob_guard"]), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
