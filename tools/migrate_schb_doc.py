#!/usr/bin/env python3
"""Migrate the B300 EP2 v2 deploy doc to the GOAL_SCHB Scheme B contract.

* drops the retired p-norm / per-config throughput keys (overlap_inv_p, p_tc, bm_half,
  tile_overlap, schedule_model, weight_latency_us, store_exposure_us, default_comp_*);
* installs the hardware coefficients fitted on the pooled multi-model calibration cells;
* adds the empty-env ``compiled_default`` candidate so the physical model itself prices the
  host heuristic's choice (the residual guard's reference) instead of relying on a measured
  mt__ table to supply it;
* marks the doc default_preferred so neither op__ nor mt__ can take the zero-env default.

Usage: python tools/migrate_schb_doc.py --fit work/eval_fit4.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "weave_moe" / "mega" / "profiles" / "hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2.json"
DEAD = ("overlap_inv_p", "p_tc", "bm_half", "tile_overlap", "schedule_model",
        "weight_latency_us", "store_exposure_us", "default_comp_factor", "default_comp_low")
KEEP = ("b_mem", "b_epi", "b_combine", "t0", "t_hoff", "p_peak", "cluster_size", "alpha_wave",
        "l2_bytes", "rho0", "kappa_l2", "s_sm", "c_cont", "v_head_tokens_per_round",
        "comm_in_eff", "comm_out_eff", "tc_dw_eff", "hot_straggler", "epi_hidden")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True, help="eval_schb_holdout.py --fit output JSON")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    doc = json.loads(DOC.read_text())
    fit = json.loads(Path(args.fit).read_text())
    hp = fit["hwparams"]
    removed = [k for k in DEAD if k in doc]
    for k in removed:
        del doc[k]
    for k in KEEP:
        if k in hp:
            doc[k] = hp[k]
    doc["default_preferred"] = True
    doc["kernel_base"] = "v2"
    doc["cost_model"] = ("scheme_b_three_stage_timeline: T_head + max(comp_pipe, comm_pipe) "
                         "+ c_cont*min(comp_pipe, comm_pipe) + T_tail; tau from the measured "
                         "tools/gemm_probe.py curve, Route A single-P_peak fallback for "
                         "unseen (H, I); explicit Q_wave; real-L2 rho_L2 weight reload")
    doc["gemm_curve_schema"] = "weave_gemm_probe/v1"
    names = {v["name"] for v in doc["variants"]}
    if "compiled_default" not in names:
        # appended, matching the calibration-table convention that the empty-env reference
        # candidate is the last row (tests/test_fit_ep2_hwmodel.py pins this).
        doc["variants"].append(dict(name="compiled_default", env={}, block_m=16))
        for key, lst in (doc.get("candidate_shapes") or {}).items():
            if "compiled_default" not in lst:
                lst.append("compiled_default")
    prov = doc.setdefault("provenance", {})
    prov["schb_migration"] = dict(
        removed_keys=removed,
        fit_source=str(Path(args.fit).resolve()),
        fit_n=fit.get("fit", {}).get("n"),
        fit_rms_rel=fit.get("fit", {}).get("rms_rel"),
        tau_source="scheme_b_measured (tools/gemm_probe.py, ep1_zero_comm) + route_a fallback")
    text = json.dumps(doc, indent=1) + "\n"
    if args.dry_run:
        print("removed:", removed)
        print("variants:", len(doc["variants"]), "compiled_default present:",
              any(not v.get("env") for v in doc["variants"]))
        return 0
    DOC.write_text(text)
    print(f"wrote {DOC}: removed {removed}, {len(doc['variants'])} variants")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
