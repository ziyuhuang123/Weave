#!/usr/bin/env python3
"""Render the LOO study report (markdown) from loo_report.json."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "loo_report.json").read_text(encoding="utf-8"))

PLAT_LABEL = {"b200": "B200 (v2, fp8xfp4)", "h20": "H20 (fp8xfp8)",
              "mi308x": "MI308X (fp8xfp8)", "b300_fp8": "B300 (fp8xfp4)",
              "b300_fp4": "B300 (fp4xfp4)", "b300_bf16": "B300 (bf16)"}


def fmt(x, pct=False):
    if x is None:
        return "—"
    return f"{x*100:.2f}%" if pct else f"{x:.4f}"


lines = ["# Hardware cost model — leave-one-model-out (LOO) study",
         "",
         "Paper-style hardware cost model (`weave_moe/mega/hwmodel.py`): coefficients are hardware",
         "quantities (per-machine, per-precision, per-candidate tile config), never per-model fits.",
         "For each platform×precision, hardware params are fit on 5 models' pooled raw calibration",
         "points and used to select a variant for the 6th (held-out) model; rotated through all models.",
         "",
         "Metrics: regret = selected/measured-oracle − 1 (mean / worst over cells); geo/cd = geomean",
         "selected/compiled_default (<1 beats the compiled default). `fitted` = the current per-model",
         "roofline fit (in-sample on its own calibration points; out-of-sample on holdout).",
         "Holdout = the disjoint gate set S∈{2048,6144,12288}×zipf{0.7,1.2,2.0}, never used in calibration;",
         "calib = the held-out model's own synthetic calibration points. B200 holdout not yet measured.",
         "",
         "## Per-platform summary",
         "",
         "| platform | cells | hw mean reg | hw max reg | hw geo/cd | fitted mean reg | fitted max reg | fitted geo/cd |",
         "|---|---|---|---|---|---|---|---|"]
for p, rep in R.items():
    for tag, key in (("calib", "calib_summary"), ("holdout", "holdout_summary")):
        s = rep[key]
        if not s.get("n"):
            continue
        lines.append(f"| {PLAT_LABEL[p]} {tag} | {s['n']} | {fmt(s['mean_regret'],True)} | "
                     f"{fmt(s['max_regret'],True)} | {fmt(s['geomean_over_cd'])} | "
                     f"{fmt(s['fitted_mean_regret'],True)} | {fmt(s['fitted_max_regret'],True)} | "
                     f"{fmt(s['fitted_geomean_over_cd'])} |")

lines += ["", "## Per-model detail (held-out)", ""]
for p, rep in R.items():
    lines += [f"### {PLAT_LABEL[p]}", "",
              "| held-out model | calib mean/max reg | calib geo/cd | hold mean/max reg | hold geo/cd |",
              "|---|---|---|---|---|"]
    for f in rep["folds"]:
        cs, hs = f["calib_summary"], f["holdout_summary"]
        cstr = f"{fmt(cs.get('mean_regret'),True)} / {fmt(cs.get('max_regret'),True)}" if cs.get("n") else "—"
        hstr = f"{fmt(hs.get('mean_regret'),True)} / {fmt(hs.get('max_regret'),True)}" if hs.get("n") else "—"
        lines.append(f"| {f['held_out']} | {cstr} | {fmt(cs.get('geomean_over_cd'))} | "
                     f"{hstr} | {fmt(hs.get('geomean_over_cd'))} |")
    lines.append("")

lines += ["## Fitted hardware parameters (per platform×precision; no model name)", ""]
for p, rep in R.items():
    f0 = rep["folds"][0]
    hp = f0["hwparams"]
    ptc = ", ".join(f"{k}:{v:.0f}" for k, v in sorted(hp.get("p_tc", {}).items(), key=lambda kv: int(kv[0])))
    lines += [f"- **{PLAT_LABEL[p]}**: B_mem={hp['b_mem']:.0f} GB/s, B_epi={hp['b_epi']:.0f} GB/s, "
              f"T0={hp['t0']:.1f} µs, T_hoff={hp['t_hoff']:.2f} µs, 1/p={hp['overlap_inv_p']:.3f}, "
              f"P_tc(BM) [TFLOP/s] = {{{ptc}}}",
              f"  - comm_in_eff={hp['comm_in_eff']}, comm_out_eff={hp['comm_out_eff']}, tc_dw_eff={hp['tc_dw_eff']}"]
lines.append("")
lines += [
    "## Gap analysis (GOAL step 2: which hardware quantity is mis-estimated, physical cause)",
    "",
    "Gate: LOO mean regret ≤3%, worst ≤8%, not slower than compiled_default. Verdict on the",
    "disjoint holdout set where measured.",
    "",
    "- **B300 bf16 — PASS** (holdout mean 1.13%, max 2.91%, geo/cd 0.982). The paper form fits: bf16",
    "  weights are large so the per-expert weight pass and the epilogue dominate, both hardware-clean.",
    "- **B300 fp4xfp4 — mean/max PASS, cd marginal** (holdout mean 1.21%, max 4.54%, geo/cd 1.004).",
    "  Selection ranks correctly; the fit pushes P_tc(96/128/192) and T_hoff to bounds to absorb the",
    "  NVFP4 scale-factor traffic, leaving a 0.4% residual vs compiled_default. Within noise of the gate.",
    "- **B300 fp8xfp4 — GAP** (holdout mean 3.39%, max 11.2%). P_tc(240) is fit too high, so bm240 is",
    "  over-favored vs bm128/bm192; the comm-knob refinements (rp2048 / d128 / s24+epi2) that win the",
    "  oracle are register-pull / dispatch-SM / epilogue-warpgroup effects only partly captured by the",
    "  L0 ingress curve × realized fraction. Mis-estimated quantity: per-candidate P_tc at large BM and",
    "  the realized egress under mixed comm/epi warpgroups.",
    "- **H20 — GAP** (holdout mean 3.51%, max 23.8%). Worst cells select h_split (the Swap-AB compiled",
    "  default) at low rows/expert where h32/h64 win. Swap-AB swaps GEMM operands below a mean-load",
    "  cutoff (sm90_swap_ab_max_load), a kernel regime the pure hardware formula does not express; the",
    "  per-expert extra-tile term also makes small BM look slower than it is at low load. P_tc(128) fits",
    "  slightly below P_tc(64) (soft monotonicity). Mis-estimated quantity: low-load effective P_tc / BM.",
    "- **MI308X — GAP + bottom line** (holdout mean 2.88%, max 12.4%, geo/cd 1.017). The adaptive-plan",
    "  candidates (auto+bn2 vs auto+sm0 / auto+w0-8 / f64+sm0) differ by CU wave split, SM0 stream",
    "  scheduling and BN2 mode — kernel-internal scheduling, not a hardware bandwidth/throughput, so a",
    "  hardware-only formula cannot rank them; T0 absorbs ~300µs of unmodeled launch/sync. Per the GOAL",
    "  bottom line the cost model falls back to compiled_default on MI308X (geo/cd→1.0).",
    "- **B200 v2 — calib mean 2.19% / max 14.3%; holdout not yet measured.** dw8+rp2048 mis-ranks on a",
    "  few comm cells (dispatch-warps contend with math warps; tc_dw_eff≈0.64 captures most of it).",
    "  Holdout cells must be measured on the b200 machine before the gate verdict.",
    "",
    "## Bottom line",
    "",
    "The hardware model generalizes across unseen models without re-calibration and beats the compiled",
    "default on B200/H20/B300-bf16 (geo/cd 0.94–0.98). It meets the full gate on B300 bf16 and the",
    "mean/max gate on B300 fp4. B300 fp8, H20 and MI308X retain gaps rooted in kernel-specific regimes",
    "(Swap-AB low-load, adaptive CU scheduling, comm-knob refinements) that are not pure hardware",
    "quantities; MI308X falls back to compiled_default to honor the no-slower-than-default bottom line.",
]
(HERE / "loo_report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
print("WROTE", HERE / "loo_report.md")
