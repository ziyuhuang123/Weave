#!/usr/bin/env python3
"""Selection explanation: decision identity, term closure, and zero hot-path cost.

The explanation must never become a second, drifting implementation of the
selector.  These checks pin it down:

  * decision identity -- ``explain_selection`` reports the variant that
    ``costmodel.select_table_rows`` actually chose, and its predicted us equals
    the selector's own total bit-for-bit (same function, then a replay that must
    reproduce the number to 1e-9 relative);
  * term closure -- the printed physical terms add back up to the predicted us
    (``t0 + combine(comp, comm) + hot == total``) and the bottleneck label agrees
    with the larger of comp/comm;
  * rejection coverage -- exactly one candidate is "selected", every other
    candidate carries a reason, and guard-kept decisions say so;
  * zero hot-path cost -- importing/calling the selector never imports the
    explanation module;
  * the ``weave-moe explain`` CLI runs CPU-only on a bundled AMD profile.

CPU only: no torch, no GPU.
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weave_moe.mega import costmodel as cm          # noqa: E402
from weave_moe.mega import explain as ex           # noqa: E402

CHECKS = 0
FAILURES = 0


def check(ok: bool, label: str) -> None:
    global CHECKS, FAILURES
    CHECKS += 1
    if not ok:
        FAILURES += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")


def make_profile() -> cm.OpProfile:
    """Small but structurally complete profile: fixed-BM, adaptive-plan, separate GEMM2."""
    variants = [
        cm.Variant(name="auto", env={}, block_m=64, t0_us=270.0, tau_us=22.0,
                   tau_extra_us=18.5, gamma_us=0.62, psi_us=0.29, dup_us=0.0,
                   overlap_inv_p=0.68, flat_us=0.021, adaptive_plan=True,
                   switch_margin=0.0, fit={"rms_rel": 0.068}),
        cm.Variant(name="a16", env={"WEAVE_ADAPT_BM": "0", "WEAVE_GEMM1_CONFIG": "16",
                                     "WEAVE_GEMM2_CONFIG": "16"},
                   block_m=16, t0_us=354.7, tau_us=19.46, tau_extra_us=12.84,
                   gamma_us=0.61, psi_us=0.23, overlap_inv_p=0.82,
                   switch_margin=0.109, fit={"rms_rel": 0.051}),
        cm.Variant(name="f64", env={"WEAVE_ADAPT_BM": "0"}, block_m=64, block_m2=128,
                   t0_us=340.0, tau_us=27.4, tau_extra_us=24.1, tau_extra2_us=21.0,
                   gamma_us=0.32, psi_us=0.34, overlap_inv_p=0.39,
                   switch_margin=0.075, fit={"rms_rel": 0.053}),
        cm.Variant(name="f64+sm0", env={"WEAVE_ADAPT_BM": "0", "WEAVE_SM0_STREAM_SCHED": "1"},
                   block_m=64, t0_us=270.0, tau_us=21.4, tau_extra_us=18.0,
                   gamma_us=0.45, psi_us=0.25, overlap_inv_p=0.68,
                   switch_margin=0.077, fit={"rms_rel": 0.054},
                   regime_max_load=3.0, t0_low_us=255.0, tau_low_us=20.0),
        cm.Variant(name="w0-8", env={"WEAVE_CU_WAVE_SPLIT": "8-0"},
                   block_m=64, t0_us=260.0, tau_us=23.5, tau_extra_us=19.5,
                   gamma_us=0.50, psi_us=0.26, overlap_inv_p=0.55,
                   switch_margin=0.039, fit={"rms_rel": 0.075}),
    ]
    return cm.OpProfile(
        hw_id="gfx942_test",
        model={"E": 512, "K": 10, "H": 8192, "I": 2048, "shared": 0,
               "mma_type": "fp8xfp8", "ep": 8, "kernel_base": "v1"},
        base_env={}, variants=variants, method={})


def random_rows(rng: random.Random, world: int, bms, epr: int):
    """A plausible per-rank feature row: experts, rows, *k_tiles, r_in, u_in, hot_rows."""
    rows = []
    for _ in range(world):
        experts = rng.randint(0, epr)
        if experts == 0:
            rows.append([0, 0] + [0] * len(bms) + [0, 0, 0, 0, 0, 0])
            continue
        counts = [rng.choice([0, 0, 1, 2, 5, 17, 33, 70]) for _ in range(experts)]
        counts[0] = max(counts[0], 1)
        total = sum(counts)
        kt = [sum((c + bm - 1) // bm for c in counts) for bm in bms]
        r_in = int(total * rng.choice([0.0, 0.4, 0.75, 0.9]))
        u_in = int(r_in * rng.choice([0.2, 0.5, 0.9, 1.0]))
        rows.append([experts, total, *kt, r_in, u_in, max(counts),
                     sum((c + 15) // 16 for c in counts), rng.randint(0, 40),
                     sum((c + 63) // 64 for c in counts)])
    return rows


def check_terms(v: ex.VariantExplanation) -> bool:
    t = v.terms
    if abs(t.compute_us - (t.tau_experts_us + t.tau_extra_tiles_us + t.tau_extra2_tiles_us
                           + t.flat_us + t.comp_rows_us + t.span_us)) > 1e-6 * max(1.0, t.compute_us):
        return False
    if abs(t.communicate_us - (t.comm_rows_us + t.comm_unique_us + t.comm_dup_us
                               + t.comm_imbal_us)) > 1e-6 * max(1.0, t.communicate_us):
        return False
    if abs(t.total_us - (t.t0_us + t.combined_us + t.hot_us)) > 1e-6 * max(1.0, t.total_us):
        return False
    want = ("compute" if t.compute_us > t.communicate_us * 1.05
            else "communicate" if t.communicate_us > t.compute_us * 1.05 else "balanced")
    return t.bottleneck == want


def identity_suite(profile: cm.OpProfile) -> None:
    print("\n== decision identity + term closure (randomised) ==")
    table = cm.pack_coeff_table(profile, profile.block_ms())
    rng = random.Random(20261208)
    n_ok = n_guard = n_narrow = 0
    terms_ok = 0
    for it in range(300):
        if it % 10 == 0:
            # one row per active expert: mean rows/expert < 2, so the tall-tile
            # narrow guard must drop every BM > 32 candidate
            e = rng.randint(8, 40)
            rows = [[e, e] + [e] * len(table.bms) + [0, 0, 1, e, 0, e]
                    for _ in range(8)]
        else:
            rows = random_rows(rng, 8, table.bms, 64)
        def_bm = rng.choice([None, 16, 64])
        min_gain = rng.choice([None, 0.02, 0.05])
        idx, us, _margin = cm.select_table_rows(
            table, rows, default_block_m=def_bm, min_gain=min_gain)
        e = ex.explain_selection(profile, rows=rows, default_block_m=def_bm, min_gain=min_gain)
        if e.selected_id != idx:
            check(False, f"decision identity: explain={e.selected} selector={table.names[idx]}")
            return
        if abs(e.predicted_us - us) > 1e-9 * max(1.0, us):
            check(False, f"predicted us drift: {e.predicted_us!r} vs {us!r}")
            return
        n_ok += 1
        if e.decision != "cost_min":
            n_guard += 1
        if e.guards["narrow_only"]:
            n_narrow += 1
        if all(check_terms(v) for v in e.variants):
            terms_ok += 1
        sel = [v for v in e.variants if v.rejected == "selected"]
        if len(sel) != 1 or sel[0].name != e.selected:
            check(False, f"exactly one selected candidate (got {[v.name for v in sel]})")
            return
        if any(not v.rejected for v in e.variants):
            check(False, "every non-selected candidate needs a rejection reason")
            return
    check(n_ok == 300, f"300/300 randomised decisions reproduced ({n_ok})")
    check(terms_ok == n_ok, f"term closure on every variant ({terms_ok}/{n_ok})")
    check(n_guard > 0, f"guarded (non cost_min) decisions are exercised ({n_guard}/300)")
    check(n_narrow > 0, f"tall-tile narrow guard is exercised ({n_narrow}/300)")


def margin_suite(profile: cm.OpProfile) -> None:
    print("\n== Top-K margin and rejection text ==")
    table = cm.pack_coeff_table(profile, profile.block_ms())
    rows = [[64, 1280] + [64] * len(table.bms) + [160, 94, 20, 80, 0, 64]]
    e = ex.explain_selection(profile, rows=rows)
    order = sorted(v.total_us for v in e.variants)
    gap = order[1] - order[0] if len(order) > 1 else float("inf")
    top = min(e.variants, key=lambda v: v.total_us)
    check(top.name == e.selected or e.decision != "cost_min",
          f"cheapest candidate is either selected or held by a guard ({top.name}/{e.decision})")
    if e.decision == "cost_min":
        check(abs(e.top1_margin_us - gap) <= 1e-9 * max(1.0, gap),
              f"top-1 margin matches the ranking gap ({e.top1_margin_us:.3f} vs {gap:.3f})")
        check(e.runner_up is not None and e.top1_margin_pct >= 0.0,
              "runner-up and non-negative margin reported")
    reasons = {v.rejected for v in e.variants if v.name != e.selected}
    check(any("slower" in r or "guard" in r or "excluded" in r for r in reasons),
          "rejection reasons name a cause")
    txt = ex.format_text(e)
    check("physical terms" in txt and "candidates" in txt, "text rendering has both sections")
    doc = json.loads(e.to_json())
    check(doc["schema"] == ex.SCHEMA and doc["selected"] == e.selected,
          "JSON rendering round-trips")
    check(doc["variants"][0]["terms"]["bottleneck"] in ("compute", "communicate", "balanced"),
          "JSON carries the bottleneck term")


def zero_cost_suite() -> None:
    print("\n== zero hot-path cost ==")
    code = (
        "import sys;"
        "from weave_moe.mega import costmodel as cm;"
        "print('weave_moe.mega.explain' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                         capture_output=True, text=True, timeout=300)
    check(out.returncode == 0 and out.stdout.strip() == "False",
          f"selector import never pulls in the explanation module ({out.stdout.strip()!r})")
    src = (ROOT / "weave_moe" / "mega" / "periodic.py").read_text(encoding="utf-8")
    check("explain" not in src and "SelectionExplanation" not in src,
          "periodic selection path does not mention the explanation API")


def cli_suite() -> None:
    print("\n== weave-moe explain CLI (CPU only) ==")
    prof = sorted((ROOT / "weave_moe" / "mega" / "profiles").glob(
        "op__gfx942_amd_instinct_mi308x_80cu_ep8__*.json"))
    check(bool(prof), f"a bundled MI308X profile exists ({len(prof)} profiles)")
    if not prof:
        return
    p = next((x for x in prof if "E512_K10_H8192_I2048" in x.name), prof[0])
    out = subprocess.run([sys.executable, "-m", "weave_moe.cli", "explain",
                          "--profile", str(p), "--tokens", "1024",
                          "--routing", "zipf:1.2", "--json"],
                         cwd=str(ROOT), capture_output=True, text=True, timeout=300)
    check(out.returncode == 0, f"CLI exit 0 (stderr={out.stderr.strip()[:200]!r})")
    if out.returncode != 0:
        return
    doc = json.loads(out.stdout)
    check(doc["schema"] == ex.SCHEMA, "CLI emits the explanation schema")
    check(doc["selected"] in [v["name"] for v in doc["variants"]], "CLI selected variant is a candidate")
    check(len(doc["features"]) == int(doc["model"]["ep"]),
          "CLI reports one feature row per rank")
    check(doc["variants"][0]["terms"]["compute_us"] > 0.0, "CLI prints physical terms")
    out2 = subprocess.run([sys.executable, "-m", "weave_moe.cli", "explain",
                           "--profile", str(p), "--tokens", "1024"],
                          cwd=str(ROOT), capture_output=True, text=True, timeout=300)
    check(out2.returncode == 0 and "physical terms" in out2.stdout,
          "CLI human rendering works")
    out3 = subprocess.run([sys.executable, "-m", "weave_moe.cli", "explain",
                           "--profile", str(p), "--tokens", "16", "--routing", "hot:0.9"],
                          cwd=str(ROOT), capture_output=True, text=True, timeout=300)
    check(out3.returncode == 0, "CLI accepts a hot-expert routing preview")


def main() -> int:
    profile = make_profile()
    identity_suite(profile)
    margin_suite(profile)
    zero_cost_suite()
    cli_suite()
    status = "PASS" if FAILURES == 0 else "FAIL"
    print(f"\n[{status}] selection explanation: {CHECKS - FAILURES}/{CHECKS} checks passed")
    return 0 if FAILURES == 0 else 1


if __name__ == "__main__":
    sys.exit(main())