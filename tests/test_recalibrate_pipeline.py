"""CPU-only tests for the one-command resumable recalibration, validation, report, and bundling pipeline."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from weave_moe.mega import costmodel as cm  # noqa: E402
from weave_moe.mega import fingerprint as fp  # noqa: E402
from weave_moe.mega import recalibrate as rc  # noqa: E402
from weave_moe import cli as weave_cli  # noqa: E402


def _fake_hw_doc(hw: fp.HardwareFingerprint) -> Dict:
    return {
        "schema": cm.HW_SCHEMA,
        "hw_id": hw.hw_id,
        "family": hw.family,
        "num_sms": hw.num_sms,
        "b_hbm_gbps": 4000.0,
        "b_copy_gbps": 2500.0,
        "l_peer_us": 0.5,
        "l_flag_us": 0.9,
        "b_w_gbps": {"1024": 10.0, "2048": 20.0},
        "b_in_gbps": {"4": [[16, 150.0], [hw.num_sms, 200.0]]},
        "b_out_gbps": {"4": [[16, 150.0], [hw.num_sms, 200.0]]},
        "source": {"device": hw.device_name},
    }


def _fake_op_doc(hw: fp.HardwareFingerprint, model_name: str, mma: str, *,
                 point_kinds: Sequence[str] = ("grid", "comm", "k_hot"),
                 extra_method: Dict = None) -> Dict:
    E, K, H, I = fp.resolve_model_preset(model_name)
    pts = [{"kind": k, "S": 1536, "feat": {"experts": 8, "rows": 64, "k_tiles": {"64": 8}}, "us": {"bm64": 50.0}}
           for k in point_kinds]
    method = {"design": "roofline", "points": pts, "hw_profile": f"/tmp/cache/hw__{hw.hw_id}.json"}
    if extra_method:
        method.update(extra_method)
    return {
        "schema": cm.OP_SCHEMA,
        "hw_id": hw.hw_id,
        "model": {"E": E, "K": K, "H": H, "I": I, "shared": 0, "mma_type": mma, "ep": hw.ep},
        "base_env": {},
        "variants": [
            {"name": "bm64", "env": {"WEAVE_GEMM1_CONFIG": "64:16", "WEAVE_GEMM2_CONFIG": "64:16"},
             "block_m": 64, "t0_us": 45.0, "tau_us": 1.8, "tau_extra_us": 0.6, "gamma_us": 0.012,
             "fit": {"rms_rel": 0.015}},
            {"name": "bm128", "env": {"WEAVE_GEMM1_CONFIG": "128:32", "WEAVE_GEMM2_CONFIG": "128:32"},
             "block_m": 128, "t0_us": 48.0, "tau_us": 1.9, "tau_extra_us": 0.4, "gamma_us": 0.012,
             "fit": {"rms_rel": 0.015}},
        ],
        "method": method,
    }


def _fake_val_doc(n_cells: int, gm: float, max_reg: float, cd: float) -> Dict:
    return {
        "schema": "weave_costmodel_bench/v1",
        "cells": [{"S": 2048, "routing": "zipf:1.2"} for _ in range(n_cells)],
        "summary": {
            "n_cells": n_cells,
            "geomean_model_over_oracle": gm,
            "max_regret": max_reg,
            "geomean_model_over_compiled_default": cd,
        },
    }


class RecalibratePipelineTests(unittest.TestCase):
    def test_dry_run_12_models_across_all_3_platforms_and_precision_gating(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Blackwell EP4: 12 models x 3 precisions = 36 pairs; ONLY qwen3-30b-a3b + fp4xfp4 skipped -> 35 pairs!
            hw_bw = rc.default_fingerprint_for_target("blackwell", 4)
            plan_bw = rc.build_plan(
                hw=hw_bw, models=rc.resolve_model_list("all"),
                precisions=rc.resolve_precision_list("auto", "blackwell"),
                work_dir=root / "bw", bundle_dir=root / "bundle",
            )
            self.assertEqual(len(plan_bw.pairs), 35)
            self.assertEqual(len(plan_bw.skipped), 1)
            self.assertEqual((plan_bw.skipped[0]["model"], plan_bw.skipped[0]["precision"]),
                             ("qwen3-30b-a3b", "fp4xfp4"))
            # 1 hwprobe + 35 calibrate + 35 validate_holdout = 71 segments
            self.assertEqual(len(plan_bw.segments), 71)

            # Hopper EP8: 12 models x 1 precision = 12 pairs, 0 skipped -> 1 + 12 + 12 = 25 segments
            hw_h20 = rc.default_fingerprint_for_target("hopper", 8)
            plan_h20 = rc.build_plan(
                hw=hw_h20, models=rc.resolve_model_list("all"),
                precisions=rc.resolve_precision_list("auto", "hopper"),
                work_dir=root / "h20", bundle_dir=root / "bundle",
            )
            self.assertEqual(len(plan_h20.pairs), 12)
            self.assertEqual(len(plan_h20.skipped), 0)
            self.assertEqual(len(plan_h20.segments), 25)

            # CDNA3 EP8: 12 models x 1 precision = 12 pairs, 0 skipped, advisory on 6 OSS shapes
            hw_amd = rc.default_fingerprint_for_target("cdna3", 8)
            plan_amd = rc.build_plan(
                hw=hw_amd, models=rc.resolve_model_list("all"),
                precisions=rc.resolve_precision_list("auto", "cdna3"),
                work_dir=root / "amd", bundle_dir=root / "bundle",
            )
            self.assertEqual(len(plan_amd.pairs), 12)
            self.assertEqual(sum(1 for p in plan_amd.pairs if p["advisory"]), 6)

            # Dry run wraps every GPU segment with --gpu-lock-cmd and rejects > 1200s cap
            dry = rc.run_pipeline(plan_h20, max_segment_s=900,
                                  gpu_lock_cmd="flock /tmp/wv_test.lock", dry_run=True)
            self.assertTrue(dry["dry_run"])
            self.assertEqual(dry["segments"][0]["cmd"][:2], ["flock", "/tmp/wv_test.lock"])
            with self.assertRaises(ValueError):
                rc.run_pipeline(plan_h20, max_segment_s=1201, dry_run=True)

    def test_end_to_end_crash_resume_timeout_report_and_bundling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hw = rc.default_fingerprint_for_target("blackwell", 4)
            plan = rc.build_plan(
                hw=hw,
                models=["qwen3-235b", "qwen3-30b-a3b"],
                precisions=["fp8xfp4", "fp4xfp4"],
                work_dir=root / "work",
                bundle_dir=root / "bundle",
                include_ref=True,
            )
            # 3 legal pairs: (qwen3-235b, fp8xfp4), (qwen3-235b, fp4xfp4), (qwen3-30b-a3b, fp8xfp4);
            # (qwen3-30b-a3b, fp4xfp4) skipped!
            self.assertEqual(len(plan.pairs), 3)
            self.assertEqual(len(plan.skipped), 1)

            seen_cmds: List[Tuple[List[str], int]] = []
            fail_once = {"hit": False}

            def fake_runner(cmd: Sequence[str], timeout_s: int, cwd=None):
                seen_cmds.append((list(cmd), int(timeout_s)))
                out_idx = list(cmd).index("--out") + 1
                out_p = Path(cmd[out_idx])
                # Simulate a timeout on the 3rd segment (validate_holdout of first model) on run #1
                if len(seen_cmds) == 3 and not fail_once["hit"]:
                    fail_once["hit"] = True
                    return 124, "simulated timeout", True
                if any("hwprobe" in c for c in cmd):
                    cm.save_json(_fake_hw_doc(hw), out_p)
                elif any("costmodel_calibrate" in c for c in cmd):
                    m_name = cmd[list(cmd).index("--model") + 1]
                    mma = cmd[list(cmd).index("--precision") + 1]
                    cm.save_json(_fake_op_doc(hw, m_name, mma), out_p)
                else:
                    # Make (qwen3-30b-a3b, fp8xfp4) FAIL holdout gate (max_regret=8%) to test selective bundling
                    m_name = cmd[list(cmd).index("--model") + 1]
                    is_ref = "ref24__" in out_p.name
                    if is_ref:
                        cm.save_json(_fake_val_doc(24, 1.008, 0.031, 0.96), out_p)
                    elif m_name == "qwen3-30b-a3b":
                        cm.save_json(_fake_val_doc(9, 1.025, 0.080, 1.01), out_p)
                    else:
                        cm.save_json(_fake_val_doc(9, 1.005, 0.018, 0.97), out_p)
                return 0, "", False

            # Run 1: segment #3 times out; all other segments complete and checkpoint to state.json
            res1 = rc.run_pipeline(
                plan, max_segment_s=600, gpu_lock_cmd="flock /tmp/wv.lock",
                resume=True, runner=fake_runner,
            )
            self.assertEqual(len(res1["failed"]), 1)
            self.assertEqual(res1["holdout_summary"]["passed"], 1)  # 1 timed out, 1 failed gate, 1 passed
            self.assertTrue(all(cmd[:2] == ["flock", "/tmp/wv.lock"] and ts == 600 for cmd, ts in seen_cmds))

            # Run 2 (Resume): ONLY the 1 previously timed-out segment should re-execute; all others reused!
            n_before_resume = len(seen_cmds)
            res2 = rc.run_pipeline(
                plan, max_segment_s=600, gpu_lock_cmd="flock /tmp/wv.lock",
                resume=True, runner=fake_runner,
            )
            self.assertEqual(len(seen_cmds) - n_before_resume, 1)
            self.assertEqual(res2["failed"], [])
            self.assertEqual(len(res2["reused"]), len(plan.segments) - 1)
            self.assertEqual(res2["holdout_summary"]["passed"], 2)
            self.assertEqual(res2["holdout_summary"]["total"], 3)

            # Verify report.md strictly separates Holdout 9 from Ref 24 and lists method.points[].kind
            rep_md = Path(res2["report_md"]).read_text(encoding="utf-8")
            self.assertIn("## Holdout 9 Gate Results", rep_md)
            self.assertIn("## Calibration Point Provenance (`method.points[].kind`)", rep_md)
            self.assertIn("`k_hot`=1", rep_md)
            self.assertIn("## Reference 24 Diagnostic Results", rep_md)
            self.assertIn("## Skipped Unsupported `(Model, Precision)` Pairs", rep_md)

            # Verify bundling wrote hw + ONLY the 2 passing OpProfiles (stripped points, clean hw_id)
            bundled = res2["bundle"]["written"]
            self.assertEqual(len(bundled), 3)  # 1 hw + 2 passing ops
            self.assertEqual(len(res2["bundle"]["skipped"]), 1)  # qwen3-30b-a3b failed gate
            for fn in bundled:
                p = root / "bundle" / fn
                self.assertTrue(p.is_file())
                doc = json.loads(p.read_text(encoding="utf-8"))
                self.assertEqual(doc["hw_id"], hw.hw_id)
                if doc["schema"] == cm.OP_SCHEMA:
                    self.assertNotIn("points", doc["method"])
                    self.assertIn("k_hot", doc["method"]["calibration_point_kinds"])

    def test_pipeline_rejects_natural_points_hw_mismatch_and_sanitization_leaks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hw = rc.default_fingerprint_for_target("hopper", 8)
            plan = rc.build_plan(
                hw=hw, models=["qwen3.5-35b"], precisions=["fp8xfp8"],
                work_dir=root / "work", bundle_dir=root / "bundle",
                stages=["calibrate", "report"],
            )

            # 1. Calibration outputting a 'natural' point MUST fail the synthetic-only gate
            def bad_natural_runner(cmd, timeout_s, cwd=None):
                out_p = Path(cmd[list(cmd).index("--out") + 1])
                cm.save_json(_fake_op_doc(hw, "qwen3.5-35b", "fp8xfp8",
                                          point_kinds=("grid", "natural")), out_p)
                return 0, "", False

            res = rc.run_pipeline(plan, runner=bad_natural_runner, run_bundle=False)
            self.assertEqual(len(res["failed"]), 1)
            rep = json.loads(Path(res["report_json"]).read_text(encoding="utf-8"))
            self.assertFalse(rep["calibration"][0]["purely_synthetic"])
            self.assertIn("natural", rep["calibration"][0]["bad_kinds"])

            # 2. Bundling rejects hw_id mismatch and internal SKU / path leakage
            wrong_hw_doc = _fake_op_doc(hw, "qwen3.5-35b", "fp8xfp8")
            wrong_hw_doc["hw_id"] = "sm103_nvidia_b300_148sm_ep4"
            with self.assertRaises(ValueError):
                rc._canonicalize_for_bundle(wrong_hw_doc, hw)

            # Split literals so the leak fixtures carry the forbidden text at runtime
            # without spelling it in shipped source (same convention as scripts/release.py).
            leaky_doc = _fake_op_doc(hw, "qwen3.5-35b", "fp8xfp8",
                                     extra_method={"note": "/home/" + "alice/secret_run"})
            with self.assertRaises(ValueError):
                rc._canonicalize_for_bundle(leaky_doc, hw)

            sku_leak = _fake_op_doc(hw, "qwen3.5-35b", "fp8xfp8",
                                    extra_method={"note": "L" + "20X_sample"})
            with self.assertRaises(ValueError):
                rc._canonicalize_for_bundle(sku_leak, hw)

    def test_cli_recalibrate_dry_run_entrypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = weave_cli.main([
                "recalibrate", "--family", "blackwell", "--ep", "4",
                "--models", "oss", "--work-dir", tmp, "--dry-run",
            ])
            self.assertEqual(code, 0)

    def test_validation_fails_closed_when_the_bench_harness_is_not_installed(self):
        # tests/ is pruned from the sdist and excluded from the wheel, so an installed
        # copy resolves repo_root to site-packages and has no bench_costmodel_e2e.py.
        hw = rc.default_fingerprint_for_target("blackwell", 4)
        kw = dict(hw=hw, models=["qwen3.5-35b"], precisions=["fp8xfp4"])
        with tempfile.TemporaryDirectory() as tmp:
            site_packages = Path(tmp) / "site-packages"
            site_packages.mkdir()
            for stages in (None, ["hwprobe", "calibrate", "validate_holdout"],
                           ["validate_ref"]):
                with self.assertRaises(FileNotFoundError) as caught:
                    rc.build_plan(work_dir=Path(tmp) / "w", bundle_dir=Path(tmp) / "b",
                                  repo_root=site_packages, stages=stages, **kw)
                msg = str(caught.exception)
                self.assertIn("bench_costmodel_e2e.py", msg)
                self.assertIn("--repo-root", msg)
                self.assertIn("--stages", msg)

            # Calibration-only planning must still work from an installed copy.
            plan = rc.build_plan(work_dir=Path(tmp) / "w", bundle_dir=Path(tmp) / "b",
                                 repo_root=site_packages,
                                 stages=["hwprobe", "calibrate", "report", "bundle"], **kw)
            self.assertEqual([s.stage for s in plan.segments], ["hwprobe", "calibrate"])

            # --repo-root pointing at a checkout restores the validation segments.
            plan = rc.build_plan(work_dir=Path(tmp) / "w", bundle_dir=Path(tmp) / "b",
                                 repo_root=REPO, stages=["validate_holdout"], **kw)
            self.assertEqual([s.stage for s in plan.segments], ["validate_holdout"])
            self.assertIn(str(REPO / "tests" / "bench_costmodel_e2e.py"),
                          plan.segments[0].cmd)

    def test_holdout_gate_separates_unmeasured_from_overshoot(self):
        good = rc.evaluate_holdout_gate(_fake_val_doc(9, 1.01, 0.04, 0.99))
        self.assertTrue(good["pass"], good["reasons"])

        over = rc.evaluate_holdout_gate(_fake_val_doc(9, 1.05, 0.04, 0.99))
        self.assertFalse(over["pass"])
        self.assertIn("geomean_model_over_oracle=1.05 > 1.02", over["reasons"])

        # An unmeasured metric must still fail closed, but not claim an overshoot.
        missing = rc.evaluate_holdout_gate({"summary": {"n_cells": 9}})
        self.assertFalse(missing["pass"])
        self.assertEqual(len(missing["reasons"]), 3)
        for name in ("geomean_model_over_oracle", "max_regret",
                     "geomean_model_over_compiled_default"):
            hit = [r for r in missing["reasons"] if r.startswith(name)]
            self.assertEqual(len(hit), 1, missing["reasons"])
            self.assertIn("not measured", hit[0])
            self.assertNotIn(">", hit[0])

    def test_cli_recalibrate_accepts_repo_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = weave_cli.main([
                "recalibrate", "--family", "blackwell", "--ep", "4",
                "--models", "qwen3.5-35b", "--precisions", "fp8xfp4",
                "--work-dir", tmp, "--dry-run", "--repo-root", str(REPO),
            ])
            self.assertEqual(code, 0)

    def test_cli_recalibrate_reports_a_missing_harness_without_a_traceback(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as tmp:
            site_packages = Path(tmp) / "site-packages"
            site_packages.mkdir()
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = weave_cli.main([
                    "recalibrate", "--family", "blackwell", "--ep", "4",
                    "--models", "qwen3.5-35b", "--precisions", "fp8xfp4",
                    "--work-dir", tmp, "--dry-run", "--repo-root", str(site_packages),
                ])
            self.assertEqual(code, 2)
            self.assertIn("--repo-root", err.getvalue())
            self.assertNotIn("Traceback", err.getvalue())


if __name__ == "__main__":
    unittest.main()
