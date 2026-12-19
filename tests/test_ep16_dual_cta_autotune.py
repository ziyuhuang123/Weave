#!/usr/bin/env python3
"""CPU-only regression tests for the DUAL_CTA calibrated-LUT export and selector."""
from __future__ import annotations

import importlib.util
import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTOTUNE = (ROOT / "weave_moe" / "include" / "deep_gemm" / "impls" / "amd" /
            "ep16" / "dual_cta" / "dual_cta_autotune.py")

spec = importlib.util.spec_from_file_location("weave_dual_cta_autotune_test", AUTOTUNE)
assert spec is not None and spec.loader is not None
dual_cta_autotune = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = dual_cta_autotune
spec.loader.exec_module(dual_cta_autotune)


class DualCtaAutotuneTest(unittest.TestCase):
    def setUp(self) -> None:
        self.topo = dual_cta_autotune.Cdna3Topology(
            gcn_arch="gfx942", num_cus=80, num_xcds=4,
            l2_bytes_per_xcd=4 * 1024 * 1024, ep_world=16,
            nic_gbps_per_gpu=200.0,
        )
        self.winners = {
            128: {"co_name": "dual_cta_128.co", "knobs": {"WEAVE_V_HEAD": "25"}},
            16: {"co_name": "dual_cta_16.co", "knobs": {"WEAVE_V_HEAD": "0"}},
            1024: {"co_name": "dual_cta_1024.co", "knobs": {"WEAVE_V_HEAD": "64"}},
        }

    def export(self):
        return dual_cta_autotune.export_calibrated_lut(self.topo, "qwen-test", self.winners)

    def test_export_omits_unused_runtime_thresholds(self) -> None:
        lut = self.export()
        self.assertNotIn("runtime_thresholds", lut)
        self.assertNotIn(
            "thresholds", inspect.signature(dual_cta_autotune.export_calibrated_lut).parameters)
        self.assertEqual(list(lut["buckets"]), ["16", "128", "1024"])
        self.assertEqual(lut["topology"]["pathb_grid"], 160)
        self.assertEqual(lut["topology"]["pathb_block"], 256)

    def test_selector_keeps_ceiling_bucket_semantics(self) -> None:
        selector = dual_cta_autotune.Cdna3RuntimeLutSelector(self.export())
        for size in (0, 1, 16):
            self.assertEqual(selector.select(size)["co_name"], "dual_cta_16.co")
        for size in (17, 128):
            self.assertEqual(selector.select(size)["co_name"], "dual_cta_128.co")
        for size in (129, 1024):
            self.assertEqual(selector.select(size)["co_name"], "dual_cta_1024.co")
        self.assertEqual(selector.select(4096)["co_name"], "dual_cta_1024.co")

    def test_legacy_runtime_thresholds_field_is_ignored(self) -> None:
        legacy = self.export()
        legacy["runtime_thresholds"] = {
            "dedup_min_saved_rows": 1,
            "comm_scatter_min_rows": 2,
            "skew_rgs_ratio": 99.0,
        }
        with tempfile.TemporaryDirectory(prefix="dual_cta_lut_test_") as tmp:
            path = Path(tmp) / "legacy_lut.json"
            path.write_text(json.dumps(legacy), encoding="utf-8")
            selector = dual_cta_autotune.Cdna3RuntimeLutSelector.from_json(path)
        self.assertFalse(hasattr(selector, "thresholds"))
        self.assertEqual(selector.select(17)["co_name"], "dual_cta_128.co")
        self.assertEqual(selector.select(4096)["co_name"], "dual_cta_1024.co")


if __name__ == "__main__":
    unittest.main()
