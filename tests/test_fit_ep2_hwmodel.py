from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import fit_ep2_hwmodel as fit  # noqa: E402


class PureFormulaValidationTests(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads((REPO / fit.Path(
            "weave_moe/mega/profiles/hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2.json")).read_text())
        self.hw = fit.cm.load_hw_profile(REPO / "weave_moe/mega/profiles/hw__sm103_nvidia_b300_148sm_ep2.json")
        self.hp = fit.hm.HwParams.from_dict(self.doc)
        self.dims = dict(E=512, K=10, H=8192, I=2048, shared=0,
                         mma_type="fp8xfp4", ep=2, kernel_base="v2")
        self.variants = fit._variants(self.doc, self.dims)

    def _cell(self):
        vec = [10] * 512 + [2560, 2560, 1280, 1280]
        feats = fit._features(vec, self.dims, fit.hm._distinct_bms(self.variants))
        measured = {v.name: fit.hm.predict_features(v, feats, self.dims, self.hp, self.hw)
                    for v in self.variants}
        measured["default"] = min(measured.values())
        return {"model": "qwen38", "phase": "decode", "size": 256, "S": 512,
                "offset": 8192, "source_offset": 8192,
                "dims": self.dims, "vec": vec, "measured": measured,
                "source": "synthetic", "sha256": "0"}

    def test_exact_formula_predictions_have_perfect_rank_and_zero_regret(self):
        result = fit.evaluate([self._cell()], self.doc, self.hp, self.hw, 0.0)
        self.assertTrue(result["summary"]["pass"])
        # Spearman rho on exactly-reproduced predictions is 1 up to float summation order.
        self.assertAlmostEqual(result["summary"]["candidate_rho_min"], 1.0, places=12)
        self.assertEqual(result["summary"]["regret_max"], 0.0)
        self.assertEqual(result["summary"]["candidate_median_abs_err"], 0.0)

    def test_missing_any_legal_candidate_is_rejected(self):
        cell = self._cell()
        cell["measured"].pop(self.variants[-1].name)
        with self.assertRaisesRegex(ValueError, "incomplete measured candidate set"):
            fit.evaluate([cell], self.doc, self.hp, self.hw, 0.0)

    def test_calibration_table_has_aligned_variants_and_point_width(self):
        import tempfile
        from weave_moe.mega import measured as ms
        with tempfile.TemporaryDirectory() as td:
            paths = fit.write_measured_tables({"qwen38": [self._cell()]}, self.doc, Path(td))
            doc = json.loads(Path(paths["qwen38"]).read_text())
        self.assertEqual(len(doc["points"]), 1)
        self.assertEqual(len(doc["points"][0]["us"]), len(doc["variants"]))
        self.assertEqual(doc["variants"][-1]["n"], "compiled_default")
        self.assertEqual(doc["provenance"]["calibration_offsets"], [8192])
        ms.MeasuredTable(doc, Path("test.json"))


if __name__ == "__main__":
    unittest.main()
