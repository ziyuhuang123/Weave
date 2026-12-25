"""Coefficient-table, feature-matrix and table-selector parity contracts."""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _runtime_selector_helpers import (  # noqa: E402
    B300, E, FakeBuffer, H, I, K, M, MMA, REPO, SHARED, cm, feat, install, make_profile, make_selector,
    uniform_topk, write_profile,
)


class SelectorTests(unittest.TestCase):
    def test_d11_no_runtime_c_compilation(self):
        src = (REPO / "weave_moe" / "costmodel" / "model.py").read_text(encoding="utf-8")
        for bad in ("_get_c_selector", "ffast-math", "dlopen", "ctypes", "weave_cm_select"):
            self.assertNotIn(bad, src)

    def test_d12_single_cost_formula_and_single_fit(self):
        for dead in ("_cost_terms", "select_raw_features", "fit_variant_features",
                     "fit_variant_roofline_group", "_C_SELECT_SRC", "pi_us"):
            self.assertFalse(hasattr(cm, dead), dead)
        self.assertTrue(hasattr(cm, "fit_variant_roofline"))
        self.assertFalse(hasattr(cm, "fit_variant"))
        self.assertTrue(hasattr(cm, "rank_cost_us"))

    def test_select_matrix_matches_select_features(self):
        rng = random.Random(11)
        prof = make_profile()
        prof.variants.append(cm.Variant("bm64hot", {"WEAVE_GEMM1_CONFIG": "64"}, 64,
                                        t0_us=3.0, tau_us=9.0, gamma_us=0.03, hot_us=0.004))
        bms = tuple(prof.block_ms())
        for _ in range(60):
            world = 4
            hists = [[rng.choice([0, 1, 5, 63, 64, 65, 200, 4096]) for _ in range(E // world)]
                     for _ in range(world)]
            feats = cm.features_from_hists(hists, bms)
            for j in range(world):
                feats[j]["r_in"] = rng.randrange(0, 500)
                feats[j]["u_in"] = rng.randrange(0, 500)
            rows = [[f["experts"], f["rows"], *[f["k_tiles"][bm] for bm in bms],
                     f["r_in"], f["u_in"], f["hot_rows"]] for f in feats]
            env_a, name_a, us_a = cm.select_matrix(prof, rows, bms)
            env_b, preds = cm.select_features(prof, feats)
            self.assertEqual(name_a, preds[0].variant)
            self.assertEqual(env_a, env_b)
            self.assertAlmostEqual(us_a, preds[0].us, delta=1e-9)

    def test_hot_us_term_is_used_by_the_selector(self):
        # Two otherwise identical variants; the FIRST one carries the hot-expert
        # penalty.  Without the hot_us term the first would win every tie, so
        # picking the second proves the term reaches the selector.
        env = {"WEAVE_GEMM1_CONFIG": "64:16:128"}
        prof = cm.OpProfile(
            B300.hw_id,
            {"E": E, "K": K, "H": H, "I": I, "shared": SHARED, "mma_type": MMA, "ep": 4},
            {},
            [cm.Variant("hot_penalised", dict(env), 64, t0_us=4.0, tau_us=10.0,
                        gamma_us=0.05, hot_us=0.05),
             cm.Variant("plain", dict(env), 64, t0_us=4.0, tau_us=10.0, gamma_us=0.05)])
        bms = tuple(prof.block_ms())
        flat = [[0, 1] for _ in range(4096)]
        feats = cm.features_from_topk(flat, E, 4, bms)
        rows = [[f["experts"], f["rows"], *[f["k_tiles"][bm] for bm in bms],
                 f.get("r_in", 0), f.get("u_in", 0), f["hot_rows"]] for f in feats]
        _, name, _ = cm.select_matrix(prof, rows, bms)
        self.assertEqual(name, "plain")
        self.assertEqual(cm.select_features(prof, feats)[1][0].variant, "plain")
        self.assertGreater(max(f["hot_rows"] for f in feats), 0)
        # With the coefficient zeroed the two are identical and the tie goes to
        # the first candidate, confirming the term (not the ordering) decided it.
        prof.variants[0].hot_us = 0.0
        self.assertEqual(cm.select_matrix(prof, rows, bms)[1], "hot_penalised")

    def test_select_matrix_include_env_false_skips_cta0_resolution(self):
        from unittest import mock
        prof = make_profile()
        bms = tuple(prof.block_ms())
        feats = cm.features_from_hists([[16, 16]] * 4, bms)
        rows = [[f["experts"], f["rows"], *[f["k_tiles"][bm] for bm in bms],
                 0, 0, f["hot_rows"]] for f in feats]
        with mock.patch.object(cm, "cta0_env_for_profile",
                               side_effect=AssertionError("must not resolve CTA-0 when include_env=False")):
            env_out, name_out, us_out = cm.select_matrix(prof, rows, bms, include_env=False)
        self.assertEqual(env_out, {})
        self.assertIn(name_out, {v.name for v in prof.variants})
        self.assertGreater(us_out, 0.0)

    def test_scaled_select_table_vec_matches_scaled_vec_and_v2_skips_cta0(self):
        prof = make_profile()
        table = cm.pack_coeff_table(prof, tuple(prof.block_ms()))
        raw = [10, 3, 25, 0, 7, 19, 2, 14, 18, 22, 15, 25, 9, 11, 8, 12]
        with install():
            for ratio in (0.25, 0.5, 1.0, 2.0, 4.0):
                scaled = M["periodic"]._scaled_vec(raw, ratio)
                ref = cm.select_table_vec(table, scaled, E, 4)
                got = cm.select_table_vec(table, raw, E, 4, scale=ratio)
                self.assertEqual(got, ref, f"ratio={ratio}")
        # v2 profiles must not inject unused WEAVE_CTA0_* knobs
        prof_v2 = cm.OpProfile(
            B300.hw_id,
            {"E": E, "K": K, "H": H, "I": I, "shared": SHARED, "mma_type": MMA, "ep": 4, "kernel_base": "v2"},
            {}, prof.variants,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, prof_v2)
            s = make_selector(path, lag=1)
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            buf.kernel_base = "v2"
            loaded = s._load_profile(B300, buf, MMA)
            self.assertIsNotNone(loaded)
            for vcfg in loaded.variant_configs.values():
                self.assertFalse(any(k.startswith("WEAVE_CTA0_") for k in vcfg.to_env_dict()))

        # auto_grow pipeline starts compact and expands seamlessly past initial capacity
        buf_g = FakeBuffer(uniform_topk(16), E, 4, 0)
        with install(all_reduce=lambda v, op=None, group=None: None):
            pg = feat.BatchedFeaturePipeline(buf_g, capacity=2, auto_grow=True)
            for idx in range(5):
                pg.extract(idx, buf_g, 16)
            self.assertGreaterEqual(pg.capacity, 5)
            self.assertEqual(pg._active_sites, 5)
            pg.flush(buf_g.group)
            self.assertEqual(sum(r[1] for r in pg.rows(4, tuple(prof.block_ms()))), 16 * K)

    def test_commit9_adtab_dedup_reduces_h20_table_with_zero_bit_parity(self):
        """Deduplicating IEEE-754 bit-identical adtab slices in pack_hw_table shrinks
        H20 EP8 v1 to <=12 unique LUTs while preserving 0-bit exact selection parity."""
        import array
        from weave_moe.costmodel import model as real_cm

        prof_dir = REPO / "weave_moe" / "costmodel" / "profiles"
        hw_doc = json.loads((prof_dir / "hw__sm90_nvidia_h20_78sm_ep8.json").read_text(encoding="utf-8"))
        hm_doc = json.loads((prof_dir / "hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8__v1.json").read_text(encoding="utf-8"))
        hw = real_cm.HwProfile.from_dict(hw_doc)
        hp = real_cm.HwParams.from_dict(hm_doc)
        dims = {"E": 256, "K": 8, "H": 2048, "I": 512, "ep": 8, "mma_type": "fp8xfp8", "shared": 0}
        variants = real_cm.filter_legal_variants(real_cm.variants_from_doc(hm_doc), dims, hw.family)
        dedup_tbl = real_cm.pack_hw_table(hp, hw, variants, dims)
        # Verify meaningful dedup (45 H20 variants -> <=12 unique adtab offsets).
        ad_offs = {
            int(dedup_tbl.meta_buf[real_cm.HW_META_HEADER + i * real_cm.HW_META_STRIDE + 3])
            for i in range(dedup_tbl.num_variants)
        }
        self.assertGreaterEqual(dedup_tbl.num_variants, 30)
        self.assertLessEqual(len(ad_offs), 12)
        # Build explicit non-deduplicated reference table and verify 0-bit exact match.
        raw_adtab = array.array("d")
        raw_meta = array.array(dedup_tbl.meta_buf.typecode, dedup_tbl.meta_buf)
        for i, v in enumerate(variants):
            c = real_cm.rank_coeffs(v, dims, hp, hw)
            raw_meta[real_cm.HW_META_HEADER + i * real_cm.HW_META_STRIDE + 3] = len(raw_adtab)
            raw_adtab.extend(c["adtab"])
        raw_tbl = real_cm.HwTable(
            bms=dedup_tbl.bms, names=dedup_tbl.names, params_buf=dedup_tbl.params_buf,
            meta_buf=raw_meta, adtab_buf=raw_adtab, num_variants=dedup_tbl.num_variants,
            default_idx=dedup_tbl.default_idx, layout=dedup_tbl.layout,
            world=dedup_tbl.world, epr=dedup_tbl.epr)
        self.assertLess(len(dedup_tbl.adtab_buf), len(raw_tbl.adtab_buf))
        for vec in ([1] * 256 + [28] * 8 + [24] * 8,
                    [32] * 256 + [896] * 8 + [768] * 8,
                    [400 if e % 32 == 0 else (4 if e % 3 == 0 else 0) for e in range(256)] + [512] * 8 + [320] * 8):
            r_dedup = real_cm.select_hw_table_vec(dedup_tbl, vec, 256, 8)
            r_raw = real_cm.select_hw_table_vec(raw_tbl, vec, 256, 8)
            self.assertEqual(r_dedup, r_raw)


if __name__ == "__main__":
    unittest.main()
