"""Variant-set legality, calibration design and selector-agreement tests."""

from __future__ import annotations

import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _costmodel_helpers import (  # noqa: E402
    B300, H20, REPO, cc, cfgmod, cm, feat, fp, op_profile,
)


class CostModelTests(unittest.TestCase):
    def _v2(self, g1="0", g2="0"):
        env = {"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2}
        return cfgmod.static_legal(env, "blackwell", row_bytes=4096,
                                   mma_type="fp8xfp4", intermediate_hidden=768)

    def test_blackwell_v2_candidate_m_and_48(self):
        for bm in (16, 32, 64, 80, 96, 128, 160, 192, 240, 256, 48):
            for legs in ((str(bm), "0"), ("0", str(bm))):
                err = self._v2(*legs)
                self.assertEqual(err is None, bm != 48, (bm, legs, err))

    def test_blackwell_v2_defaults_and_auto(self):
        for legs in (("0", "0"), ("", "auto"), ("auto", "64"), ("240", "auto")):
            self.assertIsNone(self._v2(*legs), legs)
        self.assertIsNone(cfgmod.static_legal({}, "blackwell", mma_type="fp8xfp4"))

    def test_blackwell_v2_requires_matching_m(self):
        self.assertIn("matching BLOCK_M", self._v2("64", "128"))
        self.assertIsNone(self._v2("64", "64"))

    def test_blackwell_v2_accepts_legal_split_store_tiles(self):
        for legs in (("240:24", "240:8"), ("240:8", "240:24"),
                     ("96:24", "96"), ("192:32", "192:48")):
            self.assertIsNone(self._v2(*legs), legs)

    def test_blackwell_v2_rejects_bad_store_tiles(self):
        for legs in (("80:16", "80"), ("80", "80:16"),
                     ("96:7", "96"), ("240:16", "240")):
            self.assertIn("STORE_BLOCK_M", self._v2(*legs))

    def test_blackwell_v2_unknown_m_defers_or_uses_other_leg(self):
        for legs in ((":24", "0"), ("0", ":24"), (":24", "96"), ("96", ":24")):
            self.assertIsNone(self._v2(*legs), legs)
        for legs in ((":24", "80"), ("80", ":24"), (":7", "0"), ("0", ":7")):
            self.assertIn("STORE_BLOCK_M", self._v2(*legs))
        for legs in (("x:8", "0"), ("96:invalid", "96"), ("0", "96:1_6")):
            self.assertIsNotNone(self._v2(*legs))

    def test_blackwell_shared_block_k_must_divide_both_gemms(self):
        def check(g1, g2, intermediate=640):
            env = {"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2}
            return cfgmod.static_legal(env, "blackwell", ep=4, row_bytes=4096,
                                       mma_type="fp8xfp4", intermediate_hidden=intermediate)

        for args in [("16::256", "0"), ("16", "16:8:256"), ("16:8:256", "16:8:256")]:
            self.assertIn("BLOCK_K=256", check(*args))
            self.assertIsNone(check(*args, intermediate=768))
        self.assertIn("matching BLOCK_K", check("16::128", "16::256", 768))
        self.assertIsNone(check("16::128", "16:8:0"))
        self.assertIsNone(check("auto", "16"))

    def test_shipped_blackwell_plans_keep_bk128_for_odd_128_tiles(self):
        for hw_id, ep in (("sm100_nvidia_b200_152sm_ep4", 4),
                          ("sm103_nvidia_b300_148sm_ep2", 2),
                          ("sm103_nvidia_b300_148sm_ep4", 4)):
            with self.subTest(hw=hw_id):
                doc = cm.load_deploy_doc(hw_id, "fp8xfp4", kernel_base="v2")
                variants = cm.variants_from_doc(doc)
                dims = dict(E=256, K=8, H=4096, ep=ep, mma_type="fp8xfp4", kernel_base="v2")

                def names(intermediate):
                    legal = cm.filter_legal_variants(variants, dict(dims, I=intermediate), "blackwell")
                    return {v.name for v in legal}

                aligned = names(768)
                self.assertTrue(any("bk256" in name for name in aligned))
                self.assertEqual(names(640), {name for name in aligned if "bk256" not in name})
                self.assertIn("bm16", names(640))

        def calibration_names(intermediate):
            return {v.name for v in cc.variants_roofline(
                "blackwell", ep=4, row_bytes=4096, mma_type="fp8xfp4",
                model_dims=(256, 8, 4096, intermediate))}

        self.assertIn("bm16+bk256", calibration_names(768))
        self.assertFalse(any("bk256" in name for name in calibration_names(640)))

    def test_roofline_candidates_respect_row_bytes(self):
        hwp = cm.load_hw_profile(REPO / "tests" / "fixtures" / "hw_b300_ep4.json")
        v_3072 = cc.variants_roofline("blackwell", hwp=hwp, ep=4, row_bytes=3072)
        # rp chunks must divide the token row: 2048/4096 do not divide 3072.
        self.assertFalse(any("+rp2048" in v.name or "+rp4096" in v.name for v in v_3072))
        self.assertTrue(any(v.name == "bm192+dw8" for v in v_3072))
        v_4096 = cc.variants_roofline("blackwell", hwp=hwp, ep=4, row_bytes=4096)
        self.assertTrue(any(v.name == "bm192+rp4096" for v in v_4096))
        self.assertTrue(any(v.name == "bm16+rp4096" for v in v_4096))
        self.assertTrue(any(v.name == "bm80+rp4096" for v in v_4096))
        self.assertTrue(any(v.name == "bm192+dw8+rp2048+d128" for v in v_4096))
        # No obsolete v1-only variants (bm256, dedup, RGS, decoupled tiles).
        self.assertFalse(any(v.name == "bm256" for v in v_4096))
        self.assertFalse(any(v.env.get("WEAVE_DEDUP_MODE") == "1" for v in v_4096))
        self.assertFalse(any(v.env.get("WEAVE_READY_GROUP_SIZE", "0") != "0" for v in v_4096))
        self.assertFalse(any(v.name.startswith("dec_") for v in v_4096))
        v_q35 = cc.variants_roofline("blackwell", hwp=hwp, ep=4, row_bytes=2048,
                                     model_dims=(256, 8, 2048, 512))
        self.assertTrue(any(v.name == "bm16+rp2048" for v in v_q35))
        self.assertTrue(any(v.name == "bm192+dw8+rp2048" for v in v_q35))
        self.assertFalse(any("+rp4096" in v.name for v in v_q35))
        v_mm = cc.variants_roofline("blackwell", hwp=hwp, ep=4, row_bytes=6144,
                                    model_dims=(128, 4, 6144, 3072))
        self.assertTrue(any(v.name == "bm192+rp2048" for v in v_mm))
        self.assertFalse(any("+rp4096" in v.name for v in v_mm))
        for v in v_4096:
            self.assertIsNone(cfgmod.static_legal(v.env, "blackwell", ep=4, row_bytes=4096))
            cfgmod.normalize_env(v.env)
        self.assertEqual([v.name for v in cc.variants_roofline("blackwell", only="bm64,bm96")],
                         ["bm64", "bm96"])
        bounds = cc.l0_comm_bounds(hwp, 8192)
        self.assertEqual((bounds["row_in_bytes"], bounds["row_out_bytes"]), (8448, 16384))
        self.assertGreater(bounds["pi_lb_in_us"], 0.0)
        self.assertIsNone(cc.l0_comm_bounds(None, 8192)["pi_lb_in_us"])

    def test_b300_variant_set_excludes_unsafe_combos(self):
        """Every Blackwell v2 fp8xfp4 candidate set must be free of decoupled tiles, RGS,
        obsolete v1-only bm256/dedup, and unsafe 20-warp RP>2048 combinations."""
        hwp = cm.load_hw_profile(REPO / "tests" / "fixtures" / "hw_b300_ep4.json")
        six = ("qwen3.8-2.4t", "qwen3.5-397b", "qwen3.5-122b", "qwen3.5-35b", "minimax-m3", "dskv4-flash")
        for name in six:
            E, K, H, I = fp.MODEL_PRESETS[name]
            row = cfgmod.act_row_bytes(H, "fp8xfp4")
            for ep in (4, 8):
                vs = cc.variants_roofline("blackwell", hw=B300, hwp=hwp, ep=ep, row_bytes=row,
                                          model_dims=(E, K, H, I))
                self.assertTrue(vs, name)
                for v in vs:
                    self.assertEqual(v.block_m, v.bm2(), f"{name} ep{ep} {v.name}: decoupled tile")
                    self.assertNotEqual(v.env.get("WEAVE_SCATTER_WARPS", "0"), "8",
                                        f"{name} ep{ep} {v.name}: WEAVE_SCATTER_WARPS=8")
                    if v.env.get("WEAVE_DISPATCH_WARPS") == "8":
                        self.assertLessEqual(int(v.env.get("WEAVE_REG_PULL_BYTES", "0") or 0), 2048,
                                             f"{name} ep{ep} {v.name}: 20-warp RP>2048")
                    self.assertEqual(v.env.get("WEAVE_READY_GROUP_SIZE", "0"), "0",
                                     f"{name} ep{ep} {v.name}: RGS drops tokens")
                    self.assertIsNone(cfgmod.static_legal(v.env, "blackwell", ep=ep, row_bytes=row),
                                      f"{name} ep{ep} {v.name}")
        vs = cc.variants_roofline("blackwell", hw=B300, hwp=hwp, ep=4, row_bytes=8192,
                                  model_dims=fp.MODEL_PRESETS["qwen3.8-2.4t"])
        names = {v.name for v in vs}
        for want in ("bm16", "bm16+bk256", "bm32+bk256", "bm80+rp4096", "bm192+rp4096",
                     "bm192+dw8+rp2048", "bm192+dw8+rp2048+d128", "bm240+rp4096"):
            self.assertIn(want, names)
        self.assertNotIn("bm192+dedup1", names)

    def test_calibration_design_covers_hot_rank(self):
        """Calibration must include a rank carrying >=2x the mean row count,
        built from a synthetic routing (never a validation routing generator)."""
        six = ("qwen3.8-2.4t", "qwen3.5-397b", "qwen3.5-122b", "qwen3.5-35b", "minimax-m3", "dskv4-flash")
        for name in six:
            E, K, H, I = fp.MODEL_PRESETS[name]
            for world in (4, 8):
                pts = cc.design_roofline(E, K, world, 8192)
                hot = [p for p in pts if p["kind"] == "hotrank"]
                self.assertTrue(hot, f"{name} ep{world}: no hot-rank calibration point")
                ratios = []
                for p in hot:
                    tk, s = cm.grid_topk_hotrank(E, K, world, p["a"], p["t_r"], p["k_hot"], p["hot_rank"])
                    self.assertEqual(s, world * p["t_r"])
                    self.assertLessEqual(s, 8192)
                    for row in tk:
                        self.assertEqual(len(set(row)), K)
                    feats = cm.features_from_topk(tk, E, world, [128])
                    rows = [f["rows"] for f in feats]
                    self.assertEqual(sum(rows), s * K)
                    ratios.append(max(rows) * world / (s * K))
                self.assertGreaterEqual(max(ratios), 2.0, f"{name} ep{world}")
                self.assertTrue(any(r >= 2.9 for r in ratios), f"{name} ep{world}: no ~3x point")
                f0 = cm.features_from_topk(
                    cm.grid_topk_hotrank(E, K, world, hot[0]["a"], hot[0]["t_r"],
                                         hot[0]["k_hot"], hot[0]["hot_rank"])[0], E, world, [128])
                hot_feat = max(f0, key=lambda f: f["rows"])
                self.assertGreater(hot_feat["r_in"], 0)

    def test_h20_extended_variant_set_legality(self):
        vs = cc.variants_roofline("hopper", ep=8, row_bytes=4096)
        self.assertEqual(len(vs), 23)
        names = {v.name for v in vs}
        self.assertIn("h_split", names)
        self.assertIn("h16", names)
        self.assertIn("h32x64+comm", names)
        self.assertIn("h128+comm+sw8+ws7_16", names)
        for v in vs:
            self.assertIsNone(cfgmod.static_legal(v.env, "hopper", ep=8, row_bytes=4096), v.name)
            self.assertEqual(v.env.get("WEAVE_READY_GROUP_SIZE", "0"), "0", v.name)
        # row_bytes=2048 drops rp4096 variant cleanly
        vs_2048 = cc.variants_roofline("hopper", ep=8, row_bytes=2048)
        self.assertFalse(any("rp4096" in v.name for v in vs_2048))
        for v in vs_2048:
            self.assertIsNone(cfgmod.static_legal(v.env, "hopper", ep=8, row_bytes=2048), v.name)

    def test_variants_roofline_hopper_and_boundary_points(self):
        vs = cc.variants_roofline("hopper", hw=H20, ep=8)
        names = [v.name for v in vs]
        self.assertIn("h_split", names)
        self.assertIn("h16", names)
        self.assertEqual(vs[0].env, {})
        for dead in ("h64+epi", "h64+dw8"):
            self.assertNotIn(dead, names)
        for v in vs:
            self.assertIsNone(cfgmod.static_legal(v.env, "hopper", ep=8))
            cfgmod.normalize_env(v.env)
        pts = cc.design_roofline(256, 8, 8, 16384)
        rs_hi = {p["r"] for p in pts if p["kind"] == "grid" and p["a"] == 32}
        self.assertTrue({36, 68, 132}.issubset(rs_hi))
        hot_pts = [(p["a"], p["r"]) for p in pts if p["kind"] == "grid" and p["r"] >= 2048]
        self.assertIn((1, 8192), hot_pts)
        self.assertIn((1, 16384), hot_pts)

    def test_cta0_measured_jit_injection_and_clean_headers(self):
        hwp = cm.load_hw_profile(REPO / "tests" / "fixtures" / "hw_b300_ep4.json")
        v = cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16:128"}, 64,
                       t0_us=35.0, tau_us=4.2, tau_extra_us=3.1, gamma_us=0.012)
        cta_env = cm.cta0_jit_env(hwp, v, dispatch_warps=4, active_sms=0)
        self.assertEqual(cta_env["WEAVE_CTA0_MID_WARPS"], "2")
        self.assertAlmostEqual(float(cta_env["WEAVE_CTA0_B_HBM_GBPS"]), hwp.b_hbm_gbps, places=2)
        self.assertAlmostEqual(float(cta_env["WEAVE_CTA0_B_IN_FULL_GBPS"]), hwp.b_in(hwp.num_sms, 4), places=2)
        self.assertAlmostEqual(float(cta_env["WEAVE_CTA0_B_IN_MID_GBPS"]), hwp.b_in(hwp.num_sms, 2), places=2)
        self.assertAlmostEqual(float(cta_env["WEAVE_CTA0_TAU_US"]), 4.2, places=4)
        self.assertAlmostEqual(float(cta_env["WEAVE_CTA0_TAU_EXTRA_US"]), 3.1, places=4)

        self.assertEqual(cfgmod.manual_env_keys({**cta_env, "WEAVE_CTA0_ENABLE": "1"}), [])

        prof = cm.OpProfile(
            hwp.hw_id,
            {"E": 8, "K": 2, "H": 64, "I": 32, "shared": 0, "mma_type": "fp8xfp4"},
            {}, [v],
        )
        with tempfile.TemporaryDirectory() as tmp:
            cm.save_json(hwp.to_dict(), cm.hw_profile_path(hwp.hw_id, override_dir=tmp))
            env, _ = cm.select(prof, [[40, 40], [40, 40]], override_dir=tmp)
            self.assertIn("WEAVE_CTA0_B_HBM_GBPS", env)
            self.assertIn("WEAVE_CTA0_TAU_US", env)
            feats = cm.features_from_hists([[40, 40], [40, 40]], [64])
            rows = [[f["experts"], f["rows"], f["k_tiles"][64],
                     f.get("r_in", 0), f.get("u_in", 0), f["hot_rows"]] for f in feats]
            env_m, _, _ = cm.select_matrix(prof, rows, (64,), override_dir=tmp)
            self.assertEqual(env_m, env)

        cm_hdr = (REPO / "weave_moe" / "include" / "nv" / "deep_gemm" / "scheduler" / "weave_cost_model.cuh").read_text(encoding="utf-8")
        for forbidden in (
            "get_hardware_spec", "get_candidate_set", "evaluate_spatial_candidate",
            "t_handoff_us", "48.0f", "4200.0f", "3100.0f", "255.0f", "210.0f",
            "360.0f", "205.0f", "OnlineRoutingPolicy", "selected_scatter_mode",
            "selected_block_m", "kReduceGbpsPerWarp",
        ):
            self.assertNotIn(forbidden, cm_hdr)

    def test_grid_topk_k_hot_and_purely_synthetic_design_roofline(self):
        # 1. Exact m active experts, k hot experts, target hot_share, K distinct per token
        for E, K, world, m, t_r, k_hot, hs in (
            (256, 8, 8, 32, 192, 1, 0.50),
            (256, 8, 8, 32, 192, 2, 0.65),
            (128, 8, 4, 32, 384, 4, 0.75),
            (128, 4, 4, 16, 256, 2, 0.80),
            (64, 8, 1, 32, 128, 2, 0.60),
        ):
            topk, s = cm.grid_topk_k_hot(E, K, world, m, t_r, k_hot, hs)
            self.assertEqual((s, len(topk)), (world * t_r, world * t_r))
            for row in topk:
                self.assertEqual(len(set(row)), K)
            hists = cm.rank_histograms_from_topk(topk, E, world)
            # Each expert receives at most S rows (distinct-per-token feasibility): max hot_share = k_hot * world / K.
            expected_hs = min(hs, (k_hot * world) / float(K))
            for h in hists:
                active = [c for c in h if c > 0]
                self.assertEqual(len(active), m)
                top_k_sum = sum(sorted(active, reverse=True)[:k_hot])
                self.assertAlmostEqual(top_k_sum / sum(active), expected_hs, delta=0.02)

        # 2. Simultaneous rank imbalance + within-rank k-hot-of-m (including feasibility cap)
        topk_imb, s_imb = cm.grid_topk_k_hot(256, 8, 8, 32, 192, 2, 0.65, hot_rank_share=0.40, hot_rank=0)
        self.assertEqual(s_imb, 1536)
        for row in topk_imb:
            self.assertEqual(len(set(row)), 8)
        feats_imb = cm.features_from_topk(topk_imb, 256, 8, (64, 128))
        self.assertEqual(feats_imb[0]["experts"], 32)
        self.assertGreater(feats_imb[0]["rows"], 2.5 * feats_imb[0]["mean_rows"])
        self.assertGreater(feats_imb[0]["hot_rows"], 0.20 * feats_imb[0]["rows"])
        self.assertGreater(feats_imb[0]["r_in"], 0)

        # 3. costmodel_calibrate never imports/calls make_routing & design_roofline is 100% synthetic
        import ast
        tree = ast.parse((REPO / "weave_moe" / "costmodel" / "calibrate.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                self.assertNotIn("make_routing", [a.name for a in node.names])
            elif isinstance(node, ast.Name):
                self.assertNotEqual(node.id, "make_routing")
            elif isinstance(node, ast.Attribute):
                self.assertNotEqual(node.attr, "make_routing")
        allowed_kinds = {"grid", "spread", "comm", "concentrated", "hotrank", "imbalanced", "k_hot", "skew"}
        for fam, mma, world in (("blackwell", "fp8xfp4", 4), ("blackwell", "fp4xfp4", 4),
                                ("blackwell", "bf16", 4), ("hopper", "fp8xfp8", 8),
                                ("cdna3", "fp8xfp8", 8)):
            pts = cc.design_roofline(256, 8, world, 16384, mma_type=mma, family=fam)
            kinds = {p["kind"] for p in pts}
            self.assertTrue(kinds.issubset(allowed_kinds), (fam, mma, kinds))
            self.assertIn("k_hot", kinds, (fam, mma))
            self.assertNotIn("natural", kinds, (fam, mma))
            for p in pts:
                if p["kind"] == "k_hot":
                    tk, s, _, _ = cc.build_calibration_topk(p, 256, 8, world)
                    self.assertNotIn(s, cc.HOLDOUT_S)
                    self.assertNotIn(s, cc.REFERENCE_S)
                    self.assertEqual(len(tk), s)

    def test_all_four_selectors_agree_on_the_bundled_profiles(self):
        # select_features (calibration), select_matrix, select_table_rows and the fused
        # select_table_vec (runtime) must pick the same variant.  The clean V5 profile
        # bundle ships per-card hw/gemm/hwmodel documents only (no legacy op__ profiles),
        # so exercise the four selectors on representative OpProfile shapes.
        try:
            from weave_moe.costmodel import model as use_cm
            from weave_moe.mega import features as use_feat
        except Exception:
            use_cm, use_feat = cm, feat
        rng = random.Random(7)
        checked = 0
        profiles = [op_profile()]
        for prof in profiles:
            E, K = int(prof.model["E"]), int(prof.model["K"])
            W = int(prof.model.get("ep", 4))
            bms = tuple(prof.block_ms())
            table = use_cm.pack_coeff_table(prof, bms)
            for _ in range(220):
                nt = rng.choice([1, 8, 64, 512, 2048])
                vec = [0] * (E + 2 * W)
                for _ in range(nt * K * W):
                    vec[rng.randrange(E)] += 1
                for j in range(W):
                    vec[E + j] = rng.randrange(max(1, nt * K))
                    vec[E + W + j] = rng.randrange(max(1, nt * K))
                rows = use_feat.reduce_routing_vec(vec, E, W, bms)
                feats = use_feat.rows_to_feature_dicts(rows, bms)
                for def_bm, mg in ((None, None), (bms[0], 0.01), (bms[-1], None)):
                    _, preds = use_cm.select_features(prof, feats, default_block_m=def_bm, min_gain=mg)
                    _, name_m, _ = use_cm.select_matrix(prof, rows, bms,
                                                        default_block_m=def_bm, min_gain=mg)
                    idx_r, _, _ = use_cm.select_table_rows(table, rows,
                                                           default_block_m=def_bm, min_gain=mg)
                    idx_v, _, _ = use_cm.select_table_vec(table, vec, E, W,
                                                          default_block_m=def_bm, min_gain=mg)
                    names = (use_cm.chosen_prediction(preds).variant, name_m,
                             table.names[idx_r], table.names[idx_v])
                    self.assertEqual(len(set(names)), 1, ("synthetic", nt, def_bm, mg, names))
                    checked += 1
        self.assertGreaterEqual(checked, 500)

    def test_r26_3_blackwell_explicit_rp_legality_and_non_aliasing(self):
        """R26-3: enforce exact Blackwell fp8xfp4 RP legality (divisibility, dw8<=2048, dedup=0)."""
        from weave_moe.costmodel import model as use_cm
        from weave_moe.mega.config import static_legal

        # Legal explicit RP widths across all target hidden sizes (H=2048/3072/4096/6144/7168/8192).
        for H, rp, dw, ok in [
            (2048, 2048, 4, True),
            (2048, 2048, 8, True),
            (2048, 4096, 4, False),   # does not divide H=2048
            (3072, 1536, 4, True),
            (3072, 1536, 8, True),
            (3072, 3072, 4, True),
            (3072, 3072, 8, False),   # dw8 cap is 2048 -> must NOT silently alias
            (3072, 2048, 4, False),   # does not divide H=3072
            (4096, 2048, 8, True),
            (4096, 4096, 4, True),
            (4096, 4096, 8, False),   # dw8 cap is 2048 -> must reject
            (7168, 3584, 4, True),
            (7168, 3584, 8, False),   # dw8 cap is 2048 -> must reject
            (7168, 2048, 4, False),   # does not divide H=7168
            (8192, 4096, 4, True),
            (8192, 2048, 8, True),
        ]:
            env = {
                "WEAVE_GEMM1_CONFIG": "192:32:128",
                "WEAVE_GEMM2_CONFIG": "192:32:128",
                "WEAVE_REG_PULL_BYTES": str(rp),
            }
            if dw == 8:
                env["WEAVE_DISPATCH_WARPS"] = "8"
            err = static_legal(env, "blackwell", ep=4, row_bytes=H, mma_type="fp8xfp4", num_experts=256)
            self.assertEqual(err is None, ok, (H, rp, dw, err))

        # Dedup=1 is incompatible with register pull (mirrors sm100_fp8_fp4_mega_moe.cpp:467).
        dedup_err = static_legal(
            {"WEAVE_GEMM1_CONFIG": "192:32:128", "WEAVE_GEMM2_CONFIG": "192:32:128",
             "WEAVE_REG_PULL_BYTES": "2048", "WEAVE_DEDUP_MODE": "1"},
            "blackwell", ep=4, row_bytes=4096, mma_type="fp8xfp4", num_experts=256)
        self.assertIsNotNone(dedup_err)

        # Explicit RP arm must distinguish b_in from SMEM pull when smem_pull_eff < 1.0,
        # while leaving compiled_default ({}) untouched and host-adaptive.
        hw = use_cm.find_hw_profile("sm103_nvidia_b300_148sm_ep4")
        self.assertIsNotNone(hw)
        hp = use_cm.HwParams.from_dict(dict(
            use_cm.load_deploy_doc("sm103_nvidia_b300_148sm_ep4", "fp8xfp4", kernel_base="v2"),
            smem_pull_eff=0.75, warp_in_eff=0.50, fab_in_eff=1.0,
        ))
        dims = dict(E=256, K=8, H=2048, I=512, mma_type="fp8xfp4", ep=4, kernel_base="v2")
        v_smem = use_cm.Variant("bm192", {"WEAVE_GEMM1_CONFIG": "192:32:128", "WEAVE_GEMM2_CONFIG": "192:32:128"}, 192, 192)
        v_rp = use_cm.Variant("bm192+rp2048", {"WEAVE_GEMM1_CONFIG": "192:32:128", "WEAVE_GEMM2_CONFIG": "192:32:128",
                                               "WEAVE_REG_PULL_BYTES": "2048"}, 192, 192)
        v_def = use_cm.Variant("compiled_default", {}, 16)
        c_smem = use_cm.rank_coeffs(v_smem, dims, hp, hw)
        c_rp = use_cm.rank_coeffs(v_rp, dims, hp, hw)
        c_def = use_cm.rank_coeffs(v_def, dims, hp, hw)
        self.assertLess(c_rp["pull_per_row"], c_smem["pull_per_row"])
        self.assertTrue(c_def["hostbm"])
        self.assertFalse(c_rp["hostbm"])


if __name__ == "__main__":
    unittest.main()
