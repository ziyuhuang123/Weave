"""Roofline fitting, imbalance guards and phase-guided regression tests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _costmodel_helpers import (  # noqa: E402
    B300, H20, cc, cm, routing_for,
)


class CostModelTests(unittest.TestCase):
    def test_rank_imbalance_term_and_select_matrix_parity(self):
        """imbal_us * max(0, rows - mean_rows) leaves balanced steps unaffected and matches
        identically between select_features and select_matrix."""
        prof = cm.OpProfile(
            B300.hw_id, {"E": 16, "K": 4, "H": 64, "I": 32, "shared": 0, "mma_type": "fp8xfp4"}, {},
            [cm.Variant("plain", {"WEAVE_GEMM1_CONFIG": "64:16:128"}, 64,
                        t0_us=40.0, tau_us=2.0, tau_extra_us=1.2, gamma_us=0.015,
                        psi_us=0.005, dup_us=0.01, overlap_inv_p=0.45),
             cm.Variant("imbal_heavy", {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_DEDUP_MODE": "1"}, 64,
                        t0_us=40.0, tau_us=2.0, tau_extra_us=1.2, gamma_us=0.015,
                        psi_us=0.005, dup_us=0.002, imbal_us=0.02, overlap_inv_p=0.45)],
        )
        bms = tuple(prof.block_ms())
        for kind, tk in (("balanced", cm.grid_topk_comm(16, 4, 2, 6, 64, 3)[0]),
                         ("hotrank", cm.grid_topk_hotrank(16, 4, 2, 6, 64, 3)[0])):
            feats = cm.features_from_topk(tk, 16, 2, bms)
            raw = [[f["experts"], f["rows"], *[f["k_tiles"][bm] for bm in bms],
                    f["r_in"], f["u_in"], f["hot_rows"]] for f in feats]
            env_s, preds_s = cm.select_features(prof, feats)
            env_m, name_m, us_m = cm.select_matrix(prof, raw, bms)
            self.assertEqual(env_m, env_s, kind)
            self.assertEqual(name_m, preds_s[0].variant, kind)
            self.assertAlmostEqual(us_m, preds_s[0].us, delta=1e-9)
            by = {p.variant: p for p in preds_s}
            excess = max(0.0, max(f["rows"] for f in feats) - feats[0]["mean_rows"])
            if kind == "balanced":
                self.assertEqual(excess, 0.0)
                self.assertLess(by["imbal_heavy"].us, by["plain"].us)
            else:
                self.assertGreater(excess, 0.0)
                self.assertGreater(by["imbal_heavy"].us, by["plain"].us)

    def test_roofline_fit_recovers_imbalance_coefficient(self):
        pts = cc.design_roofline(128, 4, 4, 8192)
        planted = cm.Variant("p", {}, 128, t0_us=45.0, tau_us=2.0, tau_extra_us=1.2,
                             gamma_us=0.012, psi_us=0.004, dup_us=0.018, imbal_us=0.02,
                             overlap_inv_p=0.35)
        fpts = []
        for p in pts:
            gtk, _ = routing_for(p, 128, 4, 4)
            f = cm.features_from_topk(gtk, 128, 4, [128])[0]
            fpts.append(dict(feat=f, us=cm.predict_features(planted, [f]).us))
        coef = cm.fit_variant_roofline(fpts, 128)
        self.assertLess(coef["stats"]["rms_rel"], 0.01)
        self.assertAlmostEqual(coef["imbal"], 0.02, delta=2e-3)
        self.assertNotIn("imbal", coef["dropped"])

    def test_fixed_t0_tau_bind_shared_hardware_constants(self):
        # t0/tau may be bound to a shared hardware constant instead of fitted freely
        # per variant.  Binding must be exact, must be reported in ``dropped``, must
        # leave the default (None) path unchanged, and binding to the planted truth
        # must still recover a low-error fit.
        pts = cc.design_roofline(128, 4, 4, 8192)
        planted = cm.Variant("p", {}, 128, t0_us=45.0, tau_us=2.0, tau_extra_us=1.2,
                             gamma_us=0.012, psi_us=0.004, dup_us=0.018,
                             overlap_inv_p=0.35)
        fpts = []
        for p in pts:
            gtk, _ = routing_for(p, 128, 4, 4)
            f = cm.features_from_topk(gtk, 128, 4, [128])[0]
            fpts.append(dict(feat=f, us=cm.predict_features(planted, [f]).us))
        free = cm.fit_variant_roofline(fpts, 128)
        self.assertAlmostEqual(free["t0"], 45.0, delta=1.0)
        self.assertNotIn("t0", free["dropped"])
        bind_t0 = cm.fit_variant_roofline(fpts, 128, fixed_t0=60.0)
        self.assertEqual(bind_t0["t0"], 60.0)
        self.assertIn("t0", bind_t0["dropped"])
        bind_tau = cm.fit_variant_roofline(fpts, 128, fixed_tau=3.0)
        self.assertEqual(bind_tau["tau"], 3.0)
        self.assertIn("tau", bind_tau["dropped"])
        both = cm.fit_variant_roofline(fpts, 128, fixed_t0=45.0, fixed_tau=2.0)
        self.assertEqual((both["t0"], both["tau"]), (45.0, 2.0))
        self.assertLess(both["stats"]["rms_rel"], 0.01)

    def test_fit_roofline_group_pools_comm_across_large_bm(self):
        pts = cc.design_roofline(128, 4, 4, 8192)
        grp = [cm.Variant("bm128", {"WEAVE_GEMM1_CONFIG": "128:32:128:0:1"}, 128),
               cm.Variant("bm192", {"WEAVE_GEMM1_CONFIG": "192:32"}, 192)]
        a = cm.Variant("a", {}, 128, t0_us=45, tau_us=2.0, tau_extra_us=1.2, gamma_us=0.012,
                       psi_us=0.004, dup_us=0.018, overlap_inv_p=0.35)
        b = cm.Variant("b", {}, 192, t0_us=45, tau_us=2.1, tau_extra_us=1.3, gamma_us=0.012,
                       psi_us=0.004, dup_us=0.018, overlap_inv_p=0.35)
        mpts = []
        for p in pts:
            gtk, _ = routing_for(p, 128, 4, 4)
            f = cm.features_from_topk(gtk, 128, 4, [128, 192])[0]
            mpts.append(dict(feat=f, us={"bm128": cm.predict_features(a, [f]).us,
                                         "bm192": cm.predict_features(b, [f]).us}))
        cm.fit_roofline_group(grp, mpts)
        self.assertAlmostEqual(grp[0].gamma_us, grp[1].gamma_us, delta=1e-6)
        self.assertLess(grp[0].fit["rms_rel"], 0.01)

    def test_fit_roofline_group_skips_singleton_comm_pool(self):
        pts_d = cc.design_roofline(256, 8, 8, 8192)
        h_split = cm.Variant("h_split", {}, 64)
        h64 = cm.Variant("h64", {"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64"}, 64)
        h128 = cm.Variant("h128", {"WEAVE_GEMM1_CONFIG": "128", "WEAVE_GEMM2_CONFIG": "128"}, 128)
        true_split = cm.Variant("ts", {}, 64, t0_us=90.0, tau_us=3.5, tau_extra_us=3.4,
                                gamma_us=0.020, psi_us=0.002, dup_us=0.001, overlap_inv_p=0.5)
        true_64 = cm.Variant("t64", {}, 64, t0_us=60.0, tau_us=3.0, tau_extra_us=2.0,
                             gamma_us=0.080, psi_us=0.002, dup_us=0.001, overlap_inv_p=0.5)
        true_128 = cm.Variant("t128", {}, 128, t0_us=70.0, tau_us=6.0, tau_extra_us=5.8,
                              gamma_us=0.010, psi_us=0.002, dup_us=0.001, overlap_inv_p=0.5)
        mpts = []
        for p in pts_d:
            gtk, _ = routing_for(p, 256, 8, 8)
            f = cm.features_from_topk(gtk, 256, 8, [64, 128])[0]
            mpts.append(dict(feat=f, us={
                "h_split": cm.predict_features(true_split, [f]).us,
                "h64": cm.predict_features(true_64, [f]).us,
                "h128": cm.predict_features(true_128, [f]).us}))
        cm.fit_roofline_group([h_split, h64, h128], mpts)
        self.assertGreater(h64.gamma_us, 0.05)
        self.assertLess(h64.fit["rms_rel"], 0.01)
        self.assertLess(h_split.fit["rms_rel"], 0.01)

    def test_fit_roofline_hot_expert_penalty(self):
        for E, K, world in [(256, 8, 8), (256, 6, 8), (128, 4, 8), (512, 10, 8), (512, 10, 4)]:
            pts = cc.design_roofline(E, K, world, 16384)
            hot_pts = [p for p in pts if p["kind"] == "grid" and p["r"] >= 2048]
            self.assertEqual(len(hot_pts), 2, (E, K, world, hot_pts))
            for p in hot_pts:
                gtk, s = cm.grid_topk(E, K, world, p["a"], p["r"])
                self.assertLessEqual(s, 16384)
                f0 = cm.features_from_topk(gtk, E, world, [32, 64, 128])[0]
                self.assertEqual(f0["hot_rows"], p["r"])

        pts_d = cc.design_roofline(256, 8, 8, 16384)
        v_hot = cm.Variant("h32x64", {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64"},
                           32, block_m2=64)
        v_clean = cm.Variant("h_split", {}, 64)
        true_hot = cm.Variant("th", {}, 32, block_m2=64, t0_us=56.0, tau_us=1.0, tau_extra_us=0.1,
                              tau_extra2_us=0.05, gamma_us=0.032, psi_us=0.003, dup_us=0.0,
                              overlap_inv_p=0.9, hot_us=0.012)
        true_clean = cm.Variant("tc", {}, 64, t0_us=76.0, tau_us=1.0, tau_extra_us=0.65,
                                gamma_us=0.020, psi_us=0.009, dup_us=0.009,
                                overlap_inv_p=0.95, hot_us=0.0)
        mpts = []
        for p in pts_d:
            gtk, _ = routing_for(p, 256, 8, 8)
            f = cm.features_from_topk(gtk, 256, 8, [32, 64, 128])[0]
            mpts.append(dict(feat=f, us={"h32x64": cm.predict_features(true_hot, [f]).us,
                                         "h_split": cm.predict_features(true_clean, [f]).us}))
        cm.fit_roofline_group([v_clean, v_hot], mpts)
        self.assertAlmostEqual(v_hot.hot_us, 0.012, delta=0.0015)
        self.assertLess(v_clean.hot_us, 0.001)
        self.assertLess(v_hot.fit["rms_rel"], 0.01)
        self.assertLess(v_clean.fit["rms_rel"], 0.01)

        legacy_pts = [dict(feat={k: v for k, v in m["feat"].items() if k != "hot_rows"},
                           us=m["us"]["h_split"]) for m in mpts]
        coef_leg = cm.fit_variant_roofline(legacy_pts, 64)
        self.assertEqual(coef_leg["hot"], 0.0)
        self.assertIn("hot", coef_leg["dropped"])

    def test_sm90_swap_ab_two_regime_recovery_and_parity(self):
        # Exact sm90_mega_moe.hpp:1214-1220 cutoff check
        self.assertEqual(cm.sm90_swap_ab_max_load(4096, 2048), 24.0)
        self.assertEqual(cm.sm90_swap_ab_max_load(3072, 1536), 24.0)
        self.assertEqual(cm.sm90_swap_ab_max_load(8192, 2048), 16.0)
        self.assertEqual(cm.sm90_swap_ab_max_load(2048, 512), 16.0)

        # Synthetic 2-regime h_split plant with distinct Swap-AB (<=16) vs Non-Swap (>16) (t0, tau)
        planted = cm.Variant(
            "h_split", {}, 64, t0_us=95.0, tau_us=1.8, tau_extra_us=1.2,
            gamma_us=0.025, psi_us=0.004, dup_us=0.008, overlap_inv_p=0.95,
            regime_max_load=16.0, t0_low_us=58.0, tau_low_us=0.95,
        )
        pts_d = cc.design_roofline(256, 8, 8, 8192)
        mpts = []
        for p in pts_d:
            gtk, _ = routing_for(p, 256, 8, 8)
            f = cm.features_from_topk(gtk, 256, 8, [64])[0]
            mpts.append(dict(feat=f, us={"h_split": cm.predict_features(planted, [f]).us}))
        v_fit = cm.Variant("h_split", {}, 64)
        cm.fit_roofline_group([v_fit], mpts, family="hopper", model_dims=(256, 8, 2048, 512))
        self.assertEqual(v_fit.regime_max_load, 16.0)
        self.assertLess(v_fit.fit["rms_rel"], 0.015)
        self.assertAlmostEqual(v_fit.t0_low_us, 58.0, delta=3.0)
        self.assertAlmostEqual(v_fit.t0_us, 95.0, delta=3.0)

        # Parity between predict_features and select_matrix in both low and high load regimes
        prof = cm.OpProfile(H20.hw_id, {"E": 256, "K": 8, "H": 2048, "I": 512, "shared": 0, "mma_type": "fp8xfp8"}, {}, [v_fit])
        for load in (4, 16, 17, 96):
            feats = cm.features_from_hists([[load] * 32 for _ in range(8)], [64])
            for f in feats:
                f["r_in"], f["u_in"] = load * 28, load * 20
            raw = [[f["experts"], f["rows"], f["k_tiles"][64], f["r_in"], f["u_in"], f["hot_rows"]] for f in feats]
            _, preds = cm.select_features(prof, feats)
            _, m_name, m_us = cm.select_matrix(prof, raw, (64,))
            self.assertEqual(m_name, preds[0].variant)
            self.assertAlmostEqual(m_us, preds[0].us, delta=1e-9)

    def test_imbal_guard_ignores_rounding_dust_and_tx1_floor_prevents_zero_collapse(self):
        # 1. 1-row rounding dust (rows=1025 vs mean=1024.25 -> 0.07% excess) must NOT activate imbal_us
        pts_dust = []
        for r in (4, 16, 64, 128, 256):
            f = cm.features_from_hists([[r] * 32], [64, 128])[0]
            f["mean_rows"] = float(f["rows"]) - 0.75
            pts_dust.append(dict(feat=f, us=45.0 + 1.8 * f["experts"] + 0.6 * max(0, f["k_tiles"][64] - f["experts"]) + 0.012 * f["rows"]))
        coef_dust = cm.fit_variant_roofline(pts_dust, 64)
        self.assertEqual(coef_dust["imbal"], 0.0)
        self.assertIn("imbal", coef_dust["dropped"])

        # 2. BM >= 96 physical tx1 floor prevents tx1 -> 0 collapse when BM=128 has minimal spillover
        v64 = cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16", "WEAVE_GEMM2_CONFIG": "64:16"}, 64)
        v128 = cm.Variant("bm128", {"WEAVE_GEMM1_CONFIG": "128:32", "WEAVE_GEMM2_CONFIG": "128:32"}, 128)
        v192 = cm.Variant("bm192", {"WEAVE_GEMM1_CONFIG": "192:32", "WEAVE_GEMM2_CONFIG": "192:32"}, 192)
        mpts = []
        for r in (4, 16, 32, 64, 96, 128, 130, 192):
            f = cm.features_from_hists([[r] * 32], [64, 128, 192])[0]
            # Plant bm128/bm192 with tiny negative noise on the lone spillover point so unconstrained fit wants tx1=0
            base = 48.0 + 1.9 * f["experts"] + 0.012 * f["rows"]
            mpts.append(dict(feat=f, us={
                "bm64": base + 0.60 * max(0, f["k_tiles"][64] - f["experts"]),
                "bm128": base + 2.0 + (0.0 if r <= 128 else -0.5),
                "bm192": base + 4.0,
            }))
        cm.fit_roofline_group([v64, v128, v192], mpts, family="blackwell")
        self.assertGreater(v64.tau_extra_us, 0.4)
        self.assertGreaterEqual(v128.tau_extra_us, 0.49 * v64.tau_extra_us)
        self.assertGreaterEqual(v192.tau_extra_us, 0.49 * v64.tau_extra_us)

    def test_phase_guided_fit_disambiguates_equal_total_and_fails_closed(self):
        a = cm.Variant("a", {}, 64, t0_us=5.0, tau_us=2.0, tau_extra_us=0.8,
                       gamma_us=0.2, overlap_inv_p=1.0)
        b = cm.Variant("b", {}, 64, t0_us=15.0, tau_us=2.0, tau_extra_us=0.8,
                       gamma_us=0.1, overlap_inv_p=1.0)
        points = []
        for experts, tiles in ((1, 1), (2, 3), (4, 4), (4, 7),
                               (8, 12), (8, 20), (16, 20), (16, 40)):
            f = dict(experts=experts, rows=100, k_tiles={64: tiles},
                     r_in=0, u_in=0, hot_rows=0, flat_rows=0)
            us_a = cm.predict_features(a, [f]).us
            us_b = cm.predict_features(b, [f]).us
            self.assertAlmostEqual(us_a, us_b)  # equal total, different route/combine
            comp = 2.0 * experts + 0.8 * (tiles - experts)
            points.append(dict(feat=f, us=us_a, route_us=5.0,
                               gemm_us=comp, combine_us=20.0))
        coef = cm.fit_variant_roofline(points, 64, inv_p_min=1.0, tx1_min=0.5)
        self.assertAlmostEqual(coef["t0"], 5.0, delta=0.15)
        self.assertAlmostEqual(coef["tau"], 2.0, delta=0.08)
        self.assertAlmostEqual(coef["tau_x1"], 0.8, delta=0.08)
        self.assertAlmostEqual(coef["gamma"], 0.2, delta=0.003)
        self.assertGreaterEqual(coef["tau_x1"], 0.5)
        self.assertLess(coef["stats"]["rms_rel"], 0.005)

        # Opt-out is exactly the legacy fit, even when targets are present.
        plain_points = [dict(feat=p["feat"], us=p["us"]) for p in points]
        plain = cm.fit_variant_roofline(plain_points, 64, inv_p_min=1.0, tx1_min=0.5)
        disabled = cm.fit_variant_roofline(points, 64, inv_p_min=1.0, tx1_min=0.5,
                                           phase_weight=0.0)
        self.assertEqual(disabled, plain)
        with self.assertRaises(ValueError):
            cm.fit_variant_roofline([dict(points[0], combine_us=None)], 64)
        with self.assertRaises(ValueError):
            cm.fit_variant_roofline(points, 64, phase_weight=-1.0)

        view = dict(route_plan_us=5.0, gemm1_us=10.0, gemm2_us=12.0,
                    combine_us=20.0, total_us=47.0)
        timer = type("FakeTimer", (), {"last_phases": [view]})()
        self.assertEqual(cc._phase_measurements(timer, ["auto"]), {"auto": view})
        for missing in (None, [], [dict(route_plan_us=5.0)]):
            bad_timer = type("FakeTimer", (), {"last_phases": missing})()
            with self.assertRaises(RuntimeError):
                cc._phase_measurements(bad_timer, ["auto"])


if __name__ == "__main__":
    unittest.main()
