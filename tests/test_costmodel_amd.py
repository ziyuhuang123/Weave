"""CDNA3/MI308X plan, wave-quantization and sub-64 formula tests."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _costmodel_helpers import (  # noqa: E402
    cc, cfgmod, cm, feat, fp,
)


class CostModelTests(unittest.TestCase):
    def test_mi308x_flat_rows_greedy_plan_wave_quant_and_switch_guard(self):
        # 1. flat_rows contributes to comp (overlaps with comm via L_p when overlap_inv_p < 1)
        flat = cm.features_from_hists([[64, 64]], [64])[0]
        hot = cm.features_from_hists([[96, 32]], [64])[0]
        self.assertEqual(flat["flat_rows"], 128)
        self.assertEqual(hot["flat_rows"], 85)
        v_flat = cm.Variant("auto", {}, 64, t0_us=0.0, tau_us=1.0, gamma_us=0.0, flat_us=0.1)
        prof_flat = cm.OpProfile("fake", {}, {}, [v_flat])
        self.assertAlmostEqual(cm.predict_features(v_flat, [flat]).us, 14.8)
        row_flat = [2, 128, 2, 0, 0, 64, 128, flat["plan_pad"], flat["plan_tiles"]]
        env, name, us = cm.select_matrix(prof_flat, [row_flat], (64,))
        self.assertEqual((name, env), ("auto", {}))
        self.assertAlmostEqual(us, 14.8)

        flat_comm = dict(flat, r_in=100, u_in=100)
        ov_var = cm.Variant("auto", {}, 64, t0_us=0.0, tau_us=1.0,
                            gamma_us=0.0, psi_us=0.1, flat_us=0.1, overlap_inv_p=0.5)
        ov_prof = cm.OpProfile("fake", {}, {}, [ov_var])
        # v2 zero-pow overlap: max(comp, comm) + c_cont * min(comp, comm), c_cont = 0.5.
        expected_lp = 14.8 + 0.5 * 10.0
        self.assertAlmostEqual(cm.predict_features(ov_var, [flat_comm]).us, expected_lp, places=5)
        row_ov = [2, 128, 2, 100, 100, 64, 128, flat["plan_pad"], flat["plan_tiles"]]
        _, _, mat_us = cm.select_matrix(ov_prof, [row_ov], (64,))
        self.assertAlmostEqual(mat_us, expected_lp, places=5)

        # 2. greedy_plan_counts bit-for-bit parity with kernel rule for m=0..4096
        def kernel_counts(m):
            q = (m + 15) // 16
            b0, rem = q >> 4, q & 15
            b1 = b2 = b3 = b4 = 0
            if rem >= 12:
                b0 += 1; rem = 0
            if rem >= 8:
                b1 += 1; rem -= 8
            if rem >= 6:
                b1 += 1; rem = 0
            if rem >= 4:
                b2 += 1; rem -= 4
            if rem == 3:
                b2 += 1; rem = 0
            if rem == 2:
                b3 += 1; rem = 0
            if rem == 1:
                b4 += 1; rem = 0
            return (b0, b1, b2, b3, b4)

        for m in range(0, 4097):
            self.assertEqual(cm.greedy_plan_counts(m), kernel_counts(m), m)

        # 2b. cap64 regime parity: the kernel (WEAVE_BM_TIER_MODE=2) switches to
        # weave_compute_expert_tile_counts_cap64 when the rank's 16-rounded row
        # total wsum < 2560.  Per-expert counts and the rank-level switch must be
        # bit-for-bit identical in features_from_hists and reduce_routing_vec.
        def kernel_counts_cap64(m):
            q = (m + 15) // 16
            b2, rem = q >> 2, q & 3
            b3 = b4 = 0
            if rem == 3:
                b2 += 1
            elif rem == 2:
                b3 = 1
            elif rem == 1:
                b4 = 1
            return (0, 0, b2, b3, b4)

        def kernel_rank_plan(h):
            wsum = sum(((m + 15) // 16) * 16 for m in h if m > 0)
            counts = kernel_counts_cap64 if wsum < 2560 else kernel_counts
            tiles = pad = 0
            for m in h:
                c = counts(m)
                tiles += sum(c)
                pad += 256 * c[0] + 128 * c[1] + 64 * c[2] + 32 * c[3] + 16 * c[4]
            return pad, tiles

        for m in range(0, 4097):
            self.assertEqual(cm.cap64_plan_counts(m), kernel_counts_cap64(m), m)
        rng = random.Random(20261208)
        # wsum is a multiple of 16, so the switch boundary is 2544 (cap64) vs 2560 (full).
        cases = [[102, 102, 0, 373], [64, 64], [96, 32], [81] * 64, [64] * 8,
                 [192] * 13, [160] * 16, [1] * 64, [2559], [2560], [2561],
                 [4096], [0] * 64, [80] * 31 + [64] + [0] * 32, [80] * 32 + [0] * 32]
        for _ in range(300):
            n = rng.randint(1, 64)
            cases.append([rng.choice([0, 1, 2, 15, 16, 17, 31, 48, 63, 64, 96,
                                      128, 192, 256, 373, 1024, 4096])
                          for _ in range(n)])
        for h in cases:
            want_pad, want_tiles = kernel_rank_plan(h)
            f = cm.features_from_hists([h], [64])[0]
            self.assertEqual((f["plan_pad"], f["plan_tiles"]), (want_pad, want_tiles), h)
            vec = list(h) + [0] * (64 - len(h)) + [0, 0]
            row = feat.reduce_routing_vec(vec, 64, 1, (64,))[0]
            self.assertEqual((row[7], row[8]), (want_pad, want_tiles), h)

        # wsum = 102+102+373 rounded to 16 = 608 < 2560 -> cap64: 2+2+6 tiles, pad 640.
        f = cm.features_from_hists([[102, 102, 0, 373]], [64])[0]
        self.assertEqual((f["plan_tiles"], f["plan_pad"], f["k_tiles"][64]), (10, 640, 10))
        v_plan = cm.Variant("auto", {}, 64, t0_us=5.0, tau_us=1.0, tau_extra_us=0.5,
                            gamma_us=0.01, psi_us=0.005, flat_us=0.002, adaptive_plan=True)
        prof_plan = cm.OpProfile("fake", {}, {}, [v_plan])
        expect_plan = 5.0 + (1.0 * 3 + 0.5 * (10 - 3) + 0.002 * 640) + (0.01 * 577 + 0.005 * 300)
        self.assertAlmostEqual(cm.predict_features(v_plan, [dict(f, r_in=400, u_in=300)]).us,
                               expect_plan, places=6)
        row_plan = [3, 577, 10, 400, 300, 373, f["flat_rows"], f["plan_pad"], f["plan_tiles"]]
        _, p_name, p_us = cm.select_matrix(prof_plan, [row_plan], (64,))
        self.assertEqual(p_name, "auto")
        self.assertAlmostEqual(p_us, expect_plan, places=6)

        # 3. tile_workers wave quantization parity
        fq = cm.features_from_hists([[81] * 64], [64])[0]
        self.assertEqual(fq["k_tiles"][64], 128)
        vq = cm.Variant("f64", {"WEAVE_ADAPT_BM": "0"}, 64, t0_us=10.0, tau_us=2.0,
                        tau_extra_us=1.5, gamma_us=0.01, tile_workers=40)
        prof_q = cm.OpProfile("fake", {}, {}, [vq])
        expect_q = 10.0 + 2.0 * 64 + 1.5 * (160 - 64) + 0.01 * fq["rows"]
        self.assertAlmostEqual(cm.predict_features(vq, [fq]).us, expect_q, places=6)
        row_q = [64, fq["rows"], 128, 0, 0, 81, fq["flat_rows"], fq["plan_pad"], fq["plan_tiles"]]
        _, q_name, q_us = cm.select_matrix(prof_q, [row_q], (64,))
        self.assertEqual(q_name, "f64")
        self.assertAlmostEqual(q_us, expect_q, places=6)
        coef_q = cm.fit_variant_roofline([dict(feat=fq, us=expect_q)], 64, 64, tile_workers=40)
        self.assertAlmostEqual(coef_q["stats"]["rms_rel"], 0.0, places=4)
        self.assertEqual((cm._quant_tiles(128, 40), cm._quant_tiles(128, 0), cm._quant_tiles(160, 40)),
                         (160, 128, 160))

        # 4. switch_margin guard parity between select_features and select_matrix
        auto = cm.Variant("auto", {}, 64, t0_us=0.0, tau_us=1.0, gamma_us=0.0)
        fast = cm.Variant("fast", {"WEAVE_BN2_MODE": "128"}, 64, t0_us=0.0, tau_us=0.97,
                          gamma_us=0.0, switch_margin=0.05)
        big = cm.Variant("big", {"WEAVE_BN2_MODE": "64"}, 64, t0_us=0.0, tau_us=0.80,
                         gamma_us=0.0, switch_margin=0.05)
        fg = cm.features_from_hists([[64] * 8], [64])[0]
        row_g = [8, fg["rows"], fg["k_tiles"][64], 0, 0, 64, fg["flat_rows"], fg["plan_pad"], fg["plan_tiles"]]
        for vs_list, want in (([auto, fast], "auto"), ([auto, fast, big], "big")):
            prof_g = cm.OpProfile("fake", {}, {}, vs_list)
            preds_g = [cm.predict_features(v, [fg]) for v in vs_list]
            order = cm.guarded_order(prof_g, preds_g)
            self.assertEqual(order[0].variant, want)
            env_f, sel_preds = cm.select_features(prof_g, [fg])
            self.assertEqual(sel_preds[0].variant, want)
            self.assertEqual(env_f, dict(prof_g.variant(want).env))
            env_m, m_name, m_us = cm.select_matrix(prof_g, [row_g], (64,))
            self.assertEqual((m_name, env_m), (want, env_f))
            self.assertAlmostEqual(m_us, order[0].us, places=6)
        cm.calibrate_switch_margins([auto, fast], [dict(feat=fg, us={"auto": 100.0, "fast": 99.0})])
        self.assertGreaterEqual(fast.switch_margin, 0.0)
        self.assertEqual(auto.switch_margin, 0.0)

    def test_cdna3_ep8_variants_and_disjoint_calibration_design(self):
        from unittest import mock
        mi308_ep8 = fp.HardwareFingerprint(9, 4, "AMD Instinct MI308X", 80, 65536, 4 * 2 ** 20, 8, "gfx942")
        mi308_ep16 = fp.HardwareFingerprint(9, 4, "AMD Instinct MI308X", 80, 65536, 4 * 2 ** 20, 16, "gfx942")
        vs = cc.variants_roofline("cdna3", hw=mi308_ep8, ep=8)
        self.assertEqual([v.name for v in vs],
                         ["a16", "a32", "a64", "f64", "f64+sm0", "f64+sm0+d16",
                          "f64+w0-8", "auto", "auto+sm0", "auto+bn2", "auto+w0-8"])
        for v in vs:
            if v.name.startswith("auto"):
                self.assertTrue(v.adaptive_plan, v.name)
                if v.name == "auto":
                    self.assertEqual(v.env, {})
            else:
                self.assertEqual(v.env["WEAVE_ADAPT_BM"], "0")
            self.assertNotIn("WEAVE_REG_PULL_BYTES", v.env)
            self.assertIsNone(cfgmod.static_legal(v.env, "cdna3", ep=8), v.name)
        l0_hwp = cm.HwProfile(
            hw_id="mi308x_test", family="cdna3", num_sms=80,
            b_hbm_gbps=4392.0, b_copy_gbps=2629.0, l_peer_us=0.49, l_flag_us=0.91,
            b_w_gbps={}, b_in_gbps={"4": [[8, 120.0], [16, 200.0], [32, 202.0], [80, 205.0]]},
            b_out_gbps={"4": [[80, 200.0]]}, source={})
        l0_vs = cc.variants_roofline("cdna3", hw=mi308_ep8, hwp=l0_hwp, ep=8)
        self.assertEqual(next(v for v in l0_vs if v.name == "auto+sm0").env["WEAVE_DISPATCH_ACTIVE_SMS"], "16")
        with self.assertRaises(NotImplementedError):
            cc.variants_roofline("cdna3", hw=mi308_ep16, ep=16)

        pts = cc.design_roofline(512, 10, 8, 16384, family="cdna3")
        # Calibration must be 100% synthetic (zero 'natural' / make_routing points)
        natural = [p for p in pts if p["kind"] == "natural"]
        self.assertEqual(natural, [])
        khot = [p for p in pts if p["kind"] == "k_hot"]
        self.assertGreaterEqual(len(khot), 12)
        for p in khot:
            s = 8 * p["t_r"]
            self.assertNotIn(s, cc.HOLDOUT_S)
            self.assertNotIn(s, cc.REFERENCE_S)
            self.assertGreaterEqual(p["t_r"], 8)
        imbal = [p for p in pts if p["kind"] == "imbalanced"]
        self.assertEqual(len(imbal), 2)
        for p in imbal:
            topk, s = cm.grid_topk_imbalanced(512, 10, 8, p["a"], p["t_r"], p["hot_slots"])
            self.assertEqual((s, len(topk)), (8 * p["t_r"], s))
            feats = cm.features_from_topk(topk, 512, 8, (64,))
            mean_rows = sum(f["rows"] for f in feats) / 8.0
            self.assertGreaterEqual(max(f["rows"] for f in feats), 2.0 * mean_rows)
            self.assertTrue(all(len(set(row)) == 10 for row in topk))
        self.assertEqual(cfgmod.manual_env_keys({
            "WEAVE_AMD_CO_CACHE": "/tmp/co", "WEAVE_AMD_RUNTIME_DIR": "/tmp/run",
            "WEAVE_EP8_LAUNCHER": "/tmp/launcher.so", "WEAVE_EP8_IPC_LIB": "/tmp/ipc.so",
            "WEAVE_COSTMODEL_FILE": "/tmp/op.json",
        }), [])

    def test_cdna3_sub64_graham_span_and_comm_mean_rows_parity(self):
        # Verify new CDNA3 adaptive_sub64 + comp_row_us + span_us + comm_mean_rows formula & matrix parity
        v_auto = cm.Variant(
            "auto", {}, 64, t0_us=250.0, tau_us=18.0, tau_extra_us=12.0, tau_extra2_us=6.0,
            gamma_us=0.15, psi_us=0.02, dup_us=0.01, imbal_us=0.04, overlap_inv_p=0.5,
            adaptive_plan=True, comp_row_us=0.06, span_us=5.0, comm_mean_rows=True,
        )
        v_f64 = cm.Variant(
            "f64", {"WEAVE_ADAPT_BM": "0"}, 64, t0_us=240.0, tau_us=20.0, tau_extra_us=16.0,
            gamma_us=0.05, psi_us=0.02, dup_us=0.01, imbal_us=0.02, overlap_inv_p=0.4,
            adaptive_plan=False, comp_row_us=0.10, span_us=2.0, comm_mean_rows=False,
        )
        self.assertTrue(v_auto.adaptive_sub64())
        self.assertFalse(v_f64.adaptive_sub64())
        prof = cm.OpProfile("gfx942_amd_instinct_mi308x_80cu_ep8",
                            {"E": 64, "K": 4, "H": 2048, "I": 512, "shared": 0, "mma_type": "fp8xfp8", "ep": 8},
                            {}, [v_auto, v_f64])
        hists = [[400, 10, 5, 0, 0, 0, 0, 0]] + [[20, 20, 10, 10, 0, 0, 0, 0]] * 7
        feats = cm.features_from_hists(hists, (64,))
        for j, f in enumerate(feats):
            f["r_in"], f["u_in"] = 100 + 20 * j, 60 + 10 * j
        raw = [[f["experts"], f["rows"], f["k_tiles"][64], f["r_in"], f["u_in"],
                f["hot_rows"], f["flat_rows"], f["plan_pad"], f["plan_tiles"]] for f in feats]
        env_f, preds_f = cm.select_features(prof, feats)
        env_m, name_m, us_m = cm.select_matrix(prof, raw, (64,))
        self.assertEqual((env_m, name_m), (env_f, preds_f[0].variant))
        self.assertAlmostEqual(us_m, preds_f[0].us, delta=1e-9)
        # Round-trip serialization preserves all new fields
        back = cm.OpProfile.from_dict(prof.to_dict())
        self.assertEqual(back.to_dict(), prof.to_dict())


if __name__ == "__main__":
    unittest.main()
