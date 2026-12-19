"""CPU-only tests for the single measured cost model (``weave_moe/mega/costmodel.py``).

One cost formula (``rank_cost_us``), one fitting form (``fit_variant_roofline``),
one candidate generator (``costmodel_calibrate.variants_roofline``).  The legacy
bucket search / v3 linear fit / C selector are gone and must stay gone.
"""
from __future__ import annotations

import importlib.util
import random
import sys
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from weave_test_doubles import load_mega  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
M = load_mega()
cm, cc, cfgmod, fp, feat = (M["costmodel"], M["costmodel_calibrate"], M["config"],
                            M["fingerprint"], M["features"])

B300 = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, 4)
H20 = fp.HardwareFingerprint(9, 0, "NVIDIA H20", 78, 232448, 52428800, 8)


def variants():
    return [
        cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "64:16:128"},
                   64, t0_us=4.0, tau_us=10.0, gamma_us=0.05),
        cm.Variant("bm96", {"WEAVE_GEMM1_CONFIG": "96:16", "WEAVE_GEMM2_CONFIG": "96:8"},
                   96, t0_us=4.0, tau_us=12.0, gamma_us=0.05),
    ]


def op_profile():
    return cm.OpProfile(
        B300.hw_id,
        {"E": 8, "K": 2, "H": 64, "I": 32, "shared": 0, "mma_type": "fp8xfp4", "ep": 4},
        {"WEAVE_REG_PULL_BYTES": "2048"}, variants())


def routing_for(p, E, K, world):
    topk, s, _, _ = cc.build_calibration_topk(p, E, K, world)
    return topk, s


class CostModelTests(unittest.TestCase):
    def test_grid_topk(self):
        topk, s = cm.grid_topk(num_experts=16, num_topk=4, world=4, active_per_rank=3,
                               rows_per_expert=16)
        self.assertEqual(s % 4, 0)
        self.assertEqual(len(topk), s)
        counts = Counter(x for row in topk for x in row)
        active = {j * 4 + i for i in range(3) for j in range(4)}
        self.assertEqual(set(counts), active)
        self.assertTrue(all(counts[e] == 16 for e in active))
        for row in topk:
            self.assertEqual(len(set(row)), 4)
            self.assertGreater(len({x // 4 for x in row}), 1)

    def test_grid_topk_comm_and_features(self):
        for world, E, K, a, t_r, kr_list in (
            (1, 16, 4, 6, 8, (0,)),
            (2, 16, 4, 6, 10, (0, 1, 2, 4)),
            (4, 32, 6, 6, 12, (0, 2, 3, 6)),
        ):
            for kr in kr_list:
                topk, s = cm.grid_topk_comm(E, K, world, a, t_r, kr)
                self.assertEqual(s, world * t_r)
                for row in topk:
                    self.assertEqual(len(set(row)), K)
                feats = cm.features_from_topk(topk, E, world, [16, 32, 64])
                want_u = 0 if kr == 0 else t_r * min(kr, world - 1)
                for f in feats:
                    self.assertEqual(f["rows"], t_r * K)
                    self.assertEqual(f["r_in"], t_r * kr)
                    self.assertEqual(f["u_in"], want_u)
                    self.assertLessEqual(f["experts"], a)
        with self.assertRaises(AssertionError):
            cm.grid_topk_comm(16, 4, 1, 6, 8, 1)
        with self.assertRaises(AssertionError):
            cm.grid_topk_comm(16, 4, 2, 2, 8, 0)

    def test_predict_and_select(self):
        prof = op_profile()
        env80, preds80 = cm.select(prof, [[80, 80], [80, 80]])
        self.assertEqual(preds80[0].variant, "bm96")
        self.assertEqual(env80["WEAVE_GEMM1_CONFIG"], "96:16")
        env40, preds40 = cm.select(prof, [[40, 40], [40, 40]])
        self.assertEqual(preds40[0].variant, "bm64")
        self.assertEqual(env40["WEAVE_REG_PULL_BYTES"], "2048")
        pred = cm.predict(prof.variant("bm96"), [[40, 40], [80, 80]])
        self.assertEqual(pred.bottleneck_rank, 1)
        self.assertEqual(pred.per_rank_us[1], max(pred.per_rank_us))

    def test_feature_prediction_matches_expert_formula(self):
        rng = random.Random(20261126)
        for _ in range(200):
            world = rng.randint(1, 4)
            epr = rng.randint(1, 17)
            hists = [[rng.choice([0, 0, 1, 2, 7, 31, 64, 65, 127, 257])
                      for _ in range(epr)] for _ in range(world)]
            v = cm.Variant("random", {}, rng.choice([16, 32, 64, 96]),
                           t0_us=rng.uniform(0, 20), tau_us=rng.uniform(0.1, 15),
                           gamma_us=rng.uniform(0.0, 0.2), tau_extra_us=rng.uniform(0.1, 15))
            feats = cm.features_from_hists(hists, [v.block_m])
            got = cm.predict_features(v, feats)
            per = [v.t0_us + sum(v.expert_cost_us(m) for m in h) for h in hists]
            j = max(range(world), key=lambda i: per[i])
            self.assertAlmostEqual(got.us, per[j], delta=1e-9)
            self.assertEqual(got.bottleneck_rank, j)
            self.assertEqual(got.per_rank_us, [round(us, 3) for us in per])
            self.assertEqual(cm.predict(v, hists), got)

    def test_feature_and_hist_selection_are_identical(self):
        prof = op_profile()
        prof.variants.append(cm.Variant("bm64_copy", {"WEAVE_GEMM1_CONFIG": "64:16:128"}, 64,
                                        t0_us=5.0, tau_us=9.0, gamma_us=0.04))
        self.assertEqual(prof.block_ms(), [64, 96])
        for hists in ([[80, 80], [80, 80]], [[0, 40], [100, 1]], [[0, 0], [0, 0]]):
            feats = cm.features_from_hists(hists, prof.block_ms())
            self.assertEqual(cm.select_features(prof, feats), cm.select(prof, hists))
            self.assertEqual(cm.select_features(prof, feats, allowed=["bm64"]),
                             cm.select(prof, hists, allowed=["bm64"]))

    def test_hardware_fixture_env(self):
        prof = cm.load_hw_profile(REPO / "tests" / "fixtures" / "hw_b300_ep4.json")
        env = prof.hardware_env(dispatch_warps=4, ep=4)
        self.assertEqual(env.get("WEAVE_REG_PULL_BYTES"), "2048")
        self.assertNotIn("WEAVE_DISPATCH_ACTIVE_SMS", env)
        self.assertEqual(prof.hardware_env(ep=1), {})

    def test_profile_roundtrip_and_legacy_pi_rejection(self):
        prof = op_profile()
        prof.variants[0].hot_us = 0.004
        with tempfile.TemporaryDirectory() as tmp:
            path = cm.save_json(prof.to_dict(), Path(tmp) / "op.json")
            back = cm.load_op_profile(path)
            self.assertEqual(back.to_dict(), prof.to_dict())
            self.assertNotIn("pi_us", path.read_text(encoding="utf-8"))
        raw = prof.to_dict()
        raw["variants"][0]["pi_us"] = 0.0
        self.assertEqual(cm.OpProfile.from_dict(raw).variants[0].tau_us, prof.variants[0].tau_us)
        raw["variants"][0]["pi_us"] = 0.02
        with self.assertRaises(ValueError):
            cm.OpProfile.from_dict(raw)
        with self.assertRaises(ValueError):
            cm.OpProfile.from_dict(dict(prof.to_dict(), schema="weave_costmodel_op/v0"))

    def test_to_dict_does_not_alias_the_live_profile(self):
        prof = op_profile()
        prof.method["points"] = [{"kind": "grid", "S": 1536}]
        before = deepcopy(prof.to_dict())
        raw = prof.to_dict()
        del raw["model"]["kernel_base"]
        raw["base_env"]["WEAVE_GEMM1_CONFIG"] = "999:999"
        raw["method"]["points"][0]["kind"] = "natural"
        raw["method"]["hw_profile"] = "/tmp/edited.json"
        self.assertEqual(prof.to_dict(), before)
        self.assertEqual(cm.OpProfile.from_dict(prof.to_dict()).to_dict(), before)

    def test_rank_cost_us_is_the_single_formula(self):
        rng = random.Random(5)
        for _ in range(200):
            v = cm.Variant("x", {}, rng.choice([32, 64, 96]),
                           t0_us=rng.uniform(0, 30), tau_us=rng.uniform(0.1, 8),
                           tau_extra_us=rng.uniform(0.1, 8), gamma_us=rng.uniform(0, 0.1),
                           psi_us=rng.uniform(0, 0.02), dup_us=rng.uniform(0, 0.02),
                           overlap_inv_p=rng.choice([1.0, 0.7, 0.35, 0.2]),
                           hot_us=rng.choice([0.0, 0.01]))
            f = {"experts": rng.randint(1, 40), "rows": rng.randint(1, 20000),
                 "k_tiles": {v.block_m: rng.randint(1, 400)},
                 "r_in": rng.randint(0, 5000), "u_in": rng.randint(0, 5000),
                 "hot_rows": rng.randint(0, 4096)}
            f["k_tiles"][v.block_m] += f["experts"]
            direct = v.t0_us + cm.rank_cost_us(
                f["experts"], f["rows"], f["k_tiles"][v.block_m] - f["experts"], 0,
                f["r_in"], f["u_in"], f["hot_rows"],
                tau_us=v.tau_us, tau_extra_us=v.tau2(), tau_extra2_us=0.0,
                gamma_us=v.gamma_us, psi_us=v.psi_us, dup_us=v.dup_us,
                overlap_inv_p=v.overlap_inv_p, hot_us=v.hot_us)
            self.assertAlmostEqual(cm.predict_features(v, [f]).us, direct, delta=1e-9)

    def test_grid_topk_concentrated_and_roofline_fit(self):
        tk, s = cm.grid_topk_concentrated(128, 4, 4, 16, 128)
        self.assertEqual(s, 512)
        for f in cm.features_from_topk(tk, 128, 4, [64, 128]):
            self.assertEqual((f["rows"], f["r_in"], f["u_in"]), (512, 512, 256))

        pts = cc.design_roofline(128, 4, 4, 8192)
        for kind in ("grid", "comm", "concentrated"):
            self.assertTrue(any(p["kind"] == kind for p in pts))

        planted = cm.Variant("p", {}, 128, t0_us=45.0, tau_us=2.0, tau_extra_us=1.2,
                             gamma_us=0.012, psi_us=0.004, dup_us=0.018, overlap_inv_p=0.35)
        fpts = []
        for p in pts:
            gtk, _ = routing_for(p, 128, 4, 4)
            f = cm.features_from_topk(gtk, 128, 4, [128])[0]
            fpts.append(dict(feat=f, us=cm.predict_features(planted, [f]).us))
        coef = cm.fit_variant_roofline(fpts, 128)
        self.assertLess(coef["stats"]["rms_rel"], 0.01)
        fitted = cm.apply_fit_roofline(cm.Variant("p", {}, 128), coef)
        for item in fpts:
            got = cm.predict_features(fitted, [item["feat"]]).us
            self.assertAlmostEqual(got, item["us"], delta=max(2.0, 0.02 * item["us"]))

    def test_single_row_experts_exclude_tall_tiles(self):
        # With one row per active expert a 64-row tile is pure padding and the per-tile
        # tau (fitted on filled tiles) does not describe the work.  The selector must drop
        # the tall tiles there, and must leave every larger shape untouched.
        tall = cm.Variant("tall", {"WEAVE_GEMM1_CONFIG": "64"}, 64, t0_us=10.0, tau_us=1.0)
        short = cm.Variant("short", {"WEAVE_GEMM1_CONFIG": "32"}, 32, t0_us=12.0, tau_us=2.0)
        prof = cm.OpProfile(hw_id="h20", model={}, variants=[tall, short], base_env={})
        tiny = [dict(experts=12, rows=12, k_tiles={32: 12, 64: 12}, hot_rows=1)]
        self.assertEqual(cm.select_features(prof, tiny)[1][0].variant, "short")
        self.assertEqual([p.variant for p in cm.select_features(prof, tiny)[1]], ["short"])
        # mean rows/expert >= 2 keeps the full candidate set and the original ordering
        big = [dict(experts=12, rows=36, k_tiles={32: 24, 64: 12}, hot_rows=3)]
        self.assertEqual(cm.select_features(prof, big)[1][0].variant, "tall")
        self.assertEqual(len(cm.select_features(prof, big)[1]), 2)
        # The table paths (runtime selector) must apply the identical filter.
        table = cm.pack_coeff_table(prof, (32, 64))
        rows_tiny = [[12, 12, 12, 12, 0, 0, 1]]
        idx, _, _ = cm.select_table_rows(table, rows_tiny)
        self.assertEqual(prof.variants[idx].name, "short")
        rows_big = [[12, 36, 24, 12, 0, 0, 3]]
        idx, _, _ = cm.select_table_rows(table, rows_big)
        self.assertEqual(prof.variants[idx].name, "tall")

    def test_grid_topk_skew_identifies_hot_coefficient(self):
        # Every other calibration design gives each active expert the same row count, so
        # hot_rows == rows/experts and the `hot` coefficient is unidentifiable.  The skew
        # design must break that degeneracy while staying in the same rows/k_tiles range.
        E, K, W, A, T = 256, 8, 8, 32, 1024
        for hp in (55, 90):
            tk, s = cm.grid_topk_skew(E, K, W, A, T, hp)
            self.assertEqual(s, W * T)
            for row in tk:
                self.assertEqual(len(set(row)), K)
            f = cm.features_from_topk(tk, E, W, [64])[0]
            self.assertEqual(f["experts"], A)
            self.assertEqual(f["rows"], W * T * K // W)
            mean = f["rows"] / f["experts"]
            self.assertGreater(f["hot_rows"] / mean, 2.0)

        base = cm.features_from_topk(cm.grid_topk_comm(E, K, W, A, T, K)[0], E, W, [64])[0]
        self.assertAlmostEqual(base["hot_rows"] / (base["rows"] / base["experts"]), 1.0, delta=0.05)

        pts = cc.design_roofline(E, K, W, 16384)
        self.assertTrue(any(p["kind"] == "skew" for p in pts))
        # The validation routings must never leak into the calibration design.
        self.assertFalse(any(p["kind"] in ("uniform", "zipf", "zipf:0.7", "zipf:1.2", "zipf:2.0")
                             for p in pts))

        planted = cm.Variant("p", {}, 64, t0_us=50.0, tau_us=3.0, tau_extra_us=2.0,
                             gamma_us=0.020, psi_us=0.002, dup_us=0.001, hot_us=0.030,
                             overlap_inv_p=1.0)
        fpts = []
        for p in pts:
            gtk, _ = routing_for(p, E, K, W)
            f = cm.features_from_topk(gtk, E, W, [64])[0]
            fpts.append(dict(feat=f, us=cm.predict_features(planted, [f]).us))
        coef = cm.fit_variant_roofline(fpts, 64)
        fitted = cm.apply_fit_roofline(cm.Variant("p", {}, 64), coef)
        self.assertGreater(fitted.hot_us, 0.0)
        self.assertLess(coef["stats"]["rms_rel"], 0.02)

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

    def test_hot_rows_survives_the_integer_feature_matrix(self):
        rows = [[32, 1024, 32, 32, 896, 512, 777]]
        got = feat.rows_to_feature_dicts(rows, (32, 64))[0]
        self.assertEqual(got["hot_rows"], 777)
        self.assertEqual(got["r_in"], 896)
        self.assertEqual(got["u_in"], 512)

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

        cm_hdr = (REPO / "weave_moe" / "include" / "deep_gemm" / "scheduler" / "weave_cost_model.cuh").read_text(encoding="utf-8")
        for forbidden in (
            "get_hardware_spec", "get_candidate_set", "evaluate_spatial_candidate",
            "t_handoff_us", "48.0f", "4200.0f", "3100.0f", "255.0f", "210.0f",
            "360.0f", "205.0f", "OnlineRoutingPolicy", "selected_scatter_mode",
            "selected_block_m", "kReduceGbpsPerWarp",
        ):
            self.assertNotIn(forbidden, cm_hdr)

    def test_bench_costmodel_e2e_selftest(self):
        spec = importlib.util.spec_from_file_location(
            "_weave_bench_costmodel_e2e", REPO / "tests" / "bench_costmodel_e2e.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        self.assertEqual(mod.run_selftest(), 0)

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
        tree = ast.parse((REPO / "weave_moe" / "mega" / "costmodel_calibrate.py").read_text(encoding="utf-8"))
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

    def test_all_four_selectors_agree_on_the_bundled_profiles(self):
        # select_features (calibration), select_matrix, select_table_rows and the fused
        # select_table_vec (runtime) must pick the same variant: a divergence would mean
        # calibration reports a choice the runtime does not make. Uses the real package
        # when it is importable so the C++ fused path is covered too.
        try:
            from weave_moe.mega import costmodel as use_cm, features as use_feat
        except Exception:
            use_cm, use_feat = cm, feat
        rng = random.Random(7)
        checked = 0
        for path in sorted((REPO / "weave_moe" / "mega" / "profiles").glob("op__*.json")):
            prof = use_cm.load_op_profile(path)
            if not prof.variants:
                continue
            E, K = int(prof.model["E"]), int(prof.model["K"])
            W = int(prof.model.get("ep", 4))
            bms = tuple(prof.block_ms())
            table = use_cm.pack_coeff_table(prof, bms)
            for _ in range(12):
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
                    self.assertEqual(len(set(names)), 1, (path.name, nt, def_bm, mg, names))
                    checked += 1
        self.assertGreaterEqual(checked, 500)


if __name__ == "__main__":
    unittest.main()
