"""CPU-only tests for the single measured cost model (``weave_moe/mega/costmodel.py``).

One cost formula (``rank_cost_us``), one fitting form (``fit_variant_roofline``),
one candidate generator (``costmodel_calibrate.variants_roofline``).  The legacy
bucket search / v3 linear fit / C selector are gone and must stay gone.
"""

from __future__ import annotations

import random
import sys
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _costmodel_helpers import (  # noqa: E402
    REPO, cc, cm, feat, op_profile, routing_for,
)


class CostModelTests(unittest.TestCase):
    def test_preview_caps_skew_when_every_expert_is_selected(self):
        from weave_moe._cli_explain import _synthetic_routing_vec

        # Every token visits all eight experts. The two ranks own two and one
        # tokens respectively, so the remote rows are exactly four and eight.
        for kind in ("hot:1", "zipf:3", "uniform", "concentrated"):
            with self.subTest(kind=kind):
                vec = _synthetic_routing_vec(kind, 8, 8, 2, 3)
                self.assertEqual(vec, [3] * 8 + [4, 8, 1, 2])

    def test_preview_histograms_conserve_global_assignments(self):
        from weave_moe._cli_explain import _synthetic_routing_vec

        for kind in ("uniform", "zipf:2", "hot:0.7", "concentrated"):
            for ep, k, tokens in [(4, 8, 24), (4, 6, 9), (8, 8, 1), (1, 8, 31), (4, 8, 0)]:
                with self.subTest(kind=kind, ep=ep, tokens=tokens):
                    vec = _synthetic_routing_vec(kind, 256, k, ep, tokens)
                    hist, remote, unique = vec[:256], vec[256:256 + ep], vec[256 + ep:]
                    self.assertEqual(len(vec), 256 + 2 * ep)
                    self.assertEqual(sum(hist), tokens * k)
                    self.assertTrue(all(0 <= n <= tokens for n in hist))
                    for r, u in zip(remote, unique):
                        self.assertTrue(0 <= u <= r <= u * k)
                    if ep == 1:
                        self.assertEqual(remote + unique, [0, 0])

    def test_concentrated_preview_counts_all_senders_and_two_destinations(self):
        from weave_moe._cli_explain import _synthetic_routing_vec

        vec = _synthetic_routing_vec("concentrated", 512, 10, 8, 1024)
        self.assertEqual(vec[:512], [20] * 512)
        self.assertEqual(vec[512:520], [1120] * 8)
        self.assertEqual(vec[520:], [224] * 8)
        for kind in ("hot:-1", "hot:1.1", "zipf:nan", "zipf:-0.5", "unknown"):
            with self.assertRaises(SystemExit):
                _synthetic_routing_vec(kind, 512, 10, 8, 1024)

    def test_concentrated_preview_with_bundled_profiles(self):
        import json
        from contextlib import redirect_stdout
        from io import StringIO

        from weave_moe import cli

        for hw_id in ("sm100_nvidia_b200_152sm_ep4", "sm103_nvidia_b300_148sm_ep4",
                      "sm90_nvidia_h20_78sm_ep8", "gfx942_amd_instinct_mi308x_80cu_ep8"):
            ep = int(hw_id[-1])
            args = ["--model", "qwen3.5-397b", "--routing", "concentrated", "--tokens", "1024",
                    "--ep", str(ep), "--hw-id", hw_id]
            for command in ("select", "explain"):
                stream = StringIO()
                with self.subTest(hw=hw_id, command=command), redirect_stdout(stream):
                    opts = ["--json"] if command == "explain" else []
                    self.assertEqual(cli.main([command, *args, *opts]), 0)
                    out = json.loads(stream.getvalue())
                    if command == "explain":
                        self.assertEqual(out["routing"]["rows_total"], 10240)
                    else:
                        self.assertTrue(out["selected_variant"])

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

    def test_hot_rows_survives_the_integer_feature_matrix(self):
        rows = [[32, 1024, 32, 32, 896, 512, 777]]
        got = feat.rows_to_feature_dicts(rows, (32, 64))[0]
        self.assertEqual(got["hot_rows"], 777)
        self.assertEqual(got["r_in"], 896)
        self.assertEqual(got["u_in"], 512)


if __name__ == "__main__":
    unittest.main()
