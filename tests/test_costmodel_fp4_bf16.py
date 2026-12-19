"""Pure-Python unit tests for NVFP4 (fp4xfp4) and BF16 cost model support."""
import pathlib
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
if str(REPO / "tests") not in sys.path:
    sys.path.insert(0, str(REPO / "tests"))

from weave_test_doubles import load_mega

_mega = load_mega()
cfg = _mega["config"]
fp = _mega["fingerprint"]
cm = _mega["costmodel"]
cc = _mega["costmodel_calibrate"]


class CostModelFp4Bf16Tests(unittest.TestCase):
    def setUp(self):
        self.hwp = cm.load_hw_profile(REPO / "tests" / "fixtures" / "hw_b300_ep4.json")

    def test_act_row_bytes_all_models(self):
        for name, (_e, _k, h, _i) in fp.MODEL_PRESETS.items():
            self.assertEqual(cfg.act_row_bytes(h, "fp4xfp4"), h // 2, name)
            self.assertEqual(cfg.act_row_bytes(h, "nvfp4"), h // 2, name)
            self.assertEqual(cfg.act_row_bytes(h, "bf16"), 2 * h, name)
            self.assertEqual(cfg.act_row_bytes(h, "bf16xbf16"), 2 * h, name)

    def test_static_legal_fp4_constraints(self):
        # Symmetric store passes
        self.assertIsNone(cfg.static_legal(
            {"WEAVE_GEMM1_CONFIG": "96:16", "WEAVE_GEMM2_CONFIG": "96:16"},
            "blackwell", ep=4, row_bytes=4096, mma_type="fp4xfp4"))
        # Asymmetric store rejected
        self.assertIsNotNone(cfg.static_legal(
            {"WEAVE_GEMM1_CONFIG": "96:16", "WEAVE_GEMM2_CONFIG": "96:8"},
            "blackwell", ep=4, row_bytes=4096, mma_type="fp4xfp4"))
        # WEAVE_REG_PULL_BYTES rejected for fp4xfp4
        self.assertIsNotNone(cfg.static_legal(
            {"WEAVE_GEMM1_CONFIG": "128:32", "WEAVE_REG_PULL_BYTES": "2048"},
            "blackwell", ep=4, row_bytes=4096, mma_type="fp4xfp4"))
        # BM=80, 240, 256 rejected for fp4xfp4 (layout::nv_moe::kCandidateBlockM is {8,16,32,64,96,128,192})
        for bad_bm in ("80:8", "240:24", "256:32"):
            self.assertIsNotNone(cfg.static_legal(
                {"WEAVE_GEMM1_CONFIG": bad_bm, "WEAVE_GEMM2_CONFIG": bad_bm},
                "blackwell", ep=4, row_bytes=4096, mma_type="fp4xfp4"), bad_bm)
        # WEAVE_DISPATCH_WARPS=8 rejected for fp4xfp4 (exceeds 64512-reg static assert)
        self.assertIsNotNone(cfg.static_legal(
            {"WEAVE_GEMM1_CONFIG": "128:32", "WEAVE_DISPATCH_WARPS": "8"},
            "blackwell", ep=4, row_bytes=4096, mma_type="fp4xfp4"))
        # WEAVE_DISPATCH_ACTIVE_SMS=128 legal
        self.assertIsNone(cfg.static_legal(
            {"WEAVE_GEMM1_CONFIG": "128:32", "WEAVE_DISPATCH_ACTIVE_SMS": "128"},
            "blackwell", ep=4, row_bytes=4096, mma_type="fp4xfp4"))

    def test_static_legal_bf16_constraints(self):
        # Symmetric BM and STORE_BM pass
        self.assertIsNone(cfg.static_legal(
            {"WEAVE_GEMM1_CONFIG": "240:40:128", "WEAVE_GEMM2_CONFIG": "240:40:128", "WEAVE_REG_PULL_BYTES": "2048"},
            "blackwell", ep=4, row_bytes=12288, mma_type="bf16"))
        # Decoupled BM1 != BM2 rejected
        self.assertIsNotNone(cfg.static_legal(
            {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "128:32:128"},
            "blackwell", ep=4, row_bytes=12288, mma_type="bf16"))
        # Asymmetric STORE_BM rejected
        self.assertIsNotNone(cfg.static_legal(
            {"WEAVE_GEMM1_CONFIG": "96:16:128", "WEAVE_GEMM2_CONFIG": "96:8:128"},
            "blackwell", ep=4, row_bytes=12288, mma_type="bf16"))
        # WEAVE_DISPATCH_WARPS=8 rejected for bf16 (exceeds 64512-reg static assert)
        self.assertIsNotNone(cfg.static_legal(
            {"WEAVE_GEMM1_CONFIG": "128:32:128", "WEAVE_DISPATCH_WARPS": "8"},
            "blackwell", ep=4, row_bytes=12288, mma_type="bf16"))
        # REG_PULL_BYTES must divide 2*H (for H=3072, row=6144, 4096 fails)
        self.assertIsNotNone(cfg.static_legal(
            {"WEAVE_GEMM1_CONFIG": "128:32:128", "WEAVE_REG_PULL_BYTES": "4096"},
            "blackwell", ep=4, row_bytes=6144, mma_type="bf16"))

    def test_variants_roofline_fp4_and_bf16(self):
        # Construct a profile whose 128-SM ingress reaches >=95% of all-SM ingress (d_sms=128)
        hwp_d128 = cm.HwProfile.from_dict(self.hwp.to_dict())
        hwp_d128.b_in_gbps["4"] = [[16, 69.35], [32, 134.12], [64, 262.17], [96, 386.35], [128, 549.63], [148, 558.51]]

        v_fp4 = cc.variants_roofline("blackwell", hwp=hwp_d128, ep=4, row_bytes=4096, mma_type="fp4xfp4")
        names_fp4 = [v.name for v in v_fp4]
        self.assertIn("bm96", names_fp4)
        self.assertIn("bm192", names_fp4)
        self.assertNotIn("bm80", names_fp4)
        self.assertNotIn("bm240", names_fp4)
        self.assertIn("bm128+d128", names_fp4)
        self.assertFalse(any("+dw8" in n for n in names_fp4))
        self.assertFalse(any("+rp" in n for n in names_fp4))
        for v in v_fp4:
            self.assertIsNone(cfg.static_legal(v.env, "blackwell", ep=4, row_bytes=4096, mma_type="fp4xfp4"), v)

        v_bf16 = cc.variants_roofline("blackwell", hwp=hwp_d128, ep=4, row_bytes=16384, mma_type="bf16")
        names_bf16 = [v.name for v in v_bf16]
        self.assertIn("bm240", names_bf16)
        self.assertIn("bm128+rp2048", names_bf16)
        self.assertIn("bm128+d128", names_bf16)
        self.assertFalse(any("+dw8" in n for n in names_bf16))
        for v in v_bf16:
            self.assertIsNone(cfg.static_legal(v.env, "blackwell", ep=4, row_bytes=16384, mma_type="bf16"), v)

    def test_grid_topk_imbalanced_valid_and_deterministic(self):
        for name, (e, k, _h, _i) in fp.MODEL_PRESETS.items():
            world, a, t_r = 4, min(250, e // 4), 1024
            shares = [0.5] + [0.5 / 3] * 3
            tk, s = cm.grid_topk_imbalanced(e, k, world, a, t_r, shares)
            self.assertEqual(s, world * t_r, name)
            self.assertEqual(len(tk), s, name)
            for row in tk:
                self.assertEqual(len(row), k, name)
                self.assertEqual(len(set(row)), k, name)
                self.assertTrue(all(0 <= x < e for x in row), name)
            tk2, _ = cm.grid_topk_imbalanced(e, k, world, a, t_r, shares)
            self.assertEqual(tk, tk2, name)

    def test_grid_topk_imbalanced_hits_the_imbalanced_regime(self):
        # Synthetic calibration must cover "one rank holds >2x the average rows"
        # using synthetic routings, never the validation routing generators.
        for name, (e, k, _h, _i) in fp.MODEL_PRESETS.items():
            world, a, t_r = 4, min(250, e // 4), 2048
            for hs, want in ((0.50, 2.0), (0.65, 2.6)):
                shares = [hs] + [(1.0 - hs) / (world - 1)] * (world - 1)
                tk, s = cm.grid_topk_imbalanced(e, k, world, a, t_r, shares)
                feats = cm.features_from_topk(tk, e, world, [64, 128])
                rows = [f["rows"] for f in feats]
                avg = sum(rows) / world
                self.assertGreaterEqual(rows[0] / avg, want - 0.02, (name, hs, rows))
                self.assertEqual(sum(rows), s * k, name)
            # within-rank expert tail: the hottest expert of rank 0 far exceeds its rank mean
            shares = [0.4] + [0.6 / (world - 1)] * (world - 1)
            tk, _s = cm.grid_topk_imbalanced(e, k, world, a, t_r, shares, hot_expert_share=0.25)
            hists = cm.rank_histograms_from_topk(tk, e, world)
            self.assertGreater(max(hists[0]) / (sum(hists[0]) / a), 3.0, name)

    def test_design_roofline_fp4_bf16_is_synthetic_only(self):
        for mma in ("fp4xfp4", "bf16"):
            for name, (e, k, _h, _i) in fp.MODEL_PRESETS.items():
                pts = cc.design_roofline(e, k, 4, 16384, mma_type=mma)
                kinds = {p["kind"] for p in pts}
                self.assertTrue(kinds <= {"grid", "spread", "comm", "concentrated", "imbalanced", "k_hot", "skew"}, (mma, name, kinds))
                self.assertIn("imbalanced", kinds, (mma, name))
                self.assertIn("k_hot", kinds, (mma, name))
                self.assertFalse(any("routing" in p or "rseed" in p for p in pts), (mma, name))
                imb = [p for p in pts if p["kind"] == "imbalanced"]
                self.assertTrue(any(p["hot_share"] >= 0.5 for p in imb), (mma, name))
                self.assertTrue(any(p.get("hot_expert_share", 0.0) > 0.0 for p in imb), (mma, name))
                # round B: the imbalanced ladder must reach the small/mid lengths where the
                # residual reference-group regret sat, and must never land on a held-out length
                imb_s = {4 * p["t_r"] for p in imb}
                self.assertTrue({1024, 4096, 8192, 16384} <= imb_s, (mma, name, imb_s))
                self.assertFalse(imb_s & {2048, 6144, 12288}, (mma, name, imb_s))
                self.assertFalse(any("routing" in p for p in pts), (mma, name))
        # fp8xfp4 keeps its previously validated design (no imbalanced points)
        pts8 = cc.design_roofline(256, 8, 4, 16384, mma_type="fp8xfp4")
        self.assertNotIn("imbalanced", {p["kind"] for p in pts8})

    def test_design_imbalanced_covers_dedup_and_3x_rows(self):
        """Round C: the ladder must span the dedup ratio and the 3x-row regime, not just 0.25/2.6x."""
        for mma in ("fp4xfp4", "bf16"):
            pts = cc.design_roofline(128, 4, 4, 16384, mma_type=mma)
            imb = [p for p in pts if p["kind"] == "imbalanced"]
            seen = []
            for p in imb:
                shares = [p["hot_share"]] + [(1.0 - p["hot_share"]) / 3.0] * 3
                tk, _s = cm.grid_topk_imbalanced(128, 4, 4, p["a"], p["t_r"], shares,
                                                 hot_expert_share=p.get("hot_expert_share", 0.0))
                feats = cm.features_from_topk(tk, 128, 4, [192])
                j = max(range(4), key=lambda i: feats[i]["rows"])
                f = feats[j]
                mean = sum(x["rows"] for x in feats) / 4.0
                seen.append((f["rows"] / mean, f["u_in"] / max(f["r_in"], 1)))
            self.assertTrue(max(i for i, _ in seen) >= 2.99, (mma, max(i for i, _ in seen)))
            self.assertTrue(max(d for _, d in seen) >= 0.60, (mma, max(d for _, d in seen)))
            self.assertTrue(sum(1 for _, d in seen if d >= 0.35) >= 8, (mma, seen))
            self.assertTrue(sum(1 for _, d in seen if 0.35 <= d <= 0.50) >= 4, (mma, seen))

    def test_l0_comm_bounds_precision(self):
        b_fp4 = cc.l0_comm_bounds(self.hwp, 8192, mma_type="fp4xfp4")
        b_bf16 = cc.l0_comm_bounds(self.hwp, 8192, mma_type="bf16")
        self.assertEqual(b_fp4["row_in_bytes"], 8192 // 2 + 8192 // 16)
        self.assertEqual(b_bf16["row_in_bytes"], 16384)
        self.assertEqual(b_fp4["row_out_bytes"], 16384)


if __name__ == "__main__":
    unittest.main()
