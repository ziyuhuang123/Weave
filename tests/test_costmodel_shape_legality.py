"""WEAVE_REG_PULL_BYTES must divide the dispatched token row (mega_moe.hpp:737).

Regression: the L0 rule picked 2048 B for every model on B300, so Qwen3.5-122B (H=3072, FP8 rows
of 3072 B) failed to compile in every variant."""
import os
import pathlib
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))

from weave_test_doubles import load_mega  # noqa: E402

_M = load_mega()
cm = _M["costmodel"]
cc = _M["costmodel_calibrate"]
at = _M["config"]
fp = _M["fingerprint"]
prec = _M["precision"]


class RegPullShapeLegality(unittest.TestCase):
    def setUp(self):
        self.hwp = cm.load_hw_profile(REPO / "tests" / "fixtures" / "hw_b300_ep4.json")

    def test_row_bytes(self):
        self.assertEqual(at.act_row_bytes(3072, "fp8xfp4"), 3072)
        self.assertEqual(at.act_row_bytes(3072, "bf16xbf16"), 6144)
        self.assertEqual(at.act_row_bytes(3072, "fp4xfp4"), 1536)

    def test_pull_chunk_divides_row_for_all_paper_models(self):
        for hidden in (2048, 3072, 4096, 6144, 8192):
            row = at.act_row_bytes(hidden, "fp8xfp4")
            q = self.hwp.reg_pull_bytes(4, row_bytes=row)
            self.assertTrue(q == 0 or row % q == 0, (hidden, q))
            env = self.hwp.hardware_env(dispatch_warps=4, ep=4, row_bytes=row)
            rp = int(env.get("WEAVE_REG_PULL_BYTES", "0"))
            self.assertTrue(rp == 0 or row % rp == 0, (hidden, env))
            self.assertIsNone(at.static_legal(env, "blackwell", ep=4, row_bytes=row), (hidden, env))

    def test_unrestricted_call_unchanged(self):
        # without a row size the rule is the measured one, as before
        self.assertEqual(self.hwp.reg_pull_bytes(4), self.hwp.reg_pull_bytes(4, row_bytes=0))

    def test_static_legal_rejects_non_dividing_chunk(self):
        env = {"WEAVE_REG_PULL_BYTES": "2048"}
        self.assertIsNotNone(at.static_legal(env, "blackwell", ep=4, row_bytes=3072))
        self.assertIsNone(at.static_legal(env, "blackwell", ep=4, row_bytes=4096))
        self.assertIsNone(at.static_legal(env, "blackwell", ep=4))


    def test_insufficient_bandwidth_chunk_falls_back_to_smem(self):
        # row=1536B: its only legal divisors (512, 1536) both miss the B_in floor at
        # 4 warps, so the rule must fall back to SMEM (no register pull).
        hwp = self.hwp
        need = hwp.b_in(hwp.num_sms, 4)
        for q in (512, 1536):
            self.assertLess(hwp.num_sms * 4 * hwp.b_w(q), need)
        self.assertEqual(hwp.reg_pull_bytes(4, row_bytes=1536), 0)
        env = hwp.hardware_env(dispatch_warps=4, ep=4, row_bytes=1536)
        self.assertNotIn("WEAVE_REG_PULL_BYTES", env)

    def test_widened_widths_pick_a_divisor_that_meets_the_floor(self):
        # #174/#135 widened the legal set to every 512B multiple <= 4096, so rows such
        # as 3072 now have a usable width where {1024, 2048, 4096} had none.  Assert the
        # rule itself (divides the row AND clears B_in), not just the selected number.
        hwp = self.hwp
        need = hwp.b_in(hwp.num_sms, 4)
        for row, expected in ((2560, 2560), (3072, 3072), (3584, 3584), (7168, 3584)):
            q = hwp.reg_pull_bytes(4, row_bytes=row)
            self.assertEqual(q, expected, row)
            self.assertEqual(row % q, 0, row)
            self.assertGreaterEqual(hwp.num_sms * 4 * hwp.b_w(q), need, row)
            env = hwp.hardware_env(dispatch_warps=4, ep=4, row_bytes=row)
            self.assertEqual(env.get("WEAVE_REG_PULL_BYTES"), str(q), row)
            self.assertIsNone(at.static_legal(env, "blackwell", ep=4, row_bytes=row), row)


class TwelveModelRegistryAndPrecisionGating(unittest.TestCase):
    def setUp(self):
        self.hwp_b300 = cm.load_hw_profile(REPO / "tests" / "fixtures" / "hw_b300_ep4.json")
        self.hw_b300 = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, 4)
        self.hw_h20 = fp.HardwareFingerprint(9, 0, "NVIDIA H20", 78, 232448, 52428800, 8)
        self.hw_mi308 = fp.HardwareFingerprint(9, 4, "AMD Instinct MI308X", 80, 65536, 4 * 2 ** 20, 8, "gfx942")

    def test_twelve_model_catalog_and_aliases(self):
        self.assertEqual(len(fp.PAPER_MODELS), 6)
        self.assertEqual(len(fp.OSS_MODELS), 6)
        self.assertEqual(len(fp.ALL_CALIBRATION_MODELS), 12)
        cat = fp.model_catalog()
        self.assertEqual(set(cat.keys()), set(fp.ALL_CALIBRATION_MODELS))
        expected_oss = {
            "qwen3-235b": (128, 8, 4096, 1536),
            "qwen3-30b-a3b": (128, 8, 2048, 768),
            "qwen2-57b": (64, 8, 3584, 2560),
            "deepseek-v3": (256, 8, 7168, 2048),
            "glm-4.5": (160, 8, 5120, 1536),
            "minimax-m2": (256, 8, 3072, 1536),
        }
        for name, dims in expected_oss.items():
            self.assertEqual(fp.resolve_model_preset(name), dims)
            self.assertEqual(cat[name]["group"], "oss")
        # Aliases and raw E_K_H_I tuple parsing
        self.assertEqual(fp.resolve_model_preset("qwen3-235b-a22b"), (128, 8, 4096, 1536))
        self.assertEqual(fp.resolve_model_preset("deepseek-v3-671b"), (256, 8, 7168, 2048))
        self.assertEqual(fp.resolve_model_preset("glm4.5"), (160, 8, 5120, 1536))
        self.assertEqual(fp.resolve_model_preset("E128_K8_H4096_I1536"), (128, 8, 4096, 1536))

    def test_exact_precision_gating_across_all_12_models_and_3_families(self):
        for name in fp.ALL_CALIBRATION_MODELS:
            E, K, H, I = fp.resolve_model_preset(name)
            # Blackwell EP4 & EP8
            for ep in (4, 8):
                sup_bw = prec.supported_precisions_for_shape(E, K, H, I, "blackwell", ep)
                if name == "qwen3-30b-a3b":
                    self.assertEqual(sup_bw, ("fp8xfp4", "bf16"), (name, ep, sup_bw))
                    why = prec.check_shape_precision_supported(E, K, H, I, "fp4xfp4", "blackwell", ep)
                    self.assertIsNotNone(why)
                    self.assertIn("512", why)
                else:
                    self.assertEqual(sup_bw, ("fp8xfp4", "fp4xfp4", "bf16"), (name, ep, sup_bw))
                self.assertIsNotNone(prec.check_shape_precision_supported(E, K, H, I, "fp8xfp8", "blackwell", ep))
            # Hopper EP8
            self.assertEqual(prec.supported_precisions_for_shape(E, K, H, I, "hopper", 8), ("fp8xfp8",), name)
            for bad in ("fp8xfp4", "fp4xfp4", "bf16"):
                self.assertIsNotNone(prec.check_shape_precision_supported(E, K, H, I, bad, "hopper", 8))
            # CDNA3 EP8
            self.assertEqual(prec.supported_precisions_for_shape(E, K, H, I, "cdna3", 8), ("fp8xfp8",), name)
            self.assertIsNotNone(prec.check_shape_precision_supported(E, K, H, I, "fp8xfp8", "cdna3", 4))
            self.assertEqual(prec.amd_ep8_prebuilt_supported(E, K, H, I), name in fp.PAPER_MODELS)

        # Edge rejections: H not divisible by 512 on fp8xfp4, E%ep!=0, K>12 on CDNA3, H>8192 on Hopper
        self.assertIsNotNone(prec.check_shape_precision_supported(128, 8, 256, 512, "fp8xfp4", "blackwell", 4))
        self.assertIsNone(prec.check_shape_precision_supported(128, 8, 256, 512, "bf16", "blackwell", 4))
        self.assertIsNotNone(prec.check_shape_precision_supported(100, 8, 4096, 1536, "fp8xfp4", "blackwell", 8))
        self.assertIsNotNone(prec.check_shape_precision_supported(128, 16, 4096, 1024, "fp8xfp8", "cdna3", 8))
        self.assertIsNotNone(prec.check_shape_precision_supported(128, 8, 8448, 1024, "fp8xfp8", "hopper", 8))

    def test_all_12_models_produce_legal_variants_and_synthetic_designs(self):
        targets = (
            ("blackwell", self.hw_b300, self.hwp_b300, 4),
            ("hopper", self.hw_h20, None, 8),
            ("cdna3", self.hw_mi308, None, 8),
        )
        for name in fp.ALL_CALIBRATION_MODELS:
            E, K, H, I = fp.resolve_model_preset(name)
            for fam, hw, hwp, ep in targets:
                for mma in prec.supported_precisions_for_shape(E, K, H, I, fam, ep):
                    row_b = at.act_row_bytes(H, mma)
                    vs = cc.variants_roofline(fam, hw=hw, hwp=hwp, ep=ep, row_bytes=row_b,
                                              mma_type=mma, model_dims=(E, K, H, I))
                    self.assertTrue(vs, (name, fam, mma))
                    for v in vs:
                        why = at.static_legal(v.env, fam, ep=ep, row_bytes=row_b, mma_type=mma)
                        self.assertIsNone(why, (name, fam, mma, v.name, why))
                    pts = cc.design_roofline(E, K, ep, 8192, mma_type=mma, family=fam)
                    self.assertTrue(any(p["kind"] == "k_hot" for p in pts), (name, fam, mma))
                    self.assertFalse(any(p["kind"] == "natural" for p in pts), (name, fam, mma))
                    # Smoke-check every k_hot point builds distinct-K routing cleanly
                    for p in pts:
                        if p["kind"] == "k_hot":
                            tk, s, _, _ = cc.build_calibration_topk(p, E, K, ep)
                            self.assertEqual(len(tk), s)
                            self.assertEqual(len(set(tk[0])), K)


class Fp8xfp4IntermediateAlignmentIsBaseDependent(unittest.TestCase):
    """v1 needs I%512, the v2 bases need I%128 -- measured, not assumed.

    b300, H=2048, E=8, K=2, S=256: v1 I=768 fails at buffer construction with
    "num_bytes % 16 == 0 or not require_tma_alignment" (layout/mega_moe.cuh:390);
    v2 I=768 builds, launches and matches the FP32 reference (cos 0.9968442916870117).
    Evidence: results/mega_moe/fp8xfp4_i_alignment_v1_v2.json.
    """

    def test_align_per_base(self):
        self.assertEqual(prec.fp8xfp4_intermediate_align("v1"), 512)
        self.assertEqual(prec.fp8xfp4_intermediate_align("legacy"), 512)
        self.assertEqual(prec.fp8xfp4_intermediate_align("v2"), 128)
        self.assertEqual(prec.fp8xfp4_intermediate_align("v2_sgl"), 128)

    def test_the_calibration_legality_gate_follows_the_base(self):
        # I=768 is legal on v2 and illegal on v1; the enumerators in recalibrate.py
        # and costmodel_calibrate.py use this gate, so it must not advertise a shape
        # that cannot be built on the base being calibrated.
        self.assertIsNone(prec.check_shape_precision_supported(
            8, 2, 2048, 768, "fp8xfp4", "sm10x", 1, kernel_base="v2"))
        why = prec.check_shape_precision_supported(
            8, 2, 2048, 768, "fp8xfp4", "sm10x", 1, kernel_base="v1")
        self.assertIsNotNone(why)
        self.assertIn("512", why)
        # I=384 separates %128 from %256.
        self.assertIsNone(prec.check_shape_precision_supported(
            8, 2, 2048, 384, "fp8xfp4", "sm10x", 1, kernel_base="v2"))
        self.assertIsNotNone(prec.check_shape_precision_supported(
            8, 2, 2048, 384, "fp8xfp4", "sm10x", 1, kernel_base="v1"))
        # hidden alignment is 512 on both bases (H=768 is %256 but not %512).
        for base in ("v1", "v2"):
            self.assertIsNotNone(prec.check_shape_precision_supported(
                8, 2, 768, 512, "fp8xfp4", "sm10x", 1, kernel_base=base))

    def test_both_gates_agree_across_the_whole_catalog_on_both_bases(self):
        import weave_moe
        names = list(fp.PAPER_MODELS) + [n for n in getattr(fp, "OSS_MODELS", ())
                                         if n not in fp.PAPER_MODELS]
        self.assertGreaterEqual(len(names), 12)
        changed = []
        for name in names:
            E, K, H, I = fp.resolve_model_preset(name)
            ops = {}
            for base in ("v1", "v2"):
                os.environ["WEAVE_KERNEL_BASE"] = base
                try:
                    rep = weave_moe.supports_moe_config(
                        num_experts=E, top_k=K, hidden_size=H, intermediate_size=I,
                        ep_size=4, precision_mode="fp8xfp4", backend_override="sm100")
                    legal = prec.check_shape_precision_supported(
                        E, K, H, I, "fp8xfp4", "sm10x", 4, kernel_base=base) is None
                finally:
                    os.environ.pop("WEAVE_KERNEL_BASE", None)
                self.assertEqual(bool(rep.supported), legal, (name, base, rep.reason))
                ops[base] = bool(rep.supported)
            if ops["v1"] != ops["v2"]:
                changed.append((name, I))
        # Measured: qwen3-30b-a3b (I=768) is the only catalog model whose verdict differs
        # by base. I=1536 is a multiple of 512, so those models were never affected.
        self.assertEqual(changed, [("qwen3-30b-a3b", 768)], changed)

    def test_the_gate_defaults_to_the_ambient_base(self):
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {"WEAVE_KERNEL_BASE": "v1"}):
            self.assertEqual(prec.fp8xfp4_intermediate_align(), 512)
            self.assertIsNotNone(prec.check_shape_precision_supported(
                8, 2, 2048, 768, "fp8xfp4", "sm10x", 1))
        with mock.patch.dict(os.environ, {"WEAVE_KERNEL_BASE": "v2"}):
            self.assertEqual(prec.fp8xfp4_intermediate_align(), 128)
            self.assertIsNone(prec.check_shape_precision_supported(
                8, 2, 2048, 768, "fp8xfp4", "sm10x", 1))


class LegacySm10xFp8WeightSpelling(unittest.TestCase):
    """``SymmBuffer(mma_type='fp8xfp8')`` on SM10x is kept on purpose, not removed.

    precision.py's module docstring documents it as the fp8xfp4-layout buffer for
    FP8-E4M3 weights (backend 0, not the SM90 backend 2), and the SM10x fp8xfp4
    host generates that spelling itself when the weights are FP8.
    test_mega_moe_main_contracts used to assert the opposite.
    """

    def test_sm10x_accepts_it_and_serves_the_fp8xfp4_backend(self):
        sm10x = prec.GpuArch("sm10x", "sm_103")
        self.assertEqual(prec.resolve_symm_buffer_mma_type("fp8xfp8", sm10x), "fp8xfp8")
        self.assertEqual(prec.symm_buffer_precision("fp8xfp8"), "fp8xfp4")
        self.assertEqual(prec.LEGACY_SM10X_FP8_WEIGHT_BUFFER, "fp8xfp8")

    def test_it_is_refused_on_sm90_which_has_its_own_buffer(self):
        sm90 = prec.GpuArch("sm90", "sm_90")
        with self.assertRaises(ValueError):
            prec.resolve_symm_buffer_mma_type("fp8xfp8", sm90)

    def test_the_cxx_api_still_generates_the_spelling_for_fp8_weights(self):
        text = (REPO / "csrc" / "apis" / "mega_moe_v2.cpp").read_text(encoding="utf-8")
        self.assertIn('l1_weights.scalar_type() == torch::kFloat8_e4m3fn ? "fp8xfp8" : "fp8xfp4"', text)


class DispatchWarps8WideExpertTable(unittest.TestCase):
    """8 dispatch warps fault on the wide-expert-table scheduler (E/ep > 256).

    Measured on B300 EP2: Kimi-K3 (E896, epr 448) bm64+dw8 and bm128+dw8 both raised
    CUDBG_EXCEPTION_WARP_ILLEGAL_INSTR_PARAM, while Qwen3.8 (E512, epr 256) launched all
    43 candidates including every dw8 arm. A candidate the kernel faults on must never
    reach the selector: the fault poisons the CUDA context, so a per-arm try/except in a
    sweep cannot contain it.
    """

    DW8 = {"WEAVE_DISPATCH_WARPS": "8", "WEAVE_GEMM1_CONFIG": "64:16:128",
           "WEAVE_GEMM2_CONFIG": "64:16:128"}

    def test_refused_above_256_experts_per_rank(self):
        for E, ep in ((896, 2), (896, 1), (512, 1), (1024, 2)):
            why = at.static_legal(self.DW8, "blackwell", ep=ep, row_bytes=7168,
                                  mma_type="fp8xfp4", num_experts=E)
            self.assertIsNotNone(why, (E, ep))
            self.assertIn("wide-expert-table", why)

    def test_allowed_at_or_below_256_experts_per_rank(self):
        for E, ep in ((512, 2), (896, 4), (256, 1), (1024, 4)):
            self.assertIsNone(at.static_legal(self.DW8, "blackwell", ep=ep, row_bytes=8192,
                                              mma_type="fp8xfp4", num_experts=E), (E, ep))

    def test_unknown_expert_count_does_not_invent_a_rejection(self):
        self.assertIsNone(at.static_legal(self.DW8, "blackwell", ep=2, row_bytes=7168,
                                          mma_type="fp8xfp4"))

    def test_other_precisions_keep_their_own_blanket_refusal(self):
        for mma in ("fp4xfp4", "bf16"):
            why = at.static_legal(self.DW8, "blackwell", ep=4, row_bytes=4096,
                                  mma_type=mma, num_experts=128)
            self.assertIsNotNone(why, mma)
            self.assertIn("does not support WEAVE_DISPATCH_WARPS=8", why)

    def test_the_runtime_candidate_filter_drops_it_for_the_paper_kimi_shape(self):
        import json
        from weave_moe.mega import hwmodel as hm
        doc = json.loads((REPO / "weave_moe" / "mega" / "profiles" /
                          "hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4__v2.json"
                          ).read_text(encoding="utf-8"))
        variants = hm.variants_from_doc(doc)
        self.assertTrue(any("dw8" in v.name for v in variants))
        kimi = dict(E=896, K=16, H=7168, I=3072, shared=0, mma_type="fp8xfp4", ep=2)
        qwen = dict(E=512, K=10, H=8192, I=2048, shared=0, mma_type="fp8xfp4", ep=2)
        self.assertFalse(any("dw8" in v.name
                             for v in hm.filter_legal_variants(variants, kimi, "blackwell")))
        self.assertTrue(any("dw8" in v.name
                            for v in hm.filter_legal_variants(variants, qwen, "blackwell")))


if __name__ == "__main__":
    unittest.main()
