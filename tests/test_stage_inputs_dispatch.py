"""CPU contract guard for BaseSymmBuffer.stage_inputs dispatch.

Verifies the single fused CUDA pre-dispatch path (`mega_moe_pre_dispatch`) is used
for SM10x BF16 activations (fp4xfp4 incl. float input_scale_quant, fp8xfp4, and v2
NVFP4 with the per-token outer scale), while pre-quantized inputs, tensor
input_scale_quant, BF16 buffers, and non-SM100 backends stay on the elementwise
path. Also pins the launch half of the v2 NVFP4 recipe (`use_x_scales`), without
which the kernel ignores the slot staging wrote, and the weight-transform half
(the v2 alpha/outer-scale contract), without which the activation scale is
double-counted against that slot.
"""
import types
import unittest
from unittest import mock

import torch

from weave_moe import ops
import weave_moe.backends.nv as _nv  # defining module for patched globals


def _buffer(precision_mode, backend="sm100", hidden=512, topk=2, cap=64):
    inner = types.SimpleNamespace(
        x=torch.zeros((cap, hidden // 2 if precision_mode == "fp4xfp4" else hidden), dtype=torch.uint8),
        x_sf=torch.zeros((cap, hidden // 64 if precision_mode == "fp4xfp4" else hidden // 128), dtype=torch.int32),
        topk_idx=torch.zeros((cap, topk), dtype=torch.int64),
        topk_weights=torch.zeros((cap, topk), dtype=torch.float32),
        num_max_tokens_per_rank=cap,
        mma_type=precision_mode,
        hidden=hidden,
        num_topk=topk,
        num_experts=topk * 8,
        intermediate_hidden=hidden,
    )
    return ops.BaseSymmBuffer(inner, backend, precision_mode)


class StageInputsDispatch(unittest.TestCase):
    def _run(self, buf, x, **kw):
        ti = torch.zeros((x.shape[0], 2), dtype=torch.int64)
        tw = torch.ones((x.shape[0], 2), dtype=torch.float32)
        with mock.patch.object(ops, "mega_moe_pre_dispatch", return_value=x.shape[0]) as fused:
            buf.stage_inputs(x, ti, tw, **kw)
        return fused

    def test_bf16_sm100_uses_fused(self):
        for prec in ("fp4xfp4", "fp8xfp4"):
            buf = _buffer(prec)
            fused = self._run(buf, torch.randn((8, 512), dtype=torch.bfloat16))
            self.assertEqual(fused.call_count, 1, prec)
            self.assertEqual(fused.call_args.kwargs["mma_type"], prec)
            self.assertEqual(fused.call_args.kwargs["inv_global_scale"], 1.0)

    def test_routed_scaling_only_folds_for_fp8(self):
        buf = _buffer("fp8xfp4")
        fused = self._run(buf, torch.randn((8, 512), dtype=torch.bfloat16), routed_scaling_factor=2.5)
        self.assertEqual(fused.call_args.kwargs["weight_scale"], 2.5)
        buf = _buffer("fp4xfp4")
        fused = self._run(buf, torch.randn((8, 512), dtype=torch.bfloat16), routed_scaling_factor=2.5)
        self.assertEqual(fused.call_args.kwargs["weight_scale"], 1.0)
        buf_v2 = _buffer("fp4xfp4")
        buf_v2.kernel_base = "v2"
        fused_v2 = self._run(buf_v2, torch.randn((8, 512), dtype=torch.bfloat16), routed_scaling_factor=2.5)
        self.assertEqual(fused_v2.call_args.kwargs["weight_scale"], 2.5)

    def test_nvfp4_scalar_input_scale_uses_fused_inv_global_scale(self):
        buf = _buffer("fp4xfp4")
        fused = self._run(buf, torch.randn((8, 512), dtype=torch.bfloat16), input_scale_quant=0.5)
        self.assertEqual(fused.call_count, 1)
        self.assertEqual(fused.call_args.kwargs["inv_global_scale"], 0.5)

    def test_v2_nvfp4_uses_fused_per_token_recipe(self):
        buf = _buffer("fp4xfp4")
        buf.kernel_base = "v2"
        fused = self._run(buf, torch.randn((8, 512), dtype=torch.bfloat16))
        self.assertEqual(fused.call_count, 1)
        self.assertTrue(fused.call_args.kwargs["per_token_scale"])
        # The per-token recipe replaces the global outer scale, so a scalar
        # input_scale_quant must not leak into it as inv_global_scale.
        fused = self._run(buf, torch.randn((8, 512), dtype=torch.bfloat16), input_scale_quant=0.5)
        self.assertEqual(fused.call_count, 1)
        self.assertTrue(fused.call_args.kwargs["per_token_scale"])
        self.assertEqual(fused.call_args.kwargs["inv_global_scale"], 1.0)

    def test_v1_nvfp4_does_not_ask_for_per_token_recipe(self):
        buf = _buffer("fp4xfp4")
        fused = self._run(buf, torch.randn((8, 512), dtype=torch.bfloat16))
        self.assertFalse(fused.call_args.kwargs["per_token_scale"])

    def test_v2_nvfp4_stays_fused_for_every_activation_dtype(self):
        # The elementwise fallback writes x and x_sf but never x_scales, so on a v2
        # NVFP4 buffer it leaves the per-token outer scale unstaged -- the serving
        # failure this recipe fixes. No activation dtype may fall back to it.
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            buf = _buffer("fp4xfp4")
            buf.kernel_base = "v2"
            fused = self._run(buf, torch.randn((8, 512), dtype=dtype))
            self.assertEqual(fused.call_count, 1, dtype)
            self.assertTrue(fused.call_args.kwargs["per_token_scale"], dtype)
        # v1 has no x_scales slot and keeps the bf16-only fused condition.
        buf = _buffer("fp4xfp4")
        fused = self._run(buf, torch.randn((8, 512), dtype=torch.float32))
        self.assertEqual(fused.call_count, 0)

    def test_per_token_scale_needs_nvfp4_and_a_v2_slot(self):
        import weave_moe

        x = torch.randn((4, 512), dtype=torch.bfloat16)
        ti = torch.zeros((4, 2), dtype=torch.int64)
        tw = torch.ones((4, 2), dtype=torch.float32)
        with mock.patch.object(weave_moe, "_C", mock.MagicMock()) as native:
            v1 = _buffer("fp4xfp4")
            with self.assertRaises(ops.WeaveUnsupportedConfigError):
                ops.mega_moe_pre_dispatch(x, ti, tw, v1, mma_type="fp4xfp4", per_token_scale=True)
            fp8 = _buffer("fp8xfp4")
            fp8._inner.x_scales = torch.zeros((64,), dtype=torch.float32)
            with self.assertRaises(ops.WeaveUnsupportedConfigError):
                ops.mega_moe_pre_dispatch(x, ti, tw, fp8, mma_type="fp8xfp4", per_token_scale=True)
            self.assertEqual(native.mega_moe_pre_dispatch.call_count, 0)

            # Positive control: the guards must not reject a legal v2 NVFP4 call,
            # and the slot they validated is the one handed to the kernel.
            v2 = _buffer("fp4xfp4")
            v2._inner.x_scales = torch.zeros((64,), dtype=torch.float32)
            ops.mega_moe_pre_dispatch(x, ti, tw, v2, mma_type="fp4xfp4", per_token_scale=True)
            self.assertEqual(native.mega_moe_pre_dispatch.call_count, 1)
            self.assertIs(native.mega_moe_pre_dispatch.call_args.kwargs["buf_x_scales"],
                          v2._inner.x_scales)
            ops.mega_moe_pre_dispatch(x, ti, tw, v2, mma_type="fp4xfp4")
            self.assertIsNone(native.mega_moe_pre_dispatch.call_args.kwargs["buf_x_scales"])

    def test_nvfp4_tensor_input_scale_keeps_elementwise(self):
        buf = _buffer("fp4xfp4")
        fused = self._run(buf, torch.randn((8, 512), dtype=torch.bfloat16),
                          input_scale_quant=torch.tensor(0.5, dtype=torch.float32))
        self.assertEqual(fused.call_count, 0)

    def test_prequantized_input_keeps_elementwise(self):
        buf = _buffer("fp4xfp4")
        x = torch.zeros((8, 256), dtype=torch.uint8)
        fused = self._run(buf, x, x_scale=torch.ones((8, 8), dtype=torch.int32))
        self.assertEqual(fused.call_count, 0)

    def test_bf16_buffer_keeps_elementwise(self):
        buf = _buffer("bf16")
        fused = self._run(buf, torch.randn((8, 512), dtype=torch.bfloat16))
        self.assertEqual(fused.call_count, 0)

    def test_idle_rank_still_bumps_version(self):
        buf = _buffer("fp4xfp4")
        v0 = buf.topk_idx._version
        x = torch.randn((0, 512), dtype=torch.bfloat16)
        ti = torch.zeros((0, 2), dtype=torch.int64)
        tw = torch.ones((0, 2), dtype=torch.float32)
        with mock.patch.object(ops, "mega_moe_pre_dispatch") as fused:
            self.assertEqual(buf.stage_inputs(x, ti, tw), 0)
        self.assertEqual(fused.call_count, 0)
        self.assertGreater(buf.topk_idx._version, v0)


class V2Nvfp4LaunchReadsXScales(unittest.TestCase):
    """The launch half of the per-token recipe: staging writes the slot, the kernel
    must be told to read it. Upstream's wrapper defaults ``use_x_scales`` to False,
    so a v2 NVFP4 launch that leaves it unset silently drops the outer scales even
    though ``stage_inputs`` wrote them."""

    def _launch(self, mode, **kwargs):
        from weave_moe import mega

        buf = mock.MagicMock(spec=mega.SymmBufferV2)
        with mock.patch.object(_nv, "nvfp4_mega_moe_v2") as nvfp4, \
                mock.patch.object(_nv, "fp8_fp4_mega_moe_v2") as fp8:
            mega._weave_dispatch(mode, None, None, None, buf, None, dict(kwargs))
        return nvfp4, fp8

    def test_fp4xfp4_v2_launch_enables_use_x_scales(self):
        nvfp4, fp8 = self._launch("fp4xfp4")
        self.assertEqual(nvfp4.call_count, 1)
        self.assertEqual(fp8.call_count, 0)
        self.assertIs(nvfp4.call_args.kwargs["use_x_scales"], True)

    def test_fp8xfp4_v2_launch_does_not_force_use_x_scales(self):
        # The v2 wrapper rejects use_x_scales on any non-NVFP4 MMA, so the fp8xfp4
        # launch must leave the flag alone.
        nvfp4, fp8 = self._launch("fp8xfp4")
        self.assertEqual(fp8.call_count, 1)
        self.assertEqual(nvfp4.call_count, 0)
        self.assertNotIn("use_x_scales", fp8.call_args.kwargs)

    def test_explicit_caller_value_still_wins(self):
        nvfp4, _ = self._launch("fp4xfp4", use_x_scales=False)
        self.assertIs(nvfp4.call_args.kwargs["use_x_scales"], False)


class V2Nvfp4AlphaContract(unittest.TestCase):
    """The weight-transform half of the per-token recipe: on v2 the outer scale
    lives in the buffer (``x_scales``), so the transformed alphas must carry the
    WEIGHT global scale only and ``a2_scales`` must be ``w2_input_scale_quant``
    itself, not the v1 reciprocal. Keeping the v1 contract on a v2 buffer
    double-counts the activation scale against ``x_scales`` (serving GSM8K
    0.000). The interleave and the alpha contract must read the same decision
    (``uses_v2_fp4_layout``)."""

    E, H, I = 2, 256, 128

    def _transform(self, base, **kw):
        g = torch.Generator().manual_seed(20261204)
        w13 = torch.randint(0, 255, (self.E, 2 * self.I, self.H // 2), dtype=torch.uint8, generator=g)
        w2 = torch.randint(0, 255, (self.E, self.H, self.I // 2), dtype=torch.uint8, generator=g)
        s13 = torch.randint(1, 100, (self.E, 2 * self.I, self.H // 64), dtype=torch.int32, generator=g)
        s2 = torch.randint(1, 100, (self.E, self.H, self.I // 64), dtype=torch.int32, generator=g)
        buf = _buffer("fp4xfp4", hidden=self.H)
        buf.kernel_base = base
        params = dict(
            g1_alphas=torch.tensor([0.7]), g2_alphas=torch.tensor([0.3]),
            w13_input_scale_quant=torch.tensor([2.0]), w2_input_scale_quant=torch.tensor([4.0]),
        )
        params.update(kw)
        return ops.transform_moe_weights(w13, w2, w13_scale=s13, w2_scale=s2, sym_buffer=buf, **params)

    def _assert_v2_contract(self, out):
        self.assertIsNone(out.input_scale_quant)
        self.assertTrue(torch.allclose(out.l1_alphas, (torch.tensor([0.7]) * 2.0).expand(self.E, 2)))
        self.assertTrue(torch.allclose(out.l2_alphas, torch.tensor([0.3]).expand(self.E)))
        self.assertTrue(torch.allclose(out.a2_scales, torch.tensor([4.0]).expand(self.E)))

    def test_v2_alphas_are_weight_only(self):
        self._assert_v2_contract(self._transform("v2"))

    def test_v2_sgl_shares_the_v2_contract(self):
        self._assert_v2_contract(self._transform("v2_sgl"))

    def test_v1_keeps_the_reciprocal_contract(self):
        out = self._transform("v1")
        self.assertTrue(torch.allclose(out.a2_scales, (1.0 / torch.tensor([4.0])).expand(self.E)))
        self.assertTrue(torch.allclose(out.l2_alphas, (torch.tensor([0.3]) * 4.0).expand(self.E)))
        self.assertAlmostEqual(out.input_scale_quant, 2.0)
        # ratio = max(1/inv_s1) * inv_s1 = 1.0 for a single global scale
        self.assertTrue(torch.allclose(out.l1_alphas, torch.tensor([0.7]).expand(self.E, 2)))

    def test_v2_up_alpha_also_weight_only(self):
        out = self._transform("v2", g1_alphas_up=torch.tensor([0.9]))
        self.assertTrue(torch.allclose(out.l1_alphas[:, 0], (torch.tensor([0.7]) * 2.0).expand(self.E)))
        self.assertTrue(torch.allclose(out.l1_alphas[:, 1], (torch.tensor([0.9]) * 2.0).expand(self.E)))

    def test_v2_without_activation_scale_keeps_alphas(self):
        out = self._transform("v2", w13_input_scale_quant=None)
        self.assertIsNone(out.input_scale_quant)
        self.assertTrue(torch.allclose(out.l1_alphas, torch.tensor([0.7]).expand(self.E, 2)))
        self.assertTrue(torch.allclose(out.a2_scales, torch.tensor([4.0]).expand(self.E)))

    def test_interleave_and_alpha_share_one_decision(self):
        from weave_moe.mega import uses_v2_fp4_layout

        buf1 = _buffer("fp4xfp4", hidden=self.H)
        buf1.kernel_base = "v1"
        buf2 = _buffer("fp4xfp4", hidden=self.H)
        buf2.kernel_base = "v2"
        self.assertFalse(uses_v2_fp4_layout(buf1))
        self.assertTrue(uses_v2_fp4_layout(buf2))
        v1 = self._transform("v1")
        v2 = self._transform("v2")
        self.assertFalse(torch.equal(v1.l1_weights[0], v2.l1_weights[0]))


if __name__ == "__main__":
    unittest.main()
