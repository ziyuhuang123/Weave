"""`transform_moe_weights` must produce v2-layout weights for a v2 buffer.

The v2 base reads upstream's packed-FP4 gate/up interleave (16-row blocks, two FP4
values per byte), which is NOT weave's legacy gran-8 interleave.  Handing legacy-layout
weights to the v2 kernel would be silently wrong, so the public transform has to follow
the buffer's kernel base.  Pure torch ops, so this runs on CPU without a GPU.
"""
import types
import unittest

import torch

from weave_moe.ops import BaseSymmBuffer, transform_moe_weights
from weave_moe.mega import transform_weights_for_mega_moe_v2

E, N1, K1, N2, K2 = 2, 256, 128, 128, 128


def _buffer(kernel_base, precision):
    inner = types.SimpleNamespace(
        group=None, num_experts=E, num_topk=2, hidden=K1, intermediate_hidden=K2,
        num_max_tokens_per_rank=64, mma_type=precision,
        x=None, x_sf=None, topk_idx=None, topk_weights=None)
    return BaseSymmBuffer(inner, "sm100", precision, kernel_base=kernel_base)


def _nvfp4_operands():
    torch.manual_seed(0)
    w13 = torch.randint(-128, 127, (E, N1, K1 // 2), dtype=torch.int8)
    w2 = torch.randint(-128, 127, (E, N2, K2 // 2), dtype=torch.int8)
    s13 = torch.randint(1, 100, (E, N1, K1 // 64), dtype=torch.int32)
    s2 = torch.randint(1, 100, (E, N2, K2 // 64), dtype=torch.int32)
    return w13, w2, s13, s2


class V2WeightTransformRouting(unittest.TestCase):
    def test_nvfp4_v2_buffer_uses_the_packed_interleave(self):
        w13, w2, s13, s2 = _nvfp4_operands()
        got = transform_moe_weights(
            w13, w2, w13_scale=s13, w2_scale=s2,
            precision_mode="fp4xfp4", sym_buffer=_buffer("v2", "fp4xfp4"))
        # reference: the same packing the v2 entry expects, built by the v2 transform
        sf1 = s13.transpose(-1, -2).contiguous().transpose(-1, -2)
        sf2 = s2.transpose(-1, -2).contiguous().transpose(-1, -2)
        want_l1, want_l2 = transform_weights_for_mega_moe_v2(
            (w13, sf1), (w2, sf2), mma_type="nvfp4xnvfp4")
        for a, b in ((got.l1_weights[0], want_l1[0]), (got.l1_weights[1], want_l1[1]),
                     (got.l2_weights[0], want_l2[0]), (got.l2_weights[1], want_l2[1])):
            self.assertEqual(a.shape, b.shape)
            self.assertEqual(a.stride(), b.stride())
            self.assertTrue(torch.equal(a, b))

    def test_nvfp4_legacy_buffer_is_unchanged(self):
        from weave_moe.mega import transform_weights_for_mega_moe
        w13, w2, s13, s2 = _nvfp4_operands()
        got = transform_moe_weights(
            w13, w2, w13_scale=s13, w2_scale=s2,
            precision_mode="fp4xfp4", sym_buffer=_buffer("legacy", "fp4xfp4"))
        sf1 = s13.transpose(-1, -2).contiguous().transpose(-1, -2)
        sf2 = s2.transpose(-1, -2).contiguous().transpose(-1, -2)
        want_l1, _ = transform_weights_for_mega_moe((w13, sf1), (w2, sf2))
        self.assertTrue(torch.equal(got.l1_weights[0], want_l1[0]))

    def test_the_two_interleaves_really_differ(self):
        # if these were the same, the routing above would be untestable
        w13, w2, s13, s2 = _nvfp4_operands()
        sf1 = s13.transpose(-1, -2).contiguous().transpose(-1, -2)
        sf2 = s2.transpose(-1, -2).contiguous().transpose(-1, -2)
        v2_l1, _ = transform_weights_for_mega_moe_v2((w13, sf1), (w2, sf2), mma_type="nvfp4xnvfp4")
        from weave_moe.mega import transform_weights_for_mega_moe
        legacy_l1, _ = transform_weights_for_mega_moe((w13, sf1), (w2, sf2))
        self.assertFalse(torch.equal(v2_l1[0], legacy_l1[0]))

    def test_nvfp4_without_sym_buffer_follows_kernel_base_env(self):
        import os
        from unittest.mock import patch
        from weave_moe.mega import transform_weights_for_mega_moe

        w13, w2, s13, s2 = _nvfp4_operands()
        sf1 = s13.transpose(-1, -2).contiguous().transpose(-1, -2)
        sf2 = s2.transpose(-1, -2).contiguous().transpose(-1, -2)
        want_v2_l1, _ = transform_weights_for_mega_moe_v2((w13, sf1), (w2, sf2), mma_type="nvfp4xnvfp4")
        want_v1_l1, _ = transform_weights_for_mega_moe((w13, sf1), (w2, sf2))

        with patch.dict(os.environ, {}, clear=False), \
             patch("weave_moe.ops._detect_backend", return_value=("sm100", "mock")):
            os.environ.pop("WEAVE_KERNEL_BASE", None)
            got_default = transform_moe_weights(
                w13, w2, w13_scale=s13, w2_scale=s2, precision_mode="fp4xfp4", sym_buffer=None)
            self.assertTrue(torch.equal(got_default.l1_weights[0], want_v1_l1[0]))

            os.environ["WEAVE_KERNEL_BASE"] = "v2"
            got_v2 = transform_moe_weights(
                w13, w2, w13_scale=s13, w2_scale=s2, precision_mode="fp4xfp4", sym_buffer=None)
            self.assertTrue(torch.equal(got_v2.l1_weights[0], want_v2_l1[0]))

    def test_bf16_source_with_fp8xfp4_buffer_quantizes_instead_of_returning_bf16(self):
        from unittest.mock import patch

        import weave_moe.utils.math  # noqa: F401 - ensure layout stub binds before patching _C
        w13 = torch.randn((E, N1, K1), dtype=torch.bfloat16) * 0.05
        w2 = torch.randn((E, N2, K2), dtype=torch.bfloat16) * 0.05
        fake_sf = lambda sf, n, k, gran, g: torch.zeros((g, n, k // 128), dtype=torch.int32)
        fake_c = types.SimpleNamespace(transform_sf_into_required_layout=fake_sf, _weave_rocm_stub=True)

        with patch("weave_moe._C", fake_c), \
             patch("weave_moe.ops._detect_backend", return_value=("sm100", "mock")):
            got = transform_moe_weights(
                w13, w2, sym_buffer=_buffer("v2", "fp8xfp4"), weight_format="fp4",
            )
            got_bf16 = transform_moe_weights(
                w13, w2, sym_buffer=None,
            )
        self.assertEqual(got.precision_mode, "fp8xfp4")
        self.assertIsInstance(got.l1_weights, tuple)
        self.assertIsInstance(got.l2_weights, tuple)
        self.assertEqual(got.l1_weights[0].dtype, torch.int8)
        self.assertEqual(got.l2_weights[0].dtype, torch.int8)
        self.assertEqual(got_bf16.precision_mode, "bf16")
        self.assertIsInstance(got_bf16.l1_weights, torch.Tensor)
        self.assertEqual(got_bf16.l1_weights.dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
