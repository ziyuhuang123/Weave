"""v2 NVFP4 staging/outer-scale contract against upstream (1 GPU, EP1).

The v2 acceptance harness (``bench_v2_vs_upstream.py``) quantizes with no global
scales and passes no alphas, so it never exercised the path a real ModelOpt
NVFP4 checkpoint uses. Serving Qwen3-235B NVFP4 on v2 produced GSM8K 0.000 with
100% invalid outputs: weave's fused pre-dispatch implements the *v1* recipe (one
global outer scale folded into sf, no ``x_scales`` slot), while the v2 kernel
dequantizes activations as ``e2m1 * e4m3(sf) * x_scales[token]``.

This pins the fix: with the same weights and the same alphas, weave's v2 entry
must reproduce upstream's output to within quantization noise. The staged bytes
are compared too, but with a tolerance: weave reduces the row absmax with
``torch.amax`` while upstream reduces per-thread maxima across the block, so the
per-token outer scale differs by ~1 ulp and flips a few E2M1 codes at bucket
boundaries. It deliberately uses arbitrary positive alphas so it tests the
plumbing, not ModelOpt's scale semantics.

Run: gpu4.sh -n 1 900 <log> python -m pytest tests/test_v2_nvfp4_outer_scale.py -q
"""
from __future__ import annotations

import os
import unittest

import torch
import torch.distributed as dist


def _available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import deep_gemm  # noqa: F401
        from weave_moe import _C
        return hasattr(_C, "v2")
    except Exception:
        return False


@unittest.skipUnless(_available(), "needs CUDA + deep_gemm + a built weave _C.v2")
class V2Nvfp4OuterScale(unittest.TestCase):
    E, K, H, I, CAP, T = 8, 2, 512, 512, 64, 32

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(21000 + (os.getpid() % 20000)))
        dist.init_process_group("nccl", rank=0, world_size=1)
        torch.cuda.set_device(0)

    @classmethod
    def tearDownClass(cls):
        if dist.is_initialized():
            dist.destroy_process_group()

    def test_v2_matches_upstream_with_outer_scales_and_alphas(self):
        import deep_gemm
        from deep_gemm.utils.math import (per_token_cast_to_nvfp4,
                                          transform_ue4m3_sf_into_required_layout)
        import weave_moe
        from weave_moe.mega import v2 as wv2

        E, K, H, I, T = self.E, self.K, self.H, self.I, self.T
        g = torch.Generator(device="cuda").manual_seed(20261203)
        x = torch.randn((T, H), dtype=torch.bfloat16, device="cuda", generator=g)
        ti = torch.randint(0, E, (T, K), dtype=torch.int32, device="cuda", generator=g)
        tw = torch.rand((T, K), dtype=torch.float32, device="cuda", generator=g)

        def quant(n, k):
            w = torch.randn((E, n, k), dtype=torch.bfloat16, device="cuda", generator=g)
            # per_token_cast_to_nvfp4 is 2-D; quantize each expert separately.
            # Keep the SF unpacked: transform_ue4m3_sf_into_required_layout does
            # the int32 packing itself (packing twice would shrink K by 4 again).
            pairs = [per_token_cast_to_nvfp4(w[e], gran_k=16, use_packed_ue4m3=False)
                     for e in range(E)]
            sf = torch.stack([p[1] for p in pairs])
            return (torch.stack([p[0] for p in pairs]),
                    transform_ue4m3_sf_into_required_layout(sf, n))

        l1_raw, l2_raw = quant(2 * I, H), quant(H, I)
        up_l1, up_l2 = deep_gemm.transform_weights_for_mega_moe(
            l1_raw, l2_raw, mma_type="nvfp4xnvfp4")
        wv_l1, wv_l2 = wv2.transform_weights_for_mega_moe_v2(
            l1_raw, l2_raw, activation="swiglu", mma_type="nvfp4xnvfp4")

        # Arbitrary positive alphas: identical on both sides, so any difference is
        # the staging / outer-scale plumbing, not the scale semantics.
        a1 = torch.rand((E, 2), dtype=torch.float32, device="cuda", generator=g) + 0.5
        a2 = torch.rand((E,), dtype=torch.float32, device="cuda", generator=g) + 0.5
        a3 = torch.rand((E,), dtype=torch.float32, device="cuda", generator=g) + 0.5

        group = dist.group.WORLD
        up_buf = deep_gemm.get_symm_buffer_for_mega_moe(
            group, E, self.CAP, K, H, I, num_shared_experts=0,
            mma_type="nvfp4xnvfp4", activation="swiglu")
        wv_buf = weave_moe.allocate_symm_buffer(
            group, num_experts=E, num_max_tokens_per_rank=self.CAP, num_topk=K,
            hidden_size=H, intermediate_size=I, precision_mode="fp4xfp4",
            activation="silu", kernel_base="v2")
        self.assertEqual(wv_buf.kernel_base, "v2")

        deep_gemm.mega_moe_pre_dispatch(
            x, ti, tw, up_buf.x, up_buf.x_sf, up_buf.topk_idx, up_buf.topk_weights,
            num_tokens=T, group_size=16, mma_type="nvfp4xnvfp4",
            buf_x_scales=up_buf.x_scales)
        wv_buf.stage_inputs(x, ti, tw)
        torch.cuda.synchronize()

        inner = wv_buf._inner
        # Report all three slots in one run: a GPU slot is scarce, so localize
        # whether the outer scale, the SF bytes or the codes diverge.
        xs_w, xs_u = inner.x_scales[:T], up_buf.x_scales[:T]
        sf_w, sf_u = inner.x_sf[:T], up_buf.x_sf[:T]
        x_w = inner.x[:T].view(torch.uint8)
        x_u = up_buf.x[:T].view(torch.uint8)
        print(f"[v2-nvfp4] x_scales equal={torch.equal(xs_w, xs_u)} "
              f"max_abs={(xs_w - xs_u).abs().max().item():.6g} "
              f"w0={xs_w[:3].tolist()} u0={xs_u[:3].tolist()}")
        print(f"[v2-nvfp4] x_sf shape={tuple(sf_w.shape)}/{tuple(sf_u.shape)} "
              f"dtype={sf_w.dtype}/{sf_u.dtype} "
              f"equal={torch.equal(sf_w, sf_u)} "
              f"frac_diff={(sf_w.view(torch.uint8) != sf_u.view(torch.uint8)).float().mean().item():.6f}")
        print(f"[v2-nvfp4] x codes shape={tuple(x_w.shape)}/{tuple(x_u.shape)} "
              f"frac_diff={(x_w != x_u).float().mean().item():.6f}")
        self.assertTrue(torch.allclose(xs_w, xs_u, rtol=1e-6, atol=0),
                        "per-token outer scales differ beyond reduction order")
        # weave reduces the row absmax with torch.amax; upstream reduces per-thread
        # maxima then across the block. The orders differ by ~1 ulp, which flips a
        # few E4M3 roundings and hence a few E2M1 codes at bucket boundaries. That
        # is far below NVFP4 quantization noise; what must hold is that the recipe
        # is the same, i.e. only a tiny fraction of bytes may differ.
        sf_diff = (sf_w.view(torch.uint8) != sf_u.view(torch.uint8)).float().mean().item()
        x_diff = (x_w != x_u).float().mean().item()
        self.assertLess(sf_diff, 0.01, "staged sf differ beyond reduction order")
        self.assertLess(x_diff, 0.01, "staged codes differ beyond reduction order")

        y_up = torch.empty((T, H), dtype=torch.bfloat16, device="cuda")
        y_wv = torch.empty((T, H), dtype=torch.bfloat16, device="cuda")
        deep_gemm.fp8_fp4_mega_moe(
            y_up, up_l1, up_l2, up_buf, recipe=(1, 1, 16), activation="swiglu",
            fast_math=True, use_x_scales=True, l1_alphas=a1, l2_alphas=a2,
            l2_act_scales=a3)
        weave_moe.weave_mega_moe(
            y_wv, wv_l1, wv_l2, wv_buf, mma_type="fp4xfp4", activation="swiglu",
            fast_math=True, l1_alphas=a1, l2_alphas=a2, a2_scales=a3)
        torch.cuda.synchronize()
        self.assertTrue(torch.isfinite(y_wv).all().item(), "weave v2 output not finite")
        cos_own = torch.nn.functional.cosine_similarity(
            y_up.float().flatten(), y_wv.float().flatten(), dim=0).item()
        print(f"[v2-nvfp4] own-staging cos={cos_own:.8f}")
        # Reduction-order noise in the staged bytes is enough to move a few E2M1
        # codes, so own-staging output is close but not identical. To prove the
        # kernel + dispatch plumbing is exactly upstream, feed both kernels the
        # SAME staged bytes and require bit-identity.
        self.assertGreater(cos_own, 0.999, "weave v2 NVFP4 output diverges from upstream")
        inner.x[:T].copy_(up_buf.x[:T])
        inner.x_sf[:T].copy_(up_buf.x_sf[:T])
        inner.x_scales[:T].copy_(up_buf.x_scales[:T])
        inner.topk_idx[:T].copy_(up_buf.topk_idx[:T])
        inner.topk_weights[:T].copy_(up_buf.topk_weights[:T])
        y_wv.zero_()
        weave_moe.weave_mega_moe(
            y_wv, wv_l1, wv_l2, wv_buf, mma_type="fp4xfp4", activation="swiglu",
            fast_math=True, l1_alphas=a1, l2_alphas=a2, a2_scales=a3)
        torch.cuda.synchronize()
        bitwise = (y_up.view(torch.int16) == y_wv.view(torch.int16)).float().mean().item()
        cos = torch.nn.functional.cosine_similarity(
            y_up.float().flatten(), y_wv.float().flatten(), dim=0).item()
        print(f"[v2-nvfp4] identical-staging bitwise={bitwise:.6f} cos={cos:.8f} "
              f"max_abs={(y_up.float()-y_wv.float()).abs().max().item():.6g}")
        self.assertGreater(bitwise, 0.999,
                           "v2 kernel/dispatch differs from upstream on identical inputs")
        self.assertGreater(cos, 0.99999)

        wv_buf.destroy()

    def test_v2_alpha_contract_differs_from_v1(self):
        """The v2 outer scale lives in x_scales, so the alphas must not carry it.

        SGLang builds g1_alphas with the real w13_input_scale, while the v2
        kernel wants the weight-only global scale; keeping the activation scale
        double-counts it against x_scales and serving returns GSM8K 0.000 with
        100% invalid answers. l2_act_scales is also the reciprocal of v1's.
        """
        import weave_moe

        E, K, H, I = self.E, self.K, self.H, self.I
        g = torch.Generator(device="cuda").manual_seed(20261204)
        w13 = torch.randint(0, 255, (E, 2 * I, H // 2), dtype=torch.uint8,
                            device="cuda", generator=g)
        w2 = torch.randint(0, 255, (E, H, I // 2), dtype=torch.uint8,
                           device="cuda", generator=g)
        s13 = torch.randint(1, 100, (E, 2 * I, H // 64), dtype=torch.int32,
                            device="cuda", generator=g)
        s2 = torch.randint(1, 100, (E, H, I // 64), dtype=torch.int32,
                           device="cuda", generator=g)
        g1 = torch.tensor([0.7], device="cuda")
        g2 = torch.tensor([0.3], device="cuda")
        inv_s1 = torch.tensor([2.0], device="cuda")
        inv_s2 = torch.tensor([4.0], device="cuda")

        out = {}
        for base in ("v1", "v2"):
            buf = weave_moe.allocate_symm_buffer(
                dist.group.WORLD, num_experts=E, num_max_tokens_per_rank=self.CAP,
                num_topk=K, hidden_size=H, intermediate_size=I,
                precision_mode="fp4xfp4", activation="silu", kernel_base=base)
            out[base] = weave_moe.transform_moe_weights(
                w13, w2, w13_scale=s13, w2_scale=s2, sym_buffer=buf,
                g1_alphas=g1, g2_alphas=g2,
                w13_input_scale_quant=inv_s1, w2_input_scale_quant=inv_s2)
            buf.destroy()

        v2 = out["v2"]
        self.assertIsNone(v2.input_scale_quant)
        self.assertTrue(torch.allclose(v2.l1_alphas, (g1 * inv_s1).expand(E, 2)))
        self.assertTrue(torch.allclose(v2.l2_alphas, g2.expand(E)))
        self.assertTrue(torch.allclose(v2.a2_scales, inv_s2.expand(E)))

        v1 = out["v1"]
        self.assertTrue(torch.allclose(v1.a2_scales, (1.0 / inv_s2).expand(E)),
                        "v1 uses the reciprocal contract; v2 must not inherit it")


if __name__ == "__main__":
    unittest.main()
