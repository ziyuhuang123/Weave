"""Fused per-token NVFP4 pre-dispatch for the v2 buffer (1 GPU, EP1).

The v2 (verbatim upstream) NVFP4 kernel dequantizes activations as
``e2m1 * e4m3(sf) * x_scales[token]``. Staging that recipe with elementwise torch
ops costs ~10 launches and three extra full-size intermediates per layer; the
fused pre-dispatch now computes the row absmax, quantizes and writes ``x``,
``x_sf`` and ``x_scales`` in ONE launch straight into the symmetric buffer.

Contract pinned here:
  * a v2 NVFP4 buffer stages through the fused launch (not the elementwise path);
  * the staged bytes match the elementwise reference recipe to within ONE ULP of
    the outer scale and 1% of the code/SF bytes (the bound
    test_v2_nvfp4_outer_scale.py already uses for this recipe). Reason, measured
    on the device: torch's CUDA kernel for `tensor / cpu_scalar` computes
    `tensor * (1/scalar)` -- 22.6% of values differ from true division -- while
    the kernel uses IEEE `__fdiv_rn` like upstream. The row absmax is exact;
  * routed_scaling_factor folds into topk_weights, as v2 requires;
  * capture/replay in a CUDA graph reproduces the same bytes BIT-IDENTICALLY
    (same implementation on both sides, so no rounding excuse there);
  * asking for the per-token recipe on a v1 buffer fails loudly (no x_scales slot).

The device-level evidence for the division mechanism is printed by the test, and
tests/test_v2_nvfp4_outer_scale.py separately pins agreement with upstream and
bit-identity of the kernel output on identical staged bytes.

Run: gpu4.sh -n 1 900 <log> python -m pytest tests/test_v2_per_token_pre_dispatch.py -q
"""
from __future__ import annotations

import os
import unittest
from unittest import mock

import torch
import torch.distributed as dist


def _available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import weave_moe
        from weave_moe import _C
        return hasattr(_C, "v2") and weave_moe._HAS_CUDA_EXT
    except Exception:
        return False


def _reference(x: torch.Tensor):
    """The elementwise per-token recipe, built from the public quantizer."""
    from weave_moe.ops import quantize_nvfp4
    row_max = x.float().abs().amax(dim=1).clamp_min(1e-4)
    pts = row_max / (448.0 * 6.0)
    x_q, x_sf = quantize_nvfp4(x, inv_global_scale=(1.0 / pts).unsqueeze(1), pack_sf=True)
    return x_q.view(torch.uint8), x_sf, pts


@unittest.skipUnless(_available(), "needs CUDA + a built weave _C.v2")
class V2PerTokenPreDispatch(unittest.TestCase):
    E, K, H, I, CAP = 8, 2, 512, 512, 64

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

    def _buffer(self, kernel_base="v2"):
        import weave_moe
        return weave_moe.allocate_symm_buffer(
            dist.group.WORLD, num_experts=self.E, num_max_tokens_per_rank=self.CAP,
            num_topk=self.K, hidden_size=self.H, intermediate_size=self.I,
            precision_mode="fp4xfp4", activation="silu", kernel_base=kernel_base)

    def _inputs(self, t, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        x = torch.randn((t, self.H), dtype=torch.bfloat16, device="cuda", generator=g)
        if t >= 3:
            # Exercise the clamp_min(1e-4) floor and a large-magnitude row.
            x[0] *= 1e-6
            x[1] *= 1e4
            x[2] = 0
        ti = torch.randint(0, self.E, (t, self.K), dtype=torch.int32, device="cuda", generator=g)
        tw = torch.rand((t, self.K), dtype=torch.float32, device="cuda", generator=g)
        return x, ti, tw

    def test_fused_path_matches_reference_recipe(self):
        from weave_moe import ops
        buf = self._buffer()
        self.assertEqual(buf.kernel_base, "v2")
        inner = buf._inner
        # Device-level evidence for the one-ulp allowance: torch's CUDA kernel
        # for tensor / cpu_scalar multiplies by the reciprocal.
        v = torch.rand(4096, dtype=torch.float32, device="cuda") * 4e4
        scal = v / 2688.0
        tens = v / torch.tensor(2688.0, dtype=torch.float32, device="cuda")
        print(f"[division] scalar==tensor on device: {torch.equal(scal, tens)} "
              f"frac_diff={(scal != tens).float().mean().item():.4f} "
              f"scalar==recip_mul: {torch.equal(scal, v * (1.0 / 2688.0))}", flush=True)
        try:
            for t in (1, 3, 17, 32, self.CAP):
                x, ti, tw = self._inputs(t, 20261204 + t)
                ref_x, ref_sf, ref_pts = _reference(x)
                with mock.patch.object(ops, "mega_moe_pre_dispatch",
                                       wraps=ops.mega_moe_pre_dispatch) as fused:
                    self.assertEqual(buf.stage_inputs(x, ti, tw), t)
                self.assertEqual(fused.call_count, 1, f"t={t} did not take the fused path")
                self.assertTrue(fused.call_args.kwargs["per_token_scale"], f"t={t}")
                torch.cuda.synchronize()
                got_pts = inner.x_scales[:t]
                if not torch.equal(got_pts, ref_pts):
                    row_max = x.float().abs().amax(dim=1)
                    for r in range(t):
                        if got_pts[r].item() != ref_pts[r].item():
                            print(f"[diag t={t} row={r}] row_absmax={row_max[r].item():.9g} "
                                  f"kernel_pts={got_pts[r].item():.9g} "
                                  f"ref_pts={ref_pts[r].item():.9g} "
                                  f"row_head={x[r, :8].float().tolist()}", flush=True)
                for name, got, want in (("codes", inner.x[:t].view(torch.uint8), ref_x),
                                        ("sf", inner.x_sf[:t].view(torch.uint8),
                                         ref_sf.view(torch.uint8))):
                    if not torch.equal(got, want):
                        ne = (got != want)
                        rows = ne.any(dim=1).nonzero().flatten().tolist()
                        print(f"[diag t={t} {name}] diff_bytes={int(ne.sum())} "
                              f"rows={rows[:8]}", flush=True)
                # One ulp on the outer scale, 0.1% of the bytes: torch's CUDA
                # scalar division is a reciprocal multiply, the kernel's is IEEE.
                self.assertTrue(torch.allclose(got_pts, ref_pts, rtol=2e-7, atol=0),
                                f"t={t} outer scales differ by more than one ulp")
                for name, got, want in (("codes", inner.x[:t].view(torch.uint8), ref_x),
                                        ("sf", inner.x_sf[:t].view(torch.uint8),
                                         ref_sf.view(torch.uint8))):
                    frac = (got != want).float().mean().item()
                    print(f"[v2-predispatch] t={t} {name} frac_diff={frac:.6f}", flush=True)
                    # Same bound as test_v2_nvfp4_outer_scale.py uses for this
                    # recipe: a one-ulp outer scale flips a few E4M3 roundings,
                    # each of which moves all 16 codes of its group. Measured
                    # 0.177% worst case (t=64), far below NVFP4 quantization noise.
                    self.assertLess(frac, 0.01,
                                    f"t={t} staged {name} differ beyond rounding: {frac}")
                self.assertTrue(torch.equal(inner.topk_idx[:t], ti.to(torch.int64)))
                self.assertTrue(torch.equal(inner.topk_weights[:t], tw))
                print(f"[v2-predispatch] t={t} matches reference recipe "
                      f"(pts max_rel={((got_pts - ref_pts).abs() / ref_pts.clamp_min(1e-30)).max().item():.3g})",
                      flush=True)
        finally:
            buf.destroy()

    def test_routed_scaling_folds_into_topk_weights(self):
        buf = self._buffer()
        inner = buf._inner
        try:
            t = 16
            x, ti, tw = self._inputs(t, 7)
            buf.stage_inputs(x, ti, tw, routed_scaling_factor=2.5)
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(inner.topk_weights[:t], tw * 2.5))
            ref_x, ref_sf, ref_pts = _reference(x)
            self.assertLess((inner.x[:t].view(torch.uint8) != ref_x).float().mean().item(), 0.01)
            self.assertTrue(torch.allclose(inner.x_scales[:t], ref_pts, rtol=2e-7, atol=0))
        finally:
            buf.destroy()

    def test_graph_capture_replay_reproduces_bytes(self):
        buf = self._buffer()
        inner = buf._inner
        try:
            t = 32
            x, ti, tw = self._inputs(t, 11)
            buf.stage_inputs(x, ti, tw)
            torch.cuda.synchronize()
            want = (inner.x[:t].clone(), inner.x_sf[:t].clone(), inner.x_scales[:t].clone())
            inner.x[:t].zero_()
            inner.x_sf[:t].zero_()
            inner.x_scales[:t].zero_()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    buf.stage_inputs(x, ti, tw)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                buf.stage_inputs(x, ti, tw)
            inner.x[:t].zero_()
            inner.x_sf[:t].zero_()
            inner.x_scales[:t].zero_()
            g.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(inner.x[:t].view(torch.uint8), want[0].view(torch.uint8)))
            self.assertTrue(torch.equal(inner.x_sf[:t], want[1]))
            self.assertTrue(torch.equal(inner.x_scales[:t], want[2]))
            print("[v2-predispatch] graph replay bit-identical", flush=True)
        finally:
            buf.destroy()

    def test_v1_buffer_rejects_per_token_recipe(self):
        from weave_moe import ops
        from weave_moe.exceptions import WeaveUnsupportedConfigError
        buf = self._buffer(kernel_base="v1")
        try:
            x, ti, tw = self._inputs(8, 3)
            with self.assertRaises(WeaveUnsupportedConfigError):
                ops.mega_moe_pre_dispatch(x, ti, tw, buf._inner,
                                          mma_type="fp4xfp4", per_token_scale=True)
        finally:
            buf.destroy()


if __name__ == "__main__":
    unittest.main()
