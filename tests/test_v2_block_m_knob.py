"""`WEAVE_V2_BLOCK_M` must reach the v2 host heuristic and leave nothing behind.

Pure host arithmetic, so this runs without a GPU.  The knob is translated into the
`DG_MEGA_MOE_TILES` hook the verbatim upstream snapshot already reads; these tests
pin the three properties that translation has to keep:

* unset -> exactly upstream's choice (the A3 parity result),
* set   -> the requested tile, including 96, which upstream never walks,
* the previous environment is restored, so one call cannot leak into the next.

Skipped when `weave_moe._C.v2` is not built.
"""
import importlib
import os
import unittest

# (experts, topk) for the acceptance shapes; hidden/intermediate do not enter BLOCK_M.
SHAPES = [
    (128, 4),    # minimax_m3
    (512, 10),   # qwen38max
    (256, 6),    # DeepSeek-V4-Flash
    (256, 8),    # Qwen3.5-35B-A3B / 122B-A10B
    (512, 10),   # Qwen3.5-397B-A17B
]

CANDIDATES = (8, 16, 32, 64, 96, 128, 192, 240)


def _load():
    try:
        from weave_moe import _C
    except Exception:
        return None
    return getattr(_C, "v2", None)


class V2BlockMKnob(unittest.TestCase):
    def setUp(self):
        self.v2 = _load()
        if self.v2 is None:
            self.skipTest("weave_moe._C.v2 not built")
        self._saved = {k: os.environ.get(k)
                       for k in ("WEAVE_V2_BLOCK_M", "DG_MEGA_MOE_TILES",
                                 "WEAVE_V2_SIMT_PULL", "DG_MEGA_MOE_SIMT_PULL")}
        for k in self._saved:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _block_m(self, ep, experts, topk, tokens, mma="fp8xfp4"):
        return self.v2.get_block_m_for_mega_moe(
            ep, experts, max(tokens, 1920), tokens, topk, mma)

    def test_unset_matches_upstream(self):
        try:
            deep_gemm = importlib.import_module("deep_gemm")
        except Exception:
            self.skipTest("installed upstream deep_gemm not importable")
        for (experts, topk), ep, mma in [
                (s, ep, mma) for s in SHAPES for ep in (2, 4)
                for mma in ("fp8xfp4", "nvfp4xnvfp4")]:
            args = (ep, experts, 1920, 1024, topk, mma)
            self.assertEqual(self.v2.get_block_m_for_mega_moe(*args),
                             deep_gemm.get_block_m_for_mega_moe(*args), str(args))
        self.assertNotIn("DG_MEGA_MOE_TILES", os.environ)

    def test_knob_selects_the_requested_tile(self):
        # 96 is legal for the device but never chosen by the upstream walk.
        for bm in (16, 32, 64, 96, 128, 192, 240):
            os.environ["WEAVE_V2_BLOCK_M"] = str(bm)
            for mma in ("fp8xfp4", "nvfp4xnvfp4"):
                got = self._block_m(2, 256, 8, 1024, mma)
                self.assertEqual(got, bm, f"WEAVE_V2_BLOCK_M={bm} {mma}")

    def test_knob_reaches_the_cells_that_pad_less(self):
        # EP2 cover=72 -> upstream 128 (43.8% padding); EP4 cover=88.9 -> 128 (30.5%).
        os.environ["WEAVE_V2_BLOCK_M"] = "96"
        for ep, experts, topk in ((2, 256, 8), (2, 128, 4), (4, 512, 10)):
            for mma in ("fp8xfp4", "nvfp4xnvfp4"):
                self.assertEqual(self._block_m(ep, experts, topk, 1024, mma), 96)

    def test_environment_is_restored(self):
        os.environ["DG_MEGA_MOE_TILES"] = "2,128,32,128,2"
        os.environ["WEAVE_V2_BLOCK_M"] = "96"
        self.assertEqual(self._block_m(2, 256, 8, 1024), 96)
        self.assertEqual(os.environ["DG_MEGA_MOE_TILES"], "2,128,32,128,2")
        # and an unset hook must not be left behind either
        del os.environ["DG_MEGA_MOE_TILES"]
        self.assertEqual(self._block_m(2, 256, 8, 1024), 96)
        self.assertNotIn("DG_MEGA_MOE_TILES", os.environ)

    def test_rejects_tiles_the_device_cannot_take(self):
        for bad in (80, 97, 100, 256, -1):
            os.environ["WEAVE_V2_BLOCK_M"] = str(bad)
            with self.assertRaises(Exception, msg=f"WEAVE_V2_BLOCK_M={bad}"):
                self._block_m(2, 256, 8, 1024)

    def test_simt_pull_knob_is_orthogonal_and_leaves_no_env(self):
        # WEAVE_V2_SIMT_PULL selects the dispatch pull path, not the tile, so BLOCK_M
        # must be untouched; and neither hook may survive the call.
        for mode in ("0", "1"):
            os.environ["WEAVE_V2_SIMT_PULL"] = mode
            for bm in (0, 96):
                if bm:
                    os.environ["WEAVE_V2_BLOCK_M"] = str(bm)
                else:
                    os.environ.pop("WEAVE_V2_BLOCK_M", None)
                want = bm or self.v2.get_block_m_for_mega_moe(2, 256, 1920, 1024, 8, "fp8xfp4")
                self.assertEqual(self._block_m(2, 256, 8, 1024), want)
                self.assertNotIn("DG_MEGA_MOE_SIMT_PULL", os.environ)
                self.assertNotIn("DG_MEGA_MOE_TILES", os.environ)

    def test_simt_pull_knob_restores_a_previous_hook(self):
        os.environ["DG_MEGA_MOE_SIMT_PULL"] = "0"
        os.environ["WEAVE_V2_SIMT_PULL"] = "1"
        self._block_m(2, 256, 8, 1024)
        self.assertEqual(os.environ["DG_MEGA_MOE_SIMT_PULL"], "0")

    def test_store_block_is_legal_for_every_candidate(self):
        # WG_BLOCK_M = BLOCK_M / 2 warpgroups; STORE_BLOCK_M must divide it and be a
        # multiple of ATOM_M=8.  8 has no legal store block with 2 warpgroups, so the
        # knob must reject it rather than emit a kernel that fails to compile.
        for bm in CANDIDATES:
            os.environ["WEAVE_V2_BLOCK_M"] = str(bm)
            wg = bm // 2
            legal = [s for s in range(8, wg + 1, 8) if wg % s == 0]
            if not legal:
                with self.assertRaises(Exception, msg=f"BLOCK_M={bm}"):
                    self._block_m(2, 256, 8, 1024)
            else:
                self.assertEqual(self._block_m(2, 256, 8, 1024), bm)


if __name__ == "__main__":
    unittest.main()
