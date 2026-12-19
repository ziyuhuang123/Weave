"""The v2 host heuristic must pick exactly the tiles upstream picks.

`get_block_m_for_mega_moe` is pure host arithmetic (no device query), so this runs
without a GPU and without occupying one.  It compares weave's `_C.v2` snapshot against
the reference upstream (`import deep_gemm`) over the paper's model shapes, both
precisions, decode-to-prefill token counts and EP sizes.

The fp4xfp4 control group is `sgl-project/DeepGEMM` `dev` (6b10678): put that checkout
first on `PYTHONPATH` to compare against it.  Without it the installed
`sgl_deep_gemm` 0.2.9 wheel is used, whose heuristic differs (dev added a 3-sigma
routing margin above 240 expected tokens and capped NVFP4 tiles at 192 rows).

Skipped when the reference upstream is not importable (e.g. a CPU-only CI runner).
"""
import importlib
import itertools
import unittest

MODELS = [
    (128, 4, 6144, 3072),    # minimax_m3
    (512, 10, 8192, 2048),   # qwen38max
    (256, 6, 4096, 2048),    # DeepSeek-V4-Flash
    (256, 8, 2048, 512),     # Qwen3.5-35B-A3B
    (256, 8, 3072, 1024),    # Qwen3.5-122B-A10B
    (512, 10, 4096, 1024),   # Qwen3.5-397B-A17B
]


def _load():
    try:
        from weave_moe import _C
    except Exception:
        return None, None
    if not hasattr(_C, "v2"):
        return None, None
    try:
        upstream_dg = importlib.import_module("deep_gemm")
    except Exception:
        return _C.v2, None
    return _C.v2, upstream_dg


class V2HostHeuristicParity(unittest.TestCase):
    def test_block_m_matches_upstream(self):
        v2, up = _load()
        if v2 is None:
            self.skipTest("weave_moe._C.v2 not built")
        if up is None:
            self.skipTest("installed upstream deep_gemm not importable")
        checked = 0
        for (experts, topk, hidden, inter), ep, mma, tokens in itertools.product(
                MODELS, (1, 2, 4, 8), ("fp8xfp4", "nvfp4xnvfp4", "mxf4xmxf4"),
                (0, 1, 2, 8, 16, 32, 64, 128, 512, 1024, 4096, 12288)):
            if experts % ep:
                continue
            num_max = max(tokens, 1920)
            args = (ep, experts, num_max, tokens, topk, mma)
            got = v2.get_block_m_for_mega_moe(*args)
            want = up.get_block_m_for_mega_moe(*args)
            self.assertEqual(got, want, f"{args}: weave={got} upstream={want}")
            checked += 1
        self.assertGreater(checked, 500)

    def test_global_num_tokens_hint_matches_upstream(self):
        v2, up = _load()
        if v2 is None or up is None:
            self.skipTest("needs both weave _C.v2 and installed upstream")
        for (experts, topk, _h, _i), ep in itertools.product(MODELS, (2, 4, 8)):
            if experts % ep:
                continue
            for local, global_tokens in ((0, 4096), (1, 4096), (512, 512 * ep), (16, 128)):
                args = (ep, experts, 8192, local, topk, "nvfp4xnvfp4", global_tokens)
                self.assertEqual(v2.get_block_m_for_mega_moe(*args),
                                 up.get_block_m_for_mega_moe(*args), str(args))

    def test_token_alignment_matches_upstream(self):
        v2, up = _load()
        if v2 is None or up is None:
            self.skipTest("needs both weave _C.v2 and installed upstream")
        self.assertEqual(v2.get_token_alignment_for_mega_moe(),
                         up._C.get_token_alignment_for_mega_moe())


if __name__ == "__main__":
    unittest.main()
