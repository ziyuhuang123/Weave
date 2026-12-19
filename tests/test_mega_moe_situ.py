"""Fail-closed contract tests for unsupported activation='situ'.

SM100/SM90/CDNA3 MegaMoE kernels implement SwiGLU only; requesting SiTU
(or passing situ_beta / situ_linear_beta) must fail closed on the host
instead of silently executing SwiGLU.
"""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]


class SituFailClosedTests(unittest.TestCase):
    def test_supports_moe_config_rejects_situ(self):
        import weave_moe

        for backend, precs in (
            ("sm100", ("fp8xfp4", "fp4xfp4", "bf16")),
            ("sm90", ("fp8xfp8",)),
            ("gfx942", ("fp8xfp8",)),
        ):
            for prec in precs:
                cap = weave_moe.supports_moe_config(
                    num_experts=128, top_k=4, hidden_size=2048, intermediate_size=1024,
                    ep_size=4 if backend == "sm100" else 8,
                    precision_mode=prec, activation="situ", backend_override=backend,
                )
                self.assertFalse(cap.supported, f"{backend}/{prec} accepted situ")
                self.assertIn("swiglu", cap.reason.lower())

    def test_python_and_cpp_reject_situ_fail_closed(self):
        import weave_moe.mega as mega

        dummy_buf = mega.SymmBuffer.__new__(mega.SymmBuffer)
        dummy_buf.mma_type = "fp8xfp4"
        with self.assertRaises(NotImplementedError):
            mega.transform_weights_for_mega_moe((None, None), (None, None), activation="situ")
        with self.assertRaises(NotImplementedError):
            mega.fp8_fp4_mega_moe(None, (None, None), (None, None), dummy_buf, activation="situ")
        with self.assertRaises(NotImplementedError):
            mega.fp8_fp4_mega_moe(None, (None, None), (None, None), dummy_buf, situ_beta=1.0)
        with self.assertRaises(NotImplementedError):
            mega.fp8_fp4_mega_moe(None, (None, None), (None, None), dummy_buf, situ_linear_beta=0.5)

        fake_group = mock.Mock()
        fake_group.size.return_value = 1
        fake_group.rank.return_value = 0
        with self.assertRaises(NotImplementedError):
            mega.SymmBuffer(fake_group, 4, 64, 1, 1024, 512, activation="situ")

        api_src = (REPO / "csrc" / "apis" / "mega_moe.hpp").read_text(encoding="utf-8")
        v2_src = (REPO / "csrc" / "apis" / "mega_moe_v2.cpp").read_text(encoding="utf-8")
        self.assertIn('activation == "swiglu"', api_src)
        self.assertIn('DG_HOST_ASSERT(activation == "swiglu");', v2_src)


if __name__ == "__main__":
    unittest.main()
