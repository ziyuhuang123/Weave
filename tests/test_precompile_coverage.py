"""Startup precompile must cover every buffer type that JIT-compiles.

``precompile_mega_moe_variants`` used to return 0 for anything that was not a
``SymmBuffer``, so SM90 layers compiled on the first request instead of at startup.
SM90 has a compile-only build path and is now covered.

deep_jit does provide ``compile_without_load``, and weave's own hosts call it under
``WEAVE_JIT_COMPILE_ONLY`` -- including ``csrc/apis/mega_moe_v2.cpp``, the ``v2``
inference base that SM10x fp8xfp4 uses by default. Only the ``v2_sgl`` verbatim-upstream
host (``SymmBufferV2``) never calls it, so that one must say so instead of returning 0
silently.

Run: pytest tests/test_precompile_coverage.py   (no GPU, no collectives)
"""
from __future__ import annotations

import sys
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import weave_moe.mega as mega  # noqa: E402
from weave_moe.mega import config as cfgmod  # noqa: E402
from weave_moe.mega import selector as sel  # noqa: E402
from weave_test_doubles import FakeGroup  # noqa: E402


def _sm90_buffer():
    buf = mega.SM90SymmBuffer.__new__(mega.SM90SymmBuffer)
    buf.group = FakeGroup(1, 0)
    buf.num_experts, buf.num_topk = 8, 2
    buf.num_max_tokens_per_rank, buf.hidden = 64, 256
    buf.buffer = types.SimpleNamespace(device="cuda:0")
    buf.topk_idx = types.SimpleNamespace(device=types.SimpleNamespace(type="cuda", index=0))
    return buf


def _fake_torch():
    return types.SimpleNamespace(
        empty=lambda *a, **k: object(),
        bfloat16="bfloat16",
        cuda=types.SimpleNamespace(set_device=lambda dev: None),
    )


class PrecompileCoverage(unittest.TestCase):
    def test_sm90_buffer_is_precompiled(self):
        buf = _sm90_buffer()
        cfg = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})
        calls = []
        with mock.patch.object(mega, "torch", _fake_torch()), \
                mock.patch.object(mega, "selectable_variant_configs", return_value={"v": cfg}), \
                mock.patch.object(mega._precision, "current_gpu_arch", return_value="sm90"), \
                mock.patch.object(mega._precision, "resolve_weave_precision", return_value="fp8xfp8"), \
                mock.patch.object(mega, "weave_mega_moe",
                                  side_effect=lambda *a, **k: calls.append((a, k))):
            n = mega.precompile_mega_moe_variants(buf, None, None, mma_type="fp8xfp8")
        self.assertGreater(n, 0)
        self.assertEqual(len(calls), n)
        self.assertTrue(all(a[3] is buf for a, _ in calls))
        self.assertTrue(all(k.get("config") is not None for _, k in calls))

    def test_v2_base_explains_why_it_cannot_precompile(self):
        buf = mega.SymmBufferV2.__new__(mega.SymmBufferV2)
        buf.group = FakeGroup(1, 0)
        sel._WARNED.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(3):
                self.assertEqual(mega.precompile_mega_moe_variants(buf, None, None), 0)
        hits = [w for w in caught if "SymmBufferV2" in str(w.message)]
        self.assertEqual(len(hits), 1, [str(w.message) for w in caught])
        self.assertIn("first launch", str(hits[0].message))

    def test_the_v2_inference_base_is_precompiled_not_skipped(self):
        # SM10x fp8xfp4 defaults to WEAVE_KERNEL_BASE=v2, which is a SymmBuffer on the
        # v2_inference base. csrc/apis/mega_moe_v2.cpp honors WEAVE_JIT_COMPILE_ONLY via
        # jit->compile_without_load, so this path must build, not warn and return 0.
        buf = mega.SymmBuffer.__new__(mega.SymmBuffer)
        buf.group = FakeGroup(1, 0)
        buf.num_experts, buf.num_topk = 8, 2
        buf.num_max_tokens_per_rank, buf.hidden = 64, 2048
        buf.kernel_base = "v2"
        buf.mma_type = "fp8xfp4"
        buf.buffer = types.SimpleNamespace(device="cuda:0")
        buf.topk_idx = types.SimpleNamespace(device=types.SimpleNamespace(type="cuda", index=0))
        cfg = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "128:32:128"})
        calls = []
        sel._WARNED.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with mock.patch.object(mega, "torch", _fake_torch()), \
                    mock.patch.object(mega, "selectable_variant_configs", return_value={"v": cfg}), \
                    mock.patch.object(mega._precision, "current_gpu_arch", return_value="sm100"), \
                    mock.patch.object(mega._precision, "resolve_weave_precision", return_value="fp8xfp4"), \
                    mock.patch.object(mega, "weave_mega_moe",
                                      side_effect=lambda *a, **k: calls.append((a, k))):
                n = mega.precompile_mega_moe_variants(buf, None, None, mma_type="fp8xfp4")
        self.assertGreater(n, 0)
        self.assertEqual(len(calls), n)
        self.assertEqual([w for w in caught if "precompile" in str(w.message)], [])

    def test_gfx942_needs_no_jit(self):
        buf = mega.Gfx942Ep8Buffer.__new__(mega.Gfx942Ep8Buffer)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(mega.precompile_mega_moe_variants(buf, None, None), 0)
        self.assertEqual([w for w in caught if "precompile" in str(w.message)], [])


if __name__ == "__main__":
    unittest.main()
