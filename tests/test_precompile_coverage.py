"""Startup precompile must cover every buffer type, without launching a collective.

``precompile_mega_moe_variants`` used to return 0 for anything that was not a
``SymmBuffer``, so SM90 layers compiled on the first request instead of at startup.

Contracts locked here (ASTRA R2 P0-09):
  * the candidate set comes from ``selector._plan`` (not ``_load_profile`` alone), so a
    machine with no per-model calibration still enumerates its hardware-model candidates;
  * SM90/H20 uses the explicit ``_C.fp8_mega_moe_compile_only`` entry point -- the real
    SM90 kernel is a collective and must never be launched from a threadpool;
  * gfx942 prebuilds its ROCm ``.co`` artifacts through ``AMDCoRegistry`` instead of
    silently returning 0;
  * only the retired ``v2_sgl`` upstream host explains why it cannot precompile.

Run: pytest tests/test_precompile_coverage.py   (no GPU, no collectives)
"""
from __future__ import annotations

import os
import sys
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import weave_moe.mega as mega  # noqa: E402
import weave_moe.backends.nv as _nv  # defining module for patched globals
from weave_moe.mega import config as cfgmod  # noqa: E402
from weave_moe.mega import selector as sel  # noqa: E402
from weave_test_doubles import FakeGroup  # noqa: E402


def _sm90_buffer():
    buf = mega.SM90SymmBuffer.__new__(mega.SM90SymmBuffer)
    buf.group = FakeGroup(1, 0)
    buf.num_experts, buf.num_topk = 8, 2
    buf.num_max_tokens_per_rank, buf.hidden = 64, 256
    buf.intermediate_hidden = 128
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
    def test_sm90_uses_the_compile_only_api_and_never_launches(self):
        buf = _sm90_buffer()
        cfg = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})
        compiled, launched = [], []
        fake_c = types.SimpleNamespace(
            fp8_mega_moe_compile_only=lambda *a, **k: compiled.append((a, k)))
        with mock.patch.object(_nv, "torch", _fake_torch()), \
                mock.patch.object(_nv, "selectable_variant_configs", return_value={"v": cfg}), \
                mock.patch.object(_nv, "_C", fake_c), \
                mock.patch.object(mega._precision, "current_gpu_arch", return_value="sm90"), \
                mock.patch.object(mega._precision, "resolve_weave_precision", return_value="fp8xfp8"), \
                mock.patch.object(_nv, "weave_mega_moe",
                                  side_effect=lambda *a, **k: launched.append((a, k))):
            n = mega.precompile_mega_moe_variants(buf, None, None, mma_type="fp8xfp8")
        self.assertGreater(n, 0)
        self.assertEqual(len(compiled), n)
        self.assertEqual(launched, [], "the SM90 collective must never be launched to precompile")
        # num_global_tokens is the last positional argument and must be the global count.
        self.assertTrue(all(a[-1] == a[6] * buf.group.size() for a, _ in compiled))

    def test_enumeration_goes_through_plan_not_load_profile_alone(self):
        buf = _sm90_buffer()
        cfg = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})
        loaded = types.SimpleNamespace(variant_configs={"v": cfg})
        calls = []

        class _Sel:
            def _plan(self, sym_buffer, mma_type):
                calls.append(mma_type)
                return "hwmodel", "digest", loaded

            def _load_profile(self, *a, **k):
                raise AssertionError("precompile must not enumerate via _load_profile alone")

        with mock.patch.object(_nv, "get_runtime_selector", return_value=_Sel()):
            got = _nv.selectable_variant_configs(buf, "fp8xfp8")
        self.assertEqual(calls, ["fp8xfp8"])
        self.assertEqual(set(got), {"v"})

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
        # SM10x fp8xfp4 defaults to WEAVE_KERNEL_BASE=v2, a SymmBuffer on the inference base.
        # The host honors the thread-scoped compile-only guard via jit->compile_without_load,
        # so this path must build, not warn and return 0 -- and must never touch the
        # process-global WEAVE_JIT_COMPILE_ONLY that a concurrent forward also reads.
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
        guard = []
        fake_c = types.SimpleNamespace(
            set_thread_compile_only=lambda enabled: guard.append(bool(enabled)),
            get_thread_compile_only=lambda: False)
        env_before = os.environ.get("WEAVE_JIT_COMPILE_ONLY")
        sel._WARNED.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with mock.patch.object(_nv, "torch", _fake_torch()), \
                    mock.patch.object(_nv, "_C", fake_c), \
                    mock.patch.object(_nv, "selectable_variant_configs", return_value={"v": cfg}), \
                    mock.patch.object(mega._precision, "current_gpu_arch", return_value="sm100"), \
                    mock.patch.object(mega._precision, "resolve_weave_precision", return_value="fp8xfp4"), \
                    mock.patch.object(_nv, "weave_mega_moe",
                                      side_effect=lambda *a, **k: calls.append((a, k))):
                n = mega.precompile_mega_moe_variants(buf, None, None, mma_type="fp8xfp4")
        self.assertGreater(n, 0)
        self.assertEqual(len(calls), n)
        # Every worker must use the mode that selected its plan, even when an
        # ambient WEAVE_PRECISION_MODE would otherwise override the buffer.
        self.assertEqual({kw["mma_type"] for _, kw in calls}, {"fp8xfp4"})
        self.assertEqual([w for w in caught if "precompile" in str(w.message)], [])
        self.assertEqual(guard, [True, False] * n,
                         "each worker must scope the guard to its own thread and restore it")
        self.assertEqual(os.environ.get("WEAVE_JIT_COMPILE_ONLY"), env_before,
                         "precompile must not mutate the process-global compile-only env var")

    def test_precompile_schedules_distinct_configs_before_repeating_token_buckets(self):
        # Regression: iterating (cfg outer, nt inner) filled the first wave of
        # ThreadPoolExecutor workers with duplicate configs across token buckets,
        # stalling workers on the same per-hash JIT lock and cutting parallelism ~10x.
        buf = mega.SymmBuffer.__new__(mega.SymmBuffer)
        buf.group = FakeGroup(4, 0)
        buf.num_experts, buf.num_topk = 128, 4
        buf.num_max_tokens_per_rank, buf.hidden = 512, 2048
        buf.kernel_base = "v2"
        buf.mma_type = "fp8xfp4"
        buf.buffer = types.SimpleNamespace(device="cuda:0")
        buf.topk_idx = types.SimpleNamespace(device=types.SimpleNamespace(type="cuda", index=0))
        c1 = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})
        c2 = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "128:32:128"})
        c3 = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "192:32:128"})
        order = []
        fake_c = types.SimpleNamespace(
            set_thread_compile_only=lambda enabled: None,
            get_thread_compile_only=lambda: False)
        with mock.patch.object(_nv, "torch", _fake_torch()), \
                mock.patch.object(_nv, "_C", fake_c), \
                mock.patch.object(_nv, "selectable_variant_configs",
                                  return_value={"c1": c1, "c2": c2, "c3": c3}), \
                mock.patch.object(mega._precision, "current_gpu_arch", return_value="sm100"), \
                mock.patch.object(mega._precision, "resolve_weave_precision", return_value="fp8xfp4"), \
                mock.patch.object(_nv, "weave_mega_moe",
                                  side_effect=lambda *a, **k: order.append(k["config"].cache_key())):
            n = mega.precompile_mega_moe_variants(
                buf, None, None, mma_type="fp8xfp4", max_workers=1)
        self.assertGreater(n, 4)
        # First 4 tasks (3 variants + COMPILED_DEFAULT_CONFIG) must all be distinct configs.
        self.assertEqual(len(set(order[:4])), 4, f"first wave repeated configs: {order[:4]}")

    def test_gfx942_prebuilds_code_objects_through_the_registry(self):
        buf = mega.Gfx942Ep8Buffer.__new__(mega.Gfx942Ep8Buffer)
        buf.model_name = "minimax_m3"
        buf.prebuilt = {}
        ensured, runtime_calls = [], []
        buf.registry = types.SimpleNamespace(
            ensure_runtime_libs=lambda *a, **k: runtime_calls.append(1),
            ensure=lambda model, env, name="": ensured.append(name) or {"name": name},
        )
        cfg = cfgmod.WeaveConfig.from_env({"WEAVE_SCATTER_OWNER": "comm_only"})
        with mock.patch.object(_nv, "selectable_variant_configs", return_value={"auto": cfg}):
            n = mega.precompile_mega_moe_variants(buf, None, None)
        self.assertEqual(n, 1)
        self.assertEqual(ensured, ["auto"])
        self.assertEqual(len(runtime_calls), 1)
        self.assertEqual(len(buf.prebuilt), 1)

    def test_ops_staged_sm100_dp_attention_hits_fast_path_and_respects_env_override(self):
        """Staged SGLang calls (hidden_states!=None, tokens_uniform=False) hit _weave_sm100_fast."""
        import os
        import torch
        from weave_moe import ops as wops

        buf = wops.BaseSymmBuffer.__new__(wops.BaseSymmBuffer)
        buf._inner = types.SimpleNamespace(
            num_shared_experts=0, num_max_tokens_per_rank=16, hidden=16,
            num_experts=8, num_topk=2, intermediate_hidden=16,
        )
        buf.backend_name = "sm100"
        buf.precision_mode = "bf16"
        buf._destroyed = False
        staged = []
        buf.stage_inputs = lambda *a, **k: staged.append((a, k)) or 4
        weights = wops.TransformedMoEWeights(
            l1_weights=None, l2_weights=None, precision_mode="bf16", backend_name="sm100")
        y = torch.zeros((4, 16), dtype=torch.bfloat16)
        x = torch.zeros((4, 16), dtype=torch.bfloat16)
        ti = torch.zeros((4, 2), dtype=torch.int32)
        tw = torch.ones((4, 2), dtype=torch.float32)

        fast_calls = []

        def _fake_fast(y_arg, w_arg, outer_arg, inner_arg, mode_arg, *rest):
            fast_calls.append((mode_arg, rest))
            return y_arg

        with (mock.patch.object(wops, "_is_stream_capturing", return_value=False),
              mock.patch.object(wops, "_MEGA_DISPATCH", None),
              mock.patch.object(wops, "_MEGA_MOD", mega),
              mock.patch.object(wops, "_DEFAULT_MEGA_DISPATCH", mega.weave_mega_moe),
              mock.patch.object(wops, "_SM100_FAST_FN", _fake_fast),
              mock.patch.object(wops, "_SM100_FAST_MISS", object()),
              mock.patch.dict(os.environ, {}, clear=False)):
            os.environ.pop("WEAVE_PRECISION_MODE", None)
            os.environ.pop("WEAVE_KNOB_PRECISION_MODE", None)
            out = wops.weave_mega_moe(
                y, weights, None, sym_buffer=buf,
                hidden_states=x, topk_idx=ti, topk_weights=tw,
                num_global_tokens=16, tokens_uniform=False, is_capturing=False, site=3,
            )
            self.assertIs(out, y)
            self.assertEqual(len(staged), 1)
            self.assertEqual(len(fast_calls), 1)
            self.assertEqual(fast_calls[0][0], "bf16")
            self.assertEqual(fast_calls[0][1][0], 16)
            self.assertIs(fast_calls[0][1][4], False)  # tokens_uniform preserved

            # Env precision override must bypass the staged fast path.
            slow_calls = []
            with (mock.patch.dict(os.environ, {"WEAVE_PRECISION_MODE": "bf16"}),
                  mock.patch.object(wops, "_MEGA_DISPATCH",
                                    lambda *a, **k: slow_calls.append(k) or y)):
                wops.weave_mega_moe(
                    y, weights, None, sym_buffer=buf,
                    hidden_states=x, topk_idx=ti, topk_weights=tw,
                    num_global_tokens=16, tokens_uniform=False, is_capturing=False, site=3,
                )
            self.assertEqual(len(fast_calls), 1)
            self.assertEqual(len(slow_calls), 1)


if __name__ == "__main__":
    unittest.main()
