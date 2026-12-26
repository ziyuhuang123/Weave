"""Call-site (``site``) and explicit ``config`` contract of the framework API.

Layers share one symmetric buffer, so selection state must be keyed by
``(sym_buffer, site)`` inside ``RuntimeSelector`` (freed when the buffer is
GC'd), and an explicit ``config`` must bypass selection without mutating
``os.environ``.
"""

from __future__ import annotations

import gc
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "tests") not in sys.path:
    sys.path.insert(0, str(REPO / "tests"))

weave_moe = pytest.importorskip("weave_moe")

from weave_moe.mega import config as cfgmod  # noqa: E402
from weave_moe.mega import fingerprint as fpmod  # noqa: E402
from weave_moe.mega import selector as selmod  # noqa: E402
from weave_test_doubles import FakeBuffer, install  # noqa: E402
import weave_moe.backends.nv as _nv  # defining module for patched globals


class SiteStateAndExplicitConfigTest(unittest.TestCase):
    def setUp(self):
        # These contracts guard call-site isolation / explicit-config bypass on the
        # formula path; the measured-table layer (test_measured_selector.py) is disabled
        # so it does not intercept the default entry here.
        from weave_moe.mega import measured
        self._measured = measured
        measured.set_enabled(False)

    def tearDown(self):
        self._measured.set_enabled(True)

    def _make_selector(self, empty_dir: str) -> selmod.RuntimeSelector:
        hw = fpmod.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, 4)
        startup = cfgmod.StartupEnv(costmodel_dir=empty_dir, costmodel_lag=1)
        return selmod.RuntimeSelector(startup_env=startup, hw_querier=lambda ep, dev=None: hw)

    def test_sites_are_isolated_on_shared_buffer_and_die_with_buffer(self):
        E, K, H, I = fpmod.MODEL_PRESETS["qwen3.5-35b"]
        with tempfile.TemporaryDirectory() as tmp:
            sel = self._make_selector(tmp)
            buf = FakeBuffer([[j % E for j in range(K)] for _ in range(32)], E, 4, 0,
                             hidden=H, intermediate_hidden=I)
            # Bundled B300 fp8xfp4 profiles are measured on the v2 inference base.
            buf.kernel_base = "v2"
            with install(all_reduce=lambda v, op=None, group=None: None):
                # Step 0 extracts locally and returns compiled_default (no features yet).
                s0_a = sel.select(buf, 32, "fp8xfp4", site=0)
                s1_a = sel.select(buf, 32, "fp8xfp4", site=1)
                self.assertEqual(s0_a.source, "compiled_default")
                self.assertEqual(s1_a.source, "compiled_default")

                # Step 1 uses the samples of step 0. Site 2 is new and was never sampled, so it
                # keeps the compiled default instead of reading another site's features.
                s0_b = sel.select(buf, 32, "fp8xfp4", site=0)
                s2_a = sel.select(buf, 32, "fp8xfp4", site=2)
                self.assertEqual(s0_b.source, "hwmodel")
                self.assertEqual(s2_a.source, "compiled_default")

            bs = sel._get_buffer_state(buf, create=False)
            self.assertIsNotNone(bs)
            self.assertEqual(set(bs.sites.keys()), {0, 1, 2})
            self.assertIsNot(bs.sites[0], bs.sites[1])

            # WeakKeyDictionary drops all per-site state automatically when buffer dies.
            del buf, bs
            gc.collect()
            self.assertEqual(len(sel._buffer_sites), 0)

    def test_explicit_config_bypasses_selection_and_never_touches_env(self):
        env_before = dict(os.environ)
        with tempfile.TemporaryDirectory() as tmp:
            sel = self._make_selector(tmp)
            buf = FakeBuffer([[0, 1]] * 8, 8, 4, 0, hidden=64, intermediate_hidden=32)
            explicit = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})
            with mock.patch.object(sel, "_plan", side_effect=AssertionError("selection must be skipped")), \
                    mock.patch("torch.distributed.all_gather_object",
                               lambda out, val, group=None: out.__setitem__(slice(None), [val] * len(out))):
                got = sel.select(buf, 8, "fp8xfp4", site=0, config=explicit)
        self.assertEqual(got.source, "explicit")
        self.assertEqual(got.config, explicit)
        self.assertEqual(dict(os.environ), env_before)

    def test_ops_weave_mega_moe_forwards_site_and_explicit_config_without_env_mutation(self):
        env_before = dict(os.environ)
        seen = {}

        def _fake_mega_dispatch(y, l1, l2, sym_buffer, mma_type=None, **kw):
            seen["y"] = y
            seen["l1"] = l1
            seen["l2"] = l2
            seen["sym_buffer"] = sym_buffer
            seen["mma_type"] = mma_type
            seen["kw"] = kw
            return y

        dummy_buf = weave_moe.BaseSymmBuffer(object(), "sm100", "fp8xfp4")
        dummy_w = weave_moe.TransformedMoEWeights(
            l1_weights="L1", l2_weights="L2", precision_mode="fp8xfp4", backend_name="sm100"
        )
        explicit = {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "64:16:128"}
        with mock.patch("weave_moe.mega.weave_mega_moe", side_effect=_fake_mega_dispatch):
            out = weave_moe.weave_mega_moe(
                "Y", dummy_w, None, dummy_buf,
                site=5, config=explicit,
            )
        self.assertEqual(out, "Y")
        self.assertIs(seen["sym_buffer"], dummy_buf)
        self.assertEqual(seen["kw"]["site"], 5)
        self.assertEqual(seen["kw"]["config"], explicit)
        self.assertEqual(dict(os.environ), env_before)

    def test_weave_mega_moe_100_steps_steady_state_overhead_and_collective_bound(self):
        import types
        import weave_moe.mega as mega
        from weave_moe.mega import features as featmod
        from weave_moe.mega import periodic as permod

        E, K, H, I = fpmod.MODEL_PRESETS["qwen3.5-35b"]
        N = permod.RECOMPUTE_N
        with tempfile.TemporaryDirectory() as tmp:
            sel = self._make_selector(tmp)
            buf = FakeBuffer([[j % E for j in range(K)] for _ in range(64)], E, 4, 0,
                             hidden=H, intermediate_hidden=I)
            buf.mma_type = "fp8xfp4"
            # Bundled B300 fp8xfp4 profiles are measured on the v2 inference base.
            buf.kernel_base = "v2"
            y = types.SimpleNamespace(shape=(64, H), device="cpu")
            ar_calls, ex_calls, order_events = [], [], []
            orig_extract = featmod.extract_routing_vec

            def _track_extract(*a, **kw):
                ex_calls.append(1)
                order_events.append("extract")
                return orig_extract(*a, **kw)

            def _track_dispatch(*a, **kw):
                order_events.append("kernel")
                return y

            # Patch SymmBuffer isinstance check via subclassing proxy on mega.weave_mega_moe
            with mock.patch.object(_nv, "SymmBuffer", FakeBuffer), \
                 mock.patch.object(mega._selector, "get_runtime_selector", return_value=sel), \
                 mock.patch.object(mega._selector, "select_launch_config", side_effect=sel.select), \
                 mock.patch.object(mega._precision, "current_gpu_arch", lambda *_a, **_kw: None), \
                 mock.patch.object(_nv, "_weave_dispatch", side_effect=_track_dispatch), \
                 mock.patch.object(featmod, "extract_routing_vec", side_effect=_track_extract), \
                 install(all_reduce=lambda v, op=None, group=None: (ar_calls.append(1), order_events.append("all_reduce"))):
                for step in range(100):
                    ex0, ar0 = len(ex_calls), len(ar_calls)
                    for site in range(4):
                        mega.weave_mega_moe(y, "L1", "L2", buf, mma_type="fp8xfp4", site=site)
                    if step not in (0, 1) and step % N != 0 and (step - 1) % N != 0:
                        self.assertEqual(len(ex_calls), ex0, f"quiet step {step} extracted")
                        self.assertEqual(len(ar_calls), ar0, f"quiet step {step} ran collective")

            # Bound: <= 100 // N + 2 collectives across 100 steps x 4 layers = 400 calls!
            self.assertLessEqual(len(ar_calls), 100 // N + 2)
            # First step runs kernel BEFORE extract (deferred post-kernel sample)
            self.assertEqual(order_events[0], "kernel")
            self.assertEqual(order_events[1], "extract")


if __name__ == "__main__":
    raise SystemExit(unittest.main())
