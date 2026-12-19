"""The verbatim upstream v2 base must not silently drop tuning requests.

``SymmBufferV2`` drives the upstream kernel, which reads no ``WEAVE_*`` environment.
Before these contracts an explicit ``config=`` and any startup ``WEAVE_*`` knob were
accepted and then ignored, and ``BaseSymmBuffer.last_selection`` stayed ``None`` so a
caller could not tell what had actually been launched.

Run: pytest tests/test_v2_base_knob_contracts.py   (no GPU, no collectives)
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


class V2BaseKnobContracts(unittest.TestCase):
    def setUp(self):
        self.buf = mega.SymmBufferV2.__new__(mega.SymmBufferV2)
        self.buf.mma_type = "nvfp4xnvfp4"
        self.buf.group = FakeGroup(1, 0)
        self.outer = types.SimpleNamespace(_inner=self.buf, backend_name="sm100",
                                           last_selection=None)
        self.y = object()

    def _dispatch(self, **kw):
        with mock.patch.object(mega, "_weave_dispatch") as d:
            mega.weave_mega_moe(self.y, None, None, self.outer, **kw)
        return d

    def test_explicit_config_is_refused_not_ignored(self):
        with self.assertRaises(ValueError) as ctx:
            self._dispatch(config={"WEAVE_GEMM1_CONFIG": "96:16"})
        msg = str(ctx.exception)
        self.assertIn("WEAVE_GEMM1_CONFIG", msg)
        self.assertIn("WEAVE_KERNEL_BASE=v1", msg)
        self.assertIsNone(self.outer.last_selection)

    def test_empty_config_is_accepted_and_selection_is_reported(self):
        d = self._dispatch(config=cfgmod.COMPILED_DEFAULT_CONFIG)
        d.assert_called_once()
        self.assertIsNone(d.call_args.args[5])  # config is not forwarded to the v2 kernel
        got = self.outer.last_selection
        self.assertIsNotNone(got)
        self.assertEqual(got.source, "v2_fixed")
        self.assertEqual(got.config.cache_key(), cfgmod.COMPILED_DEFAULT_CONFIG.cache_key())

    def test_no_config_still_reports_selection(self):
        self._dispatch()
        self.assertEqual(self.outer.last_selection.source, "v2_fixed")

    def test_startup_knobs_warn_once(self):
        sel._WARNED.clear()
        env = cfgmod.StartupEnv(manual_keys=("WEAVE_GEMM1_CONFIG",),
                                manual_config=cfgmod.WeaveConfig.from_env(
                                    {"WEAVE_GEMM1_CONFIG": "96:16"}))
        with mock.patch.object(mega, "get_startup_env", return_value=env):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                for _ in range(3):
                    self._dispatch()
        hits = [w for w in caught if "WEAVE_GEMM1_CONFIG" in str(w.message)]
        self.assertEqual(len(hits), 1, [str(w.message) for w in caught])
        self.assertIn("ignored", str(hits[0].message))
        self.assertEqual(self.outer.last_selection.source, "v2_fixed")


if __name__ == "__main__":
    unittest.main()
