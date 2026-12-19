"""Host-only (no-GPU) tests verifying bundled cost-model profile discovery across all platforms.

Using real HardwareFingerprint instances for B300 EP4 (fp8xfp4 & fp4xfp4), H20 EP8 (fp8xfp8),
and MI308X EP8 (fp8xfp8), verifies that RuntimeSelector automatically discovers the shipped
profile for every one of the 6 target models without WEAVE_COSTMODEL_FILE / WEAVE_COSTMODEL_DIR
overrides and selects via the cost model (never silently falling back to compiled_default).
"""
from __future__ import annotations

import sys
import tempfile
import unittest
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from weave_test_doubles import FakeBuffer, install, load_mega  # noqa: E402

M = load_mega()
cm = M["costmodel"]
cfgmod = M["config"]
fp = M["fingerprint"]
sel = M["selector"]

SIX_MODELS = (
    "qwen3.8-2.4t",
    "qwen3.5-397b",
    "qwen3.5-122b",
    "qwen3.5-35b",
    "minimax-m3",
    "dskv4-flash",
)

PLATFORMS = (
    ("b200_ep4_fp8xfp4",
     fp.HardwareFingerprint(10, 0, "NVIDIA B200", 152, 233472, 126 * 2 ** 20, 4),
     "fp8xfp4"),
    ("b300_ep4_fp8xfp4",
     fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, 4),
     "fp8xfp4"),
    ("b300_ep4_fp4xfp4",
     fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, 4),
     "fp4xfp4"),
    ("h20_ep8_fp8xfp8",
     fp.HardwareFingerprint(9, 0, "NVIDIA H20", 78, 232448, 52428800, 8),
     "fp8xfp8"),
    ("mi308x_ep8_fp8xfp8",
     fp.HardwareFingerprint(9, 4, "AMD Instinct MI308X", 80, 65536, 4 * 2 ** 20, 8, "gfx942"),
     "fp8xfp8"),
)


def _skewed_topk(num_tokens: int, num_experts: int, num_topk: int):
    return [[(t * 7 + j) % max(num_topk, num_experts // 8) for j in range(num_topk)]
            for t in range(num_tokens)]


class BundledProfileDiscoveryTests(unittest.TestCase):
    def setUp(self):
        # This file guards FORMULA cost-model profile discovery; the measured-table
        # layer (covered by test_measured_selector.py) is disabled so it does not
        # intercept the default entry here.
        import importlib
        self._measured = importlib.import_module("_weave_mega_test_pkg.measured")
        self._measured.set_enabled(False)

    def tearDown(self):
        self._measured.set_enabled(True)

    def test_all_six_models_discover_bundled_profiles_on_every_platform(self):
        with tempfile.TemporaryDirectory() as empty_user_dir:
            startup = cfgmod.StartupEnv(costmodel_dir=empty_user_dir, costmodel_lag=0)
            for tag, hw, mma in PLATFORMS:
                selector = sel.RuntimeSelector(startup_env=startup, hw_querier=lambda ep, dev=None, h=hw: h)
                for model_name in SIX_MODELS:
                    E, K, H, I = fp.MODEL_PRESETS[model_name]
                    buf = FakeBuffer(_skewed_topk(64, E, K), E, hw.ep, 0,
                                     hidden=H, intermediate_hidden=I)
                    # The bundled B200 and B300 fp8xfp4 profiles were measured on the v2
                    # inference base (model.kernel_base="v2"); production fp8xfp4 buffers
                    # default to v2, so the double must launch on v2 for the gate to match.
                    if tag in ("b200_ep4_fp8xfp4", "b300_ep4_fp8xfp4"):
                        buf.kernel_base = "v2"
                    with install(all_reduce=lambda v, op=None, group=None: None):
                        got = selector.select(buf, 64, mma, site=model_name)
                    import importlib
                    hwm_mod = importlib.import_module("_weave_mega_test_pkg.hwmodel")
                    kb = getattr(buf, "kernel_base", "v1")
                    expected_src = "hwmodel" if hwm_mod.default_preferred(hw.hw_id, mma, kernel_base=kb) else "costmodel"
                    self.assertEqual(
                        got.source, expected_src,
                        f"{tag} / {model_name} ({hw.hw_id}) fell back to {got.source!r} "
                        f"(expected bundled {expected_src} profile)",
                    )
                    self.assertIsNotNone(got.variant, f"{tag} / {model_name} missing variant")
                    self.assertIsNotNone(got.profile_path, f"{tag} / {model_name} missing profile_path")
                    self.assertTrue(Path(got.profile_path).is_file(), got.profile_path)

    def test_b300_bf16_bundled_profiles_discovered(self):
        hw_b300 = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, 4)
        with tempfile.TemporaryDirectory() as empty_user_dir:
            startup = cfgmod.StartupEnv(costmodel_dir=empty_user_dir, costmodel_lag=0)
            selector = sel.RuntimeSelector(startup_env=startup, hw_querier=lambda ep, dev=None: hw_b300)
            for model_name in ("qwen3.8-2.4t", "minimax-m3"):
                E, K, H, I = fp.MODEL_PRESETS[model_name]
                buf = FakeBuffer(_skewed_topk(64, E, K), E, hw_b300.ep, 0,
                                 hidden=H, intermediate_hidden=I)
                with install(all_reduce=lambda v, op=None, group=None: None):
                    got = selector.select(buf, 64, "bf16", site=model_name)
                self.assertEqual(got.source, "costmodel", f"b300 bf16 / {model_name}: {got.source}")
                self.assertIsNotNone(got.variant)
                self.assertTrue(Path(got.profile_path).is_file(), got.profile_path)

    def test_missing_profile_emits_clear_actionable_warning(self):
        with tempfile.TemporaryDirectory() as empty_user_dir:
            startup = cfgmod.StartupEnv(costmodel_dir=empty_user_dir, costmodel_lag=0)
            uncalibrated = fp.HardwareFingerprint(10, 0, "NVIDIA B200", 148, 233472, 126 * 2 ** 20, 16)
            selector = sel.RuntimeSelector(startup_env=startup, hw_querier=lambda ep, dev=None: uncalibrated)
            buf = FakeBuffer(_skewed_topk(32, 256, 8), 256, 16, 0, hidden=2048, intermediate_hidden=512)
            sel._WARNED.clear()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with install(all_reduce=lambda v, op=None, group=None: None):
                    got = selector.select(buf, 32, "fp8xfp4")
            self.assertEqual(got.source, "compiled_default")
            msgs = [str(w.message) for w in caught]
            self.assertTrue(
                any(uncalibrated.hw_id in m and "costmodel_calibrate" in m for m in msgs),
                f"expected actionable missing-profile warning with hw_id and calibration hint, got {msgs}",
            )


if __name__ == "__main__":
    unittest.main()
