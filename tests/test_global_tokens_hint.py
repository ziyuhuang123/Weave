"""CPU-only contracts for the num_global_tokens hint (supervisor 2026-12-03 07:55 notice).

Without the hint, periodic selection keeps the sampled step's token scale until the
next extract (up to RECOMPUTE_N=16 steps); with it, the sample is rescaled to the
current step immediately. Multi-rank cost-model selection warns once when the local
token count drifts >20% from the sampled step and no hint was passed. tokens_uniform=True
derives the hint as local x world under the caller's uniformity guarantee.
"""
from __future__ import annotations

import sys
import tempfile
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from weave_test_doubles import (FakeBuffer, fill_group_sum, global_routing_vec,  # noqa: E402
                                install, load_mega)

M = load_mega()
cm, cfgmod, fp, feat, sel, per = (M["costmodel"], M["config"], M["fingerprint"],
                                  M["features"], M["selector"], M["periodic"])

E, K, H, I, SHARED, MMA = 8, 2, 64, 32, 0, "fp8xfp4"
B300 = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, 4)


def make_profile(hw=B300, ep=4):
    variants = [
        cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "64:16:128"},
                   64, t0_us=4.0, tau_us=10.0, gamma_us=0.05),
        cm.Variant("bm96", {"WEAVE_GEMM1_CONFIG": "96:16", "WEAVE_GEMM2_CONFIG": "96:8"},
                   96, t0_us=4.0, tau_us=12.0, gamma_us=0.05),
    ]
    return cm.OpProfile(
        hw.hw_id,
        {"E": E, "K": K, "H": H, "I": I, "shared": SHARED, "mma_type": MMA, "ep": ep},
        {}, variants)


def write_profile(tmpdir, profile):
    path = Path(tmpdir) / "op.json"
    cm.save_json(profile.to_dict(), path)
    return path


def make_selector(profile_path=None, lag=1, hw=B300):
    env = cfgmod.capture_startup_env({})
    env = cfgmod.StartupEnv(
        manual_keys=env.manual_keys, manual_config=env.manual_config,
        costmodel_enabled=True,
        costmodel_file=None if profile_path is None else str(profile_path),
        costmodel_dir=None, costmodel_lag=lag, costmodel_sync=False)
    return sel.RuntimeSelector(startup_env=env, hw_querier=lambda ep, device=None: hw)


def skewed_topk(tokens, e=E, k=K, hot=2):
    return [[j % hot for j in range(k)] for _ in range(tokens)]


class MissingHintTests(unittest.TestCase):
    def setUp(self):
        per._HINT_WARNED = False

    def _drive(self, s, buf, local, total, hint):
        with install(all_reduce=lambda v, op=None, group=None: fill_group_sum(
                v, global_routing_vec(feat, [buf] * 4, [local] * 4), 4, E + 8)):
            got = s.select(buf, local, MMA, site=0,
                           num_global_tokens=total if hint else None, defer_sample=True)
            s.record_sample(buf, local, site=0)
        return got

    def test_mid_period_change_rescales_with_hint_and_stays_stale_without(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = make_selector(write_profile(tmp, make_profile()))
            buf = FakeBuffer(skewed_topk(128), E, 4, 0)
            # Sample at global 512 and let CONSUME_LAG elapse so the sample is in use.
            base = None
            for _ in range(per.CONSUME_LAG + 2):
                base = self._drive(s, buf, 128, 512, hint=True)
            self.assertEqual(base.source, "costmodel")
            # Mid-period jump to global 16384 (local 4096): far from the next extract.
            buf.set_topk(skewed_topk(4096))
            with_hint = self._drive(s, buf, 4096, 16384, hint=True)
            self.assertEqual(with_hint.source, "costmodel")
            self.assertGreater(with_hint.predicted_us, 2.0 * base.predicted_us)
            without_hint = self._drive(s, buf, 4096, 16384, hint=False)
            self.assertEqual((without_hint.variant, without_hint.predicted_us),
                             (base.variant, base.predicted_us))

    def test_drift_warning_fires_once_only_multi_rank_without_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = make_selector(write_profile(tmp, make_profile()))
            buf = FakeBuffer(skewed_topk(128), E, 4, 0)
            for _ in range(per.CONSUME_LAG + 2):
                self._drive(s, buf, 128, 512, hint=True)
            buf.set_topk(skewed_topk(4096))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                for _ in range(5):
                    self._drive(s, buf, 4096, 16384, hint=False)
            msgs = [str(w.message) for w in caught
                    if "num_global_tokens" in str(w.message)]
            self.assertEqual(len(msgs), 1, msgs)
            self.assertIn("16", msgs[0])
            # With the hint the same drift produces no warning.
            per._HINT_WARNED = False
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self._drive(s, buf, 4096, 16384, hint=True)
            self.assertFalse([w for w in caught if "num_global_tokens" in str(w.message)])

    def test_no_warning_within_20pct_or_single_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = make_selector(write_profile(tmp, make_profile()))
            buf = FakeBuffer(skewed_topk(128), E, 4, 0)
            for _ in range(per.CONSUME_LAG + 2):
                self._drive(s, buf, 128, 512, hint=True)
            buf.set_topk(skewed_topk(150))  # +17% <= 20%
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self._drive(s, buf, 150, 600, hint=False)
            self.assertFalse([w for w in caught if "num_global_tokens" in str(w.message)])
            # Single rank: no cross-rank inconsistency is possible, never warn.
            per._HINT_WARNED = False
            hw1 = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, 1)
            s1 = make_selector(write_profile(tmp, make_profile(hw=hw1, ep=1)), hw=hw1)
            buf1 = FakeBuffer(skewed_topk(128), E, 1, 0)
            with install(all_reduce=lambda v, op=None, group=None: v.copy_(
                    global_routing_vec(feat, [buf1], [128])[:len(v.data)])):
                for _ in range(per.CONSUME_LAG + 2):
                    g = s1.select(buf1, 128, MMA, site=0, defer_sample=True)
                    s1.record_sample(buf1, 128, site=0)
                self.assertEqual(g.source, "costmodel")
                buf1.set_topk(skewed_topk(4096))
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    s1.select(buf1, 4096, MMA, site=0, defer_sample=True)
                    s1.record_sample(buf1, 4096, site=0)
            self.assertFalse([w for w in caught if "num_global_tokens" in str(w.message)])


class TokensUniformTests(unittest.TestCase):
    def _entry(self, local_tokens, **kw):
        import weave_moe.mega as mega
        seen = {}
        buf = FakeBuffer(skewed_topk(local_tokens), E, 4, 0, hidden=H, intermediate_hidden=I)
        buf.mma_type = "fp8xfp4"
        y = types.SimpleNamespace(shape=(local_tokens, H), device="cpu")

        def _capture(sym_buffer, num_tokens, mma_type, **kwargs):
            seen.update(kwargs)
            return sel.Selection(config=cfgmod.COMPILED_DEFAULT_CONFIG, source="compiled_default")

        with mock.patch.object(mega, "SymmBuffer", FakeBuffer), \
             mock.patch.object(mega._selector, "select_launch_config", side_effect=_capture), \
             mock.patch.object(mega._precision, "current_gpu_arch", lambda *_a, **_kw: None), \
             mock.patch.object(mega, "_weave_dispatch", side_effect=lambda *a, **k: y):
            mega.weave_mega_moe(y, "L1", "L2", buf, mma_type="fp8xfp4", site=0, **kw)
        return seen

    def test_tokens_uniform_derives_local_times_world(self):
        seen = self._entry(512, tokens_uniform=True)
        self.assertEqual(seen["num_global_tokens"], 512 * 4)

    def test_explicit_hint_wins_over_tokens_uniform(self):
        seen = self._entry(512, tokens_uniform=True, num_global_tokens=1234)
        self.assertEqual(seen["num_global_tokens"], 1234)

    def test_default_is_no_hint(self):
        seen = self._entry(512)
        self.assertIsNone(seen["num_global_tokens"])
        seen = self._entry(512, tokens_uniform=False)
        self.assertIsNone(seen["num_global_tokens"])


if __name__ == "__main__":
    raise SystemExit(unittest.main())
