"""CPU-only contract tests for the rewritten Weave runtime selection stack.

Covers ``weave_moe/mega/{config,fingerprint,features,selector}.py``.  No torch, no
CUDA, no ``_C``: the doubles in ``weave_test_doubles.py`` stand in for tensors and
for ``torch.distributed``.  Run with ``pytest tests/test_runtime_selector.py``.

Every test here maps to a numbered defect in GOAL_RUNTIME.md; the mapping is
recorded in the test name so a regression points straight at the defect.
"""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _runtime_selector_helpers import (  # noqa: E402
    B300, ControllableEvent, E, FakeBuffer, K, cfgmod, cm, feat, fp, global_routing_vec, install,
    reference_features, sel, uniform_topk,
)


class ConfigTests(unittest.TestCase):
    def test_d08_config_is_immutable_and_never_touches_environ(self):
        import os
        c = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})
        with self.assertRaises(Exception):
            c.gemm1_config = "96"
        self.assertEqual(c.cache_key(), "WEAVE_GEMM1_CONFIG=64:16:128")
        self.assertEqual(cfgmod.WeaveConfig.from_env(c.to_env_dict()), c)
        self.assertEqual(hash(c), hash(cfgmod.WeaveConfig.from_env(c.to_env_dict())))
        # #07: importing the runtime must not monkeypatch os.environ's class.
        self.assertEqual(type(os.environ).__setitem__.__qualname__, "_Environ.__setitem__")
        self.assertEqual(type(os.environ).__delitem__.__qualname__, "_Environ.__delitem__")
        self.assertFalse(hasattr(sel, "scoped_env"))
        self.assertFalse(hasattr(cfgmod, "scoped_env"))

    def test_d10_only_public_injectable_knobs_accepted_from_profiles(self):
        for bad in ("WEAVE_COSTMODEL", "WEAVE_AUTOTUNE", "DG_JIT_DEBUG", "WEAVE_ADAPT_BM"):
            with self.assertRaises(ValueError):
                cfgmod.WeaveConfig.from_env({bad: "1"})
        self.assertEqual(len(cfgmod.INJECTABLE_KNOBS), 13)
        self.assertEqual(len(cfgmod.PUBLIC_KNOBS), 14)

    def test_warp_split_alias_does_not_expand_public_schema(self):
        for value in ("auto", "0", "0-8", "4-4", "8-0"):
            cfg = cfgmod.WeaveConfig.from_env({"WEAVE_WARP_SPLIT": value})
            self.assertEqual(cfg.to_env_dict(), {"WEAVE_WARP_SPLIT": value})
            self.assertEqual(cfgmod.WeaveConfig.from_env(cfg.to_env_dict()), cfg)
            self.assertIsNone(cfgmod.static_legal({"WEAVE_WARP_SPLIT": value}, "blackwell"))
        startup = cfgmod.capture_startup_env({"WEAVE_WARP_SPLIT": "4-4"})
        self.assertEqual(startup.manual_keys, ("WEAVE_WARP_SPLIT",))
        self.assertEqual(startup.manual_config.to_env_dict(), {"WEAVE_WARP_SPLIT": "4-4"})
        self.assertEqual(len(cfgmod.INJECTABLE_KNOBS), 13)
        self.assertEqual(len(cfgmod.PUBLIC_KNOBS), 14)
        with self.assertRaises(ValueError):
            cfgmod.WeaveConfig.from_env({"WEAVE_WARP_SPLIT": "2-6"})
        with self.assertRaises(ValueError):
            cfgmod.normalize_env({"WEAVE_WARP_SPLIT": "4-4"})

    def test_startup_env_snapshot_is_taken_once(self):
        env = cfgmod.capture_startup_env({
            "WEAVE_GEMM1_CONFIG": "96:16", "WEAVE_COSTMODEL": "0",
            "WEAVE_COSTMODEL_LAG": "3", "WEAVE_REPO_ROOT": "/tmp/x",
            "WEAVE_PRECISION_MODE": "2",
        })
        self.assertEqual(env.manual_keys, ("WEAVE_GEMM1_CONFIG",))
        self.assertEqual(env.manual_config.gemm1_config, "96:16")
        self.assertFalse(env.costmodel_enabled)
        self.assertEqual(env.effective_lag, 3)
        with self.assertRaises(ValueError):
            cfgmod.capture_startup_env({"WEAVE_COSTMODEL_LAG": "-2x"})
        # Non-tuning control variables never trigger manual mode.
        self.assertEqual(cfgmod.capture_startup_env({"WEAVE_COSTMODEL_DIR": "/x"}).manual_keys, ())

    def test_static_legal_mirrors_host_asserts(self):
        row = cfgmod.act_row_bytes(3072, "fp8xfp4")
        self.assertEqual(row, 3072)
        self.assertIsNone(cfgmod.static_legal({"WEAVE_REG_PULL_BYTES": "1024"}, "blackwell",
                                              ep=4, row_bytes=row))
        self.assertIsNotNone(cfgmod.static_legal({"WEAVE_REG_PULL_BYTES": "2048"}, "blackwell",
                                                 ep=4, row_bytes=row))
        self.assertIsNotNone(cfgmod.static_legal({"WEAVE_REG_PULL_BYTES": "8192"}, "blackwell", ep=4))
        self.assertIsNone(cfgmod.static_legal({"WEAVE_REG_PULL_BYTES": "8192"}, "cdna3", ep=16))
        self.assertIsNotNone(cfgmod.static_legal(
            {"WEAVE_SCATTER_STAGING": "smem", "WEAVE_SCATTER_OWNER": "epilogue_only"}, "blackwell"))


class FingerprintTests(unittest.TestCase):
    def test_d07_public_device_names_only(self):
        for raw, cc, nsm, want in (
            ("INTERNAL-SAMPLE-XYZ", (10, 3), 148, "NVIDIA B300"),
            ("INTERNAL-SAMPLE-XYZ", (9, 0), 78, "NVIDIA H20"),
            ("NVIDIA B300", (10, 3), 148, "NVIDIA B300"),
            ("NVIDIA H20", (9, 0), 78, "NVIDIA H20"),
        ):
            got = fp.normalize_device_name(raw, cc[0], cc[1], nsm)
            self.assertEqual(got, want)
        self.assertEqual(fp.normalize_device_name("some-sku", 0, 0, 80, "gfx942:sramecc+:xnack-"),
                         "AMD Instinct MI308X")
        hw = fp.HardwareFingerprint(10, 3, "INTERNAL-SAMPLE-XYZ", 148, 0, 0, 4)
        self.assertNotIn("internal", hw.hw_id.lower())
        self.assertTrue(hw.hw_id.startswith("sm103_nvidia_b300_148sm_ep4"))

    def test_d07_public_device_names_on_every_family(self):
        # SM90 / SM10x were already canonicalized; other compute capabilities and
        # non-gfx94 GCN archs used to pass the raw driver string straight into hw_id.
        for raw, cc, nsm, gcn, want in (
            ("INTERNAL-SAMPLE-XYZ", (12, 0), 170, "", "NVIDIA SM120"),
            ("INTERNAL-SAMPLE-XYZ", (8, 0), 108, "", "NVIDIA SM80"),
            ("INTERNAL-SAMPLE-XYZ", (8, 9), 142, "", "NVIDIA SM89"),
            ("INTERNAL-SAMPLE-XYZ", (0, 0), 0, "", "GPU"),
            ("INTERNAL-SAMPLE-XYZ", (9, 4), 80, "gfx1100", "AMD GFX1100"),
            ("NVIDIA A100-SXM4-80GB", (8, 0), 108, "", "NVIDIA A100-SXM4-80GB"),
            ("NVIDIA GeForce RTX 5090", (12, 0), 170, "", "NVIDIA GeForce RTX 5090"),
        ):
            got = fp.normalize_device_name(raw, cc[0], cc[1], nsm, gcn)
            self.assertEqual(got, want)
            self.assertNotIn("internal", got.lower())
        hw = fp.HardwareFingerprint(12, 0, "INTERNAL-SAMPLE-XYZ", 170, 0, 0, 1)
        self.assertNotIn("internal", hw.hw_id.lower())
        self.assertEqual(hw.hw_id, "sm120_nvidia_sm120_170sm_ep1")

    def test_model_presets_cover_the_ledger(self):
        ledger = {
            "qwen3.8-2.4t": (512, 10, 8192, 2048),
            "qwen3.5-397b": (512, 10, 4096, 1024),
            "qwen3.5-122b": (256, 8, 3072, 1024),
            "qwen3.5-35b": (256, 8, 2048, 512),
            "minimax-m3": (128, 4, 6144, 3072),
            "dskv4-flash": (256, 6, 4096, 2048),
        }
        for name, dims in ledger.items():
            self.assertEqual(fp.resolve_model_preset(name), dims)

    def test_sm_fraction_alignment(self):
        self.assertEqual(fp.sm_fraction(0.5, B300), 74)
        self.assertEqual(fp.sm_fraction(0.0, B300), 2)
        self.assertEqual(fp.sm_fraction(2.0, B300), 148)

    def test_sm_fraction_has_one_implementation(self):
        from weave_moe.mega import config as cfgmod

        class _HW:
            def __init__(self, nsm, align):
                self.num_sms, self.sm_align = nsm, align

        # The two used to disagree here (config 120, fingerprint 116) at a fraction
        # costmodel_calibrate actually requests.
        self.assertEqual(fp.sm_fraction(0.8, _HW(148, 4)), cfgmod.sm_fraction(0.8, _HW(148, 4)))
        for nsm in (60, 78, 80, 108, 114, 132, 144, 148, 152, 160, 192):
            for align in (1, 2, 4, 8):
                hw = _HW(nsm, align)
                for i in range(0, 201, 5):
                    frac = i / 100.0
                    self.assertEqual(fp.sm_fraction(frac, hw), cfgmod.sm_fraction(frac, hw),
                                     (nsm, align, frac))


class FeatureTests(unittest.TestCase):
    def test_d02_fixed_resources_independent_of_token_counts(self):
        buf = FakeBuffer(uniform_topk(64), E, 1, 0)
        with install():
            tracker = feat.FixedLagFeatureTracker(buf, lag=1)
            n_slots = tracker.num_slots
            for step in range(200):
                tokens = (step * 7) % 129
                buf.set_topk(uniform_topk(tokens))
                tracker.step(buf, tokens, (64, 96))
            self.assertEqual(tracker.num_slots, n_slots)
            self.assertEqual(n_slots, 2)
            self.assertEqual(tracker.step_count, 200)
        self.assertFalse(hasattr(feat, "_get_routing_features_graph"))

    def test_d01_fixed_lag_waits_instead_of_taking_latest(self):
        buf = FakeBuffer(uniform_topk(32), E, 1, 0)
        events = []

        def slow_event(torch_mod, is_cuda):
            ev = ControllableEvent(complete_after_queries=3)
            events.append(ev)
            return ev

        real = feat._make_event
        feat._make_event = slow_event
        try:
            with install():
                tracker = feat.FixedLagFeatureTracker(buf, lag=1)
                rows0, age0 = tracker.step(buf, 32, (64, 96))
                self.assertIsNone(rows0)
                self.assertIsNone(age0)
                rows1, age1 = tracker.step(buf, 32, (64, 96))
                self.assertEqual(age1, 1)
                self.assertIsNotNone(rows1)
                # The lag-1 slot event was incomplete -> the tracker synchronised on it.
                self.assertGreaterEqual(sum(e.syncs for e in events), 1)
        finally:
            feat._make_event = real

    def test_d04_zero_tokens_and_unequal_tokens_still_reduce(self):
        bufs = [FakeBuffer(uniform_topk(0), E, 4, r) for r in range(4)]
        counts = [0, 5, 0, 9]
        for r, n in enumerate(counts):
            bufs[r].set_topk(uniform_topk(n))
        calls = []
        glob = global_routing_vec(feat, bufs, counts)

        def reduce(vec, op=None, group=None):
            calls.append(group.rank())
            vec.copy_(glob)

        with install(all_reduce=reduce):
            trackers = [feat.FixedLagFeatureTracker(b, lag=1) for b in bufs]
            for r, b in enumerate(bufs):
                trackers[r].step(b, counts[r], (64, 96))
            rows = [trackers[r].step(bufs[r], counts[r], (64, 96))[0] for r in range(4)]
        self.assertEqual(calls, [0, 1, 2, 3, 0, 1, 2, 3])
        self.assertTrue(all(r == rows[0] for r in rows))
        self.assertEqual(sum(row[1] for row in rows[0]), sum(counts) * K)

    def test_features_match_reference_cpu_implementation(self):
        rng = random.Random(20261202)
        for world in (1, 2, 4):
            for _ in range(25):
                tokens = [rng.randint(0, 40) for _ in range(world)]
                tables = [[[(t * K + j + rng.randrange(E)) % E for j in range(K)]
                           for t in range(n)] for n in tokens]
                bufs = [FakeBuffer(tables[r] or [[0] * K], E, world, r) for r in range(world)]
                for r in range(world):
                    bufs[r].set_topk(tables[r] if tokens[r] else [[0] * K])
                glob = global_routing_vec(feat, bufs, tokens)
                rows = feat.reduce_routing_vec(glob, E, world, (32, 64))
                dicts = feat.rows_to_feature_dicts(rows, (32, 64))
                ref = reference_features(tables, E, world, (32, 64))
                self.assertEqual(dicts, ref, (world, tokens))
                epr = E // world
                hists = [glob[j * epr:(j + 1) * epr] for j in range(world)]
                with_hist = feat.rows_to_feature_dicts(rows, (32, 64), rank_hists=hists)
                if len(set(tokens)) == 1:
                    flat = [row for t in tables for row in t]
                    self.assertEqual(with_hist, cm.features_from_topk(flat, E, world, (32, 64)))

    def test_reduce_matches_python_reference(self):
        rng = random.Random(7)
        for world in (1, 2, 4, 8):
            vec = [rng.randrange(0, 300) for _ in range(E * 2)]
            vec += [rng.randrange(0, 50) for _ in range(2 * world)]
            bms = (16, 64, 96)
            got = feat.reduce_routing_vec(vec, E * 2, world, bms)
            hists = cm.rank_histograms_from_global(vec[:E * 2], world)
            ref = cm.features_from_hists(hists, bms)
            for j in range(world):
                ref[j]["r_in"] = vec[E * 2 + j]
                ref[j]["u_in"] = vec[E * 2 + world + j]
            self.assertEqual(feat.rows_to_feature_dicts(got, bms, rank_hists=hists), ref)


if __name__ == "__main__":
    unittest.main()
