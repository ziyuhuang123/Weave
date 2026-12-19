"""CPU-only contract tests for the rewritten Weave runtime selection stack.

Covers ``weave_moe/mega/{config,fingerprint,features,selector}.py``.  No torch, no
CUDA, no ``_C``: the doubles in ``weave_test_doubles.py`` stand in for tensors and
for ``torch.distributed``.  Run with ``pytest tests/test_runtime_selector.py``.

Every test here maps to a numbered defect in GOAL_RUNTIME.md; the mapping is
recorded in the test name so a regression points straight at the defect.
"""
from __future__ import annotations

import gc
import inspect
import json
import random
import sys
import tempfile
import types
import unittest
import warnings
import weakref
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from weave_test_doubles import (  # noqa: E402
    ControllableEvent, FakeBuffer, FakeGroup, FakeVec, MEGA_DIR,
    fill_group_sum, global_routing_vec, install, load_mega,
)

M = load_mega()
cm, cfgmod, fp, feat, sel = (M["costmodel"], M["config"], M["fingerprint"],
                             M["features"], M["selector"])

E, K, H, I, SHARED, MMA = 8, 2, 64, 32, 0, "fp8xfp4"
B300 = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, 4)


def make_profile(hw=B300, ep=4):
    """Two variants whose winner flips with the routing concentration."""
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


def make_selector(profile_path=None, enabled=True, lag=1, manual=None, hw=B300):
    env = cfgmod.capture_startup_env({} if manual is None else manual)
    env = cfgmod.StartupEnv(
        manual_keys=env.manual_keys, manual_config=env.manual_config,
        costmodel_enabled=enabled,
        costmodel_file=None if profile_path is None else str(profile_path),
        costmodel_dir=None, costmodel_lag=lag, costmodel_sync=False)
    return sel.RuntimeSelector(startup_env=env, hw_querier=lambda ep, device=None: hw)


def uniform_topk(tokens, e=E, k=K):
    return [[(t * k + j) % e for j in range(k)] for t in range(tokens)]


def skewed_topk(tokens, e=E, k=K, hot=2):
    return [[j % hot for j in range(k)] for _ in range(tokens)]


def reference_features(tables, num_experts, world, bms):
    """Independent per-rank reference: ``tables[r]`` is rank r's own (S_r, K) routing.

    Unlike ``costmodel.features_from_topk`` this does not assume equal token counts.
    """
    epr = num_experts // world
    hist = [0] * num_experts
    r_in = [0] * world
    u_in = [0] * world
    for src, table in enumerate(tables):
        for row in table:
            hit = set()
            for x in row:
                x = int(x)
                if x < 0 or x >= num_experts:
                    continue
                hist[x] += 1
                d = x // epr
                if d != src:
                    r_in[d] += 1
                    hit.add(d)
            for d in hit:
                u_in[d] += 1
    out = []
    for j in range(world):
        h = hist[j * epr:(j + 1) * epr]
        experts = sum(1 for m in h if m > 0)
        rows = sum(h)
        hot = max(h) if h else 0
        plan = [cm.greedy_plan_counts(m) for m in h]
        tiers = [0, 0, 0, 0, 0]
        firsts = [0, 0, 0, 0, 0]
        for c in plan:
            n256, n128, n64, n32, n16 = c
            tiers[0] += n16; tiers[1] += n32; tiers[2] += n64
            tiers[3] += n128; tiers[4] += n256
            if n256 > 0: firsts[4] += 1
            elif n128 > 0: firsts[3] += 1
            elif n64 > 0: firsts[2] += 1
            elif n32 > 0: firsts[1] += 1
            elif n16 > 0: firsts[0] += 1
        out.append({
            "experts": experts,
            "rows": rows,
            "k_tiles": {bm: sum((m + bm - 1) // bm for m in h if m > 0) for bm in bms},
            "r_in": r_in[j], "u_in": u_in[j],
            "hot_rows": hot,
            "flat_rows": (rows * rows) // max(1, experts * hot),
            "plan_pad": sum(256 * c[0] + 128 * c[1] + 64 * c[2] + 32 * c[3] + 16 * c[4] for c in plan),
            "plan_tiles": sum(sum(c) for c in plan),
            "tiers": tiers,
            "firsts": firsts,
        })
    mean_rows = sum(d["rows"] for d in out) / max(1, len(out))
    for d in out:
        d["mean_rows"] = mean_rows
    return out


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
        ledger = json.loads((MEGA_DIR.parents[1] / "results" /
                             "bound_utilization_90cells_3hw.json").read_text(encoding="utf-8"))
        seen = {c["model"]: (int(c["E"]), int(c["K"]), int(c["H"]), int(c["I"]))
                for c in ledger["cells"]}
        self.assertEqual(len(seen), 6)
        for name, dims in seen.items():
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
                if len(set(tokens)) == 1:
                    flat = [row for t in tables for row in t]
                    ref_topk = [{k: v for k, v in d.items() if k != "hist"}
                                for d in cm.features_from_topk(flat, E, world, (32, 64))]
                    self.assertEqual(dicts, ref_topk)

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
                ref[j].pop("hist", None)
                ref[j]["r_in"] = vec[E * 2 + j]
                ref[j]["u_in"] = vec[E * 2 + world + j]
            self.assertEqual(feat.rows_to_feature_dicts(got, bms), ref)


class SelectorTests(unittest.TestCase):
    def test_d10_costmodel_only_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            with install(all_reduce=lambda v, op=None, group=None: None):
                first = s.select(buf, 64, MMA)
                self.assertEqual(first.source, "compiled_default")  # step 0 has no lag-1 features
                second = s.select(buf, 64, MMA)
            self.assertEqual(second.source, "costmodel")
            self.assertIn(second.variant, ("bm64", "bm96"))
            self.assertEqual(second.features_age, M["periodic"].RECOMPUTE_N)
            self.assertIsInstance(second.config, cfgmod.WeaveConfig)
        for legacy in ("Calibrator", "apply_rules", "select_bucket", "cold_start_env", "precompile"):
            self.assertFalse(hasattr(sel, legacy))
        self.assertFalse((MEGA_DIR / "autotune.py").exists())

    def test_d03_two_sites_on_one_buffer_do_not_cross_contaminate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            buf = FakeBuffer(uniform_topk(64), E, 1, 0)
            plans = {0: uniform_topk(64), 1: skewed_topk(4096)}
            got = {0: [], 1: []}
            with install():
                for _ in range(6):
                    for site, table in plans.items():
                        buf.set_topk(table)
                        got[site].append(s.select(buf, len(table), MMA, site=site).variant)
            self.assertEqual(got[0][1:], ["bm64"] * 5, got)
            self.assertEqual(got[1][1:], ["bm96"] * 5, got)
            # Isolation, not bias: on a fresh selector (no pin/cache history), identical
            # routing on both sites must give the same variant.
            s2 = make_selector(path)
            buf2 = FakeBuffer(uniform_topk(64), E, 1, 0)
            with install():
                for _ in range(2):
                    for site in (0, 1):
                        buf2.set_topk(uniform_topk(64))
                        s2.select(buf2, 64, MMA, site=site)
                a = s2.select(buf2, 64, MMA, site=0).variant
                b = s2.select(buf2, 64, MMA, site=1).variant
            self.assertEqual(a, b)

    def test_d09_state_is_weakly_keyed_not_id_keyed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            with install(all_reduce=lambda v, op=None, group=None: None):
                s.select(buf, 64, MMA)
                s.select(buf, 64, MMA)
                self.assertEqual(len(s._buffer_sites), 1)
            ref = weakref.ref(buf)
            del buf
            gc.collect()
            self.assertIsNone(ref())
            self.assertEqual(len(s._buffer_sites), 0)
            self.assertNotIn("id(sym_buffer)", inspect.getsource(sel.RuntimeSelector))

    def test_d05_no_decision_depends_on_tensor_version_or_local_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            bufs = [FakeBuffer(uniform_topk(64), E, 4, r) for r in range(4)]
            glob = global_routing_vec(feat, bufs, [64] * 4)
            outs = []
            with install(all_reduce=lambda v, op=None, group=None: v.copy_(glob)):
                for r in range(4):
                    s.select(bufs[r], 64, MMA)
                    outs.append(s.select(bufs[r], 64, MMA))
            self.assertEqual(len({o.variant for o in outs}), 1)
            # Different local token counts, identical all-reduced features -> identical choice.
            s2 = make_selector(path)
            counts = [10, 64, 0, 30]
            for r, n in enumerate(counts):
                bufs[r].set_topk(uniform_topk(n) if n else [[0] * K])
            glob2 = global_routing_vec(feat, bufs, counts)
            outs2 = []
            with install(all_reduce=lambda v, op=None, group=None: v.copy_(glob2)):
                for r in range(4):
                    s2.select(bufs[r], counts[r], MMA)
                    outs2.append(s2.select(bufs[r], counts[r], MMA))
            self.assertEqual(len({o.config for o in outs2}), 1)
            src = inspect.getsource(sel.RuntimeSelector)
            self.assertNotIn("_version", src)
            self.assertNotIn("s_global", src)

    def test_explicit_config_and_manual_and_disabled_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            explicit = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "32:16:128"})
            s = make_selector(path)
            got = s.select(buf, 64, MMA, config=explicit)
            self.assertEqual((got.source, got.config), ("explicit", explicit))
            m = make_selector(path, manual={"WEAVE_GEMM1_CONFIG": "96:16"})
            d = make_selector(path, enabled=False)
            with install(all_reduce=lambda v, op=None, group=None: None):
                self.assertEqual(m.select(buf, 64, MMA).source, "manual")
                self.assertEqual(d.select(buf, 64, MMA).source, "disabled")
                self.assertTrue(d.select(buf, 64, MMA).config.is_empty())

    def test_tool_env_vars_never_disable_costmodel(self):
        # Tool/build WEAVE_* vars (e.g. WEAVE_NVCC, WEAVE_JIT_CACHE_DIR) must not trigger manual mode.
        snap = cfgmod.capture_startup_env({
            "WEAVE_NVCC": "/usr/local/cuda/bin/nvcc",
            "WEAVE_JIT_CACHE_DIR": "/tmp/cache",
            "WEAVE_SOME_FUTURE_TOOL_FLAG": "1",
        })
        self.assertEqual(snap.manual_keys, ())
        self.assertTrue(snap.manual_config.is_empty())
        # Public tuning knobs DO trigger manual mode.
        snap2 = cfgmod.capture_startup_env({"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_NVCC": "nvcc"})
        self.assertEqual(snap2.manual_keys, ("WEAVE_GEMM1_CONFIG",))

    def test_first_call_capture_on_unwarmed_multirank_buffer_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            real = sel._is_stream_capturing
            sel._is_stream_capturing = lambda b: True
            try:
                with self.assertRaises(RuntimeError) as ctx:
                    s.select(buf, 64, MMA, site=0)
                self.assertIn("warmup", str(ctx.exception).lower())
                # Explicit pin() makes capture safe even before eager warmup.
                pinned = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})
                s.pin(buf, pinned, site=0)
                got = s.select(buf, 64, MMA, site=0)
                self.assertEqual((got.source, got.config), ("graph_pinned", pinned))
            finally:
                sel._is_stream_capturing = real

    def test_graph_capture_uses_pinned_config_and_runs_no_collective(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            calls = []
            with install(all_reduce=lambda v, op=None, group=None: calls.append(1)):
                s.select(buf, 64, MMA, site=3)
                pinned = s.select(buf, 64, MMA, site=3)
            self.assertEqual(pinned.source, "costmodel")
            real = sel._is_stream_capturing
            sel._is_stream_capturing = lambda b: True
            try:
                with install(all_reduce=lambda v, op=None, group=None: calls.append(1)):
                    during = s.select(buf, 64, MMA, site=3)
                    fresh = s.select(buf, 999, MMA, site=77)
            finally:
                sel._is_stream_capturing = real
            self.assertEqual(during.source, "graph_pinned")
            self.assertEqual(during.config, pinned.config)
            self.assertEqual(fresh.source, "compiled_default")
            # Only the step-1 batched flush issues a collective; step 0 extracts
            # locally and graph capture runs none.
            self.assertEqual(len(calls), 1)

    def test_mismatched_or_broken_profile_falls_back_to_compiled_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            wrong = make_profile(hw=fp.HardwareFingerprint(10, 0, "NVIDIA B200", 148, 0, 0, 4))
            path = write_profile(tmp, wrong)
            s = make_selector(path)
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            with install(all_reduce=lambda v, op=None, group=None: None):
                self.assertEqual(s.select(buf, 64, MMA).source, "compiled_default")
            Path(path).write_text("{not json", encoding="utf-8")
            s2 = make_selector(path)
            with install(all_reduce=lambda v, op=None, group=None: None):
                self.assertEqual(s2.select(buf, 64, MMA).source, "compiled_default")
            s3 = make_selector(None)
            with install(all_reduce=lambda v, op=None, group=None: None):
                self.assertEqual(s3.select(buf, 64, MMA).source, "compiled_default")
            empty_dir = Path(tmp) / "empty"
            empty_dir.mkdir()
            empty = cm.OpProfile(
                B300.hw_id,
                {"E": E, "K": K, "H": H, "I": I, "shared": SHARED, "mma_type": MMA, "ep": 4},
                {}, [])
            s4 = make_selector(write_profile(empty_dir, empty))
            with install(all_reduce=lambda v, op=None, group=None: None):
                self.assertEqual(s4.select(buf, 64, MMA).source, "compiled_default")

    def test_profile_kernel_base_must_match_the_buffer(self):
        """Timings measured on one kernel base must not steer another one."""
        noop = lambda v, op=None, group=None: None

        def buf_with(base=None, upstream=False):
            b = FakeBuffer(uniform_topk(64), E, 4, 0)
            if base is not None:
                b.kernel_base = base
            if upstream:
                b.upstream_v2_base = True
            return b

        def tagged(kb):
            p = make_profile()
            if kb is not None:
                p.model["kernel_base"] = kb
            return p

        def sources(profile, buf):
            with tempfile.TemporaryDirectory() as tmp:
                s = make_selector(write_profile(tmp, profile))
                with install(all_reduce=noop):
                    return [s.select(buf, 64, MMA).source for _ in range(3)]

        def mismatch(profile, buf, base):
            """A rejected per-model profile must never steer this buffer.

            Since the hardware-model fallback exists, "no plan at all" is no longer the only
            safe outcome: the fallback may serve, but only from the deploy doc for THIS
            buffer's kernel base, and the plan's dims must carry that base (the residual
            guard's host BLOCK_M query only answers for it).  Both are pinned here.
            """
            from weave_moe.mega import hwmodel as hm
            with tempfile.TemporaryDirectory() as tmp:
                s = make_selector(write_profile(tmp, profile))
                with install(all_reduce=noop):
                    got = [s.select(buf, 64, MMA) for _ in range(3)]
                self.assertNotIn("costmodel", [r.source for r in got])
                want = hm.deploy_doc_path(B300.hw_id, MMA, kernel_base=base)
                for r in got:
                    self.assertIn(r.source, ("compiled_default", "hwmodel"))
                    if r.source == "hwmodel":
                        self.assertEqual(Path(r.profile_path), want)
                        _src, _digest, loaded = s._plan(buf, MMA)
                        self.assertEqual(loaded.hwmodel["dims"]["kernel_base"], base)
                return [r.source for r in got]

        # Legacy profiles omit the field and were measured on v1.
        legacy = tagged(None)
        self.assertEqual(cm.profile_kernel_base({}), "v1")
        self.assertEqual(legacy.model["kernel_base"], "v1")
        raw = json.loads(json.dumps(legacy.to_dict()))
        del raw["model"]["kernel_base"]
        self.assertEqual(cm.OpProfile.from_dict(raw).to_dict(), legacy.to_dict())
        self.assertEqual(sources(legacy, buf_with())[-1], "costmodel")
        self.assertEqual(sources(legacy, buf_with("v1"))[-1], "costmodel")

        # A v2 buffer must not select from v1 measurements.
        mismatch(legacy, buf_with("v2"), "v2")
        mismatch(legacy, buf_with(upstream=True), "v2_sgl")
        # ... and a v1 buffer must not select from v2 measurements.
        mismatch(tagged("v2"), buf_with(), "v1")
        self.assertEqual(sources(tagged("v2"), buf_with("v2"))[-1], "costmodel")
        self.assertEqual(sources(tagged("v2_sgl"), buf_with(upstream=True))[-1], "costmodel")
        mismatch(tagged("v2_sgl"), buf_with("v2"), "v2")

        # buffer_kernel_base is the single mapping used by both sides.
        self.assertEqual(sel.buffer_kernel_base(buf_with()), "v1")
        self.assertEqual(sel.buffer_kernel_base(buf_with("v2")), "v2")
        self.assertEqual(sel.buffer_kernel_base(buf_with(upstream=True)), "v2_sgl")

        # One warning per distinct message, not one per step.
        with tempfile.TemporaryDirectory() as tmp:
            s = make_selector(write_profile(tmp, legacy))
            sel._WARNED.clear()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with install(all_reduce=noop):
                    for _ in range(4):
                        s.select(buf_with("v2"), 64, MMA)
            kb_warns = [w for w in caught if "kernel_base" in str(w.message)]
            self.assertEqual(len(kb_warns), 1, [str(w.message) for w in caught])
            self.assertIn("WEAVE_KERNEL_BASE=v2", str(kb_warns[0].message))

        # The profile cache is keyed by base, so one selector serves both buffers.
        with tempfile.TemporaryDirectory() as tmp:
            s = make_selector(write_profile(tmp, legacy))
            with install(all_reduce=noop):
                v1_buf, v2_buf = buf_with("v1"), buf_with("v2")
                for _ in range(3):
                    a = s.select(v1_buf, 64, MMA)
                    b = s.select(v2_buf, 64, MMA)
            self.assertEqual(a.source, "costmodel")
            self.assertNotEqual(b.source, "costmodel")
            if b.source == "hwmodel":
                from weave_moe.mega import hwmodel as hm
                self.assertEqual(Path(b.profile_path),
                                 hm.deploy_doc_path(B300.hw_id, MMA, kernel_base="v2"))

    def test_r1_ranks_must_agree_on_the_selection_branch(self):
        from weave_test_doubles import all_gather_object_factory
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            noop = lambda v, op=None, group=None: None
            # Establish the local plan so we know the exact string rank 0 contributes.
            calls = []
            s = make_selector(path)
            with install(all_reduce=noop,
                         all_gather_object=all_gather_object_factory(calls=calls)):
                s.select(buf, 64, MMA)
            local_plan = calls[0]
            self.assertTrue(local_plan.startswith("costmodel|"), local_plan)

            cases = {
                "rank1_has_no_profile": "compiled_default|" + "0" * 32,
                "rank1_profile_differs": "costmodel|" + "f" * 32,
                "rank1_manual_override": "manual|WEAVE_GEMM1_CONFIG=96:16",
                "rank1_disabled": "disabled|",
            }
            for name, other in cases.items():
                s2 = make_selector(path)
                with install(all_reduce=noop,
                             all_gather_object=all_gather_object_factory(plans={1: other})):
                    with self.assertRaises(RuntimeError, msg=name) as ctx:
                        s2.select(buf, 64, MMA)
                msg = str(ctx.exception)
                self.assertIn("differs across ranks", msg)
                self.assertIn("rank1=", msg)
                self.assertIn("rank0=", msg)

    def test_r1_agreement_is_cached_after_the_first_call(self):
        from weave_test_doubles import all_gather_object_factory
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            calls = []
            s = make_selector(path)
            with install(all_reduce=lambda v, op=None, group=None: None,
                         all_gather_object=all_gather_object_factory(calls=calls)):
                for _ in range(20):
                    s.select(buf, 64, MMA)
                for site in (1, 2, 3):
                    s.select(buf, 64, MMA, site=site)
            self.assertEqual(len(calls), 1, "agreement must be one collective per (buffer, mma_type)")

    def test_r1_digest_not_recomputed_per_step(self):
        mod = sys.modules[sel.agreement.__name__]
        real = mod.plan_digest
        calls = []

        def counted(*a, **k):
            calls.append(1)
            return real(*a, **k)

        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            s = make_selector(path)
            mod.plan_digest = counted
            try:
                with install(all_reduce=lambda v, op=None, group=None: None):
                    for _ in range(50):
                        s.select(buf, 64, MMA)
            finally:
                mod.plan_digest = real
        self.assertEqual(len(calls), 1, "profile digest must be computed once, not per step")

    def test_steady_state_plan_resolved_once_per_buffer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            s = make_selector(path)
            calls = []
            real_plan = s._plan

            def counted_plan(*a, **k):
                calls.append(1)
                return real_plan(*a, **k)

            s._plan = counted_plan
            with install(all_reduce=lambda v, op=None, group=None: None):
                for _ in range(30):
                    s.select(buf, 64, MMA, site=0)
                for _ in range(10):
                    s.select(buf, 64, MMA, site=1)
            self.assertEqual(len(calls), 1, "agreed plan must be cached per (buffer, mma_type)")
            s.clear()
            with install(all_reduce=lambda v, op=None, group=None: None):
                s.select(buf, 64, MMA, site=0)
            self.assertEqual(len(calls), 2, "clear() must invalidate the cached plan")

    def test_r1_world1_needs_no_agreement_collective(self):
        from weave_test_doubles import all_gather_object_factory
        with tempfile.TemporaryDirectory() as tmp:
            hw1 = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, 1)
            path = write_profile(tmp, make_profile(hw=hw1, ep=1))
            buf = FakeBuffer(uniform_topk(64), E, 1, 0)
            calls = []
            s = make_selector(path, hw=hw1)
            with install(all_gather_object=all_gather_object_factory(calls=calls)):
                s.select(buf, 64, MMA)
                got = s.select(buf, 64, MMA)
            self.assertEqual(calls, [])
            self.assertEqual(got.source, "costmodel")

    def test_r2_cpp_entry_points_resolved_once(self):
        import inspect
        src = (MEGA_DIR / "features.py").read_text(encoding="utf-8")
        self.assertIn("_CPP_EXTRACT, _CPP_REDUCE = _resolve_cpp()", src)
        self.assertNotIn("_get_cpp_extract", src)
        self.assertNotIn("_get_cpp_reduce", src)
        resolve_src = inspect.getsource(feat._resolve_cpp)
        self.assertIn("raise RuntimeError", resolve_src)
        self.assertNotIn("except Exception", resolve_src)

    def test_d06_no_exception_swallowing_around_collectives(self):
        import inspect
        src = (MEGA_DIR / "selector.py").read_text(encoding="utf-8")
        self.assertNotIn("except Exception:\n            entry = False", src)
        step_src = inspect.getsource(feat.FixedLagFeatureTracker.step)
        self.assertNotIn("except", step_src)
        self.assertNotIn("try:", inspect.getsource(sel.RuntimeSelector.select))
        # A failing all_reduce must propagate, not silently downgrade one rank.
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)

            def boom(v, op=None, group=None):
                raise RuntimeError("nccl failure")

            with install(all_reduce=boom):
                # Step 0 extracts locally; the batched flush all_reduce fires at step 1.
                s.select(buf, 64, MMA)
                with self.assertRaises(RuntimeError):
                    s.select(buf, 64, MMA)

    def test_periodic_one_batched_collective_per_recompute_step(self):
        from weave_test_doubles import all_gather_object_factory
        N = M["periodic"].RECOMPUTE_N
        L = M["periodic"].CONSUME_LAG
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            calls = []
            with install(all_reduce=lambda v, op=None, group=None: calls.append(1),
                         all_gather_object=all_gather_object_factory()):
                srcs = [s.select(buf, 64, MMA).source for _ in range(2 * N + L + 2)]
            self.assertEqual(len(calls), 3, calls)
            self.assertEqual(srcs[0], "compiled_default")
            self.assertEqual(srcs[1], "costmodel")
            self.assertEqual(srcs[2], "costmodel")

    def test_steady_state_100_steps_bounds_collectives_extracts_and_d2h(self):
        """GOAL_INTEGRATE3 requirement #1: 100 consecutive steps must issue <= 100/N + 2
        collectives, and non-recompute steps must do zero feature extraction, zero
        collectives, and zero D2H copies (both single-site and multi-layer)."""
        from unittest import mock
        from weave_test_doubles import all_gather_object_factory
        N = M["periodic"].RECOMPUTE_N
        max_collectives = 100 // N + 2
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            for num_sites in (1, 4):
                s = make_selector(path)
                buf = FakeBuffer(uniform_topk(64), E, 4, 0)
                ar_steps, ag_steps, extract_steps, d2h_steps = [], [], [], []
                cur_step = [0]
                orig_extract = feat.BatchedFeaturePipeline.extract
                orig_flush = feat.BatchedFeaturePipeline.flush

                def tracked_extract(pipe_self, idx, sym_buf, nt, *a, **k):
                    extract_steps.append(cur_step[0])
                    return orig_extract(pipe_self, idx, sym_buf, nt, *a, **k)

                def tracked_flush(pipe_self, group):
                    d2h_steps.append(cur_step[0])
                    return orig_flush(pipe_self, group)

                ag_fn = all_gather_object_factory()

                def tracked_ag(out, obj, group=None):
                    ag_steps.append(cur_step[0])
                    return ag_fn(out, obj, group=group)

                with install(
                    all_reduce=lambda v, op=None, group=None: ar_steps.append(cur_step[0]),
                    all_gather_object=tracked_ag,
                ), mock.patch.object(feat.BatchedFeaturePipeline, "extract", tracked_extract), \
                   mock.patch.object(feat.BatchedFeaturePipeline, "flush", tracked_flush):
                    for step in range(100):
                        cur_step[0] = step
                        if num_sites == 1:
                            s.select(buf, 64, MMA)
                        else:
                            for site in range(num_sites):
                                s.select(buf, 64, MMA, site=site)

                total_collectives = len(ar_steps) + len(ag_steps)
                self.assertLessEqual(
                    len(ar_steps), max_collectives,
                    f"sites={num_sites}: all_reduce={len(ar_steps)} > {max_collectives}")
                self.assertLessEqual(
                    total_collectives, max_collectives,
                    f"sites={num_sites}: total collectives={total_collectives} > {max_collectives}")
                self.assertEqual(len(d2h_steps), len(ar_steps), "D2H only on flush steps")
                # Non-recompute, non-extract steady-state steps do zero extract, collective, D2H.
                # The first sample is consumed at step 1; later ones CONSUME_LAG steps after
                # their extract, so the blocking host read leaves queued GPU work behind.
                L = M["periodic"].CONSUME_LAG
                recompute_set = {1} | {st for st in range(N + 1, 100) if st % N == L}
                extract_set = {st for st in range(100) if st == 0 or st % N == 0}
                self.assertEqual(set(ar_steps), recompute_set)
                self.assertEqual(set(d2h_steps), recompute_set)
                self.assertEqual(set(extract_steps), extract_set)
                for quiet_step in set(range(100)) - recompute_set - extract_set:
                    self.assertNotIn(quiet_step, ar_steps)
                    self.assertNotIn(quiet_step, d2h_steps)
                    self.assertNotIn(quiet_step, extract_steps)

    def test_a_one_off_other_site_key_does_not_freeze_the_step_counter(self):
        """Requirement #1 must also hold when a one-off select under a different site key
        precedes the steady-state loop.

        The forward boundary used to be pinned to the first-ever site, so a one-off
        ``select(site="probe")`` followed by ``select(site=None)`` froze ``step`` at 0:
        every call became an extract step and the sample was never consumed. Measured
        before the fix over 100 steps: extract=101 against a budget of 8, all_reduce=101
        at lag=0, and costmodel used on 0/100 calls at the default lag=1.

        The contract is differential: the probe may cost its own single extract, but it
        must not change the steady-state collective/D2H/extract counts or the number of
        calls the cost model actually serves.
        """
        from unittest import mock
        from weave_test_doubles import all_gather_object_factory
        N = M["periodic"].RECOMPUTE_N
        budget = 100 // N + 2

        def drive(s, buf, num_sites, defer, probe):
            ar, ex, d2h, srcs = [], [], [], []
            cur = [-1]  # -1 tags the one-off probe, 0..99 the measured steady-state window
            orig_extract = feat.BatchedFeaturePipeline.extract
            flushes = [feat.BatchedFeaturePipeline.flush,
                       feat.BatchedFeaturePipeline.flush_async,
                       feat.BatchedFeaturePipeline.flush_slice]
            ag_fn = all_gather_object_factory()

            def tracked_extract(pipe_self, idx, sym_buf, nt, *a, **k):
                ex.append(cur[0])
                return orig_extract(pipe_self, idx, sym_buf, nt, *a, **k)

            def tracked_ag(out, obj, group=None):
                ar.append(cur[0])
                return ag_fn(out, obj, group=group)

            def make_flush(orig):
                def tracked(pipe_self, *a, **k):
                    d2h.append(cur[0])
                    return orig(pipe_self, *a, **k)
                return tracked

            with install(all_reduce=lambda v, op=None, group=None: ar.append(cur[0]),
                         all_gather_object=tracked_ag), \
                    mock.patch.object(feat.BatchedFeaturePipeline, "extract", tracked_extract), \
                    mock.patch.object(feat.BatchedFeaturePipeline, "flush", make_flush(flushes[0])), \
                    mock.patch.object(feat.BatchedFeaturePipeline, "flush_async", make_flush(flushes[1])), \
                    mock.patch.object(feat.BatchedFeaturePipeline, "flush_slice", make_flush(flushes[2])):
                if probe:
                    s.select(buf, 64, MMA, site="one_off_probe", defer_sample=defer)
                    if defer:
                        s.record_sample(buf, 64, site="one_off_probe")
                for step in range(100):
                    cur[0] = step
                    for site in (range(num_sites) if num_sites > 1 else [None]):
                        got = s.select(buf, 64, MMA, site=site, defer_sample=defer)
                        if defer:
                            s.record_sample(buf, 64, site=site)
                        srcs.append(got.source)
            return ar, ex, d2h, srcs

        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            for lag in (1, 0):
                for defer in (False, True):
                    for num_sites in (1, 4):
                        tag = f"lag={lag} defer={defer} sites={num_sites}"
                        counts = {}
                        for probe in (False, True):
                            s = make_selector(path, lag=lag)
                            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
                            counts[probe] = drive(s, buf, num_sites, defer, probe)
                        base_ar, base_ex, base_d2h, base_srcs = counts[False]
                        ar, ex, d2h, srcs = counts[True]
                        # The GOAL bound applies to the 100 steady-state steps; the probe is
                        # an extra call outside that window and pays for itself once.
                        win_ar = [x for x in ar if x >= 0]
                        win_d2h = [x for x in d2h if x >= 0]
                        win_ex = [x for x in ex if x >= 0]
                        # lag=0 with several sites all-reduces once per site instead of once
                        # per step: a pre-existing open defect pinned by
                        # test_mega_moe_periodic_site_symmetry.py::
                        # test_synchronous_mode_issues_one_collective_per_local_site
                        # (expectedFailure). Assert the GOAL bound where it is expected to
                        # hold; the differential below covers every configuration.
                        if lag == 1 or num_sites == 1:
                            self.assertLessEqual(len(win_ar), budget,
                                                 f"{tag}: collectives={len(win_ar)}")
                            self.assertLessEqual(len(win_d2h), budget,
                                                 f"{tag}: d2h={len(win_d2h)}")
                            # Every site extracts on a recompute step, so the call count
                            # scales with sites; the number of *steps* extracting may not.
                            self.assertLessEqual(len(set(win_ex)), budget,
                                                 f"{tag}: extract steps={sorted(set(win_ex))}")
                        self.assertLessEqual(len(ar), len(base_ar) + 1,
                                             f"{tag}: probe raised collectives")
                        self.assertLessEqual(len(d2h), len(base_d2h) + 1,
                                             f"{tag}: probe raised D2H")
                        self.assertLessEqual(len(ex), len(base_ex) + 1,
                                             f"{tag}: probe raised extracts")
                        self.assertEqual(srcs.count("costmodel"), base_srcs.count("costmodel"),
                                         f"{tag}: probe changed how often the cost model serves")
                        self.assertGreater(srcs.count("costmodel"), 0,
                                           f"{tag}: the sample was never consumed")
                        self.assertEqual(srcs[-1], "costmodel", f"{tag}: last call fell back")

    def test_decode_uses_fixed_config_without_collective(self):
        from weave_test_doubles import all_gather_object_factory
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            buf = FakeBuffer(uniform_topk(8), E, 4, 0)
            calls = []
            with install(all_reduce=lambda v, op=None, group=None: calls.append(1),
                         all_gather_object=all_gather_object_factory()):
                sels = [s.select(buf, 8, MMA, num_global_tokens=32) for _ in range(100)]
            self.assertEqual(len(calls), 0, "decode must not issue a feature collective")
            self.assertTrue(all(x.source == "decode_fixed" for x in sels), sels[:5])
            self.assertEqual(len({x.config.cache_key() for x in sels}), 1)

    def test_decode_with_no_rows_per_expert_uses_the_compiled_default(self):
        """``global_tokens * K < E``: the synthetic histogram is empty, so a fitted ranking
        is extrapolation outside the calibration domain and must not steer.

        Measured on B300 EP4 with the paper's S=16 routes (6 models x 3 rounds, GPU-only,
        same cards per round): the fitted decode choice was up to 1.41x slower than the
        published baseline, while the host heuristic's own config was never slower
        (geomean 0.9838, max 1.0113, 0/6 over 2%). The decode contract is unchanged --
        one fixed config, zero collective -- only the config served changes.
        """
        from weave_test_doubles import all_gather_object_factory
        default_key = M["config"].COMPILED_DEFAULT_CONFIG.cache_key()
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            calls = []
            buf = FakeBuffer(uniform_topk(1), E, 4, 0)
            with install(all_reduce=lambda v, op=None, group=None: calls.append(1),
                         all_gather_object=all_gather_object_factory()):
                sels = [s.select(buf, 1, MMA, num_global_tokens=2) for _ in range(20)]
            self.assertEqual(calls, [], "decode must not issue a feature collective")
            self.assertTrue(all(x.source == "decode_fixed" for x in sels), sels[:3])
            self.assertEqual({x.config.cache_key() for x in sels}, {default_key},
                             "an empty decode histogram must serve the compiled default")
            self.assertTrue(all(x.variant is None for x in sels))
            # a decode shape that DOES have rows per expert is still steered by the model
            buf2 = FakeBuffer(uniform_topk(8), E, 4, 0)
            with install(all_reduce=lambda v, op=None, group=None: calls.append(1),
                         all_gather_object=all_gather_object_factory()):
                wide = [s.select(buf2, 8, MMA, num_global_tokens=64) for _ in range(5)]
            self.assertEqual(calls, [], "decode must not issue a feature collective")
            self.assertTrue(all(x.source == "decode_fixed" for x in wide))
            self.assertTrue(all(x.variant is not None for x in wide),
                            "a decode shape with rows per expert must still be steered")

    def test_selector_module_is_small(self):
        n = len((MEGA_DIR / "selector.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(n, 300, f"selector.py has {n} lines (budget 300)")

    def test_d08_selection_path_never_reads_the_environment(self):
        import inspect
        from weave_moe.mega import planload
        for mod, obj in ((sel, sel.RuntimeSelector), (feat, feat.FixedLagFeatureTracker),
                         (cm, cm.OpProfile),
                         (planload, planload.costmodel_plan), (planload, planload.hwmodel_plan),
                         (planload, planload.fallback_plan), (planload, planload.distrust_doc_path)):
            src = inspect.getsource(obj)
            self.assertNotIn("os.environ", src, mod.__name__)
            self.assertNotIn("getenv", src, mod.__name__)
        for name in ("default_dir", "op_profile_path", "hw_profile_path"):
            self.assertNotIn("os.environ", inspect.getsource(getattr(cm, name)))
        # Only the startup snapshot may look at the process environment.
        import ast
        tree = ast.parse((MEGA_DIR / "config.py").read_text(encoding="utf-8"))
        allowed = {"capture_startup_env", "manual_env_keys"}
        owners = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for sub in ast.walk(node):
                    owners.setdefault(id(sub), node.name)
        for node in ast.walk(tree):
            if (isinstance(node, ast.Attribute) and node.attr == "environ"
                    and isinstance(node.value, ast.Name) and node.value.id == "os"):
                owner = owners.get(id(node))
                self.assertTrue(owner in allowed or owner is None,
                                f"os.environ read outside the startup snapshot: line {node.lineno}")

    def test_d11_no_runtime_c_compilation(self):
        src = (MEGA_DIR / "costmodel.py").read_text(encoding="utf-8")
        for bad in ("_get_c_selector", "ffast-math", "dlopen", "ctypes", "weave_cm_select"):
            self.assertNotIn(bad, src)

    def test_d12_single_cost_formula_and_single_fit(self):
        for dead in ("_cost_terms", "select_raw_features", "fit_variant_features",
                     "fit_variant_roofline_group", "_C_SELECT_SRC", "pi_us"):
            self.assertFalse(hasattr(cm, dead), dead)
        self.assertTrue(hasattr(cm, "fit_variant_roofline"))
        self.assertFalse(hasattr(cm, "fit_variant"))
        self.assertTrue(hasattr(cm, "rank_cost_us"))

    def test_select_matrix_matches_select_features(self):
        rng = random.Random(11)
        prof = make_profile()
        prof.variants.append(cm.Variant("bm64hot", {"WEAVE_GEMM1_CONFIG": "64"}, 64,
                                        t0_us=3.0, tau_us=9.0, gamma_us=0.03, hot_us=0.004))
        bms = tuple(prof.block_ms())
        for _ in range(60):
            world = 4
            hists = [[rng.choice([0, 1, 5, 63, 64, 65, 200, 4096]) for _ in range(E // world)]
                     for _ in range(world)]
            feats = cm.features_from_hists(hists, bms)
            for j in range(world):
                feats[j]["r_in"] = rng.randrange(0, 500)
                feats[j]["u_in"] = rng.randrange(0, 500)
            rows = [[f["experts"], f["rows"], *[f["k_tiles"][bm] for bm in bms],
                     f["r_in"], f["u_in"], f["hot_rows"]] for f in feats]
            env_a, name_a, us_a = cm.select_matrix(prof, rows, bms)
            env_b, preds = cm.select_features(prof, feats)
            self.assertEqual(name_a, preds[0].variant)
            self.assertEqual(env_a, env_b)
            self.assertAlmostEqual(us_a, preds[0].us, delta=1e-9)

    def test_hot_us_term_is_used_by_the_selector(self):
        # Two otherwise identical variants; the FIRST one carries the hot-expert
        # penalty.  Without the hot_us term the first would win every tie, so
        # picking the second proves the term reaches the selector.
        env = {"WEAVE_GEMM1_CONFIG": "64:16:128"}
        prof = cm.OpProfile(
            B300.hw_id,
            {"E": E, "K": K, "H": H, "I": I, "shared": SHARED, "mma_type": MMA, "ep": 4},
            {},
            [cm.Variant("hot_penalised", dict(env), 64, t0_us=4.0, tau_us=10.0,
                        gamma_us=0.05, hot_us=0.05),
             cm.Variant("plain", dict(env), 64, t0_us=4.0, tau_us=10.0, gamma_us=0.05)])
        bms = tuple(prof.block_ms())
        flat = [[0, 1] for _ in range(4096)]
        feats = cm.features_from_topk(flat, E, 4, bms)
        rows = [[f["experts"], f["rows"], *[f["k_tiles"][bm] for bm in bms],
                 f.get("r_in", 0), f.get("u_in", 0), f["hot_rows"]] for f in feats]
        _, name, _ = cm.select_matrix(prof, rows, bms)
        self.assertEqual(name, "plain")
        self.assertEqual(cm.select_features(prof, feats)[1][0].variant, "plain")
        self.assertGreater(max(f["hot_rows"] for f in feats), 0)
        # With the coefficient zeroed the two are identical and the tie goes to
        # the first candidate, confirming the term (not the ordering) decided it.
        prof.variants[0].hot_us = 0.0
        self.assertEqual(cm.select_matrix(prof, rows, bms)[1], "hot_penalised")

    def test_compact_coeff_table_sgl_serving_alignment_and_cpp_contract(self):
        # 1. Compact CoeffTable buffer layout matches C++ routing_features.hpp constants
        prof = cm.OpProfile(
            B300.hw_id,
            {"E": E, "K": K, "H": H, "I": I, "shared": SHARED, "mma_type": MMA, "ep": 4},
            {},
            [
                cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16"}, 64, t0_us=40.0, tau_us=1.0,
                           tau_extra_us=0.5, gamma_us=0.01, fit={"rms_rel": 0.02}),
                cm.Variant("bm128", {"WEAVE_GEMM1_CONFIG": "128:32"}, 128, t0_us=39.0, tau_us=1.0,
                           tau_extra_us=0.4, gamma_us=0.01, fit={"rms_rel": 0.02}),
                cm.Variant("bm192", {"WEAVE_GEMM1_CONFIG": "192:32"}, 192, t0_us=40.0, tau_us=0.7,
                           tau_extra_us=0.3, gamma_us=0.01, fit={"rms_rel": 0.01}),
            ],
        )
        bms = tuple(prof.block_ms())
        table = cm.pack_coeff_table(prof, bms)
        self.assertEqual(table.num_variants, 3)
        self.assertEqual(memoryview(table.params_buf).itemsize, 8)
        self.assertEqual(memoryview(table.meta_buf).itemsize, 4)
        self.assertEqual(len(table.params_buf), 3 * cm.COEFF_STRIDE)
        self.assertEqual(len(table.meta_buf), 3 * cm.META_STRIDE)

        # 2. sgl_serving select_matrix(return_margin=True, default_block_m=..., min_gain=...)
        feats = cm.features_from_hists([[16, 16]] * 4, bms)
        rows = [[f["experts"], f["rows"], *[f["k_tiles"][bm] for bm in bms],
                 0, 0, f["hot_rows"], f["flat_rows"], f["plan_pad"], f["plan_tiles"]] for f in feats]
        # Raw winner is bm192 (40 + 1.4 + 0.32 = 41.72), runner-up bm128 (39 + 2.0 + 0.32 = 41.32 -> wait: bm128 wins!)
        env0, name0, us0, margin0 = cm.select_matrix(prof, rows, bms, return_margin=True)
        self.assertEqual(name0, "bm128")
        self.assertGreater(margin0, 0.0)
        # With default_block_m=64: bm128 beats bm64 (42.32) by ~2.36%, which is INSIDE sum(rms_rel)=4% -> keep bm64!
        _, name_guarded, us_guarded, _ = cm.select_matrix(
            prof, rows, bms, return_margin=True, default_block_m=64)
        self.assertEqual(name_guarded, "bm64")
        self.assertGreater(us_guarded, us0)
        # With explicit min_gain=0.01: 2.36% gain clears 1% -> switch to bm128!
        _, name_clear, _, _ = cm.select_matrix(
            prof, rows, bms, return_margin=True, default_block_m=64, min_gain=0.01)
        self.assertEqual(name_clear, "bm128")
        # skip_env=True returns {} while selecting identical variant and cost
        env_skip, name_skip, us_skip = cm.select_matrix(
            prof, rows, bms, coeff_table=table, skip_env=True)
        self.assertEqual(env_skip, {})
        self.assertEqual((name_skip, us_skip), (name0, us0))

        # 3. Mock C++ fused vector selector path in RuntimeSelector
        vec_calls = []
        def fake_cpp_vec(cpu_vec, n_exp, world, bms_arg, pbuf, mbuf, nvar, didx, dbm, mg):
            vec_calls.append((n_exp, world, list(bms_arg), nvar, memoryview(pbuf).itemsize, memoryview(mbuf).itemsize))
            r = feat.reduce_routing_vec(cpu_vec, n_exp, world, tuple(bms_arg))
            return cm._select_table_rows_py(table, r)

        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, prof)
            s = make_selector(path, lag=0)
            buf = FakeBuffer(uniform_topk(32), E, 4, 0)
            orig_vec = cm._CPP_SELECT_VEC
            cm._CPP_SELECT_VEC = fake_cpp_vec
            try:
                # Re-bind fake table inside closure to the loaded profile's table
                with install(all_reduce=lambda v, op=None, group=None: None):
                    got = s.select(buf, 32, MMA)
            finally:
                cm._CPP_SELECT_VEC = orig_vec
            self.assertEqual(got.source, "costmodel")
            self.assertEqual(len(vec_calls), 1)
            self.assertEqual(vec_calls[0], (E, 4, list(bms), 3, 8, 4))

        # 4. BatchedFeaturePipeline matches FixedLagFeatureTracker across multiple sites
        buf_b = FakeBuffer(uniform_topk(16), E, 4, 0)
        with install(all_reduce=lambda v, op=None, group=None: None):
            pipe = feat.BatchedFeaturePipeline(buf_b, capacity=4)
            pipe.extract(0, buf_b, 16)
            buf_b.set_topk(skewed_topk(16))
            pipe.extract(1, buf_b, 16)
            pipe.flush(buf_b.group)
            r0 = pipe.rows(0, bms)
            r1 = pipe.rows(1, bms)
            self.assertNotEqual(r0, r1)
            self.assertEqual(sum(row[1] for row in r0), 16 * K)
            with self.assertRaises(RuntimeError):
                pipe.extract(4, buf_b, 16)

        # 5. C++ header routing_features.hpp stays lockstep with Python CoeffTable layout
        hdr = (MEGA_DIR.parents[1] / "csrc" / "apis" / "routing_features.hpp").read_text(encoding="utf-8")
        self.assertIn(f"kCoeffStride = {cm.COEFF_STRIDE};", hdr)
        self.assertIn(f"kMetaStride = {cm.META_STRIDE};", hdr)
        self.assertIn('m.def("select_variant_from_rows"', hdr)
        self.assertIn('m.def("select_variant_from_vec"', hdr)

    def test_select_matrix_include_env_false_skips_cta0_resolution(self):
        from unittest import mock
        prof = make_profile()
        bms = tuple(prof.block_ms())
        feats = cm.features_from_hists([[16, 16]] * 4, bms)
        rows = [[f["experts"], f["rows"], *[f["k_tiles"][bm] for bm in bms],
                 0, 0, f["hot_rows"]] for f in feats]
        with mock.patch.object(cm, "cta0_env_for_profile",
                               side_effect=AssertionError("must not resolve CTA-0 when include_env=False")):
            env_out, name_out, us_out = cm.select_matrix(prof, rows, bms, include_env=False)
        self.assertEqual(env_out, {})
        self.assertIn(name_out, {v.name for v in prof.variants})
        self.assertGreater(us_out, 0.0)

    def test_deferred_post_kernel_periodic_side_stream_and_100_step_bound(self):
        # GOAL_INTEGRATE3 (02:30 notice): periodic recompute (every N steps, batched
        # across layers) + deferred post-kernel side-stream extract/all_reduce/D2H
        # (zero pre-kernel GPU work on steady-state steps) + exact parity with sync path.
        from unittest import mock
        N = M["periodic"].RECOMPUTE_N
        L = M["periodic"].CONSUME_LAG
        for num_layers in (1, 4):
            with tempfile.TemporaryDirectory() as tmp:
                path = write_profile(tmp, make_profile())
                s_sync = make_selector(path, lag=1)
                s_def = make_selector(path, lag=1)
                buf_a = FakeBuffer(uniform_topk(64), E, 4, 0)
                buf_b = FakeBuffer(uniform_topk(64), E, 4, 0)
                ar_a, ar_b = [], []
                ex_b = []
                d2h_b = []
                orig_extract = feat.extract_routing_vec
                orig_flush_async = feat.BatchedFeaturePipeline.flush_async

                def _count_extract(*a, **kw):
                    if a and a[0] is buf_b:
                        ex_b.append(1)
                    return orig_extract(*a, **kw)

                def _count_flush_async(self_pipe, group):
                    d2h_b.append(1)
                    return orig_flush_async(self_pipe, group)

                def _fill(v, g):
                    fill_group_sum(v, g, 4, E + 2 * 4)

                with mock.patch.object(feat, "extract_routing_vec", side_effect=_count_extract), \
                     mock.patch.object(feat.BatchedFeaturePipeline, "flush_async", new=_count_flush_async):
                    for step in range(100):
                        table = skewed_topk(4096) if (step // N) % 2 else uniform_topk(64)
                        buf_a.set_topk(table)
                        buf_b.set_topk(table)
                        glob = global_routing_vec(feat, [buf_a] * 4, [len(table)] * 4)
                        is_extract_step = (step == 0 or step % N == 0)
                        is_recompute_step = (step == 1 or (step > N and step % N == L))

                        ar_before_step = len(ar_b)
                        ex_before_step = len(ex_b)
                        d2h_before_step = len(d2h_b)

                        for site in range(num_layers):
                            with install(all_reduce=lambda v, op=None, group=None, g=glob: (
                                    ar_a.append(step), _fill(v, g))):
                                got_a = s_sync.select(buf_a, len(table), MMA, site=site)

                            ar_pre = len(ar_b)
                            ex_pre = len(ex_b)
                            with install(all_reduce=lambda v, op=None, group=None, g=glob: (
                                    ar_b.append(step), _fill(v, g))):
                                got_b = s_def.select(buf_b, len(table), MMA, site=site, defer_sample=True)
                                # Pre-kernel: NEVER extract during select(..., defer_sample=True);
                                # and after step 1, NEVER all_reduce before kernel launch!
                                self.assertEqual(len(ex_b), ex_pre, f"L={num_layers} step={step} site={site}")
                                if step != 1:
                                    self.assertEqual(len(ar_b), ar_pre, f"L={num_layers} step={step} site={site}")
                                s_def.record_sample(buf_b, len(table), site=site)

                            self.assertEqual(got_b, got_a, f"L={num_layers} step={step} site={site}")

                        # Steady-state quiet steps: 0 extract, 0 collective, 0 D2H
                        if not is_extract_step and not is_recompute_step:
                            self.assertEqual(len(ex_b), ex_before_step)
                            self.assertEqual(len(ar_b), ar_before_step)
                            self.assertEqual(len(d2h_b), d2h_before_step)
                        # Steady-state extract steps (step >= N): batched flush fires post-kernel!
                        if step >= N and is_extract_step:
                            self.assertEqual(len(ex_b) - ex_before_step, num_layers)
                            self.assertEqual(len(ar_b) - ar_before_step, 1)
                            self.assertEqual(len(d2h_b) - d2h_before_step, 1)

                # 100 consecutive steps collective bound: <= 100//N + 2. The deferred path
                # fires its collective post-kernel on the extract step while the sync path
                # fires it on the (CONSUME_LAG later) consume step, so the two windows can
                # differ by one at the boundary; the per-step selection parity above is exact.
                self.assertLessEqual(abs(len(ar_b) - len(ar_a)), 1)
                self.assertLessEqual(len(ar_b), 100 // N + 2)

    def test_decode_then_prefill_transition_extracts_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path, lag=1)
            buf = FakeBuffer(uniform_topk(16), E, 4, 0)
            ar_calls = []
            # 5 decode steps -> 0 collectives
            for _ in range(5):
                with install(all_reduce=lambda v, op=None, group=None: ar_calls.append(1)):
                    sel_d = s.select(buf, 16, MMA, site=0, num_global_tokens=64, defer_sample=True)
                    s.record_sample(buf, 16, site=0)
                self.assertEqual(sel_d.source, "decode_fixed")
            self.assertEqual(len(ar_calls), 0)
            # First prefill step extracts post-kernel & flushes on side stream (known_sites=1);
            # next prefill step reads those features with 0 pre-kernel collective!
            buf.set_topk(skewed_topk(512))
            glob = global_routing_vec(feat, [buf] * 4, [512] * 4)
            with install(all_reduce=lambda v, op=None, group=None, g=glob: (
                    ar_calls.append("ar"), fill_group_sum(v, g, 4, E + 2 * 4))):
                sel_p0 = s.select(buf, 512, MMA, site=0, num_global_tokens=2048, defer_sample=True)
                self.assertEqual(len(ar_calls), 0)
                s.record_sample(buf, 512, site=0)
                self.assertEqual(len(ar_calls), 1)
                sel_p1 = s.select(buf, 512, MMA, site=0, num_global_tokens=2048, defer_sample=True)
                s.record_sample(buf, 512, site=0)
            self.assertEqual(sel_p0.source, "compiled_default")
            self.assertEqual(sel_p1.source, "costmodel")
            self.assertEqual(len(ar_calls), 1)

    def _run_mixed(self, is_prefill, steps=200, sites=2):
        """Drive prefill/decode steps; returns (prefill sources by step, number of reduces)."""
        with tempfile.TemporaryDirectory() as tmp:
            s = make_selector(write_profile(tmp, make_profile()), lag=1)
            buf = FakeBuffer(skewed_topk(512), E, 4, 0)
            glob = global_routing_vec(feat, [buf] * 4, [512] * 4)
            reduces, sources = [], []
            with install(all_reduce=lambda v, op=None, group=None: (
                    reduces.append(1), fill_group_sum(v, glob, 4, E + 2 * 4))):
                for i in range(steps):
                    tokens, total = (512, 2048) if is_prefill(i) else (16, 64)
                    for site in range(sites):
                        sel = s.select(buf, tokens, MMA, site=site, num_global_tokens=total, defer_sample=True)
                        s.record_sample(buf, tokens, site=site)
                        if is_prefill(i):
                            sources.append(sel.source)
            return sources, len(reduces)

    def test_interleaved_decode_steps_do_not_discard_the_sample(self):
        N = M["periodic"].RECOMPUTE_N
        for name, period in (("1:1", 2), ("1:3", 4), ("1:9", 10)):
            for offset in (0, 1):
                sources, reduces = self._run_mixed(lambda i: i % period == offset)
                self.assertEqual(set(sources[:2]), {"compiled_default"}, name)
                self.assertEqual(set(sources[2:]), {"costmodel"}, name)
                self.assertLessEqual(reduces, (len(sources) // 2) // N + 1, name)

    def test_each_step_is_evaluated_for_its_own_token_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = make_selector(write_profile(tmp, make_profile()), lag=1)
            buf = FakeBuffer(skewed_topk(512), E, 4, 0)
            glob = global_routing_vec(feat, [buf] * 4, [512] * 4)
            with install(all_reduce=lambda v, op=None, group=None: fill_group_sum(v, glob, 4, E + 2 * 4)):
                def step(total):
                    sel = s.select(buf, 512, MMA, site=0, num_global_tokens=total, defer_sample=True)
                    s.record_sample(buf, 512, site=0)
                    return sel
                step(2048)
                same, big, again = step(2048), step(16384), step(2048)
            self.assertEqual({same.source, big.source, again.source}, {"costmodel"})
            self.assertGreater(big.predicted_us, 2.0 * same.predicted_us)
            self.assertEqual((again.variant, again.predicted_us), (same.variant, same.predicted_us))

    def test_changed_routing_is_followed_at_the_next_sample(self):
        N = M["periodic"].RECOMPUTE_N
        with tempfile.TemporaryDirectory() as tmp:
            s = make_selector(write_profile(tmp, make_profile()), lag=1)
            buf = FakeBuffer(uniform_topk(512), E, 4, 0)
            cur = [global_routing_vec(feat, [buf] * 4, [512] * 4)]
            with install(all_reduce=lambda v, op=None, group=None: fill_group_sum(v, cur[0], 4, E + 2 * 4)):
                def run(n):
                    for _ in range(n):
                        sel = s.select(buf, 512, MMA, site=0, num_global_tokens=2048, defer_sample=True)
                        s.record_sample(buf, 512, site=0)
                    return sel
                before = run(2)
                buf.set_topk(skewed_topk(512))
                cur[0] = global_routing_vec(feat, [buf] * 4, [512] * 4)
                after = run(N + M["periodic"].CONSUME_LAG + 1)
            self.assertNotEqual(before.predicted_us, after.predicted_us)

    def test_cpp_default_block_m_uses_cpp_launch_config_and_reports_sample_step(self):
        N = M["periodic"].RECOMPUTE_N
        seen_cfgs = []

        class FakeCppLaunchConfig:
            def __init__(self, entries=None):
                self.entries = dict(entries or {})

        def fake_get_bm(W, E_, cap, nt, K_, mma, cfg):
            self.assertIsInstance(cfg, FakeCppLaunchConfig)
            self.assertEqual(cfg.entries.get("WEAVE_KERNEL_BASE"), "v2")
            seen_cfgs.append((W, E_, cap, nt, K_, mma))
            return 128

        fake_c = types.SimpleNamespace(
            WeaveLaunchConfig=FakeCppLaunchConfig,
            get_block_m_for_mega_moe=fake_get_bm,
        )
        per = M["periodic"]
        cfgmod = M["config"]
        old_per_pkg, old_cfg_pkg = per.__package__, cfgmod.__package__
        old_cache = dict(cfgmod._CPP_CFG_CACHE)
        root_name = "_weave_cpp_bm_root"
        mega_name = f"{root_name}.mega"
        root_mod = types.ModuleType(root_name)
        root_mod._C = fake_c
        mega_mod = types.ModuleType(mega_name)
        mega_mod.config = cfgmod
        try:
            sys.modules[root_name] = root_mod
            sys.modules[mega_name] = mega_mod
            sys.modules[f"{mega_name}.config"] = cfgmod
            sys.modules[f"{mega_name}.precision"] = M["precision"]
            per.__package__ = mega_name
            cfgmod.__package__ = mega_name
            cfgmod._CPP_CFG_CACHE.clear()
            got = per._cpp_default_block_m("fp8xfp4", "v2", 256, 8, 4, 4096, 4096)
            self.assertEqual(got, 128)
            self.assertEqual(seen_cfgs, [(4, 256, 4096, 1024, 8, "fp8xfp4")])
        finally:
            per.__package__ = old_per_pkg
            cfgmod.__package__ = old_cfg_pkg
            for k in (root_name, mega_name, f"{mega_name}.config", f"{mega_name}.precision"):
                sys.modules.pop(k, None)
            cfgmod._CPP_CFG_CACHE.clear()
            cfgmod._CPP_CFG_CACHE.update(old_cache)

        with tempfile.TemporaryDirectory() as tmp:
            s = make_selector(write_profile(tmp, make_profile()), lag=1)
            buf = FakeBuffer(uniform_topk(512), E, 4, 0)
            glob = global_routing_vec(feat, [buf] * 4, [512] * 4)
            steps = []
            L = M["periodic"].CONSUME_LAG
            with install(all_reduce=lambda v, op=None, group=None: fill_group_sum(v, glob, 4, E + 2 * 4)):
                for _ in range(N + L + 3):
                    sel = s.select(buf, 512, MMA, site=0, num_global_tokens=2048, defer_sample=True)
                    s.record_sample(buf, 512, site=0)
                    steps.append(sel.sample_step)
            self.assertIsNone(steps[0])
            # The first sample is consumed at once (nothing is queued yet); later ones wait
            # CONSUME_LAG steps so the blocking host read leaves GPU work in flight.
            self.assertEqual(steps[1:N + L], [0] * (N + L - 1))
            self.assertEqual(steps[N + L:N + L + 3], [N] * 3)

    def test_scaled_select_table_vec_matches_scaled_vec_and_v2_skips_cta0(self):
        prof = make_profile()
        table = cm.pack_coeff_table(prof, tuple(prof.block_ms()))
        raw = [10, 3, 25, 0, 7, 19, 2, 14, 18, 22, 15, 25, 9, 11, 8, 12]
        with install():
            for ratio in (0.25, 0.5, 1.0, 2.0, 4.0):
                scaled = M["periodic"]._scaled_vec(raw, ratio)
                ref = cm.select_table_vec(table, scaled, E, 4)
                got = cm.select_table_vec(table, raw, E, 4, scale=ratio)
                self.assertEqual(got, ref, f"ratio={ratio}")
        # v2 profiles must not inject unused WEAVE_CTA0_* knobs
        prof_v2 = cm.OpProfile(
            B300.hw_id,
            {"E": E, "K": K, "H": H, "I": I, "shared": SHARED, "mma_type": MMA, "ep": 4, "kernel_base": "v2"},
            {}, prof.variants,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, prof_v2)
            s = make_selector(path, lag=1)
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            buf.kernel_base = "v2"
            loaded = s._load_profile(B300, buf, MMA)
            self.assertIsNotNone(loaded)
            for vcfg in loaded.variant_configs.values():
                self.assertFalse(any(k.startswith("WEAVE_CTA0_") for k in vcfg.to_env_dict()))

        # auto_grow pipeline starts compact and expands seamlessly past initial capacity
        buf_g = FakeBuffer(uniform_topk(16), E, 4, 0)
        with install(all_reduce=lambda v, op=None, group=None: None):
            pg = feat.BatchedFeaturePipeline(buf_g, capacity=2, auto_grow=True)
            for idx in range(5):
                pg.extract(idx, buf_g, 16)
            self.assertGreaterEqual(pg.capacity, 5)
            self.assertEqual(pg._active_sites, 5)
            pg.flush(buf_g.group)
            self.assertEqual(sum(r[1] for r in pg.rows(4, tuple(prof.block_ms()))), 16 * K)


if __name__ == "__main__":
    unittest.main()
