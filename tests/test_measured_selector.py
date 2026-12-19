"""CPU-only tests for the measured-table selection path (weave_moe/mega/measured.py).

Covers the cm-measured contract: no switching inside the 1% noise margin, compiled
default when the route is far from every measured point, rank-consistent choices,
and the no-sample policy (average-fastest with the minimax-regret guard).  Uses the
same torch-free doubles as test_runtime_selector.py.
"""
from __future__ import annotations

import importlib
import inspect
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from weave_test_doubles import (  # noqa: E402
    FakeBuffer, FakeVec, fill_group_sum, global_routing_vec, install, load_mega,
)

M = load_mega()
cm, cfgmod, fp, feat, sel = (M["costmodel"], M["config"], M["fingerprint"],
                             M["features"], M["selector"])
measured = importlib.import_module("_weave_mega_test_pkg.measured")

E, K, H, I, SHARED, MMA = 8, 2, 64, 32, 0, "fp8xfp4"
B300 = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, 4)
HW_ID = B300.hw_id
MODEL_KEY = f"E{E}_K{K}_H{H}_I{I}_S{SHARED}_{MMA}"

ENV_A = {"WEAVE_GEMM1_CONFIG": "16:8:128", "WEAVE_GEMM2_CONFIG": "16:8:128"}
ENV_B = {"WEAVE_GEMM1_CONFIG": "32:16:128", "WEAVE_GEMM2_CONFIG": "32:16:128"}


def uniform_topk(tokens, e=E, k=K):
    return [[(t * k + j) % e for j in range(k)] for t in range(tokens)]


def vec_from_topk(tables, world=E and 4):
    """Global all-reduced routing vector built through the real extraction path."""
    bufs = [FakeBuffer(t if t else [[0] * K], E, world, r) for r, t in enumerate(tables)]
    counts = [len(t) for t in tables]
    return global_routing_vec(feat, bufs, counts)


def summary_of(tables, world=4):
    return measured.routing_summary(vec_from_topk(tables, world), E, world)


def mk_point(s, rt, tables, us, world=4):
    f = measured.routing_summary(vec_from_topk(tables, world), E, world)
    return {"S": s, "rt": rt, "f": list(f), "us": us}


def balanced_tables(s_global, world=4):
    per = s_global // world
    return [uniform_topk(per) for _ in range(world)]


def mk_doc(points, names=("A", "B"), envs=(ENV_A, ENV_B), policy=None):
    return {
        "schema": measured.SCHEMA,
        "hw_id": HW_ID,
        "model": {"E": E, "K": K, "H": H, "I": I, "shared": SHARED,
                  "mma_type": MMA, "ep": 4},
        "kernel_base": "v1",
        "variants": [{"n": n, "env": e} for n, e in zip(names, envs)],
        "points": points,
        "policy": policy or {},
    }


def write_table(tmp, doc):
    d = Path(tmp)
    p = d / f"mt__{HW_ID}__{MODEL_KEY}__v1.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


def make_profile():
    variants = [
        cm.Variant("A", dict(ENV_A), 16, t0_us=4.0, tau_us=10.0, gamma_us=0.05),
        cm.Variant("B", dict(ENV_B), 32, t0_us=4.0, tau_us=12.0, gamma_us=0.05),
    ]
    return cm.OpProfile(HW_ID, {"E": E, "K": K, "H": H, "I": I, "shared": SHARED,
                                "mma_type": MMA, "ep": 4}, {}, variants)


def make_loaded(profile=None):
    """Duck-typed loaded plan: only profile + variant_configs are consulted."""
    prof = profile if profile is not None else make_profile()
    cfgs = {v.name: cfgmod.WeaveConfig.from_env(v.env) for v in prof.variants}

    class Loaded:
        pass

    lo = Loaded()
    lo.profile = prof
    lo.variant_configs = cfgs
    return lo


def make_selector(profile_path, lag=1):
    env = cfgmod.capture_startup_env({})
    env = cfgmod.StartupEnv(
        manual_keys=env.manual_keys, manual_config=env.manual_config,
        costmodel_enabled=True, costmodel_file=str(profile_path),
        costmodel_dir=None, costmodel_lag=lag, costmodel_sync=False)
    return sel.RuntimeSelector(startup_env=env, hw_querier=lambda ep, device=None: B300)


class MeasuredTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        measured.set_search_dirs((self.tmp,))

    def tearDown(self):
        measured.set_search_dirs(())
        self._tmp.cleanup()

    def install_doc(self, doc):
        write_table(self.tmp, doc)
        return make_loaded()


class SelectionTests(MeasuredTestBase):
    def test_distance_weighted_pick_uses_measured_us(self):
        tables = balanced_tables(1024)
        doc = mk_doc([mk_point(1024, "uniform", tables, [100.0, 90.0]),
                      mk_point(1024, "zipf:1.5", tables, [110.0, 95.0])])
        lo = self.install_doc(doc)
        vec = vec_from_topk(tables)
        cfg, name, us = measured.select(lo, vec, E, 4, 1024)
        self.assertEqual(name, "B")
        self.assertLess(us, 100.0)
        self.assertEqual(cfg, cfgmod.WeaveConfig.from_env(ENV_B))

    def test_far_level_only_variant_not_picked_at_query_level(self):
        # Regression: a combo measured only at a small-S level (None at the query's
        # large-S level) must not win via its small absolute us. The weight-normalized
        # average cancels the Gaussian weight for a single-level combo, so eligibility
        # is restricted to combos MEASURED at the nearest point.
        t128 = balanced_tables(128)
        t8192 = balanced_tables(8192)
        doc = mk_doc([mk_point(128, "uniform", t128, [50.0, 10.0]),
                      mk_point(8192, "uniform", t8192, [800.0, None])])
        lo = self.install_doc(doc)
        vec = vec_from_topk(t8192)
        cfg, name, us = measured.select(lo, vec, E, 4, 8192)
        self.assertEqual(name, "A")
        self.assertAlmostEqual(us, 800.0, places=3)

    def test_no_switch_within_one_percent(self):
        tables = balanced_tables(1024)
        doc = mk_doc([mk_point(1024, "uniform", tables, [100.0, 99.6])])
        lo = self.install_doc(doc)
        vec = vec_from_topk(tables)
        # Without a current combo the challenger wins ...
        self.assertEqual(measured.select(lo, vec, E, 4, 1024)[1], "B")
        # ... but inside the 1% noise margin the combo in use is kept.
        self.assertEqual(measured.select(lo, vec, E, 4, 1024, prev_name="A")[1], "A")
        # A genuinely faster challenger (>1%) still switches.
        doc2 = mk_doc([mk_point(1024, "uniform", tables, [100.0, 98.0])])
        lo2 = self.install_doc(doc2)
        self.assertEqual(measured.select(lo2, vec, E, 4, 1024, prev_name="A")[1], "B")

    def test_far_token_count_defers_to_cost_model(self):
        # Outside the measured token span the table must not extrapolate (the small-S
        # measured-best combo is not fastest at large S); it defers (None) so the
        # caller's calibrated cost-model path drives, instead of compiled_default.
        tables = balanced_tables(1024)
        doc = mk_doc([mk_point(1024, "uniform", tables, [100.0, 90.0])])
        lo = self.install_doc(doc)
        far = balanced_tables(1024)
        m = measured.select(lo, vec_from_topk(far), E, 4, 1024 * 16)
        self.assertIsNone(m)
        self.assertEqual(measured.unwrap(m), (None, None, None))

    def test_span_guard_defers_above_max_measured_s(self):
        # qwen38max-like table measured at S=16/128/1024: in-span queries use the
        # measured combo; S>=2048 (beyond the half-octave margin above 1024) defer to
        # the cost model so the runtime matches the offline cost-model selection
        # (eliminates the metric-3 runtime_check_failures at holdout/reference S).
        t16, t128, t1024 = (balanced_tables(16), balanced_tables(128),
                            balanced_tables(1024))
        doc = mk_doc([mk_point(16, "uniform", t16, [90.0, 100.0]),
                      mk_point(128, "uniform", t128, [95.0, 90.0]),
                      mk_point(1024, "uniform", t1024, [100.0, 90.0])])
        lo = self.install_doc(doc)
        for s in (16, 128, 1024):
            self.assertIsNotNone(
                measured.select(lo, vec_from_topk(balanced_tables(s)), E, 4, s))
        for s in (2048, 6144, 12288, 16384):
            self.assertIsNone(
                measured.select(lo, vec_from_topk(balanced_tables(1024)), E, 4, s))
            self.assertIsNone(measured.no_sample(lo, s, E, 4))

    def test_far_hot_share_falls_back_to_default(self):
        tables = balanced_tables(1024)
        doc = mk_doc([mk_point(1024, "uniform", tables, [100.0, 90.0])])
        lo = self.install_doc(doc)
        hot = [[[0, 1] for _ in range(256)] for _ in range(4)]
        m = measured.select(lo, vec_from_topk(hot), E, 4, 1024)
        self.assertIs(m, measured.DEFAULT)

    def test_empty_routing_falls_back_to_default(self):
        tables = balanced_tables(1024)
        doc = mk_doc([mk_point(1024, "uniform", tables, [100.0, 90.0])])
        lo = self.install_doc(doc)
        m = measured.select(lo, [0] * (E + 8), E, 4, 1024)
        self.assertIs(m, measured.DEFAULT)

    def test_missing_table_keeps_existing_path(self):
        lo = make_loaded()  # no table written
        self.assertIsNone(measured.table_for(lo))
        self.assertIsNone(measured.select(lo, vec_from_topk(balanced_tables(1024)),
                                          E, 4, 1024))
        self.assertIsNone(measured.no_sample(lo, 16, E, 4))
        self.assertFalse(measured.active(lo))

    def test_unusable_table_warns_and_keeps_existing_path(self):
        p = Path(self.tmp) / f"mt__{HW_ID}__{MODEL_KEY}__v1.json"
        p.write_text("{not json", encoding="utf-8")
        lo = make_loaded()
        with self.assertWarns(RuntimeWarning):
            self.assertIsNone(measured.table_for(lo))

    def test_schema_and_width_validation(self):
        tables = balanced_tables(16)
        bad = mk_doc([mk_point(16, "uniform", tables, [1.0, 2.0])])
        bad["schema"] = "weave_measured/v99"
        with self.assertRaises(ValueError):
            measured.MeasuredTable(bad, Path("x"))
        bad2 = mk_doc([mk_point(16, "uniform", tables, [1.0])])
        with self.assertRaises(ValueError):
            measured.MeasuredTable(bad2, Path("x"))
        bad3 = mk_doc([mk_point(16, "uniform", tables, [1.0, 2.0])])
        bad3["points"][0]["f"] = [1.0, 2.0]
        with self.assertRaises(ValueError):
            measured.MeasuredTable(bad3, Path("x"))

    def test_out_of_profile_combo_launches_from_table_env(self):
        tables = balanced_tables(1024)
        env_c = {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "64:16:128",
                 "WEAVE_DISPATCH_WARPS": "8"}
        doc = mk_doc([mk_point(1024, "uniform", tables, [100.0, 90.0, 80.0])],
                     names=("A", "B", "C"), envs=(ENV_A, ENV_B, env_c))
        lo = self.install_doc(doc)
        cfg, name, _ = measured.select(lo, vec_from_topk(tables), E, 4, 1024)
        self.assertEqual(name, "C")
        self.assertEqual(cfg, cfgmod.WeaveConfig.from_env(env_c, allow_extra=True))
        # In-profile names reuse the loaded config object itself.
        doc2 = mk_doc([mk_point(1024, "uniform", tables, [70.0, 90.0, 80.0])],
                      names=("A", "B", "C"), envs=(ENV_A, ENV_B, env_c))
        lo2 = self.install_doc(doc2)
        cfg2, name2, _ = measured.select(lo2, vec_from_topk(tables), E, 4, 1024)
        self.assertEqual(name2, "A")
        self.assertIs(cfg2, lo2.variant_configs["A"])

    def test_scale_matches_pre_scaled_vec(self):
        tables = balanced_tables(512)
        doc = mk_doc([mk_point(1024, "uniform", balanced_tables(1024), [100.0, 90.0]),
                      mk_point(512, "uniform", tables, [60.0, 55.0])])
        lo = self.install_doc(doc)
        vec = vec_from_topk(tables)
        m1 = measured.select(lo, vec, E, 4, 1024, scale=2.0)
        scaled = [int(v * 2.0 + 0.5) for v in vec]
        m2 = measured.select(lo, scaled, E, 4, 1024, scale=1.0)
        self.assertEqual(m1[1], m2[1])
        self.assertAlmostEqual(m1[2], m2[2], places=9)
        f = measured.routing_summary(vec, E, 4, scale=2.0)
        self.assertEqual(f[measured.F_ROWS], 2048.0)

    def test_set_enabled_toggles_formula_path(self):
        tables = balanced_tables(1024)
        doc = mk_doc([mk_point(1024, "uniform", tables, [100.0, 90.0])])
        lo = self.install_doc(doc)
        vec = vec_from_topk(tables)
        self.assertTrue(measured.active(lo))
        self.assertEqual(measured.select(lo, vec, E, 4, 1024)[1], "B")
        try:
            measured.set_enabled(False)
            # disabled -> no table -> caller keeps its existing (formula) path
            self.assertFalse(measured.active(lo))
            self.assertIsNone(measured.select(lo, vec, E, 4, 1024))
            self.assertIsNone(measured.no_sample(lo, 1024, E, 4))
        finally:
            measured.set_enabled(True)
        self.assertTrue(measured.active(lo))
        self.assertEqual(measured.select(lo, vec, E, 4, 1024)[1], "B")

    def test_selection_is_deterministic_and_env_free(self):
        tables = balanced_tables(1024)
        doc = mk_doc([mk_point(1024, "uniform", tables, [100.0, 90.0])])
        lo = self.install_doc(doc)
        vec = vec_from_topk(tables)
        outs = [measured.select(lo, vec, E, 4, 1024) for _ in range(5)]
        self.assertEqual(len({(o[1], o[2]) for o in outs}), 1)
        src = inspect.getsource(measured)
        self.assertNotIn("os.environ", src)


class NoSampleTests(MeasuredTestBase):
    def test_average_fastest_across_routings(self):
        t16 = balanced_tables(16)
        doc = mk_doc([mk_point(16, "uniform", t16, [90.0, 100.0]),
                      mk_point(16, "zipf:1.5", t16, [95.0, 92.0])])
        lo = self.install_doc(doc)
        cfg, name, us = measured.no_sample(lo, 16, E, 4)
        self.assertEqual(name, "A")  # mean 92.5 vs 96; worst regret 3.3% <= 5%
        self.assertAlmostEqual(us, 92.5)

    def test_minimax_regret_when_average_best_is_route_bad(self):
        t16 = balanced_tables(16)
        doc = mk_doc([mk_point(16, "uniform", t16, [80.0, 100.0]),
                      mk_point(16, "zipf:1.0", t16, [80.0, 100.0]),
                      mk_point(16, "zipf:2.0", t16, [130.0, 95.0])])
        lo = self.install_doc(doc)
        # A is fastest on average (96.7 vs 98.3) but 36.8% off on zipf:2.0;
        # B's worst regret is 25% -> minimax regret picks B.
        self.assertEqual(measured.no_sample(lo, 16, E, 4)[1], "B")

    def test_no_sample_hysteresis(self):
        t16 = balanced_tables(16)
        doc = mk_doc([mk_point(16, "uniform", t16, [90.0, 89.7])])
        lo = self.install_doc(doc)
        self.assertEqual(measured.no_sample(lo, 16, E, 4)[1], "B")
        self.assertEqual(measured.no_sample(lo, 16, E, 4, prev_name="A")[1], "A")

    def test_no_sample_far_token_level_defers(self):
        t16 = balanced_tables(16)
        doc = mk_doc([mk_point(16, "uniform", t16, [90.0, 100.0])])
        lo = self.install_doc(doc)
        self.assertIsNone(measured.no_sample(lo, 4096, E, 4))
        self.assertIsNone(measured.no_sample(lo, None, E, 4))
        self.assertIsNone(measured.no_sample(lo, 0, E, 4))

    def test_nearest_level_within_one_octave(self):
        t16 = balanced_tables(16)
        t128 = balanced_tables(128)
        doc = mk_doc([mk_point(16, "uniform", t16, [90.0, 100.0]),
                      mk_point(128, "uniform", t128, [100.0, 90.0])])
        lo = self.install_doc(doc)
        self.assertEqual(measured.no_sample(lo, 20, E, 4)[1], "A")   # nearest 16
        self.assertEqual(measured.no_sample(lo, 100, E, 4)[1], "B")  # nearest 128


class SummaryTests(unittest.TestCase):
    def test_summary_matches_independent_reference(self):
        rng = random.Random(20261206)
        for world in (1, 2, 4):
            for _ in range(20):
                counts = [rng.randint(1, 40) for _ in range(world)]
                tables = [[[(t * K + j + rng.randrange(E)) % E for j in range(K)]
                           for t in range(n)] for n in counts]
                vec = vec_from_topk(tables, world)
                got = measured.routing_summary(vec, E, world)
                hist = [0] * E
                rin = [0] * world
                uin = [0] * world
                epr = E // world
                for src, tab in enumerate(tables):
                    for row in tab:
                        hit = set()
                        for x in row:
                            hist[x] += 1
                            d = x // epr
                            if d != src:
                                rin[d] += 1
                                hit.add(d)
                        for d in hit:
                            uin[d] += 1
                rows = sum(counts) * K
                recv = [sum(hist[j * epr:(j + 1) * epr]) for j in range(world)]
                mean = rows / world
                exp = (float(rows), max(hist) / rows,
                       sum(1 for j in range(world)
                           for m in hist[j * epr:(j + 1) * epr] if m > 0) / (world * epr),
                       max(recv) / mean, min(recv) / mean,
                       sum(rin) / rows, sum(uin) / max(1, sum(rin)))
                for a, b in zip(got, exp):
                    self.assertAlmostEqual(a, b, places=12)


class EngineTests(MeasuredTestBase):
    def _profile_path(self):
        p = Path(self.tmp) / "op.json"
        cm.save_json(make_profile().to_dict(), p)
        return p

    def test_cross_rank_consistency_with_unequal_local_tokens(self):
        tables = balanced_tables(1024)
        doc = mk_doc([mk_point(1024, "uniform", tables, [100.0, 90.0])])
        write_table(self.tmp, doc)
        path = self._profile_path()
        s = make_selector(path)
        counts = [100, 256, 300, 368]
        bufs = [FakeBuffer(uniform_topk(n), E, 4, r) for r, n in enumerate(counts)]
        glob = global_routing_vec(feat, bufs, counts)
        outs = []
        with install(all_reduce=lambda v, op=None, group=None: v.copy_(glob)):
            for r in range(4):
                s.select(bufs[r], counts[r], MMA, num_global_tokens=1024)
                outs.append(s.select(bufs[r], counts[r], MMA, num_global_tokens=1024))
        self.assertEqual(len({o.variant for o in outs}), 1)
        self.assertEqual(len({o.config for o in outs}), 1)
        self.assertTrue(all(o.source == "measured" for o in outs))
        self.assertEqual(outs[0].variant, "B")

    def test_no_sample_first_steps_use_table(self):
        t256 = balanced_tables(256)
        doc = mk_doc([mk_point(256, "uniform", t256, [90.0, 100.0])])
        write_table(self.tmp, doc)
        path = self._profile_path()
        s = make_selector(path)
        buf = FakeBuffer(uniform_topk(64), E, 4, 0)
        with install(all_reduce=lambda v, op=None, group=None: None):
            got = s.select(buf, 64, MMA, num_global_tokens=256)
        self.assertEqual(got.source, "measured_nosample")
        self.assertEqual(got.variant, "A")

    def test_decode_bins_split_by_token_level(self):
        t16 = balanced_tables(16)
        t128 = balanced_tables(128)
        doc = mk_doc([mk_point(16, "uniform", t16, [90.0, 100.0]),
                      mk_point(128, "uniform", t128, [100.0, 90.0])])
        write_table(self.tmp, doc)
        path = self._profile_path()
        s = make_selector(path)
        buf = FakeBuffer(uniform_topk(4), E, 4, 0)
        with install(all_reduce=lambda v, op=None, group=None: None):
            a = s.select(buf, 4, MMA, num_global_tokens=16)
            b = s.select(buf, 32, MMA, num_global_tokens=128)
            a2 = s.select(buf, 4, MMA, num_global_tokens=16)
        self.assertEqual(a.source, "measured_decode")
        self.assertEqual((a.variant, b.variant), ("A", "B"))
        self.assertEqual(a2.config, a.config)

    def test_formula_path_untouched_without_table(self):
        path = self._profile_path()
        s = make_selector(path)
        buf = FakeBuffer(uniform_topk(64), E, 4, 0)
        with install(all_reduce=lambda v, op=None, group=None: None):
            first = s.select(buf, 64, MMA)
            got = s.select(buf, 64, MMA)
            dec = s.select(buf, 4, MMA, num_global_tokens=16)
        self.assertEqual(first.source, "compiled_default")
        self.assertEqual(got.source, "costmodel")
        self.assertEqual(dec.source, "decode_fixed")

    def test_far_token_engine_defers_to_cost_model(self):
        tables = balanced_tables(1024)
        doc = mk_doc([mk_point(1024, "uniform", tables, [100.0, 90.0])])
        write_table(self.tmp, doc)
        path = self._profile_path()
        s = make_selector(path)
        # Sample at S=1024, then query a token count 16x away: outside the measured
        # span the engine defers to the calibrated cost model (not compiled_default).
        bufs = [FakeBuffer(uniform_topk(256), E, 4, r) for r in range(4)]
        glob = global_routing_vec(feat, bufs, [256] * 4)
        with install(all_reduce=lambda v, op=None, group=None: v.copy_(glob)):
            s.select(bufs[0], 256, MMA, num_global_tokens=1024)
            s.select(bufs[0], 256, MMA, num_global_tokens=1024)
            far = s.select(bufs[0], 256, MMA, num_global_tokens=16384)
        self.assertEqual(far.source, "costmodel")
        self.assertIsNotNone(far.variant)

    def test_zero_row_decode_prefers_the_measured_table_over_the_formula_guard(self):
        # global_tokens * K = 4 < E = 8, so a never-sampled decode synthesises zero rows
        # per expert.  The formula path must not rank there (it is extrapolation), but a
        # measured table holds real timings at that level and must still be consulted.
        doc = mk_doc([mk_point(2, "uniform", balanced_tables(2), [90.0, 100.0])])
        write_table(self.tmp, doc)
        path = self._profile_path()
        buf = FakeBuffer(uniform_topk(1), E, 4, 0)
        with install(all_reduce=lambda v, op=None, group=None: None):
            got = make_selector(path).select(buf, 1, MMA, num_global_tokens=2)
            self.assertEqual(got.source, "measured_decode")
            self.assertEqual(got.variant, "A")
            measured.set_enabled(False)
            try:
                bare = make_selector(path).select(buf, 1, MMA, num_global_tokens=2)
            finally:
                measured.set_enabled(True)
        self.assertEqual(bare.source, "decode_fixed")
        self.assertIsNone(bare.variant)
        self.assertEqual(bare.config, cfgmod.COMPILED_DEFAULT_CONFIG)


if __name__ == "__main__":
    unittest.main()
