"""Periodic recompute, deferred side-stream and decode/prefill transition tests."""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _runtime_selector_helpers import (  # noqa: E402
    E, FakeBuffer, M, MMA, cfgmod, feat, fill_group_sum, global_routing_vec, install, make_profile,
    make_selector, skewed_topk, uniform_topk, write_profile,
)


class SelectorTests(unittest.TestCase):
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
                if not (isinstance(obj, str) and obj.startswith("mode=")):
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

    def test_known_sites_tracks_active_forward_not_lifetime_sites(self):
        # Calling a one-off warmup site (None) before steady-state site=0 must NOT
        # pin known_sites to len(b.sites)==2 and stall post-kernel flush_async() until
        # CONSUME_LAG.
        N = M["periodic"].RECOMPUTE_N
        with tempfile.TemporaryDirectory() as tmp:
            s = make_selector(write_profile(tmp, make_profile()), lag=1)
            buf = FakeBuffer(uniform_topk(512), E, 4, 0)
            glob = global_routing_vec(feat, [buf] * 4, [512] * 4)
            with install(all_reduce=lambda v, op=None, group=None: fill_group_sum(v, glob, 4, E + 2 * 4)):
                # One-off warmup site=None
                s.select(buf, 512, MMA, site=None, num_global_tokens=2048, defer_sample=True)
                s.record_sample(buf, 512, site=None)
                # Steady-state site=0 across a full recompute cycle
                for _ in range(N + 2):
                    s.select(buf, 512, MMA, site=0, num_global_tokens=2048, defer_sample=True)
                    s.record_sample(buf, 512, site=0)
            b = s._periodic._bufs[buf]
            self.assertEqual(len(b.sites), 2)
            self.assertEqual(b.known_sites, 1)
            # Extract at step==N must have flushed immediately post-kernel!
            self.assertEqual(b.flushed_for_step, N)

            # Expanding active sites 1 -> 2 in a later forward resets known_sites
            # so site=0 does NOT prematurely flush before site=1 completes.
            buf2 = FakeBuffer(uniform_topk(512), E, 4, 0)
            s2 = make_selector(write_profile(tmp, make_profile()), lag=1)
            with install(all_reduce=lambda v, op=None, group=None: fill_group_sum(v, glob, 4, E + 2 * 4)):
                s2.select(buf2, 512, MMA, site=0, num_global_tokens=2048, defer_sample=True)
                s2.record_sample(buf2, 512, site=0)
                # Next forward adds site=1 (1 -> 2 expansion)
                s2.select(buf2, 512, MMA, site=0, num_global_tokens=2048, defer_sample=True)
                s2.record_sample(buf2, 512, site=0)
                s2.select(buf2, 512, MMA, site=1, num_global_tokens=2048, defer_sample=True)
                s2.record_sample(buf2, 512, site=1)
                for _ in range(N + 1):
                    s2.select(buf2, 512, MMA, site=0, num_global_tokens=2048, defer_sample=True)
                    s2.record_sample(buf2, 512, site=0)
                    s2.select(buf2, 512, MMA, site=1, num_global_tokens=2048, defer_sample=True)
                    s2.record_sample(buf2, 512, site=1)
            b2 = s2._periodic._bufs[buf2]
            self.assertEqual(b2.known_sites, 2)
            self.assertEqual(b2.flushed_for_step, N)

    def test_h3_identical_routing_sample_reuse_and_invalidation(self):
        """H3 (Astra R21): bit-identical all-reduced routing samples under the same
        deterministic hwmodel plan reuse cached predictions while refreshing
        sample_step/age, and recompute immediately when any routing count changes."""
        from unittest import mock

        per = M["periodic"]
        N = per.RECOMPUTE_N
        L = per.CONSUME_LAG
        eng = per.PeriodicEngine()
        buf = FakeBuffer(uniform_topk(256), E, 1, 0)
        v_a = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "32"})
        v_b = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64"})
        loaded = types.SimpleNamespace(
            variant_list=(v_a, v_b),
            coeff_table=types.SimpleNamespace(names=("v32", "v64"), default_idx=-1),
            hwmodel={"table": object(), "guard_residual": 0.0},
            profile=types.SimpleNamespace(model={"K": 2, "mma_type": "fp8xfp8"}),
            path_str="hwm.json",
        )
        calls = []

        def _fake_sel(ld, vec, e_cnt, w_cnt, gtok, cap=0, scale=1.0):
            vals = vec.tolist() if hasattr(vec, "tolist") else list(vec)
            calls.append(tuple(vals))
            idx = 0 if vals[0] <= 128 else 1
            return idx, float(10.0 + idx), ld.coeff_table.names[idx]

        with install(), mock.patch.object(per, "_select_vec", side_effect=_fake_sel):
            # Step 0..N+L: first sample consumed at step 1 (1 _select_vec call),
            # second identical sample extracted at step N and consumed at step N+L
            # -> MUST reuse cached prediction (still 1 _select_vec call) with updated sample_step=N!
            last = None
            for step in range(N + L + 1):
                last = eng.select(buf, 0, 256, 256, loaded, lag=1, defer_sample=True)
                eng.record_sample(buf, 0, 256)
            self.assertEqual(len(calls), 1)
            self.assertEqual(last[2], "v32")
            self.assertEqual(last[5], N)  # refreshed sample_step!

            # Change routing at step 2*N -> consume at 2*N+L MUST recompute!
            for step in range(N + L + 1, 2 * N + L + 1):
                if step >= 2 * N:
                    buf.set_topk(skewed_topk(256))
                last = eng.select(buf, 0, 256, 256, loaded, lag=1, defer_sample=True)
                eng.record_sample(buf, 0, 256)
            self.assertEqual(len(calls), 2)
            self.assertEqual(last[2], "v64")
            self.assertEqual(last[5], 2 * N)

        # Also verify the real-torch memoryview equality fast path detects 1-bin changes.
        import torch
        t1 = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
        t2 = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
        t3 = torch.tensor([1, 2, 3, 5], dtype=torch.int32)
        self.assertTrue(per._routing_vec_equal(t1, t2))
        self.assertFalse(per._routing_vec_equal(t1, t3))


class TestDecodeCacheInvalidation(unittest.TestCase):
    @staticmethod
    def _choose(loaded, vec, e, w, tokens, cap=0, scale=1.0):
        vals = vec.tolist() if hasattr(vec, "tolist") else list(vec)
        idx = int(len(set(vals[:e])) > 1)
        return idx, float(vals[0]), ("balanced", "skewed")[idx]

    @staticmethod
    def _prefill(s, buf, count):
        for _ in range(count):
            s.select(buf, 256, MMA, site=0, num_global_tokens=2048, defer_sample=True)
            s.record_sample(buf, 256, site=0)

    @staticmethod
    def _decode(s, buf):
        return s.select(buf, 16, MMA, site=0, num_global_tokens=64, defer_sample=True)

    def test_recompute_invalidates_cached_sample_based_decode(self):
        from unittest import mock
        from weave_moe.mega import hostfast as hf
        per = M["periodic"]
        with tempfile.TemporaryDirectory() as tmp:
            s = make_selector(write_profile(tmp, make_profile()), lag=1)
            buf = FakeBuffer(uniform_topk(256), E, 1, 0)
            cur = [global_routing_vec(feat, [buf] * 4, [256] * 4)]
            with install(all_reduce=lambda v, op=None, group=None: (
                    fill_group_sum(v, cur[0], 4, E + 2 * 4))), \
                    mock.patch.object(per, "_select_vec", side_effect=self._choose), \
                    mock.patch.object(hf, "_step", None):
                self._prefill(s, buf, 2)
                first = self._decode(s, buf)
                buf.set_topk(skewed_topk(256))
                cur[0] = global_routing_vec(feat, [buf] * 4, [256] * 4)
                self._prefill(s, buf, per.RECOMPUTE_N + per.CONSUME_LAG)
                refreshed = self._decode(s, buf)
            self.assertEqual(first.variant, "balanced")
            self.assertEqual(refreshed.variant, "skewed")

    def test_drop_invalidates_python_and_cpp_mirror_decode_cache(self):
        from unittest import mock
        from weave_moe.mega import hostfast as hf
        per = M["periodic"]
        mirror = {}

        def fake_sync(bid, sid, buf_t, site_t):
            mirror.clear()
            mirror.update(dict(site_t[10]))

        def fake_step(bid, sid, nt, g, recompute_n, consume_lag):
            if 0 <= g <= per.DECODE_GLOBAL_TOKENS:
                bucket = per._token_bucket(g, E, 1)
                packed = 1000 + bucket * 1024 + per._token_bin(g)
                return mirror.get(bucket, mirror.get(packed, -1))
            return -1

        with tempfile.TemporaryDirectory() as tmp:
            s = make_selector(write_profile(tmp, make_profile()), lag=1)
            buf = FakeBuffer(skewed_topk(256), E, 1, 0)
            glob = global_routing_vec(feat, [buf] * 4, [256] * 4)
            with install(all_reduce=lambda v, op=None, group=None: (
                    fill_group_sum(v, glob, 4, E + 2 * 4))), \
                    mock.patch.object(per, "_select_vec", side_effect=self._choose), \
                    mock.patch.object(hf, "_step", fake_step), \
                    mock.patch.object(hf, "_sync", fake_sync), \
                    mock.patch.object(hf, "_sync_scalars", lambda *a: None), \
                    mock.patch.object(hf, "_sync_record", lambda *a: None), \
                    mock.patch.object(hf, "_pull", lambda bid: None):
                self._prefill(s, buf, 2)
                sampled = self._decode(s, buf)
                st = s._periodic._bufs[buf].sites[0]
                self.assertTrue(st.decode)
                s._periodic._drop_sample(st)
                self._prefill(s, buf, 1)
                after_drop = self._decode(s, buf)
            self.assertEqual(sampled.variant, "skewed")
            self.assertEqual(after_drop.variant, "balanced")


if __name__ == "__main__":
    unittest.main()
