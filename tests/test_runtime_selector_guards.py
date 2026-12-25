"""Capture, cross-rank agreement and steady-state collective guard tests."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _runtime_selector_helpers import (  # noqa: E402
    E, FakeBuffer, M, MEGA_DIR, MMA, cfgmod, feat, fp, install, make_profile, make_selector, sel,
    uniform_topk, write_profile,
)


class SelectorTests(unittest.TestCase):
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
                # Explicit pin() makes capture safe even before eager warmup, but only
                # with the COMPLETE tuple: an incomplete pin binds no bucket/precision/S
                # and is refused instead of letting capture accept any shape.
                pinned = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})
                with self.assertRaises(RuntimeError) as bad:
                    s.pin(buf, pinned, site=0)
                self.assertIn("Incomplete graph selection metadata", str(bad.exception))
                s.pin(buf, pinned, site=0, bucket=64, precision=MMA, num_global_tokens=256)
                with install(all_gather_object=lambda out, obj, group=None:
                             out.__setitem__(slice(None), [obj] * len(out))):
                    s.verify_pins(buf)
                got = s.select(buf, 64, MMA, site=0, num_global_tokens=256)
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
                s.select(buf, 64, MMA, site=3, num_global_tokens=256)
                pinned = s.select(buf, 64, MMA, site=3, num_global_tokens=256)
            self.assertEqual(pinned.source, "costmodel")
            real = sel._is_stream_capturing
            sel._is_stream_capturing = lambda b: True
            try:
                with install(all_reduce=lambda v, op=None, group=None: calls.append(1)):
                    during = s.select(buf, 64, MMA, site=3, num_global_tokens=256)
                    # R10: an un-warmed site must NOT silently fall back to
                    # compiled_default -- a peer capturing a warmed site would replay a
                    # different collective kernel and capture has no collective to catch it.
                    with self.assertRaises(RuntimeError) as ctx:
                        s.select(buf, 999, MMA, site=77)
                    self.assertIn("No pinned selection for this capture site", str(ctx.exception))
            finally:
                sel._is_stream_capturing = real
            self.assertEqual(during.source, "graph_pinned")
            self.assertEqual(during.config, pinned.config)
            # Only the step-1 batched flush issues a collective; step 0 extracts
            # locally and graph capture runs none.
            self.assertEqual(len(calls), 1)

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
            # Production default (WEAVE_LOCKSTEP_VERIFY=0): plan agreement runs once per
            # (buffer, mma_type) and steady-state eager calls issue ZERO lockstep gathers.
            plan_calls = [c for c in calls if not (isinstance(c, str) and c.startswith("mode="))]
            lock_calls = [c for c in calls if isinstance(c, str) and c.startswith("mode=")]
            self.assertEqual(len(plan_calls), 1, "plan agreement must be cached after first call")
            self.assertEqual(len(lock_calls), 0, "default hot path must not run per-step lockstep gathers")

            # Debug opt-in (WEAVE_LOCKSTEP_VERIFY=1): every eager call also performs the
            # per-step mode/plan/S lockstep exchange.
            calls_dbg = []
            with mock.patch.dict(os.environ, {"WEAVE_LOCKSTEP_VERIFY": "1"}):
                s_dbg = make_selector(path)
            with install(all_reduce=lambda v, op=None, group=None: None,
                         all_gather_object=all_gather_object_factory(calls=calls_dbg)):
                for _ in range(20):
                    s_dbg.select(buf, 64, MMA)
                for site in (1, 2, 3):
                    s_dbg.select(buf, 64, MMA, site=site)
            plan_dbg = [c for c in calls_dbg if not (isinstance(c, str) and c.startswith("mode="))]
            lock_dbg = [c for c in calls_dbg if isinstance(c, str) and c.startswith("mode=")]
            self.assertEqual(len(plan_dbg), 1, "plan agreement must stay cached under lockstep debug")
            self.assertEqual(len(lock_dbg), 23, "WEAVE_LOCKSTEP_VERIFY=1 performs one lockstep exchange per eager select")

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
                    if not (isinstance(obj, str) and obj.startswith("mode=")):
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


if __name__ == "__main__":
    unittest.main()
