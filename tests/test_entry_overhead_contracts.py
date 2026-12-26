"""CPU contracts for the per-call overhead of the public ``weave_mega_moe`` entry.

GOAL_ENTRYFIX: on the H20 8-rank default entry (no ``WEAVE_*`` env, an accepted
cost-model profile) every call used to recompute the routing features, issue one
cross-rank ``all_reduce`` and one D2H copy inside the timed window (feat/ar = 1/1
per call, 35b S16 144.8 us vs 54.5 us with the selection pre-resolved).

The selector-level budgets are pinned in ``test_runtime_selector.py``; these
contracts drive the **public entry point** itself on both dispatch paths (SM90
``fp8xfp8`` and SM100 ``fp8xfp4``) and count, per call:

  * feature extraction passes (``BatchedFeaturePipeline.extract``),
  * cross-rank ``all_reduce`` calls,
  * D2H copies (one per ``flush`` / ``flush_async`` / ``flush_slice``),
  * host reads of the copied sample (``cpu_slice``),
  * first-call plan agreement exchanges (``all_gather_object``).

Steady state (same shape, consecutive calls) must amortize the sample over
``RECOMPUTE_N`` steps: at most one extract / one collective / one D2H per
``RECOMPUTE_N`` calls, and zero on every other call.  The last test is the
negative control: with the period collapsed to 1 the same counters reproduce the
reported 1/1 per call, so the budget assertions above cannot pass vacuously.

No CUDA and no ``_C``: buffers are CPU torch tensors, the EP group is a double and
``all_reduce`` is replaced by the exact cross-rank sum of the real extraction code.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _entry_overhead_helpers import (  # noqa: E402
    B200,
    H20,
    WORLD,
    EntryHarness,
    EntryOverheadBase,
    cfgmod,
    per,
    uniform_topk,
)


class EntryOverheadTests(EntryOverheadBase, unittest.TestCase):
    def _steady_state_budget(self, mma, hw, *, hint=None, calls=100, sites=1):
        n = per.RECOMPUTE_N
        budget = calls // n + 2
        with EntryHarness(self.tmp, mma, hw) as h:
            per_call = []
            for _ in range(calls):
                for site in range(sites):
                    deltas = [d for _, d in h.forward(site=site, hint=hint)]
                    per_call.append(tuple(sum(x) for x in zip(*deltas)))
            # Every rank runs its own selector, so the counters sum over the EP group:
            # one collective per step is ``ranks`` calls, one per participating rank.
            r = h.ranks
            total_feat, total_ar, total_d2h, total_reads, total_ag = h.cnt.snapshot()
            for name, total in (("feat", total_feat), ("all_reduce", total_ar),
                                ("d2h", total_d2h), ("reads", total_reads)):
                self.assertEqual(total % r, 0, f"{mma} {name}={total} differs across ranks")
            self.assertLessEqual(total_feat // r, budget * sites, f"{mma} feat={total_feat}")
            self.assertLessEqual(total_ar // r, budget, f"{mma} all_reduce={total_ar}")
            self.assertLessEqual(total_d2h // r, budget, f"{mma} d2h={total_d2h}")
            self.assertEqual(total_d2h, total_ar, "every collective carries exactly one D2H copy")
            self.assertEqual(total_ag, r, "plan agreement must be exchanged once per rank")
            self.assertEqual(h.dispatches, calls * sites * h.ranks)
            quiet = [d for d in per_call if d[0] == 0 and d[1] == 0 and d[2] == 0]
            self.assertGreaterEqual(len(quiet), calls * sites - 2 * budget * sites,
                                    f"{mma}: only {len(quiet)}/{calls * sites} calls were op-free")
            for d in per_call:
                self.assertEqual(d[0] % r, 0, f"{mma} per-call extract differs across ranks {d}")
                self.assertLessEqual(d[0] // r, sites, f"{mma} per-call extract {d}")
                self.assertLessEqual(d[1] // r, 1, f"{mma} per-call all_reduce {d}")
                self.assertLessEqual(d[2] // r, 1, f"{mma} per-call D2H {d}")
            self.assertTrue(all(s.source in ("costmodel", "compiled_default")
                                for s, _ in h.forward(hint=hint)), "selection must stay on the cost model")
            return h, per_call

    def test_sm90_default_entry_amortizes_the_sample(self):
        self._steady_state_budget("fp8xfp8", H20)

    def test_sm100_default_entry_amortizes_the_sample(self):
        self._steady_state_budget("fp8xfp4", B200)

    def test_sm90_default_entry_with_global_token_hint(self):
        self._steady_state_budget("fp8xfp8", H20, hint=64 * WORLD)

    def test_sm100_default_entry_with_global_token_hint(self):
        self._steady_state_budget("fp8xfp4", B200, hint=64 * WORLD)

    def test_multi_site_entry_batches_one_collective_per_step(self):
        for mma, hw in (("fp8xfp8", H20), ("fp8xfp4", B200)):
            with self.subTest(mma=mma):
                self._steady_state_budget(mma, hw, sites=3)

    def test_decode_sized_entry_never_samples(self):
        for mma, hw in (("fp8xfp8", H20), ("fp8xfp4", B200)):
            with self.subTest(mma=mma), EntryHarness(self.tmp, mma, hw, tokens=[8] * WORLD) as h:
                for _ in range(50):
                    sels = [s for s, _ in h.forward(hint=8 * WORLD)]
                self.assertEqual(h.cnt.snapshot(), (0, 0, 0, 0, WORLD), h.cnt.snapshot())
                self.assertTrue(all(s.source == "decode_fixed" for s in sels))
                self.assertEqual(len({s.config.cache_key() for s in sels}), 1)

    def test_entry_extracts_after_the_kernel_not_before(self):
        """defer_sample=True: an extract step must run dispatch -> extract -> flush."""
        for mma, hw in (("fp8xfp8", H20), ("fp8xfp4", B200)):
            with self.subTest(mma=mma), EntryHarness(self.tmp, mma, hw) as h:
                for _ in range(2 * per.RECOMPUTE_N + per.CONSUME_LAG + 2):
                    h.forward()
                steps = {st for kind, st in h.cnt.order if kind == "extract"}
                self.assertTrue(steps, "no extract step observed")
                for st in sorted(steps):
                    kinds = [k for k, s in h.cnt.order if s == st]
                    self.assertIn("dispatch", kinds, kinds)
                    self.assertLess(kinds.index("dispatch"), kinds.index("extract"),
                                    f"step {st}: {kinds}")
                flush_steps = {st for kind, st in h.cnt.order
                               if kind in ("flush", "flush_async", "flush_slice")}
                # The very first sample is consumed on the step after its extract (the
                # site count is not established yet, so record_sample cannot batch it);
                # every later flush rides its own extract step.
                allowed = steps | {min(steps) + 1}
                self.assertTrue(flush_steps <= allowed,
                                f"flush on a non-extract step: {sorted(flush_steps - allowed)}")

    def test_every_rank_selects_the_same_config_on_uneven_shares(self):
        """Unequal per-rank token counts must still resolve one identical config per step."""
        for mma, hw in (("fp8xfp8", H20), ("fp8xfp4", B200)):
            with self.subTest(mma=mma), \
                    EntryHarness(self.tmp, mma, hw, tokens=[96, 64, 32, 64]) as h:
                for step in range(40):
                    if step == 20:
                        for r, buf in enumerate(h.buffers):
                            buf.set_topk(uniform_topk([128, 32, 64, 32][r], hot=2))
                    sels = [s for s, _ in h.forward()]
                    keys = {(s.source, s.variant, s.config.cache_key(), s.sample_step) for s in sels}
                    self.assertEqual(len(keys), 1, f"{mma} step {step}: ranks diverged {keys}")

    def test_graph_capture_replays_the_pinned_config_without_collectives(self):
        for mma, hw in (("fp8xfp8", H20), ("fp8xfp4", B200)):
            with self.subTest(mma=mma), EntryHarness(self.tmp, mma, hw) as h:
                eager = [s for s, _ in h.forward(hint=64 * WORLD)]
                before = h.cnt.snapshot()
                captured = [s for s, _ in h.forward(hint=64 * WORLD, capture=True)]
                self.assertEqual(h.cnt.delta(before), (0, 0, 0, 0, 0))
                for a, b in zip(eager, captured):
                    self.assertEqual(b.source, "graph_pinned")
                    self.assertEqual(a.config.cache_key(), b.config.cache_key())

    def test_sync_mode_keeps_the_same_periodic_budget(self):
        for mma, hw in (("fp8xfp8", H20), ("fp8xfp4", B200)):
            with self.subTest(mma=mma), \
                    EntryHarness(self.tmp, mma, hw, lag=0, sync=True) as h:
                for _ in range(100):
                    h.forward()
                budget = (100 // per.RECOMPUTE_N + 2) * h.ranks
                f, ar, d2h, _reads, ag = h.cnt.snapshot()
                self.assertLessEqual(f, budget, f"{mma} sync feat={f}")
                self.assertLessEqual(ar, budget, f"{mma} sync all_reduce={ar}")
                self.assertLessEqual(d2h, budget, f"{mma} sync d2h={d2h}")
                self.assertEqual(ag, h.ranks)

    def test_a_one_off_other_site_key_does_not_freeze_the_step_counter(self):
        """A probe under a different site key must not turn every later call into a sample.

        The forward boundary used to be pinned to the first-ever site, so a one-off
        ``select(site=0)`` followed by ``weave_mega_moe(site=None)`` froze ``step`` at 0:
        every call became an extract step, the batched flush never fired (default path,
        compiled_default forever) or fired per call (lag=0, feat/ar/d2h = 1/1/1).
        """
        n = per.RECOMPUTE_N
        budget = 100 // n + 2
        for mma, hw in (("fp8xfp8", H20), ("fp8xfp4", B200)):
            for lag, sync in ((1, False), (0, True)):
                with self.subTest(mma=mma, lag=lag), \
                        EntryHarness(self.tmp, mma, hw, lag=lag, sync=sync) as h:
                    h.call(0, site="one_off_probe")
                    for _ in range(100):
                        h.forward()
                    f, ar, d2h, _reads, _ag = h.cnt.snapshot()
                    r = h.ranks
                    self.assertLessEqual(f // r, budget + 1, f"{mma} lag={lag} feat={f}")
                    self.assertLessEqual(ar // r, budget + 1, f"{mma} lag={lag} ar={ar}")
                    self.assertLessEqual(d2h // r, budget + 1, f"{mma} lag={lag} d2h={d2h}")
                    last = [s for s, _ in h.forward()]
                    self.assertTrue(all(s.source == "costmodel" for s in last),
                                    f"{mma} lag={lag}: never consumed a sample "
                                    f"{[s.source for s in last]}")

    def test_explicit_config_entry_issues_zero_collectives(self):
        """Production explicit-config dispatch must issue zero all_gather_object calls."""
        for mma, hw in (("fp8xfp8", H20), ("fp8xfp4", B200)):
            cfg = cfgmod.WeaveConfig.from_env(
                {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "32"}
                if mma == "fp8xfp8"
                else {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "64:16:128"})
            with self.subTest(mma=mma), EntryHarness(self.tmp, mma, hw) as h:
                for _ in range(20):
                    sels = [s for s, _ in h.forward(config=cfg, hint=64 * WORLD)]
                self.assertEqual(h.cnt.snapshot(), (0, 0, 0, 0, 0),
                                 f"{mma} explicit config issued unexpected ops: {h.cnt.snapshot()}")
                self.assertTrue(all(s.source == "explicit" for s in sels))

    def test_negative_control_per_call_resampling_reproduces_one_one(self):
        """With the sampling period collapsed to 1 the counters see feat/ar = 1/1 per call.

        This is the reported default-entry defect: it proves the budget assertions
        above are measuring the per-call re-selection, not a stubbed-out path.
        """
        for mma, hw in (("fp8xfp8", H20), ("fp8xfp4", B200)):
            with self.subTest(mma=mma), EntryHarness(self.tmp, mma, hw) as h, \
                    mock.patch.object(per, "RECOMPUTE_N", 1), \
                    mock.patch.object(per, "CONSUME_LAG", 0):
                for _ in range(per.CONSUME_LAG + 2):
                    h.forward()
                deltas = []
                for _ in range(20):
                    deltas.append([d for _, d in h.forward()])
                for per_rank in deltas:
                    for d in per_rank:
                        self.assertEqual((d[0], d[1], d[2]), (1, 1, 1),
                                         f"{mma}: expected the 1/1 defect, got {d}")


if __name__ == "__main__":
    raise SystemExit(unittest.main())
