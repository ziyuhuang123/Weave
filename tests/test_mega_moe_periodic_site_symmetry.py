"""The periodic sampling step must advance for a forward whose first site is decode-sized.

``PeriodicEngine.select`` used to advance ``b.step`` only at the first-registered site
and only when that call was not a decode step. A buffer whose first site is always
decode-sized therefore never advanced ``step`` at all: ``is_extract`` stayed true
forever, ``is_recompute`` never fired, and every *other* site on that buffer -- including
prefill-sized ones with a usable profile -- ran compiled_default for the whole run.

Measured before the fix (2 ranks, 40 forwards, site "a" 128 global tokens = decode,
site "b" 8192 = prefill): 0 collectives on both ranks,
``{'a': {'decode_fixed': 40}, 'b': {'compiled_default': 40}}``.
After: 3 collectives, ``{'a': {'decode_fixed': 40}, 'b': {'compiled_default': 1,
'costmodel': 39}}``.

The step now advances on the first non-decode call of the forward. Decode-only forwards
still do not advance, which is what keeps the prefill/decode interleave fix working: the
single-site 1:1 interleave below still yields exactly the distribution measured on B300
EP4 (``compiled_default: 1, decode_fixed: 100, costmodel: 99``).

Torch-free: uses the doubles in ``weave_test_doubles``.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from weave_test_doubles import FakeBuffer, install, load_mega  # noqa: E402

E, K, H, I, MMA = 8, 2, 64, 32, "fp8xfp4"
WORLD = 2


def _profile_dict(hw_id):
    return {
        "schema": "weave_costmodel_op/v1",
        "hw_id": hw_id,
        "model": {"E": E, "K": K, "H": H, "I": I, "shared": 0, "mma_type": MMA, "ep": WORLD},
        "base_env": {},
        "method": {},
        "variants": [
            {"name": "bm64", "env": {"WEAVE_GEMM1_CONFIG": "64:16:128"}, "block_m": 64,
             "t0_us": 4.0, "tau_us": 10.0, "gamma_us": 0.05},
            {"name": "bm96", "env": {"WEAVE_GEMM1_CONFIG": "96:16"}, "block_m": 96,
             "t0_us": 4.0, "tau_us": 12.0, "gamma_us": 0.05},
        ],
    }


def _run(calls_for_rank, steps, lag=1, probe_site=None):
    """Drive one in-process rank per entry; return (collective_count, per-site sources).

    ``calls_for_rank[rank]`` is a list of ``(site, local_tokens, num_global_tokens)``
    replayed every forward. ``probe_site`` issues one extra select under a site key that
    is never called again, on every rank, before the steady-state loop.
    """
    mods = load_mega()
    cm, cfgmod, fp, selmod = (mods["costmodel"], mods["config"], mods["fingerprint"],
                              mods["selector"])
    hw = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, WORLD)
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "op.json"
        cm.save_json(_profile_dict(hw.hw_id), path)
        for rank, calls in enumerate(calls_for_rank):
            counter = [0]
            sources = {}

            def all_reduce(vec, op=None, group=None, _c=counter):
                _c[0] += 1

            env = cfgmod.StartupEnv(costmodel_file=str(path), costmodel_lag=lag)
            selector = selmod.RuntimeSelector(startup_env=env,
                                              hw_querier=lambda ep, device=None: hw)
            buf = FakeBuffer([[0] * K], E, WORLD, rank, hidden=H, intermediate_hidden=I)
            with install(all_reduce=all_reduce):
                if probe_site is not None:
                    selector.select(buf, 64, MMA, site=probe_site,
                                    num_global_tokens=64 * WORLD, defer_sample=True)
                    selector.record_sample(buf, 64, site=probe_site)
                for _ in range(steps):
                    for site, tokens, num_global in calls:
                        buf.set_topk([[0] * K for _ in range(max(1, tokens))])
                        got = selector.select(buf, tokens, MMA, site=site,
                                              num_global_tokens=num_global, defer_sample=True)
                        selector.record_sample(buf, tokens, site=site)
                        per_site = sources.setdefault(site, {})
                        per_site[got.source] = per_site.get(got.source, 0) + 1
            out.append((counter[0], sources))
    return out


def _prefill(site, tokens):
    return (site, tokens, tokens * WORLD)


class PeriodicStepAdvanceTests(unittest.TestCase):
    def test_a_decode_first_site_does_not_starve_the_prefill_sites(self):
        calls = [("a", 64, 128), _prefill("b", 4096)]
        results = _run([calls, calls], steps=40)
        for count, sources in results:
            self.assertGreater(count, 0, "the prefill site never sampled")
            self.assertEqual(sources["a"], {"decode_fixed": 40})
            self.assertEqual(sources["b"].get("costmodel", 0), 39, sources)
            self.assertEqual(sources["b"].get("compiled_default", 0), 1, sources)
        self.assertEqual(results[0][0], results[1][0], results)

    def test_prefill_first_and_both_prefill_controls_are_unchanged(self):
        for calls in ([_prefill("a", 4096), ("b", 64, 128)],
                      [_prefill("a", 1024), _prefill("b", 4096)]):
            results = _run([calls, calls], steps=40)
            self.assertEqual(results[0][0], results[1][0], (calls, results))
            self.assertGreater(results[0][0], 0, calls)
            self.assertEqual(results[0][1]["a"].get("costmodel", 0), 39, (calls, results))

    def test_single_site_interleave_keeps_the_measured_ep4_distribution(self):
        # 1:1 prefill (2048 global) / decode (64 global), 200 forwards -- the pattern
        # verified on B300 EP4. Decode must stay collective-free and every prefill from
        # the second on must use the cost model.
        results = []
        for rank in range(WORLD):
            calls = [[("a", 1024, 2048)], [("a", 32, 64)]]
            mods = load_mega()
            cm, cfgmod, fp, selmod = (mods["costmodel"], mods["config"],
                                      mods["fingerprint"], mods["selector"])
            hw = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472,
                                        126 * 2 ** 20, WORLD)
            counter = [0]
            sources = {}
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "op.json"
                cm.save_json(_profile_dict(hw.hw_id), path)
                env = cfgmod.StartupEnv(costmodel_file=str(path), costmodel_lag=1)
                selector = selmod.RuntimeSelector(startup_env=env,
                                                  hw_querier=lambda ep, device=None: hw)
                buf = FakeBuffer([[0] * K], E, WORLD, rank, hidden=H, intermediate_hidden=I)
                with install(all_reduce=lambda v, op=None, group=None: counter.__setitem__(
                        0, counter[0] + 1)):
                    for step in range(200):
                        site, tokens, num_global = calls[step % 2][0]
                        buf.set_topk([[0] * K for _ in range(max(1, tokens))])
                        got = selector.select(buf, tokens, MMA, site=site,
                                              num_global_tokens=num_global, defer_sample=True)
                        selector.record_sample(buf, tokens, site=site)
                        sources[got.source] = sources.get(got.source, 0) + 1
            results.append((counter[0], sources))
        for count, sources in results:
            self.assertEqual(sources, {"compiled_default": 1, "decode_fixed": 100,
                                       "costmodel": 99}, sources)
        self.assertEqual(results[0][0], results[1][0], results)

    def test_symmetric_site_sets_issue_the_same_collective_count(self):
        for calls in ([_prefill("a", 1024), _prefill("b", 4096)],
                      [_prefill("a", 1024)],
                      [("a", 64, 128), _prefill("b", 4096)]):
            results = _run([calls, calls], steps=40)
            self.assertEqual(results[0][0], results[1][0], (calls, results))

    def test_the_step_advance_tolerates_rank_local_site_differences(self):
        # These all used to be suspected desync triggers; measured after the fix they
        # issue the same collective count on both ranks.
        base = [_prefill("a", 1024), _prefill("b", 4096)]
        variants = [
            [("a", 64, 128), _prefill("b", 4096)],          # first site decode-sized
            [_prefill("a", 1024)],                          # one fewer site
            base + [_prefill("c", 2048)],                   # one extra site
            [_prefill("b", 4096), _prefill("a", 1024)],     # reversed order
        ]
        for other in variants:
            results = _run([base, other], steps=40)
            self.assertEqual(results[0][0], results[1][0], (other, results))

    def test_a_symmetric_one_off_probe_keeps_ranks_in_lockstep(self):
        """A one-off select under a site key that is never called again must not desync ranks.

        The forward boundary used to be pinned to the first-ever site, so such a probe froze
        ``step`` at 0 on every rank: the prefill sites ran compiled_default for the whole run
        and issued no collective at all. Detecting the boundary by a repeated site call makes
        the probe cost one extra forward on every rank equally, so the collective counts stay
        symmetric and the cost model still serves the prefill sites.
        """
        for calls in ([_prefill("a", 1024)],
                      [_prefill("a", 1024), _prefill("b", 4096)],
                      [("a", 64, 128), _prefill("b", 4096)]):
            plain = _run([calls, calls], steps=40)
            probed = _run([calls, calls], steps=40, probe_site="one_off_probe")
            self.assertEqual(probed[0][0], probed[1][0], (calls, probed))
            self.assertGreater(probed[0][0], 0, (calls, "the probe froze the step counter"))
            self.assertLessEqual(abs(probed[0][0] - plain[0][0]), 1, (calls, plain, probed))
            for (_count, sources), (_pc, plain_sources) in zip(probed, plain):
                got = sum(s.get("costmodel", 0) for s in sources.values())
                want = sum(s.get("costmodel", 0) for s in plain_sources.values())
                self.assertGreater(got, 0, (calls, sources))
                self.assertLessEqual(abs(got - want), 1, (calls, sources, plain_sources))

    def test_a_rank_local_global_token_hint_is_refused_on_every_rank(self):
        # num_global_tokens must be the *global* count. Passing this rank's share
        # scales the sampled features differently per rank, and with the bundled
        # b300 EP4 fp8xfp4 profile that really does pick different variants:
        # measured over 40 steps with hint 4096 on rank0 and 1024 on the others,
        # rank0 chose bm192 (WEAVE_GEMM1_CONFIG=192:32) while ranks 1-3 chose
        # bm64+rp2048 (64:16:128 + WEAVE_REG_PULL_BYTES=2048) on 39 of 40 steps.
        # The collective counts stayed equal, so nothing used to notice.
        from weave_test_doubles import all_gather_object_factory

        mods = load_mega()
        cm, cfgmod, fp, selmod = (mods["costmodel"], mods["config"], mods["fingerprint"],
                                  mods["selector"])
        hw = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, WORLD)
        calls = [_prefill("a", 1024)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "op.json"
            cm.save_json(_profile_dict(hw.hw_id), path)

            def drive(rank, hints, gather):
                env = cfgmod.StartupEnv(costmodel_file=str(path), costmodel_lag=1)
                selector = selmod.RuntimeSelector(startup_env=env,
                                                  hw_querier=lambda ep, device=None: hw)
                buf = FakeBuffer([[0] * K], E, WORLD, rank, hidden=H, intermediate_hidden=I)
                with install(all_reduce=lambda v, op=None, group=None: None,
                             all_gather_object=gather):
                    for step in range(4):
                        for i, (site, tokens, _) in enumerate(calls):
                            buf.set_topk([[0] * K for _ in range(tokens)])
                            selector.select(buf, tokens, MMA, site=site,
                                            num_global_tokens=hints[i], defer_sample=True)
                            selector.record_sample(buf, tokens, site=site)

            # rank0 passes the true global count; record the plan it contributes.
            contributed = []
            drive(0, [2048], all_gather_object_factory(calls=contributed))
            self.assertTrue(contributed)
            # rank1 passes its own share instead: the exchange must refuse it.
            try:
                drive(1, [1024], all_gather_object_factory(plans={0: contributed[0]}))
            except RuntimeError as exc:
                msg = str(exc)
            else:
                self.fail("a rank-local num_global_tokens hint was accepted")
            self.assertIn("num_global_tokens", msg)
            self.assertIn("rank0=", msg)
            self.assertIn("global_tokens=1024", msg)
            self.assertIn("global_tokens=2048", msg)

    def test_synchronous_mode_is_symmetric_for_identical_site_sets(self):
        for calls in ([_prefill("a", 1024), _prefill("b", 4096)], [_prefill("a", 1024)]):
            results = _run([calls, calls], steps=40, lag=0)
            self.assertEqual(results[0][0], results[1][0], (calls, results))
            self.assertGreater(results[0][0], 0, calls)

    @unittest.expectedFailure
    def test_synchronous_mode_issues_one_collective_per_local_site(self):
        # OPEN: lag=0 (WEAVE_COSTMODEL_LAG=0 / WEAVE_COSTMODEL_SYNC=1) takes the
        # flush_slice path, which all-reduces once per call site instead of once per
        # step. Measured (2 ranks, 40 forwards): symmetric 2 sites -> [6, 6];
        # rank1 with one site -> [6, 3]; rank1 with three sites -> [6, 9].
        # Under NCCL those mismatched counts hang. The default lag=1 batched flush
        # issues the same count for all three (tests above).
        base = [_prefill("a", 1024), _prefill("b", 4096)]
        for other in ([_prefill("a", 1024)], base + [_prefill("c", 2048)]):
            results = _run([base, other], steps=40, lag=0)
            self.assertEqual(results[0][0], results[1][0], (other, results))

    @unittest.expectedFailure
    def test_ranks_must_not_disagree_on_whether_a_forward_is_decode(self):
        # OPEN: num_global_tokens is supplied by the caller and must be a global
        # quantity. If one rank classifies the whole forward as decode while another
        # classifies it as prefill, only the latter advances ``step`` and samples:
        # measured 3 collectives vs 0, which under NCCL is a hang, not an error.
        # Nothing validates that the classification agrees across ranks.
        rank0 = [_prefill("a", 1024), _prefill("b", 4096)]
        rank1 = [("a", 64, 128), ("b", 32, 64)]
        results = _run([rank0, rank1], steps=40)
        self.assertEqual(results[0][0], results[1][0], results)


if __name__ == "__main__":
    unittest.main()
