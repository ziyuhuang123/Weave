"""The periodic engine must never host-block on a sample before CONSUME_LAG steps.

``periodic.CONSUME_LAG`` exists for a GPU-side reason, not a bookkeeping one: reading the
reduced host copy blocks until the GPU reaches the flush that produced it. At lag 1 the
wait ends with NOTHING queued beyond the sync point, so the launch queue is drained and
the GPU idles while the host rebuilds run-ahead. A few steps of lag leave kernels queued,
so the GPU never starves.

That is a per-call GPU bubble, invisible to a host-side Python profile and invisible to an
event window that starts with an empty queue. Measured on H20 (EP8) and B300 (EP4) with a
full-queue GPU-only window, integration was a constant ~+4.5 us / ~+7 us per call slower
than upstream at identical kernels and identical selected variants; bypassing the periodic
engine (pinned config, ``WEAVE_COSTMODEL=0``, or ``--direct``) removed it entirely.

The cause was the slot-identity guard reading the reduced lanes on the first step after a
flush. This test pins the invariant with an event that models a GPU BEHIND the host -- the
real steady state whenever kernel time exceeds host launch time. The torch-free doubles'
own event is always complete, so it cannot show this; here ``query()`` is False until a
host ``synchronize()``, and every such block is logged with its lag behind the flush.

Torch-free: no GPU, compiler or built extension needed.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from weave_test_doubles import FakeBuffer, install, load_mega  # noqa: E402

E, K, H, I, MMA = 256, 8, 2048, 512, "fp8xfp4"
WORLD, TOKENS = 8, 32
STEPS = 400


class _BehindEvent:
    """A GPU that has not reached the recorded point: query() False until a host block."""

    def __init__(self, log, state):
        self._log, self._state = log, state
        self._pending = False
        self._rec_step = -1

    def record(self, stream=None):
        self._pending = True
        self._rec_step = self._state["step"]

    def query(self):
        return not self._pending

    def synchronize(self):
        if self._pending:
            self._log.append((self._state["step"], self._state["step"] - self._rec_step))
        self._pending = False


def _profile_dict(hw_id):
    return {
        "schema": "weave_costmodel_op/v1", "hw_id": hw_id,
        "model": {"E": E, "K": K, "H": H, "I": I, "shared": 0, "mma_type": MMA, "ep": WORLD},
        "base_env": {}, "method": {},
        "variants": [
            {"name": "bm64", "env": {"WEAVE_GEMM1_CONFIG": "64:16:128"}, "block_m": 64,
             "t0_us": 4.0, "tau_us": 10.0, "gamma_us": 0.05},
            {"name": "bm96", "env": {"WEAVE_GEMM1_CONFIG": "96:16"}, "block_m": 96,
             "t0_us": 4.0, "tau_us": 12.0, "gamma_us": 0.05},
        ],
    }


def _drive(defer=True, steps=STEPS, sites=("layer-0",)):
    """Run the real engine and log every host block with its lag behind the flush."""
    mods = load_mega()
    cm, cfgmod, fp, selmod, per = (mods["costmodel"], mods["config"], mods["fingerprint"],
                                   mods["selector"], mods["periodic"])
    hw = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, WORLD)
    rows = [[(t * K + j) % E for j in range(K)] for t in range(TOKENS)]

    log, state, collectives = [], {"step": 0}, []

    def group_sum(v, op=None, group=None):
        collectives.append(state["step"])
        n = len(v.data)
        v.data = [x * WORLD for x in v.data[:n - WORLD]] + list(v.data[n - WORLD:])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "op.json"
        cm.save_json(_profile_dict(hw.hw_id), path)
        env = cfgmod.StartupEnv(costmodel_file=str(path), costmodel_lag=1)
        s = selmod.RuntimeSelector(startup_env=env, hw_querier=lambda ep, device=None: hw)
        buf = FakeBuffer(rows, E, WORLD, 0, hidden=H, intermediate_hidden=I)
        with install(all_reduce=group_sum,
                     all_gather_object=lambda o, x, group=None: o.__setitem__(slice(None), [x] * WORLD)):
            def forward():
                for site in sites:
                    s.select(buf, TOKENS, MMA, site=site, num_global_tokens=TOKENS * WORLD,
                             defer_sample=defer)
                    if defer:
                        s.record_sample(buf, TOKENS, site=site)

            for _ in range(40):
                forward()
            b = s._periodic._buf(buf)
            b.pipeline._event = _BehindEvent(log, state)
            log.clear()
            collectives.clear()
            for i in range(steps):
                state["step"] = i
                forward()
    return log, collectives, per


class ConsumeLagTests(unittest.TestCase):
    def test_every_host_block_waits_at_least_consume_lag(self):
        # defer_sample=True is what the public entry uses (mega/__init__.py): extract and the
        # side-stream flush run post-kernel, the read runs CONSUME_LAG steps later. The opt-in
        # synchronous path (defer_sample=False) flushes on the caller's stream and reads in the
        # same step by construction, upstream included, so lag 0 there is not a regression.
        log, _, per = _drive(defer=True)
        self.assertTrue(log, "no host block observed: the probe is not exercising the read")
        early = [(s, lag) for s, lag in log if lag < per.CONSUME_LAG]
        self.assertEqual(early, [],
                         f"host block before CONSUME_LAG={per.CONSUME_LAG} drains the "
                         f"launch queue and idles the GPU: {early[:8]}")

    def test_one_host_block_per_recompute_period(self):
        log, _, per = _drive()
        expected = STEPS // per.RECOMPUTE_N
        self.assertEqual(len(log), expected,
                         f"{len(log)} host blocks over {STEPS} steps, expected {expected} "
                         f"(one per RECOMPUTE_N={per.RECOMPUTE_N} period)")

    def test_many_layers_on_one_buffer_still_wait_only_at_consume(self):
        # SGLang registers site=layer.layer_id, so one buffer carries many sites and the
        # buffer-wide verdict loops over all of them. It must still be evaluated only where
        # the D2H has already been waited for, once per flush -- not once per layer.
        sites = tuple(f"layer-{i}" for i in range(6))
        log, collectives, per = _drive(sites=sites)
        self.assertTrue(log)
        early = [(s, lag) for s, lag in log if lag < per.CONSUME_LAG]
        self.assertEqual(early, [], f"host block before CONSUME_LAG with 6 layers: {early[:8]}")
        self.assertEqual(len(log), STEPS // per.RECOMPUTE_N,
                         f"{len(log)} host blocks for 6 layers, expected one per period")
        self.assertEqual(len(collectives), STEPS // per.RECOMPUTE_N,
                         "one batched collective per period, not one per layer")

    def test_quiet_steps_issue_no_collective(self):
        _, collectives, per = _drive()
        self.assertEqual(len(collectives), STEPS // per.RECOMPUTE_N)
        phase = collectives[0] % per.RECOMPUTE_N
        off = [s for s in collectives if s % per.RECOMPUTE_N != phase]
        self.assertEqual(off, [], f"collective off the extract phase: {off[:8]}")
        gaps = {b - a for a, b in zip(collectives, collectives[1:])}
        self.assertEqual(gaps, {per.RECOMPUTE_N}, gaps)

    def test_a_slow_identity_read_would_be_caught(self):
        """Negative control on the probe itself: a lag-1 read must show up as lag 1.

        Guards against the probe silently measuring nothing (e.g. an event that always
        reports complete, which is exactly why the shipped doubles cannot see this).
        """
        log, _, per = _drive()
        self.assertTrue(all(lag == per.CONSUME_LAG for _, lag in log),
                        f"unexpected lag distribution: {sorted({lag for _, lag in log})}")
        state = {"step": 0}
        ev = _BehindEvent([], state)
        ev.record()
        state["step"] = 1
        self.assertFalse(ev.query(), "the modelled GPU must still be behind at lag 1")
        seen = []
        state["step"] = 0
        ev2 = _BehindEvent(seen, state)
        ev2.record()
        state["step"] = 1
        ev2.synchronize()
        self.assertEqual(seen, [(1, 1)], "a lag-1 block must be logged as lag 1")


if __name__ == "__main__":
    unittest.main()
