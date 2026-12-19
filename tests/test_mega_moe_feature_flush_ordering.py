"""A synchronous flush must not clobber the event of an in-flight side-stream flush.

``BatchedFeaturePipeline.flush_async`` offloads the batched all-reduce and the D2H copy
to a side stream and leaves ``_event`` pending. ``extract`` guards against that with
``wait_if_side_inflight``; ``flush`` and ``flush_slice`` did not. Both re-record
``_event`` on the *caller's* stream and clear ``_side_inflight``, so a subsequent
``cpu_slice`` sees an event that completes as soon as the main stream reaches it --
while the side stream is still writing ``_cpu`` -- and returns a half-written sample.
They also all-reduce ``_gpu`` (or a slice of it) on the main stream while the side
stream's all-reduce over the same memory is still in flight.

Reachable through the public API: ``select_launch_config`` defaults to
``defer_sample=False`` (which uses ``flush``) while ``weave_mega_moe`` passes
``defer_sample=True`` (which uses ``flush_async``), so calling both on one buffer mixes
the two paths. ``flush_slice`` is the ``WEAVE_COSTMODEL_SYNC=1`` / ``WEAVE_COSTMODEL_LAG=0``
path.

Torch-free: uses the doubles in ``weave_test_doubles``.
"""
from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from weave_test_doubles import FakeBuffer, install, load_mega  # noqa: E402

E, K = 8, 2


class _StreamDouble:
    def __init__(self, log):
        self._log = log

    def wait_event(self, event):
        self._log.append(("wait", event))


class _PendingEvent:
    """Side-stream event that stays pending until somebody actually waits on it.

    ``record()`` models a main-stream record: it completes immediately from the host's
    point of view, which is precisely how a pending side-stream copy gets hidden.
    """

    def __init__(self, log):
        self._log = log
        self.pending = True

    def record(self, stream=None):
        self._log.append(("record", stream))
        self.pending = False

    def query(self):
        return not self.pending

    def synchronize(self):
        self._log.append(("synchronize", self))
        self.pending = False


def _pipeline_with_inflight_side_flush(feat, buf, *, stage_tokens=None):
    """Build a pipeline whose previous flush_async is still running on the side stream."""
    pipe = feat.BatchedFeaturePipeline(buf, capacity=4)
    if stage_tokens is not None:
        pipe.extract(0, buf, int(stage_tokens))
    log = []
    stream = _StreamDouble(log)
    event = _PendingEvent(log)
    side = object()
    pipe._stream = side
    pipe._event = event
    pipe._side_inflight = True
    return pipe, log, stream, event, side


class FlushOrderingTests(unittest.TestCase):
    def _run_sync_flush(self, method_name):
        mods = load_mega()
        feat = mods["features"]
        buf = FakeBuffer([[0, 1]] * 16, E, 1, 0)
        with install(all_reduce=lambda v, op=None, group=None: None) as torch:
            pipe, log, stream, event, side = _pipeline_with_inflight_side_flush(feat, buf)
            torch.cuda = types.SimpleNamespace(current_stream=lambda dev=None: stream)
            if method_name == "flush_slice":
                pipe.flush_slice(0, buf.group)
            else:
                pipe.flush(buf.group)
        return log, stream, event, side

    def test_flush_slice_waits_for_the_inflight_side_stream_before_reusing_the_event(self):
        log, stream, event, side = self._run_sync_flush("flush_slice")
        waits = [i for i, item in enumerate(log) if item[0] == "wait"]
        records = [i for i, item in enumerate(log) if item[0] == "record"]
        self.assertTrue(waits, f"flush_slice never waited on the in-flight event: {log}")
        self.assertTrue(records, f"flush_slice never recorded its own completion: {log}")
        self.assertLess(waits[0], records[0],
                        f"flush_slice re-recorded the event before waiting on it: {log}")
        self.assertIs(log[waits[0]][1], event)

    def test_flush_waits_for_the_inflight_side_stream_before_reusing_the_event(self):
        log, stream, event, side = self._run_sync_flush("flush")
        waits = [i for i, item in enumerate(log) if item[0] == "wait"]
        records = [i for i, item in enumerate(log) if item[0] == "record"]
        self.assertTrue(waits, f"flush never waited on the in-flight event: {log}")
        self.assertTrue(records, f"flush never recorded its own completion: {log}")
        self.assertLess(waits[0], records[0],
                        f"flush re-recorded the event before waiting on it: {log}")
        self.assertIs(log[waits[0]][1], event)

    def test_no_extra_wait_when_nothing_is_inflight(self):
        mods = load_mega()
        feat = mods["features"]
        buf = FakeBuffer([[0, 1]] * 16, E, 1, 0)
        with install(all_reduce=lambda v, op=None, group=None: None) as torch:
            pipe = feat.BatchedFeaturePipeline(buf, capacity=4)
            log = []
            stream = _StreamDouble(log)
            pipe._stream = object()
            pipe._event = _PendingEvent(log)
            pipe._event.pending = False
            pipe._side_inflight = False
            torch.cuda = types.SimpleNamespace(current_stream=lambda dev=None: stream)
            pipe.flush_slice(0, buf.group)
            pipe.flush(buf.group)
        self.assertEqual([item for item in log if item[0] == "wait"], [])
        self.assertEqual(len([item for item in log if item[0] == "record"]), 2)

    def test_cpu_slice_still_blocks_until_the_copy_lands(self):
        mods = load_mega()
        feat = mods["features"]
        buf = FakeBuffer([[0, 1]] * 16, E, 1, 0)
        with install(all_reduce=lambda v, op=None, group=None: None) as torch:
            pipe, log, stream, event, side = _pipeline_with_inflight_side_flush(
                feat, buf, stage_tokens=16)
            torch.cuda = types.SimpleNamespace(current_stream=lambda dev=None: stream)
            pipe.flush_slice(0, buf.group)
            # The wait must have completed the pending copy before cpu_slice reads it.
            self.assertFalse(event.pending)
            rows = pipe.rows(0, (64, 128))
        self.assertEqual(sum(r[1] for r in rows), 16 * K)


if __name__ == "__main__":
    unittest.main()
