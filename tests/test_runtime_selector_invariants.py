"""Event-readiness, quiet-step and routing-sample invariant tests."""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _runtime_selector_helpers import (  # noqa: E402
    E, FakeBuffer, feat, fp, uniform_topk,
)


class SelectorTests(unittest.TestCase):
    def test_record_site_snapshot_defers_tensor_conversion_and_preserves_immutability(self):
        """Hot _record_site_snapshot must keep _Site._frozen_vec lazy on private CPU
        tensors, preserve earlier snapshots after later refreshes, and still copy
        mutable Python lists immutably."""
        import torch
        from weave_moe.backends.nv import _record_site_snapshot
        from weave_moe.costmodel import explain as ex
        from weave_moe.costmodel.selector import get_runtime_selector
        from weave_moe.mega import features as real_feat, periodic

        class _FakeBuf:
            num_experts = 8
            num_topk = 2
            num_max_tokens_per_rank = 64
            group = types.SimpleNamespace(size=lambda: 4, rank=lambda: 0)
            topk_idx = torch.zeros((8, 2), dtype=torch.int64)

        buf = _FakeBuf()
        per = get_runtime_selector()._periodic
        b = per._buf(buf)
        vec1 = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], dtype=torch.int32)
        st = periodic._Site(idx=0, sampled=0, used=0, vec=vec1, vec_tokens=18.0, vec_bin=16)
        b.sites["s0"] = st

        sel1 = types.SimpleNamespace(config={"WEAVE_GEMM1_CONFIG": "64"}, source="hwmodel")
        _record_site_snapshot(buf, None, "s0", sel1)
        # Lazy materialization preserved on hot path.
        self.assertIsNone(st._frozen_vec)
        snap1 = buf._weave_site_snapshots["s0"]
        self.assertIs(snap1[1], vec1)
        # Steady-state repeat reuses exact snapshot object.
        _record_site_snapshot(buf, None, "s0", sel1)
        self.assertIs(buf._weave_site_snapshots["s0"], snap1)

        # Simulate periodic refresh assigning a NEW cloned tensor; explain() of old
        # snapshot (captured on site "s0_old") must still see vec1 lazily converted.
        buf._weave_site_snapshots["s0_old"] = snap1
        vec2 = torch.tensor([9] * 16, dtype=torch.int32)
        st.vec = vec2
        st._frozen_vec = None
        captured = {}
        orig_explain = ex.explain_selection
        ex.explain_selection = lambda inner, **kw: captured.update(kw) or types.SimpleNamespace()
        try:
            ex.explain_last_selection(buf, site="s0_old")
        finally:
            ex.explain_selection = orig_explain
        self.assertEqual(captured["routing"], vec1.tolist())

        # Mutable Python list in torch-free state is copied into an immutable tuple.
        mut_list = [4, 5, 6, 7]
        st_mut = periodic._Site(idx=1, sampled=0, used=0, vec=mut_list, vec_tokens=11.0, vec_bin=12)
        b.sites["s1"] = st_mut
        _record_site_snapshot(buf, None, "s1", sel1)
        mut_list[0] = 999
        self.assertEqual(buf._weave_site_snapshots["s1"][1], (4, 5, 6, 7))

        # BatchedFeaturePipeline cached memoryview matches tensor ops across grow().
        pipe = real_feat.BatchedFeaturePipeline(buf, capacity=2, auto_grow=True)
        self.assertIsNotNone(pipe._host_view())
        pipe._cpu[0:8] = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.int32)
        self.assertEqual(pipe.site_rows_sum(0), 36)
        self.assertEqual(periodic._slice_global_rows(pipe.cpu_slice(0), 8), 36)
        pipe._cpu[pipe._ctrl_base() + 2] = 16
        self.assertEqual(pipe._ctrl_max_band(), 4)
        self.assertFalse(pipe.window_impure_flagged())
        pipe._cpu[pipe._tag_base() + real_feat.IDENTITY_LANES] = 1
        self.assertTrue(pipe.window_impure_flagged())
        pipe._active_sites = 1
        pipe._grow(8)
        self.assertIsNotNone(pipe._host_view())
        self.assertEqual(pipe.site_rows_sum(0), 36)
        self.assertEqual(pipe._ctrl_max_band(), 0)

    def test_commit9_quiet_step_safety_and_explicit_interning(self):
        """Astra §2B safety invariants: live capture not masked by is_capturing=False,
        alternating sites, aliasing outer wrappers, reset/recreation, metadata-only
        vector updates, _drop_sample immutability, pending_sites single consume,
        and explicit dict config / Selection interning."""
        import torch
        from weave_moe.backends import nv
        from weave_moe.costmodel import selector as real_sel
        from weave_moe.mega import config as real_cfg, periodic as real_per

        # 1. Explicit dict interning: {} -> COMPILED_DEFAULT_CONFIG; non-empty dict cached.
        self.assertIs(real_cfg.WeaveConfig.from_env({}), real_cfg.COMPILED_DEFAULT_CONFIG)
        self.assertIs(real_cfg.intern_env_config({}), real_cfg.COMPILED_DEFAULT_CONFIG)
        d1 = real_cfg.intern_env_config({"WEAVE_V_HEAD": "8", "WEAVE_DISPATCH_ACTIVE_SMS": "32"})
        d2 = real_cfg.intern_env_config({"WEAVE_DISPATCH_ACTIVE_SMS": "32", "WEAVE_V_HEAD": "8"})
        self.assertIs(d1, d2)

        # 2. Fake SM90SymmBuffer + two aliasing outer wrappers.
        buf = nv.SM90SymmBuffer.__new__(nv.SM90SymmBuffer)
        buf.num_experts = 8; buf.num_topk = 2; buf.num_max_tokens_per_rank = 64
        buf.hidden = 256; buf.intermediate_hidden = 128
        buf.group = types.SimpleNamespace(size=lambda: 4, rank=lambda: 0)
        buf.topk_idx = torch.zeros((8, 2), dtype=torch.int64)
        outer_a = types.SimpleNamespace(_inner=buf, backend_name="nv", precision_mode="fp8xfp8")
        outer_b = types.SimpleNamespace(_inner=buf, backend_name="nv", precision_mode="fp8xfp8")
        y = torch.zeros((4, 256), dtype=torch.bfloat16)

        sel_eng = real_sel.RuntimeSelector(
            startup_env=real_cfg.capture_startup_env({"WEAVE_COSTMODEL": "0"}),
            hw_querier=lambda ep, dev=None: fp.HardwareFingerprint(9, 0, "NVIDIA H20", 78, 232448, 50 << 20, 4))
        per = sel_eng._periodic
        rec_calls = []
        orig_rec = sel_eng.record_sample

        def tracked_rec(sb, nt, *, site=None):
            rec_calls.append((site, nt))
            return orig_rec(sb, nt, site=site)

        sel_eng.record_sample = tracked_rec
        seen_cap = []

        def spy_select(sb, nt, mma, **kw):
            seen_cap.append(kw.get("is_capturing"))
            return sel_eng.select(sb, nt, mma, **kw)

        with mock.patch.object(nv._selector, "get_runtime_selector", lambda: sel_eng), \
                mock.patch.object(nv._selector, "select_launch_config", side_effect=spy_select), \
                mock.patch.object(nv, "_weave_dispatch", lambda *a, **k: a[1]), \
                mock.patch.object(nv._precision, "current_gpu_arch", lambda *a, **k: None):
            # Explicit dict config -> cached Selection + _pin_fast hit, quiet step skips record_sample.
            nv.weave_mega_moe(y, (None, None), (None, None), outer_a, mma_type="fp8xfp8",
                              site="L0", config={}, num_global_tokens=16)
            sel0 = buf.last_selection
            nv.weave_mega_moe(y, (None, None), (None, None), outer_a, mma_type="fp8xfp8",
                              site="L0", config={}, num_global_tokens=16)
            self.assertIs(buf.last_selection, sel0)
            self.assertEqual(rec_calls, [])

            # Aliasing outer_b receives the exact snapshot too.
            nv.weave_mega_moe(y, (None, None), (None, None), outer_b, mma_type="fp8xfp8",
                              site="L0", config={}, num_global_tokens=16)
            self.assertIs(outer_b._weave_site_snapshots["L0"], outer_a._weave_site_snapshots["L0"])

            # Alternating sites stay isolated.
            nv.weave_mega_moe(y, (None, None), (None, None), outer_a, mma_type="fp8xfp8",
                              site="L1", config={"WEAVE_V_HEAD": "8"}, num_global_tokens=16)
            self.assertIsNot(buf._weave_site_snapshots["L0"][0], buf._weave_site_snapshots["L1"][0])

            # Metadata-only update on _Site invalidates snapshot while preserving historical tuple.
            b = per._buf(buf)
            vec1 = torch.tensor([1] * 16, dtype=torch.int32)
            st = real_per._Site(idx=0, sampled=0, used=0, vec=vec1, vec_tokens=16.0, vec_bin=16,
                                snapshot_payload=(vec1, 16.0, 16))
            b.sites["L0"] = st
            nv.weave_mega_moe(y, (None, None), (None, None), outer_a, mma_type="fp8xfp8",
                              site="L0", config={}, num_global_tokens=16)
            snap_before = buf._weave_site_snapshots["L0"]
            st.vec_tokens = 64.0
            st.vec_bin = 24
            nv.weave_mega_moe(y, (None, None), (None, None), outer_a, mma_type="fp8xfp8",
                              site="L0", config={}, num_global_tokens=16)
            snap_after = buf._weave_site_snapshots["L0"]
            self.assertEqual(snap_before[2:], (16.0, 16))
            self.assertEqual(snap_after[2:], (64.0, 24))

            # _drop_sample resets payload and updates snapshot without mutating snap_after.
            per._drop_sample(st)
            self.assertEqual(st.snapshot_payload, (None, 0.0, -999999))
            nv.weave_mega_moe(y, (None, None), (None, None), outer_a, mma_type="fp8xfp8",
                              site="L0", config={}, num_global_tokens=16)
            self.assertIsNone(buf._weave_site_snapshots["L0"][1])
            self.assertIs(snap_after[1], vec1)

            # Enqueued pending_sites sample is consumed exactly once; next quiet call skips it.
            b.pending_sites["L0"] = 0
            b.flushed_for_step = 0  # avoid real pipeline creation in unit test
            nv.weave_mega_moe(y, (None, None), (None, None), outer_a, mma_type="fp8xfp8",
                              site="L0", config={}, num_global_tokens=16)
            self.assertEqual(rec_calls, [("L0", 4)])
            self.assertNotIn("L0", b.pending_sites)
            nv.weave_mega_moe(y, (None, None), (None, None), outer_a, mma_type="fp8xfp8",
                              site="L0", config={}, num_global_tokens=16)
            self.assertEqual(rec_calls, [("L0", 4)])

            # Explicit is_capturing=False NEVER masks an active live stream capture.
            with mock.patch.object(nv._selector, "_is_stream_capturing", lambda sb: True):
                b.pending_sites["L0"] = 1
                nv.weave_mega_moe(y, (None, None), (None, None), outer_a, mma_type="fp8xfp8",
                                  site="L0", config={}, num_global_tokens=16, is_capturing=False)
                self.assertIs(seen_cap[-1], True)
                self.assertEqual(rec_calls, [("L0", 4)])  # capture skipped record_sample

            # Selector clear() invalidates stale _weave_per_buf / _weave_sel_bs caches.
            sel_eng.clear()
            self.assertIsNone(per._get_existing_buf(buf))
            nv.weave_mega_moe(y, (None, None), (None, None), outer_a, mma_type="fp8xfp8",
                              site="L0", config={}, num_global_tokens=16)
            self.assertEqual(buf.last_selection.source, "explicit")

    def test_h1_event_ready_gen_synchronization_invariants(self):
        """H1 (Astra R21): _ensure_host_ready queries/syncs at most once per completed
        flush generation, never marks host-ready on GPU-side wait_event, invalidates
        on event replacement, and invalidates before async writes even on failure."""
        class _FakeEvent:
            def __init__(self, ready: bool = True):
                self.ready = ready
                self.queries = 0
                self.syncs = 0
                self.records = 0

            def query(self):
                self.queries += 1
                return self.ready

            def synchronize(self):
                self.syncs += 1
                self.ready = True

            def record(self, stream=None):
                self.records += 1

        class _FakeStream:
            def __init__(self):
                self.waited = []

            def wait_event(self, ev):
                self.waited.append(ev)

        buf = FakeBuffer(uniform_topk(8), E, 1, 0)
        pipe = feat.BatchedFeaturePipeline(buf, capacity=4, auto_grow=False)
        ev1 = _FakeEvent(ready=True)
        pipe._event = ev1
        pipe._gen = 1

        # Multiple host reads in the same generation query only ONCE.
        pipe.cpu_slice(0)
        pipe.window_impure_flagged()
        pipe.site_rows_sum(0)
        self.assertEqual(ev1.queries, 1)
        self.assertEqual(ev1.syncs, 0)

        # Event replacement invalidates cached readiness immediately.
        ev2 = _FakeEvent(ready=False)
        pipe._event = ev2
        pipe.cpu_slice(0)
        self.assertEqual(ev2.queries, 1)
        self.assertEqual(ev2.syncs, 1)

        # GPU-side wait_if_side_inflight(wait_event) MUST NOT establish host readiness.
        ev3 = _FakeEvent(ready=False)
        fake_cur = _FakeStream()
        pipe._event = ev3
        pipe._gen = 2
        pipe._stream = _FakeStream()
        pipe._side_inflight = True
        orig_torch = pipe._torch
        try:
            pipe._torch = types.SimpleNamespace(
                cuda=types.SimpleNamespace(current_stream=lambda dev: fake_cur)
            )
            pipe.wait_if_side_inflight()
        finally:
            pipe._torch = orig_torch
            pipe._stream = None
        self.assertEqual(fake_cur.waited, [ev3])
        self.assertFalse(pipe._side_inflight)
        self.assertNotEqual(pipe._event_ready_gen, 2)
        # Subsequent host read must still synchronize ev3.
        pipe.cpu_slice(0)
        self.assertEqual(ev3.syncs, 1)

        # Starting a new flush invalidates readiness even if the collective raises.
        buf2 = FakeBuffer(uniform_topk(8), E, 2, 0)
        pipe2 = feat.BatchedFeaturePipeline(buf2, capacity=4, auto_grow=False)
        ev4 = _FakeEvent(ready=True)
        pipe2._event = ev4
        pipe2._gen = 3
        pipe2.cpu_slice(0)
        self.assertEqual(pipe2._event_ready_gen, 3)
        orig_ar = pipe2._all_reduce_sum
        try:
            pipe2._all_reduce_sum = lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom"))
            with self.assertRaisesRegex(RuntimeError, "boom"):
                pipe2.flush_async(buf2.group)
        finally:
            pipe2._all_reduce_sum = orig_ar
        self.assertEqual(pipe2._event_ready_gen, -1)
        self.assertEqual(pipe2._gen, 4)


if __name__ == "__main__":
    unittest.main()
