"""Host-fast path, snapshot and scalar-sync contract tests."""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _runtime_selector_helpers import (  # noqa: E402
    E, FakeBuffer, M, install, uniform_topk,
)


class SelectorTests(unittest.TestCase):
    def test_hostfast_pull_if_pending_prevents_multisite_step_regression(self):
        """Fast hits on site A followed by unseen site B must pull C++ step counters
        into Python before PeriodicEngine.select() or record_sample() runs."""
        from weave_moe.mega import hostfast, periodic
        from weave_moe.costmodel.selector import RuntimeSelector, Selection
        from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG

        mirror = {}
        record_calls = []

        def fake_sync(bid, sid, buf_t, site_t):
            mirror[bid] = {
                "forwards": buf_t[5], "calls": buf_t[6], "step": buf_t[7],
                "step_pending": buf_t[8], "known_sites": buf_t[9],
                "seen": set(buf_t[22]), "sites": {sid: site_t},
            }

        def fake_step(bid, sid, nt, g, rec_n, lag):
            st = mirror.get(bid)
            if st is None or sid not in st["sites"]:
                return -1
            st["forwards"] += 1
            st["calls"] = 1
            st["step"] += 1
            st["step_pending"] = False
            st["seen"] = {sid}
            return 0

        def fake_pull(bid):
            st = mirror[bid]
            return (st["forwards"], st["calls"], st["step"], st["step_pending"],
                    st["known_sites"], list(st["seen"]))

        orig = (hostfast._sync, hostfast._step, hostfast._pull,
                hostfast._sync_record, hostfast._drop)
        hostfast._sync, hostfast._step, hostfast._pull = fake_sync, fake_step, fake_pull
        hostfast._sync_record = lambda *a: record_calls.append(a)
        hostfast._drop = lambda bid: mirror.pop(bid, None)
        try:
            class _FakeBuf:
                num_experts = 16
                num_topk = 2
                num_max_tokens_per_rank = 64
                group = types.SimpleNamespace(size=lambda: 1, rank=lambda: 0)

            sel = RuntimeSelector()
            buf = _FakeBuf()
            b = sel._periodic._buf(buf)
            b.forwards = 17
            b.calls = 1
            b.step = 17
            b.known_sites = 1
            b.seen = {"site_a"}
            b.sites["site_a"] = periodic._Site(idx=0, sampled=16, used=0)
            loaded = types.SimpleNamespace(path_str="fake.json")
            s0 = Selection(COMPILED_DEFAULT_CONFIG, "hwmodel", "fake.json", "v0", 10.0, 16, 0)
            state_a = sel._get_site_state(buf, "site_a", create=True)
            hostfast.sync_after_select(sel, buf, "site_a", "fp8xfp8", s0, loaded, state_a)

            for _ in range(5):
                self.assertIsNotNone(hostfast.try_fast(sel, buf, "site_a", 8, 64, "fp8xfp8"))
            self.assertEqual(mirror[sel._hf_bufs[buf].bid]["step"], 22)
            self.assertEqual(b.step, 17)

            # Unseen site B misses try_fast and MUST pull step=22 back into Python.
            self.assertIsNone(hostfast.try_fast(sel, buf, "site_b", 8, 64, "fp8xfp8"))
            self.assertEqual(b.step, 22)
            self.assertEqual(sel._hf_bufs[buf].nfast, 0)

            # Explicit pull_if_pending covers slow paths that bypass try_fast.
            self.assertIsNotNone(hostfast.try_fast(sel, buf, "site_a", 8, 64, "fp8xfp8"))
            hostfast.pull_if_pending(sel, buf)
            self.assertEqual(b.step, 23)
            self.assertEqual(sel._hf_bufs[buf].nfast, 0)

            hostfast.sync_after_record(sel, buf, "site_a")
            self.assertEqual(len(record_calls), 1)
        finally:
            (hostfast._sync, hostfast._step, hostfast._pull,
             hostfast._sync_record, hostfast._drop) = orig

    def test_hostfast_clears_side_inflight_and_quiet_record_skips_pull(self):
        """Post-extract quiet steps wait on side-stream inside try_fast and stay fast,
        while quiet record_sample() skips pull_if_pending when no site is pending."""
        import types
        from weave_moe.mega import hostfast, periodic
        from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG
        from weave_moe.costmodel.selector import RuntimeSelector, Selection

        mirror = {}
        pull_calls = []
        clear_side_calls = []
        wait_calls = []

        def fake_sync(bid, sid, buf_t, site_t):
            mirror[bid] = {
                "side_inflight": bool(buf_t[15]),
                "decode": dict(site_t[10]),
            }

        def fake_step(bid, sid, nt, g, rec_n, lag):
            st = mirror.get(bid)
            if st is None or st["side_inflight"]:
                return -1
            return 0

        def fake_clear_side(bid):
            clear_side_calls.append(bid)
            mirror[bid]["side_inflight"] = False

        def fake_pull(bid):
            pull_calls.append(bid)
            return ()

        orig = (hostfast._sync, hostfast._step, hostfast._pull,
                hostfast._clear_side, hostfast._sync_record, hostfast._drop)
        hostfast._sync = fake_sync
        hostfast._step = fake_step
        hostfast._pull = fake_pull
        hostfast._clear_side = fake_clear_side
        hostfast._sync_record = lambda *a: None
        hostfast._drop = lambda bid: mirror.pop(bid, None)
        try:
            class _FakePipe:
                _gen = 1
                _side_inflight = True

                def wait_if_side_inflight(self):
                    wait_calls.append(1)
                    self._side_inflight = False

            class _FakeBuf:
                num_experts = 256
                num_topk = 8
                num_max_tokens_per_rank = 64
                group = types.SimpleNamespace(size=lambda: 8, rank=lambda: 0)

            sel = RuntimeSelector()
            buf = _FakeBuf()
            b = sel._periodic._buf(buf)
            b.pipeline = _FakePipe()
            b.forwards = 1
            b.calls = 1
            b.step = 0
            b.known_sites = 1
            b.seen = {"site_a"}
            st = periodic._Site(idx=0, sampled=0, used=0, vec=[1, 2, 3])
            # Lazy frozen_vec stays None until read.
            self.assertIsNone(st._frozen_vec)
            self.assertEqual(st.frozen_vec, (1, 2, 3))
            # Split (bucket, token_bin) decode key packs into 1000 + bucket*1024 + tbin.
            s0 = Selection(COMPILED_DEFAULT_CONFIG, "hwmodel", "fake.json", "v0", 10.0, 0, None)
            st.decode[(0, 16)] = (COMPILED_DEFAULT_CONFIG, "hwmodel", "v0", 10.0, 0, None)
            b.sites["site_a"] = st
            loaded = types.SimpleNamespace(path_str="fake.json")
            state_a = sel._get_site_state(buf, "site_a", create=True)
            hostfast.sync_after_select(sel, buf, "site_a", "fp8xfp8", s0, loaded, state_a)
            bid = sel._hf_bufs[buf].bid
            self.assertIn(1000 + 0 * 1024 + 16, mirror[bid]["decode"])
            self.assertTrue(mirror[bid]["side_inflight"])

            # Post-extract quiet step drains side stream in try_fast and hits fast path.
            got = hostfast.try_fast(sel, buf, "site_a", 16, 128, "fp8xfp8")
            self.assertIsNotNone(got)
            self.assertEqual(len(wait_calls), 1)
            self.assertEqual(clear_side_calls, [bid])
            self.assertFalse(mirror[bid]["side_inflight"])

            # Quiet record_sample with empty pending_sites must NOT pull from C++.
            sel.record_sample(buf, 16, site="site_a")
            self.assertEqual(pull_calls, [])
        finally:
            (hostfast._sync, hostfast._step, hostfast._pull,
             hostfast._clear_side, hostfast._sync_record, hostfast._drop) = orig

    def test_b1b_hostfast_sync_scalars_record_pin_and_slot_views(self):
        """B1b (Astra R25): hostfast scalar sync skips full decode/by_bin rebuild on
        extract and single-bin H3 recompute, record_pin reuses pin_meta when config is
        unchanged, and BatchedFeaturePipeline clears cached slot views on growth."""
        from weave_moe.mega import agreement, hostfast, periodic
        from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG, WeaveConfig
        from weave_moe.costmodel.selector import RuntimeSelector, Selection

        full_pushes, scalar_pushes = [], []
        orig = (hostfast._sync, hostfast._sync_scalars, hostfast._step,
                hostfast._pull, hostfast._drop)
        hostfast._sync = lambda *a: full_pushes.append(a)
        hostfast._sync_scalars = lambda *a: scalar_pushes.append(a)
        hostfast._step = lambda *a: -1
        hostfast._pull = lambda bid: ()
        hostfast._drop = lambda bid: None
        try:
            class _Buf:
                num_experts, num_topk, num_max_tokens_per_rank = 256, 8, 64
                group = types.SimpleNamespace(size=lambda: 2, rank=lambda: 0)

            sel_eng = RuntimeSelector()
            buf = _Buf()
            b = sel_eng._periodic._buf(buf)
            b.forwards, b.calls, b.step, b.known_sites = 1, 1, 0, 1
            b.seen = {0}
            st = periodic._Site(idx=0, sampled=0, used=0, vec=[1, 2, 3])
            r0 = (COMPILED_DEFAULT_CONFIG, "hwmodel", "bm64", 10.0, 16, 0)
            st.by_bin[40] = r0
            st.by_bin_ver = 1
            st.last_res = r0
            b.sites[0] = st
            loaded = types.SimpleNamespace(path_str="hwm.json")
            state0 = sel_eng._get_site_state(buf, 0, create=True)
            s0 = Selection(COMPILED_DEFAULT_CONFIG, "hwmodel", "hwm.json", "bm64", 10.0, 16, 0)

            # First sync must take full _push (fs.decode_ver == -1).
            hostfast.sync_after_select(sel_eng, buf, 0, "fp8xfp4", s0, loaded, state0)
            self.assertEqual(len(full_pushes), 1)
            self.assertEqual(len(scalar_pushes), 0)

            # Extract step (by_bin & decode unchanged) takes lightweight scalar sync.
            b.step = 16
            hostfast.sync_after_select(sel_eng, buf, 0, "fp8xfp4", s0, loaded, state0)
            self.assertEqual(len(full_pushes), 1)
            self.assertEqual(len(scalar_pushes), 1)
            self.assertFalse(scalar_pushes[-1][26])  # clear_by_bin=False

            # Single-bin H3 recompute refreshes sample_step via scalar sync.
            r1 = (COMPILED_DEFAULT_CONFIG, "hwmodel", "bm64", 10.0, 16, 16)
            st.by_bin = {40: r1}
            st.by_bin_ver += 1
            st.last_res = r1
            s1 = Selection(COMPILED_DEFAULT_CONFIG, "hwmodel", "hwm.json", "bm64", 10.0, 16, 16)
            hostfast.sync_after_select(sel_eng, buf, 0, "fp8xfp4", s1, loaded, state0)
            self.assertEqual(len(full_pushes), 1)
            self.assertEqual(len(scalar_pushes), 2)
            self.assertTrue(scalar_pushes[-1][26])   # clear_by_bin=True
            self.assertTrue(scalar_pushes[-1][27])   # set_bin=True
            self.assertEqual(scalar_pushes[-1][28], 40)

            # Adding a decode entry bumps decode_ver -> must fall back to full _push.
            st.decode[(0, 16)] = r0
            st.decode_ver += 1
            hostfast.sync_after_select(sel_eng, buf, 0, "fp8xfp4", s1, loaded, state0)
            self.assertEqual(len(full_pushes), 2)

            # record_pin reuses pinned_meta across H3 sample_step refreshes, but
            # rebuilds immediately when sel.config changes.
            agreement.record_pin(sel_eng, buf, 0, s0, 512, "fp8xfp4", 1024, verified=False)
            pm0 = state0.pinned_meta
            agreement.record_pin(sel_eng, buf, 0, s1, 512, "fp8xfp4", 1024, verified=False)
            self.assertIs(state0.pinned, s1)
            self.assertIs(state0.pinned_meta, pm0)
            self.assertTrue(state0.eager_ready)
            self.assertFalse(state0.pinned_verified)
            # Manual pin() clears _pin_fast and eager_ready; a subsequent record_pin()
            # with the same config must NOT skip eager_ready restoration.
            sel_eng.pin(buf, s1.config, site=0, bucket=512, precision="fp8xfp4", S=1024)
            self.assertFalse(state0.eager_ready)
            agreement.record_pin(sel_eng, buf, 0, s1, 512, "fp8xfp4", 1024, verified=False)
            self.assertTrue(state0.eager_ready)
            cfg2 = WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "128:16"})
            s2 = Selection(cfg2, "hwmodel", "hwm.json", "bm128", 9.0, 16, 16)
            agreement.record_pin(sel_eng, buf, 0, s2, 512, "fp8xfp4", 1024, verified=False)
            self.assertNotEqual(state0.pinned_meta, pm0)
        finally:
            (hostfast._sync, hostfast._sync_scalars, hostfast._step,
             hostfast._pull, hostfast._drop) = orig

        # BatchedFeaturePipeline caches per-slot GPU views and clears them on _grow().
        feat = M["features"]
        with install():
            fbuf = FakeBuffer(uniform_topk(8), E, 1, 0)
            pipe = feat.BatchedFeaturePipeline(fbuf, capacity=2, auto_grow=True)
            pipe.extract(0, fbuf, 8)
            v0 = pipe._slot_views[0]
            pipe.extract(0, fbuf, 8)
            self.assertIs(pipe._slot_views[0], v0)
            pipe._grow(4)
            self.assertEqual(pipe._slot_views, {})


if __name__ == "__main__":
    unittest.main()
