"""Steady-state sampling must not upload a freshly built Python list to the device.

``torch.tensor(list, device='cuda')`` is a *pageable* H2D copy: PyTorch issues it and then
synchronizes the stream, so the host blocks until the GPU has drained everything queued.
With an empty launch queue (one call, then ``synchronize()``) that costs nothing measurable,
which is why the r22 empty-queue acceptance could not see it. With a full queue -- back-to-back
launches, or a framework running layers ahead -- every sample drains the pipeline and the GPU
idles while the host rebuilds run-ahead.

Measured on H20 EP8 fp8xfp8 with a 40-launch event window (``us_gpu``), before the fix:
integration was 1.7%..11.4% slower than main on the first 8 cells, and the gap was LARGER
than under the empty-queue window -- the opposite of a fixed host offset. The two uploads
per sample cycle are the identity tag (``extract(..., tag=...)``) and the window-request
lanes (``_stage_ctrl``); main stages neither.

Both payloads are constant for a given (site, world) / (rank, band), so they are built once
and copied device-to-device afterwards. This pins that: the number of device-tensor
constructions must stay bounded by the number of distinct payloads, not grow with steps.

Torch-free: the ``weave_test_doubles`` fake torch plus a counting ``tensor`` factory.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from weave_test_doubles import FakeBuffer, FakeVec, install, load_mega  # noqa: E402

E, K, H, I = 8, 2, 64, 32
WORLD = 2
CAP = 16
CYCLES = 40


def _counting_tensor(torch_mod):
    """Add a ``tensor`` factory to the fake torch that records every construction."""
    built = []

    def _tensor(vals, dtype=None, device=None):
        built.append(list(vals))
        v = FakeVec(len(vals))
        v.data = list(vals)
        return v

    torch_mod.tensor = _tensor
    return built


def _drive(sites, cycles=CYCLES, auto_grow=False):
    mods = load_mega()
    feat, per = mods["features"], mods["periodic"]
    rows = [[(t * K + j) % E for j in range(K)] for t in range(16)]
    with install(all_reduce=lambda v, op=None, group=None: None) as torch_mod:
        built = _counting_tensor(torch_mod)
        buf = FakeBuffer(rows, E, WORLD, 0, hidden=H, intermediate_hidden=I)
        pipe = feat.BatchedFeaturePipeline(buf, capacity=CAP, auto_grow=auto_grow)
        tags = {s: per._site_tag(s, WORLD) for s in sites}
        for _ in range(cycles):
            for i, s in enumerate(sites):
                pipe.extract(i, buf, 16, tag=tags[s])
            pipe.flush(buf.group)
        staged_tags = {
            i: pipe._gpu[pipe._tag_base() + i * feat.TAG_LANES:
                         pipe._tag_base() + i * feat.TAG_LANES + feat.IDENTITY_LANES].tolist()
            for i in range(len(sites))}
        ctrl = pipe._gpu[pipe._ctrl_base():pipe._ctrl_base() + WORLD].tolist()
        return dict(built=built, tags=tags, staged_tags=staged_tags, ctrl=ctrl,
                    band=pipe._band(), world=WORLD)


class StagingUploadTests(unittest.TestCase):
    def test_repeated_samples_build_one_device_tensor_per_distinct_payload(self):
        sites = ["layer-0", "layer-1", "layer-2"]
        res = _drive(sites)
        # 3 identity payloads + 1 window-request payload; nothing per cycle.
        self.assertLessEqual(len(res["built"]), len(sites) + 1,
                             f"{len(res['built'])} device uploads for {CYCLES} sample cycles "
                             f"over {len(sites)} sites: staging is uploading per sample")
        self.assertEqual(len(res["built"]), len(set(map(tuple, res["built"]))),
                         "the same payload was uploaded more than once")

    def test_uploads_do_not_grow_with_the_number_of_cycles(self):
        short, long = _drive(["a", "b"], cycles=4), _drive(["a", "b"], cycles=40)
        self.assertEqual(len(short["built"]), len(long["built"]),
                         "device uploads scale with steps instead of distinct payloads")

    def test_cached_staging_writes_the_same_bytes(self):
        sites = ["layer-0", "layer-1"]
        res = _drive(sites)
        for i, s in enumerate(sites):
            self.assertEqual(res["staged_tags"][i], list(res["tags"][s]),
                             f"slot {i} identity lanes are wrong after caching")
        want = [0] * WORLD
        want[0] = 1 << res["band"]
        self.assertEqual(res["ctrl"], want, "window-request lanes are wrong after caching")

    def test_a_new_site_still_stages_its_own_tag(self):
        """Caching must key on the payload, not on the slot or the first tag seen."""
        mods = load_mega()
        feat, per = mods["features"], mods["periodic"]
        rows = [[(t * K + j) % E for j in range(K)] for t in range(16)]
        with install(all_reduce=lambda v, op=None, group=None: None) as torch_mod:
            _counting_tensor(torch_mod)
            buf = FakeBuffer(rows, E, WORLD, 0, hidden=H, intermediate_hidden=I)
            pipe = feat.BatchedFeaturePipeline(buf, capacity=CAP, auto_grow=False)
            for slot, site in ((0, "x"), (1, "y"), (0, "z")):
                pipe.extract(slot, buf, 16, tag=per._site_tag(site, WORLD))
                got = pipe._gpu[pipe._tag_base() + slot * feat.TAG_LANES:
                                pipe._tag_base() + slot * feat.TAG_LANES
                                + feat.IDENTITY_LANES].tolist()
                self.assertEqual(got, list(per._site_tag(site, WORLD)),
                                 f"slot {slot} kept a cached tag from another site")

    def test_window_request_follows_the_band_after_growth(self):
        mods = load_mega()
        feat, per = mods["features"], mods["periodic"]
        rows = [[(t * K + j) % E for j in range(K)] for t in range(16)]
        with install(all_reduce=lambda v, op=None, group=None: None) as torch_mod:
            _counting_tensor(torch_mod)
            buf = FakeBuffer(rows, E, WORLD, 0, hidden=H, intermediate_hidden=I)
            pipe = feat.BatchedFeaturePipeline(buf, capacity=CAP, auto_grow=True)
            seen = []
            for cap in (CAP, 64, 256):
                pipe._grow(cap)
                pipe.extract(0, buf, 16, tag=per._site_tag("s", WORLD))
                pipe.flush(buf.group)
                want = [0] * WORLD
                want[0] = 1 << pipe._band()
                self.assertEqual(
                    pipe._gpu[pipe._ctrl_base():pipe._ctrl_base() + WORLD].tolist(), want,
                    f"band {pipe._band()} reused another band's cached request lanes")
                seen.append(pipe._band())
            self.assertEqual(len(set(seen)), len(seen), "test did not exercise distinct bands")


class StagingCopyTests(unittest.TestCase):
    """A constant payload must be COPIED once, not once per sample.

    Each staging copy is a separate launch on the main stream between persistent MegaMoE
    kernels that claim every SM, so a per-sample copy is a GPU bubble even when it moves
    only a few bytes. Shrinking the collective (q9 arm c1) did not remove the residual;
    the number of launches did not change there, which is what this pins.
    """

    def _count_copies(self, fn):
        import weave_test_doubles as D
        orig = D._FakeVecView.copy_
        hits = []

        def counting(view, src, non_blocking=False):
            hits.append((view._start, view.numel()))
            return orig(view, src, non_blocking)

        D._FakeVecView.copy_ = counting
        try:
            return fn(), hits
        finally:
            D._FakeVecView.copy_ = orig

    def test_constant_payloads_are_copied_once_not_every_cycle(self):
        mods = load_mega()
        feat, per = mods["features"], mods["periodic"]
        rows = [[(t * K + j) % E for j in range(K)] for t in range(16)]
        sites = ["layer-0", "layer-1"]

        def run():
            with install(all_reduce=lambda v, op=None, group=None: None) as torch_mod:
                _counting_tensor(torch_mod)
                buf = FakeBuffer(rows, E, WORLD, 0, hidden=H, intermediate_hidden=I)
                pipe = feat.BatchedFeaturePipeline(buf, capacity=CAP, auto_grow=False)
                tags = {s: per._site_tag(s, WORLD) for s in sites}
                for _ in range(CYCLES):
                    for i, s in enumerate(sites):
                        pipe.extract(i, buf, 16, tag=tags[s])
                    pipe.flush(buf.group)
                return pipe

        pipe, hits = self._count_copies(run)
        tag_base, ctrl_base = pipe._tag_base(), pipe._ctrl_base()
        tag_writes = [h for h in hits if tag_base <= h[0] < tag_base + CAP * feat.TAG_LANES]
        ctrl_writes = [h for h in hits if h[0] == ctrl_base]
        self.assertEqual(len(tag_writes), len(sites),
                         f"{len(tag_writes)} tag copies for {CYCLES} cycles over {len(sites)} sites")
        self.assertEqual(len(ctrl_writes), 1,
                         f"{len(ctrl_writes)} request copies for {CYCLES} flushes at one band")

    def test_growth_restages_both_regions(self):
        mods = load_mega()
        feat, per = mods["features"], mods["periodic"]
        rows = [[(t * K + j) % E for j in range(K)] for t in range(16)]

        def run():
            with install(all_reduce=lambda v, op=None, group=None: None) as torch_mod:
                _counting_tensor(torch_mod)
                buf = FakeBuffer(rows, E, WORLD, 0, hidden=H, intermediate_hidden=I)
                pipe = feat.BatchedFeaturePipeline(buf, capacity=CAP, auto_grow=True)
                tag = per._site_tag("s", WORLD)
                bases = []
                for cap in (CAP, 64):
                    pipe._grow(cap)
                    bases.append(pipe._ctrl_base())
                    pipe.extract(0, buf, 16, tag=tag)
                    pipe.flush(buf.group)
                    self.assertEqual(
                        pipe._gpu[pipe._tag_base():pipe._tag_base() + feat.IDENTITY_LANES].tolist(),
                        list(tag), "tag lost across growth")
                    want = [0] * WORLD
                    want[0] = 1 << pipe._band()
                    self.assertEqual(
                        pipe._gpu[pipe._ctrl_base():pipe._ctrl_base() + WORLD].tolist(), want,
                        "request lanes lost across growth")
                return bases

        bases, hits = self._count_copies(run)
        ctrl_writes = [h for h in hits if h[0] in bases]
        self.assertGreaterEqual(len(ctrl_writes), len(bases),
                                "growth did not re-stage the request")

    def test_a_changed_tag_on_the_same_slot_is_restaged(self):
        mods = load_mega()
        feat, per = mods["features"], mods["periodic"]
        rows = [[(t * K + j) % E for j in range(K)] for t in range(16)]
        with install(all_reduce=lambda v, op=None, group=None: None) as torch_mod:
            _counting_tensor(torch_mod)
            buf = FakeBuffer(rows, E, WORLD, 0, hidden=H, intermediate_hidden=I)
            pipe = feat.BatchedFeaturePipeline(buf, capacity=CAP, auto_grow=False)
            for site in ("x", "x", "y", "y", "x"):
                tag = per._site_tag(site, WORLD)
                pipe.extract(0, buf, 16, tag=tag)
                self.assertEqual(
                    pipe._gpu[pipe._tag_base():pipe._tag_base() + feat.IDENTITY_LANES].tolist(),
                    list(tag), f"slot 0 did not follow the tag change to {site}")


if __name__ == "__main__":
    unittest.main()
