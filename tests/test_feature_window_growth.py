"""The batched feature window must be rank-identical at EVERY flush, not just in shape.

``test_feature_collective_window_symmetry`` pinned the window to the whole allocation and
made ``_grow`` independent of growth history. That is still not enough: ``capacity`` was
the power-of-two band of the largest slot index THIS rank asked for, and ``_Site.idx`` is
local registration order. One rank crossing a band boundary alone therefore reduced a
different element count, which NCCL does not tolerate.

Measured on the host with a real summing rendezvous (2 ranks, 40 forwards, ``lag=1``,
``vec_len = E + 2*W = 12``, 16 shared sites) BEFORE the fix:

  * 16 sites on both ranks:                 sizes [224, 224, 224] on both  (control)
  * 17 sites on both ranks:                 sizes [448, 448, 448] on both  (control)
  * one-off probe on rank1, 16 shared sites: rank0 [224, 224, 224] vs rank1 [448, 448, 448]
                                            -- 3/3 collectives desynchronised
  * 32 shared sites + probe on rank1:        rank0 [448, ...] vs rank1 [896, ...]

The one-off probe is exactly the scenario the slot-identity guard supports, so this was
reachable, not theoretical. After the fix each rank stages the window band it needs into
its OWN lane of a ``world``-lane request region reduced by the SAME all-reduce, and the
window grows only from that reduced (rank-identical) request. Both asymmetric cases above
become [226, 450, 450] / [226, 898, 898] on BOTH ranks, and a symmetric deployment keeps
the exact same window it had before (no payload raised for everyone).

Torch-free: the doubles in ``weave_test_doubles`` plus a real barrier/sum rendezvous, so
no GPU, compiler or built extension is needed.
"""
from __future__ import annotations

import random
import sys
import tempfile
import threading
import unittest
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from weave_test_doubles import FakeBuffer, FakeVec, install, load_mega  # noqa: E402

E, K, H, I, MMA = 8, 2, 64, 32, "fp8xfp4"
WORLD = 2
STEPS = 64
CAP = 16
VEC_LEN = E + 2 * WORLD


def _tokens(site):
    return 256 if int(site) % 2 == 0 else 512


def _routing(site, step, rank):
    rng = random.Random(9176 * 1000003 + step * 97 + rank + int(site) * 31)
    return [[rng.randrange(E) for _ in range(K)] for _ in range(_tokens(site))]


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


def _run(sites_per_rank, probe_rank=None, steps=STEPS, lag=1, defer=True):
    """Drive WORLD real threads through a summing all_reduce with a real barrier."""
    mods = load_mega()
    cm, cfgmod, fp, selmod, featmod = (mods["costmodel"], mods["config"], mods["fingerprint"],
                                       mods["selector"], mods["features"])
    hw = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, WORLD)
    truth_cache = {}

    def truth_vec(site, step):
        key = (site, step)
        if key not in truth_cache:
            parts = []
            for rank in range(WORLD):
                buf = FakeBuffer(_routing(site, step, rank), E, WORLD, rank)
                vec = FakeVec(VEC_LEN)
                featmod.extract_routing_vec(buf, _tokens(site), E, WORLD, rank, vec)
                parts.append(vec.data)
            truth_cache[key] = [sum(col) for col in zip(*parts)]
        return truth_cache[key]

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "op.json"
        cm.save_json(_profile_dict(hw.hw_id), path)
        barrier = threading.Barrier(WORLD, timeout=60)
        lock = threading.Lock()
        stage, gathers = {}, {}
        counts, gcounts = [0] * WORLD, [0] * WORLD
        sizes = [[] for _ in range(WORLD)]
        ctrl = [[] for _ in range(WORLD)]
        desync = []
        local = threading.local()

        def all_reduce(vec, op=None, group=None):
            rank = local.rank
            with lock:
                idx = counts[rank]
                counts[rank] += 1
                sizes[rank].append(vec.numel())
                stage[(rank, idx)] = list(vec.data)
            n = vec.numel()
            barrier.wait()
            if rank == 0:
                rows = [stage.get((r, idx)) for r in range(WORLD)]
                if any(r is None or len(r) != n for r in rows):
                    desync.append((idx, [None if r is None else len(r) for r in rows]))
                    stage[("total", idx)] = [0] * n
                else:
                    stage[("total", idx)] = [sum(col) for col in zip(*rows)]
            barrier.wait()
            vec.data = list(stage[("total", idx)])[:n]
            ctrl[rank].append(list(vec.data[n - WORLD:]))

        def gather(out_list, obj, group=None):
            rank = local.rank
            with lock:
                idx = gcounts[rank]
                gcounts[rank] += 1
                gathers[(rank, idx)] = obj
            barrier.wait()
            if rank == 0:
                for r in range(WORLD):
                    gathers[("out", r, idx)] = [gathers.get((q, idx)) for q in range(WORLD)]
            barrier.wait()
            out_list[:] = gathers[("out", rank, idx)]

        results, errors = [None] * WORLD, [None] * WORLD
        caps = [[] for _ in range(WORLD)]

        def worker(rank):
            local.rank = rank
            try:
                env = cfgmod.StartupEnv(costmodel_file=str(path), costmodel_lag=lag)
                selector = selmod.RuntimeSelector(startup_env=env,
                                                  hw_querier=lambda ep, device=None: hw)
                buf = FakeBuffer([[0] * K], E, WORLD, rank, hidden=H, intermediate_hidden=I)
                hint = _tokens(0) * WORLD
                if probe_rank == rank:
                    selector.select(buf, _tokens(0), MMA, site="probe",
                                    num_global_tokens=hint, defer_sample=defer)
                    if defer:
                        selector.record_sample(buf, _tokens(0), site="probe")
                rec = []
                for step in range(steps):
                    for site in range(sites_per_rank[rank]):
                        buf.set_topk(_routing(site, step, rank))
                        got = selector.select(buf, _tokens(site), MMA, site=site,
                                              num_global_tokens=hint, defer_sample=defer)
                        if defer:
                            selector.record_sample(buf, _tokens(site), site=site)
                        pb = selector._periodic._bufs.get(buf)
                        if pb.pipeline is not None:
                            caps[rank].append(pb.pipeline.capacity)
                        st = pb.sites.get(site)
                        vec = None if st.vec is None else (
                            st.vec.tolist() if hasattr(st.vec, "tolist") else list(st.vec))
                        rec.append(dict(step=step, site=site, source=got.source,
                                        variant=got.variant, idx=st.idx, used=st.used, vec=vec))
                results[rank] = rec
            except BaseException as exc:  # noqa: BLE001
                import traceback
                errors[rank] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

        threads = [threading.Thread(target=worker, args=(r,)) for r in range(WORLD)]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with install(all_reduce=all_reduce, all_gather_object=gather):
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(120)
        return dict(results=results, errors=errors, sizes=sizes, desync=desync, caps=caps,
                    ctrl=ctrl, truth_vec=truth_vec, alive=[t.is_alive() for t in threads],
                    warnings=[str(x.message) for x in caught], tag_lanes=featmod.TAG_LANES)


def _bands(seq):
    """Consecutive distinct capacities, in order."""
    out = []
    for c in seq:
        if not out or out[-1] != c:
            out.append(c)
    return out


class WindowGrowthTests(unittest.TestCase):
    def _assert_symmetric(self, res):
        self.assertFalse(any(res["alive"]), "a rank hung (collective desync?)")
        self.assertEqual(res["errors"], [None] * WORLD, res["errors"])
        self.assertFalse(res["desync"], res["desync"])
        self.assertEqual(res["sizes"][0], res["sizes"][1],
                         f"rank-local collective sizes: {res['sizes'][0]} vs {res['sizes'][1]}")
        self.assertTrue(res["sizes"][0], "no collective observed")
        self.assertEqual(_bands(res["caps"][0]), _bands(res["caps"][1]),
                         "the two ranks walked different window bands")

    def test_one_off_probe_across_a_band_boundary_keeps_every_flush_symmetric(self):
        """16 shared sites + a probe on one rank: 16 vs 17 sites used to be 16 vs 32 slots."""
        for defer in (True, False):
            with self.subTest(defer=defer):
                res = _run([16, 16], probe_rank=1, defer=defer)
                self._assert_symmetric(res)
                self.assertEqual(_bands(res["caps"][0]), [16, 32], res["caps"])
                win16 = 16 * (VEC_LEN + res["tag_lanes"]) + WORLD
                win32 = 32 * (VEC_LEN + res["tag_lanes"]) + WORLD
                for sizes in res["sizes"]:
                    self.assertEqual(sizes[0], win16, sizes)
                    self.assertEqual(set(sizes[1:]), {win32}, sizes)

    def test_next_band_boundary_is_symmetric_too(self):
        res = _run([32, 32], probe_rank=1)
        self._assert_symmetric(res)
        self.assertEqual(_bands(res["caps"][0]), [16, 64], res["caps"])

    def test_symmetric_deployment_keeps_the_tight_window(self):
        """No payload raised for everyone: the converged window is the old band fit."""
        for n in (1, 2, 16, 17, 61):
            with self.subTest(sites=n):
                res = _run([n, n], steps=48)
                self._assert_symmetric(res)
                want = max(CAP, 1 << (n - 1).bit_length())
                self.assertEqual(res["caps"][0][-1], want,
                                 f"{n} sites: window {res['caps'][0][-1]} != tight fit {want}")

    def test_out_of_window_site_falls_back_then_is_served_with_true_features(self):
        res = _run([17, 17], steps=64)
        self._assert_symmetric(res)
        for rank, rec in enumerate(res["results"]):
            hi = [r for r in rec if r["site"] == 16]
            early = [r for r in hi if r["step"] < 16]
            late = [r for r in hi if r["step"] >= 48]
            self.assertTrue(early and all(r["source"] == "compiled_default" for r in early),
                            f"rank{rank}: an unreduced slot was served")
            self.assertTrue(late and all(r["source"] == "costmodel" for r in late),
                            f"rank{rank}: the site never got served after growth: {late[-3:]}")
            for r in late:
                self.assertEqual(r["vec"], res["truth_vec"](16, r["used"]),
                                 f"rank{rank} site16 features are not the true global sum")

    def test_request_lanes_ride_the_same_collective_within_the_step_budget(self):
        res = _run([17, 17], probe_rank=1)
        self._assert_symmetric(res)
        n = len(res["sizes"][0])
        self.assertLessEqual(n, STEPS // load_mega()["periodic"].RECOMPUTE_N + 2, n)
        self.assertEqual(len(res["ctrl"][0]), n)
        # every rank sees the same reduced request, and each lane carries one rank's band
        for a, b in zip(res["ctrl"][0], res["ctrl"][1]):
            self.assertEqual(a, b, "the reduced request is not rank-identical")
            for lane in a:
                self.assertEqual(lane & (lane - 1), 0, f"request lane {lane} is not one band")

    def test_growth_converges_and_never_runs_away(self):
        res = _run([17, 17], steps=64)
        self._assert_symmetric(res)
        self.assertEqual(_bands(res["caps"][0]), [16, 32], res["caps"])
        self.assertEqual(res["caps"][0][-1], 32)

    def test_local_need_never_grows_the_window_before_the_exchange(self):
        """The core invariant: growth reads REDUCED data only, never the local request."""
        mods = load_mega()
        feat, per = mods["features"], mods["periodic"]
        with install(all_reduce=lambda v, op=None, group=None: None):
            buf = FakeBuffer([[0] * K for _ in range(16)], E, WORLD, 0,
                             hidden=H, intermediate_hidden=I)
            pipe = feat.BatchedFeaturePipeline(buf, capacity=CAP, auto_grow=False)
            tag_hi = per._site_tag("s16", WORLD)
            self.assertFalse(pipe.extract(16, buf, 16, tag=tag_hi),
                             "a slot outside the window must not be staged")
            self.assertEqual(pipe.capacity, CAP, "the local request grew the window directly")
            self.assertTrue(pipe.extract(0, buf, 16, tag=per._site_tag("s0", WORLD)))
            pipe.flush(buf.group)
            self.assertEqual(pipe.capacity, CAP,
                             "the flush that carries a request may not apply it itself")
            pipe.flush(buf.group)
            self.assertEqual(pipe.capacity, 32, "the reduced request did not take effect")
            self.assertTrue(pipe.extract(16, buf, 16, tag=tag_hi))
            for _ in range(6):
                pipe.flush(buf.group)
            self.assertEqual(pipe.capacity, 32, "the window kept growing after it was satisfied")

    def test_request_region_carries_only_this_ranks_lane(self):
        mods = load_mega()
        feat, per = mods["features"], mods["periodic"]
        with install(all_reduce=lambda v, op=None, group=None: None):
            buf = FakeBuffer([[0] * K for _ in range(16)], E, WORLD, 1,
                             hidden=H, intermediate_hidden=I)
            pipe = feat.BatchedFeaturePipeline(buf, capacity=CAP, auto_grow=False)
            pipe.extract(0, buf, 16, tag=per._site_tag("s0", WORLD))
            pipe.flush(buf.group)
            base = pipe._ctrl_base()
            self.assertEqual(pipe._cpu[base:].tolist(), [0, 1 << 4])
            self.assertEqual(pipe._total_elems(), CAP * (VEC_LEN + feat.TAG_LANES) + WORLD)

    def test_lag0_keeps_immediate_growth_and_its_slice_count(self):
        """``flush_slice`` reduces one vec_len slice, a count independent of capacity."""
        mods = load_mega()
        feat, per = mods["features"], mods["periodic"]
        sizes = []
        with install(all_reduce=lambda v, op=None, group=None: sizes.append(v.numel())):
            buf = FakeBuffer([[0] * K for _ in range(16)], E, WORLD, 0,
                             hidden=H, intermediate_hidden=I)
            pipe = feat.BatchedFeaturePipeline(buf, capacity=CAP, auto_grow=True)
            for idx in (0, 16, 40):
                self.assertTrue(pipe.extract(idx, buf, 16, tag=per._site_tag(idx, WORLD)))
                pipe.flush_slice(idx, buf.group)
            self.assertEqual(pipe.capacity, 64)
            self.assertEqual(sizes, [VEC_LEN] * 3, sizes)

    def test_tag_range_is_shared_with_the_identity_lanes(self):
        mods = load_mega()
        feat, per = mods["features"], mods["periodic"]
        for world in (1, 2, 4, 8, 16):
            lo, hi = feat.tag_range(world)
            for key in ("layer-3", None, 7, ("a", 1)):
                for lane in per._site_tag(key, world):
                    self.assertGreaterEqual(lane, lo)
                    self.assertLess(lane, hi)
                    self.assertLess(world * lane, 2 ** 31)


if __name__ == "__main__":
    unittest.main()
