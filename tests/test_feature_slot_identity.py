"""The batched feature collective must reduce the SAME site in every slot on every rank.

Equal element counts (test_feature_collective_window_symmetry) are necessary but not
sufficient. ``PeriodicEngine`` assigns ``_Site.idx = len(b.sites)`` -- the order THIS rank
first saw the key -- and ``BatchedFeaturePipeline`` sums slot-wise. When ranks register the
same site set in a different order, or one rank registers an extra one-off probe site
first, slot ``i`` holds different sites and the SUM silently mixes two layers' routings.

Measured on the host with a real summing rendezvous (2 ranks, 40 forwards, default
``lag=1``) BEFORE the fix:

  * same order (control):     site0 -> bm64, site1 -> bm96, features == the true global sum
  * rank1 registers (1, 0):   BOTH sites on BOTH ranks pick bm96; site0's features are a
                              mixture, so the 64-token balanced layer is steered by the
                              4096-token hot layer's routing
  * one-off probe on rank0:   rank0 site0 -> bm96 while rank1 site0 -> bm64: the ranks
                              DIVERGE, which for a collective kernel is a hang/corruption

After the fix each extract stages a per-site identity tag into lanes reduced by the SAME
collective (no extra collective, no extra D2H), and a sample whose buffer has any impure
slot is refused buffer-wide -- compiled defaults plus one warning, identically on every
rank. The control is unchanged: correct features, correct per-site variants.

Also pins the staging fix that makes the guard usable: the SUM lands in a scratch buffer,
never in the staging buffer, so a slot that is not re-extracted every round keeps its own
local contribution instead of accumulating it once per flush (which drifted the features
and overflowed the int32 identity lanes).

Torch-free: the doubles in ``weave_test_doubles`` plus a real barrier/sum rendezvous, so
no GPU, compiler or built extension is needed.
"""
from __future__ import annotations

import contextlib
import random
import sys
import tempfile
import threading
import types
import unittest
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from weave_test_doubles import (FakeBuffer, FakeVec, install,  # noqa: E402
                                load_mega)

E, K, H, I, MMA = 8, 2, 64, 32, "fp8xfp4"
WORLD = 2
STEPS = 40
CAP = 16
VEC_LEN = E + 2 * WORLD
TOKENS = {0: 64, 1: 4096}


class _CudaDev:
    type = "cuda"
    index = 0

    def __str__(self):
        return "cuda:0"


class _Event:
    def __init__(self):
        self.done = True

    def record(self, stream=None):
        self.done = True

    def query(self):
        return self.done

    def synchronize(self):
        self.done = True


class _Stream:
    def __init__(self, device=None):
        self.device = device

    def wait_event(self, event):
        event.done = True


def _as_cuda(torch_mod):
    torch_mod.cuda = types.SimpleNamespace(
        Event=_Event, Stream=_Stream,
        current_stream=lambda dev=None: _Stream(dev),
        stream=lambda s: contextlib.nullcontext(),
        current_device=lambda: 0)
    return torch_mod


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


def _routing(site, step, rank):
    """site 0: 64 balanced tokens; site 1: 4096 hot tokens (as the multiproc two-site test)."""
    rng = random.Random(4242 * 1000003 + step * 97 + rank)
    if site == 0:
        return [[(t * K + j) % E for j in range(K)] for t in range(TOKENS[0])]
    return [[rng.randrange(2) for _ in range(K)] for _ in range(TOKENS[1])]


def _run(mode, steps=STEPS, lag=1, defer=True, cuda=False, late_site=None):
    """Drive `WORLD` real threads through a summing all_reduce with a real barrier."""
    mods = load_mega()
    cm, cfgmod, fp, selmod, featmod = (mods["costmodel"], mods["config"], mods["fingerprint"],
                                       mods["selector"], mods["features"])
    per = mods["periodic"]
    per._SLOT_WARNED = False
    hw = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, WORLD)
    truth_cache = {}

    def truth_vec(site, step):
        key = (site, step)
        if key not in truth_cache:
            parts = []
            for rank in range(WORLD):
                buf = FakeBuffer(_routing(site, step, rank), E, WORLD, rank)
                vec = FakeVec(VEC_LEN)
                featmod.extract_routing_vec(buf, TOKENS[site], E, WORLD, rank, vec)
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
            barrier.wait()  # every rank staged its local vector
            if rank == 0:
                rows = [stage.get((r, idx)) for r in range(WORLD)]
                if any(r is None or len(r) != n for r in rows):
                    desync.append((idx, [None if r is None else len(r) for r in rows]))
                    stage[("total", idx)] = [0] * n
                else:
                    stage[("total", idx)] = [sum(col) for col in zip(*rows)]
            barrier.wait()  # the sum is ready
            vec.data = list(stage[("total", idx)])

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

        def worker(rank):
            local.rank = rank
            try:
                env = cfgmod.StartupEnv(costmodel_file=str(path), costmodel_lag=lag)
                selector = selmod.RuntimeSelector(startup_env=env,
                                                  hw_querier=lambda ep, device=None: hw)
                buf = FakeBuffer([[0] * K], E, WORLD, rank, hidden=H, intermediate_hidden=I)
                if cuda:
                    buf.topk_idx.device = _CudaDev()
                order = (1, 0) if (mode == "swap_order" and rank % 2 == 1) else (0, 1)
                rec = []
                if mode == "probe_rank0" and rank == 0:
                    selector.select(buf, 64, MMA, site="probe", defer_sample=defer)
                    if defer:
                        selector.record_sample(buf, 64, site="probe")
                for step in range(steps):
                    seq = list(order)
                    if late_site is not None and rank == 0 and step >= late_site:
                        seq = seq + [2]
                    for site in seq:
                        tokens = TOKENS.get(site, 2048)
                        table = (_routing(site, step, rank) if site in TOKENS
                                 else [[(t * K + j) % E for j in range(K)] for t in range(tokens)])
                        buf.set_topk(table)
                        if cuda:
                            buf.topk_idx.device = _CudaDev()
                        got = selector.select(buf, tokens, MMA, site=site, defer_sample=defer)
                        if defer:
                            selector.record_sample(buf, tokens, site=site)
                        st = selector._periodic._bufs.get(buf).sites.get(site)
                        vec = None if st.vec is None else (
                            st.vec.tolist() if hasattr(st.vec, "tolist") else list(st.vec))
                        rec.append(dict(step=step, site=site, source=got.source,
                                        variant=got.variant, idx=st.idx, used=st.used, vec=vec))
                results[rank] = rec
            except BaseException as exc:  # noqa: BLE001
                errors[rank] = f"{type(exc).__name__}: {exc}"

        threads = [threading.Thread(target=worker, args=(r,)) for r in range(WORLD)]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with install(all_reduce=all_reduce, all_gather_object=gather) as torch_mod:
                if cuda:
                    _as_cuda(torch_mod)
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(90)
        return dict(results=results, errors=errors, sizes=sizes, desync=desync,
                    truth_vec=truth_vec, alive=[t.is_alive() for t in threads],
                    warnings=[str(x.message) for x in caught],
                    tag_lanes=featmod.TAG_LANES)


def _final(rec):
    out = {}
    for r in rec:
        out[r["site"]] = r
    return out


class SlotIdentityTests(unittest.TestCase):
    def _assert_clean(self, res):
        self.assertFalse(any(res["alive"]), "a rank hung (collective desync?)")
        self.assertEqual(res["errors"], [None] * WORLD, res["errors"])
        self.assertFalse(res["desync"], res["desync"])
        self.assertEqual(res["sizes"][0], res["sizes"][1],
                         f"rank-local collective sizes: {res['sizes'][0]} vs {res['sizes'][1]}")
        self.assertTrue(res["sizes"][0], "no collective observed")

    def test_control_same_order_keeps_correct_per_site_features(self):
        for cuda in (False, True):
            with self.subTest(cuda=cuda):
                res = _run("same_order", cuda=cuda)
                self._assert_clean(res)
                for rank, rec in enumerate(res["results"]):
                    last = _final(rec)
                    for site in (0, 1):
                        r = last[site]
                        self.assertEqual(r["source"], "costmodel", r)
                        self.assertEqual(r["vec"], res["truth_vec"](site, r["used"]),
                                         f"rank{rank} site{site} features are not the global sum")
                    self.assertEqual(last[0]["variant"], "bm64", last[0])
                    self.assertEqual(last[1]["variant"], "bm96", last[1])
                self.assertFalse([w for w in res["warnings"] if "call-site slot" in w])

    def test_rank_dependent_registration_order_refuses_identically_on_every_rank(self):
        for defer in (True, False):
            with self.subTest(defer=defer):
                res = _run("swap_order", defer=defer)
                self._assert_clean(res)
                for rank, rec in enumerate(res["results"]):
                    for site, r in _final(rec).items():
                        self.assertEqual(r["source"], "compiled_default",
                                         f"rank{rank} site{site} steered on mixed features: {r}")
                self.assertTrue([w for w in res["warnings"] if "call-site slot" in w],
                                "no warning for a mixed slot")

    def test_one_off_probe_on_one_rank_refuses_identically_on_every_rank(self):
        res = _run("probe_rank0")
        self._assert_clean(res)
        finals = [_final(rec) for rec in res["results"]]
        for rank, last in enumerate(finals):
            for site in (0, 1):
                self.assertEqual(last[site]["source"], "compiled_default",
                                 f"rank{rank} site{site}: {last[site]}")
        # the refusal is the SAME on every rank: no rank may serve what another refused
        self.assertEqual({s: r["source"] for s, r in finals[0].items()},
                         {s: r["source"] for s, r in finals[1].items()})

    def test_site_only_some_ranks_call_does_not_refuse_the_shared_sites(self):
        res = _run("same_order", late_site=20)
        self._assert_clean(res)
        for rank, rec in enumerate(res["results"]):
            last = _final(rec)
            for site in (0, 1):
                self.assertEqual(last[site]["source"], "costmodel", f"rank{rank} site{site}")
                self.assertEqual(last[site]["vec"], res["truth_vec"](site, last[site]["used"]))

    def test_sample_consumed_while_pure_does_not_outlive_the_mapping(self):
        """A mixed slot must be refused at a consume step on every rank, never at lag 1.

        Another rank registering a site later can turn a pure slot into a mixed one. The
        sample already consumed must not outlive the mapping -- but the verdict may only be
        refreshed where the reduced lanes are already on the host, i.e. at the consume step
        (``CONSUME_LAG`` after the flush). Reading them on the first quiet step instead
        host-blocks at lag 1, which drains the launch queue with nothing queued beyond the
        sync point and leaves the GPU idle while the host rebuilds run-ahead. That bubble was
        measured as a constant per-call regression on H20 and B300; see
        ``test_periodic_consume_lag``.

        Driven with REAL flushes and a summing collective: this rank keeps staging its OWN
        tag while the other ranks put a DIFFERENT site in slot 0, so the reduced identity is
        mixed. The verdict reads the reduced "found mixed" flag, which an owner stages from
        the PREVIOUS reduced identity, so the refusal lands on the consume step of the
        SECOND flush -- one generation of detection latency, identical on every rank. The
        quiet steps in between must issue neither a collective nor a host wait, and must keep
        serving the previous sample rather than the unreadable new one.
        """
        mods = load_mega()
        cm, cfgmod, fp, selmod, feat, per = (mods["costmodel"], mods["config"],
                                             mods["fingerprint"], mods["selector"],
                                             mods["features"], mods["periodic"])
        per._SLOT_WARNED = False
        hw = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, WORLD)

        def group_sum(v, op=None, group=None):
            # the trailing WORLD window-request lanes are per-rank, so a real SUM
            # leaves them as staged (see weave_test_doubles.fill_group_sum)
            n = len(v.data)
            v.data = [x * WORLD for x in v.data[:n - WORLD]] + list(v.data[n - WORLD:])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "op.json"
            cm.save_json(_profile_dict(hw.hw_id), path)
            env = cfgmod.StartupEnv(costmodel_file=str(path), costmodel_lag=1)
            s = selmod.RuntimeSelector(startup_env=env, hw_querier=lambda ep, device=None: hw)
            buf = FakeBuffer(_routing(0, 0, 0), E, WORLD, 0, hidden=H, intermediate_hidden=I)
            with install(all_reduce=group_sum, all_gather_object=lambda o, x, group=None:
                         o.__setitem__(slice(None), [x] * WORLD)):
                for _ in range(per.CONSUME_LAG + 2):
                    got = s.select(buf, TOKENS[0], MMA, site=0, defer_sample=True)
                    s.record_sample(buf, TOKENS[0], site=0)
                self.assertEqual(got.source, "costmodel")
                b = s._periodic._bufs.get(buf)
                st = b.sites[0]
                self.assertIsNotNone(st.vec)
                pipe = b.pipeline
                # another rank put a DIFFERENT site in slot 0: model it in the SUM, so this
                # rank keeps staging its own tag while the reduced identity becomes mixed
                other = per._site_tag("other-rank-site", WORLD)
                base = pipe._tag_base()

                def mixed_sum(v, op=None, group=None):
                    n = len(v.data)
                    d = [x * WORLD for x in v.data[:n - WORLD]] + list(v.data[n - WORLD:])
                    for j in range(feat.IDENTITY_LANES):
                        d[base + j] = st.tag[j] + (WORLD - 1) * other[j]
                    v.data = d

                waits, ar, sources = [], [], {}
                real_event = pipe._event

                class _CountingEvent:
                    def record(self, stream=None):
                        return real_event.record(stream)

                    def query(self):
                        return real_event.query()

                    def synchronize(self):
                        waits.append(step)
                        return real_event.synchronize()

                pipe._event = _CountingEvent()
                first_flush = per.RECOMPUTE_N
                second_flush = 2 * per.RECOMPUTE_N
                consume_step = second_flush + per.CONSUME_LAG

                def reduce_and_record(v, op=None, group=None):
                    ar.append(step)
                    mixed_sum(v, op, group)

                with install(all_reduce=reduce_and_record):
                    for step in range(per.CONSUME_LAG + 2, consume_step + 1):
                        got = s.select(buf, TOKENS[0], MMA, site=0, defer_sample=True)
                        s.record_sample(buf, TOKENS[0], site=0)
                        sources[step] = got.source
                self.assertEqual(sources[consume_step], "compiled_default",
                                 "a consumed sample outlived the slot mapping")
                self.assertIsNone(st.vec)
                self.assertEqual(ar, [first_flush, second_flush],
                                 "the lifetime check must not add a collective")
                self.assertEqual([w for w in waits
                                  if w not in (first_flush + per.CONSUME_LAG, consume_step)], [],
                                 f"host wait outside the consume step: {waits}")
                for step in range(per.CONSUME_LAG + 2, consume_step):
                    self.assertEqual(sources[step], "costmodel",
                                     f"step {step} dropped a sample the reduced flag still called pure")

    def test_identity_lanes_ride_the_same_collective_and_window(self):
        res = _run("same_order")
        self._assert_clean(res)
        win = CAP * (VEC_LEN + res["tag_lanes"]) + WORLD
        for sizes in res["sizes"]:
            self.assertEqual(set(sizes), {win}, sizes)
        # one batched collective per recompute step, exactly as without the lanes
        n = len(res["sizes"][0])
        self.assertLessEqual(n, STEPS // load_mega()["periodic"].RECOMPUTE_N + 2, n)

    def test_stale_slot_does_not_accumulate_its_own_contribution(self):
        """A site extracted once and never again must keep its own global sum, not grow.

        The double models a real group SUM (every rank stages the same local vector), so
        reducing in place would feed the previous sum back into the next flush.
        """
        mods = load_mega()
        feat = mods["features"]

        def group_sum(v, op=None, group=None):
            # the trailing WORLD window-request lanes are per-rank, so a real SUM
            # leaves them as staged (see weave_test_doubles.fill_group_sum)
            n = len(v.data)
            v.data = [x * WORLD for x in v.data[:n - WORLD]] + list(v.data[n - WORLD:])

        with install(all_reduce=group_sum) as torch_mod:
            buf = FakeBuffer([[0] * K for _ in range(16)], E, WORLD, 0,
                             hidden=H, intermediate_hidden=I)
            pipe = feat.BatchedFeaturePipeline(buf, capacity=CAP, auto_grow=True)
            tag = mods["periodic"]._site_tag("once", WORLD)
            pipe.extract(0, buf, 16, tag=tag)
            pipe.flush(buf.group)
            first = pipe.cpu_slice(0).tolist()
            for _ in range(8):
                pipe.extract(1, buf, 16, tag=mods["periodic"]._site_tag("other", WORLD))
                pipe.flush(buf.group)
            self.assertEqual(pipe.cpu_slice(0).tolist(), first,
                             "a slot that is not re-extracted accumulated its own sum")
            self.assertTrue(pipe.slot_identity_ok(0, tag),
                            "the identity lanes drifted/overflowed with the stale slot")
            self.assertEqual(sum(first[:E]), 16 * K * WORLD)

    def test_site_tag_is_stable_and_rank_independent(self):
        per = load_mega()["periodic"]
        for world in (1, 2, 4, 8, 16):
            a = per._site_tag("layer-3", world)
            self.assertEqual(a, per._site_tag("layer-3", world))
            self.assertNotEqual(a, per._site_tag("layer-4", world))
            self.assertEqual(per._site_tag(None, world), per._site_tag(None, world))
            self.assertNotEqual(per._site_tag(None, world), per._site_tag(0, world))
            # dict-equal keys must share a tag (True == 1 as a dict key)
            self.assertEqual(per._site_tag(True, world), per._site_tag(1, world))
            # composite keys must not collide by concatenation
            self.assertNotEqual(per._site_tag(("a,b",), world),
                                per._site_tag(("a", "b"), world))
            self.assertEqual(per._site_tag(("a", 1), world),
                             per._site_tag(["a", 1], world))
            self.assertEqual(len(a), 2)
            for lane in a:
                self.assertGreater(lane, 0)
                self.assertLess(world * lane, 2 ** 31, "reduced lane would overflow int32")

    def test_slot_identity_check_pure_mixed_and_unstaged(self):
        mods = load_mega()
        feat, per = mods["features"], mods["periodic"]
        with install(all_reduce=lambda v, op=None, group=None: None) as torch_mod:
            buf = FakeBuffer([[0] * K for _ in range(16)], E, WORLD, 0,
                             hidden=H, intermediate_hidden=I)
            pipe = feat.BatchedFeaturePipeline(buf, capacity=CAP, auto_grow=True)
            tag_a, tag_b = per._site_tag("a", WORLD), per._site_tag("b", WORLD)
            self.assertTrue(pipe.slot_identity_ok(0, tag_a), "unstaged slot must read as pure")
            pipe.extract(0, buf, 16, tag=tag_a)
            pipe.flush(buf.group)
            self.assertTrue(pipe.slot_identity_ok(0, tag_a))
            self.assertFalse(pipe.slot_identity_ok(0, tag_b),
                             "a different site's tag must not validate this slot")
            # stage a second, different site into the same slot and sum by hand
            pipe.extract(0, buf, 16, tag=tag_b)
            base = pipe._tag_base()
            mixed = [x + y for x, y in zip(tag_a, tag_b)]
            pipe._red[base:base + feat.IDENTITY_LANES].copy_(mixed)
            pipe._cpu[base:base + feat.IDENTITY_LANES].copy_(mixed)
            self.assertFalse(pipe.slot_identity_ok(0, tag_a), "mixed slot passed for tag_a")
            self.assertFalse(pipe.slot_identity_ok(0, tag_b), "mixed slot passed for tag_b")


if __name__ == "__main__":
    unittest.main()
