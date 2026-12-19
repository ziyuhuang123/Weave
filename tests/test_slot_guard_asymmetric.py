"""The buffer-wide slot-identity verdict must not depend on the LOCAL site set.

``PeriodicEngine._slots_pure`` used to iterate only the sites THIS rank registered:

    all(pipe.slot_identity_ok(s2.idx, s2.tag)
        for s2 in b.sites.values() if s2.idx < pipe.capacity)

The reduced identity lanes are rank-identical, but *which* slots get checked is not.
When the ranks register asymmetric site sets, a rank with fewer sites never inspects a
slot that another rank mixed, so the verdicts diverge -- exactly the cross-rank variant
fork the guard exists to prevent.

Reproduced here on the host with a real summing rendezvous (3 ranks, default ``lag=1``):

  * rank0 {X}, rank1 {X, Y}, rank2 {X, Z} (Y != Z): slot0 = 3*tagX (pure),
    slot1 = tagY + tagZ (mixed). BEFORE the fix rank0 checks only slot0 -> "pure" ->
    keeps the cost-model variant for X, while rank1/rank2 check slot1 -> "mixed" ->
    fall back to compiled_default. The SAME site X is served a different variant on
    different ranks: a collective-kernel geometry fork (hang / corruption).
    AFTER the fix every rank inspects EVERY slot of the window from the reduced
    (rank-identical) lanes, so all three refuse identically.

  * one rank registers an extra one-off site (probe-first shifts the slots and mixes
    them; an extra last site stays a pure partial slot): the verdict is the SAME on
    every rank in both cases.

  * symmetric registration (control): no slot is mixed, the verdict is "clean", and
    the cost model still selects per-site variants from the true global-sum features.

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

E, K, H, I, MMA = 12, 2, 64, 32, "fp8xfp4"
WORLD = 3
STEPS = 40
CAP = 16
VEC_LEN = E + 2 * WORLD
TOKENS = {"layer-X": 64, "layer-Y": 4096, "layer-Z": 4096}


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
    """Shared site X: 64 balanced tokens; the extra sites: hot 4096-token routings."""
    tokens = TOKENS.get(site, 256)
    rng = random.Random(7777 * 1000003 + step * 97 + rank + sum(map(ord, str(site))))
    if tokens == 64:
        return [[(t * K + j) % E for j in range(K)] for t in range(tokens)]
    return [[rng.randrange(2) for _ in range(K)] for _ in range(tokens)]


def _run3(site_lists, steps=STEPS, lag=1, defer=True):
    """Drive ``WORLD`` real threads through a summing all_reduce with a real barrier.

    ``site_lists[r]`` is the ordered list of site keys rank r registers/calls each step.
    """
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
                if site not in site_lists[rank]:
                    continue  # a rank that never calls the site stages nothing
                buf = FakeBuffer(_routing(site, step, rank), E, WORLD, rank)
                vec = FakeVec(VEC_LEN)
                featmod.extract_routing_vec(buf, TOKENS.get(site, 256), E, WORLD, rank, vec)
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
            barrier.wait()
            if rank == 0:
                rows = [stage.get((r, idx)) for r in range(WORLD)]
                if any(r is None or len(r) != n for r in rows):
                    desync.append((idx, [None if r is None else len(r) for r in rows]))
                    stage[("total", idx)] = [0] * n
                else:
                    stage[("total", idx)] = [sum(col) for col in zip(*rows)]
            barrier.wait()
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
                rec = []
                for step in range(steps):
                    for site in site_lists[rank]:
                        tokens = TOKENS.get(site, 256)
                        buf.set_topk(_routing(site, step, rank))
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
                import traceback
                errors[rank] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

        threads = [threading.Thread(target=worker, args=(r,)) for r in range(WORLD)]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with install(all_reduce=all_reduce, all_gather_object=gather):
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(90)
        return dict(results=results, errors=errors, sizes=sizes, desync=desync,
                    truth_vec=truth_vec, alive=[t.is_alive() for t in threads],
                    warnings=[str(x.message) for x in caught], tag_lanes=featmod.TAG_LANES)


def _final(rec):
    out = {}
    for r in rec:
        out[r["site"]] = r
    return out


class AsymmetricSlotGuardTests(unittest.TestCase):
    def _assert_clean(self, res):
        self.assertFalse(any(res["alive"]), "a rank hung (collective desync?)")
        self.assertEqual(res["errors"], [None] * WORLD, res["errors"])
        self.assertFalse(res["desync"], res["desync"])
        for r in range(1, WORLD):
            self.assertEqual(res["sizes"][0], res["sizes"][r],
                             f"rank-local collective sizes: {res['sizes'][0]} vs {res['sizes'][r]}")
        self.assertTrue(res["sizes"][0], "no collective observed")

    def test_asymmetric_site_sets_refuse_identically_on_every_rank(self):
        """The review's 3-rank example: rank0 {X}, rank1 {X,Y}, rank2 {X,Z}, Y != Z.

        Slot1 is mixed (tagY+tagZ). rank0 has no site there, so the OLD own-sites-only
        check never inspects it and keeps the cost-model variant for X, while rank1/2
        refuse. The verdict must be the SAME on all three ranks.
        """
        for defer in (True, False):
            with self.subTest(defer=defer):
                res = _run3([["layer-X"], ["layer-X", "layer-Y"], ["layer-X", "layer-Z"]],
                            defer=defer)
                self._assert_clean(res)
                # the SHARED site X must carry the SAME source on every rank at EVERY step
                per_step = [{r["step"]: r["source"] for r in rec if r["site"] == "layer-X"}
                            for rec in res["results"]]
                for step in per_step[0]:
                    col = [ps[step] for ps in per_step]
                    self.assertEqual(len(set(col)), 1,
                                     f"step {step}: site X source diverged across ranks: {col}")
                finals = [_final(rec) for rec in res["results"]]
                sources = [f["layer-X"]["source"] for f in finals]
                # the refusal (or acceptance) of the SHARED site X must be rank-identical
                self.assertEqual(len(set(sources)), 1,
                                 f"site X verdict diverged across ranks: {sources}")
                # slot1 genuinely mixes two sites -> every rank must refuse buffer-wide
                for rank, last in enumerate(finals):
                    for site, r in last.items():
                        self.assertEqual(r["source"], "compiled_default",
                                         f"rank{rank} site{site} steered on mixed features: {r}")
                self.assertTrue([w for w in res["warnings"] if "call-site slot" in w],
                                "no warning for a mixed slot")

    def test_asymmetric_coincidence_mixed_sum_refuses_identically(self):
        """The hard case the structural guess misses: a mixed sum that looks pure.

        rank0 {X}, rank1 {X, layer-0}, rank2 {X, layer-2}. slot1 = tag(layer-0)+tag(layer-2)
        has BOTH lanes even, so it equals 2*avg with avg itself inside the tag range -- a
        "mixed sum looks like a clean multiple of a valid tag" coincidence. A verdict that
        only guesses purity from the summed identity lanes would call slot1 pure on rank0
        (which owns no site there) while rank1/rank2 refuse, forking site X. The reduced
        flag lane propagates the owners' EXACT per-tag detection to every rank, so all
        three refuse identically even though the sum is structurally indistinguishable
        from a pure slot.
        """
        mods = load_mega()
        per, feat = mods["periodic"], mods["features"]
        y, z = "layer-0", "layer-2"
        g = [a + b for a, b in zip(per._site_tag(y, WORLD), per._site_tag(z, WORLD))]
        lo, hi = feat.tag_range(WORLD)
        # pin the coincidence: both lanes even and their average is a valid-range tag
        self.assertTrue(all(x % 2 == 0 for x in g),
                        f"test keys no longer produce the even-lane coincidence: {g}")
        self.assertTrue(all(lo <= x // 2 < hi for x in g),
                        f"the mixed average is not inside the tag range: {g}")
        for defer in (True, False):
            with self.subTest(defer=defer):
                res = _run3([["layer-X"], ["layer-X", y], ["layer-X", z]], defer=defer)
                self._assert_clean(res)
                # the shared site X must carry the SAME source on every rank at EVERY
                # step -- not just at the end. The verdict reads only the reduced flag,
                # so no rank ever refuses a flush before the others (zero divergence).
                per_step = [{r["step"]: r["source"] for r in rec if r["site"] == "layer-X"}
                            for rec in res["results"]]
                for step in per_step[0]:
                    col = [ps[step] for ps in per_step]
                    self.assertEqual(len(set(col)), 1,
                                     f"step {step}: site X source diverged across ranks: {col}")
                finals = [_final(rec) for rec in res["results"]]
                sources = [f["layer-X"]["source"] for f in finals]
                self.assertEqual(len(set(sources)), 1,
                                 f"coincidence verdict diverged across ranks: {sources}")
                for rank, last in enumerate(finals):
                    for site, r in last.items():
                        self.assertEqual(r["source"], "compiled_default",
                                         f"rank{rank} site{site} steered on mixed features: {r}")
                self.assertTrue([w for w in res["warnings"] if "call-site slot" in w],
                                "no warning for a mixed slot")

    def test_one_off_probe_on_one_rank_refuses_identically(self):
        """A probe registered FIRST on one rank shifts its slots and mixes them."""
        res = _run3([["probe", "layer-X", "layer-Y"],
                     ["layer-X", "layer-Y"],
                     ["layer-X", "layer-Y"]])
        self._assert_clean(res)
        finals = [_final(rec) for rec in res["results"]]
        for rank, last in enumerate(finals):
            for site in ("layer-X", "layer-Y"):
                self.assertEqual(last[site]["source"], "compiled_default",
                                 f"rank{rank} site{site}: {last[site]}")
        shared = [{s: r["source"] for s, r in f.items() if s in ("layer-X", "layer-Y")}
                  for f in finals]
        self.assertTrue(all(s == shared[0] for s in shared),
                        f"one-off probe verdict diverged: {shared}")

    def test_extra_last_site_on_one_rank_keeps_shared_sites_consistent(self):
        """An extra site registered LAST on one rank is a pure partial slot (m=1).

        It must not refuse the shared sites, and the verdict must still be rank-identical.
        """
        res = _run3([["layer-X", "layer-Y", "extra"],
                     ["layer-X", "layer-Y"],
                     ["layer-X", "layer-Y"]])
        self._assert_clean(res)
        finals = [_final(rec) for rec in res["results"]]
        for rank, last in enumerate(finals):
            for site in ("layer-X", "layer-Y"):
                self.assertEqual(last[site]["source"], "costmodel",
                                 f"rank{rank} site{site}: {last[site]}")
        shared = [{s: r["source"] for s, r in f.items() if s in ("layer-X", "layer-Y")}
                  for f in finals]
        self.assertTrue(all(s == shared[0] for s in shared),
                        f"extra-site verdict diverged: {shared}")

    def test_symmetric_control_keeps_correct_per_site_features(self):
        """No mixing: the verdict is clean and the cost model selects from the true sum."""
        res = _run3([["layer-X", "layer-Y"]] * WORLD)
        self._assert_clean(res)
        for rank, rec in enumerate(res["results"]):
            last = _final(rec)
            for site in ("layer-X", "layer-Y"):
                r = last[site]
                self.assertEqual(r["source"], "costmodel", r)
                self.assertEqual(r["vec"], res["truth_vec"](site, r["used"]),
                                 f"rank{rank} site{site} features are not the global sum")
        self.assertFalse([w for w in res["warnings"] if "call-site slot" in w])


if __name__ == "__main__":
    unittest.main()
