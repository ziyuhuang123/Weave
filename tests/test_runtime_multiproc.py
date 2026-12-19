"""Multi-process verification of cross-rank-consistent runtime selection.

GOAL_RUNTIME verification items 1-3, run with real OS processes:

  1. one rank's D2H event is deliberately slow; 500 steps of random routing;
     every rank must make the *same* choice at *every* step, with the periodic
     engine's declared features_age (RECOMPUTE_N).
  2. 2000 steps whose token count is random per step and per rank (including 0);
     no hang, and the per-site decision cache / feature-pipeline count never grows.
  3. two call sites alternate on one symmetric buffer with very different routing;
     each site must pick the variant its own routing implies.

The GPU/NCCL half of these properties is measured separately on B300 EP4; here the
collective is a shared-memory sum with a real barrier, so the ranks are genuinely
concurrent processes and a per-rank divergence would show up as a mismatch.

Run: pytest tests/test_runtime_multiproc.py    (torch-free, CPU only)
"""
from __future__ import annotations

import multiprocessing as mp
import random
import sys
import tempfile
import time
import unittest
from multiprocessing import shared_memory
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from weave_test_doubles import (  # noqa: E402
    ControllableEvent, FakeBuffer, FakeVec, install, load_mega,
)

E, K, H, I, MMA = 8, 2, 64, 32, "fp8xfp4"
WORLD = 4
VARIANTS = ("bm64", "bm96")
# BatchedFeaturePipeline stages every site in one buffer of this many slots.
PIPE_CAPACITY = 256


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


def _routing(seed: int, step: int, rank: int, tokens: int, kind: str):
    rng = random.Random(seed * 1000003 + step * 97 + rank)
    if kind == "hot":
        return [[rng.randrange(2) for _ in range(K)] for _ in range(tokens)]
    if kind == "balanced":
        return [[(t * K + j) % E for j in range(K)] for t in range(tokens)]
    return [[rng.randrange(E) for _ in range(K)] for _ in range(tokens)]


def _worker(rank, world, steps, slots_per_rank, seed, profile_path, vec_shm, res_shm, barrier,
            slow_rank, mode, growth_shm, plan_shm):
    """One rank: drive RuntimeSelector.select() for `steps` steps, record every choice."""
    M = load_mega()
    cfgmod, selmod, featmod, fp = M["config"], M["selector"], M["features"], M["fingerprint"]
    hw = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, world)
    vec_len = E + 2 * world
    # the staging allocation also carries TAG_LANES identity lanes per slot, reduced by
    # the same collective (features.BatchedFeaturePipeline)
    vec_stride = PIPE_CAPACITY * (vec_len + featmod.TAG_LANES)

    vmem = shared_memory.SharedMemory(name=vec_shm)
    rmem = shared_memory.SharedMemory(name=res_shm)
    gmem = shared_memory.SharedMemory(name=growth_shm)
    pmem = shared_memory.SharedMemory(name=plan_shm)
    vecs = memoryview(vmem.buf).cast("i")
    res = memoryview(rmem.buf).cast("i")
    growth = memoryview(gmem.buf).cast("i")
    plans = memoryview(pmem.buf).cast("B")
    PLAN_BYTES = 256

    def all_gather_object(out_list, obj, group=None):
        raw = str(obj).encode("utf-8")[:PLAN_BYTES - 1]
        base = rank * PLAN_BYTES
        for i in range(PLAN_BYTES):
            plans[base + i] = 0
        for i, byte in enumerate(raw):
            plans[base + i] = byte
        barrier.wait()
        for r in range(world):
            off = r * PLAN_BYTES
            chunk = bytes(plans[off:off + PLAN_BYTES]).split(b"\x00", 1)[0]
            out_list[r] = chunk.decode("utf-8")
        barrier.wait()

    def all_reduce(vec, op=None, group=None):
        # The batched pipeline reduces its whole multi-site staging buffer in ONE
        # collective, not one vector per site, so the double must be length-agnostic.
        n = len(vec.data)
        assert n <= vec_stride, f"vector of {n} exceeds the shared staging area"
        base = rank * vec_stride
        for i in range(n):
            vecs[base + i] = vec.data[i]
        barrier.wait()
        total = [0] * n
        for r in range(world):
            off = r * vec_stride
            for i in range(n):
                total[i] += vecs[off + i]
        barrier.wait()
        vec.data = total

    if rank == slow_rank:
        real_make_event = featmod._make_event

        def slow_event(torch_mod, is_cuda):
            ev = ControllableEvent(complete_after_queries=4)
            ev._slow_sync = True
            return ev

        featmod._make_event = slow_event
        real_sync = ControllableEvent.synchronize

        def slow_sync(self):
            if getattr(self, "_slow_sync", False):
                time.sleep(0.0005)
            real_sync(self)

        ControllableEvent.synchronize = slow_sync

    effective_path = profile_path
    if mode == "mismatch" and rank == slow_rank:
        effective_path = str(profile_path) + ".missing"
    env = cfgmod.StartupEnv(costmodel_file=str(effective_path), costmodel_lag=1)
    selector = selmod.RuntimeSelector(startup_env=env, hw_querier=lambda ep, device=None: hw)
    buf = FakeBuffer([[0] * K], E, world, rank, hidden=H, intermediate_hidden=I)

    rng = random.Random(seed + rank)
    max_decisions = 0
    max_pipelines = 0
    max_entries = 0
    distinct_tokens = set()
    try:
        with install(all_reduce=all_reduce, all_gather_object=all_gather_object):
            for step in range(steps):
                if mode == "two_sites":
                    for site in (0, 1):
                        tokens = 64 if site == 0 else 4096
                        kind = "balanced" if site == 0 else "hot"
                        table = _routing(seed, step, rank, tokens, kind)
                        buf.set_topk(table)
                        got = selector.select(buf, tokens, MMA, site=site)
                        slot = rank * slots_per_rank + step * 2 + site
                        res[slot * 2] = (
                            VARIANTS.index(got.variant) if got.variant in VARIANTS else -1)
                        res[slot * 2 + 1] = (
                            -1 if got.features_age is None else got.features_age)
                else:
                    tokens = rng.choice([0, 1, 7, 33, 64, 129, 257]) if mode == "random" else 64
                    distinct_tokens.add(tokens)
                    table = _routing(seed, step, rank, tokens, "uniform") or [[0] * K]
                    buf.set_topk(table)
                    got = selector.select(buf, tokens, MMA)
                    slot = rank * slots_per_rank + step
                    res[slot * 2] = (
                        VARIANTS.index(got.variant) if got.variant in VARIANTS else -1)
                    res[slot * 2 + 1] = (
                        -1 if got.features_age is None else got.features_age)
                bs = selector._buffer_sites.get(buf)
                pb = selector._periodic._bufs.get(buf)
                if pb is not None:
                    max_pipelines = max(max_pipelines, 1 if pb.pipeline is not None else 0)
                    for st in pb.sites.values():
                        max_decisions = max(max_decisions, len(st.by_bin) + len(st.decode))
                max_entries = max(max_entries, len(selector._buffer_sites))
        growth[rank * 5 + 0] = max_decisions
        growth[rank * 5 + 1] = max_entries
        growth[rank * 5 + 2] = len(distinct_tokens)
        growth[rank * 5 + 3] = 1
        growth[rank * 5 + 4] = max_pipelines
    except RuntimeError as exc:
        Path(profile_path).parent.joinpath(f"err_rank{rank}.txt").write_text(str(exc), encoding="utf-8")
        growth[rank * 5 + 3] = 2
    finally:
        vecs.release()
        res.release()
        growth.release()
        plans.release()
        vmem.close()
        rmem.close()
        gmem.close()
        pmem.close()


class MultiProcessRuntimeTests(unittest.TestCase):
    def _run(self, steps, mode, slow_rank=2, seed=20261202, timeout=900):
        M = load_mega()
        cm, fp = M["costmodel"], M["fingerprint"]
        hw = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, WORLD)
        vec_len = E + 2 * WORLD
        slots_per_rank = 2 * steps if mode == "two_sites" else steps
        vmem = shared_memory.SharedMemory(
            create=True, size=WORLD * PIPE_CAPACITY * (vec_len + M["features"].TAG_LANES) * 4)
        rmem = shared_memory.SharedMemory(create=True, size=WORLD * slots_per_rank * 2 * 4)
        gmem = shared_memory.SharedMemory(create=True, size=WORLD * 5 * 4)
        pmem = shared_memory.SharedMemory(create=True, size=WORLD * 256)
        ctx = mp.get_context("spawn")
        barrier = ctx.Barrier(WORLD)
        procs = []
        errors = {}
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "op.json"
                cm.save_json(_profile_dict(hw.hw_id), path)
                for rank in range(WORLD):
                    p = ctx.Process(target=_worker, args=(
                        rank, WORLD, steps, slots_per_rank, seed, str(path), vmem.name, rmem.name,
                        barrier, slow_rank, mode, gmem.name, pmem.name))
                    p.start()
                    procs.append(p)
                deadline = time.time() + timeout
                for p in procs:
                    p.join(max(1.0, deadline - time.time()))
                for p in procs:
                    self.assertFalse(p.is_alive(), "worker hung (collective desync?)")
                    self.assertEqual(p.exitcode, 0, f"worker exited {p.exitcode}")
                rv = memoryview(rmem.buf).cast("i")
                gv = memoryview(gmem.buf).cast("i")
                res, growth = list(rv), list(gv)
                rv.release()
                gv.release()
                for rank in range(WORLD):
                    f = Path(tmp) / f"err_rank{rank}.txt"
                    if f.exists():
                        errors[rank] = f.read_text(encoding="utf-8")
        finally:
            for p in procs:
                if p.is_alive():
                    p.terminate()
                    p.join(5)
            for m in (vmem, rmem, gmem, pmem):
                m.close()
                m.unlink()
        per_rank = [res[r * slots_per_rank * 2:(r + 1) * slots_per_rank * 2] for r in range(WORLD)]
        return per_rank, growth, slots_per_rank, errors

    def test_v1_slow_rank_500_steps_all_ranks_agree(self):
        per_rank, growth, n, _ = self._run(500, "fixed", slow_rank=2)
        ref = per_rank[0]
        age = load_mega()["periodic"].RECOMPUTE_N
        for r in range(1, WORLD):
            self.assertEqual(per_rank[r], ref, f"rank {r} diverged from rank 0")
        for i in range(n):
            variant, got_age = ref[2 * i], ref[2 * i + 1]
            if i == 0:
                self.assertEqual((variant, got_age), (-1, -1))  # compiled default, no features yet
            else:
                self.assertEqual(got_age, age, f"step {i} used age {got_age}, must be RECOMPUTE_N")
                self.assertIn(variant, (0, 1))
        for r in range(WORLD):
            self.assertEqual(growth[r * 5 + 3], 1, "worker did not finish")
            self.assertEqual(growth[r * 5 + 0], 1, "one cached decision per site per sample")
            self.assertEqual(growth[r * 5 + 1], 1, "one buffer -> one cache entry")
            self.assertEqual(growth[r * 5 + 4], 1, "one buffer -> one fixed-capacity pipeline")

    def test_v2_random_tokens_2000_steps_no_growth(self):
        per_rank, growth, n, _ = self._run(2000, "random", slow_rank=1, seed=777)
        ref = per_rank[0]
        age = load_mega()["periodic"].RECOMPUTE_N
        for r in range(1, WORLD):
            self.assertEqual(per_rank[r], ref, f"rank {r} diverged from rank 0")
        for i in range(1, n):
            self.assertEqual(ref[2 * i + 1], age, f"step {i} age != RECOMPUTE_N")
        for r in range(WORLD):
            self.assertEqual(growth[r * 5 + 0], 1, "decision cache grew with distinct token counts")
            self.assertEqual(growth[r * 5 + 1], 1, "selector cache entries grew")
            self.assertEqual(growth[r * 5 + 4], 1, "feature pipelines grew with distinct token counts")
            self.assertGreaterEqual(growth[r * 5 + 2], 5, "test did not vary the token count")

    def test_v3_two_sites_one_buffer_no_cross_contamination(self):
        per_rank, growth, n, _ = self._run(40, "two_sites", slow_rank=3, seed=4242)
        ref = per_rank[0]
        for r in range(1, WORLD):
            self.assertEqual(per_rank[r], ref, f"rank {r} diverged from rank 0")
        site0 = [ref[4 * i] for i in range(1, 40)]
        site1 = [ref[4 * i + 2] for i in range(1, 40)]
        self.assertEqual(set(site0), {VARIANTS.index("bm64")}, site0[:8])
        self.assertEqual(set(site1), {VARIANTS.index("bm96")}, site1[:8])
        for r in range(WORLD):
            self.assertEqual(growth[r * 5 + 0], 1)
            self.assertEqual(growth[r * 5 + 1], 1, "one buffer, two sites -> one buffer entry")
            self.assertEqual(growth[r * 5 + 4], 1, "one buffer, two sites -> one pipeline")

    def test_r1_missing_profile_on_one_rank_errors_everywhere(self):
        """Supervisor review 1: a rank without the profile must not deadlock the group."""
        _, growth, _, errors = self._run(20, "mismatch", slow_rank=1, timeout=180)
        self.assertEqual(sorted(errors), list(range(WORLD)),
                         f"not every rank raised: {sorted(errors)}")
        for rank, msg in errors.items():
            self.assertIn("differs across ranks", msg, f"rank {rank}: {msg}")
            # rank1 has no per-model profile, so it must not serve costmodel.  With the
            # hardware-model fallback it may serve hwmodel instead of compiled_default;
            # either way its branch differs from rank0 and every rank raises.
            self.assertRegex(msg, r"rank1=(compiled_default|hwmodel)\|", f"rank {rank}: {msg}")
            self.assertNotIn("rank1=costmodel|", msg, f"rank {rank}: {msg}")
            self.assertIn("costmodel|", msg, f"rank {rank}: {msg}")
        for r in range(WORLD):
            self.assertEqual(growth[r * 5 + 3], 2, f"rank {r} did not take the error path")


if __name__ == "__main__":
    unittest.main()
