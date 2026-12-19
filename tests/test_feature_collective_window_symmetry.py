"""The batched feature collective must reduce a rank-independent window.

``BatchedFeaturePipeline._active_buffers()`` used to return the whole concat buffer on
CPU but only ``_active_sites * vec_len`` elements on CUDA. ``_active_sites`` counts the
call sites THIS rank extracted, so two ranks that register different site sets issued
``all_reduce`` with different element counts -- which NCCL does not tolerate (hang or
corruption), even though the number of collectives per step matched.

Measured on the host with CUDA-shaped doubles before the fix (2 ranks, 40 forwards,
default ``lag=1``, ``vec_len = E + 2*W = 12``, capacity 16):

  * rank0 sites {a, b}, rank1 site {a}:            sizes [24, 24, 24] vs [12, 12, 12]
  * rank0 sites {a, b}, rank1 sites {a, b, c}:     sizes [24, 24, 24] vs [36, 36, 36]
  * rank0 registers site c at step 20:             sizes [24, 24, 36] vs [24, 24, 24]
  * one-off probe site on rank0 only:              sizes [36, 36, 36] vs [24, 24, 24]

After the fix every one of those is [192, 192, 192] on both ranks (the whole 16-slot
allocation), and the per-site selection sources are unchanged. The CPU-only battery
could not see the defect because the CPU branch already reduced the whole allocation;
these contracts therefore drive the CUDA branch explicitly.

Torch-free: uses the doubles in ``weave_test_doubles`` plus a CUDA-shaped device/stream/
event stand-in, so no GPU, compiler or built extension is needed.
"""
from __future__ import annotations

import contextlib
import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from weave_test_doubles import (FakeBuffer, all_gather_object_factory,  # noqa: E402
                                install, load_mega)

E, K, H, I, MMA = 8, 2, 64, 32, "fp8xfp4"
WORLD = 2
VEC_LEN = E + 2 * WORLD
CAP = 16


def _win():
    """Whole-allocation element count: features + per-slot identity lanes + request lanes."""
    return CAP * (VEC_LEN + load_mega()["features"].TAG_LANES) + WORLD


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


def _buffer(rank, cuda, tokens=1):
    buf = FakeBuffer([[0] * K for _ in range(max(1, tokens))], E, WORLD, rank,
                     hidden=H, intermediate_hidden=I)
    if cuda:
        buf.topk_idx.device = _CudaDev()
    return buf


def _retopk(buf, tokens, cuda):
    buf.set_topk([[0] * K for _ in range(max(1, tokens))])
    if cuda:
        buf.topk_idx.device = _CudaDev()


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


def _prefill(site, tokens):
    return (site, tokens, tokens * WORLD)


def _drive(calls_for_rank, steps=40, lag=1, defer=True, late_site=None, probe_rank=None,
           cuda=True):
    """One in-process rank per entry; return (all_reduce element counts, per-site sources)."""
    mods = load_mega()
    cm, cfgmod, fp, selmod = (mods["costmodel"], mods["config"], mods["fingerprint"],
                              mods["selector"])
    hw = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, WORLD)
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "op.json"
        cm.save_json(_profile_dict(hw.hw_id), path)
        for rank, calls in enumerate(calls_for_rank):
            sizes, sources = [], {}
            env = cfgmod.StartupEnv(costmodel_file=str(path), costmodel_lag=lag)
            selector = selmod.RuntimeSelector(startup_env=env,
                                              hw_querier=lambda ep, device=None: hw)
            buf = _buffer(rank, cuda)

            def _reduce(v, op=None, group=None):
                # Ranks run sequentially here, so there is no rendezvous: model the
                # symmetric deployment, where every rank stages the same local vector
                # and the SUM is WORLD x it. These contracts assert the element COUNT;
                # test_feature_slot_identity.py drives a real summing rendezvous.
                # The trailing WORLD request lanes are per-rank (only rank r writes lane
                # r, everyone else stages 0 there), so a real SUM leaves them intact;
                # scaling them would model every rank writing every lane and would ask
                # for a window nobody requested.
                sizes.append(v.numel())
                n = v.numel()
                v.data = [x * WORLD for x in v.data[:n - WORLD]] + list(v.data[n - WORLD:])

            with install(all_reduce=_reduce,
                         all_gather_object=all_gather_object_factory()) as torch_mod:
                if cuda:
                    _as_cuda(torch_mod)
                if probe_rank == rank:
                    selector.select(buf, 64, MMA, site="one_off_probe",
                                    num_global_tokens=64 * WORLD, defer_sample=defer)
                    if defer:
                        selector.record_sample(buf, 64, site="one_off_probe")
                for step in range(steps):
                    seq = list(calls)
                    if late_site is not None and rank == 0 and step >= late_site[0]:
                        seq = seq + [late_site[1]]
                    for site, tokens, num_global in seq:
                        _retopk(buf, tokens, cuda)
                        got = selector.select(buf, tokens, MMA, site=site,
                                              num_global_tokens=num_global, defer_sample=defer)
                        if defer:
                            selector.record_sample(buf, tokens, site=site)
                        per_site = sources.setdefault(site, {})
                        per_site[got.source] = per_site.get(got.source, 0) + 1
            out.append((sizes, sources))
    return out


class CollectiveWindowSymmetryTests(unittest.TestCase):
    def test_window_is_the_whole_allocation_not_the_local_site_count(self):
        feat = load_mega()["features"]
        for cuda in (True, False):
            with self.subTest(cuda=cuda), install(
                    all_reduce=lambda v, op=None, group=None: None) as torch_mod:
                if cuda:
                    _as_cuda(torch_mod)
                buf = _buffer(0, cuda, tokens=16)
                pipe = feat.BatchedFeaturePipeline(buf, capacity=CAP, auto_grow=True)
                for idx in range(3):
                    pipe.extract(idx, buf, 16)
                    g_buf, c_buf = pipe._active_buffers()
                    self.assertEqual(pipe._active_sites, idx + 1)
                    self.assertEqual(g_buf.numel(), _win(),
                                     f"cuda={cuda} sites={idx + 1}: window follows the local sites")
                    self.assertEqual(c_buf.numel(), _win())

    def test_ranks_with_different_site_sets_reduce_identical_element_counts(self):
        base = [_prefill("a", 1024), _prefill("b", 4096)]
        for other in ([_prefill("a", 1024)], base + [_prefill("c", 2048)]):
            for defer in (True, False):
                with self.subTest(other_sites=len(other), defer=defer):
                    res = _drive([base, other], defer=defer)
                    self.assertEqual(len(res[0][0]), len(res[1][0]), res)
                    self.assertEqual(res[0][0], res[1][0],
                                     f"rank-local collective sizes: {res[0][0]} vs {res[1][0]}")
                    self.assertTrue(res[0][0], "no collective observed")
                    for sizes, _ in res:
                        self.assertEqual(set(sizes), {_win()}, sizes)

    def test_one_off_probe_on_one_rank_keeps_the_window_identical(self):
        base = [_prefill("a", 1024), _prefill("b", 4096)]
        for defer in (True, False):
            with self.subTest(defer=defer):
                res = _drive([base, base], defer=defer, probe_rank=0)
                self.assertEqual(res[0][0], res[1][0], res)
                self.assertEqual(set(res[0][0]), {_win()})

    def test_site_first_seen_midrun_keeps_the_window_identical(self):
        base = [_prefill("a", 1024), _prefill("b", 4096)]
        res = _drive([base, base], late_site=(20, _prefill("c", 2048)))
        self.assertEqual(res[0][0], res[1][0], res)
        self.assertEqual(set(res[0][0]), {_win()})
        # the late site still gets served by the cost model once its sample lands.
        # _drive's collective models full agreement (every rank stages the same vector);
        # a site genuinely absent from another rank is refused under a real cross-rank
        # sum, which test_feature_slot_identity.py drives.
        self.assertGreater(res[0][1]["c"].get("costmodel", 0), 0, res[0][1])

    def test_cpu_and_cuda_shaped_runs_reduce_the_same_window(self):
        base = [_prefill("a", 1024), _prefill("b", 4096)]
        other = [_prefill("a", 1024)]
        cpu = _drive([base, other], cuda=False)
        cuda = _drive([base, other], cuda=True)
        self.assertEqual(cpu[0][0], cuda[0][0])
        self.assertEqual(cpu[1][0], cuda[1][0])
        self.assertEqual(cpu[0][1], cuda[0][1])
        self.assertEqual(cpu[1][1], cuda[1][1])

    def test_growth_capacity_depends_only_on_the_requested_slot_count(self):
        feat = load_mega()["features"]
        caps = []
        for order in (range(6), (5, 0, 1, 2, 3, 4)):
            with install(all_reduce=lambda v, op=None, group=None: None) as torch_mod:
                _as_cuda(torch_mod)
                buf = _buffer(0, True, tokens=16)
                pipe = feat.BatchedFeaturePipeline(buf, capacity=2, auto_grow=True)
                for idx in order:
                    pipe.extract(idx, buf, 16)
                caps.append(pipe.capacity)
                self.assertGreaterEqual(pipe.capacity, 6)
        self.assertEqual(caps[0], caps[1],
                         f"capacity depends on growth history: {caps}")

    def test_unused_slots_stay_zero_and_used_slices_are_unchanged(self):
        feat = load_mega()["features"]
        slices = []
        for n_sites in (1, 3):
            with install(all_reduce=lambda v, op=None, group=None: None) as torch_mod:
                _as_cuda(torch_mod)
                buf = _buffer(0, True, tokens=16)
                pipe = feat.BatchedFeaturePipeline(buf, capacity=CAP, auto_grow=True)
                for idx in range(n_sites):
                    _retopk(buf, 16 + idx, True)
                    pipe.extract(idx, buf, 16 + idx)
                pipe.flush(buf.group)
                slices.append(pipe.cpu_slice(0).tolist())
                tail = pipe._cpu[VEC_LEN:pipe._ctrl_base()].tolist()
                if n_sites == 1:
                    # no tag staged here (extract called without one), so the identity
                    # lanes are part of the zero tail too
                    self.assertEqual(tail, [0] * (pipe._ctrl_base() - VEC_LEN),
                                     "unused slots must be zero on every rank")
                # the request region carries exactly this rank's own window request
                self.assertEqual(pipe._cpu[pipe._ctrl_base():].tolist(),
                                 [1 << (pipe.capacity.bit_length() - 1)] + [0] * (WORLD - 1))
        self.assertEqual(slices[0], slices[1],
                         "extra local sites perturbed the shared site's features")
        self.assertEqual(sum(slices[0][:E]), 16 * K)


if __name__ == "__main__":
    unittest.main()
