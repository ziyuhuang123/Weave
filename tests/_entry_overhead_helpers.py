"""Shared CPU-only harness for tests/test_entry_overhead_contracts*.py."""
from __future__ import annotations

import sys
import tempfile
import warnings
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy  # noqa: E402,F401  (import before torch: host BLAS probe aborts otherwise)
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from weave_test_doubles import FakeGroup  # noqa: E402

import weave_moe.mega as mega  # noqa: E402
from weave_moe.mega import config as cfgmod  # noqa: E402
from weave_moe.mega import costmodel as cm  # noqa: E402
from weave_moe.mega import features as feat  # noqa: E402
from weave_moe.mega import fingerprint as fp  # noqa: E402
from weave_moe.mega import periodic as per  # noqa: E402
from weave_moe.mega import selector as sel  # noqa: E402
import weave_moe.backends.nv as _nv  # defining module for patched globals

E, K, H, I, SHARED = 8, 2, 64, 32, 0
WORLD = 4
H20 = fp.HardwareFingerprint(9, 0, "NVIDIA H20", 78, 233472, 60 * 2 ** 20, WORLD)
B200 = fp.HardwareFingerprint(10, 0, "NVIDIA B200", 152, 233472, 126 * 2 ** 20, WORLD)


def make_profile(hw, mma):
    """An explicit compiled-default variant plus one tuned variant (winner flips with load)."""
    if mma == "fp8xfp8":
        default_env, tuned_env = {}, {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "32"}
        names = ("h_split", "h32")
    else:
        default_env = {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "64:16:128"}
        tuned_env = {"WEAVE_GEMM1_CONFIG": "96:16", "WEAVE_GEMM2_CONFIG": "96:8"}
        names = ("bm64", "bm96")
    variants = [
        cm.Variant(names[0], default_env, 64, t0_us=4.0, tau_us=10.0, gamma_us=0.05),
        cm.Variant(names[1], tuned_env, 32 if mma == "fp8xfp8" else 96,
                   t0_us=4.0, tau_us=12.0, gamma_us=0.05),
    ]
    return cm.OpProfile(hw.hw_id,
                        {"E": E, "K": K, "H": H, "I": I, "shared": SHARED, "mma_type": mma,
                         "ep": hw.ep},
                        {}, variants)


class FakeBuffer:
    """CPU stand-in for a symmetric MegaMoE buffer (real torch routing tensors)."""

    def __init__(self, topk, rank, world=WORLD, mma_type="fp8xfp4", max_tokens=4096):
        self.topk_idx = torch.tensor(topk, dtype=torch.int64).reshape(len(topk), K)
        self.num_experts, self.num_topk = E, K
        self.hidden, self.intermediate_hidden = H, I
        self.num_shared_experts = SHARED
        self.num_max_tokens_per_rank = int(max_tokens)
        self.group = FakeGroup(world, rank)
        self.mma_type = mma_type
        self.last_selection = None

    def set_topk(self, topk):
        self.topk_idx = torch.tensor(topk, dtype=torch.int64).reshape(len(topk), K)


class SM90Buffer(FakeBuffer):
    def __init__(self, topk, rank, world=WORLD, **kw):
        super().__init__(topk, rank, world, mma_type="fp8xfp8", **kw)


def uniform_topk(tokens, hot=0):
    if hot:
        return [[j % hot for j in range(K)] for _ in range(tokens)]
    return [[(t * K + j) % E for j in range(K)] for t in range(tokens)]


class Counters:
    def __init__(self):
        self.feat = self.ar = self.d2h = self.reads = self.ag = 0
        self.order = []

    def snapshot(self):
        return (self.feat, self.ar, self.d2h, self.reads, self.ag)

    def delta(self, before):
        return tuple(a - b for a, b in zip(self.snapshot(), before))


class EntryHarness:
    """Drive the real public entry with a real selector, counting every GPU-side op."""

    def __init__(self, tmp, mma, hw, ranks=WORLD, tokens=None, lag=1, sync=False):
        self.mma, self.hw, self.ranks = mma, hw, ranks
        self.tokens = list(tokens) if tokens is not None else [64] * ranks
        self.path = Path(tmp) / f"op_{mma}.json"
        cm.save_json(make_profile(hw, mma).to_dict(), self.path)
        self.cnt = Counters()
        self.selectors = [self._selector(lag, sync) for _ in range(ranks)]
        self.buffers = [self._buffer(r, self.tokens[r]) for r in range(ranks)]
        self.step = 0
        self.dispatches = 0

    def _buffer(self, rank, tokens):
        cls = SM90Buffer if self.mma == "fp8xfp8" else FakeBuffer
        return cls(uniform_topk(tokens), rank, self.ranks)

    def _selector(self, lag, sync):
        env = cfgmod.capture_startup_env({})
        env = cfgmod.StartupEnv(
            manual_keys=env.manual_keys, manual_config=env.manual_config,
            costmodel_enabled=True, costmodel_file=str(self.path), costmodel_dir=None,
            costmodel_lag=lag, costmodel_sync=sync)
        return sel.RuntimeSelector(startup_env=env, hw_querier=lambda ep, device=None: self.hw)

    def _global_vec(self):
        """Exact cross-rank SUM of the real extraction code path (what NCCL would do)."""
        out = torch.zeros(E + 2 * self.ranks, dtype=torch.int32)
        for r, buf in enumerate(self.buffers):
            part = torch.zeros(E + 2 * self.ranks, dtype=torch.int32)
            feat.extract_routing_vec(buf, buf.topk_idx.shape[0], E, self.ranks, r, part)
            out += part
        return out

    def _all_reduce(self, v, op=None, group=None):
        self.cnt.ar += 1
        self.cnt.order.append(("all_reduce", self.step))
        vec_len = E + 2 * self.ranks
        glob = self._global_vec()
        # Only the feature region is chunked by vec_len. The trailing identity lanes
        # (features.TAG_LANES per slot) reduce to ranks x the staged tag when every rank
        # registers the same sites, which is the deployment these contracts drive.
        cap = v.numel() // (vec_len + feat.TAG_LANES)
        for i in range(cap):
            v[i * vec_len:(i + 1) * vec_len].copy_(glob)
        tag_base = cap * vec_len
        ctrl_base = cap * (vec_len + feat.TAG_LANES)
        v[tag_base:ctrl_base].mul_(self.ranks)
        # The trailing `ranks` window-request lanes are per-rank: only rank r writes lane
        # r and every other rank stages 0 there, so a real SUM leaves them intact. Scaling
        # them would ask for a window nobody requested and grow it once per flush.

    def _all_gather(self, out_list, obj, group=None):
        # Count EVERY all_gather_object call (zero filtering): production steady state
        # must issue ZERO per-step object collectives so multi-rank latency never regresses.
        self.cnt.ag += 1
        for r in range(len(out_list)):
            out_list[r] = obj

    def _dispatch(self, mode, y, l1, l2, sym_buffer, config, kwargs):
        self.cnt.order.append(("dispatch", self.step))
        self.dispatches += 1
        return y

    def __enter__(self):
        cnt = self.cnt
        orig_extract = feat.BatchedFeaturePipeline.extract
        orig_cpu_slice = feat.BatchedFeaturePipeline.cpu_slice
        flushes = ("flush", "flush_async", "flush_slice")
        orig_flush = {n: getattr(feat.BatchedFeaturePipeline, n) for n in flushes}

        def extract(pipe_self, idx, sym_buf, nt, *a, **k):
            cnt.feat += 1
            cnt.order.append(("extract", self.step))
            return orig_extract(pipe_self, idx, sym_buf, nt, *a, **k)

        def cpu_slice(pipe_self, idx):
            cnt.reads += 1
            cnt.order.append(("cpu_slice", self.step))
            return orig_cpu_slice(pipe_self, idx)

        def make_flush(name, orig):
            def flush(pipe_self, *a, **k):
                cnt.d2h += 1
                cnt.order.append((name, self.step))
                return orig(pipe_self, *a, **k)
            return flush

        self._patches = [
            mock.patch.object(_nv, "SymmBuffer", FakeBuffer),
            mock.patch.object(_nv, "SM90SymmBuffer", SM90Buffer),
            mock.patch.object(_nv, "_weave_dispatch", self._dispatch),
            mock.patch.object(mega._precision, "current_gpu_arch", lambda *_a, **_kw: None),
            mock.patch.object(dist, "all_reduce", self._all_reduce),
            mock.patch.object(dist, "all_gather_object", self._all_gather),
            mock.patch.object(feat.BatchedFeaturePipeline, "extract", extract),
            mock.patch.object(feat.BatchedFeaturePipeline, "cpu_slice", cpu_slice),
        ]
        for name in flushes:
            self._patches.append(mock.patch.object(
                feat.BatchedFeaturePipeline, name, make_flush(name, orig_flush[name])))
        for p in self._patches:
            p.start()
        self._saved_selector = sel._SELECTOR
        per._HINT_WARNED = False
        return self

    def __exit__(self, *exc):
        sel._SELECTOR = self._saved_selector
        for p in reversed(self._patches):
            p.stop()
        return False

    def call(self, rank, *, site=0, hint=None, tokens=None, capture=False, config=None):
        """One public-entry call on ``rank``; returns (Selection, per-call op delta)."""
        buf = self.buffers[rank]
        if tokens is not None:
            buf.set_topk(uniform_topk(tokens))
        n = buf.topk_idx.shape[0]
        y = torch.empty((n, H), dtype=torch.bfloat16)
        sel._SELECTOR = self.selectors[rank]
        before = self.cnt.snapshot()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if capture:
                # The capture gate also requires a CUDA buffer; these doubles are CPU
                # tensors, so drive the gate itself (the branch under test is the same).
                with mock.patch.object(sel, "_is_stream_capturing", lambda _buf: True):
                    mega.weave_mega_moe(y, "L1", "L2", buf, mma_type=self.mma, site=site,
                                        config=config, num_global_tokens=hint)
            else:
                mega.weave_mega_moe(y, "L1", "L2", buf, mma_type=self.mma, site=site,
                                    config=config, num_global_tokens=hint)
        return buf.last_selection, self.cnt.delta(before)

    def forward(self, *, site=0, hint=None, capture=False, config=None):
        """One forward step on every rank (lockstep, as NCCL requires)."""
        self.step += 1
        return [self.call(r, site=site, hint=hint, capture=capture, config=config)
                for r in range(self.ranks)]


class EntryOverheadBase:
    def setUp(self):
        per._HINT_WARNED = False
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = self._tmp.name
