#!/usr/bin/env python3
"""CPU-only host-path micro-benchmark for the MegaMoE quiet step (task hostpath-py).

Measures, on an idle CPU with NO GPU and NO compiled extension (every ``weave_moe._C``
launch entry is replaced by an empty Python function that only records a timestamp):

  (a) ``select_launch_config`` per-call wall time on a quiet step;
  (b) ``mega.weave_mega_moe`` entry -> just before the ``_C.*`` launch call;
  (c) ``ops.weave_mega_moe`` (the SGLang-facing BaseSymmBuffer wrapper) -> before ``_C.*``.

for three buffers: SymmBuffer(fp8xfp4, v2 base), SM90SymmBuffer(fp8xfp8),
SymmBufferV2(fp4xfp4 / nvfp4xnvfp4, v2_sgl base).

A "quiet step" is a forward step between routing samples: no feature extraction, no
collective, no D2H, no host read of the sample.  Calls are classified quiet/non-quiet
with lightweight op counters (the counter wrappers only fire on extract/recompute
steps, so they add nothing to a quiet call).  Reports p50 / mean / p99 over ALL calls
and over QUIET calls only, each from >= ``--calls`` invocations.

Run:  python tests/bench_host_path.py --calls 12000 --out ovh.json
(numpy is imported before torch on purpose: the Windows host BLAS FPE probe aborts otherwise.)
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import types
from pathlib import Path
from unittest import mock

import numpy  # noqa: F401  (import before torch: host BLAS probe aborts otherwise)
import torch
import torch.distributed as dist

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from weave_test_doubles import FakeGroup  # noqa: E402

import weave_moe  # noqa: E402
import weave_moe.mega as mega  # noqa: E402
from weave_moe.mega import config as cfgmod  # noqa: E402
from weave_moe.mega import costmodel as cm  # noqa: E402
from weave_moe.mega import features as feat  # noqa: E402
from weave_moe.mega import fingerprint as fp  # noqa: E402
from weave_moe.mega import periodic as per  # noqa: E402
from weave_moe.mega import selector as sel  # noqa: E402
from weave_moe import ops  # noqa: E402

# --------------------------------------------------------------------------- #
# Stub the compiled extension: launch entries are empty Python functions that
# record the moment they are entered (so "Python before _C" = t_enter - t_start).
# --------------------------------------------------------------------------- #
LAST_C_T = [0.0]


def _launch(*a, **k):
    LAST_C_T[0] = time.perf_counter()
    return None


class _StubLaunchConfig:
    def __init__(self, env=None):
        self.env = dict(env or {})
        self.key_hash = hash(tuple(sorted(self.env.items())))

    @classmethod
    def startup_env(cls):
        return cls({})


def _install_stub_C():
    stub = types.ModuleType("weave_moe._C")
    stub._weave_rocm_stub = False
    stub.init = lambda *a, **k: None
    for name in ("fp8_fp4_mega_moe", "fp8_mega_moe", "fp4_fp4_mega_moe", "bf16_mega_moe"):
        setattr(stub, name, _launch)
    stub.get_block_m_for_mega_moe = lambda *a, **k: 64
    stub.get_num_sms = lambda *a, **k: 152
    stub.extract_routing_vec = lambda *a, **k: None
    stub.reduce_routing_vec = lambda *a, **k: None
    stub.WeaveLaunchConfig = _StubLaunchConfig
    stub.sm90_mega_moe_resolve_config = lambda *a, **k: {"legal": True, "key": ""}
    v2 = types.ModuleType("weave_moe._C.v2")
    v2.fp8_fp4_mega_moe = _launch
    v2.get_block_m_for_mega_moe = lambda *a, **k: 64
    v2.get_token_alignment_for_mega_moe = lambda *a, **k: 1
    stub.v2 = v2
    weave_moe._C = stub
    mega._C = stub
    sys.modules["weave_moe._C"] = stub
    sys.modules["weave_moe._C.v2"] = v2
    return stub


_install_stub_C()

E, K, H, I, SHARED = 8, 2, 64, 32, 0
B200 = fp.HardwareFingerprint(10, 0, "NVIDIA B200", 152, 233472, 126 * 2 ** 20, 2)
H20 = fp.HardwareFingerprint(9, 0, "NVIDIA H20", 78, 233472, 60 * 2 ** 20, 2)


def uniform_topk(tokens, hot=0):
    if hot:
        return [[j % hot for j in range(K)] for _ in range(tokens)]
    return [[(t * K + j) % E for j in range(K)] for t in range(tokens)]


def make_profile(hw, mma, kb):
    if mma == "fp8xfp8":
        d_env, t_env = {}, {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "32"}
        names = ("h_split", "h32")
    else:
        d_env = {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "64:16:128"}
        t_env = {"WEAVE_GEMM1_CONFIG": "96:16", "WEAVE_GEMM2_CONFIG": "96:8"}
        names = ("bm64", "bm96")
    variants = [
        cm.Variant(names[0], d_env, 64, t0_us=4.0, tau_us=10.0, gamma_us=0.05),
        cm.Variant(names[1], t_env, 32 if mma == "fp8xfp8" else 96,
                   t0_us=4.0, tau_us=12.0, gamma_us=0.05),
    ]
    return cm.OpProfile(hw.hw_id,
                        {"E": E, "K": K, "H": H, "I": I, "shared": SHARED,
                         "mma_type": mma, "ep": hw.ep, "kernel_base": kb},
                        {}, variants)


def _shell(kind, rank, world, tokens):
    """A real buffer instance (so isinstance holds) without any GPU allocation."""
    topk = torch.tensor(uniform_topk(tokens), dtype=torch.int64).reshape(tokens, K)
    tw = torch.ones((tokens, K), dtype=torch.float32)
    buf_dummy = torch.zeros(8, dtype=torch.int8)
    handle = types.SimpleNamespace(buffer_ptrs=[0])
    grp = FakeGroup(world, rank)
    if kind == "symm_fp8xfp4":
        b = mega.SymmBuffer.__new__(mega.SymmBuffer)
        b.mma_type = "fp8xfp4"
        b.kernel_base = "v2"
        b._explicit_kernel_base = False
        b.num_ring_tokens = 0
        b.num_sf_ring_tokens = 0
        b.activation = "swiglu"
    elif kind == "sm90":
        b = mega.SM90SymmBuffer.__new__(mega.SM90SymmBuffer)
    elif kind == "v2_fp4":
        b = mega.SymmBufferV2.__new__(mega.SymmBufferV2)
        b.mma_type = "nvfp4xnvfp4"
        b.activation = "swiglu"
        b.recipe = b.recipe_a = b.recipe_b = None
        b.gathered_y = None
        b.x_scales = torch.zeros(tokens, dtype=torch.float32)
    else:
        raise ValueError(kind)
    b.group = grp
    b.num_experts, b.num_topk = E, K
    b.hidden, b.intermediate_hidden = H, I
    b.num_shared_experts = SHARED
    b.num_max_tokens_per_rank = 4096
    b.topk_idx, b.topk_weights = topk, tw
    b.buffer, b.handle = buf_dummy, handle
    b.last_selection = None
    return b


def _weights(kind):
    w = torch.zeros((E, 2 * I, H), dtype=torch.int8)
    sf = torch.zeros((E, 2 * I, H // 32), dtype=torch.int32)
    w2 = torch.zeros((E, H, I), dtype=torch.int8)
    sf2 = torch.zeros((E, H, I // 32), dtype=torch.int32)
    l1, l2 = (w, sf), (w2, sf2)
    if kind == "symm_fp8xfp4":
        pm, bn, kb = "fp8xfp4", "sm100", "v2"
    elif kind == "sm90":
        pm, bn, kb = "fp8xfp8", "sm90", "v1"
    else:
        pm, bn, kb = "fp4xfp4", "sm100", "v2"
    tmw = ops.TransformedMoEWeights(l1_weights=l1, l2_weights=l2,
                                    precision_mode=pm, backend_name=bn)
    return tmw, l1, l2, pm, bn, kb


class Counters:
    __slots__ = ("feat", "ar", "d2h", "reads")

    def __init__(self):
        self.feat = self.ar = self.d2h = self.reads = 0

    def snap(self):
        return (self.feat, self.ar, self.d2h, self.reads)


class Harness:
    def __init__(self, kind, world=2, nsites=4, tokens=256, lag=1):
        self.kind, self.world, self.nsites, self.tokens = kind, world, nsites, tokens
        self.mma = {"symm_fp8xfp4": "fp8xfp4", "sm90": "fp8xfp8", "v2_fp4": "fp4xfp4"}[kind]
        base = H20 if kind == "sm90" else B200
        self.hw = fp.HardwareFingerprint(base.cc_major, base.cc_minor, base.device_name,
                                         base.num_sms, base.smem_per_sm, base.l2_bytes, world)
        kb = {"symm_fp8xfp4": "v2", "sm90": "v1", "v2_fp4": "v2_sgl"}[kind]
        import tempfile
        scratch = REPO / ".bench_scratch"
        scratch.mkdir(exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(dir=str(scratch))
        self.path = Path(self._tmp.name) / "op.json"
        cm.save_json(make_profile(self.hw, self.mma, kb).to_dict(), self.path)
        self.cnt = Counters()
        self.selectors = [self._selector(lag) for _ in range(world)]
        self.buffers = [_shell(kind, r, world, tokens) for r in range(world)]
        tmw, l1, l2, pm, bn, kb2 = _weights(kind)
        self.tmw, self.l1, self.l2 = tmw, l1, l2
        self.outer = [ops.BaseSymmBuffer(b, bn, pm, kernel_base=kb2) for b in self.buffers]
        self.y = [torch.empty((tokens, H), dtype=torch.bfloat16) for _ in range(world)]
        self.step = 0

    def _selector(self, lag):
        env = cfgmod.capture_startup_env({})
        env = cfgmod.StartupEnv(manual_keys=env.manual_keys, manual_config=env.manual_config,
                                costmodel_enabled=True, costmodel_file=str(self.path),
                                costmodel_dir=None, costmodel_lag=lag, costmodel_sync=False)
        return sel.RuntimeSelector(startup_env=env, hw_querier=lambda ep, device=None: self.hw)

    def _global_vec(self):
        out = torch.zeros(E + 2 * self.world, dtype=torch.int32)
        for r, buf in enumerate(self.buffers):
            part = torch.zeros(E + 2 * self.world, dtype=torch.int32)
            feat.extract_routing_vec(buf, buf.topk_idx.shape[0], E, self.world, r, part)
            out += part
        return out

    def _all_reduce(self, v, op=None, group=None):
        self.cnt.ar += 1
        glob = self._global_vec()
        vec_len = E + 2 * self.world
        cap = v.numel() // (vec_len + feat.TAG_LANES)
        for i in range(cap):
            v[i * vec_len:(i + 1) * vec_len].copy_(glob)
        tag_base = cap * vec_len
        ctrl_base = cap * (vec_len + feat.TAG_LANES)
        v[tag_base:ctrl_base].mul_(self.world)

    def _all_gather(self, out_list, obj, group=None):
        for r in range(len(out_list)):
            out_list[r] = obj

    def __enter__(self):
        cnt = self.cnt
        oe = feat.BatchedFeaturePipeline.extract
        oc = feat.BatchedFeaturePipeline.cpu_slice
        flushes = ("flush", "flush_async", "flush_slice")
        of = {n: getattr(feat.BatchedFeaturePipeline, n) for n in flushes}

        def extract(ps, idx, sb, nt, *a, **k):
            cnt.feat += 1
            return oe(ps, idx, sb, nt, *a, **k)

        def cpu_slice(ps, idx):
            cnt.reads += 1
            return oc(ps, idx)

        def mkflush(orig):
            def fl(ps, *a, **k):
                cnt.d2h += 1
                return orig(ps, *a, **k)
            return fl

        self._patches = [
            mock.patch.object(dist, "all_reduce", self._all_reduce),
            mock.patch.object(dist, "all_gather_object", self._all_gather),
            mock.patch.object(feat.BatchedFeaturePipeline, "extract", extract),
            mock.patch.object(feat.BatchedFeaturePipeline, "cpu_slice", cpu_slice),
            mock.patch.object(mega._precision, "current_gpu_arch", lambda *a, **k: None),
        ]
        for n in flushes:
            self._patches.append(mock.patch.object(feat.BatchedFeaturePipeline, n, mkflush(of[n])))
        for p in self._patches:
            p.start()
        self._saved = sel._SELECTOR
        per._HINT_WARNED = False
        return self

    def __exit__(self, *exc):
        sel._SELECTOR = self._saved
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()
        return False

    def _set_rank(self, r):
        sel._SELECTOR = self.selectors[r]

    def call_select(self, r, site):
        self._set_rank(r)
        buf = self.buffers[r]
        n = buf.topk_idx.shape[0]
        hint = n * self.world
        s = sel.select_launch_config(buf, n, self.mma, site=site,
                                     num_global_tokens=hint, defer_sample=True,
                                     is_capturing=False)
        sel.get_runtime_selector().record_sample(buf, n, site=site)
        return s

    def call_mega(self, r, site):
        self._set_rank(r)
        buf = self.buffers[r]
        n = buf.topk_idx.shape[0]
        return mega.weave_mega_moe(self.y[r], self.tmw, None, buf, self.mma,
                                   site=site, num_global_tokens=n * self.world,
                                   is_capturing=False)

    def call_ops(self, r, site):
        self._set_rank(r)
        buf = self.outer[r]
        n = self.buffers[r].topk_idx.shape[0]
        return ops.weave_mega_moe(self.y[r], self.tmw, None, buf, self.mma,
                                  site=site, num_global_tokens=n * self.world,
                                  is_capturing=False)

    def forward(self, fn, site):
        self.step += 1
        return [fn(self, r, site) for r in range(self.world)]


def _stats(vals):
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)
    return dict(n=n, p50=round(statistics.median(s), 4),
                mean=round(statistics.fmean(s), 4),
                p99=round(s[min(n - 1, int(round(0.99 * (n - 1))))], 4))


def measure(kind, style, calls, world, nsites, tokens, warmup):
    fn = {"select": Harness.call_select, "mega": Harness.call_mega, "ops": Harness.call_ops}[style]
    all_us, quiet_us = [], []
    with Harness(kind, world, nsites, tokens) as h:
        for _ in range(warmup):
            for site in range(nsites):
                h.forward(fn, site)
        # confirm steady state reached
        last = h.forward(fn, 0)
        for i in range(calls):
            site = i % nsites
            for r in range(world):
                h._set_rank(r)
                before = h.cnt.snap()
                if style == "select":
                    # time ONLY select_launch_config; record_sample runs untimed after.
                    buf = h.buffers[r]
                    n = buf.topk_idx.shape[0]
                    t0 = time.perf_counter()
                    sel.select_launch_config(buf, n, h.mma, site=site,
                                             num_global_tokens=n * world,
                                             defer_sample=True, is_capturing=False)
                    dt = (time.perf_counter() - t0) * 1e6
                    sel.get_runtime_selector().record_sample(buf, n, site=site)
                else:
                    t0 = time.perf_counter()
                    fn(h, r, site)
                    dt = (LAST_C_T[0] - t0) * 1e6
                after = h.cnt.snap()
                if r == 0:
                    all_us.append(dt)
                    if after == before:
                        quiet_us.append(dt)
            h.step += 1
    return dict(all=_stats(all_us), quiet=_stats(quiet_us),
                quiet_frac=round(len(quiet_us) / max(1, len(all_us)), 4))


def _pin_idle_core():
    """Pin to the least-utilized logical core to avoid migration/contention drift."""
    try:
        import psutil
        util = psutil.cpu_percent(interval=0.5, percpu=True)
        core = min(range(len(util)), key=lambda c: util[c])
        p = psutil.Process()
        p.cpu_affinity([core])
        return core, round(util[core], 1)
    except Exception as exc:
        return None, str(exc)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=12000)
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--nsites", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--kinds", default="symm_fp8xfp4,sm90,v2_fp4")
    ap.add_argument("--styles", default="select,mega,ops")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    core, core_util = _pin_idle_core()
    res = dict(schema="weave_host_path_bench/v2", calls_per_round=args.calls, rounds=args.rounds,
               world=args.world, nsites=args.nsites, tokens_per_rank=args.tokens,
               global_tokens=args.tokens * args.world, warmup=args.warmup,
               pinned_core=core, pinned_core_util_pct=core_util,
               python=sys.version.split()[0], torch=torch.__version__, results={})
    print(f"# pinned core={core} (util {core_util}%), rounds={args.rounds}, "
          f"calls/round={args.calls}", flush=True)
    for kind in args.kinds.split(","):
        res["results"][kind] = {}
        for style in args.styles.split(","):
            rounds = [measure(kind, style, args.calls, args.world, args.nsites,
                              args.tokens, args.warmup) for _ in range(args.rounds)]
            # median-of-rounds for each statistic; spread shows run-to-run stability
            agg = {}
            for grp in ("quiet", "all"):
                vals = [r[grp] for r in rounds if r[grp]]
                agg[grp] = {stat: round(statistics.median([v[stat] for v in vals]), 4)
                            for stat in ("p50", "mean", "p99")} if vals else None
                if vals:
                    agg[grp]["p50_spread"] = [round(v["p50"], 3) for v in vals]
                    agg[grp]["n_total"] = sum(v["n"] for v in vals)
            agg["quiet_frac"] = round(statistics.median([r["quiet_frac"] for r in rounds]), 4)
            res["results"][kind][style] = agg
            q, a = agg["quiet"] or {}, agg["all"] or {}
            print(f"{kind:14s} {style:7s} quiet p50={q.get('p50')} mean={q.get('mean')} "
                  f"p99={q.get('p99')} spread={q.get('p50_spread')} | all p50={a.get('p50')} "
                  f"mean={a.get('mean')} quiet_frac={agg['quiet_frac']}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        print("WROTE", args.out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
