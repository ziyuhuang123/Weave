#!/usr/bin/env python3
"""CPU-only host-overhead bench for the hostfast2 quiet-step fast path.

Measures, for each of the three MegaMoE buffer kinds (SymmBuffer fp8xfp4 on the
v2 inference base, SM90SymmBuffer fp8xfp8, SymmBufferV2 fp4xfp4 v2):

  * select_launch_config quiet-step p50 / mean (the periodic selector path);
  * weave_mega_moe entry -> kernel-call host p50 / mean, with the corresponding
    ``_C`` kernel entry replaced by an empty Python function so kernel time is
    excluded.

On a host without the compiled extension this measures the pure-Python FALLBACK
path (the C++ fast path is unavailable). The authoritative numbers are measured
on the remote build host with the extension compiled; this script is the CPU
rehearsal and the fallback baseline.

Usage:
  python tests/bench_host_fast2.py --out <json> [--iters 2000] [--warmup 128]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import types
import warnings
from pathlib import Path
from unittest import mock

import numpy  # noqa: F401  (import before torch: host BLAS probe aborts otherwise)
import torch
import torch.distributed as dist

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
# Prefer the source tree only when it carries a compiled extension or no weave_moe
# is installed; otherwise (remote wheel-only venv) use the installed package so the
# measured _C is the compiled one, not the _C-less source copy.
try:
    import weave_moe as _probe  # noqa: F401
    _installed = True
except ImportError:
    _installed = False
if not _installed or any((REPO / "weave_moe").glob("_C*.so")):
    sys.path.insert(0, str(REPO))

from weave_test_doubles import FakeGroup  # noqa: E402

import weave_moe  # noqa: E402
import weave_moe.mega as mega  # noqa: E402
from weave_moe.mega import config as cfgmod  # noqa: E402
from weave_moe.mega import costmodel as cm  # noqa: E402
from weave_moe.mega import fingerprint as fp  # noqa: E402
from weave_moe.mega import periodic as per  # noqa: E402
from weave_moe.mega import selector as selmod  # noqa: E402
from weave_moe.mega import v2 as v2mod  # noqa: E402

E, K, H, I = 8, 2, 64, 32
TOKENS = 1024


def make_profile(hw, mma):
    variants = [
        cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "64:16:128"},
                   64, t0_us=4.0, tau_us=10.0, gamma_us=0.05),
        cm.Variant("bm96", {"WEAVE_GEMM1_CONFIG": "96:16", "WEAVE_GEMM2_CONFIG": "96:8"},
                   96, t0_us=4.0, tau_us=12.0, gamma_us=0.05),
    ]
    return cm.OpProfile(hw.hw_id,
                        {"E": E, "K": K, "H": H, "I": I, "shared": 0, "mma_type": mma,
                         "ep": hw.ep}, {}, variants)


class CPUSymmBuffer(mega.SymmBuffer):
    def __init__(self, mma_type, world=1, rank=0, max_tokens=8192):
        self.group = FakeGroup(world, rank)
        self.num_experts, self.num_topk = E, K
        self.hidden, self.intermediate_hidden = H, I
        self.num_shared_experts = 0
        self.num_max_tokens_per_rank = max_tokens
        self.mma_type, self.activation = mma_type, "swiglu"
        self.kernel_base = "v2" if mma_type in ("fp8xfp4", "fp8xfp8") else "v1"
        self._explicit_kernel_base = False
        self.topk_idx = torch.zeros((0, K), dtype=torch.int64)
        self.topk_weights = torch.zeros((0, K), dtype=torch.float32)
        self.buffer = torch.zeros(1, dtype=torch.int8)
        self.handle = types.SimpleNamespace(buffer_ptrs=[0])
        self.num_ring_tokens = 0
        self.num_sf_ring_tokens = 0
        self.last_selection = None

    def set_topk(self, n, hot=0):
        rows = ([[j % hot for j in range(K)] for _ in range(n)] if hot
                else [[(t * K + j) % E for j in range(K)] for t in range(n)])
        self.topk_idx = torch.tensor(rows, dtype=torch.int64).reshape(n, K)


class CPUSM90Buffer(mega.SM90SymmBuffer):
    def __init__(self, world=1, rank=0, max_tokens=8192):
        self.group = FakeGroup(world, rank)
        self.num_experts, self.num_topk = E, K
        self.hidden, self.intermediate_hidden = H, I
        self.num_max_tokens_per_rank = max_tokens
        self.topk_idx = torch.zeros((0, K), dtype=torch.int64)
        self.buffer = torch.zeros(1, dtype=torch.int8)
        self.handle = types.SimpleNamespace(buffer_ptrs=[0])
        self.last_selection = None

    def set_topk(self, n, hot=0):
        rows = ([[j % hot for j in range(K)] for _ in range(n)] if hot
                else [[(t * K + j) % E for j in range(K)] for t in range(n)])
        self.topk_idx = torch.tensor(rows, dtype=torch.int64).reshape(n, K)


class CPUSymmBufferV2(mega.SymmBufferV2):
    def __init__(self, world=1, rank=0, max_tokens=8192):
        self.group = FakeGroup(world, rank)
        self.num_experts, self.num_topk = E, K
        self.hidden, self.intermediate_hidden = H, I
        self.num_shared_experts = 0
        self.num_max_tokens_per_rank = max_tokens
        self.mma_type, self.activation = "nvfp4xnvfp4", "swiglu"
        self.recipe, self.recipe_a, self.recipe_b = (1, 1, 16), None, None
        self.gathered_y = None
        self.topk_idx = torch.zeros((0, K), dtype=torch.int64)
        self.x_scales = torch.zeros((0,), dtype=torch.float32)
        self.buffer = torch.zeros(1, dtype=torch.int8)
        self.handle = types.SimpleNamespace(buffer_ptrs=[0])
        self.last_selection = None

    def set_topk(self, n, hot=0):
        rows = ([[j % hot for j in range(K)] for _ in range(n)] if hot
                else [[(t * K + j) % E for j in range(K)] for t in range(n)])
        self.topk_idx = torch.tensor(rows, dtype=torch.int64).reshape(n, K)


def make_fake_c():
    """A _C stand-in whose kernel entries are empty Python functions (CPU host)."""
    def noop(*a, **k):
        return None
    fake = types.ModuleType("weave_moe._C_fake")
    fake.__getattr__ = lambda name: noop
    fake.WeaveLaunchConfig = None          # to_cpp_config -> None
    fake.get_block_m_for_mega_moe = None   # regret guard -> v1 ladder
    fake.get_num_sms = lambda: 152
    v2ns = types.ModuleType("weave_moe._C_fake.v2")
    v2ns.__getattr__ = lambda name: noop
    fake.v2 = v2ns
    return fake


def build_selector(mma, hw, profile_path):
    env = cfgmod.capture_startup_env({})
    env = cfgmod.StartupEnv(
        manual_keys=env.manual_keys, manual_config=env.manual_config,
        costmodel_enabled=True, costmodel_file=str(profile_path), costmodel_dir=None,
        costmodel_lag=1, costmodel_sync=False)
    return selmod.RuntimeSelector(startup_env=env, hw_querier=lambda ep, device=None: hw)


def time_call(fn, iters):
    samples = []
    pc = time.perf_counter_ns
    for _ in range(iters):
        t0 = pc()
        fn()
        samples.append((pc() - t0) / 1000.0)  # us
    return samples


def summarize(samples):
    s = sorted(samples)
    return {"p50_us": round(statistics.median(s), 3),
            "mean_us": round(statistics.mean(s), 3),
            "p90_us": round(s[int(0.9 * (len(s) - 1))], 3),
            "n": len(s)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=128)
    args = ap.parse_args(argv)

    hw = fp.HardwareFingerprint(10, 0, "NVIDIA B200", 152, 233472, 126 * 2 ** 20, 1)
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="hf2_bench_"))
    profiles = {}
    for mma in ("fp8xfp4", "fp8xfp8", "fp4xfp4"):
        p = tmp / f"op_{mma}.json"
        cm.save_json(make_profile(hw, mma).to_dict(), p)
        profiles[mma] = p

    has_ext = getattr(weave_moe, "_HAS_CUDA_EXT", False)
    results = {"compiled_extension": bool(has_ext), "tokens": TOKENS, "world": 1,
               "iters": args.iters, "buffers": {}}

    kinds = [
        ("SymmBuffer_fp8xfp4", CPUSymmBuffer("fp8xfp4"), "fp8xfp4", "L1", "L2"),
        ("SM90SymmBuffer_fp8xfp8", CPUSM90Buffer(), "fp8xfp8", "L1", "L2"),
        ("SymmBufferV2_fp4xfp4", CPUSymmBufferV2(), "fp4xfp4", ("w", "sf"), ("w", "sf")),
    ]

    def noop(*a, **k):
        return None

    patches = [mock.patch.object(dist, "all_reduce", noop),
               mock.patch.object(dist, "all_gather_object",
                                 lambda out, obj, group=None: out.__setitem__(slice(None), [obj] * len(out)))]
    if has_ext:
        # Real compiled _C: no-op ONLY the kernel launch entries so the C++ quiet-step
        # fast path and the real to_cpp_config stay active (authoritative host timing).
        real_c = weave_moe._C
        for kn in ("fp8_fp4_mega_moe", "fp8_mega_moe", "fp4_fp4_mega_moe", "bf16_mega_moe"):
            if hasattr(real_c, kn):
                patches.append(mock.patch.object(real_c, kn, noop))
        if hasattr(real_c, "v2") and hasattr(real_c.v2, "fp8_fp4_mega_moe"):
            patches.append(mock.patch.object(real_c.v2, "fp8_fp4_mega_moe", noop))
        results["kernel_noop"] = "real _C, launch entries replaced"
    else:
        fake_c = make_fake_c()
        patches += [mock.patch.object(weave_moe, "_C", fake_c),
                    mock.patch.object(mega, "_C", fake_c),
                    mock.patch.object(v2mod, "_C_V2", fake_c.v2)]
        results["kernel_noop"] = "fake _C (CPU fallback host)"

    from contextlib import ExitStack
    with ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        stack.enter_context(warnings.catch_warnings())
        warnings.simplefilter("ignore")
        # Quiet steps with a VARYING global token count (representative of serving,
        # where consecutive steps rescale the sample to a new token bin instead of
        # hitting the fixed-token last_tokens shortcut).
        gcycle = [1024, 1100, 950, 1200, 880, 1150, 900, 1024]
        for name, buf, mma, l1, l2 in kinds:
            buf.set_topk(TOKENS)
            selector = build_selector(mma, hw, profiles[mma])
            selmod._SELECTOR = selector
            pc = time.perf_counter_ns

            def run_select(g):
                s = selmod.select_launch_config(buf, TOKENS, mma, site=0,
                                                num_global_tokens=g, defer_sample=True,
                                                is_capturing=False)
                if s.profile_path is not None and s.source in ("costmodel", "compiled_default"):
                    selector.record_sample(buf, TOKENS, site=0)
                return s

            # Warm up to steady state with the token cycle (bins get cached).
            for i in range(args.warmup):
                run_select(gcycle[i % len(gcycle)])
            # Fixed-token quiet step (last_tokens shortcut).
            sel_fixed = []
            for _ in range(args.iters):
                t0 = pc(); run_select(TOKENS); sel_fixed.append((pc() - t0) / 1000.0)
            # Varying-token quiet step (per-bin rescale / cached-bin lookup).
            sel_vary = []
            for i in range(args.iters):
                g = gcycle[i % len(gcycle)]
                t0 = pc(); run_select(g); sel_vary.append((pc() - t0) / 1000.0)
            # Entry -> kernel host timing (kernel is a no-op), varying tokens.
            y = torch.empty((TOKENS, H), dtype=torch.bfloat16)
            entry_samples = []
            for i in range(args.iters):
                g = gcycle[i % len(gcycle)]
                t0 = pc()
                mega.weave_mega_moe(y, l1, l2, buf, mma_type=mma, site=0,
                                    num_global_tokens=g, is_capturing=False)
                entry_samples.append((pc() - t0) / 1000.0)
            results["buffers"][name] = {
                "select_fixed": summarize(sel_fixed),
                "select_varying": summarize(sel_vary),
                "entry_to_kernel": summarize(entry_samples),
                "last_source": buf.last_selection.source if buf.last_selection else None,
            }
            rb = results["buffers"][name]
            print(f"{name}: select_fixed p50={rb['select_fixed']['p50_us']}us "
                  f"select_varying p50={rb['select_varying']['p50_us']}us "
                  f"mean={rb['select_varying']['mean_us']}us | "
                  f"entry p50={rb['entry_to_kernel']['p50_us']}us "
                  f"mean={rb['entry_to_kernel']['mean_us']}us", flush=True)
            selmod._SELECTOR = None

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
