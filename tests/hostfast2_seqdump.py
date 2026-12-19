#!/usr/bin/env python3
"""Dump per-step Selection keys for a fixed call sequence using the INSTALLED weave_moe.

Run under two environments and diff the dumps to prove decision equivalence:
  OLD: the python of a venv holding the baseline wheel (no fast path)
  NEW: PYTHONPATH=<my site> same python          (hostfast2 wheel, C++ fast path)

Both share the same compiled _C on the build host; on a CPU-only host _C is None
and both run the pure-Python fallback. The sequence is deterministic (fixed seed).

Usage: python hostfast2_seqdump.py --out <json> [--steps 600]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import warnings
from pathlib import Path
from unittest import mock

import numpy  # noqa: F401  (before torch)
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
_REPO = Path(__file__).resolve().parents[1]
try:
    import weave_moe as _probe  # noqa: F401
    _installed = True
except ImportError:
    _installed = False
if not _installed or any((_REPO / "weave_moe").glob("_C*.so")):
    sys.path.insert(0, str(_REPO))
from weave_test_doubles import FakeGroup  # noqa: E402

import weave_moe  # noqa: E402
from weave_moe.mega import costmodel as cm  # noqa: E402
from weave_moe.mega import config as cfgmod  # noqa: E402
from weave_moe.mega import features as feat  # noqa: E402
from weave_moe.mega import fingerprint as fp  # noqa: E402
from weave_moe.mega import periodic as per  # noqa: E402
from weave_moe.mega import selector as selmod  # noqa: E402

E, K, H, I = 8, 2, 64, 32
MMA = "fp8xfp4"
TAG_LANES = feat.TAG_LANES
DECODE = per.DECODE_GLOBAL_TOKENS


def make_profile(hw):
    variants = [
        cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "64:16:128"},
                   64, t0_us=4.0, tau_us=10.0, gamma_us=0.05),
        cm.Variant("bm96", {"WEAVE_GEMM1_CONFIG": "96:16", "WEAVE_GEMM2_CONFIG": "96:8"},
                   96, t0_us=4.0, tau_us=12.0, gamma_us=0.05),
        cm.Variant("bm32", {"WEAVE_GEMM1_CONFIG": "32:16", "WEAVE_GEMM2_CONFIG": "32:8"},
                   32, t0_us=3.0, tau_us=9.0, gamma_us=0.04),
    ]
    return cm.OpProfile(hw.hw_id, {"E": E, "K": K, "H": H, "I": I, "shared": 0,
                                   "mma_type": MMA, "ep": hw.ep}, {}, variants)


class Buffer:
    def __init__(self, world, rank, max_tokens=8192):
        self.num_experts, self.num_topk = E, K
        self.hidden, self.intermediate_hidden = H, I
        self.num_shared_experts = 0
        self.num_max_tokens_per_rank = max_tokens
        self.group = FakeGroup(world, rank)
        self.mma_type = MMA
        self.topk_idx = torch.zeros((0, K), dtype=torch.int64)
        self.last_selection = None

    def set_topk(self, topk):
        self.topk_idx = torch.tensor(topk, dtype=torch.int64).reshape(len(topk), K)


def uniform_topk(tokens, hot=0):
    if hot:
        return [[j % hot for j in range(K)] for _ in range(tokens)]
    return [[(t * K + j) % E for j in range(K)] for t in range(tokens)]


def sel_key(s):
    return [s.config.cache_key(), s.source, s.variant, s.profile_path,
            s.predicted_us, s.features_age, s.sample_step]


def gen_seq(seed, nsteps, nsites, boundary_tokens):
    rng = random.Random(seed)
    sites = [f"layer{i}" for i in range(nsites)] + [None]
    seq = []
    for step in range(nsteps):
        site = sites[step % len(sites)]
        if boundary_tokens:
            k = rng.randint(0, 40)
            base = 2.0 ** ((k + 0.5) / 4.0)
            nt = max(1, int(base) + rng.choice([-1, 0, 1]))
        else:
            nt = rng.choice([1, 2, 4, 8, 16, 32, 64, 96, 128, 200, 512, 1024, 2048, 4096])
        is_decode = rng.random() < 0.35
        g = None
        if is_decode:
            g = rng.randint(0, DECODE)
            nt = min(nt, max(1, g))
        elif rng.random() < 0.7:
            g = max(0, nt * 2 + rng.randint(-2, 2))
        hot = rng.choice([0, 0, 2, 3])
        seq.append((site, nt, g, hot))
    return seq


def run_scenario(world, lag, defer, seed, nsteps, nsites, hw, profile_path, boundary_tokens):
    rng_seq = gen_seq(seed, nsteps, nsites, boundary_tokens)
    env = cfgmod.capture_startup_env({})
    env = cfgmod.StartupEnv(manual_keys=env.manual_keys, manual_config=env.manual_config,
                            costmodel_enabled=True, costmodel_file=str(profile_path),
                            costmodel_dir=None, costmodel_lag=lag, costmodel_sync=(lag == 0))
    selector = selmod.RuntimeSelector(startup_env=env, hw_querier=lambda ep, device=None: hw)
    buf = Buffer(world, 0)
    vec_len = E + 2 * world

    def all_reduce(v, op=None, group=None):
        n = v.numel()
        if n <= vec_len:
            v.mul_(world); return
        cap = n // (vec_len + TAG_LANES)
        for i in range(cap):
            v[i * vec_len:(i + 1) * vec_len].mul_(world)
        v[cap * vec_len:cap * (vec_len + TAG_LANES)].mul_(world)

    def all_gather(out_list, obj, group=None):
        for r in range(len(out_list)):
            out_list[r] = obj

    keys = []
    with mock.patch.object(dist, "all_reduce", all_reduce), \
            mock.patch.object(dist, "all_gather_object", all_gather), \
            warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for (site, nt, g, hot) in rng_seq:
            buf.set_topk(uniform_topk(nt, hot))
            s = selector.select(buf, nt, MMA, site=site, num_global_tokens=g,
                                defer_sample=defer, is_capturing=False)
            keys.append(sel_key(s))
            if defer and s.profile_path is not None and s.source in ("costmodel", "compiled_default"):
                selector.record_sample(buf, nt, site=site)
    return keys


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=600)
    args = ap.parse_args(argv)

    hw = fp.HardwareFingerprint(10, 0, "NVIDIA B200", 152, 233472, 126 * 2 ** 20, 2)
    # Stable profile path shared by both arms (same dir as --out) so profile_path
    # is identical across processes; only the selection decision is compared.
    profile_path = Path(args.out).resolve().parent / "hf2_seq_profile.json"
    cm.save_json(make_profile(hw).to_dict(), profile_path)

    scenarios = [(1, 1, True, 3, False), (1, 1, False, 2, False), (1, 0, False, 2, False),
                 (1, 0, True, 2, False), (2, 1, True, 2, False), (2, 1, False, 2, False),
                 (1, 1, True, 2, True), (2, 0, False, 2, True)]
    out = {"weave_file": str(weave_moe.__file__),
           "has_fast": getattr(weave_moe, "_C", None) is not None and
                       getattr(weave_moe._C, "weave_hostfast_step", None) is not None,
           "scenarios": []}
    total = 0
    for i, (world, lag, defer, nsites, bt) in enumerate(scenarios):
        keys = run_scenario(world, lag, defer, 1234 + i, args.steps, nsites, hw, profile_path, bt)
        total += len(keys)
        out["scenarios"].append({"world": world, "lag": lag, "defer": defer, "nsites": nsites,
                                 "boundary": bt, "keys": keys})
    out["total_steps"] = total
    Path(args.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"DUMPED {total} steps has_fast={out['has_fast']} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
