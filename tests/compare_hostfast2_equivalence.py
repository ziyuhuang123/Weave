#!/usr/bin/env python3
"""One-shot decision-equivalence check for the hostfast2 C++ quiet-step fast path.

Feeds one fixed-seed call sequence (>= 2000 steps total across scenarios) to the
OLD implementation (the pre-change selector/periodic/features/__init__ restored
from backup_hostfast2) and the NEW implementation (the worktree selector with the
C++ fast path), and compares every step's Selection field by field.

Both arms are loaded as subpackages of the real ``weave_moe`` so they share the
same ``_C``: on a CPU-only host ``_C`` is None and both arms run the pure-Python
fallback (this verifies the refactor preserves behaviour); on a host with the
compiled extension the OLD arm uses the compiled extract/selector but no fast
path, and the NEW arm additionally uses the C++ quiet-step mirror (this verifies
decision equivalence of the fast path).

Scenarios cover: multiple sites, random token counts, decode/prefill interleave,
lag=0 and lag=1, defer_sample True/False, num_global_tokens present/absent,
world=1 and world=2 (the missing-hint warning), and token-bin boundaries.

Usage:
  python tests/compare_hostfast2_equivalence.py --backup <backup_dir> --out <json>
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import random
import shutil
import sys
import tempfile
import warnings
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
from weave_moe.mega import costmodel as cm  # noqa: E402
from weave_moe.mega import config as cfgmod  # noqa: E402
from weave_moe.mega import features as feat  # noqa: E402
from weave_moe.mega import fingerprint as fp  # noqa: E402
from weave_moe.mega import periodic as per  # noqa: E402

E, K, H, I, SHARED = 8, 2, 64, 32, 0
MMA = "fp8xfp4"
TAG_LANES = feat.TAG_LANES
DECODE = per.DECODE_GLOBAL_TOKENS


def make_profile(hw, mma=MMA):
    variants = [
        cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "64:16:128"},
                   64, t0_us=4.0, tau_us=10.0, gamma_us=0.05),
        cm.Variant("bm96", {"WEAVE_GEMM1_CONFIG": "96:16", "WEAVE_GEMM2_CONFIG": "96:8"},
                   96, t0_us=4.0, tau_us=12.0, gamma_us=0.05),
        cm.Variant("bm32", {"WEAVE_GEMM1_CONFIG": "32:16", "WEAVE_GEMM2_CONFIG": "32:8"},
                   32, t0_us=3.0, tau_us=9.0, gamma_us=0.04),
    ]
    return cm.OpProfile(hw.hw_id,
                        {"E": E, "K": K, "H": H, "I": I, "shared": SHARED, "mma_type": mma,
                         "ep": hw.ep}, {}, variants)


class Buffer:
    """CPU stand-in for a symmetric MegaMoE buffer (real torch routing tensors)."""

    def __init__(self, world, rank, max_tokens=8192):
        self.num_experts, self.num_topk = E, K
        self.hidden, self.intermediate_hidden = H, I
        self.num_shared_experts = SHARED
        self.num_max_tokens_per_rank = int(max_tokens)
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


def load_old_mega(scratch: Path):
    """Load the backup mega package as weave_moe.mega_old (shares the real _C)."""
    name = "weave_moe.mega_old"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, str(scratch / "__init__.py"), submodule_search_locations=[str(scratch)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_arm(selmod, world, lag, profile_path, hw):
    env = cfgmod.capture_startup_env({})
    env = cfgmod.StartupEnv(
        manual_keys=env.manual_keys, manual_config=env.manual_config,
        costmodel_enabled=True, costmodel_file=str(profile_path), costmodel_dir=None,
        costmodel_lag=lag, costmodel_sync=(lag == 0))
    selector = selmod.RuntimeSelector(startup_env=env, hw_querier=lambda ep, device=None: hw)
    buf = Buffer(world, 0)
    return selector, buf


def sel_key(s):
    return (s.config.cache_key(), s.source, s.variant, s.profile_path,
            s.predicted_us, s.features_age, s.sample_step)


def run_scenario(selmod, world, lag, defer, seed, nsteps, nsites, hw, profile_path,
                 boundary_tokens=False):
    """Run one sequence on one arm; return the list of per-step Selection keys."""
    rng = random.Random(seed)
    selector, buf = build_arm(selmod, world, lag, profile_path, hw)
    vec_len = E + 2 * world

    def all_reduce(v, op=None, group=None):
        # Identical-rank simulation: the group SUM is world x the local vector
        # (feature region and identity lanes); window-request lanes stay intact.
        n = v.numel()
        if n <= vec_len:
            v.mul_(world)
            return
        cap = n // (vec_len + TAG_LANES)
        for i in range(cap):
            v[i * vec_len:(i + 1) * vec_len].mul_(world)
        v[cap * vec_len:cap * (vec_len + TAG_LANES)].mul_(world)

    def all_gather(out_list, obj, group=None):
        for r in range(len(out_list)):
            out_list[r] = obj

    # Pre-generate the whole sequence so both arms see exactly the same calls.
    seq = []
    sites = [f"layer{i}" for i in range(nsites)] + [None]
    for step in range(nsteps):
        site = sites[step % len(sites)]
        if boundary_tokens:
            # Stress token-bin boundaries: t = 2^((k+0.5)/4) neighbourhoods.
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
            g = nt * world + rng.randint(-2, 2)
            g = max(0, g)
        hot = rng.choice([0, 0, 2, 3])
        seq.append((site, nt, g, hot))

    keys = []
    with mock.patch.object(dist, "all_reduce", all_reduce), \
            mock.patch.object(dist, "all_gather_object", all_gather), \
            warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for (site, nt, g, hot) in seq:
            buf.set_topk(uniform_topk(nt, hot))
            s = selector.select(buf, nt, MMA, site=site, num_global_tokens=g,
                                defer_sample=defer, is_capturing=False)
            keys.append(sel_key(s))
            if defer and s.profile_path is not None and s.source in ("costmodel", "compiled_default"):
                selector.record_sample(buf, nt, site=site)
    return keys


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backup", required=True, help="backup_hostfast2 dir with the 4 original files")
    ap.add_argument("--out", default="")
    ap.add_argument("--steps", type=int, default=600, help="steps per scenario")
    args = ap.parse_args(argv)

    backup = Path(args.backup)
    scratch = Path(tempfile.mkdtemp(prefix="hf2_old_"))
    old_dir = scratch / "mega"
    shutil.copytree(REPO / "weave_moe" / "mega", old_dir)
    for name in ("__init__.py", "selector.py", "periodic.py", "features.py"):
        shutil.copyfile(backup / name, old_dir / name)

    old_mega = load_old_mega(old_dir)
    old_sel = importlib.import_module("weave_moe.mega_old.selector")
    new_sel = importlib.import_module("weave_moe.mega.selector")

    hw = fp.HardwareFingerprint(10, 0, "NVIDIA B200", 152, 233472, 126 * 2 ** 20, 2)
    tmp = Path(tempfile.mkdtemp(prefix="hf2_prof_"))
    profile_path = tmp / "op.json"
    cm.save_json(make_profile(hw).to_dict(), profile_path)

    has_cpp = getattr(weave_moe, "_C", None) is not None and \
        getattr(weave_moe._C, "weave_hostfast_step", None) is not None

    scenarios = [
        # (world, lag, defer, nsites, boundary_tokens)
        (1, 1, True, 3, False),
        (1, 1, False, 2, False),
        (1, 0, False, 2, False),
        (1, 0, True, 2, False),
        (2, 1, True, 2, False),
        (2, 1, False, 2, False),
        (1, 1, True, 2, True),
        (2, 0, False, 2, True),
    ]
    total = 0
    mismatches = []
    per_scenario = []
    for i, (world, lag, defer, nsites, bt) in enumerate(scenarios):
        seed = 1234 + i
        old_keys = run_scenario(old_sel, world, lag, defer, seed, args.steps, nsites,
                                hw, profile_path, bt)
        new_keys = run_scenario(new_sel, world, lag, defer, seed, args.steps, nsites,
                                hw, profile_path, bt)
        n = len(old_keys)
        total += n
        bad = [j for j in range(n) if old_keys[j] != new_keys[j]]
        per_scenario.append({"world": world, "lag": lag, "defer": defer, "nsites": nsites,
                             "boundary_tokens": bt, "steps": n, "mismatches": len(bad)})
        for j in bad[:5]:
            mismatches.append({"scenario": i, "step": j, "old": old_keys[j], "new": new_keys[j]})
        print(f"scenario {i} world={world} lag={lag} defer={defer} sites={nsites} "
              f"boundary={bt}: {n} steps, {len(bad)} mismatches", flush=True)

    result = {"compiled_fast_path": bool(has_cpp), "total_steps": total,
              "total_mismatches": sum(s["mismatches"] for s in per_scenario),
              "scenarios": per_scenario, "examples": mismatches}
    print(f"TOTAL {total} steps, {result['total_mismatches']} mismatches, "
          f"cpp_fast_path={has_cpp}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    shutil.rmtree(scratch, ignore_errors=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return 0 if result["total_mismatches"] == 0 and total >= 2000 else 1


if __name__ == "__main__":
    sys.exit(main())
