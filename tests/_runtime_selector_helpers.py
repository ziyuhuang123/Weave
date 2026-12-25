"""Shared setup and fixtures for the runtime-selector contract tests."""

from __future__ import annotations

import sys
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
_REPO = _TESTS_DIR.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_TESTS_DIR))

from weave_test_doubles import (  # noqa: E402
    ControllableEvent, FakeBuffer, MEGA_DIR,
    fill_group_sum, global_routing_vec, install, load_mega,
)

REPO = MEGA_DIR.parents[1]
M = load_mega()
cm, cfgmod, fp, feat, sel = (M["costmodel"], M["config"], M["fingerprint"],
                             M["features"], M["selector"])

E, K, H, I, SHARED, MMA = 8, 2, 64, 32, 0, "fp8xfp4"
B300 = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, 4)

__all__ = [
    "B300", "ControllableEvent", "E", "FakeBuffer", "H", "I", "K", "M", "MEGA_DIR",
    "MMA", "REPO", "SHARED", "cm", "cfgmod", "feat", "fill_group_sum", "fp",
    "global_routing_vec", "install", "make_profile", "make_selector",
    "reference_features", "sel", "skewed_topk", "uniform_topk", "write_profile",
]


def make_profile(hw=B300, ep=4):
    """Two variants whose winner flips with the routing concentration."""
    variants = [
        cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "64:16:128"},
                   64, t0_us=4.0, tau_us=10.0, gamma_us=0.05),
        cm.Variant("bm96", {"WEAVE_GEMM1_CONFIG": "96:16", "WEAVE_GEMM2_CONFIG": "96:8"},
                   96, t0_us=4.0, tau_us=12.0, gamma_us=0.05),
    ]
    return cm.OpProfile(
        hw.hw_id,
        {"E": E, "K": K, "H": H, "I": I, "shared": SHARED, "mma_type": MMA, "ep": ep},
        {}, variants)


def write_profile(tmpdir, profile):
    path = Path(tmpdir) / "op.json"
    cm.save_json(profile.to_dict(), path)
    return path


def make_selector(profile_path=None, enabled=True, lag=1, manual=None, hw=B300):
    env = cfgmod.capture_startup_env({} if manual is None else manual)
    env = cfgmod.StartupEnv(
        manual_keys=env.manual_keys, manual_config=env.manual_config,
        costmodel_enabled=enabled,
        costmodel_file=None if profile_path is None else str(profile_path),
        costmodel_dir=None, costmodel_lag=lag, costmodel_sync=False)
    return sel.RuntimeSelector(startup_env=env, hw_querier=lambda ep, device=None: hw)


def uniform_topk(tokens, e=E, k=K):
    return [[(t * k + j) % e for j in range(k)] for t in range(tokens)]


def skewed_topk(tokens, e=E, k=K, hot=2):
    return [[j % hot for j in range(k)] for _ in range(tokens)]


def reference_features(tables, num_experts, world, bms):
    """Independent per-rank reference: ``tables[r]`` is rank r's own (S_r, K) routing.

    Unlike ``costmodel.features_from_topk`` this does not assume equal token counts.
    """
    epr = num_experts // world
    hist = [0] * num_experts
    r_in = [0] * world
    u_in = [0] * world
    for src, table in enumerate(tables):
        for row in table:
            hit = set()
            for x in row:
                x = int(x)
                if x < 0 or x >= num_experts:
                    continue
                hist[x] += 1
                d = x // epr
                if d != src:
                    r_in[d] += 1
                    hit.add(d)
            for d in hit:
                u_in[d] += 1
    out = []
    for j in range(world):
        h = hist[j * epr:(j + 1) * epr]
        experts = sum(1 for m in h if m > 0)
        rows = sum(h)
        hot = max(h) if h else 0
        plan = [cm.greedy_plan_counts(m) for m in h]
        tiers = [0, 0, 0, 0, 0]
        firsts = [0, 0, 0, 0, 0]
        for c in plan:
            n256, n128, n64, n32, n16 = c
            tiers[0] += n16; tiers[1] += n32; tiers[2] += n64
            tiers[3] += n128; tiers[4] += n256
            if n256 > 0: firsts[4] += 1
            elif n128 > 0: firsts[3] += 1
            elif n64 > 0: firsts[2] += 1
            elif n32 > 0: firsts[1] += 1
            elif n16 > 0: firsts[0] += 1
        out.append({
            "experts": experts,
            "rows": rows,
            "k_tiles": {bm: sum((m + bm - 1) // bm for m in h if m > 0) for bm in bms},
            "r_in": r_in[j], "u_in": u_in[j],
            "hot_rows": hot,
            "flat_rows": (rows * rows) // max(1, experts * hot),
            "plan_pad": sum(256 * c[0] + 128 * c[1] + 64 * c[2] + 32 * c[3] + 16 * c[4] for c in plan),
            "plan_tiles": sum(sum(c) for c in plan),
            "tiers": tiers,
            "firsts": firsts,
        })
    mean_rows = sum(d["rows"] for d in out) / max(1, len(out))
    for d in out:
        d["mean_rows"] = mean_rows
    return out
