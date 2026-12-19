#!/usr/bin/env python3
"""Unified Two-Stage Factored Measured-Table Calibrator & Unseen-Routing Holdout Verifier.

Implements the paper-aligned Two-Stage Factored Selection Architecture across all three
supported hardware families (Blackwell SM10x, Hopper SM90, CDNA3 gfx942 EP8):

  * Stage 0 (Precompile & Accuracy Gate):
      - Optional ``--precompile-cpu`` mode compiles all SM90 CUDA cubins or gfx942 HIP
        code objects on CPU in parallel without holding any GPU lock.
      - On GPU, every candidate arm is accuracy-gated (all_finite, device_error == 0,
        min_cos >= cos_gate vs FP32/FP64 dequantized reference) before timing; any
        faulting or inaccurate arm is rejected fail-closed.

  * Stage 1 (Model-Known Pure GEMM Sweep):
      - Given (hardware, EP, model shape), sweeps the pure GEMM BLOCK_M / tile ladder across
        S_calib on two anchor routings (uniform, zipf:1.5).
      - Selects the Top-K winning GEMM configurations per token level S and records the
        complete (S -> winning GEMM config) curve.

  * Stage 2 (Routing-Driven Spatio-Temporal + Comm Sweep):
      - Expands the Stage-1 winning GEMM bases along the paper's three axes:
          1. Temporal: Head bubble (V_HEAD, READY_GROUP_SIZE) + Middle bubble
             (SCATTER_OWNER serial epilogue_only vs parallel comm_only); Tail bubble uses
             the always-on cooperative all-warp Combine reduction (0 knobs).
          2. Spatial: DISPATCH_ACTIVE_SMS, SCATTER_ACTIVE_SMS, DISPATCH_WARPS,
             SCATTER_WARPS, CU_WAVE_SPLIT.
          3. Comm Implementation: REG_PULL_BYTES, SCATTER_STAGING, DEDUP_MODE.
      - Measures the unified Stage-2 pool densely across all (S_calib x CALIB_ROUTINGS)
        points (zero missing/NaN entries across S levels) and emits:
          - Ready-to-ship ``mt__<hw_id>__<model_key>__<kb>.json`` (weave_measured/v1)
          - Raw ``sweep_<hw_id>_<model>.json`` (weave_measured_sweep/v1, reusable by
            ``tools/fit_hwmodel_from_sweep.py``).

  * Stage 3 (Strictly Disjoint Unseen-Routing Holdout Proof):
      - Evaluates the newly built ``MeasuredTable`` on off-grid token counts (HOLDOUT_S,
        strictly disjoint from S_calib) and unseen routing distributions/seeds
        (HOLDOUT_ROUTINGS, strictly disjoint from CALIB_ROUTINGS).
      - Reports exact oracle regret (max / median / mean %), geomean speedup over
        compiled_default, top-1 / within-1% / within-2% hit rates, and no-sample decode/
        cold-step regret.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import socket
import statistics
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

os.environ.setdefault("CUDA_ENABLE_COREDUMP_ON_EXCEPTION", "0")

PAPER_MODELS: Dict[str, Tuple[int, int, int, int]] = {
    "qwen3.8-2.4t": (512, 10, 8192, 2048),
    "qwen3.5-35b": (256, 8, 2048, 512),
    "qwen3.5-122b": (256, 8, 3072, 1024),
    "qwen3.5-397b": (512, 10, 4096, 1024),
    "minimax-m3": (128, 4, 6144, 3072),
    "dskv4-flash": (256, 6, 4096, 2048),
}
EXTRA_MODELS: Dict[str, Tuple[int, int, int, int]] = {
    "kimi-k3": (896, 16, 7168, 3072),
}
ALL_MODELS: Dict[str, Tuple[int, int, int, int]] = {**PAPER_MODELS, **EXTRA_MODELS}

ALIASES: Dict[str, str] = {
    "qwen38max": "qwen3.8-2.4t",
    "qwen3.8-max": "qwen3.8-2.4t",
    "qwen3.5-35b-a3b": "qwen3.5-35b",
    "qwen3.5-122b-a10b": "qwen3.5-122b",
    "qwen3.5-397b-a17b": "qwen3.5-397b",
    "minimax_m3": "minimax-m3",
    "deepseek-v4-flash": "dskv4-flash",
    "dskv4_flash": "dskv4-flash",
    "e896_k16_h7168_i3072": "kimi-k3",
}

PAPER_ROUTE_STEM: Dict[str, str] = {
    "qwen3.8-2.4t": "qwen38max",
    "qwen3.5-35b": "Qwen3.5-35B-A3B",
    "qwen3.5-122b": "Qwen3.5-122B-A10B",
    "qwen3.5-397b": "Qwen3.5-397B-A17B",
    "dskv4-flash": "DeepSeek-V4-Flash",
    "minimax-m3": "minimax_m3",
}

DEFAULT_STAGE1_S = "16,64,256,1024,4096,16384"
DEFAULT_S_CALIB = "16,32,64,128,256,512,1024,2048,4096,8192,16384"
DEFAULT_S_HOLDOUT = "24,96,384,1536,6144,12288"
DEFAULT_STAGE1_ROUTINGS = ("uniform", "zipf:1.4")
DEFAULT_CALIB_ROUTINGS = ("uniform", "concentrated", "zipf:0.8", "zipf:1.4", "hotrank:0.9", "hotrank:1.6")
DEFAULT_HOLDOUT_ROUTINGS = ("zipf:0.6#101", "zipf:1.1#202", "zipf:1.65#303", "hotrank:1.25#404")


def canon_model(name: str) -> str:
    n = str(name).strip().lower()
    return ALIASES.get(n, n)


def resolve_shape(name: str) -> Tuple[str, Tuple[int, int, int, int]]:
    c = canon_model(name)
    if c in ALL_MODELS:
        return c, ALL_MODELS[c]
    from weave_moe.mega.fingerprint import resolve_model_preset
    return c, resolve_model_preset(name)


def free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def vec_from_topk_global(topk: Sequence[Sequence[int]], num_experts: int, world: int) -> List[int]:
    """Exact cross-rank-summed routing vector [hist(E), r_in(W), u_in(W)]."""
    epr = num_experts // world
    rows = len(topk)
    per = rows // world
    hist = [0] * num_experts
    rin = [0] * world
    uin = [0] * world
    for t, row in enumerate(topk):
        src = t // per if per > 0 else 0
        hit = set()
        for x in row:
            e = int(x)
            if 0 <= e < num_experts:
                hist[e] += 1
                d = e // epr
                if d != src:
                    rin[d] += 1
                    hit.add(d)
        for d in hit:
            uin[d] += 1
    return hist + rin + uin


def make_twostage_routing(kind: str, s_global: int, num_experts: int, num_topk: int,
                          world: int, seed: int = 20261208,
                          paper_routes_dir: str = "", model_name: str = ""):
    """Deterministic global (S, K) routing table supporting <kind>#<seed>, hotrank:<ratio>, and paper."""
    import torch
    from weave_moe.mega.workload import make_routing

    base = str(kind).strip()
    seed_off = 0
    if "#" in base:
        base, off_str = base.rsplit("#", 1)
        seed_off = int(off_str)
    eff_seed = int(seed) + seed_off * 104729

    if base in ("paper", "a_paper"):
        if not paper_routes_dir:
            raise ValueError(f"routing {kind!r} requires --paper-routes-dir")
        stem = PAPER_ROUTE_STEM.get(canon_model(model_name), model_name)
        from tests.bench_measured_sweep import load_paper_route
        return load_paper_route(paper_routes_dir, stem, s_global, "", eff_seed)

    if base.startswith("hotrank"):
        target_imbal = float(base.split(":", 1)[1]) if ":" in base else 1.0
        with torch.device("cpu"):
            g = torch.Generator().manual_seed(eff_seed * 1000003 + int(s_global) * 13 + num_experts)
            W = max(1, world)
            epr = num_experts // W
            hot_r = (seed_off + s_global // W) % W
            # Biased tokens route ~all K choices to hot_r, adding +frac*(W-1) to rmax and
            # -frac to rmin, so realized (rmax - rmin) ~= frac * W = target_imbal across any EP/K.
            frac = min(0.85, max(0.04, target_imbal / float(W)))
            scores = torch.randn((s_global, num_experts), generator=g)
            # Mild Zipf-like expert popularity so hot-expert share is realistic too.
            rank_of = torch.randperm(num_experts, generator=g).float()
            scores = scores - 0.55 * torch.log(rank_of + 1.0).unsqueeze(0)
            is_biased = (torch.rand((s_global,), generator=g) < frac)
            if bool(is_biased.any()):
                lo, hi = hot_r * epr, (hot_r + 1) * epr
                # Strong positive offset on m_hot randomly chosen local experts per biased token,
                # or across hot_r's expert slice so top-K naturally draws ~m_hot from hot_r.
                hot_boost = torch.zeros((s_global, num_experts), dtype=torch.float32)
                hot_boost[is_biased, lo:hi] = 2.6
                scores = scores + hot_boost
            w, idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
            w = torch.softmax(w, dim=-1)
            return idx.to(torch.int64).contiguous(), w.to(torch.float32).contiguous()

    return make_routing(base, s_global, num_experts, num_topk, world, seed=eff_seed)


# =============================================================================
# Stage-1 (Pure GEMM) & Stage-2 (Spatio-Temporal + Comm) Candidate Generators
# =============================================================================

def _dedup_arms(raw_arms: Sequence[Tuple[str, Dict[str, str]]], family: str,
                ep: int, E: int, H: int, mma: str) -> List[Tuple[str, Dict[str, str]]]:
    """Filter via static_legal and deduplicate by canonical environment cache key."""
    from weave_moe.mega.config import CDNA3_EP8_PROFILE_KNOBS, WeaveConfig, act_row_bytes, static_legal
    rb = act_row_bytes(H, mma)
    extra_ok = CDNA3_EP8_PROFILE_KNOBS if family == "cdna3" else frozenset()
    out: List[Tuple[str, Dict[str, str]]] = []
    seen_keys = set()
    seen_names = set()
    for name, env in raw_arms:
        clean_env = {str(k): str(v) for k, v in env.items() if v is not None and str(v) != ""}
        reason = static_legal(clean_env, family, ep=ep, row_bytes=rb, mma_type=mma, num_experts=E)
        if reason is not None:
            continue
        cfg = WeaveConfig.from_env(clean_env, extra_allowed=extra_ok)
        ck = cfg.cache_key()
        if ck in seen_keys or name in seen_names:
            continue
        seen_keys.add(ck)
        seen_names.add(name)
        out.append((name, clean_env))
    return out


def stage1_gemm_arms(family: str, mma: str, E: int, K: int, H: int, I: int,
                     ep: int) -> List[Tuple[str, Dict[str, str]]]:
    """Stage 1: pure GEMM BLOCK_M / tile configuration ladder (default spatial/temporal/comm)."""
    raw: List[Tuple[str, Dict[str, str]]] = []
    if family == "blackwell":
        raw.append(("compiled_default", {}))
        tuples = [
            ("bm16", "16:8:128", "16:8:128"),
            ("bm32", "32:16:128", "32:16:128"),
            ("bm64", "64:16:128", "64:16:128"),
            ("bm80", "80:8:128", "80:8:128"),
            ("bm96", "96:16:128", "96:8:128"),
            ("bm128", "128:32:128", "128:32:128"),
            ("bm192", "192:32:128", "192:32:128"),
            ("bm240", "240:40:128", "240:40:128"),
            ("bm240s24", "240:24:128", "240:24:128"),
            ("bm256", "256:32:128", "256:8:128"),
        ]
        if H % 256 == 0 and I % 256 == 0:
            tuples.insert(1, ("bm16+bk256", "16:8:256", "16:8:256"))
            tuples.insert(3, ("bm32+bk256", "32:16:256", "32:16:256"))
        for name, g1, g2 in tuples:
            raw.append((name, {"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2}))
    elif family == "hopper":
        raw.append(("h_split", {}))
        for name, g1, g2 in (
            ("h16", "16", "16"),
            ("h16x32", "16", "32"),
            ("h16x64", "16", "64"),
            ("h32", "32", "32"),
            ("h32x64", "32", "64"),
            ("h64", "64", "64"),
            ("h128", "128", "128"),
        ):
            raw.append((name, {"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2}))
    elif family == "cdna3":
        raw.extend([
            ("auto", {}),
            ("a16", {"WEAVE_ADAPT_BM": "0", "WEAVE_GEMM1_CONFIG": "16", "WEAVE_GEMM2_CONFIG": "16"}),
            ("a32", {"WEAVE_ADAPT_BM": "0", "WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "32"}),
            ("a64", {"WEAVE_ADAPT_BM": "0", "WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64"}),
            ("f64", {"WEAVE_ADAPT_BM": "0"}),
        ])
    else:
        raise ValueError(f"unsupported hardware family {family!r}")
    return _dedup_arms(raw, family, ep, E, H, mma)


def _best_blackwell_rp(row_bytes: int) -> List[int]:
    """Legal register-pull byte chunks for a Blackwell v2 token row (largest + 2048B)."""
    cands = []
    for q in (4096, 3584, 3072, 2560, 2048, 1536, 1024):
        if row_bytes % q == 0:
            cands.append(q)
            break
    if row_bytes % 2048 == 0 and 2048 not in cands:
        cands.append(2048)
    return cands


def stage2_expand_pool(
    family: str,
    mma: str,
    E: int,
    K: int,
    H: int,
    I: int,
    ep: int,
    winning_bases: Sequence[Tuple[str, Dict[str, str]]],
    extra_seed_arms: Sequence[Tuple[str, Dict[str, str]]] = (),
    max_arms: int = 20,
) -> List[Tuple[str, Dict[str, str]]]:
    """Stage 2: expand Stage-1 winning GEMM bases along Spatial, Temporal, and Comm axes."""
    from weave_moe.mega.config import act_row_bytes
    rb = act_row_bytes(H, mma)
    raw: List[Tuple[str, Dict[str, str]]] = []

    # 1. Always keep the platform compiled default and all Stage-1 winning pure-GEMM bases first.
    default_name = {"blackwell": "compiled_default", "hopper": "h_split", "cdna3": "auto"}[family]
    raw.append((default_name, {}))
    for bname, benv in winning_bases:
        raw.append((bname, dict(benv)))

    # 2. Keep any caller-supplied seed arms (e.g. existing judge/profile arms for merge parity).
    for sname, senv in extra_seed_arms:
        raw.append((sname, dict(senv)))

    # 3. Expand each non-default winning GEMM base along the 3 axes:
    #    Temporal (Head: V_HEAD/READY_GROUP_SIZE; Middle: SCATTER_OWNER serial vs parallel)
    #    Spatial  (DISPATCH_ACTIVE_SMS, DISPATCH_WARPS, SCATTER_WARPS, CU_WAVE_SPLIT)
    #    Comm     (REG_PULL_BYTES, SCATTER_STAGING, DEDUP_MODE)
    if family == "blackwell":
        rps = _best_blackwell_rp(rb)
        rp_hi = rps[0] if rps else 0
        epr = E // max(1, ep)
        # v2_inference get_pull_config_v2 packs 1 token/pull when H >= 2560; DEDUP_MODE=1
        # requires reg_pull_bytes == 0 and num_pull_tokens == 1 (csrc/apis/mega_moe_v2.cpp:457).
        can_dedup1 = (H >= 2560)
        for bname, benv in winning_bases:
            if not benv:
                continue
            is_bk256 = ":256" in benv.get("WEAVE_GEMM1_CONFIG", "")
            if rp_hi > 0 and not is_bk256:
                raw.append((f"{bname}+rp{rp_hi}", {**benv, "WEAVE_REG_PULL_BYTES": str(rp_hi)}))
                raw.append((f"{bname}+rp{rp_hi}+d128",
                            {**benv, "WEAVE_REG_PULL_BYTES": str(rp_hi),
                             "WEAVE_DISPATCH_ACTIVE_SMS": "128"}))
            raw.append((f"{bname}+d128", {**benv, "WEAVE_DISPATCH_ACTIVE_SMS": "128"}))
            if epr <= 256 and rb % 2048 == 0 and not is_bk256:
                raw.append((f"{bname}+dw8+rp2048",
                            {**benv, "WEAVE_DISPATCH_WARPS": "8",
                             "WEAVE_REG_PULL_BYTES": "2048"}))
            if not is_bk256:
                raw.append((f"{bname}+vh4+d128",
                            {**benv, "WEAVE_V_HEAD": "4",
                             "WEAVE_DISPATCH_ACTIVE_SMS": "128"}))
            if can_dedup1 and not is_bk256:
                raw.append((f"{bname}+dd1", {**benv, "WEAVE_DEDUP_MODE": "1"}))

    elif family == "hopper":
        comm = {"WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "smem"}
        for bname, benv in winning_bases:
            if not benv:
                continue
            # Middle bubble: parallel comm_only vs serial epilogue_only (bname itself is serial)
            raw.append((f"{bname}+comm", {**benv, **comm}))
            # Spatial: SM cap & dispatch warps & wave split
            raw.append((f"{bname}+comm+d64", {**benv, **comm, "WEAVE_DISPATCH_ACTIVE_SMS": "64"}))
            raw.append((f"{bname}+comm+dw8", {**benv, **comm, "WEAVE_DISPATCH_WARPS": "8"}))
            raw.append((f"{bname}+comm+ws7_16", {**benv, **comm, "WEAVE_CU_WAVE_SPLIT": "7-16"}))
            # Temporal Head: V_HEAD opening pull quota
            raw.append((f"{bname}+comm+vh256", {**benv, **comm, "WEAVE_V_HEAD": "256"}))
            # Comm Implementation: REG_PULL_BYTES, DEDUP_MODE=0, HBM scatter staging
            if rb % 2048 == 0:
                raw.append((f"{bname}+comm+rp2048",
                            {**benv, **comm, "WEAVE_REG_PULL_BYTES": "2048"}))
            raw.append((f"{bname}+comm+dd0", {**benv, **comm, "WEAVE_DEDUP_MODE": "0"}))
            raw.append((f"{bname}+hbm+vh256+dd0",
                        {**benv, "WEAVE_SCATTER_OWNER": "comm_only",
                         "WEAVE_SCATTER_STAGING": "hbm",
                         "WEAVE_V_HEAD": "256", "WEAVE_DEDUP_MODE": "0"}))

    elif family == "cdna3":
        # Expand winning CDNA3 GEMM bases across Spatial (CU_WAVE_SPLIT, DISPATCH_ACTIVE_SMS),
        # Temporal Head (V_HEAD), and Temporal Middle (SCATTER_OWNER epilogue_only vs comm_only).
        raw.extend([
            ("auto+w0-8", {"WEAVE_CU_WAVE_SPLIT": "0-8", "WEAVE_DISPATCH_ACTIVE_SMS": "48"}),
            ("auto+sm0", {"WEAVE_SM0_STREAM_SCHED": "1", "WEAVE_BN2_MODE": "128",
                          "WEAVE_DISPATCH_ACTIVE_SMS": "16", "WEAVE_SCATTER_ACTIVE_SMS": "64"}),
            ("auto+bn2", {"WEAVE_BN2_MODE": "128", "WEAVE_S2_NGROUP_MODE": "4",
                          "WEAVE_CU_WAVE_SPLIT": "0-8", "WEAVE_SCATTER_OWNER": "epilogue_only",
                          "WEAVE_DISPATCH_ACTIVE_SMS": "48", "WEAVE_V_HEAD": "8"}),
            ("sw4", {"WEAVE_SCATTER_WARPS": "4"}),
        ])
        for bname, benv in winning_bases:
            if not benv:
                continue
            raw.append((f"{bname}+w0-8",
                        {**benv, "WEAVE_CU_WAVE_SPLIT": "0-8",
                         "WEAVE_DISPATCH_ACTIVE_SMS": "48"}))
            raw.append((f"{bname}+w4-4+d32",
                        {**benv, "WEAVE_CU_WAVE_SPLIT": "4-4",
                         "WEAVE_DISPATCH_ACTIVE_SMS": "32"}))
            raw.append((f"{bname}+vh8+epi",
                        {**benv, "WEAVE_CU_WAVE_SPLIT": "0-8",
                         "WEAVE_DISPATCH_ACTIVE_SMS": "48",
                         "WEAVE_V_HEAD": "8", "WEAVE_SCATTER_OWNER": "epilogue_only"}))
            raw.append((f"{bname}+vh8+comm",
                        {**benv, "WEAVE_CU_WAVE_SPLIT": "0-8",
                         "WEAVE_DISPATCH_ACTIVE_SMS": "48",
                         "WEAVE_V_HEAD": "8", "WEAVE_SCATTER_OWNER": "comm_only"}))
            if bname == "f64":
                raw.append(("f64+sm0",
                            {**benv, "WEAVE_SM0_STREAM_SCHED": "1",
                             "WEAVE_BN2_MODE": "128", "WEAVE_S2_NGROUP_MODE": "4"}))
                raw.append(("f64+sm0+d16",
                            {**benv, "WEAVE_SM0_STREAM_SCHED": "1",
                             "WEAVE_BN2_MODE": "128", "WEAVE_S2_NGROUP_MODE": "4",
                             "WEAVE_DISPATCH_ACTIVE_SMS": "16",
                             "WEAVE_SCATTER_ACTIVE_SMS": "64"}))

    deduped = _dedup_arms(raw, family, ep, E, H, mma)
    return deduped[:max_arms] if max_arms > 0 else deduped


def all_possible_stage2_arms(family: str, mma: str, E: int, K: int, H: int, I: int,
                             ep: int, extra_seed_arms: Sequence[Tuple[str, Dict[str, str]]] = ()
                             ) -> List[Tuple[str, Dict[str, str]]]:
    """Superset of Stage-1 + Stage-2 arms for CPU-only precompilation (--precompile-cpu)."""
    s1 = stage1_gemm_arms(family, mma, E, K, H, I, ep)
    return stage2_expand_pool(family, mma, E, K, H, I, ep, s1,
                              extra_seed_arms=extra_seed_arms, max_arms=0)


# =============================================================================
# CPU-Only Parallel Precompiler (Zero GPU Lock Needed for SM90 & CDNA3)
# =============================================================================

def _sm90_compile_task(task: Tuple[int, int, int, int, int, int, int, float, Dict[str, str], str]
                       ) -> Tuple[str, bool, float, str]:
    world, E, max_tok_aligned, K, H, I, tokens, clamp, env, label = task
    t0 = time.time()
    os.environ["WEAVE_JIT_COMPILE_ONLY"] = "1"
    os.environ.setdefault("WEAVE_JIT_TARGET_ARCH", "90a")
    os.environ.setdefault("WEAVE_JIT_TARGET_NUM_SMS", "78")
    try:
        import weave_moe as wm
        from weave_moe.mega.config import WeaveConfig, to_cpp_config
        cfg = to_cpp_config(WeaveConfig.from_env(env, allow_extra=True))
        info = wm._C.sm90_mega_moe_resolve_config(
            world, E, max_tok_aligned, K, H, I, tokens, cfg, tokens * world)
        if not bool(info.get("legal", True)):
            return (label, False, round(time.time() - t0, 2), "illegal_sm90_config")
        wm._C.fp8_mega_moe_compile_only(
            world, E, max_tok_aligned, K, H, I, tokens, clamp, True, cfg, tokens * world)
        return (label, True, round(time.time() - t0, 2), "")
    except BaseException as exc:  # noqa: BLE001
        return (label, False, round(time.time() - t0, 2), f"{type(exc).__name__}: {exc}"[:240])


def _cdna3_compile_task(task: Tuple[str, str, Dict[str, str]]) -> Tuple[str, bool, float, str]:
    model_spec_name, arm_name, env = task
    t0 = time.time()
    try:
        from weave_moe.mega.amd_co import AMDCoRegistry
        reg = AMDCoRegistry(source_root=REPO)
        art = reg.ensure(model_spec_name, env, name=arm_name)
        return (f"{model_spec_name}:{arm_name}", True, round(time.time() - t0, 2),
                str(art.get("co_sha256", ""))[:12])
    except BaseException as exc:  # noqa: BLE001
        return (f"{model_spec_name}:{arm_name}", False, round(time.time() - t0, 2),
                f"{type(exc).__name__}: {exc}"[:240])


def run_precompile_cpu(args) -> int:
    family = args.family.strip().lower()
    models = [canon_model(m) for m in args.models.split(",") if m.strip()]
    world = int(args.ep)
    s_all = sorted({int(x) for x in (args.s_calib + "," + args.s_holdout).split(",") if x.strip()})
    buf_s = max([int(args.buffer_s)] + s_all)

    if family == "hopper":
        os.environ["WEAVE_JIT_COMPILE_ONLY"] = "1"
        os.environ.setdefault("WEAVE_JIT_TARGET_ARCH", "90a")
        os.environ.setdefault("WEAVE_JIT_TARGET_NUM_SMS", "78")
        import weave_moe as wm
        from weave_moe.mega.config import WeaveConfig, to_cpp_config
        align_unit = int(wm._C.get_token_alignment_for_sm90_mega_moe())
        raw_max = (buf_s + world - 1) // world
        max_tok_aligned = ((raw_max + align_unit - 1) // align_unit) * align_unit
        tasks = []
        seen_tpl = set()
        skipped_illegal = 0
        for m in models:
            _, (E, K, H, I) = resolve_shape(m)
            if E % world != 0:
                continue
            arms = all_possible_stage2_arms("hopper", "fp8xfp8", E, K, H, I, world)
            tok_regimes = sorted({max(1, s_all[0] // world), max(1, s_all[-1] // world)})
            for aname, aenv in arms:
                cfg = to_cpp_config(WeaveConfig.from_env(aenv, allow_extra=True))
                toks = tok_regimes if not aenv else [tok_regimes[-1]]
                for tok in toks:
                    info = wm._C.sm90_mega_moe_resolve_config(
                        world, E, max_tok_aligned, K, H, I, tok, cfg, tok * world)
                    if not bool(info.get("legal", True)):
                        skipped_illegal += 1
                        continue
                    tkey = (world, E, max_tok_aligned, K, H, I, str(info.get("key")), str(info.get("weave")))
                    if tkey in seen_tpl:
                        continue
                    seen_tpl.add(tkey)
                    tasks.append((world, E, max_tok_aligned, K, H, I, tok, 10.0, aenv,
                                  f"{m}:{aname}@t{tok}"))
        print(f"[precompile-cpu] hopper EP{world}: {len(tasks)} unique legal templates "
              f"(skipped_illegal={skipped_illegal}, jobs={args.jobs}, max_tok_aligned={max_tok_aligned})",
              flush=True)
        ok_cnt = 0
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=int(args.jobs)) as ex:
            futs = [ex.submit(_sm90_compile_task, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                label, ok, dt, msg = fut.result()
                if ok:
                    ok_cnt += 1
                if not ok or i % 10 == 0 or i == len(tasks):
                    print(f"[precompile-cpu] [{i}/{len(tasks)}] {label} ok={ok} {dt}s {msg}", flush=True)
        print(f"[precompile-cpu] DONE hopper EP{world}: ok={ok_cnt}/{len(tasks)} in {time.time()-t0:.1f}s",
              flush=True)
        return 0

    if family == "cdna3":
        from weave_moe.mega.amd_co import AMDCoRegistry, normalize_ep8_env
        from weave_moe.mega.amd_ep8 import _known_spec
        reg = AMDCoRegistry(source_root=REPO)
        reg.ensure_runtime_libs()
        tasks_cdna = []
        seen = set()
        for m in models:
            _, (E, K, H, I) = resolve_shape(m)
            if E // 8 > 64:
                continue
            spec = _known_spec(E, K, H, I)
            arms = all_possible_stage2_arms("cdna3", "fp8xfp8", E, K, H, I, 8)
            for aname, aenv in arms:
                ne = normalize_ep8_env(aenv)
                key = (spec.name, tuple(sorted(ne.items())))
                if key in seen:
                    continue
                seen.add(key)
                tasks_cdna.append((spec.name, aname, ne))
        print(f"[precompile-cpu] cdna3 EP8: {len(tasks_cdna)} unique .co tasks (jobs={args.jobs})",
              flush=True)
        ok_cnt = 0
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=int(args.jobs)) as ex:
            futs = [ex.submit(_cdna3_compile_task, t) for t in tasks_cdna]
            for i, fut in enumerate(as_completed(futs), 1):
                label, ok, dt, msg = fut.result()
                if ok:
                    ok_cnt += 1
                print(f"[precompile-cpu] [{i}/{len(tasks_cdna)}] {label} ok={ok} {dt}s {msg}", flush=True)
        print(f"[precompile-cpu] DONE cdna3 EP8: ok={ok_cnt}/{len(tasks_cdna)} in {time.time()-t0:.1f}s",
              flush=True)
        return 0 if ok_cnt == len(tasks_cdna) else 1

    raise SystemExit(f"--precompile-cpu supports hopper or cdna3 (got {family!r})")


# =============================================================================
# MeasuredTable Builder & Unseen-Routing Holdout Scorer
# =============================================================================

def build_measured_doc(
    hw_id: str,
    dims: Mapping[str, int],
    mma: str,
    world: int,
    kb: str,
    arms: Sequence[Tuple[str, Dict[str, str]]],
    cells: Sequence[Dict[str, Any]],
    timing_desc: str,
    rounds: int,
    seed: int,
    stage1_summary: Dict[str, Any],
    merge_existing: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Construct a weave_measured/v1 JSON document (optionally merging boundary S points)."""
    from weave_moe.mega.measured import SCHEMA

    names = [n for n, _ in arms]
    envs = {n: dict(e) for n, e in arms}
    calib_s_set = {int(c["S"]) for c in cells}

    if merge_existing is not None:
        for v in merge_existing.get("variants", []):
            vn = str(v["n"])
            if vn not in envs:
                names.append(vn)
                envs[vn] = {str(k): str(val) for k, val in (v.get("env") or {}).items()}

    points: List[Dict[str, Any]] = []
    for c in cells:
        us_row = [None if c["us"].get(n) is None else round(float(c["us"][n]), 2) for n in names]
        f = c["f"]
        fr = [int(round(f[0])), round(float(f[1]), 6), round(float(f[2]), 6),
              round(float(f[3]), 6), round(float(f[4]), 6), round(float(f[5]), 6),
              round(float(f[6]), 6)]
        points.append({"S": int(c["S"]), "rt": str(c["rt"]), "f": fr, "us": us_row})

    if merge_existing is not None:
        old_names = [str(v["n"]) for v in merge_existing.get("variants", [])]
        for p in merge_existing.get("points", []):
            ps = int(p["S"])
            if ps in calib_s_set:
                continue
            old_map = {old_names[i]: p["us"][i] for i in range(min(len(old_names), len(p["us"])))}
            us_row = [None if old_map.get(n) is None else round(float(old_map[n]), 2) for n in names]
            points.append({"S": ps, "rt": str(p.get("rt", "")), "f": list(p["f"]), "us": us_row})

    points.sort(key=lambda p: (int(p["S"]), str(p["rt"])))
    return {
        "schema": SCHEMA,
        "hw_id": hw_id,
        "model": {
            "E": int(dims["E"]),
            "K": int(dims["K"]),
            "H": int(dims["H"]),
            "I": int(dims["I"]),
            "shared": 0,
            "mma_type": str(mma),
            "ep": int(world),
        },
        "kernel_base": str(kb),
        "variants": [{"n": n, "env": envs[n]} for n in names],
        "points": points,
        "policy": {},
        "provenance": {
            "source": "calibrate_twostage_measured",
            "architecture": "two_stage_factored_gemm_then_spatiotemporal",
            "timing": timing_desc,
            "rounds": int(rounds),
            "seed": int(seed),
            "stage1_gemm_winners_by_s": stage1_summary,
        },
    }


def evaluate_holdout_cells(
    doc: Dict[str, Any],
    holdout_cells: Sequence[Dict[str, Any]],
    default_name: str,
) -> Dict[str, Any]:
    """Score MeasuredTable (sampled + no_sample) on strictly disjoint unseen holdout cells."""
    import types
    from weave_moe.mega import measured as ms
    from weave_moe.mega.config import CDNA3_EP8_PROFILE_KNOBS, WeaveConfig

    tab = ms.MeasuredTable(doc, Path("in_memory_mt.json"))
    m = doc["model"]
    E, W = int(m["E"]), int(m["ep"])
    extra_ok = CDNA3_EP8_PROFILE_KNOBS if "gfx942" in str(doc["hw_id"]) else frozenset()
    var_cfgs = {
        v["n"]: WeaveConfig.from_env(v.get("env") or {}, extra_allowed=extra_ok)
        for v in doc["variants"]
    }
    dummy_loaded = types.SimpleNamespace(
        profile=None,
        variant_configs=var_cfgs,
        _measured_table=tab,
    )

    records: List[Dict[str, Any]] = []
    regrets: List[float] = []
    nosample_regrets: List[float] = []
    speedups_vs_default: List[float] = []
    top1_hits = 0
    within_1pct = 0
    within_2pct = 0

    for c in holdout_cells:
        s_val = int(c["S"])
        rt_val = str(c["rt"])
        us_map: Dict[str, float] = {k: float(v) for k, v in c["us"].items() if v is not None}
        vec = c["vec"]

        pick = ms.select(dummy_loaded, vec, E, W, float(s_val))
        if pick is None or pick is ms.DEFAULT:
            picked_name = default_name
            pred_score_us = us_map.get(default_name, 0.0)
        else:
            _, picked_name, pred_score_us = ms.unwrap(pick)
            picked_name = picked_name or default_name

        ns_pick = ms.no_sample(dummy_loaded, float(s_val), E, W)
        if ns_pick is None or ns_pick is ms.DEFAULT:
            ns_name = default_name
        else:
            _, ns_name, _ = ms.unwrap(ns_pick)
            ns_name = ns_name or default_name

        oracle_name, oracle_us = min(us_map.items(), key=lambda kv: (kv[1], kv[0]))
        default_us = us_map.get(default_name, oracle_us)
        selected_us = us_map[picked_name]
        ns_us = us_map[ns_name]

        regret_pct = (selected_us / oracle_us - 1.0) * 100.0 if oracle_us > 0 else 0.0
        ns_regret_pct = (ns_us / oracle_us - 1.0) * 100.0 if oracle_us > 0 else 0.0
        spd_vs_def = default_us / selected_us if selected_us > 0 else 1.0

        regrets.append(regret_pct)
        nosample_regrets.append(ns_regret_pct)
        speedups_vs_default.append(spd_vs_def)
        if picked_name == oracle_name:
            top1_hits += 1
        if regret_pct <= 1.0:
            within_1pct += 1
        if regret_pct <= 2.0:
            within_2pct += 1

        records.append({
            "S": s_val,
            "rt": rt_val,
            "f": [round(float(x), 5) for x in c["f"]],
            "picked": picked_name,
            "picked_us": round(selected_us, 2),
            "table_score_us": round(float(pred_score_us or 0.0), 2),
            "oracle": oracle_name,
            "oracle_us": round(oracle_us, 2),
            "default": default_name,
            "default_us": round(default_us, 2),
            "regret_pct": round(regret_pct, 3),
            "speedup_vs_default": round(spd_vs_def, 4),
            "no_sample_picked": ns_name,
            "no_sample_us": round(ns_us, 2),
            "no_sample_regret_pct": round(ns_regret_pct, 3),
        })

    n = max(1, len(records))
    geomean_spd = math.exp(sum(math.log(max(1e-9, x)) for x in speedups_vs_default) / n)
    return {
        "n_cells": len(records),
        "top1_hit_rate": round(top1_hits / n, 4),
        "within_1pct_oracle_rate": round(within_1pct / n, 4),
        "within_2pct_oracle_rate": round(within_2pct / n, 4),
        "median_regret_pct": round(statistics.median(regrets) if regrets else 0.0, 3),
        "mean_regret_pct": round(statistics.mean(regrets) if regrets else 0.0, 3),
        "p90_regret_pct": round(sorted(regrets)[min(len(regrets) - 1, int(0.9 * len(regrets)))]
                                if regrets else 0.0, 3),
        "max_regret_pct": round(max(regrets) if regrets else 0.0, 3),
        "geomean_speedup_vs_default": round(geomean_spd, 4),
        "min_speedup_vs_default": round(min(speedups_vs_default) if speedups_vs_default else 1.0, 4),
        "max_speedup_vs_default": round(max(speedups_vs_default) if speedups_vs_default else 1.0, 4),
        "no_sample_median_regret_pct": round(
            statistics.median(nosample_regrets) if nosample_regrets else 0.0, 3),
        "no_sample_max_regret_pct": round(
            max(nosample_regrets) if nosample_regrets else 0.0, 3),
        "cells": records,
    }


# =============================================================================
# Distributed Multi-GPU Worker (Blackwell, Hopper, CDNA3)
# =============================================================================

def _accuracy_gate_arms(
    wl: Any,
    family: str,
    group: Any,
    arms: Sequence[Tuple[str, Dict[str, str]]],
    cos_gate: float,
    log,
) -> List[Tuple[str, Dict[str, str]]]:
    """Verify every candidate arm against FP32/FP64 reference on GPU; drop any failing arm."""
    import torch
    import torch.distributed as dist
    from weave_moe.mega.config import CDNA3_EP8_PROFILE_KNOBS, WeaveConfig
    from weave_moe.mega.workload import _all_reduce_scalar, _cos

    extra_ok = CDNA3_EP8_PROFILE_KNOBS if family == "cdna3" else frozenset()
    s_gate = max(128, wl.world * 16)
    wl.set_inputs(s_gate, "zipf:1.0")
    n_check = min(wl.tokens, 32)
    rows = torch.arange(n_check, dtype=torch.int64, device="cuda")
    ref = wl.reference_rows(rows)

    if family == "cdna3":
        wl.prebuild([env for _, env in arms], [name for name, _ in arms])

    verified: List[Tuple[str, Dict[str, str]]] = []
    for name, env in arms:
        t0 = time.time()
        err_msg = ""
        local_ok = 1.0
        local_cos = 0.0
        try:
            cfg = WeaveConfig.from_env(env, extra_allowed=extra_ok)
            if family == "hopper":
                from weave_moe.mega.config import to_cpp_config
                info = wl.dg._C.sm90_mega_moe_resolve_config(
                    wl.world, wl.E, wl.max_tokens, wl.K, wl.H, wl.I,
                    wl.tokens, to_cpp_config(cfg), s_gate)
                if not bool(info.get("legal", True)):
                    raise RuntimeError("sm90 illegal config")
            wl.y.zero_()
            wl.launch(config=cfg)
            torch.cuda.synchronize()
            if family == "cdna3" and wl.device_error() != 0:
                raise RuntimeError(f"device_error={wl.device_error()}")
            finite = bool(torch.isfinite(wl.y).all().item())
            if not finite:
                local_ok = 0.0
                err_msg = "non-finite output"
            else:
                local_cos = _cos(wl.y[:n_check], ref)
        except BaseException as exc:  # noqa: BLE001
            local_ok = 0.0
            err_msg = f"{type(exc).__name__}: {exc}"[:200]

        all_ok = _all_reduce_scalar(local_ok, "min", group) >= 0.5
        min_cos = _all_reduce_scalar(local_cos, "min", group) if all_ok else 0.0
        dist.barrier(group=group)
        dt = time.time() - t0
        if all_ok and min_cos >= cos_gate:
            verified.append((name, env))
            log(f"  [gate] PASS {name:<26s} min_cos={min_cos:.6f} ({dt:.2f}s)")
        else:
            log(f"  [gate] DROP {name:<26s} ok={all_ok} min_cos={min_cos:.6f} ({dt:.2f}s) {err_msg}")
    return verified


def _measure_arms_on_cell(
    wl: Any,
    timer: Any,
    family: str,
    arms: Sequence[Tuple[str, Dict[str, str]]],
    s_val: int,
    rt_label: str,
    seed: int,
    paper_routes_dir: str,
    model_name: str,
    rounds: int,
) -> Dict[str, Any]:
    from weave_moe.mega import measured as ms
    from weave_moe.mega.config import CDNA3_EP8_PROFILE_KNOBS, WeaveConfig

    topk, weights = make_twostage_routing(
        rt_label, s_val, wl.E, wl.K, wl.world,
        seed=seed, paper_routes_dir=paper_routes_dir, model_name=model_name)
    prev_tokens = wl.tokens
    wl.set_inputs(s_val, routing=rt_label, topk=topk, weights=weights)
    if prev_tokens != wl.tokens:
        timer.drop()

    if family == "cdna3":
        us_list = timer.measure_set([env for _, env in arms], rounds=rounds)
    else:
        extra_ok = frozenset()
        cfgs = [WeaveConfig.from_env(env, extra_allowed=extra_ok) for _, env in arms]
        us_list = timer.measure_set(cfgs, rounds=rounds)

    vec = vec_from_topk_global(topk.tolist(), wl.E, wl.world)
    feat = ms.routing_summary(vec, wl.E, wl.world)
    us_map = {name: round(float(u), 3) for (name, _), u in zip(arms, us_list)}
    return {
        "S": int(s_val),
        "rt": str(rt_label),
        "f": list(feat),
        "vec": vec,
        "us": us_map,
        "arms": [{"n": n, "env": e} for n, e in arms],
    }


def _calibrate_one_model(
    model_raw: str,
    hw: Any,
    group: Any,
    rank: int,
    world: int,
    args,
    log,
) -> Optional[Dict[str, Any]]:
    import torch
    import torch.distributed as dist
    from weave_moe.mega import costmodel as cm
    from weave_moe.mega.fingerprint import default_mma_type
    from weave_moe.mega.precision import canonical_precision
    from weave_moe.mega.v2 import buffer_kernel_base

    model_name, (E, K, H, I) = resolve_shape(model_raw)
    fam = hw.family
    mma = default_mma_type(fam) if args.mma_type in ("", "auto") else canonical_precision(args.mma_type)
    if E % world != 0:
        log(f"[skip] {model_name}: E={E} not divisible by EP={world}")
        return None
    if fam == "cdna3" and E // world > 64:
        log(f"[skip] {model_name}: gfx942 EP8 requires E/8 <= 64 (got {E // world})")
        return None

    mk = cm.model_key(E, K, H, I, 0, mma)
    kb_guess = "v2" if (fam == "blackwell" and mma == "fp8xfp4") else "v1"
    out_mt_dir = Path(args.out_measured_dir)
    out_work_dir = Path(args.work_dir)
    out_mt_dir.mkdir(parents=True, exist_ok=True)
    out_work_dir.mkdir(parents=True, exist_ok=True)

    holdout_path = out_work_dir / f"holdout__{hw.hw_id}__{model_name}.json"
    mt_guess_path = out_mt_dir / f"mt__{hw.hw_id}__{mk}__{kb_guess}.json"
    if args.resume and holdout_path.is_file() and mt_guess_path.is_file():
        log(f"[resume] skipping completed {model_name} ({mt_guess_path.name})")
        return json.loads(holdout_path.read_text(encoding="utf-8")) if rank == 0 else None

    s1_levels = [int(x) for x in (args.s_stage1 or args.s_calib).split(",") if x.strip()]
    s_calib = [int(x) for x in args.s_calib.split(",") if x.strip()]
    s_holdout = [int(x) for x in args.s_holdout.split(",") if x.strip()]
    s1_routings = [x.strip() for x in args.stage1_routings.split(",") if x.strip()]
    calib_routings = [x.strip() for x in args.calib_routings.split(",") if x.strip()]
    holdout_routings = [x.strip() for x in args.holdout_routings.split(",") if x.strip()]

    buf_s = max([int(args.buffer_s)] + s1_levels + s_calib + s_holdout)
    max_tok_per_rank = (buf_s + world - 1) // world
    use_raw_cpu = bool(args.raw_on_cpu or (E * H * I >= 800 * 7168 * 3072))

    t_model0 = time.time()
    log(f"\n======================================================================")
    log(f"[twostage] {hw.hw_id} | model={model_name} (E={E}, K={K}, H={H}, I={I}) mma={mma} raw_cpu={use_raw_cpu}")
    log(f"======================================================================")

    if fam == "cdna3":
        from weave_moe.mega.amd_ep8 import AMDEP8Timer, AMDEP8Workload
        wl = AMDEP8Workload(group, hw, E, K, H, I, mma, max_tok_per_rank, seed=args.seed)
        timer = AMDEP8Timer(wl, iters=max(3, args.iters or 3), rounds=args.rounds, capture_phases=False)
        kb = "v1"
        timing_desc = "amd_ep8_continuous_stream_abba_slowest_rank_median"
    else:
        from weave_moe.mega.workload import MoEWorkload, Timer
        wl = MoEWorkload(group, hw, E, K, H, I, mma, max_tok_per_rank,
                         seed=args.seed, raw_on_cpu=use_raw_cpu)
        kb = buffer_kernel_base(wl.buffer)
        mode = "graph" if fam == "blackwell" else "eager"
        timer = Timer(wl, mode, iters=args.iters, rounds=args.rounds)
        timing_desc = ("cuda_graph_l2_flush_palindromic_max_rank"
                       if mode == "graph" else "hopper_aligned_eager_2m_headstart_palindromic_max_rank")

    default_name = {"blackwell": "compiled_default", "hopper": "h_split", "cdna3": "auto"}[fam]

    # Check if an existing measured table exists for boundary-S merge (e.g. B300 EP2 judge S=2..131072).
    existing_doc: Optional[Dict[str, Any]] = None
    existing_seed_arms: List[Tuple[str, Dict[str, str]]] = []
    if args.merge_existing_dir:
        cand_existing = Path(args.merge_existing_dir) / f"mt__{hw.hw_id}__{mk}__{kb}.json"
        if cand_existing.is_file():
            existing_doc = json.loads(cand_existing.read_text(encoding="utf-8"))
            existing_seed_arms = [
                (str(v["n"]), {str(k): str(val) for k, val in (v.get("env") or {}).items()})
                for v in existing_doc.get("variants", [])
            ]
            log(f"[merge] loaded {len(existing_seed_arms)} existing variants & "
                f"{len(existing_doc.get('points', []))} boundary points from {cand_existing.name}")

    # ---- Stage 1: Pure GEMM Sweep ----
    s1_raw = stage1_gemm_arms(fam, mma, E, K, H, I, world)
    log(f"[stage1] gating {len(s1_raw)} pure-GEMM candidate configs...")
    s1_arms = _accuracy_gate_arms(wl, fam, group, s1_raw, args.cos_gate, log)
    if not s1_arms:
        raise RuntimeError(f"{model_name}: zero Stage-1 GEMM arms passed accuracy gate")

    s1_winners_by_s: Dict[str, Dict[str, Any]] = {}
    winning_base_names: List[str] = []
    s1_by_name = dict(s1_arms)
    for s_val in s1_levels:
        per_rt_best: Dict[str, List[Tuple[str, float]]] = {}
        picked_here: List[str] = []
        for rt in s1_routings:
            cell = _measure_arms_on_cell(
                wl, timer, fam, s1_arms, s_val, rt,
                args.seed, args.paper_routes_dir, model_name, max(2, args.stage1_rounds))
            ranked = sorted(cell["us"].items(), key=lambda kv: (kv[1], kv[0]))
            per_rt_best[rt] = [(n, round(u, 2)) for n, u in ranked[:3]]
            for n, _ in ranked[:args.stage1_topk]:
                if n not in picked_here:
                    picked_here.append(n)
                if n not in winning_base_names:
                    winning_base_names.append(n)
        s1_winners_by_s[str(s_val)] = {
            "top_gemm": picked_here,
            "anchor_top3": per_rt_best,
        }
        log(f"  [stage1] S={s_val:5d} -> winning GEMM bases={picked_here} | "
            + " ".join(f"{rt}:{per_rt_best[rt][0][0]}({per_rt_best[rt][0][1]}us)"
                       for rt in s1_routings))

    winning_bases = [(n, s1_by_name[n]) for n in winning_base_names if n in s1_by_name]

    # ---- Stage 2: Spatio-Temporal + Comm Expansion & Dense Multi-Routing Sweep ----
    s2_raw = stage2_expand_pool(
        fam, mma, E, K, H, I, world, winning_bases,
        extra_seed_arms=existing_seed_arms, max_arms=args.max_stage2_arms)
    already_gated = set(s1_by_name)
    need_gate = [(n, e) for n, e in s2_raw if n not in already_gated]
    log(f"[stage2] gating {len(need_gate)} expanded Spatio-Temporal/Comm arms "
        f"(total pool={len(s2_raw)})...")
    gated_new = _accuracy_gate_arms(wl, fam, group, need_gate, args.cos_gate, log) if need_gate else []
    ok_names = already_gated | {n for n, _ in gated_new}
    s2_arms = [(n, e) for n, e in s2_raw if n in ok_names]
    if not any(n == default_name for n, _ in s2_arms):
        s2_arms.append((default_name, {}))
    log(f"[stage2] measuring {len(s2_arms)} verified arms across "
        f"{len(s_calib)} S levels x {len(calib_routings)} routings...")

    calib_cells: List[Dict[str, Any]] = []
    for s_val in s_calib:
        t_s0 = time.time()
        rts_for_s = list(calib_routings)
        if args.include_paper_s and args.paper_routes_dir and model_name in PAPER_ROUTE_STEM:
            paper_s = {int(x) for x in args.include_paper_s.split(",") if x.strip()}
            if s_val in paper_s and "a_paper" not in rts_for_s:
                rts_for_s.insert(0, "a_paper")
        winners_log = []
        for rt in rts_for_s:
            cell = _measure_arms_on_cell(
                wl, timer, fam, s2_arms, s_val, rt,
                args.seed, args.paper_routes_dir, model_name, args.rounds)
            calib_cells.append(cell)
            b_name, b_us = min(cell["us"].items(), key=lambda kv: (kv[1], kv[0]))
            d_us = cell["us"].get(default_name, b_us)
            winners_log.append(f"{rt}->{b_name}({b_us:.1f}us,{d_us/b_us:.2f}x)")
        log(f"  [stage2] S={s_val:5d} ({time.time()-t_s0:.1f}s): " + " | ".join(winners_log))

    # Build the weave_measured/v1 document in memory on all ranks, write on rank 0.
    mt_doc = build_measured_doc(
        hw_id=hw.hw_id,
        dims={"E": E, "K": K, "H": H, "I": I},
        mma=mma,
        world=world,
        kb=kb,
        arms=s2_arms,
        cells=calib_cells,
        timing_desc=timing_desc,
        rounds=args.rounds,
        seed=args.seed,
        stage1_summary=s1_winners_by_s,
        merge_existing=existing_doc,
    )

    # ---- Stage 3: Disjoint Off-Grid Unseen-Routing Holdout Verification ----
    holdout_cells: List[Dict[str, Any]] = []
    if s_holdout and holdout_routings:
        log(f"[stage3] measuring {len(s_holdout)} off-grid S levels x "
            f"{len(holdout_routings)} unseen routings...")
        for s_val in s_holdout:
            for rt in holdout_routings:
                cell = _measure_arms_on_cell(
                    wl, timer, fam, s2_arms, s_val, rt,
                    args.seed, args.paper_routes_dir, model_name, args.rounds)
                holdout_cells.append(cell)

    report: Optional[Dict[str, Any]] = None
    if rank == 0:
        mt_fname = f"mt__{hw.hw_id}__{mk}__{kb}.json"
        mt_path = out_mt_dir / mt_fname
        mt_text = json.dumps(mt_doc, separators=(",", ":"), ensure_ascii=False)
        mt_path.write_text(mt_text + "\n", encoding="utf-8")

        sweep_doc = {
            "schema": "weave_measured_sweep/v1",
            "hw_id": hw.hw_id,
            "family": fam,
            "world": world,
            "model": model_name,
            "dims": {"E": E, "K": K, "H": H, "I": I},
            "mma_type": mma,
            "kernel_base": kb,
            "timing": timing_desc,
            "rounds": args.rounds,
            "seed": args.seed,
            "stage1_gemm_winners_by_s": s1_winners_by_s,
            "cells": calib_cells,
            "holdout_cells": holdout_cells,
        }
        sweep_path = out_work_dir / f"sweep__{hw.hw_id}__{model_name}.json"
        sweep_path.write_text(json.dumps(sweep_doc, indent=1) + "\n", encoding="utf-8")

        hold_eval = evaluate_holdout_cells(mt_doc, holdout_cells, default_name) if holdout_cells else {}
        wall_s = round(time.time() - t_model0, 1)
        report = {
            "schema": "weave_twostage_holdout_report/v1",
            "hw_id": hw.hw_id,
            "family": fam,
            "ep": world,
            "model": model_name,
            "model_key": mk,
            "dims": {"E": E, "K": K, "H": H, "I": I},
            "mma_type": mma,
            "kernel_base": kb,
            "measured_table_file": mt_fname,
            "measured_table_bytes": len(mt_text),
            "n_stage1_arms": len(s1_arms),
            "n_stage2_arms": len(s2_arms),
            "stage2_variants": [n for n, _ in s2_arms],
            "stage1_gemm_winners_by_s": s1_winners_by_s,
            "n_calib_points": len(calib_cells),
            "holdout": hold_eval,
            "wall_s": wall_s,
        }
        holdout_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if hold_eval:
            log(f"[stage3] HOLDOUT {model_name}: "
                f"median_regret={hold_eval['median_regret_pct']:.2f}% "
                f"mean_regret={hold_eval['mean_regret_pct']:.2f}% "
                f"max_regret={hold_eval['max_regret_pct']:.2f}% "
                f"top1={hold_eval['top1_hit_rate']*100:.1f}% "
                f"<=1%={hold_eval['within_1pct_oracle_rate']*100:.1f}% "
                f"<=2%={hold_eval['within_2pct_oracle_rate']*100:.1f}% "
                f"geomean_vs_default={hold_eval['geomean_speedup_vs_default']:.4f}x "
                f"({wall_s:.1f}s)")

    dist.barrier(group=group)
    timer.drop()
    if fam == "cdna3":
        wl.buffer.destroy()
    del timer, wl
    torch.cuda.empty_cache()
    dist.barrier(group=group)
    return report


def _gpu_worker(local_rank: int, port: int, args) -> None:
    import torch
    import torch.distributed as dist
    from weave_moe.mega.fingerprint import query_fingerprint

    world = int(args.ep)
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=local_rank,
        world_size=world,
    )
    group = dist.group.WORLD
    rank = dist.get_rank()
    log = (lambda *a, **k: print(*a, flush=True, **k)) if rank == 0 else (lambda *a, **k: None)

    hw = query_fingerprint(world, local_rank)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    summaries = []
    ran = 0
    for m in models:
        if args.max_models > 0 and ran >= args.max_models:
            log(f"[twostage] reached --max-models={args.max_models}; stopping cleanly")
            break
        had_done = False
        if args.resume:
            m_canon, (E, K, H, I) = resolve_shape(m)
            if (Path(args.work_dir) / f"holdout__{hw.hw_id}__{m_canon}.json").is_file():
                had_done = True
        rep = _calibrate_one_model(m, hw, group, rank, world, args, log)
        if rep is not None:
            summaries.append(rep)
        if not had_done:
            ran += 1

    if rank == 0 and summaries:
        agg_path = Path(args.work_dir) / f"summary__{hw.hw_id}.json"
        all_regs = [c["regret_pct"] for r in summaries for c in r.get("holdout", {}).get("cells", [])]
        all_spds = [c["speedup_vs_default"] for r in summaries
                    for c in r.get("holdout", {}).get("cells", [])]
        agg = {
            "hw_id": hw.hw_id,
            "ep": world,
            "n_models": len(summaries),
            "n_holdout_cells": len(all_regs),
            "overall_median_regret_pct": round(statistics.median(all_regs), 3) if all_regs else 0.0,
            "overall_mean_regret_pct": round(statistics.mean(all_regs), 3) if all_regs else 0.0,
            "overall_max_regret_pct": round(max(all_regs), 3) if all_regs else 0.0,
            "overall_within_2pct_rate": (
                round(sum(1 for x in all_regs if x <= 2.0) / len(all_regs), 4) if all_regs else 1.0
            ),
            "overall_geomean_speedup_vs_default": (
                round(math.exp(sum(math.log(max(1e-9, x)) for x in all_spds) / len(all_spds)), 4)
                if all_spds else 1.0
            ),
            "models": [
                {
                    "model": r["model"],
                    "measured_table_file": r["measured_table_file"],
                    "n_stage2_arms": r["n_stage2_arms"],
                    "median_regret_pct": r.get("holdout", {}).get("median_regret_pct"),
                    "max_regret_pct": r.get("holdout", {}).get("max_regret_pct"),
                    "within_2pct_oracle_rate": r.get("holdout", {}).get("within_2pct_oracle_rate"),
                    "geomean_speedup_vs_default": r.get("holdout", {}).get("geomean_speedup_vs_default"),
                    "wall_s": r["wall_s"],
                }
                for r in summaries
            ],
        }
        agg_path.write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
        log(f"\n[twostage] OVERALL {hw.hw_id}: models={len(summaries)} "
            f"holdout_cells={len(all_regs)} "
            f"median_regret={agg['overall_median_regret_pct']:.2f}% "
            f"mean_regret={agg['overall_mean_regret_pct']:.2f}% "
            f"max_regret={agg['overall_max_regret_pct']:.2f}% "
            f"<=2%_oracle={agg['overall_within_2pct_rate']*100:.1f}% "
            f"geomean_vs_default={agg['overall_geomean_speedup_vs_default']:.4f}x")

    dist.barrier(group=group)
    dist.destroy_process_group()


# =============================================================================
# CPU Self-Test (--selftest)
# =============================================================================

def run_selftest() -> int:
    from weave_moe.mega import measured as ms

    # 1. Verify Stage-1 & Stage-2 legality and deduplication across all 3 platforms & models.
    checks = [
        ("blackwell", "fp8xfp4", 2, "qwen3.8-2.4t"),
        ("blackwell", "fp8xfp4", 2, "qwen3.5-35b"),
        ("blackwell", "fp8xfp4", 2, "qwen3.5-122b"),
        ("blackwell", "fp8xfp4", 2, "kimi-k3"),
        ("hopper", "fp8xfp8", 2, "qwen3.8-2.4t"),
        ("hopper", "fp8xfp8", 8, "qwen3.5-35b"),
        ("cdna3", "fp8xfp8", 8, "qwen3.8-2.4t"),
        ("cdna3", "fp8xfp8", 8, "minimax-m3"),
    ]
    for fam, mma, ep, mname in checks:
        _, (E, K, H, I) = resolve_shape(mname)
        s1 = stage1_gemm_arms(fam, mma, E, K, H, I, ep)
        assert len(s1) >= 4, f"{fam} {mname}: too few Stage-1 GEMM arms"
        s2 = stage2_expand_pool(fam, mma, E, K, H, I, ep, s1[:3], max_arms=18)
        assert len(s2) >= 6, f"{fam} {mname}: too few Stage-2 arms"
        if fam == "blackwell" and mname == "kimi-k3":
            # E=896, EP=2 -> E/ep=448 > 256: dw8 must be filtered out by static_legal!
            assert not any("dw8" in n for n, _ in s2), "kimi-k3 EP2 must reject dw8"
        if fam == "blackwell" and mname == "qwen3.5-35b":
            # H=2048 < 2560 -> num_pull_tokens=2: dd1 and rp4096 must be absent!
            assert not any("dd1" in n or "rp4096" in n for n, _ in s2)
        if fam == "blackwell" and mname == "qwen3.8-2.4t":
            assert any("dd1" in n for n, _ in s2), "qwen3.8-2.4t must include dd1 candidate"

    # 2. Verify synthetic routing + hotrank imbalance + MeasuredTable holdout scorer.
    E, K, H, I, W = 128, 4, 4096, 1024, 4
    arms = [("compiled_default", {}),
            ("bm32", {"WEAVE_GEMM1_CONFIG": "32:16:128", "WEAVE_GEMM2_CONFIG": "32:16:128"}),
            ("bm128+d128", {"WEAVE_GEMM1_CONFIG": "128:32:128", "WEAVE_GEMM2_CONFIG": "128:32:128",
                            "WEAVE_DISPATCH_ACTIVE_SMS": "128"})]
    calib_cells = []
    for s_val in (64, 128, 256, 512, 1024):
        for rt in DEFAULT_CALIB_ROUTINGS:
            ti, _ = make_twostage_routing(rt, s_val, E, K, W, seed=42)
            assert tuple(ti.shape) == (s_val, K)
            for row in ti[:16].tolist():
                assert len(set(row)) == K and all(0 <= x < E for x in row)
            vec = vec_from_topk_global(ti.tolist(), E, W)
            f = ms.routing_summary(vec, E, W)
            if rt.startswith("hotrank"):
                assert 0.30 < (f[3] - f[4]) < 2.6, f"unexpected hotrank imbalance: {f}"
            us = {
                "compiled_default": 120.0 + 0.75 * s_val,
                "bm32": (95.0 if s_val <= 128 else 140.0 + 0.95 * s_val),
                "bm128+d128": (145.0 if s_val <= 128 else (70.0 + 0.68 * s_val if f[1] < 0.25 else 85.0 + 0.71 * s_val)),
            }
            calib_cells.append({"S": s_val, "rt": rt, "f": list(f), "vec": vec, "us": us})

    doc = build_measured_doc(
        hw_id="sm103_nvidia_b300_148sm_ep4",
        dims={"E": E, "K": K, "H": H, "I": I},
        mma="fp8xfp4",
        world=W,
        kb="v2",
        arms=arms,
        cells=calib_cells,
        timing_desc="selftest",
        rounds=2,
        seed=42,
        stage1_summary={"64": {"top_gemm": ["bm32"]}, "1024": {"top_gemm": ["bm128"]}},
    )
    tab = ms.MeasuredTable(doc, Path("selftest.json"))
    assert len(tab.points) == 5 * len(DEFAULT_CALIB_ROUTINGS)

    hold_cells = []
    for hs in (96, 384):
        for hrt in DEFAULT_HOLDOUT_ROUTINGS:
            hold_ti, _ = make_twostage_routing(hrt, hs, E, K, W, seed=42)
            hold_vec = vec_from_topk_global(hold_ti.tolist(), E, W)
            hold_f = ms.routing_summary(hold_vec, E, W)
            hold_cells.append({
                "S": hs,
                "rt": hrt,
                "f": list(hold_f),
                "vec": hold_vec,
                "us": {
                    "compiled_default": 120.0 + 0.75 * hs,
                    "bm32": (95.0 if hs <= 128 else 140.0 + 0.95 * hs),
                    "bm128+d128": (145.0 if hs <= 128 else (70.0 + 0.68 * hs if hold_f[1] < 0.25 else 85.0 + 0.71 * hs)),
                },
            })
    res = evaluate_holdout_cells(doc, hold_cells, "compiled_default")
    assert res["max_regret_pct"] == 0.0, f"expected 0% regret in selftest, got {res}"
    assert res["geomean_speedup_vs_default"] > 1.1
    print("[selftest] ALL CHECKS PASSED (3 families, routing invariants, MeasuredTable & holdout scorer)")
    return 0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="run pure-CPU unit self-test and exit")
    ap.add_argument("--precompile-cpu", action="store_true",
                    help="compile SM90/CDNA3 candidate kernels on CPU in parallel (0 GPUs needed)")
    ap.add_argument("--family", default="", help="hardware family for --precompile-cpu (hopper|cdna3)")
    ap.add_argument("--jobs", type=int, default=12, help="CPU worker count for --precompile-cpu")
    ap.add_argument("--ep", type=int, default=2, help="expert-parallel world size")
    ap.add_argument("--models", default=",".join(PAPER_MODELS),
                    help="comma-separated model presets")
    ap.add_argument("--mma-type", default="auto", help="precision mode (auto|fp8xfp4|fp8xfp8|...)")
    ap.add_argument("--s-stage1", default=DEFAULT_STAGE1_S,
                    help="Stage-1 GEMM sweep global token levels")
    ap.add_argument("--s-calib", default=DEFAULT_S_CALIB,
                    help="Stage-2 calibration global token levels")
    ap.add_argument("--s-holdout", default=DEFAULT_S_HOLDOUT,
                    help="strictly disjoint holdout global token levels")
    ap.add_argument("--stage1-routings", default=",".join(DEFAULT_STAGE1_ROUTINGS))
    ap.add_argument("--calib-routings", default=",".join(DEFAULT_CALIB_ROUTINGS))
    ap.add_argument("--holdout-routings", default=",".join(DEFAULT_HOLDOUT_ROUTINGS))
    ap.add_argument("--stage1-topk", type=int, default=2,
                    help="top-K GEMM bases kept per anchor routing at each S in Stage 1")
    ap.add_argument("--stage1-rounds", type=int, default=2)
    ap.add_argument("--max-stage2-arms", type=int, default=18,
                    help="max unified Stage-2 candidate arms per model (0 = unlimited)")
    ap.add_argument("--rounds", type=int, default=2, help="palindromic ABBA timing rounds")
    ap.add_argument("--iters", type=int, default=0, help="inner iterations per slot (0 = auto)")
    ap.add_argument("--buffer-s", type=int, default=16384)
    ap.add_argument("--cos-gate", type=float, default=0.985)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--raw-on-cpu", action="store_true",
                    help="keep raw reference weights on host RAM (auto-enabled for kimi-k3)")
    ap.add_argument("--paper-routes-dir", default="",
                    help="optional paper routes dir for --include-paper-s")
    ap.add_argument("--include-paper-s", default="",
                    help="comma-separated S levels to also measure on paper routing (a_paper)")
    ap.add_argument("--merge-existing-dir", default="",
                    help="optional dir of existing mt__*.json whose non-overlapping S points are merged")
    ap.add_argument("--out-measured-dir", default=str(REPO / "weave_moe" / "mega" / "measured"))
    ap.add_argument("--work-dir", default="/tmp/wv_twostage_work")
    ap.add_argument("--resume", action="store_true", help="skip models already completed in --work-dir")
    ap.add_argument("--max-models", type=int, default=0,
                    help="calibrate at most N uncompleted models in this invocation (0 = all)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.selftest:
        return run_selftest()
    if args.precompile_cpu:
        return run_precompile_cpu(args)

    import torch.multiprocessing as mp
    port = free_tcp_port()
    mp.spawn(_gpu_worker, args=(port, args), nprocs=int(args.ep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
