#!/usr/bin/env python3
"""Scheme B: measure the real single-expert GEMM time curve on the actual kernel bodies.

What is measured
----------------
For every legal GEMM config ``cfg = (BM, BN, BK, MAIN_STAGES, EPI_M, EPI_STAGES)`` of one
model shape ``(H, I)``, the elapsed GPU microseconds of the *shipped* MoE kernel when its
routing puts **exactly m rows on each of A active experts**, on a **single card with EP=1**
so there is **zero remote communication** (no all-to-all pull, no cross-rank scatter, no
routing sweep).  The m ladder is {1,4,8,16,32,64,96,128,192,240,256,512} and A takes two
values (K and 2K), which is the smallest number of active experts a top-K routing can
produce.  Every point is a CUDA-graph replay with a 2xL2 flush before each timed replay,
palindromic arm order, median over replays.

Why this is the GEMM curve and not a MoE routing sweep
------------------------------------------------------
EP=1 removes the communication pipes entirely: ``r_in = u_in = 0``, so the three-stage
timeline collapses to ``T_head + T_comp_pipe + T_tail``.  The only thing that varies along
the ladder is the number of BM-row pool blocks, i.e. the GEMM task count.  The kernel is
persistent (one CTA per SM, cluster_size=2), and its scheduler hands out
``(m_block, n_cluster)`` tasks, ``N1 = 2I/256`` L1 tasks and ``N2 = H/256`` L2 tasks per
pool block.  So

    J(m, A) = A * ceil(m / BM) * (N1 + N2),   waves = ceil(J / C),   C = num_SMs / 2

and a two-parameter least-squares fit ``us = floor + waves * tau_task`` over the ladder
separates the launch/sync floor from the **measured per-task-wave time** ``tau_task``.
``tau_task`` is the Scheme B quantity the cost model consumes; the full raw curve is
shipped alongside it so the fit can be re-derived and audited.

The probe never fits a per-config tensor-core throughput: ``tau_task`` is a measured
elapsed time, and the microarchitectural differences the supervisor listed (BM=256 with
EPI_STAGES=1 vs BM=240 with EPI_STAGES=2, 240:40 vs 240:24 SMEM/stage trade, BK=256,
Swap-AB) show up in it directly because the real kernel is what runs.

Output
------
``weave_moe/mega/profiles/gemm__<hw_id>__<H>_<I>_<precision>.json``

Resumable: every measured (cfg, A, m) point is appended to a JSONL ledger next to the
output, so a GPU lease that ends mid-shape costs at most the in-flight point.  Re-running
the same command skips completed points bit-for-bit.

Usage (single card, under the machine's GPU lease):
    gpu2.sh -n 1 540 probe.log python tools/gemm_probe.py --models minimax-m3 --ep 2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

SCHEMA = "weave_gemm_probe/v1"
M_LADDER = (1, 4, 8, 16, 32, 64, 96, 128, 192, 240, 256, 512)
# Per-cluster N width of the v2 inference kernel: BLOCK_N=128 columns per SM, cluster_size=2.
CLUSTER_N = 256
M_CAP = 1024
MAX_TOKENS_PROBE = 8192
# Ledger generation.  Bumping it re-measures every point instead of reusing the ledger,
# which is how a suspicious point is checked for reproducibility rather than argued about.
KEY_VERSION = "r2"


def m_ladder_for(bm: int) -> Tuple[int, ...]:
    """The supervisor's m ladder plus the points that make the fit identifiable.

    ``us = floor + waves*tau + rows*rho`` needs tile-count and row-count to move
    independently.  Within one tile (m <= BM) waves is constant and rows varies, which
    pins rho; ``m = j*BM`` and ``m = j*BM + 16`` give the same row count at different tile
    counts, which pins tau.  Without the ``j*BM + 16`` points the two regressors are
    collinear on the base ladder and the normal equations are ill-conditioned.
    """
    ms = set(M_LADDER)
    for j in (1, 2, 3, 4):
        for v in (j * bm, j * bm + 16):
            if 0 < v <= M_CAP:
                ms.add(v)
    return tuple(sorted(ms))

ALL_MODELS: Dict[str, Tuple[int, int, int, int]] = {
    "minimax-m3": (128, 4, 6144, 3072),
    "qwen3.5-35b": (256, 8, 2048, 512),
    "qwen3.5-122b": (256, 8, 3072, 1024),
    "qwen3.5-397b": (512, 10, 4096, 1024),
    "dskv4-flash": (256, 6, 4096, 2048),
    "qwen3.8-2.4t": (512, 10, 8192, 2048),
    "kimi-k3": (896, 16, 7168, 3072),
}


def gemm_cfgs() -> List[Tuple[str, Dict[str, str]]]:
    """The GEMM config families the B300 EP2 deploy set actually selects among.

    ``compiled_default`` (empty env) is included: the host heuristic's own tuple is a
    candidate the model must price, and its BM is shape-dependent, so it is probed per
    shape like every other config.
    """
    out: List[Tuple[str, Dict[str, str]]] = [("compiled_default", {})]
    for name, g1, g2 in (
        ("bm16", "16:8:128", "16:8:128"),
        ("bm16+bk256", "16:8:256", "16:8:256"),
        ("bm32", "32:16:128", "32:16:128"),
        ("bm32+bk256", "32:16:256", "32:16:256"),
        ("bm64", "64:16:128", "64:16:128"),
        ("bm80", "80:8:128", "80:8:128"),
        ("bm96", "96:16:128", "96:8:128"),
        ("bm128", "128:32:128", "128:32:128"),
        ("bm192", "192:32:128", "192:32:128"),
        # The host's own default tuple at BM=192 is STORE_BM=48 (default_store_block_m_v2),
        # not the 32 the bm192 candidate pins.  The compiled-default candidate is priced at
        # the host tuple, so it must be measured too.
        ("host192", "192:48:128", "192:48:128"),
        ("bm240s24", "240:24:128", "240:24:128"),
        ("bm240asym", "240:24:128", "240:8:128"),
        ("bm240", "240:40:128", "240:40:128"),
        ("bm256", "256:32:128", "256:8:128"),
    ):
        out.append((name, {"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2}))
    return out


def uniform_routing(m: int, n_act: int, E: int, K: int, device) -> Tuple[Any, Any]:
    """S = n_act*m/K tokens; each of the n_act experts receives exactly m rows.

    Token t is assigned the expert block ``t // m`` and picks the K experts
    ``[block*K, block*K + K)``.  Requires n_act % K == 0 (the probe uses K and 2K).
    """
    import torch
    assert n_act % K == 0 and n_act <= E
    S = n_act * m // K
    idx = torch.arange(S, device=device, dtype=torch.int64) // m * K
    topk = idx.unsqueeze(1) + torch.arange(K, device=device, dtype=torch.int64).unsqueeze(0)
    w = torch.full((S, K), 1.0 / K, dtype=torch.float32, device=device)
    return topk.contiguous(), w


def task_waves(m: int, n_act: int, bm: int, n1: int, n2: int, C: int) -> int:
    j = n_act * ((m + bm - 1) // bm) * (n1 + n2)
    return (j + C - 1) // C


def _nnls3(X: Sequence[Sequence[float]], y: Sequence[float],
           w: Optional[Sequence[float]] = None) -> Optional[List[float]]:
    """Non-negative least squares for the 3-column design ``[1, waves, rows]``.

    Active-set enumeration over the 2^3 subsets of free columns: with three columns the
    exact NNLS solution is the best of the eight constrained ordinary-least-squares fits,
    so no iterative solver is needed and the result is deterministic.  Non-negativity is
    the physics: a launch floor, a per-wave time and a per-row time cannot be negative.
    ``w`` are per-point weights (the throughput fit weights by wave count).
    """
    n = len(X[0])
    if w is None:
        w = [1.0] * len(X)

    def solve(free: List[int]) -> Optional[List[float]]:
        k = len(free)
        if k == 0:
            return [0.0] * n
        A = [[sum(wt * r[free[i]] * r[free[j]] for r, wt in zip(X, w)) for j in range(k)]
             + [sum(wt * r[free[i]] * v for r, v, wt in zip(X, y, w))] for i in range(k)]
        for i in range(k):
            p = max(range(i, k), key=lambda r: abs(A[r][i]))
            A[i], A[p] = A[p], A[i]
            if abs(A[i][i]) < 1e-12:
                return None
            for r in range(k):
                if r != i:
                    f = A[r][i] / A[i][i]
                    for c in range(i, k + 1):
                        A[r][c] -= f * A[i][c]
        b = [0.0] * n
        for i, col in enumerate(free):
            b[col] = A[i][k] / A[i][i]
        return b if all(v >= -1e-12 for v in b) else None

    best, best_sse = None, float("inf")
    for mask in range(1 << n):
        free = [i for i in range(n) if mask & (1 << i)]
        b = solve(free)
        if b is None:
            continue
        sse = sum(wt * (v - sum(a * t for a, t in zip(r, b))) ** 2
                  for r, v, wt in zip(X, y, w))
        if sse < best_sse:
            best, best_sse = b, sse
    return best


def fit_curve(points: Sequence[Dict[str, Any]], n1: int, n2: int, C: int) -> Dict[str, Any]:
    """Extract the Scheme B per-task-wave GEMM time ``tau_task`` from the measured ladder.

    ``waves`` is the kernel's own task-wave count ``ceil(A*ceil(m/BM)*(N1+N2)/C)`` with the
    BM the host actually chose at that point (``compiled_default`` is shape-adaptive, so BM
    is recorded per point, not per config).

    Two fits are reported:

    * ``tau_task_us`` / ``floor_us`` -- ``us = floor + waves*tau`` by least squares weighted
      by ``waves`` over the points with ``waves >= 4``.  The weight puts the estimate in the
      throughput regime, where the launch/sync floor and the per-expert scheduler overhead
      are a small fraction of the elapsed time; in the sub-wave regime those fixed costs
      dominate and an unweighted fit over the whole ladder biases tau low (measured: bm240
      tau 6.12 unweighted vs 11.03 in the throughput regime, and only the latter reproduces
      the BM=256 EPI_STAGES=1 penalty).
    * ``rho_row_us`` -- the row-linear drain, from the non-negative 3-parameter fit
      ``us = floor + waves*tau + rows*rho`` over the whole ladder.  It is shipped as a
      cross-check on the hardware epilogue bandwidth, not consumed as a second GEMM term.
    """
    # tau is the measured cost of ONE FULL task wave, so the fit uses only points whose
    # tiles are exactly full (m a multiple of the BM the host chose) and that are in the
    # throughput regime (waves >= 4).  Partially-filled tiles cost the same MMA waves but
    # less epilogue/activation, and mixing them in makes the two-parameter slope absorb that
    # spread: measured on kimi-k3 bm240, the mixed fit returns tau 15.32 with floor -132.6 us
    # and 20% rms, while the full-fill fit returns tau 17.23 with 6.1% rms.  Full-fill tau is
    # also monotone in BM on every shape, which is the physical tile-utilization ordering.
    full = [p for p in points if p["m"] % max(1, p["bm"]) == 0 and p["waves"] >= 4]
    regime = "full_fill_waves>=4"
    if full:
        # Keep the two largest active-expert counts: that is the regime where the active
        # weight working set exceeds the hardware L2, which is where the deployed EP2
        # shapes run.  Small-N_act points have L2-resident weights and a cheaper wave.
        acts = sorted({p["n_act"] for p in full}, reverse=True)
        if len(acts) >= 2:
            hi = [p for p in full if p["n_act"] >= acts[1]]
            if len(hi) >= 4:
                full = hi
                regime = "full_fill_large_nact_waves>=4"
    thr = full
    if len(thr) < 4:
        thr = [p for p in points if p["m"] >= p["bm"] and p["waves"] >= 4]
        regime = "m>=bm_waves>=4"
    if len(thr) < 4:
        thr = [p for p in points if p["waves"] >= 4]
        regime = "waves>=4"
    if len(thr) < 3:
        thr = list(points)
        regime = "all_points"
    w = [float(p["waves"]) for p in thr]
    sw = sum(w)
    sx = sum(wi * p["waves"] for wi, p in zip(w, thr))
    sy = sum(wi * p["us"] for wi, p in zip(w, thr))
    sxx = sum(wi * p["waves"] ** 2 for wi, p in zip(w, thr))
    sxy = sum(wi * p["waves"] * p["us"] for wi, p in zip(w, thr))
    den = sw * sxx - sx * sx
    if abs(den) < 1e-9:
        tau, floor = 0.0, statistics.median(p["us"] for p in thr)
    else:
        tau = (sw * sxy - sx * sy) / den
        floor = (sy - tau * sx) / sw
    res = [p["us"] - (floor + tau * p["waves"]) for p in thr]
    rms = math.sqrt(sum(r * r for r in res) / len(res))
    scale = statistics.median(p["us"] for p in thr)
    # Row-linear drain, reported as a cross-check on the hardware epilogue bandwidth.
    X3 = [[1.0, float(p["waves"]), float(p["n_act"] * p["m"])] for p in points]
    y3 = [float(p["us"]) for p in points]
    b3 = _nnls3(X3, y3) or [0.0, 0.0, 0.0]
    # The fill-dependent Scheme B curve: measured per-task-wave time when the mean valid
    # rows per tile is m.  A BM=240 tile carrying 7 rows costs far less than one carrying
    # 240, and the deployed mid-load routings live at low fill -- a single full-fill tau
    # makes every BM tie there and the selector picks by noise (measured: 22% legal-best
    # hit rate, 12-15% regret at S=384/1536).  This curve is what GOAL_SCHB asks for:
    # t_tile^meas(m; cfg), indexed by the single-expert token count.
    bym: Dict[int, List[float]] = {}
    for p in points:
        if p["waves"] > 0:
            bym.setdefault(int(p["m"]), []).append((p["us"] - b3[0]) / p["waves"])
    tau_by_m = {str(m): sum(v) / len(v) for m, v in sorted(bym.items())}
    nw = len({p["waves"] for p in points})
    return dict(tau_task_us=tau, floor_us=floor, rho_row_us=b3[2],
                tau_by_m=tau_by_m, floor3_us=b3[0],
                n_points=len(points), n_thr_points=len(thr),
                rms_rel=rms / max(1e-9, scale), rms_us=rms,
                tau_regime=regime,
                identifiability="ok" if nw >= 4 else "few_wave_levels")


def _ledger_path(out_path: Path) -> Path:
    return out_path.with_suffix(".ledger.jsonl")


def _load_ledger(path: Path) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[rec["key"]] = rec
    return done


def refit_shape(model: str, ep: int, out_dir: Path, rounds: int, iters: int,
                seed: int, log=print) -> Dict[str, Any]:
    """Re-emit a probe document from its ledger without touching the GPU.

    The ledger holds every measured (cfg, A, m) elapsed time; the curve fit and the
    per-BM grouping are host-only arithmetic.  This makes a fit-form change cost zero GPU
    leases and keeps the shipped numbers reproducible from the raw measurements.
    """
    E, K, H, I = ALL_MODELS[model]
    hw_id = f"sm103_nvidia_b300_148sm_ep{ep}"
    mma = "fp8xfp4"
    num_sms, C = 148, 74
    n1, n2 = (2 * I + CLUSTER_N - 1) // CLUSTER_N, (H + CLUSTER_N - 1) // CLUSTER_N
    out_path = out_dir / f"gemm__{hw_id}__{H}_{I}_{mma}.json"
    done = _load_ledger(_ledger_path(out_path))
    curves: Dict[str, Any] = {}
    for cname, env in gemm_cfgs():
        acts = {a for a in (K, 2 * K, 4 * K) if K <= a <= E // ep}
        pts = [r for k, r in done.items()
               if k.startswith(f"{model}|{cname}|{KEY_VERSION}|") and r["n_act"] in acts]
        if not pts:
            continue
        bm = pts[0]["bm"]
        ladder = m_ladder_for(bm)
        fit = fit_curve(pts, n1, n2, C)
        bms = sorted({p["bm"] for p in pts})
        tau_by_bm: Dict[str, Any] = {}
        if len(bms) > 1:
            for b in bms:
                grp = [p for p in pts if p["bm"] == b]
                if len(grp) >= 3:
                    gf = fit_curve(grp, n1, n2, C)
                    tau_by_bm[str(b)] = dict(tau_task_us=gf["tau_task_us"],
                                             floor_us=gf["floor_us"], n_points=gf["n_points"],
                                             rms_rel=gf["rms_rel"])
        curves[cname] = dict(
            env=env, bm_values=bms, shape_adaptive_bm=(len(bms) > 1), tau_by_bm=tau_by_bm,
            n1_tasks=n1, n2_tasks=n2, clusters=C, m_ladder=list(ladder),
            n_act_values=sorted({p["n_act"] for p in pts}),
            points=[dict(m=p["m"], n_act=p["n_act"], bm=p["bm"], us=p["us"],
                         waves=p["waves"]) for p in pts],
            **fit)
        log(f"  [{model}] refit {cname:16s} tau={fit['tau_task_us']:.4f}us "
            f"n={len(pts)} bm_groups={len(tau_by_bm)}")
    prev = json.loads(out_path.read_text()) if out_path.is_file() else {}
    for cname, c in curves.items():
        c["cfg"] = (prev.get("curves") or {}).get(cname, {}).get("cfg", {})
    doc = dict(prev)
    doc.update(schema=SCHEMA, hw_id=hw_id, H=H, I=I, precision=mma, kernel_base="v2",
               model=model, E=E, K=K, ep=ep, num_sms=num_sms, cluster_size=2,
               clusters=C, n1_tasks=n1, n2_tasks=n2, curves=curves)
    doc.setdefault("probe", {})["refit_from_ledger"] = True
    out_path.write_text(json.dumps(doc, indent=1))
    log(f"[{model}] refit wrote {out_path} ({len(curves)} configs)")
    return doc


def _write_atomic(path: Path, doc: Dict[str, Any]) -> None:
    """Write a completed profile document atomically (temp file + os.replace)."""
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(doc, indent=1))
    os.replace(tmp, path)


def probe_shape(model: str, ep: int, out_dir: Path, rounds: int, iters: int,
                seed: int, log=print, only_cfgs: Optional[Sequence[str]] = None,
                merge_existing: bool = False) -> Dict[str, Any]:
    import torch
    import torch.distributed as dist
    from weave_moe.mega.config import WeaveConfig
    from weave_moe.mega.fingerprint import query_fingerprint
    from weave_moe.mega.workload import MoEWorkload, Timer

    E, K, H, I = ALL_MODELS[model]
    # One card, EP=1: the local expert table is the EP-local slice of the real model, so
    # the weight working set and the buffer geometry match the deployed EP shape while
    # every pull stays on-card.  The per-tile GEMM cost depends on (H, I, cfg) only.
    E_probe = E // ep
    hw = query_fingerprint(1, 0)
    hw_id = f"sm{hw.cc_major}{hw.cc_minor}_nvidia_b300_{hw.num_sms}sm_ep{ep}"
    mma = "fp8xfp4"
    C = hw.num_sms // 2
    n1 = (2 * I + CLUSTER_N - 1) // CLUSTER_N
    n2 = (H + CLUSTER_N - 1) // CLUSTER_N
    out_path = out_dir / f"gemm__{hw_id}__{H}_{I}_{mma}.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    prev = (json.loads(out_path.read_text()) if (merge_existing and out_path.is_file())
            else {})
    ledger = _ledger_path(out_path)
    done = _load_ledger(ledger)

    max_tokens = MAX_TOKENS_PROBE
    t0 = time.time()
    wl = MoEWorkload(dist.group.WORLD, hw, E_probe, K, H, I, mma, max_tokens,
                     seed=seed, raw_on_cpu=True)
    log(f"[{model}] workload E_probe={E_probe} K={K} H={H} I={I} built in {time.time()-t0:.1f}s")
    timer = Timer(wl, "graph", iters=iters, rounds=rounds)

    curves: Dict[str, Any] = dict(prev.get("curves") or {}) if merge_existing else {}
    cfgs = gemm_cfgs()
    if only_cfgs is not None:
        wanted = set(only_cfgs)
        known = {n for n, _ in cfgs}
        unknown = sorted(wanted - known)
        if unknown:
            raise SystemExit(f"unknown --only-cfgs names: {unknown}")
        cfgs = [(n, e) for n, e in cfgs if n in wanted]
    for ci, (cname, env) in enumerate(cfgs):
        cfg = WeaveConfig.from_env(env)
        from weave_moe import _C
        from weave_moe.mega.config import to_cpp_config
        names = ("block_m", "store_bm_l1", "store_bm_l2", "block_k", "num_stages",
                 "smem_size", "reg_pull_bytes", "dispatch_active_sms", "pull_chain",
                 "sched_scan_mode", "num_epilogue_stages")

        def schedule_at(tokens: int) -> Dict[str, int]:
            sched = _C.get_schedule_config_for_mega_moe(
                1, E_probe, wl.max_tokens, tokens, K, H, I, hw.num_sms, mma, to_cpp_config(cfg))
            return dict(zip(names, (int(x) for x in sched)))

        tk, tw = uniform_routing(2, K, E_probe, K, "cuda")
        wl.set_inputs(2, topk=tk, weights=tw)
        sc = schedule_at(2)
        bm = sc["block_m"]
        ladder = m_ladder_for(bm)
        key_base = f"{model}|{cname}|{KEY_VERSION}"
        pts: List[Dict[str, Any]] = []
        # Active-expert counts: K / 2K / 4K, the smallest a top-K routing can produce.
        # A larger-N_act extension (64, 256) was measured and REJECTED: at A=64 on
        # minimax-m3 bm240, m=256 and m=480 have identical task counts (K=128, 84 waves)
        # but 786 us vs 3112 us, a 4x jump that no term of the timeline explains, and the
        # re-measurement lease was killed by GPU contention before it could be reproduced.
        # Shipping a curve fitted on an unexplained point would be worse than shipping the
        # reproducible small-N_act curve, so the probe stays in the regime it can defend.
        n_act_values = sorted({a for a in (K, 2 * K, 4 * K) if K <= a <= E_probe})
        for n_act in n_act_values:
            for m in ladder:
                if n_act * m // K > MAX_TOKENS_PROBE:
                    continue
                key = f"{key_base}|{n_act}|{m}"
                if key in done:
                    pts.append(done[key])
                    continue
                topk, w = uniform_routing(m, n_act, E_probe, K, "cuda")
                S = n_act * m // K
                wl.set_inputs(S, topk=topk, weights=w)
                # compiled_default is shape-adaptive: the host picks BM from the token
                # count, so the wave count must use the BM of THIS point.
                sc_p = schedule_at(S)
                bm_p = sc_p["block_m"]
                timer.drop()
                try:
                    us = float(timer.measure_set([cfg], rounds=rounds)[0])
                    finite = bool(torch.isfinite(wl.y).all().item())
                except BaseException as exc:  # noqa: BLE001
                    log(f"  [{model}] {cname} A={n_act} m={m} FAILED {type(exc).__name__}: {exc}"[:220])
                    continue
                if not finite:
                    log(f"  [{model}] {cname} A={n_act} m={m} non-finite output, dropped")
                    continue
                rec = dict(key=key, model=model, cfg=cname, env=env, bm=bm_p, n_act=n_act,
                           m=m, S=S, us=round(us, 4),
                           waves=task_waves(m, n_act, bm_p, n1, n2, C))
                pts.append(rec)
                with open(ledger, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                done[key] = rec
        if not pts:
            log(f"  [{model}] {cname}: no usable points")
            continue
        fit = fit_curve(pts, n1, n2, C)
        bms = sorted({p["bm"] for p in pts})
        # A shape-adaptive config (compiled_default) changes BM along the ladder, so one
        # tau cannot describe it.  Group the measured points by the BM the host actually
        # chose and fit each group: this yields the measured per-BM curve of the *host's
        # own* default tuples (STORE_BM/STAGES included), which is what the cost model
        # needs to price the compiled-default candidate at the routing's own tile height.
        tau_by_bm: Dict[str, Any] = {}
        if len(bms) > 1:
            for b in bms:
                grp = [p for p in pts if p["bm"] == b]
                if len(grp) >= 3:
                    gf = fit_curve(grp, n1, n2, C)
                    tau_by_bm[str(b)] = dict(tau_task_us=gf["tau_task_us"],
                                             floor_us=gf["floor_us"],
                                             n_points=gf["n_points"],
                                             rms_rel=gf["rms_rel"])
        curves[cname] = dict(
            env=env,
            cfg=dict(BM=bm, BN=128, BK=sc["block_k"], MAIN_STAGES=sc["num_stages"],
                     EPI_M=sc["store_bm_l1"], EPI_M2=sc["store_bm_l2"],
                     EPI_STAGES=sc["num_epilogue_stages"], SMEM_BYTES=sc["smem_size"]),
            bm_values=bms, shape_adaptive_bm=(len(bms) > 1), tau_by_bm=tau_by_bm,
            n1_tasks=n1, n2_tasks=n2, clusters=C,
            m_ladder=list(ladder), n_act_values=n_act_values,
            points=[dict(m=p["m"], n_act=p["n_act"], bm=p["bm"], us=p["us"],
                         waves=p["waves"]) for p in pts],
            **fit)
        log(f"  [{model}] {ci+1}/{len(cfgs)} {cname:16s} BM={bm:3d} BK={sc['block_k']} "
            f"STAGES={sc['num_stages']} EPI={sc['store_bm_l1']}/{sc['store_bm_l2']} "
            f"EPI_STAGES={sc['num_epilogue_stages']} tau={fit['tau_task_us']:.4f}us "
            f"rho={fit['rho_row_us']:.5f}us/row floor={fit['floor_us']:.2f}us "
            f"rms={fit['rms_rel']*100:.2f}% n={len(pts)}")

    probe = dict((prev.get("probe") or {}) if merge_existing else {})
    probe.update(tool="tools/gemm_probe.py", mode="ep1_zero_comm",
                 E_probe=E_probe, rounds=rounds, iters=iters, seed=seed,
                 timing="cuda_graph_l2_flush_palindromic_median",
                 m_ladder_base=list(M_LADDER), m_cap=M_CAP,
                 cluster_n=CLUSTER_N,
                 timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    doc = dict(prev) if merge_existing else {}
    doc.update(schema=SCHEMA, hw_id=hw_id, H=H, I=I, precision=mma, kernel_base="v2",
               model=model, E=E, K=K, ep=ep, num_sms=hw.num_sms, cluster_size=2,
               l2_bytes=hw.l2_bytes, clusters=C, n1_tasks=n1, n2_tasks=n2,
               probe=probe, curves=curves)
    _write_atomic(out_path, doc)
    log(f"[{model}] wrote {out_path} ({len(curves)} configs, {time.time()-t0:.1f}s)")
    return doc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(ALL_MODELS))
    ap.add_argument("--ep", type=int, default=2, help="deployed EP whose local expert slice is probed")
    ap.add_argument("--out-dir", default=str(REPO / "weave_moe" / "mega" / "profiles"))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--port", type=int, default=29631)
    ap.add_argument("--refit-only", action="store_true",
                    help="re-emit documents from the measurement ledger; no GPU, no lease")
    ap.add_argument("--only-cfgs", default="",
                    help="comma-separated gemm_cfgs() names to measure (default: all)")
    ap.add_argument("--merge-existing", action="store_true",
                    help="preserve curves already present in an existing output document")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for model in models:
        if model not in ALL_MODELS:
            raise SystemExit(f"unknown model {model}")
    only = [x.strip() for x in args.only_cfgs.split(",") if x.strip()] or None
    if only is not None:
        known = {n for n, _ in gemm_cfgs()}
        unknown = sorted(set(only) - known)
        if unknown:
            raise SystemExit(f"unknown --only-cfgs names: {unknown}")
    if args.refit_only:
        for model in models:
            refit_shape(model, args.ep, out_dir, args.rounds, args.iters, args.seed)
        return 0
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{args.port}",
                            rank=0, world_size=1, device_id=torch.device("cuda", 0))
    for model in models:
        probe_shape(model, args.ep, out_dir, args.rounds, args.iters, args.seed,
                    only_cfgs=only, merge_existing=args.merge_existing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
