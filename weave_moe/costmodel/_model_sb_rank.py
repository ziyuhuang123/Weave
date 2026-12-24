from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import math
from ._model_hwparams import L2_BYTES, byte_widths
from ._model_sb_core import Curve, GemmBench, SbParams, SbVariant

def route_a_curve(bm: int, bn: int, dims: Dict[str, Any], p: SbParams,
                  stages: int = 4, epi_stages: int = 2,
                  max_rows: int = 1024, staging: str = "smem",
                  phase: int = 1) -> Curve:
    """Synthesize the per-block GEMM curve from P_peak + B_mem + Little's law.

    ``B_eff = min(B_mem, N_SM * STAGES * S_stage / L_HBM)`` is the bandwidth the
    stage pipeline can actually keep in flight; ``S_stage`` is the per-SM weight +
    activation bytes of one pipeline stage.  ``EPI_STAGES == 1`` serializes the
    epilogue after the mainloop, ``>= 2`` double-buffers (overlapped) it.

    ``phase`` 1 is the gate/up GEMM (N = 2I, 4HI flops/row, 2HI weight bytes),
    phase 2 the down GEMM (N = H, 2HI flops/row, HI weight bytes).
    """
    H = float(dims["H"]); I = float(dims["I"])
    b_w, b_a, b_o = byte_widths(dims.get("mma_type", p.precision))
    fmul = 6.0 if phase == 0 else (4.0 if phase == 1 else 2.0)
    wmul = 1.0 if phase == 0 else (2.0 / 3.0 if phase == 1 else 1.0 / 3.0)
    # one pipeline stage holds one BK x BN weight slab and one BK x BM act slab
    s_stage = float(bm) * 128.0 * b_a + 128.0 * float(bn) * b_w
    b_eff = min(p.b_mem, float(p.num_sms) * float(max(1, stages)) * s_stage
                / max(1e-6, p.l_hbm_us) * 1e-3)
    p_peak = max(1.0, p.p_peak)
    weight_us = 3.0 * H * I * b_w * wmul / (b_eff * 1e3)   # this phase's weights, once
    epi_per_block = 0.0
    if epi_stages <= 1:
        epi_per_block = float(bm) * (b_a * I + b_o * H) / (p.b_epi_eff * 1e3)
    pts: List[Tuple[float, float]] = [(0.0, 0.0)]
    ms = (1, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 240, 256, 384, 512, 768, 1024)
    flops_per_row = fmul * H * I
    for m in ms:
        if m > max_rows:
            break
        k = max(1, int(math.ceil(m / float(bm))))
        compute = k * bm * flops_per_row / (p_peak * 1e6)
        t = max(compute, weight_us) + k * epi_per_block
        pts.append((float(m), t))
    c = Curve(points=tuple(pts), bm=int(bm), bn=int(bn), bk=128, stages=int(stages),
              epi_m=bm, epi_stages=int(epi_stages), staging=staging,
              source="route_a",
              n_cols=(2 * int(I) + int(H) if phase == 0 else
                      (2 * int(I) if phase == 1 else int(H))))
    return c

def _rho_l2(n_act: float, dims: Dict[str, Any], p: SbParams) -> float:
    """Hardware L2 reload probability of the active expert weight working set."""
    b_w = byte_widths(dims.get("mma_type", p.precision))[0]
    c_l2 = L2_BYTES.get(p.family, 50 << 20)
    w_act = max(0.0, n_act) * 3.0 * float(dims["H"]) * float(dims["I"]) * b_w
    return float(p.rho0) * w_act / (w_act + max(1e-9, float(p.kappa_l2)) * c_l2)

def _phase_terms(curve: Curve, hist: Sequence[int], num_sms: float) -> Dict[str, float]:
    """Histogram -> the rho-linear phase time ``wall = (A + rho*B) * factor``.

    ``A`` is the per-block time sum at ``rho = 0`` (weights L2-resident across the
    expert's blocks), ``B`` the extra cold weight-stream time at ``rho = 1``, and
    ``factor`` the SM wave-quantization / column-tile fan-out of the whole grid.
    """
    bm = int(curve.bm)
    bn = int(curve.bn)
    n_cols = int(curve.n_cols)
    if n_cols <= 0:
        raise ValueError("curve.n_cols must be set to the phase N")
    nblk = max(1, int(math.ceil(n_cols / float(bn))))
    cold = curve.interp(bm)
    marg = max(0.0, curve.interp(2 * bm) - cold)
    delta = max(0.0, cold - marg)
    kg = 0
    a = 0.0
    b = 0.0
    for m in hist:
        mi = int(m)
        if mi <= 0:
            continue
        k = int(math.ceil(mi / float(bm)))
        kg += k
        # The measured curve is the *whole-expert* wall (its own partial-wave occupancy
        # and its own L2 reuse); the only cross-expert correction is the cold weight
        # stream the other experts' blocks evict, charged per extra row-block.
        a += curve.interp(mi)
        b += (k - 1) * delta
    if kg == 0:
        return dict(A=0.0, B=0.0, factor=0.0, blocks=0.0, tiles=0.0, nblk=float(nblk),
                    q_wave=1.0, base_factor=0.0)
    j = float(kg) * float(nblk)
    q = float(num_sms) * math.ceil(j / float(num_sms)) / j
    return dict(A=a, B=b, factor=1.0, blocks=float(kg), tiles=j,
                nblk=float(nblk), q_wave=q, base_factor=1.0)

def prepare_rank(variant: SbVariant, hist: Sequence[int], r_in: int, u_in: int,
                 dims: Dict[str, Any], p: SbParams, bench: Optional[GemmBench],
                 hw: Any) -> Dict[str, Any]:
    """Resolve every routing/hardware term of one rank once, for fast replay.

    The returned dict keeps the GEMM phase as the rho-linear pair ``(A, B)`` so a
    coefficient fit only re-evaluates a handful of floating-point operations per
    observed cell instead of walking the expert histogram again.
    """
    b_w, b_a, b_o = byte_widths(dims.get("mma_type", p.precision))
    H = float(dims["H"]); I = float(dims["I"])
    num_sms = float(hw.num_sms) if hw is not None else float(p.num_sms)
    n_act = float(sum(1 for m in hist if int(m) > 0))
    warps = int(variant.warps)
    n_c = float(variant.active_sms) if variant.active_sms > 0 else num_sms
    n_c = min(max(1.0, n_c), num_sms)
    # stage-1 curves: measured when available, Route A otherwise (never per-model fit)
    if bench is not None:
        k1, k2 = variant.curve_keys()
        c1 = bench.get(k1)
        c2 = None if variant.fused else bench.get(k2)
    else:
        c1 = c2 = None
    if variant.fused:
        if c1 is None:
            c1 = route_a_curve(variant.bm1, 256, dims, p, phase=0)
        nblk1 = max(1, int(math.ceil(2 * I / float(c1.bn))))
        nblk2 = max(1, int(math.ceil(H / float(c1.bn))))
        c1 = _with_ncols(c1, (nblk1 + nblk2) * int(c1.bn))
        t1 = _phase_terms(c1, hist, num_sms)
        t2 = dict(A=0.0, B=0.0, base_factor=0.0, blocks=0.0, tiles=0.0, q_wave=1.0)
        c2 = c1
    else:
        if c1 is None:
            c1 = route_a_curve(variant.bm1, 256, dims, p, phase=1)
        if c2 is None:
            c2 = route_a_curve(variant.bm2, 256, dims, p, phase=2)
        c1 = _with_ncols(c1, 2 * int(I))
        c2 = _with_ncols(c2, int(H))
        t1 = _phase_terms(c1, hist, num_sms)
        t2 = _phase_terms(c2, hist, num_sms)
    # spatial: dispatch bandwidth curves at N_c dispatch SMs, plus compute relief.
    q = 0
    try:
        row_bytes = int(round(H * b_a))
        q = hw.reg_pull_bytes(warps, row_bytes=row_bytes) if hw is not None else 0
    except Exception:
        q = 0
    try:
        b_in = min(hw.b_in(int(n_c), warps), n_c * warps * hw.b_w(q or 512)) if hw is not None else p.b_mem
        b_out = hw.b_out(int(n_c), warps) if hw is not None else p.b_mem
        b_head = (min(hw.b_in(int(num_sms), warps), num_sms * warps * hw.b_w(q or 512))
                  if variant.v_head > 0 else b_in) if hw is not None else p.b_mem
    except Exception:
        b_in = b_out = b_head = p.b_mem
    d_in = float(max(0, u_in))
    m_out = float(r_in if not variant.dedup else u_in)
    m_first = min(d_in, float(variant.v_head)) if variant.v_head > 0 else 0.0
    c_l2 = L2_BYTES.get(p.family, 50 << 20)
    w_act = max(0.0, n_act) * 3.0 * H * I * b_w
    hot = max((int(m) for m in hist if int(m) > 0), default=0)
    return dict(
        n_act=n_act, n_c=n_c, num_sms=num_sms, warps=warps,
        A1=t1["A"], B1=t1["B"], f1=t1["base_factor"], q1=t1["q_wave"], blocks1=t1["blocks"],
        A2=t2["A"], B2=t2["B"], f2=t2["base_factor"], q2=t2["q_wave"], blocks2=t2["blocks"],
        g1=(t1["blocks"] > 0), g2=(t2["blocks"] > 0),
        w_act=w_act, c_l2=float(c_l2),
        b_in=max(1.0, b_in), b_out=max(1.0, b_out), b_head=max(1.0, b_head),
        d_in=d_in, m_out=m_out, m_first=m_first, n_head_sms=num_sms if variant.v_head > 0 else n_c,
        hbm=(variant.staging == "hbm"),
        owner_comm=variant.owner_comm, dedup=variant.dedup,
        taskq=1.0 if "7-" in variant.wave_split else 0.0,
        hot=float(hot), bm2=float(variant.bm2), cold2=float(c2.interp(variant.bm2)),
        hb_a=H * b_a / 1e3, hb_o=H * b_o / 1e3,
        t_floor=0.0,
    )

def eval_prepared(t: Dict[str, Any], p: SbParams) -> Dict[str, Any]:
    """Replay one prepared rank with a coefficient set (the fit/score inner loop)."""
    n_act = t["n_act"]
    rho = float(p.rho0) * t["w_act"] / (t["w_act"] + max(1e-9, float(p.kappa_l2)) * t["c_l2"])
    a = float(p.alpha_wave)
    tg1 = (t["A1"] + rho * t["B1"]) * t["f1"] * (1.0 + a * (t["q1"] - 1.0)) if t["g1"] else 0.0
    tg2 = (t["A2"] + rho * t["B2"]) * t["f2"] * (1.0 + a * (t["q2"] - 1.0)) if t["g2"] else 0.0
    if t["taskq"] > 0 and p.taskq_gain != 0.0:
        tg2 = max(0.8 * tg2, tg2 - float(p.taskq_gain) * n_act)
    t_gemm = (tg1 + tg2) * max(1e-6, float(p.gemm_scale))
    phi = 1.0 - float(p.s_sm) * (1.0 - t["n_c"] / t["num_sms"])
    phi = max(0.2, min(1.0, phi))
    b_in = t["b_in"] * max(1e-3, float(p.b_in_eff))
    b_out = t["b_out"] * max(1e-3, float(p.b_out_eff))
    b_head = t["b_head"] * max(1e-3, float(p.b_in_eff))
    t_head = float(p.t0_us) + t["m_first"] * t["hb_a"] / b_head
    t_pull = max(0.0, t["d_in"] - t["m_first"]) * t["hb_a"] / b_in
    t_scat = t["m_out"] * t["hb_o"] / b_out
    if t["hbm"]:
        t_scat *= float(p.hbm_scat_mult)
    if t["owner_comm"]:
        comp_pipe = t_gemm * phi
        comm_pipe = t_pull + t_scat
    else:
        comp_pipe = t_gemm * phi + t_scat
        comm_pipe = t_pull
    t_mid = max(comp_pipe, comm_pipe) + float(p.c_cont) * min(comp_pipe, comm_pipe)
    t_str = float(p.c_str) * t["cold2"] if t["hot"] > t["bm2"] else 0.0
    return dict(predicted_us=t_head + t_mid + t_str, T_head=t_head, T_mid=t_mid,
                T_tail=t_str, T_gemm=t_gemm, T_gemm1=tg1, T_gemm2=tg2,
                T_pull=t_pull, T_scat=t_scat, T_comp=comp_pipe, T_comm=comm_pipe,
                rho_l2=rho, phi_sm=phi, n_c=t["n_c"], n_act=n_act,
                blocks=t["blocks1"] + t["blocks2"], t_straggler=t_str, warps=t["warps"])

def predict_rank(variant: SbVariant, hist: Sequence[int], r_in: int, u_in: int,
                 rows: int, s_local: int, dims: Dict[str, Any], p: SbParams,
                 bench: Optional[GemmBench], hw: Any) -> Dict[str, Any]:
    """One rank's predicted latency decomposition (us).  Pure Python, no torch."""
    return eval_prepared(prepare_rank(variant, hist, r_in, u_in, dims, p, bench, hw), p)

def _with_ncols(curve: Curve, n_cols: int) -> Curve:
    """Copy a curve with the phase N attached (the dataclass stays frozen)."""
    if int(curve.n_cols) == int(n_cols):
        return curve
    from dataclasses import replace
    return replace(curve, n_cols=int(n_cols))

def predict_cell(variant: SbVariant, ranks: Sequence[Dict[str, Any]], s_global: int,
                 world: int, dims: Dict[str, Any], p: SbParams,
                 bench: Optional[GemmBench], hw: Any) -> Dict[str, Any]:
    """Whole-op time = max over ranks (the synchronized kernel waits for the slowest)."""
    s_local = int(round(float(s_global) / max(1, int(world))))
    terms = []
    for r in ranks:
        terms.append(predict_rank(variant, r["hist"], int(r["r_in"]), int(r["u_in"]),
                                  int(r["rows"]), s_local, dims, p, bench, hw))
    worst = max(terms, key=lambda t: t["predicted_us"]) if terms else {"predicted_us": 0.0}
    out = dict(worst)
    out["rank_terms"] = terms
    out["s_local"] = s_local
    return out
