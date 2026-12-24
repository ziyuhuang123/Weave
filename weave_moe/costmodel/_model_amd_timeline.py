from __future__ import annotations

import sys
from typing import Any, Dict, Sequence
from ._model_amd_eval import (
    _ceil_div, _curve_tile_times, _effective_comm_bw, _gemm_cfg_key, _gemm_ctas, _gemm_width,
    _nearest_curve, _scatter_sms, _scatter_warps, _v_head, load_curve_pool
)
from ._model_hwparams import (
    HwParams, _active_sms, _comm_warps, _cu_split, _reg_pull_bytes, _scatter_owner, byte_widths
)
from ._model_op_formula import _kt
from ._model_profiles import HwProfile, Variant, _fsum

def _resolve_gemm(v: Variant, dims: Dict[str, Any], hp: HwParams, hw: HwProfile):
    """Tile-time structure for a variant: (adaptive, fixed(tf1,te1,tf2,te2), ad_lut).

    ad_lut = (af1[5], ae1[5], af2[5], ae2[5]) for adaptive variants.  Scheme B measured
    curve when available for (H, I); else Route A nearest-curve HI-ratio scaling; else the
    single P_peak first-principles roofline.  Identical in pack_hw_table and predict_rank_terms.
    """
    H = int(dims["H"]); I = int(dims["I"])
    adaptive = bool(getattr(v, "adaptive_plan", False))
    bm1 = int(v.block_m); bm2 = int(v.bm2())
    _model_mod = sys.modules.get(f"{__package__}.model")
    _curve_loader = getattr(_model_mod, "load_curve_pool", load_curve_pool)
    pool = _curve_loader(hp.hw_id, hp.precision)
    curve = pool.get((H, I))
    scale = 1.0
    if curve is None:
        curve, scale = _nearest_curve(pool, H, I)
    key = _gemm_cfg_key(v)
    if curve is None:
        curve = {"curves": {}}
        scale = 1.0
    else:
        # Deterministic fallback if a synthetic/custom curve pool provides only a
        # split-specific 8-wave entry (e.g. auto+w0-8) without the canonical key.
        curves_map = curve.get("curves") or {}
        if key not in curves_map:
            split = str(v.env.get("WEAVE_CU_WAVE_SPLIT",
                                  v.env.get("WEAVE_WARP_SPLIT", "auto")) or "auto")
            if split in ("0-8", "8-0") and f"{key}+w{split}" in curves_map:
                key = f"{key}+w{split}"
    b_hbm = float(getattr(hw, "b_hbm_gbps", 0.0) or hp.b_mem)
    if adaptive:
        s1 = _curve_tile_times(curve, key, "g1", True, bm1, H, I, hp, scale, b_hbm)
        s2 = _curve_tile_times(curve, key, "g2", True, bm2, H, I, hp, scale, b_hbm)
        af1 = [p[0] for p in s1]; ae1 = [p[1] for p in s1]
        af2 = [p[0] for p in s2]; ae2 = [p[1] for p in s2]
        return True, (0.0, 0.0, 0.0, 0.0), (af1, ae1, af2, ae2)
    tf1, te1 = _curve_tile_times(curve, key, "g1", False, bm1, H, I, hp, scale, b_hbm)
    tf2, te2 = _curve_tile_times(curve, key, "g2", False, bm2, H, I, hp, scale, b_hbm)
    return False, (tf1, te1, tf2, te2), None

def _hot_plan(hot: int, adaptive: bool, mode_full: bool):
    """Hottest-expert tile plan mirror: (k_hot, largest_tier_index).  Integer, deterministic."""
    if hot <= 0:
        return 0, -1
    q = (hot + 15) // 16
    if adaptive:
        if mode_full:
            base, rem = q // 16, q % 16
            n256 = base + (1 if rem >= 12 else 0)
            n128 = 1 if 6 <= rem <= 11 else 0
            n64 = 1 if rem in (3, 4, 5, 11) else 0
            n32 = 1 if rem in (2, 10) else 0
            n16 = 1 if rem in (1, 5, 9) else 0
        else:
            base, rem = q // 4, q % 4
            n64 = base + (1 if rem == 3 else 0)
            n32 = 1 if rem == 2 else 0
            n16 = 1 if rem == 1 else 0
            n256 = n128 = 0
        k = n256 + n128 + n64 + n32 + n16
        if n256 > 0: return k, 4
        if n128 > 0: return k, 3
        if n64 > 0: return k, 2
        if n32 > 0: return k, 1
        return k, 0
    return 0, -1  # fixed BM handled by caller (ceil(hot/bm))

def _effective_head_rows(family: str, head_rows_cfg: float, num_sms: int, v_head: int) -> float:
    """Active head-row cap for `_rank_total` (shared by runtime & fitter).

    On CDNA3 EP8 (`weave_comm_4wave.hpp:300-303`), default `WEAVE_V_HEAD=0` uses
    `kBatch=64` while `0 < WEAVE_V_HEAD < 64` shrinks `kBatch` proportionally
    (cutting small-batch head latency at the cost of lower SIMD utilization at
    large S).  When `head_rows_cfg <= 0` or on non-CDNA3 families, preserve the
    existing `v_head > 0` semantics unchanged.
    """
    if family == "cdna3" and head_rows_cfg > 0.0:
        kbatch = float(v_head) if (0 < v_head < 64) else 64.0
        return float(head_rows_cfg) * (kbatch / 64.0)
    return (float(head_rows_cfg) if head_rows_cfg > 0.0 else float(v_head * num_sms)) if v_head > 0 else 0.0

def _variant_constants(v: Variant, dims: Dict[str, Any], hp: HwParams, hw: HwProfile) -> Dict[str, Any]:
    """Every routing-independent constant of the unified 4-step timeline (pack + reference)."""
    H = int(dims["H"]); I = int(dims["I"])
    b_w, b_a, b_o = byte_widths(dims.get("mma_type", hp.precision))
    b_mem_us = hp.b_mem * 1e3
    bm1 = int(v.block_m); bm2 = int(v.bm2())
    adaptive, fixed, ad_lut = _resolve_gemm(v, dims, hp, hw)
    warps = _comm_warps(v)
    d_sms = _active_sms(v, hw, warps)
    split = _cu_split(v, hp.family)
    v_head = _v_head(v)
    q = _reg_pull_bytes(v, hw, warps, H, b_a)
    s_sms = _scatter_sms(v, hw, d_sms)
    s_warps = _scatter_warps(v, hw, warps)
    in_mult = hp.in_eff(warps) * hp.cu_in_for(split) * hp.v_head_eff(v_head)
    out_mult = hp.out_eff(s_warps) * hp.cu_out_for(split)
    b_in, b_in_head, b_out = _effective_comm_bw(
        hw, d_sms, s_sms, warps, s_warps, v_head,
        in_mult, out_mult, hp.warp_in_eff, hp.fab_in_eff,
    )
    psi = (H * b_a) / (b_in * 1e3) if b_in > 0 else 0.0
    if hp.family == "cdna3" and hp.head_rows > 0.0:
        psi_head = psi
    else:
        psi_head = (H * b_a) / (b_in_head * 1e3) if b_in_head > 0 else 0.0
    scat_row = (H * b_o) / (b_out * 1e3) if b_out > 0 else 0.0
    epi_row = 0.0 if hp.epi_hidden else (b_a * I + b_o * H) / (hp.b_epi * 1e3)
    n_blk1 = float(I // 128)
    n_blk2 = float(H // _gemm_width(v))
    C = _gemm_ctas(v, hw, split)
    phi_sm = 1.0 - hp.s_sm * (1.0 - d_sms / float(hw.num_sms))
    factor = phi_sm * hp.cu_comp_for(split) * hp._eff_for(hp.tc_dw_eff, warps)
    if hp.family == "hopper" and not v.env:
        factor = factor * hp.default_comp_factor
    owner = _scatter_owner(v, hp.family)
    hoff = hp.t_hoff if owner != "epi" else 0.0
    t_wp = (3.0 * H * I * b_w) / b_mem_us
    act_row = (b_a * (H + I)) / b_mem_us
    e_conc_cap = max(1.0, C / max(1.0, 0.5 * (n_blk1 + n_blk2)))
    kappa_norm = hp.kappa_l2 * hp.l2_capacity() / (3.0 * H * I * b_w)
    head_rows = _effective_head_rows(hp.family, hp.head_rows, hw.num_sms, v_head)
    b_comb_us = (hp.b_combine if hp.b_combine > 0 else hp.b_mem) * 1e3
    combine_row = (H * b_o) / b_comb_us
    return dict(adaptive=adaptive, fixed=fixed, ad_lut=ad_lut, bm1=bm1, bm2=bm2,
                t_wp=t_wp, act_row=act_row, e_conc_cap=e_conc_cap,
                N1=n_blk1, N2=n_blk2, C=C, rho0=hp.rho_0, kappa_norm=kappa_norm,
                alpha=hp.alpha_wave, c_cont=hp.c_cont, gamma_epi=hp.gamma_epi,
                cold_exp_w=hp.cold_exp_w, psi=psi, psi_head=psi_head, scat_row=scat_row,
                epi_row=epi_row, factor=factor, hoff=hoff, owner=owner, t0=hp.t0,
                head_rows=head_rows, t_tail=hp.t_tail, combine_row=combine_row,
                b_in=b_in, b_out=b_out, d_sms=d_sms, s_sms=s_sms, warps=warps,
                s_warps=s_warps, split=split, v_head=v_head, reg_pull=q)

def _rank_total(c: Dict[str, Any], n_act: float, rows: float, K1: float, K2: float,
                tiers: Sequence[float], firsts: Sequence[float], hot: float,
                u_in: float, mean_rows: float, r_in: float) -> float:
    """Strictly unified 4-step per-rank timeline arithmetic (us), identical to B300 & H20.

    BOTH the pure-Python reference and the packed Python selector call this; the C++
    routing_sb_amd.hpp::sb_rank_total mirrors it operation for operation.
    FP order here IS the parity contract -- do not reorder.
    """
    adaptive = c["adaptive"]
    N1 = c["N1"]; N2 = c["N2"]; C = c["C"]
    alpha = c["alpha"]
    cold_w = c["cold_exp_w"]
    # Step 1: T_hot from real single-card measured tile curves (5-tier adaptive or fixed BM)
    if adaptive:
        af1, ae1, af2, ae2 = c["ad_lut"]
        w_hot = 0.0; w_cold = 0.0; K = 0.0
        for t in range(5):
            nt = tiers[t]; ft = firsts[t]
            d1 = af1[t] - ae1[t]
            if d1 < 0.0: d1 = 0.0
            d2 = af2[t] - ae2[t]
            if d2 < 0.0: d2 = 0.0
            w_hot += nt * (ae1[t] * N1 + ae2[t] * N2)
            w_cold += ft * (d1 * N1 + d2 * N2)
            K += nt
    else:
        tf1, te1, tf2, te2 = c["fixed"]
        d1 = tf1 - te1
        if d1 < 0.0: d1 = 0.0
        d2 = tf2 - te2
        if d2 < 0.0: d2 = 0.0
        w_hot = K1 * te1 * N1 + K2 * te2 * N2
        w_cold = n_act * (d1 * N1 + d2 * N2)
        K = (2.0 * K1 + K2) / 3.0
    J = K * (N1 + N2)
    if J > 0.0:
        w_waves = J / C
        q_wave = _ceil_div(J, C) / w_waves
        f_wave = 1.0 + alpha * (q_wave - 1.0)
    else:
        f_wave = 1.0
    t_hot = ((w_hot + cold_w * w_cold) / C) * f_wave
    # Step 2: Unified combined T_GEMM = max((T_hot + T_reload) * factor, T_mem)
    e_conc = n_act if n_act < c["e_conc_cap"] else c["e_conc_cap"]
    if e_conc > 0.0:
        p_miss = c["rho0"] * e_conc / (e_conc + c["kappa_norm"])
    else:
        p_miss = 0.0
    ex = K - n_act
    if ex < 0.0: ex = 0.0
    t_reload = ex * p_miss * c["t_wp"]
    t_mem = (n_act + ex * p_miss) * c["t_wp"] + rows * c["act_row"]
    t_comp_gemm = (t_hot + t_reload) * c["factor"]
    t_gemm = t_comp_gemm if t_comp_gemm >= t_mem else t_mem
    # Step 3 & 4: Head + Mid (epilogue_only vs comm_only) + Tail
    g_tot = t_gemm + c["epi_row"] * rows
    t_scat = c["scat_row"] * r_in
    head_cap = c["head_rows"]
    M_first = u_in if u_in < head_cap else head_cap
    head = c["t0"] + M_first * c["psi_head"]
    rem = u_in - M_first
    if rem < 0.0: rem = 0.0
    comm = rem * c["psi"]
    if c["owner"] == "epi":
        # Epilogue-owned schedule overlaps GEMM with scatter on the epilogue engine.
        gmx = g_tot if g_tot >= t_scat else t_scat
        gmn = g_tot if g_tot < t_scat else t_scat
        comp = gmx + c["gamma_epi"] * gmn
    else:
        # Comm-owned schedule pays the hoff hand-off and folds scatter into comm traffic.
        comp = g_tot + c["hoff"]
        comm = comm + t_scat
    # Middle stage: linear overlap max(comp, comm) + c_cont * min(comp, comm) (no p-norm).
    mx = comp if comp >= comm else comm
    mn = comp if comp < comm else comm
    mid = mx + c["c_cont"] * mn
    # Step 4: combine rows through the tail path and finish with the fixed barrier tail.
    tail = rows * c["combine_row"] + c["t_tail"]
    return head + mid + tail

def _feat_routing(f: Dict[str, Any], v: Variant, mean_rows: float):
    """Extract the integer routing quantities _rank_total needs from a feature dict."""
    n_act = float(f["experts"]); rows = float(f["rows"])
    u_in = float(f.get("u_in", 0)); hot = float(f.get("hot_rows", 0))
    r_in = float(f.get("r_in", 0))
    adaptive = bool(getattr(v, "adaptive_plan", False))
    tiers = f.get("tiers")
    firsts = f.get("firsts")
    if tiers is None or firsts is None:
        # Feature dicts without a decomposed plan (synthetic calibration points): derive a
        # deterministic single-expert-equivalent plan from rows/experts so the reference stays
        # self-consistent.  The runtime always supplies real tier counts via reduce_routing_vec.
        tiers = [0.0] * 5; firsts = [0.0] * 5
        if adaptive:
            pt = float(f.get("plan_tiles", 0))
            tiers[4] = pt; firsts[4] = n_act
    tiers = [float(x) for x in tiers]; firsts = [float(x) for x in firsts]
    if adaptive:
        K1 = K2 = float(f.get("plan_tiles", _fsum(tiers)))
    else:
        K1 = float(_kt(f, int(v.block_m))); K2 = float(_kt(f, int(v.bm2())))
    return n_act, rows, K1, K2, tiers, firsts, hot, u_in, mean_rows, r_in

def _amd_predict_rank_terms(v: Variant, f: Dict[str, Any], dims: Dict[str, Any],
                            hp: HwParams, hw: HwProfile) -> Dict[str, Any]:
    c = _variant_constants(v, dims, hp, hw)
    mean_rows = float(f.get("mean_rows", f["rows"]))
    n_act, rows, K1, K2, tiers, firsts, hot, u_in, _mr, r_in = _feat_routing(f, v, mean_rows)
    # ``total`` comes from the canonical 4-step evaluator; the breakdown below duplicates
    # only step 1/2 arithmetic so explain/parity fields keep the exact same FP order.
    total = _rank_total(c, n_act, rows, K1, K2, tiers, firsts, hot, u_in, mean_rows, r_in)
    adaptive = c["adaptive"]
    N1 = c["N1"]; N2 = c["N2"]; C = c["C"]; alpha = c["alpha"]; cold_w = c["cold_exp_w"]
    if adaptive:
        af1, ae1, af2, ae2 = c["ad_lut"]
        w_hot = 0.0; w_cold = 0.0; K = 0.0
        for t in range(5):
            nt = tiers[t]; ft = firsts[t]
            d1 = af1[t] - ae1[t]
            if d1 < 0.0: d1 = 0.0
            d2 = af2[t] - ae2[t]
            if d2 < 0.0: d2 = 0.0
            w_hot += nt * (ae1[t] * N1 + ae2[t] * N2)
            w_cold += ft * (d1 * N1 + d2 * N2)
            K += nt
    else:
        tf1, te1, tf2, te2 = c["fixed"]
        d1 = tf1 - te1
        if d1 < 0.0: d1 = 0.0
        d2 = tf2 - te2
        if d2 < 0.0: d2 = 0.0
        w_hot = K1 * te1 * N1 + K2 * te2 * N2
        w_cold = n_act * (d1 * N1 + d2 * N2)
        K = (2.0 * K1 + K2) / 3.0
    J = K * (N1 + N2)
    if J > 0.0:
        w_waves = J / C
        q_wave = _ceil_div(J, C) / w_waves
        f_wave = 1.0 + alpha * (q_wave - 1.0)
    else:
        q_wave = 1.0
        f_wave = 1.0
    t_hot = ((w_hot + cold_w * w_cold) / C) * f_wave
    e_conc = n_act if n_act < c["e_conc_cap"] else c["e_conc_cap"]
    if e_conc > 0.0:
        p_miss = c["rho0"] * e_conc / (e_conc + c["kappa_norm"])
    else:
        p_miss = 0.0
    ex = K - n_act
    if ex < 0.0: ex = 0.0
    t_reload = ex * p_miss * c["t_wp"]
    t_mem = (n_act + ex * p_miss) * c["t_wp"] + rows * c["act_row"]
    t_comp_gemm = (t_hot + t_reload) * c["factor"]
    t_gemm = t_comp_gemm if t_comp_gemm >= t_mem else t_mem
    g_tot = t_gemm + c["epi_row"] * rows
    t_scat = c["scat_row"] * r_in
    head_cap = c["head_rows"]
    M_first = u_in if u_in < head_cap else head_cap
    head = c["t0"] + M_first * c["psi_head"]
    rem = u_in - M_first
    if rem < 0.0: rem = 0.0
    t_pull = rem * c["psi"]
    comm = t_pull
    if c["owner"] == "epi":
        gmx = g_tot if g_tot >= t_scat else t_scat
        gmn = g_tot if g_tot < t_scat else t_scat
        comp = gmx + c["gamma_epi"] * gmn
    else:
        comp = g_tot + c["hoff"]
        comm = comm + t_scat
    mx = comp if comp >= comm else comm
    mn = comp if comp < comm else comm
    mid = mx + c["c_cont"] * mn
    tail = rows * c["combine_row"] + c["t_tail"]
    t_act = rows * c["act_row"]
    t_wpass = n_act * c["t_wp"]
    t_epi = c["epi_row"] * rows
    return {
        "T_mma_tc": t_hot,
        "T_mma_mem": t_wpass + t_act,
        "T_mma": t_gemm,
        "T_wpass": t_wpass,
        "T_act": t_act,
        "T_store": t_reload,
        "T_reload": t_reload,
        "T_hot": t_hot,
        "T_epi": t_epi,
        "T_scat": t_scat,
        "T_pull": t_pull,
        "T_hoff": c["hoff"],
        "T_comp": comp,
        "T_comm": comm,
        "T0": c["t0"],
        "T_head": head,
        "T_mid": mid,
        "T_tail": tail,
        "Q_wave": q_wave,
        "f_wave": f_wave,
        "rho_L2": p_miss,
        "tau_us": (t_hot / K if K > 0.0 else 0.0),
        "tau_source": "cdna3_scheme_b_measured",
        "block_m_eff": int(v.block_m),
        "predicted_us": total,
        "bottleneck": "compute_bound",
        "rank_rows": rows,
        "rank_experts": n_act,
        "rank_tiles": K,
        "r_in": float(f.get("r_in", 0)),
        "u_in": u_in,
        "hot_rows": hot,
        "b_in_gbs": c["b_in"],
        "b_out_gbs": c["b_out"],
        "reg_pull_bytes": c["reg_pull"],
        "dispatch_active_sms": c["d_sms"],
        "dispatch_warps": c["warps"],
        "p_peak_tflops": hp.p_peak,
    }
