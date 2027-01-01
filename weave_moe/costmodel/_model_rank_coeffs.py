from __future__ import annotations

from typing import Any, Dict, List, Sequence
import math
from .tiles import (HW_AD_LUT_HI, HW_AD_LUT_LO, select_tile_kind)
from ._model_amd_timeline import _amd_predict_rank_terms
from ._model_hw_curve import _curve_for, _tau_us, gemm_cfg_for
from ._model_hwparams import (
    HwParams, _active_sms, _cfg_bm_bk, _comm_warps, _effective_dedup, _lookup_mono_out,
    _monotonic_hw_bw, _reg_pull_bytes, _route_a_single_tile_lut, _scatter_owner, byte_widths
)
from ._model_op_formula import _kt
from ._model_profiles import HwProfile, Variant

_EVAL_RANK_TIMELINE: Any = None

def rank_coeffs(v: Variant, dims: Dict[str, Any], hp: HwParams,
                hw: HwProfile) -> Dict[str, Any]:
    """Every routing-independent coefficient of the three-stage timeline, computed once.

    Shared by ``predict_rank_terms`` (cold explanation path) and ``pack_hw_table`` (the
    runtime table), so the two cannot drift.  ``tau`` is the Scheme B measured per-task-wave
    GEMM time of this exact compiled config, or the Route A first-principles value when this
    ``(H, I)`` has no probe file.  ``adtab`` carries the per-BM measured curve for the
    candidates whose tile height is chosen per routing (adaptive plan / host heuristic).
    """
    from . import gemmcurve as gc
    H = int(dims["H"]); I = int(dims["I"])
    E = int(dims["E"]); W = int(dims.get("ep", 1))
    b_w, b_a, b_o = byte_widths(dims.get("mma_type", hp.precision))
    bm1 = int(v.block_m); bm2 = int(v.bm2())
    warps = _comm_warps(v, dims, hp)
    adaptive = bool(getattr(v, "adaptive_plan", False))
    unified_tile = bool(hp.unified_tile)
    sym_epi = bool(hp.sym_epi_overlap)
    is_h_split = (hp.family == "hopper") and unified_tile and ((not v.env) or v.name in ("compiled_default", "h_split"))
    if is_h_split:
        bm1 = 64; bm2 = 64
    # The empty-env compiled default follows the host's shape-adaptive BLOCK_M, so its tile
    # height (and therefore its measured tau) is a function of the routing, not a constant.
    hostbm = (not v.env) and not adaptive and not is_h_split and (
        str(dims.get("kernel_base", "v1")) == "v2" or (unified_tile and hp.family == "blackwell")
    )
    split = (bm2 != bm1) and not adaptive and not hostbm
    curve = _curve_for(dims, hp, hw)
    if unified_tile and hp.family == "hopper":
        bn1 = 128 if bm1 >= 128 else 256
        bn2 = 128 if bm2 >= 128 else 256
        n1 = max(1, (2 * I + bn1 - 1) // bn1)
        n2 = max(1, (H + bn2 - 1) // bn2)
    else:
        bn1 = 256; bn2 = 256
        n1, n2 = gc.task_counts(H, I)
    C = hp.clusters()
    b_mem_us = hp.b_mem * 1e3
    wbytes = 3.0 * H * I * b_w
    eff = hp._eff_for(hp.tc_dw_eff, warps)
    # Blackwell sym_epi evaluates T_gemm = max((T_hot + T_cold + T_reload)*phi, T_wpass + T_reload + T_act).
    # Apply tc_dw_eff to HBM weight/activation streaming terms so dispatch-warp contention prices
    # memory-bound shapes too (H20, MI308X, B200, and B300 v1/fp4/bf16 remain 0-bit unchanged;
    # compute-side reload double-scaling verified <=0.02 pp median regret across 373 cells).
    mem_eff = eff if (sym_epi and hp.family == "blackwell") else 1.0
    wpass_us = (wbytes / b_mem_us) * mem_eff
    act_per_row = ((b_a * (H + I)) / b_mem_us) * mem_eff
    d_sms = _active_sms(v, hw, warps)
    s_sms_raw = int(v.env.get("WEAVE_SCATTER_ACTIVE_SMS", "0") or 0)
    s_sms = min(s_sms_raw, hw.num_sms) if s_sms_raw > 0 else d_sms
    q = _reg_pull_bytes(v, hw, warps, H, b_a)
    vhead = int(v.env.get("WEAVE_V_HEAD", "0") or 0)
    n_head = hw.num_sms if vhead > 0 else d_sms
    if hp.monotonic_bw:
        b_warp_lin, b_fab_in, b_out_mono = _monotonic_hw_bw(hw)
        rp_env = int(v.env.get("WEAVE_REG_PULL_BYTES", "0") or 0)
        bw_q = hw.b_w(rp_env) if (rp_env > 0 and hw.b_w_gbps) else b_warp_lin
        prec_s = str(dims.get("mma_type", hp.precision)).strip().lower()
        smem_f = hp.smem_pull_eff if (hp.family == "blackwell" and rp_env == 0 and prec_s == "fp8xfp4") else 1.0
        b_in = max(1.0, min(float(d_sms * warps) * bw_q * hp.warp_in_eff * smem_f,
                            b_fab_in * hp.fab_in_eff))
        b_in_head = max(b_in, min(float(n_head * warps) * bw_q * hp.warp_in_eff * smem_f,
                                  b_fab_in * hp.fab_in_eff)) if vhead > 0 else b_in
        b_out = max(1.0, _lookup_mono_out(b_out_mono, s_sms, warps) * hp.out_eff(warps))
    else:
        b_in = min(hw.b_in(d_sms, warps), d_sms * warps * hw.b_w(q)) * hp.in_eff(warps)
        b_out = hw.b_out(d_sms, warps) * hp.out_eff(warps)
        b_in_head = (min(hw.b_in(n_head, warps), n_head * warps * hw.b_w(q))
                     * hp.in_eff(warps)) if vhead > 0 else b_in
    if vhead > 0:
        m_first_cap = float(vhead * hw.num_sms)
    elif hp.head_bytes > 0.0:
        if not math.isfinite(hp.head_bytes):
            raise ValueError(f"head_bytes must be finite, got {hp.head_bytes!r}")
        if H <= 0 or b_a <= 0.0:
            raise ValueError(f"head_bytes requires positive H and b_a, got H={H} b_a={b_a}")
        m_first_cap = float(hp.head_bytes) / (float(H) * b_a)
    else:
        m_first_cap = float(hp.head_rows)
    epi_per_row = 0.0 if hp.epi_hidden else (b_a * I + b_o * H) / (hp.b_epi * 1e3)
    b_comb = hp.b_combine if hp.b_combine > 0 else hp.b_mem
    owner_comm = 1.0 if _scatter_owner(v, hp.family, unified=unified_tile) != "epi" else 0.0
    dedup = _effective_dedup(v, dims, hp)
    # Per-variant measured tile-time LUT.
    # Unified V5 (unified_tile=True): 256-entry single-tile LUT indexed by valid rows 1..BM
    # (no m>256 clamp); split bm1!=bm2 packs 2 slots (slot 0 = L1, slot 1 = L2).
    adtab: List[float] = []
    sources: List[str] = []
    cold_exp_us = 0.0
    hostbm_cold = False
    if unified_tile and split:
        base_name = v.name.split("+")[0]
        st1 = curve.single_tile_lut_by_name(base_name, bm1) if hp.family == "hopper" else None
        st2 = curve.single_tile_lut_by_name(base_name, bm2) if hp.family == "hopper" else None
        if st1 is not None and st2 is not None:
            lut1, dc1 = st1
            lut2, _ = st2
            adtab.extend(lut1)
            adtab.extend(lut2)
            sources.append("scheme_b_measured")
            if hp.cold_exp_w > 0.0 and dc1 > 0.0:
                cold_exp_us = float(hp.cold_exp_w) * dc1 * float(n1 + n2) / float(C)
        else:
            _, bk1 = _cfg_bm_bk(v.env, "WEAVE_GEMM1_CONFIG", bm1)
            _, bk2 = _cfg_bm_bk(v.env, "WEAVE_GEMM2_CONFIG", bm2)
            epi_s1 = 1 if (hp.family == "blackwell" and bm1 >= 256) else 2
            epi_s2 = 1 if (hp.family == "blackwell" and bm2 >= 256) else 2
            lut1 = _route_a_single_tile_lut(bm1, bn1, bk1, epi_s1, H, C, b_o, hp, hp.family)
            lut2 = _route_a_single_tile_lut(bm2, bn2, bk2, epi_s2, I, C, b_o, hp, hp.family)
            adtab.extend(lut1)
            adtab.extend(lut2)
            sources.append("route_a_first_principles")
        ad_slots = 2
    elif unified_tile:
        heights = (range(HW_AD_LUT_LO, HW_AD_LUT_HI + 1) if (adaptive or hostbm) else (bm1,))
        cold_per_slot: List[float] = []
        base_name = "h_split" if is_h_split else v.name.split("+")[0]
        for bm_eff in heights:
            st_res = None
            if hp.family == "hopper" and not (adaptive or hostbm):
                st_res = curve.single_tile_lut_by_name(base_name, bm_eff)
            if st_res is None:
                cfg = gemm_cfg_for(v, bm_eff)
                if "asym" in v.name and bm_eff == 240:
                    cfg["EPI_M"] = 24
                st_res = curve.single_tile_lut(cfg)
            if st_res is None and hostbm:
                st_res = curve.fixed_bm_single_tile_lut(bm_eff)
            if st_res is not None:
                lut, dc = st_res
                src = "scheme_b_measured"
                c_slot = (float(hp.cold_exp_w) * dc * float(n1 + n2) / float(C)
                          if (hp.cold_exp_w > 0.0 and dc > 0.0) else 0.0)
            elif hp.t_atom_us > 0.0:
                _, bk = _cfg_bm_bk(v.env, "WEAVE_GEMM1_CONFIG", bm_eff)
                epi_s = 1 if (hp.family == "blackwell" and bm_eff >= 256) else 2
                l1 = _route_a_single_tile_lut(bm_eff, bn1, bk, epi_s, H, C, b_o, hp, hp.family)
                l2 = _route_a_single_tile_lut(bm_eff, bn2, bk, epi_s, I, C, b_o, hp, hp.family)
                n12 = float(max(1, n1 + n2))
                lut = [(n1 * l1[k] + n2 * l2[k]) / n12 for k in range(256)]
                src = "route_a_first_principles"
                c_slot = 0.0
            else:
                t_b, src = _tau_us(v, bm_eff, dims, hp, hw, curve)
                lut = [t_b / eff] * 256
                c_slot = 0.0
            adtab.extend(lut)
            cold_per_slot.append(c_slot)
            sources.append(src)
        ad_slots = HW_AD_LUT_HI - HW_AD_LUT_LO + 1 if (adaptive or hostbm) else 1
        if hostbm and len(cold_per_slot) == ad_slots:
            # Per-height cold_exp_us table appended right after ad_slots*256 tile entries
            # so hostbm (compiled_default) prices cold-start at its resolved bm_eff (16..240)
            # instead of averaging BM64..BM240 into one scalar.
            adtab.extend(cold_per_slot)
            hostbm_cold = True
            idx_bm = max(0, min(len(cold_per_slot) - 1, bm1 - HW_AD_LUT_LO))
            cold_exp_us = cold_per_slot[idx_bm]
        elif cold_per_slot:
            cold_exp_us = cold_per_slot[0]
    else:
        heights = (range(HW_AD_LUT_LO, HW_AD_LUT_HI + 1) if (adaptive or hostbm) else (bm1,))
        for bm_eff in heights:
            lut = curve.tau_lut(gemm_cfg_for(v, bm_eff))
            if lut is None and hostbm:
                lut = curve.fixed_bm_tau_lut(bm_eff)
            if lut is None and hostbm:
                ht = curve.host_bm_tau(bm_eff)
                if ht is not None:
                    lut = [ht] * 256
            if lut is None:
                t_b, src = _tau_us(v, bm_eff, dims, hp, hw, curve)
                lut = [t_b / eff] * 256      # Route A: the UMMA atom is fixed, so fill-independent
            else:
                src = "scheme_b_measured"
            adtab.extend(t * eff for t in lut)
            sources.append(src)
        ad_slots = HW_AD_LUT_HI - HW_AD_LUT_LO + 1 if (adaptive or hostbm) else 1
    tau, source = adtab[0], sources[0]
    phi_val = 1.0 - hp.s_sm * (1.0 - d_sms / hw.num_sms)
    if unified_tile:
        phi_val = phi_val * eff
        if is_h_split:
            phi_val = phi_val * hp.split_comp_mult
    rd_econc_cap = max(1.0, float(C) / max(1.0, 0.5 * float(n1 + n2))) if hp.rd_concurrent else 0.0
    t_head_fixed = hp.t0
    if is_h_split:
        t_head_fixed += hp.t_split_us
    elif hp.family == "hopper" and unified_tile and not split:
        t_head_fixed += hp.t_fused_us
    # The two-layer mixed-BM path has its own dispatch prologue. Do not
    # charge that setup to the equal-tile or compiled-default kernels.
    if hp.family == "hopper" and unified_tile and split and hp.split_dispatch_setup_us:
        key = f"w{warps}" + ("_dedup" if dedup else "")
        t_head_fixed += hp.split_dispatch_setup_us.get(key, 0.0)
        if hp.split_start_weight_passes > 0.0 and hp.t_fused_us > 0.0:
            # Bound the empirical start cost by the two fused prologue steps.
            t_head_fixed += min(wpass_us * hp.split_start_weight_passes,
                                2.0 * hp.t_fused_us)
    return dict(
        tau=tau, alpha_wave=hp.alpha_wave, wpass_us=wpass_us, rho0=hp.rho0,
        kappa_l2_bytes=hp.kappa_l2 * hp.l2_capacity(hw),
        act_per_row=act_per_row,
        phi=phi_val,
        epi_per_row=epi_per_row,
        scat_per_row=(H * b_o) / (b_out * 1e3) if b_out > 0 else 0.0,
        pull_per_row=(H * b_a) / (b_in * 1e3) if b_in > 0 else 0.0,
        head_per_row=(H * b_a) / (b_in_head * 1e3) if b_in_head > 0 else 0.0,
        t_head_fixed=t_head_fixed, hoff=hp.t_hoff if owner_comm > 0 else 0.0,
        c_cont=hp.c_cont, tail_per_row=(H * b_o) / (b_comb * 1e3),
        tail_hot=hp.hot_straggler, m_first_cap=m_first_cap,
        owner_comm=owner_comm, dedup=dedup, wbytes=wbytes,
        epr=float(E // max(1, W)),
        gamma_epi=float(hp.gamma_epi), rd_econc_cap=float(rd_econc_cap),
        cold_exp_us=float(cold_exp_us),
        n1=n1, n2=n2, C=C, bm1=bm1, bm2=bm2,
        ad_slots=ad_slots,
        adaptive=adaptive, hostbm=hostbm, hostbm_cold=hostbm_cold, split=split,
        per_expert=bool(hp.per_expert_tau or unified_tile),
        additive_reload=bool(hp.additive_reload or unified_tile),
        unified_tile=unified_tile, sym_epi_overlap=sym_epi,
        adtab=adtab, tau_source=source, d_sms=d_sms, reg_pull_bytes=q,
        b_in_gbs=b_in, b_out_gbs=b_out,
    )

def _bm_column(bms: Sequence[int], bm: int) -> int:
    """Feature column of the largest ladder BM <= ``bm``.

    The host's candidate heights are a subset of the variant ladder, but a deploy set may
    omit one (e.g. no bm192 candidate); the tile count is then taken at the next lower
    ladder height, which is the closest available per-expert ceil(m_e/BM) reduction.
    """
    best = 0
    for i, b in enumerate(bms):
        if b <= bm:
            best = i
    return 2 + best

def _tile_kind(hp: Any):
    return select_tile_kind(hp)

def eval_timeline(c: Dict[str, Any], rt: Dict[str, float]) -> Dict[str, Any]:
    """Backward-compatible name for the unified four-step per-rank timeline."""
    return _EVAL_RANK_TIMELINE(c, rt)

def predict_rank_us(v: Variant, f: Dict[str, Any], dims: Dict[str, Any],
                    hp: HwParams, hw: HwProfile) -> float:
    """Three-stage-timeline per-rank time (us) for variant ``v`` on routing feature ``f``."""
    return predict_rank_terms(v, f, dims, hp, hw)["predicted_us"]

def predict_rank_terms(v: Variant, f: Dict[str, Any], dims: Dict[str, Any],
                       hp: HwParams, hw: HwProfile) -> Dict[str, Any]:
    """Same arithmetic as :func:`predict_rank_us`, with every paper term kept separately.

    ``predicted_us`` is bit-identical to ``predict_rank_us`` (it *is* the same expression);
    the extra keys are the decomposition the runtime explanation reports.  Cold path only:
    the per-step selector uses the packed C++ table, never this function.
    """
    if select_tile_kind(hp).name == "tiered5":
        return _amd_predict_rank_terms(v, f, dims, hp, hw)
    c = rank_coeffs(v, dims, hp, hw)
    bm1 = int(c["bm1"]); bm2 = int(c["bm2"])
    adaptive = bool(getattr(v, "adaptive_plan", False))
    hostbm = bool(c["hostbm"])
    rt = dict(n_act=float(f["experts"]), rows=float(f["rows"]),
              rin=float(f.get("r_in", 0)), uin=float(f.get("u_in", 0)),
              hot=float(f.get("hot_rows", 0)),
              k1=float(_kt(f, bm1)), k2=float(_kt(f, bm2)),
              plan_tiles=float(f.get("plan_tiles", 0)),
              plan_pad=float(f.get("plan_pad", 0)),
              k_by_bm={int(b): float(_kt(f, int(b))) for b in f["k_tiles"]},
              hist=f.get("hist"))
    t = eval_timeline(c, rt)
    rows = rt["rows"]; n_act = rt["n_act"]; u_in = rt["uin"]; hot = rt["hot"]
    warps = _comm_warps(v, dims, hp)
    d_sms = int(c["d_sms"]); q = int(c["reg_pull_bytes"])
    b_in = c["b_in_gbs"]; b_out = c["b_out_gbs"]
    t_mem = t["T_wpass"] + t["T_act"]
    return {
        "T_mma_tc": t["T_gemm_wave"],
        "T_mma_mem": t_mem,
        "T_mma": t["T_GEMM"],
        "T_wpass": t["T_wpass"],
        "T_act": t["T_act"],
        "T_store": t["T_reload"],
        "T_epi": t["T_epi"],
        "T_scat": t["T_scat"],
        "T_pull": t["T_pull_rem"],
        "T_hoff": t["T_hoff"],
        "T_comp": t["T_comp_pipe"],
        "T_comm": t["T_comm_pipe"],
        "T0": t["T_head"],
        "T_head": t["T_head"],
        "T_mid": t["T_mid"],
        "T_tail": t["T_tail"],
        "Q_wave": t["Q_wave"],
        "f_wave": t["f_wave"],
        "rho_L2": t["rho_L2"],
        "tau_us": t["tau_us"],
        "tau_source": c["tau_source"],
        "block_m_eff": t["bm_eff"],
        "predicted_us": t["predicted_us"],
        "bottleneck": _bottleneck(t["T_head"], t["T_comp_pipe"], t["T_pull_rem"],
                                  t["T_scat"], t_mem, t["T_gemm_wave"]),
        "rank_rows": rows,
        "rank_experts": n_act,
        "rank_tiles": t["K"],
        "r_in": rt["rin"],
        "u_in": u_in,
        "hot_rows": hot,
        "b_in_gbs": b_in,
        "b_out_gbs": b_out,
        "reg_pull_bytes": q,
        "dispatch_active_sms": d_sms,
        "dispatch_warps": warps,
        "p_peak_tflops": hp.p_peak,
    }

def _bottleneck(t0: float, comp: float, pull: float, scat: float,
                mem: float, tc: float) -> str:
    """Label the dominant exposed term of one rank's prediction.

    Order matters: the fixed launch latency wins only when it exceeds every other term;
    otherwise the larger communication side wins, and only then is the mainloop split into
    its HBM and tensor-core halves.
    """
    if t0 >= max(comp, pull, scat):
        return "launch_bound"
    if pull >= max(comp, scat):
        return "comm_pull_bound"
    if scat >= max(comp, pull):
        return "comm_scatter_bound"
    return "memory_bound" if mem >= tc else "compute_bound"

def _hw_predict_features(v: Variant, feats: Sequence[Dict[str, Any]], dims: Dict[str, Any],
                         hp: HwParams, hw: HwProfile) -> float:
    """Whole-op time = max over ranks (the synchronized kernel is bottleneck-bound)."""
    return max(predict_rank_us(v, f, dims, hp, hw) for f in feats)
