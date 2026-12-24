from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple
import math
from .tiles import (HW_AD_LUT_HI, HW_AD_LUT_LO)
from ._model_deploy_doc import _distinct_bms
from ._model_fit_amd import _fit_hwparams_amd
from ._model_hw_curve import ROUTE_A_ONLY, gemm_cfg_for, host_block_m
from ._model_hwparams import (
    HwParams, _active_sms, _comm_warps, _reg_pull_bytes, _scatter_owner, byte_widths
)
from ._model_op_formula import _kt
from ._model_profiles import HwProfile, Variant

def _fit_hwparams_fixed(points: Sequence[Dict[str, Any]], variants: Sequence[Variant],
                 hw: HwProfile, precision: str, *, fit_comm_eff: bool = True,
                 max_nfev: int = 400, verbose: int = 0,
                 l2_bytes: int = 0) -> Tuple[HwParams, Dict[str, Any]]:
    """Determine the *hardware* coefficients of the three-stage timeline from pooled points.

    ``points`` entries: ``{feat, us, dims, variant}``.  No model identity and no candidate
    identity enters the parameters: the per-config GEMM time ``tau`` is the Scheme B
    measured curve (or Route A), held FIXED, and only platform quantities are fitted --
    b_mem, b_epi, b_combine, t0, t_hoff, c_cont, alpha_wave, rho0, kappa_l2, s_sm,
    hot_straggler and the per-warp-count realized bandwidth fractions.

    Every routing-dependent quantity (tile count K, task count J, wave count, Q_wave,
    hot-expert waves, the host's BLOCK_M choice) is independent of the fitted coefficients,
    so it is precomputed once and the residual is a vectorized expression of the parameters.
    """
    import numpy as np
    from scipy.optimize import least_squares
    from . import gemmcurve as gc

    family = hw.family
    bms = _distinct_bms(variants)
    warps_list = sorted({_comm_warps(v) for v in variants})
    warps_index = {w: i for i, w in enumerate(warps_list)}
    nw = len(warps_list)
    vmap = {v.name: v for v in variants}
    rows = [(vmap[pt["variant"]], pt["feat"], pt["dims"], float(pt["us"]))
            for pt in points if pt.get("variant") in vmap]
    if not rows:
        raise ValueError("no calibration rows to fit")
    n = len(rows)
    hp0 = HwParams(hw_id=hw.hw_id, precision=precision, family=family, num_sms=hw.num_sms,
                   b_mem=max(hw.b_hbm_gbps, 1.0), b_epi=max(hw.b_copy_gbps, 1.0),
                   t_hoff=0.0, t0=0.0, l2_bytes=int(l2_bytes))
    C = hp0.clusters()
    l2cap = float(l2_bytes if l2_bytes > 0 else int(getattr(hw, "l2_bytes", 0) or 0))
    z = lambda: np.zeros(n)
    nact = z(); rows_a = z(); rin_a = z(); uin_a = z(); hot_a = z()
    wbytes = z(); act_bytes = z(); epi_bytes = z(); scat_bytes = z(); pull_bytes = z()
    bin0 = z(); bout0 = z(); bhead0 = z(); sm_frac = z()
    tau_a = z(); qwave = z(); joverc = z(); ex_a = z(); waves_hot = z()
    mcap = z(); owner = np.zeros(n, dtype=bool); ddup = np.zeros(n, dtype=bool)
    widx = np.zeros(n, dtype=int)
    y = np.zeros(n)
    curves: Dict[Any, Any] = {}
    for i, (v, f, d, us) in enumerate(rows):
        H = int(d["H"]); I = int(d["I"]); E = int(d["E"]); W = int(d.get("ep", 1))
        b_w, b_a, b_o = byte_widths(d.get("mma_type", precision))
        key = (hw.hw_id, H, I, str(d.get("mma_type", precision)))
        curve = curves.get(key)
        if curve is None:
            curve = (gc.route_a_curve(*key, hw.num_sms, int(l2cap)) if ROUTE_A_ONLY
                     else (gc.GemmCurve.load(*key)
                           or gc.route_a_curve(*key, hw.num_sms, int(l2cap))))
            curves[key] = curve
        n1, n2 = gc.task_counts(H, I)
        bm1 = int(v.block_m)
        adaptive = bool(getattr(v, "adaptive_plan", False))
        hostbm = (not v.env) and not adaptive
        rf = float(f["rows"]); na = float(f["experts"])
        if adaptive:
            tiles = float(f.get("plan_tiles", 0)); pad = float(f.get("plan_pad", 0))
            bm_eff = int(round(pad / tiles)) if tiles > 0 else bm1
            bm_eff = max(HW_AD_LUT_LO, min(HW_AD_LUT_HI, bm_eff))
            K = tiles
        elif hostbm:
            bm_eff = host_block_m(rf / max(1.0, float(E // max(1, W))), E // max(1, W))
            bm_eff = max(HW_AD_LUT_LO, min(HW_AD_LUT_HI, bm_eff))
            avail = [b for b in bms if b <= bm_eff] or [bms[0]]
            K = float(_kt(f, max(avail)))
        else:
            bm_eff = bm1
            K = float(_kt(f, bm1))
        cfg = gemm_cfg_for(v, bm_eff)
        lut = curve.tau_lut(cfg)
        if lut is None and hostbm:
            ht = curve.host_bm_tau(bm_eff)
            if ht is not None:
                lut = [ht] * 256
        if lut is None:
            entry = curve.tau(cfg, p_peak_tflops=hp0.p_peak, b_mem_gbps=hp0.b_mem,
                              b_epi_gbps=hp0.b_epi, b_w=b_w, b_a=b_a, b_o=b_o)
            lut = [entry.tau_us] * 256
        m_eff = int(round(rf / K)) if K > 0 else 1
        m_eff = max(1, min(256, m_eff))
        tau = lut[m_eff - 1]
        J = int(K) * (n1 + n2)
        waves = (J + C - 1) // C if J > 0 else 0
        qwave[i] = (C * waves) / J if J > 0 else 1.0
        joverc[i] = J / C
        tau_a[i] = tau
        ex_a[i] = max(0.0, K - na)
        hot = float(f.get("hot_rows", 0))
        j_hot = ((int(hot) + bm_eff - 1) // bm_eff) * (n1 + n2) if hot > 0 else 0
        waves_hot[i] = (j_hot + C - 1) // C if j_hot > 0 else 0
        nact[i] = na; rows_a[i] = rf; hot_a[i] = hot
        rin_a[i] = float(f.get("r_in", 0)); uin_a[i] = float(f.get("u_in", 0))
        wbytes[i] = 3.0 * H * I * b_w
        act_bytes[i] = b_a * (H + I)
        epi_bytes[i] = b_a * I + b_o * H
        scat_bytes[i] = H * b_o; pull_bytes[i] = H * b_a
        warps = _comm_warps(v); d_sms = _active_sms(v, hw, warps)
        q = _reg_pull_bytes(v, hw, warps, H, b_a)
        bin0[i] = min(hw.b_in(d_sms, warps), d_sms * warps * hw.b_w(q))
        bout0[i] = hw.b_out(d_sms, warps)
        vhead = int(v.env.get("WEAVE_V_HEAD", "0") or 0)
        if vhead > 0:
            bhead0[i] = min(hw.b_in(hw.num_sms, warps), hw.num_sms * warps * hw.b_w(q))
            mcap[i] = float(vhead * hw.num_sms)
        else:
            bhead0[i] = bin0[i]
        sm_frac[i] = 1.0 - d_sms / hw.num_sms
        owner[i] = (_scatter_owner(v, family) != "epi")
        ddup[i] = int(v.env.get("WEAVE_DEDUP_MODE", "0") or 0) == 1
        widx[i] = warps_index[warps]
        y[i] = us
    inv_y = 1.0 / np.maximum(y, 1e-6)

    # Parameter vector: platform hardware quantities only.  tau (the per-config GEMM time)
    # is NOT here -- it is the measured Scheme B curve, held fixed.
    p0 = [math.log(max(hw.b_hbm_gbps, 1.0)), math.log(max(hw.b_copy_gbps, 1.0)),
          math.log(max(hw.b_hbm_gbps, 1.0)), math.log(40.0), math.log(2.0)]
    lo = [math.log(100.0), math.log(100.0), math.log(100.0), math.log(1.0), math.log(0.01)]
    hi = [math.log(20000.0), math.log(20000.0), math.log(20000.0), math.log(500.0),
          math.log(200.0)]
    cc0 = len(p0); p0.append(0.25); lo.append(0.0); hi.append(0.5)
    aw0 = len(p0); p0.append(1.0); lo.append(0.0); hi.append(1.5)
    rh0 = len(p0); p0.append(1.0); lo.append(0.0); hi.append(1.0)
    kl0 = len(p0); p0.append(math.log(1.0)); lo.append(math.log(0.02)); hi.append(math.log(8.0))
    ss0 = len(p0); p0.append(0.0); lo.append(0.0); hi.append(1.0)
    hs0 = len(p0); p0.append(0.0); lo.append(0.0); hi.append(1.0)
    ce0 = len(p0)
    if fit_comm_eff:
        for _ in range(2 * nw):
            p0.append(math.log(0.8)); lo.append(math.log(0.05)); hi.append(math.log(1.0))
    # Realized fraction of the isolated probe throughput inside the mixed EP kernel.  Every
    # warp count is fitted, INCLUDING the reference: the probe runs EP=1 with no remote
    # traffic, so even the reference warp count co-resides with a different dispatch load
    # than the deployed EP shape.  Anchoring it at 1.0 would leave the EP1->EP2 transfer
    # with nowhere to go and force alpha_wave / c_cont / s_sm to absorb it (measured: the
    # anchored fit drove alpha_wave and c_cont to ~0 and s_sm to 1, wrecking the ranking).
    dw_fit = list(warps_list)
    dw_fit_index = {w: i for i, w in enumerate(dw_fit)}
    dw0 = len(p0)
    for _ in dw_fit:
        p0.append(math.log(0.8)); lo.append(math.log(0.1)); hi.append(math.log(2.0))
    p0 = np.array(p0); lo = np.array(lo); hi = np.array(hi)

    # B_mem is the directly measured grouped stream read (hwprobe), pinned with a tight
    # bound so the fit cannot re-derive a hardware constant the microbenchmark already gave.
    b_stream = float(getattr(hw, "b_stream_gbps", 0.0) or 0.0)
    t_launch = float(getattr(hw, "t_launch_us", 0.0) or 0.0)
    t_gsync = float(getattr(hw, "t_gridsync_us", 0.0) or 0.0)
    t_xsync = float(getattr(hw, "t_xsync_us", 0.0) or 0.0)
    measured_idx = []
    if b_stream > 0.0:
        # B_mem is an EFFECTIVE streaming bandwidth: the hwprobe grouped-stream read is the
        # anchor and the lower bound of the search band, but the mega kernel's weight pass
        # achieves a different fraction of it (measured: minimax-m3 S=24 needs ~7.5 TB/s to
        # explain 124 us of GEMM for 31 expert weight passes, vs the 6.69 TB/s probe).  The
        # band is bounded around the measurement, and the measured value is recorded.
        p0[0] = math.log(b_stream)
        lo[0] = math.log(b_stream * 0.5); hi[0] = math.log(b_stream * 2.0)
        measured_idx.append(0)

    def unpack(x):
        ie = {str(w): 1.0 for w in warps_list}
        oe = {str(w): 1.0 for w in warps_list}
        if fit_comm_eff:
            ie = {str(w): math.exp(x[ce0 + i]) for i, w in enumerate(warps_list)}
            oe = {str(w): math.exp(x[ce0 + nw + i]) for i, w in enumerate(warps_list)}
        de = {str(w): math.exp(x[dw0 + dw_fit_index[w]]) for w in dw_fit}
        return HwParams(hw_id=hw.hw_id, precision=precision, family=family,
                        num_sms=hw.num_sms, b_mem=math.exp(x[0]), b_epi=math.exp(x[1]),
                        b_combine=math.exp(x[2]), t0=math.exp(x[3]), t_hoff=math.exp(x[4]),
                        c_cont=float(x[cc0]), alpha_wave=float(x[aw0]), rho0=float(x[rh0]),
                        kappa_l2=math.exp(x[kl0]), s_sm=float(x[ss0]),
                        hot_straggler=float(x[hs0]), l2_bytes=int(l2cap),
                        comm_in_eff=ie, comm_out_eff=oe, tc_dw_eff=de)

    def vpred(x):
        b_mem = math.exp(x[0]) * 1e3
        b_epi = math.exp(x[1]) * 1e3
        b_comb = math.exp(x[2]) * 1e3
        t0 = math.exp(x[3]); t_hoff = math.exp(x[4])
        dw_eff = np.ones(nw)
        for w in dw_fit:
            dw_eff[warps_index[w]] = math.exp(x[dw0 + dw_fit_index[w]])
        dwf = dw_eff[widx]
        if fit_comm_eff:
            ie = np.exp(x[ce0:ce0 + nw])[widx]
            oe = np.exp(x[ce0 + nw:ce0 + 2 * nw])[widx]
        else:
            ie = np.ones(n); oe = np.ones(n)
        tau = tau_a * dwf
        t_wave = joverc * tau * (1.0 + float(x[aw0]) * (qwave - 1.0))
        w_act = nact * wbytes
        denom = w_act + math.exp(x[kl0]) * l2cap
        rho = float(x[rh0]) * w_act / np.maximum(denom, 1e-9)
        wpass = wbytes / b_mem
        t_mem = nact * wpass + ex_a * rho * wpass + rows_a * act_bytes / b_mem
        t_gemm = np.maximum(t_wave, t_mem)
        t_gemm = np.maximum(t_gemm, waves_hot * tau)
        phi = 1.0 - float(x[ss0]) * sm_frac
        d_in = np.where(ddup, uin_a, rin_a)
        m_first = np.minimum(d_in, mcap)
        t_head = t0 + m_first * pull_bytes / np.maximum(bhead0 * ie * 1e3, 1e-9)
        t_pull = (d_in - m_first) * pull_bytes / np.maximum(bin0 * ie * 1e3, 1e-9)
        t_scat = d_in * scat_bytes / np.maximum(bout0 * oe * 1e3, 1e-9)
        epi = rows_a * epi_bytes / b_epi
        comp = t_gemm * phi + epi
        comp = np.where(owner, comp + t_hoff, comp + t_scat)
        comm = np.where(owner, t_pull + t_scat, t_pull)
        t_mid = np.maximum(comp, comm) + float(x[cc0]) * np.minimum(comp, comm)
        t_tail = rows_a * scat_bytes / b_comb + float(x[hs0]) * hot_a
        return t_head + t_mid + t_tail

    def resid(x):
        return (vpred(x) - y) * inv_y

    sol = least_squares(resid, p0, bounds=(lo, hi), x_scale="jac", loss="soft_l1",
                        f_scale=0.1, max_nfev=max_nfev, verbose=verbose)
    hp = unpack(sol.x)
    pred = vpred(sol.x)
    has_comm_scatter = any(_scatter_owner(v, family) != "epi" for v in variants)
    if not has_comm_scatter:
        hp.t_hoff = 0.0
    if hp.hot_straggler < 1e-6:
        hp.hot_straggler = 0.0
    if hp.b_epi >= 0.99 * 20000.0:
        hp.epi_hidden = True
        b_write = float(getattr(hw, "b_write_gbps", 0.0) or 0.0)
        if b_write > 0.0:
            hp.b_epi = b_write
    rel = (pred - y) / y
    stats = dict(n=n, rms_rel=float(np.sqrt(np.mean(rel ** 2))),
                 max_abs_rel=float(np.max(np.abs(rel))),
                 median_abs_rel=float(np.median(np.abs(rel))),
                 nfev=int(sol.nfev), cost=float(sol.cost),
                 bms=bms, fit_comm_eff=fit_comm_eff,
                 tau_source="scheme_b_measured+route_a_fallback",
                 measured=dict(b_stream_gbps=b_stream, t_launch_us=t_launch,
                               t_gridsync_us=t_gsync, t_xsync_us=t_xsync,
                               t0_measured_us=t_launch + t_gsync + t_xsync,
                               b_write_gbps=float(getattr(hw, "b_write_gbps", 0.0) or 0.0)),
                 measured_fixed=measured_idx, epi_hidden=hp.epi_hidden,
                 t_hoff_active=has_comm_scatter,
                 disabled=((["hot_straggler"] if hp.hot_straggler == 0.0 else [])
                           + ([] if has_comm_scatter else ["t_hoff"])))
    return hp, stats

def fit_hwparams(points: Sequence[Dict[str, Any]], variants: Sequence[Variant],
                 hw: HwProfile, precision: str, *, fit_comm_eff: bool = True,
                 max_nfev: int = 400, verbose: int = 0, l2_bytes: int = 0,
                 **kwargs: Any) -> Tuple[HwParams, Dict[str, Any]]:
    """Constrained physics calibration entry point (dispatches tile kind)."""
    if hw.family == "cdna3":
        kw = dict(kwargs)
        if l2_bytes > 0:
            kw.setdefault("b_mem_fixed", None)
        return _fit_hwparams_amd(points, variants, hw, precision,
                                 fit_comm_eff=fit_comm_eff, max_nfev=max_nfev,
                                 verbose=verbose, **kw)
    return _fit_hwparams_fixed(points, variants, hw, precision,
                              fit_comm_eff=fit_comm_eff, max_nfev=max_nfev,
                              verbose=verbose, l2_bytes=l2_bytes)
