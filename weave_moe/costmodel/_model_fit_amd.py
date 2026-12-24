from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import math
from ._model_amd_eval import _effective_comm_bw, _scatter_sms, _scatter_warps, _v_head
from ._model_amd_timeline import (
    _effective_head_rows, _feat_routing, _rank_total, _variant_constants
)
from ._model_hwparams import (
    HwParams, L2_BYTES, _active_sms, _comm_warps, _cu_split, _monotonic_hw_bw, _scatter_owner,
    byte_widths
)
from ._model_profiles import HwProfile, Variant

def _fit_hwparams_amd(points: Sequence[Dict[str, Any]], variants: Sequence[Variant],
                 hw: HwProfile, precision: str, *, fit_comm_eff: bool = True,
                 max_nfev: int = 400, verbose: int = 0,
                 curve_pool: Optional[Dict] = None,
                 b_mem_fixed: Optional[float] = None,
                 x0: Optional[Sequence[float]] = None,
                 t0_max: float = 500.0,
                 epi_hidden: bool = False) -> Tuple[HwParams, Dict[str, Any]]:
    """Fit shared hardware coefficients from pooled multi-model calibration points.

    ``points`` entries: ``{feat, us, dims, variant}``.  GEMM tile times are pinned to the
    Scheme B measured curves (curve_pool) / Route A; only the shared timeline coefficients
    (c_cont, alpha_wave, rho_0, kappa_l2, s_sm, t0, t_tail, b_epi, comm efficiencies, ...)
    are fitted.  No model identity enters the parameters.  Returns (HwParams, fit_stats).
    """
    import numpy as np
    from scipy.optimize import least_squares

    family = hw.family
    vmap = {v.name: v for v in variants}
    # A point may carry every rank's feature row (``ranks``); the synchronized kernel is
    # bottleneck-bound, so its prediction is the MAX over ranks, exactly like
    # predict_features.  A single ``feat`` is the one-rank special case.
    rows = []
    groups = []
    for pt in points:
        v = vmap.get(pt["variant"])
        if v is None:
            continue
        feats = pt.get("ranks") or [pt["feat"]]
        start = len(rows)
        for f in feats:
            rows.append((v, f, pt["dims"], float(pt["us"])))
        groups.append((start, len(rows)))
    if not rows:
        raise ValueError("no calibration rows to fit")
    n = len(rows)
    n_pts = len(groups)
    y_pt = np.array([rows[a][3] for a, _ in groups])
    inv_y_pt = 1.0 / np.maximum(y_pt, 1e-6)
    warps_list = sorted({_comm_warps(v) for v in variants})
    warps_index = {w: i for i, w in enumerate(warps_list)}
    nw = len(warps_list)
    swarps_list = sorted({_scatter_warps(v, hw, _comm_warps(v)) for v in variants})
    swarps_index = {w: i for i, w in enumerate(swarps_list)}
    nsw = len(swarps_list)
    split_list = sorted({_cu_split(v, family) for v in variants})
    split_index = {s: i for i, s in enumerate(split_list)}
    ns = len(split_list)
    # One mainloop efficiency per GEMM geometry, not per CU_WAVE_SPLIT spelling:
    #   * 0-8 keeps every CTA computing (V1864_GEMM_CTAS == num_sms, see _gemm_ctas) and
    #     measures within 1% of the unset split on 95% of cells.
    #   * 8-0 does drop to num_sms-16 compute CTAs, but the comm-free gemm probe (r_in=u_in=0)
    #     measures its GEMM makespan at 0.95-1.04x the unset split on 5 of 6 shapes: the
    #     mainloop is bandwidth-bound, so fewer compute CTAs cost almost nothing.  Its ~+9.5%
    #     end-to-end regression is therefore a COMM effect and belongs in cu_in/out_eff.
    # Separate parameters let the fit invent a 2.25x compute speedup for 8-0 to cancel an
    # over-priced comm path, which then made the selector pick the slowest arm.
    cc_group: List[int] = []
    cc_seen: Dict[str, int] = {}
    for s in split_list:
        canon = "auto" if s in ("0-8", "8-0") else s
        if canon not in cc_seen:
            cc_seen[canon] = len(cc_seen)
        cc_group.append(cc_seen[canon])
    ncc = len(cc_seen)
    cc_gidx = np.array(cc_group, dtype=np.int64)
    vh_list = sorted({_v_head(v) for v in variants})
    vh_index = {h: i for i, h in enumerate(vh_list)}
    vh_fit = [h for h in vh_list if h != 0]

    # Precompute the routing-independent GEMM structure + routing integers per point.
    consts = []
    y = np.zeros(n)
    nact = np.zeros(n); rows_a = np.zeros(n); uin = np.zeros(n); hot_a = np.zeros(n)
    rin = np.zeros(n)
    mean_a = np.zeros(n); K1a = np.zeros(n); K2a = np.zeros(n)
    tiers_a = np.zeros((n, 5)); firsts_a = np.zeros((n, 5))
    widx = np.zeros(n, dtype=int); swidx = np.zeros(n, dtype=int); sidx = np.zeros(n, dtype=int)
    vidx = np.zeros(n, dtype=int)
    d_sms_a = np.zeros(n, dtype=int); s_sms_a = np.zeros(n, dtype=int)
    warps_a = np.zeros(n, dtype=int); swarps_a = np.zeros(n, dtype=int)
    vhead_a = np.zeros(n, dtype=int)
    epi_row = np.zeros(n); scat_row = np.zeros(n); psi_row = np.zeros(n)
    owner_comm = np.zeros(n, dtype=bool); is_hsplit = np.zeros(n, dtype=bool)
    mono_bw = _monotonic_hw_bw(hw)
    for i, (v, f, d, us) in enumerate(rows):
        c = _variant_constants(v, d, HwParams(hw_id=hw.hw_id, precision=precision, family=family,
                                              num_sms=hw.num_sms, b_mem=hw.b_stream_gbps or hw.b_hbm_gbps,
                                              b_epi=1000.0, t_hoff=0.0, t0=0.0,
                                              epi_hidden=epi_hidden), hw)
        consts.append(c)
        mean = float(f.get("mean_rows", f["rows"]))
        routing = _feat_routing(f, v, mean)
        (nact[i], rows_a[i], K1a[i], K2a[i], tt, ff, hot_a[i], uin[i], mean_a[i],
         rin[i]) = routing
        tiers_a[i] = tt; firsts_a[i] = ff
        warps = _comm_warps(v); d_sms = _active_sms(v, hw, warps)
        s_sms = _scatter_sms(v, hw, d_sms); s_warps = _scatter_warps(v, hw, warps)
        vh = _v_head(v)
        d_sms_a[i] = d_sms; s_sms_a[i] = s_sms
        warps_a[i] = warps; swarps_a[i] = s_warps; vhead_a[i] = vh
        widx[i] = warps_index[warps]; swidx[i] = swarps_index[s_warps]
        sidx[i] = split_index[_cu_split(v, family)]
        vidx[i] = vh_index[vh]
        b_w, b_a, b_o = byte_widths(d.get("mma_type", precision))
        epi_row[i] = b_a * int(d["I"]) + b_o * int(d["H"])
        scat_row[i] = int(d["H"]) * b_o
        psi_row[i] = int(d["H"]) * b_a
        owner_comm[i] = (_scatter_owner(v, family) != "epi")
        is_hsplit[i] = (family == "hopper" and not v.env)
        y[i] = us

    # parameter vector (log where positive): b_mem, b_epi, t0, t_tail, t_hoff,
    # c_cont, alpha_wave, rho_0, kappa_l2, s_sm, head_rows, default_comp_factor,
    # comm_in_eff[nw], comm_out_eff[nw], tc_dw_eff[nw-1], cu_comp_eff[ns], cu_in_eff[ns],
    # cu_out_eff[ns], gamma_epi, b_combine, v_head_in_eff[len(vh_fit)]
    b_stream = float(getattr(hw, "b_stream_gbps", 0.0) or 0.0)
    p0 = [math.log(max(b_stream or hw.b_hbm_gbps, 1.0)), math.log(1000.0),
          math.log(40.0), math.log(5.0), math.log(2.0),
          0.25, 0.5, 0.5, math.log(1.0), 0.0, math.log(64.0), 1.0]
    lo = [math.log(100.0), math.log(50.0), math.log(1.0), math.log(0.01), math.log(0.05),
          0.0, 0.0, 0.0, math.log(0.05), 0.0, math.log(8.0), 1.0]
    # s_sm is pinned ~0: WEAVE_DISPATCH_ACTIVE_SMS is a COMM-only knob on the persistent
    # 80-CTA EP8 kernel (it never changes the GEMM mainloop), and d_sms already prices the
    # dispatch pull bandwidth through b_in(d_sms, warps).  Applying it to the compute factor
    # was physically inverted and let the fit fake compute speedups for sm0/d16 arms.
    hi = [math.log(20000.0), math.log(20000.0), math.log(t0_max), math.log(200.0), math.log(50.0),
          0.5, 2.0, 1.0, math.log(20.0), 1e-9, math.log(4096.0), 2.0]
    if family == "cdna3":
        # tests/test_cross_ep_scheme_b.py::test_amd_mi308x_physical_params_and_monotonic_5tier_curves
        lo[6] = 0.01
        # default_comp_factor only reaches the timeline on the hopper empty-env path
        # (_variant_constants), so on CDNA3 it is unidentifiable; the contract pins it to
        # exactly 1.0 and a free bound lets the optimizer drift it by 1e-10.
        p0[11] = 1.0; lo[11] = 1.0; hi[11] = 1.0 + 1e-12
    measured_idx = []
    if b_stream > 0.0:
        v0 = math.log(b_stream); p0[0] = v0; lo[0] = v0 - 1e-9; hi[0] = v0 + 1e-9; measured_idx.append(0)
    if b_mem_fixed is not None:
        v0 = math.log(float(b_mem_fixed))
        p0[0] = v0; lo[0] = v0 - 1e-9; hi[0] = v0 + 1e-9; measured_idx.append(0)
    if epi_hidden:
        # The measured Scheme B stage landmarks already contain the epilogue, so b_epi is
        # unidentifiable; hold it at the HBM roofline instead of letting it drift to a fudge.
        v1 = math.log(float(hw.b_hbm_gbps))
        p0[1] = v1; lo[1] = v1 - 1e-9; hi[1] = v1 + 1e-9; measured_idx.append(1)
    ce0 = len(p0)
    for _ in range(nw):
        p0.append(math.log(0.5)); lo.append(math.log(0.02)); hi.append(math.log(1.0))
    co0 = len(p0)
    for _ in range(nsw):
        p0.append(math.log(0.5)); lo.append(math.log(0.02)); hi.append(math.log(1.0))
    dw_ref = warps_list[0]
    dw_fit = [w for w in warps_list if w != dw_ref]
    dw0 = len(p0)
    for _ in dw_fit:
        p0.append(math.log(0.8)); lo.append(math.log(0.2)); hi.append(math.log(1.0))
    cc0 = len(p0)
    cc_lo, cc_hi = (0.35, 1.5) if family == "cdna3" else (0.05, 2.0)
    cc_init = min(max(0.3, cc_lo * 1.05), cc_hi * 0.95)
    for _ in range(ncc):
        p0.append(math.log(cc_init)); lo.append(math.log(cc_lo)); hi.append(math.log(cc_hi))
    ci0 = len(p0)
    for _ in range(ns):
        p0.append(math.log(1.0)); lo.append(math.log(0.2)); hi.append(math.log(1.5))
    co2 = len(p0)
    co_hi = 1.0 if family == "cdna3" else 1.5
    for _ in range(ns):
        p0.append(math.log(min(1.0, 0.9 * co_hi))); lo.append(math.log(0.2)); hi.append(math.log(co_hi))
    # gamma_epi: symmetric epilogue/scatter overlap.  1.0 reproduces the legacy blocking
    # drain exactly (max+min == sum), so the fit starts from the backward-compatible value.
    ge0 = len(p0)
    p0.append(1.0); lo.append(0.05); hi.append(1.0)
    # b_combine: EP home-combine interconnect bandwidth.  On CDNA3 this is the measured
    # xGMI combine range, not HBM; elsewhere it may reach the HBM roofline.
    bc0 = len(p0)
    bc_hi = 400.0 if family == "cdna3" else 20000.0
    p0.append(math.log(289.21 if family == "cdna3" else 1000.0))
    lo.append(math.log(100.0)); hi.append(math.log(bc_hi))
    vh0 = len(p0)
    for _ in vh_fit:
        p0.append(math.log(1.0)); lo.append(math.log(0.5)); hi.append(math.log(2.0))
    # w_stream_eff: realized fraction of the L0 sequential-stream peak on the cold grouped
    # weight pass.  <= 1 by construction (a scattered working set cannot beat STREAM).
    ws0 = len(p0)
    p0.append(0.6); lo.append(0.2); hi.append(1.0)
    # fab_in_eff: shared interconnect ingress efficiency (matched verbatim with _variant_constants).
    fab0 = len(p0)
    if family == "cdna3":
        p0.append(0.5); lo.append(0.15); hi.append(1.0)
    else:
        p0.append(1.0); lo.append(1.0 - 1e-9); hi.append(1.0)
    p0 = np.array(p0); lo = np.array(lo); hi = np.array(hi)
    if x0 is not None:
        p0 = np.clip(np.asarray(x0, dtype=float), lo + 1e-12, hi - 1e-12)

    def vpred(x):
        b_mem = math.exp(x[0]) * 1e3; b_epi = math.exp(x[1]) * 1e3
        t0 = math.exp(x[2]); t_tail = math.exp(x[3]); t_hoff = math.exp(x[4])
        c_cont = float(x[5]); alpha = float(x[6]); rho0 = float(x[7])
        kappa_l2 = math.exp(x[8]); s_sm = float(x[9]); head_rows = math.exp(x[10])
        dcf = float(x[11])
        ie = np.exp(x[ce0:ce0 + nw])[widx] if fit_comm_eff else np.ones(n)
        oe = np.exp(x[co0:co0 + nsw])[swidx] if fit_comm_eff else np.ones(n)
        dw = np.ones(nw)
        for j, w in enumerate(dw_fit):
            dw[warps_index[w]] = math.exp(x[dw0 + j])
        dwf = dw[widx]
        cu_comp = np.exp(x[cc0:cc0 + ncc])[cc_gidx[sidx]]
        cu_in = np.exp(x[ci0:ci0 + ns])[sidx]
        cu_out = np.exp(x[co2:co2 + ns])[sidx]
        gamma_epi = float(x[ge0]); b_comb = math.exp(x[bc0]) * 1e3
        b_wpass = b_mem * float(x[ws0])
        fab_eff = float(x[fab0])
        vh = np.ones(len(vh_list))
        for j, h in enumerate(vh_fit):
            vh[vh_index[h]] = math.exp(x[vh0 + j])
        vhe = vh[vidx]
        out = np.zeros(n)
        for i in range(n):
            c = dict(consts[i])
            H = int(rows[i][2]["H"]); I = int(rows[i][2]["I"])
            b_w, b_a, b_o = byte_widths(rows[i][2].get("mma_type", precision))
            c["t_wp"] = 3.0 * H * I * b_w / b_mem
            c["act_row"] = b_a * (H + I) / b_mem
            c["combine_row"] = H * b_o / b_comb
            c["kappa_norm"] = kappa_l2 * (L2_BYTES.get(family, 256 * 1024 * 1024)) / (3.0 * H * I * b_w)
            c["rho0"] = rho0; c["alpha"] = alpha; c["c_cont"] = c_cont
            c["gamma_epi"] = gamma_epi
            in_mult = float(ie[i] * cu_in[i] * vhe[i])
            out_mult = float(oe[i] * cu_out[i])
            b_in, b_in_head, b_out = _effective_comm_bw(
                hw, int(d_sms_a[i]), int(s_sms_a[i]), int(warps_a[i]), int(swarps_a[i]),
                int(vhead_a[i]), in_mult, out_mult, 1.0, fab_eff, mono_bw=mono_bw,
            )
            c["psi"] = psi_row[i] / (b_in * 1e3) if b_in > 0 else 0.0
            if family == "cdna3" and head_rows > 0.0:
                c["psi_head"] = c["psi"]
            else:
                c["psi_head"] = psi_row[i] / (b_in_head * 1e3) if b_in_head > 0 else 0.0
            c["scat_row"] = scat_row[i] / (b_out * 1e3) if b_out > 0 else 0.0
            c["epi_row"] = 0.0 if epi_hidden else epi_row[i] / b_epi
            phi = 1.0 - s_sm * (1.0 - c["d_sms"] / float(hw.num_sms))
            c["factor"] = phi * cu_comp[i] * dwf[i] * (dcf if is_hsplit[i] else 1.0)
            c["hoff"] = t_hoff if owner_comm[i] else 0.0
            c["t0"] = t0; c["t_tail"] = t_tail
            c["head_rows"] = _effective_head_rows(family, head_rows, hw.num_sms, c["v_head"])
            out[i] = _rank_total(c, nact[i], rows_a[i], K1a[i], K2a[i],
                                 tiers_a[i], firsts_a[i], hot_a[i], uin[i], mean_a[i], rin[i])
        if n_pts == n:
            return out
        res = np.zeros(n_pts)
        for gi, (a, b) in enumerate(groups):
            res[gi] = float(np.max(out[a:b]))
        return res

    def resid(x):
        return (vpred(x) - y_pt) * inv_y_pt

    sol = least_squares(resid, p0, bounds=(lo, hi), x_scale="jac", loss="soft_l1",
                        f_scale=0.1, max_nfev=max_nfev, verbose=verbose)
    x = sol.x
    ie = {str(w): (math.exp(x[ce0 + i]) if fit_comm_eff else 1.0) for i, w in enumerate(warps_list)}
    oe = {str(w): (math.exp(x[co0 + i]) if fit_comm_eff else 1.0) for i, w in enumerate(swarps_list)}
    de = {str(dw_ref): 1.0}
    for j, w in enumerate(dw_fit):
        de[str(w)] = math.exp(x[dw0 + j])
    hp = HwParams(hw_id=hw.hw_id, precision=precision, family=family, num_sms=hw.num_sms,
                  b_mem=math.exp(x[0]), b_epi=math.exp(x[1]), t0=math.exp(x[2]),
                  t_tail=math.exp(x[3]), t_hoff=math.exp(x[4]), c_cont=float(x[5]),
                  gamma_epi=float(x[ge0]), b_combine=math.exp(x[bc0]),
                  w_stream_eff=float(x[ws0]), fab_in_eff=float(x[fab0]),
                  alpha_wave=float(x[6]), rho0=float(x[7]), kappa_l2=math.exp(x[8]),
                  s_sm=float(x[9]), head_rows=math.exp(x[10]),
                  default_comp_factor=1.0 if family == "cdna3" else float(x[11]),
                  comm_in_eff=ie, comm_out_eff=oe, tc_dw_eff=de,
                  v_head_in_eff={str(h): (math.exp(x[vh0 + vh_fit.index(h)])
                                          if h in vh_fit else 1.0) for h in vh_list},
                  cu_comp_eff={s: math.exp(x[cc0 + cc_group[i]]) for i, s in enumerate(split_list)},
                  cu_in_eff={s: math.exp(x[ci0 + i]) for i, s in enumerate(split_list)},
                  cu_out_eff={s: math.exp(x[co2 + i]) for i, s in enumerate(split_list)})
    if b_stream > 0.0:
        hp.b_mem = b_stream
    if b_mem_fixed is not None:
        hp.b_mem = float(b_mem_fixed)
    if epi_hidden:
        hp.epi_hidden = True
    has_comm_scatter = any(_scatter_owner(v, family) != "epi" for v in variants)
    if not has_comm_scatter:
        hp.t_hoff = 0.0
    if hp.b_epi >= 0.99 * 20000.0:
        hp.epi_hidden = True
        b_write = float(getattr(hw, "b_write_gbps", 0.0) or 0.0)
        if b_write > 0.0:
            hp.b_epi = b_write
    pred = vpred(x)
    rel = (pred - y_pt) / y_pt
    stats = dict(n=n_pts, n_rank_rows=n, rms_rel=float(np.sqrt(np.mean(rel ** 2))),
                 max_abs_rel=float(np.max(np.abs(rel))),
                 median_abs_rel=float(np.median(np.abs(rel))),
                 nfev=int(sol.nfev), cost=float(sol.cost),
                 fit_comm_eff=fit_comm_eff,
                 measured=dict(b_stream_gbps=b_stream), measured_fixed=measured_idx,
                 epi_hidden=hp.epi_hidden, t_hoff_active=has_comm_scatter,
                 disabled=([] if has_comm_scatter else ["t_hoff"]))
    return hp, stats
