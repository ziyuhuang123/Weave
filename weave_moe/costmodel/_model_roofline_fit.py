from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple
import math
from ._model_op_formula import _kt, _quant_tiles, rank_cost_us

_ROOFLINE_GAMMA_ANCHOR_BM = 192
_ROOFLINE_GAMMA_CAP_SLACK = 1.35
_ROOFLINE_COMM_POOL_MIN_BM = 128
_ROOFLINE_COMM_POOL_MIN_COUNT = 2
_ROOFLINE_COMM_APPLY_MIN_BM = 64
_ROOFLINE_TX1_FLOOR_MIN_BM = 96
_ROOFLINE_TX1_FLOOR_SCALE = 0.50
_ROOFLINE_IMBAL_MIN_MEAN_ROWS = 64.0
_ROOFLINE_IMBAL_MIN_RATIO = 0.25

def fit_variant_roofline(points: Sequence[Dict[str, Any]], block_m: int,
                         block_m2: Optional[int] = None, inv_p_min: float = 0.20,
                         gam_max: Optional[float] = None,
                         fixed_comm: Optional[Tuple[float, float, float]] = None,
                         fit_flat: bool = False, plan: bool = False,
                         tile_workers: int = 0,
                         tx1_min: float = 0.0,
                         comp_row_min: float = 0.0,
                         regime_max_load: float = 0.0,
                         fit_comp_row: bool = False,
                         fit_span: bool = False,
                         comm_mean_rows: bool = False,
                         adaptive_sub64: bool = False,
                         robust_delta: float = 0.0,
                         fixed_t0: Optional[float] = None,
                         fixed_tau: Optional[float] = None,
                         phase_weight: float = 1.0) -> Dict[str, Any]:
    """Non-negative p-norm roofline fit on calibration points ``{feat, us}``.

    Evaluates ``rank_cost_us`` directly so fitting and inference share one formula.
    Optional ``route_us`` / ``gemm_us`` / ``combine_us`` targets guide only the fit;
    they do not change the canonical runtime prediction or its packed representation.
    """
    phase_weight = float(phase_weight)
    if not math.isfinite(phase_weight) or phase_weight < 0.0:
        raise ValueError(f"phase_weight must be finite and non-negative, got {phase_weight}")
    bm1 = int(block_m)
    bm2 = int(block_m2 or block_m)
    sub64 = bool(plan and adaptive_sub64)
    asym = (bm2 != bm1 and not plan) or sub64
    fit_flat = (fit_flat or (plan and not sub64)) and not fit_comp_row
    qw = int(tile_workers or 0)
    span_cap = 256.0 if plan else float(bm1)
    xs = []
    phase_xs = []
    phase_keys = ("route_us", "gemm_us", "combine_us")
    for pt in points:
        f = pt["feat"]
        e = float(f["experts"])
        if sub64:
            kx1 = float(max(0, _quant_tiles(_kt(f, bm1), qw) - int(f["experts"])))
            kx2 = float(max(0, int(f.get("plan_tiles", 0)) - int(f["experts"])))
        elif plan:
            kx1 = float(max(0, int(f.get("plan_tiles", 0)) - int(f["experts"])))
            kx2 = 0.0
        else:
            kx1 = float(max(0, _quant_tiles(_kt(f, bm1), qw) - int(f["experts"])))
            kx2 = float(max(0, _quant_tiles(_kt(f, bm2), qw) - int(f["experts"]))) if asym else 0.0
        rows = float(f["rows"])
        r_in = float(f.get("r_in", 0))
        u_in = float(f.get("u_in", 0))
        hot = float(f.get("hot_rows", 0))
        flat = float(f.get("plan_pad", 0) if (plan and not sub64) else f.get("flat_rows", 0))
        mean_r = float(f.get("mean_rows", rows))
        excess = max(0.0, rows - mean_r)
        is_low = bool(regime_max_load > 0.0 and e > 0.0 and (rows / e) <= regime_max_load)
        c_rows = mean_r if comm_mean_rows else rows
        xs.append((e, kx1, kx2, rows, r_in, u_in, hot, float(pt["us"]), flat, excess, mean_r, is_low, c_rows))
        present = phase_weight > 0.0 and any(key in pt for key in phase_keys)
        if present:
            missing = [key for key in phase_keys if key not in pt]
            if missing:
                raise ValueError(f"incomplete phase target; missing {missing}")
            try:
                target = tuple(float(pt[key]) for key in phase_keys)
            except (TypeError, ValueError) as exc:
                raise ValueError("phase targets must be numeric") from exc
            if any(not math.isfinite(value) or value < 0.0 for value in target):
                raise ValueError(f"invalid phase target {target}")
            phase_xs.append(target)
        else:
            phase_xs.append(None)
    phase_guided = phase_weight > 0.0 and any(target is not None for target in phase_xs)

    has_kx1 = any(x[1] > 0.0 for x in xs)
    has_kx2 = asym and any(x[2] > 0.0 for x in xs)
    has_u = any(x[5] > 0.0 for x in xs)
    has_dup = any(max(0.0, x[4] - x[5]) > 0.0 for x in xs)
    max_hot = max((x[6] for x in xs), default=0.0)
    conc_hi = max((x[6] / max(x[3], 1.0) for x in xs if x[3] >= 1024.0), default=0.0)
    conc_lo = min((x[6] / max(x[3], 1.0) for x in xs if x[3] >= 1024.0), default=1.0)
    has_hot = (not fit_span) and max_hot >= 2048.0 and (conc_hi - conc_lo) >= 0.25
    # Require genuine rank imbalance (>= 25% above mean at mean_rows >= 64), not 1-row rounding dust.
    imb_ratios = [x[9] / x[10] for x in xs if x[10] >= _ROOFLINE_IMBAL_MIN_MEAN_ROWS]
    has_imbal = bool(imb_ratios and max(imb_ratios) >= _ROOFLINE_IMBAL_MIN_RATIO)
    has_flat = fit_flat and any(x[8] > 0.0 for x in xs)
    has_comp_row = bool(fit_comp_row)
    has_span = bool(fit_span and any(x[6] > 0.0 and x[3] > 0.0 for x in xs))
    n_low = sum(1 for x in xs if x[11])
    n_hi = len(xs) - n_low
    has_regime = bool(regime_max_load > 0.0 and n_low >= 2 and n_hi >= 2)
    tx1_lo = float(tx1_min) if (has_kx1 and tx1_min > 0.0) else 0.0
    cr_lo = float(comp_row_min) if (has_comp_row and comp_row_min > 0.0) else 0.0

    # Parameter layout (len 15):
    # [0:t0, 1:tau, 2:tx1, 3:tx2, 4:gam, 5:psi, 6:dup, 7:inv_p, 8:hot, 9:imb,
    #  10:flat, 11:comp_row, 12:span, 13:t0_low, 14:tau_low]
    def pred_one(p, x):
        t0_e = p[13] if (has_regime and x[11]) else p[0]
        tau_e = p[14] if (has_regime and x[11]) else p[1]
        return t0_e + rank_cost_us(
            x[0], x[3], x[1], x[2], x[4], x[5], x[6],
            tau_us=tau_e, tau_extra_us=p[2], tau_extra2_us=p[3],
            gamma_us=p[4], psi_us=p[5], dup_us=p[6],
            overlap_inv_p=p[7], hot_us=p[8],
            flat_us=p[10], flat_val=x[8],
            imbal_us=p[9], excess_rows=x[9],
            comp_row_us=p[11], span_us=p[12], span_cap=span_cap,
            comm_rows=x[12],
        )

    use_huber = robust_delta > 0.0
    d_sq = robust_delta * robust_delta if use_huber else 1.0
    inv_d_sq = (1.0 / d_sq) if use_huber else 1.0
    # Pre-unpack per-point terms for fast inline loss evaluation (bit-identical to rank_cost_us).
    fast_xs = [
        (x[0], x[1], x[2], x[3], max(0.0, x[4] - x[5]), x[5], x[6],
         1.0 / max(x[7], 1e-6), x[7], x[8], x[9], x[11], x[12],
         ((x[6] if x[6] < span_cap else span_cap) * (x[6] / x[3])) if (x[6] > 0.0 and x[3] > 0.0) else 0.0)
        for x in xs
    ]
    _sqrt = math.sqrt

    def loss(p):
        t0, tau, tx1, tx2, gam, psi, dup, inv_p, hot_c, imb_c, fl_c, cr_c, sp_c, t0_l, tau_l = p
        p_add = inv_p >= 0.999
        p_max = inv_p <= 0.02
        c_cont = 0.0 if p_max else (1.0 if p_add else inv_p)
        s = 0.0
        for x_idx, (e, kx1, kx2, rows, dup_in, u_in, hot, inv_y, y, fl_v, exc, is_low, c_rows, sp_f) in enumerate(fast_xs):
            if has_regime and is_low:
                t0_e, tau_e = t0_l, tau_l
            else:
                t0_e, tau_e = t0, tau
            comp = tau_e * e + tx1 * kx1 + tx2 * kx2
            if fl_c != 0.0 and fl_v != 0.0:
                comp += fl_c * fl_v
            if cr_c != 0.0 and rows > 0.0:
                comp += cr_c * rows
            if sp_c > 0.0 and sp_f > 0.0:
                strag = sp_c * sp_f
                if strag > comp:
                    comp = strag
            comm = gam * c_rows + psi * u_in + dup * dup_in
            if imb_c != 0.0 and exc > 0.0:
                comm += imb_c * exc
            # Real-GPU three-segment timeline (max + c_cont*min), zero p-norm.
            hi = comp if comp >= comm else comm
            lo = comp if comp <= comm else comm
            c = hi + c_cont * lo
            if hot_c > 0.0 and hot > 0.0:
                c += hot_c * hot
            err = (t0_e + c - y) * inv_y
            if use_huber:
                s += 2.0 * d_sq * (_sqrt(1.0 + err * err * inv_d_sq) - 1.0)
            else:
                s += err * err
            target = phase_xs[x_idx] if phase_guided else None
            if target is not None:
                # The canonical formula has no independent route-plan coefficient: t0
                # is the route/entry prediction.  GEMM and combine use the existing
                # post-span comp and communication terms, respectively.
                phase_pred = (t0_e, comp, comm)
                for pred_phase, target_phase in zip(phase_pred, target):
                    phase_err = (pred_phase - target_phase) / max(target_phase, 1e-6)
                    if use_huber:
                        phase_loss = 2.0 * d_sq * (
                            _sqrt(1.0 + phase_err * phase_err * inv_d_sq) - 1.0)
                    else:
                        phase_loss = phase_err * phase_err
                    s += phase_weight * phase_loss
        return s

    min_y = min(x[7] for x in xs)
    max_e = max(1.0, max(x[0] for x in xs))
    max_rows_x = max(xs, key=lambda x: x[3])
    max_kx_x = max(xs, key=lambda x: x[1])
    gam_hi = max(1e-4, (max_rows_x[7] - min_y * 0.4) / max(1.0, max_rows_x[3]))
    if gam_max is not None:
        gam_hi = min(gam_hi, float(gam_max))
    tau0 = max(tx1_lo, (min_y * 0.5) / max_e)
    tx_hi = max(tx1_lo, 1e-3, (max_kx_x[7] - tau0 * max_kx_x[0] - min_y * 0.4) / max(1.0, max_kx_x[1]))

    active = [0, 1]
    if fixed_t0 is not None:
        active.remove(0)
    if fixed_tau is not None:
        active.remove(1)
    if has_kx1:
        active.append(2)
    if has_kx2:
        active.append(3)
    if fixed_comm is None:
        active.append(4)
        if has_u:
            active.append(5)
        if has_dup:
            active.append(6)
    active.append(7)
    if has_hot:
        active.append(8)
    if has_imbal:
        active.append(9)
    if has_flat:
        active.append(10)
    if has_comp_row:
        active.append(11)
    if has_span:
        active.append(12)
    if has_regime:
        active.extend([13, 14])
    if fixed_t0 is not None:
        active = [i for i in active if i not in (0, 13)]
    if fixed_tau is not None:
        active = [i for i in active if i not in (1, 14)]

    hot_init = min(0.005, gam_hi * 0.3) if has_hot else 0.0
    cr_init = min(0.05, gam_hi * 0.4) if has_comp_row else 0.0
    sp_init = min(5.0, max(0.5, tau0 * 0.25)) if has_span else 0.0

    def _mk_init(t0, tau, tx1, tx2, g, ps, dp, ip, ht, imb, fl, cr, sp):
        tx1_c = max(tx1_lo, min(tau, tx1)) if has_kx1 else 0.0
        tau_c = max(tx1_c, tau)
        return [t0, tau_c, tx1_c, tx2 if has_kx2 else 0.0, g, ps, dp, ip,
                ht if has_hot else 0.0, imb if has_imbal else 0.0, fl if has_flat else 0.0,
                max(cr_lo, cr) if has_comp_row else 0.0, sp if has_span else 0.0,
                t0 if has_regime else 0.0, tau_c if has_regime else 0.0]

    inits = []
    ip_grid = (1.0, 0.7, 0.45, max(inv_p_min, 0.25)) if inv_p_min >= 0.15 else (1.0, 0.6, 0.3, max(inv_p_min, 0.10))
    for inv_p0 in ip_grid:
        if fixed_comm is not None:
            g0, ps0, d0 = fixed_comm
            inits.append(_mk_init(min_y * 0.4, tau0, min(tau0, tx_hi), 0.3 * tau0,
                                  float(g0), float(ps0), float(d0), inv_p0, 0.0, 0.0, 0.0, cr_init, sp_init))
            if has_hot:
                inits.append(_mk_init(min_y * 0.4, tau0, min(tau0, tx_hi), 0.3 * tau0,
                                      float(g0), float(ps0), float(d0), inv_p0, hot_init, 0.0, 0.0, cr_init, sp_init))
        else:
            inits.append(_mk_init(min_y * 0.4, tau0, min(tau0, tx_hi), 0.3 * tau0,
                                  min(0.015, gam_hi * 0.3) if not has_comp_row else gam_hi * 0.3,
                                  0.0, 0.0, inv_p0, 0.0, 0.0, 0.0, cr_init, sp_init))
            inits.append(_mk_init(min_y * 0.4, tau0, 0.5 * tau0, 0.2 * tau0,
                                  gam_hi * 0.7, 0.0, 0.0, inv_p0, 0.0, 0.0, 0.0, cr_init * 0.25, sp_init))
            if has_hot:
                inits.append(_mk_init(min_y * 0.4, tau0, min(tau0, tx_hi), 0.3 * tau0,
                                      min(0.015, gam_hi * 0.3), 0.0, 0.0, inv_p0, hot_init, 0.0, 0.0, cr_init, sp_init))
            if has_comp_row:
                # Compute-dominant init (e.g. fixed-BM CDNA3 where per-rank rows dominate global comm)
                inits.append(_mk_init(min_y * 0.3, tau0, 0.5 * tau0, 0.1 * tau0,
                                      gam_hi * 0.05, 0.0, 0.0, inv_p0, 0.0, 0.0, 0.0, gam_hi * 0.6, sp_init))

    if fixed_t0 is not None or fixed_tau is not None:
        for ini in inits:
            if fixed_t0 is not None:
                ini[0] = float(fixed_t0)
                if has_regime:
                    ini[13] = float(fixed_t0)
            if fixed_tau is not None:
                ini[1] = float(fixed_tau)
                if has_regime:
                    ini[14] = float(fixed_tau)
                if has_kx1 and not sub64:
                    ini[2] = max(tx1_lo, min(ini[2], float(fixed_tau)))

    best_loss, best_p = 1e30, None
    enforce_tx1_le_tau = not sub64

    def _run_cd(p_init, fracs, max_iters):
        p = p_init[:]
        cur_loss = loss(p)
        for frac in fracs:
            for _ in range(max_iters):
                improved = False
                for idx in active:
                    floor_step = (1e-5 if idx in (4, 5, 6, 8, 9, 10, 11)
                                  else (0.02 if idx == 7 else (1e-2 if idx == 12 else 1e-3)))
                    delta = max(abs(p[idx]) * frac, floor_step)
                    for sgn in (-1.0, 1.0):
                        cand = p[:]
                        cand[idx] = max(0.0, cand[idx] + sgn * delta)
                        if idx == 2 and cand[2] < tx1_lo:
                            cand[2] = tx1_lo
                        if idx == 11 and cand[11] < cr_lo:
                            cand[11] = cr_lo
                        if idx == 4 and gam_max is not None:
                            cand[4] = min(float(gam_max), cand[4])
                        if idx == 7:
                            cand[7] = min(1.0, max(inv_p_min, cand[7]))
                        if enforce_tx1_le_tau and idx == 2 and cand[2] > cand[1]:
                            continue
                        if enforce_tx1_le_tau and idx == 1 and has_kx1 and cand[2] > cand[1]:
                            cand[2] = max(tx1_lo, cand[1])
                            if cand[1] < tx1_lo:
                                cand[1] = tx1_lo
                        l = loss(cand)
                        if l < cur_loss:
                            cur_loss = l
                            p = cand
                            improved = True
                if has_kx1 and fixed_comm is None:
                    d_tx = max(p[2] * frac, 0.02)
                    d_gam = d_tx / bm1
                    for sgn in (-1.0, 1.0):
                        cand = p[:]
                        cand[2] = cand[2] + sgn * d_tx
                        cand[4] = cand[4] - sgn * d_gam
                        if (cand[2] >= tx1_lo and (not enforce_tx1_le_tau or cand[2] <= cand[1])
                                and cand[4] >= 0.0 and (gam_max is None or cand[4] <= float(gam_max))):
                            l = loss(cand)
                            if l < cur_loss:
                                cur_loss = l
                                p = cand
                                improved = True
                if has_hot and fixed_comm is None:
                    d_hot = max(p[8] * frac, 1e-4)
                    for sgn in (-1.0, 1.0):
                        cand = p[:]
                        cand[8] = cand[8] + sgn * d_hot
                        cand[4] = cand[4] - sgn * d_hot
                        if cand[8] >= 0.0 and cand[4] >= 0.0 and (gam_max is None or cand[4] <= float(gam_max)):
                            l = loss(cand)
                            if l < cur_loss:
                                cur_loss = l
                                p = cand
                                improved = True
                if has_kx1 and has_flat:
                    d_tx = max(p[2] * frac, 0.02)
                    d_fl = d_tx / bm1
                    for sgn in (-1.0, 1.0):
                        cand = p[:]
                        cand[2] = cand[2] + sgn * d_tx
                        cand[10] = cand[10] - sgn * d_fl
                        if cand[2] >= tx1_lo and (not enforce_tx1_le_tau or cand[2] <= cand[1]) and cand[10] >= 0.0:
                            l = loss(cand)
                            if l < cur_loss:
                                cur_loss = l
                                p = cand
                                improved = True
                if has_comp_row and fixed_comm is None:
                    d_cr = max(max(p[11], p[4]) * frac, 1e-4)
                    for sgn in (-1.0, 1.0):
                        cand = p[:]
                        cand[11] = cand[11] + sgn * d_cr
                        cand[4] = cand[4] - sgn * d_cr
                        if cand[11] >= 0.0 and cand[4] >= 0.0 and (gam_max is None or cand[4] <= float(gam_max)):
                            l = loss(cand)
                            if l < cur_loss:
                                cur_loss = l
                                p = cand
                                improved = True
                if has_comp_row and has_kx1:
                    d_tx = max(p[2] * frac, 0.02)
                    d_cr = d_tx / bm1
                    for sgn in (-1.0, 1.0):
                        cand = p[:]
                        cand[2] = cand[2] + sgn * d_tx
                        cand[11] = cand[11] - sgn * d_cr
                        if cand[2] >= tx1_lo and (not enforce_tx1_le_tau or cand[2] <= cand[1]) and cand[11] >= 0.0:
                            l = loss(cand)
                            if l < cur_loss:
                                cur_loss = l
                                p = cand
                                improved = True
                if has_kx1 and has_kx2:
                    d_tx = max(max(p[2], p[3]) * frac, 0.02)
                    for sgn in (-1.0, 1.0):
                        cand = p[:]
                        cand[2] = cand[2] + sgn * d_tx
                        cand[3] = cand[3] - sgn * d_tx
                        if cand[2] >= tx1_lo and (not enforce_tx1_le_tau or cand[2] <= cand[1]) and cand[3] >= 0.0:
                            l = loss(cand)
                            if l < cur_loss:
                                cur_loss = l
                                p = cand
                                improved = True
                if not improved:
                    break
        return cur_loss, p

    # Polish every multi-start basin completely (inline loss makes full polish fast).
    for p0 in inits:
        cur_loss, p = _run_cd(p0, (0.35, 0.14, 0.05, 0.018, 0.005), 30)
        if cur_loss < best_loss:
            best_loss = cur_loss
            best_p = p

    # Only retain the 2-regime split if it actually reduces calibration error over single-regime.
    used_regime = has_regime
    if has_regime:
        p_single = best_p[:]
        p_single[13] = best_p[0]
        p_single[14] = best_p[1]
        if loss(p_single) <= best_loss * 1.01:
            used_regime = False
            best_p[13] = 0.0
            best_p[14] = 0.0

    names = ["t0", "tau", "tau_x1", "tau_x2", "gamma", "psi", "dup", "inv_p", "hot", "imbal"]
    if fit_flat:
        names.append("flat")
    dropped = [names[i] for i in range(len(names)) if i not in active]
    pred = [pred_one(best_p, x) for x in xs]
    rel = [(a - x[7]) / max(x[7], 1e-6) for a, x in zip(pred, xs)]
    out_tx1 = best_p[2] if has_kx1 else (min(best_p[1], float(tx1_min)) if tx1_min > 0.0 else 0.0)
    return dict(
        t0=best_p[0], tau=best_p[1], tau_x1=out_tx1, tau_x2=best_p[3],
        gamma=best_p[4], psi=best_p[5], dup=best_p[6], inv_p=best_p[7], hot=best_p[8],
        imbal=best_p[9], flat=best_p[10] if fit_flat else 0.0, plan=bool(plan),
        comp_row=best_p[11] if has_comp_row else 0.0,
        span=best_p[12] if has_span else 0.0,
        comm_mean_rows=bool(comm_mean_rows),
        adaptive_sub64=bool(sub64),
        regime_max_load=float(regime_max_load) if used_regime else 0.0,
        t0_low=best_p[13] if used_regime else 0.0,
        tau_low=best_p[14] if used_regime else 0.0,
        dropped=dropped,
        stats=dict(n=len(xs), rms_rel=math.sqrt(sum(r * r for r in rel) / len(rel)),
                   max_abs_rel=max(abs(r) for r in rel), form="roofline_pnorm"),
    )
