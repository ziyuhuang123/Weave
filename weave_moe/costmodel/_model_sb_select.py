from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import math
from ._model_deploy_doc import _check_rows_abi
from ._model_sb_pack import (
    C_BHEAD, C_BIN, C_BM2, C_BOUT, C_COLD2, C_CURVE1, C_CURVE2, C_PHI, C_VHEAD, SB_COEFF_STRIDE,
    SB_CURVE_META_STRIDE, SB_FLAG_BASE, SB_FLAG_COMM, SB_FLAG_FUSED, SB_FLAG_HBM, SB_FLAG_TASKQ,
    SB_META_STRIDE, SbTable
)

def _scan(hist: Sequence[int], cid: int, rho: float, m_max: int,
          curve_buf: Any, curve_meta: Any, num_sms: float) -> Tuple[float, float, float]:
    """Return (rho-linear phase wall, row-blocks, wave factor) for one curve."""
    off = cid * 2 * (m_max + 1)
    bm = int(curve_meta[cid * SB_CURVE_META_STRIDE])
    bn = int(curve_meta[cid * SB_CURVE_META_STRIDE + 1])
    n_cols = int(curve_meta[cid * SB_CURVE_META_STRIDE + 2])
    nblk = max(1, int(math.ceil(n_cols / float(bn))))
    extra_off = off + (m_max + 1)
    kg = 0
    tsum = 0.0
    for m in hist:
        mi = int(m)
        if mi <= 0:
            continue
        mm = mi if mi <= m_max else m_max
        kg += int(math.ceil(mi / float(bm)))
        tsum += curve_buf[off + mm] + rho * curve_buf[extra_off + mm]
    if kg == 0:
        return 0.0, 0.0, 1.0
    j = float(kg) * float(nblk)
    q = float(num_sms) * math.ceil(j / float(num_sms)) / j
    return tsum, float(kg), q

def _predict_vec_terms(table: SbTable, vals: Sequence[int], E: int, W: int) -> List[Dict[str, Any]]:
    """Per-rank Scheme B decomposition of every variant (no guards).

    This is the SINGLE production evaluator: ``_predict_vec`` derives its prediction from
    these terms, so an explanation built from them satisfies
    ``terms.predicted_us == predicted_us`` bit-for-bit (the whole-op time is the max over
    ranks of the per-rank ``total``).  Each entry carries ``predicted_us``,
    ``bottleneck_rank`` and a ``per_rank`` list of term dicts keyed by the explain
    ``TERM_KEYS`` (the hwmodel-only terms are 0.0 on the Scheme B timeline).
    """
    epr = E // W
    gp = table.gparams
    c_cont, alpha, s_sm, t0 = gp[0], gp[1], gp[2], gp[3]
    gemm_scale, hbm_mult, taskq_gain = gp[4], gp[5], gp[6]
    rho0, kappa, c_l2, w_act, num_sms = gp[9], gp[10], gp[11], gp[12], gp[13]
    hb_a, hb_o, c_str = gp[14], gp[15], gp[16]
    m_max = int(table.gints[2])
    out: List[Dict[str, Any]] = []
    for v in range(table.num_variants):
        po = v * SB_COEFF_STRIDE
        c1 = int(table.params_buf[po + C_CURVE1])
        c2 = int(table.params_buf[po + C_CURVE2])
        bm2 = table.params_buf[po + C_BM2]
        flags = int(table.meta_buf[v * SB_META_STRIDE + 2])
        dedup = bool(table.meta_buf[v * SB_META_STRIDE + 4])
        phi = max(0.2, min(1.0, 1.0 - s_sm * table.params_buf[po + C_PHI]))
        b_in = max(1.0, table.params_buf[po + C_BIN])
        b_out = max(1.0, table.params_buf[po + C_BOUT])
        b_head = max(1.0, table.params_buf[po + C_BHEAD])
        vhead = table.params_buf[po + C_VHEAD]
        cold2 = table.params_buf[po + C_COLD2]
        worst = 0.0
        worst_j = 0
        per_rank: List[Dict[str, Any]] = []
        for j in range(W):
            hist = vals[j * epr:(j + 1) * epr]
            n_act = 0
            hot = 0
            for m in hist:
                if m > 0:
                    n_act += 1
                    if m > hot:
                        hot = int(m)
            rho = rho0 * (w_act * n_act) / max(1e-9, w_act * n_act + kappa * c_l2)
            t1, kg1, q1 = _scan(hist, c1, rho, m_max, table.curve_buf, table.curve_meta, num_sms)
            tg = t1 * (1.0 + alpha * (q1 - 1.0))
            if c2 >= 0 and not (flags & SB_FLAG_FUSED):
                t2, kg2, q2 = _scan(hist, c2, rho, m_max, table.curve_buf, table.curve_meta, num_sms)
                tg += t2 * (1.0 + alpha * (q2 - 1.0))
            tg *= gemm_scale
            if (flags & SB_FLAG_TASKQ) and taskq_gain != 0.0:
                tg = max(0.8 * tg, tg - taskq_gain * n_act)
            d_in = float(vals[E + j])
            u_in = float(vals[E + W + j])
            m_out = u_in if dedup else d_in
            m_first = min(d_in, vhead) if vhead > 0 else 0.0
            t_head = t0 + m_first * hb_a / b_head
            t_pull = max(0.0, d_in - m_first) * hb_a / b_in
            t_scat = m_out * hb_o / b_out
            if flags & SB_FLAG_HBM:
                t_scat *= hbm_mult
            if flags & SB_FLAG_COMM:
                comp = tg * phi
                comm = t_pull + t_scat
            else:
                comp = tg * phi + t_scat
                comm = t_pull
            mid = max(comp, comm) + c_cont * min(comp, comm)
            if hot > bm2:
                mid += c_str * cold2
            total = t_head + mid
            bn = "compute" if comp > comm else ("communicate" if comm > comp else "balanced")
            per_rank.append({
                "T_mma_mem": 0.0, "T_wpass": 0.0, "T_act": 0.0, "T_store": 0.0,
                "T_mma_tc": tg, "T_epi": 0.0, "T_comp": comp, "T_pull": t_pull,
                "T_scat": t_scat, "T_hoff": 0.0, "T0": t_head,
                "T_comm": comm, "T_mid": mid, "predicted_us": total,
                "bottleneck": bn, "rows": d_in, "tiles": float(kg1),
            })
            if total > worst:
                worst = total
                worst_j = j
        out.append({"predicted_us": worst, "bottleneck_rank": worst_j, "per_rank": per_rank})
    return out

def _predict_vec(table: SbTable, vals: Sequence[int], E: int, W: int) -> List[float]:
    """Predicted whole-op time of every variant (max over ranks), no guards."""
    return [d["predicted_us"] for d in _predict_vec_terms(table, vals, E, W)]

def _select_sb_vec_py(table: SbTable, vec: Any, num_experts: int, world: int,
                      guard_residual: float = 0.0, scale: float = 1.0) -> Tuple[int, float, float]:
    """Python reference of the packed Scheme B selector (bit-identical to C++)."""
    vals = vec.tolist() if hasattr(vec, "tolist") else list(vec)
    if scale != 1.0:
        vals = [int(v * scale + 0.5) for v in vals]
    E, W = int(num_experts), max(1, int(world))
    preds = _predict_vec(table, vals, E, W)
    if not preds:
        return -1, 0.0, 0.0
    knob_guard = float(table.guards[1]) if len(table.guards) > 1 else 0.0
    best_base = -1
    best_base_us = float("inf")
    for v in range(table.num_variants):
        flags = int(table.meta_buf[v * SB_META_STRIDE + 2])
        if flags & SB_FLAG_BASE and preds[v] < best_base_us:
            best_base, best_base_us = v, preds[v]
    idx = min(range(len(preds)), key=lambda i: preds[i])
    us = preds[idx]
    if best_base >= 0 and idx != best_base and best_base_us > 0:
        if (best_base_us - us) / best_base_us < knob_guard:
            idx, us = best_base, best_base_us
    if table.default_idx >= 0 and idx != table.default_idx and guard_residual > 0:
        d_us = preds[table.default_idx]
        if us > d_us * (1.0 - guard_residual):
            idx, us = table.default_idx, d_us
    return idx, us, 0.0

def select_sb_table_vec(table: SbTable, cpu_vec: Any, num_experts: int, world: int,
                        default_block_m: Optional[int] = None,
                        guard_residual: float = 0.0, scale: float = 1.0) -> Tuple[int, float, float]:
    """Fused Scheme B selector (C++ `_C.select_sbmodel_from_vec` when compiled, else Python)."""
    try:
        from .. import _C
    except (ImportError, ValueError):
        _C = None
    cpp_fn = None if (_C is None or getattr(_C, "_weave_rocm_stub", False)) else getattr(_C, "select_sbmodel_from_vec", None)
    gr = float(guard_residual)
    kg = float(table.guards[1]) if len(table.guards) > 1 else 0.0
    sc = float(scale)
    if cpp_fn is not None:
        t = cpu_vec
        if not hasattr(t, "is_cpu"):
            try:
                import torch
                t = torch.tensor(list(cpu_vec), dtype=torch.int32, device="cpu")
            except (ImportError, AttributeError):
                t = None
        if t is not None and getattr(t, "is_cpu", False):
            return cpp_fn(t, int(num_experts), int(world),
                          table.params_buf, table.meta_buf, table.curve_buf, table.curve_meta,
                          table.gparams, table.gints, table.default_idx, gr, kg, sc)
    return _select_sb_vec_py(table, cpu_vec, num_experts, world, guard_residual=gr, scale=sc)

def _select_sb_rows_py(table: Any, rows: Sequence[Sequence[int]],
                       default_block_m: Optional[int] = None,
                       guard_residual: float = 0.0,
                       hists: Optional[Sequence[int]] = None,
                       hist_epr: int = 0) -> Tuple[int, float, float]:
    """Scheme B rows selector: reconstruct the all-reduced vec and reuse the production eval.

    The reduced rows carry ``r_in`` / ``u_in`` but not the per-expert histogram the
    Scheme B curves scan.  ``hists`` / ``hist_epr`` supply it; together they rebuild the
    exact ``[hist(E), r_in(W), u_in(W)]`` vector ``select_sb_table_vec`` consumes, so the
    rows form selects identically to the vec form instead of raising.
    """
    if not rows:
        raise ValueError("empty feature matrix")
    world = len(rows)
    packed_world = int(getattr(table, "world", 0) or 0)
    packed_epr = int(getattr(table, "epr", 0) or 0)
    if packed_world > 0 and world != packed_world:
        raise ValueError(
            f"Scheme B rows selector: world={world} does not match the packed table "
            f"world={packed_world}")
    if hists is None:
        raise ValueError(
            "Scheme B rows selector requires hists= and hist_epr= (the reduced rows carry "
            "no per-expert histogram); use select_sb_table_vec, which carries them")
    epr = int(hist_epr)
    if packed_epr > 0:
        expected_epr = packed_epr
    else:
        expected_epr = epr
    E = len(hists)
    if expected_epr <= 0 or epr != expected_epr:
        raise ValueError(
            f"Scheme B rows selector requires hist_epr==packed epr ({expected_epr}) "
            f"(got hist_epr={epr}, len(hists)={E}, world={world})")
    if E != world * expected_epr:
        raise ValueError(
            f"Scheme B rows selector requires len(hists)==world*epr "
            f"({world * expected_epr}) (got hist_epr={epr}, len(hists)={E}, world={world})")
    # reduce_routing_vec row: [experts, rows, *k_tiles(n_bm), r_in, u_in, hot, flat,
    # pad, tiles, *tiers(5), *firsts(5)] -> 18 + n_bm columns, with n_bm PACKED.
    n_bm = _check_rows_abi(table, rows, "Scheme B rows selector")
    r_in = [int(r[2 + n_bm]) for r in rows]
    u_in = [int(r[3 + n_bm]) for r in rows]
    vec = [int(h) for h in hists] + r_in + u_in
    return _select_sb_vec_py(table, vec, E, world, guard_residual=float(guard_residual))
