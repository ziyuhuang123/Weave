from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import math
from .tiles import (HW_AD_LUT_HI, HW_AD_LUT_LO, HW_AD_LUT_LEN, HW_TILE_LUT_LEN, select_tile_kind)
from ._model_amd_table import _select_amd_rows_py
from ._model_deploy_doc import (
    HW_COEFF_STRIDE, HW_FLAG_ADAPTIVE, HW_FLAG_ADDITIVE_RELOAD, HW_FLAG_HOSTBM,
    HW_FLAG_HOSTBM_COLD, HW_FLAG_PER_EXPERT, HW_FLAG_SPLIT, HW_FLAG_SYM_EPI_OVERLAP,
    HW_FLAG_UNIFIED_TILE, HW_META_HEADER, HW_META_STRIDE, HwTable, _CPP_HW_ROWS, _check_rows_abi,
    _distinct_bms, _rows_abi_label
)
from ._model_hw_curve import host_block_m
from ._model_hwparams import HwParams
from ._model_profiles import HwProfile, Variant, _fsum
from ._model_rank_coeffs import _bm_column, _hw_predict_features
from ._model_sb_pack import pack_sb_table
from ._model_sb_select import _select_sb_rows_py, _select_sb_vec_py

def select_from_vec(vec: Sequence[int], num_experts: int, world: int,
                    hp: HwParams, hw: HwProfile, variants: Sequence[Variant],
                    dims: Dict[str, Any], guard_residual: float = 0.0,
                    scale: float = 1.0) -> Tuple[int, float, str]:
    """Runtime selection from the all-reduced routing vector (mirrors select_table_vec)."""
    if getattr(hp, "layout", "") == "sb":
        tab = pack_sb_table(hp, hw, variants, dims)
        idx, us, _ = _select_sb_vec_py(tab, vec, num_experts, world,
                                       guard_residual=guard_residual, scale=scale)
        return idx, us, tab.names[idx]
    if select_tile_kind(hp).name == "tiered5":
        return _amd_select_from_vec(vec, num_experts, world, hp, hw, variants, dims,
                                    guard_residual=guard_residual, scale=scale)
    from ..mega.features import reduce_routing_vec
    vals = vec.tolist() if hasattr(vec, "tolist") else list(vec)
    if scale != 1.0:
        vals = [int(v * scale + 0.5) for v in vals]
    bms = _distinct_bms(variants)
    rows = reduce_routing_vec(vals, num_experts, world, tuple(bms))
    nb = len(bms)
    epr = num_experts // max(1, world)
    feats = []
    for rk, r in enumerate(rows):
        f = dict(experts=int(r[0]), rows=int(r[1]),
                 k_tiles={bm: int(r[2 + i]) for i, bm in enumerate(bms)},
                 r_in=int(r[2 + nb]), u_in=int(r[3 + nb]), hot_rows=int(r[4 + nb]),
                 flat_rows=int(r[5 + nb]) if len(r) > 5 + nb else 0,
                 plan_pad=int(r[6 + nb]) if len(r) > 6 + nb else 0,
                 plan_tiles=int(r[7 + nb]) if len(r) > 7 + nb else 0,
                 hist=[int(x) for x in vals[rk * epr:(rk + 1) * epr]])
        feats.append(f)
    mean = _fsum(f["rows"] for f in feats) / max(1, len(feats))
    for f in feats:
        f["mean_rows"] = mean
    preds = [_hw_predict_features(v, feats, dims, hp, hw) for v in variants]
    idx = min(range(len(variants)), key=lambda i: preds[i])
    dname = next((i for i, v in enumerate(variants) if not v.env), None)
    if guard_residual > 0 and dname is not None and idx != dname:
        if preds[idx] > preds[dname] * (1.0 - guard_residual):
            idx = dname
    return idx, preds[idx], variants[idx].name

def _amd_select_from_vec(vec, num_experts, world, hp, hw, variants, dims,
                         guard_residual=0.0, scale=1.0):
    from ..mega.features import reduce_routing_vec, rows_to_feature_dicts
    vals = vec.tolist() if hasattr(vec, "tolist") else list(vec)
    if scale != 1.0:
        vals = [int(v * scale + 0.5) for v in vals]
    bms = _distinct_bms(variants)
    rows = reduce_routing_vec(vals, num_experts, world, tuple(bms))
    feats = rows_to_feature_dicts(rows, tuple(bms))
    preds = [_hw_predict_features(v, feats, dims, hp, hw) for v in variants]
    idx = min(range(len(variants)), key=lambda i: preds[i])
    dname = next((i for i, v in enumerate(variants) if not v.env), None)
    if guard_residual > 0 and dname is not None and idx != dname:
        if preds[idx] > preds[dname] * (1.0 - guard_residual):
            idx = dname
    return idx, preds[idx], variants[idx].name

def _select_hw_rows_py(table: HwTable, rows: Sequence[Sequence[int]],
                       default_block_m: int = -1, guard_residual: float = 0.0,
                       hists: Optional[Sequence[int]] = None, epr: int = 0) -> Tuple[int, float, float]:
    """Pure-Python packed-table selector, bit-for-bit identical to C++ select_hwmodel_core.

    Three-stage timeline only: there is no p-norm branch here (and none in the C++ twin).
    """
    if getattr(table, "layout", "") == "tiered5":
        return _select_amd_rows_py(table, rows, default_block_m, guard_residual)
    n_bm = len(table.bms)
    r_col = 2 + n_bm; u_col = 3 + n_bm; h_col = 4 + n_bm
    pad_col = 6 + n_bm; tile_col = 7 + n_bm
    params = table.params_buf; meta = table.meta_buf; adtab = table.adtab_buf
    bms = table.bms
    n_var = table.num_variants
    totals: List[float] = [0.0] * n_var
    best_idx = 0; best_us = math.inf
    ref_idx = -1; ref_us = math.inf
    min1 = math.inf; min2 = math.inf
    for v in range(n_var):
        po = v * HW_COEFF_STRIDE; mo = HW_META_HEADER + v * HW_META_STRIDE
        c1 = 2 + meta[mo]; c2 = 2 + meta[mo + 1]
        flags = meta[mo + 2]; ad_off = meta[mo + 3]; bm1_val = meta[mo + 4]
        n1 = meta[mo + 5]; n2 = meta[mo + 6]; C = meta[mo + 7]; ad_slots = meta[mo + 8]
        bm2_val = meta[mo + 9] if meta[mo + 9] > 0 else bm1_val
        adaptive = bool(flags & HW_FLAG_ADAPTIVE); split = bool(flags & HW_FLAG_SPLIT)
        hostbm = bool(flags & HW_FLAG_HOSTBM)
        hostbm_cold = bool(flags & HW_FLAG_HOSTBM_COLD)
        if ad_off < 0 or ad_slots <= 0:
            raise ValueError(f"invalid adtab metadata for variant {v}: ad_off={ad_off} ad_slots={ad_slots}")
        if hostbm_cold and (not hostbm or ad_slots != HW_AD_LUT_LEN):
            raise ValueError(f"invalid hostbm_cold table metadata: hostbm={hostbm} ad_slots={ad_slots}")
        need_ad = ad_off + ad_slots * HW_TILE_LUT_LEN + (ad_slots if hostbm_cold else 0)
        if need_ad > len(adtab):
            raise ValueError(f"truncated adtab for variant {v}: need={need_ad} > len={len(adtab)}")
        per_expert = bool(flags & HW_FLAG_PER_EXPERT)
        additive_reload = bool(flags & HW_FLAG_ADDITIVE_RELOAD)
        unified_tile = bool(flags & HW_FLAG_UNIFIED_TILE)
        sym_epi = bool(flags & HW_FLAG_SYM_EPI_OVERLAP)
        tau = params[po]; alpha_wave = params[po + 1]; wpass_us = params[po + 2]
        rho0 = params[po + 3]; kappa_l2_bytes = params[po + 4]; act_per_row = params[po + 5]
        phi = params[po + 6]; epi_per_row = params[po + 7]; scat_per_row = params[po + 8]
        pull_per_row = params[po + 9]; head_per_row = params[po + 10]
        t_head_fixed = params[po + 11]; hoff = params[po + 12]; c_cont = params[po + 13]
        tail_per_row = params[po + 14]; tail_hot = params[po + 15]
        m_first_cap = params[po + 16]; owner_comm = params[po + 17]; dedup = params[po + 18]
        wbytes = params[po + 19]; epr_f = params[po + 20]
        gamma_epi = params[po + 21]; rd_econc_cap = params[po + 22]; cold_exp_us = params[po + 23]
        use_pe = per_expert and (hists is not None) and (epr > 0) and (not split)
        use_pe_split = unified_tile and split and (hists is not None) and (epr > 0)
        worst = 0.0
        for j, r in enumerate(rows):
            n_act = float(r[0]); d_rows = float(r[1])
            d_rin = float(r[r_col]); d_uin = float(r[u_col]); d_hot = float(r[h_col])
            if adaptive:
                tiles = float(r[tile_col]); pad = float(r[pad_col])
                bm_eff = int(round(pad / tiles)) if tiles > 0 else bm1_val
                if bm_eff < HW_AD_LUT_LO: bm_eff = HW_AD_LUT_LO
                if bm_eff > HW_AD_LUT_HI: bm_eff = HW_AD_LUT_HI
                K = tiles
                slot = bm_eff - HW_AD_LUT_LO
            elif hostbm:
                bm_eff = host_block_m(d_rows / epr_f, int(epr_f))
                if bm_eff < HW_AD_LUT_LO: bm_eff = HW_AD_LUT_LO
                if bm_eff > HW_AD_LUT_HI: bm_eff = HW_AD_LUT_HI
                col = _bm_column(bms, bm_eff)
                K = float(r[col])
                slot = bm_eff - HW_AD_LUT_LO
            else:
                bm_eff = bm1_val
                K = float(r[c1])
                slot = 0
            slot_base = ad_off + slot * 256
            m_eff = int(round(d_rows / K)) if K > 0 else 1
            if m_eff < 1: m_eff = 1
            if m_eff > 256: m_eff = 256
            tt = adtab[slot_base + m_eff - 1]
            if split:
                J = int(r[c1]) * n1 + int(r[c2]) * n2
            else:
                J = int(K) * (n1 + n2)
            if J > 0:
                waves = (J + C - 1) // C
                q_wave = (C * waves) / J
                f_wave = 1.0 + alpha_wave * (q_wave - 1.0)
                if use_pe_split:
                    base = j * epr
                    w_sum = 0.0
                    for e in range(epr):
                        m_e = hists[base + e]
                        if m_e > 0:
                            q1 = m_e // bm1_val; r1 = m_e - q1 * bm1_val
                            q2 = m_e // bm2_val; r2 = m_e - q2 * bm2_val
                            t1 = float(q1) * adtab[ad_off + bm1_val - 1] + (adtab[ad_off + r1 - 1] if r1 > 0 else 0.0)
                            t2 = float(q2) * adtab[ad_off + 256 + bm2_val - 1] + (adtab[ad_off + 256 + r2 - 1] if r2 > 0 else 0.0)
                            w_sum += t1 * float(n1) + t2 * float(n2)
                    t_wave = (w_sum / float(C)) * f_wave
                elif use_pe:
                    base = j * epr
                    s_ktau = 0.0
                    if unified_tile:
                        ih_bm = adtab[slot_base + bm_eff - 1]
                        for e in range(epr):
                            m_e = hists[base + e]
                            if m_e > 0:
                                q_e = m_e // bm_eff
                                r_e = m_e - q_e * bm_eff
                                s_ktau += float(q_e) * ih_bm + (adtab[slot_base + r_e - 1] if r_e > 0 else 0.0)
                    else:
                        for e in range(epr):
                            m_e = hists[base + e]
                            if m_e > 0:
                                ke = (m_e + bm_eff - 1) // bm_eff
                                mm = m_e if m_e <= 256 else 256
                                s_ktau += float(ke) * adtab[slot_base + mm - 1]
                    t_wave = ((s_ktau * float(n1 + n2)) / float(C)) * f_wave
                else:
                    t_wave = (J / C) * tt * f_wave
            else:
                f_wave = 1.0
                t_wave = 0.0
            n_rd = (n_act if n_act < rd_econc_cap else rd_econc_cap) if rd_econc_cap > 0.0 else n_act
            w_act = n_rd * wbytes
            denom = w_act + kappa_l2_bytes
            rho = rho0 * w_act / denom if denom > 0 else 0.0
            if split:
                ex1 = float(r[c1]) - n_act
                if ex1 < 0.0: ex1 = 0.0
                ex2 = float(r[c2]) - n_act
                if ex2 < 0.0: ex2 = 0.0
                ex = (2.0 * ex1 + ex2) / 3.0
            else:
                ex = K - n_act
                if ex < 0.0: ex = 0.0
            t_wpass = n_act * wpass_us
            t_reload = ex * rho * wpass_us
            t_act = d_rows * act_per_row
            cold_us = adtab[ad_off + ad_slots * HW_TILE_LUT_LEN + slot] if hostbm_cold else cold_exp_us
            t_cold_exp = n_act * cold_us * f_wave if unified_tile else 0.0
            if sym_epi:
                t_gemm_comp = (t_wave + t_cold_exp + t_reload) * phi
                t_gemm_mem = t_wpass + t_reload + t_act
                t_gemm = t_gemm_comp if t_gemm_comp > t_gemm_mem else t_gemm_mem
            elif additive_reload:
                t_w_add = t_wave + t_reload
                t_base_mem = t_wpass + t_act
                t_gemm = t_w_add if t_w_add > t_base_mem else t_base_mem
            else:
                t_mem = t_wpass + t_reload + t_act
                t_gemm = t_wave if t_wave > t_mem else t_mem
            if not unified_tile:
                j_hot = ((int(d_hot) + bm_eff - 1) // bm_eff) * (n1 + n2) if d_hot > 0 else 0
                if j_hot > 0:
                    if use_pe:
                        mh = int(d_hot) if int(d_hot) <= 256 else 256
                        tau_hot = adtab[slot_base + mh - 1]
                    else:
                        tau_hot = tt
                    t_strag = ((j_hot + C - 1) // C) * tau_hot
                    if t_strag > t_gemm: t_gemm = t_strag
            d_in = d_uin if dedup > 0 else d_rin
            m_out = d_rin if per_expert else d_in
            m_first = d_in if d_in < m_first_cap else m_first_cap
            t_head = t_head_fixed + m_first * head_per_row
            t_pull_rem = (d_in - m_first) * pull_per_row
            t_scat = m_out * scat_per_row
            g_tot = (t_gemm + d_rows * epi_per_row) if sym_epi else (t_gemm * phi + d_rows * epi_per_row)
            if owner_comm > 0:
                comp = g_tot + hoff
                comm = t_pull_rem + t_scat
            elif sym_epi:
                gmx = g_tot if g_tot >= t_scat else t_scat
                gmn = g_tot if g_tot < t_scat else t_scat
                comp = gmx + gamma_epi * gmn
                comm = t_pull_rem
            else:
                comp = g_tot + t_scat
                comm = t_pull_rem
            mx = comp if comp >= comm else comm
            mn = comp if comp < comm else comm
            t_mid = mx + c_cont * mn
            t_tail = d_rows * tail_per_row + tail_hot * d_hot
            total_j = t_head + t_mid + t_tail
            if total_j > worst: worst = total_j
        totals[v] = worst
        if worst < best_us:
            best_us = worst; best_idx = v
        if table.default_idx >= 0:
            if v == table.default_idx and worst < ref_us:
                ref_us = worst; ref_idx = v
        elif default_block_m > 0 and bm1_val == default_block_m and worst < ref_us:
            ref_us = worst; ref_idx = v
        if worst < min1:
            min2 = min1; min1 = worst
        elif worst < min2:
            min2 = worst
    if guard_residual > 0.0 and ref_idx >= 0 and best_idx != ref_idx and ref_us > 0.0:
        if best_us > ref_us * (1.0 - guard_residual):
            best_idx, best_us = ref_idx, ref_us
    margin = ((min2 - best_us) / best_us if best_us > 0.0 else math.inf) if n_var > 1 else math.inf
    return best_idx, best_us, margin

def select_hw_table_rows(table: HwTable, rows: Sequence[Sequence[int]],
                         default_block_m: Optional[int] = None,
                         guard_residual: float = 0.0,
                         hists: Optional[Sequence[int]] = None,
                         hist_epr: int = 0) -> Tuple[int, float, float]:
    """Rows-form twin of ``select_hw_table_vec``, for calibration and C++/Python parity.

    Takes the already-reduced per-rank feature matrix instead of the flat routing vector, so
    the offline study and the parity tests can drive the C++ rows entry point
    (``_C.select_hwmodel_from_rows``) against this reference. The runtime hot path uses the
    vec form; this one is not called per step.

    A per-expert-curve candidate needs the expert histogram, which the reduced rows do not
    carry.  ``hists`` / ``hist_epr`` supply it; without them an exact replay is impossible
    and this refuses rather than silently scoring a different (hist-free) curve.
    """
    # One gate for all three layouts (FixedBM / Tiered5 / Scheme B): packed world and
    # the full 18+n_bm row width, checked before any of them indexes a column.
    _check_rows_abi(table, rows, _rows_abi_label(table))
    if getattr(table, "layout", "") == "tiered5":
        if not rows:
            raise ValueError("empty feature matrix")
        world = len(rows)
        packed_world = int(getattr(table, "world", 0) or 0)
        if packed_world > 0 and world != packed_world:
            raise ValueError(
                f"select_hw_table_rows: tiered5 rows world={world} does not match the "
                f"packed table world={packed_world}")
        packed_epr = int(getattr(table, "epr", 0) or 0)
        if hists is not None or int(hist_epr) != 0:
            # Tiered5 params_buf[20] is another coefficient (owner_comm), not epr.
            # Validate against the real packed epr and require the complete pair.
            expected_epr = packed_epr
            if (expected_epr <= 0 or hists is None or int(hist_epr) != expected_epr
                    or len(hists) != world * expected_epr):
                raise ValueError(
                    "select_hw_table_rows: tiered5 histogram ABI requires hist_epr="
                    f"{expected_epr} and len(hists)={world * expected_epr} "
                    f"(got hists={'None' if hists is None else len(hists)}, "
                    f"hist_epr={int(hist_epr)})"
                )
        return _select_amd_rows_py(table, rows, int(default_block_m) if default_block_m is not None else -1,
                                   float(guard_residual))
    if getattr(table, "curve_buf", None) is not None:
        return _select_sb_rows_py(table, rows, default_block_m, guard_residual,
                                  hists=hists, hist_epr=int(hist_epr))
    if not rows:
        raise ValueError("empty feature matrix")
    def_bm = int(default_block_m) if default_block_m is not None else -1
    needs_hist = any(int(table.meta_buf[HW_META_HEADER + v * HW_META_STRIDE + 2]) & HW_FLAG_PER_EXPERT
                     for v in range(table.num_variants))
    if needs_hist:
        # The per-expert curve is indexed by experts-per-rank.  A wrong hist_epr (0
        # disables the curve silently; expected-1 shifts every lane) drifts the pick
        # instead of failing, so require the exact epr the table was packed with and a
        # histogram of exactly world * epr entries.
        expected_epr = int(table.params_buf[20])
        if (hists is None or int(hist_epr) != expected_epr
                or len(hists) != len(rows) * expected_epr):
            raise ValueError(
                "select_hw_table_rows: a per-expert-curve candidate requires the expert "
                f"histogram with hist_epr={expected_epr} and len(hists)={len(rows) * expected_epr} "
                f"(got hists={'None' if hists is None else len(hists)}, hist_epr={int(hist_epr)}); "
                "pass hists= and hist_epr= (or use select_hw_table_vec, which carries them) "
                "for an exact replay")
    if _CPP_HW_ROWS is not None:
        return _CPP_HW_ROWS([list(map(int, r)) for r in rows], table.params_buf, table.meta_buf,
                            table.adtab_buf, list(table.bms), table.num_variants, len(table.bms),
                            table.default_idx, def_bm, float(guard_residual),
                            None if hists is None else [int(h) for h in hists], int(hist_epr))
    return _select_hw_rows_py(table, rows, def_bm, float(guard_residual),
                              hists=hists, epr=int(hist_epr))
