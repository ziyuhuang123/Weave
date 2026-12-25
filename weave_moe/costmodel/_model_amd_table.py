from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import array
import math
import weakref
from ._model_amd_timeline import _variant_constants
from ._model_deploy_doc import (
    HW_META_HEADER, HW_META_MAGIC, HwTable, _HW_I32_TYPECODE, _distinct_bms, _packed_world_epr
)
from ._model_hwparams import HwParams
from ._model_profiles import HwProfile, Variant

AMD_COEFF_STRIDE = 32
AMD_META_STRIDE = 5
AMD_FLAG_ADAPTIVE = 1 << 0
AMD_FLAG_OWNER_COMM = 1 << 1

def _pack_amd_table(hp: HwParams, hw: HwProfile, variants: Sequence[Variant],
                    dims: Dict[str, Any]) -> HwTable:
    bms = tuple(_distinct_bms(variants))
    bm_idx = {bm: i for i, bm in enumerate(bms)}
    world, epr = _packed_world_epr(dims)
    params = array.array("d")
    meta = array.array(_HW_I32_TYPECODE, (HW_META_MAGIC, world, epr, len(bms)))
    adtab = array.array("d")
    names: List[str] = []
    default_idx = -1
    for v in variants:
        names.append(v.name)
        if not v.env and default_idx < 0:
            default_idx = len(names) - 1
        c = _variant_constants(v, dims, hp, hw)
        bm1 = int(v.block_m); bm2 = int(v.bm2())
        adaptive = c["adaptive"]
        ad_off = 0
        if adaptive:
            ad_off = len(adtab)
            af1, ae1, af2, ae2 = c["ad_lut"]
            for arr in (af1, ae1, af2, ae2):
                adtab.extend(arr)
            tf1 = te1 = tf2 = te2 = 0.0
        else:
            tf1, te1, tf2, te2 = c["fixed"]
        owner_comm = 1.0 if c["owner"] != "epi" else 0.0
        params.extend((tf1, te1, tf2, te2,
                       c["t_wp"], 0.0, c["act_row"], c["e_conc_cap"],
                       c["N1"], c["N2"], c["C"],
                       c["rho0"], c["kappa_norm"], c["alpha"], c["c_cont"],
                       c["psi"], c["scat_row"], c["epi_row"], c["factor"], c["hoff"],
                       owner_comm, c["t0"], c["head_rows"], c["t_tail"], c["combine_row"],
                       float(bm1), float(bm2), 1.0 if adaptive else 0.0,
                       c["gamma_epi"], c["cold_exp_w"], c["psi_head"], 0.0))
        flags = ((AMD_FLAG_ADAPTIVE if adaptive else 0)
                 | (AMD_FLAG_OWNER_COMM if owner_comm else 0))
        meta.extend((bm_idx[bm1], bm_idx[bm2], flags, ad_off, bm1))
    return HwTable(bms=bms, names=tuple(names), params_buf=params, meta_buf=meta,
                   adtab_buf=adtab, num_variants=len(names), default_idx=default_idx,
                   layout="tiered5", world=world, epr=epr)

def _amd_constants_from_params(params, meta, adtab, v: int) -> Dict[str, Any]:
    po = v * AMD_COEFF_STRIDE; mo = HW_META_HEADER + v * AMD_META_STRIDE
    flags = meta[mo + 2]; ad_off = meta[mo + 3]
    adaptive = bool(flags & AMD_FLAG_ADAPTIVE)
    owner = "comm" if (flags & AMD_FLAG_OWNER_COMM) else "epi"
    fixed = (params[po], params[po + 1], params[po + 2], params[po + 3])
    ad_lut = None
    if adaptive:
        af1 = list(adtab[ad_off:ad_off + 5]); ae1 = list(adtab[ad_off + 5:ad_off + 10])
        af2 = list(adtab[ad_off + 10:ad_off + 15]); ae2 = list(adtab[ad_off + 15:ad_off + 20])
        ad_lut = (af1, ae1, af2, ae2)
    return dict(adaptive=adaptive, fixed=fixed, ad_lut=ad_lut,
                bm1=int(params[po + 25]), bm2=int(params[po + 26]),
                t_wp=params[po + 4], act_row=params[po + 6], e_conc_cap=params[po + 7],
                N1=params[po + 8], N2=params[po + 9], C=params[po + 10],
                rho0=params[po + 11], kappa_norm=params[po + 12],
                alpha=params[po + 13], c_cont=params[po + 14], gamma_epi=params[po + 28],
                cold_exp_w=params[po + 29],
                psi=params[po + 15], psi_head=params[po + 30], scat_row=params[po + 16],
                epi_row=params[po + 17],
                factor=params[po + 18], hoff=params[po + 19], owner=owner,
                t0=params[po + 21], head_rows=params[po + 22], t_tail=params[po + 23],
                combine_row=params[po + 24])

_AMD_FAST_CACHE: Dict[int, Tuple[Any, Tuple[Any, ...]]] = {}

def _amd_fast_variants(table: HwTable) -> Tuple[Any, ...]:
    """Pre-unpack per-variant scalar tuples once per HwTable (0-bit identical to _rank_total)."""
    tid = id(table)
    ent = _AMD_FAST_CACHE.get(tid)
    if ent is not None and ent[0]() is table:
        return ent[1]
    params = table.params_buf
    meta = table.meta_buf
    adtab = table.adtab_buf
    out = []
    for v in range(table.num_variants):
        po = v * AMD_COEFF_STRIDE
        mo = HW_META_HEADER + v * AMD_META_STRIDE
        c1 = 2 + meta[mo]
        c2 = 2 + meta[mo + 1]
        flags = meta[mo + 2]
        ad_off = meta[mo + 3]
        bm1_val = meta[mo + 4]
        adaptive = bool(flags & AMD_FLAG_ADAPTIVE)
        owner_comm = bool(flags & AMD_FLAG_OWNER_COMM)
        N1 = params[po + 8]
        N2 = params[po + 9]
        if adaptive:
            af1 = adtab[ad_off:ad_off + 5]
            ae1 = adtab[ad_off + 5:ad_off + 10]
            af2 = adtab[ad_off + 10:ad_off + 15]
            ae2 = adtab[ad_off + 15:ad_off + 20]
            wh_t = tuple(ae1[t] * N1 + ae2[t] * N2 for t in range(5))
            wc_t = tuple((0.0 if af1[t] < ae1[t] else af1[t] - ae1[t]) * N1
                         + (0.0 if af2[t] < ae2[t] else af2[t] - ae2[t]) * N2
                         for t in range(5))
            fixed = None
        else:
            tf1, te1, tf2, te2 = params[po], params[po + 1], params[po + 2], params[po + 3]
            d1 = 0.0 if tf1 < te1 else tf1 - te1
            d2 = 0.0 if tf2 < te2 else tf2 - te2
            wh_t = wc_t = None
            fixed = (te1, te2, N1, N2, d1 * N1 + d2 * N2)
        out.append((
            v, c1, c2, bm1_val, adaptive, owner_comm, wh_t, wc_t, fixed,
            N1 + N2, params[po + 10], params[po + 13], params[po + 29],
            params[po + 7], params[po + 11], params[po + 12], params[po + 4],
            params[po + 6], params[po + 18], params[po + 17], params[po + 16],
            params[po + 22], params[po + 21], params[po + 30], params[po + 15],
            params[po + 28], params[po + 19], params[po + 14], params[po + 24],
            params[po + 23],
        ))
    res = tuple(out)
    if len(_AMD_FAST_CACHE) >= 256:
        _AMD_FAST_CACHE.clear()
    _AMD_FAST_CACHE[tid] = (weakref.ref(table, lambda _r, k=tid: _AMD_FAST_CACHE.pop(k, None)), res)
    return res

def _select_amd_rows_py(table: HwTable, rows: Sequence[Sequence[int]],
                        default_block_m: int = -1, guard_residual: float = 0.0
                        ) -> Tuple[int, float, float]:
    if not rows:
        raise ValueError("empty feature matrix")
    n_bm = len(table.bms)
    r_col = 2 + n_bm
    u_col = 3 + n_bm
    tier_col = 8 + n_bm
    first_col = 13 + n_bm
    n_var = table.num_variants
    def_idx = table.default_idx
    specs = _amd_fast_variants(table)
    has_adaptive = any(s[4] for s in specs)
    r_info = []
    for r in rows:
        if has_adaptive and len(r) < first_col + 5:
            raise ValueError(
                "select_hw_table_rows: tiered5 adaptive rows require full 18+n_bm width "
                "(tiers/firsts); short rows are refused")
        n_act = float(r[0])
        d_rows = float(r[1])
        d_rin = float(r[r_col])
        d_uin = float(r[u_col])
        if has_adaptive:
            r_info.append((
                r, n_act, d_rows, d_rin, d_uin,
                float(r[tier_col]), float(r[tier_col + 1]), float(r[tier_col + 2]),
                float(r[tier_col + 3]), float(r[tier_col + 4]),
                float(r[first_col]), float(r[first_col + 1]), float(r[first_col + 2]),
                float(r[first_col + 3]), float(r[first_col + 4]),
            ))
        else:
            r_info.append((r, n_act, d_rows, d_rin, d_uin,
                           0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    best_idx = 0
    best_us = math.inf
    ref_idx = -1
    ref_us = math.inf
    min1 = math.inf
    min2 = math.inf
    ceil = math.ceil
    for (v, c1, c2, bm1_val, adaptive, owner_comm, wh_t, wc_t, fixed,
         N12, C, alpha, cold_w, e_cap, rho0, kappa, t_wp, act_row, factor,
         epi_row, scat_row, head_cap, t0_c, psi_head, psi, gamma_epi,
         hoff, c_cont, combine_row, t_tail) in specs:
        worst = 0.0
        if adaptive:
            wh0, wh1, wh2, wh3, wh4 = wh_t
            wc0, wc1, wc2, wc3, wc4 = wc_t
        else:
            te1, te2, N1, N2, fc_d = fixed
        for (r, n_act, d_rows, d_rin, d_uin, t0, t1, t2, t3, t4,
             f0, f1, f2, f3, f4) in r_info:
            if adaptive:
                w_hot = (t0 * wh0 + t1 * wh1) + t2 * wh2 + t3 * wh3 + t4 * wh4
                w_cold = (f0 * wc0 + f1 * wc1) + f2 * wc2 + f3 * wc3 + f4 * wc4
                K = (t0 + t1) + t2 + t3 + t4
            else:
                K1 = float(r[c1])
                K2 = float(r[c2])
                w_hot = K1 * te1 * N1 + K2 * te2 * N2
                w_cold = n_act * fc_d
                K = (2.0 * K1 + K2) / 3.0
            J = K * N12
            if J > 0.0:
                w_waves = J / C
                q_wave = (ceil(J / C) if C > 0.0 else 0.0) / w_waves
                f_wave = 1.0 + alpha * (q_wave - 1.0)
            else:
                f_wave = 1.0
            t_hot = ((w_hot + cold_w * w_cold) / C) * f_wave
            e_conc = n_act if n_act < e_cap else e_cap
            p_miss = (rho0 * e_conc / (e_conc + kappa)) if e_conc > 0.0 else 0.0
            ex = K - n_act
            if ex < 0.0:
                ex = 0.0
            t_reload = ex * p_miss * t_wp
            t_mem = (n_act + ex * p_miss) * t_wp + d_rows * act_row
            t_comp_gemm = (t_hot + t_reload) * factor
            t_gemm = t_comp_gemm if t_comp_gemm >= t_mem else t_mem
            g_tot = t_gemm + epi_row * d_rows
            t_scat = scat_row * d_rin
            M_first = d_uin if d_uin < head_cap else head_cap
            head = t0_c + M_first * psi_head
            rem = d_uin - M_first
            if rem < 0.0:
                rem = 0.0
            t_pull = rem * psi
            comm = t_pull
            if not owner_comm:
                gmx = g_tot if g_tot >= t_scat else t_scat
                gmn = g_tot if g_tot < t_scat else t_scat
                comp = gmx + gamma_epi * gmn
            else:
                comp = g_tot + hoff
                comm = comm + t_scat
            mx = comp if comp >= comm else comm
            mn = comp if comp < comm else comm
            mid = mx + c_cont * mn
            total_j = head + mid + (d_rows * combine_row + t_tail)
            if total_j > worst:
                worst = total_j
        if worst < best_us:
            best_us = worst
            best_idx = v
        if def_idx >= 0:
            if v == def_idx and worst < ref_us:
                ref_us = worst
                ref_idx = v
        elif default_block_m > 0 and bm1_val == default_block_m and worst < ref_us:
            ref_us = worst
            ref_idx = v
        if worst < min1:
            min2 = min1
            min1 = worst
        elif worst < min2:
            min2 = worst
    if guard_residual > 0.0 and ref_idx >= 0 and best_idx != ref_idx and ref_us > 0.0:
        if best_us > ref_us * (1.0 - guard_residual):
            best_idx, best_us = ref_idx, ref_us
    margin = ((min2 - best_us) / best_us if best_us > 0.0 else math.inf) if n_var > 1 else math.inf
    return best_idx, best_us, margin

def _select_amd_vec(table: HwTable, cpu_vec: Any, num_experts: int, world: int,
                    default_block_m: Optional[int] = None,
                    guard_residual: float = 0.0, scale: float = 1.0) -> Tuple[int, float, float]:
    sc = float(scale)
    def_bm = int(default_block_m) if default_block_m is not None else -1
    gr = float(guard_residual)
    vec = cpu_vec
    if sc != 1.0:
        vals = cpu_vec.tolist() if hasattr(cpu_vec, "tolist") else list(cpu_vec)
        vec = [int(v * sc + 0.5) for v in vals]
    from ..mega.features import reduce_routing_vec
    rows = reduce_routing_vec(vec, int(num_experts), int(world), table.bms)
    return _select_amd_rows_py(table, rows, def_bm, gr)
