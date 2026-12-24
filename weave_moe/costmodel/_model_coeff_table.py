from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import array
import math
from ._model_op_select import cta0_env_for_profile
from ._model_profiles import HwProfile, OpProfile, _fsum

COEFF_STRIDE = 19
META_STRIDE = 5
FLAG_ADAPTIVE_PLAN = 1 << 0
FLAG_ADAPTIVE_SUB64 = 1 << 1
FLAG_GEMM2_SEPARATE = 1 << 2
FLAG_COMM_MEAN_ROWS = 1 << 3
FLAG_IS_DEFAULT = 1 << 4
_I32_TYPECODE = "i" if array.array("i").itemsize == 4 else "l"

def _resolve_cpp_selectors() -> Tuple[Any, Any]:
    """Bind optional compiled C++ fast selectors once at import time."""
    try:
        from .. import _C
    except (ImportError, ValueError):
        return None, None
    if _C is None or getattr(_C, "_weave_rocm_stub", False):
        return None, None
    return (getattr(_C, "select_variant_from_rows", None),
            getattr(_C, "select_variant_from_vec", None))

_CPP_SELECT_ROWS, _CPP_SELECT_VEC = _resolve_cpp_selectors()

def has_cpp_vec_selector() -> bool:
    return _CPP_SELECT_VEC is not None

@dataclass(frozen=True)
class CoeffTable:
    """Compact contiguous coefficient table packed once per ``(OpProfile, bms)``.

    ``params_buf`` (float64, length ``V * 19``) and ``meta_buf`` (int32, length ``V * 5``)
    implement PEP 3118 ``py::buffer`` so C++ ``select_variant_from_rows`` /
    ``select_variant_from_vec`` read them zero-copy without importing ``torch``.
    """
    bms: Tuple[int, ...]
    names: Tuple[str, ...]
    params_buf: Any            # array.array('d') of length V * COEFF_STRIDE
    meta_buf: Any              # array.array('i') of length V * META_STRIDE
    num_variants: int
    default_idx: int           # -1 if no compiled-default variant (env == {})
    has_switch_guard: bool

def pack_coeff_table(profile: OpProfile, bms: Sequence[int]) -> CoeffTable:
    """Pack an ``OpProfile`` into a compact flat ``CoeffTable`` for fast C++/Python selection."""
    if not profile.variants:
        raise ValueError("no candidate variant")
    bm_tuple = tuple(int(bm) for bm in bms)
    bm_idx = {bm: i for i, bm in enumerate(bm_tuple)}
    params = array.array("d")
    meta = array.array(_I32_TYPECODE)
    names: List[str] = []
    default_idx = -1
    has_guard = False

    for idx, v in enumerate(profile.variants):
        names.append(v.name)
        is_def = not v.env
        if is_def and default_idx < 0:
            default_idx = idx
        use_plan = bool(getattr(v, "adaptive_plan", False))
        sub64 = v.adaptive_sub64()
        sep = v.gemm2_separate() and not use_plan
        use_mean_comm = bool(getattr(v, "comm_mean_rows", False))
        c1 = bm_idx[int(v.block_m)]
        c2 = bm_idx[v.bm2()] if sep else c1
        qw = int(getattr(v, "tile_workers", 0) or 0)
        flags = (
            (FLAG_ADAPTIVE_PLAN if use_plan else 0)
            | (FLAG_ADAPTIVE_SUB64 if sub64 else 0)
            | (FLAG_GEMM2_SEPARATE if sep else 0)
            | (FLAG_COMM_MEAN_ROWS if use_mean_comm else 0)
            | (FLAG_IS_DEFAULT if is_def else 0)
        )
        sm = float(getattr(v, "switch_margin", 0.0) or 0.0)
        if not is_def and sm > 0.0:
            has_guard = True
        rms_rel = float((v.fit or {}).get("rms_rel", 0.0) or 0.0)
        span_cap = 256.0 if use_plan else float(int(v.block_m))
        params.extend((
            float(v.t0_us),
            float(v.tau_us),
            float(v.tau2()),
            float(v.tau_extra2_us or 0.0) if (sep or sub64) else 0.0,
            float(v.gamma_us),
            float(v.psi_us),
            float(v.dup_us),
            float(v.overlap_inv_p),
            float(v.hot_us),
            float(v.flat_us),
            float(getattr(v, "imbal_us", 0.0)),
            float(getattr(v, "comp_row_us", 0.0)),
            float(getattr(v, "span_us", 0.0)),
            span_cap,
            float(getattr(v, "regime_max_load", 0.0) or 0.0),
            float(getattr(v, "t0_low_us", 0.0)),
            float(getattr(v, "tau_low_us", 0.0)),
            sm,
            rms_rel,
        ))
        meta.extend((c1, c2, int(v.block_m), qw, flags))

    return CoeffTable(
        bms=bm_tuple,
        names=tuple(names),
        params_buf=params,
        meta_buf=meta,
        num_variants=len(names),
        default_idx=default_idx,
        has_switch_guard=(default_idx >= 0 and has_guard),
    )

def _select_table_rows_py(table: CoeffTable, rows: Sequence[Sequence[int]],
                          default_block_m: Optional[int] = None,
                          min_gain: Optional[float] = None) -> Tuple[int, float, float]:
    """Pure-Python flat-table selector bit-for-bit identical to C++ ``select_variant_core``."""
    n_bm = len(table.bms)
    r_col = 2 + n_bm
    u_col = 3 + n_bm
    h_col = 4 + n_bm
    flat_col = 5 + n_bm
    pad_col = 6 + n_bm
    tile_col = 7 + n_bm
    mean_rows = _fsum(r[1] for r in rows) / max(1, len(rows))
    params = table.params_buf
    meta = table.meta_buf
    n_var = table.num_variants
    def_bm = int(default_block_m) if default_block_m is not None else -1

    # High-block guard, identical to select_features and C++ select_variant_core:
    # when every active expert averages < 2 rows, tall tiles are almost pure padding.
    max_mean = 0.0
    any_active = False
    for r in rows:
        if r[0] > 0:
            any_active = True
            m = r[1] / float(r[0])
            if m > max_mean:
                max_mean = m
    narrow_only = False
    if any_active and max_mean < 2.0:
        narrow_only = any(meta[v * META_STRIDE + 2] <= 32 for v in range(n_var))

    totals: List[float] = [0.0] * n_var
    best_idx = 0
    best_us = math.inf
    ref_idx = -1
    ref_us = math.inf
    min1 = math.inf
    min2 = math.inf

    for v in range(n_var):
        po = v * COEFF_STRIDE
        mo = v * META_STRIDE
        c1 = 2 + meta[mo]
        c2 = 2 + meta[mo + 1]
        bm = meta[mo + 2]
        qw = meta[mo + 3]
        flags = meta[mo + 4]
        use_plan = bool(flags & FLAG_ADAPTIVE_PLAN)
        sub64 = bool(flags & FLAG_ADAPTIVE_SUB64)
        sep = bool(flags & FLAG_GEMM2_SEPARATE)
        use_mean_comm = bool(flags & FLAG_COMM_MEAN_ROWS)

        if narrow_only and bm > 32:
            totals[v] = math.inf
            continue

        t0 = params[po]
        tau = params[po + 1]
        tx1 = params[po + 2]
        tx2 = params[po + 3]
        gam = params[po + 4]
        psi = params[po + 5]
        dup = params[po + 6]
        inv_p = params[po + 7]
        hot_c = params[po + 8]
        flat_c = params[po + 9]
        imb_c = params[po + 10]
        comp_r = params[po + 11]
        span_c = params[po + 12]
        span_cap = params[po + 13]
        reg_cut = params[po + 14]
        t0_low = params[po + 15]
        tau_low = params[po + 16]

        p_add = inv_p >= 0.999
        p_max = inv_p <= 0.02
        c_cont = 0.0 if p_max else (1.0 if p_add else inv_p)

        worst = 0.0
        for r in rows:
            n_act = r[0]
            r_rows = r[1]
            has_ext = len(r) > tile_col
            if sub64:
                k1 = qw * ((r[c1] + qw - 1) // qw) if qw > 0 else r[c1]
                kx1 = k1 - n_act if k1 > n_act else 0
                pt = r[tile_col] if has_ext else 0
                kx2 = pt - n_act if pt > n_act else 0
                flat_v = 0
            elif use_plan:
                k1 = r[tile_col] if has_ext else 0
                kx1 = k1 - n_act if k1 > n_act else 0
                kx2 = 0
                flat_v = r[pad_col] if has_ext else 0
            else:
                k1 = qw * ((r[c1] + qw - 1) // qw) if qw > 0 else r[c1]
                kx1 = k1 - n_act if k1 > n_act else 0
                if sep:
                    k2 = qw * ((r[c2] + qw - 1) // qw) if qw > 0 else r[c2]
                    kx2 = k2 - n_act if k2 > n_act else 0
                else:
                    kx2 = 0
                flat_v = r[flat_col] if len(r) > flat_col else 0

            excess = r_rows - mean_rows if r_rows > mean_rows else 0.0
            use_low = reg_cut > 0.0 and n_act > 0 and (r_rows / float(n_act)) <= reg_cut
            t0_e = t0_low if use_low else t0
            tau_e = tau_low if use_low else tau

            comp = tau_e * n_act + tx1 * kx1 + tx2 * kx2
            if flat_c != 0.0 and flat_v != 0:
                comp += flat_c * flat_v
            if comp_r != 0.0 and r_rows > 0:
                comp += comp_r * r_rows
            hot_v = r[h_col]
            if span_c > 0.0 and hot_v > 0 and r_rows > 0:
                h_cap = hot_v if hot_v < span_cap else span_cap
                strag = span_c * h_cap * (hot_v / float(r_rows))
                if strag > comp:
                    comp = strag
            r_in = r[r_col]
            u_in = r[u_col]
            dup_in = r_in - u_in if r_in > u_in else 0.0
            c_rows = mean_rows if use_mean_comm else float(r_rows)
            comm = gam * c_rows + psi * u_in + dup * dup_in
            if imb_c != 0.0 and excess > 0.0:
                comm += imb_c * excess
            # Real-GPU three-segment timeline (max + c_cont*min), zero p-norm.
            hi = comp if comp >= comm else comm
            lo = comp if comp <= comm else comm
            c = hi + c_cont * lo
            if hot_c > 0.0 and hot_v > 0:
                c += hot_c * hot_v
            total_j = t0_e + c
            if total_j > worst:
                worst = total_j

        totals[v] = worst
        if worst < best_us:
            best_us = worst
            best_idx = v
        if def_bm > 0 and bm == def_bm and worst < ref_us:
            ref_us = worst
            ref_idx = v
        if worst < min1:
            min2 = min1
            min1 = worst
        elif worst < min2:
            min2 = worst

    has_sg = table.has_switch_guard
    default_excluded = False
    if narrow_only:
        has_sg = any(v != table.default_idx and params[v * COEFF_STRIDE + 17] > 0.0
                     and meta[v * META_STRIDE + 2] <= 32 for v in range(n_var))
        if 0 <= table.default_idx < n_var:
            default_excluded = meta[table.default_idx * META_STRIDE + 2] > 32
    if has_sg and 0 <= table.default_idx < n_var and not default_excluded:
        order = sorted(range(n_var), key=lambda i: totals[i])
        dcost = totals[table.default_idx]
        for i in order:
            if narrow_only and meta[i * META_STRIDE + 2] > 32:
                continue
            if i == table.default_idx:
                best_idx, best_us = i, totals[i]
                break
            mg = params[i * COEFF_STRIDE + 17]
            if mg <= 0.0 or totals[i] <= dcost * (1.0 - mg):
                best_idx, best_us = i, totals[i]
                break

    if def_bm > 0 and ref_idx >= 0 and meta[best_idx * META_STRIDE + 2] != def_bm and ref_us > 0.0:
        mg = min_gain
        if mg is None:
            mg = params[best_idx * COEFF_STRIDE + 18] + params[ref_idx * COEFF_STRIDE + 18]
            if mg <= 0.0:
                mg = 0.03
        if not (best_us <= ref_us * (1.0 - mg)):
            best_idx, best_us = ref_idx, ref_us

    margin = ((min2 - best_us) / best_us if best_us > 0.0 else math.inf) if n_var > 1 else math.inf
    return best_idx, best_us, margin

def select_table_rows(table: CoeffTable, rows: Sequence[Sequence[int]],
                      default_block_m: Optional[int] = None,
                      min_gain: Optional[float] = None) -> Tuple[int, float, float]:
    """Select ``(best_idx, best_us, margin)`` from feature rows using C++ when available."""
    if not rows:
        raise ValueError("empty feature matrix")
    if _CPP_SELECT_ROWS is not None:
        def_bm = int(default_block_m) if default_block_m is not None else -1
        mg = float(min_gain) if min_gain is not None else -1.0
        return _CPP_SELECT_ROWS(
            rows, table.params_buf, table.meta_buf,
            table.num_variants, len(table.bms), table.default_idx, def_bm, mg,
        )
    return _select_table_rows_py(table, rows, default_block_m=default_block_m, min_gain=min_gain)

def select_matrix(profile: OpProfile,
                  rows: Sequence[Sequence[int]],
                  bms: Tuple[int, ...],
                  hw: Optional[HwProfile] = None,
                  override_dir: Optional[Union[str, Path]] = None,
                  return_margin: bool = False,
                  default_block_m: Optional[int] = None,
                  min_gain: Optional[float] = None,
                  coeff_table: Optional[CoeffTable] = None,
                  skip_env: bool = False,
                  include_env: bool = True):
    """Select fastest variant directly from the integer feature matrix produced by
    ``reduce_routing_vec``: each row is
    ``[experts, rows, *k_tiles(bms), r_in, u_in, hot_rows[, flat_rows, plan_pad, plan_tiles]]``.

    Evaluates the exact same ``rank_cost_us`` formula, switching guard, and optional
    ``sgl_serving`` ``default_block_m``/``min_gain`` error-clearing guard as ``select_features``
    and the C++ selector. When ``include_env=False`` (or ``skip_env=True``), skips per-step
    env/CTA-0 path resolution.
    """
    if not profile.variants:
        raise ValueError("no candidate variant")
    if not rows:
        raise ValueError("empty feature matrix")

    table = coeff_table if coeff_table is not None else pack_coeff_table(profile, bms)
    best_idx, best_us, margin = select_table_rows(
        table, rows, default_block_m=default_block_m, min_gain=min_gain,
    )
    chosen = profile.variants[best_idx]
    if skip_env or not include_env:
        env: Dict[str, str] = {}
    else:
        env = dict(profile.base_env)
        env.update(chosen.env)
        cta0_env = cta0_env_for_profile(profile, chosen, hw=hw, override_dir=override_dir)
        if cta0_env:
            env.update(cta0_env)
    if return_margin:
        return env, chosen.name, best_us, margin
    return env, chosen.name, best_us
