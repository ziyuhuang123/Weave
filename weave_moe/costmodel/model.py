"""Unified Weave hardware cost model: packed coefficients + per-step routing features.

Current ``weave_moe/costmodel/`` layout:
  * ``model.py``     — L0 hardware profiles/coefficients, L1 variant packing, the
                       strict 18+n_bm Rows ABI validation/consumption and the unified
                       four-step timeline; the routing feature reducer lives in
                       ``weave_moe/mega/features.py`` and is imported lazily here.
  * ``tiles.py``     — FixedBM / Tiered5 tile-kind plugins (hot-tile curves and plans).
  * ``hwprobe.py``   — GPU micro-benchmark driver for ``hwprobe/mb.cu`` / ``mb.hip``.
  * ``gemmcurve.py`` — measured per-tile GEMM curve loader.
  * ``calibrate.py`` — offline profile calibration utilities.
  * ``selector.py``  — runtime selector glue (eager lockstep + verified capture pins).
  * ``explain.py``   — offline selection/term decomposition and CLI explain backend.
  * ``profiles/``    — shipped hw/gemm/hwmodel JSON profiles.

The per-rank timeline is the single four-step formula shared with
``csrc/common/routing_cost_core.hpp``:
  Step 1 T_hot (tile-kind measured curve) -> Step 2 T_GEMM -> Step 3 middle
  (T_head + T_pull/T_scat with epi/comm overlap) -> Step 4 tail,
  T_rank = T_head + T_mid + T_tail.
Packed HwTable meta buffers start with ``[HW_META_MAGIC, world, epr, n_bm]`` so
native Rows entrypoints can validate world/n_bm against the table they came from.

Pure Python core usable from the runtime selector, tests and offline analysis; ``model.py``
retains an optional lazy ``import torch`` only inside tensor-helper paths invoked when a
caller passes Python lists into the C++ binding fast paths.
"""

from __future__ import annotations

import array
import json
import math
import os
import re
import weakref
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
import statistics as _statistics
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
from .tiles import (FIXED_BM, TIERED5, HotPlan, TileKind, HW_AD_LUT_HI, HW_AD_LUT_LO,
                    HW_AD_LUT_LEN, HW_TILE_LUT_LEN, TIERS, select_tile_kind)

from ._model_op_formula import _kt as _op_kt
from ._model_hwparams import _scatter_owner as _hp_scatter_owner
from ._model_rank_coeffs import predict_rank_terms as _legacy_predict_rank_terms
from . import _model_rank_coeffs as _rc_mod

from ._model_profiles import (
    HW_SCHEMA, HW_MODEL_SCHEMA, OP_SCHEMA, _fsum, HwProfile, tuple_block_m, Variant,
    sm90_swap_ab_max_load, KERNEL_BASES, profile_kernel_base, OpProfile
)
from ._model_op_formula import (
    rank_histograms_from_global, rank_histograms_from_topk, Prediction, chosen_prediction,
    greedy_plan_counts, cap64_plan_counts, features_from_hists, features_from_topk, _quant_tiles,
    rank_cost_us, _variant_rank_cost, _op_predict_features, _gain_clears_error
)
from ._model_io import (
    default_cache_root, default_dir, bundled_dir, search_dirs, model_key, op_profile_path,
    resolve_op_profile_path, find_op_profile_path, hw_profile_path, resolve_hw_profile_path,
    find_hw_profile, missing_profile_warning, kernel_base_mismatch_warning, save_json,
    load_op_profile, load_hw_profile
)
from ._model_op_select import (
    cta0_jit_env, _load_cached_hw_for_op, cta0_env_for_profile, default_variant_name,
    guarded_order, select_features, _op_select, balanced_expected_features
)
from ._model_coeff_table import (
    COEFF_STRIDE, META_STRIDE, FLAG_ADAPTIVE_PLAN, FLAG_ADAPTIVE_SUB64, FLAG_GEMM2_SEPARATE,
    FLAG_COMM_MEAN_ROWS, FLAG_IS_DEFAULT, _I32_TYPECODE, _resolve_cpp_selectors,
    _CPP_SELECT_ROWS, _CPP_SELECT_VEC, has_cpp_vec_selector, CoeffTable, pack_coeff_table,
    _select_table_rows_py, select_table_rows, select_matrix
)
from ._model_grid_topk import (
    grid_topk, grid_topk_spread, grid_topk_comm, grid_topk_concentrated, grid_topk_skew,
    grid_topk_hotrank, _apportion, grid_topk_imbalanced, grid_topk_k_hot
)
from ._model_roofline_fit import (
    _ROOFLINE_GAMMA_ANCHOR_BM, _ROOFLINE_GAMMA_CAP_SLACK, _ROOFLINE_COMM_POOL_MIN_BM,
    _ROOFLINE_COMM_POOL_MIN_COUNT, _ROOFLINE_COMM_APPLY_MIN_BM, _ROOFLINE_TX1_FLOOR_MIN_BM,
    _ROOFLINE_TX1_FLOOR_SCALE, _ROOFLINE_IMBAL_MIN_MEAN_ROWS, _ROOFLINE_IMBAL_MIN_RATIO,
    fit_variant_roofline
)
from ._model_roofline_group import fit_roofline_group, calibrate_switch_margins, apply_fit_roofline
from ._model_hwparams import (
    L2_BYTES, HwParams, byte_widths, _cfg_bm_bk, _hopper_c2c3_auto_dw8, _comm_warps,
    _effective_dedup, _reg_pull_bytes, _active_sms, _cu_split, _monotonic_hw_bw,
    _lookup_mono_out, _route_a_single_tile_lut
)
from ._model_hw_curve import (
    _schedule_for, host_block_m, _host_store_bm, gemm_cfg_for, ROUTE_A_ONLY, _CURVE_CACHE,
    _curve_for, _tau_us
)
from ._model_deploy_doc import (
    HOST_BM_CANDIDATES, _distinct_bms, _doc_names, _doc_dirs, _EP_SUFFIX_RE, _pick_doc,
    load_deploy_doc, deploy_doc_path, default_preferred, distrust_evidence,
    distrust_shapes_from_folds, variants_from_doc, filter_legal_variants,
    _DEFAULT_PREFERRED_CACHE, HW_COEFF_STRIDE, HW_META_STRIDE, HW_META_HEADER, HW_META_MAGIC,
    HW_FLAG_ADAPTIVE, HW_FLAG_SPLIT, HW_FLAG_HOSTBM, HW_FLAG_PER_EXPERT, HW_FLAG_ADDITIVE_RELOAD,
    HW_FLAG_UNIFIED_TILE, HW_FLAG_SYM_EPI_OVERLAP, HW_FLAG_HOSTBM_COLD, HW_COEFF_NAMES,
    _HW_I32_TYPECODE, _resolve_cpp_hw_selectors, has_cpp_hw_selector, _CPP_HW_ROWS, _CPP_HW_VEC,
    HwTable, _packed_world_epr, _rows_abi_label, _check_rows_abi
)
from ._model_amd_eval import (
    _CURVE_POOL, _v_head, _gemm_width, _gemm_cfg_key, _scatter_sms, _scatter_warps,
    _effective_comm_bw, _gemm_ctas, _profiles_dir, load_curve_pool, _nearest_curve,
    _extract_ols_te, _small_tile_us, _tier_mix, _anchor_fw, _stage_floor, _big_tier_corr,
    _cold_wave_us, _curve_tile_times, _route_a_tile, _ceil_div
)
from ._model_amd_timeline import (
    _resolve_gemm, _hot_plan, _effective_head_rows, _variant_constants, _rank_total,
    _feat_routing, _amd_predict_rank_terms
)
from ._model_amd_table import (
    AMD_COEFF_STRIDE, AMD_META_STRIDE, AMD_FLAG_ADAPTIVE, AMD_FLAG_OWNER_COMM, _pack_amd_table,
    _amd_constants_from_params, _AMD_FAST_CACHE, _amd_fast_variants, _select_amd_rows_py,
    _select_amd_vec
)
from ._model_rank_coeffs import (
    rank_coeffs, _bm_column, _tile_kind, eval_timeline, predict_rank_us, _bottleneck,
    _hw_predict_features
)
from ._model_selection import SelectionExplanation, _hw_select
from ._model_sb_core import (
    SB_SCHEMA, SB_LAYOUT, Curve, GemmBench, scale_bench, composite_bench, nearest_bench,
    SbParams, SB_PARAM_ORDER, SbVariant
)
from ._model_sb_rank import (
    route_a_curve, _rho_l2, _phase_terms, prepare_rank, eval_prepared, predict_rank, _with_ncols,
    predict_cell
)
from ._model_sb_pack import (
    SbTable, SB_COEFF_STRIDE, SB_META_STRIDE, SB_CURVE_META_STRIDE, SB_M_MAX, SB_FLAG_BASE,
    SB_FLAG_DEFAULT, SB_FLAG_FUSED, SB_FLAG_COMM, SB_FLAG_HBM, SB_FLAG_TASKQ, SB_FLAG_VHEAD,
    C_CURVE1, C_CURVE2, C_BM1, C_BM2, C_BN1, C_BN2, C_NBLK1, C_NBLK2, C_NC, C_WARPS, C_BIN,
    C_BOUT, C_BHEAD, C_VHEAD, C_PHI, C_COLD2, C_BM2HOT, C_EFF, C_FLAGS, C_C1RHO, C_C2RHO, C_PAD0,
    C_PAD1, C_PAD2, _I32, _dense_curve, _resolve_variant, pack_sb_table, _BASE_NAMES, sb_byte_w,
    sb_byte_a, sb_byte_o
)
from ._model_sb_select import (
    _scan, _predict_vec_terms, _predict_vec, _select_sb_vec_py, select_sb_table_vec,
    _select_sb_rows_py
)
from ._model_hw_select import (
    select_from_vec, _amd_select_from_vec, _select_hw_rows_py, select_hw_table_rows
)
from ._model_fit_amd import _fit_hwparams_amd
from ._model_fit_fixed import _fit_hwparams_fixed, fit_hwparams

# Roofline fitting uses the HwParams keyword rho0=float(x[7]) in _model_fit_fixed.

def _kt(f: Dict[str, Any], bm: int) -> int:
    return _op_kt(f, bm)


def _scatter_owner(v: Variant, family: str, unified: bool = False) -> str:
    return _hp_scatter_owner(v, family, unified)


def eval_rank_timeline(c: Dict[str, Any], rt: Dict[str, Any]) -> Dict[str, Any]:
    """The unified four-step per-rank timeline (microseconds).

    Step 1  T_hot     = tile-kind plugin (FixedBM / Tiered5) single-card measured curve
    Step 2  T_GEMM    = max((T_hot + T_cold + T_reload) * phi, T_mem)
    Step 3  T_head/T_pull/T_scat and the epi/comm overlap middle stage
    Step 4  T_tail and T_rank = T_head + T_mid + T_tail

    The floating-point operation order is the parity contract shared with
    ``csrc/common/routing_cost_core.hpp`` and the golden fixture.  There are no per-card
    formula branches here: vendor differences live exclusively in the TileKind plugin.
    """
    kind = c.get("tile_kind")
    if kind is None:
        kind = FIXED_BM
    plan = kind.hot(c, rt)
    n_act = rt["n_act"]; rows = rt["rows"]; hot = rt["hot"]
    K = plan.K
    t_hot = plan.t_hot
    f_wave = plan.f_wave
    q_wave = plan.q_wave
    tau = plan.tau
    bm_eff = plan.bm_eff

    rd_cap = float(c.get("rd_econc_cap", 0.0))
    n_rd = (n_act if n_act < rd_cap else rd_cap) if rd_cap > 0.0 else n_act
    w_act = n_rd * c["wbytes"]
    denom = w_act + c["kappa_l2_bytes"]
    rho = c["rho0"] * w_act / denom if denom > 0.0 else 0.0
    ex = kind.excess(c, rt, K, n_act)

    t_wpass = n_act * c["wpass_us"]
    t_reload = ex * rho * c["wpass_us"]
    t_act = rows * c["act_per_row"]
    unified_tile = bool(c.get("unified_tile"))
    sym_epi = bool(c.get("sym_epi_overlap"))
    t_cold = plan.cold_extra if unified_tile else 0.0
    if sym_epi:
        t_gemm_comp = (t_hot + t_cold + t_reload) * c["phi"]
        t_gemm_mem = kind.gemm_mem(c, n_act, ex, rho, rows, t_wpass, t_reload, t_act)
        t_gemm = t_gemm_comp if t_gemm_comp > t_gemm_mem else t_gemm_mem
    elif c.get("additive_reload"):
        t_w_add = t_hot + t_reload
        t_base_mem = t_wpass + t_act
        t_gemm = t_w_add if t_w_add > t_base_mem else t_base_mem
        t_gemm_mem = t_base_mem
    else:
        t_mem = t_wpass + t_reload + t_act
        t_gemm_mem = t_mem
        t_gemm = t_hot if t_hot > t_mem else t_mem
    # Legacy hot-expert straggler lower bound (inactive in unified V5).
    if not unified_tile:
        n1 = c["n1"]; n2 = c["n2"]; C = c["C"]
        hist = rt.get("hist")
        if c["adaptive"]:
            slot = bm_eff - HW_AD_LUT_LO
        elif c["hostbm"]:
            slot = bm_eff - HW_AD_LUT_LO
        else:
            slot = 0
        slot_base = slot * 256
        j_hot = ((int(hot) + bm_eff - 1) // bm_eff) * (n1 + n2) if hot > 0 else 0
        if j_hot > 0:
            if c.get("per_expert") and hist is not None and not c["split"]:
                mh = int(hot) if int(hot) <= 256 else 256
                tau_hot = c["adtab"][slot_base + mh - 1]
            else:
                tau_hot = tau
            t_strag = ((j_hot + C - 1) // C) * tau_hot
            if t_strag > t_gemm:
                t_gemm = t_strag

    d_in = rt["uin"] if c["dedup"] > 0 else rt["rin"]
    m_out = rt["rin"] if c.get("per_expert") else d_in
    m_first = d_in if d_in < c["m_first_cap"] else c["m_first_cap"]
    t_head = c["t_head_fixed"] + m_first * c["head_per_row"]
    t_pull_rem = (d_in - m_first) * c["pull_per_row"]
    t_epi = rows * c["epi_per_row"]
    t_scat = m_out * c["scat_per_row"]
    g_tot = (t_gemm + t_epi) if sym_epi else (t_gemm * c["phi"] + t_epi)
    if c["owner_comm"] > 0:
        comp = g_tot + c["hoff"]
        comm = t_pull_rem + t_scat
    elif sym_epi:
        gmx = g_tot if g_tot >= t_scat else t_scat
        gmn = g_tot if g_tot < t_scat else t_scat
        comp = gmx + float(c.get("gamma_epi", 1.0)) * gmn
        comm = t_pull_rem
    else:
        comp = g_tot + t_scat
        comm = t_pull_rem
    mx = comp if comp >= comm else comm
    mn = comp if comp < comm else comm
    t_mid = mx + c["c_cont"] * mn
    t_tail = rows * c["tail_per_row"] + c["tail_hot"] * hot
    if c.get("tail_fixed", 0.0):
        t_tail = t_tail + c["tail_fixed"]
    total = t_head + t_mid + t_tail
    return dict(T_head=t_head, T_mid=t_mid, T_tail=t_tail, T_GEMM=t_gemm,
                T_gemm_wave=t_hot, T_reload=t_reload, T_act=t_act,
                T_wpass=t_wpass, T_epi=t_epi, T_scat=t_scat,
                T_pull_rem=t_pull_rem,
                T_hoff=c["hoff"] if c["owner_comm"] > 0 else 0.0,
                T_comp_pipe=comp, T_comm_pipe=comm, Q_wave=q_wave, f_wave=f_wave,
                rho_L2=rho, tau_us=tau, bm_eff=bm_eff, K=float(K),
                predicted_us=total, T_hot=t_hot, T_cold=t_cold, ex=ex)


_rc_mod._EVAL_RANK_TIMELINE = eval_rank_timeline


def predict(v: Variant, rank_hists: Sequence[Sequence[int]]) -> Prediction:
    return predict_features(v, features_from_hists(rank_hists, sorted({int(v.block_m), v.bm2()})))


def select_table_vec(table: CoeffTable, cpu_vec: Any, num_experts: int, world: int,
                     default_block_m: Optional[int] = None,
                     min_gain: Optional[float] = None,
                     scale: float = 1.0) -> Tuple[int, float, float]:
    """Fused reduce + select directly from the all-reduced CPU routing vector.

    When ``_C.select_variant_from_vec`` is compiled, runs in one C++ call with zero
    per-step heap allocations and zero Python row-list marshaling (including optional
    in-flight token scaling via ``scale``).
    """
    sc = float(scale)
    if (_CPP_SELECT_VEC is not None and getattr(cpu_vec, "is_cpu", False)
            and (hasattr(cpu_vec, "scatter_add_") or (sc == 1.0 and hasattr(_CPP_SELECT_VEC, "__code__")))):
        def_bm = int(default_block_m) if default_block_m is not None else -1
        mg = float(min_gain) if min_gain is not None else -1.0
        if sc == 1.0:
            return _CPP_SELECT_VEC(
                cpu_vec, int(num_experts), int(world), list(table.bms),
                table.params_buf, table.meta_buf, table.num_variants,
                table.default_idx, def_bm, mg,
            )
        return _CPP_SELECT_VEC(
            cpu_vec, int(num_experts), int(world), list(table.bms),
            table.params_buf, table.meta_buf, table.num_variants,
            table.default_idx, def_bm, mg, sc,
        )
    vec = cpu_vec
    if sc != 1.0:
        vals = cpu_vec.tolist() if hasattr(cpu_vec, "tolist") else list(cpu_vec)
        vec = [int(v * sc + 0.5) for v in vals]
    from ..mega.features import reduce_routing_vec
    rows = reduce_routing_vec(vec, int(num_experts), int(world), table.bms)
    return _select_table_rows_py(table, rows, default_block_m=default_block_m, min_gain=min_gain)


def pack_hw_table(hp: HwParams, hw: HwProfile, variants: Sequence[Variant],
                  dims: Dict[str, Any]) -> HwTable:
    """Precompute all routing-independent coefficients (single unified packer)."""
    if getattr(hp, "layout", "") == "sb":
        return pack_sb_table(hp, hw, variants, dims)
    if select_tile_kind(hp).name == "tiered5":
        return _pack_amd_table(hp, hw, variants, dims)
    bms = tuple(_distinct_bms(variants))
    bm_idx = {bm: i for i, bm in enumerate(bms)}
    world, epr = _packed_world_epr(dims)
    params = array.array("d")
    meta = array.array(_HW_I32_TYPECODE, (HW_META_MAGIC, world, epr, len(bms)))
    adtab = array.array("d")
    # Deduplicate IEEE-754 bit-identical adtab slices so variants that differ only
    # in communication/spatial knobs share the same ad_off, allowing C++ WeaveEvalLutCache
    # to reuse per-rank LUT scans across all 45+ variants with 0-bit exact parity.
    ad_dedup: Dict[bytes, int] = {}
    names: List[str] = []
    default_idx = -1
    for v in variants:
        names.append(v.name)
        if not v.env and default_idx < 0:
            default_idx = len(names) - 1
        c = rank_coeffs(v, dims, hp, hw)
        bm1 = int(c["bm1"]); bm2 = int(c["bm2"])
        chunk = array.array("d", c["adtab"])
        ckey = chunk.tobytes()
        ad_off = ad_dedup.get(ckey)
        if ad_off is None:
            ad_off = len(adtab)
            adtab.extend(chunk)
            ad_dedup[ckey] = ad_off
        params.extend(float(c[k]) for k in HW_COEFF_NAMES)
        flags = ((HW_FLAG_ADAPTIVE if c["adaptive"] else 0)
                 | (HW_FLAG_SPLIT if c["split"] else 0)
                 | (HW_FLAG_HOSTBM if c["hostbm"] else 0)
                 | (HW_FLAG_PER_EXPERT if c["per_expert"] else 0)
                 | (HW_FLAG_ADDITIVE_RELOAD if c["additive_reload"] else 0)
                 | (HW_FLAG_UNIFIED_TILE if c["unified_tile"] else 0)
                 | (HW_FLAG_SYM_EPI_OVERLAP if c["sym_epi_overlap"] else 0)
                 | (HW_FLAG_HOSTBM_COLD if c.get("hostbm_cold") else 0))
        meta.extend((bm_idx[bm1], bm_idx[bm2], flags, ad_off, bm1,
                     int(c["n1"]), int(c["n2"]), int(c["C"]), int(c["ad_slots"]), bm2))
    return HwTable(bms=bms, names=tuple(names), params_buf=params, meta_buf=meta,
                   adtab_buf=adtab, num_variants=len(names), default_idx=default_idx,
                   layout="fixed", world=world, epr=epr)


def select_hw_table_vec(table: HwTable, cpu_vec: Any, num_experts: int, world: int,
                        default_block_m: Optional[int] = None,
                        guard_residual: float = 0.0, scale: float = 1.0) -> Tuple[int, float, float]:
    """Fused reduce + hardware-model select from the all-reduced CPU routing vector.

    One C++ call (zero per-step heap allocation) when compiled; otherwise the bit-identical
    Python fallback.  Mirrors costmodel.select_table_vec.
    """
    if getattr(table, "curve_buf", None) is not None:
        return select_sb_table_vec(
            table, cpu_vec, num_experts, world,
            default_block_m=default_block_m, guard_residual=guard_residual, scale=scale)
    if getattr(table, "layout", "") == "tiered5":
        return _select_amd_vec(table, cpu_vec, num_experts, world, default_block_m,
                               guard_residual, scale)
    sc = float(scale)
    def_bm = int(default_block_m) if default_block_m is not None else -1
    gr = float(guard_residual)
    if _CPP_HW_VEC is not None:
        t = cpu_vec
        if not hasattr(t, "is_cpu"):
            try:
                import torch
                t = torch.tensor(list(cpu_vec), dtype=torch.int32, device="cpu")
            except (ImportError, AttributeError):
                t = None
        if t is not None and getattr(t, "is_cpu", False):
            if sc == 1.0:
                return _CPP_HW_VEC(t, int(num_experts), int(world), list(table.bms),
                                   table.params_buf, table.meta_buf, table.adtab_buf,
                                   table.num_variants, table.default_idx, def_bm, gr)
            return _CPP_HW_VEC(t, int(num_experts), int(world), list(table.bms),
                               table.params_buf, table.meta_buf, table.adtab_buf,
                               table.num_variants, table.default_idx, def_bm, gr, sc)
    vals = cpu_vec.tolist() if hasattr(cpu_vec, "tolist") else list(cpu_vec)
    if sc != 1.0:
        vals = [int(v * sc + 0.5) for v in vals]
    from ..mega.features import reduce_routing_vec
    rows = reduce_routing_vec(vals, int(num_experts), int(world), table.bms)
    epr = int(num_experts) // max(1, int(world))
    return _select_hw_rows_py(table, rows, def_bm, gr, hists=vals[:int(num_experts)], epr=epr)


def __getattr__(name: str) -> Any:
    """Lazy re-export of the cold-path explanation API (``explain`` imports this module)."""
    if name in ("explain_selection", "explain_last_selection"):
        from . import explain
        return getattr(explain, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def predict_rank_terms(v: Variant, f: Dict[str, Any], dims: Dict[str, Any],
                       hp: HwParams, hw: HwProfile) -> Dict[str, Any]:
    """Unified 4-step rank term decomposition for every platform (superset keys)."""
    t = _legacy_predict_rank_terms(v, f, dims, hp, hw)
    if "T_hot" not in t:
        t["T_hot"] = t.get("T_mma_tc")
    if "T_reload" not in t:
        t["T_reload"] = t.get("T_store", 0.0)
    if "T_GEMM" not in t:
        t["T_GEMM"] = t.get("T_mma")
    if "T_rank" not in t:
        t["T_rank"] = t.get("predicted_us")
    return t


def predict_features(v: Variant, feats: Sequence[Dict[str, Any]], *args: Any, **kwargs: Any) -> Any:
    """Dispatch OpProfile roofline (v, feats) vs hardware-model (v, feats, dims, hp, hw)."""
    if len(args) >= 3 or all(k in kwargs for k in ("dims", "hp", "hw")):
        return _hw_predict_features(v, feats, *args, **kwargs)
    return _op_predict_features(v, feats)


def select(*args: Any, **kwargs: Any) -> Any:
    """Dispatch OpProfile selection vs hardware-model selection."""
    if args and isinstance(args[0], OpProfile):
        return _op_select(*args, **kwargs)
    return _hw_select(*args, **kwargs)
