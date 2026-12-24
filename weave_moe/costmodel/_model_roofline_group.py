from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import math
from ._model_op_formula import _op_predict_features
from ._model_profiles import Variant, sm90_swap_ab_max_load
from ._model_roofline_fit import (
    _ROOFLINE_COMM_APPLY_MIN_BM, _ROOFLINE_COMM_POOL_MIN_BM, _ROOFLINE_COMM_POOL_MIN_COUNT,
    _ROOFLINE_GAMMA_ANCHOR_BM, _ROOFLINE_GAMMA_CAP_SLACK, _ROOFLINE_TX1_FLOOR_MIN_BM,
    _ROOFLINE_TX1_FLOOR_SCALE, fit_variant_roofline
)

def fit_roofline_group(variants: Sequence[Variant], meas: Sequence[Dict[str, Any]],
                       inv_p_min: float = 0.20,
                       flat_variants: Optional[Iterable[str]] = None,
                       family: str = "",
                       model_dims: Optional[Tuple[int, int, int, int]] = None) -> None:
    """Fit all variants jointly under the single p-norm roofline model.

    1. Derive a physical ``gamma`` upper cap (``1.35 * max``) from large-BM variants
       (``BM >= 192``) whose calibration points are predominantly single-tile.
    2. Pool median ``(gamma, psi, dup)`` across ``BM >= 128`` variants that share the
       same non-GEMM communication config and specify ``WEAVE_GEMM*`` explicitly,
       requiring at least 2 variants per pool (preventing singleton self-locking).
    3. Refit ``BM >= 64`` variants belonging to a multi-variant pool with fixed comm.
    4. Enforce physical tile-cost floor across ``BM >= 96`` fixed-BM variants when a
       ``BM == 64`` reference exists (preventing ``tau_extra_us -> 0`` collapse when
       large-BM calibration spillover points are sparse).
    5. Apply hardware-derived kernel physics:
       - Hopper/SM90 ``h_split``: 2-regime Swap-AB cutoff (``sm90_swap_ab_max_load``).
       - CDNA3/MI308X: 8-wave filter (``t_local >= 8``), robust Huber loss, per-rank
         ``comp_row_us``, Graham single-CU ``span_us``, and inner-64 + plan-tile split
         for adaptive variants.
    """
    flat_names = set(flat_variants or ())
    fam = str(family or "").strip().lower()
    if not fam and any(bool(getattr(v, "adaptive_plan", False)) for v in variants):
        fam = "cdna3"

    def comm_key(env: Dict[str, str]) -> Tuple[Tuple[str, str], ...]:
        return tuple(sorted((k, v) for k, v in env.items() if not k.startswith("WEAVE_GEMM")))

    def has_gemm_cfg(env: Dict[str, str]) -> bool:
        return any(k.startswith("WEAVE_GEMM") for k in env)

    # CDNA3 MI308X switches from 8-wave to 4-wave half-throughput mode for t_local < 8
    # (megamoe_amd_ep8.hip:1388); filter those low-occupancy points when fitting 8-wave kernels.
    use_meas = list(meas)
    if fam == "cdna3" and len(use_meas) >= 12:
        k_tok = int(model_dims[1]) if model_dims is not None else 0
        ep_guess = 8
        filtered = []
        for m in use_meas:
            if "S" in m and m["S"]:
                t_loc = int(m["S"]) // ep_guess
            elif k_tok > 0:
                t_loc = int(m["feat"].get("rows", 0)) // k_tok
            else:
                # Infer t_local >= 8 from rows >= 32 (smallest K on CDNA3 is 4)
                t_loc = int(m["feat"].get("rows", 0)) // 4
            if t_loc >= 8:
                filtered.append(m)
        if len(filtered) >= 8:
            use_meas = filtered

    def pts_for(name: str) -> List[Dict[str, Any]]:
        out = []
        for m in use_meas:
            if name not in m.get("us", {}):
                continue
            point = dict(feat=m["feat"], us=m["us"][name])
            phase = m.get("phases", {}).get(name)
            if phase is not None:
                keys = ("route_plan_us", "gemm1_us", "gemm2_us", "combine_us")
                missing = [key for key in keys if key not in phase]
                if missing:
                    raise ValueError(f"variant {name} has incomplete phase target; missing {missing}")
                point.update(route_us=float(phase["route_plan_us"]),
                             gemm_us=float(phase["gemm1_us"]) + float(phase["gemm2_us"]),
                             combine_us=float(phase["combine_us"]))
            out.append(point)
        return out

    if fam == "cdna3":
        cdna_ip_min = min(inv_p_min, 0.05)
        for v in variants:
            ap = bool(getattr(v, "adaptive_plan", False))
            coef = fit_variant_roofline(
                pts_for(v.name), v.block_m, v.bm2(),
                inv_p_min=cdna_ip_min,
                fit_flat=False,
                plan=ap,
                tile_workers=int(getattr(v, "tile_workers", 0) or 0),
                fit_comp_row=True,
                fit_span=True,
                comm_mean_rows=ap,
                adaptive_sub64=ap,
                robust_delta=0.05,
                # Floor the per-extra-tile compute cost: gamma*comm_rows is collinear
                # with comp_row*rows, so unconstrained non-negative LS collapses tx1->0
                # and the compute term degenerates to tau*experts (no tile/row dependence),
                # under-predicting fragmented/duplicated routing (spread +121us vs grid at
                # matched rows/experts).  A 0.5us/tile prior keeps the GEMM tile signal;
                # verified net-positive on hold9 rho_min across qwen3.8/35b/122b/397b.
                tx1_min=0.5,
            )
            apply_fit_roofline(v, coef)
        return

    def _regime_for(v: Variant) -> float:
        if float(getattr(v, "regime_max_load", 0.0) or 0.0) > 0.0:
            return float(v.regime_max_load)
        if not v.env and (fam == "hopper" or v.name == "h_split"):
            if model_dims is not None:
                return sm90_swap_ab_max_load(model_dims[2], model_dims[3])
            return 16.0
        return 0.0

    large_gams = []
    for v in variants:
        if int(v.block_m) >= _ROOFLINE_GAMMA_ANCHOR_BM and v.name not in flat_names:
            large_gams.append(fit_variant_roofline(pts_for(v.name), v.block_m, v.bm2(),
                                                   inv_p_min=inv_p_min)["gamma"])
    gam_cap = _ROOFLINE_GAMMA_CAP_SLACK * max(large_gams) if large_gams else None

    first: Dict[str, Dict[str, Any]] = {}
    by_ck: Dict[Tuple[Tuple[str, str], ...], List[Dict[str, Any]]] = {}
    for v in variants:
        coef = fit_variant_roofline(pts_for(v.name), v.block_m, v.bm2(),
                                    inv_p_min=inv_p_min, gam_max=gam_cap,
                                    fit_flat=v.name in flat_names,
                                    plan=bool(getattr(v, "adaptive_plan", False)),
                                    tile_workers=int(getattr(v, "tile_workers", 0) or 0),
                                    regime_max_load=_regime_for(v))
        first[v.name] = coef
        if int(v.block_m) >= _ROOFLINE_COMM_POOL_MIN_BM and has_gemm_cfg(v.env):
            by_ck.setdefault(comm_key(v.env), []).append(coef)

    shared_comm: Dict[Tuple[Tuple[str, str], ...], Tuple[float, float, float]] = {}
    for ck, lst in by_ck.items():
        if len(lst) < _ROOFLINE_COMM_POOL_MIN_COUNT:
            continue
        mid = len(lst) // 2
        shared_comm[ck] = (
            sorted(c["gamma"] for c in lst)[mid],
            sorted(c["psi"] for c in lst)[mid],
            sorted(c["dup"] for c in lst)[mid],
        )

    coefs: Dict[str, Dict[str, Any]] = {}
    for v in variants:
        ck = comm_key(v.env)
        if ck in shared_comm and int(v.block_m) >= _ROOFLINE_COMM_APPLY_MIN_BM and has_gemm_cfg(v.env):
            coef = fit_variant_roofline(pts_for(v.name), v.block_m, v.bm2(),
                                        inv_p_min=inv_p_min, fixed_comm=shared_comm[ck],
                                        fit_flat=v.name in flat_names,
                                        plan=bool(getattr(v, "adaptive_plan", False)),
                                        tile_workers=int(getattr(v, "tile_workers", 0) or 0),
                                        regime_max_load=_regime_for(v))
        else:
            coef = first[v.name]
        coefs[v.name] = coef

    # Physical tile-cost lower floor for BM >= 96 variants: an extra tile of a larger BM
    # cannot collapse to ~0 us just because spillover points above BM were sparse.
    bm64_tx1s = sorted(
        float(coefs[v.name]["tau_x1"]) for v in variants
        if int(v.block_m) == 64 and not getattr(v, "adaptive_plan", False)
        and has_gemm_cfg(v.env) and float(coefs[v.name]["tau_x1"]) > 1e-3
    )
    if bm64_tx1s and any(int(v.block_m) >= _ROOFLINE_TX1_FLOOR_MIN_BM for v in variants):
        tx1_floor = _ROOFLINE_TX1_FLOOR_SCALE * bm64_tx1s[len(bm64_tx1s) // 2]
        for v in variants:
            if (int(v.block_m) < _ROOFLINE_TX1_FLOOR_MIN_BM or getattr(v, "adaptive_plan", False)
                    or not has_gemm_cfg(v.env)):
                continue
            cur = coefs[v.name]
            if float(cur["tau_x1"]) >= tx1_floor:
                continue
            ck = comm_key(v.env)
            fc = (shared_comm[ck] if ck in shared_comm
                  else (float(cur["gamma"]), float(cur["psi"]), float(cur["dup"])))
            coefs[v.name] = fit_variant_roofline(
                pts_for(v.name), v.block_m, v.bm2(),
                inv_p_min=inv_p_min, fixed_comm=fc,
                fit_flat=v.name in flat_names,
                plan=bool(getattr(v, "adaptive_plan", False)),
                tile_workers=int(getattr(v, "tile_workers", 0) or 0),
                tx1_min=tx1_floor,
                regime_max_load=_regime_for(v),
            )

    for v in variants:
        apply_fit_roofline(v, coefs[v.name])

def calibrate_switch_margins(variants: Sequence[Variant], meas: Sequence[Dict[str, Any]],
                             default_name: Optional[str] = None, z: float = 1.0) -> Dict[str, float]:
    """Per-variant switching margin from calibration points only.

    Computes the RMS of ``((pred_v - pred_default) - (meas_v - meas_default)) / meas_default``
    over calibration points and stores ``z * rms`` on ``v.switch_margin``.
    """
    if default_name is None:
        default_name = next((v.name for v in variants if not v.env), None)
    if default_name is None:
        return {}
    dv = next(v for v in variants if v.name == default_name)
    out: Dict[str, float] = {}
    for v in variants:
        if v.name == default_name:
            continue
        errs = []
        for m in meas:
            us = m.get("us", {})
            if v.name not in us or default_name not in us:
                continue
            f = m["feat"]
            pv = _op_predict_features(v, [f]).us
            pd = _op_predict_features(dv, [f]).us
            errs.append(((pv - pd) - (us[v.name] - us[default_name])) / max(us[default_name], 1e-6))
        out[v.name] = round(z * math.sqrt(sum(e * e for e in errs) / len(errs)), 6) if errs else 0.0
        v.switch_margin = out[v.name]
    return out

def apply_fit_roofline(v: Variant, coef: Dict[str, Any]) -> Variant:
    v.t0_us = round(coef["t0"], 3)
    v.tau_us = round(coef["tau"], 5)
    v.tau_extra_us = round(coef["tau_x1"], 5)
    sub64 = bool(coef.get("adaptive_sub64", False))
    v.tau_extra2_us = round(coef["tau_x2"], 5) if (v.bm2() != int(v.block_m) or sub64) else None
    v.gamma_us = round(coef["gamma"], 6)
    v.psi_us = round(coef.get("psi", 0.0), 7)
    v.dup_us = round(coef.get("dup", 0.0), 7)
    v.imbal_us = round(coef.get("imbal", 0.0), 7)
    v.overlap_inv_p = round(coef.get("inv_p", 1.0), 4)
    v.hot_us = round(coef.get("hot", 0.0), 7)
    v.flat_us = round(coef.get("flat", 0.0), 7)
    v.adaptive_plan = bool(coef.get("plan", False))
    v.comp_row_us = round(coef.get("comp_row", 0.0), 7)
    v.span_us = round(coef.get("span", 0.0), 5)
    v.comm_mean_rows = bool(coef.get("comm_mean_rows", False))
    v.regime_max_load = round(float(coef.get("regime_max_load", 0.0) or 0.0), 3)
    v.t0_low_us = round(coef.get("t0_low", 0.0), 3) if v.regime_max_load > 0.0 else 0.0
    v.tau_low_us = round(coef.get("tau_low", 0.0), 5) if v.regime_max_load > 0.0 else 0.0
    v.fit = dict(coef["stats"], dropped=coef.get("dropped", []))
    return v
