from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
from ._model_io import load_hw_profile, resolve_hw_profile_path
from ._model_op_formula import (
    Prediction, _gain_clears_error, _op_predict_features, features_from_hists
)
from ._model_profiles import HwProfile, OpProfile, Variant

def cta0_jit_env(hw: Optional[HwProfile], variant: Optional[Variant] = None,
                 dispatch_warps: int = 4, active_sms: int = 0) -> Dict[str, str]:
    """Build JIT-injected WEAVE_CTA0_* coefficients solely from measured L0/L1 profiles."""
    if hw is None:
        return {}
    w_full = max(1, int(dispatch_warps or 4))
    d_sms = int(active_sms) if int(active_sms or 0) > 0 else int(hw.num_sms)
    d_sms = max(1, min(d_sms, int(hw.num_sms)))

    in_keys = sorted(int(k) for k, pts in hw.b_in_gbps.items() if pts)
    if not in_keys:
        return {}
    full_key = w_full if w_full in in_keys else min(in_keys, key=lambda k: abs(k - w_full))
    smaller = [k for k in in_keys if k < full_key]
    mid_key = smaller[-1] if smaller else full_key

    b_in_full = hw.b_in(d_sms, full_key)
    b_in_mid = hw.b_in(d_sms, mid_key)
    env: Dict[str, str] = {
        "WEAVE_CTA0_B_HBM_GBPS": f"{float(hw.b_hbm_gbps):.6g}",
        "WEAVE_CTA0_B_COPY_GBPS": f"{float(hw.b_copy_gbps):.6g}",
        "WEAVE_CTA0_B_IN_FULL_GBPS": f"{float(b_in_full):.6g}",
        "WEAVE_CTA0_B_IN_MID_GBPS": f"{float(b_in_mid):.6g}",
        "WEAVE_CTA0_MID_WARPS": str(int(mid_key)),
        "WEAVE_CTA0_L_PEER_US": f"{float(hw.l_peer_us):.6g}",
        "WEAVE_CTA0_L_FLAG_US": f"{float(hw.l_flag_us):.6g}",
    }
    if variant is not None:
        env.update({
            "WEAVE_CTA0_TAU_US": f"{float(variant.tau_us):.6g}",
            "WEAVE_CTA0_TAU_EXTRA_US": f"{float(variant.tau2()):.6g}",
            "WEAVE_CTA0_GAMMA_US": f"{float(variant.gamma_us):.6g}",
            "WEAVE_CTA0_T0_US": f"{float(variant.t0_us):.6g}",
        })
    return env

def _load_cached_hw_for_op(profile: OpProfile,
                           override_dir: Optional[Union[str, Path]] = None) -> Optional[HwProfile]:
    path = resolve_hw_profile_path(profile.hw_id, override_dir=override_dir)
    path_str = str(path)
    cached = getattr(profile, "_cached_hw_entry", None)
    if cached is not None and cached[0] == path_str:
        return cached[1]
    hw: Optional[HwProfile] = None
    if path.is_file():
        try:
            loaded = load_hw_profile(path)
            if loaded.hw_id == profile.hw_id:
                hw = loaded
        except Exception:
            hw = None
    try:
        profile._cached_hw_entry = (path_str, hw)
    except Exception:
        pass
    return hw

def cta0_env_for_profile(profile: OpProfile, variant: Variant,
                         hw: Optional[HwProfile] = None,
                         override_dir: Optional[Union[str, Path]] = None) -> Dict[str, str]:
    """Resolve L0 HwProfile + L1 Variant into WEAVE_CTA0_* JIT env entries."""
    resolved_hw = hw if hw is not None else _load_cached_hw_for_op(profile, override_dir=override_dir)
    if resolved_hw is None:
        return {}
    merged = dict(profile.base_env)
    merged.update(variant.env)
    try:
        dispatch_warps = int(merged.get("WEAVE_DISPATCH_WARPS") or 4)
    except (TypeError, ValueError):
        dispatch_warps = 4
    try:
        active_sms = int(merged.get("WEAVE_DISPATCH_ACTIVE_SMS") or 0)
    except (TypeError, ValueError):
        active_sms = 0
    return cta0_jit_env(resolved_hw, variant, dispatch_warps=dispatch_warps, active_sms=active_sms)

def default_variant_name(profile: OpProfile) -> Optional[str]:
    """The compiled-default candidate: the variant that adds no WEAVE_* delta over base_env."""
    for v in profile.variants:
        if not v.env:
            return v.name
    return None

def guarded_order(profile: OpProfile, preds: Sequence[Prediction]) -> List[Prediction]:
    """Predicted order with the calibration-derived switching guard applied.

    A variant may only displace the compiled default when its predicted gain exceeds
    ``switch_margin``.  When all margins are 0 (default), returns ``sorted(preds)`` unchanged.
    """
    order = sorted(preds, key=lambda p: p.us)
    dname = default_variant_name(profile)
    if dname is None or not order:
        return order
    dp = next((p for p in order if p.variant == dname), None)
    if dp is None or order[0].variant == dname:
        return order
    margins = {v.name: float(getattr(v, "switch_margin", 0.0) or 0.0) for v in profile.variants}
    for p in order:
        if p.variant == dname:
            break
        m = margins.get(p.variant, 0.0)
        if m <= 0.0 or p.us <= dp.us * (1.0 - m):
            if p.variant != order[0].variant:
                order = [p] + [q for q in order if q.variant != p.variant]
            return order
    return [dp] + [p for p in order if p.variant != dname]

def select_features(profile: OpProfile, feats: Sequence[Dict[str, Any]],
                    allowed: Optional[Iterable[str]] = None,
                    hw: Optional[HwProfile] = None,
                    override_dir: Optional[Union[str, Path]] = None, *,
                    default_block_m: Optional[int] = None,
                    min_gain: Optional[float] = None) -> Tuple[Dict[str, str], List[Prediction]]:
    """Return ``(env to launch with, predictions sorted fastest first)``.

    When ``default_block_m`` is given (the host heuristic's compiled default BLOCK_M),
    the regret guard keeps compiled defaults (``profile.base_env``) unless the predicted
    gain over the best ``default_block_m`` variant clears the summed fit rms (or ``min_gain``).
    """
    allow = set(allowed) if allowed is not None else None
    variants = list(profile.variants)
    # tau is a per-tile cost fitted where every active expert fills at least one tile.
    # When each expert carries a single row, a 64/128-row tile is almost pure padding and
    # that tau no longer describes the work, so the tall tiles must not be candidates.
    # The host shape fallback already encodes the same regime (m_expected <= 16 -> BM 32).
    # The same filter lives in _select_table_rows_py / C++ select_variant_core so all
    # four selection paths stay bit-identical.
    means = [f["rows"] / f["experts"] for f in feats if f.get("experts", 0) > 0]
    if means and max(means) < 2.0:
        narrow = [v for v in variants if int(v.block_m) <= 32]
        if narrow:
            variants = narrow
    preds = [_op_predict_features(v, feats) for v in variants if allow is None or v.name in allow]
    if not preds:
        raise ValueError("no candidate variant")
    preds = guarded_order(profile, preds)
    win = profile.variant(preds[0].variant)
    if default_block_m is not None and int(win.block_m) != int(default_block_m):
        refs = [p for p in preds if int(profile.variant(p.variant).block_m) == int(default_block_m)]
        if refs and not _gain_clears_error(profile, preds[0].variant, preds[0].us,
                                           refs[0].variant, refs[0].us, min_gain):
            refs[0].chosen = True
            return dict(profile.base_env), preds
    preds[0].chosen = True
    env = dict(profile.base_env)
    env.update(win.env)
    cta0_env = cta0_env_for_profile(profile, win, hw=hw, override_dir=override_dir)
    if cta0_env:
        env.update(cta0_env)
    return env, preds

def _op_select(profile: OpProfile, rank_hists: Sequence[Sequence[int]],
               allowed: Optional[Iterable[str]] = None,
               hw: Optional[HwProfile] = None,
               override_dir: Optional[Union[str, Path]] = None, *,
               default_block_m: Optional[int] = None,
               min_gain: Optional[float] = None) -> Tuple[Dict[str, str], List[Prediction]]:
    return select_features(profile, features_from_hists(rank_hists, profile.block_ms()),
                           allowed, hw=hw, override_dir=override_dir,
                           default_block_m=default_block_m, min_gain=min_gain)

def balanced_expected_features(ep: int, e: int, k: int, s_global: int,
                               block_ms: Sequence[int]) -> List[Dict[str, Any]]:
    """Analytic balanced-routing per-rank features for offline preview (``weave-moe select``)."""
    ep = max(1, int(ep))
    epr = max(1, int(e) // ep)
    rows = max(1, (int(s_global) * int(k) + ep - 1) // ep)
    active = min(epr, rows)
    base, rem = divmod(rows, active)
    hist = [base + (1 if idx < rem else 0) for idx in range(active)] + [0] * (epr - active)
    r_in = int(round(rows * (ep - 1) / float(ep))) if ep > 1 else 0
    u_in = min(r_in, max(1, int(s_global) // ep)) if ep > 1 else 0
    feat = features_from_hists([hist], block_ms)[0]
    feat["r_in"] = r_in
    feat["u_in"] = u_in
    return [dict(feat, k_tiles=dict(feat["k_tiles"])) for _ in range(ep)]
