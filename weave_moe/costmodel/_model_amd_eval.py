from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json
import math
from .tiles import (TIERS)
from ._model_deploy_doc import _EP_SUFFIX_RE
from ._model_hwparams import HwParams, _lookup_mono_out, _monotonic_hw_bw, byte_widths
from ._model_profiles import HwProfile, Variant, _fsum

_CURVE_POOL: Dict[str, Dict[Tuple[int, int], Dict[str, Any]]] = {}

def _v_head(v: Variant) -> int:
    raw = str(v.env.get("WEAVE_V_HEAD", "auto") or "auto")
    return 0 if raw in ("auto", "0") else int(raw)

def _gemm_width(v: Variant) -> int:
    return 128 if str(v.env.get("WEAVE_BN2_MODE", "")) == "128" else 256

def _gemm_cfg_key(v: Variant) -> str:
    """Probe-curve key for a variant's GEMM geometry (matches tools/ep8_race_configs.PROBE_CFGS).

    ``0-8`` and ``8-0`` run the same 8-compute-wave GEMM mainloop per CTA as ``auto``
    (see ``_fit_hwparams_amd``), so they share the canonical 8-wave GEMM curve while
    ``_gemm_ctas`` still applies ``C = num_sms - comm`` for ``8-0`` and ``cu_in_eff`` /
    ``cu_out_eff`` stay per-split.  Only ``4-4`` halves the per-CTA compute waves and
    uses its own ``+w4-4`` GEMM curve.
    """
    adaptive = bool(getattr(v, "adaptive_plan", False))
    if adaptive:
        base = "auto"
    else:
        bm = int(str(v.env.get("WEAVE_GEMM1_CONFIG", str(v.block_m))).split(":")[0])
        base = f"a{bm}"
    key = base
    if str(v.env.get("WEAVE_BN2_MODE", "")) == "128":
        key += "+bn2" if str(v.env.get("WEAVE_S2_NGROUP_MODE", "")) == "4" else "+bn2ng0"
    split = str(v.env.get("WEAVE_CU_WAVE_SPLIT", v.env.get("WEAVE_WARP_SPLIT", "auto")) or "auto")
    if split == "4-4":
        key += "+w4-4"
    return key

def _scatter_sms(v: Variant, hw: HwProfile, d_sms: int) -> int:
    """CTAs that drain the egress post queue (``V1988_SCATTER_CTAS``).

    On CDNA3 EP8 (``megamoe_amd_ep8.hip``), unset ``WEAVE_SCATTER_ACTIVE_SMS``
    means all ``hw.num_sms`` (80) CTAs participate in post-queue draining,
    independent of ``WEAVE_DISPATCH_ACTIVE_SMS``.  Other architectures retain
    fallback to the ingress dispatch CTA count.
    """
    s = int(v.env.get("WEAVE_SCATTER_ACTIVE_SMS", "0") or 0)
    if hw.family == "cdna3":
        return s if 0 < s < hw.num_sms else hw.num_sms
    return min(s, hw.num_sms) if s > 0 else d_sms

def _scatter_warps(v: Variant, hw: HwProfile, warps: int) -> int:
    """Participating scatter-drain waves per CTA.

    On CDNA3 EP8 (``weave_comm_4wave.hpp`` ``v1988_drain``), the active drain
    wave set is the intersection of ``WEAVE_SCATTER_WARPS`` (waves ``0..sw-1``
    when explicit) and explicit ``WEAVE_SCATTER_OWNER`` (waves ``0..3`` for
    ``epilogue_only``, waves ``4..7`` for ``comm_only``, or all 8 waves when
    unset for mixed drain).  An empty intersection is illegal (compile-time
    ``#error`` in ``megamoe_amd_ep8.hip``) and raises ``ValueError``.
    """
    if hw.family != "cdna3":
        return warps
    sw = int(v.env.get("WEAVE_SCATTER_WARPS", "0") or 0)
    owner = str(v.env.get("WEAVE_SCATTER_OWNER", "") or "").strip().lower()
    waves = set(range(8))
    if sw > 0:
        waves &= set(range(min(sw, 8)))
    if owner in ("0", "0u", "epilogue_only", "epi"):
        waves &= {0, 1, 2, 3}
    elif owner in ("1", "1u", "comm_only", "comm"):
        waves &= {4, 5, 6, 7}
    if not waves:
        raise ValueError(
            f"empty CDNA3 scatter wave intersection for {v.name!r}: "
            f"WEAVE_SCATTER_WARPS={sw}, WEAVE_SCATTER_OWNER={owner!r}"
        )
    return len(waves)

def _effective_comm_bw(
    hw: HwProfile,
    d_sms: int,
    s_sms: int,
    warps: int,
    s_warps: int,
    v_head: int,
    in_mult: float,
    out_mult: float,
    warp_in_eff: float,
    fab_in_eff: float,
    *,
    mono_bw: Optional[Tuple[float, float, Dict[int, List[Tuple[int, float]]]]] = None,
) -> Tuple[float, float, float]:
    """Shared ingress/head/egress effective bandwidths (GB/s) for runtime and fitter."""
    b_warp_lin, b_fab_in, b_out_mono = mono_bw if mono_bw is not None else _monotonic_hw_bw(hw)
    b_in = max(1.0, min(float(d_sms * warps) * b_warp_lin * warp_in_eff * in_mult,
                        b_fab_in * fab_in_eff * in_mult))
    b_in_head = (
        max(b_in, min(float(hw.num_sms * warps) * b_warp_lin * warp_in_eff * in_mult,
                      b_fab_in * fab_in_eff * in_mult))
        if v_head > 0 else b_in
    )
    b_out = max(1.0, _lookup_mono_out(b_out_mono, s_sms, s_warps) * out_mult)
    return b_in, b_in_head, b_out

def _gemm_ctas(v: Variant, hw: HwProfile, split: str) -> float:
    """V1864_GEMM_CTAS: only 8-0 actually removes compute CTAs.

    8-0 dedicates the last V1864_8_0_COMM_CTAS CTAs (WEAVE_DISPATCH_ACTIVE_SMS when it
    names 1..79, else 16) to communication; auto / 0-8 / 4-4 keep all num_sms CTAs computing.
    """
    if split != "8-0":
        return float(hw.num_sms)
    d = int(v.env.get("WEAVE_DISPATCH_ACTIVE_SMS", "0") or 0)
    comm = d if 0 < d < hw.num_sms else 16
    return float(hw.num_sms - comm)

def _profiles_dir() -> Path:
    return Path(__file__).resolve().parent / "profiles"

def load_curve_pool(hw_id: str, precision: str) -> Dict[Tuple[int, int], Dict[str, Any]]:
    """All measured (H, I) GEMM-curve documents for this (hw_id, precision), cached."""
    ck = f"{hw_id}|{precision}"
    if ck in _CURVE_POOL:
        return _CURVE_POOL[ck]
    pool: Dict[Tuple[int, int], Dict[str, Any]] = {}
    pdir = _profiles_dir()
    hits = sorted(pdir.glob(f"gemm__{hw_id}__*_{precision}.json"))
    if not hits:
        # Single-card zero-comm GEMM curves are EP-independent: fall back to sibling EP.
        base = _EP_SUFFIX_RE.sub("", str(hw_id))
        if base != hw_id:
            hits = sorted(pdir.glob(f"gemm__{base}_ep*__*_{precision}.json"))
    for p in hits:
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        pool[(int(doc["H"]), int(doc["I"]))] = doc
    _CURVE_POOL[ck] = pool
    return pool

def _nearest_curve(pool, H: int, I: int):
    """Nearest measured (H', I') by |log(HI/H'I')|; returns (doc, scale) or (None, 1)."""
    if not pool:
        return None, 1.0
    target = math.log(float(H * I))
    best = min(pool, key=lambda hi: abs(math.log(float(hi[0] * hi[1])) - target))
    scale = float(H * I) / float(best[0] * best[1])
    return pool[best], scale

def _extract_ols_te(cfg: Dict[str, Any], gk: str, n_blk: float, C: float) -> Optional[float]:
    """Warm per-CU-wave time (us/wave) from OLS slope of gemm_us vs (tiles * n_blk / C).

    Using the regression slope over tiles*n_blk/C >= 0.5 cancels the persistent kernel's
    ~40 us stage launch/barrier floor (which previously inflated tf1/te1 and crushed cu_comp_eff).
    """
    pts = [p for p in (cfg.get("points") or [])
           if p.get("n_act", 1) == 1 and (p.get("tiles") or 0) > 0 and p.get(gk)]
    if len(pts) < 2 or n_blk <= 0.0 or C <= 0.0:
        return None
    xy = sorted((float(p["tiles"]) * n_blk / C, float(p[gk])) for p in pts)
    big = [z for z in xy if z[0] >= 0.5]
    if len(big) < 2:
        big = xy
    mw = _fsum(z[0] for z in big) / len(big)
    my = _fsum(z[1] for z in big) / len(big)
    den = _fsum((z[0] - mw) * (z[0] - mw) for z in big)
    num = _fsum((z[0] - mw) * (z[1] - my) for z in big)
    if den > 1e-6 and num > 0.0:
        return num / den
    return xy[-1][1] / max(xy[-1][0], 1.0)

def _small_tile_us(cfg: Dict[str, Any], gk: str) -> Optional[float]:
    vs = [float(p[gk]) for p in (cfg.get("points") or [])
          if p.get("n_act", 1) == 1 and 0 < int(p.get("tiles", 0) or 0) <= 2 and p.get(gk)]
    return min(vs) if vs else None

def _tier_mix(p: Dict[str, Any]):
    t = p.get("tiers") or {}
    return [float(t.get(str(k), 0) or 0) for k in TIERS]

def _anchor_fw(tiles: float, nb: float, C: float, alpha: float) -> float:
    """f_wave the predictor will apply at this probe point, so anchors stay self-consistent.

    Reading a marginal wave rate off a probe point must divide out exactly the quantization
    the timeline re-applies; using full quantization here while the fit drives alpha_wave to
    its floor would remove it twice and under-price every big tier.
    """
    J = tiles * nb
    if J <= 0.0:
        return 1.0
    return 1.0 + alpha * (_ceil_div(J, C) / (J / C) - 1.0)

def _stage_floor(cfg: Dict[str, Any], gk: str, nb: float, C: float,
                 e16: float, e32: float, e64: float, alpha: float = 1.0) -> float:
    """Per-stage launch/barrier floor (us): measured minus the warm small-tier wave work.

    The probe's stage windows carry a ~25-150 us persistent-kernel floor that does not scale
    with tiles.  It must be removed before a marginal wave time is read off a big-tier point,
    otherwise the floor is folded into the tier rate (badly so on small shapes, where the
    whole stage is only a few waves long).
    """
    fs = []
    for p in (cfg.get("points") or []):
        if p.get("n_act", 1) != 1 or not p.get(gk):
            continue
        nt = _tier_mix(p)
        tiles = float(p.get("tiles") or 0) or _fsum(nt)
        if tiles <= 0.0 or nb <= 0.0 or C <= 0.0 or (nt[3] + nt[4]) > 0.0:
            continue
        small = (nt[0] * e16 + nt[1] * e32 + nt[2] * e64) * (nb / C)
        fs.append(float(p[gk]) - small * _anchor_fw(tiles, nb, C, alpha))
    if not fs:
        return 0.0
    fs.sort()
    n = len(fs)
    return max(0.0, fs[n // 2] if n % 2 else 0.5 * (fs[n // 2 - 1] + fs[n // 2]))

def _big_tier_corr(cfg: Dict[str, Any], gk: str, nb: float, C: float,
                   e16: float, e32: float, e64: float, alpha: float = 1.0, *,
                   mixed_tier_cost: str = "legacy") -> float:
    """Residual per-row efficiency of the 128/256 adaptive tiers relative to a 64-row tile.

    A t-row tile does t/64 times the work of a 64-row tile. A mixed probe
    measures the whole stage. Curves marked ``residual_v1`` subtract the 16/32/64-row
    work after removing the stage floor. Both tile groups use the wave
    correction for the full probe. Unmarked curves retain the original
    floor-only estimator because their hardware models were fit with it.
    """
    if mixed_tier_cost not in ("legacy", "residual_v1"):
        raise ValueError(f"Unknown mixed_tier_cost: {mixed_tier_cost!r}")
    if e64 <= 0.0:
        return 1.0
    floor = _stage_floor(cfg, gk, nb, C, e16, e32, e64, alpha)
    ratios = []
    for p in (cfg.get("points") or []):
        if p.get("n_act", 1) != 1 or not p.get(gk):
            continue
        nt = _tier_mix(p)
        tiles = float(p.get("tiles") or 0) or _fsum(nt)
        if tiles <= 0.0 or nb <= 0.0 or C <= 0.0:
            continue
        big = 2.0 * nt[3] + 4.0 * nt[4]
        if big <= 0.0:
            continue
        work = 0.25 * nt[0] + 0.5 * nt[1] + nt[2] + big
        fw = _anchor_fw(tiles, nb, C, alpha)
        pred = big * e64 * (nb / C) * fw
        meas = float(p[gk]) - floor
        if mixed_tier_cost == "residual_v1":
            small = (nt[0] * e16 + nt[1] * e32 + nt[2] * e64) * (nb / C)
            meas -= small * fw
        if pred > 1e-9 and meas > 0.0:
            ratios.append((big / work, meas / pred))
    if not ratios:
        return 1.0
    use = sorted(r for w, r in ratios if w >= 0.5) or sorted(r for _, r in ratios)
    n = len(use)
    med = use[n // 2] if n % 2 else 0.5 * (use[n // 2 - 1] + use[n // 2])
    # Guard invalid measurements and enforce the model's simultaneous 5-tier invariants
    # (non-decreasing tile time e64 <= e128 <= e256 and non-increasing per-row cost
    # e256/256 <= e128/128 <= e64/64 -> 0.25 <= corr <= 1.0) so a noisy short-K single
    # big-tier spike cannot backward-inflate directly measured a16/a32/a64 OLS slopes.
    if not math.isfinite(med) or med <= 0.0:
        return 1.0
    return max(0.25, min(1.0, med))

def _cold_wave_us(nb: float, C: float, stage: str, H: int, I: int,
                  hp: HwParams, scale: float, b_hbm_gbps: float = 0.0) -> float:
    """HBM roofline for one full wave of COLD first tiles (us).

    A first tile must stream its own weight column block from HBM; the warm OLS slope cannot
    price that.  Uses the L0 single-wave HBM peak (``b_hbm_gbps``) so the curve lookup stays
    independent of the multi-expert scattered streaming rate ``hp.b_mem``.
    """
    b_peak = b_hbm_gbps if b_hbm_gbps > 0.0 else hp.b_mem
    if nb <= 0.0 or b_peak <= 0.0:
        return 0.0
    b_w = byte_widths(hp.precision)[0]
    if stage == "g1":
        cols = float(I) / nb; K = float(H); wmul = 2.0
    else:
        cols = float(H) / nb; K = float(I); wmul = 1.0
    return C * cols * K * wmul * b_w / (b_peak * 1e3) * scale

def _curve_tile_times(curve: Dict[str, Any], key: str, stage: str, adaptive: bool,
                      bm: int, H: int, I: int, hp: HwParams, scale: float,
                      b_hbm_gbps: float = 0.0):
    """Per-tier (af, ae) or fixed (tf, te) compute wave times from a measured curve.

    ``ae``/``te`` are warm marginal wave times (OLS slopes cancel the per-stage launch floor);
    adaptive tiers 16/32/64 map onto the measured a16/a32/a64 curves and 128/256 scale with
    tile work, anchored on the adaptive curve's own floor-corrected big-tier points.
    ``af``/``tf`` are cold first-tile times: at least the HBM roofline for streaming that
    tile's weight column block, which a warm slope cannot price.
    """
    curves = curve.get("curves", {}) or {}
    gk = "gemm1_us" if stage == "g1" else "gemm2_us"
    nb_key = "n_blk1" if stage == "g1" else "n_blk2"
    default_nb = float(I // 128) if stage == "g1" else float(H // 256)
    C = float(hp.num_sms or 80)

    def _cfg(k: str, fb: Optional[str] = None):
        return curves.get(k) or (curves.get(fb) if fb else None)

    def _get_te(k: str, fb: Optional[str] = None) -> Optional[float]:
        c = _cfg(k, fb)
        if not c:
            return None
        nb = float(c.get(nb_key, default_nb) or default_nb)
        t = _extract_ols_te(c, gk, nb, float(c.get("num_sms", C) or C))
        if t is not None:
            return t * scale
        raw = c.get("te1" if stage == "g1" else "te2")
        return float(raw) * scale if raw is not None else None

    def _cold(k: str, fb: Optional[str] = None) -> float:
        c = _cfg(k, fb)
        if not c:
            return 0.0
        nb = float(c.get(nb_key, default_nb) or default_nb)
        return _cold_wave_us(nb, float(c.get("num_sms", C) or C), stage, H, I, hp, scale, b_hbm_gbps)

    if not adaptive:
        fb = f"a{bm}"
        te = _get_te(key, fb)
        if te is None:
            te = _get_te("a64", "auto")
        if te is not None:
            tf = te
            suf = key[len(fb):] if key.startswith(fb) else ""
            # A bm-row tile does bm/256 of a 256-row tile's mainloop work.  On short-K stages
            # the fixed-curve OLS slope is floor-dominated noise and can land far BELOW that
            # work floor, which would make a fixed-BM arm look several times cheaper per row
            # than the adaptive plan at the same tile height and invert the selection.
            alut = _curve_tile_times(curve, f"auto{suf}", stage, True, bm, H, I, hp, scale, b_hbm_gbps)
            te = max(te, bm * alut[4][1] / 256.0)
            tf = max(tf, te)
            if bm < 64:
                ref_key = f"a64{suf}" if f"a64{suf}" in curves else "a64"
                cfg = curves.get(key) or curves.get(fb)
                ref = curves.get(ref_key)
                cr = 1.0
                if cfg and ref:
                    s_us, r_us = _small_tile_us(cfg, gk), _small_tile_us(ref, gk)
                    if s_us and r_us and r_us > 0.0:
                        cr = max(1.0, min(2.0, s_us / r_us))
                ref_te = _get_te(ref_key, "a64")
                if ref_te is not None:
                    tf = max(te, ref_te * cr)
            return (max(tf, _cold(key, fb)), te)
        return _route_a_tile(bm, stage, H, I, hp, scale)

    suf = key[4:] if key.startswith("auto") else ""
    t16 = _get_te(f"a16{suf}", "a16") or _get_te(f"a64{suf}", "a64")
    if t16 is not None:
        t32 = _get_te(f"a32{suf}", "a32") or t16
        t64 = _get_te(f"a64{suf}", "a64") or t32
        e16 = t16
        e32 = max(e16, t32)
        e64 = max(e32, t64)
        corr = 1.0
        acfg = curves.get(key) or curves.get("auto")
        if acfg and scale > 0.0:
            anb = float(acfg.get(nb_key, default_nb) or default_nb)
            aC = float(acfg.get("num_sms", C) or C)
            corr = _big_tier_corr(acfg, gk, anb, aC, e16 / scale, e32 / scale, e64 / scale,
                                  hp.alpha_wave, mixed_tier_cost=curve.get("mixed_tier_cost", "legacy"))
        e128 = max(e64, 2.0 * e64 * corr)
        e256 = max(e128, 4.0 * e64 * corr)
        # Work-consistency floor: no tier may be cheaper per row than the measured big-tier
        # anchor (small tiles are LESS efficient, never more).
        row = e256 / 256.0
        ae = [max(e, t * row) for e, t in zip((e16, e32, e64, e128, e256), TIERS)]
        cold = _cold(key, "auto")
        af = [max(a, cold) for a in ae]
        return list(zip(af, ae))
    return [_route_a_tile(t, stage, H, I, hp, scale) for t in TIERS]

def _route_a_tile(bm: int, stage: str, H: int, I: int, hp: HwParams, scale: float):
    """Single P_peak roofline tile time (cold tf, warm te) for one BM, no measurement.

    tf = max(BM*flops_row / P_tc(BM), weight_pass / B_mem); te = compute only (L2-warm).
    P_tc(BM) = p_peak*BM/(BM+bm_half) is the one saturating tile-utilization curve.
    """
    flops_row = (4.0 if stage == "g1" else 2.0) * H * I
    wp_bytes = (2.0 if stage == "g1" else 1.0) * H * I * byte_widths(hp.precision)[0]
    p_tc = hp.p_peak * bm / (bm + hp.bm_half) * 1e6        # flops/us
    b_mem_us = hp.b_mem * 1e3
    t_tc = bm * flops_row / p_tc * scale
    t_wp = wp_bytes / b_mem_us * scale
    return (max(t_tc, t_wp), t_tc)

def _ceil_div(a: float, b: float) -> float:
    return math.ceil(a / b) if b > 0 else 0.0
