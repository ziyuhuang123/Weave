"""Heavy fitting, interpolation and lookup helpers for GemmCurve."""
from __future__ import annotations

import math
import statistics
from typing import Any, Dict, List, Optional, Sequence, Tuple
def lut_from_points(pts: Sequence[Dict[str, Any]], bm: int) -> Optional[List[float]]:
    """Unbiased, spike-immune 256-entry per-m tau(m) LUT directly from raw probe points.

    At each fixed m, the Theil-Sen median pairwise slope (us_j - us_i) / (waves_j - waves_i)
    over distinct wave counts (dw >= 4) cancels the shared launch floor t0_probe without
    per-config OLS intercept drift (which previously biased bk256 vs bm16 by ~30 us).
    In the single-tile region 1 <= m <= bm (identical weight bytes, strictly increasing
    active rows), Pool-Adjacent-Violators isotonicity enforces physical monotonicity.
    """
    by_m: Dict[int, List[Tuple[float, float]]] = {}
    for p in pts:
        w = float(p.get("waves", 0.0) or 0.0)
        u = float(p.get("us", 0.0) or 0.0)
        if w > 0.0 and u > 0.0:
            by_m.setdefault(int(p["m"]), []).append((w, u))
    if not by_m:
        return None
    t0s: List[float] = []
    slopes: Dict[int, float] = {}
    for m, wu in sorted(by_m.items()):
        by_w: Dict[float, List[float]] = {}
        for w, u in wu:
            by_w.setdefault(w, []).append(u)
        wus = sorted((w, statistics.median(us)) for w, us in by_w.items())
        pair_s = [
            (wus[j][1] - wus[i][1]) / (wus[j][0] - wus[i][0])
            for i in range(len(wus)) for j in range(i + 1, len(wus))
            if (wus[j][0] - wus[i][0]) >= 4.0 and wus[j][1] > wus[i][1]
        ]
        if pair_s:
            sl = statistics.median(pair_s)
            slopes[m] = sl
            t0s.append(statistics.median([u - sl * w for w, u in wus]))
    t0_common = max(15.0, min(65.0, statistics.median(t0s) if t0s else 40.0))
    for m, wu in sorted(by_m.items()):
        if m not in slopes:
            vals = [(u - t0_common) / w for w, u in wu if u > t0_common]
            if vals:
                slopes[m] = statistics.median(vals)
    if not slopes:
        return None
    sm_ms = sorted(m for m in slopes if m <= bm)
    if len(sm_ms) >= 2:
        blocks = [[slopes[m], 1] for m in sm_ms]
        i = 0
        while i < len(blocks) - 1:
            if blocks[i][0] > blocks[i + 1][0]:
                tw = blocks[i][1] + blocks[i + 1][1]
                avg = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / tw
                blocks[i] = [avg, tw]
                blocks.pop(i + 1)
                if i > 0:
                    i -= 1
            else:
                i += 1
        idx = 0
        for val, cnt in blocks:
            for _ in range(cnt):
                slopes[sm_ms[idx]] = val
                idx += 1
    ms = sorted(slopes)
    vals = [slopes[m] for m in ms]
    lut: List[float] = []
    for m in range(1, 257):
        if m <= ms[0]:
            lut.append(vals[0])
        elif m >= ms[-1]:
            lut.append(vals[-1])
        else:
            hi = next(i for i, x in enumerate(ms) if x >= m)
            lo = hi - 1
            span = ms[hi] - ms[lo]
            w = (m - ms[lo]) / span if span > 0 else 0.0
            lut.append(vals[lo] + w * (vals[hi] - vals[lo]))
    return lut


def tau_lut(self, cfg: Dict[str, Any], **kw) -> Optional[List[float]]:
    """Measured per-task-wave time indexed by per-expert valid rows, m = 1..256.

    Scheme B's ``t_tile^meas(m; cfg)``: prefers the unbiased Theil-Sen + monotone LUT
    extracted from the probe's raw ``(n_act, m, waves, us)`` points when present, and
    falls back to ``tau_by_m`` for synthetic documents without raw points.  Returns None
    when this config has no measured curve (the caller then uses Route A).
    """
    c = self._lookup(cfg)
    if c is None:
        return None
    bm = int(cfg["BM"])
    pts = c.get("points")
    if pts:
        lut = self._lut_from_points(pts, bm)
        if lut is not None:
            return lut
    by_m = c.get("tau_by_m") or {}
    if not by_m:
        return None
    tau_full = float(c.get("tau_task_us") or 0.0)
    ms = sorted(int(k) for k in by_m)
    vals = [float(by_m[str(m)]) for m in ms]
    lut = []
    for m in range(1, 257):
        if m > bm and tau_full > 0.0:
            lut.append(tau_full)
            continue
        if m <= ms[0]:
            lut.append(vals[0])
        elif m >= ms[-1]:
            lut.append(vals[-1])
        else:
            hi = next(i for i, x in enumerate(ms) if x >= m)
            lo = hi - 1
            span = ms[hi] - ms[lo]
            w = (m - ms[lo]) / span if span > 0 else 0.0
            lut.append(vals[lo] + w * (vals[hi] - vals[lo]))
    return lut


def probe_t0_info(self) -> Dict[str, Any]:
    """Probe-wide robust launch floor (us), giving each fixed-BM config one vote.

    Computes one median intercept per qualifying fixed-BM configuration (across distinct
    wave spans ``dw >= 4.0``), then takes the median across configurations so densely
    sampled configs cannot dominate the floor.  Clamps to ``[15.0, 65.0]`` us and records
    whether clamping activated.  Instance-local (never shared across ``GemmCurve`` objects).
    """
    if self._probe_t0_info_cache is not None:
        return dict(self._probe_t0_info_cache)
    seen_ids = set()
    ordered_curves: List[Tuple[str, Dict[str, Any]]] = []
    for k, c in self.by_cfg_full.items():
        if id(c) not in seen_ids:
            seen_ids.add(id(c))
            ordered_curves.append((k, c))
    for k, c in self.by_cfg.items():
        if id(c) not in seen_ids:
            seen_ids.add(id(c))
            ordered_curves.append((k, c))
    ordered_curves.sort(key=lambda item: item[0])

    cfg_t0s: List[float] = []
    for _, c in ordered_curves:
        pts = c.get("points") or []
        if not pts:
            continue
        by_m: Dict[int, List[Tuple[float, float]]] = {}
        for p in pts:
            w = float(p.get("waves", 0.0) or 0.0)
            u = float(p.get("us", 0.0) or 0.0)
            if math.isfinite(w) and math.isfinite(u) and w > 0.0 and u > 0.0:
                by_m.setdefault(int(p["m"]), []).append((w, u))
        m_t0s: List[float] = []
        for _m, wu in sorted(by_m.items()):
            by_w: Dict[float, List[float]] = {}
            for w, u in wu:
                by_w.setdefault(w, []).append(u)
            wus = sorted((w, statistics.median(us)) for w, us in by_w.items())
            ss = [
                (wus[j][1] - wus[i][1]) / (wus[j][0] - wus[i][0])
                for i in range(len(wus)) for j in range(i + 1, len(wus))
                if (wus[j][0] - wus[i][0]) >= 4.0 and wus[j][1] > wus[i][1]
            ]
            if ss:
                sl = statistics.median(ss)
                m_t0s.append(statistics.median([u - sl * w for w, u in wus]))
        if m_t0s:
            cfg_t0s.append(statistics.median(m_t0s))

    if not cfg_t0s:
        info = {"t0_us": None, "raw_t0_us": None, "clamped": False, "n_configs": 0}
    else:
        raw_t0 = float(statistics.median(cfg_t0s))
        clamped_t0 = max(15.0, min(65.0, raw_t0))
        info = {
            "t0_us": clamped_t0,
            "raw_t0_us": raw_t0,
            "clamped": clamped_t0 != raw_t0,
            "n_configs": len(cfg_t0s),
        }
    self._probe_t0_info_cache = info
    return dict(info)


def extract_single_tile_core(
    pts: Sequence[Dict[str, Any]],
    bm: int,
    fallback_tau: float = 0.0,
    *,
    l2_bytes: float = 0.0,
    expert_weight_bytes: float = 0.0,
    probe_t0: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Core vendor-neutral single-tile extraction shared by params and LUT APIs.

    1. ``i_hot`` (warm full-tile slope, us/wave) is extracted from exact multiples
       ``m = j * bm`` at fixed ``n_act``.  When valid ``l2_bytes`` and
       ``expert_weight_bytes`` are provided, ``n_act`` is restricted to L2-resident
       working sets (``n_act * expert_weight_bytes <= l2_bytes``), falling back cleanly
       to the smallest observed ``n_act`` and then all ``n_act`` if no qualifying pairs
       (``dw >= 4.0``) exist.  This avoids double-counting L2 eviction already priced by
       ``T_reload`` in the timeline model.
    2. Single-tile slopes ``s(m)`` for ``1 <= m <= bm``: compute the maximum within-``m``
       wave span ``max_single_dw`` across all valid finite points before any timing
       filter.  When ``max_single_dw <= 6.0`` and a shared ``probe_t0`` is available,
       use through-origin WLS ``sum(w * (u - probe_t0)) / sum(w^2)`` over ``u > probe_t0``
       to suppress 2-point timer-tick amplification (falling back to Theil-Sen if no
       point exceeds ``probe_t0``); otherwise use Theil-Sen median pairwise slope.
    3. Cold excess contract: ``d_cold = max(0.0, s_bm - i_hot) >= 0.0``, so
       ``i_hot + d_cold == max(i_hot, s_bm)`` (exact equality with ``s_bm`` whenever
       ``i_hot <= s_bm``).
    """
    bm_i = max(1, int(bm))
    tmp: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
    for p in pts:
        w = float(p.get("waves", 0.0) or 0.0)
        u = float(p.get("us", 0.0) or 0.0)
        if math.isfinite(w) and math.isfinite(u) and w > 0.0 and u > 0.0:
            tmp.setdefault((int(p["m"]), int(p.get("n_act", 1))), []).append((w, u))
    if not tmp:
        return None
    by_mn = {k: (statistics.median(x[0] for x in v), statistics.median(x[1] for x in v))
             for k, v in tmp.items()}
    nacts = sorted({na for _, na in by_mn})
    has_l2 = (
        math.isfinite(l2_bytes) and l2_bytes > 0.0
        and math.isfinite(expert_weight_bytes) and expert_weight_bytes > 0.0
    )
    if has_l2:
        in_l2 = [na for na in nacts if float(na) * float(expert_weight_bytes) <= float(l2_bytes)]
        if in_l2:
            use_nacts = in_l2
            l2_mode = "in_l2"
        else:
            use_nacts = [nacts[0]]
            l2_mode = "min_nact"
    else:
        use_nacts = nacts
        l2_mode = "pooled"

    def _collect_hot(na_list: Sequence[int]) -> List[float]:
        hs: List[float] = []
        for na in na_list:
            mults = sorted(m for (m, a) in by_mn if a == na and m >= bm_i and m % bm_i == 0)
            if len(mults) >= 2:
                w0, u0 = by_mn[(mults[0], na)]
                for m_hi in mults[1:]:
                    w1, u1 = by_mn[(m_hi, na)]
                    if w1 - w0 >= 4.0 and u1 > u0:
                        hs.append((u1 - u0) / (w1 - w0))
        return hs

    hot_slopes = _collect_hot(use_nacts)
    if not hot_slopes and use_nacts != nacts:
        hot_slopes = _collect_hot(nacts)
        l2_mode = "pooled_fallback"

    if hot_slopes:
        i_hot = float(statistics.median(hot_slopes))
    elif math.isfinite(fallback_tau) and fallback_tau > 0.0:
        i_hot = float(fallback_tau)
        l2_mode = "fallback_tau"
    else:
        return None

    single_ms = sorted({m for (m, _) in by_mn if 1 <= m <= bm_i})
    max_single_dw = 0.0
    pair_slopes: Dict[int, float] = {}
    pairs_by_m: Dict[int, List[Tuple[float, float]]] = {}
    for m in single_ms:
        pairs = sorted((by_mn[(m, na)][0], by_mn[(m, na)][1]) for na in nacts if (m, na) in by_mn)
        pairs_by_m[m] = pairs
        if len(pairs) >= 2:
            max_single_dw = max(max_single_dw, pairs[-1][0] - pairs[0][0])
            ss = [
                (pairs[j][1] - pairs[i][1]) / (pairs[j][0] - pairs[i][0])
                for i in range(len(pairs)) for j in range(i + 1, len(pairs))
                if pairs[j][0] - pairs[i][0] >= 4.0 and pairs[j][1] > pairs[i][1]
            ]
            if ss:
                pair_slopes[m] = float(statistics.median(ss))

    use_wls = (
        max_single_dw <= 6.0
        and probe_t0 is not None
        and math.isfinite(probe_t0)
    )
    raw_single_slopes: Dict[int, float] = {}
    if use_wls:
        from .model import _fsum
    for m in single_ms:
        slope_val: Optional[float] = None
        if use_wls:
            pairs = pairs_by_m[m]
            # Use _fsum (version-independent Neumaier summation) rather than builtin
            # sum(), whose float accumulation changed between Python 3.10/3.11 and 3.12+.
            num = float(_fsum(w * (u - float(probe_t0)) for w, u in pairs if u > float(probe_t0)))
            den = float(_fsum(w * w for w, u in pairs if u > float(probe_t0)))
            if den > 0.0:
                slope_val = float(num / den)
        if slope_val is None:
            slope_val = pair_slopes.get(m)
        if slope_val is not None and math.isfinite(slope_val):
            raw_single_slopes[m] = float(slope_val)

    s_bm = raw_single_slopes.get(bm_i)
    s_1 = raw_single_slopes.get(1)
    if s_1 is None:
        s_1 = raw_single_slopes.get(4)
    if s_bm is not None and s_1 is not None:
        row_span = max(0.0, s_bm - s_1)
        i_min_2pt = max(0.35 * i_hot, i_hot - row_span)
        d_cold = max(0.0, s_bm - i_hot)
    else:
        i_min_2pt = 0.65 * i_hot
        d_cold = max(0.0, 0.25 * i_hot)

    return dict(
        i_hot=float(i_hot),
        i_min=float(i_min_2pt),
        d_cold=float(d_cold),
        raw_single_slopes=raw_single_slopes,
        single_ms=single_ms,
        max_single_dw=float(max_single_dw),
        used_wls=bool(use_wls),
        l2_mode=l2_mode,
        s_bm=s_bm,
    )


def lut_from_knots(knots: Sequence[Sequence[float]], bm: int,
                    i_hot: float) -> List[float]:
    """Expand piecewise-linear monotone knots ``[(m, us), ...]`` to a 256-entry LUT."""
    bm_i = max(1, int(bm))
    pts = sorted((int(m), float(u)) for m, u in knots)
    if not pts or pts[-1][0] < bm_i:
        pts.append((bm_i, float(i_hot)))
    ms = [p[0] for p in pts]
    vals = [p[1] for p in pts]
    lut: List[float] = []
    for r in range(1, 257):
        if r >= bm_i:
            lut.append(float(i_hot))
        elif r <= ms[0]:
            lut.append(vals[0])
        else:
            hi = next(k for k, m in enumerate(ms) if m >= r)
            lo = hi - 1
            m0, m1 = ms[lo], ms[hi]
            w = (r - m0) / (m1 - m0) if m1 > m0 else 0.0
            lut.append(vals[lo] + w * (vals[hi] - vals[lo]))
    return lut


def measured_single_tile_knots(
    pts: Sequence[Dict[str, Any]],
    bm: int,
    fallback_tau: float = 0.0,
    *,
    l2_bytes: float = 0.0,
    expert_weight_bytes: float = 0.0,
    probe_t0: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Extract isotonic warm single-tile knots ``[(m, us), ...]`` from multi-n_act points.

    Uses the shared L2-clean ``i_hot`` and WLS/Theil-Sen single-tile slopes from
    ``extract_single_tile_core``, clips warm slopes to ``[0.35 * i_hot, i_hot]`` before
    Pool-Adjacent-Violators isotonic regression (so the pinned ``bm`` endpoint cannot
    violate monotonicity), and preserves the sparse-data ``0.65 * i_hot`` floor when no
    ``1 <= m < bm`` slope survives.
    """
    core = extract_single_tile_core(
        pts, bm, fallback_tau,
        l2_bytes=l2_bytes,
        expert_weight_bytes=expert_weight_bytes,
        probe_t0=probe_t0,
    )
    if core is None:
        return None
    bm_i = max(1, int(bm))
    i_hot, d_cold = float(core["i_hot"]), float(core["d_cold"])
    raw_slopes: Dict[int, float] = {}
    for m, sl in core["raw_single_slopes"].items():
        if 1 <= m <= bm_i:
            raw_slopes[m] = max(0.35 * i_hot, min(i_hot, float(sl) - d_cold))
    if not any(m < bm_i for m in raw_slopes) and bm_i > 1:
        raw_slopes[1] = float(core["i_min"])
    raw_slopes[bm_i] = i_hot
    sm = sorted(raw_slopes)
    blocks = [[raw_slopes[m], 1] for m in sm]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            tw = blocks[i][1] + blocks[i + 1][1]
            blocks[i] = [(blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / tw, tw]
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1
    knots: List[List[float]] = []
    idx = 0
    for val, cnt in blocks:
        for _ in range(cnt):
            m_k = sm[idx]
            knots.append([int(m_k), float(i_hot if m_k == bm_i else val)])
            idx += 1
    return dict(i_hot=float(i_hot), i_min=float(knots[0][1]),
                d_cold=float(d_cold), knots=knots)
