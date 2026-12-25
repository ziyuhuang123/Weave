from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import math
from ._model_profiles import OpProfile, Variant, _fsum

def rank_histograms_from_global(hist: Sequence[int], world: int) -> List[List[int]]:
    """Split a global expert histogram (length E) into per-rank local-expert histograms."""
    e = len(hist)
    epr = e // world
    return [list(map(int, hist[j * epr:(j + 1) * epr])) for j in range(world)]

def rank_histograms_from_topk(topk: Sequence[Sequence[int]], num_experts: int, world: int) -> List[List[int]]:
    hist = [0] * num_experts
    for row in topk:
        for x in row:
            if x >= 0:
                hist[int(x)] += 1
    return rank_histograms_from_global(hist, world)

@dataclass
class Prediction:
    variant: str
    us: float
    bottleneck_rank: int
    k_tiles: int
    rows: int
    per_rank_us: List[float]
    chosen: bool = False

def chosen_prediction(preds: Sequence[Prediction]) -> Prediction:
    """Return the prediction the returned env actually launches (respecting regret guard)."""
    for p in preds:
        if p.chosen:
            return p
    return preds[0]

def greedy_plan_counts(m: int) -> Tuple[int, int, int, int, int]:
    """Tile counts (BM 256/128/64/32/16) the adaptive MI308X kernel plans for one expert with ``m`` rows."""
    if m <= 0:
        return (0, 0, 0, 0, 0)
    q = (int(m) + 15) // 16
    base, rem = q // 16, q % 16
    n256 = base + (1 if rem >= 12 else 0)
    n128 = 1 if 6 <= rem <= 11 else 0
    n64 = 1 if rem in (3, 4, 5, 11) else 0
    n32 = 1 if rem in (2, 10) else 0
    n16 = 1 if rem in (1, 5, 9) else 0
    return (n256, n128, n64, n32, n16)

def cap64_plan_counts(m: int) -> Tuple[int, int, int, int, int]:
    """Tile counts of the kernel's cap64 plan (small-rank regime, wsum < 2560)."""
    if m <= 0:
        return (0, 0, 0, 0, 0)
    q = (int(m) + 15) // 16
    base, rem = q // 4, q % 4
    n64 = base + (1 if rem == 3 else 0)
    n32 = 1 if rem == 2 else 0
    n16 = 1 if rem == 1 else 0
    return (0, 0, n64, n32, n16)

def features_from_hists(rank_hists: Sequence[Sequence[int]], bms: Iterable[int]) -> List[Dict[str, Any]]:
    bm_list = [int(bm) for bm in bms]
    features = []
    for h in rank_hists:
        experts = sum(1 for m in h if m > 0)
        rows = sum(int(m) for m in h if m > 0)
        hot = max((int(m) for m in h if m > 0), default=0)
        # Kernel cap64 switch (WEAVE_BM_TIER_MODE=2): ranks whose 16-rounded row
        # total is below 2560 plan with {64,32,16} tiles instead of the full greedy.
        wsum = sum(((int(m) + 15) // 16) * 16 for m in h if m > 0)
        counts = cap64_plan_counts if wsum < 2560 else greedy_plan_counts
        plan = [counts(m) for m in h]
        tiers = [0, 0, 0, 0, 0]
        firsts = [0, 0, 0, 0, 0]
        for c in plan:
            n256, n128, n64, n32, n16 = c
            tiers[0] += n16; tiers[1] += n32; tiers[2] += n64
            tiers[3] += n128; tiers[4] += n256
            if n256 > 0: firsts[4] += 1
            elif n128 > 0: firsts[3] += 1
            elif n64 > 0: firsts[2] += 1
            elif n32 > 0: firsts[1] += 1
            elif n16 > 0: firsts[0] += 1
        features.append({
            "experts": experts,
            "rows": rows,
            "k_tiles": {bm: sum(math.ceil(m / bm) for m in h if m > 0) for bm in bm_list},
            "hot_rows": hot,
            "flat_rows": rows * rows // max(1, experts * hot),
            "plan_tiles": sum(sum(c) for c in plan),
            "plan_pad": sum(256 * c[0] + 128 * c[1] + 64 * c[2] + 32 * c[3] + 16 * c[4] for c in plan),
            "tiers": tiers,
            "firsts": firsts,
            "hist": [int(m) for m in h],
        })
    mean = _fsum(f["rows"] for f in features) / max(1, len(features))
    for f in features:
        f["mean_rows"] = mean
    return features

def features_from_topk(topk: Sequence[Sequence[int]], num_experts: int, world: int,
                       bms: Iterable[int]) -> List[Dict[str, Any]]:
    """Exact per-rank features of one step from the global (S, K) top-k table."""
    epr = num_experts // world
    s = len(topk)
    tokens = max(1, s // world)
    hist = [0] * num_experts
    r_in = [0] * world
    u_in = [0] * world
    for t, row in enumerate(topk):
        src = min(t // tokens, world - 1)
        hit = set()
        for x in row:
            x = int(x)
            if x < 0:
                continue
            hist[x] += 1
            d = x // epr
            if d != src:
                r_in[d] += 1
                hit.add(d)
        for d in hit:
            u_in[d] += 1
    feats = features_from_hists(rank_histograms_from_global(hist, world), bms)
    for j, f in enumerate(feats):
        f["r_in"], f["u_in"] = r_in[j], u_in[j]
    return feats

def _kt(f: Dict[str, Any], bm: int) -> int:
    k = f["k_tiles"]
    return int(k[bm] if bm in k else k[str(bm)])

def _quant_tiles(k: int, w: int) -> int:
    return w * ((k + w - 1) // w) if w > 0 else k

def rank_cost_us(
    experts: float,
    rows: float,
    kx1: float,
    kx2: float,
    r_in: float,
    u_in: float,
    hot_rows: float,
    tau_us: float,
    tau_extra_us: float,
    tau_extra2_us: float,
    gamma_us: float,
    psi_us: float,
    dup_us: float,
    overlap_inv_p: float,
    hot_us: float = 0.0,
    flat_us: float = 0.0,
    flat_val: float = 0.0,
    imbal_us: float = 0.0,
    excess_rows: float = 0.0,
    comp_row_us: float = 0.0,
    span_us: float = 0.0,
    span_cap: float = 256.0,
    comm_rows: Optional[float] = None,
) -> float:
    """Single canonical per-rank cost formula (us, excluding T0).

    Used identically by offline prediction, runtime selection, and roofline fitting.
    """
    comp = tau_us * experts + tau_extra_us * kx1 + tau_extra2_us * kx2
    if flat_us != 0.0 and flat_val != 0.0:
        comp += flat_us * flat_val
    if comp_row_us != 0.0 and rows > 0.0:
        comp += comp_row_us * rows
    if span_us > 0.0 and hot_rows > 0.0 and rows > 0.0:
        h_cap = hot_rows if hot_rows < span_cap else span_cap
        strag = span_us * h_cap * (hot_rows / rows)
        if strag > comp:
            comp = strag
    dup_in = r_in - u_in if r_in > u_in else 0.0
    c_rows = rows if comm_rows is None else comm_rows
    comm = gamma_us * c_rows + psi_us * u_in + dup_us * dup_in
    if imbal_us != 0.0 and excess_rows > 0.0:
        comm += imbal_us * excess_rows
    # Real-GPU three-segment timeline: max(comp, comm) + c_cont * min(comp, comm).
    # Zero Minkowski p-norm exponentiation; overlap_inv_p is the packed c_cont slot.
    c_cont = 0.0 if overlap_inv_p <= 0.02 else (1.0 if overlap_inv_p >= 0.999 else overlap_inv_p)
    hi = comp if comp >= comm else comm
    lo = comp if comp <= comm else comm
    c = hi + c_cont * lo
    if hot_us > 0.0 and hot_rows > 0.0:
        c += hot_us * hot_rows
    return c

def _variant_rank_cost(v: Variant, f: Dict[str, Any],
                       default_mean_rows: Optional[float] = None) -> Tuple[float, int, int]:
    n_act = int(f["experts"])
    w = int(getattr(v, "tile_workers", 0) or 0)
    use_plan = bool(getattr(v, "adaptive_plan", False))
    sub64 = v.adaptive_sub64()
    if sub64:
        k1 = _quant_tiles(_kt(f, int(v.block_m)), w)
        kx1 = k1 - n_act if k1 > n_act else 0
        pt = int(f.get("plan_tiles", 0))
        kx2 = pt - n_act if pt > n_act else 0
        tx2 = float(v.tau_extra2_us or 0.0)
        flat_val = 0
    elif use_plan:
        k1 = int(f.get("plan_tiles", 0))
        kx1 = k1 - n_act if k1 > n_act else 0
        kx2 = 0
        tx2 = 0.0
        flat_val = int(f.get("plan_pad", 0))
    else:
        k1 = _quant_tiles(_kt(f, int(v.block_m)), w)
        kx1 = k1 - n_act if k1 > n_act else 0
        if v.gemm2_separate():
            k2 = _quant_tiles(_kt(f, v.bm2()), w)
            kx2 = k2 - n_act if k2 > n_act else 0
            tx2 = float(v.tau_extra2_us or 0.0)
        else:
            kx2 = 0
            tx2 = 0.0
        flat_val = int(f.get("flat_rows", 0))
    rows = int(f["rows"])
    mean_rows = (float(f["mean_rows"]) if "mean_rows" in f
                 else (float(default_mean_rows) if default_mean_rows is not None else float(rows)))
    excess = rows - mean_rows if rows > mean_rows else 0.0
    reg_cut = float(getattr(v, "regime_max_load", 0.0) or 0.0)
    use_low = reg_cut > 0.0 and n_act > 0 and (rows / float(n_act)) <= reg_cut
    t0_eff = float(v.t0_low_us) if use_low else float(v.t0_us)
    tau_eff = float(v.tau_low_us) if use_low else float(v.tau_us)
    span_cap = 256.0 if use_plan else float(int(v.block_m))
    c_rows = mean_rows if bool(getattr(v, "comm_mean_rows", False)) else float(rows)
    c = rank_cost_us(
        n_act, rows, kx1, kx2,
        int(f.get("r_in", 0)), int(f.get("u_in", 0)), int(f.get("hot_rows", 0)),
        tau_us=tau_eff,
        tau_extra_us=float(v.tau2()),
        tau_extra2_us=tx2,
        gamma_us=float(v.gamma_us),
        psi_us=float(v.psi_us),
        dup_us=float(v.dup_us),
        overlap_inv_p=float(v.overlap_inv_p),
        hot_us=float(v.hot_us),
        flat_us=float(v.flat_us),
        flat_val=flat_val,
        imbal_us=float(getattr(v, "imbal_us", 0.0)),
        excess_rows=excess,
        comp_row_us=float(getattr(v, "comp_row_us", 0.0)),
        span_us=float(getattr(v, "span_us", 0.0)),
        span_cap=span_cap,
        comm_rows=c_rows,
    )
    return t0_eff + c, k1, rows

def _op_predict_features(v: Variant, feats: Sequence[Dict[str, Any]]) -> Prediction:
    default_mean = sum(int(f["rows"]) for f in feats) / max(1, len(feats))
    per = [_variant_rank_cost(v, f, default_mean_rows=default_mean) for f in feats]
    j = max(range(len(per)), key=lambda i: per[i][0])
    return Prediction(
        v.name,
        per[j][0],
        j,
        per[j][1],
        per[j][2],
        [round(p[0], 3) for p in per],
    )

def _gain_clears_error(profile: OpProfile, name: str, us: float,
                       ref_name: str, ref_us: float, min_gain: Optional[float] = None) -> bool:
    """Is the predicted gain over the reference larger than the model's own fit error?

    Margin = sum of the two variants' relative fit rms (conservative bound on the
    error of the predicted difference); fallback 3% without fit statistics.
    """
    if ref_us <= 0:
        return True
    margin = min_gain
    if margin is None:
        margin = sum(float((profile.variant(n).fit or {}).get("rms_rel", 0.0))
                     for n in (name, ref_name))
        if margin <= 0:
            margin = 0.03
    return us <= ref_us * (1.0 - margin)
