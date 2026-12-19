"""Why did the runtime selector pick that variant?

This module explains a selection *after* it happened.  It is imported only by
``weave-moe explain`` and by tests: nothing in ``periodic.select`` / ``selector``
imports it, so the per-step path pays exactly zero for it (the module is not even
in ``sys.modules`` unless someone asks for an explanation).

The decision itself is **not** re-derived here: :func:`explain_selection` calls
``costmodel.select_table_rows`` -- the very function ``periodic._select_vec`` calls
-- and then replays the same arithmetic purely to decompose it into physical terms.
The replay is self-checked against the decision's own total, so the printed
breakdown can never silently drift from the number that drove the launch.

Physical terms (one coefficient set per compiled variant, fitted by
``costmodel_calibrate``)::

    comp = tau * active_experts
         + tau_extra * (k1_tiles - active_experts)
         + tau_extra2 * (k2_tiles - active_experts)
         + flat * plan_pad + comp_row * rows            # optional terms
    comm = gamma * rows + psi * unique_in + dup * (in_rows - unique_in)
         + imbal * max(0, rows - mean_rows)             # optional term
    T    = t0 + combine(comp, comm; p=1/overlap_inv_p) + hot * hot_rows

``combine`` is the overlap model: ``comp + comm`` (p = 1), ``max(comp, comm)``
(p = inf) or a p-norm of the two in between.  ``bottleneck`` names whichever of
the two dominates on the slowest rank.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import costmodel as cm
from .features import reduce_routing_vec

SCHEMA = "weave_selection_explanation/v1"


# ---------------------------------------------------------------------------
# public data model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RankTerms:
    """Decomposed cost of one variant on one rank (us)."""

    rank: int
    active_experts: int
    rows: int
    k1_tiles: int
    k2_tiles: int
    r_in: int
    u_in: int
    hot_rows: int
    regime: str
    t0_us: float
    tau_experts_us: float
    tau_extra_tiles_us: float
    tau_extra2_tiles_us: float
    flat_us: float
    comp_rows_us: float
    span_us: float
    compute_us: float
    comm_rows_us: float
    comm_unique_us: float
    comm_dup_us: float
    comm_imbal_us: float
    communicate_us: float
    combine: str
    combined_us: float
    hot_us: float
    total_us: float
    bottleneck: str

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


@dataclass(frozen=True)
class VariantExplanation:
    name: str
    total_us: float
    rank: int                     # slowest rank (the one the selector scores)
    terms: RankTerms
    rank_axis: Tuple[float, ...]  # per-rank totals, worst-rank selection is visible
    fit_rms_rel: Optional[float]
    switch_margin: float
    is_compiled_default: bool
    block_m: int
    rejected: str

    def to_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["terms"] = self.terms.to_dict()
        d["rank_axis"] = list(self.rank_axis)
        return d


@dataclass(frozen=True)
class SelectionExplanation:
    schema: str
    profile: str
    model: Dict[str, Any]
    tokens: Optional[float]
    routing: Optional[str]
    selected: str
    selected_id: int
    predicted_us: float
    decision: str
    top1_margin_us: float
    top1_margin_pct: float
    runner_up: Optional[str]
    features: List[Dict[str, int]]
    guards: Dict[str, Any]
    cp_select_agrees: Optional[bool]
    variants: Tuple[VariantExplanation, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["variants"] = [v.to_dict() for v in self.variants]
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=1, sort_keys=False)


# ---------------------------------------------------------------------------
# decomposition (mirrors _select_table_rows_py arithmetic, same op order)
# ---------------------------------------------------------------------------
def _combine(comp: float, comm: float, inv_p: float) -> Tuple[str, float]:
    """Three-segment real-GPU timeline: max + c_cont*min (``inv_p`` is the c_cont slot).

    Kept bit-identical to ``costmodel.rank_cost_us`` / the packed selector; the
    historical Minkowski exponent is gone, so the replay cannot drift on it.
    """
    c_cont = 0.0 if inv_p <= 0.02 else (1.0 if inv_p >= 0.999 else inv_p)
    return "three_segment", (comp if comp >= comm else comm) + c_cont * (comp if comp <= comm else comm)


def _rank_terms(table: cm.CoeffTable, v: int, r: Sequence[int], mean_rows: float,
                rank: int) -> RankTerms:
    po = v * cm.COEFF_STRIDE
    mo = v * cm.META_STRIDE
    c1 = 2 + table.meta_buf[mo]
    c2 = 2 + table.meta_buf[mo + 1]
    qw = table.meta_buf[mo + 3]
    flags = table.meta_buf[mo + 4]
    use_plan = bool(flags & cm.FLAG_ADAPTIVE_PLAN)
    sub64 = bool(flags & cm.FLAG_ADAPTIVE_SUB64)
    sep = bool(flags & cm.FLAG_GEMM2_SEPARATE)
    use_mean_comm = bool(flags & cm.FLAG_COMM_MEAN_ROWS)

    p = table.params_buf
    t0 = p[po]
    tau = p[po + 1]
    tx1 = p[po + 2]
    tx2 = p[po + 3]
    gam = p[po + 4]
    psi = p[po + 5]
    dup = p[po + 6]
    inv_p = p[po + 7]
    hot_c = p[po + 8]
    flat_c = p[po + 9]
    imb_c = p[po + 10]
    comp_r = p[po + 11]
    span_c = p[po + 12]
    span_cap = p[po + 13]
    reg_cut = p[po + 14]
    t0_low = p[po + 15]
    tau_low = p[po + 16]

    flat_col = 5 + len(table.bms)
    pad_col = 6 + len(table.bms)
    tile_col = 7 + len(table.bms)
    r_col = 2 + len(table.bms)
    u_col = 3 + len(table.bms)
    h_col = 4 + len(table.bms)

    n_act = r[0]
    r_rows = r[1]
    has_ext = len(r) > tile_col
    if sub64:
        k1 = qw * ((r[c1] + qw - 1) // qw) if qw > 0 else r[c1]
        kx1 = k1 - n_act if k1 > n_act else 0
        pt = r[tile_col] if has_ext else 0
        k2 = pt
        kx2 = pt - n_act if pt > n_act else 0
        flat_v = 0
    elif use_plan:
        k1 = r[tile_col] if has_ext else 0
        kx1 = k1 - n_act if k1 > n_act else 0
        k2 = 0
        kx2 = 0
        flat_v = r[pad_col] if has_ext else 0
    else:
        k1 = qw * ((r[c1] + qw - 1) // qw) if qw > 0 else r[c1]
        kx1 = k1 - n_act if k1 > n_act else 0
        if sep:
            k2 = qw * ((r[c2] + qw - 1) // qw) if qw > 0 else r[c2]
            kx2 = k2 - n_act if k2 > n_act else 0
        else:
            k2 = 0
            kx2 = 0
        flat_v = r[flat_col] if len(r) > flat_col else 0

    excess = r_rows - mean_rows if r_rows > mean_rows else 0.0
    use_low = reg_cut > 0.0 and n_act > 0 and (r_rows / float(n_act)) <= reg_cut
    t0_e = t0_low if use_low else t0
    tau_e = tau_low if use_low else tau

    t_tau = tau_e * n_act
    t_tx1 = tx1 * kx1
    t_tx2 = tx2 * kx2
    comp = t_tau + t_tx1 + t_tx2
    t_flat = 0.0
    if flat_c != 0.0 and flat_v != 0:
        t_flat = flat_c * flat_v
        comp += t_flat
    t_comp_row = 0.0
    if comp_r != 0.0 and r_rows > 0:
        t_comp_row = comp_r * r_rows
        comp += t_comp_row
    hot_v = r[h_col]
    t_span = 0.0
    if span_c > 0.0 and hot_v > 0 and r_rows > 0:
        h_cap = hot_v if hot_v < span_cap else span_cap
        strag = span_c * h_cap * (hot_v / float(r_rows))
        if strag > comp:
            t_span = strag - comp
            comp = strag

    r_in = r[r_col]
    u_in = r[u_col]
    dup_in = r_in - u_in if r_in > u_in else 0.0
    c_rows = mean_rows if use_mean_comm else float(r_rows)
    t_comm_rows = gam * c_rows
    t_comm_unique = psi * u_in
    t_comm_dup = dup * dup_in
    comm = t_comm_rows + t_comm_unique + t_comm_dup
    t_comm_imbal = 0.0
    if imb_c != 0.0 and excess > 0.0:
        t_comm_imbal = imb_c * excess
        comm += t_comm_imbal
    kind, combined = _combine(comp, comm, inv_p)
    t_hot = hot_c * hot_v if (hot_c > 0.0 and hot_v > 0) else 0.0
    total = t0_e + combined
    if t_hot:
        total += t_hot

    if comp > comm * 1.05:
        bottleneck = "compute"
    elif comm > comp * 1.05:
        bottleneck = "communicate"
    else:
        bottleneck = "balanced"
    return RankTerms(
        rank=rank, active_experts=n_act, rows=r_rows, k1_tiles=k1, k2_tiles=k2,
        r_in=r_in, u_in=u_in, hot_rows=hot_v,
        regime="low_load" if use_low else "nominal",
        t0_us=t0_e, tau_experts_us=t_tau, tau_extra_tiles_us=t_tx1,
        tau_extra2_tiles_us=t_tx2, flat_us=t_flat, comp_rows_us=t_comp_row,
        span_us=t_span, compute_us=comp,
        comm_rows_us=t_comm_rows, comm_unique_us=t_comm_unique,
        comm_dup_us=t_comm_dup, comm_imbal_us=t_comm_imbal, communicate_us=comm,
        combine=kind, combined_us=combined, hot_us=t_hot, total_us=total,
        bottleneck=bottleneck,
    )


# ---------------------------------------------------------------------------
# explanation
# ---------------------------------------------------------------------------
def _rows_from_vec(cpu_vec: Any, num_experts: int, world: int,
                   bms: Sequence[int]) -> List[List[int]]:
    return reduce_routing_vec(cpu_vec, int(num_experts), int(world), tuple(bms))


def explain_selection(profile: cm.OpProfile,
                      vec: Any = None,
                      *,
                      rows: Optional[Sequence[Sequence[int]]] = None,
                      num_experts: Optional[int] = None,
                      world: Optional[int] = None,
                      tokens: Optional[float] = None,
                      routing: Optional[str] = None,
                      default_block_m: Optional[int] = None,
                      min_gain: Optional[float] = None,
                      profile_path: Optional[str] = None,
                      check_cp: bool = True) -> SelectionExplanation:
    """Explain one selection for either a routing vector or an explicit feature matrix.

    ``vec`` is the all-reduced ``[hist(E), r_in(world), u_in(world)]`` vector the
    runtime selector consumes; ``rows`` is the already-reduced feature matrix
    (``features.reduce_routing_vec``).  Supply exactly one.
    """
    table = cm.pack_coeff_table(profile, profile.block_ms())
    m = profile.model
    E = int(m.get("E", 0))
    W = int(m.get("ep", world or 1))
    if rows is None:
        if vec is None:
            raise ValueError("supply a routing vector or a feature matrix")
        E = int(num_experts if num_experts is not None else E)
        W = int(world if world is not None else W)
        rows = _rows_from_vec(vec, E, W, table.bms)
    rows = [list(r) for r in rows]

    # The decision: exactly the call periodic._select_vec makes on this platform.
    idx, best_us, margin = cm.select_table_rows(
        table, rows, default_block_m=default_block_m, min_gain=min_gain)
    agree: Optional[bool] = None
    if check_cp and cm._CPP_SELECT_ROWS is not None:
        py_idx, py_us, _ = cm._select_table_rows_py(
            table, rows, default_block_m=default_block_m, min_gain=min_gain)
        agree = (py_idx == idx and abs(py_us - best_us) < 1e-9 * max(1.0, best_us))
        if not agree:
            raise RuntimeError(
                f"explain replay disagrees with the C++ selector: "
                f"cpp=({idx},{best_us}) python=({py_idx},{py_us})")

    mean_rows = sum(r[1] for r in rows) / max(1, len(rows))
    # Same tall-tile guard as the selector: mean rows/active-expert < 2 makes a
    # 64/128-row tile almost pure padding, so the selector drops those candidates.
    max_mean = 0.0
    any_active = False
    for r in rows:
        if r[0] > 0:
            any_active = True
            mm = r[1] / float(r[0])
            if mm > max_mean:
                max_mean = mm
    narrow_only = False
    if any_active and max_mean < 2.0:
        narrow_only = any(table.meta_buf[v * cm.META_STRIDE + 2] <= 32
                          for v in range(table.num_variants))

    explanations: List[VariantExplanation] = []
    totals: List[float] = []
    for v in range(table.num_variants):
        bm = int(table.meta_buf[v * cm.META_STRIDE + 2])
        pt = [_rank_terms(table, v, r, mean_rows, j) for j, r in enumerate(rows)]
        per_rank = tuple(t.total_us for t in pt)
        worst = max(range(len(pt)), key=lambda j: pt[j].total_us)
        totals.append(pt[worst].total_us)
        explanations.append(VariantExplanation(
            name=table.names[v],
            total_us=pt[worst].total_us,
            rank=pt[worst].rank,
            terms=pt[worst],
            rank_axis=per_rank,
            fit_rms_rel=float(table.params_buf[v * cm.COEFF_STRIDE + 18]) or None,
            switch_margin=float(table.params_buf[v * cm.COEFF_STRIDE + 17]),
            is_compiled_default=(v == table.default_idx),
            block_m=bm,
            rejected="",
        ))
    # self-check: the replay must reproduce the selector's own total
    if abs(totals[idx] - best_us) > 1e-9 * max(1.0, best_us):
        raise RuntimeError(
            f"term replay drifted from the selector: replay={totals[idx]!r} "
            f"selector={best_us!r} for {table.names[idx]}")

    order = sorted(range(len(totals)), key=lambda i: totals[i])
    argmin = order[0]
    if idx == argmin:
        decision = "cost_min"
    elif idx == table.default_idx:
        decision = "switch_guard" if table.has_switch_guard else "default_block_m_guard"
    else:
        decision = "default_block_m_guard"

    dcost = totals[table.default_idx] if 0 <= table.default_idx < len(totals) else math.inf
    runner_up = table.names[order[1]] if len(order) > 1 else None
    margin_us = (totals[order[1]] - totals[idx]) if len(order) > 1 else math.inf
    margin_pct = (margin_us / totals[idx] * 100.0) if (totals[idx] > 0 and len(order) > 1) else math.inf

    reasons: List[str] = [""] * len(totals)
    for i in order:
        if i == idx:
            reasons[i] = "selected"
            continue
        bm = int(table.meta_buf[i * cm.META_STRIDE + 2])
        ex = explanations[i]
        if narrow_only and bm > 32:
            reasons[i] = "excluded: mean rows/expert < 2, tall tiles are padding"
        elif totals[i] < totals[idx]:
            # cheaper on paper but not launched: the guard that overrode it
            if decision == "switch_guard" and table.default_idx >= 0:
                need = float(table.params_buf[i * cm.COEFF_STRIDE + 17])
                gain = (dcost - totals[i]) / dcost if dcost > 0 else 0.0
                reasons[i] = (
                    f"held by switch guard: predicted gain {gain * 100.0:.1f}% over the "
                    f"compiled default is below the required {need * 100.0:.1f}%")
            else:
                ref = table.default_idx if table.default_idx >= 0 else idx
                need = float(table.params_buf[i * cm.COEFF_STRIDE + 17])
                if min_gain is not None:
                    need = float(min_gain)
                else:
                    need = (float(table.params_buf[i * cm.COEFF_STRIDE + 18])
                            + float(table.params_buf[ref * cm.COEFF_STRIDE + 18]))
                    if need <= 0.0:
                        need = 0.03
                reasons[i] = (
                    f"held by default-BLOCK_M error guard: predicted gain "
                    f"{(dcost - totals[i]) / dcost * 100.0:.1f}% is inside the fit-error "
                    f"margin {need * 100.0:.1f}% for BLOCK_M {int(table.meta_buf[i * cm.META_STRIDE + 2])}")
        else:
            delta = totals[i] - totals[idx]
            rel = (delta / totals[idx] * 100.0) if totals[idx] > 0 else math.inf
            extra = ""
            if bm == int(table.meta_buf[idx * cm.META_STRIDE + 2]):
                extra = " (same BLOCK_M: prediction-only gap)"
            reasons[i] = f"slower: +{delta:.1f} us (+{rel:.1f}%){extra}"
    explanations = [VariantExplanation(**{**ex.__dict__, "rejected": r})
                    for ex, r in zip(explanations, reasons)]

    feats = []
    for j, r in enumerate(rows):
        feats.append(dict(rank=j, active_experts=r[0], rows=r[1],
                          k_tiles={int(bm): int(r[2 + i]) for i, bm in enumerate(table.bms)},
                          r_in=r[2 + len(table.bms)], u_in=r[3 + len(table.bms)],
                          hot_rows=r[4 + len(table.bms)]))
    guards = dict(
        compiled_default=table.names[table.default_idx] if table.default_idx >= 0 else None,
        has_switch_guard=bool(table.has_switch_guard),
        default_block_m=int(default_block_m) if default_block_m is not None else None,
        min_gain=float(min_gain) if min_gain is not None else None,
        narrow_only=bool(narrow_only),
        mean_rows_per_expert=round(max_mean, 4),
    )
    return SelectionExplanation(
        schema=SCHEMA,
        profile=str(profile_path or ""),
        model=dict(m),
        tokens=tokens,
        routing=routing,
        selected=table.names[idx],
        selected_id=int(idx),
        predicted_us=float(totals[idx]),
        decision=decision,
        top1_margin_us=float(margin_us),
        top1_margin_pct=float(margin_pct),
        runner_up=runner_up,
        features=feats,
        guards=guards,
        cp_select_agrees=agree,
        variants=tuple(explanations),
    )


def explain_topk(profile: cm.OpProfile, topk: Sequence[Sequence[int]],
                 **kwargs: Any) -> SelectionExplanation:
    """Explain a selection for a concrete global ``(S, K)`` top-k table.

    Builds the same all-reduced routing vector the runtime would see (expert
    histogram plus per-destination row/unique counts) and then defers to
    :func:`explain_selection`.
    """
    m = profile.model
    E, W = int(m["E"]), int(m.get("ep", 1))
    epr = max(1, E // W)
    tokens = max(1, len(topk) // W)
    hist = [0] * E
    r_in = [0] * W
    u_in = [0] * W
    for t, row in enumerate(topk):
        src = min(t // tokens, W - 1)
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
    vec = hist + r_in + u_in
    return explain_selection(profile, vec, num_experts=E, world=W, **kwargs)


# ---------------------------------------------------------------------------
# text rendering
# ---------------------------------------------------------------------------
def format_text(ex: SelectionExplanation, *, variants: int = 6,
                width: int = 78) -> str:
    """Human-readable rendering (``weave-moe explain`` without ``--json``)."""
    lines: List[str] = []
    m = ex.model
    lines.append(f"selection: {ex.selected}  ({ex.predicted_us:.1f} us predicted, "
                 f"{ex.decision})")
    if ex.tokens:
        lines.append(f"  tokens={int(ex.tokens)} routing={ex.routing or '-'} "
                     f"E={m.get('E')} K={m.get('K')} H={m.get('H')} I={m.get('I')} "
                     f"ep={m.get('ep')} mma={m.get('mma_type')}")
    if ex.runner_up:
        lines.append(f"  top-1 margin: {ex.top1_margin_us:.1f} us "
                     f"({ex.top1_margin_pct:.1f}%) over {ex.runner_up}")
    g = ex.guards
    lines.append(f"  guards: compiled_default={g['compiled_default']} "
                 f"switch_guard={g['has_switch_guard']} "
                 f"default_block_m={g['default_block_m']} min_gain={g['min_gain']} "
                 f"narrow_only={g['narrow_only']}")
    if ex.cp_select_agrees is not None:
        lines.append(f"  C++/Python selection identical: {ex.cp_select_agrees}")

    f0 = ex.features[0]
    lines.append(f"  routing (rank 0 of {len(ex.features)}): experts={f0['active_experts']} "
                 f"rows={f0['rows']} r_in={f0['r_in']} u_in={f0['u_in']} "
                 f"hot_rows={f0['hot_rows']}")

    sel = next(v for v in ex.variants if v.name == ex.selected)
    t = sel.terms
    lines.append("")
    lines.append(f"physical terms on the slowest rank (rank {t.rank}, {t.regime}, "
                 f"bottleneck={t.bottleneck}):")
    lines.append(f"  t0 (launch/entry)          {t.t0_us:10.1f} us")
    lines.append(f"  compute: tau*experts       {t.tau_experts_us:10.1f} us  "
                 f"({t.active_experts} active experts)")
    lines.append(f"           tau_extra*tiles    {t.tau_extra_tiles_us:10.1f} us  "
                 f"({t.k1_tiles - t.active_experts} extra BM tiles)")
    if sel.terms.tau_extra2_tiles_us:
        lines.append(f"           tau_extra2*tiles2  {t.tau_extra2_tiles_us:10.1f} us")
    if t.flat_us:
        lines.append(f"           flat rows          {t.flat_us:10.1f} us")
    if t.comp_rows_us:
        lines.append(f"           per-row            {t.comp_rows_us:10.1f} us")
    if t.span_us:
        lines.append(f"           hot-expert span    {t.span_us:10.1f} us")
    lines.append(f"           = compute          {t.compute_us:10.1f} us")
    lines.append(f"  comm: gamma*rows           {t.comm_rows_us:10.1f} us  ({t.rows} rows)")
    lines.append(f"           psi*unique_in       {t.comm_unique_us:10.1f} us  ({t.u_in} unique)")
    lines.append(f"           dup*(in-unique)     {t.comm_dup_us:10.1f} us  ({t.r_in - t.u_in} dups)")
    if t.comm_imbal_us:
        lines.append(f"           imbalance           {t.comm_imbal_us:10.1f} us")
    lines.append(f"           = communicate      {t.communicate_us:10.1f} us")
    lines.append(f"  overlap ({t.combine}){'':<12}{t.combined_us:10.1f} us"
                 f"   comp={t.compute_us:.0f} comm={t.communicate_us:.0f}")
    if t.hot_us:
        lines.append(f"  hot rows                   {t.hot_us:10.1f} us")
    lines.append(f"  = predicted                {t.total_us:10.1f} us")

    shown = 0
    lines.append("")
    lines.append("candidates (predicted us, slowest rank):")
    for v in sorted(ex.variants, key=lambda x: x.total_us):
        if shown >= variants and v.name != ex.selected:
            continue
        shown += 1
        mark = "*" if v.name == ex.selected else " "
        err = f" fit_rms={v.fit_rms_rel * 100:.1f}%" if v.fit_rms_rel else ""
        lines.append(f" {mark} {v.name:14s} {v.total_us:9.1f}  BM={v.block_m:<4d}"
                     f"{err:<18s} {v.rejected}")
    if len(ex.variants) > shown:
        lines.append(f"   ... {len(ex.variants) - shown} more")
    return "\n".join(lines)