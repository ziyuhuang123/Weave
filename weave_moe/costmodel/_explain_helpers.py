"""Offline explanation helpers: rendering, routing normalization, parity and plan probes."""
from __future__ import annotations

import math
import types as _types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import model as hm
from ._explain_op import OpSelectionExplanation
from ..mega.fingerprint import HardwareFingerprint, normalize_device_name

ms = _types.SimpleNamespace(
    active=lambda loaded: False, table_for=lambda loaded: None,
    select=lambda *a, **k: None, no_sample=lambda *a, **k: None,
    unwrap=lambda m: (None, None, None), routing_summary=lambda *a, **k: None,
    F_ROWS=0,
)

def format_text(ex: OpSelectionExplanation, *, variants: int = 6, width: int = 78) -> str:
    """Human-readable rendering (``weave-moe explain`` without ``--json``)."""
    lines: List[str] = []
    m = ex.model
    lines.append(f"selection: {ex.selected}  ({ex.predicted_us:.1f} us predicted, {ex.decision})")
    if ex.tokens:
        lines.append(f"  tokens={int(ex.tokens)} routing={ex.routing or '-'} "
                     f"E={m.get('E')} K={m.get('K')} H={m.get('H')} I={m.get('I')} "
                     f"ep={m.get('ep')} mma={m.get('mma_type')}")
    if ex.runner_up:
        lines.append(f"  top-1 margin: {ex.top1_margin_us:.1f} us "
                     f"({ex.top1_margin_pct:.1f}%) over {ex.runner_up}")
    g = ex.guards
    lines.append(f"  guards: compiled_default={g['compiled_default']} "
                 f"switch_guard={g['has_switch_guard']} default_block_m={g['default_block_m']} "
                 f"min_gain={g['min_gain']} narrow_only={g['narrow_only']}")
    if ex.cp_select_agrees is not None:
        lines.append(f"  C++/Python selection identical: {ex.cp_select_agrees}")
    f0 = ex.features[0]
    lines.append(f"  routing (rank 0 of {len(ex.features)}): experts={f0['active_experts']} rows={f0['rows']} "
                 f"r_in={f0['r_in']} u_in={f0['u_in']} hot_rows={f0['hot_rows']}")
    sel = next(v for v in ex.variants if v.name == ex.selected)
    t = sel.terms
    lines.append("")
    lines.append(f"physical terms on the slowest rank (rank {t.rank}, {t.regime}, bottleneck={t.bottleneck}):")
    lines.append(f"  t0 (launch/entry)          {t.t0_us:10.1f} us")
    lines.append(f"  compute: tau*experts       {t.tau_experts_us:10.1f} us  ({t.active_experts} active experts)")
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
        lines.append(f" {mark} {v.name:14s} {v.total_us:9.1f}  BM={v.block_m:<4d}{err:<18s} {v.rejected}")
    if len(ex.variants) > shown:
        lines.append(f"   ... {len(ex.variants) - shown} more")
    return "\n".join(lines)


SelectionExplanation = hm.SelectionExplanation

# Terms reported per candidate, in paper order (GOAL_SELX runtime-explainability contract).
TERM_KEYS = ("T_mma_mem", "T_wpass", "T_act", "T_store", "T_mma_tc", "T_epi", "T_comp",
             "T_pull", "T_scat", "T_hoff", "T0", "predicted_us")


def _fingerprint_from_l0(doc: Dict[str, Any], ep: int) -> HardwareFingerprint:
    """Rebuild the hardware fingerprint from a bundled L0 profile (no GPU needed).

    The L0 document records the device name, compute capability and SM count used to build
    ``HardwareFingerprint.hw_id``.
    """
    src = doc.get("source") or {}
    nsm = int(doc["num_sms"])
    # CDNA3 records a GCN target ("gfx942") instead of a numeric compute capability.
    gcn = str(src.get("gcn_arch") or "")
    cc_raw = str(src.get("cc", "10.0"))
    if not gcn and not cc_raw[:1].isdigit():
        gcn = cc_raw
    if gcn:
        major, minor = 0, 0
    else:
        cc = cc_raw.split(".")
        major, minor = int(cc[0]), int(cc[1] if len(cc) > 1 else 0)
    name = normalize_device_name(str(src.get("device", "")), major, minor, nsm, gcn)
    return HardwareFingerprint(major, minor, name, nsm, 0, 0, int(ep), gcn)


def _hist_and_comm_from_topk(topk: Sequence[Sequence[int]], E: int, W: int
                             ) -> Tuple[List[int], List[int], List[int]]:
    """Global (S, K) top-k table -> (expert histogram, remote rows, unique remote).

    Same accounting as ``features_from_topk``: a token belongs to rank ``t // tokens_per_rank``
    and contributes at most one unique pull per destination rank.
    """
    S = len(topk)
    epr = max(1, E // W)
    tokens = max(1, S // W)
    hist, r_in, u_in = [0] * E, [0] * W, [0] * W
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
    return hist, r_in, u_in


def _routing_vec(routing: Any, E: int, W: int, K: int, S: Optional[int]
                 ) -> Tuple[List[int], int, str]:
    """Normalize routing input to ``[hist(E), r_in(W), u_in(W)]``; returns (vec, tokens, form).

    Accepts a flat vector, a ``{"hist", "r_in", "u_in"}`` dict, a global (S, K) top-k table, or
    ``None`` for balanced expected routing at ``S`` tokens.
    """
    if routing is None:
        if not S or S <= 0:
            raise ValueError("explain needs --tokens (or a routing input) when no routing is given")
        # Same analytic balanced routing as balanced_expected_features, as the all-reduced vector.
        epr = max(1, E // W)
        rows = max(1, (int(S) * K + W - 1) // W)
        active = min(epr, rows)
        base, rem = divmod(rows, active)
        lane = [base + (1 if i < rem else 0) for i in range(active)] + [0] * (epr - active)
        hist = lane * W
        rin = int(round(rows * (W - 1) / float(W))) if W > 1 else 0
        uin = min(rin, max(1, int(S) // W)) if W > 1 else 0
        return hist + [rin] * W + [uin] * W, int(S), "balanced_expected"
    if isinstance(routing, dict):
        hist = [int(x) for x in routing["hist"]]
        r_in = [int(x) for x in routing.get("r_in", [0] * W)]
        u_in = [int(x) for x in routing.get("u_in", [0] * W)]
        if len(hist) != E:
            raise ValueError(f"routing hist width {len(hist)} != E {E}")
        rows = sum(hist)
        s = int(routing.get("S", rows // max(1, K)))
        return hist + r_in + u_in, s, "histogram"
    vals = routing.tolist() if hasattr(routing, "tolist") else list(routing)
    if vals and isinstance(vals[0], (list, tuple)):
        hist, r_in, u_in = _hist_and_comm_from_topk(vals, E, W)
        return hist + r_in + u_in, len(vals), "topk"
    if hasattr(routing, "dim") and getattr(routing, "dim", lambda: 1)() == 2:
        rows = routing.tolist()
        hist, r_in, u_in = _hist_and_comm_from_topk(rows, E, W)
        return hist + r_in + u_in, len(rows), "topk"
    flat = [int(x) for x in vals]
    if len(flat) != E + 2 * W:
        raise ValueError(f"flat routing vector width {len(flat)} != E+2*EP {E + 2 * W}")
    rows = sum(flat[:E])
    s = int(S) if S else rows // max(1, K)
    return flat, s, "flat_vector"


def _features(vec: Sequence[int], E: int, W: int, bms: Sequence[int]) -> List[Dict[str, Any]]:
    """Per-rank features, reduced exactly as ``periodic._select_vec`` / the C++ selector do."""
    from ..mega.features import reduce_routing_vec
    vals = list(vec)
    rows = reduce_routing_vec(vals, E, W, tuple(bms))
    nb = len(bms)
    epr = E // max(1, W)
    feats = []
    for rk, r in enumerate(rows):
        feats.append(dict(experts=int(r[0]), rows=int(r[1]), k_tiles={bm: int(r[2 + i]) for i, bm in enumerate(bms)},
            r_in=int(r[2 + nb]), u_in=int(r[3 + nb]), hot_rows=int(r[4 + nb]),
            flat_rows=int(r[5 + nb]) if len(r) > 5 + nb else 0, plan_pad=int(r[6 + nb]) if len(r) > 6 + nb else 0,
            plan_tiles=int(r[7 + nb]) if len(r) > 7 + nb else 0,
            # The CDNA3 Tiered5 curve reads the five tier counts and their first-tile offsets.
            tiers=[int(r[8 + nb + i]) for i in range(5)] if len(r) > 12 + nb else [0] * 5,
            firsts=[int(r[13 + nb + i]) for i in range(5)] if len(r) > 17 + nb else [0] * 5,
            hist=[int(x) for x in vals[rk * epr:(rk + 1) * epr]]))
    mean = sum(f["rows"] for f in feats) / max(1, len(feats))
    for f in feats:
        f["mean_rows"] = mean
    return feats


def _candidate_terms(v: Any, feats: Sequence[Dict[str, Any]], dims: Dict[str, Any],
                     hp: Any, hw: Any) -> Dict[str, Any]:
    """Per-rank decomposition + the whole-op (max-over-ranks) prediction for one candidate."""
    per_rank = [hm.predict_rank_terms(v, f, dims, hp, hw) for f in feats]
    worst = max(range(len(per_rank)), key=lambda r: per_rank[r]["predicted_us"])
    t = per_rank[worst]
    out = {"name": v.name, "env": dict(v.env),
        "block_m": int(v.block_m), "block_m2": int(v.bm2()),
        "predicted_us": t["predicted_us"], "bottleneck": t["bottleneck"],
        "bottleneck_rank": worst, "terms": {k: t[k] for k in TERM_KEYS},
        "per_rank": [{k: r[k] for k in TERM_KEYS} | {"bottleneck": r["bottleneck"], "rows": r["rank_rows"],
                                                     "tiles": r["rank_tiles"]}
                     for r in per_rank],
    }
    out["gemm_cfg"] = hm.gemm_cfg_for(v, int(t["block_m_eff"]))
    out["tau_us"] = t["tau_us"]
    out["tau_source"] = t["tau_source"]
    return out


def _sb_parity(table: Any, vec: Sequence[int], E: int, W: int,
               guard_residual: float, scale: float) -> Dict[str, Any]:
    """Compare the packed Scheme B selector against its Python reference (Scheme B ABI)."""
    try:
        from .. import _C
    except (ImportError, ValueError):
        _C = None
    cpp = None if _C is None else getattr(_C, "select_sbmodel_from_vec", None)
    out: Dict[str, Any] = {"cpp_available": cpp is not None,
                           "entry": "_C.select_sbmodel_from_vec", "tolerance_us": 1e-6}
    fused = hm.select_sb_table_vec(table, vec, E, W, guard_residual=guard_residual, scale=scale)
    ref = hm._select_sb_vec_py(table, vec, E, W, guard_residual=guard_residual, scale=scale)
    out["fused"] = {"index": int(fused[0]), "predicted_us": float(fused[1])}
    out["reference"] = {"index": int(ref[0]), "predicted_us": float(ref[1])}
    out["pass"] = bool(int(fused[0]) == int(ref[0])
                       and abs(float(fused[1]) - float(ref[1])) <= out["tolerance_us"])
    if not out["pass"]:
        out["reason"] = "packed Scheme B selector disagrees with its Python reference"
    return out


def _cpp_parity(table: Any, vec: Sequence[int], E: int, W: int,
                variants: Sequence[Any], feats: Sequence[Dict[str, Any]],
                dims: Dict[str, Any], hp: Any, hw: Any,
                default_block_m: Optional[int], guard_residual: float,
                scale: float) -> Dict[str, Any]:
    """Re-score the selection and every candidate through the runtime C++ entry.

    The whole-table call reproduces the runtime pick (index + predicted_us + guard); the
    per-candidate calls pack a one-variant table so the compiled selector scores each rival
    independently, which is what makes the *ranking* comparable and not just the winner.
    """
    out: Dict[str, Any] = {"cpp_available": hm.has_cpp_hw_selector(),
                           "entry": "_C.select_hwmodel_from_vec", "tolerance_us": 1e-6}
    if not out["cpp_available"]:
        out["pass"], out["reason"] = False, "compiled selector unavailable (CPU-only build)"
        return out
    import torch
    t = torch.tensor(list(vec), dtype=torch.int32)
    def_bm = -1 if default_block_m is None else int(default_block_m)
    args = (t, E, W, list(table.bms), table.params_buf, table.meta_buf, table.adtab_buf,
            table.num_variants, table.default_idx, def_bm, float(guard_residual))
    cpp_idx, cpp_us, _ = hm._CPP_HW_VEC(*(args + (float(scale),)) if scale != 1.0 else args)
    # The C++ entry scales internally with int(v*scale+0.5); mirror that for the Python reference.
    if scale != 1.0:
        feats = _features([int(v * scale + 0.5) for v in vec], E, W, hm._distinct_bms(variants))
    py_preds = [hm.predict_features(v, feats, dims, hp, hw) for v in variants]
    py_idx = min(range(len(variants)), key=lambda i: py_preds[i])
    guarded = py_idx
    ref_idx = int(table.default_idx)
    if ref_idx < 0 and default_block_m is not None:
        refs = [i for i, v in enumerate(variants) if int(v.block_m) == int(default_block_m)]
        ref_idx = min(refs, key=lambda i: py_preds[i]) if refs else -1
    if guard_residual > 0 and ref_idx >= 0 and py_idx != ref_idx:
        if py_preds[py_idx] > py_preds[ref_idx] * (1.0 - guard_residual):
            guarded = ref_idx
    diffs, per_cand = [], []
    for i, v in enumerate(variants):
        one = hm.pack_hw_table(hp, hw, [v], dims)
        a = (t, E, W, list(one.bms), one.params_buf, one.meta_buf, one.adtab_buf,
             one.num_variants, one.default_idx, -1, 0.0)
        _, us_c, _ = hm._CPP_HW_VEC(*(a + (float(scale),)) if scale != 1.0 else a)
        d = abs(float(us_c) - py_preds[i])
        diffs.append(d)
        per_cand.append({"name": v.name, "python_us": py_preds[i], "cpp_us": float(us_c), "abs_diff_us": d})
    py_order = sorted(range(len(variants)), key=lambda i: (py_preds[i], i))
    cpp_order = sorted(range(len(variants)), key=lambda i: (per_cand[i]["cpp_us"], i))
    out.update({"cpp_index": int(cpp_idx), "cpp_predicted_us": float(cpp_us),
        "python_index": int(guarded), "python_predicted_us": py_preds[guarded],
        "unguarded_index": int(py_idx), "unguarded_us": py_preds[py_idx],
        "guard_applied": bool(guarded != py_idx),
        "guard_reference": None if ref_idx < 0 else {
            "name": variants[ref_idx].name, "predicted_us": py_preds[ref_idx],
            "kind": "empty_env_variant" if table.default_idx >= 0 else "host_block_m",
            "default_block_m": None if table.default_idx >= 0 else int(default_block_m)},
        "index_match": int(cpp_idx) == int(guarded),
        "winner_abs_diff_us": abs(float(cpp_us) - py_preds[guarded]),
        "max_abs_diff_us": max(diffs) if diffs else 0.0, "per_candidate": per_cand,
        "python_ranking": [variants[i].name for i in py_order],
        "cpp_ranking": [variants[i].name for i in cpp_order],
    })
    out["rank_match"] = out["python_ranking"] == out["cpp_ranking"]
    out["pass"] = bool(out["index_match"] and out["rank_match"]
                       and out["max_abs_diff_us"] <= 1e-6
                       and out["winner_abs_diff_us"] <= 1e-6)
    return out


def _plan_for(hw: HardwareFingerprint, E: int, K: int, H: int, I: int, shared: int,
              mma_type: str, kb: str, env: Any) -> Tuple[str, Optional[Any], Dict[str, Any]]:
    """Resolve the same plan the runtime selector would, without any collective.

    Returns ``(source, loaded_plan, provenance)``.  ``source`` is the layer the runtime would
    report: ``costmodel`` (per-model calibration), ``hwmodel`` (paper formula, possibly with a
    measured table on top), or ``compiled_default``.
    """
    import threading
    from ..mega import planload
    lock = threading.Lock()
    prov: Dict[str, Any] = {"kernel_base": kb, "costmodel_dir": env.costmodel_dir,
                            "costmodel_file": env.costmodel_file}
    buf = _OfflineBuffer(E, K, H, I, shared, kb, hw.ep)
    loaded = None if env.costmodel_force_hwmodel else planload.costmodel_plan(env, hw, buf, mma_type, lock, {})
    if loaded is not None:
        prov["profile_path"] = loaded.path_str
        return "costmodel", loaded, prov
    loaded, distrust = planload.hwmodel_plan(env, hw, buf, mma_type, kb, lock, {})
    prov["distrust_evidence"] = distrust
    if loaded is not None:
        prov["profile_path"] = loaded.path_str
        return "hwmodel", loaded, prov
    prov["profile_path"] = str(hm.deploy_doc_path(hw.hw_id, mma_type,
                                                  override_dir=env.costmodel_dir, kernel_base=kb))
    return "compiled_default", None, prov


class _OfflineBuffer:
    """Duck-typed stand-in for a SymmBuffer: only the shape fields the loaders read."""

    def __init__(self, E: int, K: int, H: int, I: int, shared: int, kb: str, ep: int):
        self.num_experts, self.num_topk, self.hidden, self.intermediate_hidden = E, K, H, I
        self.num_shared_experts, self.kernel_base = shared, kb
        self.num_max_tokens_per_rank, self.group = 0, _OfflineGroup(ep)


class _OfflineGroup:
    def __init__(self, ep: int):
        self._ep = int(ep)

    def size(self) -> int:
        return self._ep

    def rank(self) -> int:
        return 0


def _measured_scores(loaded: Any, vec: Sequence[int], E: int, W: int, tokens: float,
                     cap: int, scale: float) -> Dict[str, float]:
    """The deployed measured-table distance-weighted score of every candidate (cold path)."""
    tab = ms.table_for(loaded)
    if tab is None:
        return {}
    pol = tab.policy
    f = ms.routing_summary(vec, E, W, scale)
    if f[ms.F_ROWS] <= 0:
        return {}
    order = sorted((ms._distance(f, tokens, p, pol), i) for i, p in enumerate(tab.points))
    if order[0][0] > pol["dmax"]:
        return {}
    nearest = order[0][1]
    eligible = {v for v, u in enumerate(tab.points[nearest][3]) if u is not None}
    acc: Dict[int, List[float]] = {}
    bw = pol["bw"]
    for d, i in order[:int(pol["k"])]:
        w = math.exp(-(d / bw) * (d / bw))
        for v, u in enumerate(tab.points[i][3]):
            if u is not None and v in eligible:
                a = acc.setdefault(v, [0.0, 0.0])
                a[0] += w * u
                a[1] += w
    return {tab.names[v]: a[0] / a[1] for v, a in acc.items() if a[1] > 0}


def _rejected(hw: HardwareFingerprint, dims: Dict[str, Any], loaded: Any) -> List[Dict[str, str]]:
    """Candidates the legality filter refused, each with the host-side reason."""
    from ..mega.config import static_legal, act_row_bytes
    doc_path = hm.deploy_doc_path(hw.hw_id, str(dims["mma_type"]), kernel_base=dims.get("kernel_base"))
    try:
        import json
        doc = json.loads(Path(doc_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    allv = hm.variants_from_doc(doc)
    kept = {v.name for v in hm.filter_legal_variants(allv, dims, hw.family)}
    rb = act_row_bytes(int(dims["H"]), str(dims["mma_type"]))
    out = []
    for v in allv:
        if v.name in kept:
            continue
        reason = static_legal(v.env, hw.family, int(dims["ep"]), row_bytes=rb,
                              mma_type=str(dims["mma_type"]), num_experts=int(dims["E"]),
                              intermediate_hidden=int(dims["I"]))
        out.append({"name": v.name, "reason": str(reason or "illegal for this shape")})
    return out


def _read_json(p: Path) -> Dict[str, Any]:
    import json
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _live_routing(sym_buffer: Any, site: Any, E: int, W: int) -> Optional[List[int]]:
    """The last all-reduced routing vector the periodic engine holds for ``(buffer, site)``."""
    from .selector import get_runtime_selector
    sel = get_runtime_selector()
    b = sel._periodic._bufs.get(sym_buffer)
    if b is None:
        return None
    st = b.sites.get(site)
    if st is None or st.vec is None:
        return None
    v = st.vec
    return [int(x) for x in (v.tolist() if hasattr(v, "tolist") else v)]
