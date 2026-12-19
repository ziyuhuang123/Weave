"""Cold-path runtime explanation of a MegaMoE variant selection.

The per-step selector (``selector.py`` / ``periodic.py`` / the packed C++ tables) stays
exactly as it was: this module adds no allocation, no collective and no device work to the
launch path.  It is only entered when a caller explicitly asks *why* a variant was chosen
(``explain_selection``, ``explain_last_selection``, ``weave-moe explain``), and it answers
by re-running the *same* plan loaders, the *same* measured-table / hardware-model decision
functions and the *same* paper formula the runtime uses -- never a parallel approximation
that could drift from the shipped selector.

Three facts make the answer trustworthy rather than decorative:

* the physics decomposition comes from ``hwmodel.predict_rank_terms``, whose
  ``predicted_us`` is bit-identical to ``hwmodel.predict_rank_us`` (the calibration /
  offline-audit entry point);
* the deployed decision is reproduced by calling ``measured.select`` / ``measured.no_sample``
  / ``periodic._select_vec`` themselves, so the reported source layer and predicted time are
  the runtime's, not a re-derivation;
* ``parity`` re-scores every candidate through the runtime C++ entry
  ``_C.select_hwmodel_from_vec`` (one single-variant packed table per candidate) and compares
  against the Python formula, so an explanation that disagrees with the compiled selector is
  reported as a failure instead of silently shown.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import costmodel as cm
from . import explain_op as _explain_op
from . import hwmodel as hm
from . import measured as ms
from .config import WeaveConfig, get_startup_env
from .explain_op import (
    SCHEMA,
    RankTerms,
    VariantExplanation,
    explain_topk,
    format_text,
)
from .fingerprint import HardwareFingerprint, normalize_device_name

SelectionExplanation = hm.SelectionExplanation

# Terms reported per candidate, in paper order (GOAL_SELX runtime-explainability contract).
TERM_KEYS = ("T_mma_mem", "T_wpass", "T_act", "T_store", "T_mma_tc", "T_epi", "T_comp",
             "T_pull", "T_scat", "T_hoff", "T0", "predicted_us")


def _fingerprint_from_l0(doc: Dict[str, Any], ep: int) -> HardwareFingerprint:
    """Rebuild the hardware fingerprint from a bundled L0 profile (no GPU needed).

    Offline explanation must not require a device: the L0 document records the device name,
    compute capability and SM count it was measured on, which is exactly what
    ``HardwareFingerprint.hw_id`` is built from.
    """
    src = doc.get("source") or {}
    nsm = int(doc["num_sms"])
    # CDNA3 records a GCN target ("gfx942") instead of a numeric compute capability;
    # int("gfx942") used to abort every MI308X explanation.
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
    """Global (S, K) top-k table -> (expert histogram, remote rows per rank, unique remote).

    Same accounting as ``costmodel.features_from_topk``: a token belongs to rank
    ``t // tokens_per_rank``; every expert it hits on another rank is one pulled row, and a
    token contributes at most one *unique* pull per destination rank.
    """
    S = len(topk)
    epr = max(1, E // W)
    tokens = max(1, S // W)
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
    return hist, r_in, u_in


def _routing_vec(routing: Any, E: int, W: int, K: int, S: Optional[int]
                 ) -> Tuple[List[int], int, str]:
    """Normalize any supported routing input to the all-reduced vector ``[hist(E), r_in(W), u_in(W)]``.

    Returns ``(vec, global_token_count, form)``.  Accepted forms: the flat vector itself, a
    ``{"hist": ..., "r_in": ..., "u_in": ...}`` dict, a global (S, K) top-k table, or ``None``
    for balanced expected routing at ``S`` tokens.
    """
    if routing is None:
        if not S or S <= 0:
            raise ValueError("explain needs --tokens (or a routing input) when no routing is given")
        # Same analytic balanced routing as costmodel.balanced_expected_features, expressed
        # as the all-reduced vector so the C++ parity check sees the identical input.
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
    from .features import reduce_routing_vec
    vals = list(vec)
    rows = reduce_routing_vec(vals, E, W, tuple(bms))
    nb = len(bms)
    epr = E // max(1, W)
    feats = []
    for rk, r in enumerate(rows):
        feats.append(dict(
            experts=int(r[0]), rows=int(r[1]),
            k_tiles={bm: int(r[2 + i]) for i, bm in enumerate(bms)},
            r_in=int(r[2 + nb]), u_in=int(r[3 + nb]), hot_rows=int(r[4 + nb]),
            flat_rows=int(r[5 + nb]) if len(r) > 5 + nb else 0,
            plan_pad=int(r[6 + nb]) if len(r) > 6 + nb else 0,
            plan_tiles=int(r[7 + nb]) if len(r) > 7 + nb else 0,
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
    out = {
        "name": v.name,
        "env": dict(v.env),
        "block_m": int(v.block_m),
        "block_m2": int(v.bm2()),
        "predicted_us": t["predicted_us"],
        "bottleneck": t["bottleneck"],
        "bottleneck_rank": worst,
        "terms": {k: t[k] for k in TERM_KEYS},
        "per_rank": [{k: r[k] for k in TERM_KEYS} | {"bottleneck": r["bottleneck"],
                                                     "rows": r["rank_rows"],
                                                     "tiles": r["rank_tiles"]}
                     for r in per_rank],
    }
    out["gemm_cfg"] = hm.gemm_cfg_for(v, int(t.get("block_m_eff", v.block_m)))
    out["tau_us"] = t.get("tau_us")
    out["tau_source"] = t.get("tau_source")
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
                           "entry": "_C.select_hwmodel_from_vec",
                           "tolerance_us": 1e-6}
    if not out["cpp_available"]:
        out["pass"] = False
        out["reason"] = "compiled selector unavailable (CPU-only build)"
        return out
    import torch
    t = torch.tensor(list(vec), dtype=torch.int32)
    def_bm = -1 if default_block_m is None else int(default_block_m)
    args = (t, E, W, list(table.bms), table.params_buf, table.meta_buf, table.adtab_buf,
            table.num_variants, table.default_idx, def_bm, float(guard_residual))
    cpp_idx, cpp_us, _ = hm._CPP_HW_VEC(*(args + (float(scale),)) if scale != 1.0 else args)
    # The C++ entry scales the vector internally with int(v*scale+0.5); the Python reference
    # must see the same scaled counts, exactly as periodic._evaluate passes them.
    if scale != 1.0:
        feats = _features([int(v * scale + 0.5) for v in vec], E, W,
                          hm._distinct_bms(variants))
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
    diffs = []
    per_cand = []
    for i, v in enumerate(variants):
        one = hm.pack_hw_table(hp, hw, [v], dims)
        a = (t, E, W, list(one.bms), one.params_buf, one.meta_buf, one.adtab_buf,
             one.num_variants, one.default_idx, -1, 0.0)
        _, us_c, _ = hm._CPP_HW_VEC(*(a + (float(scale),)) if scale != 1.0 else a)
        d = abs(float(us_c) - py_preds[i])
        diffs.append(d)
        per_cand.append({"name": v.name, "python_us": py_preds[i],
                         "cpp_us": float(us_c), "abs_diff_us": d})
    py_order = sorted(range(len(variants)), key=lambda i: (py_preds[i], i))
    cpp_order = sorted(range(len(variants)), key=lambda i: (per_cand[i]["cpp_us"], i))
    out.update({
        "cpp_index": int(cpp_idx), "cpp_predicted_us": float(cpp_us),
        "python_index": int(guarded), "python_predicted_us": py_preds[guarded],
        "unguarded_index": int(py_idx), "unguarded_us": py_preds[py_idx],
        "guard_applied": bool(guarded != py_idx),
        "guard_reference": None if ref_idx < 0 else {
            "name": variants[ref_idx].name, "predicted_us": py_preds[ref_idx],
            "kind": "empty_env_variant" if table.default_idx >= 0 else "host_block_m",
            "default_block_m": None if table.default_idx >= 0 else int(default_block_m)},
        "index_match": int(cpp_idx) == int(guarded),
        "winner_abs_diff_us": abs(float(cpp_us) - py_preds[guarded]),
        "max_abs_diff_us": max(diffs) if diffs else 0.0,
        "per_candidate": per_cand,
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
    from . import planload
    lock = threading.Lock()
    prov: Dict[str, Any] = {"kernel_base": kb, "costmodel_dir": env.costmodel_dir,
                            "costmodel_file": env.costmodel_file}
    buf = _OfflineBuffer(E, K, H, I, shared, kb, hw.ep)
    loaded = None if env.costmodel_force_hwmodel else planload.costmodel_plan(
        env, hw, buf, mma_type, lock, {})
    if loaded is not None:
        prov["profile_path"] = loaded.path_str
        return "costmodel", loaded, prov
    loaded, distrust = planload.hwmodel_plan(env, hw, buf, mma_type, kb, lock, {})
    prov["distrust_evidence"] = distrust
    if loaded is not None:
        prov["profile_path"] = loaded.path_str
        return "hwmodel", loaded, prov
    prov["profile_path"] = str(hm.deploy_doc_path(hw.hw_id, mma_type,
                                                  override_dir=env.costmodel_dir,
                                                  kernel_base=kb))
    return "compiled_default", None, prov


class _OfflineBuffer:
    """Duck-typed stand-in for a SymmBuffer: only the shape fields the loaders read."""

    def __init__(self, E: int, K: int, H: int, I: int, shared: int, kb: str, ep: int):
        self.num_experts = E
        self.num_topk = K
        self.hidden = H
        self.intermediate_hidden = I
        self.num_shared_experts = shared
        self.kernel_base = kb
        self.num_max_tokens_per_rank = 0
        self.group = _OfflineGroup(ep)


class _OfflineGroup:
    def __init__(self, ep: int):
        self._ep = int(ep)

    def size(self) -> int:
        return self._ep

    def rank(self) -> int:
        return 0


def build_explanation(*, E: int, K: int, H: int, I: int, ep: int, mma_type: str,
                      kernel_base: str, hw: HardwareFingerprint,
                      vec: Sequence[int], S: int, routing_form: str,
                      shared: int = 0, top_k: int = 5,
                      sampled: bool = True, scale: float = 1.0,
                      env: Any = None, cap: int = 0,
                      last_selection: Any = None) -> SelectionExplanation:
    """Assemble the full explanation for one routing vector on one shape (cold path)."""
    env = env if env is not None else get_startup_env()
    source, loaded, prov = _plan_for(hw, E, K, H, I, shared, mma_type, kernel_base, env)
    dims = dict(E=E, K=K, H=H, I=I, shared=shared, mma_type=mma_type, ep=ep,
                kernel_base=kernel_base)
    hwm = getattr(loaded, "hwmodel", None) if loaded is not None else None
    variants = list(hwm["variants"]) if hwm is not None else []
    hp = hwm["hp"] if hwm is not None else None
    hwl0 = hwm["hw"] if hwm is not None else None
    bms = hm._distinct_bms(variants) if variants else [16]
    W = ep
    # The runtime rescales a stale sample to this step's token count with int(v*scale+0.5)
    # before reducing features; report the counts the decision actually used.
    eff = [int(v * scale + 0.5) for v in vec] if scale != 1.0 else [int(v) for v in vec]
    feats = _features(eff, E, ep, bms)
    epr = max(1, E // W)
    hist = eff[:E]
    recv = [sum(hist[j * epr:(j + 1) * epr]) for j in range(W)]
    r_in = eff[E:E + W]
    u_in = eff[E + W:E + 2 * W]
    slow = max(range(W), key=lambda j: recv[j]) if recv else 0
    routing = {
        "form": routing_form,
        "S": int(S),
        "rows_total": sum(hist),
        "recv_rows_per_rank": recv,
        "M_recv": recv[slow] if recv else 0,
        "slowest_rank": slow,
        "D_in": r_in,
        "D_in_total": sum(r_in),
        # The shipped kernel scatters every received row (local ones included), so the
        # scatter term is charged on M = M_recv, exactly as `gamma * rows` in the formula.
        # The cross-card subset is reported separately so the reader can see both.
        "M_out": recv,
        "M_out_cross_card": r_in,
        "unique_pull_per_rank": u_in,
        "active_experts_per_rank": [sum(1 for m in hist[j * epr:(j + 1) * epr] if m > 0)
                                    for j in range(W)],
        "hot_rows_per_rank": [max(hist[j * epr:(j + 1) * epr], default=0) for j in range(W)],
        "K_e": {str(bm): [f["k_tiles"][bm] for f in feats] for bm in bms},
        "vec": [int(x) for x in vec],
        "vec_effective": eff,
        "sampled": bool(sampled),
        "scale": float(scale),
    }
    hardware = {
        "hw_id": hw.hw_id, "family": hw.family, "num_sms": hw.num_sms,
        "ep": hw.ep, "cc": f"{hw.cc_major}.{hw.cc_minor}",
    }
    if hwl0 is not None:
        hardware.update({
            "b_hbm_gbps": hwl0.b_hbm_gbps, "b_stream_gbps": hwl0.b_stream_gbps,
            "b_write_gbps": hwl0.b_write_gbps,
            "b_in_gbps": hwl0.b_in(hw.num_sms, 4), "b_out_gbps": hwl0.b_out(hw.num_sms, 4),
            "l_peer_us": hwl0.l_peer_us, "l_flag_us": hwl0.l_flag_us,
            "t_launch_us": hwl0.t_launch_us, "t_gridsync_us": hwl0.t_gridsync_us,
            "t_xsync_us": hwl0.t_xsync_us,
        })
    if hp is not None:
        hardware.update({
            # p_peak is the single device tensor-core peak used ONLY by the Route A
            # fallback; the per-config GEMM time is the measured Scheme B curve, reported
            # per candidate below as tau_us / tau_source.
            "p_peak_tflops": hp.p_peak,
            "b_mem_gbps": hp.b_mem, "b_epi_gbps": hp.b_epi,
            "b_combine_gbps": hp.b_combine,
            "t0_us": hp.t0, "t_hoff_us": hp.t_hoff,
            "c_cont": hp.c_cont, "alpha_wave": hp.alpha_wave,
            "rho0": hp.rho0, "kappa_l2": hp.kappa_l2, "s_sm": hp.s_sm,
            "cluster_size": hp.cluster_size, "l2_bytes": hp.l2_bytes,
            "epi_hidden": hp.epi_hidden,
            "precision": hp.precision,
        })
    model = dict(dims)
    model["precision"] = mma_type

    # ---- the deployed decision, reproduced by calling the runtime's own functions ----
    decision: Dict[str, Any] = {"source": source, "profile_path": prov.get("profile_path"),
                                "kernel_base": kernel_base, "buffer_capacity": int(cap),
                                "distrust_evidence": prov.get("distrust_evidence")}
    sel_name: Optional[str] = None
    sel_us: Optional[float] = None
    sel_cfg: Optional[WeaveConfig] = None
    mt = ms.table_for(loaded) if loaded is not None else None
    decision["measured_table"] = None if mt is None else {
        "path": mt.path, "points": len(mt.points), "variants": len(mt.names),
        "policy": dict(mt.policy)}
    if loaded is not None:
        from . import periodic as pe
        if mt is not None:
            prev_name = last_selection.variant if last_selection is not None else None
            m = (ms.select(loaded, vec, E, W, float(S), cap, scale=scale,
                           prev_name=prev_name) if sampled
                 else ms.no_sample(loaded, float(S), E, W, prev_name=prev_name))
            cfg, name, us = ms.unwrap(m)
            decision["layer"] = ("measured" if sampled else "measured_nosample") if cfg is not None \
                else "measured_default"
            sel_name, sel_us, sel_cfg = name, us, cfg
            scores = _measured_scores(loaded, vec, E, W, float(S), cap, scale)
            decision["measured_scores"] = scores
        else:
            idx, pred, name = pe._select_vec(loaded, vec, E, W, float(S), cap, scale=scale)
            decision["layer"] = "hwmodel" if hwm is not None else "costmodel"
            sel_name, sel_us = name, pred
            cfgs = getattr(loaded, "variant_configs", {})
            sel_cfg = cfgs.get(name)
        decision["guard_residual"] = float(hwm["guard_residual"]) if hwm is not None else None
    else:
        decision["layer"] = "compiled_default"
        sel_name, sel_us = "compiled_default", None
    if last_selection is not None:
        decision["runtime_selection"] = {
            "source": last_selection.source, "variant": last_selection.variant,
            "predicted_us": last_selection.predicted_us,
            "profile_path": last_selection.profile_path,
            "features_age": last_selection.features_age,
            "sample_step": last_selection.sample_step,
        }
        decision["matches_runtime"] = bool(
            last_selection.variant == sel_name
            and (last_selection.predicted_us is None or sel_us is None
                 or abs(float(last_selection.predicted_us) - float(sel_us)) <= 1e-6))

    # ---- physics decomposition for every legal candidate ----
    cands: List[Dict[str, Any]] = []
    parity: Dict[str, Any] = {"cpp_available": False, "pass": False,
                              "reason": "no hardware-model plan for this shape"}
    if hwm is not None and variants:
        from . import sbtable as sbt
        cands = [_candidate_terms(v, feats, dims, hp, hwl0) for v in variants]
        table = hwm.get("table") or hm.pack_hw_table(hp, hwl0, variants, dims)
        if isinstance(table, sbt.SbTable):
            vals = [int(x) for x in (vec.tolist() if hasattr(vec, "tolist") else vec)]
            if scale != 1.0:
                vals = [int(x * scale + 0.5) for x in vals]
            sb_terms = sbt._predict_vec_terms(table, vals, E, W)
            by_sb_name = {str(n): d for n, d in zip(table.names, sb_terms)}
            for c in cands:
                d = by_sb_name.get(c["name"])
                if d is None:
                    continue
                worst_j = int(d["bottleneck_rank"])
                worst_terms = d["per_rank"][worst_j]
                c["predicted_us"] = float(d["predicted_us"])
                c["terms"] = {k: worst_terms[k] for k in TERM_KEYS}
                c["per_rank"] = [
                    {**{k: r[k] for k in TERM_KEYS},
                     "bottleneck": r["bottleneck"], "rows": r["rows"], "tiles": r["tiles"]}
                    for r in d["per_rank"]
                ]
                c["bottleneck"] = worst_terms["bottleneck"]
                c["bottleneck_rank"] = worst_j
                c["evaluator"] = "scheme_b"
                c["terms_match"] = True
            cands.sort(key=lambda c: c["predicted_us"])
            decision["evaluator"] = "scheme_b"
            decision["formula_ranking"] = [c["name"] for c in cands]
            fused = sbt.select_sb_table_vec(table, vec, E, W, guard_residual=float(hwm["guard_residual"]), scale=scale)
            ref = sbt._select_sb_vec_py(table, vec, E, W, guard_residual=float(hwm["guard_residual"]), scale=scale)
            parity = {
                "cpp_available": False, "entry": "_C.select_sbmodel_from_vec", "tolerance_us": 1e-6,
                "fused": {"index": int(fused[0]), "predicted_us": float(fused[1])},
                "reference": {"index": int(ref[0]), "predicted_us": float(ref[1])},
                "pass": bool(int(fused[0]) == int(ref[0]) and abs(float(fused[1]) - float(ref[1])) <= 1e-6),
            }
        else:
            cands.sort(key=lambda c: c["predicted_us"])
            def_bm = None
            if table.default_idx < 0:
                from . import periodic as pe
                def_bm = pe._cpp_default_block_m(mma_type, kernel_base, E, K, W, float(S), cap)
            parity = _cpp_parity(table, vec, E, W, variants, feats, dims, hp, hwl0,
                                 def_bm, float(hwm["guard_residual"]), scale)
            decision["default_block_m"] = def_bm
            decision["formula_ranking"] = [c["name"] for c in cands]
        decision["model_parameters"] = {
            "guard_residual": hwm["guard_residual"],
            "c_cont": hp.c_cont, "alpha_wave": hp.alpha_wave,
            "rho0": hp.rho0, "kappa_l2": hp.kappa_l2, "s_sm": hp.s_sm,
            "timeline": "T_head + max(comp,comm) + c_cont*min(comp,comm) + T_tail",
        }
    mscores = decision.get("measured_scores") or {}
    for c in cands:
        if c["name"] in mscores:
            c["measured_score_us"] = mscores[c["name"]]
    by_name = {c["name"]: c for c in cands}
    if sel_name not in by_name and sel_name in ("compiled_default", "default"):
        from . import periodic as pe
        from . import costmodel as cm
        bm0 = pe._cpp_default_block_m(mma_type, kernel_base, E, K, W, float(S), cap)
        if hp is None or hwl0 is None:
            # No hardware-model plan exists for this shape (e.g. LOO-distrusted or
            # uncalibrated); report the fallback honestly without crashing on None hp/hw.
            c0 = {
                "name": sel_name,
                "env": {},
                "block_m": int(bm0) if bm0 is not None else None,
                "predicted_us": None,
                "terms": {},
                "per_rank": [],
                "bottleneck": "unavailable",
                "decomposition_available": False,
            }
            decision["decomposition_available"] = False
        else:
            if bm0 is None:
                bm0 = max(int(v.block_m) for v in variants) if variants else 16
            c0 = _candidate_terms(cm.Variant(name=sel_name, env={}, block_m=int(bm0)),
                                  feats, dims, hp, hwl0)
            c0["decomposition_available"] = True
        cands.append(c0)
        by_name[sel_name] = c0
    selected = dict(by_name.get(sel_name) or {})
    selected.update({"name": sel_name, "predicted_us": sel_us,
                     "env": (sel_cfg.to_env_dict() if sel_cfg is not None else selected.get("env", {})),
                     "formula_predicted_us": (by_name.get(sel_name) or {}).get("predicted_us"),
                     "layer": decision.get("layer")})
    if "decomposition_available" not in selected:
        selected["decomposition_available"] = bool(selected.get("terms"))
    if mt is not None and sel_name in (decision.get("measured_scores") or {}):
        selected["measured_score_us"] = decision["measured_scores"][sel_name]

    # ---- advantage over the runner-up and over compiled_default ----
    # Compare like with like: when the deployed layer is the measured table, both sides of
    # every ratio are measured-table scores; the formula's own ranking is reported separately.
    ranked = sorted(cands, key=lambda c: float("inf") if c["predicted_us"] is None else float(c["predicted_us"]))
    formula_scores = {c["name"]: c["predicted_us"] for c in cands if c["predicted_us"] is not None}
    layer = decision.get("layer") or ""
    deployed = (decision.get("measured_scores") or {}) if layer.startswith("measured") else formula_scores
    decision["deployed_layer_scores"] = "measured_table" if layer.startswith("measured") else "hwmodel_formula"
    decision["deployed_ranking"] = sorted(deployed, key=lambda n: deployed[n])
    default_name = next((c["name"] for c in cands if not c["env"]), None)
    if default_name is None and mt is not None:
        default_name = next((n for n, e in zip(mt.names, mt.envs) if not e), None)

    def _adv(scores: Dict[str, float], ref_name: Optional[str]) -> Dict[str, Any]:
        if ref_name is None or ref_name not in scores:
            return {}
        rival = min((n for n in scores if n != ref_name), key=lambda n: scores[n], default=None)
        out: Dict[str, Any] = {}
        if rival is not None:
            out["runner_up"] = {"name": rival, "predicted_us": scores[rival]}
            out["advantage_vs_runner_up_us"] = scores[rival] - scores[ref_name]
            out["advantage_vs_runner_up_pct"] = 100.0 * (scores[rival] - scores[ref_name]) / scores[rival]
        if default_name is not None and default_name in scores:
            out["compiled_default"] = {"name": default_name, "predicted_us": scores[default_name]}
            out["advantage_vs_default_us"] = scores[default_name] - scores[ref_name]
            out["advantage_vs_default_pct"] = 100.0 * (scores[default_name] - scores[ref_name]) / scores[default_name]
        return out

    decision.update(_adv(deployed, sel_name))
    decision["formula"] = _adv(formula_scores, sel_name)
    decision["rejected"] = _rejected(hw, dims, loaded)
    return SelectionExplanation(hardware=hardware, model=model, routing=routing,
                                selected=selected, candidates=tuple(ranked[:max(1, top_k)]),
                                decision=decision, parity=parity)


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
    from .config import static_legal, act_row_bytes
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
                              mma_type=str(dims["mma_type"]), num_experts=int(dims["E"]))
        out.append({"name": v.name, "reason": str(reason or "illegal for this shape")})
    return out


def explain_selection(sym_buffer: Any = None, num_tokens: Any = None,
                      mma_type: Optional[str] = None, *, site: Any = None,
                      num_global_tokens: Optional[int] = None,
                      routing: Any = None, model: Any = None, ep: Optional[int] = None,
                      hw_id: Optional[str] = None, kernel_base: Optional[str] = None,
                      shared: int = 0, top_k: int = 5, sampled: bool = True,
                      scale: float = 1.0, tokens: Optional[float] = None,
                      precision: Optional[str] = None, last_selection: Any = None,
                      buffer_capacity: Optional[int] = None,
                      profile: Optional[cm.OpProfile] = None,
                      vec: Any = None,
                      rows: Optional[Sequence[Sequence[int]]] = None,
                      num_experts: Optional[int] = None,
                      world: Optional[int] = None,
                      default_block_m: Optional[int] = None,
                      min_gain: Optional[float] = None,
                      profile_path: Optional[str] = None) -> Any:
    """Explain one selection: OpProfile roofline (CDNA3/L1), live ``sym_buffer``, or offline ``model``.

    When passed a ``costmodel.OpProfile`` (positionally or via ``profile=``), dispatches to
    ``explain_op.explain_selection`` for L1 roofline decomposition. Otherwise runs live mode
    (reads the buffer's shape and hardware fingerprint) or offline mode (``model`` + ``ep`` +
    routing/tokens). Nothing here launches a kernel or issues a collective.
    """
    if isinstance(sym_buffer, cm.OpProfile) or isinstance(profile, cm.OpProfile):
        prof = sym_buffer if isinstance(sym_buffer, cm.OpProfile) else profile
        vec_arg = vec if vec is not None else (num_tokens if isinstance(sym_buffer, cm.OpProfile) else None)
        return _explain_op.explain_selection(
            prof,
            vec_arg,
            rows=rows,
            num_experts=num_experts,
            world=world,
            tokens=tokens,
            routing=routing,
            default_block_m=default_block_m,
            min_gain=min_gain,
            profile_path=profile_path,
        )
    env = get_startup_env()
    if sym_buffer is not None:
        inner = getattr(sym_buffer, "_inner", sym_buffer)
        E = int(inner.num_experts)
        K = int(inner.num_topk)
        H = int(inner.hidden)
        I = int(inner.intermediate_hidden)
        shared = int(getattr(inner, "num_shared_experts", 0))
        ep = int(inner.group.size())
        from .v2 import buffer_kernel_base
        kb = kernel_base or buffer_kernel_base(inner)
        mma = mma_type or str(getattr(inner, "mma_type", "fp8xfp4"))
        from .fingerprint import query_fingerprint
        dev = getattr(getattr(inner, "topk_idx", None), "device", None)
        idx = getattr(dev, "index", None)
        hw = query_fingerprint(ep, idx if isinstance(idx, int) else None)
        cap = int(getattr(inner, "num_max_tokens_per_rank", 0) or 0)
        S = int(num_global_tokens if num_global_tokens is not None
               else (num_tokens if num_tokens is not None else 0) * ep)
        if routing is None:
            routing = _live_routing(inner, site, E, ep)
            if routing is not None:
                sampled = True
        vec, S2, form = _routing_vec(routing, E, ep, K, S or tokens)
        S = S or S2
        return build_explanation(E=E, K=K, H=H, I=I, ep=ep, mma_type=mma, kernel_base=kb,
                                 hw=hw, vec=vec, S=S, routing_form=form, shared=shared,
                                 top_k=top_k, sampled=sampled, scale=scale, env=env, cap=cap,
                                 last_selection=last_selection)
    if model is None:
        raise ValueError("explain_selection needs either sym_buffer or model")
    if isinstance(model, str):
        from .fingerprint import resolve_model_preset
        E, K, H, I = resolve_model_preset(model)
    else:
        E, K, H, I = int(model["E"]), int(model["K"]), int(model["H"]), int(model["I"])
    ep = int(ep or 2)
    if hw_id is None:
        from .fingerprint import query_fingerprint
        hw = query_fingerprint(ep)
        hw_id = hw.hw_id
    l0_path = cm.resolve_hw_profile_path(hw_id, override_dir=env.costmodel_dir)
    if not l0_path.is_file():
        raise SystemExit(f"no L0 hardware profile for hw_id={hw_id!r}; run `weave-moe hwprobe --ep {ep}`")
    hw = _fingerprint_from_l0(_read_json(l0_path), ep)
    if hw.hw_id != hw_id:
        raise SystemExit(f"L0 profile {l0_path} fingerprints as {hw.hw_id!r}, not {hw_id!r}")
    mma = precision or mma_type or "fp8xfp4"
    kb = kernel_base or "v2"
    S = int(tokens if tokens is not None else (num_global_tokens or 0))
    vec, S2, form = _routing_vec(routing, E, ep, K, S or None)
    S = S or S2
    if buffer_capacity is None:
        buffer_capacity = max((int(S) + ep - 1) // ep, 16)
        if kb in ("v2", "v2_sgl"):
            from .. import _C
            fn = getattr(_C, "get_token_alignment_for_mega_moe", None)
            alignment = int(fn()) if fn is not None else 128
            buffer_capacity = ((buffer_capacity + alignment - 1) // alignment) * alignment
    return build_explanation(E=E, K=K, H=H, I=I, ep=ep, mma_type=mma, kernel_base=kb,
                             hw=hw, vec=vec, S=S, routing_form=form, shared=shared,
                             top_k=top_k, sampled=sampled, scale=scale, env=env,
                             cap=int(buffer_capacity), last_selection=last_selection)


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


def explain_last_selection(sym_buffer: Any, site: Any = None, *,
                           top_k: int = 5) -> SelectionExplanation:
    """Explain the selection the default entry last made on ``(sym_buffer, site)``.

    Reads ``sym_buffer.last_selection`` (set by ``weave_mega_moe``) and the periodic engine's
    cached routing sample, so the explanation describes the step that actually ran.  Cold
    path: no collective, no D2H, no allocation on the launch path.
    """
    last = getattr(sym_buffer, "last_selection", None)
    inner = getattr(sym_buffer, "_inner", sym_buffer)
    E = int(inner.num_experts)
    K = int(inner.num_topk)
    W = int(inner.group.size())
    routing = _live_routing(inner, site, E, W)
    from .selector import get_runtime_selector
    b = get_runtime_selector()._periodic._bufs.get(inner)
    st = b.sites.get(site) if b is not None else None
    S = int(st.last_tokens) if st is not None and st.last_tokens > 0 else 0
    S = S or (int(st.vec_tokens) if st is not None and st.vec_tokens else 0)
    scale = 1.0
    if routing is not None and st is not None and S and st.vec_tokens > 0:
        from .periodic import _token_bin
        if _token_bin(S) == st.vec_bin:
            S = int(st.vec_tokens)
        else:
            scale = S / st.vec_tokens
    if routing is None:
        S = S or int(getattr(inner, "num_max_tokens_per_rank", 0) or 0) * W
    return explain_selection(inner, num_global_tokens=S or None, site=site,
                             routing=routing, top_k=top_k, sampled=routing is not None,
                             scale=scale, last_selection=last)
