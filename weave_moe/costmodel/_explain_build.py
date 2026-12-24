"""Assemble the full cold-path selection explanation document."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from . import model as hm
from ._explain_helpers import (
    TERM_KEYS,
    SelectionExplanation,
    _candidate_terms,
    _cpp_parity,
    _features,
    _measured_scores,
    _plan_for,
    _rejected,
    _sb_parity,
    ms,
)
from ..mega.config import WeaveConfig, get_startup_env
from ..mega.fingerprint import HardwareFingerprint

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
        from ..mega import periodic as pe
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
        cands = [_candidate_terms(v, feats, dims, hp, hwl0) for v in variants]
        table = hwm.get("table") or hm.pack_hw_table(hp, hwl0, variants, dims)
        if isinstance(table, hm.SbTable):
            # Scheme B / Tiered5 plans (H20 cross-EP, MI308X) are scored by the packed
            # Scheme B evaluator, not the hwmodel timeline.  Replace each candidate's
            # decomposition with the REAL per-rank Scheme B terms from the production
            # evaluator so terms.predicted_us == predicted_us (the old hwmodel timeline
            # terms disagreed with the Scheme B prediction on every candidate).
            vals = [int(x) for x in (vec.tolist() if hasattr(vec, "tolist") else vec)]
            if scale != 1.0:
                vals = [int(x * scale + 0.5) for x in vals]
            sb_terms = hm._predict_vec_terms(table, vals, E, W)
            by_sb_name = {str(n): d for n, d in zip(table.names, sb_terms)}
            for c in cands:
                d = by_sb_name.get(c["name"])
                if d is None:
                    continue
                worst_j = int(d["bottleneck_rank"])
                worst_terms = d["per_rank"][worst_j]
                c["predicted_us"] = float(d["predicted_us"])
                c["terms"] = {k: worst_terms[k] for k in TERM_KEYS}
                c["per_rank"] = [{k: r[k] for k in TERM_KEYS}
                                 | {"bottleneck": r["bottleneck"], "rows": r["rows"],
                                    "tiles": r["tiles"]}
                                 for r in d["per_rank"]]
                c["bottleneck"] = worst_terms["bottleneck"]
                c["bottleneck_rank"] = worst_j
                c["evaluator"] = "scheme_b"
                c["terms_match"] = True
            decision["evaluator"] = "scheme_b"
            decision["formula_ranking"] = [c["name"] for c in sorted(cands, key=lambda c: c["predicted_us"])]
            parity = _sb_parity(table, vec, E, W, float(hwm["guard_residual"]), scale)
        else:
            # Score each candidate through the production packed selector, exactly as
            # the runtime does.  ``predict_features`` evaluates a dynamic-BLOCK_M
            # ("auto") variant at its static block_m, so it disagreed with the launch
            # decision on MI308X; the packed entry resolves the shape's own block_m.
            for c, v in zip(cands, variants):
                one = hm.pack_hw_table(hp, hwl0, [v], dims)
                _, us, _ = hm.select_hw_table_vec(one, vec, E, W, default_block_m=-1,
                                                  guard_residual=0.0, scale=scale)
                c["terms_predicted_us"] = c["predicted_us"]
                c["predicted_us"] = float(us)
                c["evaluator"] = "hwmodel_packed"
                c["terms_match"] = bool(abs(c["terms_predicted_us"] - c["predicted_us"]) <= 1e-9)
            cands.sort(key=lambda c: c["predicted_us"])
            decision["evaluator"] = "hwmodel_packed"
            def_bm = None
            if table.default_idx < 0:
                from ..mega import periodic as pe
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
        # The measured table can select the empty-env compiled default, which is not one of the
        # roofline variants. Decompose it with the same physics formula at the heuristic's own
        # block_m so the explanation still carries every term and bottleneck.
        from ..mega import periodic as pe
        from . import model as cm
        if hp is None or hwl0 is None:
            # No hardware-model plan (e.g. the B300 v1 MiniMax-M3 distrust fallback):
            # the physical decomposition is UNAVAILABLE.  Mark it explicitly instead of
            # crashing on hp.precision or reporting a fabricated zero-time breakdown --
            # an empty plan is not a legal zero-time prediction.
            c0 = {"name": sel_name, "env": {}, "block_m": 0, "block_m2": 0,
                  "predicted_us": None, "bottleneck": "unavailable", "bottleneck_rank": 0,
                  "terms": {k: None for k in TERM_KEYS}, "per_rank": [],
                  "evaluator": "unavailable", "terms_match": False,
                  "decomposition_available": False}
        else:
            bm0 = pe._cpp_default_block_m(mma_type, kernel_base, E, K, W, float(S), cap)
            if bm0 is None:
                # An empty candidate plan (a platform whose variants are all illegal) must
                # not turn max() over an empty sequence into a crash.
                bm0 = max((int(v.block_m) for v in variants), default=128)
            c0 = _candidate_terms(cm.Variant(name=sel_name, env={}, block_m=int(bm0)),
                                  feats, dims, hp, hwl0)
        cands.append(c0)
        by_name[sel_name] = c0
    selected = dict(by_name.get(sel_name) or {})
    selected.update({"name": sel_name, "predicted_us": sel_us,
                     "env": (sel_cfg.to_env_dict() if sel_cfg is not None else selected.get("env", {})),
                     "formula_predicted_us": (by_name.get(sel_name) or {}).get("predicted_us"),
                     "layer": decision.get("layer")})
    if mt is not None and sel_name in (decision.get("measured_scores") or {}):
        selected["measured_score_us"] = decision["measured_scores"][sel_name]

    # ---- advantage over the runner-up and over compiled_default ----
    # Compare like with like: when the deployed layer is the measured table, both sides of
    # every ratio are measured-table scores; the formula's own ranking is reported separately.
    ranked = sorted(cands, key=lambda c: (float("inf") if c["predicted_us"] is None
                                          else c["predicted_us"]))
    formula_scores = {c["name"]: c["predicted_us"] for c in cands}
    layer = decision.get("layer") or ""
    deployed = (decision.get("measured_scores") or {}) if layer.startswith("measured") else formula_scores
    decision["deployed_layer_scores"] = "measured_table" if layer.startswith("measured") else "hwmodel_formula"
    decision["deployed_ranking"] = sorted(deployed, key=lambda n: (float("inf") if deployed[n] is None
                                                                  else deployed[n]))
    default_name = next((c["name"] for c in cands if not c["env"]), None)
    if default_name is None and mt is not None:
        default_name = next((n for n, e in zip(mt.names, mt.envs) if not e), None)

    def _adv(scores: Dict[str, float], ref_name: Optional[str]) -> Dict[str, Any]:
        # A no-plan fallback carries predicted_us=None (decomposition unavailable); there
        # is no numeric advantage to report, so skip rather than subtract None.
        if ref_name is None or ref_name not in scores or scores[ref_name] is None:
            return {}
        rival = min((n for n in scores if n != ref_name and scores[n] is not None),
                    key=lambda n: scores[n], default=None)
        out: Dict[str, Any] = {}
        if rival is not None:
            out["runner_up"] = {"name": rival, "predicted_us": scores[rival]}
            out["advantage_vs_runner_up_us"] = scores[rival] - scores[ref_name]
            out["advantage_vs_runner_up_pct"] = 100.0 * (scores[rival] - scores[ref_name]) / scores[rival]
        if default_name is not None and default_name in scores and scores[default_name] is not None:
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
