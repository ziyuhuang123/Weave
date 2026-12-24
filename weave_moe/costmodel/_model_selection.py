from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Sequence, Tuple
from ._model_hwparams import HwParams
from ._model_profiles import HwProfile, Variant
from ._model_rank_coeffs import _hw_predict_features

@dataclass(frozen=True)
class SelectionExplanation:
    """Structured account of one runtime selection: inputs, physics, decision, parity.

    Built only on the cold path (``explain_selection`` / ``explain_last_selection`` /
    ``weave-moe explain``); the per-step selector never constructs one.  Every field is
    plain Python data, so ``to_dict()`` is JSON-serializable without a custom encoder and
    ``summary()`` renders the same content for a human.

    Sections (GOAL_SELX runtime-explainability contract):
      ``hardware``   hw_id, SM count, HBM / interconnect bandwidths, peak tensor-core rate
      ``model``      (E, K, H, I, EP, precision, kernel_base)
      ``routing``    global S, per-rank active experts, M_recv, D_in, M_out, tile counts K_e
      ``selected``   the launched variant: env knobs, per-rank term decomposition, bottleneck
      ``candidates`` the same decomposition for the Top-K rivals (ranked)
      ``decision``   source layer, advantage over runner-up / compiled_default, rejected
                     candidates with reasons, guard / profile provenance
      ``parity``     Python recomputation vs the runtime C++ ``select_hwmodel_from_vec``
    """
    hardware: Dict[str, Any]
    model: Dict[str, Any]
    routing: Dict[str, Any]
    selected: Dict[str, Any]
    candidates: Tuple[Dict[str, Any], ...]
    decision: Dict[str, Any]
    parity: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hardware": self.hardware,
            "model": self.model,
            "routing": self.routing,
            "selected": self.selected,
            "candidates": list(self.candidates),
            "decision": self.decision,
            "parity": self.parity,
        }

    def to_json(self, indent: int = 2) -> str:
        import json
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    def summary(self) -> str:
        """Human-readable rendering of the same numbers (no extra computation)."""
        hw, mo, ro = self.hardware, self.model, self.routing
        sel, dec = self.selected, self.decision
        lines = [
            f"hw {hw.get('hw_id')}  {hw.get('num_sms')} SM  "
            f"HBM {hw.get('b_hbm_gbps')} GB/s  peak {hw.get('p_peak_tflops')} TFLOP/s  "
            f"link in/out {hw.get('b_in_gbps')}/{hw.get('b_out_gbps')} GB/s",
            f"model E{mo.get('E')} K{mo.get('K')} H{mo.get('H')} I{mo.get('I')} "
            f"EP{mo.get('ep')} {mo.get('mma_type')} base={mo.get('kernel_base')}",
            f"routing S={ro.get('S')} rows/rank={ro.get('recv_rows_per_rank')} "
            f"M_recv={ro.get('M_recv')} D_in={ro.get('D_in')} M_out={ro.get('M_out')} "
            f"active_experts/rank={ro.get('active_experts_per_rank')}",
        ]
        pu = sel.get("predicted_us")
        fu = sel.get("formula_predicted_us")
        lines.append(
            f"selected {sel.get('name')}  predicted "
            + ("n/a" if pu is None else f"{pu:.3f}") + " us"
            + (f" ({dec.get('layer')})" if dec.get("layer") else "")
            + (f"  formula {fu:.3f} us" if fu is not None else "")
            + f"  bottleneck={sel.get('bottleneck')}  source={dec.get('source')}")
        t = sel.get("terms") or {}
        if t:
            lines.append(
                "  terms(us): " + "  ".join(
                    f"{k}={'n/a' if t[k] is None else f'{t[k]:.3f}'}" for k in
                    ("T_mma_mem", "T_mma_tc", "T_store", "T_epi", "T_comp", "T_pull", "T_scat",
                     "T_hoff", "T0", "predicted_us") if k in t))
        schedule = sel.get("schedule") or {}
        if schedule:
            lines.append(f"  host schedule: stages={schedule.get('num_stages')} "
                         f"store={schedule.get('store_bm_l1')}/{schedule.get('store_bm_l2')} "
                         f"BK={schedule.get('block_k')} reg_pull={schedule.get('reg_pull_bytes')} "
                         f"smem={schedule.get('smem_size')} B")
        for c in self.candidates[:5]:
            pu_c = c.get("predicted_us")
            pu_s = f"{'n/a':>10}" if pu_c is None else f"{pu_c:10.3f}"
            lines.append(f"  rival {c.get('name'):<24} {pu_s} us  "
                         f"{c.get('bottleneck')}")
        ru = dec.get("runner_up") or {}
        if ru:
            lines.append(f"  vs runner-up {ru.get('name')} [{dec.get('deployed_layer_scores')}]: "
                         f"{dec.get('advantage_vs_runner_up_us'):+.3f} us "
                         f"({dec.get('advantage_vs_runner_up_pct'):+.2f}%)")
        cd = dec.get("compiled_default") or {}
        if cd:
            lines.append(f"  vs compiled_default [{dec.get('deployed_layer_scores')}]: "
                         f"{dec.get('advantage_vs_default_us'):+.3f} us "
                         f"({dec.get('advantage_vs_default_pct'):+.2f}%)")
        fa = dec.get("formula") or {}
        if fa.get("runner_up"):
            lines.append(f"  formula-only: vs runner-up {fa['runner_up']['name']} "
                         f"{fa.get('advantage_vs_runner_up_us', 0.0):+.3f} us, "
                         f"vs compiled_default {fa.get('advantage_vs_default_us', 0.0):+.3f} us")
        rej = dec.get("rejected") or []
        if rej:
            lines.append(f"  rejected {len(rej)} illegal candidates: "
                         + ", ".join(f"{r['name']} ({r['reason']})" for r in rej[:6]))
        p = self.parity
        lines.append(f"  parity vs C++ select_hwmodel_from_vec: "
                     f"max_abs_diff={p.get('max_abs_diff_us')} us  "
                     f"rank_match={p.get('rank_match')}  pass={p.get('pass')}")
        return "\n".join(lines)

def _hw_select(feats: Sequence[Dict[str, Any]], dims: Dict[str, Any], hp: HwParams,
               hw: HwProfile, variants: Sequence[Variant]) -> Tuple[str, float, Dict[str, float]]:
    preds = {v.name: _hw_predict_features(v, feats, dims, hp, hw) for v in variants}
    name = min(preds, key=preds.get)
    return name, preds[name], preds
