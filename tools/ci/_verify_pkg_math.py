"""Profile/explain validators and FP8/MXFP4 MoE reference helpers for verify_pkg."""
from __future__ import annotations

import json
import math
import socket
from pathlib import Path
from typing import Any, Dict, Optional


_BOTTLENECKS = {
    "compute", "communicate", "balanced",
    "compute_bound", "communicate_bound", "balanced_bound",
    "launch_bound", "memory_bound",
}


_PROFILE_SCHEMAS = {
    "weave_costmodel_hw/v1",
    "weave_costmodel_hwmodel/v1",
    "weave_costmodel_op/v1",
    "weave_gemm_probe/v1",
}
_PROFILE_KIND = {
    "hwmodel": ("weave_costmodel_hwmodel/v1", "hwmodel__"),
    "op": ("weave_costmodel_op/v1", "op__"),
}


def _finite_nonneg(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)) and float(value) >= 0)


def _validate_profile_path(profile_path: str, venv_root: str,
                           expected_hw_id: Optional[str], *,
                           kind: Optional[str] = None,
                           expected_precision: Optional[str] = None,
                           expected_kernel_base: Optional[str] = None):
    """Resolve, parse and identity-check the profile referenced by an explain doc."""
    if not profile_path:
        return False, "profile path missing"
    try:
        pp = Path(profile_path)
        root = Path(venv_root).resolve()
        if not pp.is_file() or not pp.resolve().is_relative_to(root):
            return False, "profile path missing or outside venv root"
        doc = json.loads(pp.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return False, f"profile unreadable as JSON: {exc}"
    if not isinstance(doc, dict):
        return False, "referenced JSON is not a Weave profile document"
    schema = doc.get("schema")
    if kind is not None:
        want_schema, want_prefix = _PROFILE_KIND[kind]
        if schema != want_schema or not pp.name.startswith(want_prefix):
            return False, (
                f"referenced JSON is not a genuine {kind} profile (need schema "
                f"{want_schema!r} and {want_prefix}* filename, got schema {schema!r} "
                f"and {pp.name!r})")
    elif schema not in _PROFILE_SCHEMAS:
        return False, "referenced JSON is not a Weave profile document"
    ident = doc.get("hw_id")
    if not isinstance(ident, str) or not ident:
        hardware = doc.get("hardware")
        ident = hardware.get("hw_id") if isinstance(hardware, dict) else None
    if not isinstance(ident, str) or not ident:
        return False, "profile has no embedded hardware identity (hw_id)"
    if expected_hw_id and ident != expected_hw_id:
        return False, f"profile hw_id {ident!r} != expected {expected_hw_id!r}"
    if kind == "hwmodel" and isinstance(expected_precision, str) and expected_precision:
        prof_prec = doc.get("precision") or doc.get("mma_type")
        if not isinstance(prof_prec, str) or prof_prec != expected_precision:
            return False, (
                f"hwmodel profile precision {prof_prec!r} != explain precision "
                f"{expected_precision!r}")
    if kind == "hwmodel" and isinstance(expected_kernel_base, str) and expected_kernel_base:
        prof_kb = str(doc.get("kernel_base") or "v1").strip().lower()
        exp_kb = expected_kernel_base.strip().lower()
        if prof_kb != exp_kb:
            return False, (
                f"hwmodel profile kernel_base {prof_kb!r} != explain kernel_base {exp_kb!r}")
    if kind == "op" and isinstance(expected_precision, str) and expected_precision:
        model = doc.get("model")
        prof_prec = None
        if isinstance(model, dict):
            prof_prec = model.get("mma_type") or model.get("precision")
        if not isinstance(prof_prec, str) or prof_prec != expected_precision:
            return False, (
                f"op profile precision {prof_prec!r} != explain precision "
                f"{expected_precision!r}")
    return True, "ok"


def _validate_explain_doc(exp_doc: Dict[str, Any], venv_root: str,
                          expected_hw_id: Optional[str] = None):
    """Validate a ``weave-moe explain --json`` document (legacy OpProfile or hwmodel).

    Returns ``(ok, detail)``.  The legacy schema exposes ``variants`` / ``features`` /
    ``terms.compute_us``; the bundled-hwmodel path exposes ``selected`` as a dict plus
    ``hardware`` / ``routing`` / ``decision.profile_path``.  Both paths resolve the
    referenced profile inside ``venv_root`` (never a string prefix), parse it as JSON,
    require a real profile schema and match its embedded ``hw_id`` against the expected
    hardware identity.  ``predicted_us`` must be finite and positive in both schemas.
    """
    sel_raw = exp_doc.get("selected")
    if isinstance(sel_raw, dict) and "hardware" in exp_doc and "routing" in exp_doc:
        sel = sel_raw
        routing = exp_doc.get("routing") or {}
        model = exp_doc.get("model") or {}
        decision = exp_doc.get("decision") or {}
        names = [c.get("name") for c in exp_doc.get("candidates", [])]
        ep = int(model.get("ep", 0) or 0)
        recv = routing.get("recv_rows_per_rank") or []
        active = routing.get("active_experts_per_rank") or []
        pu = sel.get("predicted_us")
        pu_ok = slot_ok(pu) and math.isfinite(float(pu))
        bottleneck = sel.get("bottleneck")
        profile_path = str(decision.get("profile_path", "") or "")
        hardware = exp_doc.get("hardware")
        hardware = hardware if isinstance(hardware, dict) else {}
        doc_hw_id = hardware.get("hw_id")
        prec_values = {str(v) for v in (
            model.get("precision") if isinstance(model, dict) else None,
            model.get("mma_type") if isinstance(model, dict) else None,
            hardware.get("precision"),
        ) if isinstance(v, str) and v}
        expected_prec = next(iter(prec_values), None) if len(prec_values) <= 1 else None
        kb_values = {str(v).strip().lower() for v in (
            decision.get("kernel_base"),
            model.get("kernel_base") if isinstance(model, dict) else None,
        ) if isinstance(v, str) and v.strip()}
        expected_kb = next(iter(kb_values), None) if len(kb_values) <= 1 else None
        profile_ok, profile_detail = _validate_profile_path(
            profile_path, venv_root, doc_hw_id, kind="hwmodel",
            expected_precision=expected_prec, expected_kernel_base=expected_kb)
        ok = bool(
            sel.get("name") in names
            and pu_ok
            and bottleneck in _BOTTLENECKS
            and ep > 0
            and len(recv) == ep
            and len(active) == ep
            and decision.get("source") == "hwmodel"
            and isinstance(doc_hw_id, str) and bool(doc_hw_id)
            and (expected_hw_id is None or doc_hw_id == expected_hw_id)
            and isinstance(expected_prec, str) and bool(expected_prec)
            and len(prec_values) <= 1 and len(kb_values) <= 1
            and profile_ok
            and not bool(exp_doc.get("decision", {}).get("no_plan"))
        )
        return ok, {
            "schema": "weave_hwmodel_explanation/v1",
            "selected": sel.get("name"),
            "decision": decision.get("source"),
            "bottleneck": bottleneck,
            "predicted_us": pu,
            "profile": profile_detail,
        }
    # Legacy OpProfile schema (kept for backwards compatibility).
    variants = exp_doc.get("variants", [])
    variants = variants if isinstance(variants, list) else []
    names = [v["name"] for v in variants if isinstance(v, dict) and "name" in v]
    terms = next((v["terms"] for v in variants
                  if isinstance(v, dict) and v.get("name") == exp_doc.get("selected")
                  and isinstance(v.get("terms"), dict)), {})
    profile_path = str(exp_doc.get("profile", "") or "")
    legacy_hw = exp_doc.get("hardware")
    legacy_hw_id = legacy_hw.get("hw_id") if isinstance(legacy_hw, dict) else None
    profile_expected = expected_hw_id if expected_hw_id is not None else legacy_hw_id
    exp_model = exp_doc.get("model")
    exp_model = exp_model if isinstance(exp_model, dict) else {}
    legacy_prec = exp_model.get("mma_type") or exp_model.get("precision")
    if not isinstance(legacy_prec, str) or not legacy_prec:
        legacy_prec = legacy_hw.get("precision") if isinstance(legacy_hw, dict) else None
    profile_ok, profile_detail = _validate_profile_path(
        profile_path, venv_root, profile_expected, kind="op",
        expected_precision=legacy_prec)
    if (expected_hw_id is not None and legacy_hw_id is not None
            and legacy_hw_id != expected_hw_id):
        profile_ok = False
        profile_detail = f"legacy hardware.hw_id {legacy_hw_id!r} != expected {expected_hw_id!r}"
    pu = exp_doc.get("predicted_us")
    pu_ok = slot_ok(pu) and math.isfinite(float(pu))
    try:
        ep = int(exp_model["ep"])
        features_ok = ep > 0 and len(exp_doc.get("features", [])) == ep
    except (KeyError, TypeError, ValueError):
        features_ok = False
    terms_ok = True
    for v in variants:
        vt = v.get("terms") if isinstance(v, dict) else None
        if not isinstance(vt, dict):
            terms_ok = False
            break
        for value in vt.values():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if not _finite_nonneg(value):
                    terms_ok = False
                    break
        if not terms_ok:
            break
        if "total_us" in v and not _finite_nonneg(v["total_us"]):
            terms_ok = False
            break
    comp_ok = (_finite_nonneg(terms.get("compute_us"))
               and float(terms.get("compute_us", 0)) > 0)
    comm_ok = (_finite_nonneg(terms.get("communicate_us"))
               and float(terms.get("communicate_us", 0)) > 0)
    ok = bool(
        exp_doc.get("schema") == "weave_selection_explanation/v1"
        and exp_doc.get("selected") in names
        and features_ok
        and terms_ok
        and comp_ok
        and comm_ok
        and terms.get("bottleneck") in ("compute", "communicate", "balanced")
        and pu_ok
        and profile_ok
        and isinstance(legacy_prec, str) and bool(legacy_prec)
    )
    return ok, {
        "schema": exp_doc.get("schema"),
        "selected": exp_doc.get("selected"),
        "decision": exp_doc.get("decision"),
        "bottleneck": terms.get("bottleneck"),
        "predicted_us": pu,
        "profile": profile_detail,
    }


def slot_ok(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) > 0


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _detect_platform() -> str:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA or ROCm GPU device available")
    if getattr(getattr(torch, "version", None), "hip", None):
        return "gfx942"
    major, _minor = torch.cuda.get_device_capability(0)
    if major == 10:
        return "sm100"
    if major == 9:
        return "sm90"
    raise RuntimeError(f"Unsupported GPU compute capability major={major}")


def _quantize_block_fp8(w, fp8_dtype, fp8_max: float):
    g, n, k = w.shape
    w_view = w.float().view(g, n // 128, 128, k // 128, 128)
    amax = w_view.abs().amax(dim=(-1, -3)).clamp_min(1e-4)
    sf = (amax / fp8_max).contiguous()
    w_q = (w_view / sf.unsqueeze(-1).unsqueeze(-3)).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    return w_q.view(g, n, k).contiguous(), sf


def _dequant_block_fp8(w_fp8, sf):
    g, n, k = w_fp8.shape
    return (
        w_fp8.float().view(g, n // 128, 128, k // 128, 128)
        * sf.float().unsqueeze(-1).unsqueeze(-3)
    ).view(g, n, k)


def _dequant_act_fp8(x_fp8, sf):
    m, h = x_fp8.shape
    return (x_fp8.float().view(m, h // 128, 128) * sf.float().unsqueeze(-1)).view(m, h)


def _dequant_mxfp4_group(w_bf16):
    import torch
    from weave_moe.utils.math import per_token_cast_to_fp4

    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32, device=w_bf16.device,
    )
    g, n, k = w_bf16.shape
    out = torch.empty((g, n, k), dtype=torch.float32, device=w_bf16.device)
    for e in range(g):
        q, sf = per_token_cast_to_fp4(
            w_bf16[e].float(), use_ue8m0=True, gran_k=32, use_packed_ue8m0=False,
        )
        qb = q.view(torch.uint8)
        lo = lut[(qb & 0x0F).long()]
        hi = lut[((qb >> 4) & 0x0F).long()]
        vals = torch.stack((lo, hi), dim=-1).view(n, k // 32, 32)
        out[e] = (vals * sf.float().unsqueeze(-1)).view(n, k)
    return out


def _reference_moe_ep(
    x_f32_local, topk_idx_local, topk_w_local,
    w13_f32_local, w2_f32_local,
    rank: int, world: int, group, num_experts: int, hidden: int, inter: int,
):
    import torch
    import torch.distributed as dist

    t_local = int(x_f32_local.shape[0])
    epr = num_experts // world

    x_list = [torch.empty_like(x_f32_local) for _ in range(world)]
    idx_list = [torch.empty_like(topk_idx_local) for _ in range(world)]
    w_list = [torch.empty_like(topk_w_local) for _ in range(world)]
    dist.all_gather(x_list, x_f32_local, group=group)
    dist.all_gather(idx_list, topk_idx_local, group=group)
    dist.all_gather(w_list, topk_w_local, group=group)

    x_all = torch.cat(x_list, dim=0)
    idx_all = torch.cat(idx_list, dim=0)
    tw_all = torch.cat(w_list, dim=0)
    s_global = int(x_all.shape[0])

    partial = torch.zeros((s_global, hidden), dtype=torch.float32, device=x_all.device)
    e_lo = rank * epr

    for lid in range(epr):
        ge = e_lo + lid
        mask = (idx_all == ge)
        if not bool(mask.any()):
            continue
        tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
        x_sel = x_all[tok_ids]
        rw = tw_all[tok_ids, slot_ids].float().unsqueeze(1)
        gu = x_sel @ w13_f32_local[lid].T
        act = torch.nn.functional.silu(gu[:, :inter]) * gu[:, inter:]
        out = (act @ w2_f32_local[lid].T) * rw
        partial.index_add_(0, tok_ids, out)

    dist.all_reduce(partial, op=dist.ReduceOp.SUM, group=group)
    lo, hi = rank * t_local, (rank + 1) * t_local
    return partial[lo:hi].contiguous()


def _summarize_ep_report(cfg: Dict[str, Any], platform: str, E: int, K: int,
                         H: int, I: int, t_local: int, world: int,
                         precision: str, wall_s: float,
                         all_info: list[Dict[str, Any]]) -> Dict[str, Any]:
    min_cos = min(r["cos"] for r in all_info)
    max_rel_l2 = max(r["rel_l2"] for r in all_info)
    all_finite = all(r["finite"] for r in all_info)
    all_err0 = all(r["device_error"] == 0 for r in all_info)
    sources = sorted({r["source"] for r in all_info})
    variants = sorted({r["variant"] for r in all_info})
    profiles = sorted({str(r["profile_path"]) for r in all_info})
    venv_root = str(Path(cfg["venv_root"]).resolve())
    require_bundled = bool(cfg.get("require_bundled_profile", True))
    profile_in_venv = all(
        p.startswith(venv_root) and (
            "weave_moe/costmodel/profiles/hw__" in p.replace("\\", "/")
            or "weave_moe/costmodel/profiles/hwmodel__" in p.replace("\\", "/")
            or "weave_moe/costmodel/profiles/gemm__" in p.replace("\\", "/")
        )
        for p in profiles
    )
    # The shipped measured tables / hwmodels are part of the wheel and outrank the
    # fitted cost model, so the selection source is "measured*" or "hwmodel".
    # This gate means "a bundled profile in the venv drove the launch".
    bundle_sources = {"costmodel", "hwmodel", "measured", "measured_decode",
                      "measured_nosample", "measured_default"}
    profile_ok = (all(s in bundle_sources for s in sources)
                  and len(variants) == 1 and profile_in_venv) if require_bundled else True
    ok = bool(min_cos > 0.99 and all_finite and all_err0 and profile_ok)
    return {
        "ok": ok,
        "platform": platform,
        "shape": {"E": E, "K": K, "H": H, "I": I, "ep": world, "S_global": t_local * world, "precision": precision},
        "min_cos": round(min_cos, 6),
        "max_rel_l2": round(max_rel_l2, 6),
        "all_finite": all_finite,
        "all_device_error_zero": all_err0,
        "sources": sources,
        "variants": variants,
        "profiles": profiles,
        "profile_in_venv": profile_in_venv,
        "wall_s": round(wall_s, 2),
        "per_rank": all_info,
    }
