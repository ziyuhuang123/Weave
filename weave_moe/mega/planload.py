"""Profile / plan loaders for the runtime selector.

Relocated out of ``selector.py`` so the selection path stays inside its module-size budget
(``tests/test_runtime_selector.py::test_selector_module_is_small``).  Loading only: no
collectives and no environment reads -- the caller passes its startup snapshot, its lock and
its caches.  ``_LoadedProfile`` / ``_warn_once`` are imported inside the functions because
``selector`` imports this module at load time (keeping the module graph acyclic).
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from . import agreement
from ..costmodel import model as costmodel
from ..costmodel import model as hwmodel
from .config import CDNA3_EP8_PROFILE_KNOBS, WeaveConfig
from .fingerprint import HardwareFingerprint, model_key
from ..backends.nv.v2 import buffer_kernel_base


def costmodel_plan(env, hw: HardwareFingerprint, sym_buffer, mma_type: str, lock, cache):
    """Resolve this shape's per-model calibration profile; ``None`` when absent or unusable."""
    from ..costmodel.selector import _LoadedProfile, _warn_once
    E, K = int(sym_buffer.num_experts), int(sym_buffer.num_topk)
    H, I = int(sym_buffer.hidden), int(sym_buffer.intermediate_hidden)
    shared = int(getattr(sym_buffer, "num_shared_experts", 0))
    mk, kb = model_key(E, K, H, I, shared, mma_type), buffer_kernel_base(sym_buffer)
    cache_key = (hw.hw_id, mk, kb, env.costmodel_file, env.costmodel_dir)
    with lock:
        if cache_key in cache:
            return cache[cache_key]

    # GOAL_SCHB: a default_preferred hardware-model doc owns the zero-environment default
    # for this shape (when the user did not explicitly pin WEAVE_COSTMODEL_FILE), so the
    # per-model op__ calibration is not loaded at all.
    if not env.costmodel_file and hwmodel.default_preferred(
            hw.hw_id, mma_type, kernel_base=kb, override_dir=env.costmodel_dir):
        with lock:
            cache[cache_key] = None
        return None

    path = costmodel.resolve_op_profile_path(
        hw.hw_id, E, K, H, I, shared, mma_type,
        override_file=env.costmodel_file, override_dir=env.costmodel_dir)
    loaded: Optional[_LoadedProfile] = None
    if not path.exists():
        _warn_once(costmodel.missing_profile_warning(hw.hw_id, E, K, H, I, shared, mma_type,
                                                     hw.ep, path, kernel_base=kb))
    else:
        try:
            prof = costmodel.load_op_profile(path)
            m = prof.model
            if (prof.hw_id != hw.hw_id or int(m.get("E", -1)) != E or int(m.get("K", -1)) != K or
                    int(m.get("H", -1)) != H or int(m.get("I", -1)) != I or
                    int(m.get("shared", 0)) != shared or str(m.get("mma_type", "")) != mma_type or
                    int(m.get("ep", hw.ep)) != hw.ep):
                _warn_once(f"Weave cost-model profile {path} does not match {hw.hw_id} / {mk}; using compiled defaults")
            elif costmodel.profile_kernel_base(m) != kb:
                _warn_once(costmodel.kernel_base_mismatch_warning(path, m, kb))
            elif not prof.variants:
                _warn_once(f"Weave cost-model profile {path} has no variants; using compiled defaults")
            else:
                var_cfgs: Dict[str, WeaveConfig] = {}
                extra_ok = CDNA3_EP8_PROFILE_KNOBS if hw.family == "cdna3" else frozenset()
                for v in prof.variants:
                    vcfg = WeaveConfig.from_env({**prof.base_env, **v.env}, extra_allowed=extra_ok)
                    cta0 = {} if kb in ("v2", "v2_sgl") else costmodel.cta0_env_for_profile(prof, v, override_dir=env.costmodel_dir)
                    var_cfgs[v.name] = vcfg.merge(WeaveConfig.from_env(cta0, allow_extra=True)) if cta0 else vcfg
                bms_t = tuple(prof.block_ms())
                ctab = costmodel.pack_coeff_table(prof, bms_t)
                loaded = _LoadedProfile(
                    profile=prof, path=path, bms=bms_t, variant_configs=var_cfgs,
                    digest=agreement.plan_digest(prof, hw.hw_id, env.effective_lag),
                    coeff_table=ctab, variant_list=tuple(var_cfgs[n] for n in ctab.names),
                    path_str=str(path))
        except Exception as exc:
            _warn_once(f"Weave cost-model profile {path} unusable ({exc}); using compiled defaults")

    with lock:
        cache[cache_key] = loaded
    return loaded


def _bind_measured_curve(hp, dims, override_dir):
    """Read a matching local GEMM probe once for both scoring and rank agreement."""
    if not override_dir or hp.family not in ("blackwell", "hopper") or hp.layout == "sb":
        return None
    import json
    from pathlib import Path
    from ..costmodel import gemmcurve
    from ..costmodel._model_hw_curve import ROUTE_A_ONLY

    if ROUTE_A_ONLY:
        return None
    h, i, precision = dims["H"], dims["I"], dims["mma_type"]
    path = Path(override_dir) / f"gemm__{hp.hw_id}__{h}_{i}_{precision}.json"
    if not path.is_file():
        return None
    # Never reinterpret a probe for another kernel, device, EP or matrix.
    doc = json.loads(path.read_bytes())
    curve = gemmcurve.GemmCurve(doc)
    if ((curve.hw_id, curve.H, curve.I, curve.precision, curve.num_sms)
            != (hp.hw_id, h, i, precision, hp.num_sms)
            or doc.get("kernel_base", dims["kernel_base"]) != dims["kernel_base"]
            or doc.get("ep", dims["ep"]) != dims["ep"]):
        raise ValueError("GEMM probe identity does not match the hardware plan")
    hp._measured_curve = curve
    return doc


def hwmodel_plan(env, hw: HardwareFingerprint, sym_buffer, mma_type: str, kb: str, lock, cache
                 ) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
    """Build a hardware-model plan (no per-model calibration) for this shape.

    Returns ``(loaded_plan, distrust_evidence)``.  ``distrust_evidence`` is set when the
    shape's leave-one-model-out holdout verdict says the hardware model loses to
    compiled_default; the caller then keeps the default with no routing sampling.
    """
    from ..costmodel.selector import _LoadedProfile, _warn_once
    E, K = int(sym_buffer.num_experts), int(sym_buffer.num_topk)
    H, I = int(sym_buffer.hidden), int(sym_buffer.intermediate_hidden)
    shared = int(getattr(sym_buffer, "num_shared_experts", 0))
    mk = model_key(E, K, H, I, shared, mma_type)
    # keyed by base like the costmodel cache: one selector serves buffers of different bases.
    cache_key = ("hwmodel", hw.hw_id, mk, kb, env.costmodel_dir)
    with lock:
        if cache_key in cache:
            return cache[cache_key]
    loaded: Optional[_LoadedProfile] = None
    distrust: Optional[Dict[str, Any]] = None
    try:
        doc = hwmodel.load_deploy_doc(hw.hw_id, mma_type, override_dir=env.costmodel_dir,
                                      kernel_base=kb)
        if doc is None:
            _warn_once(
                f"Weave has no hardware-model parameters for hw_id={hw.hw_id}, precision={mma_type} "
                f"and no per-model calibration; using compiled defaults. Measure this machine once "
                f"with `weave-moe hwprobe --ep {hw.ep}` to enable hardware-model selection.")
        if doc is not None:
            hp = hwmodel.HwParams.from_dict(doc)
            l0 = costmodel.find_hw_profile(hw.hw_id, override_dir=env.costmodel_dir)
            # Cross-EP transfer: adopt the target EP's hw_id and adjust fixed sync floor
            # by the measured cross-rank barrier delta (t_xsync_us) when transferring from
            # a sibling-EP deploy doc on the same GPU silicon.
            src_hw_id = str(doc.get("hw_id", "") or "")
            if src_hw_id and src_hw_id != hw.hw_id:
                hp.hw_id = hw.hw_id
                if l0 is not None:
                    l0_src = costmodel.find_hw_profile(src_hw_id, override_dir=env.costmodel_dir)
                    if (l0_src is not None and l0.t_xsync_us > 0.0 and l0_src.t_xsync_us > 0.0):
                        dt = max(0.0, float(l0.t_xsync_us) - float(l0_src.t_xsync_us))
                        hp.t0 = float(hp.t0) + dt
                        if hp.sb_params and "t0_us" in hp.sb_params:
                            hp.sb_params = dict(hp.sb_params)
                            hp.sb_params["t0_us"] = float(hp.sb_params["t0_us"]) + dt
            # kernel_base must travel with the dims: the residual guard asks the host
            # heuristic for its own BLOCK_M, and that query only answers for the v2 base.
            dims = dict(E=E, K=K, H=H, I=I, shared=shared, mma_type=mma_type, ep=hw.ep,
                        kernel_base=kb)
            distrust = hwmodel.distrust_evidence(doc, dims)
            variants = hwmodel.filter_legal_variants(hwmodel.variants_from_doc(doc), dims, hw.family)
            if l0 is None:
                _warn_once(
                    f"Weave has no L0 hardware profile for hw_id={hw.hw_id}; using compiled defaults. "
                    f"Run `weave-moe hwprobe --ep {hw.ep}` to measure the hardware bandwidth/latency "
                    f"parameters once.")
            if distrust is None and l0 is not None and variants:
                extra_ok = CDNA3_EP8_PROFILE_KNOBS if hw.family == "cdna3" else frozenset()
                var_cfgs = {v.name: WeaveConfig.from_env(dict(v.env), extra_allowed=extra_ok)
                            for v in variants}
                bms_t = tuple(hwmodel._distinct_bms(variants))
                prof = costmodel.OpProfile(hw.hw_id, dict(dims), {}, variants, {})
                doc_path = hwmodel.deploy_doc_path(hw.hw_id, mma_type, override_dir=env.costmodel_dir,
                                                   kernel_base=kb)
                probe = _bind_measured_curve(hp, dims, env.costmodel_dir)
                table = hwmodel.pack_hw_table(hp, l0, variants, dims)
                vmap = {v.name: v for v in variants}
                ordered = [vmap[str(n)] for n in table.names] if hasattr(table, "names") else list(variants)
                from ..costmodel import gemmcurve as _gc
                if probe is None:
                    probe = _gc.curve_doc(str(doc.get("hw_id", hw.hw_id) or hw.hw_id), H, I, mma_type)
                curve_docs = [probe]
                digest = agreement.hwmodel_plan_digest(
                    hw_id=hw.hw_id, lag=env.effective_lag, dims=dims, doc=doc, l0=l0,
                    curve_docs=curve_docs,
                    candidates=[(v.name, var_cfgs[v.name].to_env_dict()) for v in ordered],
                    guard_residual=float(doc.get("guard_residual", 0.0)),
                    default_preferred=bool(doc.get("default_preferred", False)),
                    kernel_base=kb, table=table)
                loaded = _LoadedProfile(
                    profile=prof,
                    path=doc_path,
                    bms=bms_t, variant_configs=var_cfgs,
                    digest=digest,
                    coeff_table=None, variant_list=tuple(var_cfgs[v.name] for v in ordered),
                    hwmodel=dict(hp=hp, hw=l0, variants=ordered, dims=dims,
                                 guard_residual=float(doc.get("guard_residual", 0.0)),
                                 default_preferred=bool(doc.get("default_preferred", False)),
                                 table=table),
                    path_str=str(doc_path),
                    default_preferred=bool(doc.get("default_preferred", False)))
    except Exception as exc:
        _warn_once(f"Weave hardware model unusable ({exc}); using compiled defaults")
    with lock:
        cache[cache_key] = (loaded, distrust)
    return loaded, distrust


def fallback_plan(env, hw: HardwareFingerprint, sym_buffer, mma_type: str, lock, hw_cache,
                  no_profile_digest) -> Tuple[str, str, Optional[Any]]:
    """No per-model calibration: the hardware model, or compiled_default.

    A LOO-distrusted shape keeps compiled_default with zero sampling overhead; the decision is
    the hardware model's own, so the source stays "hwmodel".
    """
    kb = buffer_kernel_base(sym_buffer)
    loaded, distrust = hwmodel_plan(env, hw, sym_buffer, mma_type, kb, lock, hw_cache)
    if loaded is not None:
        return "hwmodel", loaded.digest, loaded
    dims = dict(E=int(sym_buffer.num_experts), K=int(sym_buffer.num_topk),
                H=int(sym_buffer.hidden), I=int(sym_buffer.intermediate_hidden),
                shared=int(getattr(sym_buffer, "num_shared_experts", 0)),
                mma_type=mma_type, ep=hw.ep)
    key = (hw.hw_id, env.effective_lag, model_key(dims["E"], dims["K"], dims["H"], dims["I"],
                                                 dims["shared"], mma_type), kb)
    if distrust is not None:
        return "hwmodel", agreement.no_plan_digest(*key[:2], dims, kb, ":hwmodel-distrust"), None
    if key not in no_profile_digest:
        no_profile_digest[key] = agreement.no_plan_digest(*key[:2], dims, kb)
    return "compiled_default", no_profile_digest[key], None


def distrust_doc_path(env, hw: HardwareFingerprint, sym_buffer, mma_type: str) -> str:
    """Deploy doc a distrust fallback consulted, so the selection stays traceable."""
    kb = buffer_kernel_base(sym_buffer)
    return str(hwmodel.deploy_doc_path(hw.hw_id, mma_type, override_dir=env.costmodel_dir,
                                       kernel_base=kb))
