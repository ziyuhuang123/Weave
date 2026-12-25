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

import json  # noqa: F401
import math  # noqa: F401
import types as _types  # noqa: F401
from dataclasses import dataclass, field  # noqa: F401
from pathlib import Path  # noqa: F401
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import model as cm
from . import model as hm
from ._explain_op import (  # noqa: F401
    SCHEMA,
    OpSelectionExplanation,
    RankTerms,
    VariantExplanation,
    _combine,
    _explain_op_selection,
    _rank_terms,
    _rows_from_vec,
    explain_topk,
)
from ._explain_helpers import (  # noqa: F401
    SelectionExplanation,
    TERM_KEYS,
    _OfflineBuffer,
    _OfflineGroup,
    _candidate_terms,
    _cpp_parity,
    _features,
    _fingerprint_from_l0,
    _hist_and_comm_from_topk,
    _live_routing,
    _measured_scores,
    _plan_for,
    _read_json,
    _rejected,
    _routing_vec,
    _sb_parity,
    format_text,
    ms,
)
from ._explain_build import build_explanation  # noqa: F401
from ..mega.config import WeaveConfig, get_startup_env
from ..mega.features import reduce_routing_vec  # noqa: F401
from ..mega.fingerprint import HardwareFingerprint, normalize_device_name  # noqa: F401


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
    the OpProfile roofline decomposition helper. Otherwise runs live mode
    (reads the buffer's shape and hardware fingerprint) or offline mode (``model`` + ``ep`` +
    routing/tokens). Nothing here launches a kernel or issues a collective.
    """
    if isinstance(sym_buffer, cm.OpProfile) or isinstance(profile, cm.OpProfile):
        prof = sym_buffer if isinstance(sym_buffer, cm.OpProfile) else profile
        vec_arg = vec if vec is not None else (num_tokens if isinstance(sym_buffer, cm.OpProfile) else None)
        return _explain_op_selection(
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
        from ..backends.nv.v2 import buffer_kernel_base
        kb = kernel_base or buffer_kernel_base(inner)
        mma = mma_type or str(getattr(inner, "mma_type", "fp8xfp4"))
        from ..mega.fingerprint import query_fingerprint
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
        from ..mega.fingerprint import resolve_model_preset
        E, K, H, I = resolve_model_preset(model)
    else:
        E, K, H, I = int(model["E"]), int(model["K"]), int(model["H"]), int(model["I"])
    ep = int(ep or 2)
    if hw_id is None:
        from ..mega.fingerprint import query_fingerprint
        hw = query_fingerprint(ep)
        hw_id = hw.hw_id
    l0_path = cm.resolve_hw_profile_path(hw_id, override_dir=env.costmodel_dir)
    if not l0_path.is_file():
        raise SystemExit(f"no L0 hardware profile for hw_id={hw_id!r}; run `weave-moe hwprobe --ep {ep}`")
    hw = _fingerprint_from_l0(_read_json(l0_path), ep)
    if hw.hw_id != hw_id:
        raise SystemExit(f"L0 profile {l0_path} fingerprints as {hw.hw_id!r}, not {hw_id!r}")
    # The default base is platform-specific: only B300 FP8xFP4 runs the v2 inference
    # base.  Forcing v2 on H20 / MI308X explained a kernel that never launches there.
    if kernel_base:
        kb = kernel_base
    elif hw.family == "cdna3" or hw.cc_major == 9:
        kb = "v1"
    else:
        kb = "v2"
    # Likewise the default precision: H20 and MI308X only implement fp8xfp8, so an
    # fp8xfp4 default enumerated an empty candidate plan for them.
    default_mma = "fp8xfp8" if (hw.family == "cdna3" or hw.cc_major == 9) else "fp8xfp4"
    mma = precision or mma_type or default_mma
    S = int(tokens if tokens is not None else (num_global_tokens or 0))
    vec, S2, form = _routing_vec(routing, E, ep, K, S or None)
    S = S or S2
    if buffer_capacity is None:
        buffer_capacity = max((int(S) + ep - 1) // ep, 16)
        if kb in ("v2", "v2_sgl"):
            from .. import _C
            fn = getattr(_C, "get_token_alignment_for_mega_moe", None)
            # On a ROCm host ``_C`` is a stub whose every attribute is a *raiser*, not
            # None, so the offline (CPU-only) explanation of an sm103 plan must treat
            # the CUDA-only query as absent instead of crashing on it.
            if getattr(_C, "_weave_rocm_stub", False):
                fn = None
            alignment = int(fn()) if fn is not None else 128
            buffer_capacity = ((buffer_capacity + alignment - 1) // alignment) * alignment
    return build_explanation(E=E, K=K, H=H, I=I, ep=ep, mma_type=mma, kernel_base=kb,
                             hw=hw, vec=vec, S=S, routing_form=form, shared=shared,
                             top_k=top_k, sampled=sampled, scale=scale, env=env,
                             cap=int(buffer_capacity), last_selection=last_selection)


def explain_last_selection(sym_buffer: Any, site: Any = None, *,
                           top_k: int = 5) -> Optional[SelectionExplanation]:
    """Explain the selection the default entry last made on ``(sym_buffer, site)``.

    Prefers the immutable per-site snapshot recorded after a successful dispatch.  A
    shared buffer serves several layers, so the buffer-global ``last_selection`` can
    belong to a *different* site than the one being explained; pairing it with this
    site's features would describe a step that never ran.  When a specific site has no
    snapshot this returns ``None`` rather than falling back to that global selection.
    Cold path: no collective, no D2H, no allocation on the launch path.
    """
    inner = getattr(sym_buffer, "_inner", sym_buffer)
    E = int(inner.num_experts)
    K = int(inner.num_topk)
    W = int(inner.group.size())

    snap = None
    for target in (sym_buffer, inner):
        store = getattr(target, "_weave_site_snapshots", None)
        if store is not None and site in store:
            snap = store[site]
            break

    from .selector import get_runtime_selector
    b = get_runtime_selector()._periodic._bufs.get(inner)
    st = b.sites.get(site) if b is not None else None

    if snap is not None:
        last, routing, vec_tokens, vec_bin = snap
        if routing is not None:
            routing = [int(x) for x in (routing.tolist() if hasattr(routing, "tolist") else routing)]
    elif site is not None:
        # No successful dispatch was recorded for this site: report "missing" instead
        # of borrowing another layer's buffer-global selection.
        return None
    else:
        last = getattr(sym_buffer, "last_selection", None)
        routing = _live_routing(inner, site, E, W)
        vec_tokens = float(st.vec_tokens) if st is not None else 0.0
        vec_bin = int(st.vec_bin) if st is not None else -999999

    S = int(st.last_tokens) if st is not None and st.last_tokens > 0 else 0
    S = S or int(vec_tokens)
    scale = 1.0
    if routing is not None and S and vec_tokens > 0:
        from ..mega.periodic import _token_bin
        if _token_bin(S) == vec_bin:
            S = int(vec_tokens)
        else:
            scale = S / vec_tokens
    if routing is None:
        S = S or int(getattr(inner, "num_max_tokens_per_rank", 0) or 0) * W
    return explain_selection(inner, num_global_tokens=S or None, site=site,
                             routing=routing, top_k=top_k, sampled=routing is not None,
                             scale=scale, last_selection=last)
