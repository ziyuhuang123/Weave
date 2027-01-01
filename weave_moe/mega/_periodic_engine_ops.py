"""Heavy per-step selection helpers bound onto ``PeriodicEngine``."""
from __future__ import annotations

import sys
import warnings
from typing import Any, Optional

from ._periodic_helpers import Result, _Buf, _Site


def _module_for(engine):
    return sys.modules[type(engine).__module__]


def slots_pure(self, b: _Buf, *, ready: bool = False) -> bool:
    """Buffer-wide slot-identity verdict, cached per flush generation.

    The verdict must be rank-identical even when the ranks register asymmetric site
    sets. Checking only the slots THIS rank owns is not enough: a rank with fewer
    sites would never inspect a slot another rank mixed, keep its cost-model variant
    for the shared sites, and fork the collective kernel against the ranks that
    refused (a hang or wrong results, not merely wrong features). Each flush therefore
    reduces a per-slot "found mixed" flag (``_stage_impure_flags``): any rank whose own
    tag fails to validate a slot flags it, and the verdict reads ONLY the reduced flag
    (``window_impure_flagged``), which is the SAME on every rank. The refusal thus
    propagates to ranks that own no site in that slot -- even when the mixed sum
    coincidentally looks like a clean multiple of a valid tag -- and no rank ever
    refuses a flush before the others do. The exact per-tag check still runs, but at
    staging time (to build the flag), not as a local gate on the verdict. The reduced
    lanes only change on a flush, so quiet steps pay nothing. Slots outside the current
    window are not staged anywhere; their own site already falls back to a compiled
    default for lack of a sample.

    Detection is one flush behind: the flag staged at flush k is computed from the
    identity reduced at flush k-1, so a slot first mixed at k is refused at the consume
    step of k+1. Throughout that generation every rank reads the same (zero) flag, so
    the verdict is still rank-identical -- latency, not divergence.

    ``ready`` must only be passed where the caller has already waited for this
    generation's D2H (``cpu_slice``). Reading the lanes any earlier host-blocks at
    lag 1, which is exactly what ``CONSUME_LAG`` exists to avoid: the wait ends with
    nothing queued beyond the sync point, so the GPU drains and idles while the host
    rebuilds run-ahead. Measured on the host with an event that models a GPU behind
    the host: 6.25 blocks/100 steps in both versions, but every block at lag 1 here
    against lag 4 upstream -- a constant per-call GPU bubble, not extra Python work.
    Evaluating only at the consume step also keeps the verdict's step rank-identical;
    deciding it as soon as ``event.query()`` happens to pass would let a faster rank
    refuse a sample steps before a slower one and diverge on a collective kernel.
    """
    pipe = b.pipeline
    if pipe is None:
        return True
    if ready and b.slot_gen != pipe._gen:
        module = _module_for(self)
        b.slot_gen = pipe._gen
        b.slots_pure = not pipe.window_impure_flagged()
        if not b.slots_pure and not module._SLOT_WARNED:
            module._SLOT_WARNED = True
            warnings.warn(module._SLOT_MIXED_WARNING, RuntimeWarning, stacklevel=4)
    return b.slots_pure


def drop_sample(self, st: _Site) -> None:
    """Forget a sample whose slot mixes two sites: it describes neither layer."""
    st.vec = None
    st.frozen_vec = None
    st.vec_tokens = 0.0
    st.vec_bin = -999999
    st.vec_plan = None
    st.vec_table = None
    st.vec_guard = None
    st.vec_mv = None
    st.vec_mv_src = None
    st.snapshot_payload = (None, 0.0, -999999)
    st.by_bin.clear()
    st.by_bin_ver += 1
    st.last_tokens = -1.0
    st.last_res = None


def synthetic(self, loaded, global_tokens: int, E: int, K: int, W: int,
              cap: int = 0, sample_vec: Any = None, sample_tokens: float = 0.0) -> Result:
    """Deterministic decode-config selection (CPU only, zero collective).

    When a prior routing sample exists, reuse its expert heat scaled to this decode token
    count (preserving the hot-expert shape and the expected active-expert count, rather
    than rounding small per-expert counts to zero).  Only fall back to balanced synthetic
    routing when never sampled.  Identical on every rank: ``global_tokens`` and the
    all-reduced sample are globally consistent.
    """
    module = _module_for(self)
    measured = module.measured
    sv = None
    if sample_vec is not None and sample_tokens and sample_tokens > 0:
        cand = sample_vec.tolist() if hasattr(sample_vec, "tolist") else list(sample_vec)
        if len(cand) >= E and sum(int(x) for x in cand[:E]) > 0:
            sv = cand
    # With no prior sample a measured table reads no routing vector at all, so decide
    # before building the E-length synthetic histogram this path would never look at.
    if sv is None and int(global_tokens) > 0 and measured.active(loaded):
        m = measured.no_sample(loaded, global_tokens, E, W)
        if m is not None:
            cfg, name, pred = measured.unwrap(m)
            return (cfg, "measured_decode" if cfg is not None else "measured_default",
                    name, pred, 0, None)
    if sv is not None:
        hist = module._scale_hist([int(x) for x in sv[:E]], max(0, int(global_tokens) * K), E)
        ratio = float(global_tokens) / float(sample_tokens)
        r_in = [int(sv[E + j] * ratio + 0.5) if len(sv) > E + j else 0 for j in range(W)]
        u_in = [int(sv[E + W + j] * ratio + 0.5) if len(sv) > E + W + j else 0
                for j in range(W)]
    else:
        total_rows = max(0, int(global_tokens) * K)
        per_expert = total_rows // max(1, E)
        hwm = getattr(loaded, "hwmodel", None)
        # For physical hwmodel whose compiled default is NOT itself shape-adaptive
        # (e.g. Hopper's fixed-BM h_split, unlike Blackwell hostbm or CDNA3 Tiered5),
        # cold sparse decode (0 < S*K < E) evaluates the exact S*K-conserving sparse
        # uniform-expectation vector with hypergeometric u_in instead of falling back
        # to a bloated fixed-BM default.
        if (per_expert == 0 and total_rows > 0 and hwm is not None
                and not module._hwmodel_has_adaptive_default(loaded)):
            hist, r_in, u_in = module._sparse_uniform_vec(int(global_tokens), E, K, W)
        else:
            hist = [per_expert] * E
            rows_local = max(0, int(global_tokens) // max(1, W)) * K
            lane = rows_local * (W - 1) // max(1, W)
            r_in = [lane] * W
            u_in = [lane] * W
    had_sample = sv is not None
    vec = hist + r_in + u_in
    # Measured tables come first: they are raw kernel timings at this token level, not a
    # fitted ranking, so the zero-row extrapolation guard below does not apply to them.
    # A zero-row *sample* still lands on the compiled default through measured.select,
    # which returns DEFAULT when the summed routing vector carries no rows at all.
    if measured.active(loaded):
        m = (measured.select(loaded, vec, E, W, global_tokens, cap) if had_sample
             else measured.no_sample(loaded, global_tokens, E, W))
        if m is not None:
            cfg, name, pred = measured.unwrap(m)
            return (cfg, "measured_decode" if cfg is not None else "measured_default",
                    name, pred, 0, None)
    if not any(hist):
        # Zero rows per expert (global_tokens * K < E): the synthetic vector carries no
        # routing signal, so a fitted ranking here is pure extrapolation outside the
        # calibration domain. Measured on B300 EP4 with the paper's S=16 routes, 6 models
        # x 3 rounds: the fitted choice was up to 1.41x slower than the published
        # baseline, while the host heuristic's own config was never slower (geomean
        # 0.9838, max 1.0113, 0/6 over 2%). Keep the decode contract -- one fixed config,
        # zero collective -- but serve the compiled default instead of guessing.
        return (None, module._decode_src(loaded), None, None, 0, None)
    idx, pred, name = module._select_vec(loaded, vec, E, W, global_tokens, cap)
    return (loaded.variant_list[idx], module._decode_src(loaded), name, pred, 0, None)


def evaluate(self, st: _Site, loaded, num_global_tokens: Optional[int],
             E: int, K: int, W: int, age: int, live_vec: Any = None,
             cap: int = 0, fixed=None) -> Result:
    """Pick the variant for this step's token count from the site's current sample.

    ``live_vec`` is the sample still in the host buffer; it spares a copy when no scaling is needed.
    """
    module = _module_for(self)
    measured = module.measured
    if st.vec is None:
        if num_global_tokens is not None and measured.active(loaded):
            cfg, name, pred = measured.unwrap(
                measured.no_sample(loaded, num_global_tokens, E, W))
            return (cfg, "measured_nosample" if cfg is not None else "measured_default",
                    name, pred, age, None)
        return (None, "compiled_default", None, None, None, None)
    req_tokens = st.vec_tokens if num_global_tokens is None else float(num_global_tokens)
    if req_tokens == st.last_tokens and st.last_res is not None:
        return st.last_res
    tokens = req_tokens
    key = module._token_bin(tokens)
    res = st.by_bin.get(key)
    if res is None:
        same = st.vec_tokens <= 0 or key == st.vec_bin
        if same:
            tokens = st.vec_tokens
            vec = live_vec if live_vec is not None else st.vec
            scale = 1.0
        else:
            vec = st.vec
            scale = tokens / st.vec_tokens
        m = measured.select(loaded, vec, E, W, tokens, cap, scale=scale,
                            prev_name=st.last_res[2] if st.last_res else None)
        if m is not None:
            cfg, name, pred = measured.unwrap(m)
            res = (cfg, "measured" if cfg is not None else "measured_default", name,
                   pred, age, st.used if st.used >= 0 else None)
        else:
            picked = None
            if (fixed is not None and same and live_vec is not None
                    and not measured.active(loaded)):
                from . import _fixed_routing
                picked = _fixed_routing.select(fixed, st, loaded, tokens, cap)
            if picked is None:
                idx, pred, name = module._select_vec(loaded, vec, E, W, tokens, cap, scale=scale)
            else:
                idx, pred, name = picked
            hwm = getattr(loaded, "hwmodel", None)
            if hwm is not None and st.vec_plan is loaded:
                st.vec_table = hwm.get("table")
            src = "hwmodel" if hwm is not None else "costmodel"
            res = (loaded.variant_list[idx], src, name,
                   pred, age, st.used if st.used >= 0 else None)
        st.by_bin[key] = res
        st.by_bin_ver += 1
    st.last_tokens = req_tokens
    st.last_res = res
    return res
