"""Periodic batched selection engine unified with the flat-table C++ selector.

Design:
  * Samples the routing once every ``RECOMPUTE_N`` sampled steps. Only steps above the
    decode threshold count, so decode steps in between neither consume the sampling
    slot nor discard a sample that has not been used yet.
  * A sample stays in use until the next one. Every step is evaluated for its own
    global token count: the sampled per-expert rows are scaled to it and the result is
    cached per token bin, so repeated step sizes cost one dictionary lookup. Between
    samples there is zero feature extraction, zero collective and zero D2H copy.
  * On extract/recompute steps (default ``lag >= 1``):
      - When called via ``weave_mega_moe`` (``defer_sample=True``), ``select()``
        performs zero pre-kernel GPU ops; ``record_sample()`` runs
        ``extract_routing_vec`` right after MegaMoE (race-free on ``topk_idx``),
        and after the last site of a steady-state extract step offloads the ONE
        batched ``all_reduce`` + non-blocking D2H copy for ALL sites onto a
        dedicated CUDA side stream (zero main-stream critical-path bubble).
      - When called directly without ``record_sample`` (``defer_sample=False``),
        extracts synchronously during ``select()`` and batches the single
        ``all_reduce`` + async D2H on the first site of the recompute step.
  * Evaluation runs directly through the single compact ``CoeffTable`` C++
    selector (``costmodel.select_table_vec`` -> ``_C.select_variant_from_vec``
    when compiled, or the bit-identical flat-table Python fallback), with zero
    per-step ``env`` / CTA-0 path resolution.
  * ``lag == 0`` (``WEAVE_COSTMODEL_LAG=0`` / ``WEAVE_COSTMODEL_SYNC=1``) extracts and
    all-reduces synchronously **once per call site** (``flush_slice``), so every rank
    must register the same set of sites on a buffer or the collective counts diverge
    and NCCL hangs. The batched ``lag >= 1`` path flushes once per step over the whole
    (rank-independent) allocation, so rank-local site *counts* cannot desynchronise the
    collective. The allocation grows only from window-request lanes reduced by that SAME
    collective, never from the local site count: one rank crossing a power-of-two band
    boundary alone (16 sites vs 17) would otherwise reduce a different element count and
    hang. A site whose slot is not in the window yet keeps its compiled default for one
    recompute cycle. Slot *identity* is a separate invariant: slot ``i`` must hold the same
    site on every rank or the SUM mixes two layers' routings. Each extract stages a
    per-site identity tag into lanes reduced by the same collective, and each flush also
    reduces a per-slot "found mixed" flag (any rank whose own tag fails to validate a slot
    flags it). The buffer-wide verdict reads ONLY that reduced flag, so it is identical on
    every rank even when the ranks own different site sets; a sample whose buffer is
    flagged is discarded (compiled defaults + one warning) instead of silently steering on
    another layer's features or forking the collective kernel across ranks.
  * Decode (globally consistent ``num_global_tokens <= DECODE_GLOBAL_TOKENS``)
    uses a cached deterministic fixed config with zero extraction, zero
    collective, and zero pipeline allocation.
  * On SM100 dynamic-``BLOCK_M`` profiles (no explicit ``env == {}`` default
    variant), applies the fit-error regret guard against the host heuristic's
    ``BLOCK_M`` so within-error predictions do not override compiled defaults.
"""
from __future__ import annotations

import math
import warnings
import weakref
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from . import costmodel, measured
from .features import BatchedFeaturePipeline

RECOMPUTE_N = 16
# Initial batched-feature window, in call-site slots. Rank-independent by construction:
# every rank starts here and grows only from the reduced request lanes, never from its
# own site count (which would desynchronise the collective's element count).
# The floor is load-bearing for SYMMETRY, not just sizing: a site outside the window is
# not staged, so its rank does not advance ``sampled`` and stops flushing on the same
# steps as a rank whose sites all fit. Starting at 1 slot was measured to desynchronise
# the collective (ranks reducing [16,30,30] vs [16,16,16], one rank never flushing).
INITIAL_FEATURE_SLOTS = 16
# Steps to wait after an extract before reading its host copy. The read blocks until the GPU
# reaches the extract point, so reading at lag 1 drains the whole launch queue and leaves the
# GPU starved while the CPU rebuilds run-ahead; a few steps of lag leave work queued instead.
CONSUME_LAG = 4
DECODE_GLOBAL_TOKENS = 128
NOISE_MARGIN = 0.01
_BUCKET_EDGES = (8.5, 16.5, 32.5, 64.5, 96.5)
_NVFP4_DEFAULT_BM = (16, 32, 64, 96, 128, 192)
_CPP_BLOCK_M_WARNED = False
_HINT_WARNED = False
_SLOT_WARNED = False
_SLOT_MIXED_WARNING = (
    "weave_moe: the batched routing collective found a call-site slot that holds different "
    "sites on different ranks, so its summed features describe neither layer. Selection for "
    "every site of this buffer stays on compiled defaults until the mapping agrees again. "
    "Every rank must register the same site keys in the same order on a shared symmetric "
    "buffer (site=layer.layer_id does this); a one-off select() under an extra site key on a "
    "single rank, or a rank-dependent call order, shifts the slots. The element counts stay "
    "rank-independent, but if the ranks disagreed on this verdict they would serve different "
    "collective-kernel variants for the same site and hang or compute wrong results; refusing "
    "buffer-wide on every rank is what prevents that.")
_MISSING_HINT_WARNING = (
    "weave_mega_moe is running multi-rank cost-model selection without num_global_tokens, "
    "and this rank's token count changed by more than 20% since the routing sample was taken. "
    "Selection keeps the sample's token count until the next extract, so it can lag up to "
    f"{RECOMPUTE_N} steps. Pass num_global_tokens (the globally consistent token count across "
    "ranks) to rescale the sample every step, or tokens_uniform=True when every rank provably "
    "has the same local token count. The local count is never substituted for the global one: "
    "that would make ranks select different variants.")

# (config, source, variant, predicted_us, features_age, sample_step); config None -> compiled_default.
Result = Tuple[Any, str, Optional[str], Optional[float], Optional[int], Optional[int]]
_V2_LAUNCH_CFG: Optional[Any] = None
_CPP_BM_CACHE: Dict[Tuple[Any, ...], int] = {}


def _token_bucket(global_tokens: float, num_experts: int, num_topk: int) -> int:
    expected = float(global_tokens) * num_topk / max(1, num_experts)
    for i, edge in enumerate(_BUCKET_EDGES):
        if expected <= edge:
            return i
    return len(_BUCKET_EDGES)


def _cpp_default_block_m(mma: str, kb: str, E: int, K: int, W: int,
                         global_tokens: float, cap: int) -> Optional[int]:
    """Ask the host heuristic for its own BLOCK_M instead of mirroring it in Python.

    Used for the v2 inference base, whose ladder differs from the v1 one mirrored in
    ``_host_default_guard``. ``_C.get_block_m_for_mega_moe`` dispatches on
    ``WEAVE_KERNEL_BASE``, so this is the same code path the launch will take.
    Returns None when the extension is unavailable (CPU-only runs).
    """
    global _V2_LAUNCH_CFG
    if kb != "v2" or cap <= 0:
        return None
    try:
        from .. import _C
        from .config import WeaveConfig, to_cpp_config
        from .precision import SYMM_BUFFER_MMA_TYPES
        fn = getattr(_C, "get_block_m_for_mega_moe", None)
        if fn is None:
            return None
        nt = max(0, int(global_tokens) // max(1, W))
        ck = (id(fn), mma, kb, E, K, W, nt, cap)
        hit = _CPP_BM_CACHE.get(ck)
        if hit is not None:
            return hit
        if _V2_LAUNCH_CFG is None:
            _V2_LAUNCH_CFG = WeaveConfig.from_env({"WEAVE_KERNEL_BASE": "v2"}, allow_extra=True)
        cpp_cfg = to_cpp_config(_V2_LAUNCH_CFG)
        if cpp_cfg is None:
            return None
        # The binding takes the C++ mma spelling ("bf16xbf16"), not the public one ("bf16").
        val = int(fn(W, E, cap, nt, K, SYMM_BUFFER_MMA_TYPES.get(mma, mma), cpp_cfg))
        if len(_CPP_BM_CACHE) < 4096:
            _CPP_BM_CACHE[ck] = val
        return val
    except (ImportError, AttributeError):
        return None
    except Exception as exc:
        global _CPP_BLOCK_M_WARNED
        if not _CPP_BLOCK_M_WARNED:
            _CPP_BLOCK_M_WARNED = True
            warnings.warn(
                f"Weave could not query the v2 host BLOCK_M heuristic ({type(exc).__name__}: {exc}); "
                "the regret guard falls back to the v1 ladder, which can pick a different BLOCK_M. "
                "Rebuild the CUDA extension if this persists.", RuntimeWarning, stacklevel=2)
        return None


def _host_default_guard(loaded, global_tokens: float, E: int, K: int, W: int,
                        cap: int = 0) -> Tuple[Optional[int], Optional[float]]:
    """Return ``(default_block_m, min_gain)`` regret-guard target for SM100 dynamic-BM profiles.

    * Hopper (``h_split``) and CDNA3 (``auto``) include an explicit compiled-default variant
      (``default_idx >= 0``) directly in the profile -> ``(None, None)``.
    * SM100 ``fp4xfp4`` uses the full summed fit-rms error-clearing guard (``min_gain=None``),
      preventing out-of-distribution tail-block mis-selections while keeping 6/6 paper PASS.
    * SM100 ``fp8xfp4`` / ``bf16`` use a 1% noise-floor guard (``min_gain=0.01``) over the
      exact ``mega_moe.hpp`` host heuristic ``BLOCK_M``, avoiding no-op overrides while
      preserving genuine extended-knob speedups (measured on ``results/costmodel/``: 13/14 PASS
      vs 9/14 PASS with full rms_sum).
    """
    if loaded.coeff_table.default_idx >= 0:
        return None, None
    mma = str(loaded.profile.model.get("mma_type", "")).strip().lower()
    expected = float(global_tokens) * K / max(1, E)
    if mma == "fp4xfp4":
        return _NVFP4_DEFAULT_BM[_token_bucket(global_tokens, E, K)], None
    if mma in ("fp8xfp4", "bf16", "bf16xbf16"):
        kb = str(loaded.profile.model.get("kernel_base", "v1"))
        queried = _cpp_default_block_m(mma, kb, E, K, W, global_tokens, cap)
        if queried is not None:
            return queried, NOISE_MARGIN
        # Mirror csrc/jit_kernels/heuristics/mega_moe.hpp:150-211 (d3_opt == false).
        # This is the v1 ladder; it is only reached for v1 profiles, or on CPU-only
        # runs where the v2 heuristic cannot be queried.
        covered = expected + math.sqrt(max(0.0, expected))
        epr = E // max(1, W)
        is_fp8 = mma == "fp8xfp4"
        if expected <= 8.5:
            return 16, NOISE_MARGIN
        if expected <= 16.5:
            return 32, NOISE_MARGIN
        if expected <= 32.5:
            return (32 if (covered <= 32.0 and epr > 64) else 64), NOISE_MARGIN
        if expected <= 64.5:
            return (80 if (covered <= 80.0 and is_fp8) else 96), NOISE_MARGIN
        if expected <= 96.5:
            if is_fp8 and (covered <= 80.0 or (covered <= 96.0 and epr <= 64)):
                return 80, NOISE_MARGIN
            return 128, NOISE_MARGIN
        num_blocks = int(math.ceil(covered / 240.0))
        if num_blocks == 1 and covered > 192.0 and epr < 14:
            num_blocks = 2
        for cand in (64, 80, 96, 128, 192, 240):
            if num_blocks * cand >= covered:
                return cand, NOISE_MARGIN
        return 240, NOISE_MARGIN
    return None, None


def _decode_src(loaded) -> str:
    """Source label of a decode-path decision, matching the prefill path's vocabulary.

    GOAL_SCHB: when the hardware model makes the decode decision the source is "hwmodel",
    exactly as in prefill -- the zero-environment default must be traceable to the physical
    cost model, not hidden behind a path-shaped label.  A per-model costmodel plan keeps the
    historical "decode_fixed" label.
    """
    return "hwmodel" if getattr(loaded, "hwmodel", None) is not None else "decode_fixed"


def _select_vec(loaded, vec, E: int, W: int, global_tokens: float, cap: int = 0,
                scale: float = 1.0) -> Tuple[int, float, str]:
    """Dispatch one selection: per-model costmodel coeff table, or the hardware model.

    Both return ``(variant_index, predicted_us, variant_name)`` and the chosen WeaveConfig
    launches through the same C++ entry.  ``Selection.source`` distinguishes the two paths.
    """
    hwm = getattr(loaded, "hwmodel", None)
    if hwm is not None:
        from . import hwmodel as _hm
        table = hwm.get("table")
        if table is None:
            table = _hm.pack_hw_table(hwm["hp"], hwm["hw"], hwm["variants"], hwm["dims"])
            hwm["table"] = table
        # With no explicit empty-env default (SM100 dynamic BLOCK_M), the residual guard
        # references the host heuristic's own BLOCK_M, exactly like the costmodel path.
        def_bm = None
        if table.default_idx < 0:
            m = loaded.profile.model
            K = int(m.get("K", 1))
            def_bm = _cpp_default_block_m(str(m.get("mma_type", "")).strip().lower(),
                                          str(m.get("kernel_base", "v1")), E, K, W,
                                          global_tokens, cap)
        idx, pred, _ = _hm.select_hw_table_vec(table, vec, E, W, default_block_m=def_bm,
                                               guard_residual=hwm["guard_residual"], scale=scale)
        return idx, pred, table.names[idx]
    K = int(loaded.profile.model.get("K", 1))
    def_bm, min_gain = _host_default_guard(loaded, global_tokens, E, K, W, cap)
    idx, pred, _ = costmodel.select_table_vec(
        loaded.coeff_table, vec, E, W, default_block_m=def_bm, min_gain=min_gain, scale=scale)
    return idx, pred, loaded.coeff_table.names[idx]


def _token_bin(tokens: float) -> int:
    """Quarter-octave bin of the global token count (steps within about 19% share a decision)."""
    return int(round(4.0 * math.log2(max(1.0, float(tokens)))))


def _scaled_vec(vec: List[int], ratio: float) -> Any:
    """Scale a sampled routing vector to another token count (deterministic on every rank)."""
    vals = [int(v * ratio + 0.5) for v in vec]
    try:
        import torch
        return torch.tensor(vals, dtype=torch.int32)  # enables the compiled selector
    except (ImportError, AttributeError):
        return vals


def _scale_hist(hist: List[int], target: int, E: int) -> List[int]:
    """Scale an expert histogram to ``target`` total rows by largest-remainder rounding.

    Preserves the sampled hot-expert shape and the expected active-expert count: at small
    token counts the remainder is spread over the hottest experts instead of rounding every
    per-expert count to zero (which would degenerate to an empty routing).  Deterministic.
    """
    total = sum(hist)
    if total <= 0 or target <= 0:
        return [0] * E
    raw = [h * target / total for h in hist]
    out = [int(math.floor(r)) for r in raw]
    rem = target - sum(out)
    if rem > 0:
        order = sorted(range(E), key=lambda e: (raw[e] - out[e], hist[e]), reverse=True)
        for e in order[:rem]:
            out[e] += 1
    return out


def _slice_global_rows(cpu_slice: Any, num_experts: int) -> int:
    if hasattr(cpu_slice, "sum") and hasattr(cpu_slice, "scatter_add_"):
        return int(cpu_slice[:num_experts].sum().item())
    vals = cpu_slice.tolist() if hasattr(cpu_slice, "tolist") else list(cpu_slice)
    return int(sum(vals[:num_experts]))


def _canonical_site_key(site: Any) -> bytes:
    """Stable, process-independent serialization of a call-site key.

    ``hash()`` is salted per process for str/bytes, so it cannot identify a site across
    ranks. Keys that compare equal in a dict (``True``/``1``) must serialize alike.
    Objects without a value identity fall back to their type name: two instances then
    share a tag, which the slot check cannot distinguish -- documented, not guessed at.
    """
    if site is None:
        return b"N"
    if isinstance(site, int):
        return b"I" + str(int(site)).encode("ascii")
    if isinstance(site, float):
        return b"F" + repr(site).encode("ascii")
    if isinstance(site, str):
        return b"S" + site.encode("utf-8", "surrogatepass")
    if isinstance(site, bytes):
        return b"Y" + site
    if isinstance(site, (tuple, list)):
        # length-prefixed so ("a,b",) and ("a", "b") cannot serialize alike
        return b"T" + b"".join(
            str(len(x)).encode("ascii") + b":" + x
            for x in (_canonical_site_key(v) for v in site))
    return b"U" + (type(site).__module__ + "." + type(site).__qualname__).encode("utf-8")


def _site_tag(site: Any, world: int) -> List[int]:
    """Two int32 identity lanes for one site, identical on every rank.

    Both lanes lie in ``[2**bits, 2**(bits+1))`` with ``bits = 30 - world.bit_length()``,
    so ``world * lane`` never overflows int32 and a slot holding two DIFFERENT sites can
    only pass the multiple-of-my-tag check if the coincidence holds in both lanes at once.
    """
    import hashlib
    from .features import tag_range
    base, _hi = tag_range(world)
    bits, mask = base.bit_length() - 1, base - 1
    h = int.from_bytes(hashlib.sha256(_canonical_site_key(site)).digest()[:8], "big")
    return [base + (h & mask), base + ((h >> bits) & mask)]


@dataclass
class _Site:
    idx: int = -1
    tag: Any = None    # identity lanes staged into the batched collective's tag region
    sampled: int = -1  # step of this site's latest extracted sample
    used: int = -1     # step of the sample held in ``vec``
    vec: Any = None    # private CPU tensor (or list in torch-free tests)
    vec_tokens: float = 0.0
    vec_bin: int = -999999
    sampled_local_tokens: int = -1  # this rank's token count when the sample was extracted
    last_tokens: float = -1.0
    last_res: Optional[Result] = None
    by_bin: Dict[int, Result] = field(default_factory=dict)
    decode: Dict[int, Result] = field(default_factory=dict)


def _new_pipeline(sym_buffer, lag: int) -> BatchedFeaturePipeline:
    """``lag=0`` reduces one ``vec_len`` slice per site, a count that does not depend on
    capacity, so it keeps immediate local growth. The batched ``lag>=1`` window covers the
    whole allocation and must stay rank-identical, so it grows only from the reduced
    request (see ``BatchedFeaturePipeline``)."""
    return BatchedFeaturePipeline(sym_buffer, capacity=INITIAL_FEATURE_SLOTS,
                                  auto_grow=(lag <= 0))


@dataclass
class _Buf:
    sites: Dict[Any, _Site] = field(default_factory=dict)
    lag: int = 1
    seen: set = field(default_factory=set)  # sites called since the last forward boundary
    world: int = 0
    # Shape and capacity are fixed when the buffer is allocated; every layer of
    # every step reads them, so resolve them once instead of per call.
    experts: int = -1
    topk: int = -1
    cap: int = -1
    step: int = -1      # forward steps above the decode threshold
    forwards: int = 0   # all forward steps
    calls: int = 0
    pipeline: Optional[BatchedFeaturePipeline] = None
    known_sites: int = 0
    pending_step: int = -1
    extracted_step: int = -1
    extracted_in_step: int = 0
    flushed_for_step: int = -1
    step_pending: bool = False
    pending_sites: Dict[Any, int] = field(default_factory=dict)
    slot_gen: int = -1   # pipeline flush generation the cached purity verdict belongs to
    slots_pure: bool = True


class PeriodicEngine:
    """Per-process periodic batched selector engine (weak-keyed by buffer, GC-safe)."""

    def __init__(self):
        self._bufs: "weakref.WeakKeyDictionary[Any, _Buf]" = weakref.WeakKeyDictionary()

    def clear(self) -> None:
        self._bufs.clear()

    def _buf(self, sym_buffer) -> _Buf:
        b = self._bufs.get(sym_buffer)
        if b is None:
            b = _Buf()
            self._bufs[sym_buffer] = b
        return b

    def wait_if_side_inflight(self, sym_buffer) -> None:
        """Guard persistent MegaMoE launches against overlapping a side-stream collective."""
        b = self._bufs.get(sym_buffer)
        if b is not None and b.pipeline is not None:
            b.pipeline.wait_if_side_inflight()

    def _slots_pure(self, b: _Buf, *, ready: bool = False) -> bool:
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
            b.slot_gen = pipe._gen
            b.slots_pure = not pipe.window_impure_flagged()
            if not b.slots_pure:
                global _SLOT_WARNED
                if not _SLOT_WARNED:
                    _SLOT_WARNED = True
                    warnings.warn(_SLOT_MIXED_WARNING, RuntimeWarning, stacklevel=4)
        return b.slots_pure

    def _drop_sample(self, st: _Site) -> None:
        """Forget a sample whose slot mixes two sites: it describes neither layer."""
        st.vec = None
        st.by_bin.clear()
        st.last_tokens = -1.0
        st.last_res = None

    def _synthetic(self, loaded, global_tokens: int, E: int, K: int, W: int,
                   cap: int = 0, sample_vec: Any = None, sample_tokens: float = 0.0) -> Result:
        """Deterministic decode-config selection (CPU only, zero collective).

        When a prior routing sample exists, reuse its expert heat scaled to this decode token
        count (preserving the hot-expert shape and the expected active-expert count, rather
        than rounding small per-expert counts to zero).  Only fall back to balanced synthetic
        routing when never sampled.  Identical on every rank: ``global_tokens`` and the
        all-reduced sample are globally consistent.
        """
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
            hist = _scale_hist([int(x) for x in sv[:E]], max(0, int(global_tokens) * K), E)
            ratio = float(global_tokens) / float(sample_tokens)
            r_in = [int(sv[E + j] * ratio + 0.5) if len(sv) > E + j else 0 for j in range(W)]
            u_in = [int(sv[E + W + j] * ratio + 0.5) if len(sv) > E + W + j else 0
                    for j in range(W)]
        else:
            per_expert = max(0, int(global_tokens) * K // max(1, E))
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
            return (None, _decode_src(loaded), None, None, 0, None)
        idx, pred, name = _select_vec(loaded, vec, E, W, global_tokens, cap)
        return (loaded.variant_list[idx], _decode_src(loaded), name, pred, 0, None)

    def select(self, sym_buffer, site: Any, num_tokens: int,
               num_global_tokens: Optional[int], loaded, *,
               lag: int = 1, defer_sample: bool = False) -> Result:
        global _HINT_WARNED
        b = self._buf(sym_buffer)
        b.lag = int(lag)
        if b.experts < 0:
            b.experts = int(sym_buffer.num_experts)
            b.topk = int(sym_buffer.num_topk)
            b.cap = int(getattr(sym_buffer, "num_max_tokens_per_rank", 0) or 0)
        E, K, cap = b.experts, b.topk, b.cap
        W = b.world
        if W <= 0:
            W = b.world = int(sym_buffer.group.size())

        # Decode steps use a fixed config and do not advance ``step``. The count is globally
        # consistent, so every rank takes the same branch.
        is_decode = num_global_tokens is not None and num_global_tokens <= DECODE_GLOBAL_TOKENS

        # Step bookkeeping: a forward boundary is the first repeated site call (or the
        # very first call). Pinning the boundary to one fixed site froze the counter when
        # that site was never called again -- a one-off select(site=0) followed by
        # weave_mega_moe(site=None) made every call an extract step, so the default entry
        # extracted per call and never consumed a sample.
        if b.forwards == 0 or site in b.seen:
            if b.calls > 0:
                b.known_sites = len(b.sites)
            b.calls = 0
            b.forwards += 1
            b.step_pending = True
            b.seen = set()
        b.seen.add(site)
        # Advance on the first non-decode call of the forward, not on the first call.
        # A buffer whose first-registered site is always decode-sized would otherwise
        # never advance ``step``, so its prefill sites would never sample and would run
        # compiled_default forever. Decode-only forwards still do not advance.
        if b.step_pending and not is_decode:
            b.step += 1
            b.step_pending = False
        b.calls += 1
        step = b.step

        st = b.sites.get(site)
        if st is None:
            st = _Site(idx=len(b.sites), tag=_site_tag(site, W))
            b.sites[site] = st
            if b.forwards > 1:
                # Site first seen after the first forward: re-count the sites at the next step.
                b.known_sites = 0

        if is_decode:
            if b.pipeline is not None:
                b.pipeline.wait_if_side_inflight()
            bucket = _token_bucket(num_global_tokens, E, K)
            if measured.active(loaded):
                # The measured no-sample policy is per token level: split the coarse
                # decode bucket by quarter-octave so e.g. S=16 and S=128 do not share
                # one cached decision. Formula-only shapes keep the coarse bucket.
                bucket = (bucket, _token_bin(num_global_tokens))
            res = st.decode.get(bucket)
            if res is None:
                # Prefer the latest sampled expert heat scaled to this decode token count;
                # fall back to balanced synthetic routing only when never sampled.
                res = self._synthetic(loaded, num_global_tokens, E, K, W, cap,
                                      sample_vec=st.vec, sample_tokens=st.vec_tokens)
                st.decode[bucket] = res
            return res

        if lag <= 0:
            is_extract = (step % RECOMPUTE_N == 0 or b.extracted_step < 0 or b.extracted_step == step)
            is_recompute = is_extract
            age = 0
            if is_extract:
                if b.pipeline is None:
                    b.pipeline = _new_pipeline(sym_buffer, lag)
                b.pipeline.extract(st.idx, sym_buffer, num_tokens, tag=st.tag)
                b.extracted_step = st.sampled = step
                st.sampled_local_tokens = int(num_tokens)
        else:
            is_extract = (step == 0 or step % RECOMPUTE_N == 0
                          or b.extracted_step < 0 or b.pending_step == step)
            is_recompute = (not is_extract and st.used != st.sampled
                            and (st.used < 0 or step - st.sampled >= CONSUME_LAG))
            age = RECOMPUTE_N
            if is_extract:
                if b.pending_step != step:
                    b.pending_step = step
                    b.extracted_in_step = 0
                if defer_sample:
                    # Zero pre-kernel GPU ops: extract + side-stream all_reduce run post-kernel.
                    if b.pipeline is not None:
                        b.pipeline.wait_if_side_inflight()
                    b.pending_sites[site] = step
                else:
                    if b.pipeline is None:
                        b.pipeline = _new_pipeline(sym_buffer, lag)
                    staged = b.pipeline.extract(st.idx, sym_buffer, num_tokens, tag=st.tag)
                    b.extracted_step = step
                    if staged:
                        st.sampled = step
                        st.sampled_local_tokens = int(num_tokens)
                    b.extracted_in_step += 1

        cpu_vec = None
        if is_recompute:
            if b.pipeline is None:
                b.pipeline = _new_pipeline(sym_buffer, lag)
            if lag <= 0:
                b.pipeline.flush_slice(st.idx, sym_buffer.group)
            elif b.flushed_for_step != b.extracted_step:
                if defer_sample:
                    b.pipeline.flush_async(sym_buffer.group)
                else:
                    b.pipeline.flush(sym_buffer.group)
                b.flushed_for_step = b.extracted_step
            cpu_vec = b.pipeline.cpu_slice(st.idx)
            # cpu_slice waited for this generation's D2H, so the lanes are readable without
            # another host block -- the only point where the verdict may be recomputed.
            if not self._slots_pure(b, ready=True):
                self._drop_sample(st)
                cpu_vec = None
            else:
                st.vec_tokens = _slice_global_rows(cpu_vec, E) / max(1, K)
                st.vec_bin = _token_bin(st.vec_tokens) if st.vec_tokens > 0 else -999999
                # The host buffer is overwritten by the next sample, so keep a private copy.
                if hasattr(cpu_vec, "clone") and hasattr(cpu_vec, "scatter_add_"):
                    st.vec = cpu_vec.clone()
                else:
                    st.vec = [int(v) for v in (cpu_vec.tolist() if hasattr(cpu_vec, "tolist") else cpu_vec)]
                st.by_bin.clear()
                st.last_tokens = -1.0
                st.last_res = None
                st.used = st.sampled
        elif b.pipeline is not None and b.pipeline._side_inflight:
            b.pipeline.wait_if_side_inflight()
        # A sample consumed while the slots were pure must not outlive the mapping: another
        # rank registering a site later can turn a pure slot into a mixed one, and this rank
        # would keep serving a variant that rank refused. The verdict is refreshed at the
        # consume step above (rank-identical, already waited for); a quiet step only reads
        # the cache, so it costs one integer compare and never waits on the GPU.
        if st.vec is not None and not self._slots_pure(b):
            self._drop_sample(st)
            cpu_vec = None
        if (not _HINT_WARNED and num_global_tokens is None and W > 1
                and st.vec is not None and st.sampled_local_tokens > 0
                and abs(int(num_tokens) - st.sampled_local_tokens) > 0.2 * st.sampled_local_tokens):
            _HINT_WARNED = True
            warnings.warn(_MISSING_HINT_WARNING, RuntimeWarning, stacklevel=3)
        return self._evaluate(st, loaded, num_global_tokens, E, K, W, age, cpu_vec, cap)

    def _evaluate(self, st: _Site, loaded, num_global_tokens: Optional[int],
                  E: int, K: int, W: int, age: int, live_vec: Any = None,
                  cap: int = 0) -> Result:
        """Pick the variant for this step's token count from the site's current sample.

        ``live_vec`` is the sample still in the host buffer; it spares a copy when no scaling is needed.
        """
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
        key = _token_bin(tokens)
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
                idx, pred, name = _select_vec(loaded, vec, E, W, tokens, cap, scale=scale)
                src = "hwmodel" if getattr(loaded, "hwmodel", None) is not None else "costmodel"
                res = (loaded.variant_list[idx], src, name,
                       pred, age, st.used if st.used >= 0 else None)
            st.by_bin[key] = res
        st.last_tokens = req_tokens
        st.last_res = res
        return res

    def record_sample(self, sym_buffer, site: Any, num_tokens: int) -> None:
        """Complete deferred post-kernel extract; on the last site of a steady-state
        extract step, fire ONE batched ``all_reduce`` + async D2H on the side stream."""
        b = self._bufs.get(sym_buffer)
        if b is None or not b.pending_sites:
            return
        rec_step = b.pending_sites.pop(site, None)
        if rec_step is None:
            return
        st = b.sites.get(site)
        if st is None or b.flushed_for_step == rec_step:
            return  # a site first seen after this step's reduce waits for the next sample
        if b.pipeline is None:
            b.pipeline = _new_pipeline(sym_buffer, b.lag)
        staged = b.pipeline.extract(st.idx, sym_buffer, num_tokens, tag=st.tag)
        b.extracted_step = rec_step
        if staged:
            st.sampled = rec_step
            st.sampled_local_tokens = int(num_tokens)
        b.extracted_in_step += 1
        if (b.known_sites > 0 and b.extracted_in_step == b.known_sites
                and b.flushed_for_step != rec_step):
            b.pipeline.flush_async(sym_buffer.group)
            b.flushed_for_step = rec_step
