"""Constants, routing helpers and per-buffer state for the periodic selection engine."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..costmodel import model as costmodel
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
# Steps to wait after an extract before reading its host copy. Must exceed typical
# CPU launch run-ahead (e.g. queue_depth=8) while staying < RECOMPUTE_N=16 so the
# async D2H event is already complete at the deterministic cross-rank commit step
# without blocking on event.synchronize().
CONSUME_LAG = 12
DECODE_GLOBAL_TOKENS = 128
NOISE_MARGIN = 0.01
_BUCKET_EDGES = (8.5, 16.5, 32.5, 64.5, 96.5)
_NVFP4_DEFAULT_BM = (16, 32, 64, 96, 128, 192)

# (config, source, variant, predicted_us, features_age, sample_step); config None -> compiled_default.
Result = Tuple[Any, str, Optional[str], Optional[float], Optional[int], Optional[int]]


def _token_bucket(global_tokens: float, num_experts: int, num_topk: int) -> int:
    expected = float(global_tokens) * num_topk / max(1, num_experts)
    for i, edge in enumerate(_BUCKET_EDGES):
        if expected <= edge:
            return i
    return len(_BUCKET_EDGES)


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
        from .periodic import _cpp_default_block_m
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


def _hwmodel_has_adaptive_default(loaded) -> bool:
    """Return True when the hwmodel's compiled default already adapts tile size to routing.

    * No empty-env default variant (e.g. Blackwell host heuristic BLOCK_M): the host
      already shrinks BLOCK_M dynamically at small token counts -> adaptive (True).
    * Explicit empty-env default with ``adaptive_plan=True`` (e.g. CDNA3 5-tier plan):
      the kernel adapts per expert -> adaptive (True).
    * Explicit empty-env default with ``adaptive_plan=False`` (e.g. Hopper fixed-BM
      ``h_split``): the compiled default runs a fixed tile regardless of sparsity -> False.
    """
    hwm = getattr(loaded, "hwmodel", None)
    if hwm is None:
        return True
    variants = hwm.get("variants") or ()
    empty_defaults = [v for v in variants if not getattr(v, "env", None)]
    if not empty_defaults:
        return True
    return any(bool(getattr(v, "adaptive_plan", False)) for v in empty_defaults)


def _sparse_uniform_vec(global_tokens: int, E: int, K: int, W: int
                        ) -> Tuple[List[int], List[int], List[int]]:
    """Expected routing vector under uniform routing when ``0 < global_tokens * K < E``.

    Conserves total rows ``S * K`` across ranks, sets each rank's active expert count to
    the exact binomial expectation ``epr * (1 - (1 - K/E)^S)``, and computes ``u_in`` via
    the exact hypergeometric rank-hit probability ``1 - C(E - epr, K) / C(E, K)``.
    Deterministic across all ranks with zero collective traffic.
    """
    S = max(0, int(global_tokens))
    W = max(1, int(W))
    E = max(1, int(E))
    K = max(0, int(K))
    total_rows = S * K
    p_exp_hit = 1.0 - (1.0 - min(1.0, float(K) / float(E))) ** S
    hist = [0] * E
    r_in = [0] * W
    u_in = [0] * W
    base_epr, extra_epr = divmod(E, W)
    base_rows, extra_rows = divmod(total_rows, W)
    s_rem = float(S) * float(W - 1) / float(W)
    offset = 0
    comb_total = math.comb(E, K) if K <= E else 0
    for r in range(W):
        epr = base_epr + (1 if r < extra_epr else 0)
        rows_r = base_rows + (1 if r < extra_rows else 0)
        if epr > 0 and rows_r > 0:
            n_act = min(epr, rows_r, max(1, int(round(epr * p_exp_hit))))
            q, rem = divmod(rows_r, n_act)
            for j in range(n_act):
                hist[offset + j] = q + (1 if j < rem else 0)
        offset += epr
        rin_r = int(round(s_rem * float(K) * float(epr) / float(E)))
        if comb_total > 0 and epr > 0 and K > 0:
            p_miss = (math.comb(E - epr, K) / comb_total) if (E - epr) >= K else 0.0
            uin_r = min(rin_r, int(round(s_rem * (1.0 - p_miss))))
        else:
            uin_r = rin_r
        r_in[r] = rin_r
        u_in[r] = uin_r
    return hist, r_in, u_in


def _select_vec(loaded, vec, E: int, W: int, global_tokens: float, cap: int = 0,
                scale: float = 1.0) -> Tuple[int, float, str]:
    """Dispatch one selection: per-model costmodel coeff table, or the hardware model.

    Both return ``(variant_index, predicted_us, variant_name)`` and the chosen WeaveConfig
    launches through the same C++ entry.  ``Selection.source`` distinguishes the two paths.
    """
    hwm = getattr(loaded, "hwmodel", None)
    if hwm is not None:
        from ..costmodel import model as _hm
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
            from .periodic import _cpp_default_block_m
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
    if hasattr(cpu_slice, "numpy") and hasattr(cpu_slice, "scatter_add_"):
        try:
            return int(sum(memoryview(cpu_slice.numpy())[:num_experts]))
        except Exception:
            pass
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


def _routing_vec_equal(cpu_vec: Any, st_vec: Any, pipe: Any = None,
                       idx: int = -1, st_mv: Any = None) -> bool:
    """Bit-for-bit equality check between an incoming host routing slice and ``st.vec``."""
    if pipe is not None and st_mv is not None and idx >= 0:
        host_view = getattr(pipe, "_host_view", None)
        mv = host_view() if callable(host_view) else None
        if mv is not None:
            vlen = int(pipe.vec_len)
            lo = idx * vlen
            if len(st_mv) == vlen and mv[lo:lo + vlen] == st_mv:
                return True
            return False
    if (hasattr(cpu_vec, "equal") and hasattr(st_vec, "equal")
            and type(cpu_vec) is type(st_vec)):
        return bool(cpu_vec.equal(st_vec))
    a = cpu_vec.tolist() if hasattr(cpu_vec, "tolist") else list(cpu_vec)
    b = st_vec.tolist() if hasattr(st_vec, "tolist") else list(st_vec)
    return a == b


@dataclass
class _Site:
    idx: int = -1
    tag: Any = None    # identity lanes staged into the batched collective's tag region
    sampled: int = -1  # step of this site's latest extracted sample
    used: int = -1     # step of the sample held in ``vec``
    vec: Any = None    # private CPU tensor (or list in torch-free tests)
    # Immutable copy for explain(), materialized lazily on read so hot consume steps
    # avoid CPU tensor->list->tuple conversion overhead.
    _frozen_vec: Optional[Tuple[int, ...]] = None
    vec_tokens: float = 0.0
    vec_bin: int = -999999
    vec_plan: Any = None
    vec_table: Any = None
    vec_guard: Optional[float] = None
    vec_mv: Any = None
    vec_mv_src: Any = None
    # Per-site immutable snapshot payload (vec_ref, vec_tokens, vec_bin), replaced
    # atomically whenever vec or its metadata changes or is dropped so hot snapshot
    # publication validates all three fields with one identity/equality check.
    snapshot_payload: Optional[Tuple[Any, float, int]] = None
    sampled_local_tokens: int = -1  # this rank's token count when the sample was extracted
    last_tokens: float = -1.0
    last_res: Optional[Result] = None
    by_bin: Dict[int, Result] = field(default_factory=dict)
    decode: Dict[Any, Result] = field(default_factory=dict)
    by_bin_ver: int = 0
    decode_ver: int = 0

    def invalidate_decisions(self) -> None:
        """Retire both sets of decisions derived from the previous routing sample."""
        self.by_bin.clear()
        self.by_bin_ver += 1
        # Decode scales the most recent prefill histogram. The native mirror
        # also needs its table replaced on the next hostfast sync.
        self.decode.clear()
        self.decode_ver += 1
        self.last_tokens = -1.0
        self.last_res = None

    @property
    def frozen_vec(self) -> Optional[Tuple[int, ...]]:
        if self._frozen_vec is None and self.vec is not None:
            self._frozen_vec = tuple(self.vec.tolist() if hasattr(self.vec, "tolist") else self.vec)
        return self._frozen_vec

    @frozen_vec.setter
    def frozen_vec(self, value: Optional[Tuple[int, ...]]) -> None:
        self._frozen_vec = value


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
