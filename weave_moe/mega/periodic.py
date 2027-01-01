"""Periodic batched selection engine unified with the flat-table C++ selector.

Samples routing every ``RECOMPUTE_N`` prefill steps and batches one all-reduce + async
D2H per window on a side stream; decode uses a cached deterministic fixed config.
Slot identity is checked through the same batched collective, and every step is
evaluated for its own global token count (see ``_periodic_helpers`` for the window,
routing and state helpers, and ``_periodic_engine_ops`` for the heavy selection steps).
"""
from __future__ import annotations

import types as _types
import warnings
import weakref
from typing import Any, Dict, Optional, Tuple

from ..costmodel import model as costmodel  # noqa: F401

from . import _periodic_engine_ops as _engine_ops
from ._periodic_helpers import (  # noqa: F401
    CONSUME_LAG, DECODE_GLOBAL_TOKENS, INITIAL_FEATURE_SLOTS, NOISE_MARGIN, RECOMPUTE_N,
    Result, _BUCKET_EDGES, _Buf, _NVFP4_DEFAULT_BM, _Site, _canonical_site_key, _decode_src,
    _host_default_guard, _hwmodel_has_adaptive_default, _new_pipeline, _routing_vec_equal,
    _scaled_vec, _scale_hist, _select_vec, _site_tag, _slice_global_rows,
    _sparse_uniform_vec, _token_bin, _token_bucket, BatchedFeaturePipeline,
)

measured = _types.SimpleNamespace(
    active=lambda loaded: False, table_for=lambda loaded: None, select=lambda *a, **k: None,
    no_sample=lambda *a, **k: None, unwrap=lambda m: (None, None, None))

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


class PeriodicEngine:
    """Per-process periodic batched selector engine (weak-keyed by buffer, GC-safe)."""

    @classmethod
    def from_startup_env(cls, env):
        return cls(cuda_picker=getattr(env, "cuda_picker", False),
                   hip_picker=getattr(env, "hip_picker", False))

    def __init__(self, *, cuda_picker=False, hip_picker=False):
        self._device_picker = cuda_picker or hip_picker
        self._cuda_picker = cuda_picker
        self._hip_picker = hip_picker
        self._bufs: "weakref.WeakKeyDictionary[Any, _Buf]" = weakref.WeakKeyDictionary()
        self._clear_gen = 0

    def clear(self) -> None:
        self._bufs.clear()
        self._clear_gen += 1

    def _get_existing_buf(self, sym_buffer) -> Optional[_Buf]:
        cached = getattr(sym_buffer, "_weave_per_buf", None)
        if cached is not None and cached[0] is self and cached[1] == self._clear_gen:
            return cached[2]
        return self._bufs.get(sym_buffer)

    def _buf(self, sym_buffer) -> _Buf:
        cached = getattr(sym_buffer, "_weave_per_buf", None)
        if cached is not None and cached[0] is self and cached[1] == self._clear_gen:
            return cached[2]
        b = self._bufs.get(sym_buffer)
        if b is None:
            b = _Buf()
            self._bufs[sym_buffer] = b
        try:
            sym_buffer._weave_per_buf = (self, self._clear_gen, b)
        except (AttributeError, TypeError):
            pass
        return b

    def wait_if_side_inflight(self, sym_buffer) -> None:
        """Guard persistent MegaMoE launches against overlapping a side-stream collective."""
        b = self._get_existing_buf(sym_buffer)
        if b is not None and b.pipeline is not None:
            b.pipeline.wait_if_side_inflight()

    # Heavy per-step helpers live in _periodic_engine_ops; bound as methods so the
    # engine's call surface is unchanged.
    _slots_pure = _engine_ops.slots_pure
    _drop_sample = _engine_ops.drop_sample
    _synthetic = _engine_ops.synthetic
    _evaluate = _engine_ops.evaluate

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

        # Production static-plan skip (Q1b): when a profile has only one legal
        # candidate, online routing features can never change the argmin.
        # Skip extraction/all_reduce/D2H completely with zero behavioral change.
        if (len(loaded.variant_list) == 1 and not measured.active(loaded)):
            src = "hwmodel" if getattr(loaded, "hwmodel", None) is not None else "costmodel"
            vname = (loaded.coeff_table.names[0]
                     if getattr(loaded, "coeff_table", None) is not None
                     and loaded.coeff_table.names else None)
            return (loaded.variant_list[0], src, vname, None, 0, None)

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
                # Track the active site count from the completed forward (len(b.seen)),
                # not cumulative lifetime sites (len(b.sites)). Otherwise calling a
                # one-off/warmup site leaves len(b.sites) permanently larger than the
                # steady-state forward count, breaking post-kernel flush_async() and
                # forcing a synchronous GPU drain at CONSUME_LAG every 16 steps.
                b.known_sites = len(b.seen)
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
            if measured.active(loaded) or getattr(loaded, "hwmodel", None) is not None:
                # Split the coarse decode bucket by quarter-octave so e.g. S=16 and
                # S=128 do not share one cached decision (matched by host_fast.hpp).
                bucket = (bucket, _token_bin(num_global_tokens))
            res = st.decode.get(bucket)
            if res is None:
                # Prefer the latest sampled expert heat scaled to this decode token count;
                # fall back to balanced synthetic routing only when never sampled.
                res = self._synthetic(loaded, num_global_tokens, E, K, W, cap,
                                      sample_vec=st.vec, sample_tokens=st.vec_tokens)
                st.decode[bucket] = res
                st.decode_ver += 1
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
                    if self._device_picker and num_global_tokens is not None and not measured.active(loaded):
                        b.pending_fixed[site] = (loaded, num_global_tokens)
                    elif self._device_picker:
                        b.pending_fixed.pop(site, None)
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
                hwm = getattr(loaded, "hwmodel", None)
                cur_guard = (float(hwm.get("guard_residual", 0.0))
                             if hwm is not None else None)
                cur_table = hwm.get("table") if hwm is not None else None
                st_mv = st.vec_mv if st.vec_mv_src is st.vec else None
                if (hwm is not None and not measured.active(loaded)
                        and st.vec is not None
                        and st.vec_plan is loaded
                        and st.vec_table is cur_table
                        and st.vec_guard == cur_guard
                        and _routing_vec_equal(cpu_vec, st.vec, b.pipeline, st.idx, st_mv)):
                    # H3 (Astra R21): bit-identical all-reduced routing vector under the
                    # same deterministic hardware-model plan; reuse the immutable sample
                    # and cached physical prediction while refreshing sample_step/age.
                    st.used = st.sampled
                    sstep = st.used if st.used >= 0 else None
                    if st.by_bin:
                        st.by_bin = {k: (r[0], r[1], r[2], r[3], age, sstep)
                                     for k, r in st.by_bin.items()}
                        st.by_bin_ver += 1
                    if st.last_res is not None:
                        r = st.last_res
                        st.last_res = (r[0], r[1], r[2], r[3], age, sstep)
                    cpu_vec = None
                else:
                    # Prefer the pipeline's cached zero-copy memoryview row sum when
                    # available; fall back to slicing cpu_vec for minimal test doubles.
                    rows_sum_fn = getattr(b.pipeline, "site_rows_sum", None)
                    total_rows = (rows_sum_fn(st.idx) if callable(rows_sum_fn)
                                  else _slice_global_rows(cpu_vec, E))
                    st.vec_tokens = total_rows / max(1, K)
                    st.vec_bin = _token_bin(st.vec_tokens) if st.vec_tokens > 0 else -999999
                    # The host buffer is overwritten by the next sample, so keep a private copy.
                    if hasattr(cpu_vec, "clone") and hasattr(cpu_vec, "scatter_add_"):
                        st.vec = cpu_vec.clone()
                        snap_vec: Any = st.vec
                        try:
                            st.vec_mv = memoryview(st.vec.numpy())
                            st.vec_mv_src = st.vec
                        except Exception:
                            st.vec_mv = None
                            st.vec_mv_src = None
                    else:
                        st.vec = [int(v) for v in (cpu_vec.tolist() if hasattr(cpu_vec, "tolist") else cpu_vec)]
                        snap_vec = tuple(st.vec)
                        st.vec_mv = None
                        st.vec_mv_src = None
                    # Materialize frozen_vec lazily on explain() access (0 hot-step overhead).
                    st._frozen_vec = None
                    st.vec_plan = loaded
                    st.vec_table = cur_table
                    st.vec_guard = cur_guard
                    st.snapshot_payload = (snap_vec, float(st.vec_tokens), int(st.vec_bin))
                    st.by_bin.clear()
                    st.by_bin_ver += 1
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
        if self._device_picker and defer_sample and lag > 0 and cpu_vec is not None:
            return self._evaluate(st, loaded, num_global_tokens, E, K, W, age,
                                  cpu_vec, cap, fixed=b.pipeline)
        return self._evaluate(st, loaded, num_global_tokens, E, K, W, age, cpu_vec, cap)

    def record_sample(self, sym_buffer, site: Any, num_tokens: int) -> None:
        """Complete deferred post-kernel extract; on the last site of a steady-state
        extract step, fire ONE batched ``all_reduce`` + async D2H on the side stream."""
        b = self._get_existing_buf(sym_buffer)
        if b is None or not b.pending_sites:
            return
        rec_step = b.pending_sites.pop(site, None)
        hint = b.pending_fixed.pop(site, None) if self._device_picker else None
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
            if hint is not None:
                from . import _fixed_routing
                _fixed_routing.register(
                    b.pipeline, hint[0], st.idx, rec_step, hint[1], b.cap,
                    cuda=self._cuda_picker, hip=self._hip_picker,
                )
            st.sampled = rec_step
            st.sampled_local_tokens = int(num_tokens)
        b.extracted_in_step += 1
        if (b.known_sites > 0 and b.extracted_in_step == b.known_sites
                and b.flushed_for_step != rec_step):
            b.pipeline.flush_async(sym_buffer.group)
            b.flushed_for_step = rec_step
