"""Variable-token, cross-rank-consistent routing feature extraction.

Fixed memory per (sym_buffer, site), one JIT CUDA kernel per index dtype, and a
fixed-lag ring (or batched pipeline) that never skips ``all_reduce`` even when
``num_tokens == 0``.  The lagged event waits for its exact step instead of taking
the latest completed one.
"""
from __future__ import annotations

import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _resolve_cpp() -> Tuple[Any, Any]:
    """Bind the two ``_C`` entry points ONCE, at module load.

    No ``_C`` at all (CPU-only unit tests, stub package) -> pure Python path.
    ``_C`` present but missing an entry point -> hard error: silently taking the
    slow path on some ranks would make the ranks disagree.
    """
    try:
        from .. import _C
    except (ImportError, ValueError):
        return None, None
    if _C is None or getattr(_C, "_weave_rocm_stub", False):
        return None, None
    extract = getattr(_C, "extract_routing_vec", None)
    reduce_ = getattr(_C, "reduce_routing_vec", None)
    if extract is None or reduce_ is None:
        raise RuntimeError(
            "weave_moe._C is loaded but lacks extract_routing_vec / reduce_routing_vec; "
            "rebuild the extension (python setup.py build)")
    return extract, reduce_


def _resolve_cpp_side_helpers() -> Tuple[Any, Any, Any]:
    """Bind optional side-stream CUDA runtime helpers once at module load."""
    try:
        from .. import _C
    except (ImportError, ValueError):
        return None, None, None
    if _C is None or getattr(_C, "_weave_rocm_stub", False):
        return None, None, None
    return (
        getattr(_C, "routing_prepare_side_flush", None),
        getattr(_C, "routing_finish_side_flush", None),
        getattr(_C, "routing_wait_side_event", None),
    )


_CPP_EXTRACT, _CPP_REDUCE = _resolve_cpp()
_CPP_PREP_FLUSH, _CPP_FIN_FLUSH, _CPP_WAIT_EV = _resolve_cpp_side_helpers()


def _extract_routing_vec_fallback(sym_buffer, num_tokens: int,
                                  num_experts: int, world: int, rank: int,
                                  out_vec) -> None:
    """Fallback when ``_C.extract_routing_vec`` is unavailable or tensors are CPU/mocks."""
    out_vec.zero_()
    if num_tokens <= 0:
        return

    ti = sym_buffer.topk_idx[:num_tokens]
    num_topk = int(ti.shape[1])
    if num_topk <= 0:
        return

    epr = num_experts // world
    if not hasattr(out_vec, "scatter_add_"):
        buf = [0] * (num_experts + 2 * world)
        rows = ti.tolist()
        for row in rows:
            seen = set()
            for x in row:
                e = int(x)
                if 0 <= e < num_experts:
                    buf[e] += 1
                    dst = e // epr
                    if dst != rank:
                        buf[num_experts + dst] += 1
                        seen.add(dst)
            for dst in seen:
                buf[num_experts + world + dst] += 1
        out_vec.copy_(buf)
        return

    import torch
    dev = out_vec.device
    flat = ti.reshape(-1)
    if flat.dtype != torch.int64:
        flat = flat.to(torch.int64)

    # Invalid IDs contribute zero while every scatter index stays in range.
    safe = flat.clamp(0, num_experts - 1)
    valid = flat.eq(safe)
    weights = valid.to(out_vec.dtype)
    out_vec[:num_experts].scatter_add_(0, safe, weights)

    if world > 1:
        # One count per token and owner yields both the assignment total and
        # the number of unique remote transfers. Avoid the [T, K, W] mask.
        owners = safe.view(ti.shape) // epr
        counts = torch.zeros((ti.shape[0], world), dtype=out_vec.dtype, device=dev)
        counts.scatter_add_(1, owners, weights.view(ti.shape))
        counts[:, rank].zero_()
        torch.sum(counts, dim=0, dtype=out_vec.dtype,
                  out=out_vec[num_experts:num_experts + world])
        counts.clamp_(max=1)
        torch.sum(counts, dim=0, dtype=out_vec.dtype,
                  out=out_vec[num_experts + world:num_experts + 2 * world])


def extract_routing_vec(sym_buffer, num_tokens: int,
                        num_experts: int, world: int, rank: int,
                        out_vec) -> None:
    """Populate ``out_vec`` (int32, length ``E + 2*world``) with local routing counts."""
    if (_CPP_EXTRACT is not None and getattr(out_vec, "is_cuda", False)
            and getattr(sym_buffer.topk_idx, "is_cuda", False)):
        _CPP_EXTRACT(sym_buffer.topk_idx, int(num_tokens), int(num_experts), int(world), int(rank), out_vec)
        return
    if (getattr(out_vec, "is_cuda", False)
            and getattr(sym_buffer.topk_idx, "is_cuda", False)
            and getattr(getattr(sys.modules.get("torch"), "version", None), "hip", None)):
        import torch
        if not torch.cuda.is_current_stream_capturing():
            backend = _load_sibling("_features_triton")
            if backend.extract_routing_vec(
                    sym_buffer.topk_idx, int(num_tokens), int(num_experts),
                    int(world), int(rank), out_vec):
                return
    _extract_routing_vec_fallback(sym_buffer, int(num_tokens), int(num_experts), int(world), int(rank), out_vec)


def reduce_routing_vec(cpu_vec, num_experts: int, world: int,
                       bms: Tuple[int, ...]) -> List[List[int]]:
    """Reduce an all-reduced CPU vector ``[hist(E), r_in(world), u_in(world)]`` into
    ``world`` integer feature rows with the full tiered greedy tile plan.

    The trailing 10 columns are the adaptive greedy tile plan decomposed by BM tier
    (ascending 16/32/64/128/256): ``t*`` = total tiles of that tier, ``f*`` = experts whose
    FIRST (largest) tile is that tier.  They let the physical cost model charge a cold
    first-tile time per expert and a warm L2-resident extra-tile time for the rest, with
    the kernel's cap64 switch (wsum < 2560) applied identically to the plan totals.
    """
    if (_CPP_REDUCE is not None and getattr(cpu_vec, "is_cpu", False)
            and hasattr(cpu_vec, "scatter_add_")):
        rows = _CPP_REDUCE(cpu_vec, int(num_experts), int(world), list(bms))
        if len(rows) == int(world) and all(len(row) == 18 + len(bms) for row in rows):
            return rows

    vals = cpu_vec.tolist() if hasattr(cpu_vec, "tolist") else list(cpu_vec)
    epr = num_experts // world
    n_bm = len(bms)
    rows: List[List[int]] = []
    for j in range(world):
        base = j * epr
        experts = 0
        total_rows = 0
        hot_rows = 0
        plan_pad = 0
        plan_tiles = 0
        cap_pad = 0
        cap_tiles = 0
        wsum = 0
        kt = [0] * n_bm
        tiers = [0, 0, 0, 0, 0]
        firsts = [0, 0, 0, 0, 0]
        ctiers = [0, 0, 0, 0, 0]
        cfirsts = [0, 0, 0, 0, 0]
        for e in range(epr):
            m = int(vals[base + e])
            if m > 0:
                experts += 1
                total_rows += m
                if m > hot_rows:
                    hot_rows = m
                for b_idx, bm in enumerate(bms):
                    kt[b_idx] += (m + bm - 1) // bm
                q = (m + 15) // 16
                wsum += q * 16
                qbase, rem = q // 16, q % 16
                n256 = qbase + (1 if rem >= 12 else 0)
                n128 = 1 if 6 <= rem <= 11 else 0
                n64 = 1 if rem in (3, 4, 5, 11) else 0
                n32 = 1 if rem in (2, 10) else 0
                n16 = 1 if rem in (1, 5, 9) else 0
                plan_tiles += n256 + n128 + n64 + n32 + n16
                plan_pad += 256 * n256 + 128 * n128 + 64 * n64 + 32 * n32 + 16 * n16
                tiers[0] += n16; tiers[1] += n32; tiers[2] += n64
                tiers[3] += n128; tiers[4] += n256
                if n256 > 0: firsts[4] += 1
                elif n128 > 0: firsts[3] += 1
                elif n64 > 0: firsts[2] += 1
                elif n32 > 0: firsts[1] += 1
                elif n16 > 0: firsts[0] += 1
                cbase, crem = q // 4, q % 4
                c64 = cbase + (1 if crem == 3 else 0)
                c32 = 1 if crem == 2 else 0
                c16 = 1 if crem == 1 else 0
                cap_tiles += c64 + c32 + c16
                cap_pad += 64 * c64 + 32 * c32 + 16 * c16
                ctiers[0] += c16; ctiers[1] += c32; ctiers[2] += c64
                if c64 > 0: cfirsts[2] += 1
                elif c32 > 0: cfirsts[1] += 1
                elif c16 > 0: cfirsts[0] += 1
        # Kernel cap64 switch (WEAVE_BM_TIER_MODE=2): ranks whose 16-rounded row
        # total is below 2560 plan with {64,32,16} tiles instead of the full greedy.
        if wsum < 2560:
            plan_pad, plan_tiles = cap_pad, cap_tiles
            tiers, firsts = ctiers, cfirsts
        r_in = int(vals[num_experts + j])
        u_in = int(vals[num_experts + world + j])
        flat_rows = (total_rows * total_rows) // max(1, experts * hot_rows)
        rows.append([experts, total_rows, *kt, r_in, u_in, hot_rows, flat_rows, plan_pad,
                     plan_tiles, *tiers, *firsts])
    return rows


def rows_to_feature_dicts(rows: Sequence[Sequence[int]],
                          bms: Tuple[int, ...],
                          rank_hists: Optional[Sequence[Sequence[int]]] = None) -> List[Dict[str, Any]]:
    """Convert integer rows from ``reduce_routing_vec`` into costmodel feature dicts."""
    n_bm = len(bms)
    mean_rows = sum(int(r[1]) for r in rows) / max(1, len(rows))
    out: List[Dict[str, Any]] = []
    for j, r in enumerate(rows):
        d: Dict[str, Any] = {
            "experts": int(r[0]),
            "rows": int(r[1]),
            "mean_rows": mean_rows,
            "k_tiles": {int(bm): int(r[2 + i]) for i, bm in enumerate(bms)},
            "r_in": int(r[2 + n_bm]),
            "u_in": int(r[3 + n_bm]),
            "hot_rows": int(r[4 + n_bm]),
        }
        if len(r) >= 8 + n_bm:
            d["flat_rows"] = int(r[5 + n_bm])
            d["plan_pad"] = int(r[6 + n_bm])
            d["plan_tiles"] = int(r[7 + n_bm])
        if len(r) >= 18 + n_bm:
            d["tiers"] = [int(r[8 + n_bm + i]) for i in range(5)]
            d["firsts"] = [int(r[13 + n_bm + i]) for i in range(5)]
        if rank_hists is not None:
            d["hist"] = [int(m) for m in rank_hists[j]]
        out.append(d)
    return out


def _load_sibling(_name):
    if __package__:
        import importlib
        return importlib.import_module(f".{_name}", __package__)
    import importlib.util
    from pathlib import Path
    key = f"_weave_features_{_name}"
    mod = sys.modules.get(key)
    if mod is None:
        spec = importlib.util.spec_from_file_location(key, Path(__file__).with_name(_name + ".py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return mod


_tracker = _load_sibling("_features_tracker")
_pipeline = _load_sibling("_features_pipeline")
_RingSlot = _tracker._RingSlot
FixedLagFeatureTracker = _tracker.FixedLagFeatureTracker
_ImmediateEvent = _tracker._ImmediateEvent
_make_event = _tracker._make_event
_get_side_stream = _tracker._get_side_stream
_SIDE_STREAMS = _tracker._SIDE_STREAMS
tag_range = _tracker.tag_range
_tag_multiple = _tracker._tag_multiple
IDENTITY_LANES = _pipeline.IDENTITY_LANES
TAG_LANES = _pipeline.TAG_LANES


class BatchedFeaturePipeline:
    """One batched all-reduce per recompute step for ALL sites of a buffer.

    Sites extract into a private slice of one concat GPU vector; the collective
    always covers the whole rank-identical allocation plus identity/flag and
    window-request lanes.  Heavy staging/flush steps live in ``_features_pipeline``.
    """

    def __init__(self, sym_buffer, capacity: int = 256, *, auto_grow: bool = False):
        import torch
        self._torch = torch
        self._gloo_cache: Optional[Tuple[Any, Any, bool]] = None
        self.num_experts = int(sym_buffer.num_experts)
        self.world = int(sym_buffer.group.size())
        self.rank = int(sym_buffer.group.rank()) if hasattr(sym_buffer.group, "rank") else 0
        self.vec_len = self.num_experts + 2 * self.world
        self.capacity = int(capacity)
        self._auto_grow = bool(auto_grow)
        self._active_sites = 0
        dev = sym_buffer.topk_idx.device
        is_cuda = getattr(dev, "type", str(dev)) == "cuda"
        self._is_cuda = is_cuda
        self._device = dev
        self._stream = _get_side_stream(torch, dev) if is_cuda else None
        self._gpu = torch.zeros(self._total_elems(), dtype=torch.int32, device=dev)
        self._red = torch.zeros(self._total_elems(), dtype=torch.int32, device=dev)
        self._cpu = torch.zeros(self._total_elems(), dtype=torch.int32, device="cpu",
                                pin_memory=is_cuda)
        self._refresh_cpu_view()
        self._event = _make_event(torch, is_cuda)
        self._extract_event = _make_event(torch, is_cuda) if self._stream is not None else None
        self._side_inflight = False
        self._gen = 0
        self._event_ready_gen = -1
        self._event_ready_obj = None
        self._pending_band = 0
        self._ctrl_gen = -1
        self._tag_src_cache: Dict[Any, Any] = {}
        self._ctrl_src_cache: Dict[int, Any] = {}
        self._flag_src_cache: Dict[int, Any] = {}
        self._staged_tag: Dict[int, Any] = {}
        self._staged_band: Optional[int] = None
        self._staged_flag: Dict[int, int] = {}
        self._slot_views: Dict[int, Any] = {}

    def _refresh_cpu_view(self) -> None:
        """Cache a zero-copy int32 memoryview over ``self._cpu`` for cheap host scans."""
        self._cpu_view_src = self._cpu
        self._cpu_mv = None
        if hasattr(self._cpu, "numpy") and hasattr(self._cpu, "scatter_add_"):
            try:
                self._cpu_mv = memoryview(self._cpu.numpy())
            except Exception:
                self._cpu_mv = None

    def _host_view(self):
        if self._cpu is getattr(self, "_cpu_view_src", None):
            return getattr(self, "_cpu_mv", None)
        return None

    def _total_elems(self) -> int:
        return self.capacity * (self.vec_len + TAG_LANES) + self.world

    def _tag_base(self) -> int:
        return self.capacity * self.vec_len

    def _ctrl_base(self) -> int:
        return self.capacity * (self.vec_len + TAG_LANES)

    def _band(self) -> int:
        return self.capacity.bit_length() - 1

    def _ensure_host_ready(self) -> None:
        _pipeline.ensure_host_ready(self)

    def _grow(self, min_capacity: int) -> None:
        _pipeline.grow(self, min_capacity)

    def wait_if_side_inflight(self) -> None:
        _pipeline.wait_if_side_inflight(self)

    def _ctrl_max_band(self) -> int:
        return _pipeline.ctrl_max_band(self)

    def _agree_window(self) -> None:
        _pipeline.agree_window(self)

    def _ctrl_src(self, band: int):
        return _pipeline.ctrl_src(self, band)

    def _stage_ctrl(self) -> None:
        _pipeline.stage_ctrl(self)

    def _tag_src(self, tag):
        return _pipeline.tag_src(self, tag)

    def _flag_src(self, flag: int):
        return _pipeline.flag_src(self, flag)

    def extract(self, idx: int, sym_buffer, num_tokens: int, tag=None) -> bool:
        return _pipeline.extract(self, idx, sym_buffer, num_tokens, tag=tag)

    def slot_identity_ok(self, idx: int, tag) -> bool:
        return _pipeline.slot_identity_ok(self, idx, tag)

    def _stage_impure_flags(self) -> None:
        _pipeline.stage_impure_flags(self)

    def window_impure_flagged(self) -> bool:
        return _pipeline.window_impure_flagged(self)

    def _active_buffers(self):
        return _pipeline.active_buffers(self)

    def _all_reduce_sum(self, r_buf, group) -> None:
        _pipeline.all_reduce_sum(self, r_buf, group)

    def _is_gloo_group(self, group) -> bool:
        return _pipeline.is_gloo_group(self, group)

    def flush_async(self, group) -> None:
        _pipeline.flush_async(self, group)

    def flush(self, group) -> None:
        _pipeline.flush(self, group)

    def flush_slice(self, idx: int, group) -> None:
        _pipeline.flush_slice(self, idx, group)

    def cpu_slice(self, idx: int):
        return _pipeline.cpu_slice(self, idx)

    def site_rows_sum(self, idx: int) -> int:
        return _pipeline.site_rows_sum(self, idx)

    def rows(self, idx: int, bms: Tuple[int, ...]) -> List[List[int]]:
        return reduce_routing_vec(self.cpu_slice(idx), self.num_experts, self.world, bms)


_tracker._FEATURES_MODULE = sys.modules[__name__]
_pipeline._FEATURES_MODULE = sys.modules[__name__]
