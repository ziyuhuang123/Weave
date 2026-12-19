"""Variable-token, cross-rank-consistent routing feature extraction.

Design invariants:
  - Fixed memory per (sym_buffer, site): ONE GPU int32 vector of length
    ``E + 2 * world`` and ``lag + 1`` pre-allocated pinned CPU ring slots.
    Resource usage does NOT grow with step count or distinct token counts.
  - Zero CUDA graph capture per shape (variable ``num_tokens`` uses one single
    JIT-compiled CUDA kernel ``_C.extract_routing_vec``, compiled at most once
    per index dtype).
  - Handles unequal per-rank ``num_tokens`` including ``num_tokens == 0``
    without ever skipping ``dist.all_reduce`` (zero collective hangs).
  - Fixed lag (default 1 step): step ``n`` consumes the all-reduced features
    from exact step ``n - lag``.  If that step's event is not yet complete,
    it waits (``event.synchronize()``) — never picks "latest completed".
"""
from __future__ import annotations

from dataclasses import dataclass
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


_CPP_EXTRACT, _CPP_REDUCE = _resolve_cpp()


def _extract_routing_vec_fallback(sym_buffer, num_tokens: int,
                                  num_experts: int, world: int, rank: int,
                                  out_vec) -> None:
    """Fallback used when ``_C.extract_routing_vec`` is unavailable or tensors
    live on CPU / test mocks.  Always writes ``E + 2*world`` int32 values."""
    out_vec.zero_()
    if num_tokens <= 0:
        return

    ti = sym_buffer.topk_idx[:num_tokens]
    num_topk = int(ti.shape[1])
    if num_topk <= 0:
        return

    epr = num_experts // world
    if not hasattr(out_vec, "scatter_add_"):
        # Pure-Python path for torch-free unit-test tensor doubles.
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

    idx = (flat + 1).clamp(0, num_experts)
    valid = (flat >= 0) & (flat < num_experts)
    hist_pad = torch.zeros(num_experts + 1, dtype=torch.int32, device=dev)
    hist_pad.scatter_add_(0, idx, valid.to(torch.int32))
    hist_local = hist_pad[1:]
    out_vec[:num_experts].copy_(hist_local)

    if world > 1:
        rmask = torch.ones(world, dtype=torch.int32, device=dev)
        rmask[rank] = 0
        r_local = hist_local.view(world, epr).sum(dim=1, dtype=torch.int32) * rmask
        out_vec[num_experts:num_experts + world].copy_(r_local)

        ti_i64 = ti if ti.dtype == torch.int64 else ti.to(torch.int64)
        valid_2d = (ti_i64 >= 0) & (ti_i64 < num_experts)
        dst = torch.where(valid_2d, ti_i64 // epr, torch.full_like(ti_i64, -1))
        ranks = torch.arange(world, dtype=torch.int64, device=dev)
        ranks[rank] = -2
        u_local = (dst.unsqueeze(-1) == ranks.view(1, 1, world)).any(dim=1).sum(dim=0, dtype=torch.int32)
        out_vec[num_experts + world:num_experts + 2 * world].copy_(u_local)


def extract_routing_vec(sym_buffer, num_tokens: int,
                        num_experts: int, world: int, rank: int,
                        out_vec) -> None:
    """Populate ``out_vec`` (int32, length ``E + 2*world``) with local routing counts."""
    if (_CPP_EXTRACT is not None and getattr(out_vec, "is_cuda", False)
            and getattr(sym_buffer.topk_idx, "is_cuda", False)):
        _CPP_EXTRACT(sym_buffer.topk_idx, int(num_tokens), int(num_experts), int(world), int(rank), out_vec)
        return
    _extract_routing_vec_fallback(sym_buffer, int(num_tokens), int(num_experts), int(world), int(rank), out_vec)


def reduce_routing_vec(cpu_vec, num_experts: int, world: int,
                       bms: Tuple[int, ...]) -> List[List[int]]:
    """Reduce an all-reduced CPU vector ``[hist(E), r_in(world), u_in(world)]`` into
    ``world`` integer feature rows
    ``[experts, rows, *k_tiles(bms), r_in, u_in, hot_rows, flat_rows, plan_pad, plan_tiles,
    t16, t32, t64, t128, t256, f16, f32, f64, f128, f256]``.

    The trailing 10 columns are the adaptive greedy tile plan decomposed by BM tier
    (ascending 16/32/64/128/256): ``t*`` = total tiles of that tier, ``f*`` = experts whose
    FIRST (largest) tile is that tier.  They let the physical cost model charge a cold
    first-tile time per expert and a warm L2-resident extra-tile time for the rest, with
    the kernel's cap64 switch (wsum < 2560) applied identically to the plan totals.
    """
    if (_CPP_REDUCE is not None and getattr(cpu_vec, "is_cpu", False)
            and hasattr(cpu_vec, "scatter_add_")):
        return _CPP_REDUCE(cpu_vec, int(num_experts), int(world), list(bms))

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
        # tier counts ascending [16,32,64,128,256]; full greedy and cap64 plans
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
                          bms: Tuple[int, ...]) -> List[Dict[str, Any]]:
    """Convert integer rows from ``reduce_routing_vec`` into costmodel feature dicts."""
    n_bm = len(bms)
    mean_rows = sum(int(r[1]) for r in rows) / max(1, len(rows))
    out: List[Dict[str, Any]] = []
    for r in rows:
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
        out.append(d)
    return out


@dataclass
class _RingSlot:
    gpu: Any
    cpu: Any
    event: Any
    extract_event: Any = None
    step: int = -1


class FixedLagFeatureTracker:
    """Fixed-lag ring tracker for one ``(sym_buffer, site)``.

    On step ``n``:
      1. Extracts local routing vector into ``slots[n % (lag + 1)].gpu``,
         all-reduces across the EP group (even when ``num_tokens == 0``), and
         starts a non-blocking D2H copy into ``slots[n % (lag + 1)].cpu``.
      2. If ``n < lag``, returns ``(None, None)`` (caller uses compiled default).
      3. Otherwise waits if needed on ``slots[(n - lag) % (lag + 1)].event`` and
         returns the exact all-reduced feature matrix for step ``n - lag``.

    When using the split ``read_lagged()`` / ``record_sample()`` path with
    ``lag > 0`` on CUDA, ``extract_routing_vec`` runs on the caller's stream
    right after MegaMoE (race-free on ``topk_idx``), while ``all_reduce`` and
    the D2H copy run on a dedicated side stream after MegaMoE releases all SMs.
    """

    def __init__(self, sym_buffer, lag: int = 1):
        import torch
        if lag < 0:
            raise ValueError(f"lag must be >= 0, got {lag}")
        self.lag = int(lag)
        self.num_experts = int(sym_buffer.num_experts)
        self.world = int(sym_buffer.group.size())
        self.rank = int(sym_buffer.group.rank()) if hasattr(sym_buffer.group, "rank") else 0
        self.vec_len = self.num_experts + 2 * self.world
        self._step = 0

        dev = sym_buffer.topk_idx.device
        is_cuda = getattr(dev, "type", str(dev)) == "cuda"
        self._device = dev
        self._stream = (
            torch.cuda.Stream(device=dev)
            if (is_cuda and self.lag > 0 and hasattr(torch, "cuda") and hasattr(torch.cuda, "Stream"))
            else None
        )
        self._slots: Tuple[_RingSlot, ...] = tuple(
            _RingSlot(
                gpu=torch.zeros(self.vec_len, dtype=torch.int32, device=dev),
                cpu=torch.empty(self.vec_len, dtype=torch.int32, device="cpu", pin_memory=is_cuda),
                event=_make_event(torch, is_cuda),
                extract_event=_make_event(torch, is_cuda) if self._stream is not None else None,
            )
            for _ in range(self.lag + 1)
        )
        self._gpu_vec = self._slots[0].gpu
        self._last_slot: Optional[_RingSlot] = None

    @property
    def step_count(self) -> int:
        return self._step

    @property
    def num_slots(self) -> int:
        return len(self._slots)

    def read_lagged(self, bms: Tuple[int, ...]) -> Tuple[Optional[List[List[int]]], Optional[int]]:
        """Read step ``n - lag`` features before launching MegaMoE (no GPU ops on main stream)."""
        ring_len = len(self._slots)
        target = self._step - self.lag
        if target < 0:
            if self._last_slot is not None and self._stream is not None:
                import torch
                torch.cuda.current_stream(self._device).wait_event(self._last_slot.event)
            return None, None

        prev = self._slots[target % ring_len]
        if not prev.event.query():
            prev.event.synchronize()
        if (self.lag > 1 and self._last_slot is not None and self._last_slot is not prev
                and self._stream is not None):
            import torch
            torch.cuda.current_stream(self._device).wait_event(self._last_slot.event)
        rows = reduce_routing_vec(prev.cpu, self.num_experts, self.world, bms)
        return rows, self.lag

    def record_sample(self, sym_buffer, num_tokens: int) -> None:
        """Sample step ``n`` after MegaMoE; offloads ``all_reduce`` + D2H to ``self._stream``."""
        import torch
        import torch.distributed as dist
        ring_len = len(self._slots)
        step_idx = self._step
        self._step = step_idx + 1

        cur = self._slots[step_idx % ring_len]
        if cur.step >= 0 and not cur.event.query():
            cur.event.synchronize()

        extract_routing_vec(sym_buffer, int(num_tokens), self.num_experts, self.world, self.rank, cur.gpu)
        if self._stream is not None:
            cur.extract_event.record()
            self._stream.wait_event(cur.extract_event)
            with torch.cuda.stream(self._stream):
                if self.world > 1:
                    dist.all_reduce(cur.gpu, op=dist.ReduceOp.SUM, group=sym_buffer.group)
                cur.cpu.copy_(cur.gpu, non_blocking=True)
                cur.event.record(self._stream)
        else:
            if self.world > 1:
                dist.all_reduce(cur.gpu, op=dist.ReduceOp.SUM, group=sym_buffer.group)
            cur.cpu.copy_(cur.gpu, non_blocking=True)
            cur.event.record()
        cur.step = step_idx
        self._last_slot = cur

    def step_vec(self, sym_buffer, num_tokens: int) -> Tuple[Optional[Any], Optional[int]]:
        """Run one fixed-lag step and return the synced all-reduced CPU vector ``(cpu_vec, age)``."""
        import torch.distributed as dist
        ring_len = len(self._slots)
        step_idx = self._step
        self._step = step_idx + 1

        cur = self._slots[step_idx % ring_len]
        if cur.step >= 0 and not cur.event.query():
            cur.event.synchronize()

        extract_routing_vec(sym_buffer, int(num_tokens), self.num_experts, self.world, self.rank, cur.gpu)
        if self.world > 1:
            dist.all_reduce(cur.gpu, op=dist.ReduceOp.SUM, group=sym_buffer.group)
        cur.cpu.copy_(cur.gpu, non_blocking=True)
        cur.event.record()
        cur.step = step_idx
        self._last_slot = cur

        target = step_idx - self.lag
        if target < 0:
            return None, None

        prev = self._slots[target % ring_len]
        if not prev.event.query():
            prev.event.synchronize()
        return prev.cpu, self.lag

    def step(self, sym_buffer, num_tokens: int,
             bms: Tuple[int, ...]) -> Tuple[Optional[List[List[int]]], Optional[int]]:
        cpu_vec, age = self.step_vec(sym_buffer, int(num_tokens))
        if cpu_vec is None:
            return None, None
        return reduce_routing_vec(cpu_vec, self.num_experts, self.world, bms), age


class _ImmediateEvent:
    """No-op event used when running CPU-only unit tests without CUDA."""
    def record(self, stream=None) -> None:
        return None

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        return None


def _make_event(torch_mod, is_cuda: bool):
    if is_cuda and hasattr(torch_mod, "cuda") and hasattr(torch_mod.cuda, "Event"):
        return torch_mod.cuda.Event()
    return _ImmediateEvent()


_SIDE_STREAMS: Dict[Any, Any] = {}


def _get_side_stream(torch_mod, dev):
    if not (hasattr(torch_mod, "cuda") and hasattr(torch_mod.cuda, "Stream")):
        return None
    dev_idx = getattr(dev, "index", None)
    if dev_idx is None and hasattr(torch_mod.cuda, "current_device"):
        try:
            dev_idx = int(torch_mod.cuda.current_device())
        except Exception:
            dev_idx = 0
    key = (id(torch_mod.cuda.Stream), dev_idx)
    stream = _SIDE_STREAMS.get(key)
    if stream is None:
        stream = torch_mod.cuda.Stream(device=dev)
        _SIDE_STREAMS[key] = stream
    return stream


# Lanes per slot appended AFTER the feature region and reduced by the SAME all_reduce:
# IDENTITY_LANES identity lanes plus one "found mixed" flag lane. A slot-wise SUM is only
# meaningful if every rank puts the same call site in slot i; the identity lanes let each
# rank verify that from the reduced (rank-identical) sum without a second collective. Two
# identity lanes make an accidental "mixed sum looks like a multiple of my tag" coincidence
# vanishingly rare. The flag lane carries each rank's OWN per-tag verdict on the previous
# reduced lanes: SUM turns it into a rank-identical count of ranks that flagged the slot,
# so a slot mixed for one rank is refused on ALL ranks even when the others own no site
# there (and even when the mixed sum happens to look like a clean multiple).
IDENTITY_LANES = 2
TAG_LANES = IDENTITY_LANES + 1


def tag_range(world: int) -> Tuple[int, int]:
    """``[base, 2*base)``: the range every identity lane lives in (``periodic._site_tag``).

    Shared with the window-growth check so both use ONE definition of the range.
    """
    bits = 30 - max(1, int(world)).bit_length()
    return 1 << bits, 1 << (bits + 1)


def _tag_multiple(got: Sequence[int], want: Sequence[int]) -> bool:
    """Is the reduced identity sum ``got`` an integer multiple of the tag ``want``?

    The same multiple in every lane: every rank that staged the slot put the SAME site
    there. A zero tag lane must pair with a zero sum lane. Shared by the per-site check
    (``slot_identity_ok``) and the flag staging (``_stage_impure_flags``) so both use ONE
    definition of the per-tag verdict.
    """
    mult = None
    for g, t in zip(got, want):
        if t == 0:
            if g != 0:
                return False
            continue
        if g % t:
            return False
        m = g // t
        if mult is not None and m != mult:
            return False
        mult = m
    return mult is not None and mult >= 1


class BatchedFeaturePipeline:
    """One batched all-reduce per recompute step for ALL sites of a buffer.

    Sites extract their local routing vector into a private slice of a single
    concat GPU vector on *extract* steps. In deferred post-kernel mode
    (``weave_mega_moe``), ``extract`` runs on the caller's stream right after
    MegaMoE (race-free on ``topk_idx``) and ``flush_async`` offloads the single
    batched ``all_reduce`` + non-blocking D2H copy to a dedicated CUDA side
    stream (zero main-stream critical-path bubble).

    The collective always covers the WHOLE allocation (``capacity * vec_len`` feature
    elements, ``capacity * TAG_LANES`` identity+flag elements and ``world`` window-request
    lanes), never just the sites this rank extracted: NCCL requires identical element
    counts on every rank, and the local site count is not rank-independent (a one-off
    probe, a skipped layer or a site first seen mid-run changes it on one rank only).
    Slots nobody uses are zero on every rank, so the sums are unchanged.

    ``capacity`` must therefore be rank-identical at EVERY flush, not merely a function
    of the requested slot count: the power-of-two band of the largest LOCAL slot index
    still differs when one rank crosses a band boundary (16 sites -> 16, 17 -> 32) while
    another does not, which is a count mismatch and hangs NCCL. With ``auto_grow=False``
    the window instead grows only from the REDUCED request lanes of the previous flush:
    rank r stages ``1 << band`` it needs into lane r (every other rank stages 0 there, so
    the SUM leaves each rank's request intact), and every rank applies the same max to
    its own capacity. A site whose slot is not in the window yet is not staged and keeps
    its compiled default until the window catches up -- one recompute cycle, never a
    silently unreduced slot. ``auto_grow=True`` keeps the immediate local growth for the
    ``lag=0`` ``flush_slice`` path, whose element count is ``vec_len`` regardless of
    capacity.

    Equal element counts are necessary but not sufficient: slot ``i`` must also hold the
    SAME site on every rank, or the SUM silently mixes different layers' routings. The
    caller therefore stages a per-site identity tag (``extract(..., tag=...)``) and checks
    ``slot_identity_ok()`` on the reduced sum before consuming a sample. Each flush also
    stages this rank's per-tag verdict into the slot's flag lane (``_stage_impure_flags``);
    the reduced flag (``window_impure_flagged``) is rank-identical, so the buffer-wide
    refusal does not depend on which sites THIS rank happens to own.
    """

    def __init__(self, sym_buffer, capacity: int = 256, *, auto_grow: bool = False):
        import torch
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
        # The SUM lands here, never in _gpu: reducing in place would leave the reduced sum
        # staged for the next flush, so a slot that is not re-extracted every round (a site
        # only some ranks call) accumulates its own contribution once per flush and both
        # its features and its identity lanes drift/overflow.
        self._red = torch.zeros(self._total_elems(), dtype=torch.int32, device=dev)
        # zeros, not empty: lag=0 reduces only a feature slice, so the identity lanes must
        # read as "nothing staged" (zero) rather than as uninitialized heap garbage.
        self._cpu = torch.zeros(self._total_elems(), dtype=torch.int32, device="cpu",
                                pin_memory=is_cuda)
        self._event = _make_event(torch, is_cuda)
        self._extract_event = _make_event(torch, is_cuda) if self._stream is not None else None
        self._side_inflight = False
        # Bumped by every flush: the reduced identity lanes only change then, so a caller
        # can cache its buffer-wide purity verdict per generation instead of per step.
        self._gen = 0
        # Largest window band this rank needs but cannot stage yet (auto_grow=False).
        self._pending_band = 0
        self._ctrl_gen = -1
        # Device-resident staging sources. Building one from a Python list per sample is a
        # pageable H2D copy, which blocks the host until the stream drains; with a full
        # launch queue that turns every sample into a pipeline bubble. Both payloads are
        # constant (a site's tag, a rank's window request), so build once and copy D2D.
        self._tag_src_cache: Dict[Any, Any] = {}
        self._ctrl_src_cache: Dict[int, Any] = {}
        self._flag_src_cache: Dict[int, Any] = {}
        # What is already staged in _gpu. Nothing else writes the tag / request regions
        # (the SUM lands in _red), so a constant payload only has to be copied when it
        # changes. Each copy is a separate launch on the MAIN stream between persistent
        # MegaMoE kernels, which claim every SM -- so a per-sample copy is a GPU bubble,
        # not a free few-byte write. Cleared by _grow, which reallocates _gpu.
        self._staged_tag: Dict[int, Any] = {}
        self._staged_band: Optional[int] = None
        # Same contract for the per-slot "found mixed" flag lane: _gpu starts zeroed, so a
        # slot absent from this dict already holds flag 0 and needs no copy.
        self._staged_flag: Dict[int, int] = {}

    def _total_elems(self) -> int:
        return self.capacity * (self.vec_len + TAG_LANES) + self.world

    def _tag_base(self) -> int:
        return self.capacity * self.vec_len

    def _ctrl_base(self) -> int:
        return self.capacity * (self.vec_len + TAG_LANES)

    def _band(self) -> int:
        return self.capacity.bit_length() - 1

    def _grow(self, min_capacity: int) -> None:
        import torch
        self.wait_if_side_inflight()
        if not self._event.query():
            self._event.synchronize()
        # The collective covers the whole allocation, so its size must be a function of the
        # requested slot count alone -- not of how many times this rank happened to grow.
        new_cap = max(self.capacity, 1 << (max(1, int(min_capacity)) - 1).bit_length())
        old_tag_base = self._tag_base()
        self.capacity = new_cap
        new_gpu = torch.zeros(self._total_elems(), dtype=torch.int32, device=self._device)
        new_red = torch.zeros(self._total_elems(), dtype=torch.int32, device=self._device)
        new_cpu = torch.zeros(self._total_elems(), dtype=torch.int32, device="cpu",
                              pin_memory=self._is_cuda)
        n_prev = self._active_sites * self.vec_len
        if n_prev > 0:
            new_gpu[:n_prev].copy_(self._gpu[:n_prev])
            new_cpu[:n_prev].copy_(self._cpu[:n_prev])
        n_tag = self._active_sites * TAG_LANES
        if n_tag > 0:
            new_gpu[self._tag_base():self._tag_base() + n_tag].copy_(
                self._gpu[old_tag_base:old_tag_base + n_tag])
            new_cpu[self._tag_base():self._tag_base() + n_tag].copy_(
                self._cpu[old_tag_base:old_tag_base + n_tag])
        self._gpu = new_gpu
        self._red = new_red
        self._cpu = new_cpu
        # New allocation: the request region is zeroed and the tag region was moved, so
        # both payloads must be staged again on the next sample.
        self._staged_tag.clear()
        self._staged_band = None
        # The copied slots' flag lanes moved with the tag region, so their staged values
        # stay truthful; every other slot is zero in the new allocation (the dict default).
        self._staged_flag = {i: f for i, f in self._staged_flag.items()
                             if i < self._active_sites}

    def wait_if_side_inflight(self) -> None:
        """Ensure any side-stream collective finished before persistent MegaMoE claims all SMs."""
        if not self._side_inflight:
            return
        if self._event.query():
            self._side_inflight = False
            return
        if self._stream is not None:
            import torch
            torch.cuda.current_stream(self._device).wait_event(self._event)
        else:
            self._event.synchronize()
        self._side_inflight = False

    def _ctrl_max_band(self) -> int:
        """Largest window band any rank asked for in the last reduced flush (rank-identical)."""
        base = self._ctrl_base()
        lanes = self._cpu[base:base + self.world]
        vals = lanes.tolist() if hasattr(lanes, "tolist") else list(lanes)
        return max((int(v).bit_length() - 1 for v in vals if int(v) > 0), default=0)

    def _agree_window(self) -> None:
        """Apply the growth every rank agreed on in the PREVIOUS flush, before staging.

        Both inputs are rank-identical -- the reduced request lanes and the current
        capacity (same initial constant, same monotone update) -- so every rank reaches
        the same window before the next collective. A local request never grows the
        window directly: that is exactly what made the element counts diverge.
        """
        if self._ctrl_gen == self._gen:
            return
        self._ctrl_gen = self._gen
        if not self._event.query():
            self._event.synchronize()
        self._side_inflight = False
        band = self._ctrl_max_band()
        if band > self._band():
            self._grow(1 << band)

    def _ctrl_src(self, band: int):
        """This rank's window-request lanes, resident on the staging device.

        One entry per band (a handful over a run), so the steady state copies an existing
        device tensor instead of uploading a freshly built Python list.
        """
        import torch
        lanes = [0] * self.world
        lanes[self.rank] = 1 << band
        if not hasattr(torch, "tensor"):
            return lanes
        src = self._ctrl_src_cache.get(band)
        if src is None:
            src = torch.tensor(lanes, dtype=torch.int32, device=self._device)
            self._ctrl_src_cache[band] = src
        return src

    def _stage_ctrl(self) -> None:
        """Ask for the window this rank needs, in the lane only this rank writes."""
        band = max(self._band(), self._pending_band)
        self._pending_band = 0
        if self._staged_band == band:
            return
        base = self._ctrl_base()
        self._gpu[base:base + self.world].copy_(self._ctrl_src(band))
        self._staged_band = band

    def _tag_src(self, tag):
        """A site's identity lanes, resident on the staging device (built once per site)."""
        import torch
        vals = [int(v) for v in tag]
        if not hasattr(torch, "tensor"):
            return vals
        key = tuple(vals)
        src = self._tag_src_cache.get(key)
        if src is None:
            src = torch.tensor(vals, dtype=torch.int32, device=self._device)
            self._tag_src_cache[key] = src
        return src

    def _flag_src(self, flag: int):
        """One slot's "found mixed" flag, resident on the staging device (built once)."""
        import torch
        if not hasattr(torch, "tensor"):
            return [flag]
        src = self._flag_src_cache.get(flag)
        if src is None:
            src = torch.tensor([flag], dtype=torch.int32, device=self._device)
            self._flag_src_cache[flag] = src
        return src

    def extract(self, idx: int, sym_buffer, num_tokens: int, tag=None) -> bool:
        """Stage one site's local vector and identity tag. ``False`` = slot not in the window.

        With ``auto_grow=False`` the window is rank-identical and grows only from the
        reduced request, so a slot outside it is NOT staged: the caller keeps its compiled
        default for that site until the window catches up (one recompute cycle).
        """
        if not self._auto_grow:
            self._agree_window()
        if idx >= self.capacity:
            if self._auto_grow or self.world <= 1:
                self._grow(idx + 1)
            elif tag is None:
                raise RuntimeError(f"BatchedFeaturePipeline capacity {self.capacity} exceeded")
            else:
                self._pending_band = max(self._pending_band, int(idx).bit_length())
                return False
        self.wait_if_side_inflight()
        if idx + 1 > self._active_sites:
            self._active_sites = idx + 1
        sl = self._gpu[idx * self.vec_len:(idx + 1) * self.vec_len]
        extract_routing_vec(sym_buffer, int(num_tokens), self.num_experts, self.world, self.rank, sl)
        if tag is not None:
            key = tuple(int(v) for v in tag)
            if self._staged_tag.get(idx) != key:
                base = self._tag_base() + idx * TAG_LANES
                # identity occupies the first IDENTITY_LANES of the slot; the trailing flag
                # lane is staged by _stage_impure_flags at flush time, not here.
                self._gpu[base:base + IDENTITY_LANES].copy_(self._tag_src(tag))
                self._staged_tag[idx] = key
        return True

    def slot_identity_ok(self, idx: int, tag) -> bool:
        """Did every rank that used slot ``idx`` put the SAME site there?

        Reads the reduced identity lanes, which are rank-identical. A slot is *pure* when
        its sum is an integer multiple of this rank's tag, the same multiple in both
        lanes: every rank that used the slot put the same site there. ``m < world`` just
        means some ranks never call that site (a site first seen mid-run on one rank),
        which leaves the sum partial but not mixed -- the caller decides what to do with
        that; a slot nobody staged reads as zero and is pure by definition.

        Both lanes live in ``[B, 2B)`` (see ``periodic._site_tag``), so for EP2 a sum of
        two DIFFERENT tags can never be a multiple of either: ``t0 + t1 == m * t0`` forces
        ``t1 == (m-1) * t0``, and only ``m == 2`` keeps ``t1`` inside the range, i.e.
        ``t1 == t0``. For larger EP a mixed sum would have to pass in BOTH independent
        lanes at once. This per-tag check is exact for the slots THIS rank owns; the
        buffer-wide verdict additionally reads the reduced flag lane
        (``window_impure_flagged``) so a slot mixed for one rank is refused on ALL ranks,
        not only on the ranks that happen to have a site there.
        """
        if tag is None:
            return True
        if idx >= self.capacity:
            return False  # slot outside the reduced window: nothing staged, nothing to verify
        if not self._event.query():
            self._event.synchronize()
        self._side_inflight = False
        base = self._tag_base() + idx * TAG_LANES
        lanes = self._cpu[base:base + IDENTITY_LANES]
        got = lanes.tolist() if hasattr(lanes, "tolist") else list(lanes)
        want = tag.tolist() if hasattr(tag, "tolist") else list(tag)
        if len(got) != IDENTITY_LANES or len(want) != IDENTITY_LANES:
            return True
        if not any(got) or not any(want):
            return True  # no identity staged (e.g. lag=0 never reduces the lanes)
        return _tag_multiple(got, want)

    def _stage_impure_flags(self) -> None:
        """Stage this rank's per-slot "found mixed" flag into the slot's trailing lane.

        A rank flags slot ``i`` when its OWN identity tag for that slot fails to validate
        the PREVIOUS flush's reduced identity lanes (the exact per-tag check). The flag
        rides the SAME all_reduce (SUM), so after the flush every rank reads the same
        per-slot count of ranks that flagged it. ``window_impure_flagged`` then refuses the
        buffer on EVERY rank when any count is nonzero -- including ranks that own no site
        in that slot, and including the coincidence where a mixed sum looks like a clean
        multiple of some valid tag (the owner's per-tag check still catches it and the flag
        propagates it). Slots this rank never staged carry a zero tag and are not flagged.

        Both regions are read in ONE bulk copy per flush: a per-slot ``.tolist()`` on the
        device-resident staging buffer would be ``capacity`` separate D2H syncs on the
        recompute step. The flag payload is device-resident and copied only when the value
        changes, for the same reason the identity tag and the window request are (see
        ``_tag_src`` / ``_stage_ctrl``): a per-flush upload or copy is a launch on the main
        stream between persistent MegaMoE kernels, i.e. a GPU bubble.
        """
        base = self._tag_base()
        n = self.capacity * TAG_LANES
        staged = self._gpu[base:base + n]
        reduced = self._cpu[base:base + n]
        sv = staged.tolist() if hasattr(staged, "tolist") else list(staged)
        rv = reduced.tolist() if hasattr(reduced, "tolist") else list(reduced)
        for i in range(self.capacity):
            o = i * TAG_LANES
            t = sv[o:o + IDENTITY_LANES]
            g = rv[o:o + IDENTITY_LANES]
            flag = 0
            if (len(t) == IDENTITY_LANES and len(g) == IDENTITY_LANES
                    and any(t) and any(g) and not _tag_multiple(g, t)):
                flag = 1
            if self._staged_flag.get(i, 0) == flag:
                continue
            self._gpu[base + o + IDENTITY_LANES:base + o + TAG_LANES].copy_(self._flag_src(flag))
            self._staged_flag[i] = flag

    def window_impure_flagged(self) -> bool:
        """Did ANY rank flag ANY slot as mixed in the last reduced flush? (rank-identical)

        Reads only the reduced flag lanes, which are the SAME on every rank, so the
        buffer-wide refusal cannot diverge when the ranks own different site sets. This is
        the cross-rank propagation of each owner's exact per-tag verdict; it does not rely
        on guessing purity from the summed identity lanes.
        """
        if not self._event.query():
            self._event.synchronize()
        self._side_inflight = False
        base = self._tag_base()
        n = self.capacity * TAG_LANES
        lanes = self._cpu[base:base + n]
        vals = lanes.tolist() if hasattr(lanes, "tolist") else list(lanes)
        for i in range(self.capacity):
            j = i * TAG_LANES + IDENTITY_LANES
            if j >= len(vals):
                break  # flag region absent from a short reduced copy: nothing flagged
            if int(vals[j]) > 0:
                return True
        return False

    def _active_buffers(self):
        # The collective window must be rank-independent. ``_active_sites`` counts only the
        # sites THIS rank extracted, so sizing the all-reduce by it makes ranks that register
        # different site sets (a one-off probe, a skipped layer, a site first seen mid-run)
        # reduce different element counts, which NCCL does not tolerate. The whole allocation
        # is reduced instead; slots no rank uses are zero on every rank, so the sums are unchanged.
        return self._gpu, self._cpu

    def flush_async(self, group) -> None:
        """Offload one batched ``all_reduce`` + async D2H to ``self._stream`` (if CUDA)."""
        import torch
        import torch.distributed as dist
        # The window may only grow from the PREVIOUS flush's reduced request, and reading
        # it needs that flush's D2H complete. It ran RECOMPUTE_N steps ago, so this is a
        # query, not a wait, on the steady-state path.
        if not self._event.query():
            self._event.synchronize()
        self._side_inflight = False
        self._agree_window()
        self._stage_ctrl()
        self._stage_impure_flags()
        g_buf, c_buf = self._active_buffers()
        r_buf = self._red
        self._gen += 1
        if self._stream is not None:
            self._extract_event.record()
            self._stream.wait_event(self._extract_event)
            with torch.cuda.stream(self._stream):
                r_buf.copy_(g_buf)
                if self.world > 1:
                    dist.all_reduce(r_buf, op=dist.ReduceOp.SUM, group=group)
                c_buf.copy_(r_buf, non_blocking=True)
                self._event.record(self._stream)
            self._side_inflight = True
        else:
            r_buf.copy_(g_buf)
            if self.world > 1:
                dist.all_reduce(r_buf, op=dist.ReduceOp.SUM, group=group)
            c_buf.copy_(r_buf, non_blocking=True)
            self._event.record()

    def flush(self, group) -> None:
        import torch.distributed as dist
        # Re-recording _event on the caller's stream would hide a side-stream copy that
        # is still writing _cpu, and would all-reduce the staging buffer concurrently with it.
        self.wait_if_side_inflight()
        if not self._event.query():
            self._event.synchronize()
        self._agree_window()
        self._stage_ctrl()
        self._stage_impure_flags()
        g_buf, c_buf = self._active_buffers()
        r_buf = self._red
        self._gen += 1
        r_buf.copy_(g_buf)
        if self.world > 1:
            dist.all_reduce(r_buf, op=dist.ReduceOp.SUM, group=group)
        c_buf.copy_(r_buf, non_blocking=True)
        self._event.record()
        self._side_inflight = False

    def flush_slice(self, idx: int, group) -> None:
        """All-reduce + D2H copy a single site slice (used when ``lag=0`` synchronous mode)."""
        import torch.distributed as dist
        self.wait_if_side_inflight()
        lo, hi = idx * self.vec_len, (idx + 1) * self.vec_len
        r_sl = self._red[lo:hi]
        self._gen += 1
        r_sl.copy_(self._gpu[lo:hi])
        if self.world > 1:
            dist.all_reduce(r_sl, op=dist.ReduceOp.SUM, group=group)
        self._cpu[lo:hi].copy_(r_sl, non_blocking=True)
        self._event.record()
        self._side_inflight = False

    def cpu_slice(self, idx: int):
        if not self._event.query():
            self._event.synchronize()
        self._side_inflight = False
        return self._cpu[idx * self.vec_len:(idx + 1) * self.vec_len]

    def site_rows_sum(self, idx: int) -> int:
        sl = self.cpu_slice(idx)
        if hasattr(sl, "sum") and hasattr(sl, "scatter_add_"):
            return int(sl[:self.num_experts].sum().item())
        vals = sl.tolist() if hasattr(sl, "tolist") else list(sl)
        return int(sum(vals[:self.num_experts]))

    def rows(self, idx: int, bms: Tuple[int, ...]) -> List[List[int]]:
        return reduce_routing_vec(self.cpu_slice(idx), self.num_experts, self.world, bms)
