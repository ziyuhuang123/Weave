"""Fixed-lag routing tracker, CUDA helper events and identity-tag utilities."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

_FEATURES_MODULE: Any = None


def _mod():
    return _FEATURES_MODULE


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
        mod = _mod()
        self._slots: Tuple[_RingSlot, ...] = tuple(
            _RingSlot(
                gpu=torch.zeros(self.vec_len, dtype=torch.int32, device=dev),
                cpu=torch.empty(self.vec_len, dtype=torch.int32, device="cpu", pin_memory=is_cuda),
                event=mod._make_event(torch, is_cuda),
                extract_event=mod._make_event(torch, is_cuda) if self._stream is not None else None,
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
        rows = _mod().reduce_routing_vec(prev.cpu, self.num_experts, self.world, bms)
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

        _mod().extract_routing_vec(
            sym_buffer, int(num_tokens), self.num_experts, self.world, self.rank, cur.gpu)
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

        _mod().extract_routing_vec(
            sym_buffer, int(num_tokens), self.num_experts, self.world, self.rank, cur.gpu)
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
        return _mod().reduce_routing_vec(cpu_vec, self.num_experts, self.world, bms), age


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
    streams = _mod()._SIDE_STREAMS
    stream = streams.get(key)
    if stream is None:
        stream = torch_mod.cuda.Stream(device=dev)
        streams[key] = stream
    return stream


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
