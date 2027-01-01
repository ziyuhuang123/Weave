"""Opt-in asynchronous packed-table routing on the feature pipeline's side stream.

Build with WEAVE_BUILD_CUDA_PICKER=1 and set WEAVE_CUDA_PICKER=1 before import.
For gfx942 EP8, use WEAVE_BUILD_HIP_PICKER=1 and WEAVE_HIP_PICKER=1.
Only deferred, unscaled samples participate. No extra collective or
host wait. CPU decisions retain precedence for rescaling and measured plans.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..costmodel import _model_deploy_doc as abi
from ._features_pipeline import IDENTITY_LANES, TAG_LANES
from ._periodic_helpers import _fixed_reference

_HOPPER = (abi.HW_FLAG_PER_EXPERT | abi.HW_FLAG_ADDITIVE_RELOAD |
           abi.HW_FLAG_UNIFIED_TILE | abi.HW_FLAG_SYM_EPI_OVERLAP)


@dataclass
class _Slot:
    loaded: Any
    table: Any
    stream: Any
    picker: Any
    idx_gpu: Any
    scores_gpu: Any
    idx_cpu: Any
    scores_cpu: Any
    step: int = -1
    gen: int = -1
    ready_gen: int = -1
    tokens: int = 0
    guard: float = 0.
    ref_bm: int = -1


def _supported(table, pipe, loaded):
    if (table.layout != "fixed" or getattr(table, "curve_buf", None) is not None
            or (table.world, table.epr * table.world) != (pipe.world, pipe.num_experts)
            or not 0 < table.num_variants <= 128
            or table.num_variants != len(loaded.variant_list)):
        return False
    flags = table.meta_buf[abi.HW_META_HEADER + 2::abi.HW_META_STRIDE]
    return len(flags) == table.num_variants and all(
        f in (0, _HOPPER, _HOPPER | abi.HW_FLAG_SPLIT) for f in flags)


def _request_buffers(pipe):
    torch = pipe._torch
    # Allocate device outputs on the stream on which they will be consumed.
    with torch.cuda.stream(pipe._stream):
        idx_gpu = torch.empty(1, dtype=torch.int32, device=pipe._device)
        scores_gpu = torch.empty(2, dtype=torch.float64, device=pipe._device)
    idx_cpu = torch.empty(1, dtype=torch.int32, device="cpu", pin_memory=True)
    scores_cpu = torch.empty(2, dtype=torch.float64, device="cpu", pin_memory=True)
    return idx_gpu, scores_gpu, idx_cpu, scores_cpu


def register(pipe, loaded, idx, step, tokens, cap, *, cuda=True, hip=False):
    """Called only after a successful deferred extract, never before the MoE launch."""
    torch = pipe._torch
    if (pipe.world not in (4, 8) or not pipe.world <= pipe.num_experts <= 512
            or pipe.num_experts % pipe.world or not pipe._is_cuda or pipe._stream is None
            or torch.cuda.is_current_stream_capturing()):
        return
    hwm = getattr(loaded, "hwmodel", None)
    if hwm is None:
        return
    rocm = bool(getattr(torch.version, "hip", None))
    if rocm:
        if not hip or pipe.world != 8:
            return
    else:
        if not cuda or abi._CPP_HW_VEC is None:
            return
        from .. import _C
        factory = getattr(_C, "_FixedRoutingPicker", None)
        if factory is None:
            return
    guard = float(hwm.get("guard_residual", 0.0))
    if not math.isfinite(guard) or guard < 0 or (rocm and guard > 1):
        return
    table, block = _fixed_reference(loaded, pipe.num_experts, pipe.world, tokens, cap)
    slots = pipe._fixed_slots
    slot = slots.get(idx)
    if (slot is None or slot.loaded is not loaded or slot.table is not table
            or slot.stream is not pipe._stream):
        if rocm:
            from . import _hip_picker
            if (table.layout != "tiered5" or table.world != 8
                    or table.epr * 8 != pipe.num_experts or not 1 <= len(table.bms) <= 8
                    or not 0 < table.num_variants <= 128 or table.num_variants != len(loaded.variant_list)
                    or not _hip_picker.available(pipe)):
                return
        elif not _supported(table, pipe, loaded):
            return
        picker = next((s.picker for s in slots.values()
                       if s.table is table and s.stream is pipe._stream), None)
        if picker is None:
            # Upload once per immutable table, on its owning stream.
            with torch.cuda.stream(pipe._stream):
                if rocm:
                    picker = _hip_picker.HipPicker(pipe, table)
                else:
                    picker = factory(pipe._device.index, pipe.num_experts, pipe.world,
                                     table.default_idx, list(table.bms), list(table.params_buf),
                                     list(table.meta_buf), list(table.adtab_buf))
        slots[idx] = slot = _Slot(loaded, table, pipe._stream, picker, *_request_buffers(pipe))
    slot.step, slot.gen, slot.ready_gen = step, pipe._gen + 1, -1
    slot.tokens, slot.guard, slot.ref_bm = tokens, guard, -1 if block is None else block


def after_all_reduce(pipe, reduced):
    """Both flush paths record the feature-ready event *after* these copies."""
    torch = pipe._torch
    if (reduced is not pipe._red or pipe._stream is None
            or torch.cuda.current_stream(pipe._device) != pipe._stream
            or torch.cuda.is_current_stream_capturing()):
        return
    for idx, slot in pipe._fixed_slots.items():
        if (slot.gen != pipe._gen or slot.ready_gen != -1
                or slot.stream is not pipe._stream or idx >= pipe._active_sites):
            continue
        lo = idx * pipe.vec_len
        slot.picker.run(reduced[lo:lo + pipe.vec_len], slot.ref_bm, slot.guard, 1.,
                        slot.idx_gpu, slot.scores_gpu)
        slot.idx_cpu.copy_(slot.idx_gpu, non_blocking=True)
        slot.scores_cpu.copy_(slot.scores_gpu, non_blocking=True)
        slot.ready_gen = pipe._gen


def select(pipe, st, loaded, tokens, cap):
    """Only called for a fresh, pure, host-ready sample in the unscaled bin."""
    slot = getattr(pipe, "_fixed_slots", {}).get(st.idx)
    if (slot is None or slot.gen != pipe._gen or slot.ready_gen != pipe._gen
            or slot.step != st.used or st.used != st.sampled or slot.tokens != tokens
            or slot.stream is not pipe._stream
            or pipe._event_ready_gen != pipe._gen or pipe._event_ready_obj is not pipe._event
            or slot.loaded is not loaded or slot.table is not st.vec_table or slot.guard != st.vec_guard):
        return None
    slot.ready_gen = -1
    # The ordinary purity check accepts partial participation. Only use the
    # accelerator when every rank staged the same identity in this slot.
    start = pipe._tag_base() + st.idx * TAG_LANES
    lanes = pipe._host_view()
    if lanes is None:
        lanes = pipe._cpu
    if any(int(lanes[start + i]) != pipe.world * st.tag[i] for i in range(IDENTITY_LANES)):
        return None
    table, block = _fixed_reference(loaded, pipe.num_experts, pipe.world, tokens, cap)
    if table is not slot.table or slot.ref_bm != (-1 if block is None else block):
        return None
    choice, prediction = int(slot.idx_cpu[0]), float(slot.scores_cpu[0])
    if not 0 <= choice < table.num_variants or not math.isfinite(prediction):
        return None
    return choice, prediction, table.names[choice]
