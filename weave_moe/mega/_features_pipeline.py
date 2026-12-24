"""Staging, flush and extraction helpers for ``BatchedFeaturePipeline``."""
from __future__ import annotations

from typing import Any

_FEATURES_MODULE: Any = None

# Lanes per slot appended after the feature region: identity lanes plus one mixed flag.
IDENTITY_LANES = 2
TAG_LANES = IDENTITY_LANES + 1


def _mod():
    return _FEATURES_MODULE


def ensure_host_ready(pipe) -> None:
    """Wait for host-visible D2H completion at most once per flush generation."""
    if pipe._event_ready_gen == pipe._gen and pipe._event_ready_obj is pipe._event:
        pipe._side_inflight = False
        return
    if not pipe._event.query():
        pipe._event.synchronize()
    pipe._event_ready_gen = pipe._gen
    pipe._event_ready_obj = pipe._event
    pipe._side_inflight = False


def grow(pipe, min_capacity: int) -> None:
    import torch
    pipe.wait_if_side_inflight()
    pipe._ensure_host_ready()
    new_cap = max(pipe.capacity, 1 << (max(1, int(min_capacity)) - 1).bit_length())
    old_tag_base = pipe._tag_base()
    pipe.capacity = new_cap
    new_gpu = torch.zeros(pipe._total_elems(), dtype=torch.int32, device=pipe._device)
    new_red = torch.zeros(pipe._total_elems(), dtype=torch.int32, device=pipe._device)
    new_cpu = torch.zeros(pipe._total_elems(), dtype=torch.int32, device="cpu",
                          pin_memory=pipe._is_cuda)
    n_prev = pipe._active_sites * pipe.vec_len
    if n_prev > 0:
        new_gpu[:n_prev].copy_(pipe._gpu[:n_prev])
        new_cpu[:n_prev].copy_(pipe._cpu[:n_prev])
    n_tag = pipe._active_sites * TAG_LANES
    if n_tag > 0:
        new_gpu[pipe._tag_base():pipe._tag_base() + n_tag].copy_(
            pipe._gpu[old_tag_base:old_tag_base + n_tag])
        new_cpu[pipe._tag_base():pipe._tag_base() + n_tag].copy_(
            pipe._cpu[old_tag_base:old_tag_base + n_tag])
    pipe._gpu = new_gpu
    pipe._red = new_red
    pipe._cpu = new_cpu
    pipe._refresh_cpu_view()
    pipe._staged_tag = {i: t for i, t in pipe._staged_tag.items()
                        if i < pipe._active_sites}
    pipe._staged_band = None
    pipe._staged_flag = {i: f for i, f in pipe._staged_flag.items()
                         if i < pipe._active_sites}
    pipe._slot_views.clear()


def wait_if_side_inflight(pipe) -> None:
    """Ensure any side-stream collective finished before persistent MegaMoE claims all SMs."""
    if not pipe._side_inflight:
        return
    if pipe._event_ready_gen == pipe._gen and pipe._event_ready_obj is pipe._event:
        pipe._side_inflight = False
        return
    wait_ev = _mod()._CPP_WAIT_EV
    if pipe._stream is not None and wait_ev is not None:
        ev_ptr = getattr(pipe._event, "cuda_event", 0)
        if ev_ptr:
            if wait_ev(ev_ptr):
                pipe._event_ready_gen = pipe._gen
                pipe._event_ready_obj = pipe._event
            pipe._side_inflight = False
            return
    if pipe._event.query():
        pipe._event_ready_gen = pipe._gen
        pipe._event_ready_obj = pipe._event
        pipe._side_inflight = False
        return
    if pipe._stream is not None:
        # GPU-side stream wait orders subsequent kernels but does NOT prove
        # host visibility of ``_cpu``; leave ``_event_ready_gen`` unset.
        pipe._torch.cuda.current_stream(pipe._device).wait_event(pipe._event)
    else:
        pipe._event.synchronize()
        pipe._event_ready_gen = pipe._gen
        pipe._event_ready_obj = pipe._event
    pipe._side_inflight = False


def ctrl_max_band(pipe) -> int:
    """Largest window band any rank asked for in the last reduced flush (rank-identical)."""
    base = pipe._ctrl_base()
    mv = pipe._host_view()
    if mv is not None:
        vmax = max(mv[base:base + pipe.world], default=0)
        return (int(vmax).bit_length() - 1) if vmax > 0 else 0
    lanes = pipe._cpu[base:base + pipe.world]
    if hasattr(lanes, "max") and hasattr(lanes, "scatter_add_"):
        vmax = int(lanes.max().item()) if lanes.numel() else 0
        return (vmax.bit_length() - 1) if vmax > 0 else 0
    vals = lanes.tolist() if hasattr(lanes, "tolist") else list(lanes)
    return max((int(v).bit_length() - 1 for v in vals if int(v) > 0), default=0)


def agree_window(pipe) -> None:
    """Apply the growth every rank agreed on in the previous flush, before staging."""
    if pipe._ctrl_gen == pipe._gen:
        return
    pipe._ctrl_gen = pipe._gen
    pipe._ensure_host_ready()
    band = pipe._ctrl_max_band()
    if band > pipe._band():
        pipe._grow(1 << band)


def ctrl_src(pipe, band: int):
    """This rank's window-request lanes, resident on the staging device."""
    import torch
    lanes = [0] * pipe.world
    lanes[pipe.rank] = 1 << band
    if not hasattr(torch, "tensor"):
        return lanes
    src = pipe._ctrl_src_cache.get(band)
    if src is None:
        src = torch.tensor(lanes, dtype=torch.int32, device=pipe._device)
        pipe._ctrl_src_cache[band] = src
    return src


def stage_ctrl(pipe) -> None:
    """Ask for the window this rank needs, in the lane only this rank writes."""
    band = max(pipe._band(), pipe._pending_band)
    pipe._pending_band = 0
    if pipe._staged_band == band:
        return
    base = pipe._ctrl_base()
    pipe._gpu[base:base + pipe.world].copy_(pipe._ctrl_src(band))
    pipe._staged_band = band


def tag_src(pipe, tag):
    """A site's identity lanes, resident on the staging device (built once per site)."""
    import torch
    vals = [int(v) for v in tag]
    if not hasattr(torch, "tensor"):
        return vals
    key = tuple(vals)
    src = pipe._tag_src_cache.get(key)
    if src is None:
        src = torch.tensor(vals, dtype=torch.int32, device=pipe._device)
        pipe._tag_src_cache[key] = src
    return src


def flag_src(pipe, flag: int):
    """One slot's "found mixed" flag, resident on the staging device (built once)."""
    import torch
    if not hasattr(torch, "tensor"):
        return [flag]
    src = pipe._flag_src_cache.get(flag)
    if src is None:
        src = torch.tensor([flag], dtype=torch.int32, device=pipe._device)
        pipe._flag_src_cache[flag] = src
    return src


def extract(pipe, idx: int, sym_buffer, num_tokens: int, tag=None) -> bool:
    """Stage one site's local vector and identity tag. ``False`` = slot not in the window."""
    if not pipe._auto_grow:
        pipe._agree_window()
    if idx >= pipe.capacity:
        if pipe._auto_grow or pipe.world <= 1:
            pipe._grow(idx + 1)
        elif tag is None:
            raise RuntimeError(f"BatchedFeaturePipeline capacity {pipe.capacity} exceeded")
        else:
            pipe._pending_band = max(pipe._pending_band, int(idx).bit_length())
            return False
    pipe.wait_if_side_inflight()
    if idx + 1 > pipe._active_sites:
        pipe._active_sites = idx + 1
    sl = pipe._slot_views.get(idx)
    if sl is None:
        sl = pipe._gpu[idx * pipe.vec_len:(idx + 1) * pipe.vec_len]
        pipe._slot_views[idx] = sl
    _mod().extract_routing_vec(
        sym_buffer, int(num_tokens), pipe.num_experts, pipe.world, pipe.rank, sl)
    if tag is not None:
        key = tuple(int(v) for v in tag)
        if pipe._staged_tag.get(idx) != key:
            base = pipe._tag_base() + idx * TAG_LANES
            pipe._gpu[base:base + IDENTITY_LANES].copy_(pipe._tag_src(tag))
            pipe._staged_tag[idx] = key
    return True


def slot_identity_ok(pipe, idx: int, tag) -> bool:
    """Did every rank that used slot ``idx`` put the SAME site there?"""
    if tag is None:
        return True
    if idx >= pipe.capacity:
        return False
    pipe._ensure_host_ready()
    base = pipe._tag_base() + idx * TAG_LANES
    mv = pipe._host_view()
    if mv is not None:
        got = [int(mv[base + j]) for j in range(IDENTITY_LANES)]
    else:
        lanes = pipe._cpu[base:base + IDENTITY_LANES]
        got = lanes.tolist() if hasattr(lanes, "tolist") else list(lanes)
    want = tag.tolist() if hasattr(tag, "tolist") else list(tag)
    if len(got) != IDENTITY_LANES or len(want) != IDENTITY_LANES:
        return True
    if not any(got) or not any(want):
        return True
    return _mod()._tag_multiple(got, want)


def stage_impure_flags(pipe) -> None:
    """Stage this rank's per-slot "found mixed" flag into the slot's trailing lane."""
    if not pipe._staged_tag:
        return
    base = pipe._tag_base()
    mv = pipe._host_view()
    if mv is not None:
        rv = mv[base:base + pipe._active_sites * TAG_LANES]
    else:
        reduced = pipe._cpu[base:base + pipe._active_sites * TAG_LANES]
        rv = reduced.tolist() if hasattr(reduced, "tolist") else list(reduced)
    tag_multiple = _mod()._tag_multiple
    for i, tag in pipe._staged_tag.items():
        o = i * TAG_LANES
        t = tag * IDENTITY_LANES if len(tag) == 1 else tag
        g = rv[o:o + IDENTITY_LANES]
        flag = 0
        if (len(t) == IDENTITY_LANES and len(g) == IDENTITY_LANES
                and any(t) and any(g) and not tag_multiple(g, t)):
            flag = 1
        if pipe._staged_flag.get(i, 0) == flag:
            continue
        pipe._gpu[base + o + IDENTITY_LANES:base + o + TAG_LANES].copy_(pipe._flag_src(flag))
        pipe._staged_flag[i] = flag


def window_impure_flagged(pipe) -> bool:
    """Did ANY rank flag ANY slot as mixed in the last reduced flush? (rank-identical)"""
    pipe._ensure_host_ready()
    base = pipe._tag_base()
    n = pipe.capacity * TAG_LANES
    mv = pipe._host_view()
    if mv is not None:
        flags = mv[base + IDENTITY_LANES:base + n:TAG_LANES]
        return bool(len(flags) and max(flags) > 0)
    lanes = pipe._cpu[base:base + n]
    if hasattr(lanes, "scatter_add_") and hasattr(lanes, "numel"):
        flags = lanes[IDENTITY_LANES::TAG_LANES]
        return bool(flags.numel() and int(flags.max().item()) > 0)
    vals = lanes.tolist() if hasattr(lanes, "tolist") else list(lanes)
    for i in range(pipe.capacity):
        j = i * TAG_LANES + IDENTITY_LANES
        if j >= len(vals):
            break
        if int(vals[j]) > 0:
            return True
    return False


def active_buffers(pipe):
    return pipe._gpu, pipe._cpu


def all_reduce_sum(pipe, r_buf, group) -> None:
    """Enqueue a SUM all-reduce on the current stream with minimal Python overhead."""
    import torch.distributed as dist
    pg_type = getattr(dist, "ProcessGroup", None)
    if pg_type is not None and isinstance(group, pg_type):
        opts = getattr(pipe, "_ar_opts", None)
        if opts is None:
            opts = dist.AllreduceOptions()
            opts.reduceOp = dist.ReduceOp.SUM
            pipe._ar_opts = opts
        work = group.allreduce([r_buf], opts)
        work.wait()
        return
    dist.all_reduce(r_buf, op=dist.ReduceOp.SUM, group=group)


def is_gloo_group(pipe, group) -> bool:
    try:
        import torch.distributed as dist
        get_backend = dist.get_backend
        cached = getattr(pipe, "_gloo_cache", None)
        if cached is not None and cached[0] is group and cached[1] is get_backend:
            return cached[2]
        is_gloo = str(get_backend(group)).lower() == "gloo"
        pipe._gloo_cache = (group, get_backend, is_gloo)
        return is_gloo
    except Exception:
        return False


def flush_async(pipe, group) -> None:
    """Offload one batched ``all_reduce`` + async D2H to ``pipe._stream`` (if CUDA)."""
    torch = pipe._torch
    pipe._ensure_host_ready()
    pipe._agree_window()
    pipe._stage_ctrl()
    pipe._stage_impure_flags()
    g_buf, c_buf = pipe._active_buffers()
    r_buf = pipe._red
    pipe._event_ready_gen = -1
    pipe._gen += 1
    if pipe._is_cuda and pipe.world > 1 and pipe._is_gloo_group(group):
        c_buf.copy_(g_buf)
        pipe._all_reduce_sum(c_buf, group)
        pipe._event.record()
        return
    if pipe._stream is not None:
        s_ptr = getattr(pipe._stream, "cuda_stream", 0)
        ex_ptr = getattr(pipe._extract_event, "cuda_event", 0)
        ev_ptr = getattr(pipe._event, "cuda_event", 0)
        prep = _mod()._CPP_PREP_FLUSH
        fin = _mod()._CPP_FIN_FLUSH
        if prep is not None and fin is not None and s_ptr and ex_ptr and ev_ptr:
            prep(r_buf, g_buf, s_ptr, ex_ptr)
            if pipe.world > 1:
                set_stream = getattr(torch.cuda, "set_stream", None)
                if callable(set_stream):
                    prev_s = torch.cuda.current_stream(pipe._device)
                    set_stream(pipe._stream)
                    try:
                        pipe._all_reduce_sum(r_buf, group)
                    finally:
                        set_stream(prev_s)
                else:
                    with torch.cuda.stream(pipe._stream):
                        pipe._all_reduce_sum(r_buf, group)
            fin(c_buf, r_buf, s_ptr, ev_ptr)
            pipe._side_inflight = True
            return
        pipe._extract_event.record()
        pipe._stream.wait_event(pipe._extract_event)
        with torch.cuda.stream(pipe._stream):
            r_buf.copy_(g_buf)
            if pipe.world > 1:
                pipe._all_reduce_sum(r_buf, group)
            c_buf.copy_(r_buf, non_blocking=True)
            pipe._event.record(pipe._stream)
        pipe._side_inflight = True
    else:
        r_buf.copy_(g_buf)
        if pipe.world > 1:
            pipe._all_reduce_sum(r_buf, group)
        c_buf.copy_(r_buf, non_blocking=True)
        pipe._event.record()


def flush(pipe, group) -> None:
    import torch.distributed as dist
    pipe.wait_if_side_inflight()
    pipe._ensure_host_ready()
    pipe._agree_window()
    pipe._stage_ctrl()
    pipe._stage_impure_flags()
    g_buf, c_buf = pipe._active_buffers()
    r_buf = pipe._red
    pipe._event_ready_gen = -1
    pipe._gen += 1
    if pipe._is_cuda and pipe.world > 1 and pipe._is_gloo_group(group):
        c_buf.copy_(g_buf)
        pipe._all_reduce_sum(c_buf, group)
        pipe._event.record()
        pipe._side_inflight = False
        return
    r_buf.copy_(g_buf)
    if pipe.world > 1:
        dist.all_reduce(r_buf, op=dist.ReduceOp.SUM, group=group)
    c_buf.copy_(r_buf, non_blocking=True)
    pipe._event.record()
    pipe._side_inflight = False


def flush_slice(pipe, idx: int, group) -> None:
    """All-reduce + D2H copy a single site slice (used when ``lag=0`` synchronous mode)."""
    import torch.distributed as dist
    pipe.wait_if_side_inflight()
    pipe._ensure_host_ready()
    lo, hi = idx * pipe.vec_len, (idx + 1) * pipe.vec_len
    r_sl = pipe._red[lo:hi]
    pipe._event_ready_gen = -1
    pipe._gen += 1
    r_sl.copy_(pipe._gpu[lo:hi])
    if pipe.world > 1:
        dist.all_reduce(r_sl, op=dist.ReduceOp.SUM, group=group)
    pipe._cpu[lo:hi].copy_(r_sl, non_blocking=True)
    pipe._event.record()
    pipe._side_inflight = False


def cpu_slice(pipe, idx: int):
    pipe._ensure_host_ready()
    return pipe._cpu[idx * pipe.vec_len:(idx + 1) * pipe.vec_len]


def site_rows_sum(pipe, idx: int) -> int:
    pipe._ensure_host_ready()
    mv = pipe._host_view()
    if mv is not None:
        lo = idx * pipe.vec_len
        return int(sum(mv[lo:lo + pipe.num_experts]))
    sl = pipe._cpu[idx * pipe.vec_len:(idx + 1) * pipe.vec_len]
    if hasattr(sl, "sum") and hasattr(sl, "scatter_add_"):
        return int(sl[:pipe.num_experts].sum().item())
    vals = sl.tolist() if hasattr(sl, "tolist") else list(sl)
    return int(sum(vals[:pipe.num_experts]))
