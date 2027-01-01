"""Generalized EP8 ABI installation and symmetric IPC arena allocation."""
from __future__ import annotations

import ctypes
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

from ._ep8_weights_ref import ALIGN_BYTES, ModelSpec, align_up


def _output_packets(extension, prefix, ov1, packet):
    # Native DispatchExtension, CkExtension and Ov1Extension are frozen records
    # of scalars. No tensor or past output storage belongs in this cache.
    return extension, prefix, ov1, packet, {ov1.final_output: (ov1, packet)}


def _rebind_ep8_output(ctx: dict[str, Any], output: Any, abi: Any) -> bool:
    """Update only the destination of a nonempty EP8 cell, keeping scratch alive."""
    if not ctx or not ctx.get("t_local") or ctx.get("ov1_full") is None:
        return False
    old = ctx["final_output"]
    if (old is not ctx["output_storage"]
            or not isinstance(ctx["ov1_full"], abi.Ov1Extension)):
        return False
    clear = ctx["non_ipc_zero_tensors"]
    slots = [i for i, tensor in enumerate(clear) if tensor is old]
    if not slots:
        return False

    output_ptr = int(output.data_ptr())
    # Only a native arena seeds this cache. If any owner has been replaced,
    # rebuild both parts and leave the cache disabled for that context.
    cache = ctx.get("output_packets")
    if cache is not None and (ctx["extension"] is not cache[0]
                              or ctx["ov1_full"] is not cache[2]
                              or ctx["full_kernarg"] is not cache[3]):
        cache = None
    hit = None if cache is None else cache[4].get(output_ptr)
    if hit is None:
        ov1 = replace(ctx["ov1_full"], final_output=output_ptr)
        prefix = ctx["extension"].pack_with_ck() if cache is None else cache[1]
        kernarg = prefix + ov1.pack()
    else:
        ov1, kernarg = hit
    if len(kernarg) != len(ctx["full_kernarg"]):
        raise RuntimeError("EP8 output rebind changed the kernarg size")

    # Commit only after packing succeeds; zero_full closes over `clear`.
    if cache is not None:
        packets = cache[4]
        if hit is None:
            if len(packets) >= 4:
                del packets[next(iter(packets))]
            packets[output_ptr] = (ov1, kernarg)
        ctx["output_packets"] = (cache[0], cache[1], ov1, kernarg, packets)
    elif "output_packets" in ctx:
        ctx["output_packets"] = None
    for i in slots:
        clear[i] = output
    ctx["common_ov1"]["final_output"] = output_ptr
    ctx.update(
        final_output=output,
        output_storage=output,
        ov1_full=ov1,
        full_kernarg=kernarg,  # The live context key also includes the output pointer.
    )
    return True


def install_general_ep8_abi(abi: Any, ep8_overlap_abi: Any) -> None:
    """Configure host-side ABI limits while keeping the exact 800-byte wire layout.

    - `ep8_envelope_abi` wire format remains `<18Q10I17Q2I3Q2I` (360B) + `<15Q12I` (168B) = 528B.
      Raises `abi.MAX_TOPK` from 8 -> 16 so `K=10` models (`qwen38max`, `Qwen3.5-397B-A17B`)
      pack cleanly without altering struct field offsets.
    - `ep8_overlap_abi.Ov1Extension._check` directly enforces the generalized
      128-aligned `(hidden, intermediate)` 272-byte wire contract.
    """
    _ = ep8_overlap_abi
    abi.MAX_TOPK = 16


class MaxIpcArena:
    """Single max-sized 4096B-aligned IPC arena shared across all 30 cells.

    Why a single persistent contiguous IPC buffer (`NAMES = ('ipc_arena',)`):
    1. Avoids opening/closing 9 * 7 = 63 HIP IPC handles x 30 cells = 1,890 IPC handle
       operations per rank.
    2. Eliminates ROCm `hipIpcOpenMemHandle` / `hipIpcCloseMemHandle` aliasing bugs when
       PyTorch's caching allocator sub-allocates multiple small tensors from one 2MB block.
    3. Total memory at `max_H=8192, max_S=16384` (`max_capacity=2048`) is ~392 MB per GPU
       (< 0.21% of 192 GB MI308X HBM).
    """

    SECTION_ORDER = (
        "recv_meta",
        "recv_payload",
        "recv_scale",
        "recv_progress",
        "recv_payload_ready",
        "return_recv_payload",
        "home_arrival",
        "post_control",
        "home_expected",
    )

    def __init__(self, *, torch: Any, Ep8IpcViews: Any, abi: Any, rank: int, world: int,
                 max_capacity: int, max_hidden: int, device: Any) -> None:
        self.torch = torch
        self.abi = abi
        self.rank = int(rank)
        self.world = int(world)
        self.max_capacity = int(max_capacity)
        self.max_hidden = int(max_hidden)
        max_groups = max_hidden // 128
        max_meta_region = abi.META_HEADER + max_capacity * abi.META_STRIDE
        max_n_route_keys = world * max_capacity
        max_post_words = 16 + max_n_route_keys + max_capacity

        section_max_bytes = {
            "recv_meta": world * max_meta_region,
            "recv_payload": world * max_capacity * max_hidden,
            "recv_scale": world * max_capacity * max_groups * 4,
            "recv_progress": world * abi.PROGRESS_BYTES,
            "recv_payload_ready": world * max_capacity * 4,
            "return_recv_payload": world * max_capacity * max_hidden * 2,
            "home_arrival": max_capacity * 4,
            "post_control": max_post_words * 8,
            "home_expected": max_capacity * 4,
        }
        self.offsets: dict[str, int] = {}
        self.capacities: dict[str, int] = {}
        cursor = 0
        for name in self.SECTION_ORDER:
            self.offsets[name] = cursor
            cap = align_up(max(section_max_bytes[name], ALIGN_BYTES), ALIGN_BYTES)
            self.capacities[name] = cap
            cursor += cap
        self.total_bytes = cursor
        self.buffer = torch.zeros(self.total_bytes, dtype=torch.uint8, device=device)

        class SingleArenaViews(Ep8IpcViews):
            NAMES = ("ipc_arena",)

        self.views = SingleArenaViews({"ipc_arena": self.buffer}, rank=rank, world_size=world)

    def slice_tensor(self, name: str, shape: tuple[int, ...], dtype: Any) -> Any:
        elem_bytes = self.torch.empty((), dtype=dtype).element_size()
        n_elems = 1
        for dim in shape:
            n_elems *= int(dim)
        nbytes = n_elems * elem_bytes
        if nbytes > self.capacities[name]:
            raise RuntimeError(f"IPC section {name} requested {nbytes}B > arena cap {self.capacities[name]}B")
        off = self.offsets[name]
        raw = self.buffer[off:off + nbytes]
        return raw.view(dtype).reshape(shape)

    def peer_ptr(self, name: str, peer: int, inner_byte_offset: int = 0) -> int:
        if inner_byte_offset < 0 or inner_byte_offset > self.capacities[name]:
            raise ValueError(f"IPC section {name} offset {inner_byte_offset} outside {self.capacities[name]}")
        return self.views.pointer("ipc_arena", peer, self.offsets[name] + int(inner_byte_offset))

    def zero_(self) -> None:
        self.buffer.zero_()

    def close(self) -> None:
        if self.views is not None:
            self.views.close()
            self.views = None


def allocate_ep8_general(*, torch: Any, dist: Any, abi: Any, ep8_overlap_abi: Any,
                         ipc_arena: MaxIpcArena | None, Ep8IpcViews: Any = None,
                         rank: int, world: int, t_local: int, capacity: int,
                         spec: ModelSpec, device: Any, ck_b: Any, ck_b_scale: Any,
                         ck_w2: Any, ck_w2_scale: Any, x_fp8: Any, x_scale: Any,
                         ids: Any, weights: Any, expert_map: Any,
                         role_config: int = 0, block_m: int = 16, gemm_width: int = 128,
                         final_output: Any = None) -> dict[str, Any]:
    """Generalized EP8 allocator for arbitrary `(H, I, E, K)` model specs."""
    CTAS = 80
    local_experts = spec.experts // world
    groups = spec.hidden // 128
    n1_blocks = spec.intermediate // 128
    n2_blocks = spec.hidden // gemm_width
    args = SimpleNamespace(role_config=role_config)

    meta_region = abi.META_HEADER + capacity * abi.META_STRIDE
    local_meta = torch.zeros((world, meta_region), dtype=torch.uint8, device=device)
    n_route_keys = world * capacity
    post_control_words = 16 + n_route_keys + capacity

    owns_views = False
    views = None
    if ipc_arena is not None:
        recv_meta = ipc_arena.slice_tensor("recv_meta", (world, meta_region), torch.uint8)
        recv_payload = ipc_arena.slice_tensor("recv_payload", (world, capacity, spec.hidden), torch.uint8)
        recv_scale = ipc_arena.slice_tensor("recv_scale", (world, capacity, groups), torch.float32)
        recv_progress = ipc_arena.slice_tensor("recv_progress", (world, abi.PROGRESS_BYTES), torch.uint8)
        recv_payload_ready = ipc_arena.slice_tensor("recv_payload_ready", (world, capacity), torch.uint32)
        return_recv_payload = ipc_arena.slice_tensor("return_recv_payload", (world, capacity, spec.hidden), torch.bfloat16)
        home_arrival = ipc_arena.slice_tensor("home_arrival", (capacity,), torch.uint32)
        post_control = ipc_arena.slice_tensor("post_control", (post_control_words,), torch.uint64)
        home_expected = ipc_arena.slice_tensor("home_expected", (capacity,), torch.uint32)
        ipc_arena.zero_()
        peer_ptr_fn = ipc_arena.peer_ptr
    else:
        recv_meta = torch.zeros_like(local_meta)
        recv_payload = torch.zeros((world, capacity, spec.hidden), dtype=torch.uint8, device=device)
        recv_scale = torch.zeros((world, capacity, groups), dtype=torch.float32, device=device)
        recv_progress = torch.zeros((world, abi.PROGRESS_BYTES), dtype=torch.uint8, device=device)
        recv_payload_ready = torch.zeros((world, capacity), dtype=torch.uint32, device=device)
        return_recv_payload = torch.zeros((world, capacity, spec.hidden), dtype=torch.bfloat16, device=device)
        home_arrival = torch.zeros(capacity, dtype=torch.uint32, device=device)
        post_control = torch.zeros(post_control_words, dtype=torch.uint64, device=device)
        home_expected = torch.zeros(capacity, dtype=torch.uint32, device=device)

        class DispatchViews(Ep8IpcViews):
            NAMES = ("recv_meta", "recv_payload", "recv_scale", "recv_progress",
                     "recv_payload_ready", "return_recv_payload", "home_arrival",
                     "post_control", "home_expected")

        views = DispatchViews({
            "recv_meta": recv_meta, "recv_payload": recv_payload,
            "recv_scale": recv_scale, "recv_progress": recv_progress,
            "recv_payload_ready": recv_payload_ready,
            "return_recv_payload": return_recv_payload,
            "home_arrival": home_arrival, "post_control": post_control,
            "home_expected": home_expected,
        }, rank=rank, world_size=world)
        owns_views = True
        peer_ptr_fn = views.pointer

    bucket_count = torch.zeros(world, dtype=torch.int32, device=device)
    bucket_cursor = torch.zeros(world, dtype=torch.int32, device=device)
    bucket_prefix = torch.zeros(world + 1, dtype=torch.int32, device=device)
    chunk_prefix = torch.zeros(world + 1, dtype=torch.int32, device=device)
    total_chunks = torch.zeros(1, dtype=torch.int32, device=device)
    error = torch.zeros(64, dtype=torch.int32, device=device)
    sync_state = torch.zeros(abi.GRID_BARRIER_SLOTS, dtype=torch.int32, device=device)
    sort_capacity = abi.route_sort_capacity(
        world=world, capacity=capacity, topk=spec.topk, local_experts=local_experts)
    max_blocks = (sort_capacity + abi.SORT_BLOCK - 1) // abi.SORT_BLOCK
    expert_counts = torch.zeros(local_experts, dtype=torch.int32, device=device)
    expert_offsets = torch.zeros(local_experts + 1, dtype=torch.int32, device=device)
    expert_cursors = torch.zeros(local_experts, dtype=torch.int32, device=device)
    sorted_ids = torch.zeros(sort_capacity, dtype=torch.int32, device=device)
    sorted_weights = torch.zeros(sort_capacity, dtype=torch.float32, device=device)
    sorted_expert_ids = torch.zeros(max_blocks, dtype=torch.int32, device=device)
    num_valid_ids = torch.zeros(2, dtype=torch.int32, device=device)
    sort_stats = torch.zeros(4, dtype=torch.int32, device=device)
    route_header = torch.zeros(abi.ROUTE_HEADER_BYTES, dtype=torch.uint8, device=device)
    ck_route_rows = abi.ck_route_capacity(
        world=world, capacity=capacity, topk=spec.topk, local_experts=local_experts)
    source_bucket_rows = torch.zeros(
        world + 16 + (ck_route_rows + 15) // 16, dtype=torch.int32, device=device)
    padded_bases = torch.zeros(local_experts, dtype=torch.int32, device=device)
    block_prefix = torch.zeros(
        abi.ROUTE_BLOCK_PREFIX_VARIANTS * (local_experts + 1), dtype=torch.int32, device=device)
    inverse_entries = world * (capacity + 1) * spec.topk
    inverse_generation = torch.zeros(inverse_entries, dtype=torch.uint32, device=device)
    inverse_row = torch.zeros(inverse_entries, dtype=torch.uint32, device=device)
    route_entries = torch.zeros(sort_capacity * abi.ROUTE_ENTRY_BYTES, dtype=torch.uint8, device=device)
    route_generation = torch.ones(1, dtype=torch.int32, device=device)
    ingress_header = torch.zeros(abi.INGRESS_HEADER_BYTES, dtype=torch.uint8, device=device)
    ingress_source_states = torch.zeros(
        world * abi.SOURCE_INGRESS_STATE_BYTES, dtype=torch.uint8, device=device)
    ingress_block_states = torch.zeros(
        (max_blocks + 1) * abi.BLOCK_INGRESS_STATE_BYTES, dtype=torch.uint8, device=device)

    ck_num_tokens = world * capacity * spec.topk
    ck_dense_rows = ck_route_rows + 1
    ck_m64_blocks = (ck_route_rows + 63) // 64
    ck_m32_blocks = (ck_route_rows + 31) // 32
    ck_m16_blocks = (ck_route_rows + 15) // 16
    ck_tile_blocks = ck_m16_blocks
    runtime_geometry = {
        "block_m": block_m,
        "gemm_width": gemm_width,
        "n1_blocks": n1_blocks,
        "n2_blocks": n2_blocks,
        "local_experts": local_experts,
    }

    ck_a = torch.zeros((ck_dense_rows, spec.hidden), dtype=torch.uint8, device=device)
    ck_a_scale = torch.zeros((ck_dense_rows, groups), dtype=torch.float32, device=device)
    ck_stage1_output = torch.zeros((ck_dense_rows, spec.intermediate), dtype=torch.float32, device=device)
    ck_quant_output = torch.zeros((ck_dense_rows, spec.intermediate), dtype=torch.uint8, device=device)
    ck_quant_scale = torch.zeros((ck_dense_rows, n1_blocks), dtype=torch.float32, device=device)
    ck_m64_sorted_ids = torch.zeros(ck_route_rows, dtype=torch.int32, device=device)
    ck_expert_table_words = ck_m64_blocks + ck_m32_blocks + ck_m16_blocks
    ck_expert_packet_word = (ck_expert_table_words + 1) & ~1
    # Keep exact `ck_expert_packet_word` offset while providing extra tail space for multi-tier descriptors.
    ck_m64_expert_ids = torch.zeros(ck_expert_packet_word + 4096, dtype=torch.int32, device=device)
    ck_m64_offsets = torch.zeros(local_experts + 1, dtype=torch.uint32, device=device)
    ck_m64_cursors = torch.zeros(local_experts + 1, dtype=torch.uint32, device=device)
    ck_max_token_id = torch.zeros(local_experts + 2, dtype=torch.int32, device=device)
    ck_diagnostics = torch.zeros(64, dtype=torch.uint64, device=device)

    home_slots = torch.zeros((capacity, world), dtype=torch.uint32, device=device)
    plan_flags = torch.zeros(16, dtype=torch.uint32, device=device)
    a_tile_ready = torch.zeros(ck_tile_blocks, dtype=torch.uint32, device=device)
    a_tile_rows_done = torch.zeros(ck_tile_blocks, dtype=torch.uint32, device=device)
    stage1_tile_done = torch.zeros(ck_tile_blocks, dtype=torch.uint32, device=device)
    row_n_done = torch.zeros(ck_route_rows, dtype=torch.uint32, device=device)
    bucket_done = torch.zeros(n_route_keys, dtype=torch.uint32, device=device)
    bucket_route_rows = torch.zeros((n_route_keys, spec.topk), dtype=torch.uint32, device=device)
    bucket_sent = torch.zeros(n_route_keys, dtype=torch.uint32, device=device)
    row_route_id = torch.zeros(ck_route_rows, dtype=torch.uint32, device=device)
    stage2_weights = torch.zeros(ck_route_rows, dtype=torch.float32, device=device)
    if final_output is None:
        final_output = torch.zeros((t_local, spec.hidden), dtype=torch.bfloat16, device=device)
    # The overlap ABI requires a live, aligned pointer even when no home rows
    # will be written. Keep this allocation alive in the returned context.
    # The actual input count, output shape and dispatch envelope stay at zero.
    output_storage = final_output if t_local else torch.empty(
        (capacity, spec.hidden), dtype=torch.bfloat16, device=device)
    gemm2_output = torch.zeros((ck_route_rows, spec.hidden), dtype=torch.bfloat16, device=device)
    trace = torch.zeros(16 + CTAS * 16 + CTAS * 48, dtype=torch.uint64, device=device)
    byte_counters = torch.zeros(16, dtype=torch.uint64, device=device)
    scatter_time = torch.zeros(n_route_keys, dtype=torch.uint64, device=device)
    dispatch_time = torch.zeros(n_route_keys, dtype=torch.uint64, device=device)
    home_done = torch.zeros(capacity, dtype=torch.uint32, device=device)

    local_meta_table = torch.tensor(
        [int(local_meta[d].data_ptr()) for d in range(world)], dtype=torch.int64, device=device)
    peer_meta_table = torch.tensor(
        [peer_ptr_fn("recv_meta", d, rank * meta_region) for d in range(world)],
        dtype=torch.int64, device=device)
    peer_payload_table = torch.tensor(
        [peer_ptr_fn("recv_payload", d, rank * capacity * spec.hidden) for d in range(world)],
        dtype=torch.int64, device=device)
    peer_scale_table = torch.tensor(
        [peer_ptr_fn("recv_scale", d, rank * capacity * groups * 4) for d in range(world)],
        dtype=torch.int64, device=device)
    peer_progress_table = torch.tensor(
        [peer_ptr_fn("recv_progress", d, rank * abi.PROGRESS_BYTES) for d in range(world)],
        dtype=torch.int64, device=device)
    peer_payload_ready_table = torch.tensor(
        [peer_ptr_fn("recv_payload_ready", d, rank * capacity * 4) for d in range(world)],
        dtype=torch.int64, device=device)
    peer_return_payload_table = torch.tensor(
        [peer_ptr_fn("return_recv_payload", d, rank * capacity * spec.hidden * 2) for d in range(world)],
        dtype=torch.int64, device=device)
    peer_home_arrival_table = torch.tensor(
        [peer_ptr_fn("home_arrival", d, 0) for d in range(world)],
        dtype=torch.int64, device=device)
    peer_post_state_table = torch.tensor([
        *[peer_ptr_fn("post_control", d, 0) for d in range(world)],
        *[peer_ptr_fn("home_expected", d, 0) for d in range(world)],
    ], dtype=torch.int64, device=device)

    extension = abi.DispatchExtension(
        x=int(x_fp8.data_ptr()), x_scale=int(x_scale.data_ptr()),
        topk_ids=int(ids.data_ptr()), topk_weights=int(weights.data_ptr()),
        expert_map=int(expert_map.data_ptr()), local_meta_table=int(local_meta_table.data_ptr()),
        peer_meta_table=int(peer_meta_table.data_ptr()), peer_payload_table=int(peer_payload_table.data_ptr()),
        peer_scale_table=int(peer_scale_table.data_ptr()), peer_progress_table=int(peer_progress_table.data_ptr()),
        bucket_count=int(bucket_count.data_ptr()), bucket_cursor=int(bucket_cursor.data_ptr()),
        bucket_prefix=int(bucket_prefix.data_ptr()), chunk_prefix=int(chunk_prefix.data_ptr()),
        total_chunks=int(total_chunks.data_ptr()), error=int(error.data_ptr()),
        sync_state=int(sync_state.data_ptr()), reserved0=0, t_local=t_local,
        topk=spec.topk, capacity=capacity, payload_bytes=spec.hidden,
        scale_groups=groups, world=world, rank=rank, include_self=1,
        n_experts=spec.experts, recv_meta=int(recv_meta.data_ptr()),
        expert_counts=int(expert_counts.data_ptr()), expert_offsets=int(expert_offsets.data_ptr()),
        expert_cursors=int(expert_cursors.data_ptr()), sorted_ids=int(sorted_ids.data_ptr()),
        sorted_weights=int(sorted_weights.data_ptr()), sorted_expert_ids=int(sorted_expert_ids.data_ptr()),
        num_valid_ids=int(num_valid_ids.data_ptr()), sort_stats=int(sort_stats.data_ptr()),
        route_header=int(route_header.data_ptr()), source_bucket_rows=int(source_bucket_rows.data_ptr()),
        padded_bases=int(padded_bases.data_ptr()), block_prefix=int(block_prefix.data_ptr()),
        inverse_generation=int(inverse_generation.data_ptr()), inverse_row=int(inverse_row.data_ptr()),
        route_entries=int(route_entries.data_ptr()), route_generation=int(route_generation.data_ptr()),
        sort_capacity=sort_capacity, sort_block=abi.SORT_BLOCK,
        ingress_header=int(ingress_header.data_ptr()), ingress_source_states=int(ingress_source_states.data_ptr()),
        ingress_block_states=int(ingress_block_states.data_ptr()), ingress_max_blocks=max_blocks,
        ingress_block_m=abi.SORT_BLOCK, max_chunks=abi.MAX_CHUNKS, weight_format="fp16",
        ck=abi.CkExtension(
            ck_a=int(ck_a.data_ptr()), ck_a_scale=int(ck_a_scale.data_ptr()),
            ck_b=int(ck_b.data_ptr()), ck_b_scale=int(ck_b_scale.data_ptr()),
            ck_dense_a=int(ck_a.data_ptr()), ck_dense_a_scale=int(ck_a_scale.data_ptr()),
            ck_stage1_output=int(ck_stage1_output.data_ptr()), ck_quant_output=int(ck_quant_output.data_ptr()),
            ck_quant_scale=int(ck_quant_scale.data_ptr()), ck_m64_sorted_ids=int(ck_m64_sorted_ids.data_ptr()),
            ck_m64_expert_ids=int(ck_m64_expert_ids.data_ptr()), ck_m64_offsets=int(ck_m64_offsets.data_ptr()),
            ck_m64_cursors=int(ck_m64_cursors.data_ptr()), ck_max_token_id=int(ck_max_token_id.data_ptr()),
            ck_diagnostics=int(ck_diagnostics.data_ptr()), ck_route_rows=ck_route_rows,
            ck_num_tokens=ck_num_tokens, ck_dense_row_capacity=ck_dense_rows,
            ck_hidden=spec.hidden, ck_intermediate=spec.intermediate,
            ck_local_experts=local_experts, ck_topk=1, ck_groups_per_row=groups,
            ck_m64_block_rows=64, ck_n_block_cols=128,
            ck_route_sentinel=ck_route_rows, ck_flags=0))

    common_ov1 = dict(
        peer_payload_ready_table=int(peer_payload_ready_table.data_ptr()),
        recv_payload_ready=int(recv_payload_ready.data_ptr()),
        peer_return_payload_table=int(peer_return_payload_table.data_ptr()),
        return_recv_payload=int(return_recv_payload.data_ptr()),
        peer_home_arrival_table=int(peer_home_arrival_table.data_ptr()),
        home_arrival=int(home_arrival.data_ptr()), home_expected=int(home_expected.data_ptr()),
        home_slots=int(home_slots.data_ptr()), plan_flags=int(plan_flags.data_ptr()),
        a_tile_ready=int(a_tile_ready.data_ptr()), a_tile_rows_done=int(a_tile_rows_done.data_ptr()),
        stage1_tile_done=int(stage1_tile_done.data_ptr()), row_n_done=int(row_n_done.data_ptr()),
        bucket_done=int(bucket_done.data_ptr()), bucket_route_rows=int(bucket_route_rows.data_ptr()),
        bucket_sent=int(bucket_sent.data_ptr()), row_route_id=int(row_route_id.data_ptr()),
        stage2_weights=int(stage2_weights.data_ptr()), final_output=int(output_storage.data_ptr()),
        gemm2_output=int(gemm2_output.data_ptr()), ck_w2=int(ck_w2.data_ptr()),
        ck_w2_scale=int(ck_w2_scale.data_ptr()), trace=int(trace.data_ptr()),
        byte_counters=int(byte_counters.data_ptr()), scatter_time=int(scatter_time.data_ptr()),
        dispatch_time=int(dispatch_time.data_ptr()), home_done=int(home_done.data_ptr()),
        post_control=int(post_control.data_ptr()),
        gemm_width=gemm_width,
        peer_post_state_table=int(peer_post_state_table.data_ptr()),
        hidden=spec.hidden, intermediate=spec.intermediate, n1_blocks=n1_blocks,
        n2_blocks=n2_blocks, block_m=block_m,
        comm_chunk_rows=1, role_config=args.role_config)
    ov1_full = ep8_overlap_abi.Ov1Extension(mode=0, **common_ov1)
    dispatch_packet = extension.pack_with_ck()
    full_kernarg = dispatch_packet + ov1_full.pack()

    if len(full_kernarg) != 800:
        raise RuntimeError(f"kernarg bytes={len(full_kernarg)} != 800")
    stream_handle = int(torch.cuda.current_stream().cuda_stream)

    non_ipc_zero_tensors = [
        local_meta, bucket_count, bucket_cursor, bucket_prefix, chunk_prefix,
        total_chunks, error, sync_state, expert_counts, expert_offsets,
        expert_cursors, sorted_ids, sorted_weights, sorted_expert_ids,
        num_valid_ids, sort_stats, route_header, source_bucket_rows,
        padded_bases, block_prefix, inverse_generation, inverse_row, route_entries,
        ingress_header, ingress_source_states, ingress_block_states, ck_a, ck_a_scale,
        ck_stage1_output, ck_quant_output, ck_quant_scale, ck_m64_sorted_ids,
        ck_m64_expert_ids, ck_m64_offsets, ck_m64_cursors, ck_max_token_id,
        ck_diagnostics, home_slots, plan_flags, a_tile_ready,
        a_tile_rows_done, stage1_tile_done, row_n_done, bucket_done,
        bucket_route_rows, bucket_sent, row_route_id, stage2_weights, final_output,
        gemm2_output, trace, byte_counters, scatter_time, dispatch_time, home_done,
    ]
    ipc_slice_tensors = [
        recv_meta, recv_payload, recv_scale, recv_progress, recv_payload_ready,
        return_recv_payload, home_arrival, post_control, home_expected,
    ]

    # Minimal synchronization-state tensors (< 200 KB total) whose nonzero state marks readiness/claims:
    sync_ipc_tensors = [
        recv_progress, recv_payload_ready, home_arrival, post_control, home_expected,
    ]
    sync_local_tensors = [
        bucket_count, bucket_cursor, error, source_bucket_rows,
        plan_flags, a_tile_ready, a_tile_rows_done, stage1_tile_done,
        row_n_done, bucket_done, home_done,
    ]
    # Pre-bind the 17 small (<200 KB total) sync-state regions once per context:
    # avoids per-step list concatenation, slice allocation, and ROCm multi-tensor
    # compute kernel launches (torch._foreach_zero_) in favor of direct DMA clears.
    ck_a_head = ck_a[:65536]
    sync_all_tensors = (*sync_ipc_tensors, *sync_local_tensors, ck_a_head)
    sync_count = len(sync_all_tensors)
    sync_ptrs = (ctypes.c_uint64 * sync_count)(*(int(t.data_ptr()) for t in sync_all_tensors))
    sync_sizes = (ctypes.c_size_t * sync_count)(
        *(int(t.numel() * t.element_size()) for t in sync_all_tensors)
    )

    def zero_full() -> None:
        dist.barrier()
        for tensor in ipc_slice_tensors:
            tensor.zero_()
        for tensor in non_ipc_zero_tensors:
            tensor.zero_()
        torch.cuda.synchronize(device)
        dist.barrier()

    def zero_sync_only(in_stream: bool = False, zero_fn: Any = None) -> None:
        if not in_stream:
            dist.barrier()
        if zero_fn is not None:
            zero_fn(sync_ptrs, sync_sizes, sync_count,
                    int(torch.cuda.current_stream(device).cuda_stream))
        else:
            for tensor in sync_all_tensors:
                tensor.zero_()
        if not in_stream:
            torch.cuda.synchronize(device)
            dist.barrier()
            # Make the closing barrier CPU-blocking so prepare() returns with every
            # rank aligned.  The NCCL barrier alone is async: without this sync a
            # rank's CPU can lag arbitrarily between prepare() and launch_prepared(),
            # launching its megamoe late while peers already wait for its meta.  That
            # host launch skew is what tripped the (now 200 ms) meta_ready budget as
            # device_error=120 and inflated the timed window.  Aligning here removes
            # the skew at the source; the kernel budget is the backstop.
            torch.cuda.synchronize(device)

    def close_cell() -> None:
        if owns_views and views is not None:
            views.close()

    arena = locals()
    arena["output_packets"] = _output_packets(extension, dispatch_packet, ov1_full, full_kernarg)
    return arena
