#!/usr/bin/env python3
"""CPU ABI and exact reference for v964 dispatch, receiver sorting, and route directory."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

try:
    from . import _ep8_envelope_pack as _pack
except ImportError:
    import sys as _sys
    from pathlib import Path as _Path
    _support_dir = str(_Path(__file__).resolve().parent)
    if _support_dir not in _sys.path:
        _sys.path.insert(0, _support_dir)
    import _ep8_envelope_pack as _pack

SCHEMA = _pack.SCHEMA
MAX_WORLD = _pack.MAX_WORLD
MAX_TOPK = _pack.MAX_TOPK
SORT_BLOCK = _pack.SORT_BLOCK
META_STRIDE = _pack.META_STRIDE
META_HEADER = _pack.META_HEADER
META_BYTES = _pack.META_BYTES
CHUNK_ROWS = _pack.CHUNK_ROWS
MAX_CHUNKS = _pack.MAX_CHUNKS
PROGRESS_MAGIC = _pack.PROGRESS_MAGIC
PROGRESS_BYTES = _pack.PROGRESS_BYTES
FLAG_INCLUDE_SELF = _pack.FLAG_INCLUDE_SELF
FLAG_WEIGHT_FP16 = _pack.FLAG_WEIGHT_FP16
ROUTE_VERSION = _pack.ROUTE_VERSION
ROUTE_HEADER_BYTES = _pack.ROUTE_HEADER_BYTES
ROUTE_ENTRY_BYTES = _pack.ROUTE_ENTRY_BYTES
ROUTE_BLOCK_VARIANTS = _pack.ROUTE_BLOCK_VARIANTS
ROUTE_READY_MAGIC = _pack.ROUTE_READY_MAGIC
ROUTE_ERROR_MAGIC = _pack.ROUTE_ERROR_MAGIC
ROUTE_BLOCK_PREFIX_VARIANTS = _pack.ROUTE_BLOCK_PREFIX_VARIANTS
CK_M64_BLOCK_ROWS = _pack.CK_M64_BLOCK_ROWS
CK_MAX_BLOCK_ROWS = _pack.CK_MAX_BLOCK_ROWS
GRID_BARRIER_SLOTS = _pack.GRID_BARRIER_SLOTS
INGRESS_VERSION = _pack.INGRESS_VERSION
INGRESS_HEADER_BYTES = _pack.INGRESS_HEADER_BYTES
SOURCE_INGRESS_STATE_BYTES = _pack.SOURCE_INGRESS_STATE_BYTES
BLOCK_INGRESS_STATE_BYTES = _pack.BLOCK_INGRESS_STATE_BYTES
INGRESS_MAX_BLOCKS = _pack.INGRESS_MAX_BLOCKS
INGRESS_READY_MAGIC = _pack.INGRESS_READY_MAGIC
INGRESS_DONE_MAGIC = _pack.INGRESS_DONE_MAGIC
INGRESS_ERROR_MAGIC = _pack.INGRESS_ERROR_MAGIC
INGRESS_BLOCK_READY_MARKER = _pack.INGRESS_BLOCK_READY_MARKER
INGRESS_STATUS_BUILDING = _pack.INGRESS_STATUS_BUILDING
INGRESS_STATUS_READY = _pack.INGRESS_STATUS_READY
INGRESS_STATUS_COMPLETE = _pack.INGRESS_STATUS_COMPLETE
INGRESS_STATUS_FAILED = _pack.INGRESS_STATUS_FAILED
INGRESS_HEADER_DTYPE = _pack.INGRESS_HEADER_DTYPE
SOURCE_INGRESS_DTYPE = _pack.SOURCE_INGRESS_DTYPE
BLOCK_INGRESS_DTYPE = _pack.BLOCK_INGRESS_DTYPE
_EXT = _pack._EXT
EXT_BYTES = _pack.EXT_BYTES
_CK = _pack._CK
CK_EXT_BYTES = _pack.CK_EXT_BYTES
ABI_BYTES = _pack.ABI_BYTES
_META = _pack._META
route_sort_capacity = _pack.route_sort_capacity
ck_route_capacity = _pack.ck_route_capacity
_nonzero_u64 = _pack._nonzero_u64
chunk_count = _pack.chunk_count
weight_bits = _pack.weight_bits
bits_to_weight = _pack.bits_to_weight
CkExtension = _pack.CkExtension
pack_progress = _pack.pack_progress
unpack_progress = _pack.unpack_progress
struct = _pack.struct


def pack_meta(home: int, routes: Sequence[Mapping[str, Any]]) -> bytes:
    return _pack.pack_meta(home, routes, max_topk=MAX_TOPK)


def unpack_meta(raw: bytes, weight_format: str = "fp16") -> dict[str, Any]:
    return _pack.unpack_meta(raw, weight_format, max_topk=MAX_TOPK)


def reference_m64_layout(*, expert_counts: Sequence[int],
                         sorted_ids: Sequence[int],
                         expert_offsets: Sequence[int], capacity: int,
                         topk: int, world: int, local_experts: int) -> dict[str, Any]:
    """Build the exact dense M64 route order used by the weave device transform.

    Real routes stay in the v964 expert-bucket order.  Their CK id is the new
    dense row index (topk=1), so every valid id is contiguous and padding uses
    one sentinel equal to the padded row count.
    """
    return _pack.reference_m64_layout(
        expert_counts=expert_counts, sorted_ids=sorted_ids,
        expert_offsets=expert_offsets, capacity=capacity, topk=topk,
        world=world, local_experts=local_experts, max_topk=MAX_TOPK)


@dataclass(frozen=True)
class DispatchExtension:
    x: int
    x_scale: int
    topk_ids: int
    topk_weights: int
    expert_map: int
    local_meta_table: int
    peer_meta_table: int
    peer_payload_table: int
    peer_scale_table: int
    peer_progress_table: int
    bucket_count: int
    bucket_cursor: int
    bucket_prefix: int
    chunk_prefix: int
    total_chunks: int
    error: int
    sync_state: int
    reserved0: int
    t_local: int
    topk: int
    capacity: int
    payload_bytes: int
    scale_groups: int
    world: int
    rank: int
    include_self: int
    n_experts: int
    recv_meta: int
    expert_counts: int
    expert_offsets: int
    expert_cursors: int
    sorted_ids: int
    sorted_weights: int
    sorted_expert_ids: int
    num_valid_ids: int
    sort_stats: int
    route_header: int
    source_bucket_rows: int
    padded_bases: int
    block_prefix: int
    inverse_generation: int
    inverse_row: int
    route_entries: int
    route_generation: int
    sort_capacity: int
    sort_block: int
    ingress_header: int
    ingress_source_states: int
    ingress_block_states: int
    ingress_max_blocks: int
    ingress_block_m: int
    max_chunks: int = MAX_CHUNKS
    weight_format: str = "fp16"
    ck: "CkExtension | None" = None

    def _check(self) -> None:
        for name in (
            "x", "x_scale", "topk_ids", "topk_weights", "expert_map",
            "local_meta_table", "peer_meta_table", "peer_payload_table",
            "peer_scale_table", "peer_progress_table", "bucket_count",
            "bucket_cursor", "bucket_prefix", "chunk_prefix", "total_chunks",
            "error", "sync_state", "recv_meta", "expert_counts",
            "expert_offsets", "expert_cursors", "sorted_ids",
            "sorted_weights", "sorted_expert_ids", "num_valid_ids",
            "sort_stats", "route_header", "source_bucket_rows",
            "padded_bases", "block_prefix", "inverse_generation",
            "inverse_row", "route_entries", "route_generation",
            "ingress_header", "ingress_source_states",
            "ingress_block_states",
        ):
            _nonzero_u64(name, getattr(self, name))
        if int(self.reserved0) != 0:
            raise ValueError("reserved0 must be zero")
        if not 1 <= self.world <= MAX_WORLD:
            raise ValueError(f"world outside [1,{MAX_WORLD}]")
        if not 1 <= self.topk <= MAX_TOPK:
            raise ValueError(f"topk outside [1,{MAX_TOPK}]")
        if self.t_local < 0 or self.n_experts <= 0:
            raise ValueError("t_local must be nonnegative and n_experts positive")
        if not max(1, self.t_local) <= self.capacity <= MAX_CHUNKS * CHUNK_ROWS:
            raise ValueError(
                f"capacity must be in [max(1, t_local),{MAX_CHUNKS * CHUNK_ROWS}]")
        if self.payload_bytes <= 0 or self.payload_bytes % 16:
            raise ValueError("payload_bytes must be a positive multiple of 16")
        if self.scale_groups < 0:
            raise ValueError("scale_groups cannot be negative")
        if not 0 <= self.rank < self.world:
            raise ValueError("rank outside world")
        if self.include_self not in (0, 1):
            raise ValueError("include_self must be 0 or 1")
        if self.weight_format not in ("bf16", "fp16"):
            raise ValueError("weight_format must be 'bf16' or 'fp16'")
        if self.max_chunks != MAX_CHUNKS:
            raise ValueError("max_chunks ABI mismatch")
        if self.sort_block != SORT_BLOCK:
            raise ValueError("sort_block ABI mismatch")
        if self.sort_capacity < SORT_BLOCK or self.sort_capacity >= 1 << 32:
            raise ValueError("sort_capacity outside uint32")
        if self.n_experts % self.world:
            raise ValueError("n_experts must be divisible by world")
        local_experts = self.n_experts // self.world
        if not 0 < local_experts <= 65535:
            raise ValueError("local expert count outside lid width")
        if self.sort_capacity < local_experts * SORT_BLOCK:
            raise ValueError("sort_capacity cannot hold one padded block per expert")
        if self.ingress_max_blocks == 0 or self.ingress_max_blocks >= 1 << 31:
            raise ValueError("ingress_max_blocks outside supported range")
        if self.ingress_block_m not in ROUTE_BLOCK_VARIANTS:
            raise ValueError("ingress_block_m must be 32, 64, or 128")
        if self.ingress_max_blocks < (
                self.sort_capacity + SORT_BLOCK - 1) // SORT_BLOCK:
            raise ValueError("ingress_max_blocks cannot cover padded rows")
        if self.world * (self.capacity + 1) >= 1 << 24:
            raise ValueError("v67 g2p route span does not fit CK low-24 field")

    @property
    def flags(self) -> int:
        return (FLAG_INCLUDE_SELF if self.include_self else 0) | (
            FLAG_WEIGHT_FP16 if self.weight_format == "fp16" else 0)

    def pack(self) -> bytes:
        self._check()
        # Keep this order identical to V918DispatchExt in stage_dispatch_sort.hip:
        # 18 Q, 10 I, 9 Q, 2 I.  A flat 27Q/12I layout has the same byte size
        # but places the scalar launch fields at the wrong offsets.
        return _EXT.pack(
            self.x, self.x_scale, self.topk_ids, self.topk_weights,
            self.expert_map, self.local_meta_table, self.peer_meta_table,
            self.peer_payload_table, self.peer_scale_table,
            self.peer_progress_table, self.bucket_count, self.bucket_cursor,
            self.bucket_prefix, self.chunk_prefix, self.total_chunks,
            self.error, self.sync_state, self.reserved0,
            self.t_local, self.topk, self.capacity, self.payload_bytes,
            self.scale_groups, self.world, self.rank, self.flags,
            self.n_experts, self.max_chunks,
            self.recv_meta, self.expert_counts, self.expert_offsets,
            self.expert_cursors, self.sorted_ids, self.sorted_weights,
            self.sorted_expert_ids, self.num_valid_ids, self.sort_stats,
            self.route_header, self.source_bucket_rows, self.padded_bases,
            self.block_prefix, self.inverse_generation, self.inverse_row,
            self.route_entries, self.route_generation,
            self.sort_capacity, self.sort_block,
            self.ingress_header, self.ingress_source_states,
            self.ingress_block_states, self.ingress_max_blocks,
            self.ingress_block_m,
        )

    def pack_with_ck(self) -> bytes:
        """Pack the weave base ABI plus the fail-closed CK stage1 suffix."""
        if self.ck is None:
            raise ValueError("CK suffix is required for weave GPU launches")
        local_experts = self.n_experts // self.world
        max_route_rows = ck_route_capacity(
            world=self.world, capacity=self.capacity, topk=self.topk,
            local_experts=local_experts)
        if self.ck.ck_route_rows < max_route_rows:
            raise ValueError("CK route capacity is below the worst-case runtime-M table")
        if self.ck.ck_num_tokens != self.world * self.capacity * self.topk:
            raise ValueError("CK num_tokens must equal world*capacity*topk")
        if self.ck.ck_hidden != self.payload_bytes:
            raise ValueError("CK hidden must equal payload_bytes")
        if self.ck.ck_groups_per_row != self.scale_groups:
            raise ValueError("CK groups_per_row must equal scale_groups")
        if self.ck.ck_local_experts != local_experts:
            raise ValueError("CK local_experts mismatch")
        return self.pack() + self.ck.pack()

    def fields(self) -> dict[str, Any]:
        out = dict(self.__dict__)
        out["flags"] = self.flags
        return out

    def receipt(self) -> dict[str, Any]:
        packed = self.pack()
        return {
            "schema": SCHEMA,
            "status": "DISPATCH_EXTENSION_VALID",
            "bytes": len(packed),
            "abi_bytes": ABI_BYTES,
            "sha256": hashlib.sha256(packed).hexdigest(),
            "meta_stride": META_STRIDE,
            "meta_header": META_HEADER,
            "meta_bytes": META_BYTES,
            "chunk_rows": CHUNK_ROWS,
            "max_chunks": MAX_CHUNKS,
            "progress_bytes": PROGRESS_BYTES,
            "sort_block": SORT_BLOCK,
            "sort_route_encoding": "g2p | (k << 24); g2p=source*(capacity+1)+slot",
            "sort_padding_encoding": "world*(capacity+1)",
            "route_directory_version": ROUTE_VERSION,
            "route_header_bytes": ROUTE_HEADER_BYTES,
            "route_entry_bytes": ROUTE_ENTRY_BYTES,
            "route_block_variants": list(ROUTE_BLOCK_VARIANTS),
            "route_generation": "host-managed nonzero u32 at route_generation pointer",
            "route_publication": "prepare, grid barrier, build_rows, grid barrier, finalize",
            "ingress_publication": (
                "prepare, directory-ready poll, monotonic payload_rows consume, "
                "per-source seal, per-block ready tags, finish"),
            "ingress_lds": "zero static helper LDS; block staging in exclusive per-source global state",
            "flags": self.flags,
            "weight_format": self.weight_format,
            "active_transport": "intra-node IPC, EP8",
            "ep16": "ABI bound only; separate transport not implemented",
        }


def reference_dispatch(*, x: np.ndarray, x_scale: np.ndarray,
                       topk_ids: np.ndarray, topk_weights: np.ndarray,
                       expert_map: Sequence[int], rank: int, world: int,
                       include_self: int = 1,
                       weight_format: str = "fp16") -> dict[str, Any]:
    """Build canonical destination buckets and their exact payloads.

    Device slot order is defined by atomic cursors, so validation keys buckets
    by ``home`` token rather than by physical slot.
    """
    x = np.asarray(x)
    x_scale = np.asarray(x_scale)
    ids = np.asarray(topk_ids, dtype=np.int32)
    weights = np.asarray(topk_weights, dtype=np.float32)
    emap = np.asarray(expert_map, dtype=np.uint32).reshape(-1)
    if x.ndim != 2 or x.shape[0] <= 0:
        raise ValueError("x must be [tokens,row_bytes]")
    if ids.shape != weights.shape or ids.ndim != 2 or ids.shape[0] != x.shape[0]:
        raise ValueError("topk ids/weights shape mismatch")
    topk = int(ids.shape[1])
    if not 1 <= topk <= MAX_TOPK:
        raise ValueError("topk outside ABI")
    if not 1 <= world <= MAX_WORLD or not 0 <= rank < world:
        raise ValueError("bad rank/world")
    if include_self not in (0, 1):
        raise ValueError("bad include_self")
    if weight_format not in ("bf16", "fp16"):
        raise ValueError("bad weight_format")
    if np.any(ids < 0) or np.any(ids >= emap.size):
        raise ValueError("expert id outside expert_map")
    mapped = emap[ids]
    dst_all = mapped >> 16
    lid_all = mapped & 0xFFFF
    if np.any(dst_all >= world):
        raise ValueError("expert_map destination outside world")
    wb_all = weight_bits(weights, weight_format)

    buckets: dict[int, list[dict[str, Any]]] = {d: [] for d in range(world)}
    route_count = [0 for _ in range(world)]
    for tok in range(ids.shape[0]):
        by_dst: dict[int, list[int]] = {}
        for k in range(topk):
            dst = int(dst_all[tok, k])
            if include_self == 0 and dst == rank:
                continue
            by_dst.setdefault(dst, []).append(k)
        for dst, ks in by_dst.items():
            routes = [{
                "k": int(k),
                "global_expert": int(ids[tok, k]),
                "lid": int(lid_all[tok, k]),
                "weight": float(weights[tok, k]),
                "weight_bits": int(wb_all[tok, k]),
            } for k in ks]
            buckets[dst].append({
                "home": int(tok),
                "payload": np.array(x[tok], copy=True),
                "scale": np.array(x_scale[tok], copy=True),
                "routes": routes,
            })
            route_count[dst] += len(routes)

    counts = [len(buckets[d]) for d in range(world)]
    prefixes = np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
    chunk_counts = [chunk_count(c) for c in counts]
    chunk_prefix = np.concatenate(([0], np.cumsum(chunk_counts))).astype(np.int32)
    if max(chunk_counts, default=0) > MAX_CHUNKS:
        raise ValueError("bucket count exceeds V809_MAX_CHUNKS")
    return {
        "buckets": buckets,
        "counts": counts,
        "prefix": prefixes,
        "chunk_counts": chunk_counts,
        "chunk_prefix": chunk_prefix,
        "total_chunks": int(chunk_prefix[-1]),
        "route_count": route_count,
        "weight_format": weight_format,
    }


__all__ = [
    "SCHEMA", "MAX_WORLD", "MAX_TOPK", "META_STRIDE", "META_HEADER",
    "META_BYTES", "CHUNK_ROWS", "MAX_CHUNKS", "PROGRESS_MAGIC",
    "PROGRESS_BYTES", "EXT_BYTES", "FLAG_INCLUDE_SELF", "FLAG_WEIGHT_FP16",
    "INGRESS_VERSION", "INGRESS_HEADER_BYTES", "SOURCE_INGRESS_STATE_BYTES",
    "BLOCK_INGRESS_STATE_BYTES", "INGRESS_MAX_BLOCKS", "INGRESS_READY_MAGIC",
    "INGRESS_DONE_MAGIC", "INGRESS_ERROR_MAGIC", "INGRESS_BLOCK_READY_MARKER",
    "INGRESS_STATUS_BUILDING", "INGRESS_STATUS_READY",
    "INGRESS_STATUS_COMPLETE", "INGRESS_STATUS_FAILED",
    "INGRESS_HEADER_DTYPE", "SOURCE_INGRESS_DTYPE", "BLOCK_INGRESS_DTYPE",
    "ROUTE_VERSION", "ROUTE_HEADER_BYTES", "ROUTE_ENTRY_BYTES",
    "ROUTE_BLOCK_VARIANTS", "ROUTE_BLOCK_PREFIX_VARIANTS",
    "ROUTE_READY_MAGIC", "ROUTE_ERROR_MAGIC", "CK_M64_BLOCK_ROWS",
    "CK_MAX_BLOCK_ROWS",
    "ck_route_capacity", "route_sort_capacity", "GRID_BARRIER_SLOTS",
    "DispatchExtension", "CkExtension", "ABI_BYTES", "CK_EXT_BYTES",
    "reference_m64_layout",
    "reference_dispatch", "pack_meta", "unpack_meta",
    "pack_progress", "unpack_progress", "chunk_count", "weight_bits",
    "bits_to_weight",
]
