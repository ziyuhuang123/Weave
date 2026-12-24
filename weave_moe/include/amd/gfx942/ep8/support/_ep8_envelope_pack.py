#!/usr/bin/env python3
"""Packed ABI constants, CK suffix, progress/meta codecs and M64 route layout."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

SCHEMA = "weave-ep8-route-ingress-gemm1/1"
MAX_WORLD = 16
MAX_TOPK = 8
SORT_BLOCK = 32
META_STRIDE = 64
META_HEADER = 4096
META_BYTES = 64
CHUNK_ROWS = 8
MAX_CHUNKS = 512
PROGRESS_MAGIC = 0x44385052
PROGRESS_BYTES = 2112
FLAG_INCLUDE_SELF = 1
FLAG_WEIGHT_FP16 = 2
ROUTE_VERSION = 1
ROUTE_HEADER_BYTES = 128
ROUTE_ENTRY_BYTES = 16
ROUTE_BLOCK_VARIANTS = (32, 64, 128)
ROUTE_READY_MAGIC = 0x4438524459523031
ROUTE_ERROR_MAGIC = 0x4438524459453031
ROUTE_BLOCK_PREFIX_VARIANTS = 3
# Frozen CK stage-1 tile metadata: ck_m64_block_rows is an ABI constant.
CK_M64_BLOCK_ROWS = 64
# Maximum runtime route block_m; this controls worst-case route-table capacity.
# The frozen CK M64 metadata and the runtime M128 capacity are independent.
CK_MAX_BLOCK_ROWS = 128
GRID_BARRIER_SLOTS = 16
INGRESS_VERSION = 1
INGRESS_HEADER_BYTES = 128
SOURCE_INGRESS_STATE_BYTES = 48
BLOCK_INGRESS_STATE_BYTES = 32
INGRESS_MAX_BLOCKS = 131072
INGRESS_READY_MAGIC = 0x4438494E47523131
INGRESS_DONE_MAGIC = 0x4438494E47444E31
INGRESS_ERROR_MAGIC = 0x4438494E47455231
INGRESS_BLOCK_READY_MARKER = 0x424C4B52
INGRESS_STATUS_BUILDING = 0
INGRESS_STATUS_READY = 1
INGRESS_STATUS_COMPLETE = 2
INGRESS_STATUS_FAILED = 3

INGRESS_HEADER_DTYPE = np.dtype({
    "names": [
        "magic", "version", "generation", "status", "error_code", "world",
        "capacity", "topk", "nexp", "block_variant", "block_m", "block_count",
        "max_blocks", "route_rows", "source_stride_bytes",
    ] + [f"reserved{i}" for i in range(16)],
    "formats": ["<u8"] + ["<u4"] * 30,
    "offsets": [0] + list(range(8, 128, 4)),
    "itemsize": INGRESS_HEADER_BYTES,
})
SOURCE_INGRESS_DTYPE = np.dtype({
    "names": [
        "generation", "observed_rows", "claim", "sealed_generation",
        "stage_error", "stage_ok", "stage_previous", "stage_current",
        "stage_generation", "stage_bm", "stage_tag",
    ],
    "formats": ["<u4"] * 10 + ["<u8"],
    "offsets": [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40],
    "itemsize": SOURCE_INGRESS_STATE_BYTES,
})
BLOCK_INGRESS_DTYPE = np.dtype({
    "names": ["ready_tag", "generation", "seen", "valid_rows", "lid",
              "reserved0", "reserved1"],
    "formats": ["<u8", "<u4", "<u4", "<u4", "<u4", "<u4", "<u4"],
    "offsets": [0, 8, 12, 16, 20, 24, 28],
    "itemsize": BLOCK_INGRESS_STATE_BYTES,
})

_EXT = struct.Struct("<18Q10I17Q2I3Q2I")
EXT_BYTES = _EXT.size
_CK = struct.Struct("<15Q12I")
CK_EXT_BYTES = _CK.size
ABI_BYTES = EXT_BYTES + CK_EXT_BYTES
_META = struct.Struct("<II8H8H24x")
assert _META.size == META_BYTES
assert EXT_BYTES == 360
assert CK_EXT_BYTES == 168 and ABI_BYTES == 528


def route_sort_capacity(*, world: int, capacity: int, topk: int,
                        local_experts: int) -> int:
    """Worst-case sorted rows: all received routes plus one 32-row tail each."""
    return (int(world) * int(capacity) * int(topk) +
            int(local_experts) * SORT_BLOCK)


def ck_route_capacity(*, world: int, capacity: int, topk: int,
                      local_experts: int) -> int:
    """Worst-case runtime-M row table: routes plus one max-M tail per expert.

    ``CK_MAX_BLOCK_ROWS`` is intentionally independent of the frozen CK
    ``ck_m64_block_rows == 64`` ABI field.  Runtime M32/M64/M128 all share
    this allocation bound so one code object can serve every selected shape.
    """
    return (int(world) * int(capacity) * int(topk) +
            int(local_experts) * CK_MAX_BLOCK_ROWS)


def _nonzero_u64(name: str, value: int) -> int:
    value = int(value)
    if value <= 0 or value >= 1 << 64 or value & 7:
        raise ValueError(f"{name} must be a nonzero 8-byte-aligned uint64")
    return value


def chunk_count(rows: int) -> int:
    rows = int(rows)
    if rows < 0:
        raise ValueError("negative row count")
    return (rows + CHUNK_ROWS - 1) // CHUNK_ROWS


def weight_bits(values: np.ndarray, weight_format: str) -> np.ndarray:
    """Convert f32 router weights to the exact 16-bit metadata representation."""
    values = np.asarray(values, dtype=np.float32)
    if weight_format == "fp16":
        return np.asarray(values, dtype=np.float16).view(np.uint16)
    if weight_format == "bf16":
        raw = values.view(np.uint32)
        rounded = (raw + np.uint32(0x7FFF) + ((raw >> 16) & 1)) >> 16
        return rounded.astype(np.uint16)
    raise ValueError("weight_format must be 'bf16' or 'fp16'")


def bits_to_weight(bits: np.ndarray, weight_format: str) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.uint16)
    if weight_format == "fp16":
        return bits.view(np.float16).astype(np.float32)
    if weight_format == "bf16":
        return (bits.astype(np.uint32) << 16).view(np.float32)
    raise ValueError("weight_format must be 'bf16' or 'fp16'")


@dataclass(frozen=True)
class CkExtension:
    """Appended fail-closed CK stage1 ABI; all fields are checked before use."""
    ck_a: int
    ck_a_scale: int
    ck_b: int
    ck_b_scale: int
    ck_dense_a: int
    ck_dense_a_scale: int
    ck_stage1_output: int
    ck_quant_output: int
    ck_quant_scale: int
    ck_m64_sorted_ids: int
    ck_m64_expert_ids: int
    ck_m64_offsets: int
    ck_m64_cursors: int
    ck_max_token_id: int
    ck_diagnostics: int
    ck_route_rows: int
    ck_num_tokens: int
    ck_dense_row_capacity: int
    ck_hidden: int
    ck_intermediate: int
    ck_local_experts: int
    ck_topk: int = 1
    ck_groups_per_row: int = 0
    ck_m64_block_rows: int = 64
    ck_n_block_cols: int = 128
    ck_route_sentinel: int = 0
    ck_flags: int = 0

    def _check(self) -> None:
        names = (
            "ck_a", "ck_a_scale", "ck_b", "ck_b_scale", "ck_dense_a",
            "ck_dense_a_scale", "ck_stage1_output", "ck_quant_output",
            "ck_quant_scale", "ck_m64_sorted_ids", "ck_m64_expert_ids",
            "ck_m64_offsets", "ck_m64_cursors", "ck_max_token_id",
            "ck_diagnostics",
        )
        for name in names:
            _nonzero_u64(name, getattr(self, name))
        if self.ck_a != self.ck_dense_a:
            raise ValueError("ck_a must alias ck_dense_a")
        if self.ck_a_scale != self.ck_dense_a_scale:
            raise ValueError("ck_a_scale must alias ck_dense_a_scale")
        if int(self.ck_route_rows) <= 0 or int(self.ck_route_rows) >= 1 << 31:
            raise ValueError("ck_route_rows outside supported range")
        if int(self.ck_num_tokens) <= 0 or int(self.ck_num_tokens) >= 1 << 31:
            raise ValueError("ck_num_tokens outside supported range")
        if int(self.ck_dense_row_capacity) <= int(self.ck_route_rows):
            raise ValueError("dense CK capacity must include the sentinel row")
        if int(self.ck_hidden) <= 0 or int(self.ck_hidden) % 128:
            raise ValueError("ck_hidden must be a positive multiple of 128")
        if int(self.ck_hidden) // 128 % 2:
            raise ValueError("CK stage1 requires an even K-block count")
        if int(self.ck_intermediate) <= 0 or int(self.ck_intermediate) % 128:
            raise ValueError("ck_intermediate must be a positive multiple of 128")
        if int(self.ck_local_experts) <= 0:
            raise ValueError("ck_local_experts must be positive")
        if int(self.ck_topk) != 1:
            raise ValueError("weave CK route ids require topk=1")
        if int(self.ck_groups_per_row) != int(self.ck_hidden) // 128:
            raise ValueError("ck_groups_per_row must equal hidden/128")
        if int(self.ck_m64_block_rows) != 64 or int(self.ck_n_block_cols) != 128:
            raise ValueError("weave CK tile geometry must be M64/N128")
        if int(self.ck_route_sentinel) != int(self.ck_route_rows):
            raise ValueError("ck_route_sentinel must equal declared route capacity")
        if int(self.ck_flags) != 0:
            raise ValueError("ck_flags must be zero")

    def pack(self) -> bytes:
        self._check()
        return _CK.pack(
            self.ck_a, self.ck_a_scale, self.ck_b, self.ck_b_scale,
            self.ck_dense_a, self.ck_dense_a_scale, self.ck_stage1_output,
            self.ck_quant_output, self.ck_quant_scale, self.ck_m64_sorted_ids,
            self.ck_m64_expert_ids, self.ck_m64_offsets, self.ck_m64_cursors,
            self.ck_max_token_id, self.ck_diagnostics, self.ck_route_rows,
            self.ck_num_tokens, self.ck_dense_row_capacity, self.ck_hidden,
            self.ck_intermediate, self.ck_local_experts, self.ck_topk,
            self.ck_groups_per_row, self.ck_m64_block_rows,
            self.ck_n_block_cols, self.ck_route_sentinel, self.ck_flags,
        )


def pack_progress(*, meta_ready: int = 0, payload_rows: int = 0,
                  chunk_done: Sequence[int] = ()) -> bytes:
    """Pack the 2,112-byte SourceProgress record used by the device ABI."""
    meta_ready = int(meta_ready)
    payload_rows = int(payload_rows)
    if meta_ready < 0 or meta_ready >= 1 << 64:
        raise ValueError("meta_ready outside uint64")
    if not 0 <= payload_rows <= MAX_CHUNKS * CHUNK_ROWS:
        raise ValueError("payload_rows outside progress capacity")
    if len(chunk_done) > MAX_CHUNKS:
        raise ValueError("chunk_done exceeds MAX_CHUNKS")
    raw = bytearray(PROGRESS_BYTES)
    struct.pack_into("<QQ", raw, 0, meta_ready, payload_rows)
    for index, value in enumerate(chunk_done):
        value = int(value)
        if not 0 <= value < 1 << 32:
            raise ValueError("chunk_done value outside uint32")
        struct.pack_into("<I", raw, 16 + index * 4, value)
    return bytes(raw)


def unpack_progress(raw: bytes | bytearray | memoryview) -> dict[str, Any]:
    if len(raw) != PROGRESS_BYTES:
        raise ValueError("SourceProgress size mismatch")
    meta_ready, payload_rows = struct.unpack_from("<QQ", raw, 0)
    chunks = np.frombuffer(raw, dtype="<u4", count=MAX_CHUNKS, offset=16)
    return {
        "meta_ready": int(meta_ready),
        "payload_rows": int(payload_rows),
        "chunk_done": chunks.copy(),
    }


def pack_meta(home: int, routes: Sequence[Mapping[str, Any]], *,
              max_topk: int = MAX_TOPK) -> bytes:
    if not 0 <= len(routes) <= max_topk:
        raise ValueError("invalid route count")
    lids = [int(r["lid"]) for r in routes]
    wbits = [int(r["weight_bits"]) & 0xFFFF for r in routes]
    lids += [0] * (max_topk - len(lids))
    wbits += [0] * (max_topk - len(wbits))
    return _META.pack(int(home), len(routes), *lids, *wbits)


def unpack_meta(raw: bytes, weight_format: str = "fp16", *,
                max_topk: int = MAX_TOPK) -> dict[str, Any]:
    if len(raw) != META_BYTES:
        raise ValueError("metadata stride mismatch")
    vals = _META.unpack(raw)
    home, nexp = vals[:2]
    lids = list(vals[2:2 + max_topk])
    bits = np.asarray(vals[2 + max_topk:2 + 2 * max_topk], dtype=np.uint16)
    return {
        "home": int(home),
        "nexp": int(nexp),
        "lid": [int(x) for x in lids],
        "weight_bits": [int(x) for x in bits],
        "weights": [float(x) for x in bits_to_weight(bits, weight_format)],
    }


def reference_m64_layout(*, expert_counts: Sequence[int],
                         sorted_ids: Sequence[int],
                         expert_offsets: Sequence[int], capacity: int,
                         topk: int, world: int, local_experts: int,
                         max_topk: int = MAX_TOPK) -> dict[str, Any]:
    """Build the exact dense M64 route order used by the weave device transform.

    Real routes stay in the v964 expert-bucket order.  Their CK id is the new
    dense row index (topk=1), so every valid id is contiguous and padding uses
    one sentinel equal to the padded row count.
    """
    counts = np.asarray(expert_counts, dtype=np.int64).reshape(-1)
    ids = np.asarray(sorted_ids, dtype=np.uint32).reshape(-1)
    offsets = np.asarray(expert_offsets, dtype=np.int64).reshape(-1)
    if counts.size != local_experts or offsets.size != local_experts + 1:
        raise ValueError("M64 expert count/offset shape mismatch")
    if np.any(counts < 0) or capacity <= 0 or not 1 <= topk <= max_topk:
        raise ValueError("invalid M64 source shape")
    padded = ((counts + 63) // 64) * 64
    m64_offsets = np.concatenate(([0], np.cumsum(padded))).astype(np.int64)
    route_prefix = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    if m64_offsets[-1] >= 1 << 31 or route_prefix[-1] >= 1 << 31:
        raise ValueError("M64 route table exceeds int32")
    if np.any(offsets[1:] < offsets[:-1]) or offsets[0] != 0:
        raise ValueError("invalid v964 expert offsets")
    sentinel = int(m64_offsets[-1])
    rows = np.full(sentinel, sentinel, dtype=np.int32)
    blocks = np.full((sentinel + 63) // 64, -1, dtype=np.int32)
    sources: list[tuple[int, int, int, int, int]] = []
    seen_rows: set[int] = set()
    for lid in range(local_experts):
        count = int(counts[lid])
        if count > offsets[lid + 1] - offsets[lid]:
            raise ValueError("expert count exceeds 32-row source span")
        begin = int(m64_offsets[lid])
        end = int(m64_offsets[lid + 1])
        for r in range(count):
            old = int(ids[int(offsets[lid]) + r])
            g2p, k = old & 0xFFFFFF, old >> 24
            src = g2p // (capacity + 1)
            slot = g2p - src * (capacity + 1)
            if src >= world or slot >= capacity or k >= topk:
                raise ValueError("invalid v964 route identity")
            row = begin + r
            if row in seen_rows or not 0 <= row < sentinel:
                raise ValueError("duplicate or out-of-range M64 dense row")
            seen_rows.add(row)
            rows[row] = row
            sources.append((lid, r, src, slot, k))
        for block in range(begin // 64, end // 64):
            blocks[block] = lid
    if blocks.size and np.any(blocks < 0):
        raise ValueError("M64 block has no unique expert")
    return {
        "m64_offsets": m64_offsets,
        "route_prefix": route_prefix,
        "sorted_ids": rows,
        "expert_ids": blocks,
        "sources": sources,
        "m64_rows": sentinel,
        "total_routes": int(route_prefix[-1]),
        "sentinel": sentinel,
    }
