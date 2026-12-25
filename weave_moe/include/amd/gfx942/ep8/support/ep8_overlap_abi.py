#!/usr/bin/env python3
"""Packed 272-byte OV1 kernarg suffix; layout mirrors device V983Ov1Ext exactly."""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, fields

_STRUCT = struct.Struct("<30Q8I")
assert _STRUCT.size == 272


@dataclass(frozen=True)
class Ov1Extension:
    peer_payload_ready_table: int
    recv_payload_ready: int
    peer_return_payload_table: int
    return_recv_payload: int
    peer_home_arrival_table: int
    home_arrival: int
    home_expected: int
    home_slots: int
    plan_flags: int
    a_tile_ready: int
    a_tile_rows_done: int
    stage1_tile_done: int
    row_n_done: int
    bucket_done: int
    bucket_route_rows: int
    bucket_sent: int
    row_route_id: int
    stage2_weights: int
    final_output: int
    gemm2_output: int
    ck_w2: int
    ck_w2_scale: int
    trace: int
    byte_counters: int
    scatter_time: int
    dispatch_time: int
    home_done: int
    post_control: int
    gemm_width: int
    peer_post_state_table: int
    hidden: int
    intermediate: int
    n1_blocks: int
    n2_blocks: int
    mode: int
    block_m: int
    comm_chunk_rows: int
    role_config: int

    def _check(self) -> None:
        pointer_fields = (
            "peer_payload_ready_table", "recv_payload_ready",
            "peer_return_payload_table", "return_recv_payload",
            "peer_home_arrival_table", "home_arrival", "home_expected",
            "home_slots", "plan_flags", "a_tile_ready", "a_tile_rows_done",
            "stage1_tile_done", "row_n_done", "bucket_done",
            "bucket_route_rows", "bucket_sent", "row_route_id",
            "stage2_weights", "final_output", "gemm2_output", "ck_w2",
            "ck_w2_scale", "trace", "byte_counters", "scatter_time",
            "dispatch_time", "home_done", "post_control",
            "peer_post_state_table",
        )
        for name in pointer_fields:
            value = int(getattr(self, name))
            if value <= 0 or value >= (1 << 64) or (value & 7):
                raise ValueError(f"{name} must be a nonzero 8-byte-aligned uint64")
        if self.hidden <= 0 or self.hidden % 128 != 0:
            raise ValueError(f"hidden={self.hidden} must be a positive multiple of 128")
        if self.intermediate <= 0 or self.intermediate % 128 != 0:
            raise ValueError(f"intermediate={self.intermediate} must be a positive multiple of 128")
        if self.gemm_width not in (128, 256) or self.hidden % self.gemm_width != 0:
            raise ValueError(f"invalid gemm_width={self.gemm_width} for hidden={self.hidden}")
        if self.n1_blocks != self.intermediate // 128:
            raise ValueError(f"n1_blocks={self.n1_blocks} != intermediate//128={self.intermediate // 128}")
        if self.n2_blocks != self.hidden // self.gemm_width:
            raise ValueError(f"n2_blocks={self.n2_blocks} != hidden//gemm_width={self.hidden // self.gemm_width}")
        if self.block_m not in (16, 32, 64, 128):
            raise ValueError(f"unsupported block_m={self.block_m}")
        if self.mode != 0 or self.role_config not in (0, 1, 2) or self.comm_chunk_rows <= 0:
            raise ValueError("mode=0, role_config in {0,1,2}, and comm_chunk_rows>0 required")

    def pack(self) -> bytes:
        self._check()
        return _STRUCT.pack(*(int(getattr(self, f.name)) for f in fields(self)))

    def receipt(self) -> dict[str, object]:
        packed = self.pack()
        return {"bytes": len(packed), "sha256": hashlib.sha256(packed).hexdigest(),
                "format": "<30Q8I", "fields": list(self.__dict__)}
