#!/usr/bin/env python3
"""Stage geometry and the unwired EP8 IPC / SDMA executors."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from ep8_ipc import Ep8IpcViews

MAX_WORLD = 8

def _prefix_ends(values: list[int]) -> list[int]:
    out = [0]
    running = 0
    for value in values:
        running += int(value)
        out.append(running)
    return out


def stage_geometry(stage: str, all_send_ct: list[list[int]], *, rank: int,
                   world: int, element_bytes: int) -> dict[str, list[int]]:
    """Resolve one V406 stage against the exact RCCL all-to-all manifests.

    The hidden/meta receive buffers are ordered by source.  The combine receive
    buffer on a peer is ordered by that peer's original destination chunks.
    Both directions therefore need the gathered count matrix, not just the
    local rank's send row.
    """
    if stage not in ("hidden", "meta", "combine"):
        raise ValueError(f"unknown communication stage {stage!r}")
    if not (1 <= world <= MAX_WORLD):
        raise ValueError(f"world={world} outside [1, {MAX_WORLD}]")
    if len(all_send_ct) != world or any(len(row) != world for row in all_send_ct):
        raise ValueError("send-count matrix is not world x world")
    if any(int(value) < 0 for row in all_send_ct for value in row):
        raise ValueError("send-count matrix contains a negative count")
    if int(element_bytes) <= 0:
        raise ValueError("element_bytes must be positive")
    matrix = [[int(value) for value in row] for row in all_send_ct]
    if rank < 0 or rank >= world:
        raise ValueError(f"rank={rank} outside world={world}")

    if stage in ("hidden", "meta"):
        local = matrix[rank]
        src_prefix = _prefix_ends(local)
        counts = list(local)
        # Source chunks are concatenated on each destination rank.  Our chunk
        # starts after every lower-numbered source rank's chunk to that peer.
        dst_offsets = [sum(matrix[src][dst] for src in range(rank))
                       for dst in range(world)]
    else:
        # Local partial_bf16 is ordered by destination/source chunk.  Returning
        # chunk d to peer d starts after lower-numbered received-source chunks.
        recv_from_src = [matrix[src][rank] for src in range(world)]
        src_prefix = _prefix_ends(recv_from_src)
        counts = [matrix[dst][rank] for dst in range(world)]
        # Peer d receives our returning chunk at the slot allocated to this
        # rank in peer d's own original send_order.
        dst_offsets = [sum(matrix[dst][src] for src in range(rank))
                       for dst in range(world)]

    scaled_prefix = [value * int(element_bytes) for value in src_prefix]
    scaled_counts = [value * int(element_bytes) for value in counts]
    scaled_offsets = [value * int(element_bytes) for value in dst_offsets]
    for dst in range(world):
        if stage in ("hidden", "meta"):
            capacity = sum(matrix[src][dst] for src in range(world)) * int(element_bytes)
        else:
            capacity = sum(matrix[dst][src] for src in range(world)) * int(element_bytes)
        if scaled_offsets[dst] + scaled_counts[dst] > capacity:
            raise ValueError(
                f"{stage} destination peer {dst} range exceeds receive capacity")
    return {
        "source_prefix_bytes": scaled_prefix,
        "count_bytes": scaled_counts,
        "destination_offset_bytes": scaled_offsets,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Ep8IpcExecutor:
    """Legacy comm arm, NOT WIRED UP and NOT FUNCTIONAL.

    Nothing in this repository instantiates it. The driver entry point it calls,
    ``ep8_ipc_launch``, is a no-op stub in ep8_ipc_driver.cpp that returns 0 without
    moving any data, so ``launch_hidden`` / ``launch_meta`` / ``launch_combine`` would
    silently transfer nothing. The shipped MI308X EP8 path does its transport inside the
    megamoe HIP kernel via the frozen host launcher, not through this class. Do not use it
    as a benchmark arm without implementing the driver side first.
    """

    def __init__(self, ctx: dict, views: Ep8IpcViews) -> None:
        self.ctx = ctx
        self.views = views
        self.rank = int(ctx["rank"])
        self.world = int(ctx["world_size"])
        self.hidden = int(ctx["hidden"])
        self.hidden_bytes = self.hidden * 2
        self.all_send_ct = [list(map(int, x)) for x in ctx["all_send_ct"]]
        self.all_send_cm = [list(map(int, x)) for x in ctx["all_send_cm"]]
        self.launches = 0
        self.last_stage: dict[str, Any] | None = None

    def _launch_stage(self, stage: str, src_tensor: torch.Tensor,
                      dst_name: str, source_prefix: list[int], bytes_: list[int],
                      dst_offsets: list[int], *, vector16: bool) -> None:
        src_base = int(src_tensor.data_ptr())
        src_ptrs = [src_base + source_prefix[d] for d in range(self.world)]
        dst_ptrs = [self.views.pointer(dst_name, d, dst_offsets[d])
                    for d in range(self.world)]
        self.views.driver.launch(
            src_ptrs, dst_ptrs, bytes_, vector16=vector16,
            blocks=int(self.ctx.get("persistent_blocks", 80)))
        # V406 used host-visible completion plus a rank barrier between stages.
        # Keeping it inside the event window makes the measured communication
        # interval include the synchronization the direct-store path requires.
        torch.cuda.synchronize()
        dist.barrier()
        self.launches += 1
        self.last_stage = {
            "stage": stage,
            "world": self.world,
            "bytes": list(map(int, bytes_)),
            "source_prefix_bytes": list(map(int, source_prefix)),
            "destination_offset_bytes": list(map(int, dst_offsets)),
            "vector16": bool(vector16),
            "launch_index": self.launches,
        }

    def launch_hidden(self) -> None:
        if self.ctx["comm_arm"] != "ep8_ipc":
            raise RuntimeError("EP8 IPC executor called outside ep8_ipc arm")
        geometry = stage_geometry(
            "hidden", self.all_send_ct, rank=self.rank, world=self.world,
            element_bytes=self.hidden_bytes)
        self._launch_stage("hidden", self.ctx["send_hidden"], "recv_hidden",
                           geometry["source_prefix_bytes"],
                           geometry["count_bytes"],
                           geometry["destination_offset_bytes"], vector16=True)

    def launch_meta(self) -> None:
        if self.ctx["comm_arm"] != "ep8_ipc":
            raise RuntimeError("EP8 IPC executor called outside ep8_ipc arm")
        geometry = stage_geometry(
            "meta", self.all_send_cm, rank=self.rank, world=self.world,
            element_bytes=8)
        self._launch_stage("meta", self.ctx["send_meta"], "recv_meta",
                           geometry["source_prefix_bytes"],
                           geometry["count_bytes"],
                           geometry["destination_offset_bytes"], vector16=False)

    def launch_combine(self) -> None:
        if self.ctx["comm_arm"] != "ep8_ipc":
            raise RuntimeError("EP8 IPC executor called outside ep8_ipc arm")
        geometry = stage_geometry(
            "combine", self.all_send_ct, rank=self.rank, world=self.world,
            element_bytes=self.hidden_bytes)
        self._launch_stage("combine", self.ctx["partial_bf16"], "recv_back",
                           geometry["source_prefix_bytes"],
                           geometry["count_bytes"],
                           geometry["destination_offset_bytes"], vector16=True)


class SdmaExecutor:
    """Legacy C2 transport arm, NOT WIRED UP and NOT FUNCTIONAL.

    Nothing in this repository instantiates it. The design below describes the intended
    behaviour, but ``ep8_ipc_sdma_init`` / ``ep8_ipc_sdma_copy`` / ``ep8_ipc_sdma_shutdown``
    are no-op stubs in ep8_ipc_driver.cpp that return 0 without creating streams or copying
    anything, so no transfer happens and nothing is synchronized. Do not use it as a
    benchmark arm without implementing the driver side first.

    Intended design: each destination peer gets one persistent non-blocking stream, the
    caller's current stream is bridged with an event so the SDMA engine sees all work that
    produced the source buffer, and the transfer is complete before the method returns,
    matching C2's timed-stage synchronization.
    """

    def __init__(self, ctx: dict, views: Ep8IpcViews) -> None:
        self.ctx = ctx
        self.views = views
        self.rank = int(ctx["rank"])
        self.world = int(ctx["world_size"])
        self.hidden = int(ctx["hidden"])
        self.hidden_bytes = self.hidden * 2
        self.all_send_ct = [list(map(int, x)) for x in ctx["all_send_ct"]]
        self.all_send_cm = [list(map(int, x)) for x in ctx["all_send_cm"]]
        self.launches = 0
        self.last_stage: dict[str, Any] | None = None
        self.views.driver.init_sdma(self.world)

    def _launch_stage(self, stage: str, src_tensor: torch.Tensor,
                      dst_name: str, source_prefix: list[int], bytes_: list[int],
                      dst_offsets: list[int]) -> None:
        if self.ctx["comm_arm"] != "sdma":
            raise RuntimeError("SDMA executor called outside sdma arm")
        src_base = int(src_tensor.data_ptr())
        src_ptrs = [src_base + source_prefix[d] for d in range(self.world)]
        dst_ptrs = [self.views.pointer(dst_name, d, dst_offsets[d])
                    for d in range(self.world)]
        self.views.driver.sdma_copy(
            src_ptrs, dst_ptrs, bytes_, rank=self.rank, world=self.world)
        torch.cuda.synchronize()
        dist.barrier()
        self.launches += 1
        self.last_stage = {
            "stage": stage,
            "world": self.world,
            "transport": "V401/C2 hipMemcpyPeerAsync",
            "bytes": list(map(int, bytes_)),
            "source_prefix_bytes": list(map(int, source_prefix)),
            "destination_offset_bytes": list(map(int, dst_offsets)),
            "launch_index": self.launches,
        }

    def launch_hidden(self) -> None:
        geometry = stage_geometry(
            "hidden", self.all_send_ct, rank=self.rank, world=self.world,
            element_bytes=self.hidden_bytes)
        self._launch_stage(
            "hidden", self.ctx["send_hidden"], "recv_hidden",
            geometry["source_prefix_bytes"], geometry["count_bytes"],
            geometry["destination_offset_bytes"])

    def launch_meta(self) -> None:
        geometry = stage_geometry(
            "meta", self.all_send_cm, rank=self.rank, world=self.world,
            element_bytes=8)
        self._launch_stage(
            "meta", self.ctx["send_meta"], "recv_meta",
            geometry["source_prefix_bytes"], geometry["count_bytes"],
            geometry["destination_offset_bytes"])

    def launch_combine(self) -> None:
        geometry = stage_geometry(
            "combine", self.all_send_ct, rank=self.rank, world=self.world,
            element_bytes=self.hidden_bytes)
        self._launch_stage(
            "combine", self.ctx["partial_bf16"], "recv_back",
            geometry["source_prefix_bytes"], geometry["count_bytes"],
            geometry["destination_offset_bytes"])
