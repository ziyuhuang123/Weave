#!/usr/bin/env python3
"""ctypes binding for the V407 EP8 IPC-vs-C2-SDMA diagnostic.

Only receive buffers are exported: send buffers are local to each rank.  For a
destination peer, the opened IPC alias plus that peer's base offset gives the
actual remote chunk address.  The EP8 IPC direct-store kernel and the C2
``hipMemcpyPeerAsync`` transport consume the same stage geometry.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import threading
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

try:
    from . import _ep8_ipc_pool as _pool
except ImportError:
    import sys as _sys
    from pathlib import Path as _Path
    _support_dir = str(_Path(__file__).resolve().parent)
    if _support_dir not in _sys.path:
        _sys.path.insert(0, _support_dir)
    import _ep8_ipc_pool as _pool

MAX_WORLD = _pool.MAX_WORLD
_prefix_ends = _pool._prefix_ends
stage_geometry = _pool.stage_geometry
sha256_file = _pool.sha256_file
Ep8IpcExecutor = _pool.Ep8IpcExecutor
SdmaExecutor = _pool.SdmaExecutor

HANDLE_BYTES = 64
HERE = Path(__file__).resolve().parent
DEFAULT_LIB = HERE / "libep8_ipc_driver.so"
LIB_PATH = Path(os.environ.get("EP8_IPC_LIB", str(DEFAULT_LIB))).resolve()


class Ep8IpcDriver:
    def __init__(self) -> None:
        if not LIB_PATH.is_file():
            raise FileNotFoundError(
                f"{LIB_PATH}; run v407/audit/build_ep8_ipc_driver.sh first")
        self.lib = ctypes.CDLL(str(LIB_PATH))
        self.lib_sha256 = sha256_file(LIB_PATH)
        self.lib.ep8_ipc_driver_version.restype = ctypes.c_int
        if self.lib.ep8_ipc_driver_version() != 407:
            raise RuntimeError("unexpected ep8_ipc_driver ABI version")
        vp = ctypes.c_void_p
        u64p = ctypes.POINTER(ctypes.c_uint64)
        cp = ctypes.c_char_p
        self.lib.ep8_ipc_get_view.argtypes = [
            vp, ctypes.c_size_t, vp, ctypes.c_size_t,
            cp, u64p, u64p, u64p, ctypes.POINTER(ctypes.c_int),
            cp, ctypes.c_size_t]
        self.lib.ep8_ipc_get_view.restype = ctypes.c_int
        self.lib.ep8_ipc_open_view.argtypes = [cp, ctypes.POINTER(vp), cp, ctypes.c_size_t]
        self.lib.ep8_ipc_open_view.restype = ctypes.c_int
        self.lib.ep8_ipc_close_view.argtypes = [vp, cp, ctypes.c_size_t]
        self.lib.ep8_ipc_close_view.restype = ctypes.c_int
        self.lib.ep8_ipc_launch.argtypes = [
            u64p, u64p, u64p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            vp, cp, ctypes.c_size_t]
        self.lib.ep8_ipc_launch.restype = ctypes.c_int
        self.lib.ep8_ipc_sdma_init.argtypes = [ctypes.c_int, cp, ctypes.c_size_t]
        self.lib.ep8_ipc_sdma_init.restype = ctypes.c_int
        self.lib.ep8_ipc_sdma_copy.argtypes = [
            u64p, u64p, u64p, ctypes.c_int, ctypes.c_int, vp, cp,
            ctypes.c_size_t]
        self.lib.ep8_ipc_sdma_copy.restype = ctypes.c_int
        self.lib.ep8_ipc_sdma_info.argtypes = [
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            cp, ctypes.c_size_t]
        self.lib.ep8_ipc_sdma_info.restype = ctypes.c_int
        self.lib.ep8_ipc_sdma_shutdown.argtypes = [cp, ctypes.c_size_t]
        self.lib.ep8_ipc_sdma_shutdown.restype = ctypes.c_int
        self.lib.ep8_ipc_kernel_info.argtypes = [
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), cp, ctypes.c_size_t]
        self.lib.ep8_ipc_kernel_info.restype = ctypes.c_int
        self._lock = threading.Lock()

    @staticmethod
    def _check(rc: int, err: ctypes.Array[ctypes.c_char], what: str) -> None:
        if rc:
            msg = ctypes.string_at(err).decode(errors="replace") if err.value else ""
            raise RuntimeError(f"{what} rc={rc}: {msg}")

    def get_view(self, tensor: torch.Tensor) -> dict[str, Any]:
        if not tensor.is_cuda or not tensor.is_contiguous():
            raise ValueError("IPC view requires a contiguous CUDA tensor")
        storage = tensor.untyped_storage()
        handle = ctypes.create_string_buffer(HANDLE_BYTES)
        base = ctypes.c_uint64()
        off = ctypes.c_uint64()
        span = ctypes.c_uint64()
        source = ctypes.c_int()
        err = ctypes.create_string_buffer(4096)
        rc = self.lib.ep8_ipc_get_view(
            ctypes.c_void_p(int(tensor.data_ptr())),
            int(tensor.numel() * tensor.element_size()),
            ctypes.c_void_p(int(storage.data_ptr())), int(storage.nbytes()),
            handle, ctypes.byref(base), ctypes.byref(off), ctypes.byref(span),
            ctypes.byref(source), err, ctypes.sizeof(err))
        self._check(int(rc), err, "ep8_ipc_get_view")
        return {
            "handle": bytes(handle.raw),
            "base_addr": int(base.value),
            "base_offset": int(off.value),
            "range_bytes": int(span.value),
            "tensor_bytes": int(tensor.numel() * tensor.element_size()),
            "storage_bytes": int(storage.nbytes()),
            "handle_source": int(source.value),
        }

    def open_view(self, handle: bytes) -> int:
        if len(handle) != HANDLE_BYTES:
            raise ValueError(f"IPC handle length {len(handle)} != {HANDLE_BYTES}")
        alias = ctypes.c_void_p()
        err = ctypes.create_string_buffer(4096)
        rc = self.lib.ep8_ipc_open_view(
            ctypes.create_string_buffer(handle, len(handle)),
            ctypes.byref(alias), err, ctypes.sizeof(err))
        self._check(int(rc), err, "ep8_ipc_open_view")
        return int(alias.value or 0)

    def close_view(self, alias: int) -> None:
        if not alias:
            return
        err = ctypes.create_string_buffer(4096)
        rc = self.lib.ep8_ipc_close_view(
            ctypes.c_void_p(alias), err, ctypes.sizeof(err))
        self._check(int(rc), err, "ep8_ipc_close_view")

    def launch(self, src: list[int], dst: list[int], bytes_: list[int], *,
               vector16: bool, blocks: int = 80) -> None:
        world = len(src)
        if not (1 <= world <= MAX_WORLD) or len(dst) != world or len(bytes_) != world:
            raise ValueError("ep8_ipc launch vectors must have equal world lengths")
        u64 = ctypes.c_uint64
        s = (u64 * world)(*[int(x) for x in src])
        d = (u64 * world)(*[int(x) for x in dst])
        n = (u64 * world)(*[int(x) for x in bytes_])
        stream = int(torch.cuda.current_stream().cuda_stream)
        err = ctypes.create_string_buffer(4096)
        with self._lock:
            rc = self.lib.ep8_ipc_launch(
                s, d, n, world, int(blocks), 1 if vector16 else 0,
                ctypes.c_void_p(stream), err, ctypes.sizeof(err))
            self._check(int(rc), err, "ep8_ipc_launch")

    def init_sdma(self, world: int) -> None:
        err = ctypes.create_string_buffer(4096)
        with self._lock:
            rc = self.lib.ep8_ipc_sdma_init(int(world), err, ctypes.sizeof(err))
            self._check(int(rc), err, "ep8_ipc_sdma_init")

    def sdma_copy(self, src: list[int], dst: list[int], bytes_: list[int],
                  *, rank: int, world: int) -> None:
        if not (1 <= world <= MAX_WORLD) or len(src) != world or len(dst) != world:
            raise ValueError("SDMA copy vectors must have equal world lengths")
        if len(bytes_) != world or not (0 <= rank < world):
            raise ValueError("invalid SDMA byte vector or rank")
        u64 = ctypes.c_uint64
        s = (u64 * world)(*[int(x) for x in src])
        d = (u64 * world)(*[int(x) for x in dst])
        n = (u64 * world)(*[int(x) for x in bytes_])
        stream = int(torch.cuda.current_stream().cuda_stream)
        err = ctypes.create_string_buffer(4096)
        with self._lock:
            rc = self.lib.ep8_ipc_sdma_copy(
                s, d, n, int(world), int(rank), ctypes.c_void_p(stream),
                err, ctypes.sizeof(err))
            self._check(int(rc), err, "ep8_ipc_sdma_copy")

    def sdma_info(self) -> dict[str, int]:
        world = ctypes.c_int()
        streams = ctypes.c_int()
        err = ctypes.create_string_buffer(4096)
        with self._lock:
            rc = self.lib.ep8_ipc_sdma_info(
                ctypes.byref(world), ctypes.byref(streams), err,
                ctypes.sizeof(err))
            self._check(int(rc), err, "ep8_ipc_sdma_info")
        return {"world": int(world.value), "peer_streams": int(streams.value)}

    def shutdown_sdma(self) -> None:
        err = ctypes.create_string_buffer(4096)
        with self._lock:
            rc = self.lib.ep8_ipc_sdma_shutdown(err, ctypes.sizeof(err))
            self._check(int(rc), err, "ep8_ipc_sdma_shutdown")

    def kernel_info(self) -> dict[str, Any]:
        ints = [ctypes.c_int() for _ in range(7)]
        err = ctypes.create_string_buffer(4096)
        rc = self.lib.ep8_ipc_kernel_info(
            *[ctypes.byref(x) for x in ints], err, ctypes.sizeof(err))
        self._check(int(rc), err, "ep8_ipc_kernel_info")
        keys = ("num_regs", "sgpr_count", "lds_static_bytes",
                "dynamic_lds_bytes", "occupancy_blocks_per_cu",
                "threads", "comm_waves")
        return dict(zip(keys, [int(x.value) for x in ints]))


_DRIVER: Ep8IpcDriver | None = None


def get_driver() -> Ep8IpcDriver:
    global _DRIVER
    if _DRIVER is None:
        _DRIVER = Ep8IpcDriver()
    return _DRIVER


class Ep8IpcViews:
    """One exported base view per receive buffer, opened on every peer."""

    NAMES = ("recv_hidden", "recv_meta", "recv_back")

    def __init__(self, tensors: dict[str, torch.Tensor], *, rank: int,
                 world_size: int) -> None:
        if not (1 <= world_size <= MAX_WORLD):
            raise ValueError(f"world_size={world_size} outside IPC limit")
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.driver = get_driver()
        self.local: dict[str, dict[str, Any]] = {}
        for name in self.NAMES:
            tensor = tensors[name]
            view = self.driver.get_view(tensor)
            view.update({"tensor": tensor, "name": name})
            self.local[name] = view
            print(
                f"V407_IPC_VIEW rank={self.rank} name={name} "
                f"source={view['handle_source']} base_offset={view['base_offset']} "
                f"tensor_bytes={view['tensor_bytes']} "
                f"storage_bytes={view['storage_bytes']} "
                f"range_bytes={view['range_bytes']}", flush=True)
        wire_local = {
            name: {
                "handle": bytes(self.local[name]["handle"]),
                "base_addr": int(self.local[name]["base_addr"]),
                "base_offset": int(self.local[name]["base_offset"]),
                "range_bytes": int(self.local[name]["range_bytes"]),
                "tensor_bytes": int(self.local[name]["tensor_bytes"]),
                "storage_bytes": int(self.local[name]["storage_bytes"]),
                "handle_source": int(self.local[name]["handle_source"]),
            }
            for name in self.NAMES
        }
        gathered: list[dict[str, dict[str, Any]] | None] = [None] * world_size
        # Never pickle CUDA tensors into all_gather_object; only IPC metadata
        # crosses the control plane.
        dist.all_gather_object(gathered, wire_local)
        if any(x is None for x in gathered):
            raise RuntimeError("missing IPC metadata from a rank")
        self.meta: list[dict[str, dict[str, Any]]] = [
            {k: dict(v) for k, v in x.items()} for x in gathered if x is not None]
        if len(self.meta) != world_size:
            raise RuntimeError("IPC metadata rank count mismatch")
        self.aliases: dict[str, dict[int, int]] = {name: {} for name in self.NAMES}
        # open_view can fail on one rank only, so the barrier below must still be reached:
        # raising out of the loop would leave every peer waiting in dist.barrier().
        open_error: Exception | None = None
        for name in self.NAMES:
            for peer in range(world_size):
                if peer == self.rank:
                    self.aliases[name][peer] = int(self.local[name]["base_addr"])
                    continue
                try:
                    self.aliases[name][peer] = self.driver.open_view(
                        self.meta[peer][name]["handle"])
                except Exception as exc:
                    open_error = exc
                    break
            if open_error is not None:
                break
        dist.barrier()
        if open_error is not None:
            for name in self.NAMES:
                for peer, alias in self.aliases[name].items():
                    if peer != self.rank and alias:
                        try:
                            self.driver.close_view(alias)
                        except Exception:
                            pass
                self.aliases[name].clear()
            raise RuntimeError(f"ep8_ipc open_view failed: {open_error}")

    def pointer(self, name: str, peer: int, offset: int = 0) -> int:
        base = self.aliases[name][peer]
        base_off = int(self.meta[peer][name]["base_offset"])
        limit = int(self.meta[peer][name]["tensor_bytes"])
        if offset < 0 or offset > limit:
            raise ValueError(f"{name} peer {peer} offset {offset} outside {limit}")
        return base + base_off + int(offset)

    def close(self) -> None:
        # A failed close must not skip the remaining aliases or the barrier: the peers are
        # waiting in dist.barrier(), so raising early hangs the whole job.
        errors: list[str] = []
        for name in self.NAMES:
            for peer, alias in self.aliases[name].items():
                if peer != self.rank and alias:
                    try:
                        self.driver.close_view(alias)
                    except Exception as exc:
                        errors.append(f"{name} peer {peer}: {exc}")
            self.aliases[name].clear()
        dist.barrier()
        if errors:
            raise RuntimeError("ep8_ipc close_view failed: " + "; ".join(errors))

    def receipt(self) -> dict[str, Any]:
        return {
            "schema": "weave-hip-ipc/1",
            "rank": self.rank,
            "world_size": self.world_size,
            "driver_lib": str(LIB_PATH),
            "driver_lib_sha256": self.driver.lib_sha256,
            "buffers": {
                name: {
                    "handle_sha256": hashlib.sha256(
                        self.local[name]["handle"]).hexdigest(),
                    "base_offset": int(self.local[name]["base_offset"]),
                    "range_bytes": int(self.local[name]["range_bytes"]),
                    "tensor_bytes": int(self.local[name]["tensor_bytes"]),
                    "storage_bytes": int(self.local[name]["storage_bytes"]),
                    "handle_source": int(self.local[name]["handle_source"]),
                }
                for name in self.NAMES
            },
            # kernel_info / sdma_info come from the no-op driver entry points, so these are
            # driver-reported placeholders (zeros / fixed world), not measured properties.
            "kernel": self.driver.kernel_info(),
            "kernel_and_sdma_source": "ep8_ipc_driver stub entry points; not a measurement",
            "sdma_transport": {
                "implementation": "V401/C2 hipMemcpyPeerAsync",
                "runtime": self.driver.sdma_info(),
            },
        }


def provenance() -> dict[str, Any]:
    d = get_driver()
    return {
        "status": "EP8_IPC_DRIVER_DIAGNOSTIC",
        "driver_lib": str(LIB_PATH),
        "driver_lib_sha256": d.lib_sha256,
        "kernel": d.kernel_info(),
        "sdma_transport": d.sdma_info(),
        "source": (
            "EP8 IPC communication kernel from v406/audit/c3_wave_driver.cpp; "
            "SDMA arm uses v401/C2 hipMemcpyPeerAsync with one stream per peer"),
    }
