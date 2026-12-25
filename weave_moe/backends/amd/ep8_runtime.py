"""Production AMD gfx942 (MI308X) EP8 runtime helpers.

Model, weight, IPC, and launcher helpers for :mod:`weave_moe.backends.amd.runtime`.
"""
from __future__ import annotations

import ctypes
import gc  # noqa: F401
import hashlib  # noqa: F401
import json
import math  # noqa: F401
import os
import shutil
import statistics  # noqa: F401
import struct  # noqa: F401
import sys  # noqa: F401
import time  # noqa: F401
import traceback  # noqa: F401
from dataclasses import dataclass  # noqa: F401
from datetime import timedelta  # noqa: F401
from pathlib import Path
from types import SimpleNamespace  # noqa: F401
from typing import Any

if __package__:
    from . import _ep8_ipc_arena as _ipc_arena
    from . import _ep8_weights_ref as _weights_ref
else:
    from weave_moe.backends.amd import _ep8_ipc_arena as _ipc_arena
    from weave_moe.backends.amd import _ep8_weights_ref as _weights_ref

DEFAULT_SYMBOL = _weights_ref.DEFAULT_SYMBOL
FP8_MAX = _weights_ref.FP8_MAX
BLOCK = _weights_ref.BLOCK
ALIGN_BYTES = _weights_ref.ALIGN_BYTES
ModelSpec = _weights_ref.ModelSpec
MODEL_SPECS = _weights_ref.MODEL_SPECS
DEFAULT_MODEL_ORDER = _weights_ref.DEFAULT_MODEL_ORDER
DEFAULT_SEQLENS = _weights_ref.DEFAULT_SEQLENS
align_up = _weights_ref.align_up
file_sha256 = _weights_ref.file_sha256
tensor_sha256 = _weights_ref.tensor_sha256
save_json = _weights_ref.save_json
stable_seed = _weights_ref.stable_seed
default_repeat_for_s = _weights_ref.default_repeat_for_s
geomean = _weights_ref.geomean
shuffle_weight_16x16 = _weights_ref.shuffle_weight_16x16
make_activation_cpu = _weights_ref.make_activation_cpu
_quantize_weight_box_cpu = _weights_ref._quantize_weight_box_cpu
generate_model_weights = _weights_ref.generate_model_weights
load_route_table_cpu = _weights_ref.load_route_table_cpu
slice_cell_dynamic_cpu = _weights_ref.slice_cell_dynamic_cpu
quantize_activation = _weights_ref.quantize_activation
full_compare_f64 = _weights_ref.full_compare_f64
install_general_ep8_abi = _ipc_arena.install_general_ep8_abi
MaxIpcArena = _ipc_arena.MaxIpcArena
allocate_ep8_general = _ipc_arena.allocate_ep8_general

_LAUNCHER_POOL_SEQ = 0


def _copy_so_atomic(src: Path, dst: Path, expected_sha: str) -> None:
    """Copy a shared library without ever truncating an existing dlopen'd inode."""
    if dst.is_file() and file_sha256(dst) == expected_sha:
        return
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{id(dst)}.tmp"
    shutil.copyfile(src, tmp)
    if file_sha256(tmp) != expected_sha:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"launcher copy SHA mismatch for {dst}")
    os.replace(tmp, dst)


class PersistentLauncherPool:
    """Manage isolated preloaded launcher handles and their 800-byte kernel arguments."""

    def __init__(self, launcher_so: Path, work_dir: Path, rank: int,
                 grid_x: int = 80, block_x: int = 512) -> None:
        global _LAUNCHER_POOL_SEQ
        _LAUNCHER_POOL_SEQ += 1
        pool_id = _LAUNCHER_POOL_SEQ
        source_launcher = Path(launcher_so).resolve()
        source_sha = file_sha256(source_launcher)
        self.work_dir = Path(work_dir) / f".launcher_cache_rank{rank}_p{pool_id}"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.launcher_so = self.work_dir / "launcher_base.so"
        _copy_so_atomic(source_launcher, self.launcher_so, source_sha)
        self.launcher_sha = source_sha
        self.rank = rank
        self.grid_x = int(grid_x)
        self.block_x = int(block_x)
        self._handles: dict[tuple[str, str, str], dict[str, Any]] = {}

    def get(self, co_path: Path, symbol: str) -> dict[str, Any]:
        co_resolved = str(Path(co_path).resolve())
        co_sha256 = file_sha256(Path(co_resolved))
        key = (co_resolved, symbol, co_sha256)
        if key in self._handles:
            return self._handles[key]
        if len(self._handles) == 0:
            so_to_open = self.launcher_so
        else:
            self.work_dir.mkdir(parents=True, exist_ok=True)
            idx = len(self._handles)
            so_to_open = self.work_dir / f"launcher_{idx}_rank{self.rank}.so"
            _copy_so_atomic(self.launcher_so, so_to_open, self.launcher_sha)

        lib = ctypes.CDLL(str(so_to_open))
        vp, cp, sz, u32 = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32
        err = ctypes.create_string_buffer(4096)
        co_bytes = os.fsencode(co_resolved)
        sym_bytes = symbol.encode("utf-8")
        lib.megakernel_launch.argtypes = [cp, cp, vp, sz, u32, u32, u32, u32, u32, u32, u32, vp, cp, sz]
        lib.megakernel_launch.restype = ctypes.c_int
        if hasattr(lib, "megakernel_preload"):
            lib.megakernel_preload.argtypes = [cp, cp, cp, sz]
            lib.megakernel_preload.restype = ctypes.c_int
            rc = int(lib.megakernel_preload(co_bytes, sym_bytes, err, len(err)))
            if rc:
                raise RuntimeError(f"preload({co_resolved}, {symbol}) rc={rc}: {err.value.decode(errors='replace')}")
        zero_fn = None
        if hasattr(lib, "megakernel_zero_regions"):
            lib.megakernel_zero_regions.argtypes = [
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(sz),
                ctypes.c_int, vp, cp, sz,
            ]
            lib.megakernel_zero_regions.restype = ctypes.c_int
            zero_fn = lib.megakernel_zero_regions
        entry = {
            "lib": lib,
            "err": err,
            "co_bytes": co_bytes,
            "sym_bytes": sym_bytes,
            "co_sha256": co_sha256,
            "packet": None,
            "zero_regions_fn": zero_fn,
        }
        self._handles[key] = entry
        return entry

    def set_kernarg(self, entry: dict[str, Any], kernarg: bytes) -> None:
        entry["packet"] = ctypes.create_string_buffer(kernarg, len(kernarg))

    def zero_regions(self, entry: dict[str, Any], ptrs: Any, sizes: Any,
                     count: int, stream_handle: int) -> None:
        fn = entry.get("zero_regions_fn")
        if fn is None:
            raise RuntimeError("megakernel_zero_regions unavailable in host launcher")
        err = entry["err"]
        rc = int(fn(ptrs, sizes, count, ctypes.c_void_p(stream_handle), err, len(err)))
        if rc:
            raise RuntimeError(f"zero_regions rc={rc}: {err.value.decode(errors='replace')}")

    def launch(self, entry: dict[str, Any], stream_handle: int) -> None:
        pkt = entry["packet"]
        err = entry["err"]
        rc = int(entry["lib"].megakernel_launch(
            entry["co_bytes"], entry["sym_bytes"],
            ctypes.cast(pkt, ctypes.c_void_p), len(pkt),
            self.grid_x, 1, 1, self.block_x, 1, 1, 0,
            ctypes.c_void_p(stream_handle), err, len(err),
        ))
        if rc:
            raise RuntimeError(f"launch rc={rc}: {err.value.decode(errors='replace')}")

    def close(self) -> None:
        """Idempotently unload every code object and remove private library copies."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        unload_errors: list[str] = []
        for entry in self._handles.values():
            lib = entry.get("lib")
            # Release the hipModule_t explicitly before dlclose so the code object does
            # not leak across buffer destroy/recreate cycles (megakernel_unload is
            # idempotent; older .so builds without it are skipped).
            if lib is not None and hasattr(lib, "megakernel_unload"):
                try:
                    lib.megakernel_unload.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
                    lib.megakernel_unload.restype = ctypes.c_int
                    err = entry.get("err")
                    rc = int(lib.megakernel_unload(err, len(err) if err is not None else 0))
                    if rc != 0:
                        msg = ""
                        if err is not None:
                            try:
                                msg = err.value.decode(errors="replace")
                            except Exception:
                                msg = repr(err)
                        unload_errors.append(
                            f"megakernel_unload rc={rc}"
                            + (f": {msg}" if msg else ""))
                except Exception as exc:
                    unload_errors.append(f"megakernel_unload failed: {exc}")
            handle = getattr(lib, "_handle", None)
            if handle:
                try:
                    import _ctypes
                    _ctypes.dlclose(handle)
                except Exception:
                    pass
            entry["lib"] = None
            entry["packet"] = None
        self._handles.clear()
        work = getattr(self, "work_dir", None)
        if work is not None and Path(work).is_dir():
            shutil.rmtree(work, ignore_errors=True)
        if unload_errors:
            raise RuntimeError(
                "failed to unload megakernel code object(s): " + "; ".join(unload_errors))


def parse_co_map(co: Path | None, co_map_arg: str | None, models: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    if co is not None:
        p = Path(co).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"--co file not found: {p}")
        for m in models:
            result[m] = p
    if co_map_arg:
        maybe_file = Path(co_map_arg)
        if maybe_file.is_file():
            raw = json.loads(maybe_file.read_text(encoding="utf-8"))
            for m, p_str in raw.items():
                result[m] = Path(p_str).resolve()
        else:
            for item in co_map_arg.split(","):
                item = item.strip()
                if not item:
                    continue
                m, p_str = item.split("=", 1)
                result[m.strip()] = Path(p_str.strip()).resolve()
    missing = [m for m in models if m not in result]
    if missing:
        raise ValueError(f"missing .co mapping for models: {missing} (supply --co or --co-map)")
    for m, p in result.items():
        if not p.is_file():
            raise FileNotFoundError(f"model {m} .co not found: {p}")
    return result
