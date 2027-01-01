"""Trusted, immutable EP8 tiered tables on the deferred HIP stream.

The native module is built explicitly. No runtime compilation or external
library path is used. CPU evaluation remains available without a HIP build.
"""
from __future__ import annotations

import ctypes
import math
from functools import lru_cache
from importlib.util import find_spec
from numbers import Integral, Real

from ..costmodel import _model_deploy_doc as abi

from ..costmodel._model_amd_table import (
    AMD_COEFF_STRIDE, AMD_META_STRIDE, AMD_FLAG_ADAPTIVE, AMD_FLAG_OWNER_COMM,
)


def available(pipe):
    if find_spec("weave_moe._hip_routing_native") is None:
        return False
    props = pipe._torch.cuda.get_device_properties(pipe._device)
    return getattr(props, "gcnArchName", "").split(":", 1)[0] == "gfx942"


@lru_cache(maxsize=1)
def _get_native_launch():
    from .. import _hip_routing_native
    library = ctypes.CDLL(_hip_routing_native.__file__)
    launch = library.weave_launch_pick_tiered_ep8_gfx942
    launch.argtypes = (
        [ctypes.c_void_p] * 6 + [ctypes.c_int] * 6 +
        [ctypes.c_double] * 2 + [ctypes.c_void_p] * 3
    )
    launch.restype = ctypes.c_int
    return library, launch


def _cpu_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    return int(value)


def _cpu_real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real CPU scalar")
    return float(value)


def _packed_bytes(buffer, kind, elements=None):
    try:
        view = memoryview(buffer)
    except TypeError as exc:
        raise TypeError("packed table fields must support the buffer protocol") from exc
    if view.ndim != 1 or not view.contiguous:
        raise ValueError("packed table buffers must be contiguous and one-dimensional")
    if kind == "d":
        valid_type = view.format == "d" and view.itemsize == 8
    else:
        valid_type = view.itemsize == 4 and view.format in ("i", "l")
    if not valid_type:
        raise TypeError(f"invalid packed {kind} buffer type")
    if elements is not None and view.nbytes != elements * view.itemsize:
        raise ValueError(
            f"packed buffer has {view.nbytes} bytes; expected "
            f"{elements * view.itemsize}"
        )
    return view.nbytes


def _validate_table(table, experts):
    if table.layout != "tiered5":
        raise ValueError("HipPicker requires the exact tiered5 table layout")
    if _cpu_int(table.world, "table.world") != 8:
        raise ValueError("HipPicker is EP8-only")
    if _cpu_int(table.epr, "table.epr") != experts // 8:
        raise ValueError("table EP geometry does not match the pipeline")

    variants = _cpu_int(table.num_variants, "table.num_variants")
    if not 1 <= variants <= 128:
        raise ValueError("tiered5 variant count must be in [1, 128]")
    if len(table.names) != variants:
        raise ValueError("table.names length does not match num_variants")
    default_idx = _cpu_int(table.default_idx, "table.default_idx")
    if not -1 <= default_idx < variants:
        raise ValueError("invalid table.default_idx")

    bms = tuple(_cpu_int(bm, "table block size") for bm in table.bms)
    if not 1 <= len(bms) <= 8:
        raise ValueError("tiered5 requires between one and eight block sizes")
    if len(set(bms)) != len(bms) or any(
            bm <= 0 or bm > 0x7FFFFFFF for bm in bms):
        raise ValueError("block sizes must be distinct positive int32 values")

    params = table.params_buf
    meta = table.meta_buf
    adtab = table.adtab_buf
    _packed_bytes(params, "d", variants * AMD_COEFF_STRIDE)
    _packed_bytes(meta, "i", abi.HW_META_HEADER + variants * AMD_META_STRIDE)
    adtab_bytes = _packed_bytes(adtab, "d")

    if (int(meta[0]) != abi.HW_META_MAGIC or int(meta[1]) != 8
            or int(meta[2]) != experts // 8 or int(meta[3]) != len(bms)):
        raise ValueError("invalid tiered5 metadata header")
    if not all(math.isfinite(float(value)) for value in params):
        raise ValueError("non-finite tiered5 parameter")
    if not all(math.isfinite(float(value)) for value in adtab):
        raise ValueError("non-finite tiered5 adaptive-table entry")

    adaptive_end = 0
    for variant in range(variants):
        po = variant * AMD_COEFF_STRIDE
        mo = abi.HW_META_HEADER + variant * AMD_META_STRIDE
        bm1_index = int(meta[mo])
        bm2_index = int(meta[mo + 1])
        flags = int(meta[mo + 2])
        ad_offset = int(meta[mo + 3])
        bm1 = int(meta[mo + 4])
        if not 0 <= bm1_index < len(bms) or not 0 <= bm2_index < len(bms):
            raise ValueError("invalid tiered5 block-size index")
        if flags & ~(AMD_FLAG_ADAPTIVE | AMD_FLAG_OWNER_COMM):
            raise ValueError("unsupported tiered5 variant flags")
        if bm1 != bms[bm1_index] or float(params[po + 25]) != bm1:
            raise ValueError("inconsistent tiered5 primary block size")
        if float(params[po + 26]) != bms[bm2_index]:
            raise ValueError("inconsistent tiered5 secondary block size")
        if flags & AMD_FLAG_ADAPTIVE:
            if ad_offset != adaptive_end:
                raise ValueError("non-canonical tiered5 adaptive-table offset")
            adaptive_end += 20
        elif ad_offset != 0:
            raise ValueError("non-adaptive variant has an adaptive-table offset")
    if adtab_bytes != adaptive_end * 8:
        raise ValueError("adaptive-table byte length does not match metadata")
    return bms, default_idx


class HipPicker:
    def __init__(self, pipe, table):
        torch = pipe._torch
        experts = _cpu_int(pipe.num_experts, "pipe.num_experts")
        world = _cpu_int(pipe.world, "pipe.world")
        if world != 8 or not 8 <= experts <= 512 or experts % 8:
            raise ValueError("HipPicker requires EP8 and 8..512 experts")
        if not pipe._is_cuda or not getattr(torch.version, "hip", None):
            raise RuntimeError("HipPicker requires a HIP tensor pipeline")

        device = pipe._device
        if not isinstance(device, torch.device):
            device = torch.device(device)
        if device.type != "cuda" or device.index is None:
            raise ValueError("pipeline device must be an indexed HIP device")
        if not available(pipe):
            raise ValueError("the native tiered5 picker targets gfx942")

        stream = pipe._stream
        if stream is None:
            raise ValueError("HipPicker requires an explicit pipeline stream")
        if torch.cuda.current_stream(device) != stream:
            raise RuntimeError("construction must occur on the pipeline stream")

        bms, default_idx = _validate_table(table, experts)
        self._torch = torch
        self._device = device
        self._stream = stream
        self._experts = experts
        self._variants = _cpu_int(table.num_variants, "table.num_variants")
        self._default_idx = default_idx
        self._bms = bms
        self._n_bm = len(bms)
        self._library, self._launch = _get_native_launch()

        with torch.cuda.stream(stream):
            self._rows = torch.empty(
                (8, 18 + self._n_bm), dtype=torch.int64, device=device
            )
            self._params = torch.tensor(
                list(table.params_buf), dtype=torch.float64, device=device
            )
            self._meta = torch.tensor(
                list(table.meta_buf), dtype=torch.int32, device=device
            )
            self._bms_gpu = torch.tensor(
                list(bms), dtype=torch.int32, device=device
            )
            adaptive_values = list(table.adtab_buf)
            # The ABI requires a non-null pointer even without adaptive variants.
            self._adtab = torch.tensor(
                adaptive_values if adaptive_values else [0.0],
                dtype=torch.float64,
                device=device,
            )

    def _check_tensor(self, tensor, dtype, shape, name):
        if tensor.dtype != dtype:
            raise TypeError(f"{name} has the wrong dtype")
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{name} must have shape {shape}")
        if tensor.device != self._device:
            raise ValueError(f"{name} is on the wrong device")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")

    def run(self, vec, ref_bm, guard, scale, index, values):
        ref_bm = _cpu_int(ref_bm, "ref_bm")
        if ref_bm != -1 and ref_bm not in self._bms:
            raise ValueError("ref_bm must be -1 or a packed block size")
        guard = _cpu_real(guard, "guard")
        if not math.isfinite(guard) or not 0.0 <= guard <= 1.0:
            raise ValueError("guard must be finite and in [0, 1]")
        scale = _cpu_real(scale, "scale")
        if not math.isfinite(scale) or scale != 1.0:
            raise ValueError("the exact HIP picker requires scale == 1.0")

        torch = self._torch
        self._check_tensor(
            vec, torch.int32, (self._experts + 16,), "vec"
        )
        self._check_tensor(index, torch.int32, (1,), "index")
        self._check_tensor(values, torch.float64, (2,), "values")
        if torch.cuda.current_stream(self._device) != self._stream:
            raise RuntimeError("run must execute on the pipeline stream")

        with torch.cuda.device(self._device):
            status = self._launch(
                vec.data_ptr(), self._rows.data_ptr(), self._params.data_ptr(),
                self._meta.data_ptr(), self._adtab.data_ptr(), self._bms_gpu.data_ptr(),
                self._experts, 8, self._n_bm, self._variants, self._default_idx, ref_bm,
                guard, scale, index.data_ptr(), values.data_ptr(), self._stream.cuda_stream,
            )
        if status != 0:
            raise RuntimeError(
                f"weave_launch_pick_tiered_ep8_gfx942 failed with HIP error {status}"
            )
