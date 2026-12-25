"""gfx942 EP8 runtime for the unified :func:`weave_mega_moe` entry point."""
from __future__ import annotations

import hashlib
import json
import os
import statistics
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import _runtime_workload_timer as _workload_timer
from . import ep8_runtime as _EP8_RUNTIME
from .amd_co import AMDCoRegistry, cache_root, normalize_ep8_env
from ._runtime_exec_helpers import _RuntimeExec
from ._runtime_setup_helpers import _RuntimeSetup

AMDEP8Timer = _workload_timer.AMDEP8Timer
AMDEP8Workload = _workload_timer.AMDEP8Workload
_PHASE_KEYS = _workload_timer._PHASE_KEYS
phase_view = _workload_timer.phase_view
_rank_max_phase = _workload_timer._rank_max_phase
_median_phase = _workload_timer._median_phase

_PKG = Path(__file__).resolve().parents[2]
_REPO = Path(__file__).resolve().parents[3]
_EP8 = _PKG / "include" / "amd" / "gfx942" / "ep8"
_BENCH = _EP8_RUNTIME

__all__ = [
    "AMDCoRegistry", "AMDEP8Runtime", "AMDEP8Timer", "AMDEP8Workload", "Any",
    "Dict", "Gfx942Ep8Buffer", "List", "Optional", "OrderedDict", "Path",
    "Sequence", "Tuple", "cache_root", "gfx942_fp8_mega_moe",
    "get_symm_buffer_for_gfx942_ep8", "get_symm_buffer_for_gfx942_mega_moe",
    "hashlib", "json", "normalize_ep8_env", "os", "phase_view", "statistics",
    "sys", "transform_weights_for_mega_moe_gfx942", "weave_mega_moe",
]


def _bench_module():
    return _EP8_RUNTIME


def _known_spec(num_experts: int, num_topk: int, hidden: int, intermediate_hidden: int):
    bench = _bench_module()
    for spec in bench.MODEL_SPECS.values():
        if (spec.experts, spec.topk, spec.hidden, spec.intermediate) == (
                num_experts, num_topk, hidden, intermediate_hidden):
            return spec
    raise ValueError(
        "gfx942 EP8 prebuilt artifacts currently cover the six repository model shapes; "
        f"got E={num_experts} K={num_topk} H={hidden} I={intermediate_hidden}")


class Gfx942Ep8Buffer:
    """Caller-visible EP8 inputs plus lazily initialized persistent IPC runtime."""

    def __init__(self, group, num_experts: int, num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int, num_shared_experts: int = 0,
                 mma_type: Optional[str] = "fp8xfp8", activation: str = "swiglu"):
        import torch
        import torch.distributed as dist

        if not getattr(torch.version, "hip", None):
            raise RuntimeError("Gfx942Ep8Buffer requires ROCm/PyTorch")
        if str(getattr(torch.cuda.get_device_properties(), "gcnArchName", "")).split(":")[0] != "gfx942":
            raise RuntimeError("Gfx942Ep8Buffer requires an MI308X/gfx942 device")
        if group.size() != 8 or dist.get_world_size() != 8:
            raise ValueError("gfx942 MegaMoE requires EP8 and the torchrun world group")
        if group.rank() != dist.get_rank():
            raise ValueError("gfx942 MegaMoE requires the world process group")
        if num_shared_experts or activation != "swiglu":
            raise NotImplementedError("gfx942 EP8 supports routed swiglu experts only")
        if mma_type not in (None, "auto", "2", "fp8", "fp8xfp8"):
            raise ValueError("gfx942 EP8 supports only fp8xfp8")
        if not (0 < num_max_tokens_per_rank <= 4096) or not (1 <= num_topk <= 12):
            raise ValueError("invalid EP8 token capacity or top-k")
        if hidden % 128 or intermediate_hidden % 128 or num_experts % 8:
            raise ValueError("EP8 requires E%8=0 and H/I divisible by 128")
        if num_experts // 8 > 64:
            # Refuse local_experts > 64 instead of launching a no-output kernel.
            raise ValueError("gfx942 EP8 requires num_experts/8 <= 64")

        self.group = group
        self.num_experts = int(num_experts)
        self.num_max_tokens_per_rank = int(num_max_tokens_per_rank)
        self.num_topk = int(num_topk)
        self.hidden = int(hidden)
        self.intermediate_hidden = int(intermediate_hidden)
        self.num_shared_experts = 0
        self.mma_type = "fp8xfp8"
        self.activation = "swiglu"
        self.spec = _known_spec(self.num_experts, self.num_topk, self.hidden, self.intermediate_hidden)
        self.model_name = self.spec.name
        self.device = torch.device("cuda", group.rank())
        torch.cuda.set_device(self.device)
        self.x = torch.empty(
            (self.num_max_tokens_per_rank, self.hidden),
            dtype=torch.float8_e4m3fnuz, device=self.device)
        self.x_sf = torch.empty(
            (self.num_max_tokens_per_rank, self.hidden // 128), dtype=torch.float32, device=self.device)
        self.topk_idx = torch.empty(
            (self.num_max_tokens_per_rank, self.num_topk), dtype=torch.int32, device=self.device)
        self.topk_weights = torch.empty(
            (self.num_max_tokens_per_rank, self.num_topk), dtype=torch.float32, device=self.device)
        self.registry = AMDCoRegistry(source_root=_REPO)
        self.prebuilt = {}
        self._runtime = None

    @property
    def runtime(self):
        if self._runtime is None:
            self._runtime = AMDEP8Runtime(self)
        return self._runtime

    def destroy(self):
        if self._runtime is not None:
            self._runtime.close()
        self._runtime = None
        self.x = self.x_sf = self.topk_idx = self.topk_weights = None
        self.group = None


def get_symm_buffer_for_gfx942_ep8(group, num_experts: int, num_max_tokens_per_rank: int,
                                   num_topk: int, hidden: int, intermediate_hidden: int,
                                   num_shared_experts: int = 0, mma_type: str = "fp8xfp8",
                                   activation: str = "swiglu") -> Gfx942Ep8Buffer:
    return Gfx942Ep8Buffer(
        group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
        num_shared_experts=num_shared_experts, mma_type=mma_type, activation=activation)


get_symm_buffer_for_gfx942_mega_moe = get_symm_buffer_for_gfx942_ep8


def transform_weights_for_mega_moe_gfx942(l1_weights, l2_weights):
    """Pass through contiguous Block-FP8 (e4m3fnuz + fp32 scale) for AMDEP8Runtime preshuffling."""
    return l1_weights, l2_weights


class AMDEP8Runtime(_RuntimeSetup, _RuntimeExec):
    """Persistent gfx942 EP8 launcher with lockstep-safe preparation.

    Every collective in prepare/_resolve runs unconditionally on all ranks. Rank-local
    validation failures ride ``local_error`` into the first-round status exchange so
    every rank rejects with the same message. The normal completed path issues exactly three collectives;
    caches never change how many collectives a completed step issues.
    """


def weave_mega_moe(y, l1_weights, l2_weights, buffer: Gfx942Ep8Buffer, selection, **kwargs):
    # Fold unsupported local arguments into the uniform collective rejection path.
    local_error = kwargs.pop("_amd_local_error", None)
    uneven_total = kwargs.pop("_amd_uneven_total", None)
    try:
        if kwargs.get("activation", "swiglu") != "swiglu":
            raise NotImplementedError("gfx942 EP8 implements swiglu only")
        if kwargs.get("activation_clamp") is not None:
            raise NotImplementedError("gfx942 EP8 does not implement activation_clamp")
        if kwargs.get("fast_math", True) is not True:
            raise NotImplementedError("gfx942 EP8 has only its native fast-math path")
        unsupported = set(kwargs) - {"activation", "activation_clamp", "fast_math"}
        if unsupported:
            raise ValueError(f"unsupported gfx942 EP8 arguments: {sorted(unsupported)}")
    except Exception as exc:
        if local_error is None:
            local_error = f"{type(exc).__name__}: {exc}"
    if uneven_total is not None:
        return buffer.runtime.launch(y, l1_weights, l2_weights, selection,
                                     local_error=local_error, uneven_total=uneven_total)
    return buffer.runtime.launch(y, l1_weights, l2_weights, selection, local_error=local_error)


def gfx942_fp8_mega_moe(y, l1_weights, l2_weights, sym_buffer: Gfx942Ep8Buffer, selection=None, **kwargs):
    return weave_mega_moe(y, l1_weights, l2_weights, sym_buffer, selection, **kwargs)
