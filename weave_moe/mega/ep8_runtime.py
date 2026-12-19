"""Production AMD gfx942 (MI308X) EP8 runtime helpers.

Model shape table, code-object ABI installation, symmetric IPC arena, persistent launcher
pool, activation quantization and weight transforms used by
:mod:`weave_moe.mega.amd_ep8`.  This module has no CLI, no benchmark report and no
selftest: the measurement driver lives in
``weave_moe/include/amd/gfx942/ep8/bench_ep8.py`` and imports from here.
"""
from __future__ import annotations

import os
from pathlib import Path

import ctypes
from dataclasses import dataclass
from datetime import timedelta
import gc
import hashlib
import json
import math
import shutil
import statistics
import struct
import sys
import time
import traceback
from types import SimpleNamespace
from typing import Any

DEFAULT_SYMBOL = "v1864_ov1_runtime_roles"
FP8_MAX = 240.0  # float(torch.finfo(torch.float8_e4m3fnuz).max)
BLOCK = 128
ALIGN_BYTES = 4096


@dataclass(frozen=True)
class ModelSpec:
    name: str
    experts: int
    topk: int
    hidden: int
    intermediate: int
    route_file: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "minimax_m3": ModelSpec("minimax_m3", 128, 4, 6144, 3072, "minimax_m3_S262144.pt"),
    "qwen38max": ModelSpec("qwen38max", 512, 10, 8192, 2048, "qwen38max_S262144.pt"),
    "DeepSeek-V4-Flash": ModelSpec("DeepSeek-V4-Flash", 256, 6, 4096, 2048, "DeepSeek-V4-Flash_S262144.pt"),
    "Qwen3.5-35B-A3B": ModelSpec("Qwen3.5-35B-A3B", 256, 8, 2048, 512, "Qwen3.5-35B-A3B_S262144.pt"),
    "Qwen3.5-122B-A10B": ModelSpec("Qwen3.5-122B-A10B", 256, 8, 3072, 1024, "Qwen3.5-122B-A10B_S262144.pt"),
    "Qwen3.5-397B-A17B": ModelSpec("Qwen3.5-397B-A17B", 512, 10, 4096, 1024, "Qwen3.5-397B-A17B_S262144.pt"),
}
DEFAULT_MODEL_ORDER = list(MODEL_SPECS.keys())
DEFAULT_SEQLENS = [16, 128, 1024, 8192, 16384]


def align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return (int(n) + align - 1) & ~(align - 1)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_sha256(tensor: Any) -> str:
    import torch
    value = tensor.detach().cpu().contiguous()
    if value.dtype == torch.bfloat16:
        value = value.view(torch.uint16)
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def save_json(path: Path, doc: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def stable_seed(*parts: Any) -> int:
    text = "|".join(str(x) for x in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little") & ((1 << 63) - 1)


def default_repeat_for_s(global_s: int) -> int:
    if global_s <= 128:
        return 30
    if global_s <= 1024:
        return 20
    return 10


def geomean(values: list[float]) -> float | None:
    if not values:
        return None
    return math.exp(sum(math.log(v) for v in values) / len(values))


def shuffle_weight_16x16(x: Any) -> Any:
    """Pure-PyTorch CK [16, 16] B-matrix preshuffle (NEVER imports aiter).

    Verified byte-for-byte identical against `weight_source_randn_cpu_v1/rank0.pt`:
      - `ck_w1_u8 == shuffle_weight_16x16(w13_u8)` (direct [gate, up] row order)
      - `ck_w2_u8 == shuffle_weight_16x16(w2_u8)`
      - `ck_w1_scale == sf13` and `ck_w2_scale == sf2` (unshuffled per-128x128 float32 scales)
    """
    if "aiter" in sys.modules:
        raise RuntimeError("FORBIDDEN: `aiter` must never be imported in weave_moe EP8 runtime")
    if x.ndim != 3:
        raise ValueError(f"shuffle_weight_16x16 expects [E, N, K] tensor, got {tuple(x.shape)}")
    _, n, k = x.shape
    if n % 16 != 0 or k % 32 != 0:
        raise ValueError(f"shuffle_weight_16x16 requires N%16==0 and K%32==0, got {tuple(x.shape)}")
    return x.view(-1, n // 16, 16, k // 32, 2, 16).permute(0, 1, 3, 4, 2, 5).contiguous().view_as(x)


def make_activation_cpu(local_tokens: int, source_rank: int, hidden: int, seed_base: int, torch: Any) -> Any:
    """Exact deterministic BF16 activation matching `ep8_common.make_activation`."""
    g = torch.Generator(device="cpu")
    g.manual_seed(stable_seed(seed_base, "activation", local_tokens, source_rank, hidden))
    x32 = torch.randn((local_tokens, hidden), generator=g, dtype=torch.float32, device="cpu")
    return x32.to(torch.bfloat16).contiguous()


def _quantize_weight_box_cpu(rows: int, cols: int, generator: Any, out: Any, scale_out: Any, torch: Any) -> None:
    if rows % BLOCK or cols % BLOCK:
        raise ValueError(f"weight dimensions ({rows}, {cols}) must be 128-aligned")
    for rb in range(0, rows, BLOCK):
        raw = torch.randn((BLOCK, cols), generator=generator, dtype=torch.float32, device="cpu")
        blocks = raw.reshape(BLOCK, cols // BLOCK, BLOCK)
        amax = blocks.abs().amax(dim=(0, 2))
        scale = (amax * (1.0 / FP8_MAX)).clamp_min(1e-12)
        q = (blocks / scale[None, :, None]).to(torch.float8_e4m3fnuz).view(torch.uint8)
        out[rb:rb + BLOCK].copy_(q.reshape(BLOCK, cols))
        scale_out[rb // BLOCK].copy_(scale)


def generate_model_weights(spec: ModelSpec, rank: int, world_size: int, seed_base: int,
                           torch: Any, weight_device: str = "cpu") -> dict[str, Any]:
    """Generate genuine `randn` FP8 e4m3fnuz natural + CK [16, 16] shuffled weights.

    When `weight_device == 'cpu'` (default), every byte matches `ep8_common.generate_weights_cpu`
    and `weight_source_randn_cpu_v1/rank{rank}.pt` 100% bit-for-bit.
    When `weight_device == 'cuda'`, generates directly on the rank's GPU in ~20ms.
    """
    if spec.experts % world_size:
        raise ValueError(f"E={spec.experts} not divisible by world={world_size}")
    el = spec.experts // world_size
    h, inter = spec.hidden, spec.intermediate
    if h % BLOCK or inter % BLOCK:
        raise ValueError(f"(H={h}, I={inter}) must be multiples of {BLOCK}")
    seed = stable_seed(seed_base, "weights", spec.name, rank, world_size)
    if weight_device == "cpu":
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(min(16, max(4, (os.cpu_count() or 32) // 8)))
        try:
            g = torch.Generator(device="cpu")
            g.manual_seed(seed)
            w13 = torch.empty((el, 2 * inter, h), dtype=torch.uint8, device="cpu")
            sf13 = torch.empty((el, 2 * inter // BLOCK, h // BLOCK), dtype=torch.float32, device="cpu")
            w2 = torch.empty((el, h, inter), dtype=torch.uint8, device="cpu")
            sf2 = torch.empty((el, h // BLOCK, inter // BLOCK), dtype=torch.float32, device="cpu")
            for e in range(el):
                _quantize_weight_box_cpu(2 * inter, h, g, w13[e], sf13[e], torch)
                _quantize_weight_box_cpu(h, inter, g, w2[e], sf2[e], torch)
            ck_w1 = shuffle_weight_16x16(w13)
            ck_w2 = shuffle_weight_16x16(w2)
        finally:
            torch.set_num_threads(prev_threads)
    else:
        dev = torch.device(weight_device)
        g = torch.Generator(device=dev)
        g.manual_seed(seed)
        w13 = torch.empty((el, 2 * inter, h), dtype=torch.uint8, device=dev)
        sf13 = torch.empty((el, 2 * inter // BLOCK, h // BLOCK), dtype=torch.float32, device=dev)
        w2 = torch.empty((el, h, inter), dtype=torch.uint8, device=dev)
        sf2 = torch.empty((el, h // BLOCK, inter // BLOCK), dtype=torch.float32, device=dev)
        for e in range(el):
            raw13 = torch.randn((2 * inter, h), generator=g, dtype=torch.float32, device=dev)
            b13 = raw13.reshape(2 * inter // BLOCK, BLOCK, h // BLOCK, BLOCK)
            s13 = (b13.abs().amax(dim=(1, 3)) * (1.0 / FP8_MAX)).clamp_min(1e-12)
            q13 = (b13 / s13[:, None, :, None]).to(torch.float8_e4m3fnuz).view(torch.uint8)
            w13[e].copy_(q13.reshape(2 * inter, h))
            sf13[e].copy_(s13)
            del raw13, b13, s13, q13

            raw2 = torch.randn((h, inter), generator=g, dtype=torch.float32, device=dev)
            b2 = raw2.reshape(h // BLOCK, BLOCK, inter // BLOCK, BLOCK)
            s2 = (b2.abs().amax(dim=(1, 3)) * (1.0 / FP8_MAX)).clamp_min(1e-12)
            q2 = (b2 / s2[:, None, :, None]).to(torch.float8_e4m3fnuz).view(torch.uint8)
            w2[e].copy_(q2.reshape(h, inter))
            sf2[e].copy_(s2)
            del raw2, b2, s2, q2
        ck_w1 = shuffle_weight_16x16(w13)
        ck_w2 = shuffle_weight_16x16(w2)
    return {
        "w13_u8": w13,
        "w2_u8": w2,
        "sf13": sf13,
        "sf2": sf2,
        "ck_w1_u8": ck_w1,
        "ck_w1_scale": sf13.clone().contiguous(),
        "ck_w2_u8": ck_w2,
        "ck_w2_scale": sf2.clone().contiguous(),
        "seed": seed,
    }


def load_route_table_cpu(routes_dir: Path, spec: ModelSpec, torch: Any) -> tuple[Any, Any, str]:
    path = Path(routes_dir) / spec.route_file
    if not path.is_file():
        raise FileNotFoundError(f"missing route file for {spec.name}: {path}")
    sha = file_sha256(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    topk_idx = payload["topk_idx"]
    topk_weights = payload["topk_weights"]
    if topk_idx.ndim != 2 or topk_idx.shape[1] != spec.topk:
        raise RuntimeError(f"{path}: unexpected topk_idx shape {tuple(topk_idx.shape)} for K={spec.topk}")
    if topk_weights.shape != topk_idx.shape:
        raise RuntimeError(f"{path}: topk_weights shape {tuple(topk_weights.shape)} != {tuple(topk_idx.shape)}")
    return topk_idx, topk_weights, sha


def slice_cell_dynamic_cpu(spec: ModelSpec, global_s: int, rank: int, world: int,
                           topk_idx_full: Any, topk_weights_full: Any,
                           act_seed: int, torch: Any) -> dict[str, Any]:
    """Slice exact per-rank real routes and generate BF16 activations on CPU.

    Matches `dynamic_s{S}_realroute_v1` byte-for-byte:
      - Contiguous rank slice `[rank * tpr : (rank + 1) * tpr]` where `tpr = S // 8`.
      - `topk_weights` rounded `FP16 -> FP32` to match FP16 metadata wire rounding.
      - `expert_map[e] = ((e // local_experts) << 16) | (e % local_experts)`.
    """
    if global_s <= 0 or global_s % world != 0:
        raise ValueError(f"global_s={global_s} must be a positive multiple of world={world}")
    if topk_idx_full.shape[0] < global_s:
        raise ValueError(f"route table rows {topk_idx_full.shape[0]} < global_s {global_s}")
    t_local = global_s // world
    local_experts = spec.experts // world
    lo, hi = rank * t_local, (rank + 1) * t_local
    ids = topk_idx_full[lo:hi].to(torch.int32).contiguous()
    # Dispatch metadata carries FP16 weight bits; round identically for reference & kernel.
    weights = topk_weights_full[lo:hi].to(torch.float16).to(torch.float32).contiguous()
    if bool(((ids < 0) | (ids >= spec.experts)).any()):
        raise RuntimeError(f"{spec.name} S={global_s} rank={rank}: expert id out of [0, {spec.experts})")
    sorted_ids, _ = ids.sort(dim=1)
    if bool((sorted_ids[:, 1:] == sorted_ids[:, :-1]).any()):
        raise RuntimeError(f"{spec.name} S={global_s} rank={rank}: duplicate expert in token topk row")
    x_bf16 = make_activation_cpu(t_local, rank, spec.hidden, act_seed, torch)
    e_arange = torch.arange(spec.experts, dtype=torch.int32, device="cpu")
    expert_map = (((e_arange // local_experts) << 16) | (e_arange % local_experts)).to(torch.int32).contiguous()
    hist_row = torch.bincount(ids.long().reshape(-1), minlength=spec.experts).to(torch.int32).contiguous()
    return {
        "x_bf16": x_bf16,
        "topk_ids": ids,
        "topk_weights": weights,
        "expert_map": expert_map,
        "hist_row": hist_row,
    }


def quantize_activation(x: Any, torch: Any) -> tuple[Any, Any]:
    """Pure-PyTorch per-128 FNUZ activation quantization -> contiguous [tokens, groups]."""
    if x.dtype != torch.bfloat16 or x.ndim != 2 or x.shape[1] % 128:
        raise ValueError("expected BF16 [tokens, hidden] with hidden divisible by 128")
    maximum = float(torch.finfo(torch.float8_e4m3fnuz).max)
    rows, hidden = x.shape
    blocks = x.float().reshape(rows, hidden // 128, 128)
    amax = blocks.abs().amax(dim=-1).clamp_min(1.0e-10)
    scale = (amax * (1.0 / maximum)).contiguous()
    quant = (blocks / scale[..., None]).clamp(-maximum, maximum).to(torch.float8_e4m3fnuz)
    return quant.reshape(rows, hidden).contiguous(), scale


def full_compare_f64(actual: Any, expected: Any, rank: int, actual_path: Any, expected_path: Any,
                     rel_l2_gate: float = 0.02, max_row_gate: float = 0.05, save_arrays: bool = False) -> dict[str, Any]:
    """Full-tensor elementwise verification in FP64 with rel-L2, row and cosine gates."""
    import torch
    import ep8_reference as reference_module
    if actual.shape != expected.shape or actual.ndim != 2:
        raise ValueError("full output requires matching rank-local [tokens, hidden] tensors")
    if save_arrays:
        if actual_path is None or expected_path is None:
            raise ValueError("array paths required")
        actual_path, expected_path = Path(actual_path), Path(expected_path)
        actual_path.parent.mkdir(parents=True, exist_ok=True)
        expected_path.parent.mkdir(parents=True, exist_ok=True)
        actual.detach().float().cpu().numpy().astype("<f4", copy=False).tofile(actual_path)
        expected.detach().float().cpu().numpy().astype("<f4", copy=False).tofile(expected_path)
    finite = bool(torch.isfinite(actual).all().item() and torch.isfinite(expected).all().item())
    result: dict[str, Any] = {
        "schema": "weave-ep8-full-reference-result/2",
        "rank": int(rank),
        "finite": finite,
        "all_elements_checked": int(actual.numel()),
        "shape": list(actual.shape),
        "actual_sha256": reference_module._tensor_sha256(actual),
        "expected_sha256": reference_module._tensor_sha256(expected),
        "hash_dtype": "little-endian float32, full tensor row-major",
        "arrays_retained": bool(save_arrays),
        "all_elements_compared": True,
        "diagnostic_arithmetic": "FP64 subtraction/ratio/reduction and cosine",
    }
    if save_arrays:
        result.update(actual_path=str(actual_path), expected_path=str(expected_path))
    if not finite:
        result.update(correct=False, reason="nonfinite actual or reference",
                      rel_l2=None, max_row_rel_l2=None, cosine=None, max_abs=None, max_rel=None)
        return result
    mismatch = 0
    max_abs = 0.0
    max_rel = 0.0
    error2 = 0.0
    actual2 = 0.0
    reference2 = 0.0
    dot = 0.0
    max_row = 0.0
    for lo in range(0, actual.shape[0], 32):
        a = actual[lo:lo + 32].double()
        b = expected[lo:lo + 32].double()
        diff = a - b
        max_abs = max(max_abs, float(diff.abs().max().item()))
        max_rel = max(max_rel, float((diff.abs() / b.abs().clamp_min(1e-6)).max().item()))
        mismatch += int((diff.abs() > (0.02 + 0.02 * b.abs())).sum().item())
        error2 += float(diff.square().sum().item())
        actual2 += float(a.square().sum().item())
        reference2 += float(b.square().sum().item())
        dot += float((a * b).sum().item())
        max_row = max(max_row, float((diff.square().sum(1) / b.square().sum(1).clamp_min(1e-30)).sqrt().max().item()))
    rel_l2 = (error2 / max(reference2, 1e-30)) ** 0.5
    cosine = dot / max((actual2 * reference2) ** 0.5, 1e-30)
    result.update(
        correct=bool(rel_l2 <= rel_l2_gate and max_row <= max_row_gate and cosine > 0.99),
        rel_l2=rel_l2,
        max_row_rel_l2=max_row,
        cosine=cosine,
        max_abs=max_abs,
        max_rel=max_rel,
        rel_denominator_floor=1e-6,
        mismatches_atol0p02_rtol0p02=mismatch,
        thresholds={"rel_l2": rel_l2_gate, "max_row_rel_l2": max_row_gate, "cosine_exclusive_min": 0.99},
        comparison="every element of every token row and output channel on this rank",
    )
    return result


def install_general_ep8_abi(abi: Any, ep8_overlap_abi: Any) -> None:
    """Generalize host-side ABI validators in memory while keeping exact 800-byte wire layout.

    - `ep8_envelope_abi` wire format remains `<18Q10I17Q2I3Q2I` (360B) + `<15Q12I` (168B) = 528B.
      Raises `abi.MAX_TOPK` from 8 -> 16 so `K=10` models (`qwen38max`, `Qwen3.5-397B-A17B`)
      pack cleanly without altering struct field offsets.
    - `ep8_overlap_abi` wire format remains `<30Q8I` (272B), total kernarg = 800B.
      Generalizes `Ov1Extension._check` from fixed `(4096, 2048, 16, 32)` to arbitrary
      128-aligned `(hidden, intermediate)` with `n1_blocks = intermediate // 128` and
      `n2_blocks = hidden // gemm_width`.
    """
    abi.MAX_TOPK = 16

    def _general_ov1_check(self: Any) -> None:
        pointer_names = [
            name for name in self.__dataclass_fields__
            if name.endswith("_table") or name in {
                "recv_payload_ready", "return_recv_payload", "home_arrival", "home_expected",
                "home_slots", "plan_flags", "a_tile_ready", "a_tile_rows_done", "stage1_tile_done",
                "row_n_done", "bucket_done", "bucket_route_rows", "bucket_sent", "row_route_id",
                "stage2_weights", "final_output", "gemm2_output", "ck_w2", "ck_w2_scale", "trace",
                "byte_counters", "scatter_time", "dispatch_time", "home_done", "post_control",
            }
        ]
        for name in pointer_names:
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
            raise ValueError("full mode=0, legal role_config in {0,1,2}, and comm_chunk_rows>0 required")

    ep8_overlap_abi.Ov1Extension._check = _general_ov1_check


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
    post_control_words = 16 + n_route_keys + t_local

    owns_views = False
    views = None
    if ipc_arena is not None:
        recv_meta = ipc_arena.slice_tensor("recv_meta", (world, meta_region), torch.uint8)
        recv_payload = ipc_arena.slice_tensor("recv_payload", (world, capacity, spec.hidden), torch.uint8)
        recv_scale = ipc_arena.slice_tensor("recv_scale", (world, capacity, groups), torch.float32)
        recv_progress = ipc_arena.slice_tensor("recv_progress", (world, abi.PROGRESS_BYTES), torch.uint8)
        recv_payload_ready = ipc_arena.slice_tensor("recv_payload_ready", (world, capacity), torch.uint32)
        return_recv_payload = ipc_arena.slice_tensor("return_recv_payload", (world, capacity, spec.hidden), torch.bfloat16)
        home_arrival = ipc_arena.slice_tensor("home_arrival", (t_local,), torch.uint32)
        post_control = ipc_arena.slice_tensor("post_control", (post_control_words,), torch.uint64)
        home_expected = ipc_arena.slice_tensor("home_expected", (t_local,), torch.uint32)
        ipc_arena.zero_()
        peer_ptr_fn = ipc_arena.peer_ptr
    else:
        recv_meta = torch.zeros_like(local_meta)
        recv_payload = torch.zeros((world, capacity, spec.hidden), dtype=torch.uint8, device=device)
        recv_scale = torch.zeros((world, capacity, groups), dtype=torch.float32, device=device)
        recv_progress = torch.zeros((world, abi.PROGRESS_BYTES), dtype=torch.uint8, device=device)
        recv_payload_ready = torch.zeros((world, capacity), dtype=torch.uint32, device=device)
        return_recv_payload = torch.zeros((world, capacity, spec.hidden), dtype=torch.bfloat16, device=device)
        home_arrival = torch.zeros(t_local, dtype=torch.uint32, device=device)
        post_control = torch.zeros(post_control_words, dtype=torch.uint64, device=device)
        home_expected = torch.zeros(t_local, dtype=torch.uint32, device=device)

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

    home_slots = torch.zeros((t_local, world), dtype=torch.uint32, device=device)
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
    gemm2_output = torch.zeros((ck_route_rows, spec.hidden), dtype=torch.bfloat16, device=device)
    trace = torch.zeros(16 + CTAS * 16 + CTAS * 48, dtype=torch.uint64, device=device)
    byte_counters = torch.zeros(16, dtype=torch.uint64, device=device)
    scatter_time = torch.zeros(n_route_keys, dtype=torch.uint64, device=device)
    dispatch_time = torch.zeros(n_route_keys, dtype=torch.uint64, device=device)
    home_done = torch.zeros(t_local, dtype=torch.uint32, device=device)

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
        stage2_weights=int(stage2_weights.data_ptr()), final_output=int(final_output.data_ptr()),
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
    full_kernarg = extension.pack_with_ck() + ov1_full.pack()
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

    def zero_full() -> None:
        dist.barrier()
        for tensor in ipc_slice_tensors:
            tensor.zero_()
        for tensor in non_ipc_zero_tensors:
            tensor.zero_()
        torch.cuda.synchronize(device)
        dist.barrier()

    def zero_sync_only(in_stream: bool = False) -> None:
        if not in_stream:
            dist.barrier()
        # One fused foreach zero instead of 17 separate elementwise launches: the
        # per-tensor Python/pybind cost dominated the quiet-step host path.
        torch._foreach_zero_(sync_ipc_tensors + sync_local_tensors)
        # Reset only header + active queue prefix of post_control and ck_a plan header/g_stat (64 KB, not 128 MB!)
        ck_a[:65536].zero_()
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

    return locals()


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
    """Manages preloaded `frozen_host_launcher.so` handle(s) across 30 cells.

    - Single `.co`: loads `frozen_host_launcher.so` once and updates the 800-byte kernarg per cell.
    - Multiple `.co`s (via `--co-map`): copies `frozen_host_launcher.so` to a private inode per
      distinct `(co, symbol)` so `g_kernel` never collides.
    - Multiple pools in the same process (e.g. sequential `Gfx942Ep8Buffer` instances) each get
      a unique subdirectory so an already-`dlopen`'d `.so` is never truncated or aliased.
    """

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
        entry = {
            "lib": lib,
            "err": err,
            "co_bytes": co_bytes,
            "sym_bytes": sym_bytes,
            "co_sha256": co_sha256,
            "packet": None,
        }
        self._handles[key] = entry
        return entry

    def set_kernarg(self, entry: dict[str, Any], kernarg: bytes) -> None:
        entry["packet"] = ctypes.create_string_buffer(kernarg, len(kernarg))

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
        """Idempotent: drop every dlopen'd handle and the private ``.so`` copies.

        Each handle owns a ``g_kernel`` for one code object; leaving them loaded keeps
        the private ``launcher_*.so`` inodes resident for the whole process lifetime.
        """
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
