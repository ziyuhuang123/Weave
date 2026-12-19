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
