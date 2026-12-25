#!/usr/bin/env python3
"""Deterministic model specs, routing inputs, and FP8 quantized weights."""
from __future__ import annotations

import datetime
import hashlib
import heapq
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

FP8_MAX = 240.0  # torch.float8_e4m3fnuz MaxFinite
BLOCK = 128
HIST_SOURCE_WORLD_SIZE = 8
HIST_SOURCE_MAX_S = 20000
S_VALUES = [32, 128, 1024, 2048, 4096, 8192, 16000, 20000]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    experts: int
    topk: int
    hidden: int
    intermediate: int


MODEL_SPECS = {
    "qwen38max": ModelSpec("qwen38max", 512, 10, 8192, 2048),
    "minimax_m3": ModelSpec("minimax_m3", 128, 4, 6144, 3072),
    "Qwen3.5-397B-A17B": ModelSpec("Qwen3.5-397B-A17B", 512, 10, 4096, 1024),
    "Qwen3.5-122B-A10B": ModelSpec("Qwen3.5-122B-A10B", 256, 8, 3072, 1024),
    "DeepSeek-V4-Flash": ModelSpec("DeepSeek-V4-Flash", 256, 6, 4096, 2048),
    "Qwen3.5-35B-A3B": ModelSpec("Qwen3.5-35B-A3B", 256, 8, 2048, 512),
}
MODEL_ORDER = list(MODEL_SPECS)


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_seed(*parts: Any) -> int:
    text = "|".join(str(x) for x in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little") & ((1 << 63) - 1)


def save_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(tmp, path)


def check_disk_pressure(status_path: Path) -> dict:
    path = Path(status_path)
    if not path.exists():
        return {"present": False, "pressure": None}
    try:
        data = json.loads(path.read_text())
    except Exception as exc:
        return {"present": True, "pressure": None, "error": repr(exc)}
    if data.get("pressure") is True:
        raise RuntimeError(f"disk_status pressure=true; stop compilation/output: {path}")
    return {"present": True, "pressure": bool(data.get("pressure")), "raw": data}


def model_spec(name: str) -> ModelSpec:
    try:
        return MODEL_SPECS[name]
    except KeyError as exc:
        raise ValueError(f"unknown model {name!r}; choices={MODEL_ORDER}") from exc


def local_tokens(global_s: int, world_size: int) -> int:
    if world_size < 1 or global_s % world_size:
        raise ValueError(f"S={global_s} is not divisible by EP={world_size}")
    return global_s // world_size


def hist_relative_path(model: str, source_s: int) -> str:
    return f"bench_hist/{model}_S{source_s}.bin"


def hist_path(repo_root: Path, model: str, source_s: int) -> Path:
    root = Path(repo_root)
    staged = root / f"{model}_S{source_s}.bin"
    if staged.is_file():
        return staged
    return root / hist_relative_path(model, source_s)


def make_topk_ids(counts: np.ndarray, tokens: int, topk: int) -> np.ndarray:
    """Build distinct per-token top-k experts with exact expert marginals.

    Experts are processed once in decreasing-count order.  Each occurrence takes
    the currently least-loaded eligible token.  A later occurrence of the same
    expert remains a different occurrence, so one token never receives duplicate
    experts.  The resulting bincount is asserted equal to ``counts``.
    """
    counts = np.asarray(counts, dtype=np.int64)
    if int(counts.sum()) != tokens * topk:
        raise ValueError(f"counts sum {int(counts.sum())} != tokens*topk {tokens*topk}")
    if counts.size and int(counts.max()) > tokens:
        raise ValueError("an expert count exceeds token count")
    out = np.full((tokens, topk), -1, dtype=np.int32)
    load = np.zeros(tokens, dtype=np.int16)
    heap = [(0, t) for t in range(tokens)]
    heapq.heapify(heap)
    expert_order = np.lexsort((np.arange(counts.size), -counts))
    for expert in expert_order:
        n = int(counts[expert])
        chosen: list[tuple[int, int]] = []
        for _ in range(n):
            if not heap:
                raise RuntimeError("route heap exhausted")
            current, token = heapq.heappop(heap)
            if current != int(load[token]) or current >= topk:
                raise AssertionError((int(expert), current, int(load[token]), topk))
            out[token, current] = int(expert)
            load[token] += 1
            chosen.append((int(load[token]), token))
        for item in chosen:
            heapq.heappush(heap, item)
    if not np.all(load == topk):
        raise AssertionError(f"row loads not all {topk}: {np.unique(load).tolist()}")
    recovered = np.bincount(out.reshape(-1), minlength=counts.size)
    if not np.array_equal(recovered, counts):
        raise AssertionError("expert marginal mismatch")
    return out


def make_route_weights(global_s: int, source_rank: int, tokens: int, topk: int,
                       seed_base: int) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(stable_seed(seed_base, "route_weights", global_s, source_rank,
                              tokens, topk))
    logits = torch.randn((tokens, topk), generator=g, dtype=torch.float32)
    weights = torch.softmax(logits, dim=1)
    # Metadata transports 16 bits; reference and measured path both use these values.
    return weights.to(torch.bfloat16).to(torch.float16).to(torch.float32).contiguous()


def make_activation(global_s: int, source_rank: int, hidden: int,
                    seed_base: int) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(stable_seed(seed_base, "activation", global_s, source_rank, hidden))
    x32 = torch.randn((global_s, hidden), generator=g, dtype=torch.float32)
    return x32.to(torch.bfloat16).contiguous()


def _quantize_weight_box(rows: int, cols: int, generator: torch.Generator,
                         out: torch.Tensor, scale_out: torch.Tensor,
                         row_base: int = 0) -> None:
    if rows % BLOCK or cols % BLOCK:
        raise ValueError("weight dimensions must be 128-aligned")
    for rb in range(0, rows, BLOCK):
        raw = torch.randn((BLOCK, cols), generator=generator, dtype=torch.float32)
        blocks = raw.reshape(BLOCK, cols // BLOCK, BLOCK)
        amax = blocks.abs().amax(dim=(0, 2))
        scale = (amax * (1.0 / FP8_MAX)).clamp_min(1e-12)
        q = (blocks / scale[None, :, None]).to(torch.float8_e4m3fnuz).view(torch.uint8)
        out[row_base + rb:row_base + rb + BLOCK].copy_(q.reshape(BLOCK, cols))
        scale_out[row_base // BLOCK + rb // BLOCK].copy_(scale)


def generate_weights_cpu(spec: ModelSpec, rank: int, world_size: int,
                         seed_base: int) -> dict[str, torch.Tensor]:
    """Generate natural-layout randn FP8 weights and natural 128x128 scales."""
    if spec.experts % world_size:
        raise ValueError(f"E={spec.experts} not divisible by EP={world_size}")
    el = spec.experts // world_size
    h, inter = spec.hidden, spec.intermediate
    for value, label in ((h, "hidden"), (inter, "intermediate")):
        if value % BLOCK:
            raise ValueError(f"{label}={value} is not 128-aligned")
    seed = stable_seed(seed_base, "weights", spec.name, rank, world_size)
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    w13 = torch.empty((el, 2 * inter, h), dtype=torch.uint8)
    sf13 = torch.empty((el, 2 * inter // BLOCK, h // BLOCK), dtype=torch.float32)
    w2 = torch.empty((el, h, inter), dtype=torch.uint8)
    sf2 = torch.empty((el, h // BLOCK, inter // BLOCK), dtype=torch.float32)
    for e in range(el):
        _quantize_weight_box(2 * inter, h, g, w13[e], sf13[e])
        _quantize_weight_box(h, inter, g, w2[e], sf2[e])
    return {
        "w13_u8": w13,
        "w2_u8": w2,
        "sf13": sf13,
        "sf2": sf2,
        "model": spec.name,
        "rank": int(rank),
        "world_size": int(world_size),
        "local_experts": int(el),
        "hidden": int(h),
        "intermediate": int(inter),
        "seed": int(seed),
        "generator": "torch.randn float32 -> per-128x128 dynamic e4m3fnuz quant",
    }


def save_weights_cpu(weights: dict[str, torch.Tensor], path: Path) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(weights, tmp)
    os.replace(tmp, path)
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "tensor_sha256": {
            name: hashlib.sha256(weights[name].contiguous().numpy().tobytes()).hexdigest()
            for name in ("w13_u8", "w2_u8", "sf13", "sf2")
        },
    }


def load_weights_cpu(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(Path(path), map_location="cpu", weights_only=True)


def weights_to_gpu(weights: dict[str, torch.Tensor],
                   device: torch.device) -> dict[str, torch.Tensor]:
    import sys
    from aiter.ops.shuffle import shuffle_weight
    def _stage(name: str) -> None:
        torch.cuda.synchronize(device)
        if os.environ.get("EP8_DEBUG", "0") == "1":
            print(f"[weight-stage] device={device} {name}", file=sys.stderr, flush=True)
    fp8 = torch.float8_e4m3fnuz
    _stage("shuffle_import")
    w13n = weights["w13_u8"].to(device=device).view(fp8)
    _stage("w13_copy")
    w2n = weights["w2_u8"].to(device=device).view(fp8)
    _stage("w2_copy")
    sf13 = weights["sf13"].to(device=device)
    sf2 = weights["sf2"].to(device=device)
    _stage("scales_copy")
    w13s = shuffle_weight(w13n.contiguous(), (16, 16))
    _stage("w13_shuffle")
    w2s = shuffle_weight(w2n.contiguous(), (16, 16))
    _stage("w2_shuffle")
    return {
        "w13_natural": w13n,
        "w2_natural": w2n,
        "w13_shuffled": w13s,
        "w2_shuffled": w2s,
        "sf13": sf13,
        "sf2": sf2,
    }
