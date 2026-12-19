"""Unit tests for AMD EP8 runtime Part 1: model specs, 16x16 weight shuffle, and helpers."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from weave_moe.mega import ep8_runtime as rt


def test_model_specs_and_alignment_helpers(tmp_path: Path):
    assert set(rt.DEFAULT_MODEL_ORDER) == set(rt.MODEL_SPECS.keys())
    assert rt.MODEL_SPECS["Qwen3.5-35B-A3B"].experts == 256
    assert rt.align_up(1, 4096) == 4096
    assert rt.align_up(4096, 4096) == 4096
    assert rt.align_up(4097, 4096) == 8192
    f = tmp_path / "x.json"
    rt.save_json(f, {"ok": True})
    assert len(rt.file_sha256(f)) == 64
    assert rt.stable_seed("a", 1) == rt.stable_seed("a", 1)
    assert rt.stable_seed("a", 1) != rt.stable_seed("a", 2)


def test_shuffle_weight_16x16_preserves_shape_and_validates_alignment():
    w = torch.arange(2 * 32 * 64, dtype=torch.uint8).reshape(2, 32, 64)
    shuf = rt.shuffle_weight_16x16(w)
    assert shuf.shape == w.shape and shuf.dtype == torch.uint8
    assert sorted(shuf.reshape(-1).tolist()) == sorted(w.reshape(-1).tolist())

    with pytest.raises(ValueError, match="N%16==0 and K%32==0"):
        rt.shuffle_weight_16x16(torch.zeros((1, 15, 32), dtype=torch.uint8))


def test_slice_cell_dynamic_cpu_rejects_duplicate_experts_and_validates_shape():
    spec = rt.ModelSpec("tiny", experts=16, topk=2, hidden=128, intermediate=128, route_file="x.pt")
    ids = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=torch.int32)
    wts = torch.full((4, 2), 0.5, dtype=torch.float32)
    out = rt.slice_cell_dynamic_cpu(spec, global_s=4, rank=0, world=2,
                                    topk_idx_full=ids, topk_weights_full=wts, act_seed=7, torch=torch)
    assert out["x_bf16"].shape == (2, 128) and out["hist_row"].sum().item() == 4

    dup = torch.tensor([[1, 1], [2, 3], [4, 5], [6, 7]], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="duplicate expert"):
        rt.slice_cell_dynamic_cpu(spec, global_s=4, rank=0, world=2,
                                  topk_idx_full=dup, topk_weights_full=wts, act_seed=7, torch=torch)
