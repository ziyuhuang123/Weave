"""Regression gate: __fmul2_rn in math.cuh must be guarded for SM100+ so SM90 compiles cleanly (Astra R6 GO)."""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_math_cuh_guards_fmul2_rn_for_sm100_plus():
    checked = 0
    for p in sorted((REPO / "weave_moe" / "include").rglob("math.cuh")):
        text = p.read_text(encoding="utf-8")
        if "__fmul2_rn" not in text:
            continue
        checked += 1
        idx = text.index("__fmul2_rn")
        window_before = text[max(0, idx - 160):idx]
        window_after = text[idx:idx + 260]
        assert "__CUDA_ARCH__ >= 1000" in window_before, f"unguarded __fmul2_rn in {p}"
        assert "__fmul_rn(" in window_after, f"missing scalar __fmul_rn fallback in {p}"
    assert checked >= 1
