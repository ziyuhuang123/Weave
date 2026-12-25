#!/usr/bin/env python3
"""Tensor hashing and per-rank reference gate classification helpers for AMD EP8.

The full FP64 elementwise comparison (`full_compare_f64`) lives in
`weave_moe/backends/amd/ep8_runtime.py`, and the independent actual-input
reference lives in `actual_input_reference.py`.  This module provides the shared
chunked FP32 tensor SHA-256 helper and the tested per-rank error classification
policy used across EP8 verification suites.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any


def _tensor_sha256(tensor: Any, rows_per_chunk: int = 32) -> str:
    """Compute a deterministic SHA-256 over a tensor viewed as little-endian FP32."""
    h = hashlib.sha256()
    flat = tensor.detach().float().contiguous()
    for lo in range(0, flat.shape[0], rows_per_chunk):
        block = flat[lo:lo + rows_per_chunk].cpu().numpy().astype("<f4", copy=False)
        h.update(block.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Per-rank gate classification policy
#
# - Weave's own pull arm (and any unrecognized arm) enforces BOTH `rel_l2 <= 0.02`
#   and `max_row_rel_l2 <= 0.05` as hard gates (`maxrow_policy == "hard"`).
# - For non-bitwise-deterministic external baseline arms (`three`, `official`,
#   `home`), `rel_l2 <= 0.02`, finiteness, coverage, and `max_row_rel_l2 <= 0.10`
#   remain hard gates, while `(0.05, 0.10]` is recorded as a soft diagnostic.
# ---------------------------------------------------------------------------
REL_L2_GATE = 0.02
MAX_ROW_SOFT_GATE = 0.05
MAX_ROW_HARD_GATE = 0.10
OFFICIAL_CODE_ARMS = ("three", "official", "home")
VALID_MAXROW_POLICIES = ("hard", "official_code_arm_maxrow_diagnostic")


def _arm_of_out_dir(out_dir: Any) -> str | None:
    """Infer comparison arm from an output directory name, or None for default hard mode."""
    name = Path(out_dir).name
    for arm in OFFICIAL_CODE_ARMS + ("pull",):
        if name == f"correctness_{arm}" or name.endswith(f"_{arm}"):
            return arm
    return None


def _finite_nonneg_float(value: Any) -> float | None:
    """Return finite nonnegative float, or None on bool/missing/NaN/Inf/negative."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        return None
    return fval


def _classify_per_rank(
    per_rank: list[Any],
    maxrow_policy: str,
    *,
    expected_world: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition per-rank comparison entries into (hard_violations, ranks_over_soft_gate).

    Fails closed on unknown policy, non-True finiteness, missing/NaN/Inf/negative metrics,
    duplicate/invalid rank indices, and (when ``expected_world`` is given) incomplete coverage.
    """
    if maxrow_policy not in VALID_MAXROW_POLICIES:
        raise ValueError(f"unsupported maxrow_policy {maxrow_policy!r}; expected one of {VALID_MAXROW_POLICIES}")
    if expected_world is not None and (type(expected_world) is not int or expected_world <= 0):
        raise ValueError(f"expected_world must be a positive int, got {expected_world!r}")
    hard: list[dict[str, Any]] = []
    soft: list[dict[str, Any]] = []
    if not isinstance(per_rank, list) or not per_rank:
        hard.append({"rank": None, "why": "empty_per_rank_list"})
        return hard, soft
    seen_ranks: set[int] = set()
    for item in per_rank:
        if not isinstance(item, dict) or not item:
            hard.append({"rank": None, "why": "missing_or_empty_rank_entry"})
            continue
        rk = item.get("rank")
        if type(rk) is not int or rk < 0:
            hard.append({"rank": rk, "why": "invalid_rank_index"})
            continue
        if rk in seen_ranks:
            hard.append({"rank": rk, "why": "duplicate_rank_entry"})
            continue
        seen_ranks.add(rk)
        if expected_world is not None and rk >= expected_world:
            hard.append({"rank": rk, "why": "rank_out_of_world_range"})
            continue
        if item.get("error") or item.get("finite") is not True:
            hard.append({"rank": rk, "why": "error_or_nonfinite",
                         "error": item.get("error"), "finite": item.get("finite")})
            continue
        rl_raw, mr_raw = item.get("rel_l2"), item.get("max_row_rel_l2")
        rl = _finite_nonneg_float(rl_raw)
        mr = _finite_nonneg_float(mr_raw)
        if rl is None:
            hard.append({"rank": rk, "why": "invalid_or_missing_rel_l2", "rel_l2": rl_raw})
            continue
        if rl > REL_L2_GATE:
            hard.append({"rank": rk, "why": "rel_l2_over_gate", "rel_l2": rl})
            continue
        if mr is None:
            hard.append({"rank": rk, "why": "invalid_or_missing_max_row_rel_l2",
                         "max_row_rel_l2": mr_raw})
            continue
        if mr > MAX_ROW_HARD_GATE:
            hard.append({"rank": rk, "why": "max_row_over_hard_gate",
                         "max_row_rel_l2": mr})
        elif mr > MAX_ROW_SOFT_GATE:
            if maxrow_policy == "hard":
                hard.append({"rank": rk, "why": "max_row_over_soft_gate",
                             "max_row_rel_l2": mr})
            else:
                soft.append({"rank": rk, "max_row_rel_l2": mr})
    if expected_world is not None:
        for missing_rk in range(expected_world):
            if missing_rk not in seen_ranks:
                hard.append({"rank": missing_rk, "why": "missing_rank_coverage"})
    return hard, soft
