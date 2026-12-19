"""Regression gate for SM90 fp8_mega_moe_compile_only args.num_global_tokens forwarding (Astra R6 GO)."""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SM90_MEGA_HPP = REPO / "csrc" / "apis" / "sm90_mega.hpp"


def test_sm90_compile_only_forwards_num_global_tokens_into_runtime_args():
    text = SM90_MEGA_HPP.read_text(encoding="utf-8")
    start = text.index("static void fp8_mega_moe_compile_only(")
    end = text.index("// Resolve-only view of the SM90 launch decision:", start)
    fn_body = text[start:end]
    assert "args.num_tokens = num_tokens;" in fn_body
    assert "args.num_global_tokens = num_global_tokens;" in fn_body
    assert "args.activation_clamp = activation_clamp;" in fn_body
