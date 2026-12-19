"""No-plan compiled_default fallback and None-safe summary() formatting (Astra R8 PR 05)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from weave_moe.mega import explain as ex
from weave_moe.mega.config import capture_startup_env

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "fixtures" / "costmodel_golden_v5.json"


@pytest.mark.parametrize("routing_tag", ["uniform", "zipf:0.6", "zipf:1.2"])
def test_b300_v1_minimax_m3_fallback_json_and_summary_never_crash(routing_tag):
    """B300 v1 MiniMax-M3 S=2048 has no plan -> compiled_default fallback must render cleanly."""
    doc = json.loads(GOLDEN.read_text(encoding="utf-8"))
    vec = doc["routing_vectors"][f"minimax-m3|ep4|2048|{routing_tag}"]
    exp = ex.explain_selection(
        model={"E": 128, "K": 4, "H": 6144, "I": 3072},
        ep=4,
        hw_id="sm103_nvidia_b300_148sm_ep4",
        mma_type="fp8xfp4",
        kernel_base="v1",
        routing=vec,
        tokens=2048.0,
    )
    assert exp.selected["name"] == "compiled_default"
    assert exp.selected["predicted_us"] is None
    assert exp.selected["decomposition_available"] is False

    payload = json.loads(exp.to_json())
    assert payload["selected"]["predicted_us"] is None
    assert payload["selected"]["decomposition_available"] is False

    text = exp.summary()
    assert "compiled_default" in text
    assert "n/a" in text
