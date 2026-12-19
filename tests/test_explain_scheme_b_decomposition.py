"""H20 EP2/EP4 Scheme B Explain physical decomposition parity (Astra R8 PR 04)."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from weave_moe.mega import explain as ex
from weave_moe.mega import periodic as pe
from weave_moe.mega import sbtable as sbt

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "fixtures" / "costmodel_golden_v5.json"

_MODELS = {
    "qwen3.8-2.4t": (512, 10, 8192, 2048),
    "qwen3.5-397b": (512, 10, 4096, 1024),
    "qwen3.5-122b": (256, 8, 3072, 1024),
    "qwen3.5-35b": (256, 8, 2048, 512),
    "minimax-m3": (128, 4, 6144, 3072),
    "dskv4-flash": (256, 6, 4096, 2048),
}


def _bits(x: float) -> bytes:
    return struct.pack("<d", float(x))


@pytest.mark.parametrize("ep,hw_id", [
    (2, "sm90_nvidia_h20_78sm_ep2"),
    (4, "sm90_nvidia_h20_78sm_ep4"),
])
def test_h20_scheme_b_explain_decomposition_matches_production_bit_for_bit(ep, hw_id):
    """Replay all 108 real routing vectors (via routing=) on H20 EP2 and EP4 (216 total)."""
    doc = json.loads(GOLDEN.read_text(encoding="utf-8"))
    rv = doc["routing_vectors"]
    keys = sorted(k for k in rv if f"|ep{ep}|" in k)
    assert len(keys) == 108

    checked_cases = 0
    checked_cands = 0
    for key in keys:
        mname, _ep_tag, s_str, _rtag = key.split("|", 3)
        E, K, H, I = _MODELS[mname]
        S = int(s_str)
        vec = rv[key]
        exp = ex.explain_selection(
            model={"E": E, "K": K, "H": H, "I": I},
            ep=ep,
            hw_id=hw_id,
            mma_type="fp8xfp8",
            kernel_base="v1",
            routing=vec,
            tokens=float(S),
            top_k=999,
        )
        assert exp.decision.get("evaluator") == "scheme_b"
        assert exp.parity["pass"] is True
        assert exp.routing["form"] != "balanced_expected"
        assert _bits(exp.selected["predicted_us"]) == _bits(exp.selected["terms"]["predicted_us"])
        for c in exp.candidates:
            assert c["evaluator"] == "scheme_b"
            assert c["terms_match"] is True
            assert _bits(c["predicted_us"]) == _bits(c["terms"]["predicted_us"])
            assert _bits(c["predicted_us"]) == _bits(max(r["predicted_us"] for r in c["per_rank"]))
            checked_cands += 1
        checked_cases += 1

    assert checked_cases == 108
    assert checked_cands == 2232
