import json
from pathlib import Path

from tools.build_amd8_measured import canonical_variant


ROOT = Path(__file__).resolve().parents[1]


def test_pin_names_match_costmodel_variant_names():
    assert canonical_variant("f64_w0_8") == "f64+w0-8"
    assert canonical_variant("auto_w0_8") == "auto+w0-8"
    assert canonical_variant("f64_sm0_d32") == "f64+sm0+d32"
    assert canonical_variant("f64+sm0+d32") == "f64+sm0+d32"
    assert canonical_variant("auto") == "auto"


def test_qwen_multi_run_merge_keeps_best_a64_at_s1024():
    table = ROOT / "weave_moe" / "mega" / "measured" / (
        "mt__gfx942_amd_instinct_mi308x_80cu_ep8__"
        "E512_K10_H8192_I2048_S0_fp8xfp8__v1.json")
    doc = json.loads(table.read_text())
    point = next(p for p in doc["points"] if p["S"] == 1024)
    names = [v["n"] for v in doc["variants"]]
    best = names.index("a64")
    assert point["us"][best] == min(u for u in point["us"] if u is not None)
