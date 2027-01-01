"""Export an opt-in H20 EP8 mixed-tile profile for FP8 inference.

Run python -m weave_moe.costmodel.hopper_profile OUTPUT_DIRECTORY once.
Set WEAVE_COSTMODEL_DIR to that directory before starting each rank.
The packaged profile remains available by unsetting the override.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ._model_hwparams import HwParams

_NAME = "hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8__v1.json"
# Training measurements for the mixed-height dispatch prologue in microseconds.
# The four- and eight-warp launchers have different deduplication costs.
_SETUP_US = {"w4": 1.826, "w4_dedup": 4.615, "w8": 0.0, "w8_dedup": 3.553}


def calibrated_profile() -> dict:
    """Derive a fresh document without changing the built-in V5 replay."""
    doc = json.loads((Path(__file__).parent / "profiles" / _NAME).read_bytes())
    if (doc["hw_id"], doc["precision"], doc["family"], doc["num_sms"]) != (
            "sm90_nvidia_h20_78sm_ep8", "fp8xfp8", "hopper", 78):
        raise ValueError("expected the H20 EP8 FP8 document")
    if not doc.get("unified_tile") or doc.get("split_dispatch_setup_us"):
        raise ValueError("expected an unadjusted unified tile model")

    variants = doc["variants"]
    by_name = {v["name"]: v for v in variants}
    launches = {tuple(sorted(v["env"].items())) for v in variants}

    def add(base: str, *, eight=False, direct=False):
        ref = by_name[base]
        env = dict(ref["env"])
        name = base
        if eight:
            env["WEAVE_DISPATCH_WARPS"] = "8"
            name += "+dw8"
        if direct:
            env["WEAVE_DEDUP_MODE"] = "0"
            name += "+dd0"
        key = tuple(sorted(env.items()))
        if name in by_name or key in launches:
            raise ValueError(f"duplicate dispatch candidate {name}")
        launches.add(key)
        by_name[name] = dict(ref, name=name, env=env)
        variants.append(by_name[name])

    # Preserve the original order for tie breaking. Only add launches measured
    # during calibration. Each model still goes through static_legal at load.
    mixed = ("h16x32", "h32x64")
    for base in mixed:
        add(base, direct=True)
        add(base, eight=True, direct=True)
        add(base + "+comm", eight=True, direct=True)
    for base in mixed:
        add(base, eight=True)
    add("h32x64+comm", direct=True)
    add("h16", eight=True, direct=True)

    # Move the old common dispatch charge into the paths that incur it.
    # This preserves the intercept of the equal-height and split defaults.
    offset = _SETUP_US["w4_dedup"]
    doc["t0"] -= offset
    doc["t_fused_us"] += offset
    doc["t_split_us"] += offset
    doc["split_dispatch_setup_us"] = dict(_SETUP_US)
    doc["split_start_weight_passes"] = 1.0
    doc.pop("fit_rms_rel", None)
    doc["fit_stats"] = {
        "scope": "Experimental H20 EP8 dispatch overlay. Training windows only.",
        "base": _NAME,
    }
    HwParams.from_dict(doc)
    return doc


def export_profile(directory: Path) -> Path:
    data = json.dumps(calibrated_profile(), indent=2, allow_nan=False)
    directory.mkdir(exist_ok=True, parents=True)
    target = directory / _NAME
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(data + "\n")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(export_profile(parser.parse_args().directory))
