"""Offline gfx942 fingerprint rebuild & true production _plan() holdout coverage gate (Astra R8 PR 03)."""
from __future__ import annotations

import json
import types
from pathlib import Path

from weave_moe.mega import costmodel as cm
from weave_moe.mega import explain as ex
from weave_moe.mega import periodic as pe
from weave_moe.mega.config import capture_startup_env
from weave_moe.mega.selector import RuntimeSelector

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "costmodel_holdout_v5.json"

_PROFILE_HW = {
    "b300_ep4_fp8_v1": ("sm103_nvidia_b300_148sm_ep4", "v1", 4, "B300"),
    "b300_ep4_fp8_v2": ("sm103_nvidia_b300_148sm_ep4", "v2", 4, "B300"),
    "b300_ep4_fp4": ("sm103_nvidia_b300_148sm_ep4", "v1", 4, "B300"),
    "b300_ep4_bf16": ("sm103_nvidia_b300_148sm_ep4", "v1", 4, "B300"),
    "b300_ep2_fp8": ("sm103_nvidia_b300_148sm_ep2", "v2", 2, "B300"),
    "h20_ep8": ("sm90_nvidia_h20_78sm_ep8", "v1", 8, "H20"),
    "mi308x_ep8": ("gfx942_amd_instinct_mi308x_80cu_ep8", "v1", 8, "MI308X"),
}


def test_fingerprint_from_l0_supports_gfx942_offline():
    p = cm.resolve_hw_profile_path("gfx942_amd_instinct_mi308x_80cu_ep8")
    assert p is not None
    fp = ex._fingerprint_from_l0(json.loads(p.read_text(encoding="utf-8")), 8)
    assert fp.gcn_arch == "gfx942"
    assert fp.hw_id == "gfx942_amd_instinct_mi308x_80cu_ep8"


def test_true_production_plan_holdout_split_325_245_18():
    """Run RuntimeSelector._plan() + periodic._select_vec() over all 588 holdout cells.

    Prevents silently undercounting unmeasured production picks (e.g. H20 EP8 selecting
    the 45-variant fp8xfp8__v1 profile rather than the 13-variant generic fp8xfp8 doc).
    """
    doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
    vectors = doc["routing_vectors"]
    fp_cache = {}
    sel_cache = {}
    counts = {"measured": 0, "unmeasured": 0, "fallback": 0}
    per_plat = {
        "B300": {"measured": 0, "unmeasured": 0, "fallback": 0},
        "H20": {"measured": 0, "unmeasured": 0, "fallback": 0},
        "MI308X": {"measured": 0, "unmeasured": 0, "fallback": 0},
    }

    for c in doc["cases"]:
        hw_id, kb, ep, plat = _PROFILE_HW[c["profile"]]
        if hw_id not in fp_cache:
            l0 = json.loads(cm.resolve_hw_profile_path(hw_id).read_text(encoding="utf-8"))
            fp_cache[hw_id] = ex._fingerprint_from_l0(l0, ep)
        fp = fp_cache[hw_id]
        if hw_id not in sel_cache:
            sel_cache[hw_id] = RuntimeSelector(
                startup_env=capture_startup_env({"WEAVE_COSTMODEL_FORCE_HWMODEL": "1"}),
                hw_querier=lambda _ep, _dev=None, _fp=fp: _fp,
            )
        selector = sel_cache[hw_id]
        buf = types.SimpleNamespace(
            num_experts=c["E"],
            num_topk=c["K"],
            hidden=c["H"],
            intermediate_hidden=c["I"],
            num_shared_experts=0,
            num_max_tokens_per_rank=4096,
            kernel_base=kb,
            mma_type=c["mma_type"],
            group=types.SimpleNamespace(size=lambda _e=ep: _e, rank=lambda: 0),
        )
        source, _digest, loaded = selector._plan(buf, c["mma_type"])
        if loaded is None or source != "hwmodel":
            counts["fallback"] += 1
            per_plat[plat]["fallback"] += 1
            continue
        vec = vectors[c["routing_key"]]
        global_tokens = float(sum(vec[: c["E"]]) // max(1, c["K"]))
        _idx, _pred, name = pe._select_vec(loaded, vec, c["E"], ep, global_tokens, 0, scale=1.0)
        bucket = "measured" if name in c["measured"] else "unmeasured"
        counts[bucket] += 1
        per_plat[plat][bucket] += 1

    assert counts == {"measured": 325, "unmeasured": 245, "fallback": 18}
    assert per_plat == {
        "B300": {"measured": 294, "unmeasured": 24, "fallback": 18},
        "H20": {"measured": 10, "unmeasured": 188, "fallback": 0},
        "MI308X": {"measured": 21, "unmeasured": 33, "fallback": 0},
    }
