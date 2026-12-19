"""Unit tests for scripts/verify_pkg.py strict explain document validation."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_pkg.py"
_SPEC = importlib.util.spec_from_file_location("verify_pkg_mod", _SCRIPT)
verify_pkg = importlib.util.module_from_spec(_SPEC)
assert _SPEC and _SPEC.loader
_SPEC.loader.exec_module(verify_pkg)


def _valid_doc(profile_file: Path, hw_id: str = "sm103_nvidia_b300_148sm_ep4"):
    return {
        "hardware": {"hw_id": hw_id},
        "model": {"ep": 4},
        "routing": {
            "recv_rows_per_rank": [256, 256, 256, 256],
            "active_experts_per_rank": [32, 32, 32, 32],
        },
        "decision": {"source": "hwmodel", "profile_path": str(profile_file), "no_plan": False},
        "candidates": [{"name": "compiled_default"}],
        "selected": {
            "name": "compiled_default",
            "predicted_us": 61.67,
            "bottleneck": "launch_bound",
        },
    }


def test_validate_explain_doc_accepts_valid_and_rejects_tampered_fields(tmp_path: Path):
    venv = tmp_path / "venv"
    prof = venv / "lib" / "hwmodel__b300.json"
    prof.parent.mkdir(parents=True)
    prof.write_text("{}", encoding="utf-8")

    sibling = tmp_path / "venv_evil" / "hwmodel__b300.json"
    sibling.parent.mkdir(parents=True)
    sibling.write_text("{}", encoding="utf-8")

    hw_id = "sm103_nvidia_b300_148sm_ep4"
    base = _valid_doc(prof, hw_id=hw_id)
    ok, detail = verify_pkg._validate_explain_doc(base, str(venv), expected_hw_id=hw_id)
    assert ok and detail["decision"] == "hwmodel"

    # Sibling-prefix directory outside venv_root must be rejected.
    bad_path = copy.deepcopy(base)
    bad_path["decision"]["profile_path"] = str(sibling)
    assert verify_pkg._validate_explain_doc(bad_path, str(venv), expected_hw_id=hw_id)[0] is False

    # Non-existent file under venv_root must be rejected.
    missing_path = copy.deepcopy(base)
    missing_path["decision"]["profile_path"] = str(venv / "missing.json")
    assert verify_pkg._validate_explain_doc(missing_path, str(venv), expected_hw_id=hw_id)[0] is False

    # +inf / nan predicted_us must be rejected.
    for bad_val in (float("inf"), float("-inf"), float("nan"), 0.0, -1.0, True):
        bad_pu = copy.deepcopy(base)
        bad_pu["selected"]["predicted_us"] = bad_val
        assert verify_pkg._validate_explain_doc(bad_pu, str(venv), expected_hw_id=hw_id)[0] is False

    # Wrong decision.source must be rejected.
    bad_src = copy.deepcopy(base)
    bad_src["decision"]["source"] = "fallback"
    assert verify_pkg._validate_explain_doc(bad_src, str(venv), expected_hw_id=hw_id)[0] is False

    # Wrong hardware.hw_id must be rejected.
    bad_hw = copy.deepcopy(base)
    bad_hw["hardware"]["hw_id"] = "sm90_nvidia_h20_78sm_ep8"
    assert verify_pkg._validate_explain_doc(bad_hw, str(venv), expected_hw_id=hw_id)[0] is False
