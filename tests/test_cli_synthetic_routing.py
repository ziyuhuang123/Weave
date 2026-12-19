"""Offline CLI tests for synthetic routing fallback to hwmodel explain/select."""
from __future__ import annotations

import json
from unittest import mock

import pytest

from weave_moe import cli


@pytest.mark.parametrize(
    "hw_id,ep",
    [
        ("sm103_nvidia_b300_148sm_ep2", 2),
        ("sm103_nvidia_b300_148sm_ep4", 4),
        ("sm90_nvidia_h20_78sm_ep2", 2),
        ("sm90_nvidia_h20_78sm_ep8", 8),
        ("gfx942_amd_instinct_mi308x_80cu_ep8", 8),
    ],
)
def test_cli_explain_synthetic_routing_offline_all_three_platforms(capsys, hw_id, ep):
    # When no legacy op__ profile exists, synthetic routing must fall back cleanly to hwmodel.
    with mock.patch.object(cli._cm, "find_op_profile_path", return_value=None):
        rc = cli.main([
            "explain",
            "--model", "qwen3.5-35b",
            "--ep", str(ep),
            "--hw-id", hw_id,
            "--tokens", "1024",
            "--routing", "zipf:1.2",
            "--json",
        ])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["hardware"]["hw_id"] == hw_id
    assert doc["decision"]["source"] == "hwmodel"
    assert doc["selected"]["predicted_us"] > 0
    assert len(doc["routing"]["recv_rows_per_rank"]) == ep


def test_cli_select_hwmodel_fallback_and_info_lists_hwmodel(capsys):
    rc = cli.main(["info", "--ep", "4"])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert "hwmodel" in info["profiles"] and len(info["profiles"]["hwmodel"]) >= 1

    rc2 = cli.main([
        "select",
        "--model", "qwen3.5-35b",
        "--ep", "4",
        "--hw-id", "sm103_nvidia_b300_148sm_ep4",
        "--tokens", "1024",
        "--routing", "zipf:1.2",
    ])
    assert rc2 == 0
    sel = json.loads(capsys.readouterr().out)
    assert sel["hw_id"] == "sm103_nvidia_b300_148sm_ep4"
    assert sel["predicted_us"] > 0 and sel["selected_variant"]
