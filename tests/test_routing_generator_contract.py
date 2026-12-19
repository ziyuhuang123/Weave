"""`workload.make_routing` is a seed -> routing contract, not just a random generator.

The archived cost-model validation JSONs store per-cell `routing_stats` but not the
routing table itself, so every offline revalidation replays the table from
(kind, S, E, K, world, seed).  Any edit that shifts the RNG stream -- even deleting
an unused draw -- silently invalidates those archived cells.  These tests pin the
stream against the recorded stats so that shows up as a failure, not as a skew.

Run: pytest tests/test_routing_generator_contract.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

torch = pytest.importorskip("torch")

try:
    from weave_moe.mega import costmodel as cm  # noqa: E402
    from weave_moe.mega import workload as wlmod  # noqa: E402
except ImportError:
    sys.path.insert(0, str(REPO / "tests"))
    from weave_test_doubles import load_mega  # noqa: E402
    _mega = load_mega()
    cm, wlmod = _mega["costmodel"], _mega["workload"]

PAIRS_DIR = REPO / "results" / "costmodel" / "h20_ep8"


def _val_files():
    if not PAIRS_DIR.is_dir():
        return []
    return [p for p in sorted(PAIRS_DIR.glob("val_*.json"))
            if (p.parent / p.name.replace("val_", "op_", 1)).exists()]


@pytest.mark.parametrize("val_path", _val_files(), ids=lambda p: p.stem)
def test_recorded_cells_replay_exactly(val_path):
    val = json.loads(val_path.read_text(encoding="utf-8"))
    dims, world = val["dims"], int(val["world"])
    seed = int(val.get("seed", 20261126))
    checked = 0
    for cell in val["cells"]:
        stats = cell.get("routing_stats")
        if not stats:
            continue
        bms = tuple(sorted(int(b) for b in stats["k_tiles_by_bm"]))
        topk, _ = wlmod.make_routing(cell["routing"], int(cell["S"]), dims["E"], dims["K"],
                                     world, seed)
        feats = cm.features_from_topk(topk.tolist(), dims["E"], world, bms)
        got = {
            "rank_rows": [int(f["rows"]) for f in feats],
            "hot_expert_rows": [int(f["hot_rows"]) for f in feats],
            "r_in": [int(f["r_in"]) for f in feats],
            "u_in": [int(f["u_in"]) for f in feats],
        }
        for key, want in got.items():
            assert want == stats[key], (cell["S"], cell["routing"], key)
        for bm in bms:
            assert [int(f["k_tiles"][bm]) for f in feats] == stats["k_tiles_by_bm"][str(bm)], (
                cell["S"], cell["routing"], bm)
        checked += 1
    assert checked > 0, f"{val_path.name} carries no replayable cell"


def test_spread_keeps_the_leading_discarded_draw():
    """`spread` must consume one randperm(world) before the first randint.

    Regression: the rewrite dropped a dead `rank_order` draw, which shifted every
    later randint and made all 24 archived `spread` cells unreplayable.
    """
    e, k, world, s, seed = 256, 6, 8, 1024, 20261126
    topk, _ = wlmod.make_routing("spread", s, e, k, world, seed)
    g = torch.Generator().manual_seed(seed * 1000003 + s * 7 + e)
    torch.randperm(world, generator=g)
    off = torch.randint(0, world, (s,), generator=g)
    epr = e // world
    for slot in range(k):
        local = torch.randint(0, epr, (s,), generator=g)
        want = ((off + slot) % world) * epr + (local + (slot // world) * 7919) % epr
        assert torch.equal(topk[:, slot], want), slot
