"""Regression tests for PR #22: strict Rows ABI across HwTable, Tiered5, Scheme B, and C++."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from weave_moe.mega import costmodel as cm
from weave_moe.mega import hwmodel as hm
from weave_moe.mega import sb_amd
from weave_moe.mega import sbtable
from weave_moe.mega.features import reduce_routing_vec

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "tests" / "fixtures" / "costmodel_golden_v5.json"
PROFILES = ROOT / "weave_moe" / "mega" / "profiles"

_MODELS = {
    "qwen3.8-2.4t": (512, 10, 8192, 2048),
    "qwen3.5-397b": (512, 10, 4096, 1024),
    "qwen3.5-122b": (256, 8, 3072, 1024),
    "qwen3.5-35b": (256, 8, 2048, 512),
    "minimax-m3": (128, 4, 6144, 3072),
    "dskv4-flash": (256, 6, 4096, 2048),
}


def _d_bits(x: float) -> bytes:
    return struct.pack("<d", float(x))


def test_rows_abi_all_756_golden_cases_including_tiered5():
    """All 756 golden cases (B300, H20 EP8, MI308X Tiered5): exact 0-bit parity + strict reject."""
    doc = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    rv = doc["routing_vectors"]
    p_cache = {}
    t_cache = {}
    checked = 0
    tiered5_checked = 0

    for c in doc["cases"]:
        pname = c["profile"]
        if pname not in p_cache:
            pdoc = json.loads((PROFILES / f"{pname}.json").read_text(encoding="utf-8"))
            hw = cm.find_hw_profile(c["hw_id"])
            assert hw is not None
            hp = hm.HwParams.from_dict(pdoc)
            sb_hp = sb_amd.HwParams.from_dict(pdoc) if hp.family == "cdna3" else None
            p_cache[pname] = (pdoc, hw, hp, sb_hp)
        pdoc, hw, hp, sb_hp = p_cache[pname]
        dims = dict(E=c["E"], K=c["K"], H=c["H"], I=c["I"],
                    mma_type=c["mma_type"], ep=c["ep"], kernel_base=c["kernel_base"])
        tkey = (pname, c["model"])
        if tkey not in t_cache:
            vs = hm.filter_legal_variants(hm.variants_from_doc(pdoc), dims, hw.family)
            tbl = (sb_amd.pack_hw_table(sb_hp, hw, vs, dims) if hp.family == "cdna3"
                   else hm.pack_hw_table(hp, hw, vs, dims))
            t_cache[tkey] = tbl
        tbl = t_cache[tkey]

        vec = rv[c["routing_key"]]
        E, W = int(c["E"]), int(c["ep"])
        epr = E // W
        rows = reduce_routing_vec(vec, E, W, tbl.bms)
        hists = vec[:E]

        # 1. Exact valid replay matches select_hw_table_vec bit-for-bit
        ref_idx, ref_us, _ = hm.select_hw_table_vec(tbl, vec, E, W)
        got_idx, got_us, _ = hm.select_hw_table_rows(tbl, rows, hists=hists, hist_epr=epr)
        assert got_idx == ref_idx, f"idx mismatch on {c}"
        assert _d_bits(got_us) == _d_bits(ref_us), f"bit mismatch on {c}: {got_us} vs {ref_us}"

        # 2. hist_epr=0 with hists provided must raise (including MI308X Tiered5)
        with pytest.raises(ValueError):
            hm.select_hw_table_rows(tbl, rows, hists=hists, hist_epr=0)

        # 3. hist_epr = expected - 1 with full hists must raise
        with pytest.raises(ValueError):
            hm.select_hw_table_rows(tbl, rows, hists=hists, hist_epr=epr - 1)

        # 4. Truncated hists (missing 1 entry) must raise
        with pytest.raises(ValueError):
            hm.select_hw_table_rows(tbl, rows, hists=hists[:-1], hist_epr=epr)

        # 5. Simultaneously shortened hists AND hist_epr must raise
        if epr > 1:
            with pytest.raises(ValueError):
                hm.select_hw_table_rows(tbl, rows, hists=hists[: W * (epr - 1)], hist_epr=epr - 1)

        if hp.family == "cdna3":
            assert tbl.epr == epr
            tiered5_checked += 1
        checked += 1

    assert checked == 756
    assert tiered5_checked == 108


@pytest.mark.parametrize("ep,hw_id", [
    (2, "sm90_nvidia_h20_78sm_ep2"),
    (4, "sm90_nvidia_h20_78sm_ep4"),
])
def test_rows_abi_scheme_b_h20_ep2_ep4_216_cases_zero_bit_drift(ep, hw_id):
    """All 216 H20 EP2/EP4 Scheme B golden vectors: 0-bit parity for Python (18+n) & C++ (8+n) rows."""
    doc = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    rv = doc["routing_vectors"]
    keys = sorted(k for k in rv if f"|ep{ep}|" in k)
    assert len(keys) == 108

    hw = cm.find_hw_profile(hw_id)
    assert hw is not None
    pdoc = json.loads((PROFILES / f"hwmodel__{hw_id}__fp8xfp8__v1.json").read_text(encoding="utf-8"))
    hp = hm.HwParams.from_dict(pdoc)
    assert getattr(hp, "layout", "") == "sb"

    tbl_cache = {}
    checked = 0
    for key in keys:
        mname = key.split("|", 1)[0]
        E, K, H, I = _MODELS[mname]
        epr = E // ep
        dims = dict(E=E, K=K, H=H, I=I, mma_type="fp8xfp8", ep=ep, kernel_base="v1")
        if mname not in tbl_cache:
            vs = hm.filter_legal_variants(hm.variants_from_doc(pdoc), dims, hw.family)
            tbl_cache[mname] = hm.pack_hw_table(hp, hw, vs, dims)
        tbl = tbl_cache[mname]
        assert isinstance(tbl, sbtable.SbTable)
        assert tbl.epr == epr and tbl.world == ep

        vec = rv[key]
        hist = vec[:E]
        ref_idx, ref_us, _ = hm.select_hw_table_vec(tbl, vec, E, ep)

        # Full Python reduce_routing_vec rows (width 18 + len(bms))
        py_rows = reduce_routing_vec(vec, E, ep, tbl.bms)
        assert len(py_rows[0]) == 18 + len(tbl.bms)
        got_idx, got_us, _ = hm.select_hw_table_rows(tbl, py_rows, hists=hist, hist_epr=epr)
        assert got_idx == ref_idx and _d_bits(got_us) == _d_bits(ref_us)

        # C++ reduce_routing_vec rows (width 8 + len(bms))
        cpp_rows = [r[: 8 + len(tbl.bms)] for r in py_rows]
        got_c_idx, got_c_us, _ = hm.select_hw_table_rows(tbl, cpp_rows, hists=hist, hist_epr=epr)
        assert got_c_idx == ref_idx and _d_bits(got_c_us) == _d_bits(ref_us)

        # Custom bms=() width (18)
        empty_bm_rows = reduce_routing_vec(vec, E, ep, ())
        assert len(empty_bm_rows[0]) == 18
        got_e_idx, got_e_us, _ = hm.select_hw_table_rows(tbl, empty_bm_rows, hists=hist, hist_epr=epr)
        assert got_e_idx == ref_idx and _d_bits(got_e_us) == _d_bits(ref_us)

        # Reject missing hists, hist_epr=0, wrong epr, simultaneous shorten, wrong world
        with pytest.raises(ValueError):
            hm.select_hw_table_rows(tbl, py_rows)
        with pytest.raises(ValueError):
            hm.select_hw_table_rows(tbl, py_rows, hists=hist, hist_epr=0)
        with pytest.raises(ValueError):
            hm.select_hw_table_rows(tbl, py_rows, hists=hist, hist_epr=epr - 1)
        with pytest.raises(ValueError):
            hm.select_hw_table_rows(tbl, py_rows, hists=hist[: ep * (epr - 1)], hist_epr=epr - 1)
        with pytest.raises(ValueError):
            hm.select_hw_table_rows(tbl, py_rows[:-1], hists=hist[: (ep - 1) * epr], hist_epr=epr)
        checked += 1

    assert checked == 108


def test_cpp_routing_features_rows_abi_source_contract():
    """Static contract: C++ select_hwmodel_from_rows accepts and validates hists/hist_epr."""
    src = (ROOT / "csrc" / "apis" / "routing_features.hpp").read_text(encoding="utf-8")
    assert "#include <optional>" in src
    assert "const std::optional<std::vector<int64_t>>& hists_opt = std::nullopt" in src
    assert "int hist_epr = 0" in src
    assert 'py::arg("hists") = std::nullopt' in src
    assert 'py::arg("hist_epr") = 0' in src
    assert "static_cast<int>(params[20])" in src
