"""Shipped Unified V5 profile/curve artifacts and R28 artifact-driven contracts."""
from __future__ import annotations

import json
import math
import random
import struct
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from weave_moe.mega import costmodel as cm, hwmodel as hm
from weave_moe.mega.features import reduce_routing_vec

PROFILES = REPO / "weave_moe" / "costmodel" / "profiles"


def _bits(x: float) -> bytes:
    return struct.pack("<d", float(x))


def test_b300_ep2_bm240asym_curves_and_epim2_lookup():
    """All 7 B300 EP2 shapes carry measured bm240asym (EPI_M=24, EPI_M2=8) resolved distinctly from bm240s24."""
    from weave_moe.mega import gemmcurve as gc

    shapes = [
        (2048, 512), (3072, 1024), (4096, 1024), (4096, 2048),
        (6144, 3072), (7168, 3072), (8192, 2048),
    ]
    hw = cm.load_hw_profile(PROFILES / "hw__sm103_nvidia_b300_148sm_ep2.json")
    doc = json.loads((PROFILES / "hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2.json").read_text())
    hp = hm.HwParams.from_dict(doc)
    v_asym = cm.Variant("bm240asym", {"WEAVE_GEMM1_CONFIG": "240:24:128", "WEAVE_GEMM2_CONFIG": "240:8:128"}, 240)
    v_s24 = cm.Variant("bm240s24", {"WEAVE_GEMM1_CONFIG": "240:24:128", "WEAVE_GEMM2_CONFIG": "240:24:128"}, 240)
    for H, I in shapes:
        gp = PROFILES / f"gemm__sm103_nvidia_b300_148sm_ep2__{H}_{I}_fp8xfp4.json"
        assert gp.is_file(), gp
        gdoc = json.loads(gp.read_text())
        assert "bm240asym" in gdoc["curves"], gp
        c_asym = gdoc["curves"]["bm240asym"]
        assert c_asym["cfg"]["EPI_M"] == 24 and c_asym["cfg"]["EPI_M2"] == 8
        assert len(c_asym["points"]) >= 50
        curve = gc.GemmCurve(gdoc)
        dims = dict(E=256, K=8, H=H, I=I, ep=2, mma_type="fp8xfp4", kernel_base="v2")
        ca = hm.rank_coeffs(v_asym, dims, hp, hw)
        cs = hm.rank_coeffs(v_s24, dims, hp, hw)
        assert ca["tau_source"] == "scheme_b_measured"
        assert cs["tau_source"] == "scheme_b_measured"
        assert ca["tau"] != cs["tau"], (H, I, ca["tau"], cs["tau"])


def test_h20_ep8_spatial_variants_present():
    """H20 EP8 __v1 and base profiles include spatial+temporal variants and resolve real measured single-card curves."""
    required = {"h_split", "h32", "h32x64", "h64", "h128", "h32x64+comm", "h64+comm",
                "h128+comm", "h32x64+comm+dw8", "h64+comm+dw8", "h32x64+comm+d64",
                "h64+comm+d64", "h64+comm+d64+vh256"}
    hw = cm.load_hw_profile(PROFILES / "hw__sm90_nvidia_h20_78sm_ep8.json")
    for fn in ("hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8__v1.json",
               "hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8.json"):
        doc = json.loads((PROFILES / fn).read_text())
        names = {v["name"] for v in doc["variants"]}
        assert required.issubset(names), (fn, required - names)
        assert doc["epi_hidden"] is True
    doc = json.loads((PROFILES / "hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8__v1.json").read_text())
    hp = hm.HwParams.from_dict(doc)
    v_h64 = cm.Variant("h64", {"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64"}, 64)
    v_h32x64 = cm.Variant("h32x64", {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64"}, 32, 64)
    v_split = cm.Variant("h_split", {}, 64)
    for H, I in ((2048, 512), (3072, 1024), (4096, 1024), (4096, 2048), (6144, 3072), (8192, 2048)):
        gp = PROFILES / f"gemm__sm90_nvidia_h20_78sm_ep8__{H}_{I}_fp8xfp8.json"
        assert gp.is_file(), gp
        dims = dict(E=256, K=8, H=H, I=I, ep=8, mma_type="fp8xfp8", kernel_base="v1")
        for v in (v_h64, v_h32x64, v_split):
            c = hm.rank_coeffs(v, dims, hp, hw)
            assert c["tau_source"] == "scheme_b_measured", (H, I, v.name, c["tau_source"])


def test_mi308x_ep8_unified_v5_bounds_and_w80_curves():
    """MI308X EP8 uses the exact same strictly unified 4-step V5 formula as B300 & H20."""
    from weave_moe.mega import sb_amd as sb

    d = json.loads((PROFILES / "hwmodel__gfx942_amd_instinct_mi308x_80cu_ep8__fp8xfp8.json").read_text())
    assert d["epi_hidden"] is True
    assert float(d["w_stream_eff"]) == 1.0
    assert float(d["t_tail"]) == 0.0
    assert 0.0 <= float(d["head_rows"]) <= 64.0
    assert float(d["b_mem"]) <= 4392.34 * 1.001
    assert 0.0 < float(d["b_combine"]) <= float(d["b_mem"])
    assert 0.10 <= float(d["kappa_l2"]) <= 1.00
    assert 0.0 <= float(d["s_sm"]) <= 0.05
    assert 0.05 <= float(d["gamma_epi"]) <= 1.0
    assert 0.0 <= float(d["c_cont"]) <= 0.45
    assert 0.5 <= float(d["cu_comp_eff"]["auto"]) <= 1.5
    for H, I in ((2048, 512), (3072, 1024), (4096, 1024), (4096, 2048), (6144, 3072), (8192, 2048)):
        gp = PROFILES / f"gemm__gfx942_amd_instinct_mi308x_80cu_ep8__{H}_{I}_fp8xfp8.json"
        gdoc = json.loads(gp.read_text())
        assert "auto+w8-0" in gdoc["curves"], gp
    hp = sb.HwParams.from_dict(d)
    hw = cm.load_hw_profile(PROFILES / "hw__gfx942_amd_instinct_mi308x_80cu_ep8.json")
    vs = sb.variants_from_doc(d)
    dims = dict(E=256, K=6, H=4096, I=2048, ep=8, mma_type="fp8xfp8")
    table = sb.pack_hw_table(hp, hw, vs, dims)
    rng = random.Random(7)
    hist = [rng.choice([0, 12, 64, 160]) for _ in range(256)]
    vec = hist + [rng.randint(100, 600) for _ in range(8)] + [rng.randint(50, 400) for _ in range(8)]
    idx_v, us_v, _ = sb.select_hw_table_vec(table, vec, 256, 8)
    idx_r, us_r, _ = sb.select_from_vec(vec, 256, 8, hp, hw, vs, dims)
    assert idx_v == idx_r and _bits(us_v) == _bits(us_r)
    assert math.isfinite(us_v) and us_v > 0.0 and 0 <= idx_v < len(vs)


def _load_b300_v2(ep: int = 4):
    doc = json.loads(
        (PROFILES / f"hwmodel__sm103_nvidia_b300_148sm_ep{ep}__fp8xfp4__v2.json").read_text(encoding="utf-8")
    )
    hw = hm.find_hw_profile(doc["hw_id"])
    assert hw is not None
    return doc, hw, hm.HwParams.from_dict(doc)


def test_r28_hostbm_cold_bit7_per_height_slots_and_adjacent_isolation():
    """R28 Fix 1: bit-7 hostbm_cold packing, per-height slots (16..240), and adjacent-variant isolation."""
    import struct
    from weave_moe.mega.features import reduce_routing_vec

    doc, hw, hp = _load_b300_v2(ep=4)
    dims = dict(E=256, K=6, H=4096, I=2048, mma_type="fp8xfp4", ep=4, kernel_base="v2")
    all_vars = hm.filter_legal_variants(hm.variants_from_doc(doc), dims, hw.family)
    by_name = {v.name: v for v in all_vars}
    subset = [by_name["bm64+rp4096"], by_name["compiled_default"], by_name["bm128+rp4096"]]
    tbl = hm.pack_hw_table(hp, hw, subset, dims)

    mo_def = hm.HW_META_HEADER + 1 * hm.HW_META_STRIDE
    flags = tbl.meta_buf[mo_def + 2]
    ad_off = tbl.meta_buf[mo_def + 3]
    ad_slots = tbl.meta_buf[mo_def + 8]
    assert ad_off == 256
    assert (flags & hm.HW_FLAG_HOSTBM) and (flags & hm.HW_FLAG_HOSTBM_COLD)
    assert ad_slots == hm.HW_AD_LUT_LEN
    next_off = tbl.meta_buf[hm.HW_META_HEADER + 2 * hm.HW_META_STRIDE + 3]
    assert next_off == ad_off + ad_slots * hm.HW_TILE_LUT_LEN + ad_slots

    bms = tuple(hm._distinct_bms(subset))
    epr = dims["E"] // dims["ep"]
    tbl_def = hm.pack_hw_table(hp, hw, [by_name["compiled_default"]], dims)
    for rows_per_exp in (4, 48, 100, 220):
        vec = [rows_per_exp] * dims["E"] + [rows_per_exp * 8] * dims["ep"] + [rows_per_exp * 4] * dims["ep"]
        rows = reduce_routing_vec(vec, dims["E"], dims["ep"], bms)
        hists = [vec[r * epr:(r + 1) * epr] for r in range(dims["ep"])]
        nb = len(bms)
        feats = [
            dict(
                experts=int(r[0]), rows=int(r[1]),
                k_tiles={bm: int(r[2 + i]) for i, bm in enumerate(bms)},
                r_in=int(r[2 + nb]), u_in=int(r[3 + nb]), hot_rows=int(r[4 + nb]),
                flat_rows=int(r[5 + nb]), plan_pad=int(r[6 + nb]), plan_tiles=int(r[7 + nb]),
                tiers=[int(r[8 + nb + i]) for i in range(5)],
                firsts=[int(r[13 + nb + i]) for i in range(5)],
                hist=hists[rk],
            )
            for rk, r in enumerate(rows)
        ]
        _idx, packed_us, _m = hm.select_hw_table_vec(tbl_def, vec, dims["E"], dims["ep"], scale=1.0)
        ref_us = max(hm.predict_rank_terms(by_name["compiled_default"], f, dims, hp, hw)["T_rank"] for f in feats)
        assert struct.pack("<d", packed_us) == struct.pack("<d", ref_us), (rows_per_exp, packed_us, ref_us)


def test_r28_hostbm_cold_legacy_clear_and_python_fail_closed_bounds():
    """R28 Fix 1: clearing bit 7 uses legacy scalar cold_exp_us; malformed/short adtab fails closed."""
    import array
    from dataclasses import replace
    from weave_moe.mega.features import reduce_routing_vec

    doc, hw, hp = _load_b300_v2(ep=4)
    dims = dict(E=256, K=6, H=4096, I=2048, mma_type="fp8xfp4", ep=4, kernel_base="v2")
    v_def = next(v for v in hm.filter_legal_variants(hm.variants_from_doc(doc), dims, hw.family)
                 if v.name == "compiled_default")
    tbl = hm.pack_hw_table(hp, hw, [v_def], dims)
    vec = [120] * 256 + [600] * 4 + [300] * 4
    rows = reduce_routing_vec(vec, 256, 4, tbl.bms)
    hists = vec[:256]

    assert hm._select_hw_rows_py(tbl, rows, -1, 0.0, hists=hists, epr=64)[1] > 0.0

    short = replace(tbl, adtab_buf=array.array("d", tbl.adtab_buf[:-1]))
    with pytest.raises(ValueError, match="truncated adtab"):
        hm._select_hw_rows_py(short, rows, -1, 0.0, hists=hists, epr=64)

    bad_meta = array.array(tbl.meta_buf.typecode, tbl.meta_buf)
    bad_meta[hm.HW_META_HEADER + 2] &= ~hm.HW_FLAG_HOSTBM
    with pytest.raises(ValueError, match="invalid hostbm_cold"):
        hm._select_hw_rows_py(replace(tbl, meta_buf=bad_meta), rows, -1, 0.0, hists=hists, epr=64)

    leg_meta = array.array(tbl.meta_buf.typecode, tbl.meta_buf)
    leg_meta[hm.HW_META_HEADER + 2] &= ~hm.HW_FLAG_HOSTBM_COLD
    legacy = replace(tbl, meta_buf=leg_meta, adtab_buf=array.array("d", tbl.adtab_buf[:-hm.HW_AD_LUT_LEN]))
    assert hm._select_hw_rows_py(legacy, rows, -1, 0.0, hists=hists, epr=64)[1] > 0.0


def test_r28_cpp17_weave_assert_hw_adtab_bounds_and_entrypoints(tmp_path):
    """R28 Fix 1: both C++ entry points call weave_assert_hw_adtab; -O2 -DNDEBUG checks overflow/short."""
    import shutil
    import subprocess

    rf_src = (REPO / "csrc" / "nv" / "apis" / "routing_features.hpp").read_text(encoding="utf-8")
    assert rf_src.count("weave_assert_hw_adtab(") >= 2

    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not installed in this environment (verified in Linux CI)")

    cpp = tmp_path / "test_adtab.cpp"
    cpp.write_text(
        r'''
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include "csrc/common/routing_cost_core.hpp"

static bool throws_adtab(const std::vector<int32_t>& meta, int nvar, int64_t sz) {
    try { weave_assert_hw_adtab(meta.data(), nvar, sz); return false; }
    catch (const std::runtime_error&) { return true; }
}

int main() {
    const int64_t exact = static_cast<int64_t>(kHwAdLutLen) * (kHwTileLutLen + 1);
    std::vector<int32_t> m(kHwMetaHeader + kHwMetaStride, 0);
    m[0] = kHwMetaMagic; m[1] = 4; m[2] = 64; m[3] = 1;
    m[kHwMetaHeader + 2] = kHwFlagHostBm | kHwFlagHostBmCold;
    m[kHwMetaHeader + 3] = 0; m[kHwMetaHeader + 8] = kHwAdLutLen;
    if (throws_adtab(m, 1, exact)) return 1;
    if (!throws_adtab(m, 1, exact - 1)) return 2;
    m[kHwMetaHeader + 2] = kHwFlagHostBmCold;
    if (!throws_adtab(m, 1, exact)) return 3;
    m[kHwMetaHeader + 2] = kHwFlagHostBm | kHwFlagHostBmCold;
    m[kHwMetaHeader + 8] = kHwAdLutLen - 1;
    if (!throws_adtab(m, 1, exact)) return 4;
    m[kHwMetaHeader + 2] = 0;
    m[kHwMetaHeader + 3] = std::numeric_limits<int32_t>::max();
    m[kHwMetaHeader + 8] = std::numeric_limits<int32_t>::max();
    if (!throws_adtab(m, 1, exact)) return 5;
    m[kHwMetaHeader + 2] = kHwFlagHostBm | kHwFlagHostBmCold;
    m[kHwMetaHeader + 3] = 256; m[kHwMetaHeader + 8] = kHwAdLutLen;
    if (throws_adtab(m, 1, 256 + exact)) return 6;
    if (!throws_adtab(m, 1, 256 + exact - 1)) return 7;
    return 0;
}
''',
        encoding="utf-8",
    )
    exe = tmp_path / "test_adtab"
    comp = subprocess.run(
        [gxx, "-O2", "-DNDEBUG", "-std=c++17", "-I", str(REPO), str(cpp), "-o", str(exe)],
        capture_output=True, text=True,
    )
    assert comp.returncode == 0, comp.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, f"C++ weave_assert_hw_adtab failed rc={run.returncode}: {run.stderr}"


def test_r28_head_bytes_precedence_fractional_cap_validation_and_roundtrip():
    """R28 Fix 3: precedence (vhead > head_bytes > head_rows), fractional p[16], validation, round-trip."""
    import copy

    doc, hw, hp_base = _load_b300_v2(ep=4)
    hb = 1552121.2414230856
    hp = copy.deepcopy(hp_base)
    hp.head_rows = 42.0
    hp.head_bytes = hb
    v_plain = cm.Variant("bm64+rp2048", {"WEAVE_GEMM1_CONFIG": "64:16:128",
                                         "WEAVE_GEMM2_CONFIG": "64:16:128",
                                         "WEAVE_REG_PULL_BYTES": "2048"}, 64)
    v_vhead = cm.Variant("bm64+vh4", dict(v_plain.env, WEAVE_V_HEAD="4"), 64)

    _, b_a, _ = hm.byte_widths("fp8xfp4")
    for H in (2048, 3072, 4096, 6144, 8192):
        dims = dict(E=256, K=6, H=H, I=512, mma_type="fp8xfp4", ep=4, kernel_base="v2")
        c = hm.rank_coeffs(v_plain, dims, hp, hw)
        exp_cap = hb / (float(H) * b_a)
        assert c["m_first_cap"] == pytest.approx(exp_cap, rel=0.0, abs=1e-12)
        assert hm.pack_hw_table(hp, hw, [v_plain], dims).params_buf[16] == exp_cap

    dims0 = dict(E=256, K=6, H=2048, I=512, mma_type="fp8xfp4", ep=4, kernel_base="v2")
    assert hm.rank_coeffs(v_vhead, dims0, hp, hw)["m_first_cap"] == float(4 * hw.num_sms)

    hp_zero = copy.deepcopy(hp)
    hp_zero.head_bytes = 0.0
    assert hm.rank_coeffs(v_plain, dims0, hp_zero, hw)["m_first_cap"] == 42.0
    assert "head_bytes" not in hp_zero.to_dict()

    rt_doc = hp.to_dict()
    assert rt_doc["head_bytes"] == hb
    assert hm.HwParams.from_dict(rt_doc).head_bytes == hb
    assert hm.HwParams.from_dict({k: v for k, v in rt_doc.items() if k != "head_bytes"}).head_bytes == 0.0

    for bad in (-1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="head_bytes"):
            hm.HwParams.from_dict(dict(doc, head_bytes=bad))
    with pytest.raises(ValueError, match="positive H"):
        hm.rank_coeffs(v_plain, dict(dims0, H=0), hp, hw)


def test_r28_blackwell_sym_epi_mem_eff_scaling_and_non_v2_invariance():
    """R28 Fix 2: Blackwell sym_epi scales wpass_us/act_per_row by tc_dw_eff; unaffected profiles 0-bit unchanged."""
    _doc, hw, hp = _load_b300_v2(ep=2)
    dims = dict(E=512, K=10, H=8192, I=2048, mma_type="fp8xfp4", ep=2, kernel_base="v2")
    v4 = cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "64:16:128"}, 64)
    v8 = cm.Variant("bm64+dw8", dict(v4.env, WEAVE_DISPATCH_WARPS="8"), 64)
    c4 = hm.rank_coeffs(v4, dims, hp, hw)
    c8 = hm.rank_coeffs(v8, dims, hp, hw)
    ratio = hp._eff_for(hp.tc_dw_eff, 8) / hp._eff_for(hp.tc_dw_eff, 4)
    assert ratio > 1.0
    assert c8["wpass_us"] / c4["wpass_us"] == pytest.approx(ratio, rel=1e-12)
    assert c8["act_per_row"] / c4["act_per_row"] == pytest.approx(ratio, rel=1e-12)

    for fname, ep, mma, kb in (
        ("hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8.json", 8, "fp8xfp8", "v1"),
        ("hwmodel__sm100_nvidia_b200_152sm_ep4__fp8xfp4.json", 4, "fp8xfp4", "v2"),
        ("hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4.json", 4, "fp8xfp4", "v1"),
        ("hwmodel__sm103_nvidia_b300_148sm_ep4__fp4xfp4.json", 4, "fp4xfp4", "v1"),
        ("hwmodel__sm103_nvidia_b300_148sm_ep4__bf16.json", 4, "bf16", "v1"),
    ):
        d = json.loads((PROFILES / fname).read_text(encoding="utf-8"))
        hp_o = hm.HwParams.from_dict(d)
        hw_o = hm.find_hw_profile(d["hw_id"])
        assert hw_o is not None
        dims_o = dict(E=256, K=8, H=4096, I=1024, mma_type=mma, ep=ep, kernel_base=kb)
        c_o4 = hm.rank_coeffs(v4, dims_o, hp_o, hw_o)
        c_o8 = hm.rank_coeffs(v8, dims_o, hp_o, hw_o)
        b_w, b_a, _ = hm.byte_widths(mma)
        exp_wpass = (3.0 * 4096 * 1024 * b_w) / (hp_o.b_mem * 1e3)
        exp_act = (b_a * (4096 + 1024)) / (hp_o.b_mem * 1e3)
        assert c_o4["wpass_us"] == exp_wpass and c_o8["wpass_us"] == exp_wpass, fname
        assert c_o4["act_per_row"] == exp_act and c_o8["act_per_row"] == exp_act, fname
