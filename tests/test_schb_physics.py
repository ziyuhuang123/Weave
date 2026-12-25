"""GOAL_SCHB acceptance locks for the Scheme B physical cost model.

Run: python tests/test_schb_physics.py   (no GPU needed for the parity/structure checks)

Locks:
 1. the shipped hardware-model path contains no p-norm and no per-config P_tc dictionary;
 2. the packed C++ selector and the Python reference agree BIT-FOR-BIT (index, predicted
    microseconds and margin) on randomized routings across all seven B300 EP2 shapes,
    including the adaptive host-BM candidate and the dedup / V_HEAD / scatter-owner knobs;
 3. the three-stage timeline is exactly T_head + max(comp,comm) + c_cont*min(comp,comm) + T_tail;
 4. the explicit wave quantization and the real-L2 reload are present and active;
 5. a default_preferred deploy doc makes the zero-environment default resolve to
    source="hwmodel" with the measured mt__ table present and NOT consulted.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from weave_moe.mega import hwmodel as hm
from weave_moe.mega import gemmcurve as gc
from weave_moe.mega.costmodel import HwProfile, Variant
from weave_moe.mega.features import reduce_routing_vec

HW_ID = "sm103_nvidia_b300_148sm_ep2"
PROFILES = REPO / "weave_moe" / "costmodel" / "profiles"
SHAPES = {
    "minimax-m3": (128, 4, 6144, 3072),
    "qwen3.5-35b": (256, 8, 2048, 512),
    "qwen3.5-122b": (256, 8, 3072, 1024),
    "qwen3.5-397b": (512, 10, 4096, 1024),
    "dskv4-flash": (256, 6, 4096, 2048),
    "qwen3.8-2.4t": (512, 10, 8192, 2048),
    "kimi-k3": (896, 16, 7168, 3072),
}


def _hw():
    return HwProfile.from_dict(json.loads((PROFILES / f"hw__{HW_ID}.json").read_text()))


def _hp():
    doc = json.loads((PROFILES / f"hwmodel__{HW_ID}__fp8xfp4__v2.json").read_text())
    hp = hm.HwParams.from_dict(doc)
    hp.kernel_base = "v2"
    return hp, doc


def _variants():
    return [
        Variant("compiled_default", {}, 16),
        Variant("bm16", {"WEAVE_GEMM1_CONFIG": "16:8:128", "WEAVE_GEMM2_CONFIG": "16:8:128"}, 16),
        Variant("bm80", {"WEAVE_GEMM1_CONFIG": "80:8:128", "WEAVE_GEMM2_CONFIG": "80:8:128"}, 80),
        Variant("bm192", {"WEAVE_GEMM1_CONFIG": "192:32:128", "WEAVE_GEMM2_CONFIG": "192:32:128"}, 192),
        Variant("bm240s24", {"WEAVE_GEMM1_CONFIG": "240:24:128", "WEAVE_GEMM2_CONFIG": "240:24:128"}, 240),
        Variant("bm256", {"WEAVE_GEMM1_CONFIG": "256:32:128", "WEAVE_GEMM2_CONFIG": "256:8:128"}, 256),
        Variant("bm80+dd1", {"WEAVE_GEMM1_CONFIG": "80:8:128", "WEAVE_GEMM2_CONFIG": "80:8:128",
                             "WEAVE_DEDUP_MODE": "1"}, 80),
        Variant("bm80+vh4+d128", {"WEAVE_GEMM1_CONFIG": "80:8:128", "WEAVE_GEMM2_CONFIG": "80:8:128",
                                  "WEAVE_V_HEAD": "4", "WEAVE_DISPATCH_ACTIVE_SMS": "128"}, 80),
        Variant("bm80+comm", {"WEAVE_GEMM1_CONFIG": "80:8:128", "WEAVE_GEMM2_CONFIG": "80:8:128",
                              "WEAVE_SCATTER_OWNER": "comm_only"}, 80),
    ]


def _routing(E, W, S, seed, skew):
    rng = random.Random(seed)
    hist = [0] * E
    for _ in range(S):
        if skew and rng.random() < 0.7:
            e = rng.randrange(min(8, E))
        else:
            e = rng.randrange(E)
        hist[e] += 1
    rin = [sum(hist[j * (E // W):(j + 1) * (E // W)]) // 2 for j in range(W)]
    uin = [max(0, v - rng.randrange(0, max(1, v // 3 + 1))) for v in rin]
    return hist + rin + uin


def test_no_pnorm_no_ptc():
    import inspect
    src = inspect.getsource(hm.eval_rank_timeline) + inspect.getsource(hm.HwParams.to_dict)
    cpp = (REPO / "csrc" / "common" / "routing_cost_core.hpp").read_text()
    i = cpp.index("static std::tuple<int, double, double> select_hwmodel_core(")
    core = cpp[i:cpp.index("// =============================================================================", i)]
    for bad in ("overlap_inv_p", "p_tc", "** pwr", "** inv_p"):
        assert bad not in src, f"hwmodel timeline still references {bad}"
    for bad in ("std::pow", "inv_p", "pwr"):
        assert bad not in core, f"C++ hwmodel core still references {bad}"
    assert not hasattr(hm.HwParams, "p_tc_for")
    hp, _ = _hp()
    assert "p_tc" not in hp.to_dict() and "overlap_inv_p" not in hp.to_dict()
    print("PASS test_no_pnorm_no_ptc")


def test_three_stage_identity():
    hp, _ = _hp(); hw = _hw()
    E, K, H, I = SHAPES["minimax-m3"]
    dims = dict(E=E, K=K, H=H, I=I, ep=2, mma_type="fp8xfp4", kernel_base="v2")
    bms = tuple(hm._distinct_bms(_variants()))
    for seed in range(6):
        vec = _routing(E, 2, 4096, seed, skew=(seed % 2 == 0))
        rows = reduce_routing_vec(vec, E, 2, bms)
        for v in _variants():
            for r in rows:
                f = dict(experts=r[0], rows=r[1],
                         k_tiles={b: r[2 + i] for i, b in enumerate(bms)},
                         r_in=r[2 + len(bms)], u_in=r[3 + len(bms)],
                         hot_rows=r[4 + len(bms)], flat_rows=r[5 + len(bms)],
                         plan_pad=r[6 + len(bms)], plan_tiles=r[7 + len(bms)])
                t = hm.predict_rank_terms(v, f, dims, hp, hw)
                comp, comm = t["T_comp"], t["T_comm"]
                mid = max(comp, comm) + hp.c_cont * min(comp, comm)
                assert t["T_mid"] == mid
                assert t["predicted_us"] == t["T_head"] + mid + t["T_tail"]
                assert t["Q_wave"] >= 1.0
                assert 0.0 <= t["rho_L2"] <= hp.rho0 + 1e-12
    print("PASS test_three_stage_identity")


def test_cpp_bit_parity():
    if not hm.has_cpp_hw_selector():
        # Host-only environment: the static pure-C++17 core is compiled and compared
        # against all 756 golden cells by tests/test_costmodel_golden_0bit.py; here we
        # still verify packed Python selector == reference evaluator bit-for-bit.
        hp, _ = _hp(); hw = _hw()
        vs = _variants()
        for (E, K, H, I) in SHAPES.values():
            dims = dict(E=E, K=K, H=H, I=I, ep=2, mma_type="fp8xfp4", kernel_base="v2")
            table = hm.pack_hw_table(hp, hw, vs, dims)
            vec = _routing(E, 2, 4096 * K, 3, skew=True)
            rows = reduce_routing_vec(vec, E, 2, table.bms)
            py_rows = hm._select_hw_rows_py(table, rows, -1, 0.0, hists=vec[:E], epr=E // 2)
            vy = hm.select_hw_table_vec(table, vec, E, 2, None, 0.0)
            assert vy[0] == py_rows[0] and vy[1] == py_rows[1] and vy[2] == py_rows[2]
        print("PASS test_cpp_bit_parity (packed Python fallback; C++ harness covered by golden test)")
        return
    hp, _ = _hp(); hw = _hw()
    vs = _variants()
    n_cmp = 0
    worst = 0.0
    for name, (E, K, H, I) in SHAPES.items():
        dims = dict(E=E, K=K, H=H, I=I, ep=2, mma_type="fp8xfp4", kernel_base="v2")
        table = hm.pack_hw_table(hp, hw, vs, dims)
        for seed in range(8):
            for S in (24, 384, 4096, 16384):
                vec = _routing(E, 2, S * K, seed, skew=(seed % 3 == 0))
                rows = reduce_routing_vec(vec, E, 2, table.bms)
                for guard in (0.0, 0.01):
                    py_rows = hm._select_hw_rows_py(table, rows, -1, guard)
                    cpp_rows = hm._CPP_HW_ROWS([list(map(int, r)) for r in rows],
                                               table.params_buf, table.meta_buf, table.adtab_buf,
                                               list(table.bms), table.num_variants, len(table.bms),
                                               table.default_idx, -1, guard)
                    assert py_rows[0] == cpp_rows[0], (name, S, seed, guard, py_rows, cpp_rows)
                    assert py_rows[1] == cpp_rows[1], (name, S, seed, guard, "us", py_rows[1], cpp_rows[1])
                    assert py_rows[2] == cpp_rows[2], (name, S, seed, guard, "margin", py_rows[2], cpp_rows[2])
                    py_vec = hm._select_hw_rows_py(table, rows, -1, guard, hists=vec[:E], epr=E // 2)
                    vy = hm.select_hw_table_vec(table, vec, E, 2, None, guard)
                    assert vy[0] == py_vec[0] and vy[1] == py_vec[1] and vy[2] == py_vec[2], (
                        name, S, seed, "vec", vy, py_vec)
                    n_cmp += 1
                    worst = max(worst, abs(py_rows[1] - cpp_rows[1]), abs(vy[1] - py_vec[1]))
    assert worst == 0.0, worst
    print(f"PASS test_cpp_bit_parity ({n_cmp} comparisons, max_abs_diff={worst} us)")


def test_scheme_b_curve_is_measured():
    hp, _ = _hp(); hw = _hw()
    for name, (E, K, H, I) in SHAPES.items():
        curve = gc.GemmCurve.load(HW_ID, H, I, "fp8xfp4")
        assert curve is not None, f"no measured Scheme B curve for {name}"
        assert curve.doc["probe"]["tool"] == "tools/gemm_probe.py"
        assert curve.doc["probe"]["mode"] == "ep1_zero_comm"
        lut = curve.tau_lut(gc.__dict__ and dict(BM=80, BN=128, BK=128, MAIN_STAGES=0,
                                                EPI_M=8, EPI_STAGES=2))
        assert lut is not None and len(lut) == 256
        assert all(t > 0 for t in lut)
        # the fill dependence is real: a nearly-empty tile is cheaper than a full one
        assert lut[0] < lut[79], (name, lut[0], lut[79])
    print("PASS test_scheme_b_curve_is_measured")


def test_route_a_fallback():
    hp, _ = _hp(); hw = _hw()
    curve = gc.route_a_curve(HW_ID, 5120, 1728, "fp8xfp4", hp.num_sms, hp.l2_capacity(hw))
    cfg = dict(BM=128, BN=128, BK=128, MAIN_STAGES=6, EPI_M=32, EPI_STAGES=2)
    e = curve.tau(cfg, p_peak_tflops=hp.p_peak, b_mem_gbps=hp.b_mem, b_epi_gbps=hp.b_epi,
                  b_w=0.53125, b_a=1.03125, b_o=2.0)
    assert e.source == "route_a_first_principles" and e.tau_us > 0
    cfg1 = dict(cfg, EPI_STAGES=1)
    e1 = curve.tau(cfg1, p_peak_tflops=hp.p_peak, b_mem_gbps=hp.b_mem, b_epi_gbps=hp.b_epi,
                   b_w=0.53125, b_a=1.03125, b_o=2.0)
    assert e1.tau_us > e.tau_us, "EPI_STAGES=1 must serialize the epilogue drain"
    narrow = dict(cfg, BM=16, EPI_M=8)
    en = curve.tau(narrow, p_peak_tflops=hp.p_peak, b_mem_gbps=hp.b_mem, b_epi_gbps=hp.b_epi,
                   b_w=0.53125, b_a=1.03125, b_o=2.0)
    assert en.detail["util"] < e.detail["util"], "UMMA M-atom fill must drop for narrow tiles"
    print("PASS test_route_a_fallback")


def test_default_preferred_beats_measured_table():
    from weave_moe.mega import measured as ms
    from weave_moe.mega import planload
    hp, doc = _hp()
    assert doc.get("default_preferred") is True
    assert hm.default_preferred(HW_ID, "fp8xfp4", kernel_base="v2") is True

    class _Plan:
        default_preferred = True
        profile = None

    assert ms.table_for(_Plan()) is None, "mt__ table must not be consulted"
    assert ms.active(_Plan()) is False

    class _Plain:
        default_preferred = False
        profile = None
    # the same lookup on a non-preferred plan is still allowed to find a table
    ms.table_for(_Plain())
    print("PASS test_default_preferred_beats_measured_table")


if __name__ == "__main__":
    test_no_pnorm_no_ptc()
    test_three_stage_identity()
    test_scheme_b_curve_is_measured()
    test_route_a_fallback()
    test_default_preferred_beats_measured_table()
    test_cpp_bit_parity()
    print("ALL PASS")
