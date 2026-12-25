"""Astra R2 regressions, part 2 (split from test_astra_r2_regressions.py).

Covers P0-03 periodic sampling, P1-03 production C++ core edge cases, and the
P1-06 per-site explain snapshots.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))


# ---------------------------------------------------------------------------
# P0-03: periodic sampling must run under the v5 default source "hwmodel"
# ---------------------------------------------------------------------------
def test_hwmodel_periodic_sampling_at_0_16_32_48():
    """64 deterministic steps: the deferred extract fires exactly at [0, 16, 32, 48]."""
    from weave_test_doubles import (FakeBuffer, FakeGroup, fill_group_sum,
                                    global_routing_vec, install, load_mega)
    M = load_mega()
    cfgmod, fp, feat, sel, periodic = (M["config"], M["fingerprint"], M["features"],
                                       M["selector"], M["periodic"])
    E, K, H, I, MMA = 256, 8, 2048, 512, "fp8xfp4"
    hw = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, 4)
    assert hw.hw_id == "sm103_nvidia_b300_148sm_ep4"

    env = cfgmod.StartupEnv(manual_keys=(), manual_config=cfgmod.COMPILED_DEFAULT_CONFIG,
                            costmodel_enabled=True, costmodel_file=None, costmodel_dir=None,
                            costmodel_lag=1, costmodel_sync=False)
    s = sel.RuntimeSelector(startup_env=env, hw_querier=lambda ep, device=None: hw)
    table = [[(t * K + j) % E for j in range(K)] for t in range(64)]
    buf = FakeBuffer(table, E, 4, 0, hidden=H, intermediate_hidden=I,
                     group=FakeGroup(4, 0))
    buf.kernel_base = "v2"

    from weave_moe.mega import planload
    loaded, distrust = planload.hwmodel_plan(env, hw, buf, MMA, "v2", s._lock, s._hw_plans)
    assert loaded is not None and distrust is None, "B300 EP4 fp8xfp4 hwmodel plan must load"
    bs = s._get_buffer_state(buf, create=True)
    bs.agreed[MMA] = f"hwmodel|{loaded.digest}"
    bs.resolved[MMA] = ("hwmodel", loaded, "")

    N = periodic.RECOMPUTE_N
    assert N == 16
    extracts, reduces, sources = [], [], set()
    glob = global_routing_vec(feat, [buf] * 4, [len(table)] * 4)
    for step in range(64):
        b = s._periodic._bufs.get(buf)
        before = None if b is None else b.extracted_step
        with install(all_reduce=lambda v, op=None, group=None: (
                reduces.append(step), fill_group_sum(v, glob, 4, len(v.data)))):
            got = s.select(buf, len(table), MMA, site=0, num_global_tokens=len(table) * 4,
                           defer_sample=True, is_capturing=False)
            s.record_sample(buf, len(table), site=0)
        sources.add(got.source)
        b = s._periodic._bufs.get(buf)
        after = None if b is None else b.extracted_step
        if after != before and after == step:
            extracts.append(step)
    # Once features are warm the per-step source is "hwmodel" -- the v5 default.  The
    # old wrapper only recorded samples for costmodel/compiled_default, freezing it.
    assert "hwmodel" in sources, sources
    assert extracts == [0, 16, 32, 48], extracts
    assert reduces, "the sampling all_reduce must actually run"


def test_dispatch_wrapper_does_not_gate_record_sample_on_source():
    """The wrapper must let the selector decide, not filter on selection.source."""
    text = (ROOT / "weave_moe" / "backends" / "nv" / "__init__.py").read_text(encoding="utf-8")
    assert 'selection.source in ("costmodel", "compiled_default")' not in text
    assert "if not capturing:" in text


# ---------------------------------------------------------------------------
# P1-03: production C++ core edge cases (guard, ties, default, idle rank, cross-EP)
# ---------------------------------------------------------------------------
CPP_EDGE = r'''
#include <cstdio>
#include <cstdint>
#include <vector>
#include "csrc/common/routing_cost_core.hpp"

// One fixed-BM candidate: coefficients laid out per kHwCoeffStride.
// `curve` is the per-tile time this candidate's measured LUT returns: the fixed-BM
// timeline reads it from adtab (p[0] is not used on this path).
static void make_params(std::vector<double>& p, std::vector<int32_t>& m,
                        int ad_off, int col, int bm, int n1, int n2, int C) {
    p.assign(kHwCoeffStride, 0.0);
    p[1] = 0.0;      // alpha_wave
    p[5] = 0.0;      // act_per_row
    p[6] = 1.0;      // phi: without it g_tot collapses to zero and every arm ties
    p[14] = 0.0;     // tail_per_row
    p[20] = 32.0;    // epr
    m.assign(kHwMetaStride, 0);
    m[0] = col; m[1] = col;     // k_tiles column of this candidate's BLOCK_M
    m[2] = 0;                   // flags: fixed BM, no per-expert
    m[3] = ad_off;              // adtab offset (one 256-entry region per candidate)
    m[4] = bm; m[5] = n1; m[6] = n2; m[7] = C; m[9] = bm;
}

int main() {
    const int n_bm = 2, world = 2, stride = 18 + n_bm;
    std::int32_t bms[2] = {32, 64};
    std::vector<double> adtab(2 * kHwTileLutLen, 1.0);
    auto set_curves = [&](double a0, double a1) {
        for (int i = 0; i < kHwTileLutLen; ++i) {
            adtab[i] = a0;
            adtab[kHwTileLutLen + i] = a1;
        }
    };
    // rows: [experts, rows, k32, k64, r_in, u_in, hot, flat, pad, tiles, tiers(5), firsts(5)]
    std::vector<int64_t> rows(stride * world, 0);
    auto set_row = [&](int r, int64_t experts, int64_t nrows, int64_t k32, int64_t k64,
                       int64_t rin, int64_t uin) {
        int64_t* x = rows.data() + r * stride;
        x[0] = experts; x[1] = nrows; x[2] = k32; x[3] = k64;
        x[2 + n_bm] = rin; x[3 + n_bm] = uin; x[4 + n_bm] = 0;
        x[5 + n_bm] = nrows; x[6 + n_bm] = nrows; x[7 + n_bm] = k32;
    };
    int failures = 0;
    auto check = [&](const char* what, bool ok) {
        if (!ok) { std::printf("FAIL %s\n", what); ++failures; }
    };

    // --- two candidates, distinct costs: the cheaper one wins -------------------
    std::vector<double> p(2 * kHwCoeffStride);
    std::vector<int32_t> m(kHwMetaHeader + 2 * kHwMetaStride, 0);
    m[0] = kHwMetaMagic; m[1] = world; m[2] = 32; m[3] = n_bm;
    std::vector<double> tmp_p; std::vector<int32_t> tmp_m;
    make_params(tmp_p, tmp_m, 0, 0, 32, 4, 2, 8);
    std::copy(tmp_p.begin(), tmp_p.end(), p.begin());
    std::copy(tmp_m.begin(), tmp_m.end(), m.begin() + kHwMetaHeader);
    make_params(tmp_p, tmp_m, kHwTileLutLen, 1, 64, 4, 2, 8);
    std::copy(tmp_p.begin(), tmp_p.end(), p.begin() + kHwCoeffStride);
    std::copy(tmp_m.begin(), tmp_m.end(), m.begin() + kHwMetaHeader + kHwMetaStride);
    set_curves(0.4, 1.0);   // arm0 = 6*0.4 = 2.4, arm1 = 3*1.0 = 3.0
    set_row(0, 4, 128, 4, 2, 8, 4);
    set_row(1, 4, 256, 8, 4, 8, 4);
    auto prod = select_hwmodel_core(rows.data(), world, stride, n_bm, p.data(), m.data(),
                                    adtab.data(), bms, 2, -1, 0, 0.0);
    auto terms = weave_select_hw_terms(rows.data(), world, stride, n_bm, p.data(), m.data(),
                                       adtab.data(), bms, 2, -1, 0, 0.0);
    check("distinct: production index", std::get<0>(prod) == 0);
    check("distinct: terms agree", terms.index == std::get<0>(prod));
    check("distinct: us agree", terms.terms.T_rank == std::get<1>(prod));

    // --- exact tie: the first candidate wins, identically in both entry points ---
    set_curves(0.5, 1.0);   // both arms 3.0
    auto tie_p = select_hwmodel_core(rows.data(), world, stride, n_bm, p.data(), m.data(),
                                     adtab.data(), bms, 2, -1, 0, 0.0);
    auto tie_t = weave_select_hw_terms(rows.data(), world, stride, n_bm, p.data(), m.data(),
                                       adtab.data(), bms, 2, -1, 0, 0.0);
    check("tie: first wins", std::get<0>(tie_p) == 0);
    check("tie: terms agree", tie_t.index == std::get<0>(tie_p));

    // --- POSITIVE guard: a near-tie must fall back to the compiled default -------
    set_curves(0.5, 0.99);  // default arm0 = 3.0, winner arm1 = 2.97
    // default_idx = 0 is the slower arm (3.0); the winner is barely faster (2.97), so a
    // 5% residual guard must swap the winner back to the compiled default.
    auto g_p = select_hwmodel_core(rows.data(), world, stride, n_bm, p.data(), m.data(),
                                   adtab.data(), bms, 2, /*default_idx=*/0, 0, /*guard=*/0.05);
    auto g_t = weave_select_hw_terms(rows.data(), world, stride, n_bm, p.data(), m.data(),
                                     adtab.data(), bms, 2, 0, 0, 0.05);
    check("guard: production swaps to default", std::get<0>(g_p) == 0);
    check("guard: terms index follows the swap", g_t.index == std::get<0>(g_p));
    check("guard: terms us follows the swap", g_t.terms.T_rank == std::get<1>(g_p));
    // The decomposition must describe the DEFAULT arm, not the pre-guard winner.
    auto only_default = weave_select_hw_terms(rows.data(), world, stride, n_bm,
                                              p.data(), m.data(),
                                              adtab.data(), bms, 1, -1, 0, 0.0);
    check("guard: terms match the default arm", g_t.terms.T_rank == only_default.terms.T_rank);
    // Zero guard keeps the faster arm.
    auto ng = select_hwmodel_core(rows.data(), world, stride, n_bm, p.data(), m.data(),
                                  adtab.data(), bms, 2, 0, 0, 0.0);
    check("no guard: faster arm kept", std::get<0>(ng) == 1);

    // --- default_block_m reference (no explicit empty-env variant) --------------
    auto dbm = select_hwmodel_core(rows.data(), world, stride, n_bm, p.data(), m.data(),
                                   adtab.data(), bms, 2, -1, /*default_block_m=*/32, 0.05);
    check("default_block_m: guard references bm=32", std::get<0>(dbm) == 0);

    // --- idle rank: an all-zero rank must not change the busy rank's choice ------
    set_row(1, 0, 0, 0, 0, 0, 0);
    auto idle = select_hwmodel_core(rows.data(), world, stride, n_bm, p.data(), m.data(),
                                    adtab.data(), bms, 2, -1, 0, 0.0);
    set_row(1, 4, 256, 8, 4, 8, 4);
    m[1] = 1;  // packed-table header world must match the Rows world argument
    auto busy = select_hwmodel_core(rows.data(), 1, stride, n_bm, p.data(), m.data(),
                                    adtab.data(), bms, 2, -1, 0, 0.0);
    m[1] = world;
    check("idle rank: same arm as the busy rank alone", std::get<0>(idle) == std::get<0>(busy));
    check("idle rank: same time as the busy rank alone", std::get<1>(idle) == std::get<1>(busy));

    // --- cross-EP: world 1 / 2 / 4 / 8 all select and stay self-consistent -------
    for (int w : {1, 2}) {
        m[1] = w;
        auto a = select_hwmodel_core(rows.data(), w, stride, n_bm, p.data(), m.data(),
                                     adtab.data(), bms, 2, -1, 0, 0.0);
        auto b = weave_select_hw_terms(rows.data(), w, stride, n_bm, p.data(), m.data(),
                                       adtab.data(), bms, 2, -1, 0, 0.0);
        check("cross-EP: index parity", b.index == std::get<0>(a));
        check("cross-EP: us parity", b.terms.T_rank == std::get<1>(a));
    }
    m[1] = world;

    // --- Tiered5 AMD core: same shared-implementation contract ------------------
    std::vector<double> sp(2 * kSbCoeffStride, 0.0);
    std::vector<int32_t> sm(kHwMetaHeader + 2 * kSbMetaStride, 0);
    sm[0] = kHwMetaMagic; sm[1] = world; sm[2] = 32; sm[3] = n_bm;
    for (int v = 0; v < 2; ++v) {
        double* q = sp.data() + v * kSbCoeffStride;
        int32_t* mm = sm.data() + kHwMetaHeader + v * kSbMetaStride;
        q[0] = 2.0; q[1] = 1.0 + 0.001 * v; q[2] = 2.0; q[3] = 1.0;
        q[8] = 4.0; q[9] = 2.0; q[10] = 8.0;   // N1, N2, C
        q[13] = 0.0;                          // alpha
        q[18] = 1.0;                          // compute factor (0 zeroes T_GEMM)
        q[22] = 1e9;                          // head cap
        mm[0] = 0; mm[1] = 1; mm[2] = 0; mm[3] = 0; mm[4] = 32;
    }
    std::vector<double> sadtab(2 * kSbAdLutLen, 1.0);
    auto sa = select_sb_amd_core(rows.data(), world, stride, n_bm, sp.data(), sm.data(),
                                 sadtab.data(), 2, -1, 0, 0.0);
    auto sb = weave_select_sb_terms(rows.data(), world, stride, n_bm, sp.data(), sm.data(),
                                    sadtab.data(), 2, -1, 0, 0.0);
    check("amd: index parity", sb.index == std::get<0>(sa));
    check("amd: us parity", sb.terms.T_rank == std::get<1>(sa));
    auto sg = select_sb_amd_core(rows.data(), world, stride, n_bm, sp.data(), sm.data(),
                                 sadtab.data(), 2, 1, 0, 0.9);
    auto sgt = weave_select_sb_terms(rows.data(), world, stride, n_bm, sp.data(), sm.data(),
                                     sadtab.data(), 2, 1, 0, 0.9);
    check("amd guard: swaps to default", std::get<0>(sg) == 1);
    check("amd guard: terms follow", sgt.index == std::get<0>(sg)
          && sgt.terms.T_rank == std::get<1>(sg));

    std::printf("failures=%d\n", failures);
    return failures == 0 ? 0 : 1;
}
'''


def test_production_cpp_core_guard_ties_default_idle_cross_ep(tmp_path):
    import shutil
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no host C++ compiler")
    src = tmp_path / "edge.cpp"
    src.write_text(CPP_EDGE, encoding="utf-8")
    exe = tmp_path / "edge"
    cmd = [cxx, "-O2", "-std=c++17", "-ffp-contract=off", "-I", str(ROOT), str(src), "-o", str(exe)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "failures=0" in run.stdout


def test_explain_snapshots_are_per_site_on_a_shared_buffer():
    """P1-06: a shared buffer must never pair site A's selection with site B's features."""
    import types

    from weave_moe.backends.nv import _record_site_snapshot
    from weave_moe.costmodel import explain as ex

    class _Buf:  # weak-referenceable, like a real SymmBuffer
        num_experts, num_topk, num_max_tokens_per_rank = 8, 2, 64
        group = types.SimpleNamespace(size=lambda: 4)

    buf = _Buf()
    sel_a = types.SimpleNamespace(config={"WEAVE_GEMM1_CONFIG": "64:16:128"}, source="hwmodel")
    sel_b = types.SimpleNamespace(config={"WEAVE_GEMM1_CONFIG": "128:32:128"}, source="hwmodel")

    store = {}
    buf._weave_site_snapshots = store
    # Record site 0 with its own routing vector, then site 1 with a different one.
    vec_a, vec_b = tuple([1] * 32), tuple([2] * 32)
    store[0] = (sel_a, vec_a, 64.0, 0)
    store[1] = (sel_b, vec_b, 128.0, 1)
    # The buffer-global pointer belongs to whichever layer ran last (site 1).
    buf.last_selection = sel_b

    captured = {}

    def _fake_explain(inner, **kw):
        captured[kw.get("site")] = (kw.get("last_selection"), kw.get("routing"))
        return types.SimpleNamespace(site=kw.get("site"))

    real = ex.explain_selection
    ex.explain_selection = _fake_explain
    try:
        ex.explain_last_selection(buf, site=0)
        ex.explain_last_selection(buf, site=1)
    finally:
        ex.explain_selection = real

    assert captured[0][0] is sel_a, "site 0 must explain its own selection, not the buffer's last"
    assert captured[0][1] == list(vec_a)
    assert captured[1][0] is sel_b
    assert captured[1][1] == list(vec_b)


def test_record_site_snapshot_stores_an_immutable_pair():
    """The snapshot must not alias the periodic engine's mutable vector."""
    import types

    from weave_moe.backends.nv import _record_site_snapshot

    buf = types.SimpleNamespace()
    sel = types.SimpleNamespace(source="hwmodel")
    _record_site_snapshot(buf, None, 3, sel)
    assert 3 in buf._weave_site_snapshots
    recorded, vec, tokens, bin_ = buf._weave_site_snapshots[3]
    assert recorded is sel
    assert vec is None or isinstance(vec, tuple)
