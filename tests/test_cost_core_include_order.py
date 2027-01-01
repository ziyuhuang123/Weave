"""Production include-order gate for the vendor-neutral cost core (P0-06).

``csrc/common/routing_cost_core.hpp`` is included both standalone (golden harness, AMD
host binding) and after ``csrc/nv/utils/exception.hpp`` inside ``_C``.  Two failure modes
are invisible to a GPU-free build:

* an unqualified ``throw DGException(...)`` that only resolves because of include order;
* a ``#ifndef DG_HOST_ASSERT`` fallback that ``std::abort()``s.  Because exception.hpp
  *also* guards its definition with ``#ifndef``, whichever header comes first wins for
  the whole translation unit -- so the fallback silently converted every later host
  assertion in ``_C`` into a process abort.

This compiles the exact production headers with a real ``g++ -std=c++20 -fsyntax-only``
in BOTH orders, and executes the core to prove invalid input raises a catchable error.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HOST_STUBS = REPO / "tests" / "fixtures" / "weave_surface_host"
EXCEPTION = "csrc/nv/utils/exception.hpp"
CORE = "csrc/common/routing_cost_core.hpp"


def _cxx():
    for name in ("g++", "clang++", "c++"):
        p = shutil.which(name)
        if p:
            return p
    return None


def _flags(tmp: Path):
    return ["-O2", "-std=c++20", "-Wall", "-Wno-unused-variable",
            "-I", str(REPO), "-I", str(REPO / "csrc" / "nv"),
            "-I", str(REPO / "weave_moe" / "include" / "nv"),
            "-I", str(HOST_STUBS), "-I", str(tmp)]


class ProductionIncludeOrder(unittest.TestCase):
    def setUp(self):
        self.cxx = _cxx()
        if self.cxx is None:
            self.skipTest("no host C++ compiler")

    def _compile(self, tmp: Path, source: str, name: str, extra=()):
        src = tmp / name
        src.write_text(source, encoding="utf-8")
        cmd = [self.cxx, *_flags(tmp), *extra, str(src)]
        proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0,
                         f"{' '.join(cmd)}\n{proc.stdout}\n{proc.stderr}")
        return proc

    def test_hardware_lut_uses_nearest_even_in_all_host_rounding_modes(self):
        program = r'''
#include <cfenv>
#include <cstdio>
#include "csrc/common/routing_cost_core.hpp"

int main() {
    double p[kHwCoeffStride] = {};
    int32_t m[kHwMetaStride] = {0, 0, kHwFlagAdaptive, 0, 16, 1, 1, 4, kHwAdLutLen, 16};
    int32_t bms[1] = {16};
    double lut[kHwAdLutLen * kHwTileLutLen] = {};
    for (int i = 0; i < kHwAdLutLen * kHwTileLutLen; ++i) lut[i] = i + 1;
    // Two tiles, four work items, four SMs. T_hot is the selected entry.
    for (int mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
        if (std::fesetround(mode) != 0) return 1;
        for (int pad = 32; pad <= 512; ++pad) {
            for (int rows = 1; rows <= pad; ++rows) {
                int64_t r[9] = {1, rows, 2, 0, 0, 0, 0, pad, 2};
                const auto round_half = [](int n) { return n / 2 + (n % 4 == 3); };
                const int slot = round_half(pad) - kHwAdLutLo;
                const int expected = slot * kHwTileLutLen + std::max(1, round_half(rows));
                const auto got = weave_eval_hw_row_terms(p, m, lut, bms, 1, r, nullptr, 0);
                if (got.T_hot != expected) {
                    std::printf("mode=%d pad=%d rows=%d expected=%d got=%g\n",
                                mode, pad, rows, expected, got.T_hot);
                    return 2;
                }
            }
        }
    }
}
'''
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            exe = tmp / "rounding"
            self._compile(tmp, program, "rounding.cpp", ("-frounding-math", "-o", str(exe)))
            proc = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_exception_before_core_syntax_only(self):
        """The exact production sequence: exception.hpp BEFORE routing_cost_core.hpp."""
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            self._compile(tmp,
                          f'#include "{EXCEPTION}"\n#include "{CORE}"\nint main() {{ return 0; }}\n',
                          "exception_first.cpp", ("-fsyntax-only",))

    def test_core_before_exception_syntax_only(self):
        """Standalone-first order must not poison the rest of the translation unit."""
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            self._compile(tmp,
                          f'#include "{CORE}"\n#include "{EXCEPTION}"\nint main() {{ return 0; }}\n',
                          "core_first.cpp", ("-fsyntax-only",))

    def test_core_never_defines_a_dg_host_assert_fallback(self):
        text = (REPO / CORE).read_text(encoding="utf-8")
        self.assertNotIn("define DG_HOST_ASSERT", text)
        self.assertNotIn("std::abort", text)
        self.assertIn("define WEAVE_COST_ASSERT", text)
        self.assertIn("std::runtime_error", text)

    def test_exception_throws_are_fully_qualified(self):
        text = (REPO / EXCEPTION).read_text(encoding="utf-8")
        self.assertNotIn("throw DGException(", text)
        self.assertIn("throw ::deep_gemm::DGException(", text)

    def test_invalid_production_input_throws_instead_of_aborting(self):
        """num_variants == 0 must raise a catchable error, not kill the process."""
        program = r'''
#include "csrc/common/routing_cost_core.hpp"
#include <cstdio>
#include <stdexcept>
int main() {
    std::int64_t rows[32] = {0};
    double params[64] = {0.0};
    std::int32_t meta[32] = {0};
    double adtab[8] = {0.0};
    std::int32_t bms[2] = {32, 64};
    int caught = 0;
    try {
        select_hwmodel_core(rows, 1, 16, 2, params, meta, adtab, bms,
                                        /*num_variants=*/0, -1, 0, 0.0);
    } catch (const std::runtime_error&) { ++caught; }
    try {
        select_sb_amd_core(rows, 1, 16, 2, params, meta, adtab,
                                       /*num_variants=*/0, -1, 0, 0.0);
    } catch (const std::runtime_error&) { ++caught; }
    std::printf("caught=%d\n", caught);
    return caught == 2 ? 0 : 1;
}
'''
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            self._compile(tmp, program, "throws.cpp", ("-o", str(tmp / "throws")))
            proc = subprocess.run([str(tmp / "throws")], capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("caught=2", proc.stdout)

    def test_pow2_div_and_eval_lut_cache_bitwise_parity(self):
        """Power-of-two shift/mask and evaluation-local LUT scan cache must stay
        bitwise-identical to uncached integer division across boundaries,
        non-power-of-two tiles, shuffled variants, and cache-capacity overflow."""
        program = r'''
#include "csrc/common/routing_cost_core.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static bool eq_bits(double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

int main() {
    // 1. Power-of-two integer identity across boundaries and non-pow2 fallback.
    const int bms[] = {1, 16, 32, 64, 80, 96, 128, 192, 240, 256};
    const int64_t ms[] = {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 79, 80, 95, 96,
                          127, 128, 191, 192, 239, 240, 255, 256, 257, 100000};
    for (int b : bms) {
        const bool p2 = weave_is_pow2(b);
        const unsigned sh = p2 ? weave_ctz_u32(static_cast<uint32_t>(b)) : 0u;
        const uint64_t mk = p2 ? (static_cast<uint64_t>(b) - 1ull) : 0ull;
        for (int64_t m : ms) {
            if (m <= 0) continue;
            const uint64_t um = static_cast<uint64_t>(m);
            const int64_t q = p2 ? static_cast<int64_t>(um >> sh) : (m / b);
            const int64_t r = p2 ? static_cast<int64_t>(um & mk) : (m - q * b);
            const int64_t c = p2 ? static_cast<int64_t>((um >> sh) + ((um & mk) != 0ull ? 1ull : 0ull))
                                 : ((m + b - 1) / b);
            if (q != m / b || r != m % b || c != (m + b - 1) / b) {
                std::printf("div mismatch b=%d m=%lld\n", b, (long long)m);
                return 1;
            }
        }
    }
    if (weave_is_pow2(0) || weave_is_pow2(-16) || weave_is_pow2(96)) return 2;

    // 2. Cached vs uncached weave_eval_hw_row_terms across >32 templates (overflow) + repeats.
    const int n_bm = 4;
    const int32_t bm_lad[4] = {16, 32, 64, 96};
    const int row_stride = 18 + n_bm;
    std::vector<int64_t> rows(4 * row_stride, 0);
    std::vector<int64_t> hists(4 * 8, 0);
    for (int j = 0; j < 4; ++j) {
        int64_t* r = rows.data() + j * row_stride;
        r[0] = 6; r[1] = 200 + 37 * j;
        r[2] = 16; r[3] = 10; r[4] = 6; r[5] = 4;
        r[2 + n_bm] = 120 + 10 * j;
        r[3 + n_bm] = 90 + 7 * j;
        r[4 + n_bm] = 75;
        for (int e = 0; e < 8; ++e) hists[j * 8 + e] = (e == 0) ? 0 : (13 * (e + j) + 5);
    }
    std::vector<double> adtab(80 * kHwTileLutLen, 0.0);
    for (size_t i = 0; i < adtab.size(); ++i) adtab[i] = 0.25 + 0.013 * static_cast<double>(i % 257);

    WeaveEvalLutCache cache{};
    double p[kHwCoeffStride] = {0.0};
    p[1] = 0.1; p[2] = 1.2; p[3] = 0.2; p[4] = 5e7; p[5] = 0.01; p[6] = 1.0;
    p[8] = 0.02; p[9] = 0.03; p[10] = 0.02; p[11] = 40.0; p[13] = 0.1;
    p[14] = 0.01; p[19] = 1e6; p[20] = 8.0; p[21] = 0.15; p[22] = 16.0; p[23] = 0.3;

    // 40 templates (> kMaxEntries=32) followed by repeated lookups in reversed order.
    for (int pass = 0; pass < 2; ++pass) {
        for (int t = 0; t < 40; ++t) {
            const int idx = (pass == 0) ? t : (39 - t);
            const bool split = (idx % 3 == 0);
            const bool uni = (idx % 3 != 2);
            int32_t m[kHwMetaStride] = {0};
            m[0] = idx % 4;
            m[1] = (idx + 1) % 4;
            m[2] = kHwFlagPerExpert | (split ? kHwFlagSplit : 0)
                   | (uni ? kHwFlagUnifiedTile : 0) | kHwFlagSymEpiOverlap;
            m[3] = (idx % 36) * kHwTileLutLen;
            m[4] = bm_lad[idx % 4];
            m[5] = 4 + (idx % 2);
            m[6] = 8 + (idx % 3);
            m[7] = 78;
            m[9] = bm_lad[(idx + 1) % 4];
            for (int j = 0; j < 4; ++j) {
                const auto ref = weave_eval_hw_row_terms(
                    p, m, adtab.data(), bm_lad, n_bm,
                    rows.data() + j * row_stride, hists.data() + j * 8, 8, nullptr, -1);
                const auto got = weave_eval_hw_row_terms(
                    p, m, adtab.data(), bm_lad, n_bm,
                    rows.data() + j * row_stride, hists.data() + j * 8, 8, &cache, j);
                if (!eq_bits(ref.T_hot, got.T_hot) || !eq_bits(ref.T_rank, got.T_rank)) {
                    std::printf("cache mismatch idx=%d j=%d\n", idx, j);
                    return 3;
                }
            }
        }
    }
    std::printf("parity_ok=1\n");
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            self._compile(tmp, program, "cache_parity.cpp", ("-o", str(tmp / "cache_parity")))
            proc = subprocess.run([str(tmp / "cache_parity")], capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("parity_ok=1", proc.stdout)



if __name__ == "__main__":
    unittest.main()
