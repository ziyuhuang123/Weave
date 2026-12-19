"""Bit-exact host-only parity for the Scheme B AMD (CDNA3 EP8) packed selector.

The ROCm package installs an ``_C`` stub, so ``sb_amd.has_cpp_hw_selector()`` is False
there and an extension-only test would never exercise C++.  Like
``test_costmodel_cpp_host_parity.py``, this test compiles a small CPU driver that
textually includes the production ``routing_sb_amd.hpp`` core.  No Torch, CUDA, ROCm
or GPU API is part of the driver.

Two contracts are locked:
  1. ``pack_hw_table`` -> ``_select_hw_rows_py`` agrees with the C++ core on the
     selected index, the predicted microseconds and the margin, compared by their
     IEEE-754 binary64 bytes (never a tolerance);
  2. the packed path agrees with the pure-Python reference ``predict_rank_us``
     (max over ranks) bit-for-bit, so the V5 physics upgrade cannot drift the
     packed layout away from the reference arithmetic.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Sequence, Tuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weave_moe.mega import costmodel as cm              # noqa: E402
from weave_moe.mega import sb_amd as sb                 # noqa: E402
from weave_moe.mega.features import reduce_routing_vec  # noqa: E402

CORE = ROOT / "csrc" / "apis" / "routing_sb_amd.hpp"
HW_ID = "gfx942_amd_instinct_mi308x_80cu_ep8"
PREC = "fp8xfp8"
PROFILES = ROOT / "weave_moe" / "mega" / "profiles"
SHAPES = {
    "qwen3.8-2.4t": (512, 10, 8192, 2048),
    "qwen3.5-397b": (512, 10, 4096, 1024),
    "qwen3.5-122b": (256, 8, 3072, 1024),
    "qwen3.5-35b": (256, 8, 2048, 512),
    "minimax-m3": (128, 4, 6144, 3072),
    "dskv4-flash": (256, 6, 4096, 2048),
}
WORLD = 8

_DRIVER_SOURCE = r"""
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#define DG_HOST_ASSERT(cond) do { \
    if (!(cond)) \
        throw std::runtime_error(std::string("DG_HOST_ASSERT: ") + #cond); \
} while (false)

namespace deep_gemm::routing_features {
#include "routing_sb_amd.hpp"
}

static double parse_hexfloat(const std::string& text) {
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (end == text.c_str() or *end != '\0')
        throw std::runtime_error("invalid hexfloat: " + text);
    return value;
}

int main() {
    try {
        using namespace deep_gemm::routing_features;
        int world, n_bm, row_stride, num_variants, default_idx, default_block_m, ad_len;
        std::string guard_text;
        if (!(std::cin >> world >> n_bm >> row_stride >> num_variants
                       >> default_idx >> default_block_m >> ad_len >> guard_text))
            throw std::runtime_error("missing case header");

        std::vector<int64_t> rows(static_cast<size_t>(world) * row_stride);
        for (auto& value : rows)
            if (!(std::cin >> value))
                throw std::runtime_error("truncated feature rows");

        std::vector<double> params(static_cast<size_t>(num_variants) * kSbCoeffStride);
        for (auto& value : params) {
            std::string text;
            if (!(std::cin >> text))
                throw std::runtime_error("truncated parameter table");
            value = parse_hexfloat(text);
        }

        std::vector<int32_t> meta(static_cast<size_t>(num_variants) * kSbMetaStride);
        for (auto& value : meta)
            if (!(std::cin >> value))
                throw std::runtime_error("truncated metadata table");

        std::vector<double> adtab(static_cast<size_t>(ad_len));
        for (auto& value : adtab) {
            std::string text;
            if (!(std::cin >> text))
                throw std::runtime_error("truncated adaptive LUT");
            value = parse_hexfloat(text);
        }

        const auto result = select_sb_amd_core(
            rows.data(), world, row_stride, n_bm, params.data(), meta.data(),
            adtab.data(), num_variants, default_idx, default_block_m,
            parse_hexfloat(guard_text));
        std::cout << std::get<0>(result) << " "
                  << std::hexfloat << std::setprecision(13)
                  << std::get<1>(result) << " " << std::get<2>(result) << "\n";
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << "\n";
        return 2;
    }
}
"""


def _cpu_env() -> dict:
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
    return env


@pytest.fixture(scope="session")
def host_selector(tmp_path_factory: pytest.TempPathFactory) -> Path:
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        if sys.platform == "win32":
            pytest.skip("no POSIX C++ compiler (c++/g++/clang++) in Windows PATH")
        pytest.fail("c++ is required for sb_amd C++ host parity; skipping would hide a broken port")
    build = tmp_path_factory.mktemp("sb_amd_cpp_host_parity")
    source = build / "driver.cpp"
    executable = build / "driver"
    source.write_text(_DRIVER_SOURCE, encoding="utf-8")
    cmd = [compiler, "-std=c++17", "-ffp-contract=off", f"-I{CORE.parent}",
           str(source), "-o", str(executable)]
    built = subprocess.run(cmd, capture_output=True, text=True, timeout=180, env=_cpu_env())
    if built.returncode != 0:
        pytest.fail("failed to compile the production routing_sb_amd.hpp host driver\n"
                    f"command: {cmd!r}\nstdout:\n{built.stdout}\nstderr:\n{built.stderr}")
    return executable


def _hp_hw():
    doc = json.loads((PROFILES / f"hwmodel__{HW_ID}__{PREC}.json").read_text(encoding="utf-8"))
    return sb.HwParams.from_dict(doc), cm.find_hw_profile(HW_ID), doc


def _routing_vec(kind: str, seed: int, E: int, K: int, world: int) -> list:
    rng = random.Random(seed)
    epr = E // world
    hist = [0] * E
    if kind == "empty":
        pass
    elif kind == "hot":
        for rank in range(world):
            hot = rank * epr + (rank * 7 + 3) % epr
            hist[hot] = 4096 + 131 * rank
            hist[rank * epr + (hot - rank * epr + 1) % epr] = 3 + rank
    elif kind == "single":
        stride = max(1, epr // 8)
        for rank in range(world):
            for local in range(0, epr, stride):
                hist[rank * epr + local] = 1
    elif kind == "uniform":
        for t in range(4096):
            for j in range(K):
                hist[(t * K + j) % E] += 1
    elif kind == "random":
        choices = (0, 0, 0, 1, 1, 2, 3, 5, 8, 16, 31, 64, 127, 255)
        hist = [rng.choice(choices) for _ in range(E)]
    else:
        raise AssertionError(kind)
    totals = [sum(hist[j * epr:(j + 1) * epr]) for j in range(world)]
    grand = sum(totals)
    r_in = [grand - totals[j] for j in range(world)]
    u_in = [min(r, (r + K - 1) // K + (j % 3)) for j, r in enumerate(r_in)]
    return hist + r_in + u_in


def _bits(x: float) -> bytes:
    return struct.pack(">d", float(x))


def _case_input(table: sb.HwTable, rows: Sequence[Sequence[int]],
                default_block_m: int, guard: float) -> str:
    assert len(table.params_buf) == table.num_variants * sb.HW_COEFF_STRIDE
    assert len(table.meta_buf) == table.num_variants * sb.HW_META_STRIDE
    flat = [int(v) for r in rows for v in r]
    return "\n".join((
        f"{len(rows)} {len(table.bms)} {len(rows[0])} {table.num_variants} "
        f"{table.default_idx} {default_block_m} {len(table.adtab_buf)} {float(guard).hex()}",
        " ".join(map(str, flat)),
        " ".join(float(v).hex() for v in table.params_buf),
        " ".join(str(int(v)) for v in table.meta_buf),
        " ".join(float(v).hex() for v in table.adtab_buf),
        "",
    ))


def _run_cpp(executable: Path, table: sb.HwTable, rows: Sequence[Sequence[int]],
             default_block_m: int, guard: float, context: str) -> Tuple[int, float, float]:
    run = subprocess.run([str(executable)], input=_case_input(table, rows, default_block_m, guard),
                         capture_output=True, text=True, timeout=60, env=_cpu_env())
    assert run.returncode == 0, f"{context}: host C++ driver failed: {run.stderr}"
    fields = run.stdout.strip().split()
    assert len(fields) == 3, f"{context}: malformed C++ result {run.stdout!r}"
    return int(fields[0]), float.fromhex(fields[1]), float.fromhex(fields[2])


def _reference_us(table: sb.HwTable, rows: Sequence[Sequence[int]],
                  hp, hw, variants, dims) -> float:
    """Worst-rank prediction from the pure-Python reference, per variant."""
    n_bm = len(table.bms)
    mean_rows = sum(float(r[1]) for r in rows) / max(1, len(rows))
    best = float("inf")
    for v in variants:
        worst = 0.0
        for r in rows:
            f = dict(experts=int(r[0]), rows=int(r[1]), mean_rows=mean_rows,
                     k_tiles={bm: int(r[2 + i]) for i, bm in enumerate(table.bms)},
                     r_in=int(r[2 + n_bm]), u_in=int(r[3 + n_bm]),
                     hot_rows=int(r[4 + n_bm]), flat_rows=int(r[5 + n_bm]),
                     plan_pad=int(r[6 + n_bm]), plan_tiles=int(r[7 + n_bm]),
                     tiers=[int(r[8 + n_bm + t]) for t in range(5)],
                     firsts=[int(r[13 + n_bm + t]) for t in range(5)])
            worst = max(worst, sb.predict_rank_us(v, f, dims, hp, hw))
        best = min(best, worst)
    return best


def test_sb_amd_cpp_python_bit_parity(host_selector: Path) -> None:
    hp, hw, doc = _hp_hw()
    variants = sb.variants_from_doc(doc)
    assert variants, "AMD deploy doc carries no variants"
    cases = 0
    worst_diff = 0.0
    for name, (E, K, H, I) in SHAPES.items():
        dims = dict(E=E, K=K, H=H, I=I, ep=WORLD, mma_type=PREC, kernel_base="v1")
        legal = sb.filter_legal_variants(variants, dims, hp.family)
        table = sb.pack_hw_table(hp, hw, legal, dims)
        for route_id, kind in enumerate(("empty", "random", "hot", "single", "uniform")):
            vec = _routing_vec(kind, 20261208 + 1009 * route_id, E, K, WORLD)
            rows = reduce_routing_vec(vec, E, WORLD, table.bms)
            assert len(rows) == WORLD
            for default_bm, guard in ((-1, 0.0), (64, 0.0), (16, 0.01), (64, 0.02), (-1, 0.20)):
                context = f"{name} routing={kind} default_bm={default_bm} guard={guard}"
                py = sb._select_hw_rows_py(table, rows, default_bm, guard)
                cpp = _run_cpp(host_selector, table, rows, default_bm, guard, context)
                assert py[0] == cpp[0], (context, "idx", py, cpp)
                assert _bits(py[1]) == _bits(cpp[1]), (context, "us", py[1].hex(), cpp[1].hex())
                assert _bits(py[2]) == _bits(cpp[2]), (context, "margin", py[2], cpp[2])
                worst_diff = max(worst_diff, abs(py[1] - cpp[1]))
                cases += 1
    assert cases == len(SHAPES) * 5 * 5
    assert worst_diff == 0.0, worst_diff


def test_sb_amd_packed_matches_python_reference() -> None:
    """0.0-bit parity between predict_rank_us and pack_hw_table -> _select_hw_rows_py."""
    hp, hw, doc = _hp_hw()
    variants = sb.variants_from_doc(doc)
    worst_diff = 0.0
    checks = 0
    for name, (E, K, H, I) in SHAPES.items():
        dims = dict(E=E, K=K, H=H, I=I, ep=WORLD, mma_type=PREC, kernel_base="v1")
        legal = sb.filter_legal_variants(variants, dims, hp.family)
        table = sb.pack_hw_table(hp, hw, legal, dims)
        for route_id, kind in enumerate(("empty", "random", "hot", "single", "uniform")):
            vec = _routing_vec(kind, 7717 + 31 * route_id, E, K, WORLD)
            rows = reduce_routing_vec(vec, E, WORLD, table.bms)
            idx, us, _ = sb._select_hw_rows_py(table, rows, -1, 0.0)
            ref = _reference_us(table, rows, hp, hw, legal, dims)
            assert _bits(us) == _bits(ref), (name, kind, us.hex(), ref.hex())
            worst_diff = max(worst_diff, abs(us - ref))
            checks += 1
    assert checks == len(SHAPES) * 5
    assert worst_diff == 0.0, worst_diff


def test_sb_amd_eight_zero_removes_compute_ctas() -> None:
    """V1864_GEMM_CTAS: only 8-0 hands CTAs to communication."""
    hp, hw, _ = _hp_hw()
    dims = dict(E=256, K=8, H=2048, I=512, ep=WORLD, mma_type=PREC)
    for split, expect in (("auto", 80.0), ("0-8", 80.0), ("4-4", 80.0), ("8-0", 64.0)):
        v = cm.Variant(split, {"WEAVE_CU_WAVE_SPLIT": split}, 64, 64, adaptive_plan=True)
        c = sb._variant_constants(v, dims, hp, hw)
        assert c["C"] == expect, (split, c["C"])
    v = cm.Variant("8-0+d32", {"WEAVE_CU_WAVE_SPLIT": "8-0",
                               "WEAVE_DISPATCH_ACTIVE_SMS": "32"}, 64, 64, adaptive_plan=True)
    assert sb._variant_constants(v, dims, hp, hw)["C"] == 48.0
    assert sb._gemm_cfg_key(v) == "auto+w8-0"


def test_sb_amd_scatter_uses_scatter_active_sms() -> None:
    """b_out must be sampled at WEAVE_SCATTER_ACTIVE_SMS, not the dispatch CTA count."""
    hp, hw, _ = _hp_hw()
    dims = dict(E=256, K=8, H=2048, I=512, ep=WORLD, mma_type=PREC)
    v = cm.Variant("d16+s64", {"WEAVE_ADAPT_BM": "0", "WEAVE_DISPATCH_ACTIVE_SMS": "16",
                               "WEAVE_SCATTER_ACTIVE_SMS": "64"}, 64)
    c = sb._variant_constants(v, dims, hp, hw)
    assert c["d_sms"] == 16 and c["s_sms"] == 64
    assert c["b_out"] == hw.b_out(64, 4) * hp.out_eff(4) * hp.cu_out_for(c["split"])


def test_sb_amd_remote_only_communication() -> None:
    """u_in drives the ingress head/pull, r_in drives the egress scatter."""
    hp, hw, _ = _hp_hw()
    dims = dict(E=256, K=8, H=2048, I=512, ep=WORLD, mma_type=PREC)
    v = cm.Variant("auto", {}, 64, 64, adaptive_plan=True)
    base = dict(experts=32, rows=1350, k_tiles={64: 22}, hot_rows=189,
                plan_pad=1648, plan_tiles=38, tiers=[0, 0, 0, 0, 38], firsts=[0, 0, 0, 0, 32])
    local = dict(base, r_in=0, u_in=0)
    remote = dict(base, r_in=1182, u_in=894)
    t_local = sb.predict_rank_us(v, local, dims, hp, hw)
    t_remote = sb.predict_rank_us(v, remote, dims, hp, hw)
    assert t_remote > t_local
    # With no remote tokens the head must not charge rows*psi.
    c = sb._variant_constants(v, dims, hp, hw)
    terms = sb.predict_rank_terms(v, local, dims, hp, hw)
    assert terms["T_scat"] == 0.0 and terms["T_pull"] == 0.0
    assert terms["T_head"] == c["t0"]
    # r_in alone (no unique ingress) still costs egress scatter.
    only_out = sb.predict_rank_us(v, dict(base, r_in=1182, u_in=0), dims, hp, hw)
    assert only_out > t_local


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
