"""Compile and bit-exact parity for the host region of ``routing_features.hpp``.

``test_routing_features_cuda.py`` skips on the ROCm stub package and
``test_costmodel_cpp_host_parity.py`` only compiles ``routing_cost_core.hpp``, so
the feature-extraction loops in ``routing_features.hpp`` (``PlanAccum`` and the
three per-rank reductions, including the kernel's cap64 plan switch) would
otherwise never be compiled or executed on this machine.

This test textually extracts the real host region — from ``struct PlanAccum`` up
to ``register_apis`` — out of the live header and compiles it with a minimal
``torch::Tensor`` / ``py::buffer`` stub preamble plus the real
``routing_cost_core.hpp``.  No GPU, CUDA, ROCm, or Torch library is involved.
The extracted text is the production source, not a copy: if the region stops
compiling or drifts from the Python reference, this test fails.

Parity contracts checked against the Python reference paths:
  * ``reduce_routing_vec`` rows (all ``8 + n_bm`` columns, int32 and int64 vecs),
    including ranks on both sides of the ``wsum < 2560`` cap64 switch;
  * ``select_variant_from_vec`` (idx exact, predicted_us / margin binary64),
    including the decode ``scale`` path, against ``_select_table_rows_py`` fed
    with the scaled Python rows.
"""
from __future__ import annotations

import os
import random
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weave_moe.mega import costmodel as cm          # noqa: E402
from weave_moe.mega import features as feat         # noqa: E402
from weave_moe.mega.features import reduce_routing_vec  # noqa: E402

HEADER = ROOT / "csrc" / "apis" / "routing_features.hpp"
CORE_DIR = HEADER.parent
PROFILE_GLOB = "op__gfx942_amd_instinct_mi308x_80cu_ep8__*.json"

_REGION_START = "struct BmLadder {"
_REGION_END = "static void register_apis"

_PREAMBLE = r"""
#include <algorithm>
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

// Minimal host stubs for the two API surface types the region touches.  Only
// the members actually used by the production code are provided.
namespace torch {
enum ScalarType { kInt32, kInt64 };
struct Tensor {
    ScalarType st = kInt64;
    std::vector<int32_t> v32;
    std::vector<int64_t> v64;
    int dim() const { return 1; }
    bool is_cpu() const { return true; }
    bool is_contiguous() const { return true; }
    int64_t numel() const {
        return st == kInt32 ? static_cast<int64_t>(v32.size())
                            : static_cast<int64_t>(v64.size());
    }
    ScalarType scalar_type() const { return st; }
    template <typename T> const T* data_ptr() const;
};
template <> inline const int32_t* Tensor::data_ptr<int32_t>() const { return v32.data(); }
template <> inline const int64_t* Tensor::data_ptr<int64_t>() const { return v64.data(); }
}  // namespace torch

namespace py {
using ssize_t = long long;
struct buffer_info {
    void* ptr = nullptr;
    ssize_t size = 0;
    int ndim = 0;
    ssize_t itemsize = 0;
    std::vector<ssize_t> strides;
};
struct buffer {
    buffer_info info;
    buffer_info request() const { return info; }
};
}  // namespace py

namespace deep_gemm::routing_features {
"""

_DRIVER_MAIN = r"""
}  // namespace deep_gemm::routing_features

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
        std::string mode;
        int num_experts, world, n_bm, dtype;
        if (!(std::cin >> mode >> num_experts >> world >> n_bm >> dtype))
            throw std::runtime_error("missing case header");
        std::vector<int> bms(static_cast<size_t>(n_bm));
        for (auto& bm : bms)
            if (!(std::cin >> bm))
                throw std::runtime_error("truncated bms");
        const int vec_len = num_experts + 2 * world;
        torch::Tensor vec;
        vec.st = dtype == 32 ? torch::kInt32 : torch::kInt64;
        for (int i = 0; i < vec_len; ++i) {
            int64_t value;
            if (!(std::cin >> value))
                throw std::runtime_error("truncated routing vector");
            if (dtype == 32) vec.v32.push_back(static_cast<int32_t>(value));
            else vec.v64.push_back(value);
        }

        if (mode == "reduce") {
            const auto rows = reduce_routing_vec(vec, num_experts, world, bms);
            for (const auto& row : rows) {
                for (size_t i = 0; i < row.size(); ++i)
                    std::cout << (i ? " " : "") << row[i];
                std::cout << "\n";
            }
            return 0;
        }
        if (mode != "select")
            throw std::runtime_error("unknown mode: " + mode);

        int num_variants, default_idx, default_block_m;
        std::string min_gain_text, scale_text;
        if (!(std::cin >> num_variants >> default_idx >> default_block_m
                       >> min_gain_text >> scale_text))
            throw std::runtime_error("missing select header");
        std::vector<double> params(static_cast<size_t>(num_variants) * kCoeffStride);
        for (auto& value : params) {
            std::string text;
            if (!(std::cin >> text))
                throw std::runtime_error("truncated parameter table");
            value = parse_hexfloat(text);
        }
        std::vector<int32_t> meta(static_cast<size_t>(num_variants) * kMetaStride);
        for (auto& value : meta)
            if (!(std::cin >> value))
                throw std::runtime_error("truncated metadata table");
        py::buffer pbuf, mbuf;
        pbuf.info = {params.data(), static_cast<py::ssize_t>(params.size()), 1,
                     static_cast<py::ssize_t>(sizeof(double)),
                     {static_cast<py::ssize_t>(sizeof(double))}};
        mbuf.info = {meta.data(), static_cast<py::ssize_t>(meta.size()), 1,
                     static_cast<py::ssize_t>(sizeof(int32_t)),
                     {static_cast<py::ssize_t>(sizeof(int32_t))}};
        const auto result = select_variant_from_vec(
            vec, num_experts, world, bms, pbuf, mbuf, num_variants,
            default_idx, default_block_m, parse_hexfloat(min_gain_text),
            parse_hexfloat(scale_text));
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
def host_region(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Compile the live host region with a mandatory host compiler (never skip)."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.fail("c++ is required for routing_features host-region parity")
    text = HEADER.read_text(encoding="utf-8")
    start = text.find(_REGION_START)
    end = text.find(_REGION_END)
    assert start != -1 and end != -1 and start < end, (
        "routing_features.hpp host-region markers moved; update this test's extraction")
    region = text[start:end]
    assert "select_hwmodel_from_vec" in region and "reduce_routing_vec" in region

    build = tmp_path_factory.mktemp("routing_features_host_region")
    source = build / "driver.cpp"
    executable = build / "driver"
    source.write_text(_PREAMBLE + region + _DRIVER_MAIN, encoding="utf-8")
    cmd = [compiler, "-std=c++17", "-ffp-contract=off", f"-I{CORE_DIR}",
           str(source), "-o", str(executable)]
    built = subprocess.run(cmd, capture_output=True, text=True, timeout=180, env=_cpu_env())
    if built.returncode != 0:
        pytest.fail(
            "failed to compile the live routing_features.hpp host region\n"
            f"command: {cmd!r}\nstdout:\n{built.stdout}\nstderr:\n{built.stderr}")
    return executable


def _make_vec(hist: Sequence[int], world: int, topk: int) -> list[int]:
    num_experts = len(hist)
    epr = num_experts // world
    rank_totals = [sum(hist[j * epr:(j + 1) * epr]) for j in range(world)]
    total = sum(rank_totals)
    r_in = [total - rank_totals[j] for j in range(world)]
    u_in = [min(r, (r + topk - 1) // topk + (j % 3)) for j, r in enumerate(r_in)]
    return list(hist) + r_in + u_in


def _random_hist(rng: random.Random, num_experts: int) -> list[int]:
    choices = (0, 0, 0, 1, 2, 3, 7, 16, 31, 64, 127, 255, 1024, 4096)
    return [rng.choice(choices) for _ in range(num_experts)]


def _boundary_hists(epr: int) -> list[list[int]]:
    """Per-rank histograms straddling the kernel's wsum < 2560 cap64 switch."""
    assert epr >= 32
    return [
        [0] * epr,                                   # empty rank
        [1] * epr,                                   # wsum = 16*epr
        [80] * 31 + [64] + [0] * (epr - 32),         # wsum = 2544 -> cap64
        [80] * 32 + [0] * (epr - 32),                # wsum = 2560 -> full greedy
        [80] * 31 + [96] + [0] * (epr - 32),         # wsum = 2576 -> full greedy
        [4096] + [0] * (epr - 1),                    # single hot expert
        [16] * epr,                                  # wsum = 16*epr, all q=1
        [64] * epr,                                  # all q=4 exact tiles
    ]


def _run_reduce(executable: Path, vec: Sequence[int], num_experts: int,
                world: int, bms: Sequence[int], dtype: int) -> list[list[int]]:
    payload = " ".join(map(str, ["reduce", num_experts, world, len(bms), dtype,
                                 *bms, *vec])) + "\n"
    run = subprocess.run([str(executable)], input=payload, capture_output=True,
                         text=True, timeout=30, env=_cpu_env())
    assert run.returncode == 0, f"host reduce failed: {run.stderr}"
    rows = [[int(x) for x in line.split()] for line in run.stdout.strip().splitlines()]
    assert len(rows) == world
    assert all(len(r) == 8 + len(bms) for r in rows)
    return rows


def test_host_region_reduce_matches_python_including_cap64(host_region: Path) -> None:
    rng = random.Random(20261208)
    cap64_seen = 0
    full_seen = 0
    cases = 0
    expected_cases = 0
    for num_experts, world in ((256, 8), (64, 8)):
        epr = num_experts // world
        hists = [_random_hist(rng, num_experts) for _ in range(60)]
        # Boundary patterns applied to rank 0 while other ranks stay random.
        if epr >= 32:
            for pattern in _boundary_hists(epr):
                h = _random_hist(rng, num_experts)
                h[:epr] = pattern
                hists.append(h)
        expected_cases += 2 * 2 * len(hists)
        for bms in ((64,), (16, 64, 128, 256)):
            for dtype in (32, 64):
                for h in hists:
                    vec = _make_vec(h, world, topk=8)
                    expected = reduce_routing_vec(vec, num_experts, world, tuple(bms))
                    got = _run_reduce(host_region, vec, num_experts, world, bms, dtype)
                    assert got == expected, (
                        f"reduce mismatch E={num_experts} bms={bms} dtype={dtype}\n"
                        f"C++={got}\nPython={expected}")
                    for j in range(world):
                        base = j * epr
                        wsum = sum(((m + 15) // 16) * 16 for m in h[base:base + epr] if m > 0)
                        if wsum < 2560:
                            cap64_seen += 1
                        else:
                            full_seen += 1
                    cases += 1
    assert cases == expected_cases
    assert cap64_seen > 0 and full_seen > 0, "both plan regimes must be exercised"


def _assert_binary64(hex_text: str, expected: float, context: str) -> None:
    actual_bits = struct.pack(">d", float.fromhex(hex_text))
    expected_bits = struct.pack(">d", float(expected))
    assert actual_bits == expected_bits, (
        f"{context}: C++={hex_text} ({actual_bits.hex()}), "
        f"Python={float(expected).hex()} ({expected_bits.hex()}")


def test_host_region_select_vec_matches_python_with_decode_scale(
        host_region: Path) -> None:
    profiles = sorted((ROOT / "weave_moe" / "mega" / "profiles").glob(PROFILE_GLOB))
    assert len(profiles) == 6, f"expected six bundled MI308X EP8 profiles, got {profiles}"
    rng = random.Random(90210)
    modes: Tuple[Tuple[Optional[int], Optional[float]], ...] = ((None, None), (64, 0.02))
    scales = (1.0, 0.5, 2.0)
    cases = 0
    cap64_selected = 0
    for profile_id, path in enumerate(profiles):
        profile = cm.load_op_profile(path)
        model = profile.model
        num_experts, world, topk = int(model["E"]), int(model["ep"]), int(model["K"])
        assert world == 8
        bms = tuple(profile.block_ms())
        table = cm.pack_coeff_table(profile, bms)
        epr = num_experts // world
        hists = [_random_hist(rng, num_experts) for _ in range(3)]
        hists.append([80] * 31 + [64] + [0] * (num_experts - 32))  # rank0 cap64
        for route_id, h in enumerate(hists):
            vec = _make_vec(h, world, topk)
            for scale in scales:
                scaled = [int(v * scale + 0.5) for v in vec]
                rows = reduce_routing_vec(scaled, num_experts, world, bms)
                wsum0 = sum(((m + 15) // 16) * 16 for m in scaled[:epr] if m > 0)
                for default_block_m, min_gain in modes:
                    dbm = int(default_block_m) if default_block_m is not None else -1
                    mg = float(min_gain) if min_gain is not None else -1.0
                    payload = "\n".join((
                        f"select {num_experts} {world} {len(bms)} 64",
                        " ".join(map(str, bms)),
                        " ".join(map(str, vec)),
                        f"{table.num_variants} {table.default_idx} {dbm} {mg.hex()} {scale.hex()}",
                        " ".join(float(v).hex() for v in table.params_buf),
                        " ".join(str(int(v)) for v in table.meta_buf),
                        "",
                    ))
                    run = subprocess.run([str(host_region)], input=payload,
                                         capture_output=True, text=True, timeout=30,
                                         env=_cpu_env())
                    assert run.returncode == 0, f"host select failed: {run.stderr}"
                    fields = run.stdout.strip().split()
                    assert len(fields) == 3, f"malformed select result {run.stdout!r}"
                    expected = cm._select_table_rows_py(
                        table, rows, default_block_m=default_block_m, min_gain=min_gain)
                    context = (f"{path.name} route={route_id} scale={scale} "
                               f"dbm={default_block_m} mg={min_gain}")
                    assert int(fields[0]) == expected[0], (
                        f"{context}: C++ idx={fields[0]}, Python idx={expected[0]}")
                    _assert_binary64(fields[1], expected[1], f"{context} predicted_us")
                    _assert_binary64(fields[2], expected[2], f"{context} margin")
                    if wsum0 < 2560:
                        cap64_selected += 1
                    cases += 1
    assert cases == 6 * 4 * len(scales) * len(modes)
    assert cap64_selected > 0, "cap64 regime was never selected through"
