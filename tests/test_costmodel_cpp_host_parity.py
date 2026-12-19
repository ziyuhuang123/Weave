"""Bit-exact host-only parity for the production compact C++ cost selector.

The ROCm package deliberately installs an ``_C`` stub, so an extension-only test
would never exercise C++ there.  This test instead compiles a small CPU driver
which textually includes the exact ``routing_cost_core.hpp`` fragment used by
``routing_features.hpp``.  No Torch, CUDA, ROCm, or GPU API is part of the driver.

Python supplies rows from ``features.reduce_routing_vec`` and buffers from
``costmodel.pack_coeff_table``.  Doubles cross the process boundary as
``float.hex`` / C99 hexfloat strings; returned predictions and margins are
compared by their IEEE-754 binary64 bytes, not by a tolerance.
"""
from __future__ import annotations

import os
import random
import shutil
import struct
import subprocess
import sys
import types
from pathlib import Path
from typing import Optional, Sequence, Tuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import weave_moe                                  # noqa: E402
from weave_moe.mega import costmodel as cm          # noqa: E402
from weave_moe.mega import explain as ex            # noqa: E402
from weave_moe.mega.features import reduce_routing_vec  # noqa: E402

CORE = ROOT / "csrc" / "apis" / "routing_cost_core.hpp"
PROFILE_GLOB = "op__gfx942_amd_instinct_mi308x_80cu_ep8__*.json"

_DRIVER_SOURCE = r"""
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

namespace deep_gemm::routing_features {
#include "routing_cost_core.hpp"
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
        int world, n_bm, row_stride, num_variants, default_idx, default_block_m;
        std::string min_gain_text;
        if (!(std::cin >> world >> n_bm >> row_stride >> num_variants
                       >> default_idx >> default_block_m >> min_gain_text))
            throw std::runtime_error("missing case header");

        std::vector<int64_t> rows(static_cast<size_t>(world) * row_stride);
        for (auto& value : rows)
            if (!(std::cin >> value))
                throw std::runtime_error("truncated feature rows");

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

        const auto result = select_variant_core(
            rows.data(), world, row_stride, n_bm, params.data(), meta.data(),
            num_variants, default_idx, default_block_m, parse_hexfloat(min_gain_text));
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
    # The driver has no accelerator includes or libraries; these also make the
    # intended no-device contract explicit for any surrounding test harness.
    env.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
    return env


@pytest.fixture(scope="session")
def host_selector(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the real core with a mandatory host compiler (never skip)."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.fail("c++ is required for C++ host parity; skipping would hide a broken selector")
    build = tmp_path_factory.mktemp("costmodel_cpp_host_parity")
    source = build / "driver.cpp"
    executable = build / "driver"
    source.write_text(_DRIVER_SOURCE, encoding="utf-8")
    cmd = [compiler, "-std=c++17", "-ffp-contract=off", f"-I{CORE.parent}",
           str(source), "-o", str(executable)]
    built = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=_cpu_env())
    if built.returncode != 0:
        pytest.fail(
            "failed to compile the production routing_cost_core.hpp host driver\n"
            f"command: {cmd!r}\nstdout:\n{built.stdout}\nstderr:\n{built.stderr}")
    return executable


def _routing_vec(kind: str, seed: int, num_experts: int, world: int, topk: int) -> list[int]:
    """Create an all-reduced routing vector without constructing a Torch tensor."""
    rng = random.Random(seed)
    epr = num_experts // world
    hist = [0] * num_experts
    if kind == "empty":
        pass
    elif kind == "hot":
        for rank in range(world):
            hot = rank * epr + (rank * 7 + 3) % epr
            hist[hot] = 4096 + 131 * rank
            hist[rank * epr + (hot - rank * epr + 1) % epr] = 3 + rank
    elif kind == "single":
        # One row per active expert triggers the tall-tile exclusion branch.
        stride = max(1, epr // 8)
        for rank in range(world):
            for local in range(0, epr, stride):
                hist[rank * epr + local] = 1
    elif kind == "random":
        choices = (0, 0, 0, 1, 1, 2, 3, 5, 8, 16, 31, 64, 127, 255)
        hist = [rng.choice(choices) for _ in range(num_experts)]
    else:
        raise AssertionError(kind)

    rank_totals = [sum(hist[j * epr:(j + 1) * epr]) for j in range(world)]
    total = sum(rank_totals)
    r_in = [total - rank_totals[j] for j in range(world)]
    # Unique incoming rows cannot exceed incoming slots; vary the duplication
    # ratio while retaining deterministic, plausible communication features.
    u_in = [min(r, (r + topk - 1) // topk + (j % 3)) for j, r in enumerate(r_in)]
    return hist + r_in + u_in


def _case_input(table: cm.CoeffTable, rows: Sequence[Sequence[int]],
                default_block_m: Optional[int], min_gain: Optional[float]) -> str:
    assert rows and all(len(r) == len(rows[0]) for r in rows)
    assert len(table.params_buf) == table.num_variants * cm.COEFF_STRIDE
    assert len(table.meta_buf) == table.num_variants * cm.META_STRIDE
    def_bm = int(default_block_m) if default_block_m is not None else -1
    mg = float(min_gain) if min_gain is not None else -1.0
    flat_rows = [int(value) for row in rows for value in row]
    return "\n".join((
        f"{len(rows)} {len(table.bms)} {len(rows[0])} {table.num_variants} "
        f"{table.default_idx} {def_bm} {mg.hex()}",
        " ".join(map(str, flat_rows)),
        " ".join(float(value).hex() for value in table.params_buf),
        " ".join(str(int(value)) for value in table.meta_buf),
        "",
    ))


def _assert_binary64(hex_text: str, expected: float, context: str) -> None:
    """Compare C++ hexfloat to Python float by exact big-endian binary64 bits."""
    actual = float.fromhex(hex_text)
    actual_bits = struct.pack(">d", actual)
    expected_bits = struct.pack(">d", float(expected))
    assert actual_bits == expected_bits, (
        f"{context}: C++={hex_text} ({actual_bits.hex()}), "
        f"Python={float(expected).hex()} ({expected_bits.hex()})")


def _run_cpp(executable: Path, table: cm.CoeffTable, rows: Sequence[Sequence[int]],
             default_block_m: Optional[int], min_gain: Optional[float],
             context: str) -> Tuple[int, float, float]:
    payload = _case_input(table, rows, default_block_m, min_gain)
    run = subprocess.run([str(executable)], input=payload, capture_output=True, text=True,
                         timeout=30, env=_cpu_env())
    assert run.returncode == 0, f"{context}: host C++ driver failed: {run.stderr}"
    fields = run.stdout.strip().split()
    assert len(fields) == 3, f"{context}: malformed C++ result {run.stdout!r}"
    expected = cm._select_table_rows_py(
        table, rows, default_block_m=default_block_m, min_gain=min_gain)
    idx = int(fields[0])
    assert idx == expected[0], f"{context}: C++ idx={idx}, Python idx={expected[0]}"
    _assert_binary64(fields[1], expected[1], f"{context} predicted_us")
    _assert_binary64(fields[2], expected[2], f"{context} margin")
    return idx, float.fromhex(fields[1]), float.fromhex(fields[2])


def test_mi308x_ep8_cpp_python_explain_bitwise_parity(
        host_selector: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Match the ROCm package state explicitly: Python must not silently supply a
    # native selector, while this test still executes the real C++ core itself.
    stub = types.ModuleType("weave_moe._C")
    stub._weave_rocm_stub = True
    monkeypatch.setattr(weave_moe, "_C", stub)
    monkeypatch.setattr(cm, "_CPP_SELECT_ROWS", None)
    monkeypatch.setattr(cm, "_CPP_SELECT_VEC", None)
    assert cm._resolve_cpp_selectors() == (None, None)

    profiles = sorted((ROOT / "weave_moe" / "mega" / "profiles").glob(PROFILE_GLOB))
    assert len(profiles) == 6, f"expected all six bundled MI308X EP8 profiles, got {profiles}"
    assert CORE.is_file()

    # (dynamic compiled BLOCK_M, explicit minimum gain).  None means the normal
    # fitted-error guard.  The large gain deliberately makes the dynamic-BM
    # regret guard active when its reference differs from the cost minimum.
    modes = ((None, None), (16, None), (64, None), (64, 0.02), (16, 0.20), (64, 0.0))
    decisions = set()
    cases = 0
    for profile_id, path in enumerate(profiles):
        profile = cm.load_op_profile(path)
        model = profile.model
        num_experts, world, topk = int(model["E"]), int(model["ep"]), int(model["K"])
        assert world == 8
        table = cm.pack_coeff_table(profile, profile.block_ms())
        for route_id, kind in enumerate(("empty", "random", "random", "hot", "single")):
            vec = _routing_vec(kind, 20261208 + 1009 * profile_id + route_id,
                               num_experts, world, topk)
            rows = reduce_routing_vec(vec, num_experts, world, table.bms)
            assert len(rows) == world
            for default_block_m, min_gain in modes:
                context = (f"{path.name} routing={kind}[{route_id}] "
                           f"default_block_m={default_block_m} min_gain={min_gain}")
                cpp_idx, cpp_us, _cpp_margin = _run_cpp(
                    host_selector, table, rows, default_block_m, min_gain, context)
                explanation = ex.explain_selection(
                    profile, rows=rows, default_block_m=default_block_m, min_gain=min_gain)
                assert explanation.selected_id == cpp_idx, (
                    f"{context}: explain idx={explanation.selected_id}, C++ idx={cpp_idx}")
                _assert_binary64(cpp_us.hex(), explanation.predicted_us,
                                 f"{context} explain predicted_us")
                decisions.add(explanation.decision)
                cases += 1

    assert cases == 6 * 5 * len(modes)
    assert "switch_guard" in decisions, "switch_margin branch was not exercised"
    assert "default_block_m_guard" in decisions, "dynamic default_block_m guard was not exercised"
    assert "cost_min" in decisions
