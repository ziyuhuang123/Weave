"""CPU-only contract tests for Section C fix C1 (WEAVE_PULL_EARLY_WEIGHT)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))


def test_c1_early_weight_default_on_and_no_diag_mode():
    hpp = (ROOT / "csrc" / "jit_kernels" / "impls" / "sm100_fp4_fp4_mega_moe.hpp").read_text(encoding="utf-8")
    cuh = (ROOT / "weave_moe" / "include" / "deep_gemm" / "impls" / "sm100_fp4_fp4_mega_moe.cuh").read_text(encoding="utf-8")

    # Host launcher reads WEAVE_PULL_EARLY_WEIGHT via explicit launch_config with default 1.
    assert 'launch_config.get_single<int>("WEAVE_PULL_EARLY_WEIGHT", 1)' in hpp
    assert '#define WEAVE_PULL_EARLY_WEIGHT ' in hpp
    assert "WEAVE_DIAG_MODE" not in hpp
    assert "WEAVE_DISPATCH_REGS" not in hpp

    # Kernel defaults WEAVE_PULL_EARLY_WEIGHT to 1, overlaps peer weight read before SF loop,
    # and carries zero WEAVE_DIAG_MODE scaffolding.
    assert "#define WEAVE_PULL_EARLY_WEIGHT 1" in cuh
    assert "constexpr bool kPullEarlyWeight = WEAVE_PULL_EARLY_WEIGHT != 0;" in cuh
    assert "WEAVE_DIAG_MODE" not in cuh
    assert "diag_rank(" not in cuh
    early_pos = cuh.index("early_weight = *sym_buffer.map(")
    sf_pos = cuh.index("const auto remote_sf_ptr = sym_buffer.map(")
    store_pos = cuh.index("const float weight = kPullEarlyWeight ? early_weight")
    assert early_pos < sf_pos < store_pos


def test_bench_perf_link_helpers_cpu():
    import bench_perf_link as bpl

    assert bpl.parse_envs("WEAVE_PULL_EARLY_WEIGHT=0;WEAVE_PULL_EARLY_WEIGHT=1") == [
        {"WEAVE_PULL_EARLY_WEIGHT": "0"},
        {"WEAVE_PULL_EARLY_WEIGHT": "1"},
    ]
    idx, w = bpl.synth_routing(num_tokens=64, num_topk=8, num_experts=256, world=2, active=64, rows=8, rank=0)
    assert idx.shape == (64, 8)
    assert w.shape == (64, 8)
    assert abs(float(w.sum(dim=-1).mean().item()) - 1.0) < 1e-4
    # Every active expert receives exactly rows/world = 4 rows from rank 0 on each rank.
    counts = idx.flatten().bincount(minlength=256)
    assert int(counts[:64].min()) == 4 and int(counts[:64].max()) == 4
    assert int(counts[128:192].min()) == 4 and int(counts[128:192].max()) == 4

    src = (ROOT / "tests" / "bench_perf_link.py").read_text(encoding="utf-8")
    assert "WEAVE_DIAG_MODE" not in src
    assert "import deep_gemm" not in src
