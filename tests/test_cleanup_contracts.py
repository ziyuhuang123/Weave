#!/usr/bin/env python3
"""Pure-Python regression tests for W8 cleanup contracts (no torch/CUDA needed)."""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_legacy_unmeasured_modules_removed():
    for rel in (
        "deep_gemm/mega/cost_model.py",
        "weave_moe/mega/cost_model.py",
        "weave_cost_model.py",
        "deep_gemm/mega/calibrate.py",
        "weave_moe/mega/calibrate.py",
        "deep_gemm/mega/autotune.py",
        "weave_moe/mega/autotune.py",
        "tests/bench_autotune_e2e.py",
        "results/hardware_calibration_3hw.json",
        "results/gemm_profiles_3hw.json",
    ):
        assert not (ROOT / rel).exists(), f"legacy file must be deleted: {rel}"


def test_mega_init_exports_measured_costmodel():
    txt = (ROOT / "weave_moe" / "mega" / "__init__.py").read_text(encoding="utf-8")
    assert "from .cost_model import" not in txt
    assert "from .costmodel import" in txt
    for sym in ("WeaveHwProfile", "WeaveOpProfile", "load_weave_hw_profile", "load_weave_op_profile"):
        assert sym in txt


def test_runtime_selection_is_costmodel_only_and_presets_complete():
    sys.path.insert(0, str(ROOT / "tests"))
    from weave_test_doubles import load_mega

    mods = load_mega()
    cm, sel, cfg, fp = mods["costmodel"], mods["selector"], mods["config"], mods["fingerprint"]
    for dead in ("RULE_ORDER", "rule_flips", "compose_env", "apply_rules", "select_bucket",
                 "cold_start_env", "precompile", "Calibrator", "scoped_env",
                 "skew_ratio", "comm_heavy_candidates", "comp_heavy_candidates", "_gpu_routing_stats"):
        assert not hasattr(sel, dead), dead
        assert not hasattr(cfg, dead), dead
    for dead in ("fit_variant", "fit_variant_features", "select_raw_features", "pi_us"):
        assert not hasattr(cm, dead), dead
    assert "WEAVE_AUTOTUNE_VERBOSE" not in cfg.NON_TUNING_ENV
    assert "WEAVE_AUTOTUNE_ROUTING" not in cfg.NON_TUNING_ENV
    assert not (ROOT / "tests" / "bench_autotune_e2e.py").exists()

    # Verify every model from bound_utilization_90cells_3hw.json has a matching preset.
    ledger = json.loads((ROOT / "results" / "bound_utilization_90cells_3hw.json").read_text(encoding="utf-8"))
    seen = {}
    for c in ledger["cells"]:
        seen[c["model"]] = (int(c["E"]), int(c["K"]), int(c["H"]), int(c["I"]))
    assert len(seen) == 6
    for model_name, dims in seen.items():
        assert fp.resolve_model_preset(model_name) == dims


def test_tunable_params_doc_matches_code_1_to_1():
    doc_text = (ROOT / "docs" / "TUNABLE_PARAMETERS.md").read_text(encoding="utf-8")
    assert "Effective precedence order" in doc_text
    assert "costmodel.py" in doc_text
    doc_vars = set(re.findall(r"`(WEAVE_[A-Z0-9_]+)`", doc_text))

    doc_excluded_compat = {
        "WEAVE_BLOCK_M_L1", "WEAVE_BLOCK_M_L2",
        "WEAVE_ADAPT_GEMM_CONFIG", "WEAVE_ADAPT_BM",
        "WEAVE_SCATTER_MODE", "WEAVE_WARP_SPLIT",
    }
    # JIT / diagnostic / toolchain-path environment variables, not tuning knobs:
    # they select compiler behaviour or locate a toolchain, never a schedule.
    doc_excluded_diagnostics = {
        "WEAVE_JIT_CACHE_DIR", "WEAVE_JIT_DEBUG", "WEAVE_JIT_COMPILE_ONLY",
        "WEAVE_JIT_PTXAS_CHECK", "WEAVE_PRINT_CONFIGS", "WEAVE_COMM_KERNEL_DEBUG",
        "WEAVE_PY_INC",
    }
    lit_dq = re.compile(r'"(WEAVE_[A-Z0-9_]+)"')
    lit_sq = re.compile(r"'(WEAVE_[A-Z0-9_]+)'")
    sh_var = re.compile(r"\b(WEAVE_[A-Z0-9_]+)\b")
    files = [
        "csrc/apis/mega_moe.hpp",
        "csrc/apis/mega_moe_v2.hpp",
        "csrc/apis/mega_moe_v2.cpp",
        "csrc/jit_kernels/heuristics/weave_knob_config.hpp",
        "csrc/jit_kernels/heuristics/mega_moe.hpp",
        "csrc/jit_kernels/heuristics/nvfp4_mega_moe.hpp",
        "csrc/jit_kernels/impls/sm100_fp4_fp4_mega_moe.hpp",
        "csrc/jit_kernels/impls/sm100_bf16_mega_moe.hpp",
        "csrc/jit_kernels/heuristics/sm90_mega_moe.hpp",
        "csrc/jit_kernels/impls/sm90_fp8_mega_moe.hpp",
        "csrc/jit_kernels/impls/sm90_weave_profiler_host.hpp",
        "weave_moe/include/deep_gemm/impls/amd/ep8/build_one.sh",
        "weave_moe/include/deep_gemm/impls/amd/ep16/build_port.py",
        "weave_moe/include/deep_gemm/impls/amd/ep16/dual_cta/build_dual_cta.py",
        "weave_moe/include/deep_gemm/impls/amd/ep16/host/run_turbo512_vs_rccl.py",
        "weave_moe/mega/precision.py",
        "weave_moe/mega/config.py",
        "weave_moe/mega/periodic.py",
        "weave_moe/mega/selector.py",
        "weave_moe/mega/features.py",
        "weave_moe/mega/fingerprint.py",
        "weave_moe/mega/workload.py",
        "weave_moe/mega/costmodel.py",
        "weave_moe/mega/costmodel_calibrate.py",
        "weave_moe/mega/hwprobe.py",
        "ablation/run_progressive_ablation.py",
        "tests/bench_mi308x_ep8_ep16.py",
    ]
    code_vars = set()
    for rel in files:
        lines = [ln for ln in (ROOT / rel).read_text(encoding="utf-8", errors="replace").splitlines()
                 if not ln.lstrip().startswith("#define") and not ln.strip().startswith("//")]
        clean = "\n".join(lines)
        code_vars.update(lit_dq.findall(clean))
        if rel.endswith(".py"):
            code_vars.update(lit_sq.findall(clean))
        if rel.endswith(".sh"):
            code_vars.update(sh_var.findall(clean))
    # "WEAVE_GEMM" in costmodel.py is a prefix check (`startswith("WEAVE_GEMM")`), not a variable.
    code_vars.discard("WEAVE_GEMM")

    assert sorted(code_vars - doc_vars - doc_excluded_compat - doc_excluded_diagnostics) == []
    assert sorted(doc_vars - code_vars) == []


def test_eval_cost_model_vs_oracle_selftest():
    rc = subprocess.run(
        [sys.executable, str(ROOT / "ablation" / "eval_cost_model_vs_oracle.py"), "--selftest"],
        capture_output=True, text=True, timeout=30,
    ).returncode
    assert rc == 0


def test_pruned_fp8xfp4_v1_is_gone_and_fails_closed():
    """The retired v1 fp8xfp4 kernel must stay deleted and reject v1 clearly.

    v2_inference beat v1 on all 30 B200 EP4 ShareGPT cells, so the kernel and its
    host launcher were removed. fp4xfp4 and bf16 still have a v1 path and must keep
    accepting it.
    """
    for rel in (
        "weave_moe/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh",
        "csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe.hpp",
    ):
        assert not (ROOT / rel).exists(), f"retired v1 fp8xfp4 file must be deleted: {rel}"

    # The surviving fp8xfp4 entry is the v2 inference kernel.
    assert (ROOT / "weave_moe/include/deep_gemm/v2_inference/impls/"
                   "sm100_fp8_fp4_mega_moe_inference.cuh").is_file()
    precision = (ROOT / "weave_moe/mega/precision.py").read_text(encoding="utf-8")
    assert '"fp8xfp4": "sm100_fp8_fp4_mega_moe_inference.cuh"' in precision

    # C++ fails closed instead of silently falling back to a deleted kernel.
    v2_hpp = (ROOT / "csrc/apis/mega_moe_v2.hpp").read_text(encoding="utf-8")
    assert 'std::strcmp(raw, "v1") == 0' not in v2_hpp
    assert "only 'v2' is supported" in v2_hpp
    api = (ROOT / "csrc/apis/mega_moe.hpp").read_text(encoding="utf-8")
    assert "sm100_fp8_fp4_mega_moe(" not in api
    assert api.count("DG_HOST_ASSERT(mega_v2::is_v2_kernel_base(") == 4

    # Python rejects the request before any allocation, and says what to use instead.
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tests"))
    import weave_moe.mega as mega

    made = []
    with mock.patch.object(mega, "SymmBuffer", side_effect=lambda *a, **k: made.append(k) or object()), \
         mock.patch.object(mega, "SymmBufferV2", side_effect=lambda *a, **k: made.append(k) or object()):
        for spelling in ("v1", "1", "legacy"):
            with pytest.raises(ValueError) as ctx:
                mega.create_sm100_symm_buffer(None, 8, 64, 2, 512, 256,
                                              canonical_precision="fp8xfp4", kernel_base=spelling)
            msg = str(ctx.value)
            assert "WEAVE_KERNEL_BASE=v1" in msg
            assert "fp8xfp4" in msg and "v2" in msg
        assert made == [], "a rejected fp8xfp4 v1 request must not allocate anything"

        # fp4xfp4 and bf16 keep their v1 fallback.
        mega.create_sm100_symm_buffer(None, 8, 64, 2, 512, 256,
                                      canonical_precision="fp4xfp4", kernel_base="v1")
        mega.create_sm100_symm_buffer(None, 8, 64, 2, 512, 256,
                                      canonical_precision="bf16", kernel_base="v1")
    assert len(made) == 2
    assert made[0]["mma_type"] == "fp4xfp4"
    assert made[1]["mma_type"] == "bf16xbf16"
