"""CPU-only unit tests for weave_moe packaging, public API, sanitization, and CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from unittest import mock

import pytest


REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# A fresh CLI child on Windows anaconda hosts can initialize two OpenMP runtimes
# (numpy's MKL and torch each ship libiomp5md.dll) and abort with OMP Error #15
# before the CLI runs. Allow the duplicate in the child only, so these packaging
# checks test the CLI rather than the host's DLL layout; a no-op elsewhere.
_CLI_ENV = (dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE") if os.name == "nt"
            else None)


def test_cpu_safe_import_and_oss_api_surface():
    import weave_moe

    assert weave_moe.__version__ == "0.1.0"
    assert hasattr(weave_moe, "supports_moe_config")
    assert hasattr(weave_moe, "allocate_symm_buffer")
    assert hasattr(weave_moe, "transform_moe_weights")
    assert hasattr(weave_moe, "weave_mega_moe")
    assert hasattr(weave_moe, "CapabilityReport")
    assert hasattr(weave_moe, "BaseSymmBuffer")
    assert hasattr(weave_moe, "TransformedMoEWeights")
    assert hasattr(weave_moe, "WeaveConfig")
    assert hasattr(weave_moe, "RuntimeSelector")
    assert hasattr(weave_moe, "exceptions")
    assert hasattr(weave_moe.exceptions, "WeaveError")
    assert hasattr(weave_moe.exceptions, "WeaveUnsupportedConfigError")
    assert hasattr(weave_moe.exceptions, "WeaveCalibrationWarning")
    assert "weave_moe" in os.environ.get("WEAVE_JIT_CACHE_DIR", "")

    # Public costmodel aliases resolve cleanly without any legacy autotune dependency.
    import weave_moe.costmodel as cm_pub
    import weave_moe.costmodel.calibrate as cm_cal
    import weave_moe.costmodel.hwprobe as cm_hw
    import weave_moe.costmodel.model as cm_mod
    import weave_moe.costmodel.selector as cm_sel

    assert cm_pub.OpProfile is cm_mod.OpProfile
    assert cm_pub.RuntimeSelector is cm_sel.RuntimeSelector
    assert callable(cm_cal.resolve_hf_moe_shape)
    assert callable(cm_hw.main)


def test_extension_load_failure_emits_warning_not_swallowed(monkeypatch):
    import weave_moe

    # Simulate a non-ROCm torch build even when the host ships ROCm PyTorch with a
    # version.hip marker: otherwise _load_cuda_extension installs the ROCm stub before
    # reaching the import failure this test pins.
    try:
        import torch
        monkeypatch.setattr(torch.version, "hip", None)
    except Exception:
        pass

    fake_spec = object()
    with mock.patch("importlib.util.find_spec", return_value=fake_spec), \
         mock.patch("importlib.import_module", side_effect=OSError("libcudart.so.12: cannot open")):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ext, ok = weave_moe._load_cuda_extension("weave_moe", str(REPO / "weave_moe"))
    assert ext is None and ok is False
    assert any(
        issubclass(w.category, RuntimeWarning) and "Failed to load weave_moe._C" in str(w.message)
        for w in caught
    ), f"expected RuntimeWarning on _C load failure, got {caught}"


def test_repo_tests_have_no_stale_deep_gemm_imports():
    # Regression guard for the legacy deep_gemm -> weave_moe rename: no kept test may
    # import the upstream package by its old in-repo module name.
    import re

    pat = re.compile(r"^\s*(?:import|from)\s+deep_gemm\b", re.MULTILINE)
    stale = [
        p.name for p in sorted((REPO / "tests").glob("*.py"))
        if pat.search(p.read_text(encoding="utf-8", errors="ignore"))
    ]
    assert stale == [], f"stale deep_gemm imports remain in tests/: {stale}"


def test_no_unbound_legacy_deep_gemm_names_in_package():
    # Regression guard for the rename leftover in mega/workload.py: `self.dg = deep_gemm`
    # with only `import weave_moe` in scope raised NameError on every MoEWorkload build.
    import ast

    offenders = []
    for p in sorted((REPO / "weave_moe").rglob("*.py")):
        if "include" in p.parts:
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        bound = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                bound.update((a.asname or a.name).split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                bound.update(a.asname or a.name for a in node.names)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                bound.add(node.id)
            elif isinstance(node, ast.arg):
                bound.add(node.arg)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(node.name)
        for node in ast.walk(tree):
            if (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                    and node.id == "deep_gemm" and node.id not in bound):
                offenders.append(f"{p.relative_to(REPO)}:{node.lineno}")
    assert offenders == [], f"unbound legacy deep_gemm references: {offenders}"


def test_supports_moe_config_matrix(monkeypatch):
    import weave_moe

    # SM100 FP8xFP4 / BF16 / NVFP4
    r = weave_moe.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=2048, intermediate_size=1024,
        ep_size=4, precision_mode="fp8xfp4", backend_override="sm100",
    )
    assert r.supported and r.backend == "sm100" and r.canonical_precision == "fp8xfp4"

    # ASTRA R6 P0-G: fp8xfp4 v1 was removed, so capability rejects it outright (factory
    # parity) at every I -- the reason names the retired base, not an alignment rule.
    # The v2 I-alignment rules below still hold (v2 needs only I%128).
    monkeypatch.setenv("WEAVE_KERNEL_BASE", "v1")
    r_bad_i = weave_moe.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=2048, intermediate_size=768,
        ep_size=4, precision_mode="fp8xfp4", backend_override="sm100",
    )
    assert not r_bad_i.supported and "v1" in r_bad_i.reason

    monkeypatch.setenv("WEAVE_KERNEL_BASE", "v2")
    r_v2_i = weave_moe.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=2048, intermediate_size=768,
        ep_size=4, precision_mode="fp8xfp4", backend_override="sm100",
    )
    assert r_v2_i.supported, r_v2_i.reason
    # I=384 is %128 but not %256, so it separates the v2 rule from a %256 rule.
    r_v2_i384 = weave_moe.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=2048, intermediate_size=384,
        ep_size=4, precision_mode="fp8xfp4", backend_override="sm100",
    )
    assert r_v2_i384.supported, r_v2_i384.reason
    r_v2_bad = weave_moe.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=2048, intermediate_size=640,
        ep_size=4, precision_mode="fp8xfp4", backend_override="sm100",
    )
    assert r_v2_bad.supported, r_v2_bad.reason
    r_v2_odd = weave_moe.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=2048, intermediate_size=700,
        ep_size=4, precision_mode="fp8xfp4", backend_override="sm100",
    )
    assert not r_v2_odd.supported and "128" in r_v2_odd.reason

    # SM10x has no fp8xfp8 mega MoE kernel (that one is SM90/gfx942 only).
    r_fp8 = weave_moe.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=2048, intermediate_size=1024,
        ep_size=4, precision_mode="fp8xfp8", backend_override="sm100",
    )
    assert not r_fp8.supported and "SM10x" in r_fp8.reason

    # CORR-07.1: situ activation is fail-closed everywhere.
    r_situ = weave_moe.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=2048, intermediate_size=1024,
        ep_size=4, precision_mode="fp8xfp4", activation="situ", backend_override="sm100",
    )
    assert not r_situ.supported and "swiglu" in r_situ.reason

    r_bf16 = weave_moe.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=2048, intermediate_size=768,
        ep_size=4, precision_mode="bf16", backend_override="sm100",
    )
    assert r_bf16.supported and r_bf16.canonical_precision == "bf16"

    # NVFP4 shape rules are checked on its supported default base (v1); clear the v2
    # override left above so the retired fp4xfp4 v2 base does not pre-empt the shape gate.
    monkeypatch.delenv("WEAVE_KERNEL_BASE", raising=False)
    r_nvfp4_ok = weave_moe.supports_moe_config(
        num_experts=256, top_k=8, hidden_size=4096, intermediate_size=2048,
        ep_size=4, precision_mode="fp4xfp4", backend_override="sm100",
    )
    assert r_nvfp4_ok.supported and r_nvfp4_ok.canonical_precision == "fp4xfp4"

    r_nvfp4_bad = weave_moe.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=2048, intermediate_size=768,
        ep_size=4, precision_mode="fp4xfp4", backend_override="sm100",
    )
    assert not r_nvfp4_bad.supported and "512" in r_nvfp4_bad.reason

    # SM90 H20
    r_sm90 = weave_moe.supports_moe_config(
        num_experts=256, top_k=8, hidden_size=2048, intermediate_size=512,
        ep_size=8, precision_mode="fp8xfp8", backend_override="sm90",
    )
    assert r_sm90.supported and r_sm90.backend == "sm90"

    r_sm90_bad_h = weave_moe.supports_moe_config(
        num_experts=256, top_k=8, hidden_size=128, intermediate_size=512,
        ep_size=8, precision_mode="fp8xfp8", backend_override="sm90",
    )
    assert not r_sm90_bad_h.supported and "256" in r_sm90_bad_h.reason

    # MI308X gfx942: only the six prebuilt model shapes are allocatable
    # (Gfx942Ep8Buffer.__init__ -> _known_spec), so capability advertises exactly those.
    r_amd_ok = weave_moe.supports_moe_config(
        num_experts=256, top_k=8, hidden_size=2048, intermediate_size=512,
        ep_size=8, precision_mode="fp8xfp8", backend_override="gfx942",
    )
    assert r_amd_ok.supported and r_amd_ok.backend == "gfx942"

    r_amd_unbuilt = weave_moe.supports_moe_config(
        num_experts=128, top_k=8, hidden_size=2048, intermediate_size=768,
        ep_size=8, precision_mode="fp8xfp8", backend_override="gfx942",
    )
    assert not r_amd_unbuilt.supported and "prebuilt artifacts" in r_amd_unbuilt.reason

    r_amd_bad_ep = weave_moe.supports_moe_config(
        num_experts=256, top_k=8, hidden_size=2048, intermediate_size=512,
        ep_size=4, precision_mode="fp8xfp8", backend_override="gfx942",
    )
    assert not r_amd_bad_ep.supported and "ep_size==8" in r_amd_bad_ep.reason


def test_supports_moe_config_bf16_hidden_matches_kernel_static_asserts():
    """The SM10x BF16 combine needs 2*H/kNumChunks % 512 == 0 (see
    sm100_bf16_mega_moe.cuh), so H%128 alone is not a legal gate."""
    import weave_moe
    from weave_moe.mega import precision as prec

    def cap(h, i=768):
        return weave_moe.supports_moe_config(
            num_experts=128, top_k=8, hidden_size=h, intermediate_size=i,
            ep_size=4, precision_mode="bf16", backend_override="sm100",
        )

    # H=1152 is 128*9 but not 256-aligned: the kernel static-asserts, so the
    # capability gate must refuse it instead of letting SGLang pick Weave.
    assert not cap(1152).supported
    assert not cap(4352).supported   # >4096 and only 256-aligned
    assert not cap(9216).supported   # over the smem-backed hidden cap
    assert cap(2048).supported
    assert cap(4096).supported
    assert cap(5120).supported       # >4096 and 512-aligned
    assert not cap(2048, i=100).supported

    # The gate and the calibration-side legality mirror must agree on BF16.
    for h in range(128, 9217, 128):
        for i in (128, 768, 1024):
            reason = prec.check_shape_precision_supported(128, 8, h, i, "bf16", "sm10x", 4)
            assert cap(h, i).supported == (reason is None), (h, i, reason)


def test_supports_moe_config_gfx942_local_expert_cap():
    """gfx942 EP8 bails out on the device when E/EP > 64
    (ep8/include/direct_gather_and_greedy_tiles.hpp), returning no output."""
    import weave_moe
    from weave_moe.backends.amd.ep8_runtime import MODEL_SPECS

    # (E=512, K=10, H=8192, I=2048) is a prebuilt shape with exactly 64 local experts.
    def cap(e, k=10, h=8192, i=2048):
        return weave_moe.supports_moe_config(
            num_experts=e, top_k=k, hidden_size=h, intermediate_size=i,
            ep_size=8, precision_mode="fp8xfp8", backend_override="gfx942",
        )

    assert cap(512).supported          # 64 local experts
    assert not cap(1024).supported     # 128 local experts -> device guard refuses
    assert "64" in cap(1024).reason
    # Every prebuilt shape must be advertised; nothing else may be.
    for s in MODEL_SPECS.values():
        assert cap(s.experts, s.topk, s.hidden, s.intermediate).supported, s.name
    assert not cap(128, 8, 2048, 768).supported


def test_gfx942_buffer_refuses_more_than_64_local_experts():
    """The allocation path must fail closed on the same envelope as the device guard."""
    import types
    from unittest import mock
    from weave_moe.mega import amd_ep8
    from weave_test_doubles import FakeGroup, install

    with install() as fake_torch:
        fake_torch.version = types.SimpleNamespace(hip="6.4")
        fake_torch.cuda = types.SimpleNamespace(
            get_device_properties=lambda *a, **k: types.SimpleNamespace(gcnArchName="gfx942"))
        fake_torch.distributed.get_world_size = lambda *a, **k: 8
        fake_torch.distributed.get_rank = lambda *a, **k: 0
        for e in (1024, 2048):
            with pytest.raises(ValueError, match="num_experts/8 <= 64"):
                amd_ep8.Gfx942Ep8Buffer(FakeGroup(8, 0), e, 64, 8, 2048, 768)


def test_bad_integer_knob_names_itself():
    """A typo in a WEAVE_* knob is read at import time; the error must say which knob."""
    from weave_moe.mega.config import WeaveConfig

    with pytest.raises(ValueError, match="WEAVE_DISPATCH_WARPS='abc' is not an integer"):
        WeaveConfig.from_env({"WEAVE_DISPATCH_WARPS": "abc"})
    assert WeaveConfig.from_env({"WEAVE_DISPATCH_WARPS": "8"}).dispatch_warps == 8


def test_device_name_sanitization_and_missing_profile_warning():
    import weave_moe
    from weave_moe.mega import config as cfgmod
    from weave_moe.mega import fingerprint as fpmod
    from weave_moe.mega import selector as selmod

    fp_b300 = fpmod.HardwareFingerprint(10, 3, "NVIDIA Engineering Sample", 148, 0, 0, 4)
    assert fp_b300.device_name == "NVIDIA B300"
    assert fp_b300.hw_id == "sm103_nvidia_b300_148sm_ep4"

    fp_h20 = fpmod.HardwareFingerprint(9, 0, "NVIDIA Custom Sample", 78, 0, 0, 8)
    assert fp_h20.device_name == "NVIDIA H20"
    assert fp_h20.hw_id == "sm90_nvidia_h20_78sm_ep8"

    fp_amd = fpmod.HardwareFingerprint(9, 4, "AMD Custom Sample", 80, 0, 0, 8, gcn_arch="gfx942:sramecc+:xnack-")
    assert fp_amd.gcn_arch == "gfx942"
    assert fp_amd.device_name == "AMD Instinct MI308X"
    assert fp_amd.hw_id == "gfx942_amd_instinct_mi308x_80cu_ep8"

    sys.path.insert(0, str(REPO / "tests"))
    from weave_test_doubles import FakeBuffer, install

    with tempfile.TemporaryDirectory() as tmp:
        uncalibrated = fpmod.HardwareFingerprint(10, 0, "NVIDIA B200", 148, 0, 0, 16)
        startup = cfgmod.StartupEnv(costmodel_dir=tmp, costmodel_lag=0)
        sel = selmod.RuntimeSelector(startup_env=startup, hw_querier=lambda ep, dev=None: uncalibrated)
        selmod._WARNED.clear()
        buf = FakeBuffer([[0, 1, 2, 3, 4, 5, 6, 7]] * 16, 128, 16, 0, hidden=2048, intermediate_hidden=768)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with install(all_reduce=lambda v, op=None, group=None: None):
                res = sel.select(buf, 16, "fp8xfp4")
        assert res.source == "compiled_default"
        cal_warns = [w for w in caught if issubclass(w.category, weave_moe.WeaveCalibrationWarning)]
        # Two distinct remedies are actionable here: calibrate this model, or measure the
        # machine once so the hardware model can select without a per-model calibration.
        # Pin each exactly once so neither path can go silent or spam per step.
        assert len(cal_warns) == 2
        msgs = [str(w.message) for w in cal_warns]
        assert sum("weave-moe calibrate" in m for m in msgs) == 1
        assert sum("weave-moe hwprobe" in m for m in msgs) == 1


def test_hf_config_shape_parsing_and_cli_commands():
    from weave_moe.mega.costmodel_calibrate import resolve_hf_moe_shape

    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = Path(tmp) / "config.json"
        cfg_path.write_text(json.dumps({
            "model_type": "qwen3_moe",
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "hidden_size": 2048,
            "moe_intermediate_size": 768,
        }), encoding="utf-8")
        assert resolve_hf_moe_shape(tmp) == (128, 8, 2048, 768, "qwen3_moe")

    out = subprocess.check_output(
        [sys.executable, "-m", "weave_moe", "--version"],
        cwd=str(REPO), text=True, env=_CLI_ENV,
    ).strip()
    assert out == "weave-moe 0.1.0"

    # CLI info and offline select using bundled profiles must succeed without a GPU.
    info_raw = subprocess.check_output(
        [sys.executable, "-m", "weave_moe", "info"],
        cwd=str(REPO), text=True, env=_CLI_ENV,
    )
    info = json.loads(info_raw)
    assert info["package"] == "weave-moe"
    assert len(info["profiles"]["hw"]) >= 9
    assert len(info["profiles"]["gemm"]) >= 18
    assert len(info["profiles"]["hwmodel"]) >= 11
    assert info["profiles"]["op"] == []

    sel_raw = subprocess.check_output(
        [
            sys.executable, "-m", "weave_moe", "select",
            "--model", "qwen3.5-35b", "--ep", "4",
            "--hw-id", "sm103_nvidia_b300_148sm_ep4",
            "--precision", "fp8xfp4", "--tokens", "4096",
        ],
        cwd=str(REPO), text=True, env=_CLI_ENV,
    )
    sel = json.loads(sel_raw)
    assert sel["hw_id"] == "sm103_nvidia_b300_148sm_ep4"
    assert sel["selected_variant"]
    assert sel["predicted_us"] > 0


def test_build_uses_python_build_frontend_not_legacy_shell_scripts():
    """The clean blueprint removes build.sh/install.sh/develop.sh; pyproject/setup own the build."""
    assert (REPO / "pyproject.toml").is_file()
    assert (REPO / "setup.py").is_file()
    for name in ("build.sh", "install.sh", "develop.sh"):
        assert not (REPO / name).exists(), f"legacy shell build script returned: {name}"
