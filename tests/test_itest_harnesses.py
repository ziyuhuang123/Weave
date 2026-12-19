"""CPU-only unit tests for the integration verification harnesses (b300/itest)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))


def test_itest_ab_helpers_and_package_resolution():
    import test_itest_ab as itab

    pkg, name = itab._import_weave_pkg()
    assert name == "weave_moe"
    assert hasattr(pkg, "weave_mega_moe")

    idx_u, w_u = itab.make_routing("uniform", 64, 16, 4, 2, seed=42)
    idx_z, w_z = itab.make_routing("zipf:1.5", 64, 16, 4, 2, seed=42)
    assert idx_u.shape == (64, 4) and idx_z.shape == (64, 4)
    assert w_u.shape == (64, 4) and w_z.shape == (64, 4)
    assert torch.allclose(w_u.sum(dim=-1), torch.ones(64), atol=1e-5)
    assert torch.allclose(w_z.sum(dim=-1), torch.ones(64), atol=1e-5)

    # NVFP4 quantize/dequantize round-trip on CPU
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    packed, sf = itab._cast_to_nvfp4(x, pack_sf=True)
    assert packed.shape == (4, 64) and sf.shape == (4, 2)
    dq = itab._dequant_nvfp4(packed, sf)
    cos = torch.nn.functional.cosine_similarity(x.float().flatten(), dq.flatten(), dim=0).item()
    assert cos > 0.95

    env = itab._arm_env(ROOT, 29123)
    assert env["MASTER_PORT"] == "29123"
    assert env["WEAVE_COSTMODEL"] == "0"
    assert env["WEAVE_REPO_ROOT"] == str(ROOT)


def test_corr_gpu_contracts_harness_fixes_present():
    src = (ROOT / "tests" / "test_corr_gpu_contracts.py").read_text(encoding="utf-8")
    assert "b.buffer.nbytes()" not in src
    assert "b.buffer.nbytes" in src
    assert 'env["MASTER_PORT"] = str(_free_port())' in src
    assert 'env["WEAVE_COSTMODEL"] = "0"' in src


def test_itest_selector_module_clean_imports():
    import test_itest_selector as itsel

    assert callable(itsel.main)
    src = (ROOT / "tests" / "test_itest_selector.py").read_text(encoding="utf-8")
    assert "import weave_moe" in src
    assert "deep_gemm" not in src
