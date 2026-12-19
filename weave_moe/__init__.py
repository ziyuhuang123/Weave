"""Weave MoE: fused EP All-to-All + GEMM1 + SwiGLU + GEMM2 MegaMoE library.

Designed for 100% zero-conflict coexistence alongside upstream ``deep_gemm`` /
``sgl-deep-gemm`` inside the same Python process, and safe lazy import on
NVIDIA CUDA, AMD ROCm, and CPU-only hosts.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import shutil
import sys
import types
import warnings
from pathlib import Path

from .__version__ import __version__
from . import exceptions
from .exceptions import (
    WeaveCalibrationWarning,
    WeaveCompilationError,
    WeaveError,
    WeaveIPCError,
    WeaveUnsupportedConfigError,
)

# Set default persistent environments provided at build time
try:
    # noinspection PyUnresolvedReferences
    from .envs import persistent_envs
    for _key, _value in persistent_envs.items():
        if _key not in os.environ:
            os.environ[_key] = _value
except ImportError:
    pass

# Isolate Weave's JIT disk cache from upstream deep_gemm (~/.cache/weave_moe/jit)
_DEFAULT_CACHE_ROOT = Path(os.environ.get("WEAVE_CACHE_DIR", str(Path.home() / ".cache" / "weave_moe"))).expanduser()
os.environ.setdefault("WEAVE_JIT_CACHE_DIR", str(_DEFAULT_CACHE_ROOT / "jit"))


def _find_cuda_home() -> str:
    # Avoid torch's CUDA initialization here: this module may be imported
    # before torch.multiprocessing forks its workers.
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home is None:
        nvcc = shutil.which("nvcc")
        if nvcc is not None:
            cuda_home = os.path.dirname(os.path.dirname(nvcc))
    if cuda_home is None and os.path.exists("/usr/local/cuda"):
        cuda_home = "/usr/local/cuda"
    return cuda_home or ""


def _make_rocm_c_stub(pkg_name: str) -> types.ModuleType:
    stub = types.ModuleType(f"{pkg_name}._C")
    stub._weave_rocm_stub = True
    # Give the stub a real string __file__ and a dunder-safe __getattr__: otherwise
    # getattr(stub, "__file__") falls through to __getattr__ and returns a *function*,
    # which crashes inspect.getabsfile when torch.library walks sys.modules to register
    # fake ops (torch.distributed.tensor import, pulled in by `import aiter`).
    parent = sys.modules.get(pkg_name)
    stub.__file__ = getattr(parent, "__file__", None) or f"{pkg_name}/_C_rocm_stub.py"
    stub.__spec__ = None

    def _missing_native(name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)

        def _fail(*args, **kwargs):
            raise RuntimeError(f"Weave CUDA native API {name!r} is unavailable on the ROCm EP8 path")
        return _fail

    stub.__getattr__ = _missing_native
    sys.modules[f"{pkg_name}._C"] = stub
    return stub


def _load_cuda_extension(pkg_name: str, pkg_dir: str):
    """Load ``weave_moe._C`` when present; warn explicitly on load failure (never swallow)."""
    spec = importlib.util.find_spec(f"{pkg_name}._C")
    if spec is None:
        # No compiled CUDA extension on disk: check if running on ROCm and install stub.
        try:
            import torch
            if getattr(getattr(torch, "version", None), "hip", None):
                return _make_rocm_c_stub(pkg_name), False
        except ImportError:
            pass
        return None, False

    try:
        import torch  # noqa: F401
        if getattr(getattr(torch, "version", None), "hip", None):
            return _make_rocm_c_stub(pkg_name), False
        # `from . import _C` would be shadowed by a module-level `_C = None`,
        # so always load via importlib.import_module.
        ext = importlib.import_module(f"{pkg_name}._C")
        ext.init(pkg_dir, _find_cuda_home())
        return ext, True
    except Exception as exc:
        warnings.warn(
            f"Failed to load {pkg_name}._C CUDA extension ({type(exc).__name__}: {exc}); "
            "falling back to CPU-only API (CUDA kernels unavailable)",
            RuntimeWarning,
            stacklevel=2,
        )
        return None, False


_C, _HAS_CUDA_EXT = _load_cuda_extension(__name__, os.path.dirname(os.path.abspath(__file__)))

if _HAS_CUDA_EXT and _C is not None:
    from ._C import locality_domain
    from ._C import (
        set_num_sms,
        get_num_sms,
        set_tc_util,
        get_tc_util,
        set_ignore_compile_dims,
        set_block_size_multiple_of,
        set_pdl,
        get_pdl,
        use_deterministic_algorithms,
        # cuBLASLt Kernels
        cublaslt_gemm_nt, cublaslt_gemm_nn,
        cublaslt_gemm_tn, cublaslt_gemm_tt,
        cublaslt_nvfp4_gemm_nt,
        batched_syrk, batched_symm,
        # FP8-FP4 GEMMs
        fp8_fp4_gemm_nt, fp8_fp4_gemm_nn,
        fp8_fp4_gemm_tn, fp8_fp4_gemm_tt,
        m_grouped_fp8_fp4_gemm_nt_contiguous,
        m_grouped_fp8_fp4_gemm_nn_contiguous,
        m_grouped_fp8_fp4_gemm_nt_masked,
        fp4_gemm_nt,
        fp8_gemm_nt, fp8_gemm_nn,
        fp8_gemm_tn, fp8_gemm_tt,
        fp8_gemm_nt_skip_head_mid,
        m_grouped_fp4_gemm_nt_contiguous,
        m_grouped_fp8_gemm_nt_contiguous,
        m_grouped_fp8_gemm_nn_contiguous,
        m_grouped_fp4_gemm_nt_masked,
        m_grouped_fp8_gemm_nt_masked,
        k_grouped_fp4_gemm_nt_contiguous,
        k_grouped_fp8_gemm_nt_contiguous,
        k_grouped_fp8_gemm_tn_contiguous,
        # BF16 GEMMs
        bf16_gemm_nt, bf16_gemm_nn,
        bf16_gemm_tn, bf16_gemm_tt,
        m_grouped_bf16_gemm_nt_contiguous,
        m_grouped_bf16_gemm_nn_contiguous,
        m_grouped_bf16_gemm_nt_masked,
        k_grouped_bf16_gemm_tn_contiguous,
        # MegaGate / Einsum / Attention / Hyperconnection / Layout / MegaMoE
        bf16_mega_gate, get_bf16_mega_gate_config,
        einsum, fp8_einsum,
        fp8_fp4_mqa_logits,
        get_mqa_logits_metadata,
        get_paged_mqa_logits_metadata,
        get_sparse_mqa_logits_metadata,
        get_paged_sparse_mqa_logits_metadata,
        fp8_fp4_sparse_mqa_logits,
        fp8_fp4_paged_sparse_mqa_logits,
        fp8_fp4_paged_mqa_logits,
        fp8_mqa_logits,
        fp8_paged_mqa_logits,
        mega_mhc,
        tf32_hc_prenorm_gemm,
        transform_sf_into_required_layout,
        get_block_m_for_mega_moe,
    )

    _native_transform_sf_into_required_layout = transform_sf_into_required_layout

    def transform_sf_into_required_layout(sf, *args, **kwargs):
        transformed = _native_transform_sf_into_required_layout(sf, *args, **kwargs)
        # The opt-in judge memory path retains only the transformed SF on the GPU. The
        # original SF remains available for the non-timed reference on the host.
        if os.environ.get("WEAVE_REFERENCE_ON_CPU") == "1" and sf.is_cuda:
            sf.data = sf.data.cpu()
        return transformed

# Stable framework-facing public API.
from . import costmodel
from . import mega
from .ops import (
    BaseSymmBuffer,
    CapabilityReport,
    TransformedMoEWeights,
    allocate_symm_buffer,
    mega_moe_pre_dispatch,
    quantize_nvfp4,
    supports_moe_config,
    transform_moe_weights,
    weave_mega_moe,
)

# Backward-compatible low-level mega exports
from .mega import (
    Gfx942Ep8Buffer,
    SM90SymmBuffer,
    SymmBuffer,
    WeaveConfig,
    RuntimeSelector,
    Selection,
    SelectionExplanation,
    explain_last_selection,
    explain_selection,
    bf16_mega_moe,
    fp4_fp4_mega_moe,
    fp8_fp4_mega_moe,
    fp8_mega_moe,
    get_symm_buffer_for_gfx942_ep8,
    get_symm_buffer_for_gfx942_mega_moe,
    get_symm_buffer_for_mega_moe,
    get_symm_buffer_for_sm90_mega_moe,
    gfx942_fp8_mega_moe,
    precompile_mega_moe_variants,
    transform_weights_for_mega_moe,
    transform_weights_for_mega_moe_gfx942,
    transform_weights_for_mega_moe_sm90,
    SymmBufferV2,
    fp8_fp4_mega_moe_v2,
    get_block_m_for_mega_moe_v2,
    nvfp4_mega_moe_v2,
    transform_scales_for_mega_moe_v2,
    transform_weights_for_mega_moe_v2,
    weave_kernel_base,
    weave_use_v2,
)

# Utilities & legacy Triton kernels (loaded eagerly only when CUDA extension is present;
# on CPU-only / ROCm hosts, submodules remain directly importable via `import weave_moe.utils`).
if _HAS_CUDA_EXT:
    from . import testing  # noqa: F401
    from . import utils  # noqa: F401
    from .utils import *  # noqa: F401,F403
    try:
        from . import legacy  # noqa: F401
    except Exception as _legacy_exc:
        warnings.warn(f"Failed to load legacy A100 Triton kernels ({_legacy_exc})", RuntimeWarning, stacklevel=2)

__all__ = [
    "__version__",
    "_HAS_CUDA_EXT",
    "exceptions",
    "WeaveError",
    "WeaveUnsupportedConfigError",
    "WeaveCompilationError",
    "WeaveIPCError",
    "WeaveCalibrationWarning",
    "CapabilityReport",
    "supports_moe_config",
    "BaseSymmBuffer",
    "allocate_symm_buffer",
    "TransformedMoEWeights",
    "transform_moe_weights",
    "quantize_nvfp4",
    "mega_moe_pre_dispatch",
    "weave_mega_moe",
    "precompile_mega_moe_variants",
    "costmodel",
    "mega",
    "WeaveConfig",
    "RuntimeSelector",
    "Selection",
    "SelectionExplanation",
    "explain_selection",
    "explain_last_selection",
    "SymmBuffer",
    "SM90SymmBuffer",
    "Gfx942Ep8Buffer",
    "get_symm_buffer_for_mega_moe",
    "get_symm_buffer_for_sm90_mega_moe",
    "get_symm_buffer_for_gfx942_ep8",
    "get_symm_buffer_for_gfx942_mega_moe",
    "transform_weights_for_mega_moe",
    "transform_weights_for_mega_moe_sm90",
    "transform_weights_for_mega_moe_gfx942",
    "fp8_fp4_mega_moe",
    "fp4_fp4_mega_moe",
    "bf16_mega_moe",
    "fp8_mega_moe",
    "gfx942_fp8_mega_moe",
    "SymmBufferV2",
    "fp8_fp4_mega_moe_v2",
    "nvfp4_mega_moe_v2",
    "get_block_m_for_mega_moe_v2",
    "transform_weights_for_mega_moe_v2",
    "transform_scales_for_mega_moe_v2",
    "weave_kernel_base",
    "weave_use_v2",
]
