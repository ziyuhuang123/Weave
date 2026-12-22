# ==============================================================================
# AMD ROCm 独立后端包入口（weave_moe/backends/amd/）
# - 与 NVIDIA 后端（weave_moe/backends/nv/）完全平级分离，互不干扰
# ==============================================================================
"""AMD gfx942 (MI308X) backend: Gfx942Ep8Buffer, runtime and code-object registry."""
from __future__ import annotations

from .amd_co import (
    AMDCoRegistry,
    LEGACY_EP8_ENV,
    EP8_COMPILE_ENV,
    normalize_ep8_env,
)
from .runtime import (
    AMDEP8Runtime,
    AMDEP8Timer,
    AMDEP8Workload,
    Gfx942Ep8Buffer,
    gfx942_fp8_mega_moe,
    get_symm_buffer_for_gfx942_ep8,
    get_symm_buffer_for_gfx942_mega_moe,
    phase_view,
    transform_weights_for_mega_moe_gfx942,
    weave_mega_moe,
)

__all__ = [
    "AMDCoRegistry",
    "AMDEP8Runtime",
    "AMDEP8Timer",
    "AMDEP8Workload",
    "Gfx942Ep8Buffer",
    "gfx942_fp8_mega_moe",
    "get_symm_buffer_for_gfx942_ep8",
    "get_symm_buffer_for_gfx942_mega_moe",
    "transform_weights_for_mega_moe_gfx942",
    "weave_mega_moe",
    "phase_view",
    "normalize_ep8_env",
    "LEGACY_EP8_ENV",
    "EP8_COMPILE_ENV",
]
