# ==============================================================================
# Weave 独立 Cost Model 子包（weave_moe/costmodel/）
# - 与底层 NVIDIA / AMD 后端解耦，集中管理 4 步预测公式、切块规则、
#   硬件带宽探针、单卡 GEMM 曲线、校准脚本与三卡实测 JSON 档案
# ==============================================================================
"""Weave unified three-platform V5 cost model public package.

Seven clean modules serve every hardware platform:

* :mod:`.hwprobe`   -- L0 hardware bandwidth / latency microbenchmark (CUDA & HIP)
* :mod:`.gemmcurve` -- single-card measured GEMM curve loader
* :mod:`.tiles`     -- TileKind plugins (FixedBM for B300/H20, Tiered5 for MI308X)
* :mod:`.model`     -- the single unified four-step Cost Model + flat-table packer
* :mod:`.calibrate` -- constrained physics calibration + offline holdout replay
* :mod:`.selector`  -- runtime selector entrypoint
* :mod:`.explain`   -- cold-path selection explanation
"""

from __future__ import annotations

from . import calibrate, explain, gemmcurve, hwprobe, model, selector, tiles
from .model import (
    HwParams,
    HwProfile,
    OpProfile,
    Prediction,
    Variant,
    balanced_expected_features,
    bundled_dir,
    default_cache_root,
    default_dir,
    find_hw_profile,
    find_op_profile_path,
    hw_profile_path,
    load_hw_profile,
    load_op_profile,
    op_profile_path,
    resolve_hw_profile_path,
    resolve_op_profile_path,
    search_dirs,
    select,
    select_features,
    select_matrix,
)
from ..mega.config import StartupEnv, WeaveConfig
from ..mega.fingerprint import HardwareFingerprint, query_fingerprint
from .selector import (
    RuntimeSelector,
    Selection,
    get_runtime_selector,
    select_launch_config,
)

__all__ = [
    "model",
    "hwprobe",
    "calibrate",
    "selector",
    "explain",
    "gemmcurve",
    "tiles",
    "HwProfile",
    "HwParams",
    "OpProfile",
    "Variant",
    "Prediction",
    "WeaveConfig",
    "StartupEnv",
    "HardwareFingerprint",
    "RuntimeSelector",
    "Selection",
    "query_fingerprint",
    "get_runtime_selector",
    "select_launch_config",
    "default_cache_root",
    "default_dir",
    "bundled_dir",
    "search_dirs",
    "hw_profile_path",
    "op_profile_path",
    "resolve_hw_profile_path",
    "resolve_op_profile_path",
    "find_hw_profile",
    "find_op_profile_path",
    "load_hw_profile",
    "load_op_profile",
    "balanced_expected_features",
    "select",
    "select_features",
    "select_matrix",
]
