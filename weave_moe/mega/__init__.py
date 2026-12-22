# ==============================================================================
# Weave 运行时配置、精度检查与路由统计公共子包（NVIDIA / AMD 共用）
# ==============================================================================
"""Shared runtime shell for Weave MegaMoE.

Backend implementations live in :mod:`weave_moe.backends.nv` and
:mod:`weave_moe.backends.amd`; the unified cost model lives in
:mod:`weave_moe.costmodel`.  This module keeps the historical import surface working
as thin backward-compatible re-exports.
"""
from __future__ import annotations

import sys as _sys
import types as _types

from .. import _C
from ..backends.nv import *  # noqa: F401,F403
from ..backends.nv import (  # explicit private/compat names
    SymmBuffer, SymmBufferV2, SM90SymmBuffer, Gfx942Ep8Buffer,
    weave_mega_moe, precompile_mega_moe_variants,
    transform_weights_for_mega_moe, transform_weights_for_mega_moe_sm90,
    transform_weights_for_mega_moe_gfx942, transform_weights_for_mega_moe_v2,
    get_symm_buffer_for_mega_moe, create_sm100_symm_buffer,
    get_symm_buffer_for_sm90_mega_moe, get_symm_buffer_for_gfx942_ep8,
    get_symm_buffer_for_gfx942_mega_moe,
    fp8_fp4_mega_moe, bf16_mega_moe, fp4_fp4_mega_moe, fp8_mega_moe,
    gfx942_fp8_mega_moe, fp8_fp4_mega_moe_v2, nvfp4_mega_moe_v2,
    get_block_m_for_mega_moe_v2, weave_kernel_base, weave_use_v2,
    _normalize_kernel_base,
    get_weave_knob_schema, get_weave_knob_names, get_weave_knob_defaults,
    WEAVE_KNOBS as WEAVE_KNOBS,
)
from ..backends.nv import (  # private helpers the historical surface exposed
    _TRANSFORM_CHUNK_BYTES, _interleave_weights, _transpose_sf_for_utccp,
    _nvfp4_layout_key, _validate_sm90_topk_distinct, _weave_dispatch,
    _precision, _selector, _amd_ep8, _v2,
)
from ..backends.nv import v2 as v2  # noqa: F401
from ..backends.amd import runtime as amd_ep8  # noqa: F401
from ..backends.amd import amd_co  # noqa: F401
from ..costmodel import model as costmodel  # noqa: F401
from ..costmodel import calibrate as costmodel_calibrate  # noqa: F401
from ..costmodel import explain as explain  # noqa: F401
from ..costmodel import gemmcurve as gemmcurve  # noqa: F401
from ..costmodel import hwprobe as hwprobe  # noqa: F401
from ..costmodel import selector as selector  # noqa: F401
from ..costmodel import model as hwmodel  # noqa: F401
from ..costmodel import model as sb_amd  # noqa: F401
from ..costmodel import model as sbtable  # noqa: F401
from ..costmodel import model as sbmodel  # noqa: F401
from ..costmodel import explain as explain_op  # noqa: F401
from ..costmodel import calibrate as recalibrate  # noqa: F401
from ..mega import config, features, fingerprint, agreement, knobs, precision, periodic, workload  # noqa: F401

# Lightweight compatibility module for the retired measured-table path.  The clean
# V5 cost model has no measured overlay table; these hooks always report "inactive".
_measured = _types.ModuleType("weave_moe.mega.measured")
_measured.active = lambda loaded=None: False
_measured.table_for = lambda loaded=None: None
_measured.select = lambda *a, **k: None
_measured.no_sample = lambda *a, **k: None
_measured.unwrap = lambda m=None: (None, None, None)
_measured.routing_summary = lambda *a, **k: None
_measured.set_enabled = lambda *a, **k: None
_measured.set_search_dirs = lambda *a, **k: None
_measured.has_cpp_measured_selector = lambda *a, **k: False
_measured.F_ROWS = 0
measured = _measured

for _name, _mod in {
    "costmodel": costmodel,
    "costmodel_calibrate": costmodel_calibrate,
    "hwmodel": hwmodel,
    "gemmcurve": gemmcurve,
    "hwprobe": hwprobe,
    "selector": selector,
    "explain": explain,
    "explain_op": explain_op,
    "sb_amd": sb_amd,
    "sbtable": sbtable,
    "sbmodel": sbmodel,
    "measured": measured,
    "v2": v2,
    "amd_ep8": amd_ep8,
    "amd_co": amd_co,
    "recalibrate": recalibrate,
}.items():
    _sys.modules.setdefault(f"weave_moe.mega.{_name}", _mod)

from ..costmodel.model import (  # noqa: F401,E402
    HwProfile as WeaveHwProfile,
    OpProfile as WeaveOpProfile,
    Variant as WeaveCostModelVariant,
    Prediction as WeaveCostModelPrediction,
    load_hw_profile as load_weave_hw_profile,
    load_op_profile as load_weave_op_profile,
    select as weave_select_costmodel,
    select_features as weave_select_costmodel_features,
)
