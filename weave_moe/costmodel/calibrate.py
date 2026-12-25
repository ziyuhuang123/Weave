"""L1 operator calibration for the Weave cost model (see model.py).

For every candidate variant (GEMM tuples + L0-derived comm variants), measures
the real MegaMoE kernel on synthetic grid + communication-diversity routings and
fits the single non-negative p-norm roofline model (`model.fit_roofline_group`).
No production routing is used here; validation lives in the golden/holdout cost-model tests.

    python -m weave_moe.costmodel.calibrate --model qwen3.8-2.4t --num-processes 4 \\
        --hw-profile ~/.cache/weave_moe/costmodel/hw__<hw_id>.json [--out op.json]
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import model as cm
from ..mega.config import SCATTER_COMM  # noqa: F401
from ._calibrate_design import (  # noqa: F401
    _G32_64,
    _G64_64,
    _G128,
    _HBM,
    _COMM,
    _32H,
    _32D,
    _64D,
    BLACKWELL_BF16_TUPLES,
    BLACKWELL_KNOB_COMBOS,
    BLACKWELL_NVFP4_TUPLES,
    BLACKWELL_TUPLES,
    CDNA3_ADAPTIVE_BMS,
    CDNA3_EP8_TUPLES,
    HOLDOUT_ROUTINGS,
    HOLDOUT_S,
    HOPPER_KNOB_COMBOS,
    HOPPER_TUPLES,
    KHOT_CALIB_S,
    REFERENCE_ROUTINGS,
    REFERENCE_S,
    _b300_ep2_judge_dims,
    _blackwell_knob_combos,
    _blackwell_tuples_for,
    _canon_mma,
    _fp8_reg_pull_4w,
    _is_cdna3_adaptive,
    design,
    design_roofline,
    select_cdna3_adaptive_bm,
    sm_fraction,
    static_legal,
    variants_roofline,
)
from ._calibrate_worker import (  # noqa: F401
    WeaveConfig,
    _phase_measurements,
    _resolve_shape_from_args,
    act_row_bytes,
    buffer_kernel_base,
    build_calibration_topk,
    default_mma_type,
    get_startup_env,
    l0_comm_bounds,
    query_fingerprint,
    resolve_hf_moe_shape,
    resolve_model_preset,
    worker,
)
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="model preset name or E.._K.._H.._I.. tuple")
    ap.add_argument("--hf-config", default=None, help="HuggingFace model directory or config.json")
    ap.add_argument("--num-experts", type=int, default=None)
    ap.add_argument("--top-k", "--num-topk", dest="top_k", type=int, default=None)
    ap.add_argument("--hidden-size", "--hidden", dest="hidden_size", type=int, default=None)
    ap.add_argument("--intermediate-size", "--intermediate-hidden", dest="intermediate_size", type=int, default=None)
    ap.add_argument("--mma-type", default="auto",
                    help="precision backend (auto, fp8xfp4, fp4xfp4/nvfp4, bf16/bf16xbf16, fp8xfp8)")
    ap.add_argument("--precision", default=None, help="alias for --mma-type")
    ap.add_argument("--num-processes", type=int, default=4)
    ap.add_argument("--ep", type=int, default=None, help="alias for --num-processes")
    ap.add_argument("--design", default="roofline", choices=("roofline",),
                    help="calibration design (only measured roofline is supported)")
    ap.add_argument("--hw-profile", default="", help="L0 profile (gives comm candidates and weight-pass bound)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default="", help="comma list of variant names")
    ap.add_argument("--buffer-s", type=int, default=8192)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--cos-gate", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=20261126)
    args = ap.parse_args(argv)
    nprocs = int(args.ep or args.num_processes)
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=nprocs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
