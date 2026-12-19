"""L1 operator calibration for the Weave cost model (see costmodel.py).

For every candidate variant (GEMM tuples + L0-derived comm variants), measures
the real MegaMoE kernel on synthetic grid + communication-diversity routings and
fits the single non-negative p-norm roofline model (`costmodel.fit_roofline_group`).
No production routing is used here; validation lives in `tests/bench_costmodel_e2e.py`.

    python -m weave_moe.mega.costmodel_calibrate --model qwen3.8-2.4t --num-processes 4 \\
        --hw-profile ~/.cache/weave_moe/costmodel/hw__<hw_id>.json [--out op.json]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import costmodel as cm
from .config import (SCATTER_COMM, WeaveConfig, act_row_bytes, get_startup_env,
                     sm_fraction, static_legal)
from .fingerprint import default_mma_type, query_fingerprint, resolve_model_preset
from .v2 import buffer_kernel_base

BLACKWELL_TUPLES = [
    ("bm16", "16:8:128", None), ("bm32", "32:16:128", None), ("bm64", "64:16:128", None),
    ("bm80", "80:8:128", None), ("bm96", "96:16:128", "96:8:128"), ("bm128", "128:32:128", None),
    ("bm192", "192:32:128", None), ("bm240", "240:40:128", None),
]
BLACKWELL_NVFP4_TUPLES = [
    ("bm16", "16:8", None), ("bm32", "32:16", None), ("bm64", "64:16", None),
    ("bm96", "96:16", None), ("bm128", "128:32", None), ("bm192", "192:32", None),
]
BLACKWELL_BF16_TUPLES = [
    ("bm16", "16:8:256", None), ("bm32", "32:16:128", None), ("bm64", "64:16:128", None),
    ("bm80", "80:8:128", None), ("bm96", "96:16:128", None), ("bm128", "128:32:128", None),
    ("bm192", "192:32:128", None), ("bm240", "240:40:128", None),
]
HOPPER_TUPLES = [
    ("h16", "16", "16"), ("h32", "32", "32"), ("h32x64", "32", "64"),
    ("h64", "64", "64"), ("h128", "128", "128"),
]
CDNA3_EP8_TUPLES = [("a16", "16", "16"), ("a32", "32", "32"), ("a64", "64", "64")]
CDNA3_ADAPTIVE_BMS = (16, 32, 64, 128, 256)

# Disjoint holdout / reference evaluation splits (never shared with calibration).
HOLDOUT_S = (2048, 6144, 12288)
HOLDOUT_ROUTINGS = ("zipf:0.7", "zipf:1.2", "zipf:2.0")
REFERENCE_S = (1024, 4096, 8192, 16384)
REFERENCE_ROUTINGS = ("uniform", "skew", "zipf:1.0", "zipf:1.5", "concentrated", "spread")
# Off-grid synthetic k-hot-of-m token counts: divisible by EP in {1,2,4,8} and
# strictly disjoint from BOTH HOLDOUT_S and REFERENCE_S.
KHOT_CALIB_S = (512, 1536, 3072, 5120, 7680, 10240)


def _is_cdna3_adaptive(v: cm.Variant) -> bool:
    return v.env.get("WEAVE_ADAPT_BM") != "0"


def _canon_mma(mma_type: str) -> str:
    k = str(mma_type or "").strip().lower()
    return {"0": "fp8xfp4", "fp8xfp4": "fp8xfp4",
            "1": "fp4xfp4", "fp4xfp4": "fp4xfp4", "nvfp4": "fp4xfp4",
            "2": "fp8xfp8", "fp8xfp8": "fp8xfp8", "fp8": "fp8xfp8",
            "3": "bf16", "bf16": "bf16", "bf16xbf16": "bf16"}.get(k, k)


def _blackwell_tuples_for(mma_type: str):
    mma = _canon_mma(mma_type)
    if mma == "fp4xfp4":
        return BLACKWELL_NVFP4_TUPLES
    if mma == "bf16":
        return BLACKWELL_BF16_TUPLES
    return BLACKWELL_TUPLES


# Extended v2 knob combinations for Blackwell fp8xfp4 (derived from isolated ablation on v2
# base + L0 hardware curves: BK=256 mid-small tiles, L0 dispatch SM throttle, and safe 20-warp
# WEAVE_DISPATCH_WARPS=8 with <=60416 register pool and 4-chunk combine).
# Entry: (name, GEMM1, GEMM2, extra WEAVE_* env).
BLACKWELL_KNOB_COMBOS = [
    ("bm16+bk256", "16:8:256", "16:8:256", {}),
    ("bm32+bk256", "32:16:256", "32:16:256", {}),
    ("bm16+bk256+dw8", "16:8:256", "16:8:256", {"WEAVE_DISPATCH_WARPS": "8"}),
    ("bm16+bk256+d64", "16:8:256", "16:8:256", {"WEAVE_DISPATCH_ACTIVE_SMS": "64"}),
    # STORE_BM=24 (vs auto 40) overlaps the TMEM drain better on wide prefill tiles.
    ("bm240s24", "240:24:128", "240:24:128", {}),
]

# For the two shipped B300 EP2 shapes, hwp-free judge enumeration is taken from the same
# deploy document as the runtime below. A second hand-maintained list would drift again.


# Extended full-knob candidate set (H20 EP8): 17 measured extended-oracle combinations
# from scripts/h20_knobs_sweep.py coordinate descent (results/costmodel/knobs_h20/),
# combined with the 6-rung Hopper BM ladder (h_split, h16, h32, h32x64, h64, h128) = 23 variants.
HOPPER_KNOB_COMBOS = [
    ("h32x64+hbm+vh1+rp0+dd0", 32, 64,
     {"WEAVE_DEDUP_MODE": "0", "WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64",
      "WEAVE_REG_PULL_BYTES": "0", "WEAVE_SCATTER_OWNER": "comm_only",
      "WEAVE_SCATTER_STAGING": "hbm", "WEAVE_V_HEAD": "1"}),
    ("h32x64+hbm+vh64+rp0+dd0", 32, 64,
     {"WEAVE_DEDUP_MODE": "0", "WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64",
      "WEAVE_REG_PULL_BYTES": "0", "WEAVE_SCATTER_OWNER": "comm_only",
      "WEAVE_SCATTER_STAGING": "hbm", "WEAVE_V_HEAD": "64"}),
    ("h32x64+hbm+vh4096", 32, 64,
     {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64",
      "WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "hbm", "WEAVE_V_HEAD": "4096"}),
    ("h32x64+hbm+d64+vh512+rp2048", 32, 64,
     {"WEAVE_DISPATCH_ACTIVE_SMS": "64", "WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64",
      "WEAVE_REG_PULL_BYTES": "2048", "WEAVE_SCATTER_OWNER": "comm_only",
      "WEAVE_SCATTER_STAGING": "hbm", "WEAVE_V_HEAD": "512"}),
    ("h32x64+comm", 32, 64,
     {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64",
      "WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "smem"}),
    ("h32x64+comm+d48+vh1559+rp4096", 32, 64,
     {"WEAVE_DISPATCH_ACTIVE_SMS": "48", "WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64",
      "WEAVE_REG_PULL_BYTES": "4096", "WEAVE_SCATTER_OWNER": "comm_only",
      "WEAVE_SCATTER_STAGING": "smem", "WEAVE_V_HEAD": "1559"}),
    ("h32x64+hbm+k64+vh780+rp0", 32, 64,
     {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64", "WEAVE_REG_PULL_BYTES": "0",
      "WEAVE_SCATTER_ACTIVE_SMS": "64", "WEAVE_SCATTER_OWNER": "comm_only",
      "WEAVE_SCATTER_STAGING": "hbm", "WEAVE_V_HEAD": "780"}),
    ("h64+comm+d16+ws6_16+dd0", 64, 64,
     {"WEAVE_CU_WAVE_SPLIT": "6-16", "WEAVE_DEDUP_MODE": "0", "WEAVE_DISPATCH_ACTIVE_SMS": "16",
      "WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64",
      "WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "smem"}),
    ("h64+d64+vh512+ws7_8+rp0+dd0", 64, 64,
     {"WEAVE_CU_WAVE_SPLIT": "7-8", "WEAVE_DEDUP_MODE": "0", "WEAVE_DISPATCH_ACTIVE_SMS": "64",
      "WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64",
      "WEAVE_REG_PULL_BYTES": "0", "WEAVE_V_HEAD": "512"}),
    ("h32x64+hbm+vh256+dd0", 32, 64,
     {"WEAVE_DEDUP_MODE": "0", "WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64",
      "WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "hbm", "WEAVE_V_HEAD": "256"}),
    ("h32x64+hbm+vh1", 32, 64,
     {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64",
      "WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "hbm", "WEAVE_V_HEAD": "1"}),
    ("h128+comm", 128, 128,
     {"WEAVE_GEMM1_CONFIG": "128", "WEAVE_GEMM2_CONFIG": "128",
      "WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "smem"}),
    ("h32x64+hbm+dw8+d64+vh1559+rp0+dd0", 32, 64,
     {"WEAVE_DEDUP_MODE": "0", "WEAVE_DISPATCH_ACTIVE_SMS": "64", "WEAVE_DISPATCH_WARPS": "8",
      "WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64", "WEAVE_REG_PULL_BYTES": "0",
      "WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "hbm", "WEAVE_V_HEAD": "1559"}),
    ("h64+d64+vh512+ws7_32+dd0", 64, 64,
     {"WEAVE_CU_WAVE_SPLIT": "7-32", "WEAVE_DEDUP_MODE": "0", "WEAVE_DISPATCH_ACTIVE_SMS": "64",
      "WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64", "WEAVE_V_HEAD": "512"}),
    ("h32+vh780+ws7_32+rp2048+dd0", 32, 32,
     {"WEAVE_CU_WAVE_SPLIT": "7-32", "WEAVE_DEDUP_MODE": "0", "WEAVE_GEMM1_CONFIG": "32",
      "WEAVE_GEMM2_CONFIG": "32", "WEAVE_REG_PULL_BYTES": "2048", "WEAVE_V_HEAD": "780"}),
    ("h128+comm+sw8+ws7_8", 128, 128,
     {"WEAVE_CU_WAVE_SPLIT": "7-8", "WEAVE_GEMM1_CONFIG": "128", "WEAVE_GEMM2_CONFIG": "128",
      "WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "smem",
      "WEAVE_SCATTER_WARPS": "8"}),
    ("h128+comm+sw8+ws7_16", 128, 128,
     {"WEAVE_CU_WAVE_SPLIT": "7-16", "WEAVE_GEMM1_CONFIG": "128", "WEAVE_GEMM2_CONFIG": "128",
      "WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "smem",
      "WEAVE_SCATTER_WARPS": "8"}),
]


def _fp8_reg_pull_4w(hwp, row_bytes: int) -> int:
    """Preferred 4-warp register-pull chunk from L0 b_w curve: 4096B when divisible and
    at least as fast as the saturation floor, else hwp.reg_pull_bytes(4)."""
    if hwp is None:
        return 0
    q = hwp.reg_pull_bytes(4, row_bytes=row_bytes)
    if q <= 0:
        return 0
    if (row_bytes <= 0 or row_bytes % 4096 == 0) and hwp.b_w(4096) >= hwp.b_w(q):
        return 4096
    return q


def _b300_ep2_judge_dims(row_bytes: int, model_dims):
    # judge_moe.candidates passes per-rank E in model_dims and weight-row bytes separately.
    if int(row_bytes) == 8192 and (model_dims is None or int(model_dims[0]) == 256):
        return (512, 10, 8192, 2048)
    if int(row_bytes) == 7168 and (model_dims is None or int(model_dims[0]) == 448):
        return (896, 16, 7168, 3072)
    return model_dims


def _blackwell_knob_combos(ep: int, row_bytes: int, model_dims, hwp) -> List[cm.Variant]:
    out: List[cm.Variant] = []
    seen = set()
    for name, g1, g2, extra in BLACKWELL_KNOB_COMBOS:
        bm1, bm2 = cm.tuple_block_m(g1), cm.tuple_block_m(g2)
        if bm1 != bm2 or name in seen:
            continue
        env = {"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2, **extra}
        out.append(cm.Variant(name=name, env=env, block_m=bm1, block_m2=bm2))
        seen.add(name)
    if hwp is None:
        model_dims = _b300_ep2_judge_dims(row_bytes, model_dims)
    if hwp is None and model_dims is not None:
        E, K, H, I = (int(x) for x in model_dims)
        if (E, H) in ((512, 8192), (896, 7168)):
            from . import hwmodel as hm
            hw_id = "sm103_nvidia_b300_148sm_ep2"
            doc = hm.load_deploy_doc(hw_id, "fp8xfp4", kernel_base="v2")
            dims = dict(E=E, K=K, H=H, I=I, shared=0, mma_type="fp8xfp4",
                        ep=ep, kernel_base="v2")
            for v in hm.filter_legal_variants(hm.variants_from_doc(doc), dims, "blackwell"):
                if v.name not in seen:
                    out.append(v)
                    seen.add(v.name)
    if ep > 1 and hwp is not None:
        rp4 = _fp8_reg_pull_4w(hwp, row_bytes)
        d4 = hwp.dispatch_active_sms(4)
        # L0-derived 4-warp SM throttle on large tiles (avoids all-SM ingress contention)
        if 0 < d4 < hwp.num_sms:
            if rp4 > 0:
                for bname, g1, g2 in (("bm192", "192:32:128", "192:32:128"),
                                      ("bm240", "240:40:128", "240:40:128")):
                    bm = cm.tuple_block_m(g1)
                    name = f"{bname}+rp{rp4}+d{d4}"
                    if name in seen:
                        continue
                    out.append(cm.Variant(
                        name=name,
                        env={"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2,
                             "WEAVE_REG_PULL_BYTES": str(rp4),
                             "WEAVE_DISPATCH_ACTIVE_SMS": str(d4)},
                        block_m=bm, block_m2=bm))
                    seen.add(name)
            else:
                out.append(cm.Variant(
                    name=f"bm192+d{d4}",
                    env={"WEAVE_GEMM1_CONFIG": "192:32:128", "WEAVE_GEMM2_CONFIG": "192:32:128",
                         "WEAVE_DISPATCH_ACTIVE_SMS": str(d4)},
                    block_m=192, block_m2=192))
        # L0-derived 8-warp ingress (20-warp CTA with <=60416 reg pool, rp capped at 2048B)
        b_in_8 = hwp.b_in_gbps.get("8") or []
        b_in_4 = hwp.b_in_gbps.get("4") or []
        peak_8 = max((float(b) for _, b in b_in_8), default=0.0)
        peak_4 = max((float(b) for _, b in b_in_4), default=0.0)
        if peak_8 > 1.05 * peak_4:
            rp8 = 2048 if (row_bytes <= 0 or row_bytes % 2048 == 0) else 0
            d8 = hwp.dispatch_active_sms(8)
            dw_tag = f"+dw8+rp{rp8}" if rp8 else "+dw8"
            dw_env: Dict[str, str] = {"WEAVE_DISPATCH_WARPS": "8"}
            if rp8:
                dw_env["WEAVE_REG_PULL_BYTES"] = str(rp8)
            for bname, g1, g2 in (("bm64", "64:16:128", "64:16:128"),
                                  ("bm128", "128:32:128", "128:32:128"),
                                  ("bm192", "192:32:128", "192:32:128"),
                                  ("bm240", "240:40:128", "240:40:128")):
                bm = cm.tuple_block_m(g1)
                out.append(cm.Variant(
                    name=f"{bname}{dw_tag}",
                    env={"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2, **dw_env},
                    block_m=bm, block_m2=bm))
            if 0 < d8 < hwp.num_sms:
                out.append(cm.Variant(
                    name=f"bm192{dw_tag}+d{d8}",
                    env={"WEAVE_GEMM1_CONFIG": "192:32:128", "WEAVE_GEMM2_CONFIG": "192:32:128",
                         **dw_env, "WEAVE_DISPATCH_ACTIVE_SMS": str(d8)},
                    block_m=192, block_m2=192))
    return out


def variants_roofline(family: str, hw=None, hwp=None, ep: int = 1, row_bytes: int = 0,
                      only: str = "", mma_type: str = "", model_dims=None) -> List[cm.Variant]:
    """Roofline candidate set with empty base_env: full GEMM ladder under default comm {}
    plus backend-supported L0-derived comm options (+rp and extended knob combos on fp8xfp4,
    +d on fp4xfp4/bf16, +comm/+d on Hopper)."""
    keep = {x.strip() for x in only.split(",") if x.strip()}
    out: List[cm.Variant] = []
    mma = _canon_mma(mma_type)
    if family == "blackwell":
        tuples = _blackwell_tuples_for(mma)
        for name, g1, g2 in tuples:
            g2 = g2 or g1
            out.append(cm.Variant(name=name, env={"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2},
                                  block_m=cm.tuple_block_m(g1), block_m2=cm.tuple_block_m(g2)))
        if ep > 1:
            if mma == "bf16" and hwp is not None:
                q = hwp.reg_pull_bytes(4, row_bytes=row_bytes)
                if q > 0:
                    for name, g1, g2 in tuples:
                        bm = cm.tuple_block_m(g1)
                        if bm < 64:
                            continue
                        g2 = g2 or g1
                        out.append(cm.Variant(
                            name=f"{name}+rp{q}",
                            env={"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2,
                                 "WEAVE_REG_PULL_BYTES": str(q)},
                            block_m=bm, block_m2=cm.tuple_block_m(g2)))
            elif mma not in ("fp4xfp4", "bf16") and hwp is not None:
                q = _fp8_reg_pull_4w(hwp, row_bytes)
                if q > 0:
                    for name, g1, g2 in tuples:
                        bm = cm.tuple_block_m(g1)
                        g2 = g2 or g1
                        out.append(cm.Variant(
                            name=f"{name}+rp{q}",
                            env={"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2,
                                 "WEAVE_REG_PULL_BYTES": str(q)},
                            block_m=bm, block_m2=cm.tuple_block_m(g2)))
            if mma in ("fp4xfp4", "bf16"):
                d_sms = hwp.dispatch_active_sms(4) if (hwp is not None and hwp.b_in_gbps.get("4")) else 0
                if d_sms > 0:
                    for name, g1, g2 in tuples:
                        bm = cm.tuple_block_m(g1)
                        if bm < 64:
                            continue
                        g2 = g2 or g1
                        out.append(cm.Variant(
                            name=f"{name}+d{d_sms}",
                            env={"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2,
                                 "WEAVE_DISPATCH_ACTIVE_SMS": str(d_sms)},
                            block_m=bm, block_m2=cm.tuple_block_m(g2)))
        if mma not in ("fp4xfp4", "bf16"):
            out.extend(_blackwell_knob_combos(ep, row_bytes, model_dims, hwp))
    elif family == "hopper":
        out.append(cm.Variant(name="h_split", env={}, block_m=64, block_m2=64))
        for name, g1, g2 in HOPPER_TUPLES:
            out.append(cm.Variant(name=name, env={"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2},
                                  block_m=cm.tuple_block_m(g1), block_m2=cm.tuple_block_m(g2)))
        if ep > 1:
            for name, bm1, bm2, env in HOPPER_KNOB_COMBOS:
                rp = int(env.get("WEAVE_REG_PULL_BYTES", "0") or 0)
                if rp and row_bytes and row_bytes % rp:
                    continue
                out.append(cm.Variant(name=name, env=dict(env), block_m=bm1, block_m2=bm2))
    elif family == "cdna3":
        if hw is None or hw.ep != 8 or ep != 8:
            raise NotImplementedError("the cdna3 .co roofline candidate set requires EP8")
        for name, g1, g2 in CDNA3_EP8_TUPLES:
            out.append(cm.Variant(
                name=name,
                env={"WEAVE_ADAPT_BM": "0", "WEAVE_GEMM1_CONFIG": g1,
                     "WEAVE_GEMM2_CONFIG": g2},
                block_m=cm.tuple_block_m(g1), block_m2=cm.tuple_block_m(g2)))
        d_l0 = int(hwp.dispatch_active_sms(4)) if hwp is not None else 0
        if d_l0 <= 0:
            d_l0 = sm_fraction(0.2, hw)
        d_hi = sm_fraction(0.6, hw)
        s_hi = sm_fraction(0.8, hw)
        out.append(cm.Variant(
            name="f64",
            env={"WEAVE_ADAPT_BM": "0"},
            block_m=64, block_m2=64))
        out.append(cm.Variant(
            name="f64+sm0",
            env={"WEAVE_ADAPT_BM": "0", "WEAVE_SM0_STREAM_SCHED": "1",
                 "WEAVE_BN2_MODE": "128", "WEAVE_S2_NGROUP_MODE": "4"},
            block_m=64, block_m2=64))
        out.append(cm.Variant(
            name=f"f64+sm0+d{d_l0}",
            env={"WEAVE_ADAPT_BM": "0", "WEAVE_SM0_STREAM_SCHED": "1",
                 "WEAVE_BN2_MODE": "128", "WEAVE_S2_NGROUP_MODE": "4",
                 "WEAVE_DISPATCH_ACTIVE_SMS": str(d_l0),
                 "WEAVE_SCATTER_ACTIVE_SMS": str(s_hi)},
            block_m=64, block_m2=64))
        # Measured on MI308X EP8 real routes (qwen38max S16/128/1024): fixed BM=64 with
        # all 8 waves computing beats every other candidate at small/mid S (537/999/1718us
        # vs auto 588/1023/1807), because t_local < 8 otherwise leaves waves 4..7 out of the
        # GEMM and the combine tail dominates. auto+w0-8 keeps the adaptive plan, so it
        # cannot reach the same tile shape; the fixed-BM pairing was missing.
        out.append(cm.Variant(
            name="f64+w0-8",
            env={"WEAVE_ADAPT_BM": "0", "WEAVE_CU_WAVE_SPLIT": "0-8",
                 "WEAVE_DISPATCH_ACTIVE_SMS": str(d_hi)},
            block_m=64, block_m2=64))
        out.append(cm.Variant(name="auto", env={}, block_m=64, block_m2=64, adaptive_plan=True))
        out.append(cm.Variant(
            name="auto+sm0",
            env={"WEAVE_SM0_STREAM_SCHED": "1", "WEAVE_BN2_MODE": "128",
                 "WEAVE_DISPATCH_ACTIVE_SMS": str(d_l0),
                 "WEAVE_SCATTER_ACTIVE_SMS": str(s_hi)},
            block_m=64, block_m2=64, adaptive_plan=True))
        out.append(cm.Variant(
            name="auto+bn2",
            env={"WEAVE_BN2_MODE": "128", "WEAVE_S2_NGROUP_MODE": "4",
                 "WEAVE_CU_WAVE_SPLIT": "0-8", "WEAVE_SCATTER_OWNER": "epilogue_only",
                 "WEAVE_DISPATCH_ACTIVE_SMS": str(d_hi), "WEAVE_V_HEAD": "8"},
            block_m=64, block_m2=64, adaptive_plan=True))
        out.append(cm.Variant(
            name="auto+w0-8",
            env={"WEAVE_CU_WAVE_SPLIT": "0-8",
                 "WEAVE_DISPATCH_ACTIVE_SMS": str(d_hi)},
            block_m=64, block_m2=64, adaptive_plan=True))
    else:
        for name, g1, g2 in HOPPER_TUPLES:
            out.append(cm.Variant(name=name, env={"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2},
                                  block_m=cm.tuple_block_m(g1), block_m2=cm.tuple_block_m(g2)))
    if hwp is None:
        model_dims = _b300_ep2_judge_dims(row_bytes, model_dims)
    E = int(model_dims[0]) if model_dims is not None else 0
    out = [v for v in out if static_legal(v.env, family, ep, row_bytes=row_bytes,
                                          mma_type=mma_type, num_experts=E) is None]
    if keep:
        out = [v for v in out if v.name in keep]
    seen: set = set()
    uniq = []
    for v in out:
        if v.name in seen:
            continue
        seen.add(v.name)
        uniq.append(v)
    return uniq


def select_cdna3_adaptive_bm(variants: Sequence[cm.Variant],
                             meas: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    adaptive = [v for v in variants if _is_cdna3_adaptive(v)]
    if not adaptive:
        return None
    per_variant: Dict[str, Any] = {}
    for v in adaptive:
        points = [dict(feat=m["feat"], us=m["us"][v.name]) for m in meas if v.name in m.get("us", {})]
        if not points:
            continue
        fits = []
        for bm in CDNA3_ADAPTIVE_BMS:
            coef = cm.fit_variant_roofline(points, bm, bm, fit_flat=True)
            fits.append(dict(block_m=bm, rms_rel=coef["stats"]["rms_rel"],
                             max_abs_rel=coef["stats"]["max_abs_rel"]))
        best = min(fits, key=lambda fit: fit["rms_rel"])
        v.block_m = best["block_m"]
        v.block_m2 = best["block_m"]
        per_variant[v.name] = dict(virtual_block_m=best["block_m"], candidate_fits=fits)
    if not per_variant:
        return None
    primary = per_variant.get("auto") or next(iter(per_variant.values()))
    return dict(virtual_block_m=primary["virtual_block_m"],
                selection_metric="calibration_rms_rel",
                candidate_fits=primary["candidate_fits"],
                per_variant=per_variant)


def design(num_experts: int, num_topk: int, world: int, s_max: int) -> List[Dict[str, int]]:
    """(active experts per rank, rows per expert) grid: dense r sweep at largest legal active
    count, plus two lower active counts to separate T0 from the per-expert terms."""
    epr = num_experts // world

    def legal(a, r):
        return (a * world * r) % (num_topk * world) == 0 and a * world >= num_topk

    a_hi = max(a for a in range(1, epr + 1) if all(legal(a, r) for r in (1, 2, 3)))
    pts = []
    for r in (1, 2, 4, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 160, 192, 240, 256, 320, 384, 512):
        if legal(a_hi, r) and a_hi * world * r // num_topk <= s_max:
            pts.append(dict(a=a_hi, r=r))
    for frac, rs in ((0.5, (4, 32, 96, 192, 320)), (0.25, (8, 64, 256))):
        a = max(1, int(a_hi * frac))
        while a > 1 and not all(legal(a, r) for r in rs):
            a -= 1
        for r in rs:
            if legal(a, r) and a * world * r // num_topk <= s_max:
                pts.append(dict(a=a, r=r))
    return pts


def design_roofline(num_experts: int, num_topk: int, world: int, s_max: int,
                    mma_type: str = "fp8xfp4", family: str = "") -> List[Dict[str, Any]]:
    """Combined grid + communication-diversity calibration design for roofline fitting."""
    pts: List[Dict[str, Any]] = [dict(kind="grid", **p) for p in design(num_experts, num_topk, world, s_max)]
    epr = num_experts // world
    def _legal(a: int, r: int) -> bool:
        return (a * world * r) % (num_topk * world) == 0 and a * world >= num_topk
    a_hi = max(a for a in range(1, epr + 1) if all(_legal(a, r) for r in (1, 2, 3)))
    seen_grid = {(p["a"], p["r"]) for p in pts if p["kind"] == "grid"}
    # Synthetically cover near-empty tail blocks where BLOCK_M sits just below mean rows/expert.
    for r in (64, 96, 128, 192):
        if (a_hi, r) in seen_grid:
            pts.append(dict(kind="spread", a=a_hi, r=r, spread=int(math.ceil(math.sqrt(r)))))
    for r in (36, 68, 132):
        if (a_hi, r) not in seen_grid and _legal(a_hi, r) and a_hi * world * r // num_topk <= s_max:
            pts.append(dict(kind="grid", a=a_hi, r=r))
            seen_grid.add((a_hi, r))
    a_hot = max(1, -(-num_topk // world))
    if a_hot < a_hi and epr >= 4 * a_hot:
        step_r = num_topk // math.gcd(a_hot, num_topk)
        r_max = ((s_max * num_topk) // (a_hot * world) // step_r) * step_r
        for frac in (0.5, 1.0):
            r_h = (int(r_max * frac) // step_r) * step_r
            if (r_h >= 2048 and (a_hot, r_h) not in seen_grid
                    and _legal(a_hot, r_h) and a_hot * world * r_h // num_topk <= s_max):
                pts.append(dict(kind="grid", a=a_hot, r=r_h))
                seen_grid.add((a_hot, r_h))
    if family == "cdna3" and world > 1:
        # Decode coverage. The grid above walks a_hi (near-all experts active) plus
        # a_hi/2 and a_hi/4; the comm family starts at S=3072 and k_hot at S=512. Real
        # S=16/128 routes activate far fewer experts, so that whole region was extrapolated
        # and the fitted ranking there was 8-56% pessimistic, variant-dependently (measured
        # on MI308X EP8: auto+sm0 predicted best but 9-16% slower than auto). a must be a
        # multiple of K to stay legal for every r; the 8-wave fit filter (t_local >= 8)
        # bounds these from below at S = 8*world, and the held-out S stay untouched.
        for mult in (1, 2, 4):
            a_s = num_topk * mult
            if a_s > epr or a_s * world < num_topk:
                continue
            for r in (2, 4, 8, 16, 32):
                s = a_s * world * r // num_topk
                if (s // world >= 8 and s <= s_max and _legal(a_s, r)
                        and (a_s, r) not in seen_grid
                        and s not in HOLDOUT_S and s not in REFERENCE_S):
                    pts.append(dict(kind="grid", a=a_s, r=r))
                    seen_grid.add((a_s, r))
    if world > 1:
        epr = num_experts // world
        a_c = min(250, epr)
        trs = []
        t_hi = s_max // world
        # The two anchors collapse to a single rate whenever s_max // world == 1024,
        # which leaves the all-local-experts-active region (a == epr, the only region
        # the validation routings occupy) sampled at one size.  Add off-grid intermediate
        # rates; the fractions are chosen so world * t_r avoids HOLDOUT_S / REFERENCE_S.
        # CDNA3 only: on SM90 the extra low-load points flip h_split's 2-regime fit into
        # a bad local minimum (test_fit_roofline_group_skips_singleton_comm_pool).
        for t in (min(1024, t_hi), t_hi):
            if t > 0 and t not in trs and world * t <= s_max:
                trs.append(t)
        if family == "cdna3":
            for frac in (0.1875, 0.3125, 0.4375, 0.625, 0.8125):
                t = int(t_hi * frac)
                if t >= 8 and t not in trs and world * t <= s_max:
                    trs.append(t)
        trs.sort()
        for t_r in trs:
            pts.append(dict(kind="comm", a=a_c, t_r=t_r, kr=0))
            pts.append(dict(kind="comm", a=a_c, t_r=t_r, kr=num_topk))
            if a_c >= (num_topk + 1) // 2:
                pts.append(dict(kind="concentrated", a=a_c, t_r=t_r))
            # Hotspot points: same experts/rows/k_tiles range as the comm points above,
            # but one expert carries hot_pct% of the tokens, so hot_rows >> rows/experts.
            # Without these the `hot` coefficient is only identified where hot_rows equals
            # the mean, and every variant is mispredicted on skewed traffic.
            # A token hits an expert at most once, so the hot expert tops out at
            # rows/num_topk while the mean is rows/a_c: hot_pct must exceed
            # 100*num_topk/a_c for the hotspot to rise above the mean at all.
            if a_c > num_topk:
                for hp in (55, 90):
                    if hp * a_c > 100 * num_topk:
                        pts.append(dict(kind="skew", a=a_c, t_r=t_r, hot_pct=hp))
            # Rank imbalance: the hot rank carries >=2x (and ~3x) the mean row count.
            # fp4xfp4/bf16 and cdna3 add their own imbalanced points below; cover other paths here.
            if _canon_mma(mma_type) not in ("fp4xfp4", "bf16") and family != "cdna3":
                for mult in (2, 3):
                    kh = min(num_topk, -(-mult * num_topk // world))
                    if 0 < kh <= min(num_topk, a_c) and -(-(num_topk - kh) // (world - 1)) <= a_c:
                        pts.append(dict(kind="hotrank", a=a_c, t_r=t_r, k_hot=kh, hot_rank=0))
        # fp4/bf16: cover imbalanced per-rank rows (>2x average) and within-rank expert
        # tails with SYNTHETIC routings only (validation routing family and held-out
        # lengths stay disjoint from calibration).
        if _canon_mma(mma_type) in ("fp4xfp4", "bf16"):
            imb_trs: List[int] = []
            for t in (256, 1024, 2048, s_max // world):
                s = world * t
                if t > 0 and s <= s_max and s not in (2048, 6144, 12288) and t not in imb_trs:
                    imb_trs.append(t)
            for t_r in imb_trs:
                for hs in (0.50, 0.65):
                    pts.append(dict(kind="imbalanced", a=a_c, t_r=t_r,
                                    hot_share=hs, hot_expert_share=0.0))
                pts.append(dict(kind="imbalanced", a=a_c, t_r=t_r,
                                hot_share=0.40, hot_expert_share=0.25))
                # Round C: sweep the dedup ratio with the within-rank expert tail and push
                # concentration to 3.0x average rows, purely synthetic.
                for hs, he in ((0.75, 0.0), (0.65, 0.50), (0.50, 0.50),
                               (0.40, 0.65), (0.30, 0.65)):
                    pts.append(dict(kind="imbalanced", a=a_c, t_r=t_r,
                                    hot_share=hs, hot_expert_share=he))
    # Purely synthetic k-hot-of-m points: no natural or validation routing generator is used.
    # Covers the "many active experts + few very hot experts" regime across all 3 platforms
    # using off-grid S values strictly disjoint from HOLDOUT_S and REFERENCE_S.
    a_c = min(250, epr)
    if a_c >= 4:
        k_choices = sorted({k for k in (1, 2, 4) if k < a_c})
        if family == "cdna3":
            # CDNA3: replace legacy natural points with 16 purely synthetic k-hot-of-m points
            # spanning small/medium/large S (all t_local >= 64 -> 8-wave mode), active counts,
            # within-rank hot shares, and rank imbalance.
            khot_s_list = [s for s in (512, 1536, 3072, 7680, 10240)
                           if s <= s_max and s % world == 0 and (s // world) >= 8]
            a_half = max(4, a_c // 2)
            # Balanced ranks + varying (k, hot_share) at multiple S
            for s in khot_s_list:
                t_r = s // world
                for k_h, hs_e in ((k_choices[0], 0.50), (k_choices[min(1, len(k_choices) - 1)], 0.70)):
                    pts.append(dict(kind="k_hot", a=a_c, t_r=t_r, k_hot=k_h, hot_share=hs_e,
                                    hot_rank_share=None, hot_rank=0))
            # Combined rank imbalance + k-hot-of-m + half-active experts
            mid_s = [s for s in (1536, 3072, 7680) if s <= s_max and s % world == 0]
            hr_hi = round(min(0.45, max(2.2 / world, 0.28)), 3) if world > 1 else None
            for s in mid_s:
                t_r = s // world
                pts.append(dict(kind="k_hot", a=a_c, t_r=t_r,
                                k_hot=k_choices[-1], hot_share=0.80,
                                hot_rank_share=hr_hi, hot_rank=0))
                if a_half < a_c and a_half * world >= num_topk:
                    pts.append(dict(kind="k_hot", a=a_half, t_r=t_r,
                                    k_hot=min(2, a_half - 1), hot_share=0.65,
                                    hot_rank_share=hr_hi, hot_rank=0))
        else:
            # Blackwell & Hopper: targeted synthetic k-hot-of-m coverage (6-8 points)
            khot_s_list = [s for s in (1536, 3072, 7680)
                           if s <= s_max and s % world == 0]
            if not khot_s_list:
                khot_s_list = [s for s in KHOT_CALIB_S if s <= s_max and s % world == 0][:2]
            hr_hi = round(min(0.60, max(2.0 / world, 0.35)), 3) if world > 1 else None
            for idx_s, s in enumerate(khot_s_list):
                t_r = s // world
                k_h = k_choices[idx_s % len(k_choices)]
                hs_e = (0.50, 0.70, 0.85)[idx_s % 3]
                pts.append(dict(kind="k_hot", a=a_c, t_r=t_r, k_hot=k_h, hot_share=hs_e,
                                hot_rank_share=None, hot_rank=0))
                if world > 1:
                    k_h2 = k_choices[min(1, len(k_choices) - 1)]
                    pts.append(dict(kind="k_hot", a=a_c, t_r=t_r, k_hot=k_h2, hot_share=0.65,
                                    hot_rank_share=hr_hi, hot_rank=0))

    if family == "cdna3":
        for t_r, mult in ((384, 2), (1280, 3)):
            hs = min(num_topk, max(1, -(-mult * num_topk // world)))
            if hs <= epr and world * t_r <= s_max:
                pts.append(dict(kind="imbalanced", a=epr, t_r=t_r, hot_slots=hs))
    return pts


def build_calibration_topk(point: Dict[str, Any], num_experts: int, num_topk: int,
                           world: int, seed: int = 20261126) -> Tuple[List[List[int]], int, str, int]:
    """Build deterministic purely synthetic ``(topk, S, tag, weight_seed)`` for one calibration point.

    Never invokes ``workload.make_routing``, so calibration shares no routing generator
    with validation.
    """
    p = point
    kind = p["kind"]
    if kind == "k_hot":
        topk, s = cm.grid_topk_k_hot(
            num_experts, num_topk, world, p["a"], p["t_r"],
            p["k_hot"], p["hot_share"],
            hot_rank_share=p.get("hot_rank_share"),
            hot_rank=int(p.get("hot_rank", 0)),
        )
        hrs = p.get("hot_rank_share")
        hrs_tag = f"_r{hrs}" if hrs is not None else ""
        tag = f"khot_a{p['a']}_t{p['t_r']}_k{p['k_hot']}_h{p['hot_share']}{hrs_tag}"
        wseed = seed + 67 * p["t_r"] + 13 * p["k_hot"] + p["a"]
        return topk, s, tag, wseed
    if kind == "imbalanced":
        if "hot_slots" in p:
            topk, s = cm.grid_topk_imbalanced(num_experts, num_topk, world, p["a"], p["t_r"], p["hot_slots"])
            wseed = seed + 71 * p["t_r"] + p["hot_slots"]
            tag = f"imbal_a{p['a']}_t{p['t_r']}_hs{p['hot_slots']}"
            return topk, s, tag, wseed
        shares = [1.0 / world] * world
        shares[0] = float(p["hot_share"])
        for j in range(1, world):
            shares[j] = (1.0 - shares[0]) / (world - 1)
        topk, s = cm.grid_topk_imbalanced(num_experts, num_topk, world, p["a"], p["t_r"], shares,
                                          hot_expert_share=p.get("hot_expert_share", 0.0))
        tag = f"imb_a{p['a']}_t{p['t_r']}_h{p['hot_share']}_e{p.get('hot_expert_share', 0.0)}"
        wseed = seed + 53 * p["t_r"] + p["a"]
        return topk, s, tag, wseed
    if kind == "grid":
        topk, s = cm.grid_topk(num_experts, num_topk, world, p["a"], p["r"])
        return topk, s, f"grid_a{p['a']}_r{p['r']}", seed + 17 * p["r"] + p["a"]
    if kind == "spread":
        topk, s = cm.grid_topk_spread(num_experts, num_topk, world, p["a"], p["r"], p["spread"])
        return topk, s, f"spread_a{p['a']}_r{p['r']}_d{p['spread']}", seed + 59 * p["r"] + p["a"]
    if kind == "comm":
        topk, s = cm.grid_topk_comm(num_experts, num_topk, world, p["a"], p["t_r"], p["kr"])
        return topk, s, f"comm_a{p['a']}_t{p['t_r']}_kr{p['kr']}", seed + 31 * p["t_r"] + 7 * p["kr"] + p["a"]
    if kind == "concentrated":
        topk, s = cm.grid_topk_concentrated(num_experts, num_topk, world, p["a"], p["t_r"])
        return topk, s, f"conc_a{p['a']}_t{p['t_r']}", seed + 43 * p["t_r"] + p["a"]
    if kind == "skew":
        topk, s = cm.grid_topk_skew(num_experts, num_topk, world, p["a"], p["t_r"], p["hot_pct"])
        return topk, s, f"skew_a{p['a']}_t{p['t_r']}_h{p['hot_pct']}", seed + 59 * p["t_r"] + p["a"] + p["hot_pct"]
    if kind == "hotrank":
        topk, s = cm.grid_topk_hotrank(num_experts, num_topk, world, p["a"], p["t_r"], p["k_hot"], p["hot_rank"])
        return topk, s, f"hot_a{p['a']}_t{p['t_r']}_k{p['k_hot']}", seed + 59 * p["t_r"] + 7 * p["k_hot"] + p["a"]
    raise ValueError(f"unsupported calibration point kind: {kind!r}")


def l0_comm_bounds(hwp, hidden: int, dispatch_warps: int = 4, mma_type: str = "fp8xfp4") -> Dict[str, object]:
    """L0 reference lower bounds for exposed per-row ingress and egress."""
    mma = _canon_mma(mma_type)
    if mma == "fp4xfp4":
        row_in_bytes = float(hidden) * (0.5 + 1.0 / 16.0)
    elif mma == "bf16":
        row_in_bytes = 2.0 * float(hidden)
    else:
        row_in_bytes = float(hidden) * (1.0 + 1.0 / 32.0)
    row_out_bytes = 2.0 * float(hidden)
    w_key = str(dispatch_warps)
    pi_in = (round(row_in_bytes / (hwp.b_in(hwp.num_sms, dispatch_warps) * 1e3), 6)
             if (hwp is not None and hwp.b_in_gbps.get(w_key)) else None)
    pi_out = (round(row_out_bytes / (hwp.b_out(hwp.num_sms, dispatch_warps) * 1e3), 6)
              if (hwp is not None and hwp.b_out_gbps.get(w_key)) else None)
    return dict(row_in_bytes=int(round(row_in_bytes)), row_out_bytes=int(round(row_out_bytes)),
                pi_lb_in_us=pi_in, pi_lb_out_us=pi_out)


def resolve_hf_moe_shape(path_or_dir: str) -> Tuple[int, int, int, int, str]:
    """Parse ``(E, K, H, I, label)`` from a HuggingFace model directory or ``config.json``."""
    import json
    p = Path(path_or_dir).expanduser()
    cfg_path = p / "config.json" if p.is_dir() else p
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        cfg = {**cfg, **cfg["text_config"]}
    E = cfg.get("num_experts") or cfg.get("n_routed_experts") or cfg.get("num_local_experts")
    K = cfg.get("num_experts_per_tok") or cfg.get("top_k") or cfg.get("moe_top_k")
    H = cfg.get("hidden_size")
    I = cfg.get("moe_intermediate_size") or cfg.get("intermediate_size")
    if not all(isinstance(v, int) and v > 0 for v in (E, K, H, I)):
        raise ValueError(f"Could not extract (E, K, H, I) from {cfg_path}: got E={E}, K={K}, H={H}, I={I}")
    label = str(cfg.get("model_type") or cfg_path.parent.name or "hf_moe")
    return int(E), int(K), int(H), int(I), label


def _resolve_shape_from_args(args) -> Tuple[int, int, int, int, str]:
    if getattr(args, "hf_config", None):
        return resolve_hf_moe_shape(args.hf_config)
    if getattr(args, "model", None):
        E, K, H, I = resolve_model_preset(args.model)
        return E, K, H, I, str(args.model)
    vals = (getattr(args, "num_experts", None), getattr(args, "top_k", None),
            getattr(args, "hidden_size", None), getattr(args, "intermediate_size", None))
    if all(v is not None for v in vals):
        E, K, H, I = (int(v) for v in vals)
        return E, K, H, I, f"E{E}_K{K}_H{H}_I{I}"
    raise ValueError(
        "Provide --model, --hf-config, or all four of "
        "--num-experts/--top-k/--hidden-size/--intermediate-size"
    )


def _phase_measurements(timer, arm_names: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Return one complete phase document per measured arm, failing closed on gaps."""
    keys = ("route_plan_us", "gemm1_us", "gemm2_us", "combine_us", "total_us")
    phases = getattr(timer, "last_phases", None)
    if phases is None or len(phases) != len(arm_names):
        raise RuntimeError("CDNA3 calibration requires one captured phase view per arm")
    out: Dict[str, Dict[str, float]] = {}
    for name, view in zip(arm_names, phases):
        if not isinstance(view, dict) or any(key not in view for key in keys):
            raise RuntimeError(f"CDNA3 calibration arm {name} has incomplete phase capture")
        vals = {key: float(view[key]) for key in keys}
        if any(not math.isfinite(value) or value < 0.0 for value in vals.values()) or vals["total_us"] <= 0.0:
            raise RuntimeError(f"CDNA3 calibration arm {name} has invalid phase capture: {vals}")
        out[name] = {key: round(value, 3) for key, value in vals.items()}
    return out


def worker(local_rank: int, args):
    import torch
    import torch.distributed as dist
    from weave_moe.utils.dist import init_dist
    from .workload import MoEWorkload, Timer, _all_reduce_scalar, _cos

    nprocs = int(getattr(args, "ep", None) or args.num_processes)
    rank, world, group = init_dist(local_rank, nprocs)
    hw = query_fingerprint(world)
    fam = hw.family
    from .precision import canonical_precision, check_shape_precision_supported
    E, K, H, I, model_label = _resolve_shape_from_args(args)
    prec_arg = getattr(args, "precision", None) or getattr(args, "mma_type", "auto")
    mma = (default_mma_type(fam) if prec_arg in (None, "", "auto")
           else canonical_precision(prec_arg))
    shape_err = check_shape_precision_supported(E, K, H, I, mma, fam, world)
    if shape_err:
        raise ValueError(f"Unsupported calibration shape/precision for {model_label}: {shape_err}")
    if args.hw_profile:
        hwp = cm.load_hw_profile(args.hw_profile)
    else:
        hwp = cm.find_hw_profile(hw.hw_id, override_dir=get_startup_env().costmodel_dir)
    row_bytes = act_row_bytes(H, mma)
    base: Dict[str, str] = {}
    variants = variants_roofline(fam, hw=hw, hwp=hwp, ep=world, row_bytes=row_bytes,
                                 only=args.only, mma_type=mma, model_dims=(E, K, H, I))

    n_candidates = len(variants)
    legal = []
    for v in variants:
        why = static_legal({**base, **v.env}, fam, ep=world, row_bytes=row_bytes, mma_type=mma,
                           num_experts=E)
        if why:
            if rank == 0:
                print(f"[cm-calib] drop {v.name}: {why}")
        else:
            legal.append(v)
    variants = legal
    if not variants:
        raise ValueError(
            f"no candidate variant for E={E} K={K} H={H} I={I} mma={mma} ep={world}: "
            f"static_legal rejected all {n_candidates} candidates"
        )
    log = print if rank == 0 else (lambda *a, **k: None)
    s_max = args.buffer_s
    if fam == "cdna3":
        from .amd_ep8 import AMDEP8Timer, AMDEP8Workload
        if world != 8:
            raise ValueError("cdna3 .co calibration requires EP8")
        wl = AMDEP8Workload(group, hw, E, K, H, I, mma, (s_max + world - 1) // world, seed=args.seed)
        timer = AMDEP8Timer(wl, rounds=args.rounds, capture_phases=True)
    else:
        wl = MoEWorkload(group, hw, E, K, H, I, mma, (s_max + world - 1) // world, seed=args.seed)
        timer = Timer(wl, "graph" if fam == "blackwell" else "eager", rounds=args.rounds)
    pts = design_roofline(E, K, world, s_max, mma_type=mma, family=fam)
    log(f"[cm-calib] {hw.hw_id} {model_label} design=roofline "
        f"variants={[v.name for v in variants]} points={len(pts)}")

    def set_point(p):
        topk, s, tag, seed = build_calibration_topk(p, E, K, world, seed=args.seed)
        ti = torch.as_tensor(topk, dtype=torch.int64)
        g = torch.Generator().manual_seed(seed)
        w = torch.softmax(torch.randn((s, K), generator=g, device="cpu"), dim=-1).float()
        timer.drop()
        wl.set_inputs(s, tag, topk=ti, weights=w)
        return topk, s

    # Guard: compile + accuracy of every variant on a mid-size point using explicit WeaveConfig.
    set_point(pts[len(pts) // 2])
    rows_ref = torch.arange(min(64, wl.tokens), device="cuda")
    ref = wl.reference_rows(rows_ref)
    if fam == "cdna3":
        wl.prebuild([{**base, **v.env} for v in variants], [v.name for v in variants])
    ok_vars, skipped = [], []
    for v in variants:
        cfg = WeaveConfig.from_env({**base, **v.env}, allow_extra=(fam == "cdna3"))
        ok, why = 1.0, ""
        try:
            wl.y.zero_()
            wl.launch(config=cfg)
            torch.cuda.synchronize()
            cos = _cos(wl.y[:rows_ref.numel()], ref)
            fin = bool(torch.isfinite(wl.y).all())
            dev_err = wl.device_error() if fam == "cdna3" else 0
            if not (fin and cos > args.cos_gate and dev_err == 0):
                ok, why = 0.0, f"accuracy cos={cos:.5f} finite={fin} device_error={dev_err}"
        except Exception as exc:
            ok, why = 0.0, f"{type(exc).__name__}: {str(exc)[:200]}"
        if _all_reduce_scalar(ok, "min", group) >= 1.0:
            ok_vars.append(v)
        else:
            skipped.append(dict(variant=v.name, reason=why or "failed on another rank"))
            log(f"[cm-calib]   skip {v.name}: {why}")
    variants = ok_vars
    if not variants:
        raise ValueError(
            f"no candidate variant survived compile/accuracy gate for "
            f"E={E} K={K} H={H} I={I} mma={mma} ep={world} (cos_gate={args.cos_gate}): "
            + "; ".join(f"{s['variant']}: {s['reason']}" for s in skipped)
        )
    all_bms = sorted(
        {int(v.block_m) for v in variants} | {v.bm2() for v in variants}
        | (set(CDNA3_ADAPTIVE_BMS) if fam == "cdna3" and any(_is_cdna3_adaptive(v) for v in variants) else set())
    )
    if fam == "cdna3":
        arms = [{**base, **v.env} for v in variants] + [dict(base), {}]
        arm_names = [v.name for v in variants] + ["hw_default", "compiled_default"]
        wl.prebuild(arms, arm_names)
    else:
        arms = [WeaveConfig.from_env({**base, **v.env}) for v in variants] + [WeaveConfig()]
        arm_names = [v.name for v in variants] + ["compiled_default"]

    # Measurements
    meas = []
    t_start = time.time()
    for p in pts:
        topk, s = set_point(p)
        times = timer.measure_set(arms)
        feats = cm.features_from_topk(topk, E, world, all_bms)
        feat = max(feats, key=lambda f: (f["rows"], f.get("r_in", 0), f.get("hot_rows", 0),
                                         sum(f["k_tiles"].values())))
        row = dict(p, S=s, feat=feat, us={n: round(t, 3) for n, t in zip(arm_names, times)})
        if fam == "cdna3":
            row["phases"] = _phase_measurements(timer, arm_names)
        meas.append(row)
        log(f"[cm-calib] {p['kind']:12s} a={p.get('a', 0):4d} S={s:6d} " +
            " ".join(f"{n}={t:8.1f}" for n, t in zip(arm_names, times)))

    # Fit (single canonical roofline model)
    legacy_adaptive = [v for v in variants if not getattr(v, "adaptive_plan", False)]
    adaptive_fit = select_cdna3_adaptive_bm(legacy_adaptive, meas) if fam == "cdna3" else None
    flat_vars = None
    cm.fit_roofline_group(variants, meas, flat_variants=flat_vars,
                          family=fam, model_dims=(E, K, H, I))
    for v in variants:
        log(f"[cm-calib] fit {v.name:14s} BM={v.block_m:3d}/{v.bm2():3d} "
            f"T0={v.t0_us:6.2f} tau={v.tau_us:6.3f} tx1={v.tau_extra_us:6.3f} "
            f"gam={v.gamma_us*1e3:5.2f}ns psi={v.psi_us*1e3:5.2f}ns dup={v.dup_us*1e3:5.2f}ns "
            f"imb={v.imbal_us*1e3:5.2f}ns hot={v.hot_us*1e3:5.2f}ns flat={v.flat_us*1e3:5.2f}ns "
            f"cr={v.comp_row_us*1e3:5.2f}ns span={v.span_us:5.2f} "
            f"reg={v.regime_max_load:4.1f} inv_p={v.overlap_inv_p:.2f} rms={v.fit['rms_rel']*100:4.2f}%")
    if rank == 0:
        if mma == "fp4xfp4":
            we = 3 * H * I * (0.5 + 1 / 16)
        elif mma == "bf16":
            we = 3 * H * I * 2.0
        elif fam == "blackwell":
            we = 3 * H * I * (0.5 + 1 / 32)
        else:
            we = 3 * H * I * (1 + 4 / 128 / 128)
        method = dict(
            design="roofline", points=meas, skipped=skipped, timing=timer.mode, rounds=args.rounds,
            weight_pass_lower_bound_us=(round(we / (hwp.b_hbm_gbps * 1e3), 4) if hwp else None),
            # provenance label only: basename, never a host-specific absolute path
            hw_profile=(Path(args.hw_profile).name if args.hw_profile else ""),
            wall_s=round(time.time() - t_start, 1),
            created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            base_env_policy="empty (comm knobs are per-step variants)",
            **l0_comm_bounds(hwp, H, mma_type=mma),
        )
        if fam == "cdna3":
            method["runtime"] = "precompiled gfx942 .co; immutable content-keyed artifacts"
            if adaptive_fit is not None:
                method["adaptive_candidate"] = adaptive_fit
            plan_names = [v.name for v in variants if getattr(v, "adaptive_plan", False)]
            if plan_names:
                method["adaptive_plan_variants"] = plan_names
                method["adaptive_plan_rule"] = (
                    "inner BM<=64 MFMA loop (k_tiles[64]) + greedy tile ladder "
                    "(plan_tiles from direct_gather_and_greedy_tiles.hpp) + per-rank comp_row_us "
                    "+ Graham single-CU straggler span_us + global combine mean_rows")
            method["amd_artifacts"] = {name: wl.artifacts[name] for name in arm_names}
        prof = cm.OpProfile(
            hw_id=hw.hw_id,
            model=dict(E=E, K=K, H=H, I=I, shared=0, mma_type=mma, ep=world,
                       kernel_base=buffer_kernel_base(wl.buffer)),
            base_env=base, variants=variants, method=method)
        startup = get_startup_env()
        out = Path(args.out) if args.out else cm.op_profile_path(
            hw.hw_id, E, K, H, I, 0, mma,
            override_file=startup.costmodel_file, override_dir=startup.costmodel_dir)
        cm.save_json(prof.to_dict(), out)
        log(f"[cm-calib] wrote {out}")
    dist.barrier(group=group)
    del wl
    dist.destroy_process_group()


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
