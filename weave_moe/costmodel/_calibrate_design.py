"""Roofline candidate sets and synthetic calibration designs for L1 calibration."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

from . import model as cm
from ..mega.config import sm_fraction, static_legal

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
HOPPER_TUPLES = [("h16", "16", "16"), ("h32", "32", "32"), ("h32x64", "32", "64"),
                 ("h64", "64", "64"), ("h128", "128", "128")]
CDNA3_EP8_TUPLES = [("a16", "16", "16"), ("a32", "32", "32"), ("a64", "64", "64")]
CDNA3_ADAPTIVE_BMS = (16, 32, 64, 128, 256)
# Disjoint holdout / reference evaluation splits (never shared with calibration).
HOLDOUT_S = (2048, 6144, 12288)
HOLDOUT_ROUTINGS = ("zipf:0.7", "zipf:1.2", "zipf:2.0")
REFERENCE_S = (1024, 4096, 8192, 16384)
REFERENCE_ROUTINGS = ("uniform", "skew", "zipf:1.0", "zipf:1.5", "concentrated", "spread")
# Off-grid synthetic k-hot-of-m token counts, disjoint from both splits above.
KHOT_CALIB_S = (512, 1536, 3072, 5120, 7680, 10240)

# Extended v2 knob combinations for Blackwell fp8xfp4 (name, GEMM1, GEMM2, extra env).
BLACKWELL_KNOB_COMBOS = [
    ("bm16+bk256", "16:8:256", "16:8:256", {}),
    ("bm32+bk256", "32:16:256", "32:16:256", {}),
    ("bm16+bk256+dw8", "16:8:256", "16:8:256", {"WEAVE_DISPATCH_WARPS": "8"}),
    ("bm16+bk256+d64", "16:8:256", "16:8:256", {"WEAVE_DISPATCH_ACTIVE_SMS": "64"}),
    # STORE_BM=24 (vs auto 40) overlaps the TMEM drain better on wide prefill tiles.
    ("bm240s24", "240:24:128", "240:24:128", {}),
]

# Extended full-knob candidate set (H20 EP8): 17 oracle combos + 6-rung Hopper BM ladder.
_G32_64 = {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64"}
_G64_64 = {"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64"}
_G128 = {"WEAVE_GEMM1_CONFIG": "128", "WEAVE_GEMM2_CONFIG": "128"}
_HBM = {"WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "hbm"}
_COMM = {"WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "smem"}
_32H = {**_G32_64, **_HBM}
_32D = {**_32H, "WEAVE_DEDUP_MODE": "0"}
_64D = {**_G64_64, "WEAVE_DEDUP_MODE": "0"}
HOPPER_KNOB_COMBOS = [
    ("h32x64+hbm+vh1+rp0+dd0", 32, 64, {**_32D, "WEAVE_REG_PULL_BYTES": "0", "WEAVE_V_HEAD": "1"}),
    ("h32x64+hbm+vh64+rp0+dd0", 32, 64, {**_32D, "WEAVE_REG_PULL_BYTES": "0", "WEAVE_V_HEAD": "64"}),
    ("h32x64+hbm+vh4096", 32, 64, {**_32H, "WEAVE_V_HEAD": "4096"}),
    ("h32x64+hbm+d64+vh512+rp2048", 32, 64,
     {**_32H, "WEAVE_DISPATCH_ACTIVE_SMS": "64", "WEAVE_REG_PULL_BYTES": "2048", "WEAVE_V_HEAD": "512"}),
    ("h32x64+comm", 32, 64, {**_G32_64, **_COMM}),
    ("h32x64+comm+d48+vh1559+rp4096", 32, 64,
     {**_G32_64, **_COMM, "WEAVE_DISPATCH_ACTIVE_SMS": "48", "WEAVE_REG_PULL_BYTES": "4096",
      "WEAVE_V_HEAD": "1559"}),
    ("h32x64+hbm+k64+vh780+rp0", 32, 64,
     {**_32H, "WEAVE_REG_PULL_BYTES": "0", "WEAVE_SCATTER_ACTIVE_SMS": "64", "WEAVE_V_HEAD": "780"}),
    ("h64+comm+d16+ws6_16+dd0", 64, 64,
     {**_64D, **_COMM, "WEAVE_CU_WAVE_SPLIT": "6-16", "WEAVE_DISPATCH_ACTIVE_SMS": "16"}),
    ("h64+d64+vh512+ws7_8+rp0+dd0", 64, 64,
     {**_G64_64, "WEAVE_CU_WAVE_SPLIT": "7-8", "WEAVE_DEDUP_MODE": "0", "WEAVE_DISPATCH_ACTIVE_SMS": "64",
      "WEAVE_REG_PULL_BYTES": "0", "WEAVE_V_HEAD": "512"}),
    ("h32x64+hbm+vh256+dd0", 32, 64, {**_32D, "WEAVE_V_HEAD": "256"}),
    ("h32x64+hbm+vh1", 32, 64, {**_32H, "WEAVE_V_HEAD": "1"}),
    ("h128+comm", 128, 128, {**_G128, **_COMM}),
    ("h32x64+hbm+dw8+d64+vh1559+rp0+dd0", 32, 64,
     {**_32D, "WEAVE_DISPATCH_ACTIVE_SMS": "64", "WEAVE_DISPATCH_WARPS": "8", "WEAVE_REG_PULL_BYTES": "0",
      "WEAVE_V_HEAD": "1559"}),
    ("h64+d64+vh512+ws7_32+dd0", 64, 64,
     {**_64D, "WEAVE_CU_WAVE_SPLIT": "7-32", "WEAVE_DISPATCH_ACTIVE_SMS": "64", "WEAVE_V_HEAD": "512"}),
    ("h32+vh780+ws7_32+rp2048+dd0", 32, 32,
     {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "32", "WEAVE_CU_WAVE_SPLIT": "7-32",
      "WEAVE_DEDUP_MODE": "0", "WEAVE_REG_PULL_BYTES": "2048", "WEAVE_V_HEAD": "780"}),
    ("h128+comm+sw8+ws7_8", 128, 128, {**_G128, **_COMM, "WEAVE_CU_WAVE_SPLIT": "7-8", "WEAVE_SCATTER_WARPS": "8"}),
    ("h128+comm+sw8+ws7_16", 128, 128, {**_G128, **_COMM, "WEAVE_CU_WAVE_SPLIT": "7-16", "WEAVE_SCATTER_WARPS": "8"}),
]


def _is_cdna3_adaptive(v: cm.Variant) -> bool:
    return v.env.get("WEAVE_ADAPT_BM") != "0"


def _canon_mma(mma_type: str) -> str:
    k = str(mma_type or "").strip().lower()
    return {"0": "fp8xfp4", "fp8xfp4": "fp8xfp4", "1": "fp4xfp4", "fp4xfp4": "fp4xfp4",
            "nvfp4": "fp4xfp4", "2": "fp8xfp8", "fp8xfp8": "fp8xfp8", "fp8": "fp8xfp8",
            "3": "bf16", "bf16": "bf16", "bf16xbf16": "bf16"}.get(k, k)


def _blackwell_tuples_for(mma_type: str):
    mma = _canon_mma(mma_type)
    return {"fp4xfp4": BLACKWELL_NVFP4_TUPLES, "bf16": BLACKWELL_BF16_TUPLES}.get(mma, BLACKWELL_TUPLES)


def _fp8_reg_pull_4w(hwp, row_bytes: int) -> int:
    """Preferred 4-warp register-pull chunk from L0 b_w curve: 4096B when divisible and
    at least as fast as the saturation floor, else hwp.reg_pull_bytes(4)."""
    q = 0 if hwp is None else hwp.reg_pull_bytes(4, row_bytes=row_bytes)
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

    def _add(name, g1, g2, extra):
        bm1, bm2 = cm.tuple_block_m(g1), cm.tuple_block_m(g2)
        if bm1 != bm2 or name in seen:
            return
        env = {"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2, **extra}
        out.append(cm.Variant(name=name, env=env, block_m=bm1, block_m2=bm2))
        seen.add(name)
    for name, g1, g2, extra in BLACKWELL_KNOB_COMBOS:
        _add(name, g1, g2, extra)
    if hwp is None:
        model_dims = _b300_ep2_judge_dims(row_bytes, model_dims)
    if hwp is None and model_dims is not None:
        E, K, H, I = (int(x) for x in model_dims)
        if (E, H) in ((512, 8192), (896, 7168)):
            from . import model as hm
            doc = hm.load_deploy_doc("sm103_nvidia_b300_148sm_ep2", "fp8xfp4", kernel_base="v2")
            dims = dict(E=E, K=K, H=H, I=I, shared=0, mma_type="fp8xfp4", ep=ep, kernel_base="v2")
            for v in hm.filter_legal_variants(hm.variants_from_doc(doc), dims, "blackwell"):
                if v.name in seen:
                    continue
                out.append(v)
                seen.add(v.name)
    if ep > 1 and hwp is not None:
        rp4 = _fp8_reg_pull_4w(hwp, row_bytes)
        d4 = hwp.dispatch_active_sms(4)
        # L0-derived 4-warp SM throttle on large tiles (avoids all-SM ingress contention)
        if 0 < d4 < hwp.num_sms:
            if rp4 > 0:
                for bname, g1, g2 in (("bm192", "192:32:128", "192:32:128"), ("bm240", "240:40:128", "240:40:128")):
                    _add(f"{bname}+rp{rp4}+d{d4}", g1, g2,
                         {"WEAVE_REG_PULL_BYTES": str(rp4), "WEAVE_DISPATCH_ACTIVE_SMS": str(d4)})
            else:
                _add(f"bm192+d{d4}", "192:32:128", "192:32:128", {"WEAVE_DISPATCH_ACTIVE_SMS": str(d4)})
        # L0-derived 8-warp ingress (20-warp CTA with <=60416 reg pool, rp capped at 2048B)
        peak_8 = max((float(b) for _, b in (hwp.b_in_gbps.get("8") or [])), default=0.0)
        peak_4 = max((float(b) for _, b in (hwp.b_in_gbps.get("4") or [])), default=0.0)
        if peak_8 > 1.05 * peak_4:
            rp8 = 2048 if (row_bytes <= 0 or row_bytes % 2048 == 0) else 0
            d8 = hwp.dispatch_active_sms(8)
            dw_tag = f"+dw8+rp{rp8}" if rp8 else "+dw8"
            dw_env: Dict[str, str] = {"WEAVE_DISPATCH_WARPS": "8"}
            if rp8:
                dw_env["WEAVE_REG_PULL_BYTES"] = str(rp8)
            for bname, g1, g2 in (("bm64", "64:16:128", "64:16:128"), ("bm128", "128:32:128", "128:32:128"),
                                  ("bm192", "192:32:128", "192:32:128"), ("bm240", "240:40:128", "240:40:128")):
                _add(f"{bname}{dw_tag}", g1, g2, dw_env)
            if 0 < d8 < hwp.num_sms:
                _add(f"bm192{dw_tag}+d{d8}", "192:32:128", "192:32:128",
                     {**dw_env, "WEAVE_DISPATCH_ACTIVE_SMS": str(d8)})
    return out


def variants_roofline(family: str, hw=None, hwp=None, ep: int = 1, row_bytes: int = 0,
                      only: str = "", mma_type: str = "", model_dims=None) -> List[cm.Variant]:
    """Roofline candidate set with empty base_env: full GEMM ladder under default comm {}
    plus backend-supported L0-derived comm options (+rp and extended knob combos on fp8xfp4,
    +d on fp4xfp4/bf16, +comm/+d on Hopper)."""
    keep = {x.strip() for x in only.split(",") if x.strip()}
    out: List[cm.Variant] = []
    mma = _canon_mma(mma_type)

    def _mk(name, g1, g2, extra=None):
        g2 = g2 or g1
        env = {"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2, **(extra or {})}
        return cm.Variant(name=name, env=env, block_m=cm.tuple_block_m(g1), block_m2=cm.tuple_block_m(g2))

    if family == "blackwell":
        tuples = _blackwell_tuples_for(mma)
        out.extend(_mk(name, g1, g2) for name, g1, g2 in tuples)
        if ep > 1:
            use_bf16 = mma == "bf16" and hwp is not None
            if use_bf16 or (mma not in ("fp4xfp4", "bf16") and hwp is not None):
                q = (hwp.reg_pull_bytes(4, row_bytes=row_bytes) if use_bf16
                     else _fp8_reg_pull_4w(hwp, row_bytes))
                if q > 0:
                    for name, g1, g2 in tuples:
                        if use_bf16 and cm.tuple_block_m(g1) < 64:
                            continue
                        out.append(_mk(f"{name}+rp{q}", g1, g2, {"WEAVE_REG_PULL_BYTES": str(q)}))
            if mma in ("fp4xfp4", "bf16"):
                d_sms = hwp.dispatch_active_sms(4) if (hwp is not None and hwp.b_in_gbps.get("4")) else 0
                if d_sms > 0:
                    for name, g1, g2 in tuples:
                        if cm.tuple_block_m(g1) >= 64:
                            out.append(_mk(f"{name}+d{d_sms}", g1, g2, {"WEAVE_DISPATCH_ACTIVE_SMS": str(d_sms)}))
        if mma not in ("fp4xfp4", "bf16"):
            out.extend(_blackwell_knob_combos(ep, row_bytes, model_dims, hwp))
    elif family == "hopper":
        out.append(cm.Variant(name="h_split", env={}, block_m=64, block_m2=64))
        out.extend(_mk(name, g1, g2) for name, g1, g2 in HOPPER_TUPLES)
        if ep > 1:
            for name, bm1, bm2, env in HOPPER_KNOB_COMBOS:
                rp = int(env.get("WEAVE_REG_PULL_BYTES", "0") or 0)
                if rp and row_bytes and row_bytes % rp:
                    continue
                out.append(cm.Variant(name=name, env=dict(env), block_m=bm1, block_m2=bm2))
    elif family == "cdna3":
        if hw is None or hw.ep != 8 or ep != 8:
            raise NotImplementedError("the cdna3 .co roofline candidate set requires EP8")

        def _cd(name, env, **kw):
            return cm.Variant(name=name, env=env, block_m=64, block_m2=64, **kw)

        for name, g1, g2 in CDNA3_EP8_TUPLES:
            out.append(_cd(name, {"WEAVE_ADAPT_BM": "0", "WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2}))
        d_l0 = int(hwp.dispatch_active_sms(4)) if hwp is not None else 0
        if d_l0 <= 0:
            d_l0 = sm_fraction(0.2, hw)
        d_hi = sm_fraction(0.6, hw)
        s_hi = sm_fraction(0.8, hw)
        out.append(_cd("f64", {"WEAVE_ADAPT_BM": "0"}))
        sm0 = {"WEAVE_ADAPT_BM": "0", "WEAVE_SM0_STREAM_SCHED": "1", "WEAVE_BN2_MODE": "128",
               "WEAVE_S2_NGROUP_MODE": "4"}
        out.append(_cd("f64+sm0", sm0))
        out.append(_cd(f"f64+sm0+d{d_l0}", {**sm0, "WEAVE_DISPATCH_ACTIVE_SMS": str(d_l0),
                                            "WEAVE_SCATTER_ACTIVE_SMS": str(s_hi)}))
        # Measured on MI308X EP8: fixed BM=64 with all 8 waves computing beats every other
        # candidate at small/mid S because t_local < 8 otherwise leaves waves 4..7 idle.
        w08 = {"WEAVE_ADAPT_BM": "0", "WEAVE_CU_WAVE_SPLIT": "0-8", "WEAVE_DISPATCH_ACTIVE_SMS": str(d_hi)}
        out.append(_cd("f64+w0-8", w08))
        out.append(_cd("auto", {}, adaptive_plan=True))
        sm0_auto = {"WEAVE_SM0_STREAM_SCHED": "1", "WEAVE_BN2_MODE": "128",
                    "WEAVE_DISPATCH_ACTIVE_SMS": str(d_l0), "WEAVE_SCATTER_ACTIVE_SMS": str(s_hi)}
        out.append(_cd("auto+sm0", sm0_auto, adaptive_plan=True))
        bn2 = {"WEAVE_BN2_MODE": "128", "WEAVE_S2_NGROUP_MODE": "4", "WEAVE_CU_WAVE_SPLIT": "0-8",
               "WEAVE_SCATTER_OWNER": "epilogue_only", "WEAVE_DISPATCH_ACTIVE_SMS": str(d_hi), "WEAVE_V_HEAD": "8"}
        out.append(_cd("auto+bn2", bn2, adaptive_plan=True))
        w0 = {"WEAVE_CU_WAVE_SPLIT": "0-8", "WEAVE_DISPATCH_ACTIVE_SMS": str(d_hi)}
        out.append(_cd("auto+w0-8", w0, adaptive_plan=True))
    else:
        out.extend(_mk(name, g1, g2) for name, g1, g2 in HOPPER_TUPLES)
    if hwp is None:
        model_dims = _b300_ep2_judge_dims(row_bytes, model_dims)
    E = int(model_dims[0]) if model_dims is not None else 0
    intermediate = int(model_dims[3]) if model_dims is not None else 0
    out = [v for v in out if static_legal(v.env, family, ep, row_bytes=row_bytes,
                                          mma_type=mma_type, num_experts=E,
                                          intermediate_hidden=intermediate) is None]
    if keep:
        out = [v for v in out if v.name in keep]
    by_name: Dict[str, cm.Variant] = {}
    for v in out:
        by_name.setdefault(v.name, v)
    return list(by_name.values())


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
            fits.append(dict(block_m=bm, rms_rel=coef["stats"]["rms_rel"], max_abs_rel=coef["stats"]["max_abs_rel"]))
        best = min(fits, key=lambda fit: fit["rms_rel"])
        v.block_m = v.block_m2 = best["block_m"]
        per_variant[v.name] = dict(virtual_block_m=best["block_m"], candidate_fits=fits)
    if not per_variant:
        return None
    primary = per_variant.get("auto") or next(iter(per_variant.values()))
    return dict(virtual_block_m=primary["virtual_block_m"], selection_metric="calibration_rms_rel",
                candidate_fits=primary["candidate_fits"], per_variant=per_variant)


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
    pt = pts.append
    epr = num_experts // world

    def _legal(a: int, r: int) -> bool:
        return (a * world * r) % (num_topk * world) == 0 and a * world >= num_topk
    a_hi = max(a for a in range(1, epr + 1) if all(_legal(a, r) for r in (1, 2, 3)))
    seen_grid = {(p["a"], p["r"]) for p in pts if p["kind"] == "grid"}
    for r in (64, 96, 128, 192):
        if (a_hi, r) in seen_grid:
            pt(dict(kind="spread", a=a_hi, r=r, spread=int(math.ceil(math.sqrt(r)))))
    for r in (36, 68, 132):
        if (a_hi, r) not in seen_grid and _legal(a_hi, r) and a_hi * world * r // num_topk <= s_max:
            pt(dict(kind="grid", a=a_hi, r=r))
            seen_grid.add((a_hi, r))
    a_hot = max(1, -(-num_topk // world))
    if a_hot < a_hi and epr >= 4 * a_hot:
        step_r = num_topk // math.gcd(a_hot, num_topk)
        r_max = ((s_max * num_topk) // (a_hot * world) // step_r) * step_r
        for frac in (0.5, 1.0):
            r_h = (int(r_max * frac) // step_r) * step_r
            if (r_h >= 2048 and (a_hot, r_h) not in seen_grid and _legal(a_hot, r_h)
                    and a_hot * world * r_h // num_topk <= s_max):
                pt(dict(kind="grid", a=a_hot, r=r_h))
                seen_grid.add((a_hot, r_h))
    if family == "cdna3" and world > 1:
        for mult in (1, 2, 4):
            a_s = num_topk * mult
            if a_s > epr or a_s * world < num_topk:
                continue
            for r in (2, 4, 8, 16, 32):
                s = a_s * world * r // num_topk
                if (s // world >= 8 and s <= s_max and _legal(a_s, r) and (a_s, r) not in seen_grid
                        and s not in HOLDOUT_S and s not in REFERENCE_S):
                    pt(dict(kind="grid", a=a_s, r=r))
                    seen_grid.add((a_s, r))
    if world > 1:
        epr = num_experts // world
        a_c = min(250, epr)
        t_hi = s_max // world
        trs_set = {t for t in (min(1024, t_hi), t_hi) if t > 0 and world * t <= s_max}
        if family == "cdna3":
            cand = [int(t_hi * frac) for frac in (0.1875, 0.3125, 0.4375, 0.625, 0.8125)]
            trs_set |= {t for t in cand if t >= 8 and world * t <= s_max}
        trs = sorted(trs_set)
        for t_r in trs:
            pt(dict(kind="comm", a=a_c, t_r=t_r, kr=0))
            pt(dict(kind="comm", a=a_c, t_r=t_r, kr=num_topk))
            if a_c >= (num_topk + 1) // 2:
                pt(dict(kind="concentrated", a=a_c, t_r=t_r))
            # Hotspot points identify the `hot` coefficient on skewed traffic.
            if a_c > num_topk:
                for hp in (55, 90):
                    if hp * a_c > 100 * num_topk:
                        pt(dict(kind="skew", a=a_c, t_r=t_r, hot_pct=hp))
            if _canon_mma(mma_type) not in ("fp4xfp4", "bf16") and family != "cdna3":
                for mult in (2, 3):
                    kh = min(num_topk, -(-mult * num_topk // world))
                    if 0 < kh <= min(num_topk, a_c) and -(-(num_topk - kh) // (world - 1)) <= a_c:
                        pt(dict(kind="hotrank", a=a_c, t_r=t_r, k_hot=kh, hot_rank=0))
        if _canon_mma(mma_type) in ("fp4xfp4", "bf16"):
            imb_trs = list(dict.fromkeys(t for t in (256, 1024, 2048, s_max // world)
                                         if t > 0 and world * t <= s_max and world * t not in (2048, 6144, 12288)))
            for t_r in imb_trs:
                for hs in (0.50, 0.65):
                    pt(dict(kind="imbalanced", a=a_c, t_r=t_r, hot_share=hs, hot_expert_share=0.0))
                pt(dict(kind="imbalanced", a=a_c, t_r=t_r, hot_share=0.40, hot_expert_share=0.25))
                for hs, he in ((0.75, 0.0), (0.65, 0.50), (0.50, 0.50), (0.40, 0.65), (0.30, 0.65)):
                    pt(dict(kind="imbalanced", a=a_c, t_r=t_r, hot_share=hs, hot_expert_share=he))
    a_c = min(250, epr)
    if a_c >= 4:
        k_choices = sorted({k for k in (1, 2, 4) if k < a_c})
        if family == "cdna3":
            khot_s_list = [s for s in (512, 1536, 3072, 7680, 10240)
                           if s <= s_max and s % world == 0 and (s // world) >= 8]
            a_half = max(4, a_c // 2)
            for s in khot_s_list:
                t_r = s // world
                for k_h, hs_e in ((k_choices[0], 0.50), (k_choices[min(1, len(k_choices) - 1)], 0.70)):
                    pt(dict(kind="k_hot", a=a_c, t_r=t_r, k_hot=k_h, hot_share=hs_e, hot_rank_share=None, hot_rank=0))
            mid_s = [s for s in (1536, 3072, 7680) if s <= s_max and s % world == 0]
            hr_hi = round(min(0.45, max(2.2 / world, 0.28)), 3) if world > 1 else None
            for s in mid_s:
                t_r = s // world
                pt(dict(kind="k_hot", a=a_c, t_r=t_r, k_hot=k_choices[-1], hot_share=0.80,
                        hot_rank_share=hr_hi, hot_rank=0))
                if a_half < a_c and a_half * world >= num_topk:
                    pt(dict(kind="k_hot", a=a_half, t_r=t_r, k_hot=min(2, a_half - 1),
                            hot_share=0.65, hot_rank_share=hr_hi, hot_rank=0))
        else:
            khot_s_list = [s for s in (1536, 3072, 7680) if s <= s_max and s % world == 0]
            if not khot_s_list:
                khot_s_list = [s for s in KHOT_CALIB_S if s <= s_max and s % world == 0][:2]
            hr_hi = round(min(0.60, max(2.0 / world, 0.35)), 3) if world > 1 else None
            for idx_s, s in enumerate(khot_s_list):
                t_r = s // world
                k_h = k_choices[idx_s % len(k_choices)]
                hs_e = (0.50, 0.70, 0.85)[idx_s % 3]
                pt(dict(kind="k_hot", a=a_c, t_r=t_r, k_hot=k_h, hot_share=hs_e, hot_rank_share=None, hot_rank=0))
                if world > 1:
                    k_h2 = k_choices[min(1, len(k_choices) - 1)]
                    pt(dict(kind="k_hot", a=a_c, t_r=t_r, k_hot=k_h2, hot_share=0.65,
                            hot_rank_share=hr_hi, hot_rank=0))
    if family == "cdna3":
        for t_r, mult in ((384, 2), (1280, 3)):
            hs = min(num_topk, max(1, -(-mult * num_topk // world)))
            if hs <= epr and world * t_r <= s_max:
                pt(dict(kind="imbalanced", a=epr, t_r=t_r, hot_slots=hs))
    return pts
