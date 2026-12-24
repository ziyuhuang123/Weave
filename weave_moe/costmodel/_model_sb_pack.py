from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import array
import math
from ._model_deploy_doc import _distinct_bms, _packed_world_epr
from ._model_hwparams import L2_BYTES, _active_sms, _reg_pull_bytes, byte_widths
from ._model_sb_core import Curve, GemmBench, SbParams, SbVariant, composite_bench
from ._model_sb_rank import _with_ncols, route_a_curve

@dataclass(frozen=True)
class SbTable:
    names: Tuple[str, ...]
    params_buf: Any
    meta_buf: Any
    curve_buf: Any
    curve_meta: Any
    gparams: Any
    gints: Any
    num_variants: int
    default_idx: int
    m_max: int
    num_curves: int
    guards: Tuple[float, float] = (0.0, 0.0)   # (guard_residual, knob_guard)
    world: int = 0
    epr: int = 0
    # Distinct BLOCK_M lanes the rows ABI was packed for (row width = 18 + n_bm).
    # Packed at build time, never re-derived from the caller's row width.
    n_bm: int = 0

SB_COEFF_STRIDE = 24
SB_META_STRIDE = 6
SB_CURVE_META_STRIDE = 4
SB_M_MAX = 32768
SB_FLAG_BASE = 1
SB_FLAG_DEFAULT = 2
SB_FLAG_FUSED = 4
SB_FLAG_COMM = 8
SB_FLAG_HBM = 16
SB_FLAG_TASKQ = 32
SB_FLAG_VHEAD = 64
C_CURVE1, C_CURVE2 = 0, 1
C_BM1, C_BM2, C_BN1, C_BN2 = 2, 3, 4, 5
C_NBLK1, C_NBLK2 = 6, 7
C_NC, C_WARPS = 8, 9
C_BIN, C_BOUT, C_BHEAD = 10, 11, 12
C_VHEAD, C_PHI = 13, 14
C_COLD2, C_BM2HOT = 15, 16
C_EFF = 17                    # unused (kept for alignment)
C_FLAGS = 18                  # float copy of the flag bits (meta also carries them)
C_C1RHO, C_C2RHO = 19, 20     # reserved
C_PAD0, C_PAD1, C_PAD2 = 21, 22, 23
_I32 = "i" if array.array("i").itemsize == 4 else "l"

def _dense_curve(curve: Curve, m_max: int) -> Tuple[List[float], List[float]]:
    """``base[m]`` / ``extra[m]`` for every expert row count, in one linear walk.

    ``base`` is the rho=0 per-expert time (extra blocks hit the lines the previous block
    left in L2), ``extra`` the additional cold weight-stream time at rho=1.  Both are
    read-only lookups at runtime, so the C++ and Python selectors sum identical doubles.
    """
    bm = int(curve.bm)
    cold = curve.interp(bm)
    marg = max(0.0, curve.interp(2 * bm) - cold)
    delta = max(0.0, cold - marg)
    pts = curve.points
    base = [0.0] * (m_max + 1)
    extra = [0.0] * (m_max + 1)
    if not pts:
        return base, extra
    # piecewise-linear interpolation with a moving segment cursor
    si = 0
    (x0, y0) = (0.0, 0.0)
    x1, y1 = pts[0]
    for m in range(1, m_max + 1):
        while m > x1 and si + 1 < len(pts):
            si += 1
            x0, y0 = pts[si - 1]
            x1, y1 = pts[si]
        if m <= pts[0][0]:
            t = pts[0][1] * (m / pts[0][0]) if pts[0][0] > 0 else pts[0][1]
        elif m <= x1:
            t = y0 + (y1 - y0) * (m - x0) / (x1 - x0) if x1 > x0 else y1
        else:
            # linear extrapolation along the last segment
            if len(pts) > 1:
                (xa, ya), (xb, yb) = pts[-2], pts[-1]
            else:
                (xa, ya), (xb, yb) = (0.0, 0.0), pts[-1]
            slope = (yb - ya) / (xb - xa) if xb > xa else 0.0
            t = yb + slope * (m - xb)
        k = int(math.ceil(m / float(bm)))
        base[m] = t
        extra[m] = (k - 1) * delta
    return base, extra

def _resolve_variant(v: Any, family: str, bench: Optional[GemmBench],
                     hp: Any, hw: Any, dims: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve one doc variant's curve keys + launch geometry for this shape."""
    sv = SbVariant.parse(v.name, dict(v.env or {}), family)
    probe = sv.cfg_name
    resolved = (bench.resolved if bench is not None else {}) or {}
    meta = dict(resolved.get(probe) or {})
    if not meta:
        try:
            from .. import _C
            from ..mega.config import WeaveConfig, to_cpp_config
            cfg = to_cpp_config(WeaveConfig.from_env(dict(v.env or {})))
            meta = _C.sm90_mega_moe_resolve_config(int(dims.get("ep", 1)), int(dims["E"]),
                                                   4096, int(dims["K"]), int(dims["H"]),
                                                   int(dims["I"]), 4096, cfg, -1) or {}
        except Exception:
            meta = {}
    bm1 = int(meta.get("l1_bm") or sv.bm1)
    bm2 = int(meta.get("l2_bm") or sv.bm2)
    bn1 = int(meta.get("l1_bn") or 256)
    bn2 = int(meta.get("l2_bn") or 256)
    fused = bool(meta.get("fused", False))
    if not meta and bench is not None:
        c1 = bench.get("l1|" + probe)
        if c1 is not None:
            bm1, bn1 = int(c1.bm), int(c1.bn)
        c2 = bench.get("l2|" + probe)
        if c2 is not None:
            bm2, bn2 = int(c2.bm), int(c2.bn)
    # an explicit cfg always wins over the probe's default resolution
    if str((v.env or {}).get("WEAVE_GEMM1_CONFIG", "") or ""):
        bm1 = int(str(v.env["WEAVE_GEMM1_CONFIG"]).split(":")[0])
    if str((v.env or {}).get("WEAVE_GEMM2_CONFIG", "") or ""):
        bm2 = int(str(v.env["WEAVE_GEMM2_CONFIG"]).split(":")[0])
    hbm = str((v.env or {}).get("WEAVE_SCATTER_STAGING", "") or "") == "hbm"
    k1 = ("fused|" + probe) if fused else ("l1|" + probe)
    k2 = "" if fused else ("l2|" + probe + ("|hbm" if hbm else ""))
    return dict(sv=sv, probe=probe, bm1=bm1, bm2=bm2, bn1=bn1, bn2=bn2, fused=fused,
                key1=k1, key2=k2, hbm=hbm)

def pack_sb_table(hp: Any, hw: Any, variants: Sequence[Any], dims: Dict[str, Any],
                  bench: Optional[GemmBench] = None) -> SbTable:
    """Precompute every routing-independent term of the Scheme B formula for this shape."""
    H, I = int(dims["H"]), int(dims["I"])
    if getattr(hp, "p_tc", None) or getattr(hp, "p_ref", None):
        raise ValueError("layout 'sb' must not carry a fitted P_tc/p_ref per-config table")
    p = SbParams.from_dict(dict(hp.sb_params)) if hp.sb_params else \
        SbParams(hw_id=getattr(hp, "hw_id", ""), precision=getattr(hp, "precision", ""),
                    family=getattr(hp, "family", ""), num_sms=int(getattr(hw, "num_sms", 78)))
    if bench is None and hp.sb_bench:
        b = hp.sb_bench
        # the doc may carry a per-shape map {"shapes": [...]} or a single bench
        shapes = b.get("shapes") if isinstance(b, dict) and "shapes" in b else [b]
        all_benches = [GemmBench.from_dict(s) for s in shapes
                       if s.get("hidden") is not None]
        for gb in all_benches:
            if gb.hidden == H and gb.intermediate_hidden == I:
                bench = gb
                break
        if bench is None and all_benches:
            # never-probed shape: Route A physical composite from the measured shapes
            bench = composite_bench(all_benches, H, I)
    m_max = SB_M_MAX
    allowed = set(bench.arms) if (bench is not None and bench.arms) else None
    curve_ids: Dict[str, int] = {}
    curve_meta = array.array(_I32)
    curve_chunks: List[List[float]] = []
    params = array.array("d")
    meta = array.array(_I32)
    names: List[str] = []
    default_idx = -1

    def _curve(rid: Dict[str, int], key: str, bm: int, bn: int, n_cols: int) -> int:
        if key in rid:
            return rid[key]
        c = bench.get(key) if bench is not None else None
        if c is None:
            ph = 0 if key.startswith("fused") else (1 if key.startswith("l1") else 2)
            c = route_a_curve(bm, bn, dict(dims, mma_type=dims.get("mma_type", p.precision)),
                                 p, phase=ph)
        c = _with_ncols(c, int(n_cols))
        base, extra = _dense_curve(c, m_max)
        rid[key] = len(curve_chunks)
        curve_chunks.append(base + extra)
        curve_meta.extend((int(c.bm), int(c.bn), int(c.n_cols), 0))
        return rid[key]

    for v in variants:
        if allowed is not None and v.name not in allowed:
            continue
        r = _resolve_variant(v, p.family, bench, hp, hw, dims)
        names.append(v.name)
        if not (v.env or {}) and default_idx < 0:
            default_idx = len(names) - 1
        sv = r["sv"]
        bm1, bm2 = r["bm1"], r["bm2"]
        bn1, bn2 = r["bn1"], r["bn2"]
        nblk1 = max(1, int(math.ceil(2 * I / float(bn1))))
        nblk2 = max(1, int(math.ceil(H / float(bn2))))
        fused = r["fused"]
        if fused:
            c1 = _curve(curve_ids, r["key1"], bm1, bn1, (nblk1 + nblk2) * bn1)
            c2 = -1
        else:
            c1 = _curve(curve_ids, r["key1"], bm1, bn1, 2 * I)
            c2 = _curve(curve_ids, r["key2"], bm2, bn2, H)
        warps = int(sv.warps)
        n_c = int(_active_sms(v, hw, warps))
        q = int(_reg_pull_bytes(v, hw, warps, H, sb_byte_a(dims)))
        try:
            b_in = min(hw.b_in(n_c, warps), n_c * warps * hw.b_w(q or 512))
            b_out = hw.b_out(n_c, warps)
            b_head = min(hw.b_in(int(hw.num_sms), warps), hw.num_sms * warps * hw.b_w(q or 512)) \
                if sv.v_head > 0 else b_in
        except Exception:
            b_in = b_out = b_head = p.b_mem
        b_in *= max(1e-3, float(p.b_in_eff))
        b_out *= max(1e-3, float(p.b_out_eff))
        b_head *= max(1e-3, float(p.b_in_eff))
        cold2 = 0.0
        if bench is not None:
            c2c = bench.get(r["key2"]) if c2 >= 0 else bench.get(r["key1"])
            if c2c is not None:
                cold2 = float(c2c.interp(bm2))
        if cold2 <= 0.0:
            cold2 = route_a_curve(bm2, bn2, dict(dims, mma_type=dims.get("mma_type", p.precision)),
                                     p, phase=2).interp(bm2)
        flags = 0
        if v.name in _BASE_NAMES:
            flags |= SB_FLAG_BASE
        if not (v.env or {}):
            flags |= SB_FLAG_DEFAULT
        if fused:
            flags |= SB_FLAG_FUSED
        if sv.owner_comm:
            flags |= SB_FLAG_COMM
        if r["hbm"]:
            flags |= SB_FLAG_HBM
        if "7-" in sv.wave_split or "7-" in str(sv.wave_split):
            flags |= SB_FLAG_TASKQ
        if sv.v_head > 0:
            flags |= SB_FLAG_VHEAD
        params.extend((float(c1), float(c2), float(bm1), float(bm2), float(bn1), float(bn2),
                       float(nblk1), float(nblk2), float(n_c), float(warps),
                       float(b_in), float(b_out), float(b_head), float(sv.v_head),
                       float(1.0 - n_c / float(hw.num_sms)), float(cold2), float(bm2),
                       0.0, float(flags), 0.0, 0.0, 0.0, 0.0, 0.0))
        meta.extend((c1, c2, flags, 0, int(sv.dedup), 0))

    n_curves = len(curve_chunks)
    curve_buf = array.array("d")
    for chunk in curve_chunks:
        curve_buf.extend(chunk)
    gparams = array.array("d", [0.0] * 17)
    gparams[0] = float(p.c_cont)
    gparams[1] = float(p.alpha_wave)
    gparams[2] = float(p.s_sm)
    gparams[3] = float(p.t0_us)
    gparams[4] = float(p.gemm_scale)
    gparams[5] = float(p.hbm_scat_mult)
    gparams[6] = float(p.taskq_gain)
    gparams[7] = float(getattr(hp, "knob_guard", 0.0))
    gparams[8] = 0.0
    gparams[9] = float(p.rho0)
    gparams[10] = float(p.kappa_l2)
    gparams[11] = float(L2_BYTES.get(p.family, 50 << 20))
    gparams[12] = 3.0 * H * I * sb_byte_w(dims)
    gparams[13] = float(hw.num_sms)
    gparams[14] = H * sb_byte_a(dims) / 1e3     # us per pulled row at 1 GB/s
    gparams[15] = H * sb_byte_o(dims) / 1e3     # us per scattered row at 1 GB/s
    gparams[16] = float(p.c_str)
    gints = array.array(_I32, (len(names), default_idx, m_max, n_curves))
    world, epr = _packed_world_epr(dims)
    return SbTable(names=tuple(names), params_buf=params, meta_buf=meta,
                   curve_buf=curve_buf, curve_meta=curve_meta, gparams=gparams,
                   gints=gints, num_variants=len(names), default_idx=default_idx,
                   m_max=m_max, num_curves=n_curves,
                   guards=(float(gparams[8]), float(getattr(hp, "knob_guard", 0.0))),
                   world=world, epr=epr, n_bm=len(_distinct_bms(variants)))

_BASE_NAMES = ("h_split", "h16", "h16x32", "h16x64", "h32", "h32x64", "h64", "h128")

def sb_byte_w(dims: Dict[str, Any]) -> float:
    return byte_widths(dims.get("mma_type", "fp8xfp8"))[0]

def sb_byte_a(dims: Dict[str, Any]) -> float:
    return byte_widths(dims.get("mma_type", "fp8xfp8"))[1]

def sb_byte_o(dims: Dict[str, Any]) -> float:
    return byte_widths(dims.get("mma_type", "fp8xfp8"))[2]
