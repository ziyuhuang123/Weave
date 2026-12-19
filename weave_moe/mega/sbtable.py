"""Scheme B packed table: measured GEMM curves + three-segment timeline for the runtime.

The per-step selector must not touch Python-level objects: everything routing-independent
is packed once per (hw, shape, variant set) into flat PEP-3118 buffers that the C++ twin
reads zero-copy.  The Python selector below is the bit-for-bit reference of
``csrc/apis/routing_features.hpp::select_sbmodel_from_vec``.

Layout
------
``params_buf`` (float64, V * 24): one row per variant, columns documented in
``SB_COEFF_COLUMNS``.  ``meta_buf`` (int32, V * 6): curve indices + flags.
``curve_buf`` (float64, C * 2 * (M+1)): for each curve ``base[0..M]`` then ``extra[0..M]``.
``curve_meta`` (int32, C * 4): bm, bn, n_cols, 0.  ``gparams`` (float64) / ``gints`` (int32):
the handful of platform coefficients and global switches.
"""
from __future__ import annotations

import array
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import sbmodel as sb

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

# params_buf columns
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
    bms: Tuple[int, ...] = ()
    epr: int = 0
    world: int = 0


def _dense_curve(curve: sb.Curve, m_max: int) -> Tuple[List[float], List[float]]:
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


def _resolve_variant(v: Any, family: str, bench: Optional[sb.GemmBench],
                     hp: Any, hw: Any, dims: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve one doc variant's curve keys + launch geometry for this shape."""
    sv = sb.SbVariant.parse(v.name, dict(v.env or {}), family)
    probe = sv.cfg_name
    resolved = (bench.resolved if bench is not None else {}) or {}
    meta = dict(resolved.get(probe) or {})
    if not meta:
        try:
            from .. import _C
            from .config import WeaveConfig, to_cpp_config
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
                  bench: Optional[sb.GemmBench] = None) -> SbTable:
    """Precompute every routing-independent term of the Scheme B formula for this shape."""
    H, I = int(dims["H"]), int(dims["I"])
    if getattr(hp, "p_tc", None) or getattr(hp, "p_ref", None):
        raise ValueError("layout 'sb' must not carry a fitted P_tc/p_ref per-config table")
    p = sb.SbParams.from_dict(dict(hp.sb_params)) if hp.sb_params else \
        sb.SbParams(hw_id=getattr(hp, "hw_id", ""), precision=getattr(hp, "precision", ""),
                    family=getattr(hp, "family", ""), num_sms=int(getattr(hw, "num_sms", 78)))
    if bench is None and hp.sb_bench:
        b = hp.sb_bench
        # the doc may carry a per-shape map {"shapes": [...]} or a single bench
        shapes = b.get("shapes") if isinstance(b, dict) and "shapes" in b else [b]
        all_benches = [sb.GemmBench.from_dict(s) for s in shapes
                       if s.get("hidden") is not None]
        for gb in all_benches:
            if gb.hidden == H and gb.intermediate_hidden == I:
                bench = gb
                break
        if bench is None and all_benches:
            # never-probed shape: Route A physical composite from the measured shapes
            bench = sb.composite_bench(all_benches, H, I)
    m_max = SB_M_MAX
    allowed = set(bench.arms) if (bench is not None and bench.arms) else None
    curve_ids: Dict[str, int] = {}
    curve_meta = array.array(_I32)
    curve_chunks: List[List[float]] = []
    params = array.array("d")
    meta = array.array(_I32)
    names: List[str] = []
    bms_set = set()
    default_idx = -1

    def _curve(rid: Dict[str, int], key: str, bm: int, bn: int, n_cols: int) -> int:
        if key in rid:
            return rid[key]
        c = bench.get(key) if bench is not None else None
        if c is None:
            ph = 0 if key.startswith("fused") else (1 if key.startswith("l1") else 2)
            c = sb.route_a_curve(bm, bn, dict(dims, mma_type=dims.get("mma_type", p.precision)),
                                 p, phase=ph)
        c = sb._with_ncols(c, int(n_cols))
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
        bms_set.add(int(bm1))
        bms_set.add(int(bm2))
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
        from .hwmodel import _active_sms, _reg_pull_bytes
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
            cold2 = sb.route_a_curve(bm2, bn2, dict(dims, mma_type=dims.get("mma_type", p.precision)),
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
    gparams[11] = float(sb.L2_BYTES.get(p.family, 50 << 20))
    gparams[12] = 3.0 * H * I * sb_byte_w(dims)
    gparams[13] = float(hw.num_sms)
    gparams[14] = H * sb_byte_a(dims) / 1e3     # us per pulled row at 1 GB/s
    gparams[15] = H * sb_byte_o(dims) / 1e3     # us per scattered row at 1 GB/s
    gparams[16] = float(p.c_str)
    gints = array.array(_I32, (len(names), default_idx, m_max, n_curves))
    E_dim = int(dims.get("E", 0) or 0)
    W_raw = int(dims.get("ep", 0) or 0)
    W_eff = W_raw if W_raw > 0 else 1
    epr = E_dim // W_eff if (E_dim > 0 and E_dim % W_eff == 0) else 0
    return SbTable(names=tuple(names), params_buf=params, meta_buf=meta,
                   curve_buf=curve_buf, curve_meta=curve_meta, gparams=gparams,
                   gints=gints, num_variants=len(names), default_idx=default_idx,
                   m_max=m_max, num_curves=n_curves,
                   guards=(float(gparams[8]), float(getattr(hp, "knob_guard", 0.0))),
                   bms=tuple(sorted(bms_set)), epr=epr, world=W_raw)


_BASE_NAMES = ("h_split", "h16", "h16x32", "h16x64", "h32", "h32x64", "h64", "h128")


def sb_byte_w(dims: Dict[str, Any]) -> float:
    from .hwmodel import byte_widths
    return byte_widths(dims.get("mma_type", "fp8xfp8"))[0]


def sb_byte_a(dims: Dict[str, Any]) -> float:
    from .hwmodel import byte_widths
    return byte_widths(dims.get("mma_type", "fp8xfp8"))[1]


def sb_byte_o(dims: Dict[str, Any]) -> float:
    from .hwmodel import byte_widths
    return byte_widths(dims.get("mma_type", "fp8xfp8"))[2]


def _scan(hist: Sequence[int], cid: int, rho: float, m_max: int,
          curve_buf: Any, curve_meta: Any, num_sms: float) -> Tuple[float, float, float]:
    """Return (rho-linear phase wall, row-blocks, wave factor) for one curve."""
    off = cid * 2 * (m_max + 1)
    bm = int(curve_meta[cid * SB_CURVE_META_STRIDE])
    bn = int(curve_meta[cid * SB_CURVE_META_STRIDE + 1])
    n_cols = int(curve_meta[cid * SB_CURVE_META_STRIDE + 2])
    nblk = max(1, int(math.ceil(n_cols / float(bn))))
    extra_off = off + (m_max + 1)
    kg = 0
    tsum = 0.0
    for m in hist:
        mi = int(m)
        if mi <= 0:
            continue
        mm = mi if mi <= m_max else m_max
        kg += int(math.ceil(mi / float(bm)))
        tsum += curve_buf[off + mm] + rho * curve_buf[extra_off + mm]
    if kg == 0:
        return 0.0, 0.0, 1.0
    j = float(kg) * float(nblk)
    q = float(num_sms) * math.ceil(j / float(num_sms)) / j
    return tsum, float(kg), q


def _predict_vec_terms(table: SbTable, vals: Sequence[int], E: int, W: int) -> List[Dict[str, Any]]:
    """Per-rank Scheme B decomposition of every variant (single production evaluator)."""
    epr = E // W
    gp = table.gparams
    c_cont, alpha, s_sm, t0 = gp[0], gp[1], gp[2], gp[3]
    gemm_scale, hbm_mult, taskq_gain = gp[4], gp[5], gp[6]
    rho0, kappa, c_l2, w_act, num_sms = gp[9], gp[10], gp[11], gp[12], gp[13]
    hb_a, hb_o, c_str = gp[14], gp[15], gp[16]
    m_max = int(table.gints[2])
    out: List[Dict[str, Any]] = []
    for v in range(table.num_variants):
        po = v * SB_COEFF_STRIDE
        c1 = int(table.params_buf[po + C_CURVE1])
        c2 = int(table.params_buf[po + C_CURVE2])
        bm2 = table.params_buf[po + C_BM2]
        flags = int(table.meta_buf[v * SB_META_STRIDE + 2])
        dedup = bool(table.meta_buf[v * SB_META_STRIDE + 4])
        phi = max(0.2, min(1.0, 1.0 - s_sm * table.params_buf[po + C_PHI]))
        b_in = max(1.0, table.params_buf[po + C_BIN])
        b_out = max(1.0, table.params_buf[po + C_BOUT])
        b_head = max(1.0, table.params_buf[po + C_BHEAD])
        vhead = table.params_buf[po + C_VHEAD]
        cold2 = table.params_buf[po + C_COLD2]
        worst = 0.0
        worst_j = 0
        per_rank: List[Dict[str, Any]] = []
        for j in range(W):
            hist = vals[j * epr:(j + 1) * epr]
            n_act = 0
            hot = 0
            for m in hist:
                if m > 0:
                    n_act += 1
                    if m > hot:
                        hot = int(m)
            rho = rho0 * (w_act * n_act) / max(1e-9, w_act * n_act + kappa * c_l2)
            t1, kg1, q1 = _scan(hist, c1, rho, m_max, table.curve_buf, table.curve_meta, num_sms)
            tg = t1 * (1.0 + alpha * (q1 - 1.0))
            if c2 >= 0 and not (flags & SB_FLAG_FUSED):
                t2, kg2, q2 = _scan(hist, c2, rho, m_max, table.curve_buf, table.curve_meta, num_sms)
                tg += t2 * (1.0 + alpha * (q2 - 1.0))
            tg *= gemm_scale
            if (flags & SB_FLAG_TASKQ) and taskq_gain != 0.0:
                tg = max(0.8 * tg, tg - taskq_gain * n_act)
            d_in = float(vals[E + j])
            u_in = float(vals[E + W + j])
            m_out = u_in if dedup else d_in
            m_first = min(d_in, vhead) if vhead > 0 else 0.0
            t_head = t0 + m_first * hb_a / b_head
            t_pull = max(0.0, d_in - m_first) * hb_a / b_in
            t_scat = m_out * hb_o / b_out
            if flags & SB_FLAG_HBM:
                t_scat *= hbm_mult
            if flags & SB_FLAG_COMM:
                comp = tg * phi
                comm = t_pull + t_scat
            else:
                comp = tg * phi + t_scat
                comm = t_pull
            mid = max(comp, comm) + c_cont * min(comp, comm)
            if hot > bm2:
                mid += c_str * cold2
            total = t_head + mid
            bn = "compute" if comp > comm else ("communicate" if comm > comp else "balanced")
            per_rank.append({
                "T_mma_mem": 0.0, "T_wpass": 0.0, "T_act": 0.0, "T_store": 0.0,
                "T_mma_tc": tg, "T_epi": 0.0, "T_comp": comp, "T_pull": t_pull,
                "T_scat": t_scat, "T_hoff": 0.0, "T0": t_head,
                "T_comm": comm, "T_mid": mid, "predicted_us": total,
                "bottleneck": bn, "rows": d_in, "tiles": float(kg1),
            })
            if total > worst:
                worst = total
                worst_j = j
        out.append({"predicted_us": worst, "bottleneck_rank": worst_j, "per_rank": per_rank})
    return out


def _predict_vec(table: SbTable, vals: Sequence[int], E: int, W: int) -> List[float]:
    """Predicted whole-op time of every variant (max over ranks), no guards."""
    return [float(d["predicted_us"]) for d in _predict_vec_terms(table, vals, E, W)]


def _select_sb_vec_py(table: SbTable, vec: Any, num_experts: int, world: int,
                      guard_residual: float = 0.0, scale: float = 1.0) -> Tuple[int, float, float]:
    """Python reference of the packed Scheme B selector (bit-identical to C++)."""
    vals = vec.tolist() if hasattr(vec, "tolist") else list(vec)
    if scale != 1.0:
        vals = [int(v * scale + 0.5) for v in vals]
    E, W = int(num_experts), max(1, int(world))
    preds = _predict_vec(table, vals, E, W)
    if not preds:
        return -1, 0.0, 0.0
    knob_guard = float(table.guards[1]) if len(table.guards) > 1 else 0.0
    best_base = -1
    best_base_us = float("inf")
    for v in range(table.num_variants):
        flags = int(table.meta_buf[v * SB_META_STRIDE + 2])
        if flags & SB_FLAG_BASE and preds[v] < best_base_us:
            best_base, best_base_us = v, preds[v]
    idx = min(range(len(preds)), key=lambda i: preds[i])
    us = preds[idx]
    if best_base >= 0 and idx != best_base and best_base_us > 0:
        if (best_base_us - us) / best_base_us < knob_guard:
            idx, us = best_base, best_base_us
    if table.default_idx >= 0 and idx != table.default_idx and guard_residual > 0:
        d_us = preds[table.default_idx]
        if us > d_us * (1.0 - guard_residual):
            idx, us = table.default_idx, d_us
    return idx, us, 0.0


def select_sb_table_rows(table: SbTable, rows: Sequence[Sequence[int]],
                         default_block_m: Optional[int] = None,
                         guard_residual: float = 0.0,
                         hists: Optional[Sequence[int]] = None,
                         hist_epr: int = 0) -> Tuple[int, float, float]:
    """Rows-form Scheme B selector: reconstruct ``[hist(E), r_in(W), u_in(W)]`` bit-for-bit."""
    if not rows:
        raise ValueError("empty feature matrix")
    row_w = len(rows[0])
    if any(len(r) != row_w for r in rows):
        raise ValueError("inconsistent Scheme B feature row widths")
    world = len(rows)
    if table.world > 0 and world != table.world:
        raise ValueError(
            f"Scheme B rows selector world mismatch: expected {table.world}, got {world}")
    epr = int(hist_epr)
    expected_epr = int(getattr(table, "epr", 0) or 0)
    if hists is None or epr <= 0 or (expected_epr > 0 and epr != expected_epr) or len(hists) != world * epr:
        raise ValueError(
            "Scheme B rows selector requires hists= and exact hist_epr "
            f"(expected hist_epr={expected_epr or '>0'}, len={world * (expected_epr or epr)}; "
            f"got hists={'None' if hists is None else len(hists)}, hist_epr={epr}, world={world})")
    # features.reduce_routing_vec emits 18 + n_bm columns (2 + n_bm + 6 + tiers[5] + firsts[5]);
    # C++ _C.reduce_routing_vec emits 8 + n_bm columns (without trailing tiers/firsts).
    tbms = getattr(table, "bms", ()) or ()
    if row_w in (18 + len(tbms), 8 + len(tbms)):
        n_bm = len(tbms)
    elif row_w >= 18:
        n_bm = row_w - 18
    elif row_w >= 8:
        n_bm = row_w - 8
    else:
        raise ValueError(f"Scheme B rows have unexpected width {row_w}")
    r_in = [int(r[2 + n_bm]) for r in rows]
    u_in = [int(r[3 + n_bm]) for r in rows]
    vec = [int(h) for h in hists] + r_in + u_in
    return _select_sb_vec_py(table, vec, len(hists), world, guard_residual=float(guard_residual))


def select_sb_table_vec(table: SbTable, cpu_vec: Any, num_experts: int, world: int,
                        default_block_m: Optional[int] = None,
                        guard_residual: float = 0.0, scale: float = 1.0) -> Tuple[int, float, float]:
    """Fused Scheme B selector (C++ `_C.select_sbmodel_from_vec` when compiled, else Python)."""
    try:
        from .. import _C
    except (ImportError, ValueError):
        _C = None
    cpp_fn = None if (_C is None or getattr(_C, "_weave_rocm_stub", False)) else getattr(_C, "select_sbmodel_from_vec", None)
    gr = float(guard_residual)
    kg = float(table.guards[1]) if len(table.guards) > 1 else 0.0
    sc = float(scale)
    if cpp_fn is not None:
        t = cpu_vec
        if not hasattr(t, "is_cpu"):
            try:
                import torch
                t = torch.tensor(list(cpu_vec), dtype=torch.int32)
            except (ImportError, AttributeError):
                t = None
        if t is not None and getattr(t, "is_cpu", False):
            return cpp_fn(t, int(num_experts), int(world),
                          table.params_buf, table.meta_buf, table.curve_buf, table.curve_meta,
                          table.gparams, table.gints, table.default_idx, gr, kg, sc)
    return _select_sb_vec_py(table, cpu_vec, num_experts, world, guard_residual=gr, scale=sc)
