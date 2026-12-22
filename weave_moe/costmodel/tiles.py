# ==============================================================================
# Cost Model 切块规划插件（weave_moe/costmodel/tiles.py）
# - 负责根据每次路由分布（每个专家分到多少 token）直接计算切块方式：
#   NVIDIA (B300/H20) 采用固定 BM 切块；AMD (MI308X) 采用 5 档自适应切块
# ==============================================================================
"""Single-card tile-curve plugins for the unified V5 Cost Model.

``FixedBM`` evaluates the fixed-/adaptive-row-block single-tile LUTs measured on
Blackwell (B300) and Hopper (H20); ``Tiered5`` evaluates the five-tier
(16/32/64/128/256) adaptive tile table measured on CDNA3 (MI308X).  Both expose the
same interface to :mod:`weave_moe.costmodel.model` so the four-step timeline in the
model core is completely vendor neutral.

Geometry inputs come from the strict Rows ABI: ``[experts, rows, k_tiles(n_bm),
r_in, u_in, hot_rows, flat_rows, plan_pad, plan_tiles, tiers(5), firsts(5)]`` (width
``18 + n_bm``).  ``tiers`` counts tiles per row-height tier and ``firsts`` counts
experts whose first tile lands in that tier (the cold-L2 penalty); both are pure
integer aggregates computed once per step and never adapted inside a plugin.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Sequence

# Single-tile LUT geometry shared by all single-card measured curves.
HW_TILE_LUT_LEN = 256
HW_AD_LUT_LO = 16
HW_AD_LUT_HI = 256
HW_AD_LUT_LEN = HW_AD_LUT_HI - HW_AD_LUT_LO + 1
TIERS = (16, 32, 64, 128, 256)


@dataclass
class HotPlan:
    """Output of one tile-kind's ``hot`` stage (step 1 of the 4-step timeline)."""
    t_hot: float
    K: float
    q_wave: float
    f_wave: float
    tau: float
    bm_eff: int
    cold_extra: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)


class TileKind:
    name = "base"

    def hot(self, c: Dict[str, Any], rt: Dict[str, Any]) -> HotPlan:
        raise NotImplementedError

    def excess(self, c: Dict[str, Any], rt: Dict[str, Any], K: float,
               n_act: float) -> float:
        ex = K - n_act
        return ex if ex >= 0.0 else 0.0

    def gemm_mem(self, c: Dict[str, Any], n_act: float, ex: float, rho: float,
                 rows: float, t_wpass: float, t_reload: float, t_act: float) -> float:
        return t_wpass + t_reload + t_act


class FixedBM(TileKind):
    """Blackwell/Hopper single-card fixed/adaptive BM single-tile LUT path."""
    name = "fixed_bm"

    def hot(self, c: Dict[str, Any], rt: Dict[str, Any]) -> HotPlan:
        # Step-1 measured single-card time for every rank.  The 256-row LUT is indexed by
        # the rounded per-tile row count m_eff = rows / K; slots select the BM ladder row.
        # Three plans share this LUT: adaptive (host packed plan tiles/pad), hostbm
        # (host heuristic BLOCK_M -> largest ladder bm <= target), and fixed bm1.
        n_act = rt["n_act"]
        rows = rt["rows"]
        n1 = c["n1"]; n2 = c["n2"]; C = c["C"]
        if c["adaptive"]:
            tiles = rt["plan_tiles"]; pad = rt["plan_pad"]
            bm_eff = int(round(pad / tiles)) if tiles > 0 else c["bm1"]
            if bm_eff < HW_AD_LUT_LO: bm_eff = HW_AD_LUT_LO
            if bm_eff > HW_AD_LUT_HI: bm_eff = HW_AD_LUT_HI
            K = tiles
            slot = bm_eff - HW_AD_LUT_LO
        elif c["hostbm"]:
            from .model import host_block_m
            bm_eff = host_block_m(rows / c["epr"], int(c["epr"]))
            if bm_eff < HW_AD_LUT_LO: bm_eff = HW_AD_LUT_LO
            if bm_eff > HW_AD_LUT_HI: bm_eff = HW_AD_LUT_HI
            kb = rt["k_by_bm"]
            avail = sorted(int(b) for b in kb)
            pick = max([b for b in avail if b <= bm_eff], default=avail[0])
            K = kb[pick]
            slot = bm_eff - HW_AD_LUT_LO
        else:
            bm_eff = c["bm1"]
            K = rt["k1"]
            slot = 0
        slot_base = slot * 256
        m_eff = int(round(rows / K)) if K > 0 else 1
        if m_eff < 1: m_eff = 1
        if m_eff > 256: m_eff = 256
        tau = c["adtab"][slot_base + m_eff - 1]
        hist = rt.get("hist")
        unified_tile = bool(c.get("unified_tile"))
        use_pe = bool(c.get("per_expert")) and (hist is not None) and (not c["split"])
        use_pe_split = unified_tile and c["split"] and (hist is not None)

        if c["split"]:
            J = int(rt["k1"]) * n1 + int(rt["k2"]) * n2
        else:
            J = int(K) * (n1 + n2)
        q_wave = 1.0
        f_wave = 1.0
        t_wave = 0.0
        if J > 0:
            # Wave quantization: a partially filled last CTA wave still costs a full wave;
            # alpha_wave scales the measured penalty f_wave = 1 + alpha*(q_wave - 1).
            waves = (J + C - 1) // C
            q_wave = (C * waves) / J
            f_wave = 1.0 + c["alpha_wave"] * (q_wave - 1.0)
            if use_pe_split:
                adtab = c["adtab"]
                bm1_v = c["bm1"]; bm2_v = c["bm2"]
                w_sum = 0.0
                for m_e in hist:
                    if m_e > 0:
                        q1 = m_e // bm1_v; r1 = m_e - q1 * bm1_v
                        q2 = m_e // bm2_v; r2 = m_e - q2 * bm2_v
                        t1 = float(q1) * adtab[bm1_v - 1] + (adtab[r1 - 1] if r1 > 0 else 0.0)
                        t2 = float(q2) * adtab[256 + bm2_v - 1] + (adtab[256 + r2 - 1] if r2 > 0 else 0.0)
                        w_sum += t1 * float(n1) + t2 * float(n2)
                t_wave = (w_sum / float(C)) * f_wave
                tau = w_sum / float(J)
            elif use_pe:
                adtab = c["adtab"]
                s_ktau = 0.0
                if unified_tile:
                    ih_bm = adtab[slot_base + bm_eff - 1]
                    for m_e in hist:
                        if m_e > 0:
                            q_e = m_e // bm_eff
                            r_e = m_e - q_e * bm_eff
                            s_ktau += float(q_e) * ih_bm + (adtab[slot_base + r_e - 1] if r_e > 0 else 0.0)
                else:
                    for m_e in hist:
                        if m_e > 0:
                            ke = (m_e + bm_eff - 1) // bm_eff
                            mm = m_e if m_e <= 256 else 256
                            s_ktau += float(ke) * adtab[slot_base + mm - 1]
                t_wave = ((s_ktau * float(n1 + n2)) / float(C)) * f_wave
                tau = s_ktau / K if K > 0 else tau
            else:
                t_wave = (J / C) * tau * f_wave

        # Cold first-tile HBM excess (part of (T_hot + T_cold + T_reload) * phi).
        if c.get("hostbm_cold"):
            cold_us = float(c["adtab"][int(c["ad_slots"]) * HW_TILE_LUT_LEN + slot])
        else:
            cold_us = float(c.get("cold_exp_us", 0.0))
        cold_extra = n_act * cold_us * f_wave if unified_tile else 0.0
        return HotPlan(t_hot=t_wave, K=float(K), q_wave=q_wave, f_wave=f_wave,
                       tau=tau, bm_eff=int(bm_eff), cold_extra=cold_extra)

    def excess(self, c: Dict[str, Any], rt: Dict[str, Any], K: float, n_act: float) -> float:
        if c["split"]:
            ex1 = rt["k1"] - n_act
            if ex1 < 0.0: ex1 = 0.0
            ex2 = rt["k2"] - n_act
            if ex2 < 0.0: ex2 = 0.0
            return (2.0 * ex1 + ex2) / 3.0
        return super().excess(c, rt, K, n_act)

    def gemm_mem(self, c, n_act, ex, rho, rows, t_wpass, t_reload, t_act):
        return t_wpass + t_reload + t_act


class Tiered5(TileKind):
    """CDNA3 (MI308X) five-tier adaptive / fixed-BM measured tile path."""
    name = "tiered5"

    def hot(self, c: Dict[str, Any], rt: Dict[str, Any]) -> HotPlan:
        # Step-1 CDNA3 curve: af/ae are per-tier first-tile (cold L2) and steady-state (warm)
        # times for GEMM1/GEMM2.  Adaptive variants weight them by the integer tier/first-tile
        # histograms; fixed variants use the 2:1 GEMM1:GEMM2 tile mix (2*K1 + K2)/3 because
        # GEMM2 has half the FLOPs.  The wave factor matches FixedBM's quantisation penalty.
        n_act = rt["n_act"]
        N1 = c["N1"]; N2 = c["N2"]; C = c["C"]
        alpha = c["alpha"]
        cold_w = c["cold_exp_w"]
        tiers = rt.get("tiers")
        firsts = rt.get("firsts")
        if c["adaptive"]:
            if tiers is None or firsts is None:
                tiers = [0.0] * 5
                firsts = [0.0] * 5
                pt = float(rt.get("plan_tiles", 0))
                tiers[4] = pt
                firsts[4] = n_act
            af1, ae1, af2, ae2 = c["ad_lut"]
            w_hot = 0.0; w_cold = 0.0; K = 0.0
            for t in range(5):
                nt = float(tiers[t]); ft = float(firsts[t])
                d1 = af1[t] - ae1[t]
                if d1 < 0.0: d1 = 0.0
                d2 = af2[t] - ae2[t]
                if d2 < 0.0: d2 = 0.0
                w_hot += nt * (ae1[t] * N1 + ae2[t] * N2)
                w_cold += ft * (d1 * N1 + d2 * N2)
                K += nt
        else:
            tf1, te1, tf2, te2 = c["fixed"]
            d1 = tf1 - te1
            if d1 < 0.0: d1 = 0.0
            d2 = tf2 - te2
            if d2 < 0.0: d2 = 0.0
            K1 = float(rt["k1"]); K2 = float(rt["k2"])
            w_hot = K1 * te1 * N1 + K2 * te2 * N2
            w_cold = n_act * (d1 * N1 + d2 * N2)
            K = (2.0 * K1 + K2) / 3.0
        J = K * (N1 + N2)
        if J > 0.0:
            w_waves = J / C
            q_wave = _ceil_div(J, C) / w_waves
            f_wave = 1.0 + alpha * (q_wave - 1.0)
        else:
            q_wave = 1.0
            f_wave = 1.0
        t_hot = ((w_hot + cold_w * w_cold) / C) * f_wave
        tau = t_hot / K if K > 0.0 else 0.0
        bm_eff = int(c.get("bm1", 16))
        return HotPlan(t_hot=t_hot, K=K, q_wave=q_wave, f_wave=f_wave, tau=tau,
                       bm_eff=bm_eff, cold_extra=0.0)

    def excess(self, c, rt, K, n_act):
        ex = K - n_act
        return ex if ex >= 0.0 else 0.0

    def gemm_mem(self, c, n_act, ex, rho, rows, t_wpass, t_reload, t_act):
        # CDNA3 memory floor: active experts stream weights once; the L2-miss reload of
        # excess tiles adds rho-weighted weight passes, activation rows add row traffic.
        return (n_act + ex * rho) * c["wpass_us"] + rows * c["act_per_row"]


def _ceil_div(a: float, b: float) -> float:
    import math
    return math.ceil(a / b) if b > 0 else 0.0


FIXED_BM = FixedBM()
TIERED5 = Tiered5()


def select_tile_kind(hp: Any) -> TileKind:
    """Choose the measured tile-kind plugin from the deploy-document family."""
    fam = str(getattr(hp, "family", "") or "")
    layout = str(getattr(hp, "layout", "") or "")
    if fam == "cdna3":
        return TIERED5
    return FIXED_BM
