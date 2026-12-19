"""Physical hardware cost model (Scheme B): a real three-stage GPU timeline, no p-norm.

Every coefficient is a *hardware* quantity measured once per (machine, precision, candidate
tile config) -- never per model -- so an unseen MoE shape (any E, K, H, I, token count, EP)
is scored without re-calibration.

Per-rank timeline (microseconds).  The kernel is a persistent launch whose ingress pull,
grouped GEMM mainloop+epilogue, and egress scatter/combine overlap on the device:

    M_first = min(u_in, head_rows)                    (only REMOTE tokens are pulled in)
    T_head  = t0 + M_first * H * b_a / B_in           (launch + first ingress batch)
    T_scat  = r_in * H * b_o / B_out(s_sms)           (only REMOTE rows cross the fabric)
    G       = T_GEMM + T_epi
    comp    = max(G, T_scat) + gamma_epi * min(G, T_scat)   (epilogue owns scatter)
              G + T_hoff                                    (comm owns scatter)
    comm    = T_pull_rem [+ T_scat]                   (remaining ingress [+ scatter])
    T_mid   = max(comp, comm) + c_cont * min(comp, comm)   (c_cont in [0, 0.5], ZERO pow)
    T_tail  = mean_rows * H * b_o / B_mem + t_tail    (home combine reduce + sync)
    T       = max over ranks (T_head + T_mid + T_tail)

T_GEMM = T_1 + T_2 (the two grouped GEMMs), each a roofline of three physical terms:

    T_compute = S_g * (N_g / C) * f_wave * factor + rho_L2 * extra * t_wp_g * factor
    T_weight  = (n_act + rho_L2 * extra) * t_wp_g + rows * act_g / B_mem
    T_strag   = tf_hot_g * ceil(k_hot_g * N_g / C)    (hottest-expert floor)
    T_g       = max(T_compute, T_weight, T_strag)

The cold first-tile weight read ``n_act * t_wp_g`` belongs to T_weight ONLY: it is already
enforced by the roofline, so adding it to T_compute as well double-charged the same HBM
traffic and crushed cu_comp_eff.  Only the L2-miss extra-tile reload appears in both, since
it stalls the mainloop AND consumes HBM bandwidth.

C is the kernel's real GEMM CTA count (V1864_GEMM_CTAS): CU_WAVE_SPLIT=8-0 hands the last
V1864_8_0_COMM_CTAS CTAs to communication, so the grouped GEMM runs on 80 - comm_ctas CTAs;
auto / 0-8 / 4-4 keep all 80.  B_out is sampled at s_sms (WEAVE_SCATTER_ACTIVE_SMS), which is
a different CTA set from the ingress dispatch CTAs (WEAVE_DISPATCH_ACTIVE_SMS).

with explicit SM/Cluster wave quantization and real L2 weight reload:

    J_g     = K_g * N_g                               (total blocks)
    Q_wave  = C * ceil(J_g / C) / J_g                 (quantization parallelism loss)
    f_wave  = 1 + alpha_wave * (Q_wave - 1)
    rho_L2  = rho_0 * W_act / (W_act + kappa_L2 * C_L2)   (W_act = n_act * 3 H I b_w)
    S_g     = n_act * tf_g + (K_g - n_act) * te_g     (fixed BM: cold first / warm extra)
              sum_tier f_tier * tf(tier) + (n_tier - f_tier) * te(tier)   (adaptive)

Scheme B (primary): tf / te are REAL-machine pure zero-communication GEMM curves measured
by ``tools/gemm_probe.py`` (trace gemm1_us / gemm2_us), per (H, I, GEMM config).  Route A
(fallback for an unseen (H, I) with no measurement): scale the nearest measured (H', I')
curve by the FLOPs / weight-byte ratio H*I / (H'*I') (exact under the roofline, since both
compute and weight bytes are proportional to H*I); with no curve at all, a single P_peak
saturating tile-utilization curve p_peak*BM/(BM+bm_half) plus the measured B_mem roofline.
There is NO per-config fitted P_tc[key] dictionary and NO p-norm anywhere in the cost path.

The model is pure Python (no torch), usable from the offline study and the runtime selector.
The C++ port (``_C.select_hwmodel_from_vec`` / ``select_hwmodel_from_rows``,
``csrc/apis/routing_features.hpp``) reproduces ``_rank_total`` bit-for-bit.

API surface:
* Runtime hot path: ``select_hw_table_vec`` (fused reduce + select, one C++ call) and
  ``pack_hw_table`` / ``filter_legal_variants`` / ``deploy_doc_path`` (once at profile load).
* Calibration / parity tools: ``fit_hwparams``, ``select_hw_table_rows``, ``predict_rank_us``
  / ``predict_rank_terms`` / ``predict_features`` (the pure-Python reference), and
  ``has_cpp_hw_selector``.
"""
from __future__ import annotations

import array
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .costmodel import HwProfile, Variant, sm90_swap_ab_max_load

HW_MODEL_SCHEMA = "weave_costmodel_hwmodel/v1"

# Real L2 capacity (bytes) per hardware family.  MI308X (CDNA3) has 256 MB of Infinity
# Cache acting as the weight-resident L2; the reload roofline rho_L2 uses it directly.
L2_BYTES = {"cdna3": 256 * 1024 * 1024, "blackwell": 126 * 1024 * 1024,
            "hopper": 50 * 1024 * 1024}
TIERS = (16, 32, 64, 128, 256)


def byte_widths(mma_type: str) -> Tuple[float, float, float]:
    """(b_w, b_a, b_o) bytes per weight / GEMM-activation / output element."""
    m = str(mma_type or "").strip().lower()
    if m in ("fp4xfp4", "nvfp4", "1"):
        return (0.5 + 1.0 / 16.0, 0.5 + 1.0 / 16.0, 2.0)
    if m in ("bf16", "bf16xbf16", "3"):
        return (2.0, 2.0, 2.0)
    if m in ("fp8xfp4", "0"):
        return (0.5 + 1.0 / 32.0, 1.0 + 1.0 / 32.0, 2.0)
    return (1.0 + 4.0 / 128.0 / 128.0, 1.0 + 1.0 / 32.0, 2.0)


def _cfg_bm_bk(env: Dict[str, str], key: str, default_bm: int) -> Tuple[int, int]:
    cfg = str(env.get(key, "") or "")
    if not cfg:
        return (default_bm, 128)
    parts = cfg.split(":")
    bm = int(parts[0])
    bk = int(parts[2]) if len(parts) >= 3 and parts[2] else 128
    return (bm, bk)


@dataclass
class HwParams:
    """Hardware coefficients for one (machine, precision).  No model name anywhere."""
    hw_id: str
    precision: str
    family: str                       # blackwell | hopper | cdna3
    num_sms: int
    b_mem: float                      # effective HBM streaming BW (GB/s), measured
    b_epi: float                      # epilogue writeback BW (GB/s)
    t_hoff: float                     # comm-scatter sync overhead (us)
    t0: float                         # launch + sync fixed latency (us)
    b_combine: float = 0.0            # EP combine interconnect BW (GB/s); 0 -> use b_mem
    # Realized fraction of the L0 STREAM peak when the kernel streams MANY experts' weights
    # cold (scattered 2-3 GB working set, one short tile per expert).  The isolated L0
    # b_hbm_gbps is a sequential-stream measurement; the grouped weight pass does not reach
    # it.  Applies to the weight pass only -- activation rows still use b_mem.
    w_stream_eff: float = 1.0
    # Route A single saturating tensor-core curve: P_tc(BM) = p_peak * BM / (BM + bm_half).
    # Used ONLY when no Scheme B measured curve exists for the shape (unseen / LOMO).
    p_peak: float = 1500.0            # TFLOP/s saturated tensor-core throughput
    bm_half: float = 64.0             # tile height at half peak utilization
    # Realized fraction of the isolated L0 ingress / egress, keyed by dispatch warp count.
    comm_in_eff: Dict[str, float] = field(default_factory=lambda: {"4": 1.0})
    comm_out_eff: Dict[str, float] = field(default_factory=lambda: {"4": 1.0})
    tc_dw_eff: Dict[str, float] = field(default_factory=lambda: {"4": 1.0})
    v_head_in_eff: Dict[str, float] = field(default_factory=lambda: {"0": 1.0})
    cu_comp_eff: Dict[str, float] = field(default_factory=dict)
    cu_in_eff: Dict[str, float] = field(default_factory=dict)
    cu_out_eff: Dict[str, float] = field(default_factory=dict)
    # --- v2/v5 unified physical timeline coefficients (shared per platform, fitted across models) ---
    c_cont: float = 0.25              # overlap contention in [0, 0.45]; max + c_cont*min
    gamma_epi: float = 1.0            # epilogue-scatter overlap in [0.05, 1.0]; 1.0 = blocking
    alpha_wave: float = 0.5           # wave-quantization penalty slope (f_wave = 1+a*(Q-1))
    rho_0: float = 0.5                # L2 reload asymptote (extra-tile weight re-read fraction)
    kappa_l2: float = 1.0             # L2 reload half-saturation (in units of C_L2)
    s_sm: float = 0.0                 # phi_SM = 1 - s_sm*(1 - N_c/N_SM) compute-CTA fraction
    cold_exp_w: float = 1.0           # cold first-tile premium weight in [0, 1]
    warp_in_eff: float = 1.0          # monotone L0 per-warp ingress efficiency
    fab_in_eff: float = 1.0           # monotone L0 fabric ingress ceiling efficiency
    t_tail: float = 0.0               # legacy additive tail constant (0.0 in unified V5)
    head_rows: float = 0.0            # 0 -> V_HEAD * N_SM when V_HEAD > 0, else 0
    hot_straggler: float = 0.0        # retired legacy field (kept for JSON compatibility)
    epi_hidden: bool = True           # epilogue hidden in measured single-card GEMM curves
    default_comp_factor: float = 1.0  # Hopper h_split high-load schedule multiplier
    default_comp_low: float = 1.0
    l2_bytes: float = 0.0             # 0 -> family default L2_BYTES

    @staticmethod
    def _eff_for(table: Dict[str, float], warps: int) -> float:
        if str(warps) in table:
            return float(table[str(warps)])
        if not table:
            return 1.0
        k = min(table, key=lambda s: abs(int(s) - warps))
        return float(table[k])

    def in_eff(self, warps: int) -> float:
        return self._eff_for(self.comm_in_eff, warps)

    def out_eff(self, warps: int) -> float:
        return self._eff_for(self.comm_out_eff, warps)

    @staticmethod
    def _named_eff(table: Dict[str, float], name: str) -> float:
        return float(table.get(name, table.get("auto", 1.0)))

    def v_head_eff(self, v_head: int) -> float:
        return self._eff_for(self.v_head_in_eff, v_head)

    def cu_comp_for(self, split: str) -> float:
        return self._named_eff(self.cu_comp_eff, split)

    def cu_in_for(self, split: str) -> float:
        return self._named_eff(self.cu_in_eff, split)

    def cu_out_for(self, split: str) -> float:
        return self._named_eff(self.cu_out_eff, split)

    def l2_capacity(self) -> float:
        return float(self.l2_bytes) if self.l2_bytes > 0 else float(L2_BYTES.get(self.family, 256 * 1024 * 1024))

    def to_dict(self) -> Dict[str, Any]:
        return dict(schema=HW_MODEL_SCHEMA, hw_id=self.hw_id, precision=self.precision,
                    family=self.family, num_sms=self.num_sms, b_mem=self.b_mem, b_epi=self.b_epi,
                    b_combine=self.b_combine, w_stream_eff=self.w_stream_eff,
                    t_hoff=self.t_hoff, t0=self.t0, p_peak=self.p_peak, bm_half=self.bm_half,
                    comm_in_eff=self.comm_in_eff, comm_out_eff=self.comm_out_eff,
                    tc_dw_eff=self.tc_dw_eff, v_head_in_eff=dict(self.v_head_in_eff),
                    cu_comp_eff=dict(self.cu_comp_eff), cu_in_eff=dict(self.cu_in_eff),
                    cu_out_eff=dict(self.cu_out_eff), c_cont=self.c_cont,
                    gamma_epi=self.gamma_epi,
                    alpha_wave=self.alpha_wave, rho_0=self.rho_0, kappa_l2=self.kappa_l2,
                    s_sm=self.s_sm, cold_exp_w=self.cold_exp_w,
                    warp_in_eff=self.warp_in_eff, fab_in_eff=self.fab_in_eff,
                    t_tail=self.t_tail, head_rows=self.head_rows,
                    hot_straggler=self.hot_straggler, l2_bytes=self.l2_bytes,
                    default_comp_factor=self.default_comp_factor,
                    default_comp_low=self.default_comp_low, epi_hidden=self.epi_hidden)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "HwParams":
        keys = HwParams.__dataclass_fields__.keys()
        kw = {k: d[k] for k in keys if k in d}
        # Legacy documents carry the retired p-norm knob ``overlap_inv_p``; map it onto the
        # linear contention coefficient (clamped to the physical [0, 0.5] range) when the
        # document predates v2.  The p-norm formula itself no longer exists anywhere.
        if "c_cont" not in kw and "overlap_inv_p" in d:
            kw["c_cont"] = min(0.5, max(0.0, float(d["overlap_inv_p"])))
        return HwParams(**kw)


def _comm_warps(v: Variant) -> int:
    return int(v.env.get("WEAVE_DISPATCH_WARPS", "4") or 4)


def _v_head(v: Variant) -> int:
    raw = str(v.env.get("WEAVE_V_HEAD", "auto") or "auto")
    return 0 if raw in ("auto", "0") else int(raw)


def _cu_split(v: Variant, family: str) -> str:
    if family != "cdna3":
        return ""
    return str(v.env.get("WEAVE_CU_WAVE_SPLIT",
                         v.env.get("WEAVE_WARP_SPLIT", "auto")) or "auto")


def _reg_pull_bytes(v: Variant, hw: HwProfile, warps: int, H: int, b_a: float) -> int:
    # WEAVE_REG_PULL_BYTES is fixed 0 (not in the search space); the L0-derived chunk is used.
    row_bytes = int(round(H * b_a))
    q = hw.reg_pull_bytes(warps, row_bytes=row_bytes)
    if q <= 0:
        legal = [k for k in (1024, 2048, 4096) if k <= row_bytes]
        q = max(legal) if legal else 2048
    return q


def _active_sms(v: Variant, hw: HwProfile, warps: int) -> int:
    d = int(v.env.get("WEAVE_DISPATCH_ACTIVE_SMS", "0") or 0)
    if d > 0:
        return min(d, hw.num_sms)
    d = hw.dispatch_active_sms(warps)
    return hw.num_sms if d <= 0 else min(d, hw.num_sms)


def _scatter_owner(v: Variant, family: str) -> str:
    o = v.env.get("WEAVE_SCATTER_OWNER", "")
    if o:
        return "comm" if o in ("comm_only", "1", "1u") else "epi"
    return "epi"


def _gemm_width(v: Variant) -> int:
    return 128 if str(v.env.get("WEAVE_BN2_MODE", "")) == "128" else 256


def _kt(f: Dict[str, Any], bm: int) -> int:
    k = f["k_tiles"]
    return int(k[bm] if bm in k else k[str(bm)])


def _gemm_cfg_key(v: Variant) -> str:
    """Probe-curve key for a variant's GEMM geometry (matches tools/ep8_race_configs.PROBE_CFGS)."""
    adaptive = bool(getattr(v, "adaptive_plan", False))
    if adaptive:
        base = "auto"
    else:
        bm = int(str(v.env.get("WEAVE_GEMM1_CONFIG", str(v.block_m))).split(":")[0])
        base = f"a{bm}"
    key = base
    if str(v.env.get("WEAVE_BN2_MODE", "")) == "128":
        key += "+bn2" if str(v.env.get("WEAVE_S2_NGROUP_MODE", "")) == "4" else "+bn2ng0"
    split = str(v.env.get("WEAVE_CU_WAVE_SPLIT", v.env.get("WEAVE_WARP_SPLIT", "auto")) or "auto")
    if split == "0-8":
        key += "+w0-8"
    elif split == "4-4":
        key += "+w4-4"
    elif split == "8-0":
        key += "+w8-0"
    return key


def _scatter_sms(v: Variant, hw: HwProfile, d_sms: int) -> int:
    """CTAs that drain the egress post queue (V1988_SCATTER_CTAS).

    WEAVE_SCATTER_ACTIVE_SMS is a *different* CTA set from WEAVE_DISPATCH_ACTIVE_SMS:
    unset means every CTA drains, so it falls back to the ingress dispatch count.
    """
    s = int(v.env.get("WEAVE_SCATTER_ACTIVE_SMS", "0") or 0)
    return min(s, hw.num_sms) if s > 0 else d_sms


def _gemm_ctas(v: Variant, hw: HwProfile, split: str) -> float:
    """V1864_GEMM_CTAS: only 8-0 actually removes compute CTAs.

    8-0 dedicates the last V1864_8_0_COMM_CTAS CTAs (WEAVE_DISPATCH_ACTIVE_SMS when it
    names 1..79, else 16) to communication; auto / 0-8 / 4-4 keep all num_sms CTAs computing.
    """
    if split != "8-0":
        return float(hw.num_sms)
    d = int(v.env.get("WEAVE_DISPATCH_ACTIVE_SMS", "0") or 0)
    comm = d if 0 < d < hw.num_sms else 16
    return float(hw.num_sms - comm)


# =============================================================================
# Scheme B measured GEMM curves + Route A fallback
# =============================================================================
_CURVE_POOL: Dict[str, Dict[Tuple[int, int], Dict[str, Any]]] = {}


def _profiles_dir() -> Path:
    return Path(__file__).resolve().parent / "profiles"


_EP_SUFFIX_RE = re.compile(r"_ep\d+$")


def load_curve_pool(hw_id: str, precision: str) -> Dict[Tuple[int, int], Dict[str, Any]]:
    """All measured (H, I) GEMM-curve documents for this (hw_id, precision), cached."""
    ck = f"{hw_id}|{precision}"
    if ck in _CURVE_POOL:
        return _CURVE_POOL[ck]
    pool: Dict[Tuple[int, int], Dict[str, Any]] = {}
    pdir = _profiles_dir()
    hits = sorted(pdir.glob(f"gemm__{hw_id}__*_{precision}.json"))
    if not hits:
        # Single-card zero-comm GEMM curves are EP-independent: fall back to sibling EP.
        base = _EP_SUFFIX_RE.sub("", str(hw_id))
        if base != hw_id:
            hits = sorted(pdir.glob(f"gemm__{base}_ep*__*_{precision}.json"))
    for p in hits:
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        pool[(int(doc["H"]), int(doc["I"]))] = doc
    _CURVE_POOL[ck] = pool
    return pool


def _nearest_curve(pool, H: int, I: int):
    """Nearest measured (H', I') by |log(HI/H'I')|; returns (doc, scale) or (None, 1)."""
    if not pool:
        return None, 1.0
    target = math.log(float(H * I))
    best = min(pool, key=lambda hi: abs(math.log(float(hi[0] * hi[1])) - target))
    scale = float(H * I) / float(best[0] * best[1])
    return pool[best], scale


def _extract_ols_te(cfg: Dict[str, Any], gk: str, n_blk: float, C: float) -> Optional[float]:
    """Warm per-CU-wave time (us/wave) from OLS slope of gemm_us vs (tiles * n_blk / C).

    Using the regression slope over tiles*n_blk/C >= 0.5 cancels the persistent kernel's
    ~40 us stage launch/barrier floor (which previously inflated tf1/te1 and crushed cu_comp_eff).
    """
    pts = [p for p in (cfg.get("points") or [])
           if p.get("n_act", 1) == 1 and (p.get("tiles") or 0) > 0 and p.get(gk)]
    if len(pts) < 2 or n_blk <= 0.0 or C <= 0.0:
        return None
    xy = sorted((float(p["tiles"]) * n_blk / C, float(p[gk])) for p in pts)
    big = [z for z in xy if z[0] >= 0.5]
    if len(big) < 2:
        big = xy
    mw = sum(z[0] for z in big) / len(big)
    my = sum(z[1] for z in big) / len(big)
    den = sum((z[0] - mw) ** 2 for z in big)
    num = sum((z[0] - mw) * (z[1] - my) for z in big)
    if den > 1e-6 and num > 0.0:
        return num / den
    return xy[-1][1] / max(xy[-1][0], 1.0)


def _small_tile_us(cfg: Dict[str, Any], gk: str) -> Optional[float]:
    vs = [float(p[gk]) for p in (cfg.get("points") or [])
          if p.get("n_act", 1) == 1 and 0 < int(p.get("tiles", 0) or 0) <= 2 and p.get(gk)]
    return min(vs) if vs else None


def _tier_mix(p: Dict[str, Any]):
    t = p.get("tiers") or {}
    return [float(t.get(str(k), 0) or 0) for k in TIERS]


def _anchor_fw(tiles: float, nb: float, C: float, alpha: float) -> float:
    """f_wave the predictor will apply at this probe point, so anchors stay self-consistent.

    Reading a marginal wave rate off a probe point must divide out exactly the quantization
    the timeline re-applies; using full quantization here while the fit drives alpha_wave to
    its floor would remove it twice and under-price every big tier.
    """
    J = tiles * nb
    if J <= 0.0:
        return 1.0
    return 1.0 + alpha * (_ceil_div(J, C) / (J / C) - 1.0)


def _stage_floor(cfg: Dict[str, Any], gk: str, nb: float, C: float,
                 e16: float, e32: float, e64: float, alpha: float = 1.0) -> float:
    """Per-stage launch/barrier floor (us): measured minus the warm small-tier wave work.

    The probe's stage windows carry a ~25-150 us persistent-kernel floor that does not scale
    with tiles.  It must be removed before a marginal wave time is read off a big-tier point,
    otherwise the floor is folded into the tier rate (badly so on small shapes, where the
    whole stage is only a few waves long).
    """
    fs = []
    for p in (cfg.get("points") or []):
        if p.get("n_act", 1) != 1 or not p.get(gk):
            continue
        nt = _tier_mix(p)
        tiles = float(p.get("tiles") or 0) or sum(nt)
        if tiles <= 0.0 or nb <= 0.0 or C <= 0.0 or (nt[3] + nt[4]) > 0.0:
            continue
        small = (nt[0] * e16 + nt[1] * e32 + nt[2] * e64) * (nb / C)
        fs.append(float(p[gk]) - small * _anchor_fw(tiles, nb, C, alpha))
    if not fs:
        return 0.0
    fs.sort()
    n = len(fs)
    return max(0.0, fs[n // 2] if n % 2 else 0.5 * (fs[n // 2 - 1] + fs[n // 2]))


def _big_tier_corr(cfg: Dict[str, Any], gk: str, nb: float, C: float,
                   e16: float, e32: float, e64: float, alpha: float = 1.0) -> float:
    """Residual per-row efficiency of the 128/256 adaptive tiers relative to a 64-row tile.

    A t-row tile runs t/64 times the mainloop work of a 64-row tile, so its wave time is
    work-proportional.  The adaptive curve's own big-tier points pin the leftover efficiency
    ratio: floor-corrected measurement divided by work-scaled prediction under the timeline's
    own f_wave.  Points whose big tiles carry <50% of the work are dropped (floor-dominated).
    """
    if e64 <= 0.0:
        return 1.0
    floor = _stage_floor(cfg, gk, nb, C, e16, e32, e64, alpha)
    ratios = []
    for p in (cfg.get("points") or []):
        if p.get("n_act", 1) != 1 or not p.get(gk):
            continue
        nt = _tier_mix(p)
        tiles = float(p.get("tiles") or 0) or sum(nt)
        if tiles <= 0.0 or nb <= 0.0 or C <= 0.0:
            continue
        big = 2.0 * nt[3] + 4.0 * nt[4]
        if big <= 0.0:
            continue
        work = 0.25 * nt[0] + 0.5 * nt[1] + nt[2] + big
        pred = big * e64 * (nb / C) * _anchor_fw(tiles, nb, C, alpha)
        meas = float(p[gk]) - floor
        if pred > 1e-9 and meas > 0.0:
            ratios.append((big / work, meas / pred))
    if not ratios:
        return 1.0
    use = sorted(r for w, r in ratios if w >= 0.5) or sorted(r for _, r in ratios)
    n = len(use)
    return use[n // 2] if n % 2 else 0.5 * (use[n // 2 - 1] + use[n // 2])


def _cold_wave_us(nb: float, C: float, stage: str, H: int, I: int,
                  hp: HwParams, scale: float, b_hbm_gbps: float = 0.0) -> float:
    """HBM roofline for one full wave of COLD first tiles (us).

    A first tile must stream its own weight column block from HBM; the warm OLS slope cannot
    price that.  Uses the L0 single-wave HBM peak (``b_hbm_gbps``) so the curve lookup stays
    independent of the multi-expert scattered streaming rate ``hp.b_mem``.
    """
    b_peak = b_hbm_gbps if b_hbm_gbps > 0.0 else hp.b_mem
    if nb <= 0.0 or b_peak <= 0.0:
        return 0.0
    b_w = byte_widths(hp.precision)[0]
    if stage == "g1":
        cols = float(I) / nb; K = float(H); wmul = 2.0
    else:
        cols = float(H) / nb; K = float(I); wmul = 1.0
    return C * cols * K * wmul * b_w / (b_peak * 1e3) * scale


def _curve_tile_times(curve: Dict[str, Any], key: str, stage: str, adaptive: bool,
                      bm: int, H: int, I: int, hp: HwParams, scale: float,
                      b_hbm_gbps: float = 0.0):
    """Per-tier (af, ae) or fixed (tf, te) compute wave times from a measured curve.

    ``ae``/``te`` are warm marginal wave times (OLS slopes cancel the per-stage launch floor);
    adaptive tiers 16/32/64 map onto the measured a16/a32/a64 curves and 128/256 scale with
    tile work, anchored on the adaptive curve's own floor-corrected big-tier points.
    ``af``/``tf`` are cold first-tile times: at least the HBM roofline for streaming that
    tile's weight column block, which a warm slope cannot price.
    """
    curves = curve.get("curves", {}) or {}
    gk = "gemm1_us" if stage == "g1" else "gemm2_us"
    nb_key = "n_blk1" if stage == "g1" else "n_blk2"
    default_nb = float(I // 128) if stage == "g1" else float(H // 256)
    C = float(hp.num_sms or 80)

    def _cfg(k: str, fb: Optional[str] = None):
        return curves.get(k) or (curves.get(fb) if fb else None)

    def _get_te(k: str, fb: Optional[str] = None) -> Optional[float]:
        c = _cfg(k, fb)
        if not c:
            return None
        nb = float(c.get(nb_key, default_nb) or default_nb)
        t = _extract_ols_te(c, gk, nb, float(c.get("num_sms", C) or C))
        if t is not None:
            return t * scale
        raw = c.get("te1" if stage == "g1" else "te2")
        return float(raw) * scale if raw is not None else None

    def _cold(k: str, fb: Optional[str] = None) -> float:
        c = _cfg(k, fb)
        if not c:
            return 0.0
        nb = float(c.get(nb_key, default_nb) or default_nb)
        return _cold_wave_us(nb, float(c.get("num_sms", C) or C), stage, H, I, hp, scale, b_hbm_gbps)

    if not adaptive:
        fb = f"a{bm}"
        te = _get_te(key, fb)
        if te is None:
            te = _get_te("a64", "auto")
        if te is not None:
            tf = te
            suf = key[len(fb):] if key.startswith(fb) else ""
            # A bm-row tile does bm/256 of a 256-row tile's mainloop work.  On short-K stages
            # the fixed-curve OLS slope is floor-dominated noise and can land far BELOW that
            # work floor, which would make a fixed-BM arm look several times cheaper per row
            # than the adaptive plan at the same tile height and invert the selection.
            alut = _curve_tile_times(curve, f"auto{suf}", stage, True, bm, H, I, hp, scale, b_hbm_gbps)
            te = max(te, bm * alut[4][1] / 256.0)
            tf = max(tf, te)
            if bm < 64:
                ref_key = f"a64{suf}" if f"a64{suf}" in curves else "a64"
                cfg = curves.get(key) or curves.get(fb)
                ref = curves.get(ref_key)
                cr = 1.0
                if cfg and ref:
                    s_us, r_us = _small_tile_us(cfg, gk), _small_tile_us(ref, gk)
                    if s_us and r_us and r_us > 0.0:
                        cr = max(1.0, min(2.0, s_us / r_us))
                ref_te = _get_te(ref_key, "a64")
                if ref_te is not None:
                    tf = max(te, ref_te * cr)
            return (max(tf, _cold(key, fb)), te)
        return _route_a_tile(bm, stage, H, I, hp, scale)

    suf = key[4:] if key.startswith("auto") else ""
    t16 = _get_te(f"a16{suf}", "a16") or _get_te("a64")
    if t16 is not None:
        t32 = _get_te(f"a32{suf}", "a32") or t16
        t64 = _get_te(f"a64{suf}", "a64") or t32
        e16 = t16
        e32 = max(e16, t32)
        e64 = max(e32, t64)
        corr = 1.0
        acfg = curves.get(key) or curves.get("auto")
        if acfg and scale > 0.0:
            anb = float(acfg.get(nb_key, default_nb) or default_nb)
            aC = float(acfg.get("num_sms", C) or C)
            corr = _big_tier_corr(acfg, gk, anb, aC, e16 / scale, e32 / scale, e64 / scale,
                                  hp.alpha_wave)
        e128 = max(e64, 2.0 * e64 * corr)
        e256 = max(e128, 4.0 * e64 * corr)
        # Work-consistency floor: no tier may be cheaper per row than the measured big-tier
        # anchor (small tiles are LESS efficient, never more).
        row = e256 / 256.0
        ae = [max(e, t * row) for e, t in zip((e16, e32, e64, e128, e256), TIERS)]
        cold = _cold(key, "auto")
        af = [max(a, cold) for a in ae]
        return list(zip(af, ae))
    return [_route_a_tile(t, stage, H, I, hp, scale) for t in TIERS]


def _route_a_tile(bm: int, stage: str, H: int, I: int, hp: HwParams, scale: float):
    """Single P_peak roofline tile time (cold tf, warm te) for one BM, no measurement.

    tf = max(BM*flops_row / P_tc(BM), weight_pass / B_mem); te = compute only (L2-warm).
    P_tc(BM) = p_peak*BM/(BM+bm_half) is the one saturating tile-utilization curve.
    """
    flops_row = (4.0 if stage == "g1" else 2.0) * H * I
    wp_bytes = (2.0 if stage == "g1" else 1.0) * H * I * byte_widths(hp.precision)[0]
    p_tc = hp.p_peak * bm / (bm + hp.bm_half) * 1e6        # flops/us
    b_mem_us = hp.b_mem * 1e3
    t_tc = bm * flops_row / p_tc * scale
    t_wp = wp_bytes / b_mem_us * scale
    return (max(t_tc, t_wp), t_tc)


def _resolve_gemm(v: Variant, dims: Dict[str, Any], hp: HwParams, hw: HwProfile):
    """Tile-time structure for a variant: (adaptive, fixed(tf1,te1,tf2,te2), ad_lut).

    ad_lut = (af1[5], ae1[5], af2[5], ae2[5]) for adaptive variants.  Scheme B measured
    curve when available for (H, I); else Route A nearest-curve HI-ratio scaling; else the
    single P_peak first-principles roofline.  Identical in pack_hw_table and predict_rank_terms.
    """
    H = int(dims["H"]); I = int(dims["I"])
    adaptive = bool(getattr(v, "adaptive_plan", False))
    bm1 = int(v.block_m); bm2 = int(v.bm2())
    pool = load_curve_pool(hp.hw_id, hp.precision)
    curve = pool.get((H, I))
    scale = 1.0
    if curve is None:
        curve, scale = _nearest_curve(pool, H, I)
    key = _gemm_cfg_key(v)
    if curve is None:
        curve = {"curves": {}}
        scale = 1.0
    b_hbm = float(getattr(hw, "b_hbm_gbps", 0.0) or hp.b_mem)
    if adaptive:
        s1 = _curve_tile_times(curve, key, "g1", True, bm1, H, I, hp, scale, b_hbm)
        s2 = _curve_tile_times(curve, key, "g2", True, bm2, H, I, hp, scale, b_hbm)
        af1 = [p[0] for p in s1]; ae1 = [p[1] for p in s1]
        af2 = [p[0] for p in s2]; ae2 = [p[1] for p in s2]
        return True, (0.0, 0.0, 0.0, 0.0), (af1, ae1, af2, ae2)
    tf1, te1 = _curve_tile_times(curve, key, "g1", False, bm1, H, I, hp, scale, b_hbm)
    tf2, te2 = _curve_tile_times(curve, key, "g2", False, bm2, H, I, hp, scale, b_hbm)
    return False, (tf1, te1, tf2, te2), None


def _hot_plan(hot: int, adaptive: bool, mode_full: bool):
    """Hottest-expert tile plan mirror: (k_hot, largest_tier_index).  Integer, deterministic."""
    if hot <= 0:
        return 0, -1
    q = (hot + 15) // 16
    if adaptive:
        if mode_full:
            base, rem = q // 16, q % 16
            n256 = base + (1 if rem >= 12 else 0)
            n128 = 1 if 6 <= rem <= 11 else 0
            n64 = 1 if rem in (3, 4, 5, 11) else 0
            n32 = 1 if rem in (2, 10) else 0
            n16 = 1 if rem in (1, 5, 9) else 0
        else:
            base, rem = q // 4, q % 4
            n64 = base + (1 if rem == 3 else 0)
            n32 = 1 if rem == 2 else 0
            n16 = 1 if rem == 1 else 0
            n256 = n128 = 0
        k = n256 + n128 + n64 + n32 + n16
        if n256 > 0: return k, 4
        if n128 > 0: return k, 3
        if n64 > 0: return k, 2
        if n32 > 0: return k, 1
        return k, 0
    return 0, -1  # fixed BM handled by caller (ceil(hot/bm))


def _variant_constants(v: Variant, dims: Dict[str, Any], hp: HwParams, hw: HwProfile) -> Dict[str, Any]:
    """Every routing-independent constant of the unified 4-step timeline (pack + reference)."""
    from .hwmodel import _monotonic_hw_bw, _lookup_mono_out
    H = int(dims["H"]); I = int(dims["I"])
    b_w, b_a, b_o = byte_widths(dims.get("mma_type", hp.precision))
    b_mem_us = hp.b_mem * 1e3
    bm1 = int(v.block_m); bm2 = int(v.bm2())
    adaptive, fixed, ad_lut = _resolve_gemm(v, dims, hp, hw)
    warps = _comm_warps(v)
    d_sms = _active_sms(v, hw, warps)
    split = _cu_split(v, hp.family)
    v_head = _v_head(v)
    q = _reg_pull_bytes(v, hw, warps, H, b_a)
    b_warp_lin, b_fab_in, b_out_mono = _monotonic_hw_bw(hw)
    in_mult = hp.in_eff(warps) * hp.cu_in_for(split)
    b_in = max(1.0, min(float(d_sms * warps) * b_warp_lin * hp.warp_in_eff * in_mult,
                        b_fab_in * hp.fab_in_eff * in_mult))
    b_in_head = (max(b_in, min(float(hw.num_sms * warps) * b_warp_lin * hp.warp_in_eff * in_mult,
                               b_fab_in * hp.fab_in_eff * in_mult))
                 if v_head > 0 else b_in)
    s_sms = _scatter_sms(v, hw, d_sms)
    b_out = max(1.0, _lookup_mono_out(b_out_mono, s_sms, warps) * hp.out_eff(warps) * hp.cu_out_for(split))
    psi = (H * b_a) / (b_in * 1e3) if b_in > 0 else 0.0
    psi_head = (H * b_a) / (b_in_head * 1e3) if b_in_head > 0 else 0.0
    scat_row = (H * b_o) / (b_out * 1e3) if b_out > 0 else 0.0
    epi_row = 0.0 if hp.epi_hidden else (b_a * I + b_o * H) / (hp.b_epi * 1e3)
    n_blk1 = float(I // 128)
    n_blk2 = float(H // _gemm_width(v))
    C = _gemm_ctas(v, hw, split)
    phi_sm = 1.0 - hp.s_sm * (1.0 - d_sms / float(hw.num_sms))
    factor = phi_sm * hp.cu_comp_for(split) * hp._eff_for(hp.tc_dw_eff, warps)
    if hp.family == "hopper" and not v.env:
        factor = factor * hp.default_comp_factor
    owner = _scatter_owner(v, hp.family)
    hoff = hp.t_hoff if owner != "epi" else 0.0
    t_wp = (3.0 * H * I * b_w) / b_mem_us
    act_row = (b_a * (H + I)) / b_mem_us
    e_conc_cap = max(1.0, C / max(1.0, 0.5 * (n_blk1 + n_blk2)))
    kappa_norm = hp.kappa_l2 * hp.l2_capacity() / (3.0 * H * I * b_w)
    head_rows = (float(hp.head_rows) if hp.head_rows > 0 else float(v_head * hw.num_sms)) if v_head > 0 else 0.0
    b_comb_us = (hp.b_combine if hp.b_combine > 0 else hp.b_mem) * 1e3
    combine_row = (H * b_o) / b_comb_us
    return dict(adaptive=adaptive, fixed=fixed, ad_lut=ad_lut, bm1=bm1, bm2=bm2,
                t_wp=t_wp, act_row=act_row, e_conc_cap=e_conc_cap,
                N1=n_blk1, N2=n_blk2, C=C, rho0=hp.rho_0, kappa_norm=kappa_norm,
                alpha=hp.alpha_wave, c_cont=hp.c_cont, gamma_epi=hp.gamma_epi,
                cold_exp_w=hp.cold_exp_w, psi=psi, psi_head=psi_head, scat_row=scat_row,
                epi_row=epi_row, factor=factor, hoff=hoff, owner=owner, t0=hp.t0,
                head_rows=head_rows, t_tail=hp.t_tail, combine_row=combine_row,
                b_in=b_in, b_out=b_out, d_sms=d_sms, s_sms=s_sms, warps=warps, split=split,
                v_head=v_head, reg_pull=q)


def _ceil_div(a: float, b: float) -> float:
    return math.ceil(a / b) if b > 0 else 0.0


def _rank_total(c: Dict[str, Any], n_act: float, rows: float, K1: float, K2: float,
                tiers: Sequence[float], firsts: Sequence[float], hot: float,
                u_in: float, mean_rows: float, r_in: float) -> float:
    """Strictly unified 4-step per-rank timeline arithmetic (us), identical to B300 & H20.

    BOTH the pure-Python reference and the packed Python selector call this; the C++
    routing_sb_amd.hpp::sb_rank_total mirrors it operation for operation.
    FP order here IS the parity contract -- do not reorder.
    """
    adaptive = c["adaptive"]
    N1 = c["N1"]; N2 = c["N2"]; C = c["C"]
    alpha = c["alpha"]
    cold_w = c["cold_exp_w"]
    # Step 1: T_hot from real single-card measured tile curves (5-tier adaptive or fixed BM)
    if adaptive:
        af1, ae1, af2, ae2 = c["ad_lut"]
        w_hot = 0.0; w_cold = 0.0; K = 0.0
        for t in range(5):
            nt = tiers[t]; ft = firsts[t]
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
        w_hot = K1 * te1 * N1 + K2 * te2 * N2
        w_cold = n_act * (d1 * N1 + d2 * N2)
        K = (2.0 * K1 + K2) / 3.0
    J = K * (N1 + N2)
    if J > 0.0:
        w_waves = J / C
        q_wave = _ceil_div(J, C) / w_waves
        f_wave = 1.0 + alpha * (q_wave - 1.0)
    else:
        f_wave = 1.0
    t_hot = ((w_hot + cold_w * w_cold) / C) * f_wave
    # Step 2: Unified combined T_GEMM = max((T_hot + T_reload) * factor, T_mem)
    e_conc = n_act if n_act < c["e_conc_cap"] else c["e_conc_cap"]
    if e_conc > 0.0:
        p_miss = c["rho0"] * e_conc / (e_conc + c["kappa_norm"])
    else:
        p_miss = 0.0
    ex = K - n_act
    if ex < 0.0: ex = 0.0
    t_reload = ex * p_miss * c["t_wp"]
    t_mem = (n_act + ex * p_miss) * c["t_wp"] + rows * c["act_row"]
    t_comp_gemm = (t_hot + t_reload) * c["factor"]
    t_gemm = t_comp_gemm if t_comp_gemm >= t_mem else t_mem
    # Step 3 & 4: Head + Mid (epilogue_only vs comm_only) + Tail
    g_tot = t_gemm + c["epi_row"] * rows
    t_scat = c["scat_row"] * r_in
    head_cap = c["head_rows"]
    M_first = u_in if u_in < head_cap else head_cap
    head = c["t0"] + M_first * c["psi_head"]
    rem = u_in - M_first
    if rem < 0.0: rem = 0.0
    comm = rem * c["psi"]
    if c["owner"] == "epi":
        gmx = g_tot if g_tot >= t_scat else t_scat
        gmn = g_tot if g_tot < t_scat else t_scat
        comp = gmx + c["gamma_epi"] * gmn
    else:
        comp = g_tot + c["hoff"]
        comm = comm + t_scat
    mx = comp if comp >= comm else comm
    mn = comp if comp < comm else comm
    mid = mx + c["c_cont"] * mn
    tail = rows * c["combine_row"] + c["t_tail"]
    return head + mid + tail


def predict_rank_us(v: Variant, f: Dict[str, Any], dims: Dict[str, Any],
                    hp: HwParams, hw: HwProfile) -> float:
    """Physical per-rank time (us) for variant ``v`` on routing feature ``f``."""
    return predict_rank_terms(v, f, dims, hp, hw)["predicted_us"]


def _feat_routing(f: Dict[str, Any], v: Variant, mean_rows: float):
    """Extract the integer routing quantities _rank_total needs from a feature dict."""
    n_act = float(f["experts"]); rows = float(f["rows"])
    u_in = float(f.get("u_in", 0)); hot = float(f.get("hot_rows", 0))
    r_in = float(f.get("r_in", 0))
    adaptive = bool(getattr(v, "adaptive_plan", False))
    tiers = f.get("tiers")
    firsts = f.get("firsts")
    if tiers is None or firsts is None:
        # Feature dicts without a decomposed plan (synthetic calibration points): derive a
        # deterministic single-expert-equivalent plan from rows/experts so the reference stays
        # self-consistent.  The runtime always supplies real tier counts via reduce_routing_vec.
        tiers = [0.0] * 5; firsts = [0.0] * 5
        if adaptive:
            pt = float(f.get("plan_tiles", 0))
            tiers[4] = pt; firsts[4] = n_act
    tiers = [float(x) for x in tiers]; firsts = [float(x) for x in firsts]
    if adaptive:
        K1 = K2 = float(f.get("plan_tiles", sum(tiers)))
    else:
        K1 = float(_kt(f, int(v.block_m))); K2 = float(_kt(f, int(v.bm2())))
    return n_act, rows, K1, K2, tiers, firsts, hot, u_in, mean_rows, r_in


def predict_rank_terms(v: Variant, f: Dict[str, Any], dims: Dict[str, Any],
                       hp: HwParams, hw: HwProfile) -> Dict[str, Any]:
    """Same arithmetic as :func:`predict_rank_us`, with the timeline decomposition kept
    separately for the runtime explanation.  Cold path only; the per-step selector uses the
    packed C++ table.  ``predicted_us`` is bit-identical to ``predict_rank_us``."""
    c = _variant_constants(v, dims, hp, hw)
    mean_rows = float(f.get("mean_rows", f["rows"]))
    routing = _feat_routing(f, v, mean_rows)
    total = _rank_total(c, *routing)
    n_act, rows, K1, K2, tiers, firsts, hot, u_in, _, r_in = routing
    b_w, b_a, b_o = byte_widths(dims.get("mma_type", hp.precision))
    H = int(dims["H"]); I = int(dims["I"])
    t_act = rows * c["act_row"]
    t_wpass = n_act * c["t_wp"]
    t_epi = c["epi_row"] * rows
    t_scat = c["scat_row"] * r_in
    m_first = min(u_in, c["head_rows"])
    t_head = c["t0"] + m_first * c["psi_head"]
    t_pull = max(0.0, u_in - m_first) * c["psi"]
    t_tail = rows * c["combine_row"] + c["t_tail"]
    return {
        "T_mma_tc": total, "T_mma_mem": t_wpass + t_act, "T_mma": total,
        "T_wpass": t_wpass, "T_act": t_act, "T_store": 0.0,
        "T_epi": t_epi, "T_scat": t_scat, "T_pull": t_pull,
        "T_hoff": c["hoff"], "T_comp": total, "T_comm": t_pull + t_scat,
        "T0": hp.t0, "T_head": t_head, "T_tail": t_tail,
        "predicted_us": total, "bottleneck": "compute_bound",
        "rank_rows": rows, "rank_experts": n_act,
        "rank_tiles": K1 if not c["adaptive"] else float(f.get("plan_tiles", 0)),
        "r_in": float(f.get("r_in", 0)), "u_in": u_in, "hot_rows": hot,
        "b_in_gbs": c["b_in"], "b_out_gbs": c["b_out"], "reg_pull_bytes": c["reg_pull"],
        "dispatch_active_sms": c["d_sms"], "dispatch_warps": c["warps"],
        "scatter_active_sms": c["s_sms"], "gemm_ctas": c["C"],
        "cu_wave_split": c["split"], "v_head": c["v_head"],
        "c_cont": hp.c_cont, "gamma_epi": c["gamma_epi"],
        "alpha_wave": hp.alpha_wave, "rho_0": hp.rho_0,
    }


def _bottleneck(t0: float, comp: float, pull: float, scat: float,
                mem: float, tc: float) -> str:
    if t0 >= max(comp, pull, scat):
        return "launch_bound"
    if pull >= max(comp, scat):
        return "comm_pull_bound"
    if scat >= max(comp, pull):
        return "comm_scatter_bound"
    return "memory_bound" if mem >= tc else "compute_bound"


def predict_features(v: Variant, feats: Sequence[Dict[str, Any]], dims: Dict[str, Any],
                     hp: HwParams, hw: HwProfile) -> float:
    """Whole-op time = max over ranks (the synchronized kernel is bottleneck-bound)."""
    return max(predict_rank_us(v, f, dims, hp, hw) for f in feats)


@dataclass(frozen=True)
class SelectionExplanation:
    """Structured account of one runtime selection (cold path; JSON-serializable)."""
    hardware: Dict[str, Any]
    model: Dict[str, Any]
    routing: Dict[str, Any]
    selected: Dict[str, Any]
    candidates: Tuple[Dict[str, Any], ...]
    decision: Dict[str, Any]
    parity: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {"hardware": self.hardware, "model": self.model, "routing": self.routing,
                "selected": self.selected, "candidates": list(self.candidates),
                "decision": self.decision, "parity": self.parity}

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    def summary(self) -> str:
        hw, mo, ro = self.hardware, self.model, self.routing
        sel, dec = self.selected, self.decision
        lines = [
            f"hw {hw.get('hw_id')}  {hw.get('num_sms')} SM  "
            f"HBM {hw.get('b_hbm_gbps')} GB/s  peak {hw.get('p_peak_tflops')} TFLOP/s  "
            f"link in/out {hw.get('b_in_gbps')}/{hw.get('b_out_gbps')} GB/s",
            f"model E{mo.get('E')} K{mo.get('K')} H{mo.get('H')} I{mo.get('I')} "
            f"EP{mo.get('ep')} {mo.get('mma_type')} base={mo.get('kernel_base')}",
            f"routing S={ro.get('S')} rows/rank={ro.get('recv_rows_per_rank')} "
            f"M_recv={ro.get('M_recv')} D_in={ro.get('D_in')} M_out={ro.get('M_out')} "
            f"active_experts/rank={ro.get('active_experts_per_rank')}",
        ]
        pu = sel.get("predicted_us")
        fu = sel.get("formula_predicted_us")
        lines.append(
            f"selected {sel.get('name')}  predicted "
            + ("n/a" if pu is None else f"{pu:.3f}") + " us"
            + (f" ({dec.get('layer')})" if dec.get('layer') else "")
            + (f"  formula {fu:.3f} us" if fu is not None else "")
            + f"  bottleneck={sel.get('bottleneck')}  source={dec.get('source')}")
        t = sel.get("terms") or {}
        if t:
            lines.append("  terms(us): " + "  ".join(
                f"{k}={t[k]:.3f}" for k in
                ("T_mma_mem", "T_mma_tc", "T_store", "T_epi", "T_comp", "T_pull", "T_scat",
                 "T_hoff", "T0", "predicted_us") if k in t))
        for c in self.candidates[:5]:
            lines.append(f"  rival {c.get('name'):<24} {c.get('predicted_us'):10.3f} us  "
                         f"{c.get('bottleneck')}")
        ru = dec.get("runner_up") or {}
        if ru:
            lines.append(f"  vs runner-up {ru.get('name')} [{dec.get('deployed_layer_scores')}]: "
                         f"{dec.get('advantage_vs_runner_up_us'):+.3f} us "
                         f"({dec.get('advantage_vs_runner_up_pct'):+.2f}%)")
        cd = dec.get("compiled_default") or {}
        if cd:
            lines.append(f"  vs compiled_default [{dec.get('deployed_layer_scores')}]: "
                         f"{dec.get('advantage_vs_default_us'):+.3f} us "
                         f"({dec.get('advantage_vs_default_pct'):+.2f}%)")
        p = self.parity
        lines.append(f"  parity vs C++ select_hwmodel_from_vec: "
                     f"max_abs_diff={p.get('max_abs_diff_us')} us  "
                     f"rank_match={p.get('rank_match')}  pass={p.get('pass')}")
        return "\n".join(lines)


def select(feats: Sequence[Dict[str, Any]], dims: Dict[str, Any], hp: HwParams,
           hw: HwProfile, variants: Sequence[Variant]) -> Tuple[str, float, Dict[str, float]]:
    preds = {v.name: predict_features(v, feats, dims, hp, hw) for v in variants}
    name = min(preds, key=preds.get)
    return name, preds[name], preds


def _distinct_bms(variants: Sequence[Variant]) -> List[int]:
    return sorted({int(v.block_m) for v in variants} | {int(v.bm2()) for v in variants})


def _doc_names(hw_id: str, precision: str, kernel_base: Optional[str] = None) -> List[str]:
    names = []
    if kernel_base:
        names.append(f"hwmodel__{hw_id}__{precision}__{kernel_base}.json")
    names.append(f"hwmodel__{hw_id}__{precision}.json")
    return names


def _doc_dirs(override_dir: Optional[str] = None) -> List[Path]:
    dirs = []
    if override_dir:
        dirs.append(Path(override_dir))
    dirs.append(Path(__file__).resolve().parent / "profiles")
    return dirs


def _pick_doc(dirs: Sequence[Path], hw_id: str, precision: str,
              kernel_base: Optional[str]) -> Optional[Path]:
    names = _doc_names(hw_id, precision, kernel_base)
    if kernel_base and kernel_base != "v1" and len(names) > 1:
        stem = f"hwmodel__{hw_id}__{precision}__"
        if any(p.name.startswith(stem) for d in dirs for p in d.glob(stem + "*.json")):
            names = names[:1]
    for d in dirs:
        for fn in names:
            p = d / fn
            if p.exists():
                return p
    return None


def load_deploy_doc(hw_id: str, precision: str, override_dir: Optional[str] = None,
                    kernel_base: Optional[str] = None) -> Optional[Dict[str, Any]]:
    p = _pick_doc(_doc_dirs(override_dir), hw_id, precision, kernel_base)
    return json.loads(p.read_text(encoding="utf-8")) if p is not None else None


def deploy_doc_path(hw_id: str, precision: str, override_dir: Optional[str] = None,
                    kernel_base: Optional[str] = None) -> Path:
    dirs = _doc_dirs(override_dir)
    p = _pick_doc(dirs, hw_id, precision, kernel_base)
    return p if p is not None else dirs[-1] / _doc_names(hw_id, precision, kernel_base)[0]


def distrust_evidence(doc: Dict[str, Any], dims: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    for s in doc.get("distrust_shapes", []) or []:
        if all(int(s[k]) == int(dims[k]) for k in ("E", "K", "H", "I")):
            return s
    return None


def distrust_shapes_from_folds(folds: Sequence[Dict[str, Any]],
                               dims_of: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for f in folds:
        hs = f.get("holdout_summary") or {}
        over_cd = hs.get("geomean_over_cd")
        if over_cd is not None and float(over_cd) > 1.0:
            d = dims_of(f["held_out"])
            out.append(dict(E=int(d["E"]), K=int(d["K"]), H=int(d["H"]), I=int(d["I"]),
                            held_out=f["held_out"], holdout_over_cd=float(over_cd)))
    out.sort(key=lambda s: (s["E"], s["K"], s["H"], s["I"]))
    return out


def variants_from_doc(doc: Dict[str, Any]) -> List[Variant]:
    return [Variant(name=v["name"], env=dict(v.get("env", {})), block_m=int(v["block_m"]),
                    block_m2=int(v.get("block_m2", v["block_m"])),
                    adaptive_plan=bool(v.get("adaptive_plan", False)))
            for v in doc.get("variants", [])]


def filter_legal_variants(variants: Sequence[Variant], dims: Dict[str, Any],
                          family: str) -> List[Variant]:
    from .config import static_legal, act_row_bytes
    H = int(dims["H"]); mma = str(dims.get("mma_type", ""))
    ep = int(dims.get("ep", 0) or 0)
    rb = act_row_bytes(H, mma)
    E = int(dims.get("E", 0) or 0)
    return [v for v in variants
            if static_legal(v.env, family, ep, row_bytes=rb, mma_type=mma,
                            num_experts=E) is None]


def select_from_vec(vec: Sequence[int], num_experts: int, world: int,
                    hp: HwParams, hw: HwProfile, variants: Sequence[Variant],
                    dims: Dict[str, Any], guard_residual: float = 0.0,
                    scale: float = 1.0) -> Tuple[int, float, str]:
    """Runtime selection from the all-reduced routing vector (pure-Python reference)."""
    from .features import reduce_routing_vec, rows_to_feature_dicts
    vals = vec.tolist() if hasattr(vec, "tolist") else list(vec)
    if scale != 1.0:
        vals = [int(v * scale + 0.5) for v in vals]
    bms = _distinct_bms(variants)
    rows = reduce_routing_vec(vals, num_experts, world, tuple(bms))
    feats = rows_to_feature_dicts(rows, tuple(bms))
    preds = [predict_features(v, feats, dims, hp, hw) for v in variants]
    idx = min(range(len(variants)), key=lambda i: preds[i])
    dname = next((i for i, v in enumerate(variants) if not v.env), None)
    if guard_residual > 0 and dname is not None and idx != dname:
        if preds[idx] > preds[dname] * (1.0 - guard_residual):
            idx = dname
    return idx, preds[idx], variants[idx].name


# =============================================================================
# Packed flat table for the zero-overhead C++ / Python runtime selector
# =============================================================================
HW_COEFF_STRIDE = 32
HW_META_STRIDE = 5
HW_FLAG_ADAPTIVE = 1 << 0
HW_FLAG_OWNER_COMM = 1 << 1
_HW_I32_TYPECODE = "i" if array.array("i").itemsize == 4 else "l"


def _resolve_cpp_hw_selectors() -> Tuple[Any, Any]:
    try:
        from .. import _C
    except (ImportError, ValueError):
        return None, None
    if _C is not None and not getattr(_C, "_weave_rocm_stub", False):
        return (getattr(_C, "select_amd_hwmodel_from_rows", None),
                getattr(_C, "select_amd_hwmodel_from_vec", None))
    return None, None


_CPP_HW_ROWS, _CPP_HW_VEC = _resolve_cpp_hw_selectors()


def has_cpp_hw_selector() -> bool:
    return _CPP_HW_VEC is not None


@dataclass(frozen=True)
class HwTable:
    bms: Tuple[int, ...]
    names: Tuple[str, ...]
    params_buf: Any
    meta_buf: Any
    adtab_buf: Any
    num_variants: int
    default_idx: int
    epr: int = 0
    world: int = 0


def pack_hw_table(hp: HwParams, hw: HwProfile, variants: Sequence[Variant],
                  dims: Dict[str, Any]) -> HwTable:
    """Precompute all routing-independent timeline constants for this shape (once)."""
    bms = tuple(_distinct_bms(variants))
    bm_idx = {bm: i for i, bm in enumerate(bms)}
    params = array.array("d")
    meta = array.array(_HW_I32_TYPECODE)
    adtab = array.array("d")
    names: List[str] = []
    default_idx = -1
    for v in variants:
        names.append(v.name)
        if not v.env and default_idx < 0:
            default_idx = len(names) - 1
        c = _variant_constants(v, dims, hp, hw)
        bm1 = int(v.block_m); bm2 = int(v.bm2())
        adaptive = c["adaptive"]
        ad_off = 0
        if adaptive:
            ad_off = len(adtab)
            af1, ae1, af2, ae2 = c["ad_lut"]
            for arr in (af1, ae1, af2, ae2):
                adtab.extend(arr)
            tf1 = te1 = tf2 = te2 = 0.0
        else:
            tf1, te1, tf2, te2 = c["fixed"]
        owner_comm = 1.0 if c["owner"] != "epi" else 0.0
        params.extend((tf1, te1, tf2, te2,
                       c["t_wp"], 0.0, c["act_row"], c["e_conc_cap"],
                       c["N1"], c["N2"], c["C"],
                       c["rho0"], c["kappa_norm"], c["alpha"], c["c_cont"],
                       c["psi"], c["scat_row"], c["epi_row"], c["factor"], c["hoff"],
                       owner_comm, c["t0"], c["head_rows"], c["t_tail"], c["combine_row"],
                       float(bm1), float(bm2), 1.0 if adaptive else 0.0,
                       c["gamma_epi"], c["cold_exp_w"], c["psi_head"], 0.0))
        flags = (HW_FLAG_ADAPTIVE if adaptive else 0) | (HW_FLAG_OWNER_COMM if owner_comm else 0)
        meta.extend((bm_idx[bm1], bm_idx[bm2], flags, ad_off, bm1))
    E_dim = int(dims.get("E", 0) or 0)
    W_raw = int(dims.get("ep", 0) or 0)
    W_eff = W_raw if W_raw > 0 else 1
    epr = E_dim // W_eff if (E_dim > 0 and E_dim % W_eff == 0) else 0
    return HwTable(bms=bms, names=tuple(names), params_buf=params, meta_buf=meta,
                   adtab_buf=adtab, num_variants=len(names), default_idx=default_idx,
                   epr=epr, world=W_raw)


def _constants_from_params(params, meta, adtab, v: int) -> Dict[str, Any]:
    """Rebuild the _rank_total constants dict from one packed variant row (Python fallback)."""
    po = v * HW_COEFF_STRIDE; mo = v * HW_META_STRIDE
    flags = meta[mo + 2]; ad_off = meta[mo + 3]
    adaptive = bool(flags & HW_FLAG_ADAPTIVE)
    owner = "comm" if (flags & HW_FLAG_OWNER_COMM) else "epi"
    fixed = (params[po], params[po + 1], params[po + 2], params[po + 3])
    ad_lut = None
    if adaptive:
        af1 = list(adtab[ad_off:ad_off + 5]); ae1 = list(adtab[ad_off + 5:ad_off + 10])
        af2 = list(adtab[ad_off + 10:ad_off + 15]); ae2 = list(adtab[ad_off + 15:ad_off + 20])
        ad_lut = (af1, ae1, af2, ae2)
    return dict(adaptive=adaptive, fixed=fixed, ad_lut=ad_lut,
                bm1=int(params[po + 25]), bm2=int(params[po + 26]),
                t_wp=params[po + 4], act_row=params[po + 6], e_conc_cap=params[po + 7],
                N1=params[po + 8], N2=params[po + 9], C=params[po + 10],
                rho0=params[po + 11], kappa_norm=params[po + 12],
                alpha=params[po + 13], c_cont=params[po + 14], gamma_epi=params[po + 28],
                cold_exp_w=params[po + 29],
                psi=params[po + 15], psi_head=params[po + 30], scat_row=params[po + 16],
                epi_row=params[po + 17],
                factor=params[po + 18], hoff=params[po + 19], owner=owner,
                t0=params[po + 21], head_rows=params[po + 22], t_tail=params[po + 23],
                combine_row=params[po + 24])


def _select_hw_rows_py(table: HwTable, rows: Sequence[Sequence[int]],
                       default_block_m: int = -1, guard_residual: float = 0.0) -> Tuple[int, float, float]:
    """Pure-Python packed-table selector, bit-for-bit identical to C++ select_hwmodel_core."""
    n_bm = len(table.bms)
    r_col = 2 + n_bm
    u_col = 3 + n_bm; h_col = 4 + n_bm; tile_col = 7 + n_bm
    tier_col = 8 + n_bm; first_col = 13 + n_bm
    params = table.params_buf; meta = table.meta_buf; adtab = table.adtab_buf
    n_var = table.num_variants
    mean_rows = sum(float(r[1]) for r in rows) / max(1, len(rows))
    totals: List[float] = [0.0] * n_var
    best_idx = 0; best_us = math.inf
    ref_idx = -1; ref_us = math.inf
    min1 = math.inf; min2 = math.inf
    for v in range(n_var):
        mo = v * HW_META_STRIDE
        c1 = 2 + meta[mo]; c2 = 2 + meta[mo + 1]; bm1_val = meta[mo + 4]
        c = _constants_from_params(params, meta, adtab, v)
        worst = 0.0
        for r in rows:
            n_act = float(r[0]); d_rows = float(r[1])
            if c["adaptive"]:
                K1 = K2 = float(r[tile_col])
                if len(r) >= first_col + 5:
                    tiers = [float(r[tier_col + t]) for t in range(5)]
                    firsts = [float(r[first_col + t]) for t in range(5)]
                else:
                    tiers = [0.0, 0.0, 0.0, 0.0, K1]
                    firsts = [0.0, 0.0, 0.0, 0.0, n_act]
            else:
                K1 = float(r[c1]); K2 = float(r[c2])
                tiers = [0.0] * 5; firsts = [0.0] * 5
            d_uin = float(r[u_col]); d_hot = float(r[h_col]); d_rin = float(r[r_col])
            total_j = _rank_total(c, n_act, d_rows, K1, K2, tiers, firsts, d_hot, d_uin,
                                  mean_rows, d_rin)
            if total_j > worst: worst = total_j
        totals[v] = worst
        if worst < best_us:
            best_us = worst; best_idx = v
        if table.default_idx >= 0:
            if v == table.default_idx and worst < ref_us:
                ref_us = worst; ref_idx = v
        elif default_block_m > 0 and bm1_val == default_block_m and worst < ref_us:
            ref_us = worst; ref_idx = v
        if worst < min1:
            min2 = min1; min1 = worst
        elif worst < min2:
            min2 = worst
    if guard_residual > 0.0 and ref_idx >= 0 and best_idx != ref_idx and ref_us > 0.0:
        if best_us > ref_us * (1.0 - guard_residual):
            best_idx, best_us = ref_idx, ref_us
    margin = ((min2 - best_us) / best_us if best_us > 0.0 else math.inf) if n_var > 1 else math.inf
    return best_idx, best_us, margin


def select_hw_table_rows(table: HwTable, rows: Sequence[Sequence[int]],
                         default_block_m: Optional[int] = None,
                         guard_residual: float = 0.0,
                         hists: Optional[Sequence[int]] = None,
                         hist_epr: int = 0) -> Tuple[int, float, float]:
    if not rows:
        raise ValueError("empty feature matrix")
    row_w = len(rows[0])
    if any(len(r) != row_w for r in rows):
        raise ValueError("inconsistent feature row widths")
    if row_w < 8 + len(table.bms):
        raise ValueError(f"feature row width {row_w} < minimum {8 + len(table.bms)}")
    epr_arg = int(hist_epr)
    if hists is not None or epr_arg != 0:
        expected_epr = int(getattr(table, "epr", 0) or 0)
        if (hists is None or epr_arg <= 0
                or (expected_epr > 0 and epr_arg != expected_epr)
                or len(hists) != len(rows) * epr_arg):
            raise ValueError(
                "select_hw_table_rows (tiered5): invalid hists/hist_epr "
                f"(expected hist_epr={expected_epr}, len={len(rows) * (expected_epr or epr_arg)}; "
                f"got hists={'None' if hists is None else len(hists)}, hist_epr={epr_arg})")
    def_bm = int(default_block_m) if default_block_m is not None else -1
    if _CPP_HW_ROWS is not None:
        return _CPP_HW_ROWS([list(map(int, r)) for r in rows], table.params_buf, table.meta_buf,
                            table.adtab_buf, table.num_variants, len(table.bms),
                            table.default_idx, def_bm, float(guard_residual))
    return _select_hw_rows_py(table, rows, def_bm, float(guard_residual))


def select_hw_table_vec(table: HwTable, cpu_vec: Any, num_experts: int, world: int,
                        default_block_m: Optional[int] = None,
                        guard_residual: float = 0.0, scale: float = 1.0) -> Tuple[int, float, float]:
    sc = float(scale)
    def_bm = int(default_block_m) if default_block_m is not None else -1
    gr = float(guard_residual)
    if _CPP_HW_VEC is not None:
        t = cpu_vec
        if not hasattr(t, "is_cpu"):
            try:
                import torch
                t = torch.tensor(list(cpu_vec), dtype=torch.int32)
            except (ImportError, AttributeError):
                t = None
        if t is not None and getattr(t, "is_cpu", False):
            if sc == 1.0:
                return _CPP_HW_VEC(t, int(num_experts), int(world), list(table.bms),
                                   table.params_buf, table.meta_buf, table.adtab_buf,
                                   table.num_variants, table.default_idx, def_bm, gr)
            return _CPP_HW_VEC(t, int(num_experts), int(world), list(table.bms),
                               table.params_buf, table.meta_buf, table.adtab_buf,
                               table.num_variants, table.default_idx, def_bm, gr, sc)
    vec = cpu_vec
    if sc != 1.0:
        vals = cpu_vec.tolist() if hasattr(cpu_vec, "tolist") else list(cpu_vec)
        vec = [int(v * sc + 0.5) for v in vals]
    from .features import reduce_routing_vec
    rows = reduce_routing_vec(vec, int(num_experts), int(world), table.bms)
    return _select_hw_rows_py(table, rows, def_bm, gr)


def fit_hwparams(points: Sequence[Dict[str, Any]], variants: Sequence[Variant],
                 hw: HwProfile, precision: str, *, fit_comm_eff: bool = True,
                 max_nfev: int = 400, verbose: int = 0,
                 curve_pool: Optional[Dict] = None,
                 b_mem_fixed: Optional[float] = None,
                 x0: Optional[Sequence[float]] = None,
                 t0_max: float = 500.0,
                 epi_hidden: bool = False) -> Tuple[HwParams, Dict[str, Any]]:
    """Fit shared hardware coefficients from pooled multi-model calibration points.

    ``points`` entries: ``{feat, us, dims, variant}``.  GEMM tile times are pinned to the
    Scheme B measured curves (curve_pool) / Route A; only the shared timeline coefficients
    (c_cont, alpha_wave, rho_0, kappa_l2, s_sm, t0, t_tail, b_epi, comm efficiencies, ...)
    are fitted.  No model identity enters the parameters.  Returns (HwParams, fit_stats).
    """
    import numpy as np
    from scipy.optimize import least_squares

    family = hw.family
    vmap = {v.name: v for v in variants}
    # A point may carry every rank's feature row (``ranks``); the synchronized kernel is
    # bottleneck-bound, so its prediction is the MAX over ranks, exactly like
    # predict_features.  A single ``feat`` is the one-rank special case.
    rows = []
    groups = []
    for pt in points:
        v = vmap.get(pt["variant"])
        if v is None:
            continue
        feats = pt.get("ranks") or [pt["feat"]]
        start = len(rows)
        for f in feats:
            rows.append((v, f, pt["dims"], float(pt["us"])))
        groups.append((start, len(rows)))
    if not rows:
        raise ValueError("no calibration rows to fit")
    n = len(rows)
    n_pts = len(groups)
    y_pt = np.array([rows[a][3] for a, _ in groups])
    inv_y_pt = 1.0 / np.maximum(y_pt, 1e-6)
    warps_list = sorted({_comm_warps(v) for v in variants})
    warps_index = {w: i for i, w in enumerate(warps_list)}
    nw = len(warps_list)
    split_list = sorted({_cu_split(v, family) for v in variants})
    split_index = {s: i for i, s in enumerate(split_list)}
    ns = len(split_list)
    # One mainloop efficiency per GEMM geometry, not per CU_WAVE_SPLIT spelling:
    #   * 0-8 keeps every CTA computing (V1864_GEMM_CTAS == num_sms, see _gemm_ctas) and
    #     measures within 1% of the unset split on 95% of cells.
    #   * 8-0 does drop to num_sms-16 compute CTAs, but the comm-free gemm probe (r_in=u_in=0)
    #     measures its GEMM makespan at 0.95-1.04x the unset split on 5 of 6 shapes: the
    #     mainloop is bandwidth-bound, so fewer compute CTAs cost almost nothing.  Its ~+9.5%
    #     end-to-end regression is therefore a COMM effect and belongs in cu_in/out_eff.
    # Separate parameters let the fit invent a 2.25x compute speedup for 8-0 to cancel an
    # over-priced comm path, which then made the selector pick the slowest arm.
    cc_group: List[int] = []
    cc_seen: Dict[str, int] = {}
    for s in split_list:
        canon = "auto" if s in ("0-8", "8-0") else s
        if canon not in cc_seen:
            cc_seen[canon] = len(cc_seen)
        cc_group.append(cc_seen[canon])
    ncc = len(cc_seen)
    cc_gidx = np.array(cc_group, dtype=np.int64)
    vh_list = sorted({_v_head(v) for v in variants})
    vh_index = {h: i for i, h in enumerate(vh_list)}
    vh_fit = [h for h in vh_list if h != 0]

    # Precompute the routing-independent GEMM structure + routing integers per point.
    consts = []
    y = np.zeros(n)
    nact = np.zeros(n); rows_a = np.zeros(n); uin = np.zeros(n); hot_a = np.zeros(n)
    rin = np.zeros(n)
    mean_a = np.zeros(n); K1a = np.zeros(n); K2a = np.zeros(n)
    tiers_a = np.zeros((n, 5)); firsts_a = np.zeros((n, 5))
    widx = np.zeros(n, dtype=int); sidx = np.zeros(n, dtype=int)
    vidx = np.zeros(n, dtype=int)
    bin0 = np.zeros(n); bout0 = np.zeros(n)
    epi_row = np.zeros(n); scat_row = np.zeros(n); psi_row = np.zeros(n)
    owner_comm = np.zeros(n, dtype=bool); is_hsplit = np.zeros(n, dtype=bool)
    for i, (v, f, d, us) in enumerate(rows):
        c = _variant_constants(v, d, HwParams(hw_id=hw.hw_id, precision=precision, family=family,
                                              num_sms=hw.num_sms, b_mem=hw.b_stream_gbps or hw.b_hbm_gbps,
                                              b_epi=1000.0, t_hoff=0.0, t0=0.0,
                                              epi_hidden=epi_hidden), hw)
        consts.append(c)
        mean = float(f.get("mean_rows", f["rows"]))
        routing = _feat_routing(f, v, mean)
        (nact[i], rows_a[i], K1a[i], K2a[i], tt, ff, hot_a[i], uin[i], mean_a[i],
         rin[i]) = routing
        tiers_a[i] = tt; firsts_a[i] = ff
        warps = _comm_warps(v); d_sms = _active_sms(v, hw, warps)
        q = _reg_pull_bytes(v, hw, warps, int(d["H"]), byte_widths(d.get("mma_type", precision))[1])
        bin0[i] = min(hw.b_in(d_sms, warps), d_sms * warps * hw.b_w(q))
        bout0[i] = hw.b_out(_scatter_sms(v, hw, d_sms), warps)
        widx[i] = warps_index[warps]; sidx[i] = split_index[_cu_split(v, family)]
        vidx[i] = vh_index[_v_head(v)]
        b_w, b_a, b_o = byte_widths(d.get("mma_type", precision))
        epi_row[i] = b_a * int(d["I"]) + b_o * int(d["H"])
        scat_row[i] = int(d["H"]) * b_o
        psi_row[i] = int(d["H"]) * b_a
        owner_comm[i] = (_scatter_owner(v, family) != "epi")
        is_hsplit[i] = (family == "hopper" and not v.env)
        y[i] = us

    # parameter vector (log where positive): b_mem, b_epi, t0, t_tail, t_hoff,
    # c_cont, alpha_wave, rho_0, kappa_l2, s_sm, head_rows, default_comp_factor,
    # comm_in_eff[nw], comm_out_eff[nw], tc_dw_eff[nw-1], cu_comp_eff[ns], cu_in_eff[ns],
    # cu_out_eff[ns], gamma_epi, b_combine, v_head_in_eff[len(vh_fit)]
    b_stream = float(getattr(hw, "b_stream_gbps", 0.0) or 0.0)
    p0 = [math.log(max(b_stream or hw.b_hbm_gbps, 1.0)), math.log(1000.0),
          math.log(40.0), math.log(5.0), math.log(2.0),
          0.25, 0.5, 0.5, math.log(1.0), 0.0, math.log(64.0), 1.0]
    lo = [math.log(100.0), math.log(50.0), math.log(1.0), math.log(0.01), math.log(0.05),
          0.0, 0.0, 0.0, math.log(0.05), 0.0, math.log(8.0), 1.0]
    # s_sm is pinned ~0: WEAVE_DISPATCH_ACTIVE_SMS is a COMM-only knob on the persistent
    # 80-CTA EP8 kernel (it never changes the GEMM mainloop), and d_sms already prices the
    # dispatch pull bandwidth through b_in(d_sms, warps).  Applying it to the compute factor
    # was physically inverted and let the fit fake compute speedups for sm0/d16 arms.
    hi = [math.log(20000.0), math.log(20000.0), math.log(t0_max), math.log(200.0), math.log(50.0),
          0.5, 2.0, 1.0, math.log(20.0), 1e-9, math.log(4096.0), 2.0]
    if family == "cdna3":
        # tests/test_cross_ep_scheme_b.py::test_amd_mi308x_physical_params_and_monotonic_5tier_curves
        lo[6] = 0.01
        # default_comp_factor only reaches the timeline on the hopper empty-env path
        # (_variant_constants), so on CDNA3 it is unidentifiable; the contract pins it to
        # exactly 1.0 and a free bound lets the optimizer drift it by 1e-10.
        p0[11] = 1.0; lo[11] = 1.0; hi[11] = 1.0 + 1e-12
    measured_idx = []
    if b_stream > 0.0:
        v0 = math.log(b_stream); p0[0] = v0; lo[0] = v0 - 1e-9; hi[0] = v0 + 1e-9; measured_idx.append(0)
    if b_mem_fixed is not None:
        v0 = math.log(float(b_mem_fixed))
        p0[0] = v0; lo[0] = v0 - 1e-9; hi[0] = v0 + 1e-9; measured_idx.append(0)
    if epi_hidden:
        # The measured Scheme B stage landmarks already contain the epilogue, so b_epi is
        # unidentifiable; hold it at the HBM roofline instead of letting it drift to a fudge.
        v1 = math.log(float(hw.b_hbm_gbps))
        p0[1] = v1; lo[1] = v1 - 1e-9; hi[1] = v1 + 1e-9; measured_idx.append(1)
    ce0 = len(p0)
    for _ in range(nw):
        p0.append(math.log(0.5)); lo.append(math.log(0.02)); hi.append(math.log(1.0))
    co0 = len(p0)
    for _ in range(nw):
        p0.append(math.log(0.5)); lo.append(math.log(0.02)); hi.append(math.log(1.0))
    dw_ref = warps_list[0]
    dw_fit = [w for w in warps_list if w != dw_ref]
    dw0 = len(p0)
    for _ in dw_fit:
        p0.append(math.log(0.8)); lo.append(math.log(0.2)); hi.append(math.log(1.0))
    cc0 = len(p0)
    cc_lo, cc_hi = (0.35, 1.5) if family == "cdna3" else (0.05, 2.0)
    cc_init = min(max(0.3, cc_lo * 1.05), cc_hi * 0.95)
    for _ in range(ncc):
        p0.append(math.log(cc_init)); lo.append(math.log(cc_lo)); hi.append(math.log(cc_hi))
    ci0 = len(p0)
    for _ in range(ns):
        p0.append(math.log(1.0)); lo.append(math.log(0.2)); hi.append(math.log(1.5))
    co2 = len(p0)
    co_hi = 1.0 if family == "cdna3" else 1.5
    for _ in range(ns):
        p0.append(math.log(min(1.0, 0.9 * co_hi))); lo.append(math.log(0.2)); hi.append(math.log(co_hi))
    # gamma_epi: symmetric epilogue/scatter overlap.  1.0 reproduces the legacy blocking
    # drain exactly (max+min == sum), so the fit starts from the backward-compatible value.
    ge0 = len(p0)
    p0.append(1.0); lo.append(0.05); hi.append(1.0)
    # b_combine: EP home-combine interconnect bandwidth.  On CDNA3 this is the measured
    # xGMI combine range, not HBM; elsewhere it may reach the HBM roofline.
    bc0 = len(p0)
    bc_hi = 400.0 if family == "cdna3" else 20000.0
    p0.append(math.log(289.21 if family == "cdna3" else 1000.0))
    lo.append(math.log(100.0)); hi.append(math.log(bc_hi))
    vh0 = len(p0)
    for _ in vh_fit:
        p0.append(math.log(1.0)); lo.append(math.log(0.5)); hi.append(math.log(2.0))
    # w_stream_eff: realized fraction of the L0 sequential-stream peak on the cold grouped
    # weight pass.  <= 1 by construction (a scattered working set cannot beat STREAM).
    ws0 = len(p0)
    p0.append(0.6); lo.append(0.2); hi.append(1.0)
    p0 = np.array(p0); lo = np.array(lo); hi = np.array(hi)
    if x0 is not None:
        p0 = np.clip(np.asarray(x0, dtype=float), lo + 1e-12, hi - 1e-12)

    def vpred(x):
        b_mem = math.exp(x[0]) * 1e3; b_epi = math.exp(x[1]) * 1e3
        t0 = math.exp(x[2]); t_tail = math.exp(x[3]); t_hoff = math.exp(x[4])
        c_cont = float(x[5]); alpha = float(x[6]); rho0 = float(x[7])
        kappa_l2 = math.exp(x[8]); s_sm = float(x[9]); head_rows = math.exp(x[10])
        dcf = float(x[11])
        ie = np.exp(x[ce0:ce0 + nw])[widx] if fit_comm_eff else np.ones(n)
        oe = np.exp(x[co0:co0 + nw])[widx] if fit_comm_eff else np.ones(n)
        dw = np.ones(nw)
        for j, w in enumerate(dw_fit):
            dw[warps_index[w]] = math.exp(x[dw0 + j])
        dwf = dw[widx]
        cu_comp = np.exp(x[cc0:cc0 + ncc])[cc_gidx[sidx]]
        cu_in = np.exp(x[ci0:ci0 + ns])[sidx]
        cu_out = np.exp(x[co2:co2 + ns])[sidx]
        gamma_epi = float(x[ge0]); b_comb = math.exp(x[bc0]) * 1e3
        b_wpass = b_mem * float(x[ws0])
        vh = np.ones(len(vh_list))
        for j, h in enumerate(vh_fit):
            vh[vh_index[h]] = math.exp(x[vh0 + j])
        vhe = vh[vidx]
        out = np.zeros(n)
        for i in range(n):
            c = dict(consts[i])
            H = int(rows[i][2]["H"]); I = int(rows[i][2]["I"])
            b_w, b_a, b_o = byte_widths(rows[i][2].get("mma_type", precision))
            c["t_wp"] = 3.0 * H * I * b_w / b_mem
            c["act_row"] = b_a * (H + I) / b_mem
            c["combine_row"] = H * b_o / b_comb
            c["kappa_norm"] = kappa_l2 * (L2_BYTES.get(family, 256 * 1024 * 1024)) / (3.0 * H * I * b_w)
            c["rho0"] = rho0; c["alpha"] = alpha; c["c_cont"] = c_cont
            c["gamma_epi"] = gamma_epi
            c["psi"] = psi_row[i] / (bin0[i] * ie[i] * vhe[i] * cu_in[i] * 1e3) if bin0[i] > 0 else 0.0
            c["psi_head"] = c["psi"]
            c["scat_row"] = scat_row[i] / (bout0[i] * oe[i] * cu_out[i] * 1e3) if bout0[i] > 0 else 0.0
            c["epi_row"] = 0.0 if epi_hidden else epi_row[i] / b_epi
            phi = 1.0 - s_sm * (1.0 - c["d_sms"] / float(hw.num_sms))
            c["factor"] = phi * cu_comp[i] * dwf[i] * (dcf if is_hsplit[i] else 1.0)
            c["hoff"] = t_hoff if owner_comm[i] else 0.0
            c["t0"] = t0; c["t_tail"] = t_tail; c["head_rows"] = head_rows if c["v_head"] > 0 else 0.0
            out[i] = _rank_total(c, nact[i], rows_a[i], K1a[i], K2a[i],
                                 tiers_a[i], firsts_a[i], hot_a[i], uin[i], mean_a[i], rin[i])
        if n_pts == n:
            return out
        res = np.zeros(n_pts)
        for gi, (a, b) in enumerate(groups):
            res[gi] = float(np.max(out[a:b]))
        return res

    def resid(x):
        return (vpred(x) - y_pt) * inv_y_pt

    sol = least_squares(resid, p0, bounds=(lo, hi), x_scale="jac", loss="soft_l1",
                        f_scale=0.1, max_nfev=max_nfev, verbose=verbose)
    x = sol.x
    ie = {str(w): (math.exp(x[ce0 + i]) if fit_comm_eff else 1.0) for i, w in enumerate(warps_list)}
    oe = {str(w): (math.exp(x[co0 + i]) if fit_comm_eff else 1.0) for i, w in enumerate(warps_list)}
    de = {str(dw_ref): 1.0}
    for j, w in enumerate(dw_fit):
        de[str(w)] = math.exp(x[dw0 + j])
    hp = HwParams(hw_id=hw.hw_id, precision=precision, family=family, num_sms=hw.num_sms,
                  b_mem=math.exp(x[0]), b_epi=math.exp(x[1]), t0=math.exp(x[2]),
                  t_tail=math.exp(x[3]), t_hoff=math.exp(x[4]), c_cont=float(x[5]),
                  gamma_epi=float(x[ge0]), b_combine=math.exp(x[bc0]),
                  w_stream_eff=float(x[ws0]),
                  alpha_wave=float(x[6]), rho_0=float(x[7]), kappa_l2=math.exp(x[8]),
                  s_sm=float(x[9]), head_rows=math.exp(x[10]),
                  default_comp_factor=1.0 if family == "cdna3" else float(x[11]),
                  comm_in_eff=ie, comm_out_eff=oe, tc_dw_eff=de,
                  v_head_in_eff={str(h): (math.exp(x[vh0 + vh_fit.index(h)])
                                          if h in vh_fit else 1.0) for h in vh_list},
                  cu_comp_eff={s: math.exp(x[cc0 + cc_group[i]]) for i, s in enumerate(split_list)},
                  cu_in_eff={s: math.exp(x[ci0 + i]) for i, s in enumerate(split_list)},
                  cu_out_eff={s: math.exp(x[co2 + i]) for i, s in enumerate(split_list)})
    if b_stream > 0.0:
        hp.b_mem = b_stream
    if b_mem_fixed is not None:
        hp.b_mem = float(b_mem_fixed)
    if epi_hidden:
        hp.epi_hidden = True
    has_comm_scatter = any(_scatter_owner(v, family) != "epi" for v in variants)
    if not has_comm_scatter:
        hp.t_hoff = 0.0
    if hp.b_epi >= 0.99 * 20000.0:
        hp.epi_hidden = True
        b_write = float(getattr(hw, "b_write_gbps", 0.0) or 0.0)
        if b_write > 0.0:
            hp.b_epi = b_write
    pred = vpred(x)
    rel = (pred - y_pt) / y_pt
    stats = dict(n=n_pts, n_rank_rows=n, rms_rel=float(np.sqrt(np.mean(rel ** 2))),
                 max_abs_rel=float(np.max(np.abs(rel))),
                 median_abs_rel=float(np.median(np.abs(rel))),
                 nfev=int(sol.nfev), cost=float(sol.cost),
                 fit_comm_eff=fit_comm_eff,
                 measured=dict(b_stream_gbps=b_stream), measured_fixed=measured_idx,
                 epi_hidden=hp.epi_hidden, t_hoff_active=has_comm_scatter,
                 disabled=([] if has_comm_scatter else ["t_hoff"]))
    return hp, stats


def __getattr__(name: str) -> Any:
    if name in ("explain_selection", "explain_last_selection"):
        from . import explain
        return getattr(explain, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
