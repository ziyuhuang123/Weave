"""Scheme B physical cost model: a real three-stage GPU timeline, no p-norm, no P_tc table.

Every coefficient is a *hardware* quantity measured once per (machine, precision) -- never
per model and never per candidate config -- so an unseen MoE shape (any E, K, H, I, token
count, EP) is scored without re-calibration.

Per-rank three-stage timeline (microseconds), with routing counts m_e, M=sum_e m_e:

    K      = sum_e ceil(m_e / BM)                    (exact per-expert tile count)
    J      = K * (N1 + N2)                           (scheduler tasks, N1=2I/256, N2=H/256)
    Q_wave = C*ceil(J/C)/J,  f_wave = 1 + alpha_wave*(Q_wave - 1),  C = num_SMs/cluster_size
    T_GEMM = (J/C) * tau * f_wave                    (explicit SM/Cluster wave quantization)
    rho_L2 = rho0 * W_act/(W_act + kappa_l2*C_L2),   W_act = N_act*3*H*I*b_w
    T_GEMM += (K - N_act)*rho_L2*3*H*I*b_w / B_mem   (extra-tile HBM weight reload)
    T_GEMM = max(T_GEMM, M*b_a*(H+I)/B_mem, hot-expert task waves * tau)
    phi_SM = 1 - s_sm*(1 - N_c/N_SM)                 (SMs released to compute)
    T_head = T0 + M_first*H*b_a / B_in(N_head, w)
    T_comp_pipe = T_GEMM*phi_SM + T_epi + (T_scat if epilogue owns scatter else T_hoff)
    T_comm_pipe = (D_in - M_first)*H*b_a/B_in(N_c,w) + (T_scat if comm owns scatter else 0)
    T_mid  = max(T_comp_pipe, T_comm_pipe) + c_cont*min(T_comp_pipe, T_comm_pipe)
    T_tail = M*H*b_o/B_combine + hot_straggler*max_e m_e
    T      = T_head + T_mid + T_tail

``tau`` is the **measured** per-task-wave GEMM time of the exact compiled config
(``gemmcurve.GemmCurve``, Scheme B, produced by ``tools/gemm_probe.py`` on this machine),
or -- only for an ``(H, I)`` never probed here -- the Route A first-principles roofline
built from ONE ``p_peak``, the measured ``B_mem``, Little's Law on the mainloop stage ring,
the UMMA M-atom fill fraction and EPI_STAGES serialization.  The former per-BLOCK_M
``P_tc`` fitted-throughput dictionary and the ``(comp^p + comm^p)^(1/p)`` overlap blend are
both gone: tile-height / EPI_STAGES / BK / SMEM-stage dependence is measured, and overlap
is a head/body/tail timeline with a single contention coefficient ``c_cont``.

``D_in`` and ``M_out`` are ``u_in`` under DEDUP_MODE=1 and ``r_in`` otherwise, so dedup
changes the pulled and scattered volume instead of being a no-op.

Physical quantities, each with a cause, parametrized explicitly (no black-box coefficients):

* ``b_mem`` / ``b_epi`` are *effective* streaming / writeback bandwidths (the L0 peak ``b_hbm``
  is an upper bound; the grouped-GEMM access pattern achieves a fraction of it).
* ``comm_in_eff`` / ``comm_out_eff`` scale the L0 all-to-all ingress / egress curves to the
  kernel's realized pull / scatter bandwidth (register-pull chunking, dedup, staging).
* ``t_hoff`` is the comm-scatter role-switch synchronization overhead (paper T_hoff).
* ``t0`` is the fixed launch + cross-rank sync latency (T_head's constant part; the
  host-launched v1/v2 kernels pay it, unlike the paper's on-device CTA0 selection).
* ``alpha_wave`` scales the tail-wave penalty; at 1.0 the product ``(J/C)*f_wave`` is
  exactly ``ceil(J/C)``, the literal wave-quantized time.
* ``rho0`` / ``kappa_l2`` set the L2 weight-reload probability from the *real* hardware L2
  capacity and the active-expert weight working set, not from a fitted per-shape constant.
* ``s_sm`` is the compute speed-up from releasing SMs to the GEMM (phi_SM).
* ``c_cont`` is the single head/body/tail contention coefficient of the middle stage.

The model is pure Python (no torch), usable from the offline LOO study and the runtime
selector.  The C++ port exists (``_C.select_hwmodel_from_vec`` / ``select_hwmodel_from_rows``,
``csrc/apis/routing_features.hpp``) and must reproduce it bit-for-bit.

API surface, so a reader does not mistake calibration tooling for dead code:

* Runtime hot path: ``select_hw_table_vec`` (fused reduce + select from the all-reduced CPU
  routing vector, one C++ call, zero per-step allocation) and ``pack_hw_table`` /
  ``filter_legal_variants`` / ``deploy_doc_path``, which run once at profile load.
* Public calibration and parity tools, called from the offline study and the tests rather
  than per step: ``fit_hwparams`` (fit hardware coefficients from pooled multi-model points),
  ``select_hw_table_rows`` (the rows-form twin of ``select_hw_table_vec``, kept so the C++
  rows entry point has a Python reference to be compared against) and ``has_cpp_hw_selector``
  (reports whether the compiled selector is available).
"""
from __future__ import annotations

import array
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .costmodel import HwProfile, Variant

HW_MODEL_SCHEMA = "weave_costmodel_hwmodel/v1"


def byte_widths(mma_type: str) -> Tuple[float, float, float]:
    """(b_w, b_a, b_o) bytes per weight / GEMM-activation / output element.

    Mirrors costmodel_calibrate.l0_comm_bounds and the weight-pass lower bound:
      fp8xfp4: weight fp4+scale/32, act fp8+scale/32, out bf16
      fp4xfp4: weight fp4+scale/16, act fp4+scale/16, out bf16
      bf16:    weight bf16, act bf16, out bf16
      fp8xfp8: weight fp8+block-scale, act fp8+scale/32, out bf16
    """
    m = str(mma_type or "").strip().lower()
    if m in ("fp4xfp4", "nvfp4", "1"):
        return (0.5 + 1.0 / 16.0, 0.5 + 1.0 / 16.0, 2.0)
    if m in ("bf16", "bf16xbf16", "3"):
        return (2.0, 2.0, 2.0)
    if m in ("fp8xfp4", "0"):
        return (0.5 + 1.0 / 32.0, 1.0 + 1.0 / 32.0, 2.0)
    # fp8xfp8 / fp8 / default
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
    b_mem: float                      # effective HBM streaming BW (GB/s)
    b_epi: float                      # epilogue writeback BW (GB/s)
    t_hoff: float                     # comm-scatter sync overhead (us)
    t0: float                         # launch + sync fixed latency (us), T_head constant part
    # ONE tensor-core peak, used ONLY by the Route A first-principles fallback for an
    # (H, I) this platform has never probed.  Scheme B reads the measured per-config
    # per-task-wave time from gemmcurve instead; there is no per-BM P_tc table any more.
    p_peak: float = 1500.0            # TFLOP/s (device tensor-core peak)
    # --- explicit SM/Cluster wave quantization (GOAL_SCHB Stage 1.2) ---
    cluster_size: int = 2             # SMs per cooperative cluster (v2 kernel: 2)
    alpha_wave: float = 1.0           # tail-wave penalty weight; 1.0 = literal ceil(J/C)
    # --- real hardware L2 capacity weight reload (GOAL_SCHB Stage 1.3) ---
    l2_bytes: int = 0                 # device L2 capacity; 0 -> read from the L0 fingerprint
    rho0: float = 1.0                 # reload probability scale
    kappa_l2: float = 1.0             # effective L2 share available to the weight working set
    # --- SM release / three-stage contention / tail ---
    s_sm: float = 0.0                 # phi_SM = 1 - s_sm*(1 - N_c/N_SM)
    c_cont: float = 0.25              # T_mid = max(comp,comm) + c_cont*min(comp,comm)
    b_combine: float = 0.0            # tail reduce bandwidth GB/s; 0 -> use b_mem
    v_head_tokens_per_round: int = 0  # SM103 V_HEAD unit: helper rounds of num_SMs tokens
    # Realized fraction of the isolated L0 all-to-all ingress / egress, keyed by dispatch
    # warp count.  The L0 microbenchmark gives the whole GPU to comm warps; in the mixed
    # kernel they co-reside with compute warps (registers / SM slots), so realized pull /
    # scatter bandwidth is a fraction of the isolated curve.  This is a hardware property
    # of (machine, precision, warp count), not of the model.
    comm_in_eff: Dict[str, float] = field(default_factory=lambda: {"4": 1.0})
    comm_out_eff: Dict[str, float] = field(default_factory=lambda: {"4": 1.0})
    # Tensor-core throughput fraction vs dispatch-warp count (reference warp count = 1.0).
    # More comm warps co-resident on an SM leave fewer math warps / registers, lowering the
    # realized P_tc of the candidate schedule r -- the paper's P_tc(r) dependence on r.
    tc_dw_eff: Dict[str, float] = field(default_factory=lambda: {"4": 1.0})
    hot_straggler: float = 0.0        # T_tail: us per hottest-expert row straggler (0 = off)
    # Epilogue writeback fully hidden under the mainloop (Blackwell TMEM drain): the exposed
    # B_epi term is inactive.  Set by the fit when b_epi saturates its upper bound (the data
    # cannot identify an exposed writeback bandwidth because there is none).  When True the
    # per-row epilogue term is dropped from gamma; b_epi then only records the measured local
    # write peak (hwprobe hbm_write) as an upper bound, not an exposed cost.
    epi_hidden: bool = False
    # --- Scheme B per-expert dense-curve layout (Hopper H20 `layout="sb"`) & CDNA3 ---
    layout: str = ""
    sb_params: Dict[str, Any] = field(default_factory=dict)
    sb_bench: Dict[str, Any] = field(default_factory=dict)
    knob_guard: float = 0.0
    default_preferred: bool = False
    # Exact per-expert sum_e ceil(m_e/BM)*tau(m_e) + additive incremental L2 reload + r_in scatter.
    per_expert_tau: bool = False
    additive_reload: bool = False
    # --- Unified Physical Cost Model V5 fields (strictly bounded, zero p-norm) ---
    unified_tile: bool = False        # exact 1<=r<=BM single-tile expansion (zero m>256 clamp)
    sym_epi_overlap: bool = False     # symmetric max(G,S)+gamma_epi*min(G,S) + unscaled HBM floor
    rd_concurrent: bool = False       # concurrent-expert L2 reuse distance E_conc*W_exp
    monotonic_bw: bool = False        # monotonic physical B_in=min(N_c*w*b_w, B_fab) & prefix-max B_out
    gamma_epi: float = 1.0            # epilogue-scatter overlap contention [0.05, 1.0] (1.0=legacy blocking)
    cold_exp_w: float = 0.0           # single-tile cold HBM excess weight [0, 1]
    warp_in_eff: float = 1.0          # per-warp co-resident ingress fraction of b_w [0.10, 1.0]
    fab_in_eff: float = 1.0           # full-chip fabric ingress cap fraction [0.15, 1.0]
    smem_pull_eff: float = 1.0        # SMEM-staged pull (rp=0) efficiency vs reg-direct [0.40, 1.0]
    t_atom_us: float = 0.0            # Route A affine control/atom floor at K=4096, BK=128 (0=legacy Route A)
    pad_frac: float = 0.70            # Route A partial-tile padded compute fraction [0.15, 1.0]
    epi1_pen: float = 1.0             # Blackwell BM>=256 TMEM EPI_STAGES=1 serialization multiplier
    t_split_us: float = 0.0           # Hopper official 2-kernel split (h_split) barrier overhead (us)
    split_comp_mult: float = 1.0      # Hopper official 2-kernel split dedicated-SMEM throughput factor
    # Optional raw document preserved so CDNA3 (AMD MI308X) Scheme B fields travel intact.
    raw_doc: Dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def clusters(self) -> int:
        return max(1, self.num_sms // max(1, self.cluster_size))

    def l2_capacity(self, hw: Optional[HwProfile] = None) -> int:
        if self.l2_bytes > 0:
            return int(self.l2_bytes)
        return int(getattr(hw, "l2_bytes", 0) or 0)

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

    def to_dict(self) -> Dict[str, Any]:
        d = dict(schema=HW_MODEL_SCHEMA, hw_id=self.hw_id, precision=self.precision,
                 family=self.family, num_sms=self.num_sms, b_mem=self.b_mem, b_epi=self.b_epi,
                 t_hoff=self.t_hoff, t0=self.t0, p_peak=self.p_peak,
                 cluster_size=self.cluster_size, alpha_wave=self.alpha_wave,
                 l2_bytes=self.l2_bytes, rho0=self.rho0, kappa_l2=self.kappa_l2,
                 s_sm=self.s_sm, c_cont=self.c_cont, b_combine=self.b_combine,
                 v_head_tokens_per_round=self.v_head_tokens_per_round,
                 comm_in_eff=self.comm_in_eff, comm_out_eff=self.comm_out_eff,
                 tc_dw_eff=self.tc_dw_eff, hot_straggler=self.hot_straggler,
                 epi_hidden=self.epi_hidden)
        if self.layout:
            d["layout"] = self.layout
        if self.sb_params:
            d["sb_params"] = dict(self.sb_params)
        if self.sb_bench:
            d["sb_bench"] = dict(self.sb_bench)
        if self.knob_guard:
            d["knob_guard"] = self.knob_guard
        if self.default_preferred:
            d["default_preferred"] = True
        if self.per_expert_tau:
            d["per_expert_tau"] = True
        if self.additive_reload:
            d["additive_reload"] = True
        if self.unified_tile:
            d["unified_tile"] = True
        if self.sym_epi_overlap:
            d["sym_epi_overlap"] = True
        if self.rd_concurrent:
            d["rd_concurrent"] = True
        if self.monotonic_bw:
            d["monotonic_bw"] = True
        if self.unified_tile or self.sym_epi_overlap or self.monotonic_bw:
            d["gamma_epi"] = self.gamma_epi
            d["cold_exp_w"] = self.cold_exp_w
            d["warp_in_eff"] = self.warp_in_eff
            d["fab_in_eff"] = self.fab_in_eff
            d["smem_pull_eff"] = self.smem_pull_eff
            d["t_atom_us"] = self.t_atom_us
            d["pad_frac"] = self.pad_frac
            d["epi1_pen"] = self.epi1_pen
            if self.t_split_us:
                d["t_split_us"] = self.t_split_us
            if self.split_comp_mult != 1.0:
                d["split_comp_mult"] = self.split_comp_mult
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "HwParams":
        keys = HwParams.__dataclass_fields__.keys()
        src = dict(d)
        if "gemm_bench" in src and "sb_bench" not in src:
            src["sb_bench"] = src["gemm_bench"]
        if "rho_0" in src and "rho0" not in src:
            src["rho0"] = src["rho_0"]
        kw = {k: src[k] for k in keys if k in src and k != "raw_doc"}
        kw["raw_doc"] = dict(d)
        return HwParams(**kw)


def _comm_warps(v: Variant) -> int:
    return int(v.env.get("WEAVE_DISPATCH_WARPS", "4") or 4)


def _reg_pull_bytes(v: Variant, hw: HwProfile, warps: int, H: int, b_a: float) -> int:
    """Effective register-pull chunk q (bytes in flight per warp): explicit env or L0-derived."""
    q = int(v.env.get("WEAVE_REG_PULL_BYTES", "0") or 0)
    if q > 0:
        return q
    row_bytes = int(round(H * b_a))
    q = hw.reg_pull_bytes(warps, row_bytes=row_bytes)
    if q <= 0:
        # row not divisible by a legal chunk: fall back to the largest legal chunk <= row
        legal = [k for k in (1024, 2048, 4096) if k <= row_bytes]
        q = max(legal) if legal else 2048
    return q


def _active_sms(v: Variant, hw: HwProfile, warps: int) -> int:
    d = int(v.env.get("WEAVE_DISPATCH_ACTIVE_SMS", "0") or 0)
    if d > 0:
        return min(d, hw.num_sms)
    d = hw.dispatch_active_sms(warps)
    return hw.num_sms if d <= 0 else min(d, hw.num_sms)


def _scatter_owner(v: Variant, family: str, unified: bool = False) -> str:
    o = v.env.get("WEAVE_SCATTER_OWNER", "")
    if o:
        return "comm" if o == "comm_only" else "epi"
    if unified and family == "hopper":
        return "epi"
    return "epi" if family == "blackwell" else "comm"


def _monotonic_hw_bw(hw: HwProfile) -> Tuple[float, float, Dict[int, List[Tuple[int, float]]]]:
    """Monotonic physical ingress/egress invariants from L0 hwprobe (immune to probe spikes)."""
    import statistics as _st
    b_warp_lin = 0.0
    if hw.b_w_gbps:
        vals = [float(v) for k, v in hw.b_w_gbps.items() if int(k) >= 2048 and float(v) > 0]
        if vals:
            b_warp_lin = _st.median(vals)
    if b_warp_lin <= 0.0:
        b64 = hw.b_in(min(64, hw.num_sms), 4)
        b_warp_lin = b64 / max(1.0, min(64, hw.num_sms) * 4.0)
    if hw.family == "cdna3":
        all_v = [float(v) for pts in hw.b_in_gbps.values() for _, v in pts]
        b_fab_in = max(all_v) if all_v else 260.0
    else:
        caps = [hw.b_in(hw.num_sms, w) for w in (4, 8) if str(w) in hw.b_in_gbps]
        b_fab_in = max(caps) if caps else hw.b_in(hw.num_sms, 4)
    b_out_mono: Dict[int, List[Tuple[int, float]]] = {}
    for wk, pts in hw.b_out_gbps.items():
        w = int(wk)
        spts = sorted((int(s), float(v)) for s, v in pts)
        full_cap = spts[-1][1] if spts else 300.0
        out_pts: List[Tuple[int, float]] = []
        run_max = 0.0
        for s, val in spts:
            run_max = min(full_cap, max(run_max, val))
            out_pts.append((s, run_max))
        b_out_mono[w] = out_pts
    return b_warp_lin, b_fab_in, b_out_mono


def _lookup_mono_out(b_out_mono: Dict[int, List[Tuple[int, float]]], s_sms: int, warps: int) -> float:
    if not b_out_mono:
        return 300.0
    w = warps if warps in b_out_mono else (4 if 4 in b_out_mono else next(iter(b_out_mono)))
    pts = b_out_mono[w]
    if s_sms <= pts[0][0]:
        return pts[0][1]
    if s_sms >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        s0, v0 = pts[i]; s1, v1 = pts[i + 1]
        if s0 <= s_sms <= s1:
            t = (s_sms - s0) / float(s1 - s0)
            return v0 + t * (v1 - v0)
    return pts[-1][1]


def _route_a_single_tile_lut(bm: int, bn: int, bk: int, epi_s: int, phase_k: int,
                             C: int, b_o: float, hp: HwParams, family: str) -> List[float]:
    """Unified first-principles 256-entry single-tile hot LUT (1 <= r <= BM)."""
    bm_i = max(1, int(bm))
    p_unit = max(1e-3, float(hp.p_peak) * 1e6 / float(max(1, C)))
    t_atom = float(hp.t_atom_us) * (128.0 / max(32.0, float(bk))) * (float(phase_k) / 4096.0)
    t_tc_full = (float(bm_i) * float(bn) * 2.0 * float(phase_k)) / p_unit
    epi_serial = 0.0
    if family == "blackwell" and int(epi_s) <= 1:
        b_epi_us = max(100.0, float(hp.b_epi)) * 1e3
        epi_serial = float(hp.epi1_pen) * float(bm_i) * float(bn) * float(b_o) / (b_epi_us / float(max(1, C)))
    ih = t_atom + t_tc_full + epi_serial
    im = t_atom + float(hp.pad_frac) * t_tc_full + 0.5 * epi_serial
    return [(im + (ih - im) * (r / float(bm_i))) if r <= bm_i else ih for r in range(1, 257)]


def _kt(f: Dict[str, Any], bm: int) -> int:
    k = f["k_tiles"]
    return int(k[bm] if bm in k else k[str(bm)])


def _schedule_for(v: Variant, dims: Dict[str, Any], hw: HwProfile) -> Dict[str, Any]:
    """Cache the real host launch plan for this variant and shape (cold/load-time only)."""
    E, H, I, W = int(dims["E"]), int(dims["H"]), int(dims["I"]), int(dims.get("ep", 1))
    key = f"{E},{H},{I},{W}"
    if key not in v.schedule:
        from .. import _C
        cfg = _C.WeaveLaunchConfig(dict(v.env))
        values = _C.get_schedule_config_for_mega_moe(
            W, E, int(_C.get_token_alignment_for_mega_moe()), 16, int(dims["K"]),
            H, I, hw.num_sms, "fp8xfp4", cfg)
        names = ("block_m", "store_bm_l1", "store_bm_l2", "block_k", "num_stages",
                 "smem_size", "reg_pull_bytes", "dispatch_active_sms", "pull_chain",
                 "sched_scan_mode", "num_epilogue_stages")
        info = dict(zip(names, (int(x) for x in values)))
        b_w = 0.5 if str(dims.get("mma_type", "fp8xfp4")) == "fp4xfp4" else 1.0
        info["weight_inflight_bytes"] = info["num_stages"] * 128 * info["block_k"] * b_w / 2.0
        info["store_factor"] = (info["store_bm_l1"] + info["store_bm_l2"]) / 80.0
        v.schedule[key] = info
    return v.schedule[key]


def host_block_m(mean_rows: float, epr: int) -> int:
    """Port of the host's shape-adaptive BLOCK_M choice (csrc/apis/mega_moe_v2.cpp).

    ``mean_rows`` is the host's ``num_expected_tokens = S_global*K/E`` -- the mean rows per
    local expert over *all* local experts, active or not.  Reproduced here so the
    compiled-default candidate is priced at the tile height the host will actually launch
    for this routing rather than at a fixed BM.
    """
    exp = float(mean_rows)
    covered = exp + (3.0 if exp >= 240.0 else 1.0) * math.sqrt(exp)
    bm = 16 if exp <= 10 else 32
    if exp > 24:
        nblocks = math.ceil(covered / 240)
        if nblocks == 1 and covered > 192 and epr < 14:
            nblocks = 2
        for cand in (64, 128, 192, 240):
            bm = cand
            if nblocks * cand >= covered:
                break
    return bm


def _host_store_bm(bm: int, is_l2: bool = False) -> int:
    """Port of default_store_block_m_v2 (the host's EPI_M when the env does not pin it)."""
    if bm <= 16:
        return 8
    if bm <= 64:
        return 16
    if bm == 80:
        return 8
    if bm == 96 or bm == 160:
        return 16
    if bm <= 128:
        return 32
    if bm <= 192:
        return 48
    if bm == 256:
        return 8 if is_l2 else 32
    return 8 if is_l2 else 24


def gemm_cfg_for(v: Variant, bm: int, *, stages: int = 0) -> Dict[str, Any]:
    """The compiled GEMM config identity of variant ``v`` at tile height ``bm``.

    BM / STORE_BM / BK / STAGES / EPI come from the WEAVE_GEMM1_CONFIG tuple
    (``BM[:STORE_BM[:BK[:STAGES[:EPI]]]]``) and GEMM2's own STORE_BM from
    WEAVE_GEMM2_CONFIG (EPI_M2), with the host defaults of ``default_store_block_m_v2`` /
    ``num_epilogue_stages`` filled in, so the key matches what ``tools/gemm_probe.py``
    recorded for the same kernel body (bm240asym pins 24/8 vs bm240s24 24/24).
    """
    raw = str(v.env.get("WEAVE_GEMM1_CONFIG", "") or "")
    parts = raw.split(":") if raw else []
    raw2 = str(v.env.get("WEAVE_GEMM2_CONFIG", "") or "")
    parts2 = raw2.split(":") if raw2 else []

    def fld(i: int) -> int:
        return int(parts[i]) if len(parts) > i and parts[i] else 0

    def fld2(i: int) -> int:
        return int(parts2[i]) if len(parts2) > i and parts2[i] else 0

    store = fld(1) or _host_store_bm(bm)
    store2 = fld2(1) or _host_store_bm(bm, is_l2=True)
    bk = fld(2) or 128
    st = fld(3) or stages
    epi_req = fld(4)
    epi_stages = epi_req if epi_req > 0 else (1 if bm == 256 else 2)
    return dict(BM=int(bm), BN=128, BK=int(bk), MAIN_STAGES=int(st),
                EPI_M=int(store), EPI_M2=int(store2), EPI_STAGES=int(epi_stages))


# Evaluation switch for the strict-LOMO Route A proof: when True, NO probe file is read for
# any shape, so every tau comes from the single-P_peak first-principles fallback.  The
# runtime never sets it; tools/eval_schb_holdout.py does, per held-out model.
ROUTE_A_ONLY = False


def _curve_for(dims: Dict[str, Any], hp: HwParams, hw: HwProfile):
    """Scheme B measured curve of this (hw_id, H, I, precision); Route A when absent."""
    from . import gemmcurve as gc
    key = (hp.hw_id, int(dims["H"]), int(dims["I"]),
           str(dims.get("mma_type", hp.precision)))
    if ROUTE_A_ONLY:
        return gc.route_a_curve(key[0], key[1], key[2], key[3],
                                hp.num_sms, hp.l2_capacity(hw))
    cached = _CURVE_CACHE.get(key)
    if cached is None:
        cached = gc.GemmCurve.load(*key)
        if cached is None:
            cached = gc.route_a_curve(key[0], key[1], key[2], key[3],
                                      hp.num_sms, hp.l2_capacity(hw))
        _CURVE_CACHE[key] = cached
    return cached


_CURVE_CACHE: Dict[Tuple[Any, ...], Any] = {}


def _tau_us(v: Variant, bm: int, dims: Dict[str, Any], hp: HwParams,
            hw: HwProfile, curve: Any) -> Tuple[float, str]:
    """Measured (Scheme B) or first-principles (Route A) per-task-wave GEMM time."""
    from . import gemmcurve as gc
    b_w, b_a, b_o = byte_widths(dims.get("mma_type", hp.precision))
    cfg = gemm_cfg_for(v, bm)
    entry = curve.tau(cfg, p_peak_tflops=hp.p_peak, b_mem_gbps=hp.b_mem,
                      b_epi_gbps=hp.b_epi, b_w=b_w, b_a=b_a, b_o=b_o)
    return entry.tau_us * hp._eff_for(hp.tc_dw_eff, _comm_warps(v)), entry.source


def rank_coeffs(v: Variant, dims: Dict[str, Any], hp: HwParams,
                hw: HwProfile) -> Dict[str, Any]:
    """Every routing-independent coefficient of the three-stage timeline, computed once.

    Shared by ``predict_rank_terms`` (cold explanation path) and ``pack_hw_table`` (the
    runtime table), so the two cannot drift.  ``tau`` is the Scheme B measured per-task-wave
    GEMM time of this exact compiled config, or the Route A first-principles value when this
    ``(H, I)`` has no probe file.  ``adtab`` carries the per-BM measured curve for the
    candidates whose tile height is chosen per routing (adaptive plan / host heuristic).
    """
    from . import gemmcurve as gc
    H = int(dims["H"]); I = int(dims["I"])
    E = int(dims["E"]); W = int(dims.get("ep", 1))
    b_w, b_a, b_o = byte_widths(dims.get("mma_type", hp.precision))
    bm1 = int(v.block_m); bm2 = int(v.bm2())
    warps = _comm_warps(v)
    adaptive = bool(getattr(v, "adaptive_plan", False))
    unified_tile = bool(hp.unified_tile)
    sym_epi = bool(hp.sym_epi_overlap)
    is_h_split = (hp.family == "hopper") and unified_tile and ((not v.env) or v.name in ("compiled_default", "h_split"))
    if is_h_split:
        bm1 = 64; bm2 = 64
    # The empty-env compiled default follows the host's shape-adaptive BLOCK_M, so its tile
    # height (and therefore its measured tau) is a function of the routing, not a constant.
    hostbm = (not v.env) and not adaptive and not is_h_split and (
        str(dims.get("kernel_base", "v1")) == "v2" or (unified_tile and hp.family == "blackwell")
    )
    split = (bm2 != bm1) and not adaptive and not hostbm
    curve = _curve_for(dims, hp, hw)
    if unified_tile and hp.family == "hopper":
        bn1 = 128 if bm1 >= 128 else 256
        bn2 = 128 if bm2 >= 128 else 256
        n1 = max(1, (2 * I + bn1 - 1) // bn1)
        n2 = max(1, (H + bn2 - 1) // bn2)
    else:
        bn1 = 256; bn2 = 256
        n1, n2 = gc.task_counts(H, I)
    C = hp.clusters()
    b_mem_us = hp.b_mem * 1e3
    wbytes = 3.0 * H * I * b_w
    wpass_us = wbytes / b_mem_us
    d_sms = _active_sms(v, hw, warps)
    s_sms_raw = int(v.env.get("WEAVE_SCATTER_ACTIVE_SMS", "0") or 0)
    s_sms = min(s_sms_raw, hw.num_sms) if s_sms_raw > 0 else d_sms
    q = _reg_pull_bytes(v, hw, warps, H, b_a)
    vhead = int(v.env.get("WEAVE_V_HEAD", "0") or 0)
    n_head = hw.num_sms if vhead > 0 else d_sms
    if hp.monotonic_bw:
        b_warp_lin, b_fab_in, b_out_mono = _monotonic_hw_bw(hw)
        rp_env = int(v.env.get("WEAVE_REG_PULL_BYTES", "0") or 0)
        bw_q = hw.b_w(rp_env) if (rp_env > 0 and hw.b_w_gbps) else b_warp_lin
        prec_s = str(dims.get("mma_type", hp.precision)).strip().lower()
        smem_f = hp.smem_pull_eff if (hp.family == "blackwell" and rp_env == 0 and prec_s == "fp8xfp4") else 1.0
        b_in = max(1.0, min(float(d_sms * warps) * bw_q * hp.warp_in_eff * smem_f,
                            b_fab_in * hp.fab_in_eff))
        b_in_head = max(b_in, min(float(n_head * warps) * bw_q * hp.warp_in_eff * smem_f,
                                  b_fab_in * hp.fab_in_eff)) if vhead > 0 else b_in
        b_out = max(1.0, _lookup_mono_out(b_out_mono, s_sms, warps) * hp.out_eff(warps))
    else:
        b_in = min(hw.b_in(d_sms, warps), d_sms * warps * hw.b_w(q)) * hp.in_eff(warps)
        b_out = hw.b_out(d_sms, warps) * hp.out_eff(warps)
        b_in_head = (min(hw.b_in(n_head, warps), n_head * warps * hw.b_w(q))
                     * hp.in_eff(warps)) if vhead > 0 else b_in
    m_first_cap = float(vhead * hw.num_sms) if vhead > 0 else 0.0
    epi_per_row = 0.0 if hp.epi_hidden else (b_a * I + b_o * H) / (hp.b_epi * 1e3)
    b_comb = hp.b_combine if hp.b_combine > 0 else hp.b_mem
    owner_comm = 1.0 if _scatter_owner(v, hp.family, unified=unified_tile) != "epi" else 0.0
    dedup = 1.0 if int(v.env.get("WEAVE_DEDUP_MODE", "0") or 0) == 1 else 0.0
    # Per-variant measured tile-time LUT.
    # Unified V5 (unified_tile=True): 256-entry single-tile LUT indexed by valid rows 1..BM
    # (no m>256 clamp); split bm1!=bm2 packs 2 slots (slot 0 = L1, slot 1 = L2).
    eff = hp._eff_for(hp.tc_dw_eff, warps)
    adtab: List[float] = []
    sources: List[str] = []
    cold_exp_us = 0.0
    if unified_tile and split:
        base_name = v.name.split("+")[0]
        st1 = curve.single_tile_lut_by_name(base_name, bm1) if hp.family == "hopper" else None
        st2 = curve.single_tile_lut_by_name(base_name, bm2) if hp.family == "hopper" else None
        if st1 is not None and st2 is not None:
            lut1, dc1 = st1
            lut2, _ = st2
            adtab.extend(lut1)
            adtab.extend(lut2)
            sources.append("scheme_b_measured")
            if hp.cold_exp_w > 0.0 and dc1 > 0.0:
                cold_exp_us = float(hp.cold_exp_w) * dc1 * float(n1 + n2) / float(C)
        else:
            _, bk1 = _cfg_bm_bk(v.env, "WEAVE_GEMM1_CONFIG", bm1)
            _, bk2 = _cfg_bm_bk(v.env, "WEAVE_GEMM2_CONFIG", bm2)
            epi_s1 = 1 if (hp.family == "blackwell" and bm1 >= 256) else 2
            epi_s2 = 1 if (hp.family == "blackwell" and bm2 >= 256) else 2
            lut1 = _route_a_single_tile_lut(bm1, bn1, bk1, epi_s1, H, C, b_o, hp, hp.family)
            lut2 = _route_a_single_tile_lut(bm2, bn2, bk2, epi_s2, I, C, b_o, hp, hp.family)
            adtab.extend(lut1)
            adtab.extend(lut2)
            sources.append("route_a_first_principles")
        ad_slots = 2
    elif unified_tile:
        heights = (range(HW_AD_LUT_LO, HW_AD_LUT_HI + 1) if (adaptive or hostbm) else (bm1,))
        dc_samples: List[float] = []
        base_name = "h_split" if is_h_split else v.name.split("+")[0]
        for bm_eff in heights:
            st_res = None
            if hp.family == "hopper" and not (adaptive or hostbm):
                st_res = curve.single_tile_lut_by_name(base_name, bm_eff)
            if st_res is None:
                cfg = gemm_cfg_for(v, bm_eff)
                if "asym" in v.name and bm_eff == 240:
                    cfg["EPI_M"] = 24
                st_res = curve.single_tile_lut(cfg)
            if st_res is None and hostbm:
                st_res = curve.fixed_bm_single_tile_lut(bm_eff)
            if st_res is not None:
                lut, dc = st_res
                src = "scheme_b_measured"
                if (not hostbm) or (bm_eff in (64, 128, 192, 240)):
                    dc_samples.append(dc)
            elif hp.t_atom_us > 0.0:
                _, bk = _cfg_bm_bk(v.env, "WEAVE_GEMM1_CONFIG", bm_eff)
                epi_s = 1 if (hp.family == "blackwell" and bm_eff >= 256) else 2
                l1 = _route_a_single_tile_lut(bm_eff, bn1, bk, epi_s, H, C, b_o, hp, hp.family)
                l2 = _route_a_single_tile_lut(bm_eff, bn2, bk, epi_s, I, C, b_o, hp, hp.family)
                n12 = float(max(1, n1 + n2))
                lut = [(n1 * l1[k] + n2 * l2[k]) / n12 for k in range(256)]
                src = "route_a_first_principles"
            else:
                t_b, src = _tau_us(v, bm_eff, dims, hp, hw, curve)
                lut = [t_b / eff] * 256
            adtab.extend(lut)
            sources.append(src)
        if dc_samples and hp.cold_exp_w > 0.0:
            dc_val = dc_samples[0] if not hostbm else (sum(dc_samples) / len(dc_samples))
            cold_exp_us = float(hp.cold_exp_w) * dc_val * float(n1 + n2) / float(C)
        ad_slots = HW_AD_LUT_HI - HW_AD_LUT_LO + 1 if (adaptive or hostbm) else 1
    else:
        heights = (range(HW_AD_LUT_LO, HW_AD_LUT_HI + 1) if (adaptive or hostbm) else (bm1,))
        for bm_eff in heights:
            lut = curve.tau_lut(gemm_cfg_for(v, bm_eff))
            if lut is None and hostbm:
                lut = curve.fixed_bm_tau_lut(bm_eff)
            if lut is None and hostbm:
                ht = curve.host_bm_tau(bm_eff)
                if ht is not None:
                    lut = [ht] * 256
            if lut is None:
                t_b, src = _tau_us(v, bm_eff, dims, hp, hw, curve)
                lut = [t_b / eff] * 256      # Route A: the UMMA atom is fixed, so fill-independent
            else:
                src = "scheme_b_measured"
            adtab.extend(t * eff for t in lut)
            sources.append(src)
        ad_slots = HW_AD_LUT_HI - HW_AD_LUT_LO + 1 if (adaptive or hostbm) else 1
    tau, source = adtab[0], sources[0]
    phi_val = 1.0 - hp.s_sm * (1.0 - d_sms / hw.num_sms)
    if unified_tile:
        phi_val = phi_val * eff
        if is_h_split:
            phi_val = phi_val * hp.split_comp_mult
    rd_econc_cap = max(1.0, float(C) / max(1.0, 0.5 * float(n1 + n2))) if hp.rd_concurrent else 0.0
    t_head_fixed = hp.t0 + (hp.t_split_us if is_h_split else 0.0)
    return dict(
        tau=tau, alpha_wave=hp.alpha_wave, wpass_us=wpass_us, rho0=hp.rho0,
        kappa_l2_bytes=hp.kappa_l2 * hp.l2_capacity(hw),
        act_per_row=(b_a * (H + I)) / b_mem_us,
        phi=phi_val,
        epi_per_row=epi_per_row,
        scat_per_row=(H * b_o) / (b_out * 1e3) if b_out > 0 else 0.0,
        pull_per_row=(H * b_a) / (b_in * 1e3) if b_in > 0 else 0.0,
        head_per_row=(H * b_a) / (b_in_head * 1e3) if b_in_head > 0 else 0.0,
        t_head_fixed=t_head_fixed, hoff=hp.t_hoff if owner_comm > 0 else 0.0,
        c_cont=hp.c_cont, tail_per_row=(H * b_o) / (b_comb * 1e3),
        tail_hot=hp.hot_straggler, m_first_cap=m_first_cap,
        owner_comm=owner_comm, dedup=dedup, wbytes=wbytes,
        epr=float(E // max(1, W)),
        gamma_epi=float(hp.gamma_epi), rd_econc_cap=float(rd_econc_cap),
        cold_exp_us=float(cold_exp_us),
        n1=n1, n2=n2, C=C, bm1=bm1, bm2=bm2,
        ad_slots=ad_slots,
        adaptive=adaptive, hostbm=hostbm, split=split,
        per_expert=bool(hp.per_expert_tau or unified_tile),
        additive_reload=bool(hp.additive_reload or unified_tile),
        unified_tile=unified_tile, sym_epi_overlap=sym_epi,
        adtab=adtab, tau_source=source, d_sms=d_sms, reg_pull_bytes=q,
        b_in_gbs=b_in, b_out_gbs=b_out,
    )


def _bm_column(bms: Sequence[int], bm: int) -> int:
    """Feature column of the largest ladder BM <= ``bm``.

    The host's candidate heights are a subset of the variant ladder, but a deploy set may
    omit one (e.g. no bm192 candidate); the tile count is then taken at the next lower
    ladder height, which is the closest available per-expert ceil(m_e/BM) reduction.
    """
    best = 0
    for i, b in enumerate(bms):
        if b <= bm:
            best = i
    return 2 + best


def eval_timeline(c: Dict[str, Any], rt: Dict[str, float]) -> Dict[str, Any]:
    """The three-stage GPU timeline for one rank.  No p-norm anywhere.

    The float operation order here is the contract: ``_select_hw_rows_py`` and
    ``csrc/apis/routing_features.hpp::select_hwmodel_core`` reproduce it token for token,
    which the 0-bit C++/Python parity test checks.
    """
    n_act = rt["n_act"]; rows = rt["rows"]; hot = rt["hot"]
    n1 = c["n1"]; n2 = c["n2"]; C = c["C"]
    if c["adaptive"]:
        tiles = rt["plan_tiles"]; pad = rt["plan_pad"]
        bm_eff = int(round(pad / tiles)) if tiles > 0 else c["bm1"]
        if bm_eff < HW_AD_LUT_LO: bm_eff = HW_AD_LUT_LO
        if bm_eff > HW_AD_LUT_HI: bm_eff = HW_AD_LUT_HI
        K = tiles
        slot = bm_eff - HW_AD_LUT_LO
    elif c["hostbm"]:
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
    # Scheme B: per-expert exact sum_e ceil(m_e/BM)*tau(m_e) when per_expert=True and hist is
    # available, eliminating Jensen bias on skewed routing; otherwise mean-fill lookup.
    slot_base = slot * 256
    m_eff = int(round(rows / K)) if K > 0 else 1
    if m_eff < 1: m_eff = 1
    if m_eff > 256: m_eff = 256
    tau = c["adtab"][slot_base + m_eff - 1]
    hist = rt.get("hist")
    unified_tile = bool(c.get("unified_tile"))
    sym_epi = bool(c.get("sym_epi_overlap"))
    use_pe = bool(c.get("per_expert")) and (hist is not None) and (not c["split"])
    use_pe_split = unified_tile and c["split"] and (hist is not None)
    # --- Stage 1: wave-quantized GEMM + real-L2 weight reload -------------------------
    if c["split"]:
        J = int(rt["k1"]) * n1 + int(rt["k2"]) * n2
    else:
        J = int(K) * (n1 + n2)
    if J > 0:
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
    else:
        q_wave = 1.0; f_wave = 1.0; t_wave = 0.0
    rd_cap = float(c.get("rd_econc_cap", 0.0))
    n_rd = (n_act if n_act < rd_cap else rd_cap) if rd_cap > 0.0 else n_act
    w_act = n_rd * c["wbytes"]
    denom = w_act + c["kappa_l2_bytes"]
    rho = c["rho0"] * w_act / denom if denom > 0 else 0.0
    if c["split"]:
        ex1 = rt["k1"] - n_act
        if ex1 < 0.0: ex1 = 0.0
        ex2 = rt["k2"] - n_act
        if ex2 < 0.0: ex2 = 0.0
        ex = (2.0 * ex1 + ex2) / 3.0
    else:
        ex = K - n_act
        if ex < 0.0: ex = 0.0
    # First tile of every active expert MUST read that expert's weights from HBM; extra
    # tiles re-read them with probability rho_L2 (the rest hit the real hardware L2).
    t_wpass = n_act * c["wpass_us"]
    t_reload = ex * rho * c["wpass_us"]
    t_act = rows * c["act_per_row"]
    t_cold_exp = n_act * float(c.get("cold_exp_us", 0.0)) * f_wave if unified_tile else 0.0
    if sym_epi:
        t_gemm_comp = (t_wave + t_cold_exp + t_reload) * c["phi"]
        t_gemm_mem = t_wpass + t_reload + t_act
        t_gemm = t_gemm_comp if t_gemm_comp > t_gemm_mem else t_gemm_mem
    elif c.get("additive_reload"):
        t_w_add = t_wave + t_reload
        t_base_mem = t_wpass + t_act
        t_gemm = t_w_add if t_w_add > t_base_mem else t_base_mem
    else:
        t_mem = t_wpass + t_reload + t_act
        t_gemm = t_wave if t_wave > t_mem else t_mem
    # Legacy hot-expert straggler lower bound (skipped in unified_tile where exact tiles cover hot experts)
    if not unified_tile:
        j_hot = ((int(hot) + bm_eff - 1) // bm_eff) * (n1 + n2) if hot > 0 else 0
        if j_hot > 0:
            if use_pe:
                mh = int(hot) if int(hot) <= 256 else 256
                tau_hot = c["adtab"][slot_base + mh - 1]
            else:
                tau_hot = tau
            t_strag = ((j_hot + C - 1) // C) * tau_hot
            if t_strag > t_gemm: t_gemm = t_strag
    # --- Stage 2: head / body / tail --------------------------------------------------
    d_in = rt["uin"] if c["dedup"] > 0 else rt["rin"]
    # Dedup reduces ingress pull (x) to unique tokens u_in; egress scatter always emits
    # every expert output row (r_in) back to its source rank.
    m_out = rt["rin"] if c.get("per_expert") else d_in
    m_first = d_in if d_in < c["m_first_cap"] else c["m_first_cap"]
    t_head = c["t_head_fixed"] + m_first * c["head_per_row"]
    t_pull_rem = (d_in - m_first) * c["pull_per_row"]
    t_epi = rows * c["epi_per_row"]
    t_scat = m_out * c["scat_per_row"]
    g_tot = (t_gemm + t_epi) if sym_epi else (t_gemm * c["phi"] + t_epi)
    if c["owner_comm"] > 0:
        comp = g_tot + c["hoff"]
        comm = t_pull_rem + t_scat
    elif sym_epi:
        gmx = g_tot if g_tot >= t_scat else t_scat
        gmn = g_tot if g_tot < t_scat else t_scat
        comp = gmx + float(c.get("gamma_epi", 1.0)) * gmn
        comm = t_pull_rem
    else:
        comp = g_tot + t_scat
        comm = t_pull_rem
    mx = comp if comp >= comm else comm
    mn = comp if comp < comm else comm
    t_mid = mx + c["c_cont"] * mn
    t_tail = rows * c["tail_per_row"] + c["tail_hot"] * hot
    total = t_head + t_mid + t_tail
    return dict(T_head=t_head, T_mid=t_mid, T_tail=t_tail, T_GEMM=t_gemm,
                T_gemm_wave=t_wave, T_reload=t_reload, T_act=t_act, T_wpass=n_act * c["wpass_us"],
                T_epi=t_epi, T_scat=t_scat, T_pull_rem=t_pull_rem,
                T_hoff=c["hoff"] if c["owner_comm"] > 0 else 0.0,
                T_comp_pipe=comp, T_comm_pipe=comm, Q_wave=q_wave, f_wave=f_wave,
                rho_L2=rho, tau_us=tau, bm_eff=bm_eff, K=float(K), predicted_us=total)


def predict_rank_us(v: Variant, f: Dict[str, Any], dims: Dict[str, Any],
                    hp: HwParams, hw: HwProfile) -> float:
    """Three-stage-timeline per-rank time (us) for variant ``v`` on routing feature ``f``."""
    return predict_rank_terms(v, f, dims, hp, hw)["predicted_us"]


def predict_rank_terms(v: Variant, f: Dict[str, Any], dims: Dict[str, Any],
                       hp: HwParams, hw: HwProfile) -> Dict[str, Any]:
    """Same arithmetic as :func:`predict_rank_us`, with every paper term kept separately.

    ``predicted_us`` is bit-identical to ``predict_rank_us`` (it *is* the same expression);
    the extra keys are the decomposition the runtime explanation reports.  Cold path only:
    the per-step selector uses the packed C++ table, never this function.
    """
    if hp.family == "cdna3":
        from . import sb_amd
        ahp = sb_amd.HwParams.from_dict(hp.raw_doc or hp.to_dict())
        return sb_amd.predict_rank_terms(v, f, dims, ahp, hw)
    c = rank_coeffs(v, dims, hp, hw)
    bm1 = int(c["bm1"]); bm2 = int(c["bm2"])
    adaptive = bool(getattr(v, "adaptive_plan", False))
    hostbm = bool(c["hostbm"])
    rt = dict(n_act=float(f["experts"]), rows=float(f["rows"]),
              rin=float(f.get("r_in", 0)), uin=float(f.get("u_in", 0)),
              hot=float(f.get("hot_rows", 0)),
              k1=float(_kt(f, bm1)), k2=float(_kt(f, bm2)),
              plan_tiles=float(f.get("plan_tiles", 0)),
              plan_pad=float(f.get("plan_pad", 0)),
              k_by_bm={int(b): float(_kt(f, int(b))) for b in f["k_tiles"]},
              hist=f.get("hist"))
    t = eval_timeline(c, rt)
    rows = rt["rows"]; n_act = rt["n_act"]; u_in = rt["uin"]; hot = rt["hot"]
    warps = _comm_warps(v)
    d_sms = int(c["d_sms"]); q = int(c["reg_pull_bytes"])
    b_in = c["b_in_gbs"]; b_out = c["b_out_gbs"]
    t_mem = t["T_wpass"] + t["T_act"]
    return {
        "T_mma_tc": t["T_gemm_wave"],
        "T_mma_mem": t_mem,
        "T_mma": t["T_GEMM"],
        "T_wpass": t["T_wpass"],
        "T_act": t["T_act"],
        "T_store": t["T_reload"],
        "T_epi": t["T_epi"],
        "T_scat": t["T_scat"],
        "T_pull": t["T_pull_rem"],
        "T_hoff": t["T_hoff"],
        "T_comp": t["T_comp_pipe"],
        "T_comm": t["T_comm_pipe"],
        "T0": t["T_head"],
        "T_head": t["T_head"],
        "T_mid": t["T_mid"],
        "T_tail": t["T_tail"],
        "Q_wave": t["Q_wave"],
        "f_wave": t["f_wave"],
        "rho_L2": t["rho_L2"],
        "tau_us": t["tau_us"],
        "tau_source": c["tau_source"],
        "block_m_eff": t["bm_eff"],
        "predicted_us": t["predicted_us"],
        "bottleneck": _bottleneck(t["T_head"], t["T_comp_pipe"], t["T_pull_rem"],
                                  t["T_scat"], t_mem, t["T_gemm_wave"]),
        "rank_rows": rows,
        "rank_experts": n_act,
        "rank_tiles": t["K"],
        "r_in": rt["rin"],
        "u_in": u_in,
        "hot_rows": hot,
        "b_in_gbs": b_in,
        "b_out_gbs": b_out,
        "reg_pull_bytes": q,
        "dispatch_active_sms": d_sms,
        "dispatch_warps": warps,
        "p_peak_tflops": hp.p_peak,
    }


def _bottleneck(t0: float, comp: float, pull: float, scat: float,
                mem: float, tc: float) -> str:
    """Label the dominant exposed term of one rank's prediction.

    Order matters: the fixed launch latency wins only when it exceeds every other term;
    otherwise the larger communication side wins, and only then is the mainloop split into
    its HBM and tensor-core halves.
    """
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
    """Structured account of one runtime selection: inputs, physics, decision, parity.

    Built only on the cold path (``explain_selection`` / ``explain_last_selection`` /
    ``weave-moe explain``); the per-step selector never constructs one.  Every field is
    plain Python data, so ``to_dict()`` is JSON-serializable without a custom encoder and
    ``summary()`` renders the same content for a human.

    Sections (GOAL_SELX runtime-explainability contract):
      ``hardware``   hw_id, SM count, HBM / interconnect bandwidths, peak tensor-core rate
      ``model``      (E, K, H, I, EP, precision, kernel_base)
      ``routing``    global S, per-rank active experts, M_recv, D_in, M_out, tile counts K_e
      ``selected``   the launched variant: env knobs, per-rank term decomposition, bottleneck
      ``candidates`` the same decomposition for the Top-K rivals (ranked)
      ``decision``   source layer, advantage over runner-up / compiled_default, rejected
                     candidates with reasons, guard / profile provenance
      ``parity``     Python recomputation vs the runtime C++ ``select_hwmodel_from_vec``
    """
    hardware: Dict[str, Any]
    model: Dict[str, Any]
    routing: Dict[str, Any]
    selected: Dict[str, Any]
    candidates: Tuple[Dict[str, Any], ...]
    decision: Dict[str, Any]
    parity: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hardware": self.hardware,
            "model": self.model,
            "routing": self.routing,
            "selected": self.selected,
            "candidates": list(self.candidates),
            "decision": self.decision,
            "parity": self.parity,
        }

    def to_json(self, indent: int = 2) -> str:
        import json
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    def summary(self) -> str:
        """Human-readable rendering of the same numbers (no extra computation)."""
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
            + (f" ({dec.get('layer')})" if dec.get("layer") else "")
            + (f"  formula {fu:.3f} us" if fu is not None else "")
            + f"  bottleneck={sel.get('bottleneck')}  source={dec.get('source')}")
        t = sel.get("terms") or {}
        if t:
            lines.append(
                "  terms(us): " + "  ".join(
                    f"{k}={'n/a' if t[k] is None else f'{t[k]:.3f}'}" for k in
                    ("T_mma_mem", "T_mma_tc", "T_store", "T_epi", "T_comp", "T_pull", "T_scat",
                     "T_hoff", "T0", "predicted_us") if k in t))
        schedule = sel.get("schedule") or {}
        if schedule:
            lines.append(f"  host schedule: stages={schedule.get('num_stages')} "
                         f"store={schedule.get('store_bm_l1')}/{schedule.get('store_bm_l2')} "
                         f"BK={schedule.get('block_k')} reg_pull={schedule.get('reg_pull_bytes')} "
                         f"smem={schedule.get('smem_size')} B")
        for c in self.candidates[:5]:
            cp = c.get("predicted_us")
            cp_s = f"{'n/a':>10}" if cp is None else f"{cp:10.3f}"
            lines.append(f"  rival {str(c.get('name')):<24} {cp_s} us  "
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
        fa = dec.get("formula") or {}
        if fa.get("runner_up"):
            lines.append(f"  formula-only: vs runner-up {fa['runner_up']['name']} "
                         f"{fa.get('advantage_vs_runner_up_us', 0.0):+.3f} us, "
                         f"vs compiled_default {fa.get('advantage_vs_default_us', 0.0):+.3f} us")
        rej = dec.get("rejected") or []
        if rej:
            lines.append(f"  rejected {len(rej)} illegal candidates: "
                         + ", ".join(f"{r['name']} ({r['reason']})" for r in rej[:6]))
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


# The host's shape-adaptive BLOCK_M candidates (get_block_config_v2).  The compiled-default
# candidate is priced at whichever of these the routing selects, so its exact per-expert
# tile count must be in the reduction ladder even when no explicit arm pins that height.
HOST_BM_CANDIDATES = (16, 32, 64, 128, 192, 240)


def _distinct_bms(variants: Sequence[Variant]) -> List[int]:
    return sorted({int(v.block_m) for v in variants} | {int(v.bm2()) for v in variants}
                  | set(HOST_BM_CANDIDATES))


def _doc_names(hw_id: str, precision: str, kernel_base: Optional[str] = None) -> List[str]:
    """Candidate deploy-doc filenames, most specific first.

    One hw_id x precision can serve two kernel bases with different candidate sets and
    different measured timings (B300 fp8xfp4: retired v1 vs shipped v2), so a base-specific
    document wins over the generic one when the buffer reports that base.
    """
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


_EP_SUFFIX_RE = re.compile(r"_ep\d+$")


def _pick_doc(dirs: Sequence[Path], hw_id: str, precision: str,
              kernel_base: Optional[str]) -> Optional[Path]:
    """First existing candidate, dropping an ambiguous generic fallback.

    For most hw_id x precision pairs the generic document is the only study, so it serves
    every base.  When a base-specific sibling exists (B300 fp8xfp4: retired v1 generic plus
    shipped v2), the generic document is *another kernel's* measurements: a base with no
    document of its own (``v2_sgl``) must keep compiled_default rather than be steered by it.

    If no document exists for the exact ``hw_id`` (e.g. an uncalibrated EP size on the same
    GPU silicon), fall back to a sibling-EP document on the same silicon while preserving the
    same kernel-base isolation rules (preferring ``default_preferred`` Scheme B documents).
    """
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
    # Cross-EP silicon fallback: hardware compute/timeline scalars are GPU properties, while
    # target EP interconnect bandwidth comes from the target EP's own hw__<hw_id>.json.
    base = _EP_SUFFIX_RE.sub("", str(hw_id))
    if base != hw_id:
        import json
        # Respect kernel-base isolation across the silicon: if any sibling has a base-specific
        # doc and kernel_base != "v1", never fall back to a generic v1 doc for another base.
        allow_generic = True
        if kernel_base and kernel_base != "v1":
            if any(True for d in dirs
                   for _ in d.glob(f"hwmodel__{base}_ep*__{precision}__*.json")):
                allow_generic = False
        patterns = []
        if kernel_base:
            patterns.append(f"hwmodel__{base}_ep*__{precision}__{kernel_base}.json")
        if allow_generic:
            patterns.append(f"hwmodel__{base}_ep*__{precision}.json")
        candidates: List[Tuple[int, str, Path]] = []
        for d in dirs:
            for pat in patterns:
                for p in sorted(d.glob(pat)):
                    try:
                        dobj = json.loads(p.read_text(encoding="utf-8"))
                        pref = 0 if dobj.get("default_preferred") else 1
                    except Exception:
                        pref = 2
                    candidates.append((pref, p.name, p))
            if candidates:
                candidates.sort(key=lambda t: (t[0], t[1]))
                return candidates[0][2]
    return None


def load_deploy_doc(hw_id: str, precision: str, override_dir: Optional[str] = None,
                    kernel_base: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Load a deployment hardware-parameter document (weave_costmodel_hwmodel/v1)."""
    import json
    p = _pick_doc(_doc_dirs(override_dir), hw_id, precision, kernel_base)
    return json.loads(p.read_text(encoding="utf-8")) if p is not None else None


def deploy_doc_path(hw_id: str, precision: str, override_dir: Optional[str] = None,
                    kernel_base: Optional[str] = None) -> Path:
    """Resolved path of the deploy doc (override dir first, then bundled profiles)."""
    dirs = _doc_dirs(override_dir)
    p = _pick_doc(dirs, hw_id, precision, kernel_base)
    return p if p is not None else dirs[-1] / _doc_names(hw_id, precision, kernel_base)[0]


def default_preferred(hw_id: str, precision: str, kernel_base: Optional[str] = None,
                      override_dir: Optional[str] = None) -> bool:
    """True when this shape's deploy doc claims the zero-environment default entry.

    GOAL_SCHB: a ``default_preferred`` hardware-model doc outranks both the per-model op__
    calibration and the measured mt__ raw-timing table, so the delivered default really is
    the physical cost model.  Cached: this is consulted on the plan-load path only.
    """
    key = (hw_id, precision, kernel_base, override_dir)
    hit = _DEFAULT_PREFERRED_CACHE.get(key)
    if hit is None:
        doc = load_deploy_doc(hw_id, precision, override_dir=override_dir,
                              kernel_base=kernel_base)
        hit = bool(doc and doc.get("default_preferred", False))
        _DEFAULT_PREFERRED_CACHE[key] = hit
    return hit


_DEFAULT_PREFERRED_CACHE: Dict[Tuple[Any, ...], bool] = {}


def distrust_evidence(doc: Dict[str, Any], dims: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the leave-one-model-out distrust record for this shape, or ``None``.

    ``distrust_shapes`` lists model shapes (E, K, H, I) whose LOO holdout evaluation measured
    the guarded hardware-model pick *slower* than compiled_default (geomean over cd > 1).  For
    those shapes the runtime keeps compiled_default with zero routing-sampling overhead
    (the bottom line: the selected configuration must not be slower than
    compiled_default).  The record is offline LOO evidence on synthetic holdout routing only:
    no per-model fitted coefficient and no acceptance traffic enters it, and the hardware
    parameters themselves stay leave-one-model-out.  An unseen shape absent from the list uses
    the normal residual guard.  Matching is on (E, K, H, I); precision / kernel_base / EP are
    already fixed by the document the record lives in.
    """
    for s in doc.get("distrust_shapes", []) or []:
        if all(int(s[k]) == int(dims[k]) for k in ("E", "K", "H", "I")):
            return s
    return None


def distrust_shapes_from_folds(folds: Sequence[Dict[str, Any]],
                               dims_of: Any) -> List[Dict[str, Any]]:
    """Build ``distrust_shapes`` from LOO folds whose holdout geomean over cd exceeds 1.

    ``dims_of(held_out_name)`` returns the model's (E, K, H, I) dict.  Pure offline metadata;
    shared by the deploy-doc and LOO-doc generators so both carry the same validated envelope.
    """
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
    """Keep only variants whose knobs are legal for this model shape.

    The platform deploy set is the union over models, so it contains candidates that are
    illegal for some shapes (e.g. WEAVE_REG_PULL_BYTES=4096 on a 2048-byte token row).  The
    hardware model must never select an illegal launch, so filter with the same host-side
    ``static_legal`` mirror the costmodel path relies on.
    """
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
    """Runtime selection from the all-reduced routing vector (mirrors select_table_vec)."""
    if getattr(hp, "layout", "") == "sb":
        from . import sbtable
        tab = sbtable.pack_sb_table(hp, hw, variants, dims)
        idx, us, _ = sbtable._select_sb_vec_py(tab, vec, num_experts, world,
                                               guard_residual=guard_residual, scale=scale)
        return idx, us, tab.names[idx]
    if hp.family == "cdna3":
        from . import sb_amd
        ahp = sb_amd.HwParams.from_dict(hp.raw_doc or hp.to_dict())
        return sb_amd.select_from_vec(vec, num_experts, world, ahp, hw, variants, dims,
                                      guard_residual=guard_residual, scale=scale)
    from .features import reduce_routing_vec
    vals = vec.tolist() if hasattr(vec, "tolist") else list(vec)
    if scale != 1.0:
        vals = [int(v * scale + 0.5) for v in vals]
    bms = _distinct_bms(variants)
    rows = reduce_routing_vec(vals, num_experts, world, tuple(bms))
    nb = len(bms)
    epr = num_experts // max(1, world)
    feats = []
    for rk, r in enumerate(rows):
        f = dict(experts=int(r[0]), rows=int(r[1]),
                 k_tiles={bm: int(r[2 + i]) for i, bm in enumerate(bms)},
                 r_in=int(r[2 + nb]), u_in=int(r[3 + nb]), hot_rows=int(r[4 + nb]),
                 flat_rows=int(r[5 + nb]) if len(r) > 5 + nb else 0,
                 plan_pad=int(r[6 + nb]) if len(r) > 6 + nb else 0,
                 plan_tiles=int(r[7 + nb]) if len(r) > 7 + nb else 0,
                 hist=[int(x) for x in vals[rk * epr:(rk + 1) * epr]])
        feats.append(f)
    mean = sum(f["rows"] for f in feats) / max(1, len(feats))
    for f in feats:
        f["mean_rows"] = mean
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
# Every per-(variant, model-dims) constant of predict_rank_us is computed ONCE here
# (at hardware-profile load / buffer allocation), so the per-step selector only does the
# routing-dependent tile counts, the wave quantization and the three-stage timeline.
# The packed evaluation is bit-for-bit identical to predict_rank_us / eval_timeline.
HW_COEFF_STRIDE = 24
HW_META_STRIDE = 10
HW_TILE_LUT_LEN = 256
HW_AD_LUT_LO = 16
HW_AD_LUT_HI = 256
HW_AD_LUT_LEN = HW_AD_LUT_HI - HW_AD_LUT_LO + 1
HW_FLAG_ADAPTIVE = 1 << 0
HW_FLAG_SPLIT = 1 << 1
HW_FLAG_HOSTBM = 1 << 2
HW_FLAG_PER_EXPERT = 1 << 3
HW_FLAG_ADDITIVE_RELOAD = 1 << 4
HW_FLAG_UNIFIED_TILE = 1 << 5
HW_FLAG_SYM_EPI_OVERLAP = 1 << 6
# Packed coefficient slots (float64, stride 24 = 21 legacy + 3 Unified V5 physical fields).
# Names match rank_coeffs() so the cold explanation path and the runtime table stay identical.
HW_COEFF_NAMES = (
    "tau", "alpha_wave", "wpass_us", "rho0", "kappa_l2_bytes", "act_per_row",
    "phi", "epi_per_row", "scat_per_row", "pull_per_row", "head_per_row",
    "t_head_fixed", "hoff", "c_cont", "tail_per_row", "tail_hot",
    "m_first_cap", "owner_comm", "dedup", "wbytes", "epr",
    "gamma_epi", "rd_econc_cap", "cold_exp_us",
)
_HW_I32_TYPECODE = "i" if array.array("i").itemsize == 4 else "l"


def _resolve_cpp_hw_selectors() -> Tuple[Any, Any]:
    try:
        from .. import _C
    except (ImportError, ValueError):
        return None, None
    if _C is None or getattr(_C, "_weave_rocm_stub", False):
        return None, None
    return (getattr(_C, "select_hwmodel_from_rows", None),
            getattr(_C, "select_hwmodel_from_vec", None))


_CPP_HW_ROWS, _CPP_HW_VEC = _resolve_cpp_hw_selectors()


def has_cpp_hw_selector() -> bool:
    """True when the compiled hardware-model selector is available (calibration/parity tool)."""
    return _CPP_HW_VEC is not None


@dataclass(frozen=True)
class HwTable:
    """Contiguous hardware-model coefficient table packed once per (hp, hw, variants, dims).

    ``params_buf`` (float64, V*16), ``meta_buf`` (int32, V*5) and ``adtab_buf`` (float64,
    per-adaptive-variant tile-height LUT) implement PEP 3118 so the C++ selector reads them
    zero-copy.  ``default_idx`` is the empty-env compiled-default variant (-1 if none, in
    which case the guard references the host heuristic's dynamic ``default_block_m``).
    """
    bms: Tuple[int, ...]
    names: Tuple[str, ...]
    params_buf: Any
    meta_buf: Any
    adtab_buf: Any
    num_variants: int
    default_idx: int


def pack_hw_table(hp: HwParams, hw: HwProfile, variants: Sequence[Variant],
                  dims: Dict[str, Any]) -> HwTable:
    """Precompute all routing-independent coefficients of the three-stage timeline."""
    if getattr(hp, "layout", "") == "sb":
        from . import sbtable
        return sbtable.pack_sb_table(hp, hw, variants, dims)
    if hp.family == "cdna3":
        from . import sb_amd
        ahp = sb_amd.HwParams.from_dict(hp.raw_doc or hp.to_dict())
        return sb_amd.pack_hw_table(ahp, hw, variants, dims)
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
        c = rank_coeffs(v, dims, hp, hw)
        bm1 = int(c["bm1"]); bm2 = int(c["bm2"])
        ad_off = len(adtab)
        adtab.extend(c["adtab"])
        params.extend(float(c[k]) for k in HW_COEFF_NAMES)
        flags = ((HW_FLAG_ADAPTIVE if c["adaptive"] else 0)
                 | (HW_FLAG_SPLIT if c["split"] else 0)
                 | (HW_FLAG_HOSTBM if c["hostbm"] else 0)
                 | (HW_FLAG_PER_EXPERT if c["per_expert"] else 0)
                 | (HW_FLAG_ADDITIVE_RELOAD if c["additive_reload"] else 0)
                 | (HW_FLAG_UNIFIED_TILE if c["unified_tile"] else 0)
                 | (HW_FLAG_SYM_EPI_OVERLAP if c["sym_epi_overlap"] else 0))
        meta.extend((bm_idx[bm1], bm_idx[bm2], flags, ad_off, bm1,
                     int(c["n1"]), int(c["n2"]), int(c["C"]), int(c["ad_slots"]), bm2))
    return HwTable(bms=bms, names=tuple(names), params_buf=params, meta_buf=meta,
                   adtab_buf=adtab, num_variants=len(names), default_idx=default_idx)


def _select_hw_rows_py(table: HwTable, rows: Sequence[Sequence[int]],
                       default_block_m: int = -1, guard_residual: float = 0.0,
                       hists: Optional[Sequence[int]] = None, epr: int = 0) -> Tuple[int, float, float]:
    """Pure-Python packed-table selector, bit-for-bit identical to C++ select_hwmodel_core.

    Three-stage timeline only: there is no p-norm branch here (and none in the C++ twin).
    """
    from . import sb_amd
    if isinstance(table, sb_amd.HwTable):
        return sb_amd._select_hw_rows_py(table, rows, default_block_m, guard_residual)
    n_bm = len(table.bms)
    r_col = 2 + n_bm; u_col = 3 + n_bm; h_col = 4 + n_bm
    pad_col = 6 + n_bm; tile_col = 7 + n_bm
    params = table.params_buf; meta = table.meta_buf; adtab = table.adtab_buf
    bms = table.bms
    n_var = table.num_variants
    totals: List[float] = [0.0] * n_var
    best_idx = 0; best_us = math.inf
    ref_idx = -1; ref_us = math.inf
    min1 = math.inf; min2 = math.inf
    for v in range(n_var):
        po = v * HW_COEFF_STRIDE; mo = v * HW_META_STRIDE
        c1 = 2 + meta[mo]; c2 = 2 + meta[mo + 1]
        flags = meta[mo + 2]; ad_off = meta[mo + 3]; bm1_val = meta[mo + 4]
        n1 = meta[mo + 5]; n2 = meta[mo + 6]; C = meta[mo + 7]
        bm2_val = meta[mo + 9] if meta[mo + 9] > 0 else bm1_val
        adaptive = bool(flags & HW_FLAG_ADAPTIVE); split = bool(flags & HW_FLAG_SPLIT)
        hostbm = bool(flags & HW_FLAG_HOSTBM)
        per_expert = bool(flags & HW_FLAG_PER_EXPERT)
        additive_reload = bool(flags & HW_FLAG_ADDITIVE_RELOAD)
        unified_tile = bool(flags & HW_FLAG_UNIFIED_TILE)
        sym_epi = bool(flags & HW_FLAG_SYM_EPI_OVERLAP)
        tau = params[po]; alpha_wave = params[po + 1]; wpass_us = params[po + 2]
        rho0 = params[po + 3]; kappa_l2_bytes = params[po + 4]; act_per_row = params[po + 5]
        phi = params[po + 6]; epi_per_row = params[po + 7]; scat_per_row = params[po + 8]
        pull_per_row = params[po + 9]; head_per_row = params[po + 10]
        t_head_fixed = params[po + 11]; hoff = params[po + 12]; c_cont = params[po + 13]
        tail_per_row = params[po + 14]; tail_hot = params[po + 15]
        m_first_cap = params[po + 16]; owner_comm = params[po + 17]; dedup = params[po + 18]
        wbytes = params[po + 19]; epr_f = params[po + 20]
        gamma_epi = params[po + 21]; rd_econc_cap = params[po + 22]; cold_exp_us = params[po + 23]
        use_pe = per_expert and (hists is not None) and (epr > 0) and (not split)
        use_pe_split = unified_tile and split and (hists is not None) and (epr > 0)
        worst = 0.0
        for j, r in enumerate(rows):
            n_act = float(r[0]); d_rows = float(r[1])
            d_rin = float(r[r_col]); d_uin = float(r[u_col]); d_hot = float(r[h_col])
            if adaptive:
                tiles = float(r[tile_col]); pad = float(r[pad_col])
                bm_eff = int(round(pad / tiles)) if tiles > 0 else bm1_val
                if bm_eff < HW_AD_LUT_LO: bm_eff = HW_AD_LUT_LO
                if bm_eff > HW_AD_LUT_HI: bm_eff = HW_AD_LUT_HI
                K = tiles
                slot = bm_eff - HW_AD_LUT_LO
            elif hostbm:
                bm_eff = host_block_m(d_rows / epr_f, int(epr_f))
                if bm_eff < HW_AD_LUT_LO: bm_eff = HW_AD_LUT_LO
                if bm_eff > HW_AD_LUT_HI: bm_eff = HW_AD_LUT_HI
                col = _bm_column(bms, bm_eff)
                K = float(r[col])
                slot = bm_eff - HW_AD_LUT_LO
            else:
                bm_eff = bm1_val
                K = float(r[c1])
                slot = 0
            slot_base = ad_off + slot * 256
            m_eff = int(round(d_rows / K)) if K > 0 else 1
            if m_eff < 1: m_eff = 1
            if m_eff > 256: m_eff = 256
            tt = adtab[slot_base + m_eff - 1]
            if split:
                J = int(r[c1]) * n1 + int(r[c2]) * n2
            else:
                J = int(K) * (n1 + n2)
            if J > 0:
                waves = (J + C - 1) // C
                q_wave = (C * waves) / J
                f_wave = 1.0 + alpha_wave * (q_wave - 1.0)
                if use_pe_split:
                    base = j * epr
                    w_sum = 0.0
                    for e in range(epr):
                        m_e = hists[base + e]
                        if m_e > 0:
                            q1 = m_e // bm1_val; r1 = m_e - q1 * bm1_val
                            q2 = m_e // bm2_val; r2 = m_e - q2 * bm2_val
                            t1 = float(q1) * adtab[ad_off + bm1_val - 1] + (adtab[ad_off + r1 - 1] if r1 > 0 else 0.0)
                            t2 = float(q2) * adtab[ad_off + 256 + bm2_val - 1] + (adtab[ad_off + 256 + r2 - 1] if r2 > 0 else 0.0)
                            w_sum += t1 * float(n1) + t2 * float(n2)
                    t_wave = (w_sum / float(C)) * f_wave
                elif use_pe:
                    base = j * epr
                    s_ktau = 0.0
                    if unified_tile:
                        ih_bm = adtab[slot_base + bm_eff - 1]
                        for e in range(epr):
                            m_e = hists[base + e]
                            if m_e > 0:
                                q_e = m_e // bm_eff
                                r_e = m_e - q_e * bm_eff
                                s_ktau += float(q_e) * ih_bm + (adtab[slot_base + r_e - 1] if r_e > 0 else 0.0)
                    else:
                        for e in range(epr):
                            m_e = hists[base + e]
                            if m_e > 0:
                                ke = (m_e + bm_eff - 1) // bm_eff
                                mm = m_e if m_e <= 256 else 256
                                s_ktau += float(ke) * adtab[slot_base + mm - 1]
                    t_wave = ((s_ktau * float(n1 + n2)) / float(C)) * f_wave
                else:
                    t_wave = (J / C) * tt * f_wave
            else:
                f_wave = 1.0
                t_wave = 0.0
            n_rd = (n_act if n_act < rd_econc_cap else rd_econc_cap) if rd_econc_cap > 0.0 else n_act
            w_act = n_rd * wbytes
            denom = w_act + kappa_l2_bytes
            rho = rho0 * w_act / denom if denom > 0 else 0.0
            if split:
                ex1 = float(r[c1]) - n_act
                if ex1 < 0.0: ex1 = 0.0
                ex2 = float(r[c2]) - n_act
                if ex2 < 0.0: ex2 = 0.0
                ex = (2.0 * ex1 + ex2) / 3.0
            else:
                ex = K - n_act
                if ex < 0.0: ex = 0.0
            t_wpass = n_act * wpass_us
            t_reload = ex * rho * wpass_us
            t_act = d_rows * act_per_row
            t_cold_exp = n_act * cold_exp_us * f_wave if unified_tile else 0.0
            if sym_epi:
                t_gemm_comp = (t_wave + t_cold_exp + t_reload) * phi
                t_gemm_mem = t_wpass + t_reload + t_act
                t_gemm = t_gemm_comp if t_gemm_comp > t_gemm_mem else t_gemm_mem
            elif additive_reload:
                t_w_add = t_wave + t_reload
                t_base_mem = t_wpass + t_act
                t_gemm = t_w_add if t_w_add > t_base_mem else t_base_mem
            else:
                t_mem = t_wpass + t_reload + t_act
                t_gemm = t_wave if t_wave > t_mem else t_mem
            if not unified_tile:
                j_hot = ((int(d_hot) + bm_eff - 1) // bm_eff) * (n1 + n2) if d_hot > 0 else 0
                if j_hot > 0:
                    if use_pe:
                        mh = int(d_hot) if int(d_hot) <= 256 else 256
                        tau_hot = adtab[slot_base + mh - 1]
                    else:
                        tau_hot = tt
                    t_strag = ((j_hot + C - 1) // C) * tau_hot
                    if t_strag > t_gemm: t_gemm = t_strag
            d_in = d_uin if dedup > 0 else d_rin
            m_out = d_rin if per_expert else d_in
            m_first = d_in if d_in < m_first_cap else m_first_cap
            t_head = t_head_fixed + m_first * head_per_row
            t_pull_rem = (d_in - m_first) * pull_per_row
            t_scat = m_out * scat_per_row
            g_tot = (t_gemm + d_rows * epi_per_row) if sym_epi else (t_gemm * phi + d_rows * epi_per_row)
            if owner_comm > 0:
                comp = g_tot + hoff
                comm = t_pull_rem + t_scat
            elif sym_epi:
                gmx = g_tot if g_tot >= t_scat else t_scat
                gmn = g_tot if g_tot < t_scat else t_scat
                comp = gmx + gamma_epi * gmn
                comm = t_pull_rem
            else:
                comp = g_tot + t_scat
                comm = t_pull_rem
            mx = comp if comp >= comm else comm
            mn = comp if comp < comm else comm
            t_mid = mx + c_cont * mn
            t_tail = d_rows * tail_per_row + tail_hot * d_hot
            total_j = t_head + t_mid + t_tail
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
    """Rows-form twin of ``select_hw_table_vec``, for calibration and C++/Python parity.

    Takes the already-reduced per-rank feature matrix instead of the flat routing vector, so
    the offline study and the parity tests can drive the C++ rows entry point
    (``_C.select_hwmodel_from_rows``) against this reference. The runtime hot path uses the
    vec form; this one is not called per step.

    Per-expert-curve and Scheme B candidates require ``hists`` and ``hist_epr`` matching
    the packed table's experts-per-rank so an exact replay cannot silently drift.
    """
    if not rows:
        raise ValueError("empty feature matrix")
    row_w = len(rows[0])
    if any(len(r) != row_w for r in rows):
        raise ValueError("inconsistent feature row widths")
    from . import sb_amd
    if isinstance(table, sb_amd.HwTable):
        return sb_amd.select_hw_table_rows(
            table, rows, default_block_m=default_block_m,
            guard_residual=guard_residual, hists=hists, hist_epr=hist_epr)
    if getattr(table, "curve_buf", None) is not None:
        from . import sbtable
        return sbtable.select_sb_table_rows(
            table, rows, default_block_m=default_block_m,
            guard_residual=guard_residual, hists=hists, hist_epr=hist_epr)
    if row_w < 8 + len(table.bms):
        raise ValueError(f"feature row width {row_w} < minimum {8 + len(table.bms)}")
    def_bm = int(default_block_m) if default_block_m is not None else -1
    epr_arg = int(hist_epr)
    needs_hist = any(
        (int(table.meta_buf[v * HW_META_STRIDE + 2]) & HW_FLAG_PER_EXPERT)
        or (
            (int(table.meta_buf[v * HW_META_STRIDE + 2]) & HW_FLAG_UNIFIED_TILE)
            and (int(table.meta_buf[v * HW_META_STRIDE + 2]) & HW_FLAG_SPLIT)
        )
        for v in range(table.num_variants)
    )
    expected_epr = int(table.params_buf[20]) if table.num_variants > 0 else 0
    if needs_hist:
        if (hists is None or expected_epr <= 0 or epr_arg != expected_epr
                or len(hists) != len(rows) * expected_epr):
            raise ValueError(
                "select_hw_table_rows: per-expert-curve candidate requires "
                f"hist_epr={expected_epr} and len(hists)={len(rows) * expected_epr} "
                f"(got hists={'None' if hists is None else len(hists)}, hist_epr={epr_arg})")
    elif hists is not None or epr_arg != 0:
        if (hists is None or epr_arg <= 0
                or (expected_epr > 0 and epr_arg != expected_epr)
                or len(hists) != len(rows) * epr_arg):
            raise ValueError(
                f"select_hw_table_rows: invalid hists/hist_epr "
                f"(expected hist_epr={expected_epr}, len={len(rows) * expected_epr}; "
                f"got hists={'None' if hists is None else len(hists)}, hist_epr={epr_arg})")
    if _CPP_HW_ROWS is not None:
        return _CPP_HW_ROWS([list(map(int, r)) for r in rows], table.params_buf, table.meta_buf,
                            table.adtab_buf, list(table.bms), table.num_variants, len(table.bms),
                            table.default_idx, def_bm, float(guard_residual),
                            None if hists is None else [int(h) for h in hists], epr_arg)
    return _select_hw_rows_py(table, rows, def_bm, float(guard_residual),
                              hists=hists, epr=epr_arg)


def select_hw_table_vec(table: HwTable, cpu_vec: Any, num_experts: int, world: int,
                        default_block_m: Optional[int] = None,
                        guard_residual: float = 0.0, scale: float = 1.0) -> Tuple[int, float, float]:
    """Fused reduce + hardware-model select from the all-reduced CPU routing vector.

    One C++ call (zero per-step heap allocation) when compiled; otherwise the bit-identical
    Python fallback.  Mirrors costmodel.select_table_vec.
    """
    if getattr(table, "curve_buf", None) is not None:
        from . import sbtable
        return sbtable.select_sb_table_vec(
            table, cpu_vec, num_experts, world,
            default_block_m=default_block_m, guard_residual=guard_residual, scale=scale)
    from . import sb_amd
    if isinstance(table, sb_amd.HwTable):
        return sb_amd.select_hw_table_vec(
            table, cpu_vec, num_experts, world,
            default_block_m=default_block_m, guard_residual=guard_residual, scale=scale)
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
    vals = cpu_vec.tolist() if hasattr(cpu_vec, "tolist") else list(cpu_vec)
    if sc != 1.0:
        vals = [int(v * sc + 0.5) for v in vals]
    from .features import reduce_routing_vec
    rows = reduce_routing_vec(vals, int(num_experts), int(world), table.bms)
    epr = int(num_experts) // max(1, int(world))
    return _select_hw_rows_py(table, rows, def_bm, gr, hists=vals[:int(num_experts)], epr=epr)


def fit_hwparams(points: Sequence[Dict[str, Any]], variants: Sequence[Variant],
                 hw: HwProfile, precision: str, *, fit_comm_eff: bool = True,
                 max_nfev: int = 400, verbose: int = 0,
                 l2_bytes: int = 0) -> Tuple[HwParams, Dict[str, Any]]:
    """Determine the *hardware* coefficients of the three-stage timeline from pooled points.

    ``points`` entries: ``{feat, us, dims, variant}``.  No model identity and no candidate
    identity enters the parameters: the per-config GEMM time ``tau`` is the Scheme B
    measured curve (or Route A), held FIXED, and only platform quantities are fitted --
    b_mem, b_epi, b_combine, t0, t_hoff, c_cont, alpha_wave, rho0, kappa_l2, s_sm,
    hot_straggler and the per-warp-count realized bandwidth fractions.

    Every routing-dependent quantity (tile count K, task count J, wave count, Q_wave,
    hot-expert waves, the host's BLOCK_M choice) is independent of the fitted coefficients,
    so it is precomputed once and the residual is a vectorized expression of the parameters.
    """
    import numpy as np
    from scipy.optimize import least_squares
    from . import gemmcurve as gc

    family = hw.family
    bms = _distinct_bms(variants)
    warps_list = sorted({_comm_warps(v) for v in variants})
    warps_index = {w: i for i, w in enumerate(warps_list)}
    nw = len(warps_list)
    vmap = {v.name: v for v in variants}
    rows = [(vmap[pt["variant"]], pt["feat"], pt["dims"], float(pt["us"]))
            for pt in points if pt.get("variant") in vmap]
    if not rows:
        raise ValueError("no calibration rows to fit")
    n = len(rows)
    hp0 = HwParams(hw_id=hw.hw_id, precision=precision, family=family, num_sms=hw.num_sms,
                   b_mem=max(hw.b_hbm_gbps, 1.0), b_epi=max(hw.b_copy_gbps, 1.0),
                   t_hoff=0.0, t0=0.0, l2_bytes=int(l2_bytes))
    C = hp0.clusters()
    l2cap = float(l2_bytes if l2_bytes > 0 else int(getattr(hw, "l2_bytes", 0) or 0))
    z = lambda: np.zeros(n)
    nact = z(); rows_a = z(); rin_a = z(); uin_a = z(); hot_a = z()
    wbytes = z(); act_bytes = z(); epi_bytes = z(); scat_bytes = z(); pull_bytes = z()
    bin0 = z(); bout0 = z(); bhead0 = z(); sm_frac = z()
    tau_a = z(); qwave = z(); joverc = z(); ex_a = z(); waves_hot = z()
    mcap = z(); owner = np.zeros(n, dtype=bool); ddup = np.zeros(n, dtype=bool)
    widx = np.zeros(n, dtype=int)
    y = np.zeros(n)
    curves: Dict[Any, Any] = {}
    for i, (v, f, d, us) in enumerate(rows):
        H = int(d["H"]); I = int(d["I"]); E = int(d["E"]); W = int(d.get("ep", 1))
        b_w, b_a, b_o = byte_widths(d.get("mma_type", precision))
        key = (hw.hw_id, H, I, str(d.get("mma_type", precision)))
        curve = curves.get(key)
        if curve is None:
            curve = (gc.route_a_curve(*key, hw.num_sms, int(l2cap)) if ROUTE_A_ONLY
                     else (gc.GemmCurve.load(*key)
                           or gc.route_a_curve(*key, hw.num_sms, int(l2cap))))
            curves[key] = curve
        n1, n2 = gc.task_counts(H, I)
        bm1 = int(v.block_m)
        adaptive = bool(getattr(v, "adaptive_plan", False))
        hostbm = (not v.env) and not adaptive
        rf = float(f["rows"]); na = float(f["experts"])
        if adaptive:
            tiles = float(f.get("plan_tiles", 0)); pad = float(f.get("plan_pad", 0))
            bm_eff = int(round(pad / tiles)) if tiles > 0 else bm1
            bm_eff = max(HW_AD_LUT_LO, min(HW_AD_LUT_HI, bm_eff))
            K = tiles
        elif hostbm:
            bm_eff = host_block_m(rf / max(1.0, float(E // max(1, W))), E // max(1, W))
            bm_eff = max(HW_AD_LUT_LO, min(HW_AD_LUT_HI, bm_eff))
            avail = [b for b in bms if b <= bm_eff] or [bms[0]]
            K = float(_kt(f, max(avail)))
        else:
            bm_eff = bm1
            K = float(_kt(f, bm1))
        cfg = gemm_cfg_for(v, bm_eff)
        lut = curve.tau_lut(cfg)
        if lut is None and hostbm:
            ht = curve.host_bm_tau(bm_eff)
            if ht is not None:
                lut = [ht] * 256
        if lut is None:
            entry = curve.tau(cfg, p_peak_tflops=hp0.p_peak, b_mem_gbps=hp0.b_mem,
                              b_epi_gbps=hp0.b_epi, b_w=b_w, b_a=b_a, b_o=b_o)
            lut = [entry.tau_us] * 256
        m_eff = int(round(rf / K)) if K > 0 else 1
        m_eff = max(1, min(256, m_eff))
        tau = lut[m_eff - 1]
        J = int(K) * (n1 + n2)
        waves = (J + C - 1) // C if J > 0 else 0
        qwave[i] = (C * waves) / J if J > 0 else 1.0
        joverc[i] = J / C
        tau_a[i] = tau
        ex_a[i] = max(0.0, K - na)
        hot = float(f.get("hot_rows", 0))
        j_hot = ((int(hot) + bm_eff - 1) // bm_eff) * (n1 + n2) if hot > 0 else 0
        waves_hot[i] = (j_hot + C - 1) // C if j_hot > 0 else 0
        nact[i] = na; rows_a[i] = rf; hot_a[i] = hot
        rin_a[i] = float(f.get("r_in", 0)); uin_a[i] = float(f.get("u_in", 0))
        wbytes[i] = 3.0 * H * I * b_w
        act_bytes[i] = b_a * (H + I)
        epi_bytes[i] = b_a * I + b_o * H
        scat_bytes[i] = H * b_o; pull_bytes[i] = H * b_a
        warps = _comm_warps(v); d_sms = _active_sms(v, hw, warps)
        q = _reg_pull_bytes(v, hw, warps, H, b_a)
        bin0[i] = min(hw.b_in(d_sms, warps), d_sms * warps * hw.b_w(q))
        bout0[i] = hw.b_out(d_sms, warps)
        vhead = int(v.env.get("WEAVE_V_HEAD", "0") or 0)
        if vhead > 0:
            bhead0[i] = min(hw.b_in(hw.num_sms, warps), hw.num_sms * warps * hw.b_w(q))
            mcap[i] = float(vhead * hw.num_sms)
        else:
            bhead0[i] = bin0[i]
        sm_frac[i] = 1.0 - d_sms / hw.num_sms
        owner[i] = (_scatter_owner(v, family) != "epi")
        ddup[i] = int(v.env.get("WEAVE_DEDUP_MODE", "0") or 0) == 1
        widx[i] = warps_index[warps]
        y[i] = us
    inv_y = 1.0 / np.maximum(y, 1e-6)

    # Parameter vector: platform hardware quantities only.  tau (the per-config GEMM time)
    # is NOT here -- it is the measured Scheme B curve, held fixed.
    p0 = [math.log(max(hw.b_hbm_gbps, 1.0)), math.log(max(hw.b_copy_gbps, 1.0)),
          math.log(max(hw.b_hbm_gbps, 1.0)), math.log(40.0), math.log(2.0)]
    lo = [math.log(100.0), math.log(100.0), math.log(100.0), math.log(1.0), math.log(0.01)]
    hi = [math.log(20000.0), math.log(20000.0), math.log(20000.0), math.log(500.0),
          math.log(200.0)]
    cc0 = len(p0); p0.append(0.25); lo.append(0.0); hi.append(0.5)
    aw0 = len(p0); p0.append(1.0); lo.append(0.0); hi.append(1.5)
    rh0 = len(p0); p0.append(1.0); lo.append(0.0); hi.append(1.0)
    kl0 = len(p0); p0.append(math.log(1.0)); lo.append(math.log(0.02)); hi.append(math.log(8.0))
    ss0 = len(p0); p0.append(0.0); lo.append(0.0); hi.append(1.0)
    hs0 = len(p0); p0.append(0.0); lo.append(0.0); hi.append(1.0)
    ce0 = len(p0)
    if fit_comm_eff:
        for _ in range(2 * nw):
            p0.append(math.log(0.8)); lo.append(math.log(0.05)); hi.append(math.log(1.0))
    # Realized fraction of the isolated probe throughput inside the mixed EP kernel.  Every
    # warp count is fitted, INCLUDING the reference: the probe runs EP=1 with no remote
    # traffic, so even the reference warp count co-resides with a different dispatch load
    # than the deployed EP shape.  Anchoring it at 1.0 would leave the EP1->EP2 transfer
    # with nowhere to go and force alpha_wave / c_cont / s_sm to absorb it (measured: the
    # anchored fit drove alpha_wave and c_cont to ~0 and s_sm to 1, wrecking the ranking).
    dw_fit = list(warps_list)
    dw_fit_index = {w: i for i, w in enumerate(dw_fit)}
    dw0 = len(p0)
    for _ in dw_fit:
        p0.append(math.log(0.8)); lo.append(math.log(0.1)); hi.append(math.log(2.0))
    p0 = np.array(p0); lo = np.array(lo); hi = np.array(hi)

    # B_mem is the directly measured grouped stream read (hwprobe), pinned with a tight
    # bound so the fit cannot re-derive a hardware constant the microbenchmark already gave.
    b_stream = float(getattr(hw, "b_stream_gbps", 0.0) or 0.0)
    t_launch = float(getattr(hw, "t_launch_us", 0.0) or 0.0)
    t_gsync = float(getattr(hw, "t_gridsync_us", 0.0) or 0.0)
    t_xsync = float(getattr(hw, "t_xsync_us", 0.0) or 0.0)
    measured_idx = []
    if b_stream > 0.0:
        # B_mem is an EFFECTIVE streaming bandwidth: the hwprobe grouped-stream read is the
        # anchor and the lower bound of the search band, but the mega kernel's weight pass
        # achieves a different fraction of it (measured: minimax-m3 S=24 needs ~7.5 TB/s to
        # explain 124 us of GEMM for 31 expert weight passes, vs the 6.69 TB/s probe).  The
        # band is bounded around the measurement, and the measured value is recorded.
        p0[0] = math.log(b_stream)
        lo[0] = math.log(b_stream * 0.5); hi[0] = math.log(b_stream * 2.0)
        measured_idx.append(0)

    def unpack(x):
        ie = {str(w): 1.0 for w in warps_list}
        oe = {str(w): 1.0 for w in warps_list}
        if fit_comm_eff:
            ie = {str(w): math.exp(x[ce0 + i]) for i, w in enumerate(warps_list)}
            oe = {str(w): math.exp(x[ce0 + nw + i]) for i, w in enumerate(warps_list)}
        de = {str(w): math.exp(x[dw0 + dw_fit_index[w]]) for w in dw_fit}
        return HwParams(hw_id=hw.hw_id, precision=precision, family=family,
                        num_sms=hw.num_sms, b_mem=math.exp(x[0]), b_epi=math.exp(x[1]),
                        b_combine=math.exp(x[2]), t0=math.exp(x[3]), t_hoff=math.exp(x[4]),
                        c_cont=float(x[cc0]), alpha_wave=float(x[aw0]), rho0=float(x[rh0]),
                        kappa_l2=math.exp(x[kl0]), s_sm=float(x[ss0]),
                        hot_straggler=float(x[hs0]), l2_bytes=int(l2cap),
                        comm_in_eff=ie, comm_out_eff=oe, tc_dw_eff=de)

    def vpred(x):
        b_mem = math.exp(x[0]) * 1e3
        b_epi = math.exp(x[1]) * 1e3
        b_comb = math.exp(x[2]) * 1e3
        t0 = math.exp(x[3]); t_hoff = math.exp(x[4])
        dw_eff = np.ones(nw)
        for w in dw_fit:
            dw_eff[warps_index[w]] = math.exp(x[dw0 + dw_fit_index[w]])
        dwf = dw_eff[widx]
        if fit_comm_eff:
            ie = np.exp(x[ce0:ce0 + nw])[widx]
            oe = np.exp(x[ce0 + nw:ce0 + 2 * nw])[widx]
        else:
            ie = np.ones(n); oe = np.ones(n)
        tau = tau_a * dwf
        t_wave = joverc * tau * (1.0 + float(x[aw0]) * (qwave - 1.0))
        w_act = nact * wbytes
        denom = w_act + math.exp(x[kl0]) * l2cap
        rho = float(x[rh0]) * w_act / np.maximum(denom, 1e-9)
        wpass = wbytes / b_mem
        t_mem = nact * wpass + ex_a * rho * wpass + rows_a * act_bytes / b_mem
        t_gemm = np.maximum(t_wave, t_mem)
        t_gemm = np.maximum(t_gemm, waves_hot * tau)
        phi = 1.0 - float(x[ss0]) * sm_frac
        d_in = np.where(ddup, uin_a, rin_a)
        m_first = np.minimum(d_in, mcap)
        t_head = t0 + m_first * pull_bytes / np.maximum(bhead0 * ie * 1e3, 1e-9)
        t_pull = (d_in - m_first) * pull_bytes / np.maximum(bin0 * ie * 1e3, 1e-9)
        t_scat = d_in * scat_bytes / np.maximum(bout0 * oe * 1e3, 1e-9)
        epi = rows_a * epi_bytes / b_epi
        comp = t_gemm * phi + epi
        comp = np.where(owner, comp + t_hoff, comp + t_scat)
        comm = np.where(owner, t_pull + t_scat, t_pull)
        t_mid = np.maximum(comp, comm) + float(x[cc0]) * np.minimum(comp, comm)
        t_tail = rows_a * scat_bytes / b_comb + float(x[hs0]) * hot_a
        return t_head + t_mid + t_tail

    def resid(x):
        return (vpred(x) - y) * inv_y

    sol = least_squares(resid, p0, bounds=(lo, hi), x_scale="jac", loss="soft_l1",
                        f_scale=0.1, max_nfev=max_nfev, verbose=verbose)
    hp = unpack(sol.x)
    pred = vpred(sol.x)
    has_comm_scatter = any(_scatter_owner(v, family) != "epi" for v in variants)
    if not has_comm_scatter:
        hp.t_hoff = 0.0
    if hp.hot_straggler < 1e-6:
        hp.hot_straggler = 0.0
    if hp.b_epi >= 0.99 * 20000.0:
        hp.epi_hidden = True
        b_write = float(getattr(hw, "b_write_gbps", 0.0) or 0.0)
        if b_write > 0.0:
            hp.b_epi = b_write
    rel = (pred - y) / y
    stats = dict(n=n, rms_rel=float(np.sqrt(np.mean(rel ** 2))),
                 max_abs_rel=float(np.max(np.abs(rel))),
                 median_abs_rel=float(np.median(np.abs(rel))),
                 nfev=int(sol.nfev), cost=float(sol.cost),
                 bms=bms, fit_comm_eff=fit_comm_eff,
                 tau_source="scheme_b_measured+route_a_fallback",
                 measured=dict(b_stream_gbps=b_stream, t_launch_us=t_launch,
                               t_gridsync_us=t_gsync, t_xsync_us=t_xsync,
                               t0_measured_us=t_launch + t_gsync + t_xsync,
                               b_write_gbps=float(getattr(hw, "b_write_gbps", 0.0) or 0.0)),
                 measured_fixed=measured_idx, epi_hidden=hp.epi_hidden,
                 t_hoff_active=has_comm_scatter,
                 disabled=((["hot_straggler"] if hp.hot_straggler == 0.0 else [])
                           + ([] if has_comm_scatter else ["t_hoff"])))
    return hp, stats


def __getattr__(name: str) -> Any:
    """Lazy re-export of the cold-path explanation API (``explain`` imports this module)."""
    if name in ("explain_selection", "explain_last_selection"):
        from . import explain
        return getattr(explain, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

