from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import math
from ._model_profiles import HW_MODEL_SCHEMA, HwProfile, Variant

L2_BYTES = {"cdna3": 256 * 1024 * 1024, "blackwell": 126 * 1024 * 1024,
            "hopper": 50 * 1024 * 1024}

@dataclass
class HwParams:
    """Hardware coefficients for one (machine, precision).  No model name anywhere.

    Single superset dataclass shared by every platform: the fixed-BM Blackwell/Hopper
    fields and the five-tier CDNA3 fields are populated from whichever deploy document is
    loaded, so one cost-model core serves all three platforms.
    """
    hw_id: str
    precision: str
    family: str                       # blackwell | hopper | cdna3
    num_sms: int
    b_mem: float                      # effective HBM streaming BW (GB/s), measured
    b_epi: float                      # epilogue writeback BW (GB/s)
    t_hoff: float                     # comm-scatter sync overhead (us)
    t0: float                         # launch + sync fixed latency (us)
    p_peak: float = 1500.0            # TFLOP/s (Route A fallback / CDNA3 roofline)
    bm_half: float = 64.0             # tile height at half peak utilization (Route A)
    cluster_size: int = 2             # SMs per cooperative cluster
    alpha_wave: float = 1.0           # wave-quantization penalty slope
    l2_bytes: int = 0                 # device L2 capacity bytes; 0 -> fingerprint/family
    rho0: float = 1.0                 # L2 reload probability scale
    kappa_l2: float = 1.0             # effective L2 share for the weight working set
    s_sm: float = 0.0                 # phi_SM = 1 - s_sm*(1 - N_c/N_SM)
    c_cont: float = 0.25              # T_mid = max + c_cont*min
    b_combine: float = 0.0            # tail reduce bandwidth GB/s; 0 -> b_mem
    w_stream_eff: float = 1.0         # cold multi-expert weight-stream efficiency
    v_head_tokens_per_round: int = 0
    comm_in_eff: Dict[str, float] = field(default_factory=lambda: {"4": 1.0})
    comm_out_eff: Dict[str, float] = field(default_factory=lambda: {"4": 1.0})
    tc_dw_eff: Dict[str, float] = field(default_factory=lambda: {"4": 1.0})
    v_head_in_eff: Dict[str, float] = field(default_factory=lambda: {"0": 1.0})
    cu_comp_eff: Dict[str, float] = field(default_factory=dict)
    cu_in_eff: Dict[str, float] = field(default_factory=dict)
    cu_out_eff: Dict[str, float] = field(default_factory=dict)
    hot_straggler: float = 0.0
    epi_hidden: bool = False
    layout: str = ""
    sb_params: Dict[str, Any] = field(default_factory=dict)
    sb_bench: Dict[str, Any] = field(default_factory=dict)
    knob_guard: float = 0.0
    default_preferred: bool = False
    per_expert_tau: bool = False
    additive_reload: bool = False
    unified_tile: bool = False
    sym_epi_overlap: bool = False
    rd_concurrent: bool = False
    monotonic_bw: bool = False
    gamma_epi: float = 1.0
    cold_exp_w: float = 0.0
    warp_in_eff: float = 1.0
    fab_in_eff: float = 1.0
    smem_pull_eff: float = 1.0
    t_atom_us: float = 0.0
    pad_frac: float = 0.70
    epi1_pen: float = 1.0
    t_split_us: float = 0.0
    t_fused_us: float = 0.0
    split_comp_mult: float = 1.0
    t_tail: float = 0.0
    head_rows: float = 0.0
    # Effective first-wave staging byte budget (bytes -> m_first_cap = head_bytes / (H * b_a)).
    head_bytes: float = 0.0
    default_comp_factor: float = 1.0
    default_comp_low: float = 1.0
    raw_doc: Dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    # Mixed-BM Hopper dispatch cost above t0, keyed by the effective warp count and dedup mode.
    split_dispatch_setup_us: Dict[str, float] = field(default_factory=dict)
    split_start_weight_passes: float = 0.0

    def __post_init__(self) -> None:
        hb = float(self.head_bytes)
        if not math.isfinite(hb) or hb < 0.0:
            raise ValueError(f"head_bytes must be finite and >= 0, got {self.head_bytes!r}")
        self.head_bytes = hb
        setup = self.split_dispatch_setup_us
        if not isinstance(setup, dict) or set(setup) - {"w4", "w4_dedup", "w8", "w8_dedup"}:
            raise ValueError("invalid split_dispatch_setup_us keys")
        if any(type(t) not in (float, int) or not math.isfinite(t) or t < 0 for t in setup.values()):
            raise ValueError("split_dispatch_setup_us values must be finite and nonnegative")
        self.split_dispatch_setup_us = dict(setup)
        passes = self.split_start_weight_passes
        if (isinstance(passes, bool) or not isinstance(passes, (int, float))
                or passes < 0.0 or passes > 2.0 or not math.isfinite(passes)):
            raise ValueError(
                "split_start_weight_passes must be finite, nonnegative, <= 2, and not bool"
            )
        self.split_start_weight_passes = float(passes)

    @property
    def rho_0(self) -> float:
        return self.rho0

    @rho_0.setter
    def rho_0(self, value: float) -> None:
        self.rho0 = value

    def clusters(self) -> int:
        return max(1, self.num_sms // max(1, self.cluster_size))

    def l2_capacity(self, hw: Optional[HwProfile] = None) -> int:
        if self.l2_bytes > 0:
            return int(self.l2_bytes)
        if hw is not None and int(getattr(hw, "l2_bytes", 0) or 0) > 0:
            return int(getattr(hw, "l2_bytes", 0))
        return int(L2_BYTES.get(self.family, 256 * 1024 * 1024))

    @staticmethod
    def _effective_for(table: Dict[str, float], warps: int) -> float:
        if str(warps) in table:
            return float(table[str(warps)])
        if not table:
            return 1.0
        k = min(table, key=lambda s: abs(int(s) - warps))
        return float(table[k])

    _eff_for = _effective_for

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

    def to_dict(self) -> Dict[str, Any]:
        d = dict(schema=HW_MODEL_SCHEMA, hw_id=self.hw_id, precision=self.precision,
                 family=self.family, num_sms=self.num_sms, b_mem=self.b_mem, b_epi=self.b_epi,
                 t_hoff=self.t_hoff, t0=self.t0, p_peak=self.p_peak, bm_half=self.bm_half,
                 cluster_size=self.cluster_size, alpha_wave=self.alpha_wave,
                 l2_bytes=self.l2_bytes, rho0=self.rho0, kappa_l2=self.kappa_l2,
                 s_sm=self.s_sm, c_cont=self.c_cont, b_combine=self.b_combine,
                 w_stream_eff=self.w_stream_eff,
                 v_head_tokens_per_round=self.v_head_tokens_per_round,
                 comm_in_eff=self.comm_in_eff, comm_out_eff=self.comm_out_eff,
                 tc_dw_eff=self.tc_dw_eff, v_head_in_eff=dict(self.v_head_in_eff),
                 cu_comp_eff=dict(self.cu_comp_eff), cu_in_eff=dict(self.cu_in_eff),
                 cu_out_eff=dict(self.cu_out_eff),
                 hot_straggler=self.hot_straggler, epi_hidden=self.epi_hidden)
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
        # CDNA3 / unified-tile coefficients are part of the parameter schema for every
        # family: gating them on unified_tile/sym_epi_overlap/monotonic_bw silently dropped
        # them for the shipped MI308X documents and re-fitted profiles changed arms.
        d["gamma_epi"] = self.gamma_epi
        d["cold_exp_w"] = self.cold_exp_w
        d["warp_in_eff"] = self.warp_in_eff
        d["fab_in_eff"] = self.fab_in_eff
        d["smem_pull_eff"] = self.smem_pull_eff
        d["t_atom_us"] = self.t_atom_us
        d["pad_frac"] = self.pad_frac
        d["epi1_pen"] = self.epi1_pen
        d["t_split_us"] = self.t_split_us
        if self.t_fused_us:
            d["t_fused_us"] = self.t_fused_us
        if self.split_dispatch_setup_us:
            d["split_dispatch_setup_us"] = dict(self.split_dispatch_setup_us)
        if self.split_start_weight_passes:
            d["split_start_weight_passes"] = self.split_start_weight_passes
        d["split_comp_mult"] = self.split_comp_mult
        if self.t_tail:
            d["t_tail"] = self.t_tail
        if self.head_rows:
            d["head_rows"] = self.head_rows
        if self.head_bytes:
            d["head_bytes"] = self.head_bytes
        if self.default_comp_factor != 1.0:
            d["default_comp_factor"] = self.default_comp_factor
        if self.default_comp_low != 1.0:
            d["default_comp_low"] = self.default_comp_low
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

def _hopper_c2c3_auto_dw8(v: Variant, dims: Dict[str, Any]) -> bool:
    """Mirror sm90_mega_moe.hpp:935-948: Hopper C2C3 bm=64, I<=512 comm_smem defaults to 8 warps."""
    env = v.env
    if (not env or env.get("WEAVE_DISPATCH_WARPS")
            or env.get("WEAVE_SCATTER_WARPS") or env.get("WEAVE_REDUCE_WARPS")):
        return False
    H = int(dims.get("H", 0)); I = int(dims.get("I", 0))
    if H <= 0 or I <= 0 or (2 * I) % 256 != 0 or H % 256 != 0 or I > 512:
        return False
    if int(v.block_m) != 64 or int(v.bm2()) != 64:
        return False
    if (env.get("WEAVE_SCATTER_STAGING") in ("hbm_dedup", "2")
            or env.get("WEAVE_LOCAL_SCATTER_DEDUP") == "1"
            or (env.get("WEAVE_SCATTER_ACTIVE_SMS") not in (None, "", "0"))):
        return False
    return (env.get("WEAVE_SCATTER_OWNER") in ("comm_only", "1")
            or env.get("WEAVE_SCATTER_STAGING") in ("smem", "1"))

def _comm_warps(v: Variant, dims: Optional[Dict[str, Any]] = None,
                hp: Optional[HwParams] = None) -> int:
    if (hp is not None and hp.family == "hopper" and bool(hp.unified_tile)
            and dims is not None and _hopper_c2c3_auto_dw8(v, dims)):
        return 8
    return int(v.env.get("WEAVE_DISPATCH_WARPS", "4") or 4)

def _effective_dedup(v: Variant, dims: Dict[str, Any], hp: HwParams) -> float:
    """Mirror executable dedup dispatch: Hopper unified skeleton bakes dedup_disp=1 on can_bn256."""
    raw = v.env.get("WEAVE_DEDUP_MODE")
    if raw is not None and str(raw).strip() != "":
        return 1.0 if int(raw) == 1 else 0.0
    if bool(hp.unified_tile) and hp.family == "hopper" and v.env:
        H = int(dims.get("H", 0)); I = int(dims.get("I", 0))
        if H > 0 and I > 0 and (2 * I) % 256 == 0 and H % 256 == 0:
            return 1.0
    return 0.0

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
    """Active dispatch CTA count matching the compiled kernel schedule.

    On CDNA3 EP8 (``megamoe_amd_ep8.hip``):
      * ``V1864_DISPATCH_CTAS`` defaults to all 80 CUs (``hw.num_sms``) when
        ``WEAVE_DISPATCH_ACTIVE_SMS`` is unset (0) or >= ``hw.num_sms``.
      * ``WEAVE_CU_WAVE_SPLIT=8-0`` dedicates ``V1864_8_0_COMM_CTAS`` CTAs
        (explicit ``1..num_sms-1``, else 16) to communication.
    Other architectures retain the L0 saturation heuristic when unset.
    """
    d = int(v.env.get("WEAVE_DISPATCH_ACTIVE_SMS", "0") or 0)
    if hw.family == "cdna3":
        if _cu_split(v, "cdna3") == "8-0":
            return d if 0 < d < hw.num_sms else min(16, hw.num_sms)
        return d if 0 < d < hw.num_sms else hw.num_sms
    if d > 0:
        return min(d, hw.num_sms)
    d = hw.dispatch_active_sms(warps)
    return hw.num_sms if d <= 0 else min(d, hw.num_sms)

def _cu_split(v: Variant, family: str) -> str:
    if family != "cdna3":
        return ""
    return str(v.env.get("WEAVE_CU_WAVE_SPLIT",
                         v.env.get("WEAVE_WARP_SPLIT", "auto")) or "auto")

def _scatter_owner(v: Variant, family: str, unified: bool = False) -> str:
    o = v.env.get("WEAVE_SCATTER_OWNER", "")
    if o:
        return "comm" if o in ("comm_only", "1", "1u") else "epi"
    if family == "cdna3":
        return "epi"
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
