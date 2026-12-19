"""Scheme B physical cost model: measured single-GEMM curves + three-segment GPU timeline.

Every number below is either a **direct real-card measurement** (the per-(cfg, m) GEMM
curve produced by ``tools/gemm_probe.py``; the L0 bandwidth/latency profile produced by
``weave-moe hwprobe``) or a **single hardware coefficient** shared by every model shape on
a platform.  There is no per-config fitted ``P_tc`` table and no Minkowski ``p``-norm:

    T = T_head + max(comp_pipe, comm_pipe) + c_cont * min(comp_pipe, comm_pipe) + T_tail

The middle term is the literal two-pipeline GPU timeline: two engines run concurrently,
the faster one is hidden under the slower one, and inside the overlap window the shared
SM / L2 / HBM / link resources slow both by the linear contention factor ``c_cont``.

Stage 1 (per-expert GEMM)
    For each active expert ``e`` with ``m_e`` rows the kernel runs
    ``k_e = ceil(m_e / BM)`` row-blocks of the real GEMM.  A one-row-block expert is
    measured directly; every extra block re-reads the expert weights with probability
    ``rho_L2`` (the hardware L2 working-set model) and otherwise hits the L2 lines the
    previous block left resident.  The whole grid is then wave-quantized:
    ``J = K_g * ceil(N / BN)`` column-tile tasks over ``C`` SMs, ``Q_wave = C*ceil(J/C)/J``.

Stage 2 (spatial + temporal)
    ``N_c`` dispatch SMs select the measured ingress/egress curves ``B_in(N_c, w)`` /
    ``B_out(N_c, w)`` and relieve compute by ``phi_SM``; the head phase prefetches
    ``M_first`` rows with all SMs; the scatter is owned by the epilogue or the comm role;
    the tail is the combine writeback plus the hot-expert block straggler.

Route A (never-probed shape)
    When no measured curve covers this ``(H, I)`` the same per-block curve is synthesized
    from one hardware peak ``P_peak``, one measured ``B_mem`` (Little's-law stage hiding:
    ``B_eff = min(B_mem, N_SM*STAGES*S_stage/L_HBM)``) and the ``EPI_STAGES`` serial vs
    double-buffered epilogue.  The consumer of this module cannot tell the two apart.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SB_SCHEMA = "weave_costmodel_hwmodel/v1"
SB_LAYOUT = "sb"
L2_BYTES = {"blackwell": 126 << 20, "hopper": 50 << 20, "cdna3": 256 << 20}


# ---------------------------------------------------------------------------
# measured single-GEMM curve
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Curve:
    """One real measured GEMM latency curve ``t(m)`` (microseconds, launch floor removed).

    ``points`` are ``(rows, us)`` for a single expert with ``rows`` tokens, ``rows <=
    max_rows``.  ``bm/bn/bk/stages/epi_m/epi_stages/swap_ab`` identify the exact kernel
    tuple that produced them; ``staging`` is the L2 scatter staging mode.
    """
    points: Tuple[Tuple[float, float], ...]
    bm: int
    bn: int
    bk: int = 128
    stages: int = 0
    epi_m: int = 0
    epi_stages: int = 0
    swap_ab: bool = False
    staging: str = "smem"
    source: str = "measured"
    n_cols: int = 0                # the GEMM N of this phase (2I for L1, H for L2)

    def interp(self, m: float) -> float:
        """Piecewise-linear in rows, anchored at (0, 0), linear past the last point."""
        pts = self.points
        if not pts:
            return 0.0
        x = float(m)
        if x <= 0.0:
            return 0.0
        if x <= pts[0][0]:
            return pts[0][1] * (x / pts[0][0]) if pts[0][0] > 0 else pts[0][1]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x <= x1:
                if x1 <= x0:
                    return y1
                return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        if len(pts) > 1:
            (x0, y0), (x1, y1) = pts[-2], pts[-1]
        else:
            (x0, y0), (x1, y1) = (0.0, 0.0), pts[-1]
        slope = (y1 - y0) / (x1 - x0) if x1 > x0 else 0.0
        return y1 + slope * (x - x1)

    def to_dict(self) -> Dict[str, Any]:
        return dict(points=[list(p) for p in self.points], bm=self.bm, bn=self.bn,
                    bk=self.bk, stages=self.stages, epi_m=self.epi_m,
                    epi_stages=self.epi_stages, swap_ab=self.swap_ab,
                    staging=self.staging, source=self.source, n_cols=self.n_cols)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Curve":
        return Curve(points=tuple((float(a), float(b)) for a, b in d["points"]),
                     bm=int(d["bm"]), bn=int(d.get("bn", 128)),
                     bk=int(d.get("bk", 128)), stages=int(d.get("stages", 0)),
                     epi_m=int(d.get("epi_m", 0)),
                     epi_stages=int(d.get("epi_stages", 0)),
                     swap_ab=bool(d.get("swap_ab", False)),
                     staging=str(d.get("staging", "smem")),
                     source=str(d.get("source", "measured")),
                     n_cols=int(d.get("n_cols", 0)))


@dataclass
class GemmBench:
    """All measured GEMM curves of one (hw_id, H, I, precision)."""
    hw_id: str
    hidden: int
    intermediate_hidden: int
    precision: str
    curves: Dict[str, Curve] = field(default_factory=dict)
    resolved: Dict[str, Any] = field(default_factory=dict)
    arms: List[str] = field(default_factory=list)
    source: str = ""
    measured_utc: str = ""
    probe_version: int = 1

    def get(self, key: str) -> Optional[Curve]:
        c = self.curves.get(key)
        if c is not None:
            return c
        # A missing exact tuple falls back within the same phase and BM: the
        # curve depends on the row-block height (the engine) first, then on BN.
        prefix, _, rest = key.partition("|")
        bm = rest.split(":")[0] if rest else ""
        for k, v in self.curves.items():
            if k.startswith(prefix + "|" + bm + ":") or k == prefix + "|" + bm:
                return v
        return None

    def to_dict(self) -> Dict[str, Any]:
        return dict(hw_id=self.hw_id, hidden=self.hidden,
                    intermediate_hidden=self.intermediate_hidden,
                    precision=self.precision, source=self.source,
                    measured_utc=self.measured_utc, probe_version=self.probe_version,
                    resolved=dict(self.resolved), arms=list(self.arms),
                    curves={k: v.to_dict() for k, v in self.curves.items()})

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "GemmBench":
        return GemmBench(hw_id=str(d.get("hw_id", "")), hidden=int(d["hidden"]),
                         intermediate_hidden=int(d["intermediate_hidden"]),
                         precision=str(d.get("precision", "")),
                         curves={k: Curve.from_dict(v) for k, v in d.get("curves", {}).items()},
                         resolved=dict(d.get("resolved", {}) or {}),
                         arms=[str(x) for x in (d.get("arms", []) or [])],
                         source=str(d.get("source", "")),
                         measured_utc=str(d.get("measured_utc", "")),
                         probe_version=int(d.get("probe_version", 1)))


def scale_bench(src: GemmBench, hidden: int, intermediate_hidden: int) -> GemmBench:
    """Physically scale a measured bench to a never-probed ``(H, I)``.

    Every term of one expert's GEMM (the weight pass and the per-row FLOPs) is
    proportional to ``H * I``; scaling the measured curve by that ratio therefore
    carries the *real* per-BM engine efficiency to the new shape instead of
    assuming the peak is reachable at every tile height.  The wave count and the
    communication terms are recomputed from the new shape downstream.
    """
    import dataclasses
    f = (float(hidden) * float(intermediate_hidden)
         / max(1.0, float(src.hidden) * float(src.intermediate_hidden)))
    curves = {k: dataclasses.replace(c, points=tuple((m, t * f) for m, t in c.points))
              for k, c in src.curves.items()}
    return GemmBench(hw_id=src.hw_id, hidden=int(hidden),
                     intermediate_hidden=int(intermediate_hidden),
                     precision=src.precision, curves=curves,
                     resolved={k: dict(v) for k, v in src.resolved.items()},
                     arms=list(src.arms),
                     source=(src.source + f" | Route A physical x{f:.4f} from "
                             f"({src.hidden},{src.intermediate_hidden})"),
                     measured_utc=src.measured_utc, probe_version=src.probe_version)


def composite_bench(benches: List[Optional[GemmBench]], hidden: int,
                    intermediate_hidden: int) -> Optional[GemmBench]:
    """Per-arm physical scaling from whichever measured shape owns that arm's curve.

    A single nearest shape may never have measured every arm the new shape uses; a
    Route A synthesis for the missing arms would then be ranked against measured
    engines, which is exactly the comparison the small-BM arms lose.  Instead each
    curve comes from its nearest measured owner, scaled by ``H*I``: the real BM
    engine efficiency always travels with the curve.
    """
    import dataclasses
    srcs = [b for b in benches if b is not None and b.curves]
    if not srcs:
        return None
    keys = sorted({k for b in srcs for k in b.curves})
    curves: Dict[str, Curve] = {}
    resolved: Dict[str, Any] = {}
    for key in keys:
        best = None
        best_d = float("inf")
        for b in srcs:
            if key not in b.curves:
                continue
            d = abs(math.log(max(1, hidden) / max(1, b.hidden))) + \
                abs(math.log(max(1, intermediate_hidden) / max(1, b.intermediate_hidden)))
            if d < best_d:
                best_d, best = d, b
        if best is None:
            continue
        c = best.curves[key]
        f = (float(hidden) * float(intermediate_hidden)
             / max(1.0, float(best.hidden) * float(best.intermediate_hidden)))
        curves[key] = dataclasses.replace(c, points=tuple((m, t * f) for m, t in c.points))
        name = key.split("|")[1]
        if name in best.resolved:
            resolved[name] = dict(best.resolved[name])
    return GemmBench(
        hw_id=srcs[0].hw_id, hidden=int(hidden), intermediate_hidden=int(intermediate_hidden),
        precision=srcs[0].precision, curves=curves, resolved=resolved,
        arms=sorted({a for b in srcs for a in b.arms}),
        source=("Route A physical composite: each arm from its nearest measured shape, "
                "scaled by H*I"),
        measured_utc=srcs[0].measured_utc, probe_version=srcs[0].probe_version)


def nearest_bench(benches: Dict[Tuple[int, int], Optional[GemmBench]], hidden: int,
                  intermediate_hidden: int) -> Optional[GemmBench]:
    """Nearest measured shape by log-aspect distance, or None when nothing is measured."""
    best = None
    best_d = float("inf")
    for (h, i), b in benches.items():
        if b is None or not b.curves:
            continue
        d = abs(math.log(max(1, hidden) / max(1, h))) + \
            abs(math.log(max(1, intermediate_hidden) / max(1, i)))
        if d < best_d:
            best_d, best = d, b
    return best


# ---------------------------------------------------------------------------
# hardware coefficients
# ---------------------------------------------------------------------------
@dataclass
class SbParams:
    """Platform hardware coefficients, one set per (hw_id, precision).

    Fitted on the platform's *search* routing cells only (never on the evaluation
    holdout), shared by every model shape.  Units: us, GB/s, TFLOP/s.
    """
    hw_id: str = ""
    precision: str = ""
    family: str = "hopper"
    num_sms: int = 78
    t0_us: float = 8.0             # kernel launch + cross-rank flag barrier
    c_cont: float = 0.15           # linear contention inside the overlap window
    alpha_wave: float = 0.8        # how much of the wave-quantization loss is exposed
    c_str: float = 0.0             # hot-expert unsplittable tail block
    rho0: float = 0.9              # L2 miss asymptote for an unbounded weight set
    kappa_l2: float = 1.0          # L2 working-set knee (multiples of C_L2)
    gemm_scale: float = 1.0        # realized fraction of the GEMM curve (Route A anchor)
    b_in_eff: float = 0.8          # realized fraction of the isolated ingress curve
    b_out_eff: float = 0.9         # realized fraction of the isolated egress curve
    b_epi_eff: float = 3000.0      # exposed local epilogue write GB/s (Route A only)
    hbm_scat_mult: float = 1.0     # HBM staging traffic multiplier
    taskq_gain: float = 0.0        # L1/L2 expert-wave interleave relief (us per active expert)
    s_sm: float = 0.05             # compute relief from N_c < N_SM dispatch SMs
    phi_floor: float = 0.0         # max compute speedup, clamps s_sm*(1-N_c/N_SM)
    # Route A only: one hardware peak + one measured B_mem.
    p_peak: float = 296.0          # TFLOP/s dense fp8 (H20); unused when curves exist
    b_mem: float = 3229.0          # GB/s effective HBM stream (hwprobe b_stream_gbps)
    l_hbm_us: float = 0.85         # HBM latency (hwprobe l_peer_us proxy)
    stage_bytes: float = 0.0       # per-SM per-stage in-flight bytes (0 = derive from cfg)
    epi_row_ns: float = 0.0        # Route A exposed epilogue per row (0 = derive)
    guard_residual: float = 0.0
    knob_guard: float = 0.0        # extra predicted gain required to leave the GEMM base

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "SbParams":
        keys = SbParams.__dataclass_fields__.keys()
        return SbParams(**{k: d[k] for k in keys if k in d})


SB_PARAM_ORDER = (
    "t0_us", "c_cont", "alpha_wave", "c_str", "rho0", "kappa_l2", "gemm_scale",
    "b_in_eff", "b_out_eff", "hbm_scat_mult", "taskq_gain", "s_sm",
)


# ---------------------------------------------------------------------------
# variant / knob resolution
# ---------------------------------------------------------------------------
@dataclass
class SbVariant:
    name: str
    env: Dict[str, str]
    bm1: int
    bm2: int
    cfg1: str
    cfg2: str
    warps: int = 4
    active_sms: int = 0
    v_head: int = 0
    dedup: bool = True
    staging: str = "smem"
    owner_comm: bool = True
    wave_split: str = ""
    adaptive_default: bool = False
    cfg_name: str = ""
    fused: bool = False

    @staticmethod
    def parse(name: str, env: Dict[str, str], family: str = "hopper") -> "SbVariant":
        def _bm(key: str, default: int) -> Tuple[int, str]:
            raw = str(env.get(key, "") or "")
            if not raw:
                return default, "default"
            bm = int(raw.split(":")[0])
            return bm, raw
        if family == "hopper":
            d1, d2 = 64, 64
        elif family == "blackwell":
            d1, d2 = 64, 64
        else:
            d1, d2 = 64, 64
        bm1, cfg1 = _bm("WEAVE_GEMM1_CONFIG", d1)
        bm2, cfg2 = _bm("WEAVE_GEMM2_CONFIG", d2)
        warps = int(env.get("WEAVE_DISPATCH_WARPS", "0") or 0) or 4
        active = int(env.get("WEAVE_DISPATCH_ACTIVE_SMS", "0") or 0)
        vhead = int(env.get("WEAVE_V_HEAD", "0") or 0)
        dedup = str(env.get("WEAVE_DEDUP_MODE", "1") or "1") not in ("0", "off", "false")
        staging = str(env.get("WEAVE_SCATTER_STAGING", "") or "") or "smem"
        owner = str(env.get("WEAVE_SCATTER_OWNER", "") or "")
        owner_comm = (owner != "epilogue_only") if owner else (family != "blackwell")
        split = str(env.get("WEAVE_WARP_SPLIT", "") or env.get("WEAVE_CU_WAVE_SPLIT", "") or "")
        cname = "default" if not env else (f"h{bm1}" if bm1 == bm2 else f"h{bm1}x{bm2}")
        return SbVariant(name=name, env=dict(env), bm1=bm1, bm2=bm2, cfg1=cfg1, cfg2=cfg2,
                         warps=warps, active_sms=active, v_head=vhead, dedup=dedup,
                         staging=staging, owner_comm=owner_comm, wave_split=split,
                         adaptive_default=(not env), cfg_name=cname)

    def curve_keys(self) -> Tuple[str, str]:
        if self.fused:
            return f"fused|{self.cfg_name}", ""
        k1 = f"l1|{self.cfg_name}"
        k2 = f"l2|{self.cfg_name}" + ("|hbm" if self.staging == "hbm" else "")
        return k1, k2


# ---------------------------------------------------------------------------
# Route A: first-principles curve synthesis for a never-probed (H, I)
# ---------------------------------------------------------------------------
def route_a_curve(bm: int, bn: int, dims: Dict[str, Any], p: SbParams,
                  stages: int = 4, epi_stages: int = 2,
                  max_rows: int = 1024, staging: str = "smem",
                  phase: int = 1) -> Curve:
    """Synthesize the per-block GEMM curve from P_peak + B_mem + Little's law.

    ``B_eff = min(B_mem, N_SM * STAGES * S_stage / L_HBM)`` is the bandwidth the
    stage pipeline can actually keep in flight; ``S_stage`` is the per-SM weight +
    activation bytes of one pipeline stage.  ``EPI_STAGES == 1`` serializes the
    epilogue after the mainloop, ``>= 2`` double-buffers (overlapped) it.

    ``phase`` 1 is the gate/up GEMM (N = 2I, 4HI flops/row, 2HI weight bytes),
    phase 2 the down GEMM (N = H, 2HI flops/row, HI weight bytes).
    """
    H = float(dims["H"]); I = float(dims["I"])
    from .hwmodel import byte_widths
    b_w, b_a, b_o = byte_widths(dims.get("mma_type", p.precision))
    fmul = 6.0 if phase == 0 else (4.0 if phase == 1 else 2.0)
    wmul = 1.0 if phase == 0 else (2.0 / 3.0 if phase == 1 else 1.0 / 3.0)
    # one pipeline stage holds one BK x BN weight slab and one BK x BM act slab
    s_stage = float(bm) * 128.0 * b_a + 128.0 * float(bn) * b_w
    b_eff = min(p.b_mem, float(p.num_sms) * float(max(1, stages)) * s_stage
                / max(1e-6, p.l_hbm_us) * 1e-3)
    p_peak = max(1.0, p.p_peak)
    weight_us = 3.0 * H * I * b_w * wmul / (b_eff * 1e3)   # this phase's weights, once
    epi_per_block = 0.0
    if epi_stages <= 1:
        epi_per_block = float(bm) * (b_a * I + b_o * H) / (p.b_epi_eff * 1e3)
    pts: List[Tuple[float, float]] = [(0.0, 0.0)]
    ms = (1, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 240, 256, 384, 512, 768, 1024)
    flops_per_row = fmul * H * I
    for m in ms:
        if m > max_rows:
            break
        k = max(1, int(math.ceil(m / float(bm))))
        compute = k * bm * flops_per_row / (p_peak * 1e6)
        t = max(compute, weight_us) + k * epi_per_block
        pts.append((float(m), t))
    c = Curve(points=tuple(pts), bm=int(bm), bn=int(bn), bk=128, stages=int(stages),
              epi_m=bm, epi_stages=int(epi_stages), staging=staging,
              source="route_a",
              n_cols=(2 * int(I) + int(H) if phase == 0 else
                      (2 * int(I) if phase == 1 else int(H))))
    return c


# ---------------------------------------------------------------------------
# prediction
# ---------------------------------------------------------------------------
def _rho_l2(n_act: float, dims: Dict[str, Any], p: SbParams) -> float:
    """Hardware L2 reload probability of the active expert weight working set."""
    from .hwmodel import byte_widths
    b_w = byte_widths(dims.get("mma_type", p.precision))[0]
    c_l2 = L2_BYTES.get(p.family, 50 << 20)
    w_act = max(0.0, n_act) * 3.0 * float(dims["H"]) * float(dims["I"]) * b_w
    return float(p.rho0) * w_act / (w_act + max(1e-9, float(p.kappa_l2)) * c_l2)


def _phase_terms(curve: Curve, hist: Sequence[int], num_sms: float) -> Dict[str, float]:
    """Histogram -> the rho-linear phase time ``wall = (A + rho*B) * factor``.

    ``A`` is the per-block time sum at ``rho = 0`` (weights L2-resident across the
    expert's blocks), ``B`` the extra cold weight-stream time at ``rho = 1``, and
    ``factor`` the SM wave-quantization / column-tile fan-out of the whole grid.
    """
    bm = int(curve.bm)
    bn = int(curve.bn)
    n_cols = int(curve.n_cols)
    if n_cols <= 0:
        raise ValueError("curve.n_cols must be set to the phase N")
    nblk = max(1, int(math.ceil(n_cols / float(bn))))
    cold = curve.interp(bm)
    marg = max(0.0, curve.interp(2 * bm) - cold)
    delta = max(0.0, cold - marg)
    kg = 0
    a = 0.0
    b = 0.0
    for m in hist:
        mi = int(m)
        if mi <= 0:
            continue
        k = int(math.ceil(mi / float(bm)))
        kg += k
        # The measured curve is the *whole-expert* wall (its own partial-wave occupancy
        # and its own L2 reuse); the only cross-expert correction is the cold weight
        # stream the other experts' blocks evict, charged per extra row-block.
        a += curve.interp(mi)
        b += (k - 1) * delta
    if kg == 0:
        return dict(A=0.0, B=0.0, factor=0.0, blocks=0.0, tiles=0.0, nblk=float(nblk),
                    q_wave=1.0, base_factor=0.0)
    j = float(kg) * float(nblk)
    q = float(num_sms) * math.ceil(j / float(num_sms)) / j
    return dict(A=a, B=b, factor=1.0, blocks=float(kg), tiles=j,
                nblk=float(nblk), q_wave=q, base_factor=1.0)


def prepare_rank(variant: SbVariant, hist: Sequence[int], r_in: int, u_in: int,
                 dims: Dict[str, Any], p: SbParams, bench: Optional[GemmBench],
                 hw: Any) -> Dict[str, Any]:
    """Resolve every routing/hardware term of one rank once, for fast replay.

    The returned dict keeps the GEMM phase as the rho-linear pair ``(A, B)`` so a
    coefficient fit only re-evaluates a handful of floating-point operations per
    observed cell instead of walking the expert histogram again.
    """
    from .hwmodel import byte_widths
    b_w, b_a, b_o = byte_widths(dims.get("mma_type", p.precision))
    H = float(dims["H"]); I = float(dims["I"])
    num_sms = float(hw.num_sms) if hw is not None else float(p.num_sms)
    n_act = float(sum(1 for m in hist if int(m) > 0))
    warps = int(variant.warps)
    n_c = float(variant.active_sms) if variant.active_sms > 0 else num_sms
    n_c = min(max(1.0, n_c), num_sms)
    # stage-1 curves: measured when available, Route A otherwise (never per-model fit)
    if bench is not None:
        k1, k2 = variant.curve_keys()
        c1 = bench.get(k1)
        c2 = None if variant.fused else bench.get(k2)
    else:
        c1 = c2 = None
    if variant.fused:
        if c1 is None:
            c1 = route_a_curve(variant.bm1, 256, dims, p, phase=0)
        nblk1 = max(1, int(math.ceil(2 * I / float(c1.bn))))
        nblk2 = max(1, int(math.ceil(H / float(c1.bn))))
        c1 = _with_ncols(c1, (nblk1 + nblk2) * int(c1.bn))
        t1 = _phase_terms(c1, hist, num_sms)
        t2 = dict(A=0.0, B=0.0, base_factor=0.0, blocks=0.0, tiles=0.0, q_wave=1.0)
        c2 = c1
    else:
        if c1 is None:
            c1 = route_a_curve(variant.bm1, 256, dims, p, phase=1)
        if c2 is None:
            c2 = route_a_curve(variant.bm2, 256, dims, p, phase=2)
        c1 = _with_ncols(c1, 2 * int(I))
        c2 = _with_ncols(c2, int(H))
        t1 = _phase_terms(c1, hist, num_sms)
        t2 = _phase_terms(c2, hist, num_sms)
    # spatial: dispatch bandwidth curves at N_c dispatch SMs, plus compute relief.
    q = 0
    try:
        row_bytes = int(round(H * b_a))
        q = hw.reg_pull_bytes(warps, row_bytes=row_bytes) if hw is not None else 0
    except Exception:
        q = 0
    try:
        b_in = min(hw.b_in(int(n_c), warps), n_c * warps * hw.b_w(q or 512)) if hw is not None else p.b_mem
        b_out = hw.b_out(int(n_c), warps) if hw is not None else p.b_mem
        b_head = (min(hw.b_in(int(num_sms), warps), num_sms * warps * hw.b_w(q or 512))
                  if variant.v_head > 0 else b_in) if hw is not None else p.b_mem
    except Exception:
        b_in = b_out = b_head = p.b_mem
    d_in = float(max(0, u_in))
    m_out = float(r_in if not variant.dedup else u_in)
    m_first = min(d_in, float(variant.v_head)) if variant.v_head > 0 else 0.0
    c_l2 = L2_BYTES.get(p.family, 50 << 20)
    w_act = max(0.0, n_act) * 3.0 * H * I * b_w
    hot = max((int(m) for m in hist if int(m) > 0), default=0)
    return dict(
        n_act=n_act, n_c=n_c, num_sms=num_sms, warps=warps,
        A1=t1["A"], B1=t1["B"], f1=t1["base_factor"], q1=t1["q_wave"], blocks1=t1["blocks"],
        A2=t2["A"], B2=t2["B"], f2=t2["base_factor"], q2=t2["q_wave"], blocks2=t2["blocks"],
        g1=(t1["blocks"] > 0), g2=(t2["blocks"] > 0),
        w_act=w_act, c_l2=float(c_l2),
        b_in=max(1.0, b_in), b_out=max(1.0, b_out), b_head=max(1.0, b_head),
        d_in=d_in, m_out=m_out, m_first=m_first, n_head_sms=num_sms if variant.v_head > 0 else n_c,
        hbm=(variant.staging == "hbm"),
        owner_comm=variant.owner_comm, dedup=variant.dedup,
        taskq=1.0 if "7-" in variant.wave_split else 0.0,
        hot=float(hot), bm2=float(variant.bm2), cold2=float(c2.interp(variant.bm2)),
        hb_a=H * b_a / 1e3, hb_o=H * b_o / 1e3,
        t_floor=0.0,
    )


def eval_prepared(t: Dict[str, Any], p: SbParams) -> Dict[str, Any]:
    """Replay one prepared rank with a coefficient set (the fit/score inner loop)."""
    n_act = t["n_act"]
    rho = float(p.rho0) * t["w_act"] / (t["w_act"] + max(1e-9, float(p.kappa_l2)) * t["c_l2"])
    a = float(p.alpha_wave)
    tg1 = (t["A1"] + rho * t["B1"]) * t["f1"] * (1.0 + a * (t["q1"] - 1.0)) if t["g1"] else 0.0
    tg2 = (t["A2"] + rho * t["B2"]) * t["f2"] * (1.0 + a * (t["q2"] - 1.0)) if t["g2"] else 0.0
    if t["taskq"] > 0 and p.taskq_gain != 0.0:
        tg2 = max(0.8 * tg2, tg2 - float(p.taskq_gain) * n_act)
    t_gemm = (tg1 + tg2) * max(1e-6, float(p.gemm_scale))
    phi = 1.0 - float(p.s_sm) * (1.0 - t["n_c"] / t["num_sms"])
    phi = max(0.2, min(1.0, phi))
    b_in = t["b_in"] * max(1e-3, float(p.b_in_eff))
    b_out = t["b_out"] * max(1e-3, float(p.b_out_eff))
    b_head = t["b_head"] * max(1e-3, float(p.b_in_eff))
    t_head = float(p.t0_us) + t["m_first"] * t["hb_a"] / b_head
    t_pull = max(0.0, t["d_in"] - t["m_first"]) * t["hb_a"] / b_in
    t_scat = t["m_out"] * t["hb_o"] / b_out
    if t["hbm"]:
        t_scat *= float(p.hbm_scat_mult)
    if t["owner_comm"]:
        comp_pipe = t_gemm * phi
        comm_pipe = t_pull + t_scat
    else:
        comp_pipe = t_gemm * phi + t_scat
        comm_pipe = t_pull
    t_mid = max(comp_pipe, comm_pipe) + float(p.c_cont) * min(comp_pipe, comm_pipe)
    t_str = float(p.c_str) * t["cold2"] if t["hot"] > t["bm2"] else 0.0
    return dict(predicted_us=t_head + t_mid + t_str, T_head=t_head, T_mid=t_mid,
                T_tail=t_str, T_gemm=t_gemm, T_gemm1=tg1, T_gemm2=tg2,
                T_pull=t_pull, T_scat=t_scat, T_comp=comp_pipe, T_comm=comm_pipe,
                rho_l2=rho, phi_sm=phi, n_c=t["n_c"], n_act=n_act,
                blocks=t["blocks1"] + t["blocks2"], t_straggler=t_str, warps=t["warps"])


def predict_rank(variant: SbVariant, hist: Sequence[int], r_in: int, u_in: int,
                 rows: int, s_local: int, dims: Dict[str, Any], p: SbParams,
                 bench: Optional[GemmBench], hw: Any) -> Dict[str, Any]:
    """One rank's predicted latency decomposition (us).  Pure Python, no torch."""
    return eval_prepared(prepare_rank(variant, hist, r_in, u_in, dims, p, bench, hw), p)


def _with_ncols(curve: Curve, n_cols: int) -> Curve:
    """Copy a curve with the phase N attached (the dataclass stays frozen)."""
    if int(curve.n_cols) == int(n_cols):
        return curve
    from dataclasses import replace
    return replace(curve, n_cols=int(n_cols))


def predict_cell(variant: SbVariant, ranks: Sequence[Dict[str, Any]], s_global: int,
                 world: int, dims: Dict[str, Any], p: SbParams,
                 bench: Optional[GemmBench], hw: Any) -> Dict[str, Any]:
    """Whole-op time = max over ranks (the synchronized kernel waits for the slowest)."""
    s_local = int(round(float(s_global) / max(1, int(world))))
    terms = []
    for r in ranks:
        terms.append(predict_rank(variant, r["hist"], int(r["r_in"]), int(r["u_in"]),
                                  int(r["rows"]), s_local, dims, p, bench, hw))
    worst = max(terms, key=lambda t: t["predicted_us"]) if terms else {"predicted_us": 0.0}
    out = dict(worst)
    out["rank_terms"] = terms
    out["s_local"] = s_local
    return out
