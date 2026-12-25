from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import math

SB_SCHEMA = "weave_costmodel_hwmodel/v1"
SB_LAYOUT = "sb"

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
