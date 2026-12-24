from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union
import math

HW_SCHEMA = "weave_costmodel_hw/v1"
HW_MODEL_SCHEMA = "weave_costmodel_hwmodel/v1"
OP_SCHEMA = "weave_costmodel_op/v1"

def _fsum(values: Iterable[Any]) -> Union[int, float]:
    """Version-independent float reduction, required for bit-exact golden parity.

    CPython 3.12 switched builtin ``sum()`` to Neumaier compensated summation for floats,
    while 3.10/3.11 still add left to right (both are supported by ``requires-python >= 3.10``).
    The frozen golden/holdout fixtures were captured on 3.12+, so a naive reduction drifts by
    1 ULP on the long MI308X curve regressions.  Reproduce the 3.12 algorithm explicitly so
    every supported interpreter agrees bit for bit.  Integer inputs stay exact.
    """
    total = 0.0
    comp = 0.0
    saw_float = False
    int_total = 0
    for value in values:
        if not saw_float and isinstance(value, int):
            int_total += value
            continue
        if not saw_float:
            saw_float = True
            total = float(int_total)
        x = float(value)
        t = total + x
        # Neumaier: accumulate the low-order bits lost when the smaller addend aligns away.
        if abs(total) >= abs(x):
            comp += (total - t) + x
        else:
            comp += (x - t) + total
        total = t
    return total + comp if saw_float else int_total

@dataclass
class HwProfile:
    hw_id: str
    family: str                      # blackwell | hopper | cdna3
    num_sms: int
    b_hbm_gbps: float                # streaming read, all SMs
    b_copy_gbps: float               # local HBM->HBM copy, read+write bytes
    l_peer_us: float                 # dependent peer load (L2-resident source)
    l_flag_us: float                 # cross-GPU flag one-way (st.release.sys -> ld.acquire.sys)
    b_w_gbps: Dict[str, float]       # per-warp pull bandwidth keyed by bytes in flight per warp
    b_in_gbps: Dict[str, List[List[float]]]   # warps/SM -> [[num_sms, GB/s], ...] all-to-all ingress
    b_out_gbps: Dict[str, List[List[float]]]  # warps/SM -> [[num_sms, GB/s], ...] all-to-all egress
    source: Dict[str, Any] = field(default_factory=dict)
    # Directly measured hardware-model constants (hwprobe stream/hbm_write/launch/gridsync/xsync).
    # Optional: 0.0 means "not measured on this machine" -> the hw-model fit falls back to a
    # fitted effective value.  These are the paper quantities the fit must NOT re-determine.
    b_stream_gbps: float = 0.0       # grouped per-CTA weight-pass streaming read (effective B_mem)
    b_write_gbps: float = 0.0        # local HBM write peak (B_epi upper bound)
    t_launch_us: float = 0.0         # empty-kernel back-to-back launch overhead
    t_gridsync_us: float = 0.0       # intra-GPU grid-wide barrier round
    t_xsync_us: float = 0.0          # cross-GPU all-to-all flag barrier round (EP>1)
    l2_bytes: int = 0                # device L2 capacity (cudaDeviceProp::l2CacheSize)

    @staticmethod
    def _interp(curve: Sequence[Sequence[float]], x: float) -> float:
        pts = sorted((float(a), float(b)) for a, b in curve)
        if x <= pts[0][0]:
            return pts[0][1] * x / pts[0][0]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x <= x1:
                return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        return pts[-1][1]

    def b_in(self, num_sms: int, warps: int) -> float:
        return self._interp(self.b_in_gbps[str(warps)], num_sms)

    def b_out(self, num_sms: int, warps: int) -> float:
        return self._interp(self.b_out_gbps[str(warps)], num_sms)

    def b_w(self, inflight_bytes: int) -> float:
        keys = sorted(int(k) for k in self.b_w_gbps)
        best = self.b_w_gbps[str(keys[0])]
        for k in keys:
            if k <= inflight_bytes:
                best = self.b_w_gbps[str(k)]
        return best

    def dispatch_active_sms(self, warps: int, frac: float = 0.95) -> int:
        """Smallest D whose all-to-all ingress reaches `frac` of the peak value; 0 means all SMs."""
        pts = sorted(int(a) for a, _ in self.b_in_gbps[str(warps)] if int(a) <= self.num_sms)
        peak = max((self.b_in(d, warps) for d in pts), default=self.b_in(self.num_sms, warps))
        for d in pts:
            if self.b_in(d, warps) >= frac * peak:
                return 0 if d >= self.num_sms else d
        return 0

    def reg_pull_bytes(self, warps: int, legal: Sequence[int] = (512, 1024, 1536, 2048, 2560, 3072, 3584, 4096),
                       row_bytes: int = 0) -> int:
        """Smallest register-pull chunk q with N * w * b_w(q) >= B_in(N, w).

        legal covers every 512B multiple up to 4096 (the #174/#135 kernel widths); row_bytes
        filters to divisors of H, so e.g. H=3072 can now select 1536/3072 (previously only 1024
        was legal and often failed the bandwidth floor, leaving no register-pull candidate)."""
        cands = sorted(q for q in legal if row_bytes <= 0 or row_bytes % q == 0)
        if not cands:
            return 0
        need = self.b_in(self.num_sms, warps)
        for q in cands:
            if self.num_sms * warps * self.b_w(q) >= need:
                return q
        return 0

    def scatter_owner(self) -> str:
        return "epilogue_only" if self.family == "blackwell" else "comm_only"

    def hardware_env(self, dispatch_warps: int = 4, ep: int = 0, row_bytes: int = 0,
                     mma_type: str = "", dispatch_cap: bool = True) -> Dict[str, str]:
        """WEAVE_* values fixed by L0 alone (single-GPU / ep==1 returns {}).

        ``mma_type='fp4xfp4'`` suppresses WEAVE_REG_PULL_BYTES (NVFP4 derives it from hidden).
        ``dispatch_cap=False`` omits WEAVE_DISPATCH_ACTIVE_SMS so uncalibrated cold-start keeps
        compiled dispatch defaults.
        """
        env: Dict[str, str] = {}
        if ep == 1 or not self.b_in_gbps.get(str(dispatch_warps)):
            return env
        d = self.dispatch_active_sms(dispatch_warps) if dispatch_cap else 0
        if d:
            env["WEAVE_DISPATCH_ACTIVE_SMS"] = str(d)
        if self.family == "cdna3" and ep == 8:
            return env
        if self.family == "blackwell" and self.b_w_gbps and str(mma_type).strip().lower() not in ("fp4xfp4", "nvfp4", "1"):
            q = self.reg_pull_bytes(dispatch_warps, row_bytes=row_bytes)
            if q:
                env["WEAVE_REG_PULL_BYTES"] = str(q)
        if self.scatter_owner() == "comm_only":
            env["WEAVE_SCATTER_OWNER"] = "comm_only"
            env["WEAVE_SCATTER_STAGING"] = "smem"
        return env

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["schema"] = HW_SCHEMA
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "HwProfile":
        if d.get("schema") != HW_SCHEMA:
            raise ValueError(f"not a {HW_SCHEMA} document")
        keys = HwProfile.__dataclass_fields__.keys()
        return HwProfile(**{k: d[k] for k in keys if k in d})

def tuple_block_m(cfg: str) -> int:
    """BM of a WEAVE_GEMM*_CONFIG tuple 'BM[:STORE[:BK[:STAGES[:EPI]]]]'."""
    return int(str(cfg).split(":")[0])

@dataclass
class Variant:
    name: str
    env: Dict[str, str]                   # WEAVE_* deltas of this variant
    block_m: int
    t0_us: float = 0.0
    tau_us: float = 0.0                   # first M tile of an expert: weight pass + BM-row MMA
    gamma_us: float = 0.0                 # per-row exposed cost (pull + epilogue + scatter)
    fit: Dict[str, Any] = field(default_factory=dict)
    tau_extra_us: Optional[float] = None  # additional M tiles of the same expert (GEMM1)
    block_m2: Optional[int] = None        # GEMM2 BM (None = same as GEMM1)
    tau_extra2_us: Optional[float] = None # additional GEMM2 tiles when BM2 != BM1, or adaptive plan_tiles
    psi_us: float = 0.0                   # exposed cost per unique remote (src_rank, token)
    dup_us: float = 0.0                   # exposed cost per duplicate remote slot max(0, r_in - u_in)
    imbal_us: float = 0.0                 # exposed cost per row above mean rank load max(0, rows - mean_rows)
    overlap_inv_p: float = 1.0            # 1/p in (0, 1]; 1.0 = additive, <=0.02 = max(comp, comm)
    hot_us: float = 0.0                   # exposed per-row penalty on the hottest local expert
    flat_us: float = 0.0                  # comp-side flatness (flat_rows) or adaptive padded-row (plan_pad) cost
    adaptive_plan: bool = False           # score compute on exact greedy tile plan (plan_tiles / plan_pad)
    tile_workers: int = 0                 # quantize fixed-BM tiles to W*ceil(k/W) waves (0 = disabled)
    switch_margin: float = 0.0            # min relative gain over compiled default to switch (0 = disabled)
    comp_row_us: float = 0.0              # linear per-row compute volume inside comp (e.g. CDNA3 MFMA/gather)
    span_us: float = 0.0                  # Graham single-CU straggler lower bound on comp
    comm_mean_rows: bool = False          # use mean_rows (global mesh load) for gamma_us instead of rank rows
    regime_max_load: float = 0.0          # low-load regime cutoff on rows/experts (SM90 Swap-AB; 0 = disabled)
    t0_low_us: float = 0.0                # low-load regime fixed launch latency (used when mean_load <= cutoff)
    tau_low_us: float = 0.0               # low-load regime first-tile expert cost (used when mean_load <= cutoff)
    schedule: Dict[str, Any] = field(default_factory=dict, repr=False, compare=False)  # load-time host plans by shape

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Variant":
        d = dict(raw)
        # Accept legacy JSONs that serialized dead `"pi_us": 0.0`; never emit `pi_us`.
        legacy_pi = d.pop("pi_us", 0.0)
        if legacy_pi and abs(float(legacy_pi)) > 1e-12:
            raise ValueError(f"legacy non-zero pi_us={legacy_pi!r} is no longer supported; refit with roofline")
        valid = cls.__dataclass_fields__.keys()
        return cls(**{k: d[k] for k in valid if k in d})

    def tau2(self) -> float:
        return self.tau_us if self.tau_extra_us is None else self.tau_extra_us

    def bm2(self) -> int:
        return int(self.block_m2 or self.block_m)

    def gemm2_separate(self) -> bool:
        return self.bm2() != int(self.block_m) and self.tau_extra2_us is not None

    def adaptive_sub64(self) -> bool:
        """True when an adaptive-plan variant models inner BM<=64 passes (kx1) + plan dispatches (kx2)."""
        return bool(self.adaptive_plan) and self.tau_extra2_us is not None

    def expert_cost_us(self, m: int) -> float:
        if m <= 0:
            return 0.0
        t = math.ceil(m / self.block_m)
        return self.tau_us + (t - 1) * self.tau2() + m * self.gamma_us

def sm90_swap_ab_max_load(hidden: int, intermediate_hidden: int) -> float:
    """SM90/H20 h_split Swap-AB cutoff on mean rows/expert (sm90_mega_moe.hpp:1214-1220)."""
    h, i = int(hidden), int(intermediate_hidden)
    return 24.0 if (3072 <= h < 5120 and 1536 <= i < 2560) else 16.0

KERNEL_BASES = ("v1", "v2", "v2_sgl")

def profile_kernel_base(model: Dict[str, Any]) -> str:
    """Kernel base an op profile was measured on.

    Profiles written before the field existed were all measured on the legacy v1
    MegaMoE base, so an absent/unknown value means ``v1``. ``v2`` is Weave's
    v2_inference base and ``v2_sgl`` the verbatim upstream v2 base; they are distinct
    kernels with distinct timings and BLOCK_M heuristics.
    """
    kb = str(model.get("kernel_base", "") or "").strip().lower()
    return kb if kb in KERNEL_BASES else "v1"

@dataclass
class OpProfile:
    hw_id: str
    model: Dict[str, Any]            # E, K, H, I, shared, mma_type, ep, kernel_base
    base_env: Dict[str, str]         # shared env applied to every variant
    variants: List[Variant]
    method: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.model["kernel_base"] = profile_kernel_base(self.model)

    def to_dict(self) -> Dict[str, Any]:
        # Deep copies: from_dict already copies its inputs, and a caller that edits the
        # returned document (bundling, tests) must not mutate the live profile.
        return dict(schema=OP_SCHEMA, hw_id=self.hw_id, model=deepcopy(self.model),
                    base_env=deepcopy(self.base_env),
                    variants=[asdict(v) for v in self.variants], method=deepcopy(self.method))

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "OpProfile":
        if d.get("schema") != OP_SCHEMA:
            raise ValueError(f"not a {OP_SCHEMA} document")
        vs = [Variant.from_dict(v) for v in d["variants"]]
        return OpProfile(d["hw_id"], dict(d["model"]), dict(d["base_env"]), vs, dict(d.get("method", {})))

    def variant(self, name: str) -> Variant:
        for v in self.variants:
            if v.name == name:
                return v
        raise KeyError(name)

    def block_ms(self) -> List[int]:
        return sorted({int(v.block_m) for v in self.variants} | {v.bm2() for v in self.variants})
