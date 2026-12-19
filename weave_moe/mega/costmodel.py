"""Weave measured cost model: hardware constants + per-variant operator costs + per-step routing.

Three inputs, each with a physical meaning and its own measurement:

L0  hardware profile  (once per GPU model; ``weave_moe/mega/hwprobe.py`` runs ``hwprobe/mb.cu``)
      B_hbm, per-warp pull bandwidth b_w(q) vs bytes in flight, all-to-all ingress B_in(D SMs, w warps),
      posted-store egress B_out(K SMs, w warps), cross-GPU flag latency, peer load latency.

L1  operator profile  (once per kernel build x MoE shape; ``weave_moe/mega/costmodel_calibrate.py``)
    For every compiled variant v with tile heights (BM1, BM2), measured on synthetic grid + comm
    calibration routings and fitted with the single non-negative p-norm roofline model:
        comp_j = tau * experts_j + tau_extra * (k1_j - experts_j) + tau_extra2 * (k2_j - experts_j)
        comm_j = gamma * rows_j + psi * u_in_j + dup * max(0, r_in_j - u_in_j)
                 + imbal * max(0, rows_j - mean_rows)
        T_v    = T0_v + max_j [ (comp_j^p + comm_j^p)^(1/p) + hot_us * hot_rows_j ]

L2  routing  (every step, from the all-reduced routing vector)
    Every rank evaluates the identical all-reduced routing features through the single canonical
    ``rank_cost_us`` formula and picks ``argmin_v T_v``.

Pure Python, no torch import: usable from the runtime selector, tests and offline analysis.
"""
from __future__ import annotations

import array
import json
import math
import os
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

HW_SCHEMA = "weave_costmodel_hw/v1"
OP_SCHEMA = "weave_costmodel_op/v1"


# =============================================================================
# L0: hardware profile
# =============================================================================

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


# =============================================================================
# L1: operator profile
# =============================================================================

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


# =============================================================================
# L2: routing -> single canonical cost formula -> selection
# =============================================================================

def rank_histograms_from_global(hist: Sequence[int], world: int) -> List[List[int]]:
    """Split a global expert histogram (length E) into per-rank local-expert histograms."""
    e = len(hist)
    epr = e // world
    return [list(map(int, hist[j * epr:(j + 1) * epr])) for j in range(world)]


def rank_histograms_from_topk(topk: Sequence[Sequence[int]], num_experts: int, world: int) -> List[List[int]]:
    hist = [0] * num_experts
    for row in topk:
        for x in row:
            if x >= 0:
                hist[int(x)] += 1
    return rank_histograms_from_global(hist, world)


@dataclass
class Prediction:
    variant: str
    us: float
    bottleneck_rank: int
    k_tiles: int
    rows: int
    per_rank_us: List[float]
    chosen: bool = False


def chosen_prediction(preds: Sequence[Prediction]) -> Prediction:
    """Return the prediction the returned env actually launches (respecting regret guard)."""
    for p in preds:
        if p.chosen:
            return p
    return preds[0]


def greedy_plan_counts(m: int) -> Tuple[int, int, int, int, int]:
    """Tile counts (BM 256/128/64/32/16) the adaptive MI308X kernel plans for one expert with ``m`` rows."""
    if m <= 0:
        return (0, 0, 0, 0, 0)
    q = (int(m) + 15) // 16
    base, rem = q // 16, q % 16
    n256 = base + (1 if rem >= 12 else 0)
    n128 = 1 if 6 <= rem <= 11 else 0
    n64 = 1 if rem in (3, 4, 5, 11) else 0
    n32 = 1 if rem in (2, 10) else 0
    n16 = 1 if rem in (1, 5, 9) else 0
    return (n256, n128, n64, n32, n16)


def cap64_plan_counts(m: int) -> Tuple[int, int, int, int, int]:
    """Tile counts of the kernel's cap64 plan (small-rank regime, wsum < 2560)."""
    if m <= 0:
        return (0, 0, 0, 0, 0)
    q = (int(m) + 15) // 16
    base, rem = q // 4, q % 4
    n64 = base + (1 if rem == 3 else 0)
    n32 = 1 if rem == 2 else 0
    n16 = 1 if rem == 1 else 0
    return (0, 0, n64, n32, n16)


def features_from_hists(rank_hists: Sequence[Sequence[int]], bms: Iterable[int]) -> List[Dict[str, Any]]:
    bm_list = [int(bm) for bm in bms]
    features = []
    for h in rank_hists:
        experts = sum(1 for m in h if m > 0)
        rows = sum(int(m) for m in h if m > 0)
        hot = max((int(m) for m in h if m > 0), default=0)
        # Kernel cap64 switch (WEAVE_BM_TIER_MODE=2): ranks whose 16-rounded row
        # total is below 2560 plan with {64,32,16} tiles instead of the full greedy.
        wsum = sum(((int(m) + 15) // 16) * 16 for m in h if m > 0)
        counts = cap64_plan_counts if wsum < 2560 else greedy_plan_counts
        plan = [counts(m) for m in h]
        tiers = [0, 0, 0, 0, 0]
        firsts = [0, 0, 0, 0, 0]
        for c in plan:
            n256, n128, n64, n32, n16 = c
            tiers[0] += n16; tiers[1] += n32; tiers[2] += n64
            tiers[3] += n128; tiers[4] += n256
            if n256 > 0: firsts[4] += 1
            elif n128 > 0: firsts[3] += 1
            elif n64 > 0: firsts[2] += 1
            elif n32 > 0: firsts[1] += 1
            elif n16 > 0: firsts[0] += 1
        features.append({
            "experts": experts,
            "rows": rows,
            "k_tiles": {bm: sum(math.ceil(m / bm) for m in h if m > 0) for bm in bm_list},
            "hot_rows": hot,
            "flat_rows": rows * rows // max(1, experts * hot),
            "plan_tiles": sum(sum(c) for c in plan),
            "plan_pad": sum(256 * c[0] + 128 * c[1] + 64 * c[2] + 32 * c[3] + 16 * c[4] for c in plan),
            "tiers": tiers,
            "firsts": firsts,
            "hist": [int(m) for m in h],
        })
    mean = sum(f["rows"] for f in features) / max(1, len(features))
    for f in features:
        f["mean_rows"] = mean
    return features


def features_from_topk(topk: Sequence[Sequence[int]], num_experts: int, world: int,
                       bms: Iterable[int]) -> List[Dict[str, Any]]:
    """Exact per-rank features of one step from the global (S, K) top-k table."""
    epr = num_experts // world
    s = len(topk)
    tokens = max(1, s // world)
    hist = [0] * num_experts
    r_in = [0] * world
    u_in = [0] * world
    for t, row in enumerate(topk):
        src = min(t // tokens, world - 1)
        hit = set()
        for x in row:
            x = int(x)
            if x < 0:
                continue
            hist[x] += 1
            d = x // epr
            if d != src:
                r_in[d] += 1
                hit.add(d)
        for d in hit:
            u_in[d] += 1
    feats = features_from_hists(rank_histograms_from_global(hist, world), bms)
    for j, f in enumerate(feats):
        f["r_in"], f["u_in"] = r_in[j], u_in[j]
    return feats


def _kt(f: Dict[str, Any], bm: int) -> int:
    k = f["k_tiles"]
    return int(k[bm] if bm in k else k[str(bm)])


def _quant_tiles(k: int, w: int) -> int:
    return w * ((k + w - 1) // w) if w > 0 else k


def rank_cost_us(
    experts: float,
    rows: float,
    kx1: float,
    kx2: float,
    r_in: float,
    u_in: float,
    hot_rows: float,
    tau_us: float,
    tau_extra_us: float,
    tau_extra2_us: float,
    gamma_us: float,
    psi_us: float,
    dup_us: float,
    overlap_inv_p: float,
    hot_us: float = 0.0,
    flat_us: float = 0.0,
    flat_val: float = 0.0,
    imbal_us: float = 0.0,
    excess_rows: float = 0.0,
    comp_row_us: float = 0.0,
    span_us: float = 0.0,
    span_cap: float = 256.0,
    comm_rows: Optional[float] = None,
) -> float:
    """Single canonical per-rank cost formula (us, excluding T0).

    Used identically by offline prediction, runtime selection, and roofline fitting.
    """
    comp = tau_us * experts + tau_extra_us * kx1 + tau_extra2_us * kx2
    if flat_us != 0.0 and flat_val != 0.0:
        comp += flat_us * flat_val
    if comp_row_us != 0.0 and rows > 0.0:
        comp += comp_row_us * rows
    if span_us > 0.0 and hot_rows > 0.0 and rows > 0.0:
        h_cap = hot_rows if hot_rows < span_cap else span_cap
        strag = span_us * h_cap * (hot_rows / rows)
        if strag > comp:
            comp = strag
    dup_in = r_in - u_in if r_in > u_in else 0.0
    c_rows = rows if comm_rows is None else comm_rows
    comm = gamma_us * c_rows + psi_us * u_in + dup_us * dup_in
    if imbal_us != 0.0 and excess_rows > 0.0:
        comm += imbal_us * excess_rows
    # Real-GPU three-segment timeline: max(comp, comm) + c_cont * min(comp, comm).
    # Zero Minkowski p-norm exponentiation; overlap_inv_p is the packed c_cont slot.
    c_cont = 0.0 if overlap_inv_p <= 0.02 else (1.0 if overlap_inv_p >= 0.999 else overlap_inv_p)
    hi = comp if comp >= comm else comm
    lo = comp if comp <= comm else comm
    c = hi + c_cont * lo
    if hot_us > 0.0 and hot_rows > 0.0:
        c += hot_us * hot_rows
    return c


def _variant_rank_cost(v: Variant, f: Dict[str, Any],
                       default_mean_rows: Optional[float] = None) -> Tuple[float, int, int]:
    n_act = int(f["experts"])
    w = int(getattr(v, "tile_workers", 0) or 0)
    use_plan = bool(getattr(v, "adaptive_plan", False))
    sub64 = v.adaptive_sub64()
    if sub64:
        k1 = _quant_tiles(_kt(f, int(v.block_m)), w)
        kx1 = k1 - n_act if k1 > n_act else 0
        pt = int(f.get("plan_tiles", 0))
        kx2 = pt - n_act if pt > n_act else 0
        tx2 = float(v.tau_extra2_us or 0.0)
        flat_val = 0
    elif use_plan:
        k1 = int(f.get("plan_tiles", 0))
        kx1 = k1 - n_act if k1 > n_act else 0
        kx2 = 0
        tx2 = 0.0
        flat_val = int(f.get("plan_pad", 0))
    else:
        k1 = _quant_tiles(_kt(f, int(v.block_m)), w)
        kx1 = k1 - n_act if k1 > n_act else 0
        if v.gemm2_separate():
            k2 = _quant_tiles(_kt(f, v.bm2()), w)
            kx2 = k2 - n_act if k2 > n_act else 0
            tx2 = float(v.tau_extra2_us or 0.0)
        else:
            kx2 = 0
            tx2 = 0.0
        flat_val = int(f.get("flat_rows", 0))
    rows = int(f["rows"])
    mean_rows = (float(f["mean_rows"]) if "mean_rows" in f
                 else (float(default_mean_rows) if default_mean_rows is not None else float(rows)))
    excess = rows - mean_rows if rows > mean_rows else 0.0
    reg_cut = float(getattr(v, "regime_max_load", 0.0) or 0.0)
    use_low = reg_cut > 0.0 and n_act > 0 and (rows / float(n_act)) <= reg_cut
    t0_eff = float(v.t0_low_us) if use_low else float(v.t0_us)
    tau_eff = float(v.tau_low_us) if use_low else float(v.tau_us)
    span_cap = 256.0 if use_plan else float(int(v.block_m))
    c_rows = mean_rows if bool(getattr(v, "comm_mean_rows", False)) else float(rows)
    c = rank_cost_us(
        n_act, rows, kx1, kx2,
        int(f.get("r_in", 0)), int(f.get("u_in", 0)), int(f.get("hot_rows", 0)),
        tau_us=tau_eff,
        tau_extra_us=float(v.tau2()),
        tau_extra2_us=tx2,
        gamma_us=float(v.gamma_us),
        psi_us=float(v.psi_us),
        dup_us=float(v.dup_us),
        overlap_inv_p=float(v.overlap_inv_p),
        hot_us=float(v.hot_us),
        flat_us=float(v.flat_us),
        flat_val=flat_val,
        imbal_us=float(getattr(v, "imbal_us", 0.0)),
        excess_rows=excess,
        comp_row_us=float(getattr(v, "comp_row_us", 0.0)),
        span_us=float(getattr(v, "span_us", 0.0)),
        span_cap=span_cap,
        comm_rows=c_rows,
    )
    return t0_eff + c, k1, rows


def predict_features(v: Variant, feats: Sequence[Dict[str, Any]]) -> Prediction:
    default_mean = sum(int(f["rows"]) for f in feats) / max(1, len(feats))
    per = [_variant_rank_cost(v, f, default_mean_rows=default_mean) for f in feats]
    j = max(range(len(per)), key=lambda i: per[i][0])
    return Prediction(
        v.name,
        per[j][0],
        j,
        per[j][1],
        per[j][2],
        [round(p[0], 3) for p in per],
    )


def predict(v: Variant, rank_hists: Sequence[Sequence[int]]) -> Prediction:
    return predict_features(v, features_from_hists(rank_hists, sorted({int(v.block_m), v.bm2()})))


def cta0_jit_env(hw: Optional[HwProfile], variant: Optional[Variant] = None,
                 dispatch_warps: int = 4, active_sms: int = 0) -> Dict[str, str]:
    """Build JIT-injected WEAVE_CTA0_* coefficients solely from measured L0/L1 profiles."""
    if hw is None:
        return {}
    w_full = max(1, int(dispatch_warps or 4))
    d_sms = int(active_sms) if int(active_sms or 0) > 0 else int(hw.num_sms)
    d_sms = max(1, min(d_sms, int(hw.num_sms)))

    in_keys = sorted(int(k) for k, pts in hw.b_in_gbps.items() if pts)
    if not in_keys:
        return {}
    full_key = w_full if w_full in in_keys else min(in_keys, key=lambda k: abs(k - w_full))
    smaller = [k for k in in_keys if k < full_key]
    mid_key = smaller[-1] if smaller else full_key

    b_in_full = hw.b_in(d_sms, full_key)
    b_in_mid = hw.b_in(d_sms, mid_key)
    env: Dict[str, str] = {
        "WEAVE_CTA0_B_HBM_GBPS": f"{float(hw.b_hbm_gbps):.6g}",
        "WEAVE_CTA0_B_COPY_GBPS": f"{float(hw.b_copy_gbps):.6g}",
        "WEAVE_CTA0_B_IN_FULL_GBPS": f"{float(b_in_full):.6g}",
        "WEAVE_CTA0_B_IN_MID_GBPS": f"{float(b_in_mid):.6g}",
        "WEAVE_CTA0_MID_WARPS": str(int(mid_key)),
        "WEAVE_CTA0_L_PEER_US": f"{float(hw.l_peer_us):.6g}",
        "WEAVE_CTA0_L_FLAG_US": f"{float(hw.l_flag_us):.6g}",
    }
    if variant is not None:
        env.update({
            "WEAVE_CTA0_TAU_US": f"{float(variant.tau_us):.6g}",
            "WEAVE_CTA0_TAU_EXTRA_US": f"{float(variant.tau2()):.6g}",
            "WEAVE_CTA0_GAMMA_US": f"{float(variant.gamma_us):.6g}",
            "WEAVE_CTA0_T0_US": f"{float(variant.t0_us):.6g}",
        })
    return env


def _load_cached_hw_for_op(profile: OpProfile,
                           override_dir: Optional[Union[str, Path]] = None) -> Optional[HwProfile]:
    path = resolve_hw_profile_path(profile.hw_id, override_dir=override_dir)
    path_str = str(path)
    cached = getattr(profile, "_cached_hw_entry", None)
    if cached is not None and cached[0] == path_str:
        return cached[1]
    hw: Optional[HwProfile] = None
    if path.is_file():
        try:
            loaded = load_hw_profile(path)
            if loaded.hw_id == profile.hw_id:
                hw = loaded
        except Exception:
            hw = None
    try:
        profile._cached_hw_entry = (path_str, hw)
    except Exception:
        pass
    return hw


def cta0_env_for_profile(profile: OpProfile, variant: Variant,
                         hw: Optional[HwProfile] = None,
                         override_dir: Optional[Union[str, Path]] = None) -> Dict[str, str]:
    """Resolve L0 HwProfile + L1 Variant into WEAVE_CTA0_* JIT env entries."""
    resolved_hw = hw if hw is not None else _load_cached_hw_for_op(profile, override_dir=override_dir)
    if resolved_hw is None:
        return {}
    merged = dict(profile.base_env)
    merged.update(variant.env)
    try:
        dispatch_warps = int(merged.get("WEAVE_DISPATCH_WARPS") or 4)
    except (TypeError, ValueError):
        dispatch_warps = 4
    try:
        active_sms = int(merged.get("WEAVE_DISPATCH_ACTIVE_SMS") or 0)
    except (TypeError, ValueError):
        active_sms = 0
    return cta0_jit_env(resolved_hw, variant, dispatch_warps=dispatch_warps, active_sms=active_sms)


def default_variant_name(profile: OpProfile) -> Optional[str]:
    """The compiled-default candidate: the variant that adds no WEAVE_* delta over base_env."""
    for v in profile.variants:
        if not v.env:
            return v.name
    return None


def guarded_order(profile: OpProfile, preds: Sequence[Prediction]) -> List[Prediction]:
    """Predicted order with the calibration-derived switching guard applied.

    A variant may only displace the compiled default when its predicted gain exceeds
    ``switch_margin``.  When all margins are 0 (default), returns ``sorted(preds)`` unchanged.
    """
    order = sorted(preds, key=lambda p: p.us)
    dname = default_variant_name(profile)
    if dname is None or not order:
        return order
    dp = next((p for p in order if p.variant == dname), None)
    if dp is None or order[0].variant == dname:
        return order
    margins = {v.name: float(getattr(v, "switch_margin", 0.0) or 0.0) for v in profile.variants}
    for p in order:
        if p.variant == dname:
            break
        m = margins.get(p.variant, 0.0)
        if m <= 0.0 or p.us <= dp.us * (1.0 - m):
            if p.variant != order[0].variant:
                order = [p] + [q for q in order if q.variant != p.variant]
            return order
    return [dp] + [p for p in order if p.variant != dname]


def select_features(profile: OpProfile, feats: Sequence[Dict[str, Any]],
                    allowed: Optional[Iterable[str]] = None,
                    hw: Optional[HwProfile] = None,
                    override_dir: Optional[Union[str, Path]] = None, *,
                    default_block_m: Optional[int] = None,
                    min_gain: Optional[float] = None) -> Tuple[Dict[str, str], List[Prediction]]:
    """Return ``(env to launch with, predictions sorted fastest first)``.

    When ``default_block_m`` is given (the host heuristic's compiled default BLOCK_M),
    the regret guard keeps compiled defaults (``profile.base_env``) unless the predicted
    gain over the best ``default_block_m`` variant clears the summed fit rms (or ``min_gain``).
    """
    allow = set(allowed) if allowed is not None else None
    variants = list(profile.variants)
    # tau is a per-tile cost fitted where every active expert fills at least one tile.
    # When each expert carries a single row, a 64/128-row tile is almost pure padding and
    # that tau no longer describes the work, so the tall tiles must not be candidates.
    # The host shape fallback already encodes the same regime (m_expected <= 16 -> BM 32).
    # The same filter lives in _select_table_rows_py / C++ select_variant_core so all
    # four selection paths stay bit-identical.
    means = [f["rows"] / f["experts"] for f in feats if f.get("experts", 0) > 0]
    if means and max(means) < 2.0:
        narrow = [v for v in variants if int(v.block_m) <= 32]
        if narrow:
            variants = narrow
    preds = [predict_features(v, feats) for v in variants if allow is None or v.name in allow]
    if not preds:
        raise ValueError("no candidate variant")
    preds = guarded_order(profile, preds)
    win = profile.variant(preds[0].variant)
    if default_block_m is not None and int(win.block_m) != int(default_block_m):
        refs = [p for p in preds if int(profile.variant(p.variant).block_m) == int(default_block_m)]
        if refs and not _gain_clears_error(profile, preds[0].variant, preds[0].us,
                                           refs[0].variant, refs[0].us, min_gain):
            refs[0].chosen = True
            return dict(profile.base_env), preds
    preds[0].chosen = True
    env = dict(profile.base_env)
    env.update(win.env)
    cta0_env = cta0_env_for_profile(profile, win, hw=hw, override_dir=override_dir)
    if cta0_env:
        env.update(cta0_env)
    return env, preds


def select(profile: OpProfile, rank_hists: Sequence[Sequence[int]],
           allowed: Optional[Iterable[str]] = None,
           hw: Optional[HwProfile] = None,
           override_dir: Optional[Union[str, Path]] = None, *,
           default_block_m: Optional[int] = None,
           min_gain: Optional[float] = None) -> Tuple[Dict[str, str], List[Prediction]]:
    return select_features(profile, features_from_hists(rank_hists, profile.block_ms()),
                           allowed, hw=hw, override_dir=override_dir,
                           default_block_m=default_block_m, min_gain=min_gain)


# =============================================================================
# Compact flat coefficient table + low-overhead selector (sgl_serving aligned)
# =============================================================================

COEFF_STRIDE = 19
META_STRIDE = 5
FLAG_ADAPTIVE_PLAN = 1 << 0
FLAG_ADAPTIVE_SUB64 = 1 << 1
FLAG_GEMM2_SEPARATE = 1 << 2
FLAG_COMM_MEAN_ROWS = 1 << 3
FLAG_IS_DEFAULT = 1 << 4
_I32_TYPECODE = "i" if array.array("i").itemsize == 4 else "l"


def _resolve_cpp_selectors() -> Tuple[Any, Any]:
    """Bind optional compiled C++ fast selectors once at import time."""
    try:
        from .. import _C
    except (ImportError, ValueError):
        return None, None
    if _C is None or getattr(_C, "_weave_rocm_stub", False):
        return None, None
    return (getattr(_C, "select_variant_from_rows", None),
            getattr(_C, "select_variant_from_vec", None))


_CPP_SELECT_ROWS, _CPP_SELECT_VEC = _resolve_cpp_selectors()


def has_cpp_vec_selector() -> bool:
    return _CPP_SELECT_VEC is not None


@dataclass(frozen=True)
class CoeffTable:
    """Compact contiguous coefficient table packed once per ``(OpProfile, bms)``.

    ``params_buf`` (float64, length ``V * 19``) and ``meta_buf`` (int32, length ``V * 5``)
    implement PEP 3118 ``py::buffer`` so C++ ``select_variant_from_rows`` /
    ``select_variant_from_vec`` read them zero-copy without importing ``torch``.
    """
    bms: Tuple[int, ...]
    names: Tuple[str, ...]
    params_buf: Any            # array.array('d') of length V * COEFF_STRIDE
    meta_buf: Any              # array.array('i') of length V * META_STRIDE
    num_variants: int
    default_idx: int           # -1 if no compiled-default variant (env == {})
    has_switch_guard: bool


def pack_coeff_table(profile: OpProfile, bms: Sequence[int]) -> CoeffTable:
    """Pack an ``OpProfile`` into a compact flat ``CoeffTable`` for fast C++/Python selection."""
    if not profile.variants:
        raise ValueError("no candidate variant")
    bm_tuple = tuple(int(bm) for bm in bms)
    bm_idx = {bm: i for i, bm in enumerate(bm_tuple)}
    params = array.array("d")
    meta = array.array(_I32_TYPECODE)
    names: List[str] = []
    default_idx = -1
    has_guard = False

    for idx, v in enumerate(profile.variants):
        names.append(v.name)
        is_def = not v.env
        if is_def and default_idx < 0:
            default_idx = idx
        use_plan = bool(getattr(v, "adaptive_plan", False))
        sub64 = v.adaptive_sub64()
        sep = v.gemm2_separate() and not use_plan
        use_mean_comm = bool(getattr(v, "comm_mean_rows", False))
        c1 = bm_idx[int(v.block_m)]
        c2 = bm_idx[v.bm2()] if sep else c1
        qw = int(getattr(v, "tile_workers", 0) or 0)
        flags = (
            (FLAG_ADAPTIVE_PLAN if use_plan else 0)
            | (FLAG_ADAPTIVE_SUB64 if sub64 else 0)
            | (FLAG_GEMM2_SEPARATE if sep else 0)
            | (FLAG_COMM_MEAN_ROWS if use_mean_comm else 0)
            | (FLAG_IS_DEFAULT if is_def else 0)
        )
        sm = float(getattr(v, "switch_margin", 0.0) or 0.0)
        if not is_def and sm > 0.0:
            has_guard = True
        rms_rel = float((v.fit or {}).get("rms_rel", 0.0) or 0.0)
        span_cap = 256.0 if use_plan else float(int(v.block_m))
        params.extend((
            float(v.t0_us),
            float(v.tau_us),
            float(v.tau2()),
            float(v.tau_extra2_us or 0.0) if (sep or sub64) else 0.0,
            float(v.gamma_us),
            float(v.psi_us),
            float(v.dup_us),
            float(v.overlap_inv_p),
            float(v.hot_us),
            float(v.flat_us),
            float(getattr(v, "imbal_us", 0.0)),
            float(getattr(v, "comp_row_us", 0.0)),
            float(getattr(v, "span_us", 0.0)),
            span_cap,
            float(getattr(v, "regime_max_load", 0.0) or 0.0),
            float(getattr(v, "t0_low_us", 0.0)),
            float(getattr(v, "tau_low_us", 0.0)),
            sm,
            rms_rel,
        ))
        meta.extend((c1, c2, int(v.block_m), qw, flags))

    return CoeffTable(
        bms=bm_tuple,
        names=tuple(names),
        params_buf=params,
        meta_buf=meta,
        num_variants=len(names),
        default_idx=default_idx,
        has_switch_guard=(default_idx >= 0 and has_guard),
    )


def _gain_clears_error(profile: OpProfile, name: str, us: float,
                       ref_name: str, ref_us: float, min_gain: Optional[float] = None) -> bool:
    """Is the predicted gain over the reference larger than the model's own fit error?

    Margin = sum of the two variants' relative fit rms (conservative bound on the
    error of the predicted difference); fallback 3% without fit statistics.
    """
    if ref_us <= 0:
        return True
    margin = min_gain
    if margin is None:
        margin = sum(float((profile.variant(n).fit or {}).get("rms_rel", 0.0))
                     for n in (name, ref_name))
        if margin <= 0:
            margin = 0.03
    return us <= ref_us * (1.0 - margin)


def _select_table_rows_py(table: CoeffTable, rows: Sequence[Sequence[int]],
                          default_block_m: Optional[int] = None,
                          min_gain: Optional[float] = None) -> Tuple[int, float, float]:
    """Pure-Python flat-table selector bit-for-bit identical to C++ ``select_variant_core``."""
    n_bm = len(table.bms)
    r_col = 2 + n_bm
    u_col = 3 + n_bm
    h_col = 4 + n_bm
    flat_col = 5 + n_bm
    pad_col = 6 + n_bm
    tile_col = 7 + n_bm
    mean_rows = sum(r[1] for r in rows) / max(1, len(rows))
    params = table.params_buf
    meta = table.meta_buf
    n_var = table.num_variants
    def_bm = int(default_block_m) if default_block_m is not None else -1

    # High-block guard, identical to select_features and C++ select_variant_core:
    # when every active expert averages < 2 rows, tall tiles are almost pure padding.
    max_mean = 0.0
    any_active = False
    for r in rows:
        if r[0] > 0:
            any_active = True
            m = r[1] / float(r[0])
            if m > max_mean:
                max_mean = m
    narrow_only = False
    if any_active and max_mean < 2.0:
        narrow_only = any(meta[v * META_STRIDE + 2] <= 32 for v in range(n_var))

    totals: List[float] = [0.0] * n_var
    best_idx = 0
    best_us = math.inf
    ref_idx = -1
    ref_us = math.inf
    min1 = math.inf
    min2 = math.inf

    for v in range(n_var):
        po = v * COEFF_STRIDE
        mo = v * META_STRIDE
        c1 = 2 + meta[mo]
        c2 = 2 + meta[mo + 1]
        bm = meta[mo + 2]
        qw = meta[mo + 3]
        flags = meta[mo + 4]
        use_plan = bool(flags & FLAG_ADAPTIVE_PLAN)
        sub64 = bool(flags & FLAG_ADAPTIVE_SUB64)
        sep = bool(flags & FLAG_GEMM2_SEPARATE)
        use_mean_comm = bool(flags & FLAG_COMM_MEAN_ROWS)

        if narrow_only and bm > 32:
            totals[v] = math.inf
            continue

        t0 = params[po]
        tau = params[po + 1]
        tx1 = params[po + 2]
        tx2 = params[po + 3]
        gam = params[po + 4]
        psi = params[po + 5]
        dup = params[po + 6]
        inv_p = params[po + 7]
        hot_c = params[po + 8]
        flat_c = params[po + 9]
        imb_c = params[po + 10]
        comp_r = params[po + 11]
        span_c = params[po + 12]
        span_cap = params[po + 13]
        reg_cut = params[po + 14]
        t0_low = params[po + 15]
        tau_low = params[po + 16]

        p_add = inv_p >= 0.999
        p_max = inv_p <= 0.02
        c_cont = 0.0 if p_max else (1.0 if p_add else inv_p)

        worst = 0.0
        for r in rows:
            n_act = r[0]
            r_rows = r[1]
            has_ext = len(r) > tile_col
            if sub64:
                k1 = qw * ((r[c1] + qw - 1) // qw) if qw > 0 else r[c1]
                kx1 = k1 - n_act if k1 > n_act else 0
                pt = r[tile_col] if has_ext else 0
                kx2 = pt - n_act if pt > n_act else 0
                flat_v = 0
            elif use_plan:
                k1 = r[tile_col] if has_ext else 0
                kx1 = k1 - n_act if k1 > n_act else 0
                kx2 = 0
                flat_v = r[pad_col] if has_ext else 0
            else:
                k1 = qw * ((r[c1] + qw - 1) // qw) if qw > 0 else r[c1]
                kx1 = k1 - n_act if k1 > n_act else 0
                if sep:
                    k2 = qw * ((r[c2] + qw - 1) // qw) if qw > 0 else r[c2]
                    kx2 = k2 - n_act if k2 > n_act else 0
                else:
                    kx2 = 0
                flat_v = r[flat_col] if len(r) > flat_col else 0

            excess = r_rows - mean_rows if r_rows > mean_rows else 0.0
            use_low = reg_cut > 0.0 and n_act > 0 and (r_rows / float(n_act)) <= reg_cut
            t0_e = t0_low if use_low else t0
            tau_e = tau_low if use_low else tau

            comp = tau_e * n_act + tx1 * kx1 + tx2 * kx2
            if flat_c != 0.0 and flat_v != 0:
                comp += flat_c * flat_v
            if comp_r != 0.0 and r_rows > 0:
                comp += comp_r * r_rows
            hot_v = r[h_col]
            if span_c > 0.0 and hot_v > 0 and r_rows > 0:
                h_cap = hot_v if hot_v < span_cap else span_cap
                strag = span_c * h_cap * (hot_v / float(r_rows))
                if strag > comp:
                    comp = strag
            r_in = r[r_col]
            u_in = r[u_col]
            dup_in = r_in - u_in if r_in > u_in else 0.0
            c_rows = mean_rows if use_mean_comm else float(r_rows)
            comm = gam * c_rows + psi * u_in + dup * dup_in
            if imb_c != 0.0 and excess > 0.0:
                comm += imb_c * excess
            # Real-GPU three-segment timeline (max + c_cont*min), zero p-norm.
            hi = comp if comp >= comm else comm
            lo = comp if comp <= comm else comm
            c = hi + c_cont * lo
            if hot_c > 0.0 and hot_v > 0:
                c += hot_c * hot_v
            total_j = t0_e + c
            if total_j > worst:
                worst = total_j

        totals[v] = worst
        if worst < best_us:
            best_us = worst
            best_idx = v
        if def_bm > 0 and bm == def_bm and worst < ref_us:
            ref_us = worst
            ref_idx = v
        if worst < min1:
            min2 = min1
            min1 = worst
        elif worst < min2:
            min2 = worst

    has_sg = table.has_switch_guard
    default_excluded = False
    if narrow_only:
        has_sg = any(v != table.default_idx and params[v * COEFF_STRIDE + 17] > 0.0
                     and meta[v * META_STRIDE + 2] <= 32 for v in range(n_var))
        if 0 <= table.default_idx < n_var:
            default_excluded = meta[table.default_idx * META_STRIDE + 2] > 32
    if has_sg and 0 <= table.default_idx < n_var and not default_excluded:
        order = sorted(range(n_var), key=lambda i: totals[i])
        dcost = totals[table.default_idx]
        for i in order:
            if narrow_only and meta[i * META_STRIDE + 2] > 32:
                continue
            if i == table.default_idx:
                best_idx, best_us = i, totals[i]
                break
            mg = params[i * COEFF_STRIDE + 17]
            if mg <= 0.0 or totals[i] <= dcost * (1.0 - mg):
                best_idx, best_us = i, totals[i]
                break

    if def_bm > 0 and ref_idx >= 0 and meta[best_idx * META_STRIDE + 2] != def_bm and ref_us > 0.0:
        mg = min_gain
        if mg is None:
            mg = params[best_idx * COEFF_STRIDE + 18] + params[ref_idx * COEFF_STRIDE + 18]
            if mg <= 0.0:
                mg = 0.03
        if not (best_us <= ref_us * (1.0 - mg)):
            best_idx, best_us = ref_idx, ref_us

    margin = ((min2 - best_us) / best_us if best_us > 0.0 else math.inf) if n_var > 1 else math.inf
    return best_idx, best_us, margin


def select_table_rows(table: CoeffTable, rows: Sequence[Sequence[int]],
                      default_block_m: Optional[int] = None,
                      min_gain: Optional[float] = None) -> Tuple[int, float, float]:
    """Select ``(best_idx, best_us, margin)`` from feature rows using C++ when available."""
    if not rows:
        raise ValueError("empty feature matrix")
    if _CPP_SELECT_ROWS is not None:
        def_bm = int(default_block_m) if default_block_m is not None else -1
        mg = float(min_gain) if min_gain is not None else -1.0
        return _CPP_SELECT_ROWS(
            rows, table.params_buf, table.meta_buf,
            table.num_variants, len(table.bms), table.default_idx, def_bm, mg,
        )
    return _select_table_rows_py(table, rows, default_block_m=default_block_m, min_gain=min_gain)


def select_table_vec(table: CoeffTable, cpu_vec: Any, num_experts: int, world: int,
                     default_block_m: Optional[int] = None,
                     min_gain: Optional[float] = None,
                     scale: float = 1.0) -> Tuple[int, float, float]:
    """Fused reduce + select directly from the all-reduced CPU routing vector.

    When ``_C.select_variant_from_vec`` is compiled, runs in one C++ call with zero
    per-step heap allocations and zero Python row-list marshaling (including optional
    in-flight token scaling via ``scale``).
    """
    sc = float(scale)
    if (_CPP_SELECT_VEC is not None and getattr(cpu_vec, "is_cpu", False)
            and (hasattr(cpu_vec, "scatter_add_") or (sc == 1.0 and hasattr(_CPP_SELECT_VEC, "__code__")))):
        def_bm = int(default_block_m) if default_block_m is not None else -1
        mg = float(min_gain) if min_gain is not None else -1.0
        if sc == 1.0:
            return _CPP_SELECT_VEC(
                cpu_vec, int(num_experts), int(world), list(table.bms),
                table.params_buf, table.meta_buf, table.num_variants,
                table.default_idx, def_bm, mg,
            )
        return _CPP_SELECT_VEC(
            cpu_vec, int(num_experts), int(world), list(table.bms),
            table.params_buf, table.meta_buf, table.num_variants,
            table.default_idx, def_bm, mg, sc,
        )
    vec = cpu_vec
    if sc != 1.0:
        vals = cpu_vec.tolist() if hasattr(cpu_vec, "tolist") else list(cpu_vec)
        vec = [int(v * sc + 0.5) for v in vals]
    from .features import reduce_routing_vec
    rows = reduce_routing_vec(vec, int(num_experts), int(world), table.bms)
    return _select_table_rows_py(table, rows, default_block_m=default_block_m, min_gain=min_gain)


def select_matrix(profile: OpProfile,
                  rows: Sequence[Sequence[int]],
                  bms: Tuple[int, ...],
                  hw: Optional[HwProfile] = None,
                  override_dir: Optional[Union[str, Path]] = None,
                  return_margin: bool = False,
                  default_block_m: Optional[int] = None,
                  min_gain: Optional[float] = None,
                  coeff_table: Optional[CoeffTable] = None,
                  skip_env: bool = False,
                  include_env: bool = True):
    """Select fastest variant directly from the integer feature matrix produced by
    ``reduce_routing_vec``: each row is
    ``[experts, rows, *k_tiles(bms), r_in, u_in, hot_rows[, flat_rows, plan_pad, plan_tiles]]``.

    Evaluates the exact same ``rank_cost_us`` formula, switching guard, and optional
    ``sgl_serving`` ``default_block_m``/``min_gain`` error-clearing guard as ``select_features``
    and the C++ selector. When ``include_env=False`` (or ``skip_env=True``), skips per-step
    env/CTA-0 path resolution.
    """
    if not profile.variants:
        raise ValueError("no candidate variant")
    if not rows:
        raise ValueError("empty feature matrix")

    table = coeff_table if coeff_table is not None else pack_coeff_table(profile, bms)
    best_idx, best_us, margin = select_table_rows(
        table, rows, default_block_m=default_block_m, min_gain=min_gain,
    )
    chosen = profile.variants[best_idx]
    if skip_env or not include_env:
        env: Dict[str, str] = {}
    else:
        env = dict(profile.base_env)
        env.update(chosen.env)
        cta0_env = cta0_env_for_profile(profile, chosen, hw=hw, override_dir=override_dir)
        if cta0_env:
            env.update(cta0_env)
    if return_margin:
        return env, chosen.name, best_us, margin
    return env, chosen.name, best_us


# =============================================================================
# Calibration routings (synthetic, production-free)
# =============================================================================

def grid_topk(num_experts: int, num_topk: int, world: int, active_per_rank: int, rows_per_expert: int):
    """Deterministic (S, K) top-k table: `active_per_rank` experts on every rank, each hit exactly
    `rows_per_expert` times; each token's K experts are distinct and spread over all ranks."""
    epr = num_experts // world
    assert 0 < active_per_rank <= epr
    order = [j * epr + i for i in range(active_per_rank) for j in range(world)]
    a = len(order)
    assert a >= num_topk, "need at least K active experts"
    slots = a * rows_per_expert
    assert slots % (num_topk * world) == 0, "rows/active choice does not give S % world == 0"
    s = slots // num_topk
    seq = [order[i % a] for i in range(slots)]
    topk = [seq[t * num_topk:(t + 1) * num_topk] for t in range(s)]
    for row in topk:
        assert len(set(row)) == num_topk
    return topk, s


def grid_topk_spread(num_experts: int, num_topk: int, world: int, active_per_rank: int,
                     rows_per_expert: int, spread: int):
    """Like :func:`grid_topk`, but per-expert row counts alternate ``r +- spread`` within each rank.

    Covers the near-empty tail-block region real routing hits when ``BLOCK_M`` sits just below
    the mean rows/expert, purely synthetically, without calling any validation routing generator.
    Total rows and ``S`` are unchanged. Returns ``(topk rows as Python lists, S)``.
    """
    import heapq

    epr = num_experts // world
    assert 0 < active_per_rank <= epr
    order = [j * epr + i for i in range(active_per_rank) for j in range(world)]
    a = len(order)
    assert a >= num_topk, "need at least K active experts"
    r = int(rows_per_expert)
    delta = max(0, min(int(spread), r - 1))
    counts = []
    for pos in range(a):
        i = pos // world
        sign = 0 if (active_per_rank % 2 and i == active_per_rank - 1) else (1 if i % 2 == 0 else -1)
        counts.append(r + sign * delta)
    slots = sum(counts)
    assert slots == a * r and slots % (num_topk * world) == 0, "rows/active choice does not give S % world == 0"
    s = slots // num_topk

    heap = [(-c, e) for e, c in zip(order, counts) if c > 0]
    heapq.heapify(heap)
    topk = []
    for _ in range(s):
        row, used = [], []
        while len(row) < num_topk:
            assert heap, "ran out of expert slots"
            negc, e = heapq.heappop(heap)
            row.append(e)
            if negc + 1 < 0:
                used.append((negc + 1, e))
        topk.append(row)
        for item in used:
            heapq.heappush(heap, item)
    assert not heap, "expert slots left over"
    return topk, s


def grid_topk_comm(num_experts: int, num_topk: int, world: int, active_per_rank: int,
                   tokens_per_rank: int, k_remote: int):
    """Calibration routing with controlled communication (`r_in = T*k_remote`, `u_in` controlled)."""
    epr = num_experts // world
    a, k, kr, t_r = int(active_per_rank), int(num_topk), int(k_remote), int(tokens_per_rank)
    assert 0 < a <= epr and 0 <= kr <= k and (world > 1 or kr == 0)
    assert k - kr <= a and (kr == 0 or -(-kr // max(1, world - 1)) <= a), "too few active experts"
    act = [[j * epr + i for i in range(a)] for j in range(world)]
    cur_local = [0] * world
    cur_remote = [0] * world
    topk = []
    for src in range(world):
        others = [d for d in range(world) if d != src]
        for t in range(t_r):
            row = []
            for _ in range(k - kr):
                row.append(act[src][cur_local[src] % a])
                cur_local[src] += 1
            for i in range(kr):
                d = others[(t + i) % len(others)]
                row.append(act[d][cur_remote[d] % a])
                cur_remote[d] += 1
            assert len(set(row)) == k, "duplicate expert in a row"
            topk.append(row)
    return topk, world * t_r


def grid_topk_concentrated(num_experts: int, num_topk: int, world: int,
                           active_per_rank: int, tokens_per_rank: int):
    """Concentrated calibration routing: each token draws all K slots from 2 ranks."""
    epr = num_experts // world
    a, k, t_r = int(active_per_rank), int(num_topk), int(tokens_per_rank)
    assert 0 < a <= epr
    if world == 1:
        return grid_topk_comm(num_experts, num_topk, world, a, t_r, 0)
    n0 = min(a, (k + 1) // 2)
    n1 = k - n0
    assert n1 <= a, "too few active experts for concentrated routing"
    act = [[j * epr + i for i in range(a)] for j in range(world)]
    cur = [0] * world
    topk = []
    for src in range(world):
        for t in range(t_r):
            r0 = (src + 1 + (t % (world - 1))) % world
            r1 = (r0 + 1) % world
            if r1 == src and world > 2:
                r1 = (r0 + 2) % world
            row = [act[r0][(cur[r0] + i) % a] for i in range(n0)]
            cur[r0] += n0
            row.extend(act[r1][(cur[r1] + i) % a] for i in range(n1))
            cur[r1] += n1
            assert len(set(row)) == k, "duplicate expert in a row"
            topk.append(row)
    return topk, world * t_r


def grid_topk_skew(num_experts: int, num_topk: int, world: int,
                   active_per_rank: int, tokens_per_rank: int, hot_pct: int):
    """Synthetic hotspot calibration routing: every local expert stays active, but
    `hot_pct` percent of the tokens also hit local expert 0 of their destination rank.

    The grid / comm / concentrated designs all give every active expert the same row
    count, so `hot_rows == rows / experts` on every calibration point and the `hot`
    coefficient is only ever identified in that degenerate regime.  This design keeps
    `experts`, `rows` and `k_tiles` in the same range while pushing `hot_rows` far above
    the mean, which is what separates the variants on skewed traffic.  It is constructed
    arithmetically, not drawn from any validation routing generator.
    """
    epr = num_experts // world
    a, k, t_r = int(active_per_rank), int(num_topk), int(tokens_per_rank)
    assert 1 < a <= epr, "skew routing needs at least two active experts per rank"
    assert 0 < hot_pct < 100
    assert k < a, "too few active experts for skew routing"
    act = [[j * epr + i for i in range(a)] for j in range(world)]
    cur = [0] * world
    topk = []
    for src in range(world):
        for t in range(t_r):
            dst = (src + 1 + (t % max(1, world - 1))) % world if world > 1 else 0
            hot = (t * hot_pct) % 100 < hot_pct
            pool = act[dst]
            row = [pool[0]] if hot else []
            need = k - len(row)
            # Cold slots cycle over experts 1..a-1 so the hot expert keeps its lead.
            row.extend(pool[1 + ((cur[dst] + i) % (a - 1))] for i in range(need))
            cur[dst] += need
            assert len(set(row)) == k, "duplicate expert in a row"
            topk.append(row)
    return topk, world * t_r


def grid_topk_hotrank(num_experts: int, num_topk: int, world: int,
                      active_per_rank: int, tokens_per_rank: int,
                      k_hot: int, hot_rank: int = 0):
    """Synthetic rank-imbalance calibration routing: every token sends exactly ``k_hot`` of its K slots
    to ``hot_rank`` and the rest round-robin over the other ranks, so the hot rank carries
    ``k_hot * world / K`` times the mean row count while every token's K experts stay distinct.

    Constructed directly, never drawn from any validation routing generator. Returns ``(topk rows, S)``.
    """
    epr = num_experts // world
    a, k, t_r = int(active_per_rank), int(num_topk), int(tokens_per_rank)
    kh = int(k_hot)
    assert 0 < a <= epr and 0 < kh <= min(k, a), "hot-rank slots must fit the active experts"
    if world == 1:
        return grid_topk_comm(num_experts, num_topk, world, a, t_r, 0)
    assert -(-(k - kh) // (world - 1)) <= a, "too few active experts off the hot rank"
    assert 0 <= int(hot_rank) < world
    act = [[j * epr + i for i in range(a)] for j in range(world)]
    cur = [0] * world
    others = [d for d in range(world) if d != int(hot_rank)]
    topk = []
    for _src in range(world):
        for t in range(t_r):
            row = [act[hot_rank][(cur[hot_rank] + i) % a] for i in range(kh)]
            cur[hot_rank] += kh
            for i in range(k - kh):
                d = others[(t + i) % len(others)]
                row.append(act[d][cur[d] % a])
                cur[d] += 1
            assert len(set(row)) == k, "duplicate expert in a row"
            topk.append(row)
    return topk, world * t_r


def _apportion(total: int, shares: Sequence[float]) -> List[int]:
    """Largest-remainder apportionment of `total` slots over `shares` (which sum to 1)."""
    raw = [float(total) * float(x) for x in shares]
    out = [int(math.floor(x)) for x in raw]
    left = int(total) - sum(out)
    for i in sorted(range(len(out)), key=lambda j: (-(raw[j] - out[j]), j))[:max(0, left)]:
        out[i] += 1
    return out


def grid_topk_imbalanced(num_experts: int, num_topk: int, world: int, active_per_rank: int,
                         tokens_per_rank: int,
                         rank_shares: Optional[Union[Sequence[float], int]] = None,
                         hot_expert_share: float = 0.0, *,
                         hot_slots: Optional[int] = None,
                         hot_rank: int = 0):
    """Synthetic imbalanced calibration routing -- built without any natural routing generator.

    Supports two parameterizations:
      - ``rank_shares`` (sequence of floats summing to 1) + optional ``hot_expert_share``:
        largest-remainder quotas via a deterministic max-remaining heap.
      - ``hot_slots`` (int, passed as keyword or 6th positional arg) + optional ``hot_rank``:
        each token sends ``hot_slots`` of its K slots to ``hot_rank`` and the rest round-robin.
    Returns ``(topk rows, S)``.
    """
    epr = num_experts // world
    a, k, t_r = int(active_per_rank), int(num_topk), int(tokens_per_rank)
    if hot_slots is not None or isinstance(rank_shares, int):
        hs = int(rank_shares if isinstance(rank_shares, int) else hot_slots)
        hr = int(hot_expert_share if isinstance(rank_shares, int) and isinstance(hot_expert_share, int) else hot_rank)
        assert 0 < a <= epr and 0 < hs <= k and 0 <= hr < world
        assert hs <= a, "too few active experts on the hot rank"
        if world == 1:
            return grid_topk_comm(num_experts, num_topk, world, a, t_r, 0)
        act = [[j * epr + i for i in range(a)] for j in range(world)]
        others = [d for d in range(world) if d != hr]
        cur = [0] * world
        topk = []
        for _src in range(world):
            for t in range(t_r):
                row = [act[hr][(cur[hr] + i) % a] for i in range(hs)]
                cur[hr] += hs
                for i in range(k - hs):
                    d = others[(t + i) % len(others)]
                    row.append(act[d][cur[d] % a])
                    cur[d] += 1
                assert len(set(row)) == k, "duplicate expert in a row"
                topk.append(row)
        return topk, world * t_r

    import heapq
    assert 0 < a <= epr and a * world >= k and t_r > 0
    s = world * t_r
    shares = [1.0 / world] * world if rank_shares is None else [float(x) for x in rank_shares]
    assert len(shares) == world and min(shares) >= 0.0 and abs(sum(shares) - 1.0) < 1e-6
    rq = _apportion(s * k, shares)
    quota: List[int] = []
    for j in range(world):
        if a == 1:
            quota.append(rq[j])
            continue
        hot = max(0, min(rq[j], int(round(rq[j] * float(hot_expert_share)))))
        quota.append(hot)
        quota.extend(_apportion(rq[j] - hot, [1.0 / (a - 1)] * (a - 1)))
    heap = [(-q, e) for e, q in enumerate(quota)]
    heapq.heapify(heap)
    topk = []
    for _ in range(s):
        row, back = [], []
        for _ in range(k):
            neg, e = heapq.heappop(heap)
            row.append((e // a) * epr + (e % a))
            back.append((neg + 1, e))
        for item in back:
            heapq.heappush(heap, item)
        topk.append(row)
    return topk, s


def grid_topk_k_hot(num_experts: int, num_topk: int, world: int, active_per_rank: int,
                    tokens_per_rank: int, hot_experts: int, hot_share: float, *,
                    hot_rank_share: Optional[float] = None,
                    hot_rank: int = 0) -> Tuple[List[List[int]], int]:
    """Purely synthetic ``k``-hot-of-``m`` calibration routing (never calls ``workload.make_routing``).

    Activates ``m = active_per_rank`` experts on every rank, concentrating ``hot_share`` of each
    rank's routed rows onto ``k = hot_experts`` hot experts and spreading the remaining
    ``1 - hot_share`` evenly over the ``m - k`` cold experts.  Optionally concentrates
    ``hot_rank_share`` of all global ``S * K`` slots onto ``hot_rank`` to exercise rank imbalance
    and within-rank expert concentration simultaneously.

    Every expert quota is bounded by ``S = world * tokens_per_rank``, guaranteeing via deterministic
    max-remaining heap apportionment that every token receives ``K`` distinct experts.
    Returns ``(topk rows, S)``.
    """
    import heapq

    epr = num_experts // world
    m = int(active_per_rank)
    K = int(num_topk)
    t_r = int(tokens_per_rank)
    k_hot = int(hot_experts)
    hs_exp = float(hot_share)
    assert 0 < m <= epr and m * world >= K and t_r > 0
    assert 1 <= k_hot <= m, f"hot_experts={k_hot} must be in [1, {m}]"
    assert 0.0 <= hs_exp <= 1.0, f"hot_share={hs_exp} must be in [0, 1]"
    assert 0 <= int(hot_rank) < world

    s = world * t_r
    total_slots = s * K
    if hot_rank_share is None or world == 1:
        rank_shares = [1.0 / world] * world
    else:
        hrs = float(hot_rank_share)
        assert 0.0 < hrs < 1.0, f"hot_rank_share={hrs} must be in (0, 1)"
        # Cap hot_rank quota at m * s so every expert stays <= s (feasible K-distinct assignment).
        max_hrs = min(0.95, (m * s) / float(total_slots))
        hrs = min(hrs, max_hrs)
        other = (1.0 - hrs) / (world - 1)
        rank_shares = [hrs if j == int(hot_rank) else other for j in range(world)]

    rq = _apportion(total_slots, rank_shares)
    # Enforce per-rank feasibility: rq[j] <= m * s (redistribute overflow if any).
    overflow = 0
    for j in range(world):
        if rq[j] > m * s:
            overflow += rq[j] - m * s
            rq[j] = m * s
    for j in range(world):
        if overflow <= 0:
            break
        room = m * s - rq[j]
        add = min(room, overflow)
        rq[j] += add
        overflow -= add
    assert overflow == 0 and sum(rq) == total_slots

    quota: List[int] = []
    for j in range(world):
        q_rank = rq[j]
        if k_hot == m or q_rank == 0:
            q_local = _apportion(q_rank, [1.0 / m] * m)
        else:
            n_cold = m - k_hot
            # Keep every cold expert active (>= 1 row) whenever q_rank >= m.
            min_cold_total = n_cold if q_rank >= m else 0
            # Each hot expert can receive at most s rows (distinct-per-token feasibility) and
            # enough budget must remain so cold experts don't exceed s each either.
            max_hot_total = min(k_hot * s, q_rank - min_cold_total)
            min_hot_total = max(0, q_rank - n_cold * s)
            want_hot = int(round(q_rank * hs_exp))
            hot_total = max(min_hot_total, min(max_hot_total, want_hot))
            cold_total = q_rank - hot_total
            q_hot = _apportion(hot_total, [1.0 / k_hot] * k_hot)
            q_cold = _apportion(cold_total, [1.0 / n_cold] * n_cold)
            q_local = q_hot + q_cold
        assert max(q_local, default=0) <= s, f"infeasible expert quota {max(q_local)} > S={s}"
        quota.extend(q_local)

    heap = [(-q, e) for e, q in enumerate(quota) if q > 0]
    heapq.heapify(heap)
    topk: List[List[int]] = []
    for _ in range(s):
        row, back = [], []
        for _ in range(K):
            neg, e = heapq.heappop(heap)
            row.append((e // m) * epr + (e % m))
            if neg + 1 < 0:
                back.append((neg + 1, e))
        for item in back:
            heapq.heappush(heap, item)
        topk.append(row)
    return topk, s


# =============================================================================
# L1 roofline fitting (single canonical fitting form)
# =============================================================================

# Identifiability thresholds for `fit_roofline_group` (derived from the calibration
# r-sweep 1..512 where single-tile points have kx1 == 0 and separate `gamma * rows`
# cleanly from `tau_extra * kx1`, whereas small-BM points have kx1 ~ rows / BM):
#   - BM >= 192: >= 75% of calibration points are single-tile (24-25 / 32 on B300),
#     giving an unconfounded physical upper anchor for `gamma` (with 1.35x slack for
#     cross-variant epilogue/staging differences).
#   - BM >= 128: >= 62% single-tile points; variants sharing the same non-GEMM comm
#     config (and explicitly specifying WEAVE_GEMM*) pool median (gamma, psi, dup)
#     ONLY when >= 2 such variants exist (preventing singleton self-locking / overfitting).
#   - BM >= 64: 40% single-tile points; refitting with the pooled comm parameters
#     stabilizes (tau_extra, inv_p) without distorting small-tile BM <= 32 variants
#     (<= 31% single-tile) whose extra-tile compute/epilogue scaling differs materially.
_ROOFLINE_GAMMA_ANCHOR_BM = 192
_ROOFLINE_GAMMA_CAP_SLACK = 1.35
_ROOFLINE_COMM_POOL_MIN_BM = 128
_ROOFLINE_COMM_POOL_MIN_COUNT = 2
_ROOFLINE_COMM_APPLY_MIN_BM = 64
_ROOFLINE_TX1_FLOOR_MIN_BM = 96
_ROOFLINE_TX1_FLOOR_SCALE = 0.50
_ROOFLINE_IMBAL_MIN_MEAN_ROWS = 64.0
_ROOFLINE_IMBAL_MIN_RATIO = 0.25


def fit_variant_roofline(points: Sequence[Dict[str, Any]], block_m: int,
                         block_m2: Optional[int] = None, inv_p_min: float = 0.20,
                         gam_max: Optional[float] = None,
                         fixed_comm: Optional[Tuple[float, float, float]] = None,
                         fit_flat: bool = False, plan: bool = False,
                         tile_workers: int = 0,
                         tx1_min: float = 0.0,
                         comp_row_min: float = 0.0,
                         regime_max_load: float = 0.0,
                         fit_comp_row: bool = False,
                         fit_span: bool = False,
                         comm_mean_rows: bool = False,
                         adaptive_sub64: bool = False,
                         robust_delta: float = 0.0,
                         fixed_t0: Optional[float] = None,
                         fixed_tau: Optional[float] = None,
                         phase_weight: float = 1.0) -> Dict[str, Any]:
    """Non-negative p-norm roofline fit on calibration points ``{feat, us}``.

    Evaluates ``rank_cost_us`` directly so fitting and inference share one formula.
    Optional ``route_us`` / ``gemm_us`` / ``combine_us`` targets guide only the fit;
    they do not change the canonical runtime prediction or its packed representation.
    """
    phase_weight = float(phase_weight)
    if not math.isfinite(phase_weight) or phase_weight < 0.0:
        raise ValueError(f"phase_weight must be finite and non-negative, got {phase_weight}")
    bm1 = int(block_m)
    bm2 = int(block_m2 or block_m)
    sub64 = bool(plan and adaptive_sub64)
    asym = (bm2 != bm1 and not plan) or sub64
    fit_flat = (fit_flat or (plan and not sub64)) and not fit_comp_row
    qw = int(tile_workers or 0)
    span_cap = 256.0 if plan else float(bm1)
    xs = []
    phase_xs = []
    phase_keys = ("route_us", "gemm_us", "combine_us")
    for pt in points:
        f = pt["feat"]
        e = float(f["experts"])
        if sub64:
            kx1 = float(max(0, _quant_tiles(_kt(f, bm1), qw) - int(f["experts"])))
            kx2 = float(max(0, int(f.get("plan_tiles", 0)) - int(f["experts"])))
        elif plan:
            kx1 = float(max(0, int(f.get("plan_tiles", 0)) - int(f["experts"])))
            kx2 = 0.0
        else:
            kx1 = float(max(0, _quant_tiles(_kt(f, bm1), qw) - int(f["experts"])))
            kx2 = float(max(0, _quant_tiles(_kt(f, bm2), qw) - int(f["experts"]))) if asym else 0.0
        rows = float(f["rows"])
        r_in = float(f.get("r_in", 0))
        u_in = float(f.get("u_in", 0))
        hot = float(f.get("hot_rows", 0))
        flat = float(f.get("plan_pad", 0) if (plan and not sub64) else f.get("flat_rows", 0))
        mean_r = float(f.get("mean_rows", rows))
        excess = max(0.0, rows - mean_r)
        is_low = bool(regime_max_load > 0.0 and e > 0.0 and (rows / e) <= regime_max_load)
        c_rows = mean_r if comm_mean_rows else rows
        xs.append((e, kx1, kx2, rows, r_in, u_in, hot, float(pt["us"]), flat, excess, mean_r, is_low, c_rows))
        present = phase_weight > 0.0 and any(key in pt for key in phase_keys)
        if present:
            missing = [key for key in phase_keys if key not in pt]
            if missing:
                raise ValueError(f"incomplete phase target; missing {missing}")
            try:
                target = tuple(float(pt[key]) for key in phase_keys)
            except (TypeError, ValueError) as exc:
                raise ValueError("phase targets must be numeric") from exc
            if any(not math.isfinite(value) or value < 0.0 for value in target):
                raise ValueError(f"invalid phase target {target}")
            phase_xs.append(target)
        else:
            phase_xs.append(None)
    phase_guided = phase_weight > 0.0 and any(target is not None for target in phase_xs)

    has_kx1 = any(x[1] > 0.0 for x in xs)
    has_kx2 = asym and any(x[2] > 0.0 for x in xs)
    has_u = any(x[5] > 0.0 for x in xs)
    has_dup = any(max(0.0, x[4] - x[5]) > 0.0 for x in xs)
    max_hot = max((x[6] for x in xs), default=0.0)
    conc_hi = max((x[6] / max(x[3], 1.0) for x in xs if x[3] >= 1024.0), default=0.0)
    conc_lo = min((x[6] / max(x[3], 1.0) for x in xs if x[3] >= 1024.0), default=1.0)
    has_hot = (not fit_span) and max_hot >= 2048.0 and (conc_hi - conc_lo) >= 0.25
    # Require genuine rank imbalance (>= 25% above mean at mean_rows >= 64), not 1-row rounding dust.
    imb_ratios = [x[9] / x[10] for x in xs if x[10] >= _ROOFLINE_IMBAL_MIN_MEAN_ROWS]
    has_imbal = bool(imb_ratios and max(imb_ratios) >= _ROOFLINE_IMBAL_MIN_RATIO)
    has_flat = fit_flat and any(x[8] > 0.0 for x in xs)
    has_comp_row = bool(fit_comp_row)
    has_span = bool(fit_span and any(x[6] > 0.0 and x[3] > 0.0 for x in xs))
    n_low = sum(1 for x in xs if x[11])
    n_hi = len(xs) - n_low
    has_regime = bool(regime_max_load > 0.0 and n_low >= 2 and n_hi >= 2)
    tx1_lo = float(tx1_min) if (has_kx1 and tx1_min > 0.0) else 0.0
    cr_lo = float(comp_row_min) if (has_comp_row and comp_row_min > 0.0) else 0.0

    # Parameter layout (len 15):
    # [0:t0, 1:tau, 2:tx1, 3:tx2, 4:gam, 5:psi, 6:dup, 7:inv_p, 8:hot, 9:imb,
    #  10:flat, 11:comp_row, 12:span, 13:t0_low, 14:tau_low]
    def pred_one(p, x):
        t0_e = p[13] if (has_regime and x[11]) else p[0]
        tau_e = p[14] if (has_regime and x[11]) else p[1]
        return t0_e + rank_cost_us(
            x[0], x[3], x[1], x[2], x[4], x[5], x[6],
            tau_us=tau_e, tau_extra_us=p[2], tau_extra2_us=p[3],
            gamma_us=p[4], psi_us=p[5], dup_us=p[6],
            overlap_inv_p=p[7], hot_us=p[8],
            flat_us=p[10], flat_val=x[8],
            imbal_us=p[9], excess_rows=x[9],
            comp_row_us=p[11], span_us=p[12], span_cap=span_cap,
            comm_rows=x[12],
        )

    use_huber = robust_delta > 0.0
    d_sq = robust_delta * robust_delta if use_huber else 1.0
    inv_d_sq = (1.0 / d_sq) if use_huber else 1.0
    # Pre-unpack per-point terms for fast inline loss evaluation (bit-identical to rank_cost_us).
    fast_xs = [
        (x[0], x[1], x[2], x[3], max(0.0, x[4] - x[5]), x[5], x[6],
         1.0 / max(x[7], 1e-6), x[7], x[8], x[9], x[11], x[12],
         ((x[6] if x[6] < span_cap else span_cap) * (x[6] / x[3])) if (x[6] > 0.0 and x[3] > 0.0) else 0.0)
        for x in xs
    ]
    _sqrt = math.sqrt

    def loss(p):
        t0, tau, tx1, tx2, gam, psi, dup, inv_p, hot_c, imb_c, fl_c, cr_c, sp_c, t0_l, tau_l = p
        p_add = inv_p >= 0.999
        p_max = inv_p <= 0.02
        c_cont = 0.0 if p_max else (1.0 if p_add else inv_p)
        s = 0.0
        for x_idx, (e, kx1, kx2, rows, dup_in, u_in, hot, inv_y, y, fl_v, exc, is_low, c_rows, sp_f) in enumerate(fast_xs):
            if has_regime and is_low:
                t0_e, tau_e = t0_l, tau_l
            else:
                t0_e, tau_e = t0, tau
            comp = tau_e * e + tx1 * kx1 + tx2 * kx2
            if fl_c != 0.0 and fl_v != 0.0:
                comp += fl_c * fl_v
            if cr_c != 0.0 and rows > 0.0:
                comp += cr_c * rows
            if sp_c > 0.0 and sp_f > 0.0:
                strag = sp_c * sp_f
                if strag > comp:
                    comp = strag
            comm = gam * c_rows + psi * u_in + dup * dup_in
            if imb_c != 0.0 and exc > 0.0:
                comm += imb_c * exc
            # Real-GPU three-segment timeline (max + c_cont*min), zero p-norm.
            hi = comp if comp >= comm else comm
            lo = comp if comp <= comm else comm
            c = hi + c_cont * lo
            if hot_c > 0.0 and hot > 0.0:
                c += hot_c * hot
            err = (t0_e + c - y) * inv_y
            if use_huber:
                s += 2.0 * d_sq * (_sqrt(1.0 + err * err * inv_d_sq) - 1.0)
            else:
                s += err * err
            target = phase_xs[x_idx] if phase_guided else None
            if target is not None:
                # The canonical formula has no independent route-plan coefficient: t0
                # is the route/entry prediction.  GEMM and combine use the existing
                # post-span comp and communication terms, respectively.
                phase_pred = (t0_e, comp, comm)
                for pred_phase, target_phase in zip(phase_pred, target):
                    phase_err = (pred_phase - target_phase) / max(target_phase, 1e-6)
                    if use_huber:
                        phase_loss = 2.0 * d_sq * (
                            _sqrt(1.0 + phase_err * phase_err * inv_d_sq) - 1.0)
                    else:
                        phase_loss = phase_err * phase_err
                    s += phase_weight * phase_loss
        return s

    min_y = min(x[7] for x in xs)
    max_e = max(1.0, max(x[0] for x in xs))
    max_rows_x = max(xs, key=lambda x: x[3])
    max_kx_x = max(xs, key=lambda x: x[1])
    gam_hi = max(1e-4, (max_rows_x[7] - min_y * 0.4) / max(1.0, max_rows_x[3]))
    if gam_max is not None:
        gam_hi = min(gam_hi, float(gam_max))
    tau0 = max(tx1_lo, (min_y * 0.5) / max_e)
    tx_hi = max(tx1_lo, 1e-3, (max_kx_x[7] - tau0 * max_kx_x[0] - min_y * 0.4) / max(1.0, max_kx_x[1]))

    active = [0, 1]
    if fixed_t0 is not None:
        active.remove(0)
    if fixed_tau is not None:
        active.remove(1)
    if has_kx1:
        active.append(2)
    if has_kx2:
        active.append(3)
    if fixed_comm is None:
        active.append(4)
        if has_u:
            active.append(5)
        if has_dup:
            active.append(6)
    active.append(7)
    if has_hot:
        active.append(8)
    if has_imbal:
        active.append(9)
    if has_flat:
        active.append(10)
    if has_comp_row:
        active.append(11)
    if has_span:
        active.append(12)
    if has_regime:
        active.extend([13, 14])
    if fixed_t0 is not None:
        active = [i for i in active if i not in (0, 13)]
    if fixed_tau is not None:
        active = [i for i in active if i not in (1, 14)]

    hot_init = min(0.005, gam_hi * 0.3) if has_hot else 0.0
    cr_init = min(0.05, gam_hi * 0.4) if has_comp_row else 0.0
    sp_init = min(5.0, max(0.5, tau0 * 0.25)) if has_span else 0.0

    def _mk_init(t0, tau, tx1, tx2, g, ps, dp, ip, ht, imb, fl, cr, sp):
        tx1_c = max(tx1_lo, min(tau, tx1)) if has_kx1 else 0.0
        tau_c = max(tx1_c, tau)
        return [t0, tau_c, tx1_c, tx2 if has_kx2 else 0.0, g, ps, dp, ip,
                ht if has_hot else 0.0, imb if has_imbal else 0.0, fl if has_flat else 0.0,
                max(cr_lo, cr) if has_comp_row else 0.0, sp if has_span else 0.0,
                t0 if has_regime else 0.0, tau_c if has_regime else 0.0]

    inits = []
    ip_grid = (1.0, 0.7, 0.45, max(inv_p_min, 0.25)) if inv_p_min >= 0.15 else (1.0, 0.6, 0.3, max(inv_p_min, 0.10))
    for inv_p0 in ip_grid:
        if fixed_comm is not None:
            g0, ps0, d0 = fixed_comm
            inits.append(_mk_init(min_y * 0.4, tau0, min(tau0, tx_hi), 0.3 * tau0,
                                  float(g0), float(ps0), float(d0), inv_p0, 0.0, 0.0, 0.0, cr_init, sp_init))
            if has_hot:
                inits.append(_mk_init(min_y * 0.4, tau0, min(tau0, tx_hi), 0.3 * tau0,
                                      float(g0), float(ps0), float(d0), inv_p0, hot_init, 0.0, 0.0, cr_init, sp_init))
        else:
            inits.append(_mk_init(min_y * 0.4, tau0, min(tau0, tx_hi), 0.3 * tau0,
                                  min(0.015, gam_hi * 0.3) if not has_comp_row else gam_hi * 0.3,
                                  0.0, 0.0, inv_p0, 0.0, 0.0, 0.0, cr_init, sp_init))
            inits.append(_mk_init(min_y * 0.4, tau0, 0.5 * tau0, 0.2 * tau0,
                                  gam_hi * 0.7, 0.0, 0.0, inv_p0, 0.0, 0.0, 0.0, cr_init * 0.25, sp_init))
            if has_hot:
                inits.append(_mk_init(min_y * 0.4, tau0, min(tau0, tx_hi), 0.3 * tau0,
                                      min(0.015, gam_hi * 0.3), 0.0, 0.0, inv_p0, hot_init, 0.0, 0.0, cr_init, sp_init))
            if has_comp_row:
                # Compute-dominant init (e.g. fixed-BM CDNA3 where per-rank rows dominate global comm)
                inits.append(_mk_init(min_y * 0.3, tau0, 0.5 * tau0, 0.1 * tau0,
                                      gam_hi * 0.05, 0.0, 0.0, inv_p0, 0.0, 0.0, 0.0, gam_hi * 0.6, sp_init))

    if fixed_t0 is not None or fixed_tau is not None:
        for ini in inits:
            if fixed_t0 is not None:
                ini[0] = float(fixed_t0)
                if has_regime:
                    ini[13] = float(fixed_t0)
            if fixed_tau is not None:
                ini[1] = float(fixed_tau)
                if has_regime:
                    ini[14] = float(fixed_tau)
                if has_kx1 and not sub64:
                    ini[2] = max(tx1_lo, min(ini[2], float(fixed_tau)))

    best_loss, best_p = 1e30, None
    enforce_tx1_le_tau = not sub64

    def _run_cd(p_init, fracs, max_iters):
        p = p_init[:]
        cur_loss = loss(p)
        for frac in fracs:
            for _ in range(max_iters):
                improved = False
                for idx in active:
                    floor_step = (1e-5 if idx in (4, 5, 6, 8, 9, 10, 11)
                                  else (0.02 if idx == 7 else (1e-2 if idx == 12 else 1e-3)))
                    delta = max(abs(p[idx]) * frac, floor_step)
                    for sgn in (-1.0, 1.0):
                        cand = p[:]
                        cand[idx] = max(0.0, cand[idx] + sgn * delta)
                        if idx == 2 and cand[2] < tx1_lo:
                            cand[2] = tx1_lo
                        if idx == 11 and cand[11] < cr_lo:
                            cand[11] = cr_lo
                        if idx == 4 and gam_max is not None:
                            cand[4] = min(float(gam_max), cand[4])
                        if idx == 7:
                            cand[7] = min(1.0, max(inv_p_min, cand[7]))
                        if enforce_tx1_le_tau and idx == 2 and cand[2] > cand[1]:
                            continue
                        if enforce_tx1_le_tau and idx == 1 and has_kx1 and cand[2] > cand[1]:
                            cand[2] = max(tx1_lo, cand[1])
                            if cand[1] < tx1_lo:
                                cand[1] = tx1_lo
                        l = loss(cand)
                        if l < cur_loss:
                            cur_loss = l
                            p = cand
                            improved = True
                if has_kx1 and fixed_comm is None:
                    d_tx = max(p[2] * frac, 0.02)
                    d_gam = d_tx / bm1
                    for sgn in (-1.0, 1.0):
                        cand = p[:]
                        cand[2] = cand[2] + sgn * d_tx
                        cand[4] = cand[4] - sgn * d_gam
                        if (cand[2] >= tx1_lo and (not enforce_tx1_le_tau or cand[2] <= cand[1])
                                and cand[4] >= 0.0 and (gam_max is None or cand[4] <= float(gam_max))):
                            l = loss(cand)
                            if l < cur_loss:
                                cur_loss = l
                                p = cand
                                improved = True
                if has_hot and fixed_comm is None:
                    d_hot = max(p[8] * frac, 1e-4)
                    for sgn in (-1.0, 1.0):
                        cand = p[:]
                        cand[8] = cand[8] + sgn * d_hot
                        cand[4] = cand[4] - sgn * d_hot
                        if cand[8] >= 0.0 and cand[4] >= 0.0 and (gam_max is None or cand[4] <= float(gam_max)):
                            l = loss(cand)
                            if l < cur_loss:
                                cur_loss = l
                                p = cand
                                improved = True
                if has_kx1 and has_flat:
                    d_tx = max(p[2] * frac, 0.02)
                    d_fl = d_tx / bm1
                    for sgn in (-1.0, 1.0):
                        cand = p[:]
                        cand[2] = cand[2] + sgn * d_tx
                        cand[10] = cand[10] - sgn * d_fl
                        if cand[2] >= tx1_lo and (not enforce_tx1_le_tau or cand[2] <= cand[1]) and cand[10] >= 0.0:
                            l = loss(cand)
                            if l < cur_loss:
                                cur_loss = l
                                p = cand
                                improved = True
                if has_comp_row and fixed_comm is None:
                    d_cr = max(max(p[11], p[4]) * frac, 1e-4)
                    for sgn in (-1.0, 1.0):
                        cand = p[:]
                        cand[11] = cand[11] + sgn * d_cr
                        cand[4] = cand[4] - sgn * d_cr
                        if cand[11] >= 0.0 and cand[4] >= 0.0 and (gam_max is None or cand[4] <= float(gam_max)):
                            l = loss(cand)
                            if l < cur_loss:
                                cur_loss = l
                                p = cand
                                improved = True
                if has_comp_row and has_kx1:
                    d_tx = max(p[2] * frac, 0.02)
                    d_cr = d_tx / bm1
                    for sgn in (-1.0, 1.0):
                        cand = p[:]
                        cand[2] = cand[2] + sgn * d_tx
                        cand[11] = cand[11] - sgn * d_cr
                        if cand[2] >= tx1_lo and (not enforce_tx1_le_tau or cand[2] <= cand[1]) and cand[11] >= 0.0:
                            l = loss(cand)
                            if l < cur_loss:
                                cur_loss = l
                                p = cand
                                improved = True
                if has_kx1 and has_kx2:
                    d_tx = max(max(p[2], p[3]) * frac, 0.02)
                    for sgn in (-1.0, 1.0):
                        cand = p[:]
                        cand[2] = cand[2] + sgn * d_tx
                        cand[3] = cand[3] - sgn * d_tx
                        if cand[2] >= tx1_lo and (not enforce_tx1_le_tau or cand[2] <= cand[1]) and cand[3] >= 0.0:
                            l = loss(cand)
                            if l < cur_loss:
                                cur_loss = l
                                p = cand
                                improved = True
                if not improved:
                    break
        return cur_loss, p

    # Polish every multi-start basin completely (inline loss makes full polish fast).
    for p0 in inits:
        cur_loss, p = _run_cd(p0, (0.35, 0.14, 0.05, 0.018, 0.005), 30)
        if cur_loss < best_loss:
            best_loss = cur_loss
            best_p = p

    # Only retain the 2-regime split if it actually reduces calibration error over single-regime.
    used_regime = has_regime
    if has_regime:
        p_single = best_p[:]
        p_single[13] = best_p[0]
        p_single[14] = best_p[1]
        if loss(p_single) <= best_loss * 1.01:
            used_regime = False
            best_p[13] = 0.0
            best_p[14] = 0.0

    names = ["t0", "tau", "tau_x1", "tau_x2", "gamma", "psi", "dup", "inv_p", "hot", "imbal"]
    if fit_flat:
        names.append("flat")
    dropped = [names[i] for i in range(len(names)) if i not in active]
    pred = [pred_one(best_p, x) for x in xs]
    rel = [(a - x[7]) / max(x[7], 1e-6) for a, x in zip(pred, xs)]
    out_tx1 = best_p[2] if has_kx1 else (min(best_p[1], float(tx1_min)) if tx1_min > 0.0 else 0.0)
    return dict(
        t0=best_p[0], tau=best_p[1], tau_x1=out_tx1, tau_x2=best_p[3],
        gamma=best_p[4], psi=best_p[5], dup=best_p[6], inv_p=best_p[7], hot=best_p[8],
        imbal=best_p[9], flat=best_p[10] if fit_flat else 0.0, plan=bool(plan),
        comp_row=best_p[11] if has_comp_row else 0.0,
        span=best_p[12] if has_span else 0.0,
        comm_mean_rows=bool(comm_mean_rows),
        adaptive_sub64=bool(sub64),
        regime_max_load=float(regime_max_load) if used_regime else 0.0,
        t0_low=best_p[13] if used_regime else 0.0,
        tau_low=best_p[14] if used_regime else 0.0,
        dropped=dropped,
        stats=dict(n=len(xs), rms_rel=math.sqrt(sum(r * r for r in rel) / len(rel)),
                   max_abs_rel=max(abs(r) for r in rel), form="roofline_pnorm"),
    )


def fit_roofline_group(variants: Sequence[Variant], meas: Sequence[Dict[str, Any]],
                       inv_p_min: float = 0.20,
                       flat_variants: Optional[Iterable[str]] = None,
                       family: str = "",
                       model_dims: Optional[Tuple[int, int, int, int]] = None) -> None:
    """Fit all variants jointly under the single p-norm roofline model.

    1. Derive a physical ``gamma`` upper cap (``1.35 * max``) from large-BM variants
       (``BM >= 192``) whose calibration points are predominantly single-tile.
    2. Pool median ``(gamma, psi, dup)`` across ``BM >= 128`` variants that share the
       same non-GEMM communication config and specify ``WEAVE_GEMM*`` explicitly,
       requiring at least 2 variants per pool (preventing singleton self-locking).
    3. Refit ``BM >= 64`` variants belonging to a multi-variant pool with fixed comm.
    4. Enforce physical tile-cost floor across ``BM >= 96`` fixed-BM variants when a
       ``BM == 64`` reference exists (preventing ``tau_extra_us -> 0`` collapse when
       large-BM calibration spillover points are sparse).
    5. Apply hardware-derived kernel physics:
       - Hopper/SM90 ``h_split``: 2-regime Swap-AB cutoff (``sm90_swap_ab_max_load``).
       - CDNA3/MI308X: 8-wave filter (``t_local >= 8``), robust Huber loss, per-rank
         ``comp_row_us``, Graham single-CU ``span_us``, and inner-64 + plan-tile split
         for adaptive variants.
    """
    flat_names = set(flat_variants or ())
    fam = str(family or "").strip().lower()
    if not fam and any(bool(getattr(v, "adaptive_plan", False)) for v in variants):
        fam = "cdna3"

    def comm_key(env: Dict[str, str]) -> Tuple[Tuple[str, str], ...]:
        return tuple(sorted((k, v) for k, v in env.items() if not k.startswith("WEAVE_GEMM")))

    def has_gemm_cfg(env: Dict[str, str]) -> bool:
        return any(k.startswith("WEAVE_GEMM") for k in env)

    # CDNA3 MI308X switches from 8-wave to 4-wave half-throughput mode for t_local < 8
    # (megamoe_amd_ep8.hip:1388); filter those low-occupancy points when fitting 8-wave kernels.
    use_meas = list(meas)
    if fam == "cdna3" and len(use_meas) >= 12:
        k_tok = int(model_dims[1]) if model_dims is not None else 0
        ep_guess = 8
        filtered = []
        for m in use_meas:
            if "S" in m and m["S"]:
                t_loc = int(m["S"]) // ep_guess
            elif k_tok > 0:
                t_loc = int(m["feat"].get("rows", 0)) // k_tok
            else:
                # Infer t_local >= 8 from rows >= 32 (smallest K on CDNA3 is 4)
                t_loc = int(m["feat"].get("rows", 0)) // 4
            if t_loc >= 8:
                filtered.append(m)
        if len(filtered) >= 8:
            use_meas = filtered

    def pts_for(name: str) -> List[Dict[str, Any]]:
        out = []
        for m in use_meas:
            if name not in m.get("us", {}):
                continue
            point = dict(feat=m["feat"], us=m["us"][name])
            phase = m.get("phases", {}).get(name)
            if phase is not None:
                keys = ("route_plan_us", "gemm1_us", "gemm2_us", "combine_us")
                missing = [key for key in keys if key not in phase]
                if missing:
                    raise ValueError(f"variant {name} has incomplete phase target; missing {missing}")
                point.update(route_us=float(phase["route_plan_us"]),
                             gemm_us=float(phase["gemm1_us"]) + float(phase["gemm2_us"]),
                             combine_us=float(phase["combine_us"]))
            out.append(point)
        return out

    if fam == "cdna3":
        cdna_ip_min = min(inv_p_min, 0.05)
        for v in variants:
            ap = bool(getattr(v, "adaptive_plan", False))
            coef = fit_variant_roofline(
                pts_for(v.name), v.block_m, v.bm2(),
                inv_p_min=cdna_ip_min,
                fit_flat=False,
                plan=ap,
                tile_workers=int(getattr(v, "tile_workers", 0) or 0),
                fit_comp_row=True,
                fit_span=True,
                comm_mean_rows=ap,
                adaptive_sub64=ap,
                robust_delta=0.05,
                # Floor the per-extra-tile compute cost: gamma*comm_rows is collinear
                # with comp_row*rows, so unconstrained non-negative LS collapses tx1->0
                # and the compute term degenerates to tau*experts (no tile/row dependence),
                # under-predicting fragmented/duplicated routing (spread +121us vs grid at
                # matched rows/experts).  A 0.5us/tile prior keeps the GEMM tile signal;
                # verified net-positive on hold9 rho_min across qwen3.8/35b/122b/397b.
                tx1_min=0.5,
            )
            apply_fit_roofline(v, coef)
        return

    def _regime_for(v: Variant) -> float:
        if float(getattr(v, "regime_max_load", 0.0) or 0.0) > 0.0:
            return float(v.regime_max_load)
        if not v.env and (fam == "hopper" or v.name == "h_split"):
            if model_dims is not None:
                return sm90_swap_ab_max_load(model_dims[2], model_dims[3])
            return 16.0
        return 0.0

    large_gams = []
    for v in variants:
        if int(v.block_m) >= _ROOFLINE_GAMMA_ANCHOR_BM and v.name not in flat_names:
            large_gams.append(fit_variant_roofline(pts_for(v.name), v.block_m, v.bm2(),
                                                   inv_p_min=inv_p_min)["gamma"])
    gam_cap = _ROOFLINE_GAMMA_CAP_SLACK * max(large_gams) if large_gams else None

    first: Dict[str, Dict[str, Any]] = {}
    by_ck: Dict[Tuple[Tuple[str, str], ...], List[Dict[str, Any]]] = {}
    for v in variants:
        coef = fit_variant_roofline(pts_for(v.name), v.block_m, v.bm2(),
                                    inv_p_min=inv_p_min, gam_max=gam_cap,
                                    fit_flat=v.name in flat_names,
                                    plan=bool(getattr(v, "adaptive_plan", False)),
                                    tile_workers=int(getattr(v, "tile_workers", 0) or 0),
                                    regime_max_load=_regime_for(v))
        first[v.name] = coef
        if int(v.block_m) >= _ROOFLINE_COMM_POOL_MIN_BM and has_gemm_cfg(v.env):
            by_ck.setdefault(comm_key(v.env), []).append(coef)

    shared_comm: Dict[Tuple[Tuple[str, str], ...], Tuple[float, float, float]] = {}
    for ck, lst in by_ck.items():
        if len(lst) < _ROOFLINE_COMM_POOL_MIN_COUNT:
            continue
        mid = len(lst) // 2
        shared_comm[ck] = (
            sorted(c["gamma"] for c in lst)[mid],
            sorted(c["psi"] for c in lst)[mid],
            sorted(c["dup"] for c in lst)[mid],
        )

    coefs: Dict[str, Dict[str, Any]] = {}
    for v in variants:
        ck = comm_key(v.env)
        if ck in shared_comm and int(v.block_m) >= _ROOFLINE_COMM_APPLY_MIN_BM and has_gemm_cfg(v.env):
            coef = fit_variant_roofline(pts_for(v.name), v.block_m, v.bm2(),
                                        inv_p_min=inv_p_min, fixed_comm=shared_comm[ck],
                                        fit_flat=v.name in flat_names,
                                        plan=bool(getattr(v, "adaptive_plan", False)),
                                        tile_workers=int(getattr(v, "tile_workers", 0) or 0),
                                        regime_max_load=_regime_for(v))
        else:
            coef = first[v.name]
        coefs[v.name] = coef

    # Physical tile-cost lower floor for BM >= 96 variants: an extra tile of a larger BM
    # cannot collapse to ~0 us just because spillover points above BM were sparse.
    bm64_tx1s = sorted(
        float(coefs[v.name]["tau_x1"]) for v in variants
        if int(v.block_m) == 64 and not getattr(v, "adaptive_plan", False)
        and has_gemm_cfg(v.env) and float(coefs[v.name]["tau_x1"]) > 1e-3
    )
    if bm64_tx1s and any(int(v.block_m) >= _ROOFLINE_TX1_FLOOR_MIN_BM for v in variants):
        tx1_floor = _ROOFLINE_TX1_FLOOR_SCALE * bm64_tx1s[len(bm64_tx1s) // 2]
        for v in variants:
            if (int(v.block_m) < _ROOFLINE_TX1_FLOOR_MIN_BM or getattr(v, "adaptive_plan", False)
                    or not has_gemm_cfg(v.env)):
                continue
            cur = coefs[v.name]
            if float(cur["tau_x1"]) >= tx1_floor:
                continue
            ck = comm_key(v.env)
            fc = (shared_comm[ck] if ck in shared_comm
                  else (float(cur["gamma"]), float(cur["psi"]), float(cur["dup"])))
            coefs[v.name] = fit_variant_roofline(
                pts_for(v.name), v.block_m, v.bm2(),
                inv_p_min=inv_p_min, fixed_comm=fc,
                fit_flat=v.name in flat_names,
                plan=bool(getattr(v, "adaptive_plan", False)),
                tile_workers=int(getattr(v, "tile_workers", 0) or 0),
                tx1_min=tx1_floor,
                regime_max_load=_regime_for(v),
            )

    for v in variants:
        apply_fit_roofline(v, coefs[v.name])


def calibrate_switch_margins(variants: Sequence[Variant], meas: Sequence[Dict[str, Any]],
                             default_name: Optional[str] = None, z: float = 1.0) -> Dict[str, float]:
    """Per-variant switching margin from calibration points only.

    Computes the RMS of ``((pred_v - pred_default) - (meas_v - meas_default)) / meas_default``
    over calibration points and stores ``z * rms`` on ``v.switch_margin``.
    """
    if default_name is None:
        default_name = next((v.name for v in variants if not v.env), None)
    if default_name is None:
        return {}
    dv = next(v for v in variants if v.name == default_name)
    out: Dict[str, float] = {}
    for v in variants:
        if v.name == default_name:
            continue
        errs = []
        for m in meas:
            us = m.get("us", {})
            if v.name not in us or default_name not in us:
                continue
            f = m["feat"]
            pv = predict_features(v, [f]).us
            pd = predict_features(dv, [f]).us
            errs.append(((pv - pd) - (us[v.name] - us[default_name])) / max(us[default_name], 1e-6))
        out[v.name] = round(z * math.sqrt(sum(e * e for e in errs) / len(errs)), 6) if errs else 0.0
        v.switch_margin = out[v.name]
    return out


def apply_fit_roofline(v: Variant, coef: Dict[str, Any]) -> Variant:
    v.t0_us = round(coef["t0"], 3)
    v.tau_us = round(coef["tau"], 5)
    v.tau_extra_us = round(coef["tau_x1"], 5)
    sub64 = bool(coef.get("adaptive_sub64", False))
    v.tau_extra2_us = round(coef["tau_x2"], 5) if (v.bm2() != int(v.block_m) or sub64) else None
    v.gamma_us = round(coef["gamma"], 6)
    v.psi_us = round(coef.get("psi", 0.0), 7)
    v.dup_us = round(coef.get("dup", 0.0), 7)
    v.imbal_us = round(coef.get("imbal", 0.0), 7)
    v.overlap_inv_p = round(coef.get("inv_p", 1.0), 4)
    v.hot_us = round(coef.get("hot", 0.0), 7)
    v.flat_us = round(coef.get("flat", 0.0), 7)
    v.adaptive_plan = bool(coef.get("plan", False))
    v.comp_row_us = round(coef.get("comp_row", 0.0), 7)
    v.span_us = round(coef.get("span", 0.0), 5)
    v.comm_mean_rows = bool(coef.get("comm_mean_rows", False))
    v.regime_max_load = round(float(coef.get("regime_max_load", 0.0) or 0.0), 3)
    v.t0_low_us = round(coef.get("t0_low", 0.0), 3) if v.regime_max_load > 0.0 else 0.0
    v.tau_low_us = round(coef.get("tau_low", 0.0), 5) if v.regime_max_load > 0.0 else 0.0
    v.fit = dict(coef["stats"], dropped=coef.get("dropped", []))
    return v


# =============================================================================
# Profile files
# =============================================================================

def default_cache_root() -> Path:
    """Default Weave cache root (``~/.cache/weave_moe``); never reads ``os.environ``."""
    return Path.home() / ".cache" / "weave_moe"


def default_dir(override_dir: Optional[str] = None) -> Path:
    """Profile directory.  Callers pass the startup snapshot; nothing here reads the env."""
    return Path(override_dir).expanduser() if override_dir else default_cache_root() / "costmodel"


def bundled_dir() -> Path:
    """Package-bundled calibration profile directory (shipped with the wheel/package)."""
    return Path(__file__).resolve().parent / "profiles"


def search_dirs(override_dir: Optional[str] = None) -> List[Path]:
    """Ordered profile search directories: user dir(s) first, then package-bundled profiles.

    When ``override_dir`` is explicitly provided, only ``override_dir`` and the
    package-bundled directory are searched (legacy home directories are skipped
    for isolation).  Never reads ``os.environ``.
    """
    raw: List[Path] = [default_dir(override_dir)]
    if override_dir is None:
        raw.append(Path.home() / ".weave_moe" / "costmodel")
        raw.append(Path.home() / ".deep_gemm" / "weave_costmodel")
    raw.append(bundled_dir())
    out: List[Path] = []
    seen: set = set()
    for d in raw:
        key = str(d)
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def model_key(e: int, k: int, h: int, i: int, shared: int, mma: str) -> str:
    return f"E{int(e)}_K{int(k)}_H{int(h)}_I{int(i)}_S{int(shared)}_{mma}"


def op_profile_path(hw_id: str, e: int, k: int, h: int, i: int, shared: int, mma: str,
                    *, override_file: Optional[str] = None,
                    override_dir: Optional[str] = None) -> Path:
    if override_file:
        return Path(override_file).expanduser()
    return default_dir(override_dir) / f"op__{hw_id}__{model_key(e, k, h, i, shared, mma)}.json"


def resolve_op_profile_path(hw_id: str, e: int, k: int, h: int, i: int, shared: int, mma: str,
                            *, override_file: Optional[str] = None,
                            override_dir: Optional[str] = None) -> Path:
    """Resolve an OpProfile: explicit file -> user directory -> package-bundled profiles."""
    if override_file:
        return Path(override_file).expanduser()
    fname = f"op__{hw_id}__{model_key(e, k, h, i, shared, mma)}.json"
    dirs = search_dirs(override_dir)
    for d in dirs:
        cand = d / fname
        if cand.is_file():
            return cand
    return dirs[0] / fname


def find_op_profile_path(hw_id: str, e: int, k: int, h: int, i: int, shared: int, mma: str,
                         *, override_file: Optional[str] = None,
                         override_dir: Optional[str] = None) -> Optional[Path]:
    """Return the first existing OpProfile path across ``search_dirs``, or ``None``."""
    p = resolve_op_profile_path(hw_id, e, k, h, i, shared, mma,
                                override_file=override_file, override_dir=override_dir)
    return p if p.is_file() else None


def hw_profile_path(hw_id: str, *, override_dir: Optional[str] = None) -> Path:
    return default_dir(override_dir) / f"hw__{hw_id}.json"


def resolve_hw_profile_path(hw_id: str, *, override_dir: Optional[str] = None) -> Path:
    """Resolve an HwProfile: user directory -> package-bundled profiles."""
    fname = f"hw__{hw_id}.json"
    dirs = search_dirs(override_dir)
    for d in dirs:
        cand = d / fname
        if cand.is_file():
            return cand
    return dirs[0] / fname


def find_hw_profile(hw_id: str, *, override_dir: Optional[str] = None) -> Optional[HwProfile]:
    """Load the first matching ``HwProfile`` across ``search_dirs``, or ``None``."""
    p = resolve_hw_profile_path(hw_id, override_dir=override_dir)
    return load_hw_profile(p) if p.is_file() else None


def balanced_expected_features(ep: int, e: int, k: int, s_global: int,
                               block_ms: Sequence[int]) -> List[Dict[str, Any]]:
    """Analytic balanced-routing per-rank features for offline preview (``weave-moe select``)."""
    ep = max(1, int(ep))
    epr = max(1, int(e) // ep)
    rows = max(1, (int(s_global) * int(k) + ep - 1) // ep)
    active = min(epr, rows)
    base, rem = divmod(rows, active)
    hist = [base + (1 if idx < rem else 0) for idx in range(active)] + [0] * (epr - active)
    r_in = int(round(rows * (ep - 1) / float(ep))) if ep > 1 else 0
    u_in = min(r_in, max(1, int(s_global) // ep)) if ep > 1 else 0
    feat = features_from_hists([hist], block_ms)[0]
    feat["r_in"] = r_in
    feat["u_in"] = u_in
    return [dict(feat, k_tiles=dict(feat["k_tiles"])) for _ in range(ep)]


def missing_profile_warning(hw_id: str, e: int, k: int, h: int, i: int, shared: int,
                            mma: str, ep: int, expected_path: Path,
                            kernel_base: str = "") -> str:
    """Actionable startup warning when neither user nor bundled calibration profiles match.

    The fallback named here must be the one the resolver actually takes: a platform
    hardware-model document for this (hw_id, precision, kernel_base) selects without a
    per-model calibration, so claiming "compiled defaults" while that document is bundled
    would send the user to calibrate a model the machine already serves.
    """
    mk = model_key(e, k, h, i, shared, mma)
    pkg_dir = bundled_dir()
    bundled_hws = sorted({
        p.name.split("__", 2)[1]
        for p in (pkg_dir.glob("op__*.json") if pkg_dir.is_dir() else ())
        if p.name.count("__") >= 2
    })
    avail = f" Bundled hardware/EP sets: {', '.join(bundled_hws)}." if bundled_hws else ""
    kb = str(kernel_base or "").strip().lower()
    hw_docs = sorted(p.name for p in (pkg_dir.glob(f"hwmodel__{hw_id}__{mma}*.json")
                                      if pkg_dir.is_dir() else ()))
    if kb:
        hw_docs = [n for n in hw_docs
                   if n in (f"hwmodel__{hw_id}__{mma}.json",
                            f"hwmodel__{hw_id}__{mma}__{kb}.json")]
    if hw_docs:
        fallback = (f"falling back to the bundled hardware-model document {hw_docs[0]}"
                    f" (plus any measured table for this shape)")
        bundled_hw_hws = sorted({n.split("__", 2)[1] for n in hw_docs})
        avail += f" Hardware-model documents cover: {', '.join(bundled_hw_hws)}."
    else:
        fallback = "falling back to compiled defaults"
    return (
        f"Weave cost-model profile not found for hw_id={hw_id}, model={mk}, ep={ep} "
        f"(checked {expected_path} and bundled {pkg_dir}); {fallback}.{avail} "
        f"To calibrate: weave-moe calibrate --num-experts {e} --top-k {k} "
        f"--hidden-size {h} --intermediate-size {i} --ep {ep} --precision {mma} "
        f"(or python -m weave_moe.mega.costmodel_calibrate --model E{e}_K{k}_H{h}_I{i} "
        f"--num-processes {ep} --mma-type {mma})"
    )


def kernel_base_mismatch_warning(path: os.PathLike, model: Dict[str, Any], actual: str) -> str:
    return (
        f"Weave cost-model profile {path} was measured on kernel_base={profile_kernel_base(model)}, "
        f"but this buffer launches on {actual}; using compiled defaults. Re-calibrate with "
        f"WEAVE_KERNEL_BASE={actual} (python -m weave_moe.mega.costmodel_calibrate)."
    )


def save_json(doc: Dict[str, Any], path: os.PathLike) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return p


def load_op_profile(path: os.PathLike) -> OpProfile:
    return OpProfile.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def load_hw_profile(path: os.PathLike) -> HwProfile:
    return HwProfile.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
