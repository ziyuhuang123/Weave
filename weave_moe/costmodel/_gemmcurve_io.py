"""Scheme B GEMM curve I/O, config keys, wave quantization and Route A fallback."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

if TYPE_CHECKING:
    from .gemmcurve import GemmCurve

SCHEMA = "weave_gemm_probe/v1"
PROFILE_DIR = Path(__file__).resolve().parent / "profiles"

# v2 inference kernel geometry (csrc/apis/sm100_fp8_fp4_mega_moe.cpp): BLOCK_N is 128 columns per SM
# and cluster_size is 2, so one scheduler task covers CLUSTER_N columns on one 2SM cluster.
BLOCK_N = 128
CLUSTER_SIZE = 2
CLUSTER_N = BLOCK_N * CLUSTER_SIZE
# 2SM UMMA instruction M atom: 128 rows per SM.  A tile shorter than the atom still issues
# the full atom, which is the first-principles reason narrow tiles waste tensor-core time.
UMMA_M_PER_SM = 128
# Dependent HBM load latency used by Little's Law (ns).  One hardware constant, not a fit.
L_HBM_NS = 600.0


_EP_SUFFIX_RE = re.compile(r"_ep\d+$")

def curve_path(hw_id: str, H: int, I: int, precision: str,
               directory: Optional[Path] = None) -> Path:
    d = Path(directory) if directory is not None else PROFILE_DIR
    exact = d / f"gemm__{hw_id}__{int(H)}_{int(I)}_{precision}.json"
    if exact.is_file():
        return exact
    # Single-card zero-communication GEMM curves are physically EP-independent:
    # fall back to an EP-agnostic or sibling-EP probe on the same silicon.
    base = _EP_SUFFIX_RE.sub("", str(hw_id))
    if base != hw_id:
        ep_free = d / f"gemm__{base}__{int(H)}_{int(I)}_{precision}.json"
        if ep_free.is_file():
            return ep_free
        hits = sorted(d.glob(f"gemm__{base}_ep*__{int(H)}_{int(I)}_{precision}.json"))
        if hits:
            return hits[0]
    return exact


def curve_doc(hw_id: str, H: int, I: int, precision: str,
              directory: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """The measured curve document ``GemmCurve.load`` would read, or ``None`` for Route A.

    Used by the cross-rank plan digest: the curve content is part of the plan identity.
    """
    p = curve_path(hw_id, H, I, precision, directory)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def cfg_key(cfg: Dict[str, Any]) -> str:
    """Canonical identity of a GEMM config: the six quantities the kernel is compiled for."""
    return ":".join(str(int(cfg[k])) for k in
                    ("BM", "BN", "BK", "MAIN_STAGES", "EPI_M", "EPI_STAGES"))


def cfg_key_partial(cfg: Dict[str, Any]) -> str:
    """Identity without MAIN_STAGES, for a caller that does not know the host's ring depth.

    The public WEAVE_GEMM1_CONFIG grammar pins BM / STORE_BM / BK / STAGES / EPI; a variant
    that leaves STAGES at 0 gets whatever depth the host's SMEM budget allows, which is not
    knowable without the compiled launch plan.  Matching on the five pinned fields still
    identifies the kernel body uniquely inside one probe file, because the probe sweeps one
    config per body.  A variant that *does* pin STAGES uses the exact six-field key.
    """
    return ":".join(str(int(cfg[k])) for k in ("BM", "BN", "BK", "EPI_M", "EPI_STAGES"))


def cfg_key_full(cfg: Dict[str, Any]) -> str:
    """Full identity including GEMM2's EPI_M2 store height (bm240asym vs bm240s24).

    ``WEAVE_GEMM2_CONFIG`` can pin a different STORE_BM than GEMM1 (bm240asym is
    240:24:128 / 240:8:128 while bm240s24 is 240:24:128 / 240:24:128).  The seven-field
    key keeps those two measured bodies distinct; callers without EPI_M2 fall back to the
    legacy six-field identity.
    """
    if "EPI_M2" not in cfg:
        return cfg_key(cfg)
    return ":".join(str(int(cfg[k])) for k in
                    ("BM", "BN", "BK", "MAIN_STAGES", "EPI_M", "EPI_M2", "EPI_STAGES"))


def cfg_key_partial_full(cfg: Dict[str, Any]) -> str:
    if "EPI_M2" not in cfg:
        return cfg_key_partial(cfg)
    return ":".join(str(int(cfg[k])) for k in
                    ("BM", "BN", "BK", "EPI_M", "EPI_M2", "EPI_STAGES"))


def task_counts(H: int, I: int) -> Tuple[int, int]:
    """(N1, N2): scheduler tasks per BM-row pool block for GEMM1 (N=2I) and GEMM2 (N=H)."""
    return ((2 * int(I) + CLUSTER_N - 1) // CLUSTER_N,
            (int(H) + CLUSTER_N - 1) // CLUSTER_N)


def wave_penalty(j: float, clusters: int, alpha_wave: float) -> Tuple[float, float]:
    """Explicit SM/Cluster wave quantization (GOAL_SCHB Stage 1.2).

    ``J`` parallel blocks on ``C`` resident clusters run ``ceil(J/C)`` waves, so the
    occupancy ratio is ``Q_wave = C*ceil(J/C)/J >= 1`` and the tail-wave penalty is
    ``f_wave = 1 + alpha_wave*(Q_wave - 1)``.  At ``alpha_wave = 1`` the product
    ``(J/C)*f_wave`` is exactly ``ceil(J/C)``; smaller alpha softens the tail towards the
    fluid limit.  Returns ``(Q_wave, f_wave)``.
    """
    if j <= 0.0 or clusters <= 0:
        return 1.0, 1.0
    waves = math.ceil(j / clusters)
    q = clusters * waves / j
    return q, 1.0 + alpha_wave * (q - 1.0)


def route_a_tau_us(H: int, I: int, cfg: Dict[str, Any], num_sms: int,
                   p_peak_tflops: float, b_mem_gbps: float, b_epi_gbps: float,
                   b_w: float, b_a: float, b_o: float,
                   l_hbm_ns: float = L_HBM_NS) -> Dict[str, float]:
    """Route A: one P_peak + measured B_mem + Little's Law + EPI_STAGES. No fitted table.

    A scheduler task pair (one L1 task of K=H and one L2 task of K=I, each BM x CLUSTER_N)
    costs ``max(tensor-core time, memory time)``:

    * tensor-core: ``F_task / (P_cluster * util)``, where ``util = BM / (ceil(BM/atom)*atom)``
      is the fill fraction along the tile-height axis. With SwapAB, the two-SM
      instruction holds M at 256 and maps BLOCK_M to N in multiples of 16.
    * memory: Little's Law caps the achievable streaming bandwidth at
      ``num_sms * MAIN_STAGES * S_stage / L_HBM`` bytes in flight over the HBM latency;
      ``B_eff = min(B_mem, that)``.  Deeper stage rings (larger MAIN_STAGES / BK) buy more
      outstanding bytes, which is why BK=256 helps small tiles.
    * EPI_STAGES=1 cannot double-buffer the TMEM drain, so the epilogue is serialized onto
      the mainloop instead of hidden behind it.
    """
    bm = max(1, int(cfg["BM"]))
    bk = max(1, int(cfg["BK"]))
    stages = max(1, int(cfg["MAIN_STAGES"]))
    epi_stages = max(1, int(cfg.get("EPI_STAGES", 2)))
    atom = 16 if cfg.get("UMMA_N_GRANULARITY") == 16 else UMMA_M_PER_SM * CLUSTER_SIZE
    util = bm / (math.ceil(bm / atom) * atom)
    clusters = max(1, num_sms // CLUSTER_SIZE)
    p_cluster = p_peak_tflops * 1e12 * CLUSTER_SIZE / max(1, num_sms)
    # One individual scheduler task in J = K*(n1+n2): weighted mean K-dim across n1 L1 tasks
    # (K=H) and n2 L2 tasks (K=I), matching gemm_probe's per-wave tau_task_us definition.
    n1, n2 = task_counts(H, I)
    k_avg = (n1 * float(int(H)) + n2 * float(int(I))) / max(1, n1 + n2)
    f_task = bm * CLUSTER_N * 2.0 * k_avg
    t_tc = f_task / max(1e-9, p_cluster * util) * 1e6
    s_stage = CLUSTER_N * bk * b_w + bm * bk * b_a
    b_little = num_sms * stages * s_stage / (l_hbm_ns * 1e-9) / 1e9
    b_eff = min(b_mem_gbps, b_little) if b_little > 0 else b_mem_gbps
    bytes_task = CLUSTER_N * k_avg * b_w + bm * k_avg * b_a
    t_mem = bytes_task / max(1e-9, b_eff * 1e9) * 1e6
    tau = max(t_tc, t_mem)
    epi_serial = 0.0
    if epi_stages == 1:
        epi_serial = bm * CLUSTER_N * b_o / max(1e-9, b_epi_gbps * 1e9) * 1e6
        tau += epi_serial
    return dict(tau_us=tau, t_tc_us=t_tc, t_mem_us=t_mem, util=util,
                b_eff_gbps=b_eff, epi_serial_us=epi_serial, clusters=clusters)


@dataclass
class TauEntry:
    tau_us: float
    source: str
    cfg: Dict[str, Any] = field(default_factory=dict)
    detail: Dict[str, Any] = field(default_factory=dict)


def route_a_curve(hw_id: str, H: int, I: int, precision: str, num_sms: int,
                  l2_bytes: int) -> GemmCurve:
    """An empty curve: every config resolves through Route A.

    Used for a ``(H, I)`` with no probe file, and by the strict-LOMO evaluation to prove the
    fallback really is first-principles (no measured point of the held-out shape is read).
    """
    from .gemmcurve import GemmCurve
    return GemmCurve(dict(schema=SCHEMA, hw_id=hw_id, H=int(H), I=int(I),
                          precision=precision, num_sms=int(num_sms),
                          clusters=int(num_sms) // CLUSTER_SIZE, l2_bytes=int(l2_bytes),
                          curves={}))
