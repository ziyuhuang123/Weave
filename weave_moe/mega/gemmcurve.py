"""Scheme B GEMM time curve + Route A first-principles fallback (GOAL_SCHB Stage 1).

Two -- and only two -- sources for the per-task-wave GEMM time ``tau`` of a config:

* **Scheme B** (``source="scheme_b_measured"``): the elapsed GPU microseconds measured by
  ``tools/gemm_probe.py`` on this platform for this ``(H, I, precision)`` and this exact
  ``cfg = (BM, BN, BK, MAIN_STAGES, EPI_M, EPI_STAGES)``, shipped as
  ``profiles/gemm__<hw_id>__<H>_<I>_<precision>.json``.  The probe runs the *shipped* kernel
  bodies on one card with EP=1 (zero remote communication) and an exact uniform per-expert
  row count, so the microarchitecture the supervisor listed -- BM=256 with EPI_STAGES=1 vs
  BM=240 with EPI_STAGES=2, 240:40 vs 240:24 SMEM/stage trade, BK=256, Swap-AB -- is inside
  the number rather than modelled by a fitted per-config throughput.

* **Route A** (``source="route_a_first_principles"``): for a ``(H, I)`` this platform has
  never probed, ONE hardware peak ``P_peak`` + the measured ``B_mem`` + Little's Law on the
  mainloop stage ring + the UMMA M-atom utilization + the EPI_STAGES serialization.  No
  per-config dictionary, no per-model fit, no ``P_tc[key]``.

There is deliberately no third source.  In particular there is no per-``BLOCK_M``
``P_tc`` table anywhere in this module or in ``hwmodel``: the tile-height dependence of the
real kernel is either measured (Scheme B) or derived from the UMMA atom height and the
stage-ring depth (Route A).
"""
from __future__ import annotations

import json
import math
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCHEMA = "weave_gemm_probe/v1"
PROFILE_DIR = Path(__file__).resolve().parent / "profiles"

# v2 inference kernel geometry (csrc/apis/mega_moe_v2.cpp): BLOCK_N is 128 columns per SM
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
        return json.loads(p.read_text(encoding="utf-8"))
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
      is the UMMA M-atom fill fraction -- the *hardware* reason a 16-row tile cannot reach
      the peak a 240-row tile reaches, with no per-BM coefficient.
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
    atom = UMMA_M_PER_SM * CLUSTER_SIZE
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


class GemmCurve:
    """The measured Scheme B curve of one ``(hw_id, H, I, precision)``.

    Lookup is by the *compiled* config identity, so two variants that differ only in a
    temporal/spatial knob share one entry, and two variants whose GEMM tuples differ get
    their own measured numbers.  A config the probe did not cover falls back to Route A
    with the same single ``P_peak`` -- never to a per-config fitted throughput.
    """

    def __init__(self, doc: Dict[str, Any]):
        if doc.get("schema") != SCHEMA:
            raise ValueError(f"not a {SCHEMA} document")
        self.doc = doc
        self.hw_id = str(doc["hw_id"])
        self.H, self.I = int(doc["H"]), int(doc["I"])
        self.precision = str(doc["precision"])
        self.num_sms = int(doc["num_sms"])
        self.clusters = int(doc.get("clusters") or self.num_sms // CLUSTER_SIZE)
        self.n1, self.n2 = task_counts(self.H, self.I)
        self.by_cfg: Dict[str, Dict[str, Any]] = {}
        self.by_partial: Dict[str, Dict[str, Any]] = {}
        self.by_cfg_full: Dict[str, Dict[str, Any]] = {}
        self.by_partial_full: Dict[str, Dict[str, Any]] = {}
        self.by_name: Dict[str, Dict[str, Any]] = {}
        for name, c in (doc.get("curves") or {}).items():
            self.by_name[name] = c
            # Shape-adaptive compiled_default switches BM across n_act/m points and must
            # never shadow fixed-BM configs (e.g. bm16) in by_cfg / by_partial.
            if c.get("shape_adaptive_bm") or name == "compiled_default":
                continue
            cfg = dict(c.get("cfg") or {})
            if not cfg:
                continue
            self.by_cfg.setdefault(cfg_key(cfg), c)
            self.by_partial.setdefault(cfg_key_partial(cfg), c)
            if "EPI_M2" in cfg:
                self.by_cfg_full[cfg_key_full(cfg)] = c
                self.by_partial_full.setdefault(cfg_key_partial_full(cfg), c)

    def _lookup(self, cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Resolve a compiled GEMM config, preferring the EPI_M2-qualified identity."""
        if "EPI_M2" in cfg:
            c = self.by_cfg_full.get(cfg_key_full(cfg))
            if c is None and int(cfg.get("MAIN_STAGES", 0) or 0) == 0:
                c = self.by_partial_full.get(cfg_key_partial_full(cfg))
            if c is not None:
                return c
        c = self.by_cfg.get(cfg_key(cfg))
        if c is None and int(cfg.get("MAIN_STAGES", 0) or 0) == 0:
            c = self.by_partial.get(cfg_key_partial(cfg))
        return c

    @staticmethod
    def load(hw_id: str, H: int, I: int, precision: str,
             directory: Optional[Path] = None) -> Optional["GemmCurve"]:
        p = curve_path(hw_id, H, I, precision, directory)
        if not p.is_file():
            return None
        try:
            return GemmCurve(json.loads(p.read_text()))
        except (ValueError, KeyError, json.JSONDecodeError):
            return None

    @staticmethod
    def _lut_from_points(pts: Sequence[Dict[str, Any]], bm: int) -> Optional[List[float]]:
        """Unbiased, spike-immune 256-entry per-m tau(m) LUT directly from raw probe points.

        At each fixed m, the Theil-Sen median pairwise slope (us_j - us_i) / (waves_j - waves_i)
        over distinct wave counts (dw >= 4) cancels the shared launch floor t0_probe without
        per-config OLS intercept drift (which previously biased bk256 vs bm16 by ~30 us).
        In the single-tile region 1 <= m <= bm (identical weight bytes, strictly increasing
        active rows), Pool-Adjacent-Violators isotonicity enforces physical monotonicity.
        """
        by_m: Dict[int, List[Tuple[float, float]]] = {}
        for p in pts:
            w = float(p.get("waves", 0.0) or 0.0)
            u = float(p.get("us", 0.0) or 0.0)
            if w > 0.0 and u > 0.0:
                by_m.setdefault(int(p["m"]), []).append((w, u))
        if not by_m:
            return None
        t0s: List[float] = []
        slopes: Dict[int, float] = {}
        for m, wu in sorted(by_m.items()):
            by_w: Dict[float, List[float]] = {}
            for w, u in wu:
                by_w.setdefault(w, []).append(u)
            wus = sorted((w, statistics.median(us)) for w, us in by_w.items())
            pair_s = [
                (wus[j][1] - wus[i][1]) / (wus[j][0] - wus[i][0])
                for i in range(len(wus)) for j in range(i + 1, len(wus))
                if (wus[j][0] - wus[i][0]) >= 4.0 and wus[j][1] > wus[i][1]
            ]
            if pair_s:
                sl = statistics.median(pair_s)
                slopes[m] = sl
                t0s.append(statistics.median([u - sl * w for w, u in wus]))
        t0_common = max(15.0, min(65.0, statistics.median(t0s) if t0s else 40.0))
        for m, wu in sorted(by_m.items()):
            if m not in slopes:
                vals = [(u - t0_common) / w for w, u in wu if u > t0_common]
                if vals:
                    slopes[m] = statistics.median(vals)
        if not slopes:
            return None
        sm_ms = sorted(m for m in slopes if m <= bm)
        if len(sm_ms) >= 2:
            blocks = [[slopes[m], 1] for m in sm_ms]
            i = 0
            while i < len(blocks) - 1:
                if blocks[i][0] > blocks[i + 1][0]:
                    tw = blocks[i][1] + blocks[i + 1][1]
                    avg = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / tw
                    blocks[i] = [avg, tw]
                    blocks.pop(i + 1)
                    if i > 0:
                        i -= 1
                else:
                    i += 1
            idx = 0
            for val, cnt in blocks:
                for _ in range(cnt):
                    slopes[sm_ms[idx]] = val
                    idx += 1
        ms = sorted(slopes)
        vals = [slopes[m] for m in ms]
        lut: List[float] = []
        for m in range(1, 257):
            if m <= ms[0]:
                lut.append(vals[0])
            elif m >= ms[-1]:
                lut.append(vals[-1])
            else:
                hi = next(i for i, x in enumerate(ms) if x >= m)
                lo = hi - 1
                span = ms[hi] - ms[lo]
                w = (m - ms[lo]) / span if span > 0 else 0.0
                lut.append(vals[lo] + w * (vals[hi] - vals[lo]))
        return lut

    def tau_lut(self, cfg: Dict[str, Any], **kw) -> Optional[List[float]]:
        """Measured per-task-wave time indexed by per-expert valid rows, m = 1..256.

        Scheme B's ``t_tile^meas(m; cfg)``: prefers the unbiased Theil-Sen + monotone LUT
        extracted from the probe's raw ``(n_act, m, waves, us)`` points when present, and
        falls back to ``tau_by_m`` for synthetic documents without raw points.  Returns None
        when this config has no measured curve (the caller then uses Route A).
        """
        c = self._lookup(cfg)
        if c is None:
            return None
        bm = int(cfg["BM"])
        pts = c.get("points")
        if pts:
            lut = self._lut_from_points(pts, bm)
            if lut is not None:
                return lut
        by_m = c.get("tau_by_m") or {}
        if not by_m:
            return None
        tau_full = float(c.get("tau_task_us") or 0.0)
        ms = sorted(int(k) for k in by_m)
        vals = [float(by_m[str(m)]) for m in ms]
        lut = []
        for m in range(1, 257):
            if m > bm and tau_full > 0.0:
                lut.append(tau_full)
                continue
            if m <= ms[0]:
                lut.append(vals[0])
            elif m >= ms[-1]:
                lut.append(vals[-1])
            else:
                hi = next(i for i, x in enumerate(ms) if x >= m)
                lo = hi - 1
                span = ms[hi] - ms[lo]
                w = (m - ms[lo]) / span if span > 0 else 0.0
                lut.append(vals[lo] + w * (vals[hi] - vals[lo]))
        return lut

    def fixed_bm_tau_lut(self, bm: int) -> Optional[List[float]]:
        """Measured 256-entry LUT of the matching fixed-BM default body (BK=128, EPI_STAGES=2)."""
        for name, c in self.by_name.items():
            if c.get("shape_adaptive_bm") or name == "compiled_default":
                continue
            cc = c.get("cfg") or {}
            if (int(cc.get("BM", -1)) == int(bm)
                    and int(cc.get("BK", 128)) == 128
                    and int(cc.get("EPI_STAGES", 2)) == 2):
                lut = self.tau_lut(cc)
                if lut is not None:
                    return lut
        return None

    @staticmethod
    def _single_tile_from_points(pts: Sequence[Dict[str, Any]], bm: int,
                                 fallback_tau: float = 0.0) -> Optional[Dict[str, float]]:
        """Extract single-tile warm/remainder/cold parameters (1 <= r <= BM) from raw probe points.

        - ``i_hot``: warm full-tile slope (us/wave) from exact multiples ``m = j * bm`` at
          identical ``n_act`` (canceling launch floor and first-tile cold pass).
        - ``i_min``: minimum valid-row (r = 1) hot tile time from measured single-tile probes
          at ``m = 1`` (or ``m = 4``) vs ``m = bm`` across ``n_act`` (canceling cold pass).
        - ``d_cold``: first-tile cold HBM excess above ``i_hot`` (us/wave).
        """
        tmp: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
        for p in pts:
            w = float(p.get("waves", 0.0) or 0.0)
            u = float(p.get("us", 0.0) or 0.0)
            if w > 0.0 and u > 0.0:
                tmp.setdefault((int(p["m"]), int(p.get("n_act", 1))), []).append((w, u))
        if not tmp:
            return None
        by_mn = {k: (statistics.median(x[0] for x in v), statistics.median(x[1] for x in v))
                 for k, v in tmp.items()}
        nacts = sorted({na for _, na in by_mn})
        hot_slopes: List[float] = []
        for na in nacts:
            mults = sorted(m for (m, a) in by_mn if a == na and m >= bm and m % bm == 0)
            if len(mults) >= 2:
                w0, u0 = by_mn[(mults[0], na)]
                for m_hi in mults[1:]:
                    w1, u1 = by_mn[(m_hi, na)]
                    if w1 - w0 >= 4.0 and u1 > u0:
                        hot_slopes.append((u1 - u0) / (w1 - w0))
        if hot_slopes:
            i_hot = statistics.median(hot_slopes)
        elif fallback_tau > 0.0:
            i_hot = float(fallback_tau)
        else:
            return None

        def single_slope(m_target: int) -> Optional[float]:
            pairs = sorted((by_mn[(m_target, na)][0], by_mn[(m_target, na)][1])
                           for na in nacts if (m_target, na) in by_mn)
            if len(pairs) >= 2:
                ss = [(pairs[j][1] - pairs[i][1]) / (pairs[j][0] - pairs[i][0])
                      for i in range(len(pairs)) for j in range(i + 1, len(pairs))
                      if pairs[j][0] - pairs[i][0] >= 4.0 and pairs[j][1] > pairs[i][1]]
                if ss:
                    return statistics.median(ss)
            return None

        s_bm = single_slope(bm)
        s_1 = single_slope(1) or single_slope(4)
        if s_bm is not None and s_1 is not None:
            row_span = max(0.0, s_bm - s_1)
            i_min = max(0.35 * i_hot, i_hot - row_span)
            d_cold = max(0.0, s_bm - i_hot)
        else:
            i_min = 0.65 * i_hot
            d_cold = max(0.0, 0.25 * i_hot)
        return dict(i_hot=float(i_hot), i_min=float(i_min), d_cold=float(d_cold))

    def single_tile_params(self, cfg: Dict[str, Any]) -> Optional[Dict[str, float]]:
        """Measured single-tile (i_hot, i_min, d_cold) for ``cfg`` (1 <= r <= BM)."""
        c = self._lookup(cfg)
        if c is None:
            # Fallback to same (BM, BK, EPI_STAGES) when EPI_M differs (e.g. an unmeasured
            # split-store body falls back to the closest measured body of the same tile).
            bm = int(cfg["BM"]); bk = int(cfg.get("BK", 128)); es = int(cfg.get("EPI_STAGES", 2))
            for cand in self.by_cfg.values():
                cc = cand.get("cfg") or {}
                if (int(cc.get("BM", -1)) == bm and int(cc.get("BK", 128)) == bk
                        and int(cc.get("EPI_STAGES", 2)) == es):
                    c = cand
                    break
        if c is None:
            return None
        st = c.get("single_tile")
        if isinstance(st, dict) and "i_hot" in st and "i_min" in st:
            return dict(
                i_hot=float(st["i_hot"]),
                i_min=float(st["i_min"]),
                d_cold=float(st.get("d_cold", 0.0)),
            )
        pts = c.get("points")
        if not pts:
            return None
        return self._single_tile_from_points(pts, int(cfg["BM"]), float(c.get("tau_task_us") or 0.0))

    def single_tile_lut_by_name(self, name: str, bm: int) -> Optional[Tuple[List[float], float]]:
        """Measured 256-entry single-tile LUT looked up by config name (e.g. H20 h32x64 / h_split)."""
        c = self.by_name.get(name)
        if c is None:
            return None
        st = c.get("single_tile")
        if isinstance(st, dict) and "i_hot" in st and "i_min" in st:
            rec = dict(i_hot=float(st["i_hot"]), i_min=float(st["i_min"]),
                       d_cold=float(st.get("d_cold", 0.0)))
        else:
            pts = c.get("points")
            if not pts:
                return None
            rec = self._single_tile_from_points(pts, int(bm), float(c.get("tau_task_us") or 0.0))
            if rec is None:
                return None
        bm_i = max(1, int(bm))
        i_hot, i_min = rec["i_hot"], rec["i_min"]
        lut = [
            (i_min + (i_hot - i_min) * (float(r) / float(bm_i))) if r <= bm_i else i_hot
            for r in range(1, 257)
        ]
        return lut, rec["d_cold"]

    def single_tile_lut(self, cfg: Dict[str, Any]) -> Optional[Tuple[List[float], float]]:
        """256-entry single-tile LUT ``tau(r)`` (1 <= r <= BM) plus ``d_cold`` (us/wave).

        For ``1 <= r <= BM``, ``lut[r - 1] = i_min + (i_hot - i_min) * (r / BM)``;
        for ``r > BM``, ``lut[r - 1] = i_hot``.  Used with ``q * lut[BM - 1] + lut[r - 1]``
        so experts with arbitrarily large ``m_e > 256`` incur zero LUT truncation.
        """
        rec = self.single_tile_params(cfg)
        if rec is None:
            return None
        bm = max(1, int(cfg["BM"]))
        ih = rec["i_hot"]; im = rec["i_min"]
        lut = [(im + (ih - im) * (r / float(bm))) if r <= bm else ih for r in range(1, 257)]
        return lut, rec["d_cold"]

    def fixed_bm_single_tile_lut(self, bm: int) -> Optional[Tuple[List[float], float]]:
        """Single-tile LUT + ``d_cold`` for the default fixed-BM body (BK=128, EPI_STAGES=2)."""
        es_want = 1 if int(bm) >= 256 else 2
        for name, c in self.by_name.items():
            if c.get("shape_adaptive_bm") or name == "compiled_default":
                continue
            cc = c.get("cfg") or {}
            if (int(cc.get("BM", -1)) == int(bm)
                    and int(cc.get("BK", 128)) == 128
                    and int(cc.get("EPI_STAGES", 2)) == es_want):
                res = self.single_tile_lut(cc)
                if res is not None:
                    return res
        return None

    def host_bm_tau(self, bm: int) -> Optional[float]:
        """Measured tau of the *host's own* default tuple at tile height ``bm``.

        ``compiled_default`` is shape-adaptive, so its probe curve is grouped by the BM the
        host chose at each point; each group is a measured per-BM tau of the host default
        STORE_BM / STAGES / EPI_STAGES.  This is what prices the empty-env candidate at the
        routing's own tile height.
        """
        c = self.by_name.get("compiled_default")
        if not c:
            return None
        e = (c.get("tau_by_bm") or {}).get(str(int(bm)))
        if e and float(e.get("tau_task_us") or 0.0) > 0.0:
            return float(e["tau_task_us"])
        return None

    def tau(self, cfg: Dict[str, Any], *, p_peak_tflops: float, b_mem_gbps: float,
            b_epi_gbps: float, b_w: float, b_a: float, b_o: float) -> TauEntry:
        c = self._lookup(cfg)
        if c is not None and float(c.get("tau_task_us") or 0.0) > 0.0:
            return TauEntry(float(c["tau_task_us"]), "scheme_b_measured", dict(cfg),
                            dict(floor_us=c.get("floor_us", 0.0),
                                 rho_row_us=c.get("rho_row_us", 0.0),
                                 rms_rel=c.get("rms_rel", 0.0),
                                 n_points=c.get("n_points", 0)))
        d = route_a_tau_us(self.H, self.I, cfg, self.num_sms, p_peak_tflops,
                           b_mem_gbps, b_epi_gbps, b_w, b_a, b_o)
        return TauEntry(d["tau_us"], "route_a_first_principles", dict(cfg), d)

    def coverage(self, cfgs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        hit = [n for n, c in cfgs.items() if self._lookup(c) is not None]
        miss = [n for n in cfgs if n not in hit]
        return dict(n_configs=len(cfgs), n_measured=len(hit),
                    measured=sorted(hit), route_a=sorted(miss))


def route_a_curve(hw_id: str, H: int, I: int, precision: str, num_sms: int,
                  l2_bytes: int) -> GemmCurve:
    """An empty curve: every config resolves through Route A.

    Used for a ``(H, I)`` with no probe file, and by the strict-LOMO evaluation to prove the
    fallback really is first-principles (no measured point of the held-out shape is read).
    """
    return GemmCurve(dict(schema=SCHEMA, hw_id=hw_id, H=int(H), I=int(I),
                          precision=precision, num_sms=int(num_sms),
                          clusters=int(num_sms) // CLUSTER_SIZE, l2_bytes=int(l2_bytes),
                          curves={}))
