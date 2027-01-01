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
import re  # noqa: F401
import statistics  # noqa: F401
from dataclasses import dataclass, field  # noqa: F401
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple  # noqa: F401

from . import _gemmcurve_fit as _fit
from ._gemmcurve_io import (  # noqa: F401
    BLOCK_N,
    CLUSTER_N,
    CLUSTER_SIZE,
    L_HBM_NS,
    PROFILE_DIR,
    SCHEMA,
    UMMA_M_PER_SM,
    TauEntry,
    _EP_SUFFIX_RE,
    cfg_key,
    cfg_key_full,
    cfg_key_partial,
    cfg_key_partial_full,
    curve_doc,
    curve_path,
    route_a_curve,
    route_a_tau_us,
    task_counts,
    wave_penalty,
)
class GemmCurve:
    """The measured Scheme B curve of one ``(hw_id, H, I, precision)``.

    Lookup is by the *compiled* config identity, so two variants that differ only in a
    temporal/spatial knob share one entry, and two variants whose GEMM tuples differ get
    their own measured numbers.  A config the probe did not cover falls back to Route A
    with the same single ``P_peak`` -- never to a per-config fitted throughput.
    """

    tau_lut = _fit.tau_lut
    probe_t0_info = _fit.probe_t0_info
    _lut_from_points = staticmethod(_fit.lut_from_points)
    _extract_single_tile_core = staticmethod(_fit.extract_single_tile_core)
    _lut_from_knots = staticmethod(_fit.lut_from_knots)
    _measured_single_tile_knots = staticmethod(_fit.measured_single_tile_knots)

    def __init__(self, doc: Dict[str, Any]):
        if doc.get("schema") != SCHEMA:
            raise ValueError(f"not a {SCHEMA} document")
        self.doc = doc
        self.hw_id = str(doc["hw_id"])
        self.H, self.I = int(doc["H"]), int(doc["I"])
        self.precision = str(doc["precision"])
        self.num_sms = int(doc["num_sms"])
        self.clusters = int(doc.get("clusters") or self.num_sms // CLUSTER_SIZE)
        raw_l2 = doc.get("l2_bytes")
        try:
            l2_val = float(raw_l2) if raw_l2 is not None else 0.0
        except (TypeError, ValueError):
            l2_val = 0.0
        self.l2_bytes = l2_val if (math.isfinite(l2_val) and l2_val > 0.0) else 0.0
        self.n1, self.n2 = task_counts(self.H, self.I)
        self.by_cfg: Dict[str, Dict[str, Any]] = {}
        self.by_partial: Dict[str, Dict[str, Any]] = {}
        self.by_cfg_full: Dict[str, Dict[str, Any]] = {}
        self.by_partial_full: Dict[str, Dict[str, Any]] = {}
        self.by_name: Dict[str, Dict[str, Any]] = {}
        self._probe_t0_info_cache: Optional[Dict[str, Any]] = None
        self._single_tile_cache: Dict[Tuple[int, int], Optional[Tuple[Tuple[float, ...], float, float, float]]] = {}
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

    def _fallback_matches_epi_m2(
        self, query_cfg: Dict[str, Any], measured_cfg: Dict[str, Any], *, partial: bool
    ) -> bool:
        """Allow an unqualified legacy fallback only without a measured EPI_M2 conflict."""
        if "EPI_M2" not in query_cfg:
            return True
        wanted = int(query_cfg["EPI_M2"])
        if "EPI_M2" in measured_cfg:
            return int(measured_cfg["EPI_M2"]) == wanted

        key_fn = cfg_key_partial if partial else cfg_key
        identity = key_fn(measured_cfg)
        # An older, unqualified record must not hide a known disagreement
        # for the very same tuple, regardless of JSON insertion order.
        return not any(key_fn(c["cfg"]) == identity and int(c["cfg"]["EPI_M2"]) != wanted
                       for c in self.by_cfg_full.values())

    def _lookup(self, cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Resolve a compiled GEMM config, preferring the EPI_M2-qualified identity."""
        if "EPI_M2" in cfg:
            c = self.by_cfg_full.get(cfg_key_full(cfg))
            if c is None and int(cfg.get("MAIN_STAGES", 0) or 0) == 0:
                c = self.by_partial_full.get(cfg_key_partial_full(cfg))
            if c is not None:
                return c

        partial = int(cfg.get("MAIN_STAGES", 0) or 0) == 0
        c = self.by_cfg.get(cfg_key(cfg))
        if c is None and partial:
            c = self.by_partial.get(cfg_key_partial(cfg))
        if c is None:
            return None
        if not self._fallback_matches_epi_m2(cfg, c.get("cfg") or {}, partial=partial):
            return None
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

    def _expert_weight_bytes(self) -> float:
        """Exact single-expert weight footprint (3 * H * I * b_w) using canonical byte_widths."""
        if self.H <= 0 or self.I <= 0:
            return 0.0
        from .model import byte_widths
        b_w, _, _ = byte_widths(self.precision)
        if not (math.isfinite(b_w) and b_w > 0.0):
            return 0.0
        return 3.0 * float(self.H) * float(self.I) * float(b_w)


    def _probe_t0(self) -> Optional[float]:
        return self.probe_t0_info()["t0_us"]


    @classmethod
    def _single_tile_from_points(
        cls,
        pts: Sequence[Dict[str, Any]],
        bm: int,
        fallback_tau: float = 0.0,
        *,
        l2_bytes: float = 0.0,
        expert_weight_bytes: float = 0.0,
        probe_t0: Optional[float] = None,
    ) -> Optional[Dict[str, float]]:
        """Extract single-tile warm/remainder/cold parameters (1 <= r <= BM) from raw probe points."""
        core = cls._extract_single_tile_core(
            pts, bm, fallback_tau,
            l2_bytes=l2_bytes,
            expert_weight_bytes=expert_weight_bytes,
            probe_t0=probe_t0,
        )
        if core is None:
            return None
        return dict(i_hot=core["i_hot"], i_min=core["i_min"], d_cold=core["d_cold"])

    def _resolve_single_tile_curve(self, cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Resolve curve for single-tile extraction, preferring exact EPI_M2 lookup."""
        c = self._lookup(cfg)
        if c is None:
            bm = int(cfg["BM"])
            bk = int(cfg.get("BK", 128))
            es = int(cfg.get("EPI_STAGES", 2))
            partial = int(cfg.get("MAIN_STAGES", 0) or 0) == 0
            for cand in self.by_cfg.values():
                cc = cand.get("cfg") or {}
                if (int(cc.get("BM", -1)) == bm and int(cc.get("BK", 128)) == bk
                        and int(cc.get("EPI_STAGES", 2)) == es
                        and self._fallback_matches_epi_m2(cfg, cc, partial=partial)):
                    c = cand
                    break
        return c

    def _single_tile_record(
        self, c: Dict[str, Any], bm: int
    ) -> Optional[Tuple[Tuple[float, ...], float, float, float]]:
        """Extract and cache immutable ``(lut_tuple, d_cold, i_hot, i_min)`` for ``(c, bm)``.

        Shared by ``single_tile_params`` and ``single_tile_lut`` so both APIs always agree:
        ``params["i_hot"] == lut[bm - 1]``, ``params["i_min"] == lut[0]``, and
        ``params["d_cold"] == d_cold``.
        """
        bm_i = max(1, int(bm))
        ckey = (id(c), bm_i)
        if ckey in self._single_tile_cache:
            return self._single_tile_cache[ckey]

        rec_out: Optional[Tuple[Tuple[float, ...], float, float, float]] = None
        st = c.get("single_tile")
        if isinstance(st, dict) and "i_hot" in st:
            i_hot = float(st["i_hot"])
            d_cold = float(st.get("d_cold", 0.0))
            if st.get("knots"):
                lut = self._lut_from_knots(st["knots"], bm_i, i_hot)
                rec_out = (tuple(lut), d_cold, float(lut[bm_i - 1]), float(lut[0]))
            elif "i_min" in st:
                i_min = float(st["i_min"])
                lut = [(i_min + (i_hot - i_min) * (r / float(bm_i))) if r <= bm_i else i_hot
                       for r in range(1, 257)]
                rec_out = (tuple(lut), d_cold, i_hot, i_min)
        else:
            pts = c.get("points")
            if pts:
                krec = self._measured_single_tile_knots(
                    pts,
                    bm_i,
                    float(c.get("tau_task_us") or 0.0),
                    l2_bytes=self.l2_bytes,
                    expert_weight_bytes=self._expert_weight_bytes(),
                    probe_t0=self._probe_t0(),
                )
                if krec is not None:
                    lut = self._lut_from_knots(krec["knots"], bm_i, krec["i_hot"])
                    rec_out = (tuple(lut), float(krec["d_cold"]), float(lut[bm_i - 1]), float(lut[0]))

        self._single_tile_cache[ckey] = rec_out
        return rec_out

    def single_tile_params(self, cfg: Dict[str, Any]) -> Optional[Dict[str, float]]:
        """Measured single-tile ``(i_hot, i_min, d_cold)`` for ``cfg`` (1 <= r <= BM).

        Uses the exact same extracted record as ``single_tile_lut(cfg)``, guaranteeing
        ``i_hot == lut[bm - 1]``, ``i_min == lut[0]`` (post-PAV), and identical ``d_cold``.
        """
        c = self._resolve_single_tile_curve(cfg)
        if c is None:
            return None
        rec = self._single_tile_record(c, int(cfg["BM"]))
        if rec is None:
            return None
        _lut_t, d_cold, i_hot, i_min = rec
        return dict(i_hot=float(i_hot), i_min=float(i_min), d_cold=float(d_cold))


    @classmethod
    def _measured_single_tile_lut(
        cls,
        pts: Sequence[Dict[str, Any]],
        bm: int,
        fallback_tau: float = 0.0,
        *,
        l2_bytes: float = 0.0,
        expert_weight_bytes: float = 0.0,
        probe_t0: Optional[float] = None,
    ) -> Optional[Tuple[List[float], float]]:
        rec = cls._measured_single_tile_knots(
            pts, bm, fallback_tau,
            l2_bytes=l2_bytes,
            expert_weight_bytes=expert_weight_bytes,
            probe_t0=probe_t0,
        )
        if rec is None:
            return None
        return cls._lut_from_knots(rec["knots"], bm, rec["i_hot"]), rec["d_cold"]

    def single_tile_lut_by_name(self, name: str, bm: int) -> Optional[Tuple[List[float], float]]:
        """Measured 256-entry single-tile LUT looked up by config name (e.g. H20 h32x64 / h_split)."""
        c = self.by_name.get(name)
        if c is None:
            return None
        bm_i = max(1, int(bm))
        pts = c.get("points")
        if pts:
            got = self._measured_single_tile_lut(
                pts, bm_i, float(c.get("tau_task_us") or 0.0),
                l2_bytes=self.l2_bytes,
                expert_weight_bytes=self._expert_weight_bytes(),
                probe_t0=self._probe_t0(),
            )
            if got is not None:
                return got
        st = c.get("single_tile")
        if isinstance(st, dict):
            by_bm = st.get("by_bm")
            if isinstance(by_bm, dict) and str(bm_i) in by_bm:
                entry = by_bm[str(bm_i)]
                if isinstance(entry, dict) and "i_hot" in entry and entry.get("knots"):
                    return (
                        self._lut_from_knots(entry["knots"], bm_i, float(entry["i_hot"])),
                        float(entry.get("d_cold", 0.0)),
                    )
            if "i_hot" in st and st.get("knots"):
                return (
                    self._lut_from_knots(st["knots"], bm_i, float(st["i_hot"])),
                    float(st.get("d_cold", 0.0)),
                )
            if "i_hot" in st and "i_min" in st:
                i_hot = float(st["i_hot"])
                i_min = float(st["i_min"])
                lut = [
                    (i_min + (i_hot - i_min) * (float(r) / float(bm_i))) if r <= bm_i else i_hot
                    for r in range(1, 257)
                ]
                return lut, float(st.get("d_cold", 0.0))
        return None

    def single_tile_lut(self, cfg: Dict[str, Any]) -> Optional[Tuple[List[float], float]]:
        """256-entry single-tile LUT ``tau(r)`` (1 <= r <= BM) plus ``d_cold`` (us/wave).

        Uses the shared measured-knot + PAV extraction record when raw probe points are
        present, preserves pre-summarized ``single_tile`` records verbatim, and returns a
        fresh copy of the LUT list so caller mutation cannot corrupt the instance cache.
        """
        c = self._resolve_single_tile_curve(cfg)
        if c is None:
            return None
        rec = self._single_tile_record(c, int(cfg["BM"]))
        if rec is None:
            return None
        lut_t, d_cold, _i_hot, _i_min = rec
        return list(lut_t), float(d_cold)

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
