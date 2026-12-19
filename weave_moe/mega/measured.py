"""Measured-table variant selection: raw kernel timings, not fitted formulas.

One compact table per (hw_id, model shape, precision, kernel_base), bundled under
``weave_moe/mega/measured/``.  Every record is a measured point: a global token
count ``S``, a routing label, a 7-number routing summary, and the measured GPU
microseconds of every candidate knob combo (slowest rank, palindromic windows or
profiler kernel time -- the producing sweep records which).  Selection at runtime:

  * with a routing sample: summarize the all-reduced routing vector, take the k
    nearest points under a normalized distance (log2 token count, hot-expert share,
    rank imbalance, remote-row fraction), and pick the combo with the smallest
    distance-weighted measured time;
  * without a sample (first steps, decode-sized batches): the combo that is fastest
    on average across routings at the nearest measured token level; when that combo
    is >5% off the per-routing best on some routing class, the minimax-relative-regret
    combo instead;
  * two combos within 1%: keep the one already in use (no flip-flopping);
  * every point farther than ``dmax``: fall back to the kernel's compiled default.

Everything is a deterministic pure function of the cross-rank-summed routing vector,
the globally consistent token count and the bundled table, so every rank selects the
same combo without any extra collective.  Shapes with no table keep their existing
selection path untouched.  No fitted coefficient is consulted anywhere here.
"""
from __future__ import annotations

import array
import json
import math
import threading
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import WeaveConfig

# Routing summary layout (all derived from the E + 2*W all-reduced vector):
#   rows  total routed rows (S*K)              hot   hottest expert's share of rows
#   nact  active-expert fraction per rank      rmax/rmin  per-rank received rows / mean
#   rin   remote-row fraction                  uin   unique/total remote rows (dedup)
F_ROWS, F_HOT, F_NACT, F_RMAX, F_RMIN, F_RIN, F_UIN = range(7)

DEFAULT_POLICY: Dict[str, float] = dict(
    k=4,            # nearest points consulted
    dmax=1.6,       # farther than this from EVERY point -> compiled default
    s_scale=1.0,    # one octave of token count = one distance unit
    h_scale=0.25,   # hot-expert share normalization
    i_scale=0.5,    # rank imbalance (rmax-rmin) normalization
    r_scale=0.5,    # remote-row fraction normalization
    bw=0.6,         # Gaussian kernel bandwidth: w = exp(-(d/bw)^2)
    switch=0.01,    # keep the current combo unless the challenger is >1% faster
    regret=0.05,    # no-sample: >5% per-routing regret triggers minimax regret
    s_near=1.0,     # no-sample: token level must be within one octave
)

# A measured table is only trustworthy inside the token span it was measured on.
# Beyond the largest measured S the variant ranking flips (the small-S measured-best
# combo is not the fastest at large S -- e.g. qwen38max a64 wins at S=1024 but loses to
# f64+w0-8/auto at S>=2048), so extrapolating it picks a wrong combo and reports
# source="measured", which both mis-selects and breaks cost-model/runtime consistency.
# The calibrated cost model covers every S, so outside the span (plus a half-octave
# interpolation margin) we defer to it (return None) instead of extrapolating or falling
# to compiled_default. This keeps the measured override at the small-S band it was
# measured for and restores cost-model selection at large S.
_SPAN_OCTAVES = 0.5


def _outside_span(tab: "MeasuredTable", tokens: float) -> bool:
    t = float(tokens)
    if t <= 0:
        return False
    margin = 2.0 ** _SPAN_OCTAVES
    return t > tab.s_levels[-1] * margin or t < tab.s_levels[0] / margin


SCHEMA = "weave_measured/v1"

# Packing order of the policy buffer; must match kMt* in csrc/apis/routing_features.hpp.
_POLICY_ORDER = ("k", "dmax", "s_scale", "h_scale", "i_scale", "r_scale",
                 "bw", "switch", "regret", "s_near")
_MT_I32 = "i" if array.array("i").itemsize == 4 else "l"


def _resolve_cpp_measured() -> Tuple[Any, Any]:
    try:
        from .. import _C
    except (ImportError, ValueError):
        return None, None
    if _C is None or getattr(_C, "_weave_rocm_stub", False):
        return None, None
    return (getattr(_C, "select_measured_from_vec", None),
            getattr(_C, "select_measured_no_sample", None))


_CPP_MT_VEC, _CPP_MT_NOSAMPLE = _resolve_cpp_measured()


def has_cpp_measured_selector() -> bool:
    """True when the compiled measured-table selector is available (parity tool)."""
    return _CPP_MT_VEC is not None and _CPP_MT_NOSAMPLE is not None


def _as_i32_tensor(vec: Any) -> Any:
    """The C++ entry's int32 CPU tensor, without a per-step Python-level conversion.

    ``torch.frombuffer`` is zero-copy over an ``array.array`` built at C speed; building a
    tensor from the list directly costs ~29 us at E=512, which is the whole CPU budget.
    """
    if hasattr(vec, "is_cpu"):
        return vec
    import torch
    return torch.frombuffer(array.array(_MT_I32, vec), dtype=torch.int32)


class _Default:
    """Sentinel: the table covers this shape but the route is out of reach."""
    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "measured.DEFAULT"


DEFAULT = _Default()
_MISSING = object()
_WARNED: set = set()
_LOAD_LOCK = threading.Lock()
_OVERRIDE_DIRS: Tuple[Path, ...] = ()
_ENABLED = True


def set_enabled(value: bool) -> None:
    """Host/bench toggle: when False, table_for returns None so the caller keeps its
    existing (formula) path.  Used by the acceptance bench to measure the default
    formula entry and the measured entry in the same occupancy.  Runtime never calls
    this; selection stays measured-first by default."""
    global _ENABLED
    _ENABLED = bool(value)


def set_search_dirs(dirs: Tuple[Any, ...]) -> None:
    """Test/host hook: prepend extra table directories (empty tuple restores default)."""
    global _OVERRIDE_DIRS
    with _LOAD_LOCK:
        _OVERRIDE_DIRS = tuple(Path(d) for d in dirs)


def _search_dirs() -> Tuple[Path, ...]:
    return _OVERRIDE_DIRS + (Path(__file__).resolve().parent / "measured",)


def _warn_once(msg: str) -> None:
    if msg not in _WARNED:
        _WARNED.add(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=3)


class MeasuredTable:
    """One bundled measured table plus its lazily built launch configs."""

    def __init__(self, doc: Dict[str, Any], path: Path):
        if doc.get("schema") != SCHEMA:
            raise ValueError(f"unsupported measured schema {doc.get('schema')!r}")
        self.hw_id: str = str(doc["hw_id"])
        self.model: Dict[str, Any] = dict(doc["model"])
        self.kernel_base: str = str(doc.get("kernel_base", "v1"))
        self.names: Tuple[str, ...] = tuple(str(v["n"]) for v in doc["variants"])
        self.envs: Tuple[Dict[str, str], ...] = tuple(
            {str(k): str(v) for k, v in (v.get("env") or {}).items()} for v in doc["variants"])
        if len(set(self.names)) != len(self.names):
            raise ValueError("duplicate variant names in measured table")
        pts: List[Tuple[int, str, Tuple[float, ...], Tuple[Optional[float], ...]]] = []
        for p in doc["points"]:
            us = tuple(None if u is None else float(u) for u in p["us"])
            if len(us) != len(self.names):
                raise ValueError("point us width != variant count")
            f = tuple(float(x) for x in p["f"])
            if len(f) != 7:
                raise ValueError("point feature width != 7")
            pts.append((int(p["S"]), str(p.get("rt", "")), f, us))
        self.points = tuple(pts)
        if not self.points:
            raise ValueError("measured table has no points")
        self.policy: Dict[str, float] = {**DEFAULT_POLICY, **{
            k: float(v) for k, v in (doc.get("policy") or {}).items()}}
        self.path = str(path)
        self.s_levels: Tuple[int, ...] = tuple(sorted({p[0] for p in self.points}))
        self._name_idx = {n: i for i, n in enumerate(self.names)}
        self._extra_cfgs: Dict[int, WeaveConfig] = {}
        self._by_s: Dict[int, Tuple[int, ...]] = {}
        for i, p in enumerate(self.points):
            self._by_s.setdefault(p[0], []).append(i)

    def index_of(self, name: Optional[str]) -> Optional[int]:
        return None if name is None else self._name_idx.get(name)

    def config_for(self, idx: int, loaded: Any) -> WeaveConfig:
        """Launch config for a table combo.

        In-profile names reuse the selector's own loaded config (base_env + variant
        env + any CTA0 merge planload applied), so a measured pick launches through
        exactly the same path the cost-model pick would.  Out-of-profile combos are
        built from the table's recorded env, the same way the sweep launched them.
        """
        name = self.names[idx]
        cfgs = getattr(loaded, "variant_configs", None)
        if cfgs is not None and name in cfgs:
            return cfgs[name]
        hit = self._extra_cfgs.get(idx)
        if hit is None:
            hit = WeaveConfig.from_env(self.envs[idx], allow_extra=True)
            self._extra_cfgs[idx] = hit
        return hit

    def result(self, idx: int, us: float, loaded: Any) -> Tuple[Any, str, float]:
        return (self.config_for(idx, loaded), self.names[idx], float(us))

    def pack(self) -> Tuple[Any, Any, Any, Any, Any]:
        """Contiguous buffers for the C++ selector, built once per table.

        ``(s_buf, f_buf, us_buf, rt_buf, pol_buf)`` implement PEP 3118 so the selector reads
        them zero-copy.  Missing timings become NaN (None in Python).  Routing-class ids are
        assigned in the sorted order of the ``rt`` strings, so the C++ no-sample guard visits
        the classes in the same sequence as ``for rt in sorted({p[1] for p in pts})``.
        """
        hit = getattr(self, "_packed", None)
        if hit is not None:
            return hit
        n = len(self.points)
        s = array.array(_MT_I32, [p[0] for p in self.points])
        f = array.array("d", [x for p in self.points for x in p[2]])
        us = array.array("d", [float("nan") if u is None else u
                               for p in self.points for u in p[3]])
        classes = {rt: i for i, rt in enumerate(sorted({p[1] for p in self.points}))}
        rt = array.array(_MT_I32, [classes[p[1]] for p in self.points])
        pol = array.array("d", [float(self.policy[k]) for k in _POLICY_ORDER])
        hit = (s, f, us, rt, pol)
        self._packed = hit
        return hit


def _table_key(loaded: Any) -> Optional[Tuple[str, str, str]]:
    prof = getattr(loaded, "profile", None)
    if prof is None:
        return None
    from . import costmodel as cm
    m = prof.model
    try:
        mk = cm.model_key(int(m["E"]), int(m["K"]), int(m["H"]), int(m["I"]),
                          int(m.get("shared", 0)), str(m["mma_type"]))
        kb = cm.profile_kernel_base(m)
        return (str(prof.hw_id), mk, kb)
    except (KeyError, TypeError, ValueError):
        return None


def _load_table(key: Tuple[str, str, str]) -> Optional[MeasuredTable]:
    hw_id, mk, kb = key
    fname = f"mt__{hw_id}__{mk}__{kb}.json"
    for d in _search_dirs():
        p = d / fname
        if p.is_file():
            try:
                return MeasuredTable(json.loads(p.read_text(encoding="utf-8")), p)
            except Exception as exc:
                _warn_once(f"weave measured table {p} unusable ({exc}); "
                           "keeping the existing selection path for this shape")
                return None
    return None


def table_for(loaded: Any) -> Optional[MeasuredTable]:
    """Cached table lookup for a loaded plan (None = shape not covered).

    A plan whose deploy hardware-model doc is marked ``default_preferred`` owns the
    zero-environment default entry (GOAL_SCHB): the mt__ raw-timing table must not take it
    over, so no table is even looked up for that plan.
    """
    if not _ENABLED or loaded is None:
        return None
    if getattr(loaded, "default_preferred", False):
        return None
    hwm = getattr(loaded, "hwmodel", None)
    if hwm is not None:
        if hwm.get("default_preferred", False):
            return None
        hp = hwm.get("hp")
        if getattr(hp, "layout", "") == "sb" or getattr(hwm.get("table"), "curve_buf", None) is not None:
            return None
    hit = getattr(loaded, "_measured_table", _MISSING)
    if hit is not _MISSING:
        return hit
    key = _table_key(loaded)
    tab = _load_table(key) if key is not None else None
    try:
        loaded._measured_table = tab
    except Exception:  # frozen/slotted plan doubles in tests: no caching, still correct
        pass
    return tab


def active(loaded: Any) -> bool:
    return table_for(loaded) is not None


def routing_summary(vec: Any, num_experts: int, world: int,
                    scale: float = 1.0) -> Tuple[float, ...]:
    """The 7-number summary of an all-reduced routing vector ``[hist(E), r_in(W), u_in(W)]``.

    ``scale`` rescales a sampled vector to another token count with the same
    deterministic rounding the periodic engine uses, so every rank computes the
    identical summary.  Pure CPU arithmetic; no collective, no device work.
    """
    vals = vec.tolist() if hasattr(vec, "tolist") else list(vec)
    if scale != 1.0:
        vals = [int(v * scale + 0.5) for v in vals]
    E, W = int(num_experts), max(1, int(world))
    hist = [int(v) for v in vals[:E]]
    rows = sum(hist)
    epr = max(1, E // W)
    recv = [sum(hist[j * epr:(j + 1) * epr]) for j in range(W)]
    mean = rows / float(W)
    hot = (max(hist) / float(rows)) if rows > 0 else 0.0
    nact = sum(1 for j in range(W) for m in hist[j * epr:(j + 1) * epr] if m > 0) / float(W * epr)
    rmax = (max(recv) / mean) if mean > 0 else 1.0
    rmin = (min(recv) / mean) if mean > 0 else 1.0
    rin_lane = sum(int(v) for v in vals[E:E + W])
    uin_lane = sum(int(v) for v in vals[E + W:E + 2 * W])
    rin = (rin_lane / float(rows)) if rows > 0 else 0.0
    uin = (uin_lane / float(rin_lane)) if rin_lane > 0 else 0.0
    return (float(rows), float(hot), float(nact), float(rmax), float(rmin), float(rin), float(uin))


def _distance(f: Tuple[float, ...], s_q: float, p: Tuple, pol: Dict[str, float]) -> float:
    ds = math.log2(max(1.0, float(s_q)) / max(1.0, float(p[0]))) / pol["s_scale"]
    dh = (f[F_HOT] - p[2][F_HOT]) / pol["h_scale"]
    di = ((f[F_RMAX] - f[F_RMIN]) - (p[2][F_RMAX] - p[2][F_RMIN])) / pol["i_scale"]
    dr = (f[F_RIN] - p[2][F_RIN]) / pol["r_scale"]
    return math.sqrt(ds * ds + dh * dh + di * di + dr * dr)


def _hysteresis(tab: MeasuredTable, scores: Dict[int, float], best: int,
                best_us: float, prev_name: Optional[str]) -> Tuple[int, float]:
    """Keep the combo already in use unless the challenger is >switch faster."""
    pv = tab.index_of(prev_name)
    if pv is not None and pv != best and pv in scores:
        if best_us >= scores[pv] * (1.0 - tab.policy["switch"]):
            return pv, scores[pv]
    return best, best_us


def select(loaded: Any, vec: Any, num_experts: int, world: int, tokens: float,
           cap: int = 0, scale: float = 1.0,
           prev_name: Optional[str] = None) -> Optional[Any]:
    """Distance-weighted measured selection from a (scaled) routing sample.

    Returns ``(config, name, measured_us)``, or ``DEFAULT`` when the route is farther
    than ``dmax`` from every point, or ``None`` when no table covers this shape (the
    caller keeps its existing path).  Deterministic and rank-consistent.
    """
    tab = table_for(loaded)
    if tab is None:
        return None
    if _outside_span(tab, tokens):
        return None
    if _CPP_MT_VEC is not None:
        s_buf, f_buf, us_buf, _rt, pol_buf = tab.pack()
        pv = tab.index_of(prev_name)
        idx, best_us = _CPP_MT_VEC(_as_i32_tensor(vec), int(num_experts), int(world),
                                   float(tokens), s_buf, f_buf, us_buf, pol_buf,
                                   len(tab.points), len(tab.names),
                                   -1 if pv is None else pv, float(scale))
        return DEFAULT if idx < 0 else tab.result(idx, best_us, loaded)
    pol = tab.policy
    f = routing_summary(vec, num_experts, world, scale)
    if f[F_ROWS] <= 0:
        return DEFAULT
    order = sorted((_distance(f, tokens, p, pol), i) for i, p in enumerate(tab.points))
    if order[0][0] > pol["dmax"]:
        return DEFAULT
    # Only combos MEASURED at the nearest point are eligible. A combo measured only
    # at a far (small-S) level has a small absolute us; the weight-normalized average
    # would otherwise let it win despite being unmeasured/illegal at the query level
    # (the Gaussian weight scales its contribution but cancels in the normalization).
    nearest = order[0][1]
    eligible = {v for v, u in enumerate(tab.points[nearest][3]) if u is not None}
    acc: Dict[int, List[float]] = {}
    bw = pol["bw"]
    for d, i in order[:int(pol["k"])]:
        # Gaussian kernel: adjacent levels interpolate among the eligible combos;
        # the query's own level (d=0, w=1) dominates its ranking.
        w = math.exp(-(d / bw) * (d / bw))
        for v, u in enumerate(tab.points[i][3]):
            if u is not None and v in eligible:
                a = acc.setdefault(v, [0.0, 0.0])
                a[0] += w * u
                a[1] += w
    scores = {v: a[0] / a[1] for v, a in acc.items() if a[1] > 0}
    if not scores:
        return DEFAULT
    best = min(scores, key=lambda v: (scores[v], v))
    best, best_us = _hysteresis(tab, scores, best, scores[best], prev_name)
    return tab.result(best, best_us, loaded)


def no_sample(loaded: Any, tokens: Optional[float], num_experts: int, world: int,
              prev_name: Optional[str] = None) -> Optional[Any]:
    """Selection without any routing sample: average-fastest, minimax-regret guard.

    Uses the nearest measured token level (within one octave).  The combo fastest on
    average across routings wins unless it is >``regret`` slower than the best combo
    of some routing class there; then the combo minimizing the worst per-routing
    relative regret wins.  Same return contract as ``select``.
    """
    tab = table_for(loaded)
    if tab is None or tokens is None or float(tokens) <= 0:
        return None
    t = float(tokens)
    if _outside_span(tab, t):
        return None
    if _CPP_MT_NOSAMPLE is not None:
        s_buf, _f, us_buf, rt_buf, pol_buf = tab.pack()
        pv = tab.index_of(prev_name)
        idx, best_us = _CPP_MT_NOSAMPLE(t, s_buf, us_buf, rt_buf, pol_buf,
                                        len(tab.points), len(tab.names),
                                        -1 if pv is None else pv)
        return DEFAULT if idx < 0 else tab.result(idx, best_us, loaded)
    pol = tab.policy
    lvl = min(tab.s_levels, key=lambda s: (abs(math.log2(t / float(s))), s))
    if abs(math.log2(t / float(lvl))) > pol["s_near"]:
        return DEFAULT
    idxs = tab._by_s.get(lvl, ())
    pts = [tab.points[i] for i in idxs]
    mean: Dict[int, float] = {}
    for v in range(len(tab.names)):
        us = [p[3][v] for p in pts if p[3][v] is not None]
        if us and len(us) * 2 >= len(pts):
            mean[v] = sum(us) / float(len(us))
    if not mean:
        return DEFAULT
    avg_best = min(mean, key=lambda v: (mean[v], v))
    regret = {v: 0.0 for v in mean}
    for rt in sorted({p[1] for p in pts}):
        rpts = [p for p in pts if p[1] == rt]
        avail: Dict[int, float] = {}
        for v in mean:
            us = [p[3][v] for p in rpts if p[3][v] is not None]
            if us:
                avail[v] = sum(us) / float(len(us))
        if not avail:
            continue
        b = min(avail.values())
        if b <= 0:
            continue
        for v, u in avail.items():
            regret[v] = max(regret[v], u / b - 1.0)
    pick = avg_best
    if regret.get(avg_best, 0.0) > pol["regret"]:
        pick = min(mean, key=lambda v: (regret[v], mean[v], v))
    pick, pick_us = _hysteresis(tab, mean, pick, mean[pick], prev_name)
    return tab.result(pick, pick_us, loaded)


def unwrap(m: Any) -> Tuple[Any, Optional[str], Optional[float]]:
    """Normalize a select/no_sample return into ``(config_or_None, name, us)``."""
    if m is None or m is DEFAULT:
        return (None, None, None)
    return m
