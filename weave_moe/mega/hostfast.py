"""C++ quiet-step fast path for the MegaMoE runtime selector (hostfast2).

The full selection path (feature extraction, recompute, decode synthesis,
cross-rank agreement, side-stream waits, slot-identity checks, warnings) stays
exactly as it is in ``selector.py`` / ``periodic.py`` / ``features.py``.  This
module only accelerates the *quiet* step: the call where the full Python path
would re-serve a cached variant with no side effect.  It mirrors the scalar
bookkeeping (forward-step counter, forward boundary, token bin, decode bucket,
last result) in C++ (``csrc/apis/host_fast.hpp``) so a quiet step costs one
pybind call.

Decision equivalence is enforced by construction:
  * ``try_fast`` returns a cached ``Selection`` only when the C++ mirror proves
    the full path would return the same one; otherwise it returns ``None`` and
    the caller runs the unchanged Python path.
  * The mirror commits its counters only on a returned fast step.  Before the
    Python path runs after any fast steps, ``try_fast`` pulls the committed
    counters back into the engine's ``_Buf`` so the two never diverge.
  * After every Python-path call the authoritative state is pushed back
    (``sync_after_select`` / ``sync_after_record``).  The mirror is a cache, not
    a source of truth: a stale or missing entry only ever forces the slow path.

No compiled extension (CPU-only hosts, ROCm stub) -> every hook is a no-op and
the selector behaves exactly as before.
"""
from __future__ import annotations

import weakref
from typing import Any, Optional

from . import periodic as per
from .config import COMPILED_DEFAULT_CONFIG

try:
    from . import measured as _measured
except ImportError:
    _measured = None

try:
    from .. import _C
except (ImportError, ValueError):
    _C = None

if _C is None or getattr(_C, "_weave_rocm_stub", False):
    _step = _sync = _pull = _drop = None
else:
    _step = getattr(_C, "weave_hostfast_step", None)
    _sync = getattr(_C, "weave_hostfast_sync", None)
    _pull = getattr(_C, "weave_hostfast_pull", None)
    _drop = getattr(_C, "weave_hostfast_drop", None)
    if _step is None or _sync is None or _pull is None or _drop is None:
        _step = _sync = _pull = _drop = None

_NEXT_ID = 0


class _HFSite:
    __slots__ = ("sid", "sels", "rids", "state")

    def __init__(self, sid: int, state: Any, default_sel: Any):
        self.sid = sid
        self.state = state
        # rid 0 is reserved buffer-wide for the compiled-default Selection so the
        # C++ mirror can return a single buffer-level default_rid that indexes
        # correctly into every site's list.
        self.sels = [default_sel]
        self.rids = {_key(default_sel): 0}


class _HFBuf:
    __slots__ = ("bid", "mma", "enabled", "sites", "keys", "sid_map", "nfast",
                 "path_str", "_ref", "measured_active")

    def __init__(self, bid: int, mma: str):
        self.bid = bid
        self.mma = mma
        self.enabled = True
        self.sites = {}
        self.keys = []
        self.sid_map = {}
        self.nfast = 0
        self.path_str = ""
        self._ref = None
        self.measured_active = False


def _key(sel: Any):
    return (sel.config, sel.source, sel.variant, sel.profile_path,
            sel.predicted_us, sel.features_age, sel.sample_step)


def _intern(fs: _HFSite, sel: Any) -> int:
    key = _key(sel)
    rid = fs.rids.get(key)
    if rid is None:
        rid = len(fs.sels)
        fs.sels.append(sel)
        fs.rids[key] = rid
    return rid


def _result_rid(fs: _HFSite, res: Any, path_str: str) -> int:
    from .selector import Selection
    cfg, src, var, pred, age, sstep = res
    sel = Selection(COMPILED_DEFAULT_CONFIG if cfg is None else cfg, src, path_str,
                    var, pred, age, sstep)
    return _intern(fs, sel)


def _new_hfbuf(sel: Any, buf: Any, mma: str) -> _HFBuf:
    global _NEXT_ID
    bid = _NEXT_ID
    _NEXT_ID += 1
    fb = _HFBuf(bid, mma)
    sel._hf_bufs[buf] = fb
    if _drop is not None:
        fb._ref = weakref.ref(buf, lambda ref, bid=bid: _drop(bid))
    return fb


def _get_fs(sel: Any, fb: _HFBuf, buf: Any, site: Any, state: Any) -> Optional[_HFSite]:
    fs = fb.sites.get(site)
    if fs is None:
        from .selector import Selection
        default_sel = Selection(COMPILED_DEFAULT_CONFIG, "compiled_default",
                                fb.path_str, None, None, None, None)
        fs = _HFSite(len(fb.keys), state, default_sel)
        fb.sites[site] = fs
        fb.keys.append(site)
        fb.sid_map[site] = fs.sid
    fs.state = state
    return fs


def _push(sel: Any, fb: _HFBuf, buf: Any, site: Any, b: Any, st: Any, fs: _HFSite) -> None:
    pipe = b.pipeline
    seen_ids = tuple(fb.sid_map[k] for k in b.seen)
    buf_t = (b.lag, b.experts, b.topk, b.cap, b.world, b.forwards, b.calls, b.step,
             b.step_pending, b.known_sites, b.extracted_step, b.pending_step,
             b.extracted_in_step, b.flushed_for_step, pipe is not None,
             bool(pipe._side_inflight) if pipe is not None else False,
             pipe._gen if pipe is not None else -1, b.slot_gen, b.slots_pure,
             per._HINT_WARNED, 0, True, seen_ids)
    by_bin = tuple((k, _result_rid(fs, r, fb.path_str)) for k, r in st.by_bin.items())
    # measured-table decode decisions are keyed by (coarse bucket, quarter-octave)
    # tuples the C++ mirror cannot reproduce; while the measured layer is active
    # for this buffer, publish no decode entries so every decode step falls back
    # to the full Python path and the measured decision always runs. Prefill
    # by_bin entries are unaffected: they cache the measured Results themselves.
    if fb.measured_active:
        decode = ()
    else:
        decode = tuple((k, _result_rid(fs, r, fb.path_str))
                       for k, r in st.decode.items() if type(k) is int)
    last_rid = _result_rid(fs, st.last_res, fb.path_str) if st.last_res is not None else -1
    site_t = (st.idx, st.vec is not None, st.vec_tokens, st.vec_bin, st.sampled, st.used,
              st.sampled_local_tokens, st.last_tokens, last_rid, by_bin, decode)
    _sync(fb.bid, fs.sid, buf_t, site_t)
    fb.nfast = 0


def try_fast(sel: Any, buf: Any, site: Any, nt: Any, g: Any, mma: str) -> Optional[Any]:
    """Return the cached Selection for a provably quiet step, else None."""
    if _step is None:
        return None
    fb = sel._hf_bufs.get(buf)
    if fb is None or not fb.enabled or fb.mma != mma:
        return None
    fs = fb.sites.get(site)
    if fs is None:
        return None
    if type(nt) is not int or (g is not None and type(g) is not int):
        return None
    rid = _step(fb.bid, fs.sid, nt, -1 if g is None else g,
                per.RECOMPUTE_N, per.CONSUME_LAG)
    if rid >= 0:
        fb.nfast += 1
        s = fs.sels[rid]
        fs.state.pinned = s
        return s
    if fb.nfast:
        _pull_apply(sel, fb, buf)
        fb.nfast = 0
    return None


def _pull_apply(sel: Any, fb: _HFBuf, buf: Any) -> None:
    t = _pull(fb.bid)
    if not t:
        return
    b = sel._periodic._bufs.get(buf)
    if b is None:
        return
    b.forwards, b.calls, b.step, b.step_pending, b.known_sites, seen = t
    b.step_pending = bool(b.step_pending)
    b.seen = {fb.keys[i] for i in seen}


def sync_after_select(sel: Any, buf: Any, site: Any, mma: str, selection: Any,
                      loaded: Any, state: Any) -> None:
    if _sync is None:
        return
    fb = sel._hf_bufs.get(buf)
    if fb is None:
        fb = _new_hfbuf(sel, buf, mma)
        fb.path_str = loaded.path_str
    elif fb.mma != mma:
        fb.enabled = False
        if _drop is not None:
            _drop(fb.bid)
        return
    if not fb.enabled:
        return
    fb.measured_active = bool(_measured is not None and _measured.active(loaded))
    b = sel._periodic._bufs.get(buf)
    if b is None:
        return
    st = b.sites.get(site)
    if st is None:
        return
    fs = _get_fs(sel, fb, buf, site, state)
    _intern(fs, selection)
    _push(sel, fb, buf, site, b, st, fs)


def sync_after_record(sel: Any, buf: Any, site: Any) -> None:
    if _sync is None:
        return
    fb = sel._hf_bufs.get(buf)
    if fb is None or not fb.enabled:
        return
    b = sel._periodic._bufs.get(buf)
    if b is None:
        return
    st = b.sites.get(site)
    fs = fb.sites.get(site)
    if st is None or fs is None:
        return
    _push(sel, fb, buf, site, b, st, fs)


def drop_selector(sel: Any) -> None:
    if _drop is None:
        return
    for fb in list(sel._hf_bufs.values()):
        _drop(fb.bid)
    sel._hf_bufs.clear()
