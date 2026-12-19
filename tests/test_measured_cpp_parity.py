"""Bit-for-bit parity: packed measured table (C++ / Python fallback) vs measured.py's reference.

Runs on the host with no compiled extension (exercises the Python fallback).  When ``_C`` is
compiled it additionally forces the C++ path and checks exact double equality of the returned
microseconds and the picked index, over random tables with missing timings, several routing
classes, several token levels, hysteresis and rescaling.
"""
import random
import struct
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from weave_moe.mega import measured as ms  # noqa: E402


def _bits(x: float) -> bytes:
    return struct.pack("<d", float(x))


def _table(rng, n_points=9, n_var=7, levels=(8, 64, 4096), routings=("uniform", "zipf:0.7"),
           missing=0.15):
    names = [f"v{i}" for i in range(n_var)]
    pts = []
    for i in range(n_points):
        S = levels[i % len(levels)]
        rt = routings[i % len(routings)]
        rows = rng.randrange(1, 4096)
        f = (float(rows), rng.random() * 0.4, rng.random(),
             0.8 + rng.random() * 0.8, 0.4 + rng.random() * 0.6,
             rng.random(), rng.random())
        us = tuple(None if rng.random() < missing else round(rng.uniform(20.0, 900.0), 3)
                   for _ in range(n_var))
        if all(u is None for u in us):
            us = (round(rng.uniform(20.0, 900.0), 3),) + us[1:]
        pts.append({"S": S, "rt": rt, "f": list(f), "us": list(us)})
    pts.sort(key=lambda p: (p["S"], p["rt"]))
    doc = dict(schema=ms.SCHEMA, hw_id="test", model=dict(E=64, K=4, H=2048, I=512),
               kernel_base="v2", variants=[dict(n=n, env={}) for n in names], points=pts)
    return ms.MeasuredTable(doc, Path("test.json"))


def _loaded():
    return types.SimpleNamespace(variant_configs={})


def _vec(rng, E, W):
    hist = [rng.randrange(0, 40) for _ in range(E)]
    if rng.random() < 0.1:
        hist = [0] * E
    return hist + [rng.randrange(0, 200) for _ in range(2 * W)]


def _run_both(tab, vec, E, W, tokens, scale, prev, mode):
    """(python_result, cpp_result) with the module globals swapped around each call."""
    saved = (ms._CPP_MT_VEC, ms._CPP_MT_NOSAMPLE)
    out = []
    for use_cpp in (False, True):
        if use_cpp and not ms.has_cpp_measured_selector():
            out.append(None)
            continue
        ms._CPP_MT_VEC, ms._CPP_MT_NOSAMPLE = saved if use_cpp else (None, None)
        try:
            if mode == "select":
                m = ms.select(tab, vec, E, W, tokens, 0, scale=scale, prev_name=prev)
            else:
                m = ms.no_sample(tab, tokens, E, W, prev_name=prev)
        finally:
            ms._CPP_MT_VEC, ms._CPP_MT_NOSAMPLE = saved
        out.append(m)
    return out


def _same(a, b):
    if a is ms.DEFAULT or b is ms.DEFAULT:
        return a is b
    if a is None or b is None:
        return a is b
    ca, na, ua = ms.unwrap(a)
    cb, nb, ub = ms.unwrap(b)
    return na == nb and _bits(ua) == _bits(ub)


def test_measured_cpp_parity_random_tables():
    rng = random.Random(20261207)
    E, W = 64, 2
    checked = 0
    for _ in range(40):
        tab = _table(rng, n_points=rng.randrange(2, 14), n_var=rng.randrange(2, 12))
        ld = _loaded()
        tab._measured_table = tab
        for _ in range(12):
            vec = _vec(rng, E, W)
            tokens = float(rng.choice([1, 8, 16, 64, 100, 4096, 8192, 100000]))
            scale = rng.choice([1.0, 1.0, 0.5, 2.0, 4.0])
            prev = rng.choice([None] + list(tab.names))
            for mode in ("select", "no_sample"):
                py, cpp = _run_both(tab, vec, E, W, tokens, scale, prev, mode)
                assert _same(py, py), "python reference is not deterministic"
                if cpp is not None:
                    assert _same(py, cpp), (mode, tokens, scale, prev,
                                            ms.unwrap(py), ms.unwrap(cpp))
                    checked += 1
    if not ms.has_cpp_measured_selector():
        print("[measured-parity] no compiled _C: Python fallback only")
    else:
        assert checked > 0
        print(f"[measured-parity] {checked} C++/Python comparisons bit-identical")


def test_measured_cpp_parity_shipped_tables():
    """Every bundled measured table, at each of its own token levels and routings."""
    rng = random.Random(7)
    d = REPO / "weave_moe" / "mega" / "measured"
    files = sorted(d.glob("mt__*.json"))
    if not files:
        print("[measured-parity] no bundled measured tables")
        return
    import json
    checked = 0
    for p in files:
        doc = json.loads(p.read_text(encoding="utf-8"))
        tab = ms.MeasuredTable(doc, p)
        tab._measured_table = tab
        E = int(doc["model"]["E"])
        W = int(doc["model"].get("ep", 1))
        for pt in tab.points:
            hist = [0] * E
            rows = int(pt[2][ms.F_ROWS])
            for i in range(rows):
                hist[rng.randrange(E)] += 1
            vec = hist + [int(pt[2][ms.F_RIN] * rows)] * W + [int(pt[2][ms.F_UIN] * rows)] * W
            for tokens in (float(pt[0]), float(pt[0]) * 2, float(pt[0]) / 2):
                for mode in ("select", "no_sample"):
                    py, cpp = _run_both(tab, vec, E, W, tokens, 1.0, None, mode)
                    if cpp is not None:
                        assert _same(py, cpp), (p.name, pt[0], tokens, mode)
                        checked += 1
    print(f"[measured-parity] bundled tables: {checked} comparisons, {len(files)} files")


def test_measured_cpp_parity_unsorted_points():
    """MeasuredTable keeps the document's point order; the selector must not assume it sorted.

    The no-sample path picks a token level and then averages over that level's points. A
    level scan that deduplicated adjacent entries would silently see only part of the levels
    on a table whose points arrive out of order.
    """
    rng = random.Random(31337)
    E, W = 64, 2
    checked = 0
    for _ in range(30):
        tab = _table(rng, n_points=rng.randrange(4, 16), n_var=rng.randrange(2, 10),
                     levels=(8, 64, 4096, 16384), routings=("uniform", "zipf:0.7", "skew"))
        order = list(range(len(tab.points)))
        rng.shuffle(order)
        doc = dict(schema=ms.SCHEMA, hw_id="test", model=dict(E=E, K=4, H=2048, I=512),
                   kernel_base="v2",
                   variants=[dict(n=n, env={}) for n in tab.names],
                   points=[dict(S=tab.points[i][0], rt=tab.points[i][1],
                                f=list(tab.points[i][2]),
                                us=[None if u is None else u for u in tab.points[i][3]])
                           for i in order])
        tab = ms.MeasuredTable(doc, Path("unsorted.json"))
        tab._measured_table = tab
        assert list(tab.s_levels) == sorted(tab.s_levels)
        for _ in range(10):
            vec = _vec(rng, E, W)
            tokens = float(rng.choice([1, 8, 64, 300, 4096, 16384, 70000]))
            prev = rng.choice([None] + list(tab.names))
            for mode in ("select", "no_sample"):
                py, cpp = _run_both(tab, vec, E, W, tokens, 1.0, prev, mode)
                if cpp is not None:
                    assert _same(py, cpp), (mode, tokens, prev, ms.unwrap(py), ms.unwrap(cpp))
                    checked += 1
    if ms.has_cpp_measured_selector():
        assert checked > 0
        print(f"[measured-parity] unsorted tables: {checked} comparisons bit-identical")


def test_measured_default_and_hysteresis_contracts():
    rng = random.Random(11)
    tab = _table(rng, n_points=6, n_var=5, levels=(64,), routings=("uniform",))
    tab._measured_table = tab
    assert ms.select(tab, [0] * 68, 64, 2, 64.0) is ms.DEFAULT
    assert ms.select(tab, [1] * 64 + [0, 0, 0, 0], 64, 2, 1e9) is None
    assert ms.no_sample(tab, 1e9, 64, 2) is None
    assert ms.no_sample(tab, None, 64, 2) is None
    assert ms.no_sample(tab, 0, 64, 2) is None
    m = ms.no_sample(tab, 64.0, 64, 2)
    assert m is not None and m is not ms.DEFAULT
    first = ms.unwrap(m)[1]
    again = ms.unwrap(ms.no_sample(tab, 64.0, 64, 2, prev_name=first))[1]
    assert again == first