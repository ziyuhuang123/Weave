"""Frozen V5 Cost Model golden parity: Python reference, packed table, and pure C++17 core.

All 756 cells (7 deploy profiles x 6 model shapes x 6 token counts x 3 routing
patterns) must reproduce ``tests/fixtures/costmodel_golden_v5.json`` with exact
IEEE-754 binary64 bit equality (``max_abs_diff == 0.0``) on B300, H20 and MI308X.
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from weave_moe.costmodel import model as cm  # noqa: E402
from weave_moe.mega.features import reduce_routing_vec  # noqa: E402

FIELDS = ("T_hot", "T_reload", "T_GEMM", "T_pull", "T_scat", "T_head", "T_tail", "T_rank")
GOLDEN = ROOT / "tests" / "fixtures" / "costmodel_golden_v5.json"

CXX_HARNESS = r'''
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include "csrc/common/routing_cost_core.hpp"

template <typename T>
static void read_n(FILE* f, std::vector<T>& v, size_t n) {
    v.resize(n);
    if (n && std::fread(v.data(), sizeof(T), n, f) != n) {
        std::fprintf(stderr, "short read\n"); std::exit(4);
    }
}
template <typename T>
static T read_one(FILE* f) {
    T v;
    if (std::fread(&v, sizeof(T), 1, f) != 1) { std::fprintf(stderr, "short read\n"); std::exit(4); }
    return v;
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    FILE* f = std::fopen(argv[1], "rb");
    FILE* g = std::fopen(argv[2], "wb");
    if (!f || !g) return 3;
    char magic[4];
    if (std::fread(magic, 1, 4, f) != 4) return 5;
    uint32_t ncases = read_one<uint32_t>(f);
    for (uint32_t ci = 0; ci < ncases; ++ci) {
        uint8_t kind = read_one<uint8_t>(f);
        int32_t n_var = read_one<int32_t>(f);
        int32_t world = read_one<int32_t>(f);
        int32_t row_stride = read_one<int32_t>(f);
        int32_t n_bm = read_one<int32_t>(f);
        int32_t default_idx = read_one<int32_t>(f);
        int32_t default_bm = read_one<int32_t>(f);
        int32_t hist_epr = read_one<int32_t>(f);
        double guard = read_one<double>(f);
        std::vector<int32_t> bms;
        read_n<int32_t>(f, bms, static_cast<size_t>(n_bm));
        int32_t plen = read_one<int32_t>(f);
        std::vector<double> params; read_n<double>(f, params, static_cast<size_t>(plen));
        int32_t mlen = read_one<int32_t>(f);
        std::vector<int32_t> meta; read_n<int32_t>(f, meta, static_cast<size_t>(mlen));
        int32_t alen = read_one<int32_t>(f);
        std::vector<double> adtab; read_n<double>(f, adtab, static_cast<size_t>(alen));
        int32_t rlen = read_one<int32_t>(f);
        std::vector<int64_t> rows; read_n<int64_t>(f, rows, static_cast<size_t>(rlen));
        std::vector<int64_t> hists;
        if (kind == 0) {
            int32_t hlen = read_one<int32_t>(f);
            read_n<int64_t>(f, hists, static_cast<size_t>(hlen));
        }
        WeaveSelectionTerms sel;
        // The ACTUAL production entry points, exercised on every golden cell.
        std::tuple<int, double, double> prod;
        if (kind == 0) {
            sel = weave_select_hw_terms(
                rows.data(), world, row_stride, n_bm, params.data(), meta.data(),
                adtab.data(), bms.data(), n_var, default_idx, default_bm, guard,
                hists.empty() ? nullptr : hists.data(), hist_epr);
            prod = select_hwmodel_core(
                rows.data(), world, row_stride, n_bm, params.data(), meta.data(),
                adtab.data(), bms.data(), n_var, default_idx, default_bm, guard,
                hists.empty() ? nullptr : hists.data(), hist_epr);
        } else {
            sel = weave_select_sb_terms(
                rows.data(), world, row_stride, n_bm, params.data(), meta.data(),
                adtab.data(), n_var, default_idx, default_bm, guard);
            prod = select_sb_amd_core(
                rows.data(), world, row_stride, n_bm, params.data(), meta.data(),
                adtab.data(), n_var, default_idx, default_bm, guard);
        }
        int32_t idx = sel.index;
        double out[8] = {sel.terms.T_hot, sel.terms.T_reload, sel.terms.T_GEMM,
                         sel.terms.T_pull, sel.terms.T_scat, sel.terms.T_head,
                         sel.terms.T_tail, sel.terms.T_rank};
        std::fwrite(&idx, sizeof(int32_t), 1, g);
        std::fwrite(out, sizeof(double), 8, g);
        int32_t pidx = std::get<0>(prod);
        double pus = std::get<1>(prod), pmargin = std::get<2>(prod);
        std::fwrite(&pidx, sizeof(int32_t), 1, g);
        std::fwrite(&pus, sizeof(double), 1, g);
        std::fwrite(&pmargin, sizeof(double), 1, g);
    }
    std::fclose(f);
    std::fclose(g);
    return 0;
}
'''


@pytest.fixture(scope="module")
def golden() -> Dict:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def _bits(x: float) -> bytes:
    return struct.pack("<d", float(x))


def _profile_ctx(pname: str, c: Dict, cache: Dict[str, Tuple]) -> Tuple:
    if pname not in cache:
        doc = json.loads((ROOT / "weave_moe" / "costmodel" / "profiles" / f"{pname}.json").read_text())
        hw = cm.find_hw_profile(c["hw_id"])
        assert hw is not None, c["hw_id"]
        cache[pname] = (doc, hw, cm.HwParams.from_dict(doc))
    return cache[pname]


def _build_cases(golden: Dict) -> Tuple[bytes, List[Dict]]:
    """Build the Python reference results and the binary workload for the C++ core."""
    rv = golden["routing_vectors"]
    profile_cache: Dict[str, Tuple] = {}
    table_cache: Dict[Tuple[str, str], Tuple] = {}
    table_results = []
    py_results = []
    blob = bytearray()
    blob.extend(b"WCM5")
    blob.extend(struct.pack("<I", len(golden["cases"])))
    for c in golden["cases"]:
        doc, hw, hp = _profile_ctx(c["profile"], c, profile_cache)
        dims = dict(E=c["E"], K=c["K"], H=c["H"], I=c["I"], mma_type=c["mma_type"],
                    ep=c["ep"], kernel_base=c["kernel_base"])
        variants = cm.filter_legal_variants(cm.variants_from_doc(doc), dims, hw.family)
        vec = rv[c["routing_key"]]
        bms = tuple(cm._distinct_bms(variants))
        rows = reduce_routing_vec(vec, c["E"], c["ep"], bms)
        nb = len(bms)
        epr = c["E"] // c["ep"]
        feats = []
        for rk, r in enumerate(rows):
            feats.append(dict(
                experts=int(r[0]), rows=int(r[1]),
                k_tiles={bm: int(r[2 + i]) for i, bm in enumerate(bms)},
                r_in=int(r[2 + nb]), u_in=int(r[3 + nb]), hot_rows=int(r[4 + nb]),
                flat_rows=int(r[5 + nb]), plan_pad=int(r[6 + nb]), plan_tiles=int(r[7 + nb]),
                tiers=[int(r[8 + nb + i]) for i in range(5)],
                firsts=[int(r[13 + nb + i]) for i in range(5)],
                hist=[int(x) for x in vec[rk * epr:(rk + 1) * epr]],
            ))
        mean = sum(f["rows"] for f in feats) / max(1, len(feats))
        for f in feats:
            f["mean_rows"] = mean
        best = None
        for v in variants:
            worst = None
            for f in feats:
                t = cm.predict_rank_terms(v, f, dims, hp, hw)
                if worst is None or t["T_rank"] > worst["T_rank"]:
                    worst = t
            if best is None or worst["T_rank"] < best[1]["T_rank"]:
                best = (v.name, worst)
        arm, terms = best
        py_results.append((arm, {k: float(terms[k]) for k in FIELDS}))

        key = (c["profile"], c["model"])
        if key not in table_cache:
            table_cache[key] = cm.pack_hw_table(hp, hw, variants, dims)
        table = table_cache[key]
        idx, us, _margin = cm.select_hw_table_vec(table, vec, c["E"], c["ep"], scale=1.0)
        table_results.append((table.names[idx], float(us)))

        # binary case for the C++ pure-core harness
        kind = 1 if table.layout == "tiered5" else 0
        default_idx = int(table.default_idx)
        hist_epr = epr if kind == 0 else 0
        blob.extend(struct.pack("<Biiiiiiid", kind, table.num_variants, c["ep"], len(rows[0]),
                                len(table.bms), default_idx, -1, hist_epr, 0.0))
        blob.extend(struct.pack(f"<{len(table.bms)}i", *table.bms))
        pbuf = list(table.params_buf)
        mmeta = list(table.meta_buf)
        adtab = list(table.adtab_buf)
        blob.extend(struct.pack("<i", len(pbuf)))
        blob.extend(struct.pack(f"<{len(pbuf)}d", *pbuf))
        blob.extend(struct.pack("<i", len(mmeta)))
        blob.extend(struct.pack(f"<{len(mmeta)}i", *mmeta))
        blob.extend(struct.pack("<i", len(adtab)))
        blob.extend(struct.pack(f"<{len(adtab)}d", *adtab))
        flat_rows = [int(x) for r in rows for x in r]
        blob.extend(struct.pack("<i", len(flat_rows)))
        blob.extend(struct.pack(f"<{len(flat_rows)}q", *flat_rows))
        if kind == 0:
            hists = [int(x) for x in vec[:c["E"]]]
            blob.extend(struct.pack("<i", len(hists)))
            blob.extend(struct.pack(f"<{len(hists)}q", *hists))
    return bytes(blob), {"python": py_results, "table": table_results}


def test_costmodel_golden_python_and_packed_table_0bit(golden):
    blob, results = _build_cases(golden)
    assert len(results["python"]) == len(golden["cases"]) == 756
    max_diff_py = 0.0
    max_diff_tbl = 0.0
    for i, (c, (arm, terms), (tarm, tus)) in enumerate(
            zip(golden["cases"], results["python"], results["table"])):
        exp = c["expected"]
        assert arm == c["best_arm"], (i, c["profile"], c["model"], c["S"], c["routing"], arm, c["best_arm"])
        for k in FIELDS:
            assert _bits(terms[k]) == _bits(exp[k]), (
                i, k, c["profile"], c["model"], c["S"], c["routing"], terms[k], exp[k])
            max_diff_py = max(max_diff_py, abs(terms[k] - exp[k]))
        assert tarm == c["best_arm"], (i, c["profile"], "table arm", tarm, c["best_arm"])
        assert _bits(tus) == _bits(exp["T_rank"]), (i, c["profile"], "table rank", tus, exp["T_rank"])
        max_diff_tbl = max(max_diff_tbl, abs(tus - exp["T_rank"]))
    assert max_diff_py == 0.0
    assert max_diff_tbl == 0.0


def test_costmodel_golden_cpp17_core_0bit(golden, tmp_path):
    blob, _results = _build_cases(golden)
    inp = tmp_path / "cases.bin"
    out = tmp_path / "out.bin"
    inp.write_bytes(blob)
    src = tmp_path / "harness.cpp"
    src.write_text(CXX_HARNESS, encoding="utf-8")
    exe = tmp_path / "harness"
    cmd = ["g++", "-O2", "-std=c++17", "-ffp-contract=off", "-I", str(ROOT), str(src), "-o", str(exe)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    run = subprocess.run([str(exe), str(inp), str(out)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    raw = out.read_bytes()
    case_size = 4 + 8 * 8 + 4 + 8 + 8
    assert len(raw) == len(golden["cases"]) * case_size
    max_diff = 0.0
    max_prod_diff = 0.0
    seen_platforms = set()
    for i, c in enumerate(golden["cases"]):
        off = i * case_size
        (idx,) = struct.unpack_from("<i", raw, off)
        vals = struct.unpack_from("<8d", raw, off + 4)
        pidx, pus, _pmargin = struct.unpack_from("<idd", raw, off + 4 + 64)
        exp = c["expected"]
        # Look up selected variant name from the packed table length/order.
        doc, hw, hp = _profile_ctx(c["profile"], c, {})
        dims = dict(E=c["E"], K=c["K"], H=c["H"], I=c["I"], mma_type=c["mma_type"],
                    ep=c["ep"], kernel_base=c["kernel_base"])
        variants = cm.filter_legal_variants(cm.variants_from_doc(doc), dims, hw.family)
        names = [v.name for v in variants]
        assert idx == names.index(c["best_arm"]), (i, c["profile"], idx, c["best_arm"])
        for k, got in zip(FIELDS, vals):
            assert _bits(got) == _bits(exp[k]), (
                i, k, c["profile"], c["model"], c["S"], c["routing"], got, exp[k])
            max_diff = max(max_diff, abs(got - exp[k]))
        # The production selector must agree with the decomposition path bit-for-bit:
        # they are one shared implementation, not two hand-written formulas.
        assert pidx == idx, (i, c["profile"], "production index", pidx, idx)
        assert _bits(pus) == _bits(exp["T_rank"]), (i, c["profile"], "production us", pus, exp["T_rank"])
        max_prod_diff = max(max_prod_diff, abs(pus - exp["T_rank"]))
        if c["profile"].startswith("hwmodel__sm103"):
            seen_platforms.add("B300")
        elif c["profile"].startswith("hwmodel__sm90"):
            seen_platforms.add("H20")
        elif c["profile"].startswith("hwmodel__gfx942"):
            seen_platforms.add("MI308X")
    assert max_diff == 0.0
    assert max_prod_diff == 0.0
    assert seen_platforms == {"B300", "H20", "MI308X"}


# ---------------------------------------------------------------------------
# All three Python feature entry paths must reproduce the frozen 11198750 golden.
# The refactor dropped "hist" from features_from_hists, which silently disabled the
# per-expert tile curve on that path; the packed vector path hid the regression.
# ---------------------------------------------------------------------------
def _routing_topk(E, K, W, S, routing):
    """The exact global (S, K) table the frozen routing vectors were captured from."""
    import bisect
    import random
    if routing == "uniform":
        return [[((t * K) % E + j) % E for j in range(K)] for t in range(S)]
    alpha = float(routing.split(":", 1)[1])
    weights = [1.0 / ((e + 1) ** alpha) for e in range(E)]
    cdf, acc = [], 0.0
    for w in weights:
        acc += w
        cdf.append(acc)
    rng = random.Random(20261214 + E * 131 + K * 17 + S * 7 + int(alpha * 1000))
    rows = []
    for _ in range(S):
        chosen = set()
        while len(chosen) < K:
            x = bisect.bisect_left(cdf, rng.random() * acc)
            chosen.add(min(x, E - 1))
        rows.append(sorted(chosen))
    return rows


def _vec_of(topk, E, W):
    epr = E // W
    S = len(topk)
    tpr = max(1, S // W)
    hist, r_in, u_in = [0] * E, [0] * W, [0] * W
    for t, row in enumerate(topk):
        src = min(t // tpr, W - 1)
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
    return hist + r_in + u_in


def _select_over_features(variants, feats, dims, hp, hw):
    best = None
    for v in variants:
        worst = None
        for f in feats:
            t = cm.predict_rank_terms(v, f, dims, hp, hw)
            if worst is None or t["T_rank"] > worst["T_rank"]:
                worst = t
        if best is None or worst["T_rank"] < best[1]["T_rank"]:
            best = (v.name, worst)
    return best


def test_costmodel_golden_all_three_entry_paths_0bit(golden):
    """features_from_topk / features_from_hists / packed vector: 0/756 changes each."""
    from weave_moe.mega.features import rows_to_feature_dicts

    rv = golden["routing_vectors"]
    pcache, tcache = {}, {}
    stats = {k: [0, 0] for k in ("topk", "hists", "rows", "packed")}
    for i, c in enumerate(golden["cases"]):
        doc, hw, hp = _profile_ctx(c["profile"], c, pcache)
        dims = dict(E=c["E"], K=c["K"], H=c["H"], I=c["I"], mma_type=c["mma_type"],
                    ep=c["ep"], kernel_base=c["kernel_base"])
        E, W, S, K = c["E"], c["ep"], c["S"], c["K"]
        epr = E // W
        vec = rv[c["routing_key"]]
        variants = cm.filter_legal_variants(cm.variants_from_doc(doc), dims, hw.family)
        bms = tuple(cm._distinct_bms(variants))
        rows = reduce_routing_vec(vec, E, W, bms)
        hists = [vec[r * epr:(r + 1) * epr] for r in range(W)]

        topk = _routing_topk(E, K, W, S, c["routing"])
        assert _vec_of(topk, E, W) == list(vec), (i, "routing reconstruction")
        f_topk = cm.features_from_topk(topk, E, W, bms)
        f_hists = cm.features_from_hists(hists, bms)
        # features_from_hists sees only the histogram: the remote-arrival counts come from
        # the all-reduced routing vector, exactly as the golden capture tool supplies them.
        nb = len(bms)
        for rk, r in enumerate(rows):
            f_hists[rk]["r_in"] = int(r[2 + nb])
            f_hists[rk]["u_in"] = int(r[3 + nb])
        # The packed row ABI carries no histogram; supply the per-rank slices explicitly.
        f_rows = rows_to_feature_dicts(rows, bms, rank_hists=hists)
        exp = c["expected"]
        for label, feats in (("topk", f_topk), ("hists", f_hists), ("rows", f_rows)):
            arm, terms = _select_over_features(variants, feats, dims, hp, hw)
            if arm != c["best_arm"]:
                stats[label][1] += 1
            if any(_bits(terms[k]) != _bits(exp[k]) for k in FIELDS):
                stats[label][0] += 1
        key = (c["profile"], c["model"])
        if key not in tcache:
            tcache[key] = cm.pack_hw_table(hp, hw, variants, dims)
        table = tcache[key]
        idx, us, _m = cm.select_hw_table_vec(table, vec, E, W, scale=1.0)
        if table.names[idx] != c["best_arm"]:
            stats["packed"][1] += 1
        if _bits(us) != _bits(exp["T_rank"]):
            stats["packed"][0] += 1
    assert stats == {"topk": [0, 0], "hists": [0, 0], "rows": [0, 0], "packed": [0, 0]}, stats


def test_features_from_hists_carries_hist(golden):
    """P0-01 regression: the per-expert tile curve needs the histogram on this path."""
    c = golden["cases"][0]
    vec = golden["routing_vectors"][c["routing_key"]]
    epr = c["E"] // c["ep"]
    hists = [vec[r * epr:(r + 1) * epr] for r in range(c["ep"])]
    feats = cm.features_from_hists(hists, (32, 64))
    assert all("hist" in f for f in feats)
    assert [f["hist"] for f in feats] == [list(map(int, h)) for h in hists]


# ---------------------------------------------------------------------------
# Edge cases the frozen 756-cell golden does not cover: a non-zero residual guard,
# exactly tied candidates, an explicit default candidate, an idle (0-token) rank and
# cross-EP worlds.  They are driven through the SAME production C++17 core and compared
# against the packed Python selector, so the frozen fixture stays byte-identical.
# ---------------------------------------------------------------------------
def _edge_case_blob(cases):
    blob = bytearray(b"WCM5")
    blob.extend(struct.pack("<I", len(cases)))
    for table, rows, hists, guard, default_bm in cases:
        kind = 1 if getattr(table, "layout", "") == "tiered5" else 0
        world = len(rows)
        epr = len(hists) // world if hists else 0
        blob.extend(struct.pack("<Biiiiiiid", kind, table.num_variants, world, len(rows[0]),
                                len(table.bms), int(table.default_idx), int(default_bm),
                                epr if kind == 0 else 0, float(guard)))
        blob.extend(struct.pack(f"<{len(table.bms)}i", *table.bms))
        for buf, fmt in ((table.params_buf, "d"), (table.meta_buf, "i"), (table.adtab_buf, "d")):
            seq = list(buf)
            blob.extend(struct.pack("<i", len(seq)))
            blob.extend(struct.pack(f"<{len(seq)}{fmt}", *seq))
        flat = [int(x) for r in rows for x in r]
        blob.extend(struct.pack("<i", len(flat)))
        blob.extend(struct.pack(f"<{len(flat)}q", *flat))
        if kind == 0:
            blob.extend(struct.pack("<i", len(hists)))
            blob.extend(struct.pack(f"<{len(hists)}q", *hists))
    return bytes(blob)


def test_cpp17_core_edge_cases_guard_ties_default_idle_and_cross_ep(golden, tmp_path):
    """Non-zero guard / ties / default candidate / idle rank / cross-EP: C++ == Python."""
    base = golden["cases"][0]
    doc, hw, hp = _profile_ctx(base["profile"], base, {})
    E, K, H, I = base["E"], base["K"], base["H"], base["I"]
    mma = base["mma_type"]

    cases, labels = [], []
    for ep in (2, 4, 8):
        dims = dict(E=E, K=K, H=H, I=I, mma_type=mma, ep=ep, kernel_base=base["kernel_base"])
        variants = cm.filter_legal_variants(cm.variants_from_doc(doc), dims, hw.family)
        if not variants:
            continue
        table = cm.pack_hw_table(hp, hw, variants, dims)
        bms = tuple(cm._distinct_bms(variants))
        epr = E // ep
        # Uniform routing makes every candidate's per-rank load identical -> exact ties.
        tie_vec = [3] * E + [0] * (2 * ep)
        # One idle rank: rank 0 carries every token, the others carry none.
        idle_vec = [0] * E + [0] * (2 * ep)
        idle_vec[:epr] = [6] * epr
        for label, vec in (("ties", tie_vec), ("idle_rank", idle_vec)):
            rows = reduce_routing_vec(vec, E, ep, bms)
            for guard in (0.0, 0.05):
                for default_bm in (-1, int(bms[0])):
                    cases.append((table, rows, [int(x) for x in vec[:E]], guard, default_bm))
                    labels.append(f"ep{ep}/{label}/guard{guard}/defbm{default_bm}")

    assert len(cases) >= 12, labels
    inp, out = tmp_path / "edge.bin", tmp_path / "edge_out.bin"
    inp.write_bytes(_edge_case_blob(cases))
    src, exe = tmp_path / "edge.cpp", tmp_path / "edge"
    src.write_text(CXX_HARNESS, encoding="utf-8")
    proc = subprocess.run(["g++", "-O2", "-std=c++17", "-ffp-contract=off",
                           "-I", str(ROOT), str(src), "-o", str(exe)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    run = subprocess.run([str(exe), str(inp), str(out)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    raw = out.read_bytes()
    case_size = 4 + 8 * 8 + 4 + 8 + 8
    assert len(raw) == len(cases) * case_size

    for i, ((table, rows, hists, guard, default_bm), label) in enumerate(zip(cases, labels)):
        off = i * case_size
        (idx,) = struct.unpack_from("<i", raw, off)
        pidx, pus, _pm = struct.unpack_from("<idd", raw, off + 4 + 64)
        world = len(rows)
        py_idx, py_us, _ = cm._select_hw_rows_py(
            table, rows, int(default_bm), float(guard),
            hists=hists, epr=len(hists) // world)
        assert pidx == idx, (label, "terms vs production index", idx, pidx)
        assert idx == py_idx, (label, "C++ vs Python index", idx, py_idx)
        assert _bits(pus) == _bits(py_us), (label, "C++ vs Python us", pus, py_us)
        assert pus > 0.0, label
