"""Pin 0-bit binary64 parity across all 756 frozen V5 Cost Model cases & 825,984 doubles."""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import capture_costmodel_golden_v5 as cap  # noqa: E402
from weave_moe.mega import costmodel as cm  # noqa: E402
from weave_moe.mega import hwmodel as hm  # noqa: E402
from weave_moe.mega import sb_amd as sb  # noqa: E402
from weave_moe.mega.features import reduce_routing_vec  # noqa: E402

GOLDEN = ROOT / "tests" / "fixtures" / "costmodel_golden_v5.json"
PROFILES = ROOT / "weave_moe" / "mega" / "profiles"

EXPECTED_GOLDEN_SHA256 = "7b4a82f30ae36421916953c4a1aa30e90d32a7e5f694f48d786de60cdf889ce5"
EXPECTED_GOLDEN_BYTES = 730665
EXPECTED_DOUBLES_COUNT = 825984
EXPECTED_DOUBLES_SHA256 = "71f26b138c9d4375a2746b541c94c778f09bcde1805bce043bebfdefac5026cb"


def _bits(x: float) -> bytes:
    return struct.pack("<d", float(x))


def _case_feats(vec, E: int, ep: int, bms):
    rows = reduce_routing_vec(vec, E, ep, bms)
    nb = len(bms)
    epr = E // ep
    feats = []
    for rk, r in enumerate(rows):
        feats.append(dict(
            experts=int(r[0]), rows=int(r[1]),
            k_tiles={bm: int(r[2 + i]) for i, bm in enumerate(bms)},
            r_in=int(r[2 + nb]), u_in=int(r[3 + nb]),
            hot_rows=int(r[4 + nb]),
            flat_rows=int(r[5 + nb]) if len(r) > 5 + nb else 0,
            plan_pad=int(r[6 + nb]) if len(r) > 6 + nb else 0,
            plan_tiles=int(r[7 + nb]) if len(r) > 7 + nb else 0,
            tiers=[int(r[8 + nb + i]) for i in range(5)] if len(r) >= 18 + nb else None,
            firsts=[int(r[13 + nb + i]) for i in range(5)] if len(r) >= 18 + nb else None,
            hist=[int(x) for x in vec[rk * epr:(rk + 1) * epr]],
        ))
    mean = sum(f["rows"] for f in feats) / max(1, len(feats))
    for f in feats:
        f["mean_rows"] = mean
    return feats


def test_frozen_golden_file_sha256_and_39_clean_profiles():
    raw = GOLDEN.read_bytes()
    assert len(raw) == EXPECTED_GOLDEN_BYTES
    assert hashlib.sha256(raw).hexdigest() == EXPECTED_GOLDEN_SHA256
    clean = [p.name for p in PROFILES.glob("*.json") if p.name.startswith(("hw__", "gemm__", "hwmodel__"))]
    assert len(clean) == 39


def test_756_cases_three_entries_and_825984_doubles_zero_bit_parity():
    doc = json.loads(GOLDEN.read_text(encoding="utf-8"))
    cases = doc["cases"]
    rv = doc["routing_vectors"]
    assert len(cases) == 756 and len(rv) == 324

    p_cache = {}
    t_cache = {}
    h = hashlib.sha256()
    n_doubles = 0

    for c in cases:
        pname = c["profile"]
        if pname not in p_cache:
            pdoc = json.loads((PROFILES / f"{pname}.json").read_text(encoding="utf-8"))
            hw = cm.find_hw_profile(c["hw_id"])
            assert hw is not None
            hp = hm.HwParams.from_dict(pdoc)
            sb_hp = sb.HwParams.from_dict(pdoc) if hp.family == "cdna3" else None
            p_cache[pname] = (pdoc, hw, hp, sb_hp)
        pdoc, hw, hp, sb_hp = p_cache[pname]
        dims = dict(E=c["E"], K=c["K"], H=c["H"], I=c["I"],
                    mma_type=c["mma_type"], ep=c["ep"], kernel_base=c["kernel_base"])
        tkey = (pname, c["model"])
        if tkey not in t_cache:
            vs = hm.filter_legal_variants(hm.variants_from_doc(pdoc), dims, hw.family)
            bms = tuple(hm._distinct_bms(vs))
            tbl = (sb.pack_hw_table(sb_hp, hw, vs, dims) if hp.family == "cdna3"
                   else hm.pack_hw_table(hp, hw, vs, dims))
            t_cache[tkey] = (vs, bms, tbl)
        vs, bms, tbl = t_cache[tkey]
        vec = rv[c["routing_key"]]
        feats = _case_feats(vec, c["E"], c["ep"], bms)

        # Entry 1: packed vector selector
        idx, us, _ = (sb.select_hw_table_vec(tbl, vec, c["E"], c["ep"]) if hp.family == "cdna3"
                      else hm.select_hw_table_vec(tbl, vec, c["E"], c["ep"]))
        assert tbl.names[idx] == c["best_arm"]
        assert _bits(us) == _bits(c["expected"]["T_rank"])

        # Entry 2 & 3: per-candidate, per-rank full 8-term binary64 check
        best = None
        for v in vs:
            worst = None
            for f in feats:
                if hp.family == "cdna3":
                    t = cap._sb_rank_terms(v, f, dims, sb_hp, hw)
                    vals = (t["T_hot"], t["T_reload"], t["T_GEMM"], t["T_pull"],
                            t["T_scat"], t["T_head"], t["T_tail"], t["T_rank"])
                else:
                    t = hm.predict_rank_terms(v, f, dims, hp, hw)
                    vals = (t["T_mma_tc"], t["T_store"], t["T_mma"], t["T_pull"],
                            t["T_scat"], t["T_head"], t["T_tail"], t["predicted_us"])
                h.update(struct.pack("<8d", *vals))
                n_doubles += 8
                if worst is None or vals[7] > worst[7]:
                    worst = vals
            if best is None or worst[7] < best[1][7]:
                best = (v.name, worst)
        assert best[0] == c["best_arm"]
        exp = c["expected"]
        for got, k in zip(best[1], ("T_hot", "T_reload", "T_GEMM", "T_pull", "T_scat", "T_head", "T_tail", "T_rank")):
            assert _bits(got) == _bits(exp[k])

    assert n_doubles == EXPECTED_DOUBLES_COUNT
    assert h.hexdigest() == EXPECTED_DOUBLES_SHA256
