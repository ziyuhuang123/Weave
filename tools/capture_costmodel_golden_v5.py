#!/usr/bin/env python3
"""Capture the frozen V5 unified Cost Model golden fixture from an unmodified tree.

Runs the *pre-refactor* implementation in ``weave_moe.mega.{hwmodel,sb_amd}`` over the
full matrix required by the acceptance contract:

    7 deploy profiles x 6 model shapes x 6 token counts x 3 routing patterns = 756 cases

For each case every legal candidate arm is evaluated on all ranks; the arm with the lowest
worst-rank time wins (``best_arm``), and the decomposition terms of that worst rank are
recorded with full IEEE-754 binary64 precision (``repr`` / JSON shortest round-trip):

    T_hot, T_reload, T_GEMM, T_pull, T_scat, T_head, T_tail, T_rank

The fixture also stores the 324 unique all-reduced routing vectors (108 for each of
EP2/EP4/EP8) so tests are fully self-contained and deterministic.
"""
from __future__ import annotations

import array
import bisect
import json
import random
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weave_moe.mega import costmodel as cm  # noqa: E402
from weave_moe.mega import hwmodel as hm  # noqa: E402
from weave_moe.mega import sb_amd as sb  # noqa: E402
from weave_moe.mega.features import reduce_routing_vec  # noqa: E402

OUT = ROOT / "tests" / "fixtures" / "costmodel_golden_v5.json"

MODELS = [
    ("qwen3.8-2.4t", 512, 10, 8192, 2048),
    ("qwen3.5-397b", 512, 10, 4096, 1024),
    ("qwen3.5-122b", 256, 8, 3072, 1024),
    ("qwen3.5-35b", 256, 8, 2048, 512),
    ("minimax-m3", 128, 4, 6144, 3072),
    ("dskv4-flash", 256, 6, 4096, 2048),
]
TOKENS = (16, 64, 1024, 2048, 8192, 16384)
ROUTINGS = ("uniform", "zipf:0.6", "zipf:1.2")

# (profile stem, hw_id, precision, ep, deploy-doc kernel_base selector)
PROFILES = [
    ("hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4__v2", "sm103_nvidia_b300_148sm_ep4", "fp8xfp4", 4, "v2"),
    ("hwmodel__sm103_nvidia_b300_148sm_ep4__fp4xfp4", "sm103_nvidia_b300_148sm_ep4", "fp4xfp4", 4, None),
    ("hwmodel__sm103_nvidia_b300_148sm_ep4__bf16", "sm103_nvidia_b300_148sm_ep4", "bf16", 4, None),
    ("hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2", "sm103_nvidia_b300_148sm_ep2", "fp8xfp4", 2, "v2"),
    ("hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8__v1", "sm90_nvidia_h20_78sm_ep8", "fp8xfp8", 8, "v1"),
    ("hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8", "sm90_nvidia_h20_78sm_ep8", "fp8xfp8", 8, None),
    ("hwmodel__gfx942_amd_instinct_mi308x_80cu_ep8__fp8xfp8", "gfx942_amd_instinct_mi308x_80cu_ep8", "fp8xfp8", 8, None),
]


def _bits(x: float) -> bytes:
    return struct.pack("<d", float(x))


def _routing_vec(E: int, K: int, W: int, S: int, routing: str) -> list[int]:
    """Deterministic global (S, K) routing -> all-reduced [hist(E), r_in(W), u_in(W)]."""
    epr = E // W
    hist = [0] * E
    r_in = [0] * W
    u_in = [0] * W
    tokens_per_rank = max(1, S // W)

    if routing == "uniform":
        for t in range(S):
            src = min(t // tokens_per_rank, W - 1)
            hit = set()
            base = (t * K) % E
            for j in range(K):
                x = (base + j) % E
                hist[x] += 1
                d = x // epr
                if d != src:
                    r_in[d] += 1
                    hit.add(d)
            for d in hit:
                u_in[d] += 1
        return hist + r_in + u_in

    alpha = float(routing.split(":", 1)[1])
    weights = [1.0 / ((e + 1) ** alpha) for e in range(E)]
    cdf = []
    acc = 0.0
    for w in weights:
        acc += w
        cdf.append(acc)
    rng = random.Random(20261214 + E * 131 + K * 17 + S * 7 + int(alpha * 1000))
    for t in range(S):
        src = min(t // tokens_per_rank, W - 1)
        chosen = set()
        while len(chosen) < K:
            x = bisect.bisect_left(cdf, rng.random() * acc)
            if x >= E:
                x = E - 1
            chosen.add(x)
        hit = set()
        for x in chosen:
            hist[x] += 1
            d = x // epr
            if d != src:
                r_in[d] += 1
                hit.add(d)
        for d in hit:
            u_in[d] += 1
    return hist + r_in + u_in


def _sb_rank_terms(v, f, dims, hp, hw):
    """Exact decomposition of HEAD sb_amd._rank_total (operation order preserved)."""
    if not isinstance(hp, sb.HwParams):
        hp = sb.HwParams.from_dict(hp.raw_doc or hp.to_dict())
    c = sb._variant_constants(v, dims, hp, hw)
    mean_rows = float(f.get("mean_rows", f["rows"]))
    routing = sb._feat_routing(f, v, mean_rows)
    n_act, rows, K1, K2, tiers, firsts, hot, u_in, _mr, r_in = routing
    adaptive = c["adaptive"]
    N1 = c["N1"]; N2 = c["N2"]; C = c["C"]; alpha = c["alpha"]; cold_w = c["cold_exp_w"]
    if adaptive:
        af1, ae1, af2, ae2 = c["ad_lut"]
        w_hot = 0.0; w_cold = 0.0; K = 0.0
        for t in range(5):
            nt = tiers[t]; ft = firsts[t]
            d1 = af1[t] - ae1[t]
            if d1 < 0.0: d1 = 0.0
            d2 = af2[t] - ae2[t]
            if d2 < 0.0: d2 = 0.0
            w_hot += nt * (ae1[t] * N1 + ae2[t] * N2)
            w_cold += ft * (d1 * N1 + d2 * N2)
            K += nt
    else:
        tf1, te1, tf2, te2 = c["fixed"]
        d1 = tf1 - te1
        if d1 < 0.0: d1 = 0.0
        d2 = tf2 - te2
        if d2 < 0.0: d2 = 0.0
        w_hot = K1 * te1 * N1 + K2 * te2 * N2
        w_cold = n_act * (d1 * N1 + d2 * N2)
        K = (2.0 * K1 + K2) / 3.0
    J = K * (N1 + N2)
    if J > 0.0:
        w_waves = J / C
        q_wave = sb._ceil_div(J, C) / w_waves
        f_wave = 1.0 + alpha * (q_wave - 1.0)
    else:
        f_wave = 1.0
    t_hot = ((w_hot + cold_w * w_cold) / C) * f_wave
    e_conc = n_act if n_act < c["e_conc_cap"] else c["e_conc_cap"]
    if e_conc > 0.0:
        p_miss = c["rho0"] * e_conc / (e_conc + c["kappa_norm"])
    else:
        p_miss = 0.0
    ex = K - n_act
    if ex < 0.0: ex = 0.0
    t_reload = ex * p_miss * c["t_wp"]
    t_mem = (n_act + ex * p_miss) * c["t_wp"] + rows * c["act_row"]
    t_comp_gemm = (t_hot + t_reload) * c["factor"]
    t_gemm = t_comp_gemm if t_comp_gemm >= t_mem else t_mem
    g_tot = t_gemm + c["epi_row"] * rows
    t_scat = c["scat_row"] * r_in
    head_cap = c["head_rows"]
    M_first = u_in if u_in < head_cap else head_cap
    head = c["t0"] + M_first * c["psi_head"]
    rem = u_in - M_first
    if rem < 0.0: rem = 0.0
    comm = rem * c["psi"]
    if c["owner"] == "epi":
        gmx = g_tot if g_tot >= t_scat else t_scat
        gmn = g_tot if g_tot < t_scat else t_scat
        comp = gmx + c["gamma_epi"] * gmn
    else:
        comp = g_tot + c["hoff"]
        comm = comm + t_scat
    mx = comp if comp >= comm else comm
    mn = comp if comp < comm else comm
    mid = mx + c["c_cont"] * mn
    tail = rows * c["combine_row"] + c["t_tail"]
    total = head + mid + tail
    assert _bits(total) == _bits(sb.predict_rank_terms(v, f, dims, hp, hw)["predicted_us"])
    return {
        "T_hot": float(t_hot), "T_reload": float(t_reload), "T_GEMM": float(t_gemm),
        "T_pull": float(rem * c["psi"]), "T_scat": float(t_scat), "T_head": float(head),
        "T_tail": float(tail), "T_rank": float(total),
    }


def _hw_terms(v, f, dims, hp, hw):
    terms = hm.predict_rank_terms(v, f, dims, hp, hw)
    return {
        "T_hot": float(terms["T_mma_tc"]),
        "T_reload": float(terms["T_store"]),
        "T_GEMM": float(terms["T_mma"]),
        "T_pull": float(terms["T_pull"]),
        "T_scat": float(terms["T_scat"]),
        "T_head": float(terms["T_head"]),
        "T_tail": float(terms["T_tail"]),
        "T_rank": float(terms["predicted_us"]),
    }


def main() -> int:
    profiles_dir = ROOT / "weave_moe" / "mega" / "profiles"
    routings: dict[str, list[int]] = {}
    cases = []
    checked_terms = 0
    for pname, hw_id, prec, ep, kb_sel in PROFILES:
        doc = json.loads((profiles_dir / f"{pname}.json").read_text(encoding="utf-8"))
        hw = cm.find_hw_profile(hw_id)
        assert hw is not None, hw_id
        hp = hm.HwParams.from_dict(doc)
        for mname, E, K, H, I in MODELS:
            dims = dict(E=E, K=K, H=H, I=I, mma_type=prec, ep=ep,
                        kernel_base=str(doc.get("kernel_base", "v1") or "v1"))
            variants = hm.filter_legal_variants(hm.variants_from_doc(doc), dims, hw.family)
            assert variants, (pname, mname)
            bms = tuple(hm._distinct_bms(variants))
            epr = E // ep
            for S in TOKENS:
                for routing in ROUTINGS:
                    key = f"{mname}|ep{ep}|{S}|{routing}"
                    vec = routings.get(key)
                    if vec is None:
                        vec = _routing_vec(E, K, ep, S, routing)
                        routings[key] = vec
                    rows = reduce_routing_vec(vec, E, ep, bms)
                    nb = len(bms)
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
                    best = None
                    for v in variants:
                        worst = None
                        for f in feats:
                            if hp.family == "cdna3":
                                t = _sb_rank_terms(v, f, dims, hp, hw)
                            else:
                                t = _hw_terms(v, f, dims, hp, hw)
                            if worst is None or t["T_rank"] > worst["T_rank"]:
                                worst = t
                        if best is None or worst["T_rank"] < best[1]["T_rank"]:
                            best = (v.name, worst)
                    arm, terms = best
                    cases.append({
                        "profile": pname,
                        "hw_id": hw_id,
                        "precision": prec,
                        "model": mname,
                        "E": E, "K": K, "H": H, "I": I, "ep": ep,
                        "mma_type": prec,
                        "kernel_base": dims["kernel_base"],
                        "S": S,
                        "routing": routing,
                        "routing_key": key,
                        "best_arm": arm,
                        "expected": terms,
                    })
                    checked_terms += 1
        print(f"captured {pname}: {len(cases)} cumulative cases", file=sys.stderr)

    doc = {
        "schema": "weave_costmodel_golden_v5/v1",
        "description": "Frozen V5 unified 4-step cost model golden, captured from HEAD 11198750",
        "fields": ["T_hot", "T_reload", "T_GEMM", "T_pull", "T_scat", "T_head", "T_tail", "T_rank"],
        "models": [{"name": m[0], "E": m[1], "K": m[2], "H": m[3], "I": m[4]} for m in MODELS],
        "tokens": list(TOKENS),
        "routings": list(ROUTINGS),
        "routing_vectors": routings,
        "cases": cases,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {len(cases)} cases, {len(routings)} routings, {checked_terms} terms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
