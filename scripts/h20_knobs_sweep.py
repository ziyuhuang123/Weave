#!/usr/bin/env python3
"""Single-knob sweep and coordinate-descent oracle search for all WEAVE_* knobs on H20 EP8."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


BM_ARMS: List[Tuple[str, Dict[str, str]]] = [
    ("h16", {"WEAVE_GEMM1_CONFIG": "16", "WEAVE_GEMM2_CONFIG": "16"}),
    ("h32", {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "32"}),
    ("h64", {"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64"}),
    ("h128", {"WEAVE_GEMM1_CONFIG": "128", "WEAVE_GEMM2_CONFIG": "128"}),
    ("h16x32", {"WEAVE_GEMM1_CONFIG": "16", "WEAVE_GEMM2_CONFIG": "32"}),
    ("h16x64", {"WEAVE_GEMM1_CONFIG": "16", "WEAVE_GEMM2_CONFIG": "64"}),
    ("h32x64", {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64"}),
    ("h32x128", {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "128"}),
]

DEFAULT_CELLS: List[Tuple[int, str]] = [
    (1024, "uniform"),
    (1024, "concentrated"),
    (1024, "zipf:1.5"),
    (16384, "uniform"),
    (16384, "concentrated"),
    (16384, "zipf:1.5"),
]

SWEEP_MODELS: Tuple[str, ...] = ("qwen3.8-2.4t", "minimax-m3", "qwen3.5-35b")


def _wave_split_candidates(e_local: int) -> List[Tuple[str, str]]:
    cands: List[Tuple[str, str]] = []
    for w in (4, 8, 16, 32, 64):
        if w <= e_local:
            cands.append((f"7-{w}", f"7-{w}"))
    for m in (5, 6):
        for epw in (4, 8, 16):
            if epw <= e_local:
                cands.append((f"{m}-{epw}", f"{m}-{epw}"))
    return cands


def _build_knob_groups(base_env: Dict[str, str], fused_env: Dict[str, str],
                       e_local: int, include_rg_sanity: bool) -> List[Dict[str, Any]]:
    comm_smem = {**base_env, "WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "smem"}
    comm_hbm = {**base_env, "WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "hbm"}
    groups: List[Dict[str, Any]] = [
        {
            "knob": "SCATTER_OWNER_STAGING",
            "anchor_name": "base(epilogue_only+reg)",
            "anchor_env": dict(base_env),
            "cands": [
                ("comm_only+smem", dict(comm_smem)),
                ("comm_only+hbm", dict(comm_hbm)),
            ],
        },
        {
            "knob": "DISPATCH_WARPS",
            "anchor_name": "base(auto)",
            "anchor_env": dict(base_env),
            "cands": [
                ("dw4", {**base_env, "WEAVE_DISPATCH_WARPS": "4"}),
                ("dw8", {**base_env, "WEAVE_DISPATCH_WARPS": "8"}),
            ],
        },
        {
            "knob": "SCATTER_WARPS",
            "anchor_name": "comm_smem(auto)",
            "anchor_env": dict(comm_smem),
            "cands": [
                ("sw4", {**comm_smem, "WEAVE_SCATTER_WARPS": "4"}),
                ("sw8", {**comm_smem, "WEAVE_SCATTER_WARPS": "8"}),
            ],
        },
        {
            "knob": "DISPATCH_ACTIVE_SMS",
            "anchor_name": "base(78)",
            "anchor_env": dict(base_env),
            "cands": [
                (f"d{d}", {**base_env, "WEAVE_DISPATCH_ACTIVE_SMS": str(d)})
                for d in (16, 32, 48, 64)
            ],
        },
        {
            "knob": "SCATTER_ACTIVE_SMS",
            "anchor_name": "comm_hbm(78)",
            "anchor_env": dict(comm_hbm),
            "cands": [
                (f"k{k}", {**comm_hbm, "WEAVE_SCATTER_ACTIVE_SMS": str(k)})
                for k in (16, 32, 48, 64)
            ],
        },
        {
            "knob": "CU_WAVE_SPLIT",
            "anchor_name": "fused_base(auto)",
            "anchor_env": dict(fused_env),
            "cands": [
                (lbl, {**fused_env, "WEAVE_CU_WAVE_SPLIT": val})
                for lbl, val in _wave_split_candidates(e_local)
            ],
        },
        {
            "knob": "V_HEAD",
            "anchor_name": "base(auto)",
            "anchor_env": dict(base_env),
            "cands": [
                (f"vh{vh}", {**base_env, "WEAVE_V_HEAD": str(vh)})
                for vh in (1, 64, 256, 512, 780, 1559, 4096)
            ],
        },
        {
            "knob": "REG_PULL_BYTES",
            "anchor_name": "base(unset_tma_fast)",
            "anchor_env": dict(base_env),
            "cands": [
                ("rp0", {**base_env, "WEAVE_REG_PULL_BYTES": "0"}),
                ("rp1024", {**base_env, "WEAVE_REG_PULL_BYTES": "1024"}),
                ("rp2048", {**base_env, "WEAVE_REG_PULL_BYTES": "2048"}),
                ("rp4096", {**base_env, "WEAVE_REG_PULL_BYTES": "4096"}),
            ],
        },
        {
            "knob": "DEDUP_MODE",
            "anchor_name": "base(1_on)",
            "anchor_env": dict(base_env),
            "cands": [
                ("dedup0", {**base_env, "WEAVE_DEDUP_MODE": "0"}),
            ],
        },
    ]
    if include_rg_sanity:
        groups.append({
            "knob": "READY_GROUP_SIZE_SANITY",
            "anchor_name": "base(unset)",
            "anchor_env": dict(base_env),
            "cands": [
                ("rg4", {**base_env, "WEAVE_READY_GROUP_SIZE": "4"}),
            ],
        })
    return groups


def _w5_reference_arms(d_l0: int) -> List[Tuple[str, Dict[str, str]]]:
    from weave_moe.mega.config import SCATTER_COMM, SCATTER_EPI
    arms: List[Tuple[str, Dict[str, str]]] = [
        ("h16", {"WEAVE_GEMM1_CONFIG": "16", "WEAVE_GEMM2_CONFIG": "16"}),
        ("h32", {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "32"}),
        ("h32x64", {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64"}),
        ("h64", {"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64"}),
        ("h128", {"WEAVE_GEMM1_CONFIG": "128", "WEAVE_GEMM2_CONFIG": "128"}),
        ("h32x64+comm", {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64", **SCATTER_COMM}),
        ("h64+comm", {"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64", **SCATTER_COMM}),
        ("h128+comm", {"WEAVE_GEMM1_CONFIG": "128", "WEAVE_GEMM2_CONFIG": "128", **SCATTER_COMM}),
        ("h64+epi", {"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64", **SCATTER_EPI}),
        ("h64+dw8", {"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64", "WEAVE_DISPATCH_WARPS": "8"}),
    ]
    if d_l0 > 0:
        arms.append((f"h64+d{d_l0}", {"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64",
                                      "WEAVE_DISPATCH_ACTIVE_SMS": str(d_l0)}))
    return arms


def _env_key(env: Dict[str, str]) -> str:
    return ";".join(f"{k}={env[k]}" for k in sorted(env))


def _coord_axis_options(axis: str, state: Dict[str, str], e_local: int) -> List[Tuple[str, Dict[str, str]]]:
    """Return candidate states when varying a single coordinate `axis` from `state`."""
    out: List[Tuple[str, Dict[str, str]]] = []
    is_fused = state.get("WEAVE_GEMM1_CONFIG") == state.get("WEAVE_GEMM2_CONFIG")
    if axis == "BM":
        for name, bm_env in BM_ARMS:
            cand = dict(state)
            cand.update(bm_env)
            # CU_WAVE_SPLIT only runs on fused kernels; drop it when testing decoupled BM pairs.
            if bm_env["WEAVE_GEMM1_CONFIG"] != bm_env["WEAVE_GEMM2_CONFIG"]:
                cand.pop("WEAVE_CU_WAVE_SPLIT", None)
            out.append((name, cand))
    elif axis == "SCATTER_OWNER_STAGING":
        for lbl, patch in (
            ("epilogue+reg", {}),
            ("comm+smem", {"WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "smem"}),
            ("comm+smem+sw8", {"WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "smem", "WEAVE_SCATTER_WARPS": "8"}),
            ("comm+hbm", {"WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "hbm"}),
        ):
            cand = dict(state)
            cand.pop("WEAVE_SCATTER_OWNER", None)
            cand.pop("WEAVE_SCATTER_STAGING", None)
            cand.pop("WEAVE_SCATTER_WARPS", None)
            cand.pop("WEAVE_SCATTER_ACTIVE_SMS", None)
            cand.update(patch)
            out.append((lbl, cand))
    elif axis == "DISPATCH_WARPS":
        for lbl, val in (("auto", None), ("4", "4"), ("8", "8")):
            cand = dict(state)
            if val is None:
                cand.pop("WEAVE_DISPATCH_WARPS", None)
            else:
                cand["WEAVE_DISPATCH_WARPS"] = val
            out.append((f"dw_{lbl}", cand))
    elif axis == "SCATTER_WARPS":
        if state.get("WEAVE_SCATTER_OWNER") != "comm_only":
            return []
        for lbl, val in (("auto", None), ("4", "4"), ("8", "8")):
            cand = dict(state)
            if val is None:
                cand.pop("WEAVE_SCATTER_WARPS", None)
            else:
                cand["WEAVE_SCATTER_WARPS"] = val
            out.append((f"sw_{lbl}", cand))
    elif axis == "DISPATCH_ACTIVE_SMS":
        for lbl, val in (("78", None), ("16", "16"), ("32", "32"), ("48", "48"), ("64", "64")):
            cand = dict(state)
            if val is None:
                cand.pop("WEAVE_DISPATCH_ACTIVE_SMS", None)
            else:
                cand["WEAVE_DISPATCH_ACTIVE_SMS"] = val
            out.append((f"d_{lbl}", cand))
    elif axis == "SCATTER_ACTIVE_SMS":
        if state.get("WEAVE_SCATTER_STAGING") != "hbm":
            return []
        for lbl, val in (("78", None), ("16", "16"), ("32", "32"), ("48", "48"), ("64", "64")):
            cand = dict(state)
            if val is None:
                cand.pop("WEAVE_SCATTER_ACTIVE_SMS", None)
            else:
                cand["WEAVE_SCATTER_ACTIVE_SMS"] = val
            out.append((f"k_{lbl}", cand))
    elif axis == "CU_WAVE_SPLIT":
        if not is_fused:
            return []
        cand0 = dict(state)
        cand0.pop("WEAVE_CU_WAVE_SPLIT", None)
        out.append(("auto", cand0))
        for lbl, val in _wave_split_candidates(e_local):
            cand = dict(state)
            cand["WEAVE_CU_WAVE_SPLIT"] = val
            out.append((lbl, cand))
    elif axis == "V_HEAD":
        cand0 = dict(state)
        cand0.pop("WEAVE_V_HEAD", None)
        out.append(("auto", cand0))
        for vh in (1, 64, 256, 512, 780, 1559, 4096):
            cand = dict(state)
            cand["WEAVE_V_HEAD"] = str(vh)
            out.append((f"vh{vh}", cand))
    elif axis == "REG_PULL_BYTES":
        cand0 = dict(state)
        cand0.pop("WEAVE_REG_PULL_BYTES", None)
        out.append(("unset", cand0))
        for rp in ("0", "1024", "2048", "4096"):
            cand = dict(state)
            cand["WEAVE_REG_PULL_BYTES"] = rp
            out.append((f"rp{rp}", cand))
    elif axis == "DEDUP_MODE":
        cand1 = dict(state)
        cand1.pop("WEAVE_DEDUP_MODE", None)
        cand0 = dict(state)
        cand0["WEAVE_DEDUP_MODE"] = "0"
        out.extend([("dedup1", cand1), ("dedup0", cand0)])
    return out


def worker(local_rank: int, args):
    import torch
    import torch.distributed as dist
    from weave_moe.utils.dist import init_dist
    from weave_moe.mega import config as cfgmod
    from weave_moe.mega import costmodel as cm
    from weave_moe.mega import fingerprint as fp
    from weave_moe.mega import workload as wl_mod

    rank, world, group = init_dist(local_rank, args.num_processes)
    for k in cfgmod.manual_env_keys():
        os.environ.pop(k, None)
    hw = fp.query_fingerprint(world)
    fam = hw.family
    mma = fp.default_mma_type(fam)
    log = print if rank == 0 else (lambda *a, **k: None)
    hwp = cm.load_hw_profile(args.hw_profile) if args.hw_profile else None
    d_l0 = hwp.dispatch_active_sms(4) if (hwp and hwp.b_in_gbps.get("4")) else 0

    E, K, H, I = fp.MODEL_PRESETS[args.model]
    e_local = E // world
    row_bytes = cfgmod.act_row_bytes(H, mma)
    s_max = max(args.buffer_s, max(s for s, _ in DEFAULT_CELLS))
    wl = wl_mod.MoEWorkload(group, hw, E, K, H, I, mma, (s_max + world - 1) // world, seed=args.seed)
    timer = wl_mod.Timer(wl, "eager", rounds=args.rounds)

    def guard_env(env: Dict[str, str], ref: torch.Tensor, rows_ref: torch.Tensor) -> Tuple[bool, float, bool, str]:
        why_static = cfgmod.static_legal(env, fam, ep=world, row_bytes=row_bytes)
        if why_static:
            return False, 0.0, False, f"static_legal: {why_static}"
        ok, cos_v, fin_v, why = 1.0, 0.0, False, ""
        try:
            wl.y.zero_()
            wl.launch(config=env)
            torch.cuda.synchronize()
            cos_v = wl_mod._cos(wl.y[:rows_ref.numel()], ref)
            fin_v = bool(torch.isfinite(wl.y).all())
            if not (fin_v and cos_v > args.cos_gate):
                ok = 0.0
                why = f"accuracy cos={cos_v:.5f} finite={fin_v}"
        except Exception as exc:
            ok = 0.0
            why = f"{type(exc).__name__}: {str(exc)[:220]}"
        all_ok = wl_mod._all_reduce_scalar(ok, "min", group) >= 1.0
        min_cos = wl_mod._all_reduce_scalar(cos_v, "min", group)
        if not all_ok and not why:
            why = "failed on another rank"
        return all_ok, min_cos, fin_v, why

    def filter_and_measure(named_envs: List[Tuple[str, Dict[str, str]]],
                           ref: torch.Tensor, rows_ref: torch.Tensor,
                           dedup: bool = True) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        legal: List[Tuple[str, Dict[str, str], float]] = []
        skipped: Dict[str, Dict[str, Any]] = {}
        seen: Dict[str, str] = {}
        aliases: Dict[str, str] = {}
        for name, env in named_envs:
            ek = _env_key(env)
            if dedup and ek in seen:
                aliases[name] = seen[ek]
                continue
            ok, cos_v, fin_v, why = guard_env(env, ref, rows_ref)
            if ok:
                legal.append((name, env, cos_v))
                seen[ek] = name
            else:
                skipped[name] = dict(name=name, env=env, ok=False, cos=round(cos_v, 6), reason=why)
                log(f"    [skip] {name}: {why}")
        results: List[Dict[str, Any]] = []
        if legal:
            times = timer.measure_set([e for _, e, _ in legal])
            by_name = {}
            for (name, env, cos_v), us in zip(legal, times):
                rec = dict(name=name, env=env, ok=True, cos=round(cos_v, 6), us=round(us, 3))
                results.append(rec)
                by_name[name] = rec
            for aname, cname in aliases.items():
                rec = dict(by_name[cname], name=aname, alias_of=cname)
                results.append(rec)
        return results, skipped

    sweep_cells: List[Dict[str, Any]] = []
    coord_cells: List[Dict[str, Any]] = []

    coord_axes = [x.strip() for x in args.coord_axes.split(",") if x.strip()]

    for cell_idx, (s_global, routing) in enumerate(DEFAULT_CELLS):
        wl.set_inputs(s_global, routing)
        timer.drop()
        rows_ref = torch.arange(min(64, wl.tokens), device="cuda")
        ref = wl.reference_rows(rows_ref)
        log(f"\n[{args.model}] Cell {cell_idx + 1}/{len(DEFAULT_CELLS)}: S={s_global} routing={routing}")

        # Stage A: BM baseline + compiled_default
        bm_named = list(BM_ARMS) + [("compiled_default", {})]
        bm_res, bm_skip = filter_and_measure(bm_named, ref, rows_ref, dedup=False)
        bm_only = [r for r in bm_res if r["name"] != "compiled_default"]
        fused_only = [r for r in bm_only if r["env"]["WEAVE_GEMM1_CONFIG"] == r["env"]["WEAVE_GEMM2_CONFIG"]]
        best_bm = min(bm_only, key=lambda r: r["us"])
        best_fused = min(fused_only, key=lambda r: r["us"])
        comp_def = next((r for r in bm_res if r["name"] == "compiled_default"), None)
        log("  Stage A BM: " + " ".join(f"{r['name']}={r['us']:.1f}" for r in bm_res) +
            f" | base={best_bm['name']}({best_bm['us']:.1f})")

        # Stage B: single-knob sweep
        knob_results: List[Dict[str, Any]] = []
        if args.mode in ("sweep", "both"):
            groups = _build_knob_groups(best_bm["env"], best_fused["env"], e_local,
                                        include_rg_sanity=(cell_idx == 0))
            for grp in groups:
                named = [(grp["anchor_name"], grp["anchor_env"])] + grp["cands"]
                res, sk = filter_and_measure(named, ref, rows_ref, dedup=False)
                anchor_us = res[0]["us"] if res else None
                arms_out = []
                for r in res:
                    delta_pct = round((r["us"] - anchor_us) / anchor_us * 100.0, 3) if anchor_us else None
                    arms_out.append({**r, "delta_pct": delta_pct})
                for sk_name, sk_info in sk.items():
                    arms_out.append(sk_info)
                knob_results.append({
                    "knob": grp["knob"],
                    "anchor": grp["anchor_name"],
                    "anchor_us": anchor_us,
                    "arms": arms_out,
                })
                summary_str = " ".join(
                    f"{a['name']}={a['us']:.1f}({a['delta_pct']:+.2f}%)"
                    for a in arms_out if a.get("ok") and a["name"] != grp["anchor_name"]
                )
                log(f"  {grp['knob']:22s} [anchor={anchor_us:.1f}]: {summary_str}")

            sweep_cells.append({
                "S": s_global,
                "routing": routing,
                "bm_arms": bm_res,
                "bm_skipped": list(bm_skip.values()),
                "base_bm": best_bm["name"],
                "base_bm_us": best_bm["us"],
                "base_fused_bm": best_fused["name"],
                "base_fused_bm_us": best_fused["us"],
                "compiled_default_us": comp_def["us"] if comp_def else None,
                "knobs": knob_results,
            })

        # Stage C: coordinate descent
        if args.mode in ("coord", "both"):
            incumbent_env = dict(best_bm["env"])
            incumbent_name = best_bm["name"]
            trace: List[Dict[str, Any]] = []
            for p_idx in range(args.max_passes):
                changed = False
                for axis in coord_axes:
                    cands = _coord_axis_options(axis, incumbent_env, e_local)
                    if not cands:
                        continue
                    # Always put current incumbent first as anchor in the same palindromic window
                    inc_key = _env_key(incumbent_env)
                    ordered: List[Tuple[str, Dict[str, str]]] = [("incumbent", dict(incumbent_env))]
                    seen_keys = {inc_key}
                    for lbl, env in cands:
                        ek = _env_key(env)
                        if ek not in seen_keys:
                            seen_keys.add(ek)
                            ordered.append((lbl, env))
                    if len(ordered) <= 1:
                        continue
                    res, sk = filter_and_measure(ordered, ref, rows_ref, dedup=False)
                    if not res:
                        continue
                    inc_rec = res[0]
                    best_rec = min(res, key=lambda r: r["us"])
                    gain_pct = (inc_rec["us"] - best_rec["us"]) / inc_rec["us"] * 100.0
                    accepted = (best_rec["name"] != "incumbent") and (gain_pct >= args.coord_min_gain_pct)
                    trace.append({
                        "pass": p_idx + 1,
                        "axis": axis,
                        "incumbent_us": inc_rec["us"],
                        "best_label": best_rec["name"],
                        "best_us": best_rec["us"],
                        "gain_pct": round(gain_pct, 3),
                        "accepted": accepted,
                        "arms": res,
                        "skipped": list(sk.values()),
                    })
                    log(f"  [coord p{p_idx + 1}] {axis:22s}: inc={inc_rec['us']:.1f} best={best_rec['name']}({best_rec['us']:.1f}, -{gain_pct:.2f}%) accept={accepted}")
                    if accepted:
                        incumbent_env = dict(best_rec["env"])
                        incumbent_name = f"{incumbent_name}+{axis}={best_rec['name']}"
                        changed = True
                if not changed:
                    break

            # Final head-to-head palindromic verification: extended_oracle vs W5/W3 variants vs compiled_default
            w5_arms = _w5_reference_arms(d_l0)
            verify_named: List[Tuple[str, Dict[str, str]]] = [("extended_oracle", incumbent_env)]
            verify_named.extend(w5_arms)
            verify_named.append(("compiled_default", {}))
            vres, vskip = filter_and_measure(verify_named, ref, rows_ref, dedup=True)
            ext_rec = next(r for r in vres if r["name"] == "extended_oracle")
            w5_recs = [r for r in vres if r["name"] not in ("extended_oracle", "compiled_default")]
            w5_best = min(w5_recs, key=lambda r: r["us"])
            cdef_rec = next((r for r in vres if r["name"] == "compiled_default"), None)
            all_best = min(vres, key=lambda r: r["us"])
            log(f"  [verify] ext_oracle={ext_rec['us']:.1f} vs w5_oracle={w5_best['name']}({w5_best['us']:.1f}, speedup={w5_best['us']/ext_rec['us']:.4f}x) vs compiled_default={cdef_rec['us']:.1f}")
            coord_cells.append({
                "S": s_global,
                "routing": routing,
                "extended_oracle_env": incumbent_env,
                "extended_oracle_us": ext_rec["us"],
                "w5_oracle_arm": w5_best["name"],
                "w5_oracle_us": w5_best["us"],
                "speedup_vs_w5_oracle": round(w5_best["us"] / ext_rec["us"], 5),
                "compiled_default_us": cdef_rec["us"] if cdef_rec else None,
                "speedup_vs_compiled_default": round(cdef_rec["us"] / ext_rec["us"], 5) if cdef_rec else None,
                "verify_best_arm": all_best["name"],
                "verify_best_us": all_best["us"],
                "verify_arms": vres,
                "verify_skipped": list(vskip.values()),
                "trace": trace,
            })

    if rank == 0:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = dict(model=args.model, dims=dict(E=E, K=K, H=H, I=I), ep=world, hw_id=hw.hw_id,
                    rounds=args.rounds, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        if sweep_cells:
            p = out_dir / f"sweep_{args.model}.json"
            p.write_text(json.dumps(dict(meta, cells=sweep_cells), indent=1) + "\n", encoding="utf-8")
            log(f"[wrote] {p}")
        if coord_cells:
            p = out_dir / f"coord_{args.model}.json"
            p.write_text(json.dumps(dict(meta, coord_axes=coord_axes, cells=coord_cells), indent=1) + "\n", encoding="utf-8")
            log(f"[wrote] {p}")

    dist.barrier(group=group)
    del wl
    dist.destroy_process_group()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=SWEEP_MODELS)
    ap.add_argument("--mode", choices=("sweep", "coord", "both"), default="sweep")
    ap.add_argument("--num-processes", type=int, default=8)
    ap.add_argument("--hw-profile", default="")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--buffer-s", type=int, default=16384)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--cos-gate", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--max-passes", type=int, default=4)
    ap.add_argument("--coord-min-gain-pct", type=float, default=0.3)
    ap.add_argument("--coord-axes", default="BM,SCATTER_OWNER_STAGING,DISPATCH_WARPS,SCATTER_WARPS,DISPATCH_ACTIVE_SMS,SCATTER_ACTIVE_SMS,CU_WAVE_SPLIT,V_HEAD,REG_PULL_BYTES,DEDUP_MODE")
    args = ap.parse_args(argv)
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=args.num_processes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
