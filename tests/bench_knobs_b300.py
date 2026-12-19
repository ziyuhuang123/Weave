#!/usr/bin/env python3
"""B300 EP4 full WEAVE_* knob sweep and coordinate-descent optimizer.

Modes:
  --mode sweep   For each (S, routing) cell, find best pure-BM baseline, then sweep
                 every legal WEAVE_* knob value in paired palindromic 3-round windows.
  --mode coord   Coordinate descent over all significant knobs per cell to find the
                 extended oracle, then run a head-to-head comparison against W3 oracle,
                 best pure-BM, and compiled_default in one palindromic window.
  --selftest     Pure-Python unit check of candidate generation (no torch / GPU).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO = Path(os.environ.get("WEAVE_REPO_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))

# 9 pure-BM tuples (W3's 8 BLACKWELL_TUPLES + bm256)
BM_LADDER: List[Tuple[str, str, str]] = [
    ("bm16", "16:8:256", "16:8:256"),
    ("bm32", "32:16:128", "32:16:128"),
    ("bm64", "64:16:128", "64:16:128"),
    ("bm80", "80:8:128:0:2", "80:8:128:0:2"),
    ("bm96", "96:16", "96:8"),
    ("bm128", "128:32:128:0:1", "128:32:128:0:1"),
    ("bm192", "192:32", "192:32"),
    ("bm240", "240:24", "240:8"),
    ("bm256", "256:32", "256:32"),
]

BM_MAP: Dict[str, Tuple[str, str]] = {n: (g1, g2) for n, g1, g2 in BM_LADDER}

DECOUPLED_PAIRS: List[Tuple[str, str, str]] = [
    ("dec_64x128", "64:16:128", "128:32:128:0:1"),
    ("dec_128x64", "128:32:128:0:1", "64:16:128"),
    ("dec_64x192", "64:16:128", "192:32"),
    ("dec_192x64", "192:32", "64:16:128"),
    ("dec_128x256", "128:32:128:0:1", "256:32"),
    ("dec_256x128", "256:32", "128:32:128:0:1"),
]


def parse_tuple(cfg: str) -> Tuple[int, int, int, int, int]:
    parts = [int(x) for x in str(cfg).split(":")]
    while len(parts) < 5:
        parts.append(0)
    return tuple(parts[:5])  # bm, store_bm, bk, stages, epi


def format_tuple(bm: int, store_bm: int, bk: int, stages: int, epi: int) -> str:
    return f"{bm}:{store_bm}:{bk}:{stages}:{epi}"


def default_store_bm(bm: int) -> Tuple[int, int]:
    if bm in BM_MAP:
        pass
    if bm <= 16:
        return (8, 8)
    if bm <= 64:
        return (16, 16)
    if bm == 80:
        return (8, 8)
    if bm == 96:
        return (16, 8)
    if bm <= 192:
        return (32, 32)
    if bm == 240:
        return (24, 8)
    return (32, 32)


def gemm_subfield_arms(base_g1: str, base_g2: str) -> Tuple[List[Tuple[str, Dict[str, str]]], List[Tuple[str, Dict[str, str]]]]:
    """Generate legal GEMM1/2 subfield variations around (base_g1, base_g2)."""
    bm1, s1, bk1, st1, epi1 = parse_tuple(base_g1)
    bm2, s2, bk2, st2, epi2 = parse_tuple(base_g2)
    if s1 == 0 or s2 == 0:
        ds1, ds2 = default_store_bm(bm1)
        if s1 == 0:
            s1 = ds1
        if s2 == 0:
            s2 = ds2
    bk_eff = bk1 or bk2 or (256 if bm1 <= 16 else 128)
    epi_eff = epi1 or epi2 or (2 if bm1 in (80, 96, 240) else 1)

    group_a: List[Tuple[str, Dict[str, str]]] = []
    # BK toggle
    alt_bk = 256 if bk_eff == 128 else 128
    group_a.append((f"bk{alt_bk}", {
        "WEAVE_GEMM1_CONFIG": format_tuple(bm1, s1, alt_bk, st1, epi_eff),
        "WEAVE_GEMM2_CONFIG": format_tuple(bm2, s2, alt_bk, st2, epi_eff),
    }))
    # EPI stages (SM103 clamps epi>=2 to 1 at BM=128)
    for e in (1, 2, 3, 4):
        if e == epi_eff:
            continue
        if bm1 == 128 and e >= 2:
            continue
        group_a.append((f"epi{e}", {
            "WEAVE_GEMM1_CONFIG": format_tuple(bm1, s1, bk_eff, st1, e),
            "WEAVE_GEMM2_CONFIG": format_tuple(bm2, s2, bk_eff, st2, e),
        }))
    # Explicit SMEM pipeline stages
    for st in (2, 3, 4, 6):
        if st == st1:
            continue
        group_a.append((f"stages{st}", {
            "WEAVE_GEMM1_CONFIG": format_tuple(bm1, s1, bk_eff, st, epi_eff),
            "WEAVE_GEMM2_CONFIG": format_tuple(bm2, s2, bk_eff, st, epi_eff),
        }))

    group_store: List[Tuple[str, Dict[str, str]]] = []
    wg_bm = max(8, bm1 // 2)  # 2 epilogue warpgroups
    legal_stores = [x for x in (8, 16, 24, 32) if x <= wg_bm and wg_bm % x == 0]
    for sb in legal_stores:
        if sb == s1 and sb == s2:
            continue
        group_store.append((f"store{sb}", {
            "WEAVE_GEMM1_CONFIG": format_tuple(bm1, sb, bk_eff, st1, epi_eff),
            "WEAVE_GEMM2_CONFIG": format_tuple(bm2, sb, bk_eff, st2, epi_eff),
        }))
    if 16 in legal_stores and 8 in legal_stores and (s1, s2) != (16, 8):
        group_store.append(("store16_8", {
            "WEAVE_GEMM1_CONFIG": format_tuple(bm1, 16, bk_eff, st1, epi_eff),
            "WEAVE_GEMM2_CONFIG": format_tuple(bm2, 8, bk_eff, st2, epi_eff),
        }))
    if 32 in legal_stores and 16 in legal_stores and (s1, s2) != (32, 16):
        group_store.append(("store32_16", {
            "WEAVE_GEMM1_CONFIG": format_tuple(bm1, 32, bk_eff, st1, epi_eff),
            "WEAVE_GEMM2_CONFIG": format_tuple(bm2, 16, bk_eff, st2, epi_eff),
        }))
    group_decoupled = [(dname, {"WEAVE_GEMM1_CONFIG": dg1, "WEAVE_GEMM2_CONFIG": dg2})
                       for dname, dg1, dg2 in DECOUPLED_PAIRS]

    return group_a, group_store, group_decoupled


def build_sweep_groups(base_env: Dict[str, str], hidden: int) -> List[Tuple[str, List[Tuple[str, Dict[str, str]]]]]:
    """Build single-knob sweep groups anchored at `base_env`."""
    g1 = base_env["WEAVE_GEMM1_CONFIG"]
    g2 = base_env["WEAVE_GEMM2_CONFIG"]
    groups: List[Tuple[str, List[Tuple[str, Dict[str, str]]]]] = []

    # 1. WEAVE_REG_PULL_BYTES
    rp_cands = [q for q in (1024, 2048, 4096) if hidden % q == 0]
    if rp_cands:
        groups.append(("WEAVE_REG_PULL_BYTES", [
            (f"rp{q}", {**base_env, "WEAVE_REG_PULL_BYTES": str(q)}) for q in rp_cands
        ]))

    # 2. WEAVE_DEDUP_MODE
    groups.append(("WEAVE_DEDUP_MODE", [
        ("dedup1", {**base_env, "WEAVE_DEDUP_MODE": "1"}),
    ]))

    # 3. WEAVE_DISPATCH_ACTIVE_SMS
    groups.append(("WEAVE_DISPATCH_ACTIVE_SMS", [
        (f"d_sms{d}", {**base_env, "WEAVE_DISPATCH_ACTIVE_SMS": str(d)})
        for d in (32, 64, 74, 96, 128)
    ]))

    # 4. WEAVE_DISPATCH_WARPS
    groups.append(("WEAVE_DISPATCH_WARPS", [
        ("dw8", {**base_env, "WEAVE_DISPATCH_WARPS": "8"}),
    ]))

    # 5. WEAVE_V_HEAD
    groups.append(("WEAVE_V_HEAD", [
        (f"vh{v}", {**base_env, "WEAVE_V_HEAD": str(v)})
        for v in (1, 2, 4, 8, 16, 32)
    ]))

    # 6. WEAVE_READY_GROUP_SIZE: blocked on B300 (token-drop bug, see
    # coord_candidates_for_axis); sweep data taken before 2026-12-02 is invalid.

    # 7. WEAVE_SCATTER_OWNER / STAGING / SCATTER_WARPS
    groups.append(("WEAVE_SCATTER_OWNER_STAGING", [
        ("comm_smem", {**base_env, "WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "smem"}),
        ("comm_hbm", {**base_env, "WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "hbm"}),
        ("comm_smem_sw8", {**base_env, "WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "smem",
                           "WEAVE_SCATTER_WARPS": "8"}),
        ("comm_smem_dw8", {**base_env, "WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "smem",
                           "WEAVE_DISPATCH_WARPS": "8"}),
    ]))

    # 8. WEAVE_SCATTER_ACTIVE_SMS (only active under comm_only + hbm)
    groups.append(("WEAVE_SCATTER_ACTIVE_SMS", [
        ("hbm_k0", {**base_env, "WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "hbm"}),
        *[(f"hbm_k{k}", {**base_env, "WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "hbm",
                         "WEAVE_SCATTER_ACTIVE_SMS": str(k)})
          for k in (16, 32, 64, 96, 128)],
    ]))

    # 9. GEMM1 / GEMM2 subfields (BK, EPI, STAGES, STORE_BM, decoupled BM1!=BM2)
    sub_a, sub_store, sub_dec = gemm_subfield_arms(g1, g2)
    if sub_a:
        groups.append(("WEAVE_GEMM_SUBFIELDS_A", sub_a))
    if sub_store:
        groups.append(("WEAVE_GEMM_STORE_BM", sub_store))
    if sub_dec:
        groups.append(("WEAVE_GEMM_DECOUPLED", sub_dec))

    return groups


def env_key(env: Dict[str, str]) -> str:
    return ";".join(f"{k}={env[k]}" for k in sorted(env))


def guard_and_measure(wl, timer, wl_mod, ref, rows_ref, cos_gate: float,
                      anchor_name: str, anchor_env: Dict[str, str],
                      candidates: List[Tuple[str, Dict[str, str]]],
                      rank: int, group,
                      skip_arms: Optional[set] = None) -> Dict[str, Any]:
    """Guard every arm (compile + accuracy cos > cos_gate) and measure in one palindromic window."""
    skip_set = skip_arms or set()
    filtered_cands: List[Tuple[str, Dict[str, str]]] = []
    errors: Dict[str, str] = {}
    for cname, cenv in candidates:
        if cname in skip_set:
            errors[cname] = "skipped by --skip-arms after a prior isolated failure"
            if rank == 0:
                print(f"    [skip-known] {cname}: {errors[cname]}", flush=True)
        else:
            filtered_cands.append((cname, cenv))

    all_arms = [(anchor_name, anchor_env)] + filtered_cands
    ok_arms: List[Tuple[str, Dict[str, str]]] = []
    cos_map: Dict[str, float] = {}

    for name, env in all_arms:
        ok = 1.0
        why = ""
        cos = 0.0
        if rank == 0:
            print(f"    [guard] {name}", flush=True)
        try:
            wl.y.zero_()
            wl.launch(config=env)
            import torch
            torch.cuda.synchronize()
            cos = wl_mod._cos(wl.y[:rows_ref.numel()], ref)
            fin = bool(torch.isfinite(wl.y).all())
            if not (fin and cos > cos_gate):
                ok, why = 0.0, f"accuracy cos={cos:.5f} finite={fin}"
        except Exception as exc:
            ok, why = 0.0, f"{type(exc).__name__}: {str(exc)[:220]}"
        g_ok = wl_mod._all_reduce_scalar(ok, "min", group)
        if g_ok >= 1.0:
            ok_arms.append((name, env))
            cos_map[name] = round(cos, 6)
        else:
            errors[name] = why or "failed on another rank"
            if rank == 0:
                print(f"    [skip] {name}: {errors[name]}", flush=True)

    # De-duplicate identical envs in the timing window
    canon: Dict[str, str] = {}
    unique_names: List[str] = []
    unique_envs: List[Dict[str, str]] = []
    alias_of: Dict[str, str] = {}
    for name, env in ok_arms:
        k = env_key(env)
        if k in canon:
            alias_of[name] = canon[k]
        else:
            canon[k] = name
            unique_names.append(name)
            unique_envs.append(env)

    measured: Dict[str, float] = {}
    if unique_envs:
        timer.drop()
        if timer.mode == "graph":
            import torch
            import torch.distributed as dist
            for env in unique_envs:
                timer._graph(env)
            torch.cuda.synchronize()
            dist.barrier(group=group)
            timer._slot(unique_envs[0], 3)
            dist.barrier(group=group)
        times = timer.measure_set(unique_envs)
        for n, t in zip(unique_names, times):
            measured[n] = round(float(t), 3)
        for name, orig in alias_of.items():
            measured[name] = measured[orig]
        timer.drop()

    return {
        "measured_us": measured,
        "cos": cos_map,
        "errors": errors,
        "envs": {n: e for n, e in all_arms},
    }


def is_combo_legal(env: Dict[str, str]) -> bool:
    """Check mutual exclusions between B300 FP8xFP4 knobs."""
    g1 = env.get("WEAVE_GEMM1_CONFIG", "0")
    g2 = env.get("WEAVE_GEMM2_CONFIG", "0")
    bm1, _, _, _, _ = parse_tuple(g1)
    bm2, _, _, _, _ = parse_tuple(g2)
    decoupled = bm1 > 0 and bm2 > 0 and bm1 != bm2
    dedup = int(env.get("WEAVE_DEDUP_MODE", "0") or 0)
    rgs = int(env.get("WEAVE_READY_GROUP_SIZE", "0") or 0)
    vh = int(env.get("WEAVE_V_HEAD", "0") or 0)
    owner = env.get("WEAVE_SCATTER_OWNER", "epilogue_only")
    staging = env.get("WEAVE_SCATTER_STAGING", "reg")
    s_sms = int(env.get("WEAVE_SCATTER_ACTIVE_SMS", "0") or 0)
    if decoupled and (dedup != 0 or rgs != 0):
        return False
    if vh > 0 and (dedup != 0 or rgs != 0):
        return False
    if s_sms > 0 and not (owner == "comm_only" and staging == "hbm"):
        return False
    if staging in ("smem", "hbm") and owner != "comm_only":
        return False
    return True


def coord_candidates_for_axis(cur_env: Dict[str, str], axis: str, hidden: int,
                              bm_top_envs: List[Tuple[str, Dict[str, str]]],
                              allow_subfields: bool,
                              allow_decoupled: bool = False) -> List[Tuple[str, Dict[str, str]]]:
    """Generate candidate envs differing from `cur_env` along one coordinate axis."""
    cands: List[Tuple[str, Dict[str, str]]] = []
    cur_k = env_key(cur_env)
    seen_keys = {cur_k}

    def add(name: str, nxt: Dict[str, str]):
        # Clean default zero values so env stays canonical
        cleaned = {}
        for k, v in nxt.items():
            if k in ("WEAVE_GEMM1_CONFIG", "WEAVE_GEMM2_CONFIG"):
                cleaned[k] = v
            elif v not in ("0", "", "epilogue_only", "reg") or (k == "WEAVE_SCATTER_OWNER" and nxt.get("WEAVE_SCATTER_STAGING") in ("smem", "hbm")):
                cleaned[k] = v
        if not is_combo_legal(cleaned):
            return
        k = env_key(cleaned)
        if k not in seen_keys:
            seen_keys.add(k)
            cands.append((name, cleaned))

    bm1, _, _, _, _ = parse_tuple(cur_env["WEAVE_GEMM1_CONFIG"])
    bm2, _, _, _, _ = parse_tuple(cur_env["WEAVE_GEMM2_CONFIG"])
    cur_decoupled = bm1 != bm2

    if axis == "GEMM_BM":
        for bname, benv in bm_top_envs:
            nxt = dict(cur_env)
            nxt.update(benv)
            add(bname, nxt)
        if allow_decoupled:
            for dname, dg1, dg2 in DECOUPLED_PAIRS:
                nxt = dict(cur_env)
                nxt["WEAVE_GEMM1_CONFIG"] = dg1
                nxt["WEAVE_GEMM2_CONFIG"] = dg2
                # Decoupled is mutually exclusive with dedup/rgs; clear them to compete fairly
                nxt.pop("WEAVE_DEDUP_MODE", None)
                nxt.pop("WEAVE_READY_GROUP_SIZE", None)
                add(dname, nxt)
    elif axis == "WEAVE_GEMM_STORE_BM":
        if allow_subfields and not cur_decoupled:
            _, sub_store, _ = gemm_subfield_arms(cur_env["WEAVE_GEMM1_CONFIG"], cur_env["WEAVE_GEMM2_CONFIG"])
            for sname, senv in sub_store:
                nxt = dict(cur_env)
                nxt.update(senv)
                add(sname, nxt)
    elif axis == "WEAVE_GEMM_SUBFIELDS":
        if allow_subfields and not cur_decoupled:
            sub_a, _, _ = gemm_subfield_arms(cur_env["WEAVE_GEMM1_CONFIG"], cur_env["WEAVE_GEMM2_CONFIG"])
            for sname, senv in sub_a:
                if sname in ("stages2", "stages3", "stages4"):
                    continue
                nxt = dict(cur_env)
                nxt.update(senv)
                add(sname, nxt)
    elif axis == "WEAVE_REG_PULL_BYTES":
        for q in (0, 1024, 2048, 4096):
            if q == 0 or hidden % q == 0:
                nxt = dict(cur_env)
                nxt["WEAVE_REG_PULL_BYTES"] = str(q)
                add(f"rp{q}", nxt)
    elif axis == "WEAVE_DEDUP_MODE":
        for d in ("0", "1"):
            nxt = dict(cur_env)
            nxt["WEAVE_DEDUP_MODE"] = d
            if d == "1":
                nxt.pop("WEAVE_V_HEAD", None)
                if cur_decoupled and bm_top_envs:
                    nxt.update(bm_top_envs[0][1])
            add(f"dedup{d}", nxt)
    elif axis == "WEAVE_DISPATCH_ACTIVE_SMS":
        for d in (0, 64, 74, 96, 128):
            nxt = dict(cur_env)
            nxt["WEAVE_DISPATCH_ACTIVE_SMS"] = str(d)
            add(f"d_sms{d}", nxt)
    elif axis == "WEAVE_DISPATCH_WARPS":
        for dw in ("4", "8"):
            nxt = dict(cur_env)
            nxt["WEAVE_DISPATCH_WARPS"] = dw
            add(f"dw{dw}", nxt)
    elif axis == "WEAVE_V_HEAD":
        for vh in (0, 1, 2, 4):
            nxt = dict(cur_env)
            nxt["WEAVE_V_HEAD"] = str(vh)
            add(f"vh{vh}", nxt)
    elif axis == "WEAVE_READY_GROUP_SIZE":
        # B300: WEAVE_READY_GROUP_SIZE>0 drops tokens (sm100_fp8_fp4_mega_moe.cuh
        # :3307-3328,3427, GOAL_CORRECTNESS item 1). Supervisor 2026-12-01 22:35:
        # keep it out of the candidate set until fixed; never generate rgs>0 here.
        return []
    elif axis == "WEAVE_SCATTER":
        # (epilogue_only, reg)
        nxt0 = dict(cur_env)
        nxt0.pop("WEAVE_SCATTER_OWNER", None)
        nxt0.pop("WEAVE_SCATTER_STAGING", None)
        nxt0.pop("WEAVE_SCATTER_ACTIVE_SMS", None)
        add("epi_reg", nxt0)
        # (comm_only, smem)
        nxt1 = dict(cur_env)
        nxt1["WEAVE_SCATTER_OWNER"] = "comm_only"
        nxt1["WEAVE_SCATTER_STAGING"] = "smem"
        nxt1.pop("WEAVE_SCATTER_ACTIVE_SMS", None)
        add("comm_smem", nxt1)
        # (comm_only, hbm, K in {0, 16, 32, 64, 96, 128})
        for k in (0, 16, 32, 64, 96, 128):
            nxt2 = dict(cur_env)
            nxt2["WEAVE_SCATTER_OWNER"] = "comm_only"
            nxt2["WEAVE_SCATTER_STAGING"] = "hbm"
            nxt2["WEAVE_SCATTER_ACTIVE_SMS"] = str(k)
            add(f"comm_hbm_k{k}", nxt2)
    return cands


def run_worker(local_rank: int, args):
    import torch
    import torch.distributed as dist
    from weave_moe.utils.dist import init_dist
    rank, world, group = init_dist(local_rank, args.num_processes)
    from weave_moe.mega import config as cfgmod
    from weave_moe.mega import costmodel as cm
    from weave_moe.mega import fingerprint as fp
    from weave_moe.mega import workload as wl_mod

    for k in cfgmod.manual_env_keys():
        os.environ.pop(k, None)

    hw = fp.query_fingerprint(world)
    fam = hw.family
    assert fam == "blackwell", f"expected blackwell, got {fam}"
    E, K, H, I = fp.MODEL_PRESETS[args.model]
    mma = "fp8xfp4"
    s_list = [int(x) for x in args.s_list.split(",") if x.strip()]
    routings = [x.strip() for x in args.routings.split(",") if x.strip()]
    skip_arms = {x.strip() for x in args.skip_arms.split(",") if x.strip()}
    max_s = max(s_list)

    wl = wl_mod.MoEWorkload(group, hw, E, K, H, I, mma, (max_s + world - 1) // world, seed=args.seed)
    timer = wl_mod.Timer(wl, "graph", rounds=args.rounds)

    # Load W3 validation file if provided (for W3 oracle arm comparison)
    w3_oracle_map: Dict[Tuple[int, str], Dict[str, Any]] = {}
    if args.w3_val and Path(args.w3_val).is_file():
        w3d = json.loads(Path(args.w3_val).read_text(encoding="utf-8"))
        for c in w3d.get("cells", []):
            o_arm = c["oracle"]["arm"]
            o_env = (c["arms"].get(o_arm) or {}).get("env")
            if o_env is not None:
                w3_oracle_map[(int(c["S"]), str(c["routing"]))] = {"arm": o_arm, "env": o_env, "us": c["oracle"]["us"]}

    cells_out: List[Dict[str, Any]] = []
    t_all = time.time()

    def sanitized_hw_dict() -> Dict[str, Any]:
        hd = dict(hw.to_dict())
        if int(hd.get("cc_major", 0)) == 10 and int(hd.get("cc_minor", 0)) == 3:
            hd["device_name"] = "NVIDIA B300"
            hd["gcn_arch"] = "NVIDIA B300"
            hd["hw_id"] = f"sm103_nvidia_b300_{int(hd.get('num_sms', 148))}sm_ep{world}"
        return hd

    def write_checkpoint(final: bool = False):
        if rank != 0:
            return
        doc = {
            "schema": f"weave_knobs_{args.mode}/v1",
            "model": args.model,
            "dims": {"E": E, "K": K, "H": H, "I": I, "world": world, "mma": mma},
            "hw": sanitized_hw_dict(),
            "rounds": args.rounds,
            "cos_gate": args.cos_gate,
            "complete": bool(final),
            "wall_s": round(time.time() - t_all, 2),
            "cells": cells_out,
        }
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(out_path.suffix + f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, out_path)
        if final:
            print(f"\nWrote {out_path} in {doc['wall_s']}s", flush=True)

    for s_global in s_list:
        for routing in routings:
            t_cell = time.time()
            timer.drop()
            wl.set_inputs(s_global, routing)
            rows_ref = torch.arange(min(64, wl.tokens), device="cuda")
            ref = wl.reference_rows(rows_ref)
            if rank == 0:
                print(f"\n=== [{args.model}] S={s_global} routing={routing} ===", flush=True)

            # Step A: Measure all 9 pure-BM tuples + compiled_default in one window
            bm_cands = [(n, {"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2}) for n, g1, g2 in BM_LADDER]
            bm_res = guard_and_measure(
                wl, timer, wl_mod, ref, rows_ref, args.cos_gate,
                "compiled_default", {}, bm_cands, rank, group,
            )
            pure_bm_times = {n: bm_res["measured_us"][n] for n, _, _ in BM_LADDER if n in bm_res["measured_us"]}
            assert pure_bm_times, f"no valid BM tuple for S={s_global} {routing}"
            best_bm_name = min(pure_bm_times, key=pure_bm_times.get)
            best_bm_us = pure_bm_times[best_bm_name]
            best_bm_env = {"WEAVE_GEMM1_CONFIG": BM_MAP[best_bm_name][0], "WEAVE_GEMM2_CONFIG": BM_MAP[best_bm_name][1]}
            if rank == 0:
                print(f"  [BM] best={best_bm_name} ({best_bm_us:.2f}us) default={bm_res['measured_us'].get('compiled_default')}", flush=True)

            if args.mode == "sweep":
                groups = build_sweep_groups(best_bm_env, H)
                group_results: Dict[str, Any] = {}
                cell_rec = {
                    "S": s_global,
                    "routing": routing,
                    "bm_ladder": bm_res,
                    "best_bm": {"name": best_bm_name, "us": best_bm_us, "env": best_bm_env},
                    "groups": group_results,
                    "wall_s": 0.0,
                }
                cells_out.append(cell_rec)
                write_checkpoint(final=False)
                for gname, cands in groups:
                    if rank == 0:
                        print(f"  [start {gname}] ({len(cands)} cands)", flush=True)
                    # Split large groups (>7 arms) into chunks anchored by best_bm_env
                    chunk_size = 7
                    merged_meas: Dict[str, float] = {}
                    merged_cos: Dict[str, float] = {}
                    merged_err: Dict[str, str] = {}
                    deltas_vs_base: Dict[str, float] = {}
                    for i in range(0, len(cands), chunk_size):
                        sub = cands[i:i + chunk_size]
                        res = guard_and_measure(
                            wl, timer, wl_mod, ref, rows_ref, args.cos_gate,
                            "base", best_bm_env, sub, rank, group, skip_arms=skip_arms,
                        )
                        if "base" not in res["measured_us"]:
                            merged_err.update(res["errors"])
                            continue
                        base_t = res["measured_us"]["base"]
                        for cname, _ in sub:
                            if cname in res["measured_us"]:
                                ct = res["measured_us"][cname]
                                merged_meas[cname] = ct
                                deltas_vs_base[cname] = round((ct - base_t) / base_t * 100.0, 3)
                        merged_meas["base"] = base_t
                        merged_cos.update(res["cos"])
                        merged_err.update(res["errors"])

                    extra: Dict[str, Any] = {}
                    if gname == "WEAVE_SCATTER_ACTIVE_SMS" and "hbm_k0" in merged_meas:
                        k0_t = merged_meas["hbm_k0"]
                        extra["delta_pct_vs_hbm_k0"] = {
                            k: round((v - k0_t) / k0_t * 100.0, 3)
                            for k, v in merged_meas.items() if k.startswith("hbm_k")
                        }
                    if rank == 0:
                        top_s = ", ".join(f"{k}:{v:+.2f}%" for k, v in sorted(deltas_vs_base.items(), key=lambda kv: kv[1])[:4])
                        print(f"  [{gname}] {top_s}", flush=True)
                    group_results[gname] = {
                        "measured_us": merged_meas,
                        "delta_pct_vs_base": deltas_vs_base,
                        "cos": merged_cos,
                        "errors": merged_err,
                        **extra,
                    }
                    cell_rec["wall_s"] = round(time.time() - t_cell, 2)
                    write_checkpoint(final=False)

            elif args.mode == "coord":
                # Determine which axes to optimize
                axes = [x.strip() for x in args.axes.split(",") if x.strip()]
                allow_subfields = args.subfields > 0
                # Top-4 BM tuples + any decoupled candidate if subfields allowed
                sorted_bms = sorted(pure_bm_times.items(), key=lambda kv: kv[1])[:4]
                bm_top_envs = [(n, {"WEAVE_GEMM1_CONFIG": BM_MAP[n][0], "WEAVE_GEMM2_CONFIG": BM_MAP[n][1]}) for n, _ in sorted_bms]

                cur_env = dict(best_bm_env)
                cur_us = best_bm_us
                history: List[Dict[str, Any]] = []

                for pass_idx in range(args.max_passes):
                    changed_in_pass = False
                    for axis in axes:
                        cands = coord_candidates_for_axis(
                            cur_env, axis, H, bm_top_envs, allow_subfields,
                            allow_decoupled=(args.allow_decoupled > 0),
                        )
                        if not cands:
                            continue
                        # Measure in chunks of <= 7 against current incumbent
                        best_cand = None
                        for i in range(0, len(cands), 7):
                            sub = cands[i:i + 7]
                            res = guard_and_measure(
                                wl, timer, wl_mod, ref, rows_ref, args.cos_gate,
                                "incumbent", cur_env, sub, rank, group, skip_arms=skip_arms,
                            )
                            if "incumbent" not in res["measured_us"]:
                                continue
                            inc_t = res["measured_us"]["incumbent"]
                            for cname, cenv in sub:
                                ct = res["measured_us"].get(cname)
                                if ct is None:
                                    continue
                                gain_pct = (inc_t - ct) / inc_t * 100.0
                                if gain_pct > args.min_gain_pct:
                                    if best_cand is None or gain_pct > best_cand[2]:
                                        best_cand = (cname, cenv, gain_pct, inc_t, ct)
                        if best_cand is not None:
                            cname, cenv, gain_pct, inc_t, ct = best_cand
                            cur_env = dict(cenv)
                            cur_us = ct
                            changed_in_pass = True
                            rec = {
                                "pass": pass_idx,
                                "axis": axis,
                                "picked": cname,
                                "incumbent_us": inc_t,
                                "new_us": ct,
                                "gain_pct": round(gain_pct, 3),
                                "env": dict(cur_env),
                            }
                            history.append(rec)
                            if rank == 0:
                                print(f"  [coord p{pass_idx} {axis}] -> {cname} {inc_t:.2f} -> {ct:.2f}us (-{gain_pct:.2f}%)", flush=True)
                    if not changed_in_pass:
                        break

                # Head-to-head final comparison in ONE palindromic window
                h2h_cands = [
                    ("best_bm", best_bm_env),
                    ("compiled_default", {}),
                ]
                w3_info = w3_oracle_map.get((s_global, routing))
                if w3_info is not None:
                    h2h_cands.append(("w3_oracle", w3_info["env"]))
                elif H % 2048 == 0 and cm.tuple_block_m(best_bm_env["WEAVE_GEMM1_CONFIG"]) >= 64:
                    h2h_cands.append(("w3_oracle_approx", {**best_bm_env, "WEAVE_REG_PULL_BYTES": "2048"}))

                h2h = guard_and_measure(
                    wl, timer, wl_mod, ref, rows_ref, args.cos_gate,
                    "extended_oracle", cur_env, h2h_cands, rank, group,
                )
                ext_t = h2h["measured_us"]["extended_oracle"]
                w3_t = h2h["measured_us"].get("w3_oracle") or h2h["measured_us"].get("w3_oracle_approx")
                bm_t = h2h["measured_us"]["best_bm"]
                def_t = h2h["measured_us"]["compiled_default"]
                speedup_w3 = round(w3_t / ext_t, 5) if w3_t else None
                speedup_bm = round(bm_t / ext_t, 5)
                speedup_def = round(def_t / ext_t, 5)
                if rank == 0:
                    print(f"  [H2H] ext={ext_t:.2f}us vs w3={w3_t} ({speedup_w3}x) vs bm={bm_t:.2f} ({speedup_bm}x) vs def={def_t:.2f} ({speedup_def}x)", flush=True)

                cells_out.append({
                    "S": s_global,
                    "routing": routing,
                    "best_bm": {"name": best_bm_name, "env": best_bm_env},
                    "w3_oracle_ref": w3_info,
                    "extended_oracle": {"env": cur_env, "us": ext_t},
                    "history": history,
                    "head_to_head": h2h,
                    "speedup_vs_w3_oracle": speedup_w3,
                    "speedup_vs_best_bm": speedup_bm,
                    "speedup_vs_compiled_default": speedup_def,
                    "wall_s": round(time.time() - t_cell, 2),
                })
                write_checkpoint(final=False)

    write_checkpoint(final=True)

    dist.barrier(group=group)
    dist.destroy_process_group()


def selftest():
    base = {"WEAVE_GEMM1_CONFIG": "128:32:128:0:1", "WEAVE_GEMM2_CONFIG": "128:32:128:0:1"}
    gs = build_sweep_groups(base, 8192)
    names = [g[0] for g in gs]
    assert "WEAVE_REG_PULL_BYTES" in names
    assert "WEAVE_SCATTER_ACTIVE_SMS" in names
    assert "WEAVE_GEMM_SUBFIELDS_A" in names
    assert "WEAVE_GEMM_STORE_BM" in names
    assert "WEAVE_GEMM_DECOUPLED" in names
    cands = coord_candidates_for_axis(base, "WEAVE_SCATTER", 8192, [("bm128", base)], True)
    assert any(n == "comm_hbm_k64" for n, _ in cands)
    cands_dec = coord_candidates_for_axis(
        {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "128:32:128:0:1"},
        "WEAVE_READY_GROUP_SIZE", 8192, [("bm64", base)], True,
    )
    assert cands_dec == [], "RGS is blocked on B300 until the token-drop bug is fixed"
    print("bench_knobs_b300 selftest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mode", choices=["sweep", "coord"], default="sweep")
    ap.add_argument("--model", default="qwen3.8-2.4t")
    ap.add_argument("--num-processes", type=int, default=4)
    ap.add_argument("--s-list", default="1024,16384")
    ap.add_argument("--routings", default="uniform,concentrated,zipf:1.5")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--cos-gate", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--w3-val", default="")
    ap.add_argument("--axes", default="WEAVE_REG_PULL_BYTES,WEAVE_DEDUP_MODE,GEMM_BM,WEAVE_DISPATCH_ACTIVE_SMS,WEAVE_GEMM_STORE_BM,WEAVE_GEMM_SUBFIELDS,WEAVE_V_HEAD")
    ap.add_argument("--subfields", type=int, default=1)
    ap.add_argument("--allow-decoupled", type=int, default=0)
    ap.add_argument("--max-passes", type=int, default=3)
    ap.add_argument("--min-gain-pct", type=float, default=1.0)
    ap.add_argument("--skip-arms", default="dw8,comm_smem_sw8,comm_smem_dw8,dec_64x192,dec_256x128")
    ap.add_argument("--out", default="/tmp/knobs_b300.json")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    import torch.multiprocessing as mp
    mp.spawn(run_worker, args=(args,), nprocs=args.num_processes, join=True)


if __name__ == "__main__":
    main()
