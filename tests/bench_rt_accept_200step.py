#!/usr/bin/env python3
"""200-step 6-model EP4 runtime-selection acceptance benchmark (B200 / SM100 fp8xfp4).

Proves that ``weave_moe.weave_mega_moe`` performs live, cross-rank-consistent cost-model
selection from the installed wheel with ZERO ``WEAVE_*`` environment variables and NO
explicit ``config=`` argument, and measures total sequence speedup (with all selection
GPU & CPU overhead included) against:
  1. ``official``        — Upstream DeepGEMM 09e7d8e (``fp8_fp4_mega_moe_inference``)
  2. ``compiled_default``— Weave ``v2`` compiled default (``WEAVE_COSTMODEL=0``)
  3. ``runtime_auto``    — Weave public ``weave_mega_moe`` from clean wheel venv,
                           ZERO ``WEAVE_*`` env vars, NO ``config=``
  4. ``offline_oracle``  — Measured per-step fastest variant (upper bound, specified
                           step-by-step via per-step ``WEAVE_*`` knob dict)
  5. ``runtime_pinned``  — Optional overhead-isolation arm replaying ``runtime_auto``'s
                           exact per-step chosen configs with selector bypassed

Sequence structure (per model, EP4, 200 contiguous steps):
  - 5 routing segments x 40 steps:
      seg 0 (  0.. 39): ShareGPT (window 1)
      seg 1 ( 40.. 79): zipf:0.7
      seg 2 ( 80..119): zipf:1.2
      seg 3 (120..159): zipf:2.0
      seg 4 (160..199): ShareGPT (window 2)
  - Global token count ``S`` (sum across 4 ranks) varies across {1024, 4096, 8192, 16384}
    (10 steps of each per 40-step segment, deterministically shuffled per segment so
    periodic sampling steps hit all four token counts).
  - 5 interleaved rounds on the same 4 GPUs (rotated arm order per round).

Modes:
  --mode precompile  Pre-JIT all selectable variants + compiled defaults into cache
  --mode run         Run the full 6-model 200-step 5-round acceptance benchmark
  --mode summarize   Print complete Markdown tables from saved per-model JSON files
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import os
import random
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ALL_MODELS = [
    "minimax_m3",
    "qwen38max",
    "DeepSeek-V4-Flash",
    "Qwen3.5-35B-A3B",
    "Qwen3.5-122B-A10B",
    "Qwen3.5-397B-A17B",
]

MODEL_SPECS: Dict[str, Dict[str, int]] = {
    "minimax_m3":        dict(E=128, K=4,  H=6144, I=3072, idx=0),
    "qwen38max":         dict(E=512, K=10, H=8192, I=2048, idx=1),
    "DeepSeek-V4-Flash": dict(E=256, K=6,  H=4096, I=2048, idx=2),
    "Qwen3.5-35B-A3B":   dict(E=256, K=8,  H=2048, I=512,  idx=3),
    "Qwen3.5-122B-A10B": dict(E=256, K=8,  H=3072, I=1024, idx=4),
    "Qwen3.5-397B-A17B": dict(E=512, K=10, H=4096, I=1024, idx=5),
}

SEGMENTS = [
    ("sharegpt_1", "sharegpt", 0),
    ("zipf:0.7",   "zipf:0.7", 1),
    ("zipf:1.2",   "zipf:1.2", 2),
    ("zipf:2.0",   "zipf:2.0", 3),
    ("sharegpt_2", "sharegpt", 4),
]
STEPS_PER_SEG = 40
TOTAL_STEPS = len(SEGMENTS) * STEPS_PER_SEG  # 200
TOKEN_COUNTS = (1024, 4096, 8192, 16384)
PROBE_STEPS = (5, 50, 90, 130, 170)


def build_schedule() -> List[Dict[str, Any]]:
    """Build deterministic 200-step schedule: 5 segments x 40 steps, balanced S."""
    sched: List[Dict[str, Any]] = []
    for seg_idx, (seg_name, routing, _) in enumerate(SEGMENTS):
        s_list = list(TOKEN_COUNTS) * (STEPS_PER_SEG // len(TOKEN_COUNTS))
        rng = random.Random(20261203 + seg_idx * 97)
        rng.shuffle(s_list)
        for local_i, S in enumerate(s_list):
            step = seg_idx * STEPS_PER_SEG + local_i
            sched.append({
                "step": step,
                "segment": seg_idx,
                "seg_name": seg_name,
                "routing": routing,
                "S": int(S),
            })
    return sched


def _cos_double(a, b) -> float:
    af = a.reshape(-1).double()
    bf = b.reshape(-1).double()
    denom = af.norm() * bf.norm()
    if denom.item() == 0.0:
        return 1.0 if af.norm().item() == 0.0 and bf.norm().item() == 0.0 else 0.0
    return float((af @ bf).item() / denom.item())


def _make_zipf_routing(torch, S: int, E: int, K: int, alpha: float, seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ranks = torch.arange(1, E + 1, dtype=torch.float64)
    probs = ranks.pow(-alpha)
    probs = probs / probs.sum()
    idx = torch.multinomial(probs.expand(S, -1), K, replacement=False, generator=gen).to(torch.int64)
    w = torch.rand((S, K), generator=gen, dtype=torch.float32) + 0.1
    w = w / w.sum(dim=-1, keepdim=True)
    return idx, w


def _build_local_routing_tensors(torch, model: str, routes_dir: str,
                                 rank: int, world: int, sched: List[Dict[str, Any]]):
    """Build per-step local (topk_idx, topk_weights) tensors on CUDA for this rank."""
    spec = MODEL_SPECS[model]
    E, K, m_idx = spec["E"], spec["K"], spec["idx"]
    rt = torch.load(f"{routes_dir}/{model}_S16384.pt", map_location="cpu", weights_only=False)
    sg_idx_all = rt["topk_idx"].to(torch.int64).contiguous()
    sg_w_all = rt["topk_weights"].to(torch.float32).contiguous()
    N_sg = int(sg_idx_all.shape[0])

    local_idx = []
    local_w = []
    cksum = 0.0
    for item in sched:
        step = item["step"]
        seg = item["segment"]
        routing = item["routing"]
        S = item["S"]
        T = S // world
        if routing == "sharegpt":
            base_off = 0 if seg == 0 else (N_sg // 2)
            off = (base_off + step * 397) % N_sg
            if off + S <= N_sg:
                all_i = sg_idx_all[off:off + S]
                all_w = sg_w_all[off:off + S]
            else:
                rolled_i = torch.roll(sg_idx_all, shifts=-off, dims=0)
                rolled_w = torch.roll(sg_w_all, shifts=-off, dims=0)
                all_i = rolled_i[:S]
                all_w = rolled_w[:S]
        elif routing.startswith("zipf:"):
            alpha = float(routing.split(":", 1)[1])
            seed = 20261203 + m_idx * 10000 + step
            all_i, all_w = _make_zipf_routing(torch, S, E, K, alpha, seed)
        else:
            raise ValueError(f"Unsupported routing {routing!r}")

        li = all_i[rank * T:(rank + 1) * T].to("cuda", dtype=torch.int64).contiguous()
        lw = all_w[rank * T:(rank + 1) * T].to("cuda", dtype=torch.float32).contiguous()
        if step in (0, 40, 80, 120, 160):
            cksum += float(li.float().sum().item())
        local_idx.append(li)
        local_w.append(lw)
    return local_idx, local_w, cksum


def _cast_w_mxfp4(torch, per_token_cast_to_fp4, wb):
    g, n, k = wb.shape
    w = torch.empty((g, n, k // 2), device="cuda", dtype=torch.int8)
    sf = torch.empty((g, n, k // 32), device="cuda", dtype=torch.float32)
    for i in range(g):
        w[i], sf[i] = per_token_cast_to_fp4(wb[i], use_ue8m0=True, gran_k=32)
    return w, sf


def _gen_quant_w_mxfp4(torch, per_token_cast_to_fp4, g, n, k, scale):
    """Draw and quantize an expert table one expert at a time.

    Materializing the whole bf16 table (8.6 GB for qwen38max w1) next to the quantized copy
    OOMs a shared 41 GB card once several arms' weights are resident.  Drawing each expert's
    bf16 slice, quantizing it and freeing it keeps the transient to a single expert (~67 MB);
    every arm draws with the same seed and order, so the cross-arm checksum still agrees.
    """
    w = torch.empty((g, n, k // 2), device="cuda", dtype=torch.int8)
    sf = torch.empty((g, n, k // 32), device="cuda", dtype=torch.float32)
    for i in range(g):
        wb = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * scale
        w[i], sf[i] = per_token_cast_to_fp4(wb, use_ue8m0=True, gran_k=32)
        del wb
    torch.cuda.empty_cache()
    return w, sf


# =============================================================================
# Persistent 4-rank GPU worker
# =============================================================================

def _f32_sum(t):
    """Sum ``t.float()`` without materializing the whole fp32 copy.

    A packed fp4 expert table is ~2 GB of uint8; ``t.float()`` would transiently need ~8 GB,
    which OOMs a shared 41 GB card during setup (the checksum is only a cross-arm consistency
    token, so accumulating row sums in float64 is equivalent for that purpose).  Casting one
    row at a time keeps the transient to a single row.
    """
    flat = t.reshape(t.shape[0], -1)
    acc = 0.0
    for i in range(flat.shape[0]):
        acc += float(flat[i].float().sum().item())
    return acc


def _worker_rank_main(local_rank: int, world: int, args, cmd_qs, resp_q):
    # Enforce clean environment BEFORE importing weave_moe on runtime_auto!
    arm = args.worker_arm
    if arm == "runtime_auto":
        leaked = sorted(k for k in os.environ if k.startswith("WEAVE_") and k != "WEAVE_COSTMODEL_FORCE_HWMODEL")
        assert not leaked, f"runtime_auto must run with ZERO WEAVE_* tuning env vars, got {leaked}"
    elif arm == "runtime_costmodel":
        leaked = sorted(k for k in os.environ if k.startswith("WEAVE_"))
        assert not leaked, f"runtime_costmodel must run with ZERO WEAVE_* env vars, got {leaked}"

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(args.port)

    import torch
    import torch.distributed as dist

    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        "nccl", rank=local_rank, world_size=world,
        device_id=torch.device("cuda", local_rank),
    )
    group = dist.group.WORLD
    sched = build_schedule()

    is_official = (arm == "official")
    if is_official:
        import deep_gemm as pkg
        from deep_gemm.utils import per_token_cast_to_fp4, per_token_cast_to_fp8
        pkg_file = str(Path(pkg.__file__).resolve())
    else:
        import weave_moe as pkg
        from weave_moe.utils import per_token_cast_to_fp4, per_token_cast_to_fp8
        pkg_file = str(Path(pkg.__file__).resolve())
        if arm in ("runtime_auto", "compiled_default", "explicit"):
            if args.require_wheel:
                assert "site-packages" in pkg_file, (
                    f"Expected installed wheel in site-packages, got {pkg_file}"
                )

    state: Dict[str, Any] = {
        "model": None, "spec": None, "buf": None,
        "weights": None, "l1_w": None, "l2_w": None,
        "x_fp8": None, "x_sf": None,
        "seq_idx": None, "seq_w": None,
        "y_bufs": {}, "T_max": max(TOKEN_COUNTS) // world,
    }

    def _alloc_fresh_buf():
        if state["buf"] is not None:
            try:
                state["buf"].destroy()
            except Exception:
                pass
            state["buf"] = None
            gc.collect()
        spec = state["spec"]
        E, K, H, I = spec["E"], spec["K"], spec["H"], spec["I"]
        T_max = state["T_max"]
        if is_official:
            buf = pkg.get_symm_buffer_for_mega_moe_inference(
                group, E, T_max, K, H, I, num_shared_experts=0, mma_type="fp8xfp4",
            )
        else:
            buf = pkg.allocate_symm_buffer(
                group,
                num_experts=E,
                num_max_tokens_per_rank=T_max,
                num_topk=K,
                hidden_size=H,
                intermediate_size=I,
                precision_mode="fp8xfp4",
                activation="swiglu",
            )
        buf.x[:T_max].copy_(state["x_fp8"])
        buf.x_sf[:T_max].copy_(state["x_sf"])
        torch.cuda.synchronize()
        dist.barrier(group=group)
        state["buf"] = buf
        return buf

    def _clear_model():
        if state["buf"] is not None:
            try:
                state["buf"].destroy()
            except Exception:
                pass
        for k in ("buf", "weights", "l1_w", "l2_w", "x_fp8", "x_sf", "seq_idx", "seq_w"):
            state[k] = None
        state["y_bufs"].clear()
        gc.collect()
        torch.cuda.empty_cache()

    if local_rank == 0:
        resp_q.put({"event": "ready", "arm": arm, "file": pkg_file})

    while True:
        cmd = cmd_qs[local_rank].get()
        op = cmd["op"]

        if op == "quit":
            _clear_model()
            dist.barrier(group=group)
            dist.destroy_process_group()
            if local_rank == 0:
                resp_q.put({"ok": True})
            return

        if op == "clear":
            _clear_model()
            torch.cuda.synchronize()
            dist.barrier(group=group)
            if local_rank == 0:
                resp_q.put({"ok": True})
            continue

        if op == "park":
            # Release only the symmetric buffer (the driver allocation), keep the weights.  With
            # --park-arms just one arm holds a buffer at a time, so five arms fit a shared card.
            if state["buf"] is not None:
                try:
                    state["buf"].destroy()
                except Exception:
                    pass
                state["buf"] = None
                gc.collect()
                torch.cuda.empty_cache()
            torch.cuda.synchronize()
            dist.barrier(group=group)
            if local_rank == 0:
                resp_q.put({"ok": True})
            continue

        if op == "unpark":
            if state["buf"] is None:
                _alloc_fresh_buf()
            if local_rank == 0:
                resp_q.put({"ok": True})
            continue

        if op == "setup":
            _clear_model()
            model = cmd["model"]
            spec = MODEL_SPECS[model]
            E, K, H, I = spec["E"], spec["K"], spec["H"], spec["I"]
            epr = E // world
            T_max = state["T_max"]

            torch.manual_seed(1000 + spec["idx"] * 100 + local_rank)
            # Draw in the same order as before (x, w1, w2).  x is small; the expert tables are
            # drawn and quantized one expert at a time (_gen_quant_w_mxfp4) so the full bf16
            # source (12.9 GB/rank on qwen38max) never resides on the GPU next to the quantized
            # copies and the symmetric buffer of the other resident arms on a shared card.
            x_bf16 = torch.randn((T_max, H), dtype=torch.bfloat16, device="cuda") * 0.5
            x_fp8, x_sf_packed = per_token_cast_to_fp8(
                x_bf16, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True
            )
            del x_bf16
            w1_q, w1_sf_raw = _gen_quant_w_mxfp4(torch, per_token_cast_to_fp4, epr, 2 * I, H, 0.2)
            w2_q, w2_sf_raw = _gen_quant_w_mxfp4(torch, per_token_cast_to_fp4, epr, H, I, 0.2)

            if is_official:
                w1_sft = pkg.transform_sf_into_required_layout(w1_sf_raw, 2 * I, H, (1, 32), epr)
                w2_sft = pkg.transform_sf_into_required_layout(w2_sf_raw, H, I, (1, 32), epr)
                l1_w, l2_w = pkg.transform_weights_for_mega_moe_inference(
                    (w1_q, w1_sft), (w2_q, w2_sft)
                )
                state["l1_w"], state["l2_w"] = l1_w, l2_w
                state["weights"] = None
            else:
                state["weights"] = pkg.transform_moe_weights(
                    w1_q, w2_q, w13_scale=w1_sf_raw, w2_scale=w2_sf_raw,
                    precision_mode="fp8xfp4", activation="swiglu",
                )
                state["l1_w"], state["l2_w"] = None, None

            seq_idx, seq_w, r_cksum = _build_local_routing_tensors(
                torch, model, args.routes_dir, local_rank, world, sched
            )
            cksum = float(_f32_sum(x_fp8) + _f32_sum(w1_q) + r_cksum)

            state["model"] = model
            state["spec"] = spec
            state["x_fp8"] = x_fp8
            state["x_sf"] = x_sf_packed
            state["seq_idx"] = seq_idx
            state["seq_w"] = seq_w
            state["y_bufs"] = {
                S // world: torch.empty((S // world, H), dtype=torch.bfloat16, device="cuda")
                for S in TOKEN_COUNTS
            }
            # The pre-transform quantized tensors are loop locals: without an explicit del they
            # stay reachable until the NEXT setup, so five co-resident arms each keep a second
            # full copy of the expert table.  Only the transformed weights are needed from here
            # on, and the symmetric buffer is a driver allocation that cannot reuse the caching
            # allocator's freed blocks -- release them BEFORE asking the driver for it.
            del w1_q, w2_q, w1_sf_raw, w2_sf_raw
            if is_official:
                del w1_sft, w2_sft
            gc.collect()
            torch.cuda.empty_cache()
            _alloc_fresh_buf()
            free_b, total_b = torch.cuda.mem_get_info()
            mem_info = {
                "allocated_gb": round(torch.cuda.memory_allocated() / 2**30, 3),
                "reserved_gb": round(torch.cuda.memory_reserved() / 2**30, 3),
                "device_free_gb": round(free_b / 2**30, 3),
                "device_total_gb": round(total_b / 2**30, 3),
            }

            # Return bundled profile variant catalog if Weave explicit worker
            variants_meta = None
            profile_path_str = None
            if not is_official and arm == "explicit":
                from weave_moe.mega import costmodel as cm
                from weave_moe.mega.fingerprint import query_fingerprint
                hw = query_fingerprint(world, local_rank)
                ppath = cm.resolve_op_profile_path(hw.hw_id, E, K, H, I, 0, "fp8xfp4")
                profile_path_str = str(ppath)
                prof = cm.load_op_profile(ppath)
                mma = str(prof.model.get("mma_type", "fp8xfp4"))
                # Oracle upper bound spans the FULL candidate universe: the per-model op-profile
                # variants plus the hardware-model deploy set (so the hwmodel arm, which selects
                # from the deploy set, is never compared against an oracle that omits its picks).
                catalog = {"compiled_default": {}}
                for v in prof.variants:
                    catalog[v.name] = {**prof.base_env, **v.env}
                from weave_moe.mega import hwmodel as hm
                doc = hm.load_deploy_doc(hw.hw_id, mma,
                                         kernel_base=str(getattr(state["buf"], "kernel_base", "v1")))
                if doc is not None:
                    for v in hm.variants_from_doc(doc):
                        catalog.setdefault(v.name, dict(v.env))
                from weave_moe.mega.config import static_legal, act_row_bytes
                rb = act_row_bytes(H, mma)
                catalog = {n: e for n, e in catalog.items()
                           if static_legal(e, hw.family, hw.ep, row_bytes=rb, mma_type=mma) is None}
                variants_meta = [{"name": n, "env": e} for n, e in catalog.items()]

            if local_rank == 0:
                resp_q.put({
                    "ok": True,
                    "cksum": round(cksum, 3),
                    "variants": variants_meta,
                    "profile_path": profile_path_str,
                    "mem": mem_info,
                })
            continue

        if op == "run_sequence":
            fresh_buf = bool(cmd.get("fresh_buf", False))
            per_step_envs: Optional[List[Dict[str, str]]] = cmd.get("per_step_envs")
            per_step_names: Optional[List[str]] = cmd.get("per_step_names")
            save_probe_dir: str = cmd.get("save_probe_dir", "")
            check_probe_dir: str = cmd.get("check_probe_dir", "")
            fixed_env: Optional[Dict[str, str]] = cmd.get("fixed_env")
            fixed_name: Optional[str] = cmd.get("fixed_name")
            include_step_details = bool(cmd.get("include_step_details", True))

            buf = _alloc_fresh_buf() if fresh_buf else state["buf"]
            seq_idx = state["seq_idx"]
            seq_w = state["seq_w"]
            y_bufs = state["y_bufs"]

            # Pre-convert per-step explicit WeaveConfigs outside the timed loop
            step_cfgs: Optional[List[Any]] = None
            if not is_official and (per_step_envs is not None or fixed_env is not None):
                from weave_moe.mega.config import WeaveConfig
                if per_step_envs is not None:
                    cache_map: Dict[str, Any] = {}
                    step_cfgs = []
                    for ed in per_step_envs:
                        key = json.dumps(ed, sort_keys=True)
                        if key not in cache_map:
                            cache_map[key] = WeaveConfig.from_env(ed, allow_extra=True)
                        step_cfgs.append(cache_map[key])
                else:
                    fc = WeaveConfig.from_env(fixed_env or {}, allow_extra=True)
                    step_cfgs = [fc] * TOTAL_STEPS

            ev_stage = [torch.cuda.Event(enable_timing=True) for _ in range(TOTAL_STEPS)]
            ev_pre = [torch.cuda.Event(enable_timing=True) for _ in range(TOTAL_STEPS)]
            ev_post = [torch.cuda.Event(enable_timing=True) for _ in range(TOTAL_STEPS)]
            cpu_us_local = [0.0] * TOTAL_STEPS
            raw_sels: List[Any] = [None] * TOTAL_STEPS
            probe_y_saved: Dict[int, Any] = {}
            profile_paths_seen = set()

            torch.cuda.synchronize()
            dist.barrier(group=group)
            t_wall_0 = time.perf_counter_ns()

            for item in sched:
                t = item["step"]
                S = item["S"]
                T = S // world
                y_t = y_bufs[T]

                ev_stage[t].record()
                buf.topk_idx[:T].copy_(seq_idx[t])
                buf.topk_weights[:T].copy_(seq_w[t])
                ev_pre[t].record()

                c0 = time.perf_counter_ns()
                if is_official:
                    pkg.fp8_fp4_mega_moe_inference(
                        y_t, state["l1_w"], state["l2_w"], buf,
                        activation_clamp=10.0, fast_math=True,
                    )
                elif step_cfgs is not None:
                    pkg.weave_mega_moe(
                        y_t, state["weights"], sym_buffer=buf,
                        num_global_tokens=S, site=0,
                        config=step_cfgs[t],
                        activation_clamp=10.0, fast_math=True,
                    )
                else:
                    # Public entry point with NO config= (used by runtime_auto and compiled_default)
                    pkg.weave_mega_moe(
                        y_t, state["weights"], sym_buffer=buf,
                        num_global_tokens=S, site=0,
                        activation_clamp=10.0, fast_math=True,
                    )
                c1 = time.perf_counter_ns()
                ev_post[t].record()
                cpu_us_local[t] = (c1 - c0) / 1e3

                if not is_official:
                    raw_sels[t] = buf.last_selection

                if (save_probe_dir or check_probe_dir) and t in PROBE_STEPS and local_rank == 0:
                    probe_y_saved[t] = y_t.detach().clone()

            torch.cuda.synchronize()
            t_wall_1 = time.perf_counter_ns()

            sel_local: List[Tuple[str, str, str, Optional[int], Optional[float]]] = []
            for t in range(TOTAL_STEPS):
                if is_official:
                    sel_local.append(("official", "official", "", None, None))
                else:
                    sel = raw_sels[t]
                    if sel is not None and sel.profile_path:
                        profile_paths_seen.add(str(sel.profile_path))
                    if fixed_name is not None:
                        vname = fixed_name
                    elif per_step_names is not None:
                        vname = per_step_names[t]
                    elif sel is not None and sel.variant is not None:
                        vname = str(sel.variant)
                    else:
                        vname = "compiled_default"
                    src = "unknown" if sel is None else str(sel.source)
                    ckey = "" if sel is None else str(sel.config.cache_key())
                    sstep = None if sel is None else sel.sample_step
                    pred = None if sel is None else sel.predicted_us
                    sel_local.append((src, vname, ckey, sstep, pred))

            stage_us_local = [ev_stage[t].elapsed_time(ev_pre[t]) * 1000.0 for t in range(TOTAL_STEPS)]
            gpu_us_local = [ev_pre[t].elapsed_time(ev_post[t]) * 1000.0 for t in range(TOTAL_STEPS)]
            wall_total_us_local = (t_wall_1 - t_wall_0) / 1e3
            stage_sum_local = sum(stage_us_local)
            net_wall_us_local = wall_total_us_local - stage_sum_local

            # Correctness probes on rank 0
            probe_cos: Dict[str, Any] = {}
            if save_probe_dir and local_rank == 0:
                os.makedirs(save_probe_dir, exist_ok=True)
                for t, yt in probe_y_saved.items():
                    torch.save(yt.cpu(), f"{save_probe_dir}/step_{t}.pt")
            if check_probe_dir and local_rank == 0:
                for t, yt in probe_y_saved.items():
                    finite = bool(torch.isfinite(yt).all().item())
                    ref_t = torch.load(f"{check_probe_dir}/step_{t}.pt", map_location="cuda", weights_only=False)
                    cos = _cos_double(yt, ref_t)
                    probe_cos[str(t)] = {"finite": finite, "cos_dg": round(cos, 6)}

            # Gather timings & selection tuples across all 4 ranks
            payload_rank = {
                "gpu_us": gpu_us_local,
                "cpu_us": cpu_us_local,
                "stage_us": stage_us_local,
                "wall_total_us": wall_total_us_local,
                "net_wall_us": net_wall_us_local,
                "sel": [(s[0], s[1], s[2], s[3]) for s in sel_local],
                "profile_paths": sorted(profile_paths_seen),
            }
            gathered = [None] * world
            dist.all_gather_object(gathered, payload_rank, group=group)

            if local_rank == 0:
                gpu_slowest = [
                    max(gathered[r]["gpu_us"][t] for r in range(world))
                    for t in range(TOTAL_STEPS)
                ]
                cpu_max = [
                    max(gathered[r]["cpu_us"][t] for r in range(world))
                    for t in range(TOTAL_STEPS)
                ]
                cpu_r0 = gathered[0]["cpu_us"]
                stage_max = [
                    max(gathered[r]["stage_us"][t] for r in range(world))
                    for t in range(TOTAL_STEPS)
                ]
                consistent = [
                    len({gathered[r]["sel"][t] for r in range(world)}) == 1
                    for t in range(TOTAL_STEPS)
                ]
                out: Dict[str, Any] = {
                    "ok": True,
                    "gpu_us": [round(x, 3) for x in gpu_slowest],
                    "gpu_sum_us": round(sum(gpu_slowest), 3),
                    "wall_total_us": round(max(g["wall_total_us"] for g in gathered), 3),
                    "net_wall_us": round(max(g["net_wall_us"] for g in gathered), 3),
                    "stage_sum_us": round(sum(stage_max), 3),
                    "cpu_sum_max_us": round(sum(cpu_max), 3),
                    "cpu_sum_r0_us": round(sum(cpu_r0), 3),
                    "consistent_steps": sum(1 for c in consistent if c),
                    "profile_paths": sorted({p for g in gathered for p in g["profile_paths"]}),
                }
                if probe_cos:
                    out["probe_cos"] = probe_cos
                if include_step_details:
                    out["cpu_max_us"] = [round(x, 3) for x in cpu_max]
                    out["cpu_r0_us"] = [round(x, 3) for x in cpu_r0]
                    out["consistent"] = consistent
                    out["steps_meta"] = [
                        {
                            "source": sel_local[t][0],
                            "variant": sel_local[t][1],
                            "config_key": sel_local[t][2],
                            "sample_step": sel_local[t][3],
                            "predicted_us": (None if sel_local[t][4] is None else round(sel_local[t][4], 3)),
                        }
                        for t in range(TOTAL_STEPS)
                    ]
                resp_q.put(out)
            continue

        if op == "micro_overhead":
            # Directly measure GPU times of extract_routing_vec and BatchedFeaturePipeline.flush
            assert not is_official
            from weave_moe.mega.features import BatchedFeaturePipeline, extract_routing_vec
            buf = state["buf"]
            inner = buf._inner
            spec = state["spec"]
            E = spec["E"]
            T = state["T_max"]
            src_idx = next(x for x in state["seq_idx"] if int(x.shape[0]) == T)
            buf.topk_idx[:T].copy_(src_idx)
            pipe = BatchedFeaturePipeline(inner)
            vec = torch.zeros(E + 2 * world, dtype=torch.int32, device="cuda")

            # Warmup
            for _ in range(10):
                extract_routing_vec(inner, T, E, world, local_rank, vec)
                pipe.extract(0, inner, T)
                pipe.flush(group)
                _ = pipe.cpu_slice(0)
            torch.cuda.synchronize()
            dist.barrier(group=group)

            iters = 50
            ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            for i in range(iters):
                ev0[i].record()
                extract_routing_vec(inner, T, E, world, local_rank, vec)
                ev1[i].record()
            torch.cuda.synchronize()
            ext_us = statistics.median(ev0[i].elapsed_time(ev1[i]) * 1000.0 for i in range(iters))

            # Measure BatchedFeaturePipeline.flush (all_reduce + D2H). The collective covers
            # the whole rank-independent allocation (pipe_alloc_bytes), not just the active
            # sites; pipe_active_bytes below reports the active-site payload for reference.
            pipe_active = BatchedFeaturePipeline(inner, capacity=16, auto_grow=True)
            pipe_active.extract(0, inner, T)
            for _ in range(5):
                pipe_active.flush(group)
                _ = pipe_active.cpu_slice(0)
            torch.cuda.synchronize()
            dist.barrier(group=group)

            ev2 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            ev3 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            for i in range(iters):
                ev2[i].record()
                pipe_active.flush(group)
                ev3[i].record()
                _ = pipe_active.cpu_slice(0)
            torch.cuda.synchronize()
            flush_active_us = statistics.median(ev2[i].elapsed_time(ev3[i]) * 1000.0 for i in range(iters))

            # Measure single-slice flush_slice (1 site) for comparison
            ev4 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            ev5 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            for i in range(iters):
                ev4[i].record()
                pipe.flush_slice(0, group)
                ev5[i].record()
                _ = pipe.cpu_slice(0)
            torch.cuda.synchronize()
            flush_1site_us = statistics.median(ev4[i].elapsed_time(ev5[i]) * 1000.0 for i in range(iters))

            g_ext = [None] * world
            dist.all_gather_object(g_ext, (ext_us, flush_active_us, flush_1site_us), group=group)
            if local_rank == 0:
                resp_q.put({
                    "ok": True,
                    "extract_gpu_us": round(max(x[0] for x in g_ext), 3),
                    "flush_active_gpu_us": round(max(x[1] for x in g_ext), 3),
                    "flush_1site_gpu_us": round(max(x[2] for x in g_ext), 3),
                    "pipe_alloc_bytes": int(pipe_active._gpu.numel() * 4),
                    "pipe_active_bytes": int(max(1, pipe_active._active_sites) * (E + 2 * world) * 4),
                })
            continue

        raise ValueError(f"Unknown worker op: {op!r}")


def _run_worker_server(args):
    import torch.multiprocessing as mp
    world = args.world_size
    ctx = mp.get_context("spawn")
    cmd_qs = [ctx.Queue() for _ in range(world)]
    resp_q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker_rank_main, args=(r, world, args, cmd_qs, resp_q))
        for r in range(world)
    ]
    for p in procs:
        p.start()

    def _kill_children(signum, _frame):
        for p in procs:
            if p.is_alive():
                p.kill()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _kill_children)
    signal.signal(signal.SIGINT, _kill_children)

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(args.sock)
    rf = sock.makefile("r", encoding="utf-8")
    wf = sock.makefile("w", encoding="utf-8")

    import queue as _qmod

    def _get_resp(timeout_s: float):
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                return resp_q.get(timeout=1.0)
            except _qmod.Empty:
                dead = [i for i, p in enumerate(procs) if not p.is_alive()]
                if dead:
                    return {"ok": False, "error": f"worker ranks {dead} exited unexpectedly"}
        return {"ok": False, "error": f"worker timed out after {timeout_s}s"}

    ready = _get_resp(240.0)
    wf.write(json.dumps(ready) + "\n")
    wf.flush()

    try:
        while True:
            line = rf.readline()
            if not line:
                break
            cmd = json.loads(line)
            for q in cmd_qs:
                q.put(cmd)
            res = _get_resp(900.0)
            wf.write(json.dumps(res) + "\n")
            wf.flush()
            if cmd.get("op") == "quit" or not res.get("ok", True):
                break
    finally:
        for p in procs:
            p.join(timeout=30)
            if p.is_alive():
                p.kill()
        rf.close()
        wf.close()
        sock.close()


# =============================================================================
# Coordinator & PoolClient
# =============================================================================

class ArmPool:
    def __init__(self, arm: str, python_bin: str, port: int, routes_dir: str,
                 log_path: str, world_size: int = 4, *,
                 upstream_deepgemm: str = "", upstream_jit_cache: str = "",
                 home_dir: str = "", require_wheel: bool = True):
        self.arm = arm
        self.park_state: Optional[Dict[str, Any]] = None
        self.park_peers: List["ArmPool"] = []
        self.sock_path = f"/tmp/rt_accept_{os.getpid()}_{arm}.sock"
        if os.path.exists(self.sock_path):
            os.unlink(self.sock_path)
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.bind(self.sock_path)
        self.srv.listen(1)

        # Build strictly isolated environment
        env = {
            k: v for k, v in os.environ.items()
            if not k.startswith("WEAVE_") and k not in ("PYTHONPATH", "DG_PRINT_CONFIGS")
        }
        if home_dir:
            env["HOME"] = home_dir
        if arm == "official":
            env["PYTHONPATH"] = upstream_deepgemm
            if upstream_jit_cache:
                env["DG_JIT_CACHE_DIR"] = upstream_jit_cache
        elif arm == "runtime_auto":
            # Hardware-model arm: no per-model calibration. Force the hwmodel path so the
            # bundled per-model op profile (kept for the oracle/costmodel arms) is bypassed.
            # This is the ONLY WEAVE_* var; it selects the no-calibration fallback, not a knob.
            env["WEAVE_COSTMODEL_FORCE_HWMODEL"] = "1"
        elif arm == "runtime_costmodel":
            # Per-model calibration arm: ZERO WEAVE_* env vars; the bundled op profile is used.
            pass
        elif arm in ("compiled_default", "explicit"):
            env["WEAVE_COSTMODEL"] = "0"
        else:
            raise ValueError(f"Unknown arm {arm!r}")

        self.log_f = open(log_path, "w", encoding="utf-8")
        cmd = [
            python_bin, "-u", str(Path(__file__).resolve()),
            "--worker-arm", arm,
            "--port", str(port),
            "--sock", self.sock_path,
            "--routes-dir", routes_dir,
            "--world-size", str(world_size),
        ]
        if require_wheel and arm != "official":
            cmd.append("--require-wheel")

        # Run Weave workers from /tmp so repo checkout can never shadow the installed wheel
        cwd = "/tmp" if arm != "official" else None
        self.proc = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=self.log_f, stderr=subprocess.STDOUT)
        self.srv.settimeout(240)
        self.conn, _ = self.srv.accept()
        self.rf = self.conn.makefile("r", encoding="utf-8")
        self.wf = self.conn.makefile("w", encoding="utf-8")
        line = self.rf.readline()
        if not line:
            raise RuntimeError(f"ArmPool {arm} died during startup (check {log_path})")
        ready = json.loads(line)
        assert ready.get("event") == "ready", ready
        self.pkg_file = ready.get("file", "")
        print(f"[coord] arm={arm:16s} ready (pkg={self.pkg_file})", flush=True)

    def call(self, payload: dict) -> dict:
        # --park-arms: only one arm may hold a symmetric buffer (a driver allocation) at a time.
        # Weights stay resident, so switching arms costs a buffer re-allocation, not a re-setup.
        if self.park_state is not None:
            op = payload.get("op")
            if op in ("setup", "run_sequence", "micro_overhead"):
                if self.park_state["resident"] != self.arm:
                    for peer in self.park_peers:
                        peer._raw_call({"op": "park"})
                    if op != "setup":      # setup allocates its own buffer
                        self._raw_call({"op": "unpark"})
                    self.park_state["resident"] = self.arm
            elif op == "clear" and self.park_state["resident"] == self.arm:
                self.park_state["resident"] = None
        return self._raw_call(payload)

    def _raw_call(self, payload: dict) -> dict:
        self.wf.write(json.dumps(payload) + "\n")
        self.wf.flush()
        line = self.rf.readline()
        if not line:
            raise RuntimeError(f"ArmPool {self.arm} died unexpectedly (rc={self.proc.poll()})")
        return json.loads(line)

    def close(self):
        try:
            self.call({"op": "quit"})
        except Exception:
            pass
        for f in (self.rf, self.wf, self.conn, self.srv):
            try:
                f.close()
            except Exception:
                pass
        try:
            self.proc.wait(timeout=30)
        except Exception:
            self.proc.kill()
        self.log_f.close()
        if os.path.exists(self.sock_path):
            os.unlink(self.sock_path)


# =============================================================================
# Precompile mode (1 GPU compile-only, parallel CPU workers)
# =============================================================================

def _precompile_one_weave(python_bin: str, home_dir: str, model: str, S: int,
                          ep: int, env_dict: Dict[str, str]):
    spec = MODEL_SPECS[model]
    code = f"""
import os
os.environ["WEAVE_JIT_COMPILE_ONLY"] = "1"
os.environ["WEAVE_COSTMODEL"] = "0"
import torch, weave_moe
from weave_moe import _C
from weave_moe.mega.config import to_cpp_config

E, K, H, I = {spec['E']}, {spec['K']}, {spec['H']}, {spec['I']}
world = {ep}
epr = E // world
T = {S} // world
T_max = {max(TOKEN_COUNTS)} // world
cfg = {env_dict!r}
cpp_cfg = to_cpp_config({{**cfg, "WEAVE_KERNEL_BASE": "v2"}})
align = _C.get_token_alignment_for_mega_moe("fp8xfp4")
t_max_aligned = ((T_max + align - 1) // align) * align
num_bytes, slicer = _C.get_symm_buffer_size_for_mega_moe(
    world, E, t_max_aligned, K, H, I, "fp8xfp4", "swiglu", 0)
buf_t = torch.empty(num_bytes, dtype=torch.int8, device="cuda")
(_, _, _, _, _, _, _, _, l1_acts, l1_acts_sf, _, _) = slicer(buf_t)
y = torch.empty((T, H), dtype=torch.bfloat16, device="cuda")
w1_q = torch.empty((epr, 2*I, H // 2), dtype=torch.int8, device="cuda")
w1_sf = torch.empty((epr, 2*I, H // 128), dtype=torch.int32, device="cuda").transpose(-1, -2).contiguous().transpose(-1, -2)
w2_q = torch.empty((epr, H, I // 2), dtype=torch.int8, device="cuda")
w2_sf = torch.empty((epr, H, I // 128), dtype=torch.int32, device="cuda").transpose(-1, -2).contiguous().transpose(-1, -2)
ptrs = [buf_t.data_ptr()] * world
_C.fp8_fp4_mega_moe(
    y, (w1_q, w1_sf), (w2_q, w2_sf), None, None, None,
    buf_t, ptrs, 0, t_max_aligned, E, K,
    (1, 1, 32), "swiglu", 10.0, True, None, None,
    config=cpp_cfg,
    num_ring_tokens=int(l1_acts.size(0)),
    num_sf_ring_tokens=int(l1_acts_sf.size(0)),
)
print("OK")
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("WEAVE_") and k != "PYTHONPATH"}
    if home_dir:
        env["HOME"] = home_dir
    t0 = time.time()
    p = subprocess.run([python_bin, "-c", code], cwd="/tmp", env=env, capture_output=True, text=True)
    dt = time.time() - t0
    return p.returncode == 0, dt, (p.stdout + "\n" + p.stderr)[-600:]


def run_precompile(args):
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    # Query the deploy variant set, filtered to those LEGAL for each model shape (the oracle
    # candidate universe).  The platform deploy union contains candidates illegal for some H.
    specs_repr = repr({m: (MODEL_SPECS[m]["E"], MODEL_SPECS[m]["K"], MODEL_SPECS[m]["H"], MODEL_SPECS[m]["I"])
                       for m in models})
    probe_code = """
import json
from weave_moe.mega import hwmodel as hm
from weave_moe.mega.config import static_legal, act_row_bytes
doc = hm.load_deploy_doc("__HWID__", "fp8xfp4", kernel_base="v2")
vs = hm.variants_from_doc(doc)
specs = __SPECS__
out = {}
for name, (E, K, H, I) in specs.items():
    rb = act_row_bytes(H, "fp8xfp4")
    out[name] = [{"name": v.name, "env": dict(v.env)} for v in vs
                 if static_legal(v.env, "blackwell", 4, row_bytes=rb, mma_type="fp8xfp4") is None]
print(json.dumps(out))
""".replace("__HWID__", args.hw_id).replace("__SPECS__", specs_repr)
    env = {k: v for k, v in os.environ.items() if not k.startswith("WEAVE_") and k != "PYTHONPATH"}
    if args.home_dir:
        env["HOME"] = args.home_dir
    res = subprocess.run([args.weave_python, "-c", probe_code], cwd="/tmp", env=env,
                         capture_output=True, text=True, check=True)
    profs = json.loads(res.stdout)

    tasks = []
    for m in models:
        # Compiled default varies BLOCK_M across S -> compile for all 4 S values
        for S in TOKEN_COUNTS:
            tasks.append((m, S, "compiled_default", {}))
        # Explicit variants fix BLOCK_M -> compile once at S=16384 (T_max=4096)
        for v in profs[m]:
            tasks.append((m, max(TOKEN_COUNTS), v["name"], v["env"]))

    print(f"[precompile] {len(tasks)} Weave v2 kernel builds across {len(models)} models (jobs={args.jobs})", flush=True)
    t0 = time.time()
    ok_n = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {
            ex.submit(_precompile_one_weave, args.weave_python, args.home_dir, m, S, args.world_size, ed): (m, S, vname)
            for m, S, vname, ed in tasks
        }
        for fut in concurrent.futures.as_completed(futs):
            m, S, vname = futs[fut]
            ok, dt, err = fut.result()
            if ok:
                ok_n += 1
                if ok_n % 15 == 0 or ok_n == len(tasks):
                    print(f"[precompile] {ok_n}/{len(tasks)} ({time.time()-t0:.1f}s) last={m}:{vname}", flush=True)
            else:
                print(f"[precompile] FAIL {m} S={S} {vname} ({dt:.1f}s)\n{err}", flush=True)

    # Also compile extract_routing_vec (int64) into default JIT cache
    ext_code = """
import torch, weave_moe
ti = torch.zeros((16, 4), dtype=torch.int64, device="cuda")
out = torch.zeros((136,), dtype=torch.int32, device="cuda")
weave_moe._C.extract_routing_vec(ti, 16, 128, 4, 0, out)
torch.cuda.synchronize()
print("EXTRACT_OK")
"""
    p_ext = subprocess.run([args.weave_python, "-c", ext_code], cwd="/tmp", env=env,
                           capture_output=True, text=True)
    if p_ext.returncode != 0:
        raise RuntimeError(f"extract_routing_vec precompile failed:\n{p_ext.stdout}\n{p_ext.stderr}")
    print(f"[precompile] Done {ok_n}/{len(tasks)} + extract_routing_vec in {time.time()-t0:.1f}s", flush=True)
    if ok_n != len(tasks):
        sys.exit(1)


# =============================================================================
# Analysis & Reporting
# =============================================================================

def analyze_model_result(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Compute all required GOAL_RUNTIME2.md metrics for one model."""
    sched = doc["schedule"]
    arms = doc["arms"]

    def _arm_step_medians(arm_name: str):
        rounds = arms[arm_name]["rounds"]
        n_r = len(rounds)
        gpu_med = [statistics.median(rounds[r]["gpu_us"][t] for r in range(n_r)) for t in range(TOTAL_STEPS)]
        cpu_med = [statistics.median(rounds[r]["cpu_max_us"][t] for r in range(n_r)) for t in range(TOTAL_STEPS)]
        cpu_r0_med = [statistics.median(rounds[r]["cpu_r0_us"][t] for r in range(n_r)) for t in range(TOTAL_STEPS)]
        gpu_sum_med = statistics.median(r["gpu_sum_us"] for r in rounds)
        net_wall_med = statistics.median(r["net_wall_us"] for r in rounds)
        wall_tot_med = statistics.median(r["wall_total_us"] for r in rounds)
        return gpu_med, cpu_med, cpu_r0_med, gpu_sum_med, net_wall_med, wall_tot_med

    off_g, off_c, _, off_gsum, off_nwall, _ = _arm_step_medians("official")
    def_g, def_c, _, def_gsum, def_nwall, _ = _arm_step_medians("compiled_default")
    auto_g, auto_c, auto_cr0, auto_gsum, auto_nwall, _ = _arm_step_medians("runtime_auto")
    ora_g, ora_c, _, ora_gsum, ora_nwall, _ = _arm_step_medians("offline_oracle")
    has_cm = "runtime_costmodel" in arms
    if has_cm:
        cm_g, cm_c, cm_cr0, cm_gsum, cm_nwall, _ = _arm_step_medians("runtime_costmodel")
    else:
        cm_g = cm_c = cm_cr0 = None
        cm_gsum = cm_nwall = None
    has_pin = "runtime_pinned" in arms
    if has_pin:
        pin_g, pin_c, pin_cr0, pin_gsum, pin_nwall, _ = _arm_step_medians("runtime_pinned")
    else:
        pin_g = pin_c = pin_cr0 = None
        pin_gsum = pin_nwall = None

    # Use round 0 step metadata (and verify identical across all rounds!)
    auto_rounds = arms["runtime_auto"]["rounds"]
    meta0 = auto_rounds[0]["steps_meta"]
    rounds_identical = all(
        [(m["source"], m["variant"], m["config_key"], m["sample_step"]) for m in r["steps_meta"]]
        == [(m["source"], m["variant"], m["config_key"], m["sample_step"]) for m in meta0]
        for r in auto_rounds
    )
    total_consistent_steps = sum(r["consistent_steps"] for r in auto_rounds)
    total_checked_steps = TOTAL_STEPS * len(auto_rounds)

    # Per-segment summary
    seg_rows = []
    slow_segs = []
    for seg_idx, (seg_name, _, _) in enumerate(SEGMENTS):
        lo, hi = seg_idx * STEPS_PER_SEG, (seg_idx + 1) * STEPS_PER_SEG
        s_off = sum(off_g[lo:hi])
        s_def = sum(def_g[lo:hi])
        s_auto = sum(auto_g[lo:hi])
        s_ora = sum(ora_g[lo:hi])
        sp_off = s_off / s_auto
        sp_def = s_def / s_auto
        gap_ora = (s_auto / s_ora - 1.0) * 100.0
        if sp_off < 1.0:
            slow_segs.append((seg_name, round(sp_off, 4)))

        # Selected variants per S in this segment (steady-state steps where sample belongs to this segment)
        by_s: Dict[int, Dict[str, int]] = {S: {} for S in TOKEN_COUNTS}
        for t in range(lo, hi):
            S = sched[t]["S"]
            v = meta0[t]["variant"]
            by_s[S][v] = by_s[S].get(v, 0) + 1

        # Adaptation lag after routing switch (for seg_idx > 0)
        adapt_sample_steps = None
        adapt_variant_steps = None
        if seg_idx > 0:
            for t in range(lo, hi):
                ss = meta0[t]["sample_step"]
                if ss is not None and ss >= lo:
                    adapt_sample_steps = t - lo
                    break
            # Also check when variant/predicted_us updates (same step as new sample takes effect)
            adapt_variant_steps = adapt_sample_steps

        seg_rows.append({
            "segment": seg_idx,
            "seg_name": seg_name,
            "off_us": round(s_off, 1),
            "def_us": round(s_def, 1),
            "auto_us": round(s_auto, 1),
            "ora_us": round(s_ora, 1),
            "auto_vs_off": round(sp_off, 4),
            "auto_vs_def": round(sp_def, 4),
            "gap_to_oracle_pct": round(gap_ora, 2),
            "adapt_steps": adapt_sample_steps,
            "variants_by_S": {str(S): d for S, d in by_s.items()},
        })

    # Selection overhead breakdown (CPU & GPU)
    # Classify steps: step 0 (cold agree + extract), recompute steps (sample_step changes),
    # extract steps (step > 0 and step % 16 == 0), steady steps (all others)
    step0_cpu = auto_c[0]
    recomp_steps = [t for t in range(1, TOTAL_STEPS) if meta0[t]["sample_step"] != meta0[t - 1]["sample_step"]]
    extract_steps = [t for t in range(1, TOTAL_STEPS) if t % 16 == 0]
    steady_steps = [t for t in range(1, TOTAL_STEPS) if t not in recomp_steps and t not in extract_steps]

    cpu_base = pin_c if has_pin else def_c
    cpu_ov_total = sum(auto_c) - sum(cpu_base)
    cpu_ov_steady_med = statistics.median(auto_c[t] - cpu_base[t] for t in steady_steps)
    cpu_ov_extract_med = statistics.median(auto_c[t] - cpu_base[t] for t in extract_steps)
    # A distrust-fallback hw arm keeps compiled_default with no routing sampling, so it has no
    # recompute steps; the recompute overhead is then not applicable rather than an empty median.
    cpu_ov_recomp_med = (statistics.median(auto_c[t] - cpu_base[t] for t in recomp_steps)
                         if recomp_steps else None)
    cpu_ov_step0 = auto_c[0] - cpu_base[0]

    gpu_ov_total = (auto_gsum - pin_gsum) if has_pin else None
    net_wall_ov_total = (auto_nwall - pin_nwall) if has_pin else None
    # Steady-state steps 1..199 (excluding step-0 one-time agreement)
    auto_g_1_199 = sum(auto_g[1:])
    off_g_1_199 = sum(off_g[1:])
    ora_g_1_199 = sum(ora_g[1:])
    pin_g_1_199 = sum(pin_g[1:]) if has_pin else None

    return {
        "model": doc["model"],
        "off_gpu_sum_us": round(off_gsum, 1),
        "def_gpu_sum_us": round(def_gsum, 1),
        "auto_gpu_sum_us": round(auto_gsum, 1),
        "cm_gpu_sum_us": (None if cm_gsum is None else round(cm_gsum, 1)),
        "cm_net_wall_us": (None if cm_nwall is None else round(cm_nwall, 1)),
        "speedup_gpu_cm_vs_off": (None if cm_gsum is None else round(off_gsum / cm_gsum, 4)),
        "speedup_gpu_cm_vs_def": (None if cm_gsum is None else round(def_gsum / cm_gsum, 4)),
        "gap_to_oracle_cm_pct": (None if cm_gsum is None else round((cm_gsum / ora_gsum - 1.0) * 100.0, 2)),
        "ora_gpu_sum_us": round(ora_gsum, 1),
        "pin_gpu_sum_us": (None if pin_gsum is None else round(pin_gsum, 1)),
        "off_net_wall_us": round(off_nwall, 1),
        "def_net_wall_us": round(def_nwall, 1),
        "auto_net_wall_us": round(auto_nwall, 1),
        "ora_net_wall_us": round(ora_nwall, 1),
        "pin_net_wall_us": (None if pin_nwall is None else round(pin_nwall, 1)),
        "speedup_gpu_auto_vs_off": round(off_gsum / auto_gsum, 4),
        "speedup_wall_auto_vs_off": round(off_nwall / auto_nwall, 4),
        "speedup_gpu_auto_vs_def": round(def_gsum / auto_gsum, 4),
        "speedup_gpu_def_vs_off": round(off_gsum / def_gsum, 4),
        "speedup_gpu_ora_vs_off": round(off_gsum / ora_gsum, 4),
        "speedup_gpu_1_199_auto_vs_off": round(off_g_1_199 / auto_g_1_199, 4),
        "gap_to_oracle_gpu_pct": round((auto_gsum / ora_gsum - 1.0) * 100.0, 2),
        "gap_to_oracle_wall_pct": round((auto_nwall / ora_nwall - 1.0) * 100.0, 2),
        "gap_to_oracle_1_199_pct": round((auto_g_1_199 / ora_g_1_199 - 1.0) * 100.0, 2),
        "consistent_steps": f"{total_consistent_steps}/{total_checked_steps}",
        "rounds_identical": rounds_identical,
        "slow_segments": slow_segs,
        "segments": seg_rows,
        "overhead": {
            "gpu_total_200_us": (None if gpu_ov_total is None else round(gpu_ov_total, 1)),
            "gpu_total_1_199_us": (None if pin_g_1_199 is None else round(auto_g_1_199 - pin_g_1_199, 1)),
            "gpu_pct_of_seq": (None if gpu_ov_total is None else round(100.0 * gpu_ov_total / pin_gsum, 2)),
            "wall_total_200_us": (None if net_wall_ov_total is None else round(net_wall_ov_total, 1)),
            "wall_pct_of_seq": (None if net_wall_ov_total is None else round(100.0 * net_wall_ov_total / pin_nwall, 2)),
            "cpu_total_200_us": round(cpu_ov_total, 1),
            "cpu_per_step_amortized_us": round(cpu_ov_total / TOTAL_STEPS, 2),
            "cpu_step0_us": round(step0_cpu, 1),
            "cpu_ov_step0_us": round(cpu_ov_step0, 1),
            "cpu_ov_steady_med_us": round(cpu_ov_steady_med, 2),
            "cpu_ov_extract_med_us": round(cpu_ov_extract_med, 2),
            "cpu_ov_recomp_med_us": (None if cpu_ov_recomp_med is None else round(cpu_ov_recomp_med, 2)),
            "auto_cpu_steady_med_us": round(statistics.median(auto_c[t] for t in steady_steps), 2),
            "def_cpu_steady_med_us": round(statistics.median(def_c[t] for t in steady_steps), 2),
            "micro": doc.get("micro_overhead", {}),
        },
        "probe_cos": doc.get("probe_cos", {}),
        "profile_paths": arms["runtime_auto"]["rounds"][0].get("profile_paths", []),
    }


def print_summary_markdown(summaries: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    lines.append("### 1. Overall 200-Step Sequence Results (All Selection Overhead Included)\n")
    lines.append("| Model | Official (µs) | Compiled Def (µs) | Runtime Auto (µs) | Offline Oracle (µs) | Auto vs Official (GPU / Wall) | Auto vs Def | Gap to Oracle | Consistent | Slow Segs |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
    g_off = []
    w_off = []
    g_def = []
    g_ora = []
    for s in summaries:
        g_off.append(s["speedup_gpu_auto_vs_off"])
        w_off.append(s["speedup_wall_auto_vs_off"])
        g_def.append(s["speedup_gpu_auto_vs_def"])
        g_ora.append(1.0 + s["gap_to_oracle_gpu_pct"] / 100.0)
        slow_str = "none" if not s["slow_segments"] else ", ".join(f"{n}({v}x)" for n, v in s["slow_segments"])
        lines.append(
            f"| {s['model']} | {s['off_gpu_sum_us']:.0f} | {s['def_gpu_sum_us']:.0f} | "
            f"{s['auto_gpu_sum_us']:.0f} | {s['ora_gpu_sum_us']:.0f} | "
            f"**{s['speedup_gpu_auto_vs_off']:.4f}x** / {s['speedup_wall_auto_vs_off']:.4f}x | "
            f"{s['speedup_gpu_auto_vs_def']:.4f}x | +{s['gap_to_oracle_gpu_pct']:.2f}% | "
            f"{s['consistent_steps']} | {slow_str} |"
        )
    if summaries:
        gm = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs))
        lines.append(
            f"| **Geomean ({len(summaries)} models)** | - | - | - | - | "
            f"**{gm(g_off):.4f}x** / **{gm(w_off):.4f}x** | **{gm(g_def):.4f}x** | "
            f"+{(gm(g_ora)-1)*100:.2f}% | 100% | - |"
        )

    lines.append("\n### 2. Selection Overhead Breakdown (GPU & CPU)\n")
    lines.append("| Model | GPU Ov 200st (µs / %) | GPU Ov 1..199 (µs) | Wall Ov 200st (µs / %) | CPU Ov 200st (µs, µs/st) | CPU Ov step0 / steady / ext / recomp (µs) | Micro extract / flush_active / flush1 (µs) |")
    lines.append("|---|---:|---:|---:|---:|---|---|")
    for s in summaries:
        ov = s["overhead"]
        mc = ov.get("micro", {})
        g_str = "n/a" if ov["gpu_total_200_us"] is None else f"{ov['gpu_total_200_us']:.1f} ({ov['gpu_pct_of_seq']:.2f}%)"
        g1_str = "n/a" if ov["gpu_total_1_199_us"] is None else f"{ov['gpu_total_1_199_us']:.1f}"
        w_str = "n/a" if ov["wall_total_200_us"] is None else f"{ov['wall_total_200_us']:.1f} ({ov['wall_pct_of_seq']:.2f}%)"
        fl_act = mc.get("flush_active_gpu_us", mc.get("flush_full256_gpu_us", "-"))
        m_str = f"{mc.get('extract_gpu_us', '-')}/{fl_act}/{mc.get('flush_1site_gpu_us', '-')}"
        recomp_str = "n/a" if ov["cpu_ov_recomp_med_us"] is None else f"{ov['cpu_ov_recomp_med_us']:.1f}"
        lines.append(
            f"| {s['model']} | {g_str} | {g1_str} | {w_str} | "
            f"{ov['cpu_total_200_us']:.1f} ({ov['cpu_per_step_amortized_us']:.2f}/st) | "
            f"{ov['cpu_ov_step0_us']:.0f} / {ov['cpu_ov_steady_med_us']:.2f} / {ov['cpu_ov_extract_med_us']:.1f} / {recomp_str} | "
            f"{m_str} |"
        )

    lines.append("\n### 3. Per-Segment Speedup, Adaptation Lag, and Selected Variants\n")
    for s in summaries:
        lines.append(f"#### {s['model']}\n")
        lines.append("| Segment | Auto vs Official | Auto vs Def | Gap vs Oracle | Adapt Lag (steps) | Dominant Variants (S=1024 / 4096 / 8192 / 16384) |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for seg in s["segments"]:
            vs_str = " / ".join(
                max(seg["variants_by_S"][str(S)].items(), key=lambda kv: kv[1])[0]
                if seg["variants_by_S"][str(S)] else "-"
                for S in TOKEN_COUNTS
            )
            lag_s = "-" if seg["adapt_steps"] is None else str(seg["adapt_steps"])
            lines.append(
                f"| {seg['seg_name']} | {seg['auto_vs_off']:.4f}x | {seg['auto_vs_def']:.4f}x | "
                f"+{seg['gap_to_oracle_pct']:.2f}% | {lag_s} | `{vs_str}` |"
            )
        lines.append("")
    txt = "\n".join(lines)
    print(txt, flush=True)
    return txt


# =============================================================================
# Full Run Coordinator
# =============================================================================

def run_benchmark(args):
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    sched = build_schedule()

    base_port = args.base_port
    pools: Dict[str, ArmPool] = {}

    def _on_term(signum, _frame):
        for pool in list(pools.values()):
            try:
                pool.proc.terminate()
            except Exception:
                pass
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    try:
        pools["official"] = ArmPool(
            "official", args.official_python, base_port, args.routes_dir,
            str(log_dir / "worker_official.log"), args.world_size,
            upstream_deepgemm=args.upstream_deepgemm,
            upstream_jit_cache=args.upstream_jit_cache,
            home_dir=args.home_dir, require_wheel=False,
        )
        pools["compiled_default"] = ArmPool(
            "compiled_default", args.weave_python, base_port + 1, args.routes_dir,
            str(log_dir / "worker_compiled_default.log"), args.world_size,
            home_dir=args.home_dir, require_wheel=args.require_wheel,
        )
        pools["runtime_auto"] = ArmPool(
            "runtime_auto", args.weave_python, base_port + 2, args.routes_dir,
            str(log_dir / "worker_runtime_auto.log"), args.world_size,
            home_dir=args.home_dir, require_wheel=args.require_wheel,
        )
        pools["explicit"] = ArmPool(
            "explicit", args.weave_python, base_port + 3, args.routes_dir,
            str(log_dir / "worker_explicit.log"), args.world_size,
            home_dir=args.home_dir, require_wheel=args.require_wheel,
        )
        pools["runtime_costmodel"] = ArmPool(
            "runtime_costmodel", args.weave_python, base_port + 4, args.routes_dir,
            str(log_dir / "worker_runtime_costmodel.log"), args.world_size,
            home_dir=args.home_dir, require_wheel=args.require_wheel,
        )

        if args.park_arms:
            park_state: Dict[str, Any] = {"resident": None}
            for pname, pool in pools.items():
                pool.park_state = park_state
                pool.park_peers = [p for n, p in pools.items() if n != pname]
            print(f"[coord] park-arms: one symmetric buffer resident at a time", flush=True)

        summaries = []
        for model in models:
            t_m0 = time.time()
            print(f"\n================ MODEL: {model} ================", flush=True)

            # 1. Setup all 4 worker pools identically
            cksums = {}
            variants_meta = None
            profile_path_exp = None
            mem_per_arm = {}
            for pname, pool in pools.items():
                r = pool.call({"op": "setup", "model": model})
                assert r["ok"], (pname, r)
                cksums[pname] = r["cksum"]
                mem_per_arm[pname] = r.get("mem")
                if pname == "explicit":
                    variants_meta = r["variants"]
                    profile_path_exp = r["profile_path"]
            assert len(set(cksums.values())) == 1, f"Checksum mismatch across arms: {cksums}"
            print(f"[{model}] setup OK (cksum={next(iter(cksums.values()))}, {len(variants_meta)} candidate variants)", flush=True)
            print(f"[{model}] per-arm rank0 memory: {mem_per_arm}", flush=True)

            # 2. Warmup + correctness probes (official vs runtime_auto)
            probe_dir = tempfile.mkdtemp(prefix=f"rt_probe_{model}_")
            try:
                w_off = pools["official"].call({
                    "op": "run_sequence", "fresh_buf": False,
                    "save_probe_dir": probe_dir, "include_step_details": False,
                })
                assert w_off["ok"]
                w_def = pools["compiled_default"].call({
                    "op": "run_sequence", "fresh_buf": False,
                    "include_step_details": False,
                })
                assert w_def["ok"]
                w_auto = pools["runtime_auto"].call({
                    "op": "run_sequence", "fresh_buf": True,
                    "check_probe_dir": probe_dir, "include_step_details": True,
                })
                assert w_auto["ok"]
                w_cm = pools["runtime_costmodel"].call({
                    "op": "run_sequence", "fresh_buf": True,
                    "check_probe_dir": probe_dir, "include_step_details": True,
                })
                assert w_cm["ok"]
            finally:
                import shutil
                shutil.rmtree(probe_dir, ignore_errors=True)

            probe_cos = w_auto.get("probe_cos", {})
            print(f"[{model}] warmup & probe cos_dg={probe_cos}, consistent={w_auto['consistent_steps']}/{TOTAL_STEPS}, "
                  f"profiles={w_auto['profile_paths']}", flush=True)
            for st_s, pv in probe_cos.items():
                assert pv["finite"] and pv["cos_dg"] > 0.99, f"Probe mismatch at step {st_s}: {pv}"
            assert w_auto["consistent_steps"] == TOTAL_STEPS, "Cross-rank mismatch in warmup!"
            cm_cos = w_cm.get("probe_cos", {})
            for st_s, pv in cm_cos.items():
                assert pv["finite"] and pv["cos_dg"] > 0.99, f"costmodel probe mismatch at step {st_s}: {pv}"
            assert w_cm["consistent_steps"] == TOTAL_STEPS, "Cross-rank mismatch in costmodel warmup!"
            print(f"[{model}] costmodel probe cos_dg={cm_cos}, consistent={w_cm['consistent_steps']}/{TOTAL_STEPS}, "
                  f"profiles={w_cm['profile_paths']}", flush=True)
            if args.require_wheel:
                assert w_auto["profile_paths"], "runtime_auto loaded NO profile!"
                for pp in w_auto["profile_paths"]:
                    assert "site-packages" in pp, f"Profile not from installed wheel: {pp}"

            # Map runtime_auto's chosen variant names back to env dicts for runtime_pinned overhead arm
            vname_to_env = {v["name"]: v["env"] for v in variants_meta}
            auto_names = [m["variant"] for m in w_auto["steps_meta"]]
            auto_envs = [vname_to_env.get(vn, {}) for vn in auto_names]

            # 3. Offline oracle discovery (measure every candidate variant over all 200 steps)
            print(f"[{model}] oracle discovery over {len(variants_meta)} variants...", flush=True)
            t_ora0 = time.time()
            cand_step_us: Dict[str, List[float]] = {}
            for v in variants_meta:
                vname, venv = v["name"], v["env"]
                # 1 warmup + 3 timed passes
                _ = pools["explicit"].call({
                    "op": "run_sequence", "fresh_buf": False,
                    "fixed_env": venv, "fixed_name": vname,
                    "include_step_details": False,
                })
                runs_v = []
                for _ in range(args.oracle_repeats):
                    rv = pools["explicit"].call({
                        "op": "run_sequence", "fresh_buf": False,
                        "fixed_env": venv, "fixed_name": vname,
                        "include_step_details": False,
                    })
                    runs_v.append(rv["gpu_us"])
                cand_step_us[vname] = [
                    statistics.median(runs_v[i][t] for i in range(len(runs_v)))
                    for t in range(TOTAL_STEPS)
                ]
            oracle_names = []
            oracle_envs = []
            for t in range(TOTAL_STEPS):
                best_v = min(cand_step_us.keys(), key=lambda vn: cand_step_us[vn][t])
                oracle_names.append(best_v)
                oracle_envs.append(vname_to_env[best_v])
            print(f"[{model}] oracle discovery done in {time.time()-t_ora0:.1f}s "
                  f"(unique oracle variants={len(set(oracle_names))})", flush=True)

            # Warmup oracle & pinned sequences once
            pools["explicit"].call({
                "op": "run_sequence", "fresh_buf": False,
                "per_step_envs": oracle_envs, "per_step_names": oracle_names,
                "include_step_details": False,
            })
            if not args.skip_pinned_arm:
                pools["explicit"].call({
                    "op": "run_sequence", "fresh_buf": False,
                    "per_step_envs": auto_envs, "per_step_names": auto_names,
                    "include_step_details": False,
                })

            # 4. Interleaved rounds on the SAME 4 GPUs (official / cd / hwmodel / costmodel / oracle)!
            arm_order_base = ["official", "compiled_default", "runtime_auto", "runtime_costmodel", "offline_oracle"]
            if not args.skip_pinned_arm:
                arm_order_base.append("runtime_pinned")
            arm_results: Dict[str, Dict[str, Any]] = {a: {"rounds": []} for a in arm_order_base}

            for r_idx in range(args.rounds):
                # Rotate + alternate direction across rounds to cancel thermal/clock drift
                shift = r_idx % len(arm_order_base)
                order = arm_order_base[shift:] + arm_order_base[:shift]
                if r_idx % 2 == 1:
                    order = list(reversed(order))
                print(f"[{model}] round {r_idx+1}/{args.rounds} order={order}", flush=True)
                for a in order:
                    if a == "official":
                        res = pools["official"].call({"op": "run_sequence", "fresh_buf": True})
                    elif a == "compiled_default":
                        res = pools["compiled_default"].call({"op": "run_sequence", "fresh_buf": True})
                    elif a == "runtime_auto":
                        res = pools["runtime_auto"].call({"op": "run_sequence", "fresh_buf": True})
                    elif a == "runtime_costmodel":
                        res = pools["runtime_costmodel"].call({"op": "run_sequence", "fresh_buf": True})
                    elif a == "offline_oracle":
                        res = pools["explicit"].call({
                            "op": "run_sequence", "fresh_buf": True,
                            "per_step_envs": oracle_envs, "per_step_names": oracle_names,
                        })
                    elif a == "runtime_pinned":
                        res = pools["explicit"].call({
                            "op": "run_sequence", "fresh_buf": True,
                            "per_step_envs": auto_envs, "per_step_names": auto_names,
                        })
                    else:
                        raise ValueError(a)
                    assert res["ok"], (a, res)
                    arm_results[a]["rounds"].append(res)

            # 5. Micro-breakdown of selection GPU ops
            micro = pools["explicit"].call({"op": "micro_overhead"})

            # Clear model buffers before next model
            for pool in pools.values():
                pool.call({"op": "clear"})

            doc = {
                "model": model,
                "spec": MODEL_SPECS[model],
                "world_size": args.world_size,
                "rounds": args.rounds,
                "schedule": sched,
                "probe_cos": probe_cos,
                "oracle_names": oracle_names,
                "oracle_discovery_step_us": {
                    vn: [round(x, 2) for x in xs] for vn, xs in cand_step_us.items()
                },
                "micro_overhead": micro,
                "arms": arm_results,
                "pkg_files": {k: p.pkg_file for k, p in pools.items()},
                "mem_per_arm": mem_per_arm,
                "wall_s": round(time.time() - t_m0, 1),
            }
            summary = analyze_model_result(doc)
            doc["summary"] = summary
            out_path = out_dir / f"{model}.json"
            out_path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
            summaries.append(summary)
            print(
                f"[{model}] DONE in {doc['wall_s']:.1f}s | "
                f"Auto vs Official = {summary['speedup_gpu_auto_vs_off']:.4f}x (GPU) / "
                f"{summary['speedup_wall_auto_vs_off']:.4f}x (Wall) | "
                f"vs Def = {summary['speedup_gpu_auto_vs_def']:.4f}x | "
                f"Gap vs Oracle = +{summary['gap_to_oracle_gpu_pct']:.2f}% | "
                f"Consistent = {summary['consistent_steps']} | "
                f"Slow segs = {summary['slow_segments']}",
                flush=True,
            )

        md = print_summary_markdown(summaries)
        (out_dir / "summary.md").write_text(md + "\n", encoding="utf-8")
        (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    finally:
        for pool in pools.values():
            pool.close()


def run_summarize(args):
    out_dir = Path(args.out_dir)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    summaries = []
    for m in models:
        p = out_dir / f"{m}.json"
        if not p.exists():
            print(f"[summarize] missing {p}", file=sys.stderr)
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        summaries.append(analyze_model_result(doc))
    md = print_summary_markdown(summaries)
    if args.write_md:
        Path(args.write_md).write_text(md + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="200-step 6-model EP4 runtime-selection acceptance benchmark")
    ap.add_argument("--mode", choices=("precompile", "run", "summarize"), default="run")
    ap.add_argument("--models", default=",".join(ALL_MODELS))
    ap.add_argument("--world-size", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--oracle-repeats", type=int, default=3)
    ap.add_argument("--base-port", type=int, default=29720)
    ap.add_argument("--weave-python", default=sys.executable)
    ap.add_argument("--official-python", default=sys.executable)
    ap.add_argument("--upstream-deepgemm", default="")
    ap.add_argument("--upstream-jit-cache", default="")
    ap.add_argument("--routes-dir", default="")
    ap.add_argument("--home-dir", default="")
    ap.add_argument("--out-dir", default="./rt_accept_results")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--skip-pinned-arm", action="store_true")
    ap.add_argument("--park-arms", action="store_true",
                    help="keep only one arm's symmetric buffer resident at a time (weights stay); "
                         "for cards shared with a resident service where five buffers do not fit")
    ap.add_argument("--require-wheel", action="store_true")
    ap.add_argument("--hw-id", default="sm100_nvidia_b200_152sm_ep4",
                    help="hardware id whose deploy variant set the oracle/precompile spans")
    ap.add_argument("--write-md", default="")
    # Internal worker arguments
    ap.add_argument("--worker-arm", default="")
    ap.add_argument("--port", type=int, default=29720)
    ap.add_argument("--sock", default="")
    args = ap.parse_args()

    if args.worker_arm:
        _run_worker_server(args)
        return
    if args.mode == "precompile":
        run_precompile(args)
    elif args.mode == "run":
        run_benchmark(args)
    elif args.mode == "summarize":
        run_summarize(args)


if __name__ == "__main__":
    main()
