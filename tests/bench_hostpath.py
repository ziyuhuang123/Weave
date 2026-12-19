#!/usr/bin/env python3
"""hostpath-cpp: C++ launch-path timing / bitwise correctness / error cases / graph.

Single GPU, EP1. Run under either venv (before = pristine integration wheel,
after = modified wheel). The after wheel additionally honours
WEAVE_HOST_FAST_PATH=0/1 and WEAVE_HOST_PATH_PROFILE=1 (read once at startup).

Shapes: hidden=4096, topk=8, experts=256, intermediate=1024, CAP=2048,
tokens in {512, 2048}; fp8xfp4 (v2_inference base) and fp4xfp4 (weave NVFP4 v1).

Timing protocol (per brief): 2000 consecutive calls, time.perf_counter wraps
ONLY the _C call line, median reported. A paced cross-check (sync every 64
calls, outside the timed window) and CUDA-event single-call kernel times are
reported alongside so queue backpressure is visible.

Outputs: <outdir>/<tag>.json plus <outdir>/<tag>.correct.pt (correct mode).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import socket
import statistics
import time

import torch
import torch.distributed as dist

import weave_moe
from weave_moe import _C
from weave_moe.mega.config import to_cpp_config
from weave_moe.utils import per_token_cast_to_fp8, per_token_cast_to_fp4

E, K, H, I, CAP = 256, 8, 4096, 1024, 2048
SEED = 20261205


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def sha(t: torch.Tensor) -> str:
    b = t.detach().cpu().contiguous()
    if b.dtype in (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2):
        b = b.view(torch.uint8)
    return hashlib.sha256(b.numpy().tobytes()).hexdigest()


def make_group():
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{_free_port()}",
                            rank=0, world_size=1, timeout=datetime.timedelta(seconds=300))
    torch.cuda.set_device(0)
    return dist.group.WORLD


# ---------------------------------------------------------------------------
# Operand builders (identical bytes in every arm: seeded generators)
# ---------------------------------------------------------------------------
def cast_w_fp4(bf16):
    g, n, k = bf16.shape
    w = torch.empty((g, n, k // 2), device="cuda", dtype=torch.int8)
    sf = torch.empty((g, n, k // 32), device="cuda", dtype=torch.float)
    for i in range(g):
        w[i], sf[i] = per_token_cast_to_fp4(bf16[i], use_ue8m0=True, gran_k=32)
    sf = weave_moe.transform_sf_into_required_layout(sf, n, k, (1, 32), g)
    return w, sf


def cast_w_nvfp4(bf16):
    g, n, k = bf16.shape
    w = torch.empty((g, n, k // 2), device="cuda", dtype=torch.int8)
    sf = torch.empty((g, n, k // 64), device="cuda", dtype=torch.int32)
    for i in range(g):
        q, s = weave_moe.quantize_nvfp4(bf16[i], pack_sf=True)
        w[i] = q.view(torch.int8)
        sf[i] = s
    sf = sf.transpose(-1, -2).contiguous().transpose(-1, -2)
    return w, sf


def routing(t, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.randn((t, E), dtype=torch.float, device="cuda", generator=g)
    tw, ti = torch.topk(scores, K, dim=-1, largest=True, sorted=False)
    tw = tw.softmax(dim=-1)
    return ti.contiguous(), tw.contiguous()


class Cell:
    """One (precision, tokens) launch cell with its operands and _C closures."""

    def __init__(self, group, prec, t):
        self.prec, self.t = prec, t
        self.buf = weave_moe.get_symm_buffer_for_mega_moe(
            group, E, CAP, K, H, I, num_shared_experts=0, mma_type=prec)
        g = torch.Generator(device="cuda").manual_seed(SEED + t)
        self.x = torch.randn((t, H), dtype=torch.bfloat16, device="cuda", generator=g) * 0.1
        self.ti, self.tw = routing(t, SEED + 7 * t)
        wl1 = torch.randn((E, 2 * I, H), dtype=torch.bfloat16, device="cuda", generator=g) * 0.05
        wl2 = torch.randn((E, H, I), dtype=torch.bfloat16, device="cuda", generator=g) * 0.05
        if prec == "fp8xfp4":
            l1, l2 = cast_w_fp4(wl1), cast_w_fp4(wl2)
            self.recipe = (1, 1, 32)
        else:
            l1, l2 = cast_w_nvfp4(wl1), cast_w_nvfp4(wl2)
            self.recipe = (1, 1, 16)
        self.l1, self.l2 = weave_moe.transform_weights_for_mega_moe(l1, l2)
        self.y = torch.empty((t, H), dtype=torch.bfloat16, device="cuda")
        self.stats = torch.zeros((E,), dtype=torch.int, device="cuda")
        self.stats0 = torch.randint(0, 100, (E,), dtype=torch.int, device="cuda",
                                    generator=torch.Generator(device="cuda").manual_seed(SEED + t))
        # Explicit EMPTY config (not startup_env): WEAVE_HOST_FAST_PATH / PROFILE
        # env vars would otherwise leak into the startup snapshot, change the
        # nvfp4 kernel-source comment and fork the JIT cache key per arm.
        # Empty config => default knobs, identical kernel sources in every arm.
        self.cfg = to_cpp_config({})
        b = self.buf
        self.ring_kw = {}
        if getattr(b, "num_ring_tokens", None) is not None:
            self.ring_kw = dict(num_ring_tokens=b.num_ring_tokens,
                                num_sf_ring_tokens=getattr(b, "num_sf_ring_tokens", None))
        # staged inputs for the main kernel (elementwise, deterministic)
        if prec == "fp8xfp4":
            xq, xsf = per_token_cast_to_fp8(self.x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
            self.xq, self.xsf = xq, xsf
        else:
            xq, xsf = weave_moe.quantize_nvfp4(self.x, pack_sf=True)
            self.xq, self.xsf = xq.view(torch.uint8), xsf

    def stage(self):
        b = self.buf
        b.x[:self.t].copy_(self.xq)
        b.x_sf[:self.t].copy_(self.xsf)
        b.topk_idx[:self.t].copy_(self.ti)
        b.topk_weights[:self.t].copy_(self.tw)
        self.stats.copy_(self.stats0)

    def call_main(self):
        b = self.buf
        if self.prec == "fp8xfp4":
            _C.fp8_fp4_mega_moe(
                self.y, self.l1, self.l2, None, None, self.stats,
                b.buffer, b.handle.buffer_ptrs, b.group.rank(),
                b.num_max_tokens_per_rank, b.num_experts, b.num_topk,
                self.recipe, "swiglu", None, True, None, None,
                config=self.cfg, **self.ring_kw)
        else:
            _C.fp4_fp4_mega_moe(
                self.y, self.l1, self.l2, None, None, None, self.stats,
                b.buffer, b.handle.buffer_ptrs, b.group.rank(),
                b.num_max_tokens_per_rank, b.num_experts, b.num_topk,
                self.recipe, "swiglu", None, True,
                None, None, None, 1.0,
                config=self.cfg, **self.ring_kw)

    def call_pre(self):
        b = self.buf
        _C.mega_moe_pre_dispatch(
            self.x, self.ti, self.tw,
            b.x, b.x_sf, b.topk_idx, b.topk_weights,
            mma_type=self.prec, weight_scale=1.0, inv_global_scale=1.0,
            buf_x_scales=None)

    def pre_slots(self):
        b = self.buf
        return {"pre_x": b.x[:self.t].clone(), "pre_x_sf": b.x_sf[:self.t].clone(),
                "pre_topk_idx": b.topk_idx[:self.t].clone(),
                "pre_topk_weights": b.topk_weights[:self.t].clone()}

    def destroy(self):
        self.buf.destroy()


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------
def time_cell(cell, fn_name, iters, warmup, paced_every):
    fn = getattr(cell, fn_name)
    restage = fn_name == "call_main"
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    # GPU kernel time: CUDA events around a single call on an idle queue.
    # Main kernel: re-stage before every event sample so the kernel sees the
    # full token set (staging is outside the event window).
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(30)]
    for s, e in ev:
        if restage:
            cell.stage()
        torch.cuda.synchronize()
        s.record()
        fn()
        e.record()
        e.synchronize()
    kernel_us = sorted(s.elapsed_time(e) * 1e3 for s, e in ev)
    # consecutive pass: perf_counter wraps ONLY the _C call line
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        samples.append((t1 - t0) * 1e6)
    torch.cuda.synchronize()
    out = {"consecutive_median_us": round(statistics.median(samples), 3),
           "consecutive_p90_us": round(sorted(samples)[int(0.9 * len(samples))], 3),
           "consecutive_min_us": round(min(samples), 3),
           "kernel_event_median_us": round(statistics.median(kernel_us), 3),
           "iters": iters}
    if paced_every:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        paced = []
        for i in range(iters):
            if i % paced_every == 0:
                torch.cuda.synchronize()
            if restage:
                cell.stage()
            t0 = time.perf_counter()
            fn()
            t1 = time.perf_counter()
            paced.append((t1 - t0) * 1e6)
        torch.cuda.synchronize()
        out["paced_median_us"] = round(statistics.median(paced), 3)
        out["paced_p90_us"] = round(sorted(paced)[int(0.9 * len(paced))], 3)
        out["paced_every"] = paced_every
    out["protocol"] = ("consecutive: no sync/restage inside the pass (queue backpressure possible); "
                       "paced: sync every N calls + restage (main) outside the timed window")
    return out


def mode_time(cells, args, rec):
    for name, cell in cells.items():
        for fn in ("call_pre", "call_main"):
            key = f"{name}/{fn}"
            rec["time"][key] = time_cell(cell, fn, args.iters, args.warmup, args.paced_every)
            print(f"[time] {key}: {rec['time'][key]}", flush=True)


def mode_correct(cells, args, rec, outdir, tag):
    saved = {}
    for name, cell in cells.items():
        # pre-dispatch: fresh zero buffer, one call
        cell.buf.buffer.zero_()
        torch.cuda.synchronize()
        cell.call_pre()
        torch.cuda.synchronize()
        slots = cell.pre_slots()
        # determinism within arm: re-zero, re-call, compare
        cell.buf.buffer.zero_()
        torch.cuda.synchronize()
        cell.call_pre()
        torch.cuda.synchronize()
        slots2 = cell.pre_slots()
        det = all(torch.equal(slots[k], slots2[k]) for k in slots)
        rec["correct"][f"{name}/pre_repeat_bitwise"] = det
        # main kernel: stage elementwise, one call; then re-stage and repeat
        cell.stage()
        torch.cuda.synchronize()
        cell.call_main()
        torch.cuda.synchronize()
        y1, s1 = cell.y.clone(), cell.stats.clone()
        cell.stage()
        torch.cuda.synchronize()
        cell.call_main()
        torch.cuda.synchronize()
        det_main = torch.equal(y1, cell.y) and torch.equal(s1, cell.stats)
        rec["correct"][f"{name}/main_repeat_bitwise"] = det_main
        for k, v in slots.items():
            saved[f"{name}/{k}"] = v.cpu()
        saved[f"{name}/main_y"] = y1.cpu()
        saved[f"{name}/main_stats"] = s1.cpu()
        rec["correct"][f"{name}/sha"] = {k: sha(v) for k, v in
                                         {**slots, "main_y": y1, "main_stats": s1}.items()}
        print(f"[correct] {name}: pre_repeat={det} main_repeat={det_main}", flush=True)
    torch.save(saved, os.path.join(outdir, f"{tag}.correct.pt"))


def mode_errors(cells, rec):
    """hostmerge extension: >=5 deliberate bad-input cases PER ENTRY, run after
    the fast-path caches are warm. Entries: mega_moe_pre_dispatch (7 cases),
    fp8_fp4_mega_moe (6), fp4_fp4_mega_moe (7). Every case must raise in both
    the baseline and the merged arm."""
    cell = cells["fp8xfp4_t512"]
    cell4 = cells["fp4xfp4_t512"]
    b = cell.buf
    b4 = cell4.buf
    cases = []

    def expect_raise(name, fn):
        try:
            fn()
            torch.cuda.synchronize()
            cases.append({"case": name, "raised": False})
        except Exception as ex:
            cases.append({"case": name, "raised": True,
                          "type": type(ex).__name__, "msg": str(ex)[:160]})

    # warm the fast paths first so errors are exercised on the cached path
    for c in (cell, cell4):
        c.stage()
        for _ in range(3):
            c.call_pre()
            c.call_main()
    torch.cuda.synchronize()

    # ---- entry: mega_moe_pre_dispatch (input quantization), 7 cases ----
    bad_x = torch.zeros((cell.t, H), dtype=torch.float32, device="cuda")
    expect_raise("pre_x_dtype_fp32", lambda: _C.mega_moe_pre_dispatch(
        bad_x, cell.ti, cell.tw, b.x, b.x_sf, b.topk_idx, b.topk_weights,
        mma_type="fp8xfp4", weight_scale=1.0, inv_global_scale=1.0))
    expect_raise("pre_x_sf_width", lambda: _C.mega_moe_pre_dispatch(
        cell.x, cell.ti, cell.tw, b.x, b.x_sf[:, :1], b.topk_idx, b.topk_weights,
        mma_type="fp8xfp4", weight_scale=1.0, inv_global_scale=1.0))
    expect_raise("pre_topk_weights_shape", lambda: _C.mega_moe_pre_dispatch(
        cell.x, cell.ti, cell.tw[:, :1], b.x, b.x_sf, b.topk_idx, b.topk_weights,
        mma_type="fp8xfp4", weight_scale=1.0, inv_global_scale=1.0))
    expect_raise("pre_inv_global_scale_zero", lambda: _C.mega_moe_pre_dispatch(
        cell.x, cell.ti, cell.tw, b.x, b.x_sf, b.topk_idx, b.topk_weights,
        mma_type="fp8xfp4", weight_scale=1.0, inv_global_scale=0.0))
    expect_raise("pre_topk_idx_dtype_fp16", lambda: _C.mega_moe_pre_dispatch(
        cell.x, cell.ti.to(torch.float16), cell.tw, b.x, b.x_sf, b.topk_idx, b.topk_weights,
        mma_type="fp8xfp4", weight_scale=1.0, inv_global_scale=1.0))
    expect_raise("pre_x_hidden_mismatch", lambda: _C.mega_moe_pre_dispatch(
        torch.zeros((cell.t, H // 2), dtype=torch.bfloat16, device="cuda"),
        cell.ti, cell.tw, b.x, b.x_sf, b.topk_idx, b.topk_weights,
        mma_type="fp8xfp4", weight_scale=1.0, inv_global_scale=1.0))
    expect_raise("pre_weight_scale_nan", lambda: _C.mega_moe_pre_dispatch(
        cell.x, cell.ti, cell.tw, b.x, b.x_sf, b.topk_idx, b.topk_weights,
        mma_type="fp8xfp4", weight_scale=float("nan"), inv_global_scale=1.0))

    # ---- entry: fp8_fp4_mega_moe (main fp8xfp4), 6 cases ----
    bad_y = torch.zeros((cell.t, H), dtype=torch.float32, device="cuda")
    expect_raise("main_y_dtype_fp32", lambda: _C.fp8_fp4_mega_moe(
        bad_y, cell.l1, cell.l2, None, None, cell.stats,
        b.buffer, b.handle.buffer_ptrs, b.group.rank(),
        b.num_max_tokens_per_rank, b.num_experts, b.num_topk,
        (1, 1, 32), "swiglu", None, True, None, None, config=cell.cfg, **cell.ring_kw))
    bad_ptrs = list(b.handle.buffer_ptrs)
    bad_ptrs[0] = bad_ptrs[0] + 128
    expect_raise("main_sym_ptr_mismatch", lambda: _C.fp8_fp4_mega_moe(
        cell.y, cell.l1, cell.l2, None, None, cell.stats,
        b.buffer, bad_ptrs, b.group.rank(),
        b.num_max_tokens_per_rank, b.num_experts, b.num_topk,
        (1, 1, 32), "swiglu", None, True, None, None, config=cell.cfg, **cell.ring_kw))
    expect_raise("main_num_experts_indivisible", lambda: _C.fp8_fp4_mega_moe(
        cell.y, cell.l1, cell.l2, None, None, cell.stats,
        b.buffer, b.handle.buffer_ptrs, b.group.rank(),
        b.num_max_tokens_per_rank, 255, b.num_topk,
        (1, 1, 32), "swiglu", None, True, None, None, config=cell.cfg, **cell.ring_kw))
    expect_raise("main_recipe_16", lambda: _C.fp8_fp4_mega_moe(
        cell.y, cell.l1, cell.l2, None, None, cell.stats,
        b.buffer, b.handle.buffer_ptrs, b.group.rank(),
        b.num_max_tokens_per_rank, b.num_experts, b.num_topk,
        (1, 1, 16), "swiglu", None, True, None, None, config=cell.cfg, **cell.ring_kw))
    expect_raise("main_activation_relu", lambda: _C.fp8_fp4_mega_moe(
        cell.y, cell.l1, cell.l2, None, None, cell.stats,
        b.buffer, b.handle.buffer_ptrs, b.group.rank(),
        b.num_max_tokens_per_rank, b.num_experts, b.num_topk,
        (1, 1, 32), "relu", None, True, None, None, config=cell.cfg, **cell.ring_kw))
    expect_raise("main_clamp_negative", lambda: _C.fp8_fp4_mega_moe(
        cell.y, cell.l1, cell.l2, None, None, cell.stats,
        b.buffer, b.handle.buffer_ptrs, b.group.rank(),
        b.num_max_tokens_per_rank, b.num_experts, b.num_topk,
        (1, 1, 32), "swiglu", -1.0, True, None, None, config=cell.cfg, **cell.ring_kw))

    # ---- entry: fp4_fp4_mega_moe (main NVFP4 v1 base), 7 cases ----
    bad_y4 = torch.zeros((cell4.t, H), dtype=torch.float32, device="cuda")
    expect_raise("fp4_y_dtype_fp32", lambda: _C.fp4_fp4_mega_moe(
        bad_y4, cell4.l1, cell4.l2, None, None, None, cell4.stats,
        b4.buffer, b4.handle.buffer_ptrs, b4.group.rank(),
        b4.num_max_tokens_per_rank, b4.num_experts, b4.num_topk,
        (1, 1, 16), "swiglu", None, True, None, None, None, 1.0,
        config=cell4.cfg, **cell4.ring_kw))
    bad_ptrs4 = list(b4.handle.buffer_ptrs)
    bad_ptrs4[0] = bad_ptrs4[0] + 128
    expect_raise("fp4_sym_ptr_mismatch", lambda: _C.fp4_fp4_mega_moe(
        cell4.y, cell4.l1, cell4.l2, None, None, None, cell4.stats,
        b4.buffer, bad_ptrs4, b4.group.rank(),
        b4.num_max_tokens_per_rank, b4.num_experts, b4.num_topk,
        (1, 1, 16), "swiglu", None, True, None, None, None, 1.0,
        config=cell4.cfg, **cell4.ring_kw))
    expect_raise("fp4_num_experts_indivisible", lambda: _C.fp4_fp4_mega_moe(
        cell4.y, cell4.l1, cell4.l2, None, None, None, cell4.stats,
        b4.buffer, b4.handle.buffer_ptrs, b4.group.rank(),
        b4.num_max_tokens_per_rank, 255, b4.num_topk,
        (1, 1, 16), "swiglu", None, True, None, None, None, 1.0,
        config=cell4.cfg, **cell4.ring_kw))
    expect_raise("fp4_recipe_32", lambda: _C.fp4_fp4_mega_moe(
        cell4.y, cell4.l1, cell4.l2, None, None, None, cell4.stats,
        b4.buffer, b4.handle.buffer_ptrs, b4.group.rank(),
        b4.num_max_tokens_per_rank, b4.num_experts, b4.num_topk,
        (1, 1, 32), "swiglu", None, True, None, None, None, 1.0,
        config=cell4.cfg, **cell4.ring_kw))
    expect_raise("fp4_activation_relu", lambda: _C.fp4_fp4_mega_moe(
        cell4.y, cell4.l1, cell4.l2, None, None, None, cell4.stats,
        b4.buffer, b4.handle.buffer_ptrs, b4.group.rank(),
        b4.num_max_tokens_per_rank, b4.num_experts, b4.num_topk,
        (1, 1, 16), "relu", None, True, None, None, None, 1.0,
        config=cell4.cfg, **cell4.ring_kw))
    expect_raise("fp4_routed_scaling_nan", lambda: _C.fp4_fp4_mega_moe(
        cell4.y, cell4.l1, cell4.l2, None, None, None, cell4.stats,
        b4.buffer, b4.handle.buffer_ptrs, b4.group.rank(),
        b4.num_max_tokens_per_rank, b4.num_experts, b4.num_topk,
        (1, 1, 16), "swiglu", None, True, None, None, None, float("nan"),
        config=cell4.cfg, **cell4.ring_kw))
    expect_raise("fp4_clamp_negative", lambda: _C.fp4_fp4_mega_moe(
        cell4.y, cell4.l1, cell4.l2, None, None, None, cell4.stats,
        b4.buffer, b4.handle.buffer_ptrs, b4.group.rank(),
        b4.num_max_tokens_per_rank, b4.num_experts, b4.num_topk,
        (1, 1, 16), "swiglu", -1.0, True, None, None, None, 1.0,
        config=cell4.cfg, **cell4.ring_kw))
    rec["errors"] = cases
    for c in cases:
        print(f"[errors] {c}", flush=True)


def mode_graph(cells, rec):
    for name, cell in cells.items():
        # --- pre-dispatch graph ---
        cell.buf.buffer.zero_()
        torch.cuda.synchronize()
        cell.call_pre()
        torch.cuda.synchronize()
        want = cell.pre_slots()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                cell.call_pre()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cell.call_pre()
        cell.buf.buffer.zero_()
        g.replay()
        torch.cuda.synchronize()
        got = cell.pre_slots()
        ok = all(torch.equal(got[k].cpu(), want[k].cpu()) for k in want)
        rec["graph"][f"{name}/pre_replay_bitwise"] = ok
        # --- main kernel graph ---
        cell.stage()
        torch.cuda.synchronize()
        cell.call_main()
        torch.cuda.synchronize()
        y_want, s_want = cell.y.clone(), cell.stats.clone()
        s2 = torch.cuda.Stream()
        s2.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s2):
            for _ in range(3):
                cell.stage()
                cell.call_main()
        torch.cuda.current_stream().wait_stream(s2)
        cell.stage()
        torch.cuda.synchronize()
        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g2):
            cell.call_main()
        cell.stage()
        cell.y.fill_(float("nan"))
        g2.replay()
        torch.cuda.synchronize()
        ok2 = torch.equal(cell.y, y_want) and torch.equal(cell.stats, s_want)
        rec["graph"][f"{name}/main_replay_bitwise"] = ok2
        print(f"[graph] {name}: pre={ok} main={ok2}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all",
                    help="comma-separated: time,correct,errors,graph or all")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--paced-every", type=int, default=64)
    ap.add_argument("--tokens", default="512,2048")
    ap.add_argument("--prec", default="fp8xfp4,fp4xfp4")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    group = make_group()
    rec = {"tag": args.tag, "mode": args.mode,
           "weave_file": os.path.realpath(weave_moe.__file__),
           "torch": torch.__version__,
           "device_capability": list(torch.cuda.get_device_capability(0)),
           "env_fast_path": os.environ.get("WEAVE_HOST_FAST_PATH", "(default=1)"),
           "env_profile": os.environ.get("WEAVE_HOST_PATH_PROFILE", "(default=0)"),
           "shape": dict(E=E, K=K, H=H, I=I, CAP=CAP),
           "time": {}, "correct": {}, "graph": {}}
    cells = {}
    try:
        for prec in args.prec.split(","):
            for t in (int(x) for x in args.tokens.split(",")):
                cells[f"{prec}_t{t}"] = Cell(group, prec, t)
        modes = set(args.mode.split(","))
        if "all" in modes:
            modes = {"time", "correct", "errors", "graph"}
        if "time" in modes:
            mode_time(cells, args, rec)
        if "correct" in modes:
            mode_correct(cells, args, rec, args.outdir, args.tag)
        if "errors" in modes:
            mode_errors(cells, rec)
        if "graph" in modes:
            mode_graph(cells, rec)
    finally:
        for c in cells.values():
            c.destroy()
        dist.barrier()
        dist.destroy_process_group()
    out = os.path.join(args.outdir, f"{args.tag}.json")
    with open(out, "w") as f:
        json.dump(rec, f, indent=1)
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()