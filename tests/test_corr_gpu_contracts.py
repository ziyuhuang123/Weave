#!/usr/bin/env python3
"""GPU behavioural contracts for the GOAL_CORRECTNESS fixes (SM100, EP4).

Every item is a *runtime observation* on real silicon, not a source-text grep, so
the same file can be run against the pre-fix tree (items must FAIL) and the
post-fix tree (items must PASS).  Results are flushed to `--out` after each item
so a later crash cannot erase earlier evidence.

    python tests/test_corr_gpu_contracts.py --num-processes 4 --arm fixed \
        --out /tmp/corr_gpu_fixed.json

Items: corr07_1_situ, corr04_destroy, corr04_storage, corr04_base_reuse,
corr09_1_init_order, corr11_2_per_device, corr11_2_capture, corr11_1_validation,
corr03_layout, corr06_profiler.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch
import torch.distributed as dist
import torch.nn.functional as F

import weave_moe
from weave_moe.utils import per_token_cast_to_fp4, per_token_cast_to_fp8
from weave_moe.utils.math import cast_back_from_fp4, cast_back_from_fp8
from weave_moe.utils.dist import init_dist

E, K, H, I = 16, 2, 2048, 1024
S = 256  # tokens per rank; the buffer aligns up to the fp8xfp4 token alignment

VIEW_ATTRS = (
    "x", "x_sf", "topk_idx", "topk_weights",
    "shared_l1_acts", "shared_l1_acts_sf", "shared_l2_acts", "shared_l2_acts_sf",
    "l1_acts", "l1_acts_sf", "l2_acts", "l2_acts_sf",
)


def _weights_and_x(rank_idx: int, num_ranks: int):
    """FP4 weights + FP8 activations, plus the dequantized reference operands."""
    torch.manual_seed(1234)
    l1_raw = torch.randn((E, 2 * I, H), dtype=torch.bfloat16, device="cuda") * 0.04
    l2_raw = torch.randn((E, H, I), dtype=torch.bfloat16, device="cuda") * 0.04

    def quant(raw):
        g, n, k = raw.shape
        w = torch.empty((g, n, k // 2), device="cuda", dtype=torch.int8)
        sf = torch.empty((g, n, k // 32), device="cuda", dtype=torch.float32)
        dq = torch.empty((g, n, k), device="cuda", dtype=torch.bfloat16)
        for e in range(g):
            w[e], sf[e] = per_token_cast_to_fp4(raw[e], use_ue8m0=True, gran_k=32)
            dq[e] = cast_back_from_fp4(w[e], sf[e], gran_k=32).to(torch.bfloat16)
        return w, sf, dq

    l1_w, l1_sf, l1_dq = quant(l1_raw)
    l2_w, l2_sf, l2_dq = quant(l2_raw)
    del l1_raw, l2_raw
    el = E // num_ranks
    lo, hi = rank_idx * el, (rank_idx + 1) * el
    l1_t, l2_t = weave_moe.transform_weights_for_mega_moe(
        (l1_w[lo:hi].contiguous(), weave_moe.transform_sf_into_required_layout(
            l1_sf[lo:hi].contiguous(), 2 * I, H, (1, 32), el)),
        (l2_w[lo:hi].contiguous(), weave_moe.transform_sf_into_required_layout(
            l2_sf[lo:hi].contiguous(), H, I, (1, 32), el)),
    )
    del l1_w, l1_sf, l2_w, l2_sf

    torch.manual_seed(4321 + rank_idx)
    x_bf16 = torch.randn((S, H), dtype=torch.bfloat16, device="cuda") * 0.5
    x_fp8, x_sf = per_token_cast_to_fp8(x_bf16, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    x_dq = cast_back_from_fp8(x_fp8, x_sf, gran_k=32, use_packed_ue8m0=True)
    scores = torch.rand((S, E), device="cuda")
    topk_idx = scores.topk(K, dim=-1).indices.to(torch.int64).contiguous()
    topk_w = torch.full((S, K), 1.0 / K, device="cuda", dtype=torch.float32)
    return l1_t, l2_t, l1_dq, l2_dq, x_fp8, x_sf, x_dq, topk_idx, topk_w


def _reference(x_dq, l1_dq, l2_dq, topk_idx, topk_w):
    out = torch.zeros((S, H), device="cuda", dtype=torch.float32)
    flat_e = topk_idx.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    counts = torch.bincount(flat_e[order], minlength=E).tolist()
    start = 0
    for e, cnt in enumerate(counts):
        if cnt == 0:
            continue
        sel = order[start:start + cnt]
        start += cnt
        tok, kid = sel // K, sel % K
        gate, up = (x_dq[tok] @ l1_dq[e].float().t()).chunk(2, dim=-1)
        y_e = (F.silu(gate) * up) @ l2_dq[e].float().t()
        out.index_add_(0, tok, y_e * topk_w[tok, kid].unsqueeze(-1))
    return out


def _fill(buf, x_fp8, x_sf, topk_idx, topk_w):
    buf.x[:S].copy_(x_fp8)
    buf.x_sf[:S].copy_(x_sf)
    buf.topk_idx[:S].copy_(topk_idx)
    buf.topk_weights[:S].copy_(topk_w)


def _new_buf(group, tokens=S, **kw):
    kw.setdefault("activation", "swiglu")
    return weave_moe.SymmBuffer(group, E, tokens, K, H, I, num_shared_experts=0,
                                mma_type="fp8xfp4", **kw)


def _raises(fn, kinds=(NotImplementedError, ValueError, RuntimeError, AssertionError)):
    try:
        fn()
    except kinds as exc:
        return True, f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}"
    except Exception as exc:  # a clean rejection of the wrong type still counts
        return True, f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}"
    return False, "no exception raised"


# ---------------------------------------------------------------------------
# Items that only need one process / one device run in a child interpreter so a
# pre-fix crash or a CUDA-graph capture error cannot take the EP4 run down.
# ---------------------------------------------------------------------------
_CHILD_PRELUDE = f"""
import sys, torch
sys.path.insert(0, {str(REPO)!r})
import weave_moe
"""


def _free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _child(body: str, timeout: int = 300) -> tuple[bool, str]:
    env = dict(os.environ)
    # The parent EP4 rendezvous already owns the inherited MASTER_PORT.
    env["MASTER_PORT"] = str(_free_port())
    env["WEAVE_COSTMODEL"] = "0"
    env["WEAVE_AUTOTUNE"] = "0"
    r = subprocess.run([sys.executable, "-c", _CHILD_PRELUDE + body],
                       capture_output=True, text=True, errors="replace",
                       timeout=timeout, cwd=str(REPO), env=env)
    tail = (r.stdout + r.stderr).strip().splitlines()
    return r.returncode == 0, " | ".join(tail[-3:])[:400]


def item_corr11_2_per_device():
    n = torch.cuda.device_count()
    if n < 2:
        return False, f"needs >=2 visible GPUs, got {n}"
    body = """
import torch
bad = []
for d in range(torch.cuda.device_count()):
    torch.cuda.set_device(d)
    t = weave_moe._C.locality_domain.get_balanced_sm_locality_domains()
    if t.device.index != d:
        bad.append((d, t.device.index))
assert not bad, f"locality_domain cached across devices: {bad}"
print("per-device locality_domain ok")
"""
    return _child(body)


def item_corr11_2_capture():
    body = """
import torch
torch.cuda.set_device(0)
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3):
        torch.zeros(8, device="cuda")
torch.cuda.current_stream().wait_stream(s)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    t = weave_moe._C.locality_domain.get_balanced_sm_locality_domains()
assert t.numel() > 0
print("cold-cache graph capture ok")
"""
    return _child(body)


def item_corr11_1_validation():
    """Bad arguments must be rejected on the host, before any kernel launch."""
    body = f"""
import sys, torch
sys.path.insert(0, {str(REPO / 'tests')!r})
import test_corr_gpu_contracts as T
from weave_moe.utils.dist import init_dist
rank, world, group = init_dist(0, 1)
l1_t, l2_t, l1_dq, l2_dq, x_fp8, x_sf, x_dq, topk_idx, topk_w = T._weights_and_x(0, 1)
del l1_dq, l2_dq, x_dq
buf = T._new_buf(group)
T._fill(buf, x_fp8, x_sf, topk_idx, topk_w)
good = torch.zeros((T.S, T.H), dtype=torch.bfloat16, device="cuda")
weave_moe.fp8_fp4_mega_moe(good, l1_t, l2_t, buf, activation_clamp=10.0)
torch.cuda.synchronize()
safe_cases = {{
    "y_dtype_fp16": lambda: torch.zeros((T.S, T.H), dtype=torch.float16, device="cuda"),
    "y_non_contiguous": lambda: torch.zeros((T.H, T.S), dtype=torch.bfloat16, device="cuda").t(),
    "y_3d": lambda: torch.zeros((T.S, T.H, 1), dtype=torch.bfloat16, device="cuda"),
    "y_wrong_hidden": lambda: torch.zeros((T.S, T.H + 128), dtype=torch.bfloat16, device="cuda"),
}}
bad = []
for name, mk in safe_cases.items():
    try:
        weave_moe.fp8_fp4_mega_moe(mk(), l1_t, l2_t, buf, activation_clamp=10.0)
        torch.cuda.synchronize()
    except Exception:
        continue
    bad.append(name)
assert not bad, f"accepted invalid args: {{bad}}"
el = T.E // world
for name, fn in (
    ("y_cpu", lambda: weave_moe.fp8_fp4_mega_moe(
        torch.zeros((T.S, T.H), dtype=torch.bfloat16, device="cpu"), l1_t, l2_t, buf, activation_clamp=10.0)),
    ("rank_idx_out_of_range", lambda: weave_moe._C.fp8_fp4_mega_moe(
        good, l1_t, l2_t, None, None, torch.zeros(el, dtype=torch.int32, device="cuda"),
        buf.buffer, buf.handle.buffer_ptrs, world, buf.num_max_tokens_per_rank, T.E, T.K,
        (1, 1, 32), "swiglu", 10.0, True, None, None)),
    ("sym_buffer_ptr_mismatch", lambda: weave_moe._C.fp8_fp4_mega_moe(
        good, l1_t, l2_t, None, None, torch.zeros(el, dtype=torch.int32, device="cuda"),
        buf.buffer, [buf.buffer.data_ptr() + 16], 0, buf.num_max_tokens_per_rank, T.E, T.K,
        (1, 1, 32), "swiglu", 10.0, True, None, None)),
    ("stats_too_small", lambda: weave_moe.fp8_fp4_mega_moe(
        good, l1_t, l2_t, buf, activation_clamp=10.0,
        cumulative_local_expert_recv_stats=torch.zeros(el - 1, dtype=torch.int32, device="cuda"))),
):
    try:
        fn()
    except Exception:
        continue
    bad.append(name)
assert not bad, f"accepted invalid args: {{bad}}"
weave_moe.fp8_fp4_mega_moe(good, l1_t, l2_t, buf, activation_clamp=10.0)
torch.cuda.synchronize()
buf.destroy()
torch.distributed.destroy_process_group()
print("arg validation ok (8 invalid cases rejected on host)")
"""
    return _child(body, timeout=600)


# ---------------------------------------------------------------------------
# Distributed items (run inside every rank).
# ---------------------------------------------------------------------------
def item_corr04_storage(group, ctx):
    """Views created by slice_input_buffers must retain the underlying storage."""
    # memory_allocated() does not track symmetric-memory allocations on this
    # torch/backend (a 116MB symm_mem.empty + rendezvous moves it by ~1KiB, and
    # even a plain torch slice view of it "retains" only that 1KiB). Retention
    # must therefore be observed through the view itself: after the owner is
    # dropped without destroy(), the symmetric storage must stay mapped, keep
    # its contents, remain writable, and must not be handed out again by a fresh
    # symmetric allocation.
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    gc.collect()
    holder = {}

    def make():
        b = _new_buf(group)
        b.buffer.fill_(90)  # 0x5A poison across the whole symmetric buffer
        torch.cuda.synchronize()
        holder["x"] = b.x
        holder["nbytes"] = b.buffer.nbytes
        holder["ptr"] = b.buffer.data_ptr()
        # drop the owning SymmBuffer without destroy(): the view must keep the
        # underlying symmetric storage alive on its own.
    make()
    gc.collect()
    torch.cuda.empty_cache()
    nbytes = holder["nbytes"]
    xb = holder["x"].view(torch.uint8)
    mapped = bool((xb == 90).all().item())
    xb.fill_(123)
    torch.cuda.synchronize()
    writable = bool((xb == 123).all().item())
    # Pressure: a fresh symmetric allocation of the same size (collective, so
    # every rank participates) must not land on the retained storage.
    import torch.distributed._symmetric_memory as symm_mem
    pressure = symm_mem.empty(nbytes, dtype=torch.int8, device=xb.device)
    symm_mem.rendezvous(pressure, group=group)
    pressure.fill_(77)
    torch.cuda.synchronize()
    intact = bool((xb == 123).all().item())
    no_reuse = not (holder["ptr"] <= pressure.data_ptr() < holder["ptr"] + nbytes)
    del pressure
    holder.clear()
    gc.collect()
    torch.cuda.empty_cache()
    ok = mapped and writable and intact and no_reuse
    return ok, (f"mapped={mapped} writable={writable} intact_after_pressure={intact} "
                f"no_reuse={no_reuse} nbytes={nbytes}")


def item_corr07_1_situ(group, ctx):
    ok1, d1 = _raises(lambda: _new_buf(group, activation="situ"))
    ok2, d2 = _raises(lambda: weave_moe.transform_weights_for_mega_moe(
        ctx["l1_t"], ctx["l2_t"], activation="situ"))
    buf = _new_buf(group)
    try:
        _fill(buf, ctx["x_fp8"], ctx["x_sf"], ctx["topk_idx"], ctx["topk_w"])
        ok3, d3 = _raises(lambda: weave_moe.fp8_fp4_mega_moe(
            ctx["y"], ctx["l1_t"], ctx["l2_t"], buf,
            activation="situ", situ_beta=1.0, situ_linear_beta=1.0))
        torch.cuda.synchronize()
    finally:
        buf.destroy()
    ok = ok1 and ok2 and ok3
    return ok, f"SymmBuffer={d1} | transform={d2} | launch={d3}"


def item_corr04_destroy(group, ctx):
    buf = _new_buf(group)
    buf.destroy()
    leaked = [a for a in VIEW_ATTRS if getattr(buf, a, None) is not None]
    leaked += [a for a in ("handle", "buffer", "group") if getattr(buf, a, None) is not None]
    return not leaked, f"leaked={leaked}"


def item_corr04_base_reuse(group, ctx):
    # Both token counts are already multiples of the fp8xfp4 token alignment
    # (1920), so they really do produce different layouts -- 2*S and S would
    # both align up to 1920 and legitimately skip the zeroing path.
    big = _new_buf(group, tokens=3840)
    try:
        big.buffer.fill_(90)  # 0x5A poison across the whole symmetric buffer
        torch.cuda.synchronize()
        dist.barrier(group)
        small = _new_buf(group, tokens=S, base=big)
        try:
            torch.cuda.synchronize()
            nonzero = int((small.buffer != 0).sum().item())
            return nonzero == 0, f"nonzero bytes after cross-layout reuse={nonzero}"
        finally:
            small.destroy()
    finally:
        big.destroy()


def item_corr09_1_init_order(group, ctx):
    import torch.distributed._symmetric_memory as symm_mem
    events = []
    real_sync = torch.cuda.synchronize
    real_rendezvous = symm_mem.rendezvous

    class Proxy:
        def __init__(self, g):
            self._g = g

        def size(self):
            return self._g.size()

        def rank(self):
            return self._g.rank()

        def barrier(self):
            events.append("barrier")
            return self._g.barrier()

    def sync(*a, **kw):
        # Only count synchronizes issued by the MegaMoE constructor itself;
        # rendezvous / allocator internals also synchronize and would mask the
        # zero_ -> barrier -> synchronize ordering this item checks.
        caller = sys._getframe(1).f_code.co_filename
        if caller.replace(os.sep, "/").endswith("weave_moe/mega/__init__.py"):
            events.append("synchronize")
        return real_sync(*a, **kw)

    def rendezvous(buf, group=None, **kw):
        return real_rendezvous(buf, group=group._g if isinstance(group, Proxy) else group, **kw)

    torch.cuda.synchronize = sync
    symm_mem.rendezvous = rendezvous
    try:
        b = _new_buf(Proxy(group))
        b.destroy()
    finally:
        torch.cuda.synchronize = real_sync
        symm_mem.rendezvous = real_rendezvous
    if "synchronize" not in events or "barrier" not in events:
        return False, f"missing events: {events}"
    ok = events.index("synchronize") < events.index("barrier")
    return ok, f"order={events}"


def _corr03_body():
    """Child interpreter, world=1: the ring layout must survive a post-allocation
    change to the runtime SM count (which shifts `num_ring_tokens` and
    `workspace.get_end_ptr()` whenever launch re-derives the layout).
    """
    rank, world, group = init_dist(0, 1)
    l1_t, l2_t, l1_dq, l2_dq, x_fp8, x_sf, x_dq, topk_idx, topk_w = _weights_and_x(0, 1)
    buf = _new_buf(group, tokens=7680)
    try:
        saved = getattr(buf, "num_ring_tokens", None)
        ring_rows = int(buf.l1_acts.size(0))
        _fill(buf, x_fp8, x_sf, topk_idx, topk_w)
        y = torch.empty((S, H), dtype=torch.bfloat16, device="cuda")
        ref = _reference(x_dq, l1_dq, l2_dq, topk_idx, topk_w)
        weave_moe.set_num_sms(16)
        y.zero_()
        weave_moe.fp8_fp4_mega_moe(y, l1_t, l2_t, buf, activation_clamp=10.0)
        torch.cuda.synchronize()
        cos = F.cosine_similarity(y.float().flatten(), ref.flatten(), dim=0).item()
    finally:
        buf.destroy()
    dist.destroy_process_group()
    assert cos > 0.99, f"cos after post-allocation set_num_sms(16) = {cos:.6f} (saved_ring={saved}, ring_rows={ring_rows})"
    assert saved is not None, "SymmBuffer does not persist num_ring_tokens"
    assert saved == ring_rows, f"num_ring_tokens={saved} != l1_acts rows={ring_rows}"
    print(f"corr03 ok saved_ring={saved} cos={cos:.6f}")


def item_corr03_layout():
    body = f"""
import sys
sys.path.insert(0, {str(REPO / 'tests')!r})
import test_corr_gpu_contracts as T
T._corr03_body()
"""
    return _child(body, timeout=900)


def item_corr06_profiler(group, ctx):
    os.environ["WEAVE_PROFILER_LEVEL"] = "1"
    os.environ["WEAVE_AUTOTUNE"] = "0"
    buf = _new_buf(group)
    try:
        _fill(buf, ctx["x_fp8"], ctx["x_sf"], ctx["topk_idx"], ctx["topk_w"])
        el = E // dist.get_world_size(group)
        # Room for the pre-fix OOB target (stats + 1024 + slot*4) plus a guard tail.
        stats = torch.full((max(el, 1024 + 4 * 512) + 256,), -12345, dtype=torch.int32, device="cuda")
        cap = 4096
        prof = torch.zeros((1024 + 4 * cap,), dtype=torch.int32, device="cuda")
        y = ctx["y"]
        y.zero_()
        try:
            weave_moe.fp8_fp4_mega_moe(y, ctx["l1_t"], ctx["l2_t"], buf,
                                       cumulative_local_expert_recv_stats=stats,
                                       activation_clamp=10.0,
                                       profiler_buf=prof, profiler_max_records=cap)
        except TypeError as exc:
            return False, f"entry point cannot take a dedicated profiler buffer: {exc}"
        torch.cuda.synchronize()
        dist.barrier(group)
        cos = F.cosine_similarity(y.float().flatten(), ctx["ref"].flatten(), dim=0).item()
        t = torch.tensor([cos], device="cuda", dtype=torch.float32)
        dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group)
        mc = float(t.item())
        tail = stats[max(el, 1024 + 4 * 512):]
        corrupted = int((tail != -12345).sum().item())
        over, d_over = _raises(lambda: weave_moe.fp8_fp4_mega_moe(
            y, ctx["l1_t"], ctx["l2_t"], buf, activation_clamp=10.0,
            profiler_buf=prof, profiler_max_records=cap + 1))
        ok = mc > 0.99 and corrupted == 0 and over
        return ok, (f"min_cos={mc:.6f} stats_tail_corrupted={corrupted} "
                    f"over_capacity_rejected={over} ({d_over})")
    finally:
        buf.destroy()
        os.environ.pop("WEAVE_PROFILER_LEVEL", None)


DIST_ITEMS = [
    ("corr07_1_situ", item_corr07_1_situ),
    ("corr04_destroy", item_corr04_destroy),
    ("corr04_storage", item_corr04_storage),
    ("corr04_base_reuse", item_corr04_base_reuse),
    ("corr09_1_init_order", item_corr09_1_init_order),
    ("corr06_profiler", item_corr06_profiler),
]
CHILD_ITEMS = [
    ("corr11_2_per_device", item_corr11_2_per_device),
    ("corr11_2_capture", item_corr11_2_capture),
    ("corr11_1_validation", item_corr11_1_validation),
    ("corr03_layout", item_corr03_layout),
]


def _worker(local_rank: int, num_ranks: int, args):
    rank_idx, world, group = init_dist(local_rank, num_ranks)
    os.environ["WEAVE_AUTOTUNE"] = "0"
    l1_t, l2_t, l1_dq, l2_dq, x_fp8, x_sf, x_dq, topk_idx, topk_w = _weights_and_x(rank_idx, world)
    ctx = dict(l1_t=l1_t, l2_t=l2_t, x_fp8=x_fp8, x_sf=x_sf,
               topk_idx=topk_idx, topk_w=topk_w,
               y=torch.empty((S, H), dtype=torch.bfloat16, device="cuda"))
    buf = _new_buf(group)
    _fill(buf, x_fp8, x_sf, topk_idx, topk_w)
    ctx["y"].zero_()
    weave_moe.fp8_fp4_mega_moe(ctx["y"], l1_t, l2_t, buf, activation_clamp=10.0)
    torch.cuda.synchronize()
    ctx["ref"] = _reference(x_dq, l1_dq, l2_dq, topk_idx, topk_w)
    buf.destroy()
    del l1_dq, l2_dq
    torch.cuda.empty_cache()
    dist.barrier(group)

    records = []
    selected = set(args.items.split(",")) if args.items else None
    for name, fn in DIST_ITEMS:
        if selected and name not in selected:
            continue
        dist.barrier(group)
        try:
            ok, detail = fn(group, ctx)
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
        t = torch.tensor([1 if ok else 0], device="cuda", dtype=torch.int32)
        dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group)
        ok = bool(t.item())
        rec = dict(item=name, arm=args.arm, ok=ok, detail=detail)
        records.append(rec)
        if rank_idx == 0:
            print(f"[GPU-CONTRACT] {json.dumps(rec)}", flush=True)
            with open(args.out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        dist.barrier(group)

    dist.barrier(group)
    dist.destroy_process_group()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--num-processes", type=int, default=4)
    p.add_argument("--arm", default="fixed")
    p.add_argument("--items", default="")
    p.add_argument("--out", default="")
    args = p.parse_args()
    if not args.out:
        args.out = f"/tmp/corr_gpu_{args.arm}.jsonl"
    Path(args.out).write_text("", encoding="utf-8")
    selected = set(args.items.split(",")) if args.items else None

    # Single-process items run in the parent, before the EP4 rendezvous exists:
    # they own their CUDA context and cannot trip a peer's NCCL watchdog.
    for name, fn in CHILD_ITEMS:
        if selected and name not in selected:
            continue
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
        rec = dict(item=name, arm=args.arm, ok=ok, detail=detail)
        print(f"[GPU-CONTRACT] {json.dumps(rec)}", flush=True)
        with open(args.out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    if not selected or any(n in selected for n, _ in DIST_ITEMS):
        torch.multiprocessing.spawn(_worker, args=(args.num_processes, args),
                                    nprocs=args.num_processes)
    recs = [json.loads(l) for l in Path(args.out).read_text(encoding="utf-8").splitlines() if l.strip()]
    failed = [r["item"] for r in recs if not r["ok"]]
    print(f"[GPU-CONTRACT] arm={args.arm} items={len(recs)} failed={failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
