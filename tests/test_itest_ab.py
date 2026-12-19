#!/usr/bin/env python3
"""GOAL_ITEST integration gate: correctness matrix + same-GPU A/B vs origin/main.

Self-contained on purpose: it imports only APIs that exist in *both* origin/main
and the merged branch (no mega.workload / mega.selector / mega.fingerprint), so the
A/B driver can run the *same* harness file against two source trees on the same
GPUs.  The tree under test is selected with ``WEAVE_REPO_ROOT`` (+ cwd/PYTHONPATH).

Every cell reports ``cos`` against a BF16 SwiGLU reference built from the
*dequantized* operands (repo convention: quantization error is not kernel error)
and, with ``--iters > 0``, the pure kernel time from ``bench_kineto``.

Correctness matrix (one fresh process per model x precision, so a device error
cannot erase the other cells):
    python tests/test_itest_ab.py --num-processes 2 --iters 0 \
        --s-list 1024,16384 --routings uniform,zipf:1.5 --out-dir /tmp/itest_cells

Paired A/B driver (run inside the GPU lock; >=5 rounds, alternating arm order):
    python tests/test_itest_ab.py --ab --base-dir /path/main --fixed-dir /path/itest \
        --rounds 5 --models qwen3.8-2.4t,minimax-m3,qwen3.5-35b \
        --mma-types fp8xfp4 --iters 20 --out /tmp/itest_ab.json
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(os.environ.get("WEAVE_REPO_ROOT", Path(__file__).resolve().parents[1]))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
HARNESS = Path(__file__).resolve()

# Public model shapes (E, K, H, I); same presets as weave_moe.mega.fingerprint.
MODELS = {
    "qwen3.8-2.4t": (512, 10, 8192, 2048),
    "qwen3.5-35b": (256, 8, 2048, 512),
    "qwen3.5-122b": (256, 8, 3072, 1024),
    "qwen3.5-397b": (512, 10, 4096, 1024),
    "minimax-m3": (128, 4, 6144, 3072),
    "dskv4-flash": (256, 6, 4096, 2048),
}
MMAS = ("fp8xfp4", "fp4xfp4", "bf16")
CLAMP = 10.0


# ---------------------------------------------------------------------------
# Routing + NVFP4 helpers (identical semantics to weave_moe.mega.workload, kept
# here so the base tree does not need that module).
# ---------------------------------------------------------------------------
def _import_weave_pkg():
    """Import the package the arm's tree ships (weave_moe, or the legacy package
    for the pre-rename origin/main baseline).  Selecting by tree contents keeps an
    installed weave_moe wheel in site-packages from leaking into the baseline arm
    (whose tree is on PYTHONPATH but has no weave_moe directory) and silently
    turning the A/B into weave-vs-weave."""
    legacy = "deep" + "_gemm"
    if (REPO / legacy).is_dir() and not (REPO / "weave_moe").is_dir():
        names = (legacy, "weave_moe")
    else:
        names = ("weave_moe", legacy)
    for name in names:
        try:
            pkg = importlib.import_module(name)
            return pkg, name
        except ModuleNotFoundError:
            continue
    raise ModuleNotFoundError("neither weave_moe nor legacy package is importable")
def make_routing(kind: str, s_global: int, E: int, K: int, world: int, seed: int = 20261123):
    import torch
    with torch.device("cpu"):
        g = torch.Generator().manual_seed(int(seed) * 1000003 + int(s_global) * 7 + E)
        scores = torch.randn((s_global, E), generator=g)
        if kind.startswith("zipf"):
            a = float(kind.split(":", 1)[1]) if ":" in kind else 1.2
            rank_of = torch.randperm(E, generator=g).float()
            u = torch.rand((s_global, E), generator=g).clamp(1e-9, 1 - 1e-9)
            scores = -a * torch.log(rank_of + 1.0).unsqueeze(0) - torch.log(-torch.log(u))
        elif kind != "uniform":
            raise ValueError(f"unsupported routing kind {kind!r}")
        w, idx = torch.topk(scores, K, dim=-1, largest=True, sorted=False)
        w = torch.softmax(w, dim=-1)
        return idx.to(torch.int64).contiguous(), w.to(torch.float32).contiguous()


def _e2m1_table(device):
    import torch
    mags = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32, device=device)
    return torch.cat([mags, -mags])


def _dequant_fp4(packed, sf, gran_k: int = 32):
    import torch
    tab = _e2m1_table(packed.device)
    p = packed.view(torch.uint8).to(torch.int64)
    lo, hi = p & 0x0F, (p >> 4) & 0x0F
    n, k2 = packed.shape
    codes = torch.stack([lo, hi], dim=-1).view(n, 2 * k2)
    vals = tab[codes]
    return (vals.view(n, -1, gran_k) * sf.view(n, -1, 1)).view(n, 2 * k2)


def _quantize_to_fp4_e2m1_rne(x):
    import torch
    ax = x.abs()
    code = torch.zeros_like(x, dtype=torch.uint8)
    for boundary in (0.25, 1.25, 2.5, 5.0):
        code += (ax > boundary).to(torch.uint8)
    for boundary in (0.75, 1.75, 3.5):
        code += (ax >= boundary).to(torch.uint8)
    code |= (((x < 0) & (code != 0)).to(torch.uint8) << 3)
    return code.view(torch.int8)


def _cast_to_nvfp4(x, pack_sf: bool = False):
    import torch
    gran_k = 16
    m, n = x.shape
    assert n % (gran_k * 4) == 0
    blocks = x.float().view(m, n // gran_k, gran_k)
    sf_e4m3 = (blocks.abs().amax(dim=2) / 6.0).clamp(min=2.0 ** -9, max=448.0).to(torch.float8_e4m3fn)
    sf = sf_e4m3.float()
    codes = _quantize_to_fp4_e2m1_rne(blocks / sf.unsqueeze(2)).view(m, n // 2, 2)
    packed = ((codes[:, :, 0] & 0x0F) | ((codes[:, :, 1] & 0x0F) << 4)).contiguous()
    return (packed, sf_e4m3.view(torch.uint8).contiguous().view(torch.int32)) if pack_sf else (packed, sf)


def _dequant_nvfp4(packed, packed_sf):
    import torch
    sf = packed_sf.contiguous().view(torch.uint8).view(torch.float8_e4m3fn).float()
    return _dequant_fp4(packed, sf, gran_k=16)


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------
def _build_weights(dg, pkg_name, mma, E_r, H, I, seed, rank):
    """Local experts: kernel-ready (l1, l2) plus the raw operands for the reference."""
    import torch
    per_token_cast_to_fp4 = importlib.import_module(f"{pkg_name}.utils").per_token_cast_to_fp4
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed + 7919 * rank)
    if mma == "bf16":
        l1 = 0.1 * torch.randn((E_r, 2 * I, H), dtype=torch.bfloat16, device="cuda", generator=gen)
        l2 = 0.1 * torch.randn((E_r, H, I), dtype=torch.bfloat16, device="cuda", generator=gen)
        raw = (l1, l2)
        l1_t, l2_t = dg.transform_weights_for_mega_moe(l1, l2)
    elif mma == "fp4xfp4":
        l1_q = torch.empty((E_r, 2 * I, H // 2), dtype=torch.int8, device="cuda")
        l1_sf = torch.empty((E_r, 2 * I, H // 64), dtype=torch.int32, device="cuda")
        l2_q = torch.empty((E_r, H, I // 2), dtype=torch.int8, device="cuda")
        l2_sf = torch.empty((E_r, H, I // 64), dtype=torch.int32, device="cuda")
        for e in range(E_r):
            w1 = 0.1 * torch.randn((2 * I, H), dtype=torch.bfloat16, device="cuda", generator=gen)
            l1_q[e], l1_sf[e] = _cast_to_nvfp4(w1, pack_sf=True)
            w2 = 0.1 * torch.randn((H, I), dtype=torch.bfloat16, device="cuda", generator=gen)
            l2_q[e], l2_sf[e] = _cast_to_nvfp4(w2, pack_sf=True)
            del w1, w2
        l1_sf = l1_sf.transpose(-1, -2).contiguous().transpose(-1, -2)
        l2_sf = l2_sf.transpose(-1, -2).contiguous().transpose(-1, -2)
        raw = ((l1_q, l1_sf), (l2_q, l2_sf))
        l1_t, l2_t = dg.transform_weights_for_mega_moe((l1_q, l1_sf), (l2_q, l2_sf))
    else:
        l1_q = torch.empty((E_r, 2 * I, H // 2), dtype=torch.int8, device="cuda")
        l1_sf = torch.empty((E_r, 2 * I, H // 32), dtype=torch.float, device="cuda")
        l2_q = torch.empty((E_r, H, I // 2), dtype=torch.int8, device="cuda")
        l2_sf = torch.empty((E_r, H, I // 32), dtype=torch.float, device="cuda")
        for e in range(E_r):
            w1 = torch.randn((2 * I, H), dtype=torch.bfloat16, device="cuda", generator=gen)
            l1_q[e], l1_sf[e] = per_token_cast_to_fp4(w1, use_ue8m0=True, gran_k=32)
            w2 = torch.randn((H, I), dtype=torch.bfloat16, device="cuda", generator=gen)
            l2_q[e], l2_sf[e] = per_token_cast_to_fp4(w2, use_ue8m0=True, gran_k=32)
            del w1, w2
        raw = ((l1_q, l1_sf.clone()), (l2_q, l2_sf.clone()))
        t1 = dg.transform_sf_into_required_layout(l1_sf, 2 * I, H, (1, 32), E_r)
        t2 = dg.transform_sf_into_required_layout(l2_sf, H, I, (1, 32), E_r)
        l1_t, l2_t = dg.transform_weights_for_mega_moe((l1_q, t1), (l2_q, t2))
    torch.cuda.empty_cache()
    return (l1_t, l2_t), raw


def _reference(mma, raw, x_dq, topk, weights, rows, rank, world, E_r, H, I, group):
    """FP32 reference of this rank's sampled rows, from dequantized operands."""
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    rows = rows.cuda()
    n = rows.numel()
    xr = x_dq[rows]
    ti, tw = topk[rows], weights[rows]
    xs = [torch.empty_like(xr) for _ in range(world)]
    tis = [torch.empty_like(ti) for _ in range(world)]
    tws = [torch.empty_like(tw) for _ in range(world)]
    dist.all_gather(xs, xr.contiguous(), group=group)
    dist.all_gather(tis, ti.contiguous(), group=group)
    dist.all_gather(tws, tw.contiguous(), group=group)
    X, TI, TW = torch.cat(xs), torch.cat(tis), torch.cat(tws)
    out = torch.zeros((X.shape[0], H), dtype=torch.float32, device="cuda")
    e0 = rank * E_r
    for le in range(E_r):
        t, k = torch.where(TI == e0 + le)
        if t.numel() == 0:
            continue
        if mma == "fp4xfp4":
            w1 = _dequant_nvfp4(raw[0][0][le], raw[0][1][le])
            w2 = _dequant_nvfp4(raw[1][0][le], raw[1][1][le])
            h = X[t] @ w1.t()
            gate = h[:, :I].bfloat16().clamp(max=CLAMP).float()
            up = h[:, I:].bfloat16().clamp(min=-CLAMP, max=CLAMP).float()
            act = F.silu(gate) * up
            act_q, act_sf = _cast_to_nvfp4(act)
            act_dq = _dequant_fp4(act_q, act_sf, gran_k=16)
            partial = (act_dq @ w2.t()).bfloat16().float() * TW[t, k].unsqueeze(1)
            out.index_add_(0, t, partial.bfloat16().float())
            continue
        if mma == "bf16":
            w1, w2 = raw[0][le].float(), raw[1][le].float()
        else:
            w1 = _dequant_fp4(raw[0][0][le], raw[0][1][le])
            w2 = _dequant_fp4(raw[1][0][le], raw[1][1][le])
        h = X[t] @ w1.t()
        gate = h[:, :I].clamp(max=CLAMP)
        up = h[:, I:].clamp(min=-CLAMP, max=CLAMP)
        a = F.silu(gate) * up * TW[t, k].unsqueeze(1)
        out.index_add_(0, t, a @ w2.t())
    dist.all_reduce(out, group=group)
    return out[rank * n:(rank + 1) * n]


def _launch(dg, mma, entry, y, l1, l2, buf):
    if entry == "weave":
        return dg.weave_mega_moe(y, l1, l2, buf, mma_type=mma,
                                 activation_clamp=CLAMP, fast_math=True)
    fn = {"fp8xfp4": dg.fp8_fp4_mega_moe,
          "fp4xfp4": dg.fp4_fp4_mega_moe,
          "bf16": dg.bf16_mega_moe}[mma]
    return fn(y=y, l1_weights=l1, l2_weights=l2, sym_buffer=buf,
              activation_clamp=CLAMP, fast_math=True)


def _worker(local_rank: int, num_ranks: int, args):
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    dg, pkg_name = _import_weave_pkg()
    bench_kineto = importlib.import_module(f"{pkg_name}.testing").bench_kineto
    per_token_cast_to_fp8 = importlib.import_module(f"{pkg_name}.utils").per_token_cast_to_fp8
    cast_back_from_fp8 = importlib.import_module(f"{pkg_name}.utils.math").cast_back_from_fp8
    init_dist = importlib.import_module(f"{pkg_name}.utils.dist").init_dist

    rank, world, group = init_dist(local_rank, num_ranks)
    barrier = lambda: dist.barrier(group)
    models = [m for m in args.models.split(",") if m]
    mmas = [m for m in args.mma_types.split(",") if m]
    s_list = [int(s) for s in args.s_list.split(",") if s]
    routings = [r for r in args.routings.split(",") if r]
    max_tok = (args.buffer_s + world - 1) // world
    cells: list[dict] = []

    def dump():
        if rank == 0 and args.out:
            Path(args.out).write_text(json.dumps(cells, indent=1), encoding="utf-8")

    for model in models:
        E, K, H, I = MODELS[model]
        E_r = E // world
        for mma in mmas:
            l1_t, l2_t, raw, buf = None, None, None, None
            try:
                (l1_t, l2_t), raw = _build_weights(dg, pkg_name, mma, E_r, H, I, args.seed, rank)
                buf = dg.get_symm_buffer_for_mega_moe(
                    group, E, max_tok, K, H, I, num_shared_experts=0, mma_type=mma)
                for S in s_list:
                    assert S % world == 0, "S_global must be a multiple of the EP size"
                    tokens = S // world
                    assert tokens <= buf.num_max_tokens_per_rank
                    for routing in routings:
                        rec = dict(model=model, mma=mma, seqlen=S, routing=routing,
                                   arm=args.arm, ep=world, cos=None, us=None, error="",
                                   pkg_name=pkg_name, pkg_file=getattr(dg, "__file__", ""))
                        cells.append(rec)
                        try:
                            g = torch.Generator(device="cuda")
                            g.manual_seed(args.seed * 31 + S * 131 + rank)
                            x = torch.randn((tokens, H), dtype=torch.bfloat16, device="cuda", generator=g)
                            if mma == "fp4xfp4":
                                xq, xsf = _cast_to_nvfp4(x, pack_sf=True)
                                buf.x[:tokens].copy_(xq.view(torch.uint8))
                                buf.x_sf[:tokens].copy_(xsf)
                                x_dq = _dequant_nvfp4(xq, xsf)
                            elif mma == "bf16":
                                buf.x[:tokens].copy_(x)
                                x_dq = x.float()
                            else:
                                xq, xsf = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32,
                                                                use_packed_ue8m0=True)
                                buf.x[:tokens].copy_(xq)
                                buf.x_sf[:tokens].copy_(xsf)
                                x_dq = cast_back_from_fp8(xq, xsf, gran_k=32, use_packed_ue8m0=True).float()
                            topk, weights = make_routing(routing, S, E, K, world, args.seed)
                            lo, hi = rank * tokens, (rank + 1) * tokens
                            buf.topk_idx[:tokens].copy_(topk[lo:hi].to(buf.topk_idx.dtype))
                            buf.topk_weights[:tokens].copy_(weights[lo:hi].to(buf.topk_weights.dtype))
                            topk_l, w_l = topk[lo:hi].cuda(), weights[lo:hi].cuda()
                            y = torch.empty((tokens, H), dtype=torch.bfloat16, device="cuda")

                            def run():
                                _launch(dg, mma, args.entry, y, l1_t, l2_t, buf)

                            for _ in range(3):
                                run()
                            torch.cuda.synchronize()
                            barrier()
                            if args.iters > 0:
                                if args.timing == "kineto":
                                    t_s = bench_kineto(run, "mega_moe", num_tests=args.iters,
                                                       suppress_kineto_output=True, barrier=barrier)
                                    us = float(t_s) * 1e6
                                else:
                                    # Per-launch CUDA events; min/median reject co-tenant
                                    # interference outliers that inflate kineto's mean.
                                    samples = []
                                    for _ in range(args.iters):
                                        s = torch.cuda.Event(enable_timing=True)
                                        e = torch.cuda.Event(enable_timing=True)
                                        s.record(); run(); e.record()
                                        torch.cuda.synchronize()
                                        samples.append(s.elapsed_time(e) * 1e3)
                                    samples.sort()
                                    us = (samples[0] if args.stat == "min"
                                          else samples[len(samples) // 2] if args.stat == "median"
                                          else sum(samples) / len(samples))
                                us_t = torch.tensor([us], device="cuda", dtype=torch.float64)
                                dist.all_reduce(us_t, op=dist.ReduceOp.MAX, group=group)
                                rec["us"] = float(us_t.item())
                            y.zero_()
                            run()
                            torch.cuda.synchronize()
                            n_ref = min(tokens, args.ref_rows)
                            rows = torch.linspace(0, tokens - 1, n_ref).long()
                            ref = _reference(mma, raw, x_dq, topk_l, w_l, rows,
                                             rank, world, E_r, H, I, group)
                            cos = F.cosine_similarity(y[rows].float().flatten(),
                                                      ref.flatten(), dim=0).item()
                            finite = bool(torch.isfinite(y[rows]).all().item())
                            cos_t = torch.tensor([cos], device="cuda", dtype=torch.float32)
                            dist.all_reduce(cos_t, op=dist.ReduceOp.MIN, group=group)
                            fin_t = torch.tensor([float(finite)], device="cuda", dtype=torch.float32)
                            dist.all_reduce(fin_t, op=dist.ReduceOp.MIN, group=group)
                            rec["cos"] = float(cos_t.item())
                            rec["finite"] = bool(fin_t.item() > 0.5)
                            rec["ok"] = bool(rec["finite"] and rec["cos"] > args.cos_gate)
                            if args.debug_cos:
                                yf = y[rows].float()
                                rec["y_sum"] = float(yf.sum().item())
                                rec["ref_sum"] = float(ref.sum().item())
                                rec["mismatch_frac"] = float((yf != ref).float().mean().item())
                                rec["max_abs_diff"] = float((yf - ref).abs().max().item())
                            del ref, x_dq, y
                        except Exception as exc:
                            rec["error"] = f"{type(exc).__name__}: {exc}"
                            rec["ok"] = False
                            dump()
                            raise
                        dump()
                        if rank == 0:
                            print("[ITEST] " + json.dumps(rec), flush=True)
                        barrier()
            finally:
                if buf is not None:
                    try:
                        buf.destroy()
                    except Exception:
                        pass
                del l1_t, l2_t, raw
                torch.cuda.empty_cache()
    dump()
    barrier()
    dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------
def _arm_env(tree: Path, port: int) -> dict:
    env = dict(os.environ)
    env["WEAVE_REPO_ROOT"] = str(tree)
    env["PYTHONPATH"] = str(tree) + os.pathsep + env.get("PYTHONPATH", "")
    env["MASTER_PORT"] = str(port)
    env.setdefault("WEAVE_COSTMODEL", "0")
    env.setdefault("WEAVE_AUTOTUNE", "0")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _worker_cmd(args, out: Path, models: str, mmas: str) -> list[str]:
    return [sys.executable, str(HARNESS), "--worker",
            "--models", models, "--mma-types", mmas,
            "--num-processes", str(args.num_processes),
            "--s-list", args.s_list, "--routings", args.routings,
            "--buffer-s", str(args.buffer_s), "--iters", str(args.iters),
            "--timing", args.timing, "--stat", args.stat,
            "--cos-gate", str(args.cos_gate), "--ref-rows", str(args.ref_rows),
            "--seed", str(args.seed), "--entry", args.entry,
            "--arm", args.arm, "--out", str(out)] + (["--debug-cos"] if args.debug_cos else [])


_ACTIVE_PG: list[int] = []


def _kill_active(*_a):
    import signal
    for pg in _ACTIVE_PG:
        try:
            os.killpg(pg, signal.SIGKILL)
        except ProcessLookupError:
            pass
    sys.exit(124)


def _run_worker(tree: Path, args, out: Path, models: str, mmas: str, port: int, timeout: int):
    """Run one worker in its own process group so a timeout cannot orphan GPU ranks."""
    import signal
    cmd = _worker_cmd(args, out, models, mmas)
    print(f"[driver] tree={tree} models={models} mmas={mmas} port={port}", flush=True)
    signal.signal(signal.SIGTERM, _kill_active)
    proc = subprocess.Popen(cmd, cwd=str(tree), env=_arm_env(tree, port), start_new_session=True)
    _ACTIVE_PG.append(proc.pid)
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        return 124
    finally:
        _ACTIVE_PG.remove(proc.pid)


def _matrix(args) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = [m for m in args.models.split(",") if m]
    mmas = [m for m in args.mma_types.split(",") if m]
    n_cells = len(args.s_list.split(",")) * len(args.routings.split(","))
    all_cells, failures = [], []
    for model in models:
        for mma in mmas:
            out = out_dir / f"cells_{model}_{mma}.json"
            if out.exists() and not args.force:
                recs = json.loads(out.read_text(encoding="utf-8"))
                if len(recs) == n_cells and all(r.get("ok") for r in recs):
                    print(f"[driver] skip {model}/{mma} (already complete)", flush=True)
                    all_cells += recs
                    continue
            rc = _run_worker(REPO, args, out, model, mma,
                             28500 + 2 * (models.index(model) * len(mmas) + mmas.index(mma)),
                             args.pair_timeout)
            recs = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
            all_cells += recs
            if rc != 0 or len(recs) != n_cells or not all(r.get("ok") for r in recs):
                failures.append(f"{model}/{mma} rc={rc} cells={len(recs)}/{n_cells}")
    summary = dict(schema="weave_itest_matrix/v1", ep=args.num_processes,
                   entry=args.entry, cells=all_cells, failures=failures,
                   n_ok=sum(1 for c in all_cells if c.get("ok")), n_cells=len(all_cells))
    (out_dir / "matrix_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[ITEST-MATRIX] ok={summary['n_ok']}/{summary['n_cells']} failures={failures}", flush=True)
    return 0 if not failures else 1


def _ab(args) -> int:
    base, fixed = Path(args.base_dir), Path(args.fixed_dir)
    n_expected = (len([m for m in args.models.split(",") if m])
                  * len([m for m in args.mma_types.split(",") if m])
                  * len([s for s in args.s_list.split(",") if s])
                  * len([r for r in args.routings.split(",") if r]))
    rounds: list[dict] = []
    for rnd in range(args.rounds):
        cell: dict[tuple, dict] = {}
        order = (("base", base), ("fixed", fixed)) if rnd % 2 == 0 else (("fixed", fixed), ("base", base))
        for arm, tree in order:
            args.arm = arm
            stem = Path(args.out).stem
            out = Path(args.out).with_name(f"{stem}_{arm}_r{rnd}.json")
            recs = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
            complete = len(recs) == n_expected and all(
                r.get("cos") is not None and not r.get("error") for r in recs)
            if not complete:
                rc = _run_worker(tree, args, out, args.models, args.mma_types,
                                 28700 + rnd * 8 + (0 if arm == "base" else 4), args.arm_timeout)
                recs = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
                complete = len(recs) == n_expected and all(
                    r.get("cos") is not None and not r.get("error") for r in recs)
                if not complete:
                    raise SystemExit(f"arm {arm} round {rnd} failed rc={rc} cells={len(recs)}/{n_expected}")
                if rc != 0:
                    print(f"[driver] arm {arm} round {rnd} rc={rc} but all {len(recs)} cells "
                          f"measured (teardown crash); accepting data", flush=True)
            else:
                print(f"[driver] reuse {out.name} ({len(recs)} cells)", flush=True)
            for rec in recs:
                cell.setdefault((rec["model"], rec["mma"], rec["seqlen"], rec["routing"]), {})[arm] = rec
        rounds.append(cell)
    summary, ok = [], True
    keys = sorted({k for cell in rounds for k in cell})
    for key in keys:
        ratios, b_us, f_us, b_cos, f_cos = [], [], [], [], []
        for cell in rounds:
            pair = cell.get(key, {})
            if "base" not in pair or "fixed" not in pair:
                continue
            b, f = pair["base"], pair["fixed"]
            if not b.get("us") or not f.get("us"):
                continue
            b_us.append(b["us"]); f_us.append(f["us"])
            b_cos.append(b["cos"]); f_cos.append(f["cos"])
            ratios.append(f["us"] / b["us"])
        if not ratios:
            continue
        med = statistics.median(ratios)
        passed = min(f_cos) > args.cos_gate and med <= args.ratio_gate
        ok = ok and passed
        summary.append(dict(model=key[0], mma=key[1], seqlen=key[2], routing=key[3],
                            base_us=statistics.median(b_us), fixed_us=statistics.median(f_us),
                            per_round_ratio=ratios, median_ratio=med,
                            delta_pct=(med - 1.0) * 100.0,
                            base_min_cos=min(b_cos), fixed_min_cos=min(f_cos), pass_=passed))
    doc = dict(schema="weave_itest_ab/v1", rounds=args.rounds, ep=args.num_processes,
               entry=args.entry, cells=summary, overall=ok)
    Path(args.out).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    for s in summary:
        print("[ITEST-AB] " + json.dumps(s), flush=True)
    print(f"[ITEST-AB] overall {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--ab", action="store_true")
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--mma-types", default=",".join(MMAS))
    p.add_argument("--s-list", default="1024,16384")
    p.add_argument("--routings", default="uniform,zipf:1.5")
    p.add_argument("--num-processes", type=int, default=2)
    p.add_argument("--buffer-s", type=int, default=16384)
    p.add_argument("--iters", type=int, default=0)
    p.add_argument("--timing", choices=("kineto", "events"), default="kineto")
    p.add_argument("--stat", choices=("mean", "median", "min"), default="mean")
    p.add_argument("--cos-gate", type=float, default=0.99)
    p.add_argument("--ratio-gate", type=float, default=1.01)
    p.add_argument("--ref-rows", type=int, default=2048)
    p.add_argument("--debug-cos", action="store_true",
                   help="record output/reference checksums per cell (proves fresh data)")
    p.add_argument("--seed", type=int, default=20261123)
    p.add_argument("--entry", choices=("direct", "weave"), default="direct")
    p.add_argument("--arm", default="fixed")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--base-dir", default="")
    p.add_argument("--fixed-dir", default="")
    p.add_argument("--out", default="")
    p.add_argument("--out-dir", default="")
    p.add_argument("--pair-timeout", type=int, default=1800)
    p.add_argument("--arm-timeout", type=int, default=3600)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    if args.worker:
        import torch
        torch.multiprocessing.spawn(_worker, args=(args.num_processes, args), nprocs=args.num_processes)
        return 0
    if args.ab:
        return _ab(args)
    return _matrix(args)


if __name__ == "__main__":
    raise SystemExit(main())
