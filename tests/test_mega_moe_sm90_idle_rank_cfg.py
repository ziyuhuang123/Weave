# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Regression: explicit WEAVE_H20_CONFIG x tiny/uneven token shares must not hang.

The reported hang (GOAL_HANG_H20): global S=1 on EP2 (shares [1, 0]) with the
paper Qwen3.5-35B S=16384 config
``fast_host=1,fused=1,compact=1,dyn=1,alias=1,bn=256,bk=128,wgs=2,disp_warps=4,
bf16_acc=1,stages=4,fast_pull=1,dedup_disp=1,fast_comb=1``.
That config leaves swap-AB / experts-per-wave unspecified, so the SM90 heuristic
inherits them from a load estimate built from the *local* token count. The 1-token
rank resolves swap-AB=true (illegal with bn=256/wgs=2) and raises; the 0-token rank
resolves swap-AB=false (legal) and launches a collective fused kernel that waits
forever for the aborted rank -> GPU 100%, no progress.

The fix builds that load estimate from a rank-consistent GLOBAL token count: the
caller's hint when given, otherwise the sum of the per-rank shares agreed once per
(buffer, config). Every rank therefore resolves the identical geometry for any
token distribution, and an illegal combination raises the same clear error on all
ranks before anyone launches. The compiled default (config=None) resolves through
the same local-load estimate and diverged too (both ranks legal); its split L1/L2
launch tolerates the mismatch, but the fused single kernel does not, so the default
decision path is covered here as well.

This test replays every public paper config plus the default against token
distributions {all-0, [1,0], [2,0], [1,1], all-distinct}, a uniform-warmup then
uneven sequence (the agreement cache must stay rank-consistent), and real
quantized weights, asserting each case either completes finite on all ranks or
raises the *same* error on all ranks -- never a hang, never a one-sided launch.
Each case runs in its own subprocess under a hard timeout so a regression that
re-introduces the hang fails the suite instead of wedging it.

Skipped when CUDA / weave_moe / an SM90 device is absent.
"""
import argparse
import datetime
import json
import os
import socket
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch", reason="needs torch")
weave_moe = pytest.importorskip("weave_moe", reason="optional weave_moe package is not installed")

# The 20 distinct public WEAVE_H20_CONFIG strings from the paper 30-cell table
# (regress_h20/configs_h20.json). The two without an explicit swap=/bm= are the
# load-sensitive ones that triggered the hang.
PAPER_CONFIGS = [
    "bm=64,bn=256,swap=0,bf16_acc=1,direct_l2=1,cleanup=1,alias=1,l2_nodisp=1,stages=0",
    "bm=64,l1_bn=512,l2_bn=256,swap=0,bf16_acc=1,direct_l2=1,l2_nmajor=1,cleanup=1,alias=1,l2_nodisp=1,stages=0",
    "fast_host=1",
    "fast_host=1,fused=1",
    "fast_host=1,fused=1,compact=1,alias=1,iso=1,bm=16,bn=256,bk=128,wgs=4,swap=1,stages=0,fast_pull=1,fast_comb=1,dyn=1,tile_sync=4",
    "fast_host=1,fused=1,compact=1,alias=1,iso=1,bm=16,bn=256,bk=128,wgs=4,swap=1,stages=0,fast_pull=1,fast_comb=1,dyn=1,tile_sync=8",
    "fast_host=1,fused=1,compact=1,alias=1,iso=4,bm=32,bn=256,bk=128,wgs=4,swap=1,stages=0,fast_pull=1,fast_comb=1,dyn=1,epw=16,hot_cold=1,swizzle=0",
    "fast_host=1,fused=1,compact=1,alias=1,iso=4,bm=32,bn=256,bk=128,wgs=4,swap=1,stages=0,fast_pull=1,fast_comb=1,dyn=1,hot_cold=0,swizzle=0",
    "fast_host=1,fused=1,compact=1,dyn=1,alias=0,iso=7,scat_disp=1,bm=64,bn=256,bk=128,wgs=2,swap=0,disp_warps=6,bf16_acc=1,stages=0,pipe_wgmma=1,fast_pull=1,reg_comb=1",
    "fast_host=1,fused=1,compact=1,dyn=1,alias=1,bm=16,bn=256,bk=128,wgs=4,swap=1,stages=0,fast_pull=1,dedup_disp=1,fast_comb=1",
    "fast_host=1,fused=1,compact=1,dyn=1,alias=1,bm=32,bn=256,bk=128,wgs=4,swap=1,stages=0,fast_swap_epi=1,fast_clean=1,fast_pull=1,dedup_disp=1,reg_comb=1",
    "fast_host=1,fused=1,compact=1,dyn=1,alias=1,bm=32,bn=256,bk=128,wgs=4,swap=1,stages=4,fast_pull=1,dedup_disp=1,fast_comb=1",
    "fast_host=1,fused=1,compact=1,dyn=1,alias=1,bm=64,bn=256,bk=128,wgs=2,swap=0,disp_warps=2,bf16_acc=1,direct_l2=1,l2_nmajor=1,stages=0,pipe_wgmma=1,fast_pull=1,dedup_disp=1,reg_comb=1",
    "fast_host=1,fused=1,compact=1,dyn=1,alias=1,bn=256,bk=128,wgs=2,disp_warps=4,bf16_acc=1,stages=4,fast_pull=1,dedup_disp=1,fast_comb=1",
    "fast_host=1,fused=1,compact=1,dyn=1,alias=1,bn=256,bk=128,wgs=2,stages=4",
    "fast_host=1,fused=1,compact=1,dyn=1,alias=1,iso=1,tile_sync=2,bm=16,bn=256,bk=128,wgs=4,swap=1,stages=0,fast_pull=1,fast_comb=1",
    "fast_host=1,fused=1,compact=1,dyn=1,alias=1,iso=4,bm=32,bn=256,bk=128,wgs=4,swap=1,stages=0,fast_pull=1,fast_comb=1",
    "fast_host=1,fused=1,compact=1,dyn=1,alias=1,iso=5,bm=32,bn=256,bk=128,wgs=4,swap=1,stages=0,fast_pull=1,fast_comb=1",
    "fast_host=1,fused=1,compact=1,dyn=1,alias=1,iso=7,scat_disp=1,bm=64,bn=256,bk=128,wgs=2,swap=0,disp_warps=6,bf16_acc=1,stages=0,pipe_wgmma=1,fast_pull=1,reg_comb=1",
    "fast_host=1,fused=1,compact=1,dyn=1,alias=1,swizzle=4,bm=64,bn=256,bk=128,wgs=2,swap=0,disp_warps=2,bf16_acc=1,direct_l2=1,l2_nmajor=1,stages=0,pipe_wgmma=1,fast_pull=1,dedup_disp=1,reg_comb=1",
]

# Reported models (E, K, H, I). 35B is the config's home shape; the other two are
# the cross-shape misuses that hung.
MODELS = {
    "qwen38": (512, 10, 8192, 2048),
    "kimi": (896, 16, 7168, 3072),
    "35b": (256, 8, 2048, 512),
}


def _counts_for(S, world):
    return [S // world + (1 if r < S % world else 0) for r in range(world)]


def _quant_grouped_fp8(w):
    g, n, k = w.shape
    fp8 = torch.empty_like(w, dtype=torch.float8_e4m3fn)
    sf = torch.empty((g, n // 128, k // 128), dtype=torch.float, device=w.device)
    for e in range(g):
        blk = w[e].view(n // 128, 128, k // 128, 128).float()
        bs = blk.abs().amax(dim=(-1, -3)).clamp(1e-4) / 448.0
        fp8[e].copy_((blk / bs.unsqueeze(-1).unsqueeze(-3)).to(torch.float8_e4m3fn).view(n, k))
        sf[e].copy_(bs)
    return fp8, sf.contiguous()


def _worker(rank, world, args, port, queue):
    import traceback
    import torch.distributed as dist
    try:
        torch.cuda.set_device(rank)
        dist.init_process_group(
            "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
            timeout=datetime.timedelta(seconds=90))
        from weave_moe.utils import per_token_cast_to_fp8
        dev = torch.device("cuda")
        E, K, H, I = args.E, args.K, args.H, args.I
        epr = E // world
        nt = args.counts[rank]
        buf = weave_moe.get_symm_buffer_for_sm90_mega_moe(
            dist.group.WORLD, E, 128, K, H, I)
        # This regression targets the launch-decision hang / joint-abort, not
        # numerics (covered by test_mega_moe_sm90), so zero weights keep each case
        # fast while exercising the full dispatch/combine protocol. --randw uses
        # real quantized weights so a case must actually compute, not just return.
        if args.randw:
            gw = torch.Generator(device=dev).manual_seed(1234)
            l1, l1sf = _quant_grouped_fp8(torch.randn(
                (epr, 2 * I, H), generator=gw, device=dev, dtype=torch.bfloat16))
            l2, l2sf = _quant_grouped_fp8(torch.randn(
                (epr, H, I), generator=gw, device=dev, dtype=torch.bfloat16))
        else:
            l1 = torch.zeros((epr, 2 * I, H), dtype=torch.float8_e4m3fn, device=dev)
            l2 = torch.zeros((epr, H, I), dtype=torch.float8_e4m3fn, device=dev)
            l1sf = torch.ones((epr, (2 * I) // 128, H // 128), dtype=torch.float, device=dev)
            l2sf = torch.ones((epr, H // 128, I // 128), dtype=torch.float, device=dev)
        tl1, tl2 = weave_moe.transform_weights_for_mega_moe_sm90((l1, l1sf), (l2, l2sf))
        cfg = {"WEAVE_H20_CONFIG": args.config} if args.config else None
        stats = torch.zeros((epr,), dtype=torch.int32, device=dev)

        def run(count, seed):
            g2 = torch.Generator(device=dev).manual_seed(seed + rank)
            x = torch.randn((count, H), generator=g2, device=dev, dtype=torch.bfloat16)
            xf8, xsf = per_token_cast_to_fp8(
                x, use_ue8m0=False, gran_k=128, use_packed_ue8m0=False)
            if count:
                scores = torch.rand((count, E), generator=g2, device=dev)
                tw, ti = torch.topk(scores, K, dim=-1)
                tw = torch.softmax(tw.float(), dim=-1).to(torch.float32)
                ti = ti.to(torch.int64)
            else:
                tw = torch.zeros((0, K), device=dev, dtype=torch.float32)
                ti = torch.zeros((0, K), device=dev, dtype=torch.int64)
            buf.x[:count].copy_(xf8); buf.x_sf[:count].copy_(xsf)
            buf.topk_idx[:count].copy_(ti); buf.topk_weights[:count].copy_(tw)
            y = torch.empty((count, H), device=dev, dtype=torch.bfloat16)
            err = None
            print(f"[idle_cfg rank{rank}] nt={count} launching", flush=True)
            try:
                weave_moe.fp8_mega_moe(
                    y, tl1, tl2, buf, cumulative_local_expert_recv_stats=stats,
                    recipe=(128, 128, 128), activation="swiglu",
                    activation_clamp=10.0, fast_math=True, config=cfg)
                torch.cuda.synchronize()
                print(f"[idle_cfg rank{rank}] nt={count} done", flush=True)
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                print(f"[idle_cfg rank{rank}] nt={count} RAISED {err}", flush=True)
            finite = bool(torch.isfinite(y).all()) if count else True
            nonzero = bool(y.abs().sum().item() > 0) if count else True
            return {"ok": err is None, "finite": finite, "nonzero": nonzero,
                    "nt": count, "error": err}

        torch.cuda.synchronize(); dist.barrier(); torch.cuda.synchronize()
        if args.warmup:
            # Same buffer + config, uniform shares first: the one-time cross-rank
            # agreement must not let a later uneven call diverge (cache hole).
            warm = run(args.warmup, 11)
            if not warm["ok"]:
                queue.put((rank, warm))
                raise SystemExit(0)
        res = run(nt, 7)
        queue.put((rank, res))
        try:
            dist.barrier(); buf.destroy(); dist.destroy_process_group()
        except Exception:
            pass
    except SystemExit:
        pass
    except Exception as exc:
        queue.put((rank, {"ok": False, "finite": False, "nonzero": False, "nt": -1,
                          "error": f"{type(exc).__name__}: {exc}",
                          "tb": traceback.format_exc()}))
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def _run_case_worker(args):
    import torch.multiprocessing as mp
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    q = mp.get_context("spawn").Queue()
    mp.spawn(_worker, args=(len(args.counts), args, port, q), nprocs=len(args.counts), join=True)
    res = {}
    try:
        for _ in range(len(args.counts)):
            r, d = q.get(timeout=60); res[r] = d
    except Exception as exc:
        print(json.dumps({"verdict": "QUEUE_TIMEOUT", "error": str(exc), "ranks": res}))
        return 2
    errs = {r: d["error"] for r, d in res.items() if d["error"]}
    if errs:
        # A JIT/infra panic is also "the same error on every rank", but it means the
        # kernel never ran (e.g. a partial cache entry left by a killed compile), so
        # it must not be counted as a passing joint abort.
        if any("missing CUDA CUBIN" in e or "Panic error" in e for e in errs.values()):
            print(json.dumps({"verdict": "INFRA_ERROR", "errors": errs}))
            return 1
        # Joint abort: every rank must raise the same error (no one-sided launch).
        same = len(set(errs.values())) == 1 and len(errs) == len(args.counts)
        print(json.dumps({"verdict": "JOINT_ERROR" if same else "DIVERGENT_ERROR",
                          "errors": errs}))
        return 0 if same else 1
    # Zero weights legitimately produce zero rows; only the real-weight cases
    # (--randw) must prove the busy rank actually computed something.
    ok = (all(d["ok"] and d["finite"] and (d.get("nonzero", True) or not args.randw)
              for d in res.values()) and len(res) == len(args.counts))
    print(json.dumps({"verdict": "OK" if ok else "BAD_OUTPUT", "ranks": res}))
    return 0 if ok else 1


def _case_timeout():
    return int(os.environ.get("WEAVE_IDLE_CFG_CASE_TIMEOUT", "90"))


def _run_case_subprocess(model, config, counts, timeout, warmup=0, randw=False):
    E, K, H, I = MODELS[model]
    cmd = [sys.executable, os.path.abspath(__file__), "--worker",
           "--E", str(E), "--K", str(K), "--H", str(H), "--I", str(I),
           "--config", config or "", "--counts", json.dumps(counts),
           "--warmup", str(warmup)]
    if randw:
        cmd.append("--randw")
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return "HANG_TIMEOUT", ""
    line = ""
    for ln in proc.stdout.splitlines():
        if ln.startswith("{"):
            line = ln
    try:
        doc = json.loads(line) if line else {}
    except Exception:
        doc = {}
    verdict = doc.get("verdict", f"NO_RESULT_rc{proc.returncode}")
    return verdict, (proc.stdout[-2000:] + proc.stderr[-2000:])


def _sm90_or_skip():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    try:
        arch = torch.cuda.get_device_capability(0)[0]
    except Exception:
        arch = 0
    if arch != 9:
        pytest.skip("SM90 idle-rank regression requires an SM90 device")


def _selected_models():
    env = os.environ.get("WEAVE_IDLE_CFG_MODELS", "")
    return [m for m in MODELS if m in env.split(",")] if env else list(MODELS)


def _sweep(cases, warmup=0, randw=False):
    """Run (model, config, counts) cases, each in its own subprocess under timeout."""
    failures, hangs, n = [], [], 0
    ndev = torch.cuda.device_count()
    for model, config, counts in cases:
        if ndev < len(counts):
            continue
        n += 1
        verdict, log = _run_case_subprocess(
            model, config, counts, _case_timeout(), warmup=warmup, randw=randw)
        if verdict == "HANG_TIMEOUT":
            hangs.append((model, config, counts))
        elif verdict not in ("OK", "JOINT_ERROR"):
            failures.append((model, config, counts, verdict, log))
    assert not hangs, f"HANG reproduced (no progress within timeout) for: {hangs}"
    assert not failures, f"Non-joint / bad-output cases: {failures}"
    assert n > 0, "no cases ran (insufficient GPUs?)"


# Token distributions: all-idle, 1-vs-0, 2-vs-0, uniform-1 (EP2); all-distinct
# (EP4) is exercised for the load-sensitive configs (no explicit swap=/bm=).
EP2_COUNTS = [[0, 0], [1, 0], [2, 0], [1, 1]]
EP4_COUNTS = [[0, 1, 7, 31], [1, 2, 3, 4]]


def _ep2_counts():
    env = os.environ.get("WEAVE_IDLE_CFG_COUNTS", "")
    return json.loads(env) if env else EP2_COUNTS


def test_sm90_explicit_cfg_idle_and_uneven_tokens():
    _sm90_or_skip()
    skip_ep4 = os.environ.get("WEAVE_IDLE_CFG_SKIP_EP4", "0") == "1"
    cfg_filter = os.environ.get("WEAVE_IDLE_CFG_CONFIG_FILTER", "")
    configs = [c for c in PAPER_CONFIGS if cfg_filter in c] if cfg_filter else PAPER_CONFIGS
    if os.environ.get("WEAVE_IDLE_CFG_LOADSENS_ONLY", "0") == "1":
        configs = [c for c in configs if "swap=" not in c and "bm=" not in c]
    cases = []
    for model in _selected_models():
        for config in configs:
            load_sensitive = ("swap=" not in config) and ("bm=" not in config)
            cases += [(model, config, c) for c in _ep2_counts()]
            if load_sensitive and not skip_ep4:
                cases += [(model, config, c) for c in EP4_COUNTS]
    _sweep(cases)


def test_sm90_default_cfg_idle_and_uneven_tokens():
    """The compiled default (no WEAVE_H20_CONFIG) must resolve rank-consistently too.

    The default heuristic inherits swap-AB from the same local-load estimate, so an
    idle rank resolved a different (but individually legal) tile than the busy rank.
    The default path launches L1/L2 separately, which tolerates that mismatch, but
    the same divergence under a fused single kernel deadlocks at 100% GPU with no
    error at all -- so the decision itself has to be rank-consistent, not just the
    fused configs. config=None exercises the default decision path.
    """
    _sm90_or_skip()
    cases = [(m, None, c) for m in _selected_models()
             for c in EP2_COUNTS + EP4_COUNTS]
    _sweep(cases)


def test_sm90_agreement_survives_token_change():
    """A uniform warmup must not let a later uneven call diverge.

    The cross-rank agreement is cached per (buffer, config); the cached plan has
    to stay rank-consistent when the token distribution changes afterwards, not
    just on the first call.
    """
    _sm90_or_skip()
    cfgs = [None, "fast_host=1,fused=1",
            "fast_host=1,fused=1,compact=1,dyn=1,alias=1,bn=256,bk=128,wgs=2,"
            "disp_warps=4,bf16_acc=1,stages=4,fast_pull=1,dedup_disp=1,fast_comb=1,"
            "swap=0,bm=64"]
    cases = [(m, c, [1, 0]) for m in _selected_models() for c in cfgs]
    _sweep(cases, warmup=64)


def test_sm90_idle_rank_computes_real_weights():
    """With real quantized weights the busy rank must actually compute rows."""
    _sm90_or_skip()
    cases = [("35b", None, [1, 0]), ("35b", None, [2, 0]),
             ("35b", "fast_host=1,fused=1", [1, 0]),
             ("35b", None, [0, 1, 7, 31])]
    _sweep(cases, randw=True)


def _main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--E", type=int); p.add_argument("--K", type=int)
    p.add_argument("--H", type=int); p.add_argument("--I", type=int)
    p.add_argument("--config", type=str, default="")
    p.add_argument("--counts", type=str, default="[0,0]")
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--randw", action="store_true")
    args = p.parse_args()
    if args.worker:
        args.counts = json.loads(args.counts)
        sys.exit(_run_case_worker(args))
    sys.exit(pytest.main([__file__, "-v"]))


if __name__ == "__main__":
    _main()
