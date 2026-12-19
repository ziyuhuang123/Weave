#!/usr/bin/env python3
"""Measured-table sweep: time every candidate knob combo on an (S, routing) grid.

Produces the raw points for ``weave_moe/mega/measured/`` tables.  Timing is the
shipped calibration protocol (``workload.Timer``): CUDA-graph replay with an L2
flush per iteration on Blackwell, aligned eager launch behind a 2M-cycle GPU
head start on Hopper; palindromic multi-arm windows, slowest rank per window
(all-reduce MAX), median over ``--rounds`` rounds.  Pure GPU kernel time -- no
CPU launch time enters any number.

Routing families:
  uniform / zipf:<a>   workload.make_routing (deterministic, seed)
  sharegpt             H20: prefix of the public token-level trace (--sharegpt-trace)
                       B300: resample of the shipped public per-expert counts
                       (same generator as tests/bench_b300_v2_upstream.py)

Candidate pools:
  profile   every variant of the op profile, launched through the exact config
            the runtime selector would build (base_env + variant env + CTA0 merge)
  hwmodel   every legal variant of the platform hardware-model deploy doc -- the
            candidate set the default entry actually selects from on a shape with
            no per-model calibration (EP2 has no op profile).  --hwmodel-doc picks
            the document explicitly; otherwise it is resolved from (hw_id, mma, kb).
  search    the h20_final/offworker search pool (small-S and large-S families),
            launched as plain explicit envs, verbatim minus the d0-only
            WEAVE_AUTOTUNE/WEAVE_COSTMODEL control keys
  both      union, deduplicated by config cache key

Routing families also include:
  judge     the judge's own route file (--judge-route), prefix [:S], dst recomputed
            for this EP by the workload's global-table slicing.  Use this when the
            table must reproduce the judge's cells exactly rather than a resample.
  judge@N   the same trace starting at row N -- a second, disjoint token group.  The
            paper protocol selects a plan on one group and reports on another, so a
            table needs both to show the pick generalizes instead of memorizing one draw.
  <kind>#N  any synthetic kind drawn with seed N (e.g. zipf:0.63#2), an independent
            routing of the same distribution.

    python tests/bench_measured_sweep.py --model qwen3.8-2.4t --num-processes 4 \
        --mma-type fp8xfp4 --s-list 16,128,1024,2048,4096,8192,16384 \
        --routings uniform,zipf:0.7,zipf:1.0,zipf:1.5,zipf:2.0,sharegpt \
        --pool profile --out sweep_qwen38.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# A sweeping harness tries knob combinations the kernel may fault on. A GPU coredump is
# ~22 GB per rank and fills the disk before the run finishes; the exception type and the
# faulting kernel template are already on stderr, which is what identifies the bad combo.
os.environ.setdefault("CUDA_ENABLE_COREDUMP_ON_EXCEPTION", "0")

# canonical model preset -> the label key used by bench_b300_v2_upstream.SHAREGPT_LABEL
# (and hence the public per-expert counts CSV).  minimax-m3 has no plain public
# ShareGPT capture (only coig/dolly/metamath variants), so it is skipped on B300.
SHAREGPT_ALIAS = {
    "qwen3.8-2.4t": "qwen38max",
    "qwen3.5-35b": "qwen3.5-35b-a3b",
    "qwen3.5-122b": "qwen3.5-122b-a10b",
    "qwen3.5-397b": "qwen3.5-397b-a17b",
    "dskv4-flash": "deepseek-v4-flash",
    "minimax-m3": "minimax_m3",
}

# canonical model preset -> the paper-route file basename (route_30cells_exact.json).
PAPER_NAME = {
    "qwen3.8-2.4t": "qwen38max",
    "qwen3.5-35b": "Qwen3.5-35B-A3B",
    "qwen3.5-122b": "Qwen3.5-122B-A10B",
    "qwen3.5-397b": "Qwen3.5-397B-A17B",
    "dskv4-flash": "DeepSeek-V4-Flash",
    "minimax-m3": "minimax_m3",
}


def route_sha_i64(ti) -> str:
    import hashlib
    import torch
    return hashlib.sha256(ti.to(torch.int64).contiguous().numpy().tobytes()).hexdigest()


def load_paper_route(route_dir, paper_name, S, expected_sha, seed):
    """Load the paper real route prefix [:S]; verify route_sha256; return (topk, weights).

    Supports a full <paper>_S16384.pt (topk_idx + topk_weights) or the compact
    <paper>.bin (uint8/uint16 topk_idx only) + meta.json.  When weights are absent
    they are regenerated deterministically: kernel timing is weight-independent and
    the correctness reference uses the same weights, so cos is unaffected.
    """
    import numpy as np
    import torch
    rd = Path(route_dir)
    pt = rd / f"{paper_name}_S16384.pt"
    tw = None
    if pt.is_file():
        d = torch.load(pt, map_location="cpu", weights_only=False)
        ti = d["topk_idx"][:S]
        if "topk_weights" in d:
            tw = d["topk_weights"][:S].to(torch.float32)
    else:
        meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))[paper_name]
        dt = np.uint8 if meta["dtype"] == "uint8" else np.uint16
        arr = np.fromfile(rd / f"{paper_name}.bin", dtype=dt).reshape(meta["rows"], meta["K"])
        ti = torch.from_numpy(arr.astype(np.int64))[:S]
    ti = ti.to(torch.int64).contiguous()
    if expected_sha:
        got = route_sha_i64(ti)
        if got != expected_sha:
            raise ValueError(f"paper route sha mismatch {paper_name} S={S}: {got[:12]} != {expected_sha[:12]}")
    if tw is None:
        # init_dist sets the default device to cuda; build weights on CPU explicitly
        # (timing is weight-independent; the cos reference uses these same weights).
        with torch.device("cpu"):
            g = torch.Generator().manual_seed(seed * 31 + S * 131)
            tw = torch.softmax(torch.randn((S, ti.shape[1]), generator=g), dim=-1).float()
    return ti, tw.contiguous()


def vec_from_topk_global(topk, num_experts: int, world: int):
    """All-reduced routing vector [hist(E), r_in(W), u_in(W)] from the global table.

    Replicates features.extract_routing_vec + cross-rank SUM exactly: hist counts
    every (token, expert) row; r_in[d] counts rows whose expert lives on rank d but
    whose token lives elsewhere; u_in[d] counts distinct such tokens.
    """
    epr = num_experts // world
    rows = len(topk)
    per = rows // world
    hist = [0] * num_experts
    rin = [0] * world
    uin = [0] * world
    for t, row in enumerate(topk):
        src = t // per if per > 0 else 0
        hit = set()
        for x in row:
            x = int(x)
            if 0 <= x < num_experts:
                hist[x] += 1
                d = x // epr
                if d != src:
                    rin[d] += 1
                    hit.add(d)
        for d in hit:
            uin[d] += 1
    return hist + rin + uin


def search_pool(S: int, I: int):
    """Verbatim h20_final search pool (tests/h20_official/offworker.py), control keys stripped."""
    NO_AUTO = {}  # WEAVE_AUTOTUNE/WEAVE_COSTMODEL are d0 process controls, not knobs
    COMM = {"WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "smem", **NO_AUTO}
    G64 = {"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64"}
    DW8 = {"WEAVE_DISPATCH_WARPS": "8", "WEAVE_SCATTER_WARPS": "4", "WEAVE_REDUCE_WARPS": "4"}
    D66 = {"WEAVE_DISPATCH_ACTIVE_SMS": "66"}

    def _geo(a, b):
        return {"WEAVE_GEMM1_CONFIG": str(a), "WEAVE_GEMM2_CONFIG": str(b)}

    def _name(a, b):
        return f"h{a}" if a == b else f"h{a}x{b}"

    p = []
    if S <= 1024:
        for a, b in ((16, 16), (16, 32), (16, 64), (32, 32), (32, 64), (64, 64)):
            p.append((_name(a, b), {**_geo(a, b), **NO_AUTO}))
            p.append((_name(a, b) + "+comm", {**_geo(a, b), **COMM}))
        for a, b in ((16, 64), (32, 64)):
            p.append((_name(a, b) + "+comm+dw8", {**_geo(a, b), **DW8, **COMM}))
            p.append((_name(a, b) + "+comm+d66", {**_geo(a, b), **D66, **COMM}))
    if S >= 1024:
        p.append(("h32x64", {**_geo(32, 64), **NO_AUTO}))
        p.append(("h32x64+comm", {**_geo(32, 64), **COMM}))
        p.append(("h64", {**G64, **NO_AUTO}))
        p.append(("h64+comm", {**G64, **COMM}))
        for lag in (2, 4, 8, 12, 16, 24, 32, 48, 64):
            p.append((f"h64+comm+lag{lag}", {**G64, "WEAVE_CU_WAVE_SPLIT": f"7-{lag}", **COMM}))
        p.append(("h64+comm+r0", {**G64, "WEAVE_REDUCE_WARPS": "0", **COMM}))
        p.append(("h64+comm+d66", {**G64, **D66, **COMM}))
        p.append(("h64+comm+dw8", {**G64, **DW8, **COMM}))
        for lag in (16, 24, 32):
            p.append((f"h64+lag{lag}", {**G64, "WEAVE_CU_WAVE_SPLIT": f"7-{lag}", **NO_AUTO}))
            p.append((f"h64+comm+lag{lag}+r0", {**G64, "WEAVE_CU_WAVE_SPLIT": f"7-{lag}",
                      "WEAVE_REDUCE_WARPS": "0", **COMM}))
            p.append((f"h64+comm+lag{lag}+dw8", {**G64, "WEAVE_CU_WAVE_SPLIT": f"7-{lag}", **DW8, **COMM}))
            p.append((f"h64+comm+lag{lag}+d66", {**G64, "WEAVE_CU_WAVE_SPLIT": f"7-{lag}", **D66, **COMM}))
        for cs in (64, 256):
            p.append((f"h64+comm+lag16+cs{cs}", {**G64, "WEAVE_CU_WAVE_SPLIT": "7-16",
                      "WEAVE_COMBINE_SYNC_CHUNK": str(cs), **COMM}))
        for rp in (2048, 4096):
            p.append((f"h64+comm+lag16+rp{rp}", {**G64, "WEAVE_CU_WAVE_SPLIT": "7-16",
                      "WEAVE_REG_PULL_BYTES": str(rp), **COMM}))
        p.append(("h128", {**_geo(128, 128), **NO_AUTO}))
        if I <= 512:
            p.append(("h64+lag4", {**G64, "WEAVE_CU_WAVE_SPLIT": "7-4", **NO_AUTO}))
    return p


def hwmodel_doc_profile(hw, E, K, H, I, mma, kb, doc_path=""):
    """OpProfile carrying the deploy doc's legal variants for this shape.

    Mirrors planload.hwmodel_plan: the same legality filter and the same dims (ep and
    kernel_base included), so the swept arms are exactly the runtime candidate set.
    """
    from weave_moe.mega import costmodel as cm
    from weave_moe.mega import hwmodel as hm
    import json
    if doc_path:
        doc = json.loads(Path(doc_path).read_text(encoding="utf-8"))
    else:
        doc = hm.load_deploy_doc(hw.hw_id, mma, kernel_base=kb)
    if doc is None:
        raise SystemExit(f"[sweep] no hwmodel deploy doc for {hw.hw_id} {mma} base={kb}; "
                         "pass --hwmodel-doc")
    dims = dict(E=E, K=K, H=H, I=I, shared=0, mma_type=mma, ep=hw.ep, kernel_base=kb)
    variants = hm.filter_legal_variants(hm.variants_from_doc(doc), dims, hw.family)
    if not variants:
        raise SystemExit(f"[sweep] hwmodel doc has no legal variant for {dims}")
    return cm.OpProfile(hw.hw_id, dims, {}, variants, {})


def build_arms(prof, pool: str, S: int, I: int, kb: str):
    """(names, configs, envs, in_profile flags) deduplicated by config cache key."""
    from weave_moe.mega import costmodel as cm
    from weave_moe.mega.config import WeaveConfig
    names, cfgs, envs, inp = [], [], [], []
    seen = {}

    def add(name, cfg, env, in_profile):
        key = cfg.cache_key()
        if key in seen:
            return
        seen[key] = name
        names.append(name)
        cfgs.append(cfg)
        envs.append(env)
        inp.append(in_profile)

    if pool in ("profile", "hwmodel", "both") and prof is not None:
        for v in prof.variants:
            vcfg = WeaveConfig.from_env({**prof.base_env, **v.env})
            cta0 = {} if kb in ("v2", "v2_sgl") else cm.cta0_env_for_profile(prof, v)
            cfg = vcfg.merge(WeaveConfig.from_env(cta0, allow_extra=True)) if cta0 else vcfg
            add(v.name, cfg, {**prof.base_env, **v.env}, True)
    if pool in ("search", "both"):
        for name, env in search_pool(S, I):
            add(name, WeaveConfig.from_env(env, allow_extra=True), env, False)
    add("compiled_default", WeaveConfig(), {}, False)
    return names, cfgs, envs, inp


def worker(local_rank: int, args):
    import torch
    import torch.distributed as dist
    from weave_moe.utils.dist import init_dist
    from weave_moe.mega import costmodel as cm
    from weave_moe.mega import fingerprint as fp
    from weave_moe.mega import measured
    from weave_moe.mega import workload as wlmod
    from weave_moe.mega.config import WeaveConfig
    from weave_moe.mega.v2 import buffer_kernel_base

    rank, world, group = init_dist(local_rank, args.num_processes)
    log = print if rank == 0 else (lambda *a, **k: None)
    E, K, H, I = fp.resolve_model_preset(args.model)
    hw = fp.query_fingerprint(world)
    mma = args.mma_type
    prof = None
    if args.pool != "hwmodel":
        if args.op_profile:
            prof = cm.load_op_profile(Path(args.op_profile))
        else:
            p = cm.find_op_profile_path(hw.hw_id, E, K, H, I, 0, mma)
            if p is not None:
                prof = cm.load_op_profile(p)
        if prof is None and args.pool in ("profile", "both"):
            raise SystemExit(f"[sweep] no op profile for {args.model} {mma} on {hw.hw_id}")

    s_list = [int(x) for x in args.s_list.split(",") if x.strip()]
    routings = [x.strip() for x in args.routings.split(",") if x.strip()]
    buf_s = max([args.buffer_s] + s_list)
    wl = wlmod.MoEWorkload(group, hw, E, K, H, I, mma, (buf_s + world - 1) // world,
                           seed=args.seed, raw_on_cpu=args.raw_on_cpu)
    kb = buffer_kernel_base(wl.buffer)
    log(f"[sweep] buffer+weights resident={torch.cuda.memory_allocated() / 2**30:.2f} GiB "
        f"peak={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB "
        f"max_tok/rank={wl.max_tokens}")
    if args.pool == "hwmodel":
        prof = hwmodel_doc_profile(hw, E, K, H, I, mma, kb, args.hwmodel_doc)
        log(f"[sweep] hwmodel pool: {len(prof.variants)} legal variants, base={kb}")
    timer = wlmod.Timer(wl, "graph" if hw.family == "blackwell" else "eager",
                        iters=args.iters, rounds=args.rounds)

    judge_route = None
    if any(r == "judge" or r.startswith("judge@") for r in routings):
        jr = Path(args.judge_route)
        if not jr.is_file():
            raise SystemExit(f"[sweep] judge routing needs an existing --judge-route (missing {jr})")
        judge_route = torch.load(jr, map_location="cpu", weights_only=False)
        if int(judge_route["topk_idx"].shape[1]) != K:
            raise SystemExit(f"[sweep] judge route K={judge_route['topk_idx'].shape[1]} != model K={K}")
        log(f"[sweep] judge route {jr.name}: {tuple(judge_route['topk_idx'].shape)}")

    trace = None
    if "sharegpt" in routings and hw.family == "hopper":
        if not args.sharegpt_trace:
            raise SystemExit("[sweep] hopper sharegpt needs --sharegpt-trace")
        rt_all = torch.load(args.sharegpt_trace, map_location="cpu", weights_only=False)
        trace = rt_all[args.model]

    paper_sha = {}
    paper_name = PAPER_NAME.get(args.model, args.model)
    if "paper" in routings:
        if not args.route_dir:
            raise SystemExit("[sweep] paper routing needs --route-dir")
        if args.route_json:
            for c in json.loads(Path(args.route_json).read_text(encoding="utf-8"))["cells_route"]:
                paper_sha[(c["model"], int(c["S"]))] = c["route_sha256"]

    out = dict(schema="weave_measured_sweep/v1", hw_id=hw.hw_id, model=args.model,
               dims=dict(E=E, K=K, H=H, I=I), mma_type=mma, kernel_base=kb, world=world,
               timing=("cuda_graph_replay_l2_flush" if timer.mode == "graph"
                       else "aligned_eager_launch_2Mcycle_headstart")
                      + ", palindromic multi-arm windows, slowest rank per window (MAX), median of rounds",
               rounds=args.rounds, seed=args.seed, pool=args.pool, cells=[])
    done = set()
    outp = Path(args.out) if args.out else None
    if args.resume and outp is not None and outp.is_file():
        try:
            prev = json.loads(outp.read_text(encoding="utf-8"))
            out["cells"] = [c for c in prev.get("cells", []) if "us" in c or "skipped" in c]
            done = {(c["S"], c["rt"]) for c in out["cells"]}
            log(f"[sweep] resume: {len(done)} cells already measured")
        except Exception as exc:
            log(f"[sweep] resume ignored ({exc})")

    def dump():
        if outp is not None and rank == 0:
            outp.write_text(json.dumps(out, indent=1), encoding="utf-8")

    def prepare(S, rt, cell):
        """Set this cell's inputs; return False if the cell is skipped (no route)."""
        if rt == "paper":
            exp = paper_sha.get((paper_name, S))
            ti, tw = load_paper_route(args.route_dir, paper_name, S, exp, args.seed)
            wl.set_inputs(S, rt, topk=ti, weights=tw)
            cell["rt_src"] = "paper real route prefix (route_sha256 verified)"
            cell["route_sha256"] = exp
            cell["route_sha256_computed"] = route_sha_i64(ti)
        elif rt == "sharegpt":
            if hw.family == "hopper":
                ti = trace["topk_idx"][:S].to(torch.int64).contiguous()
                tw = trace["topk_weights"][:S].to(torch.float32).contiguous()
                cell["rt_src"] = "public ShareGPT token-level trace prefix"
            else:
                sys.path.insert(0, str(REPO / "tests"))
                from bench_b300_v2_upstream import sharegpt_routing, sharegpt_expert_counts
                alias = SHAREGPT_ALIAS.get(args.model, args.model)
                if sharegpt_expert_counts(alias, S, E) is None:
                    cell["skipped"] = f"no public ShareGPT counts for {alias} at S={S}"
                    return False
                ti, tw = sharegpt_routing(alias, S, E, K, args.seed)
                cell["rt_src"] = "public ShareGPT per-expert counts, resampled token order"
            wl.set_inputs(S, rt, topk=ti, weights=tw)
        elif rt == "judge" or rt.startswith("judge@"):
            # judge@<offset> is a second, disjoint token group of the same trace: the paper
            # protocol selects a plan on one group and reports on another.
            off = int(rt.split("@", 1)[1]) if "@" in rt else 0
            ti = judge_route["topk_idx"][off:off + S].to(torch.int64).contiguous()
            tw = judge_route["topk_weights"][off:off + S].to(torch.float32).contiguous()
            if ti.shape[0] != S:
                cell["skipped"] = f"judge route has {judge_route['topk_idx'].shape[0]} rows < {off + S}"
                return False
            wl.set_inputs(S, rt, topk=ti, weights=tw)
            cell["rt_src"] = (f"judge route {Path(args.judge_route).name} [{off}:{off + S}], "
                              f"dst recomputed for EP{world} by the global-table slicing")
            cell["route_sha256_computed"] = route_sha_i64(ti)
        else:
            # <kind>#<seed> draws an independent routing of the same distribution.
            kind, _, sd = rt.partition("#")
            if sd:
                ti, tw = wlmod.make_routing(kind, S, E, K, world, int(sd))
                wl.set_inputs(S, rt, topk=ti, weights=tw)
                cell["rt_src"] = f"synthetic make_routing({kind}, seed={sd})"
            else:
                wl.set_inputs(S, rt)
                cell["rt_src"] = "synthetic make_routing"
        return True

    # Precompile pass: warm the JIT cache for every arm at every S WITHOUT timing.
    # Run under gpu_share but NOT under the whole-machine bench lock (compile is not
    # timing); the separate timing pass then measures with a warm cache.
    if args.precompile_only:
        for S in s_list:
            for rt in routings:
                cell = dict(S=S, rt=rt)
                try:
                    if not prepare(S, rt, cell):
                        log(f"[precompile] SKIP {args.model} S={S} {rt}")
                        continue
                    names, cfgs, envs, inp = build_arms(prof, args.pool, S, I, kb)
                    for n, c in zip(names, cfgs):
                        try:
                            wl.y.zero_(); wl.launch(config=c); torch.cuda.synchronize()
                        except Exception as e:
                            log(f"[precompile] {args.model} {n} S={S}: {str(e)[:100]}")
                    wlmod._all_reduce_scalar(1.0, "min", group)
                    log(f"[precompile] {args.model} S={S} {rt}: {len(names)} arms compiled")
                except Exception as e:
                    log(f"[precompile] {args.model} S={S} {rt} fail: {str(e)[:120]}")
        log(f"[precompile] {args.model} DONE")
        dist.barrier(group=group); del wl; dist.destroy_process_group()
        return

    gated = False
    for S in s_list:
        for rt in routings:
            if (S, rt) in done:
                continue
            t0 = time.time()
            cell = dict(S=S, rt=rt)
            try:
                if not prepare(S, rt, cell):
                    log(f"[sweep] SKIP {args.model} S={S} {rt}: {cell.get('skipped')}")
                    out["cells"].append(cell)
                    dump()
                    continue
                timer.drop()
                names, cfgs, envs, inp = build_arms(prof, args.pool, S, I, kb)
                cell["tokens_per_rank"] = wl.tokens

                # Per-cell legality + accuracy filter: drop arms the kernel heuristic
                # rejects (e.g. comb_sync_chunk=256 is not a legal value) or that fail
                # cos, so one bad combo cannot kill the whole cell.  Legality is a
                # deterministic host-side check, identical on every rank, so the
                # collective sequence stays rank-consistent.
                rows_ref = torch.arange(min(64, wl.tokens), device="cuda")
                ref = wl.reference_rows(rows_ref)
                keep, dropped = [], []
                for n, c, e, ip in zip(names, cfgs, envs, inp):
                    try:
                        wl.y.zero_()
                        wl.launch(config=c)
                        torch.cuda.synchronize()
                        cos = wlmod._cos(wl.y[:rows_ref.numel()], ref)
                        fin = bool(torch.isfinite(wl.y).all())
                        ok = 1.0 if (fin and cos > args.cos_gate) else 0.0
                        if wlmod._all_reduce_scalar(ok, "min", group) >= 1.0:
                            keep.append((n, c, e, ip))
                        else:
                            dropped.append([n, "cos", round(cos, 5)])
                    except Exception as ex:
                        dropped.append([n, str(ex)[:70]])
                        wlmod._all_reduce_scalar(0.0, "min", group)
                names = [x[0] for x in keep]; cfgs = [x[1] for x in keep]
                envs = [x[2] for x in keep]; inp = [x[3] for x in keep]
                cell["dropped_arms"] = dropped
                if not cfgs:
                    raise RuntimeError("no legal arm survived the gate")
                if not gated:
                    gated = True
                    log(f"[sweep] {args.model} S={S} gate: {len(names)} legal arms, {len(dropped)} dropped")

                topk_l = wl.topk_global.tolist()
                vec = vec_from_topk_global(topk_l, E, world)
                f = measured.routing_summary(vec, E, world)
                times = timer.measure_set(cfgs)
                cell["f"] = [round(x, 6) for x in f]
                # Full all-reduced vector: the offline hardware-model fit rebuilds exact
                # per-rank features (k_tiles / experts / hot_rows) from it, which the
                # 7-number summary cannot reproduce.
                cell["vec"] = [int(x) for x in vec]
                cell["us"] = {n: round(t, 3) for n, t in zip(names, times)}
                cell["arms"] = [dict(n=n, env=e, in_profile=p)
                                for n, e, p in zip(names, envs, inp)]
                cell["wall_s"] = round(time.time() - t0, 1)
                best = min(cell["us"], key=cell["us"].get)
                log(f"[sweep] {args.model} S={S:6d} {rt:10s} arms={len(names)} "
                    f"best={best}({cell['us'][best]:.1f}us) wall={cell['wall_s']}s")
            except Exception as exc:
                cell["error"] = f"{type(exc).__name__}: {exc}"
                log(f"[sweep] ERROR {args.model} S={S} {rt}: {cell['error']}")
            out["cells"].append(cell)
            dump()
    dump()
    dist.barrier(group=group)
    del wl
    dist.destroy_process_group()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--num-processes", type=int, default=4)
    ap.add_argument("--mma-type", default="fp8xfp4")
    ap.add_argument("--s-list", default="16,128,1024,2048,4096,8192,16384")
    ap.add_argument("--routings", default="uniform,zipf:0.7,zipf:1.0,zipf:1.5,zipf:2.0")
    ap.add_argument("--sharegpt-trace", default="")
    ap.add_argument("--route-dir", default="", help="dir with paper <model>_S16384.pt or <model>.bin+meta.json")
    ap.add_argument("--route-json", default="", help="cells_route.json for route_sha256 verification")
    ap.add_argument("--op-profile", default="")
    ap.add_argument("--pool", choices=("profile", "hwmodel", "search", "both"), default="profile")
    ap.add_argument("--hwmodel-doc", default="", help="explicit deploy doc for --pool hwmodel")
    ap.add_argument("--judge-route", default="",
                    help="explicit route file path for --routings judge")
    ap.add_argument("--buffer-s", type=int, default=16384)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=0, help="0 = auto from the first arm's time")
    ap.add_argument("--raw-on-cpu", action="store_true",
                    help="keep the FP32-reference operands in host memory (wide expert tables "
                         "on a shared card); the timed launches are unchanged")
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--cos-gate", type=float, default=0.99)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--precompile-only", action="store_true",
                    help="warm JIT cache for all arms (no timing); run WITHOUT bench lock")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=args.num_processes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
