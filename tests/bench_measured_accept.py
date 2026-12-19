#!/usr/bin/env python3
"""Acceptance on the paper-route cells, ONE timing method for every arm.

Per cell the arms are timed together with the shipped calibration timer
(``workload.Timer`` protocol via MultiArmTimer: CUDA-graph replay + L2 flush on
Blackwell, aligned eager launch behind a 2M-cycle head start on Hopper; palindromic
windows, slowest rank per window, median of rounds) -- the SAME method that built the
measured table, so the table's ranking and the acceptance oracle agree.

  entry_measured  the combo the measured-table selector picks, PINNED and then timed
                  as an explicit config (selection overhead is not kernel time; this
                  mirrors the supervisor's pin-then-measure A/B method).
  entry_default   the combo integration's formula cost-model picks, pinned likewise.
  official        upstream DeepGEMM (09e7d8e) callable arm, same operands.
  pool            every candidate combo (op-profile variants and/or h20 search pool)
                  + compiled_default; the fastest is the oracle upper bound.

The pick is obtained by warming the live entry (selector ON) until its routing sample
is consumed, reading ``buffer.last_selection.config``, then timing that config explicitly.

Correctness: every arm vs an FP32 SwiGLU reference from DEQUANTIZED operands.

    python tests/bench_measured_accept.py --models qwen3.8-2.4t --num-processes 4 \
        --mma-type fp8xfp4 --s-list 16,128,1024,8192,16384 --routings paper \
        --route-dir <routes> --route-json cells_route.json --pool profile \
        --official-root <deepgemm 09e7d8e> --arm cm --out a.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def _reference_dq(wl, rows, x_dq):
    import torch
    import torch.distributed as dist
    from weave_moe.mega.workload import _dequant_fp4
    rows = rows.cuda()
    n = rows.numel()
    xr = x_dq[rows]
    ti, tw = wl.topk_local[rows], wl.w_local[rows]
    xs = [torch.empty_like(xr) for _ in range(wl.world)]
    tis = [torch.empty_like(ti) for _ in range(wl.world)]
    tws = [torch.empty_like(tw) for _ in range(wl.world)]
    dist.all_gather(xs, xr.contiguous(), group=wl.group)
    dist.all_gather(tis, ti.contiguous(), group=wl.group)
    dist.all_gather(tws, tw.contiguous(), group=wl.group)
    X, TI, TW = torch.cat(xs), torch.cat(tis), torch.cat(tws)
    out = torch.zeros((X.shape[0], wl.H), dtype=torch.float32, device="cuda")
    e0 = wl.rank * wl.epr
    I, H = wl.I, wl.H
    for le in range(wl.epr):
        t, k = torch.where(TI == e0 + le)
        if t.numel() == 0:
            continue
        w1 = _dequant_fp4(wl.l1_raw[0][le], wl.l1_raw[1][le])
        w2 = _dequant_fp4(wl.l2_raw[0][le], wl.l2_raw[1][le])
        h = X[t] @ w1.t()
        gate = h[:, :I].clamp(max=wl.clamp)
        up = h[:, I:].clamp(min=-wl.clamp, max=wl.clamp)
        a = torch.nn.functional.silu(gate) * up * TW[t, k].unsqueeze(1)
        out.index_add_(0, t, a @ w2.t())
    dist.all_reduce(out, group=wl.group)
    return out[wl.rank * n:(wl.rank + 1) * n]


def worker(local_rank: int, args):
    import torch
    import torch.distributed as dist
    from weave_moe.utils.dist import init_dist
    from weave_moe.mega import costmodel as cm
    from weave_moe.mega import fingerprint as fp
    from weave_moe.mega import workload as wlmod
    from weave_moe.mega import measured
    from weave_moe.mega.config import WeaveConfig, COMPILED_DEFAULT_CONFIG
    try:
        from weave_moe.mega.v2 import buffer_kernel_base
    except Exception:
        def buffer_kernel_base(buf):
            return getattr(buf, "kernel_base", "v1")
    from weave_moe.utils import per_token_cast_to_fp8
    from weave_moe.utils.math import cast_back_from_fp8

    rank, world, group = init_dist(local_rank, args.num_processes)
    log = print if rank == 0 else (lambda *a, **k: None)
    barrier = lambda: dist.barrier(group)
    hw = fp.query_fingerprint(world)
    mma = args.mma_type
    s_list = [int(x) for x in args.s_list.split(",") if x.strip()]
    routings = [x.strip() for x in args.routings.split(",") if x.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    sys.path.insert(0, str(REPO / "tests"))
    from bench_measured_sweep import (build_arms, load_paper_route,  # noqa: E402
                                      route_sha_i64, PAPER_NAME)
    from bench_b300_v2_upstream import MultiArmTimer, CallableArm  # noqa: E402

    selector_mod = None
    try:
        from weave_moe.mega import selector as selector_mod
    except Exception:
        selector_mod = None

    dg_up = None
    if args.official_root:
        sys.path.insert(0, args.official_root)
        import importlib
        dg_up = importlib.import_module("deep_gemm")
        log(f"[accept] official {dg_up.__file__} version={getattr(dg_up,'__version__','?')}")

    mode = "graph" if hw.family == "blackwell" else "eager"
    out = dict(schema="weave_measured_accept/v3", arm=args.arm, hw_id=hw.hw_id,
               mma_type=mma, world=world, rounds=args.rounds, official=bool(dg_up),
               timing=("cuda_graph_replay_l2_flush" if mode == "graph"
                       else "aligned_eager_launch_2Mcycle_headstart")
                      + ", palindromic multi-arm windows, slowest rank (MAX), median of rounds; "
                        "entry arms are the selector's pinned pick timed as explicit config",
               seed=args.seed, cells=[])
    outp = Path(args.out) if args.out else None
    done = set()
    if args.resume and outp is not None and outp.is_file():
        try:
            prev = json.loads(outp.read_text(encoding="utf-8"))
            out["cells"] = [c for c in prev.get("cells", []) if "arms" in c]
            done = {(c["model"], c["S"], c["rt"]) for c in out["cells"]}
            log(f"[accept] resume: {len(done)} cells done")
        except Exception as exc:
            log(f"[accept] resume ignored ({exc})")

    def dump():
        if outp is not None and rank == 0:
            outp.write_text(json.dumps(out, indent=1), encoding="utf-8")

    paper_sha = {}
    if "paper" in routings:
        if not args.route_dir:
            raise SystemExit("[accept] paper routing needs --route-dir")
        if args.route_json:
            for c in json.loads(Path(args.route_json).read_text(encoding="utf-8"))["cells_route"]:
                paper_sha[(c["model"], int(c["S"]))] = c["route_sha256"]

    def get_pick(enable_measured):
        """Warm the live entry with the table on/off; return (config, variant, source)."""
        measured.set_enabled(enable_measured)
        if selector_mod is not None and hasattr(selector_mod, "get_runtime_selector"):
            selector_mod.get_runtime_selector().clear()
        for _ in range(args.warmup):
            wl.launch(use_weave_entry=True)
        torch.cuda.synchronize()
        sel = getattr(wl.buffer, "last_selection", None)
        cfg = getattr(sel, "config", None) or COMPILED_DEFAULT_CONFIG
        return cfg, getattr(sel, "variant", None), getattr(sel, "source", None)

    for model in models:
        E, K, H, I = fp.resolve_model_preset(model)
        prof = None
        p = cm.find_op_profile_path(hw.hw_id, E, K, H, I, 0, mma)
        if p is not None:
            prof = cm.load_op_profile(p)
        buf_s = max([args.buffer_s] + s_list)
        wl = wlmod.MoEWorkload(group, hw, E, K, H, I, mma, (buf_s + world - 1) // world,
                               seed=args.seed)
        kb = buffer_kernel_base(wl.buffer)
        epr = E // world
        timer = MultiArmTimer(wl, mode, rounds=args.rounds)

        up_buf = up_l1 = up_l2 = y_up = None
        call_official = None
        if dg_up is not None and mma == "fp8xfp4":
            up_buf = dg_up.get_symm_buffer_for_mega_moe_inference(
                group, E, wl.max_tokens, K, H, I, num_shared_experts=0, mma_type="fp8xfp4")
            l1_q, l1_sf = wl.l1_raw
            l2_q, l2_sf = wl.l2_raw
            t1 = dg_up.transform_sf_into_required_layout(l1_sf.clone(), 2 * I, H, (1, 32), epr)
            t2 = dg_up.transform_sf_into_required_layout(l2_sf.clone(), H, I, (1, 32), epr)
            up_l1, up_l2 = dg_up.transform_weights_for_mega_moe_inference((l1_q, t1), (l2_q, t2))
            y_up = torch.empty((wl.max_tokens, H), dtype=torch.bfloat16, device="cuda")

            def call_official():
                dg_up.fp8_fp4_mega_moe_inference(
                    y=y_up[:wl.tokens], l1_weights=up_l1, l2_weights=up_l2, sym_buffer=up_buf,
                    activation_clamp=wl.clamp, fast_math=True)
        elif dg_up is not None and mma == "fp8xfp8":
            up_buf = dg_up.get_symm_buffer_for_sm90_mega_moe(group, E, wl.max_tokens, K, H, I)
            up_l1, up_l2 = dg_up.transform_weights_for_mega_moe_sm90(wl.l1_raw, wl.l2_raw)
            y_up = torch.empty((wl.max_tokens, H), dtype=torch.bfloat16, device="cuda")

            def call_official():
                dg_up.fp8_mega_moe(
                    y_up[:wl.tokens], up_l1, up_l2, up_buf, recipe=(128, 128, 128),
                    activation="swiglu", activation_clamp=wl.clamp, fast_math=True)

        try:
            for S in s_list:
                for rt in routings:
                    if (model, S, rt) in done:
                        continue
                    t0 = time.time()
                    cell = dict(model=model, S=S, rt=rt, arm=args.arm)
                    try:
                        if rt == "paper":
                            pn = PAPER_NAME.get(model, model)
                            exp = paper_sha.get((pn, S))
                            ti, tw = load_paper_route(args.route_dir, pn, S, exp, args.seed)
                            wl.set_inputs(S, rt, topk=ti, weights=tw)
                            cell["route_sha256"] = exp
                            cell["route_sha256_computed"] = route_sha_i64(ti)
                        else:
                            wl.set_inputs(S, rt)
                        tokens = wl.tokens
                        if up_buf is not None:
                            if mma == "fp8xfp4":
                                xq, xsf = per_token_cast_to_fp8(wl.x_bf16, use_ue8m0=True, gran_k=32,
                                                                use_packed_ue8m0=True)
                                up_buf.x[:tokens].copy_(xq)
                                up_buf.x_sf[:tokens].copy_(xsf)
                            else:
                                up_buf.x[:tokens].copy_(wl.buffer.x[:tokens])
                                up_buf.x_sf[:tokens].copy_(wl.buffer.x_sf[:tokens])
                            up_buf.topk_idx[:tokens].copy_(wl.topk_local.to(up_buf.topk_idx.dtype))
                            up_buf.topk_weights[:tokens].copy_(wl.w_local.to(up_buf.topk_weights.dtype))

                        # candidate pool (legality-filtered)
                        names, cfgs, envs, inp = build_arms(prof, args.pool, S, I, kb)
                        keep = []
                        for n, c, e, ip in zip(names, cfgs, envs, inp):
                            try:
                                wl.y.zero_(); wl.launch(config=c); torch.cuda.synchronize()
                                keep.append((n, c, e, ip))
                            except Exception:
                                pass
                        names = [x[0] for x in keep]; cfgs = [x[1] for x in keep]
                        envs = [x[2] for x in keep]; inp = [x[3] for x in keep]

                        # pinned picks (selector ON / OFF), timed as explicit configs
                        m_cfg, m_var, m_src = get_pick(True)
                        d_cfg, d_var, d_src = get_pick(False)
                        measured.set_enabled(True)
                        cell["entry_variant"] = m_var
                        cell["entry_source"] = m_src
                        cell["default_variant"] = d_var
                        cell["default_source"] = d_src

                        arm_names = ["entry_measured", "entry_default"] + (["official"] if call_official else []) + names
                        arm_objs = [m_cfg, d_cfg] + ([CallableArm("official", call_official)] if call_official else []) + cfgs
                        timer.drop()
                        times = timer.measure_set(arm_objs)
                        cell["arms"] = {}
                        for n, t in zip(arm_names, times):
                            cell["arms"][n] = dict(us=round(t, 3))
                        for n, e, ip in zip(names, envs, inp):
                            cell["arms"][n]["env"] = e
                            cell["arms"][n]["in_profile"] = ip
                        if names:
                            pool_us = {n: cell["arms"][n]["us"] for n in names}
                            best = min(pool_us, key=pool_us.get)
                            cell["oracle"] = dict(arm=best, us=pool_us[best])
                            cell["entry_over_oracle"] = round(cell["arms"]["entry_measured"]["us"] / pool_us[best], 5)
                            cell["default_over_oracle"] = round(cell["arms"]["entry_default"]["us"] / pool_us[best], 5)
                        if call_official:
                            ou = cell["arms"]["official"]["us"]
                            cell["entry_over_official"] = round(cell["arms"]["entry_measured"]["us"] / ou, 5)
                            cell["default_over_official"] = round(cell["arms"]["entry_default"]["us"] / ou, 5)
                            if names:
                                cell["oracle_over_official"] = round(cell["oracle"]["us"] / ou, 5)

                        # correctness vs FP32 dequantized reference
                        n_ref = min(args.ref_rows, tokens)
                        rows = torch.linspace(0, tokens - 1, n_ref).long()
                        if mma == "fp8xfp4":
                            xq, xsf = per_token_cast_to_fp8(wl.x_bf16, use_ue8m0=True, gran_k=32,
                                                            use_packed_ue8m0=True)
                            x_dq = cast_back_from_fp8(xq, xsf, gran_k=32, use_packed_ue8m0=True).float()
                            ref = _reference_dq(wl, rows, x_dq)
                        else:
                            ref = wl.reference_rows(rows)
                        rows_c = rows.cuda()
                        for n, obj in zip(arm_names, arm_objs):
                            if isinstance(obj, CallableArm):
                                y_up.zero_(); obj(); torch.cuda.synchronize(); y = y_up[rows_c]
                            else:
                                wl.y.zero_(); wl.launch(config=obj); torch.cuda.synchronize(); y = wl.y[rows_c]
                            cos = wlmod._cos(y.float(), ref)
                            ct = torch.tensor([cos], device="cuda", dtype=torch.float64)
                            dist.all_reduce(ct, op=dist.ReduceOp.MIN, group=group)
                            cell["arms"][n]["cos"] = round(float(ct.item()), 6)
                        cell["min_cos"] = min(cell["arms"][n]["cos"] for n in arm_names)
                        cell["wall_s"] = round(time.time() - t0, 1)
                        log(f"[accept:{args.arm}] {model} S={S:6d} "
                            f"meas={cell['arms']['entry_measured']['us']:.1f}({m_var}) "
                            f"def={cell['arms']['entry_default']['us']:.1f}({d_var}) "
                            + (f"off={cell['arms']['official']['us']:.1f} " if call_official else "")
                            + (f"oracle={cell['oracle']['arm']}({cell['oracle']['us']:.1f}) " if names else "")
                            + (f"m/off={cell.get('entry_over_official')} " if call_official else "")
                            + f"cos={cell['min_cos']:.6f} wall={cell['wall_s']}s")
                    except Exception as exc:
                        cell["error"] = f"{type(exc).__name__}: {exc}"
                        log(f"[accept:{args.arm}] ERROR {model} S={S} {rt}: {cell['error']}")
                    out["cells"].append(cell)
                    dump()
                    barrier()
        finally:
            del wl
            torch.cuda.empty_cache()
    good = [c for c in out["cells"] if "arms" in c and "entry_over_oracle" in c]
    out["summary"] = dict(
        cells=len(out["cells"]), measured=len(good),
        geomean_entry_over_oracle=_geomean([c["entry_over_oracle"] for c in good]),
        geomean_entry_over_official=_geomean([c.get("entry_over_official") for c in good]),
        n_over_101=sum(1 for c in good if c["entry_over_oracle"] > 1.01),
        n_over_102=sum(1 for c in good if c["entry_over_oracle"] > 1.02),
        n_slower_official=sum(1 for c in good if (c.get("entry_over_official") or 0) > 1.0),
        min_cos=min((c.get("min_cos", 1.0) for c in good), default=None),
    )
    log(f"[accept:{args.arm}] SUMMARY {json.dumps(out['summary'])}")
    dump()
    dist.barrier(group=group)
    dist.destroy_process_group()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True)
    ap.add_argument("--num-processes", type=int, default=4)
    ap.add_argument("--mma-type", default="fp8xfp4")
    ap.add_argument("--s-list", default="16,128,1024,8192,16384")
    ap.add_argument("--routings", default="paper")
    ap.add_argument("--route-dir", default="")
    ap.add_argument("--route-json", default="")
    ap.add_argument("--official-root", default="")
    ap.add_argument("--pool", choices=("profile", "search", "both", "none"), default="profile")
    ap.add_argument("--buffer-s", type=int, default=16384)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=24)
    ap.add_argument("--ref-rows", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--arm", default="cm")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=args.num_processes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
