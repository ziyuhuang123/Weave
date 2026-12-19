#!/usr/bin/env python3
"""fp8xfp4 v2 acceptance against the real upstream DeepGEMM ``09e7d8e``.

Three arms share one set of operands and one set of GPUs, timed in palindromic
alternating windows with CUDA-graph replay, an L2 flush per iteration and the
slowest rank per window (the same protocol as ``costmodel_calibrate``):

  ``upstream``          upstream ``09e7d8e`` itself, imported as ``deep_gemm``
                        from its own tree (first on ``sys.path``)
  ``compiled_default``  weave v2 with an empty ``WeaveConfig``
  ``costmodel``         weave v2 with the variant the L1 profile picks for this step

Routing families are kept disjoint from calibration (held-out routing rule):
  ``zipf:<a>``  synthetic holdout, never a calibration point
  ``sharegpt``  rebuilt from the shipped public per-expert ShareGPT counts
                (``data/routing/ep8_eplb/datasets/sharegpt``); the capture tensors
                themselves are not part of the repository, so the marginal expert
                histogram is reproduced exactly and the token order is resampled.

    python tests/bench_b300_v2_upstream.py --model qwen3.5-35b-a3b --num-processes 4 \
        --upstream-root /path/to/upstream/tree/containing/deep_gemm \
        --op-profile weave_moe/mega/profiles/op__...json \
        --s-list 2048,6144,12288 --routings zipf:0.7,zipf:1.2,zipf:2.0 --out r.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
# The venv may carry an older installed weave_moe; always measure this tree.
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
SHAREGPT_COUNTS = REPO / "data/routing/ep8_eplb/datasets/sharegpt/routing_per_expert_counts.csv"

# Model preset -> the label used by the public ShareGPT per-expert counts table.
SHAREGPT_LABEL = {
    "minimax_m3": "minimax_m3",
    "qwen38max": "qwen38max",
    "deepseek-v4-flash": "DeepSeek-V4-Flash",
    "qwen3.5-35b-a3b": "Qwen3.5-35B-A3B",
    "qwen3.5-122b-a10b": "Qwen3.5-122B-A10B",
    "qwen3.5-397b-a17b": "Qwen3.5-397B-A17B",
}


def geomean(xs):
    xs = [x for x in xs if x and x > 0]
    if not xs:
        return None
    import math
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def sharegpt_expert_counts(model: str, s_global: int, num_experts: int) -> Optional[List[int]]:
    """Per-expert routed-token counts of the public ShareGPT capture at this length."""
    label = SHAREGPT_LABEL.get(model)
    if label is None or not SHAREGPT_COUNTS.is_file():
        return None
    counts = [0] * num_experts
    seen = 0
    with open(SHAREGPT_COUNTS, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["model"] != label or int(row["seqlen"]) != s_global:
                continue
            e = int(row["expert_id"])
            if 0 <= e < num_experts:
                counts[e] += int(row["tokens_routed"])
                seen += 1
    return counts if seen else None


def sharegpt_routing(model: str, s_global: int, num_experts: int, num_topk: int, seed: int):
    """Resample a (S, K) top-k table whose expert marginals equal the ShareGPT counts.

    Configuration model: expand the counts into a slot pool, shuffle, deal K per row,
    then repair duplicate experts within a row by degree-preserving swaps so the
    marginals stay exact.
    """
    import torch
    counts = sharegpt_expert_counts(model, s_global, num_experts)
    if counts is None:
        raise SystemExit(f"[b300-v2] no public ShareGPT counts for {model} at S={s_global}")
    if sum(counts) != s_global * num_topk:
        raise SystemExit(f"[b300-v2] ShareGPT counts sum {sum(counts)} != S*K {s_global * num_topk}")
    # init_dist sets the default device to cuda; the routing table is built on CPU
    # exactly like workload.make_routing, so pin the device explicitly.
    with torch.device("cpu"):
        return _sharegpt_routing_cpu(model, s_global, num_experts, num_topk, seed, counts)


def _sharegpt_routing_cpu(model, s_global, num_experts, num_topk, seed, counts):
    import torch
    g = torch.Generator().manual_seed(seed * 7919 + s_global)
    pool = torch.repeat_interleave(torch.arange(num_experts, dtype=torch.int64),
                                   torch.tensor(counts, dtype=torch.int64))
    pool = pool[torch.randperm(pool.numel(), generator=g)]
    idx = pool.view(s_global, num_topk).clone()

    def dup_rows(t):
        srt, _ = torch.sort(t, dim=1)
        return (srt[:, 1:] == srt[:, :-1]).any(dim=1).nonzero().flatten().tolist()

    for _ in range(64):
        bad = dup_rows(idx)
        if not bad:
            break
        for r in bad:
            for k in range(num_topk):
                row = idx[r]
                if (row == row[k]).sum().item() < 2:
                    continue
                for _try in range(256):
                    r2 = int(torch.randint(0, s_global, (1,), generator=g).item())
                    k2 = int(torch.randint(0, num_topk, (1,), generator=g).item())
                    if r2 == r:
                        continue
                    a, b = idx[r, k].item(), idx[r2, k2].item()
                    if a == b:
                        continue
                    idx[r, k], idx[r2, k2] = b, a
                    if (idx[r] == idx[r, k]).sum().item() < 2 and (idx[r2] == idx[r2, k2]).sum().item() < 2:
                        break
                    idx[r, k], idx[r2, k2] = a, b
    if dup_rows(idx):
        raise SystemExit(f"[b300-v2] could not de-duplicate the ShareGPT resample for {model} S={s_global}")
    w = torch.softmax(torch.randn((s_global, num_topk), generator=g), dim=-1).float()
    return idx.contiguous(), w.contiguous()


def variant_config(prof, variant):
    """Build the launch config exactly as ``RuntimeSelector`` does.

    The CTA0 JIT entries are not injectable public knobs, so they must be merged in
    via ``allow_extra=True`` rather than passed through ``from_env`` with the rest.
    """
    from weave_moe.mega import costmodel as cm
    from weave_moe.mega.config import WeaveConfig
    vcfg = WeaveConfig.from_env({**prof.base_env, **variant.env})
    cta0 = cm.cta0_env_for_profile(prof, variant)
    return vcfg.merge(WeaveConfig.from_env(cta0, allow_extra=True)) if cta0 else vcfg


class CallableArm:
    """A timed arm that is a plain callable (the upstream reference) rather than a config."""

    def __init__(self, name: str, fn):
        self.name = name
        self.fn = fn

    def __call__(self):
        self.fn()


class MultiArmTimer:
    """``workload.Timer`` protocol extended to callable arms.

    Wraps the shipped Timer so the weave arms keep the exact calibration timing path
    (graph capture, L2 flush, palindromic windows, slowest-rank reduction) and adds the
    upstream callable as one more arm in the same windows.
    """

    def __init__(self, wl, mode: str, rounds: int, iters: int = 0):
        import torch
        from weave_moe.mega.workload import Timer
        self.wl = wl
        self.mode = mode
        self.rounds = rounds
        self.iters = iters
        self._base = Timer(wl, mode, iters=iters, rounds=rounds)
        self.graphs: Dict[str, Any] = {}
        self.flush = self._base.flush
        self.torch = torch

    def drop(self):
        self.graphs.clear()
        self._base.drop()

    def _is_callable(self, arm):
        return isinstance(arm, CallableArm)

    def _launch(self, arm):
        if self._is_callable(arm):
            arm()
        else:
            self.wl.launch(config=arm)

    def _key(self, arm):
        return arm.name if self._is_callable(arm) else arm.cache_key()

    def _graph(self, arm):
        torch = self.torch
        key = self._key(arm)
        g = self.graphs.get(key)
        if g is not None:
            return g
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._launch(arm)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._launch(arm)
        torch.cuda.synchronize()
        self.graphs[key] = g
        return g

    def _slot(self, arm, iters: int) -> float:
        torch = self.torch
        if self.mode == "graph":
            g = self._graph(arm)
            ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(iters)]
            for i in range(iters):
                self.flush.zero_()
                ev[i][0].record()
                g.replay()
                ev[i][1].record()
            torch.cuda.synchronize()
            return statistics.median(a.elapsed_time(b) * 1e3 for a, b in ev)
        import torch.distributed as dist
        from weave_moe.mega.workload import EAGER_HEAD_START_CYCLES
        vals = []
        for _ in range(iters):
            st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            dist.barrier(group=self.wl.group)
            torch.cuda._sleep(EAGER_HEAD_START_CYCLES)
            dist.all_reduce(self._base.sync_tok, group=self.wl.group)
            st.record()
            self._launch(arm)
            en.record()
            en.synchronize()
            vals.append(st.elapsed_time(en) * 1e3)
        return statistics.median(vals)

    def _iters_for(self, arm) -> int:
        if self.iters:
            return self.iters
        t = self._slot(arm, 1)
        from weave_moe.mega.workload import _all_reduce_scalar
        t = _all_reduce_scalar(t, "max", self.wl.group)
        if self.mode == "graph":
            return int(min(20, max(3, 15000.0 / max(t, 1.0))))
        return int(min(5, max(2, 8000.0 / max(t, 1.0))))

    def measure_set(self, arms: List[Any], rounds: Optional[int] = None) -> List[float]:
        torch = self.torch
        import torch.distributed as dist
        rounds = rounds or self.rounds
        iters = self._iters_for(arms[0])
        slots = []
        for _ in range(rounds):
            for order in (list(range(len(arms))), list(reversed(range(len(arms))))):
                for i in order:
                    slots.append((i, self._slot(arms[i], iters)))
        t = torch.tensor([v for _, v in slots], dtype=torch.float64, device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.wl.group)
        vals = t.tolist()
        return [statistics.median(v for (j, _), v in zip(slots, vals) if j == i)
                for i in range(len(arms))]


def worker(local_rank: int, args):
    import faulthandler
    faulthandler.enable()
    import torch
    import torch.distributed as dist
    from weave_moe.utils.dist import init_dist
    from weave_moe.mega import config as cfgmod
    from weave_moe.mega import costmodel as cm
    from weave_moe.mega import fingerprint as fp
    from weave_moe.mega import workload as wlmod
    from weave_moe.mega.config import WeaveConfig
    from weave_moe.utils import per_token_cast_to_fp8

    rank, world, group = init_dist(local_rank, args.num_processes)
    log = print if rank == 0 else (lambda *a, **k: None)
    startup = cfgmod.get_startup_env()
    if startup.manual_keys:
        raise SystemExit(f"[b300-v2] unset these WEAVE_* before running: {startup.manual_keys}")

    # Import upstream under its real name with its own tree first on sys.path, exactly
    # as upstream's own test does. weave_moe never imports deep_gemm, so there is no
    # name clash; a renamed copy of the package mis-resolves its JIT/runtime paths.
    sys.path.insert(0, args.upstream_root)
    import deep_gemm as dg_up
    if "deep_gemm_ref" in dg_up.__file__ or "site-packages" in dg_up.__file__:
        raise SystemExit(f"[b300-v2] upstream resolved to the wrong tree: {dg_up.__file__}")
    log(f"[b300-v2] upstream reference {dg_up.__file__} version={dg_up.__version__}")

    hw = fp.query_fingerprint(world)
    E, K, H, I = fp.resolve_model_preset(args.model)
    mma = "fp8xfp4"
    prof = cm.load_op_profile(Path(args.op_profile).expanduser()) if args.op_profile else None
    if prof is not None:
        if prof.hw_id != hw.hw_id:
            log(f"[b300-v2] WARNING profile hw_id={prof.hw_id} != runtime {hw.hw_id}")
        if int(prof.model.get("ep", world)) != world:
            log(f"[b300-v2] WARNING profile ep={prof.model.get('ep')} != runtime EP{world}")

    s_list = [int(x) for x in args.s_list.split(",") if x.strip()]
    routings = [x.strip() for x in args.routings.split(",") if x.strip()]
    buf_s = max([args.buffer_s] + s_list)
    wl = wlmod.MoEWorkload(group, hw, E, K, H, I, mma, (buf_s + world - 1) // world, seed=args.seed)
    timer = MultiArmTimer(wl, "graph", rounds=args.rounds, iters=args.iters)

    # ---- upstream arm: same operands, upstream's own host path --------------------
    epr = E // world
    max_tok = wl.max_tokens
    up_buf = dg_up.get_symm_buffer_for_mega_moe(
        group, E, max_tok, K, H, I, num_shared_experts=0, mma_type="fp8xfp4")
    l1_q, l1_sf = wl.l1_raw
    l2_q, l2_sf = wl.l2_raw
    up_l1, up_l2 = dg_up.transform_weights_for_mega_moe(
        (l1_q, dg_up.transform_sf_into_required_layout(l1_sf.clone(), 2 * I, H, (1, 32), epr)),
        (l2_q, dg_up.transform_sf_into_required_layout(l2_sf.clone(), H, I, (1, 32), epr)))
    transform_identical = all(
        a.shape == b.shape and a.stride() == b.stride() and a.dtype == b.dtype and torch.equal(a, b)
        for a, b in ((up_l1[0], wl.l1[0]), (up_l1[1], wl.l1[1]),
                     (up_l2[0], wl.l2[0]), (up_l2[1], wl.l2[1])))
    log(f"[b300-v2] weight transform byte-identical to upstream: {transform_identical}")
    y_up = torch.empty((max_tok, H), dtype=torch.bfloat16, device="cuda")
    stats_up = torch.zeros((epr,), dtype=torch.int32, device="cuda")
    stats_wv = torch.zeros((epr,), dtype=torch.int32, device="cuda")

    def call_upstream():
        dg_up.fp8_fp4_mega_moe(
            y_up[:wl.tokens], up_l1, up_l2, up_buf,
            cumulative_local_expert_recv_stats=stats_up,
            recipe=(1, 1, 32), activation="swiglu",
            activation_clamp=wl.clamp, fast_math=True)

    up_arm = CallableArm("upstream", call_upstream)
    def_arm = WeaveConfig()
    arms: List[Any] = [up_arm, def_arm]
    arm_names = ["upstream", "compiled_default"]
    var_deltas = [(v.name, dict(v.env)) for v in prof.variants] if prof is not None else []
    if args.all_variants and prof is not None:
        for name, env in var_deltas:
            arms.append(variant_config(prof, prof.variant(name)))
            arm_names.append(name)
    cm_index = None
    if prof is not None:
        cm_index = len(arms)
        arms.append(WeaveConfig())
        arm_names.append("costmodel")

    out = dict(
        schema="weave_b300_v2_upstream/v1", hw=hw.to_dict(), model=args.model,
        dims=dict(E=E, K=K, H=H, I=I), mma_type=mma, world=world,
        upstream_version=dg_up.__version__, upstream_commit=args.upstream_commit,
        op_profile=str(args.op_profile), profile_kernel_base=(prof.model.get("kernel_base") if prof else None),
        transform_identical=bool(transform_identical),
        timing="cuda_graph_replay_l2_flush, palindromic multi-arm windows, slowest rank per window",
        rounds=args.rounds, seed=args.seed, cells=[],
    )
    log(f"[b300-v2] {hw.hw_id} {args.model} EP{world} arms={arm_names} "
        f"cells={len(s_list) * len(routings)}")

    for s in s_list:
        for routing in routings:
            t0 = time.time()
            cell: Dict[str, Any] = dict(S=s, routing=routing)
            try:
                if routing == "sharegpt":
                    topk, weights = sharegpt_routing(args.model, s, E, K, args.seed)
                    wl.set_inputs(s, routing, topk=topk, weights=weights)
                    cell["routing_source"] = "public ShareGPT per-expert counts, resampled token order"
                else:
                    wl.set_inputs(s, routing)
                    cell["routing_source"] = "synthetic make_routing"
                timer.drop()
                tokens = wl.tokens
                cell["tokens_per_rank"] = tokens

                # stage identical bytes into the upstream buffer
                x_fp8, x_sf = per_token_cast_to_fp8(
                    wl.x_bf16, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
                up_buf.x[:tokens].copy_(x_fp8)
                up_buf.x_sf[:tokens].copy_(x_sf)
                up_buf.topk_idx[:tokens].copy_(wl.topk_local.to(up_buf.topk_idx.dtype))
                up_buf.topk_weights[:tokens].copy_(wl.w_local.to(up_buf.topk_weights.dtype))

                feats = cm.features_from_topk(wl.topk_global.tolist(), E, world, prof.block_ms()) \
                    if prof is not None else []
                if prof is not None:
                    sel_env, sel_preds = cm.select_features(prof, feats)
                    pick = sel_preds[0].variant if sel_preds else None
                    cell["costmodel"] = dict(pick=pick, env={k: str(v) for k, v in sel_env.items()},
                                             predicted_us=round(float(sel_preds[0].us), 3) if sel_preds else None)
                    arms[cm_index] = variant_config(prof, prof.variant(pick)) if pick else WeaveConfig()
                    cell["rank_rows"] = [int(f["rows"]) for f in feats]

                # ---- accuracy of every arm against the FP32 reference ------------
                n_ref = min(64, tokens)
                rows_ref = torch.arange(n_ref, device="cuda")
                ref = wl.reference_rows(rows_ref)
                cos: Dict[str, float] = {}
                y_up_ref = None

                def launch_weave(cfg):
                    # Same call as MoEWorkload.launch's fp8xfp4 branch, plus the recv
                    # counters so the weave arms can be compared against upstream's.
                    wl.dg.fp8_fp4_mega_moe(
                        y=wl.y, l1_weights=wl.l1, l2_weights=wl.l2, sym_buffer=wl.buffer,
                        cumulative_local_expert_recv_stats=stats_wv,
                        activation_clamp=wl.clamp, fast_math=True, config=cfg)

                for name, arm in zip(arm_names, arms):
                    wl.y.zero_()
                    stats_wv.zero_()
                    stats_up.zero_()
                    if isinstance(arm, CallableArm):
                        arm()
                    else:
                        launch_weave(arm)
                    torch.cuda.synchronize()
                    y = y_up[:n_ref] if isinstance(arm, CallableArm) else wl.y[:n_ref]
                    cos[name] = round(wlmod._cos(y.float(), ref), 6)
                    if isinstance(arm, CallableArm):
                        y_up_ref = y_up[:tokens].clone()
                        cell["recv_stats_upstream"] = stats_up.tolist()
                    else:
                        cell.setdefault("recv_stats_weave", {})[name] = stats_wv.tolist()
                cell["cos_vs_ref"] = cos
                if y_up_ref is not None:
                    cd = {}
                    for name, arm in zip(arm_names, arms):
                        if isinstance(arm, CallableArm):
                            cd[name] = 1.0
                            continue
                        wl.y.zero_()
                        wl.launch(config=arm)
                        torch.cuda.synchronize()
                        cd[name] = round(wlmod._cos(wl.y[:tokens].float(), y_up_ref.float()), 6)
                    cell["cos_vs_upstream"] = cd
                cell["stats_ok"] = bool(
                    cell.get("recv_stats_upstream") is not None
                    and all(v == cell["recv_stats_upstream"]
                            for v in cell.get("recv_stats_weave", {}).values()))

                # ---- timing -------------------------------------------------------
                times = timer.measure_set(arms)
                cell["us"] = {n: round(t, 3) for n, t in zip(arm_names, times)}
                up_us = cell["us"]["upstream"]
                cell["speedup_vs_upstream"] = {n: round(up_us / t, 5) for n, t in cell["us"].items()}
                if "costmodel" in cell["us"]:
                    cm_us = cell["us"]["costmodel"]
                    cell["cm_vs_def"] = round(cell["us"]["compiled_default"] / cm_us, 5)
                    measured = {n: cell["us"][n] for n in arm_names if n not in ("upstream",)}
                    best = min(measured, key=measured.get)
                    cell["oracle"] = dict(arm=best, us=measured[best])
                    cell["regret"] = round(cm_us / measured[best] - 1.0, 5)
                cell["wall_s"] = round(time.time() - t0, 1)
                log(f"[b300-v2] {args.model} S={s:6d} {routing:10s} "
                    + " ".join(f"{n}={cell['us'][n]:8.1f}({cell['speedup_vs_upstream'][n]:.4f}x)"
                               for n in arm_names)
                    + f" cos_min={min(cos.values()):.6f} stats_ok={cell['stats_ok']}")
            except Exception as exc:
                cell["error"] = f"{type(exc).__name__}: {exc}"
                log(f"[b300-v2] ERROR {args.model} S={s} {routing}: {cell['error']}")
            out["cells"].append(cell)
            if args.out and rank == 0:
                Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")

    good = [c for c in out["cells"] if "us" in c]
    out["summary"] = dict(
        cells=len(out["cells"]), measured=len(good),
        geomean_def_vs_upstream=geomean([c["speedup_vs_upstream"]["compiled_default"] for c in good]),
        geomean_cm_vs_upstream=geomean([c["speedup_vs_upstream"].get("costmodel") for c in good]),
        geomean_cm_vs_def=geomean([c.get("cm_vs_def") for c in good]),
        min_cm_vs_upstream=min((c["speedup_vs_upstream"].get("costmodel", 9e9) for c in good), default=None),
        max_regret=max((c.get("regret", 0.0) for c in good), default=None),
        slower_than_upstream=[dict(model=args.model, S=c["S"], routing=c["routing"],
                                   ratio=c["speedup_vs_upstream"].get("costmodel"))
                              for c in good if (c["speedup_vs_upstream"].get("costmodel") or 9) < 1.0],
        min_cos_vs_ref=min((min(c["cos_vs_ref"].values()) for c in good), default=None),
        min_cos_vs_upstream=min((min(c.get("cos_vs_upstream", {}).values() or [1.0]) for c in good), default=None),
        stats_ok_all=all(c.get("stats_ok") for c in good),
    )
    log(f"[b300-v2] SUMMARY {json.dumps(out['summary'])}")
    if args.out and rank == 0:
        Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    dist.barrier(group=group)
    del wl
    dist.destroy_process_group()


def run_selftest() -> int:
    """CPU-only: the ShareGPT resample must reproduce the public marginals exactly."""
    import torch
    from weave_moe.mega.fingerprint import resolve_model_preset
    ok = True
    for model in SHAREGPT_LABEL:
        E, K, _H, _I = resolve_model_preset(model)
        for s in (16, 128, 1024, 8192, 16384):
            counts = sharegpt_expert_counts(model, s, E)
            if counts is None:
                print(f"[selftest] {model:22s} S={s:6d} SKIP (no public ShareGPT counts)")
                continue
            idx, w = sharegpt_routing(model, s, E, K, 20261126)
            got = torch.bincount(idx.flatten(), minlength=E).tolist()
            srt, _ = torch.sort(idx, dim=1)
            dup = bool((srt[:, 1:] == srt[:, :-1]).any())
            marginal_ok = got == counts
            shape_ok = tuple(idx.shape) == (s, K) and tuple(w.shape) == (s, K)
            good = marginal_ok and not dup and shape_ok
            ok = ok and good
            print(f"[selftest] {model:22s} S={s:6d} {'PASS' if good else 'FAIL'} "
                  f"marginal_exact={marginal_ok} dup_free={not dup} shape={shape_ok}")
    print("[selftest]", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="CPU-only ShareGPT resample check")
    ap.add_argument("--model", required=False)
    ap.add_argument("--num-processes", type=int, default=4)
    ap.add_argument("--upstream-root", default="",
                    help="upstream tree root containing the deep_gemm package (09e7d8e)")
    ap.add_argument("--upstream-commit", default="09e7d8e")
    ap.add_argument("--op-profile", default="")
    ap.add_argument("--s-list", default="2048,6144,12288")
    ap.add_argument("--routings", default="zipf:0.7,zipf:1.2,zipf:2.0")
    ap.add_argument("--buffer-s", type=int, default=16384)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=0)
    ap.add_argument("--all-variants", type=int, default=0,
                    help="also time every profile variant (oracle / regret upper bound)")
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if args.selftest:
        return run_selftest()
    if not args.model or not args.upstream_root:
        ap.error("--model and --upstream-root are required unless --selftest is given")
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=args.num_processes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
