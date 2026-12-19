#!/usr/bin/env python3
"""MI308X EP8 race harness: Weave default entry vs LIVE official baseline.

Official arm (GOAL_AMD8) = min(AITER 0.1.11 1-stage ASM, vLLM 0.17.0 2-stage CK),
realized as min(asm1 = forced AITER 1-stage ASM, ck2 = forced genuine CK 2-stage
fused_moe_2stages). Both are deterministic forced arms; the aiter.fused_moe auto
selector is NOT the default because its internal 1-stage/2-stage branch drifts
across runs (ds 18:14 evidence) and is kept only as an explicit diagnostic arm.
Each arm is the full per-step MoE work:
  RCCL selective-dedup BF16 dispatch A2A + fused MoE (incl. its sorting)
  + RCCL combine A2A + home weighted reduce.
The Weave arm calls the product entry ``weave_mega_moe(config=None)`` (no WEAVE_*
env), so the runtime selector picks the variant; its kernel is then timed with the
canonical bench_ep8 / AMDEP8Timer convention (prepare hoisted, in-stream sync reset
outside the event window, slowest-rank median over palindromic ABBA windows).

Contract (identical inputs on every arm, real ShareGPT routes):
  * weights seed 20261104, activations seed 20261114 (bench_ep8 byte-exact helpers);
  * real per-rank route slices from <model>_S262144.pt (make_real_routes.py);
  * every rank verifies its COMPLETE rank-local output in FP64 against the same
    independent FP32 reference (actual_input_reference.compute) BEFORE timing and
    again AFTER timing (rel_l2 <= 0.02, cosine >= 0.999, device_error == 0);
  * dispatch plan / metadata exchange / weight prep / buffer alloc hoisted.

The CK [16,16] weight preshuffle is done in phase 0 BEFORE ``import aiter`` and
injected into the runtime cache, honoring bench_ep8.shuffle_weight_16x16's guard
(aiter must never be imported while that pure-Torch shuffle runs).

Run: python bench_race_ep8.py --routes-dir <routes> --out-dir <receipts> \
        [--models ...] [--seqlens ...] [--official asm1,ck2] [--rounds 3]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve()
EP8 = _HERE.parent
REPO = _HERE.parents[6]
for _p in (str(REPO), str(EP8), str(EP8 / "support")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bench_ep8 as B  # noqa: E402  (MUST precede any `import aiter`)


def phase_view(trace_u64, ctas: int = 80):
    """Per-phase kernel microseconds from the trace buffer (max over CTAs).

    Slot i of CTA c lives at 16 + c*16 + i; the timestamps are ``s_memrealtime``
    ticks at 100 MHz, so ticks / 100 = us.  Landmarks: 0 entry, 5 route plan done,
    6 GEMM1 done, 8 GEMM2 done, 9 kernel done.
    """
    if not trace_u64 or len(trace_u64) < 16 + ctas * 16:
        return None

    def slot(c, i):
        return trace_u64[16 + c * 16 + i]

    rows = []
    for c in range(ctas):
        t0, t9 = slot(c, 0), slot(c, 9)
        if not t0 or not t9 or t9 <= t0:
            continue
        rows.append(((slot(c, 5) - t0) / 100.0, (slot(c, 6) - slot(c, 5)) / 100.0,
                     (slot(c, 8) - slot(c, 6)) / 100.0, (t9 - slot(c, 8)) / 100.0,
                     (t9 - t0) / 100.0))
    if not rows:
        return None
    keys = ("route_plan_us", "gemm1_us", "gemm2_us", "combine_us", "total_us")
    return {k: round(max(r[i] for r in rows), 1) for i, k in enumerate(keys)}


def save_json(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


# block_size_M per forced official arm. asm1 keeps AITER's published 1-stage block;
# asmNN / ck2_NN pin it explicitly because the fp8-blockscale ASM kernel is sensitive
# to (shape, block_size_M) -- an arm that fails FP64 is dropped from the official min.
OFFICIAL_BLOCK_M = {"asm1": 32, "asm16": 16, "asm64": 64, "asm128": 128,
                    "ck2": 64, "ck2_32": 32}


def install_ck2_stage_override(ait_fm):
    """Force the genuine CK 2-stage metadata for every prefill shape.

    aiter's get_2stage_cfgs takes the 1-stage branch (run_1stage=True, stage1 =
    partial(fused_moe_1stage, ...)) as soon as token > 32 for per_1x128, but
    fused_moe_2stages still calls metadata.stage1(..., block_m=...): the partial
    only accepts block_size_M, so the 2-stage entry raises TypeError on every
    real prefill shape while token <= 32 (S16) works. The ck2 arm is defined as
    the vLLM ROCm 2-stage baseline, so for those cells rebuild the metadata with
    the CK stage1/stage2 kernels instead of silently degrading to 1-stage ASM.
    """
    import functools
    import aiter
    import aiter.fused_moe as fm

    orig = ait_fm.get_2stage_cfgs

    def forced(*a, **kw):
        meta = orig(*a, **kw)
        if not meta.run_1stage or a[8] != aiter.QuantType.per_1x128:
            return meta
        token, model_dim, inter_dim, expert, topk, dtype, _q_dtype_a, _q_dtype_w, \
            q_type, _use_g1u1, activation, _doweight_stage1 = a[:12]
        ksplit = int(fm.get_ksplit(token, topk, expert, inter_dim, model_dim))
        nt = fm.use_nt(token, topk, expert)
        stage1 = functools.partial(fm.ck_moe_stage1, kernelName="",
                                   activation=activation, quant_type=q_type,
                                   dtype=dtype, splitk=ksplit,
                                   use_non_temporal_load=nt)
        stage2 = functools.partial(aiter.ck_moe_stage2_fwd, kernelName="",
                                   activation=activation, quant_type=q_type,
                                   use_non_temporal_load=nt)
        return fm.MOEMetadata(stage1, stage2, 64, ksplit, False)

    ait_fm.get_2stage_cfgs = forced


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-processes", type=int, default=8)
    ap.add_argument("--models", default=",".join(B.DEFAULT_MODEL_ORDER))
    ap.add_argument("--seqlens", default=",".join(str(s) for s in B.DEFAULT_SEQLENS))
    ap.add_argument("--official", default="asm1,ck2",
                    help="official arms (GOAL_AMD8 default = min(asm1, ck2)): asm1=forced AITER "
                         "1-stage ASM (block_size_M=32); ck2/ck2_32=forced genuine CK 2-stage "
                         "fused_moe_2stages (the vLLM ROCm baseline). Both are deterministic forced "
                         "arms. aiter=fused_moe auto is kept as an explicit diagnostic option only: "
                         "its internal 1-stage/2-stage branch drifts across runs (ds 18:14: 122B S16 "
                         "600.4->330.8, DSV4 S1024 841.1->649.9 with weave unchanged), so it is NOT a "
                         "stable GOAL denominator. asm16/asm64/asm128=forced 1-stage with that "
                         "block_size_M (diagnostic; asm16/64/128 fault on minimax -- never use). "
                         "Only arms passing the full 8-rank FP64 gate enter the official min; "
                         "an arm whose API raises is dropped and recorded in arm_errors")
    ap.add_argument("--routes-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=1, help="warmup iters per ABBA slot")
    ap.add_argument("--iters", type=int, default=0, help="timed iters per slot (0=bench_ep8 default)")
    ap.add_argument("--weight-seed", type=int, default=20261104)
    ap.add_argument("--act-seed", type=int, default=20261114)
    ap.add_argument("--cos-gate", type=float, default=0.999)
    ap.add_argument("--timeout-s", type=float, default=120.0)
    ap.add_argument("--save-trace", action="store_true")
    ap.add_argument("--weave-env", default="", help="optional JSON env to pin a weave variant (diagnostic)")
    ap.add_argument("--sel-warmup", type=int, default=8,
                    help="default-entry calls before timing: the periodic selector consumes its "
                         "routing sample one step after extracting, so a single cold call returns "
                         "compiled_default. Production calls the entry every step; 1 = cold start")
    ap.add_argument("--pin-arms", default="",
                    help="JSON file {arm_name: WEAVE_* env} of diagnostic pinned configs to time "
                         "alongside the default entry (never part of the official min)")
    return ap.parse_args()


class DedupPlan:
    """Static per-cell selective-dedup dispatch/combine plan (hoisted out of timing)."""

    def __init__(self, torch, dist, group, ids, weights, x_bf16, epr, device):
        T, K = ids.shape
        self.T, self.K, self.epr = T, K, epr
        world = dist.get_world_size(group)
        ids_l = ids.tolist()
        w_l = weights.tolist()
        send_tokens = [[] for _ in range(world)]
        send_meta = [[] for _ in range(world)]
        for t in range(T):
            hits = {}
            for k in range(K):
                e = ids_l[t][k]
                r = e // epr
                hits.setdefault(r, []).append((e % epr, w_l[t][k]))
            for r in sorted(hits):
                send_tokens[r].append(t)
                send_meta[r].append(hits[r])
        self.send_counts = [len(v) for v in send_tokens]
        gathered_meta = [None] * world
        dist.all_gather_object(gathered_meta, send_meta, group=group)
        gathered_counts = [None] * world
        dist.all_gather_object(gathered_counts, self.send_counts, group=group)
        me = dist.get_rank(group)
        self.recv_counts = [gathered_counts[s][me] for s in range(world)]
        self.total_recv = sum(self.recv_counts)
        kmax = 1
        for s in range(world):
            for hits in gathered_meta[s][me]:
                kmax = max(kmax, len(hits))
        self.kmax = kmax
        rid = torch.full((self.total_recv, kmax), epr, dtype=torch.int32)
        rw = torch.zeros((self.total_recv, kmax), dtype=torch.float32)
        pos = 0
        for s in range(world):
            for hits in gathered_meta[s][me]:
                for j, (le, w) in enumerate(hits):
                    rid[pos, j] = le
                    rw[pos, j] = w
                pos += 1
        assert pos == self.total_recv
        self.recv_ids = rid.to(device)
        self.recv_w = rw.to(device)
        self.send_x = torch.cat([x_bf16[v] for v in send_tokens], 0).contiguous()
        send_total = sum(self.send_counts)
        bidx = torch.empty(send_total, dtype=torch.long)
        p = 0
        for r in range(world):
            for t in send_tokens[r]:
                bidx[p] = t
                p += 1
        self.back_index = bidx.to(device)
        self.send_splits = self.send_counts
        self.recv_splits = self.recv_counts
        self.combine_send_splits = self.recv_counts
        self.combine_recv_splits = self.send_counts
        self.total_sent = send_total


class WeaveArm:
    """Weave default-entry arm on Gfx942Ep8Buffer with pre-shuffled CK injection."""

    def __init__(self, torch, dist, group, rank, world, spec, natural, ck, max_tokens, device):
        from weave_moe.mega.amd_ep8 import Gfx942Ep8Buffer
        self.torch = torch
        self.dist = dist
        self.group = group
        self.rank = rank
        self.world = world
        self.spec = spec
        self.device = device
        self.buf = Gfx942Ep8Buffer(group, spec.experts, max_tokens, spec.topk,
                                   spec.hidden, spec.intermediate, mma_type="fp8xfp8")
        self.rt = self.buf.runtime
        self.l1 = (natural["w13_u8"], natural["sf13"])
        self.l2 = (natural["w2_u8"], natural["sf2"])
        ck_w1, sf13, ck_w2, sf2 = ck
        # Pre-shuffled in phase 0 (before aiter import); inject so _weights never
        # re-runs the guarded pure-Torch shuffle while aiter is loaded.
        self.rt._ck_weights = (ck_w1, sf13, ck_w2, sf2)
        self.rt._weight_key = self._wkey(self.l1, self.l2)
        self.y = None
        self.tokens = 0
        self.s_global = 0

    @staticmethod
    def _wkey(l1, l2):
        return tuple((int(w.data_ptr()), int(getattr(w, "_version", 0)),
                      int(s.data_ptr()), int(getattr(s, "_version", 0)))
                     for pair in (l1, l2) for w, s in [pair])

    def set_cell(self, dyn, s_global):
        torch = self.torch
        x = dyn["x_bf16"].to(self.device)
        xf, xs = B.quantize_activation(x, torch)
        t = dyn["topk_ids"].shape[0]
        self.buf.x[:t].copy_(xf)
        self.buf.x_sf[:t].copy_(xs)
        self.buf.topk_idx[:t].copy_(dyn["topk_ids"].to(self.device))
        self.buf.topk_weights[:t].copy_(dyn["topk_weights"].to(self.device))
        self.y = torch.zeros((t, self.spec.hidden), dtype=torch.bfloat16, device=self.device)
        self.tokens = t
        self.s_global = s_global
        self.x_bf16 = x
        self.dyn = dyn

    def select_default(self, pin_env=None):
        from weave_moe.mega import weave_mega_moe
        cfg = None
        if pin_env:
            from weave_moe.mega.config import WeaveConfig
            cfg = WeaveConfig.from_env(pin_env, allow_extra=True, allow_precision=True)
        weave_mega_moe(self.y, self.l1, self.l2, self.buf, mma_type="fp8xfp8",
                       config=cfg, num_global_tokens=self.s_global)
        return self.buf.last_selection

    def prepare_pinned(self, env):
        """Hoisted prepare of a diagnostic pinned config (select + prepare, no launch)."""
        from weave_moe.mega import selector as _sel
        from weave_moe.mega.config import WeaveConfig
        cfg = WeaveConfig.from_env(env, allow_extra=True, allow_precision=True)
        selection = _sel.select_launch_config(
            self.buf, self.tokens, "fp8xfp8", site=None, config=cfg,
            num_global_tokens=self.s_global, defer_sample=True)
        self.buf.last_selection = selection
        self.rt.prepare(self.y, self.l1, self.l2, selection)
        return selection

    def launch(self):
        return self.rt.launch_prepared()

    def zero_sync(self, in_stream=True):
        self.rt._ctx["zero_sync_only"](in_stream=in_stream)

    def device_error(self):
        return self.rt.device_error()

    def trace(self):
        ctx = self.rt._ctx
        return {
            "byte_counters": ctx["byte_counters"].cpu().tolist(),
            "trace_u64": ctx["trace"][:2896].cpu().tolist(),
            "scatter_time_nonzero": [[i, int(v)] for i, v in enumerate(ctx["scatter_time"].cpu().tolist()) if v][:64],
            "dispatch_time_nonzero": [[i, int(v)] for i, v in enumerate(ctx["dispatch_time"].cpu().tolist()) if v][:64],
        }

    def destroy(self):
        self.buf.destroy()


def ck2_stage_select(ait_fm, enable):
    """Select AITER's CK 2-stage MoE -- the vLLM ROCm baseline -- for fp8 blockscale.

    aiter's heuristic marks every ``inter_dim % 256 == 0`` fp8-blockscale shape as
    1-stage, and ``fused_moe_2stages`` then passes ``block_m=`` to the 1-stage
    partial, which does not accept it (TypeError).  Dropping the per_1x128 entry
    from the 1-stage capability table makes ``get_2stage_cfgs`` fall through to its
    own ``ck_moe_stage1`` / ``ck_moe_stage2_fwd`` branch: the genuine 2-stage CK
    path with its production block_m and ksplit, not a hand-rolled reimplementation.
    Toggled from prep(), i.e. outside the event window, so it costs no timed work.
    """
    table = getattr(ait_fm, "fused_moe_1stage_dict", None)
    if not table:
        return
    d = table.get(ait_fm.get_gfx())
    if d is None:
        return
    if enable:
        if getattr(ait_fm, "_q4_ck2_saved", None) is None:
            saved = {k: v for k, v in d.items() if k[1] == ait_fm.QuantType.per_1x128}
            ait_fm._q4_ck2_saved = saved
            for k in saved:
                del d[k]
    else:
        saved = getattr(ait_fm, "_q4_ck2_saved", None)
        if saved is not None:
            d.update(saved)
            del ait_fm._q4_ck2_saved


def make_official_step(torch, dist, group, arm, plan, aiter, w1, w2, w1_scale, w2_scale,
                       spec, device, recv_x, back_x, final32, final_bf16):
    fp8 = torch.float8_e4m3fnuz

    def step():
        dist.all_to_all_single(recv_x, plan.send_x, plan.recv_splits, plan.send_splits, group=group)
        if arm == "aiter":
            out = aiter.fused_moe(recv_x, w1, w2, plan.recv_w, plan.recv_ids,
                                  quant_type=aiter.QuantType.per_1x128,
                                  w1_scale=w1_scale, w2_scale=w2_scale,
                                  activation=aiter.ActivationType.Silu)
        else:
            block_m = OFFICIAL_BLOCK_M.get(arm, 32)
            sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf = \
                aiter.moe_sorting(plan.recv_ids, plan.recv_w, spec.experts // 8,
                                  spec.hidden, torch.bfloat16, block_m)
            if arm.startswith("asm"):
                aiter.fused_moe_1stage(
                    recv_x, w1, w2, plan.kmax, sorted_ids, sorted_weights,
                    sorted_expert_ids, num_valid_ids, moe_buf, True,
                    block_size_M=block_m, activation=aiter.ActivationType.Silu,
                    quant_type=aiter.QuantType.per_1x128,
                    q_dtype_a=fp8, q_dtype_w=fp8,
                    w1_scale=w1_scale, w2_scale=w2_scale, M=plan.total_recv, device=device)
            else:
                aiter.fused_moe_2stages(
                    recv_x, w1, w2, plan.kmax, sorted_ids, sorted_weights,
                    sorted_expert_ids, num_valid_ids, moe_buf, True, block_m,
                    activation=aiter.ActivationType.Silu,
                    quant_type=aiter.QuantType.per_1x128,
                    q_dtype_a=fp8, q_dtype_w=fp8,
                    w1_scale=w1_scale, w2_scale=w2_scale)
            out = moe_buf
        dist.all_to_all_single(back_x, out, plan.combine_recv_splits, plan.combine_send_splits, group=group)
        final32.zero_()
        final32.index_add_(0, plan.back_index, back_x.float())
        final_bf16.copy_(final32)
        return final_bf16

    return step


def run_cell(torch, dist, group, rank, world, spec, s_val, args, weave, official, device, cell_dir):
    log = print if rank == 0 else (lambda *a, **k: None)
    dyn = B.slice_cell_dynamic_cpu(spec, s_val, rank, world, official["routes"][0],
                                   official["routes"][1], args.act_seed, torch)
    t_local = s_val // world
    weave.set_cell(dyn, s_val)
    x_bf16 = dyn["x_bf16"].to(device)
    plan = DedupPlan(torch, dist, group, dyn["topk_ids"], dyn["topk_weights"], x_bf16,
                     spec.experts // world, device)
    recv_x = torch.empty((plan.total_recv, spec.hidden), dtype=torch.bfloat16, device=device)
    back_x = torch.empty((plan.total_sent, spec.hidden), dtype=torch.bfloat16, device=device)
    final32 = torch.zeros((t_local, spec.hidden), dtype=torch.float32, device=device)
    final_bf16 = torch.empty((t_local, spec.hidden), dtype=torch.bfloat16, device=device)

    sources = [None] * world
    dist.all_gather_object(sources, {k: dyn[k] for k in ("x_bf16", "topk_ids", "topk_weights")}, group=group)
    from actual_input_reference import compute as compute_reference
    expected, _, _ = compute_reference(sources=sources, natural=official["natural"], rank=rank,
                                       world=world, spec=spec, device=device, rccl_group=group,
                                       save_route_stages=False)
    expected = expected.float()

    aiter = official["aiter"]
    w1, w2, w1_scale, w2_scale = official["aiter_weights"]
    steps = {a: make_official_step(torch, dist, group, a, plan, aiter, w1, w2, w1_scale, w2_scale,
                                   spec, device, recv_x, back_x, final32, final_bf16)
             for a in official["arms"]}

    pin_env = json.loads(args.weave_env) if args.weave_env else None
    # Steady-state default entry: the periodic selector extracts a routing sample on
    # one step and consumes it on a later one (CONSUME_LAG), so the very first call
    # serves compiled_default. Production calls the entry every step, and the canonical
    # bench_ep8 contract bills prepare/selection OUTSIDE the event window, so warm the
    # selector on this cell's own real route and keep the cold decision in the receipt.
    # A prefill cell entered right after a different S first serves a decision scaled
    # from the PREVIOUS cell's route: the periodic selector re-extracts every
    # RECOMPUTE_N=16 steps and consumes CONSUME_LAG=4 steps later. Cross one full
    # extract+consume cycle before trusting the steady state (decode cells never
    # extract, so 3 identical calls already are their steady state).
    from weave_moe.mega.periodic import DECODE_GLOBAL_TOKENS
    sel_min = 24 if s_val > DECODE_GLOBAL_TOKENS else 3
    sel_trace = []
    sel = None
    for _ in range(max(sel_min, int(args.sel_warmup))):
        sel = weave.select_default(pin_env)
        sel_trace.append([getattr(sel, "source", None), getattr(sel, "variant", None)])
        if len(sel_trace) >= sel_min and sel_trace[-1] == sel_trace[-2] == sel_trace[-3]:
            break
    sel_info = {"source": getattr(sel, "source", None), "variant": getattr(sel, "variant", None),
                "predicted_us": getattr(sel, "predicted_us", None),
                "co_sha256": getattr(sel, "artifact_sha256", None),
                "env": (sel.config.to_env_dict() if sel is not None and hasattr(sel, "config") else None),
                "cold": sel_trace[0], "trace": sel_trace}

    pin_arms = json.loads(Path(args.pin_arms).read_text(encoding="utf-8")) if args.pin_arms else {}
    arms = ["weave"] + [f"pin:{n}" for n in pin_arms] + official["arms"]

    def prep(arm):
        """Re-hoist the arm's prepare before its slot (pin arms share one runtime)."""
        ck2_stage_select(aiter, arm in ("ck2", "ck2_32"))
        if arm == "weave":
            weave.rt.prepare(weave.y, weave.l1, weave.l2, sel)
        elif arm.startswith("pin:"):
            weave.prepare_pinned(pin_arms[arm[4:]])

    def fn(arm):
        if arm == "weave" or arm.startswith("pin:"):
            return weave.launch()
        return steps[arm]()

    def is_weave(arm):
        return arm == "weave" or arm.startswith("pin:")

    verify = {}
    dropped = []
    for arm in arms:
        prep(arm)
        if is_weave(arm):
            weave.zero_sync(False)  # reset sync state before EVERY launch (stale flags -> wrong y)
        err = None
        try:
            out = fn(arm)
            torch.cuda.synchronize(device)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"[:300]
        # Gather the failure before the numeric gather: an official API that rejects a
        # shape raises on every rank, and skipping the collective on one rank only hangs.
        errs = [None] * world
        dist.all_gather_object(errs, err, group=group)
        if any(errs):
            verify[arm] = {"ok": False, "error": next(e for e in errs if e), "ranks": [],
                           "min_cosine": 0.0, "max_rel_l2": 0.0}
            dropped.append(arm)
            log(f"[race] {spec.name} S={s_val} {arm} ARM_ERROR {verify[arm]['error']}")
            continue
        chk = B.full_compare_f64(out.float(), expected, rank, None, None)
        ok = bool(chk["rel_l2"] <= 0.02 and chk["cosine"] >= args.cos_gate and chk["max_row_rel_l2"] <= 0.05)
        if is_weave(arm):
            ok = ok and weave.device_error() == 0
        g = [None] * world
        dist.all_gather_object(g, {"rank": rank, "rel_l2": chk["rel_l2"], "cosine": chk["cosine"],
                                   "max_row": chk["max_row_rel_l2"], "ok": ok}, group=group)
        verify[arm] = {"ok": all(x["ok"] for x in g), "ranks": g,
                       "min_cosine": min(x["cosine"] for x in g),
                       "max_rel_l2": max(x["rel_l2"] for x in g)}
        if not verify[arm]["ok"]:
            log(f"[race] {spec.name} S={s_val} {arm} VERIFY_FAIL cos={verify[arm]['min_cosine']:.6f}")
    arms = [a for a in arms if a not in dropped]

    timed_iters = args.iters if args.iters > 0 else B.default_repeat_for_s(s_val)
    prime_a = torch.ones((32 * 1024 * 1024,), dtype=torch.float32, device=device)
    prime_b = torch.empty_like(prime_a)

    def hbm_prime(copies=2):
        for _ in range(copies):
            prime_b.copy_(prime_a)

    # Canonical bench_ep8 protocol: the sync-state reset (barrier + device sync) is
    # billed OUTSIDE the event window. ds/km showed the in-stream all_reduce reset
    # races peer retirement (device_error 211), so use the safe zero_sync(False).
    hbm_prime(8)
    prep("weave")
    for _ in range(2):
        weave.zero_sync(False); weave.launch()
    torch.cuda.synchronize(device)
    if weave.device_error() != 0:
        raise RuntimeError(f"weave device_error={weave.device_error()} warm {spec.name} S={s_val}")

    slots = {a: [] for a in arms}
    for rnd in range(args.rounds):
        rnd_evs = []
        for order in (arms, list(reversed(arms))):
            for arm in order:
                hbm_prime(2)
                prep(arm)  # hoisted: prepare/selection is never inside the event window
                evs = []
                for _it in range(args.warmup + timed_iters):
                    if is_weave(arm):
                        weave.zero_sync(False)
                    else:
                        dist.barrier(group=group); torch.cuda.synchronize(device)
                    st = torch.cuda.Event(enable_timing=True)
                    en = torch.cuda.Event(enable_timing=True)
                    st.record(); fn(arm); en.record(); en.synchronize()
                    evs.append((st, en))
                rnd_evs.append((arm, evs))
        torch.cuda.synchronize(device)
        if weave.device_error() != 0:
            raise RuntimeError(f"weave device_error={weave.device_error()} round {rnd} {spec.name} S={s_val}")
        for arm, evs in rnd_evs:
            vals = [st.elapsed_time(en) * 1000.0 for st, en in evs][args.warmup:]
            rank_med = statistics.median(vals)
            t = torch.tensor([rank_med], dtype=torch.float64, device=device)
            dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
            slowest = float(t.item())
            g = [None] * world
            dist.all_gather_object(g, rank_med, group=group)
            cross = statistics.median(g)
            slots[arm].append((slowest, cross))

    # post-timing FP64 re-verify (weave + official)
    post = {}
    post_trace = {}
    for arm in arms:
        prep(arm)
        if is_weave(arm):
            weave.zero_sync(False)  # reset sync state before EVERY launch (stale flags -> wrong y)
        err = None
        try:
            out = fn(arm)
            torch.cuda.synchronize(device)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"[:300]
        errs = [None] * world
        dist.all_gather_object(errs, err, group=group)
        if any(errs):
            post[arm] = False
            continue
        if is_weave(arm):
            post_trace[arm] = weave.trace()["trace_u64"]
        chk = B.full_compare_f64(out.float(), expected, rank, None, None)
        ok = bool(chk["rel_l2"] <= 0.02 and chk["cosine"] >= args.cos_gate and chk["max_row_rel_l2"] <= 0.05)
        if is_weave(arm):
            ok = ok and weave.device_error() == 0
        g = [None] * world
        dist.all_gather_object(g, ok, group=group)
        post[arm] = all(g)

    res = {}
    for arm in arms:
        res[arm] = {
            "slowest_rank_median_us": statistics.median([s for s, c in slots[arm]]),
            "cross_rank_median_us": statistics.median([c for s, c in slots[arm]]),
            "round_slowest_us": [round(s, 3) for s, c in slots[arm]],
            "verify": verify[arm], "post_ok": post[arm],
        }
        if arm in post_trace:
            res[arm]["phases"] = phase_view(post_trace[arm])
    passing = [a for a in official["arms"] if a in res and verify[a]["ok"] and post[a]]
    official_us = min((res[a]["slowest_rank_median_us"] for a in passing), default=None)
    weave_us = res["weave"]["slowest_rank_median_us"]
    speedup = (official_us / weave_us) if official_us else None
    out = {"model": spec.name, "S": s_val, "t_local": t_local, "arms": res,
           "official_us": official_us, "official_arms_passing": passing,
           "weave_us": weave_us, "speedup_weave_vs_official": speedup,
           "selection": sel_info, "weave_verify_ok": verify["weave"]["ok"] and post["weave"]}
    if dropped:
        out["arm_errors"] = {a: verify[a].get("error") for a in dropped}
    if pin_arms:
        # Diagnostic only: the GOAL metric is the DEFAULT entry column above. This
        # separates "selector picked wrong" from "no candidate is fast enough".
        out["pin_ablation"] = {
            n: {"us": res[f"pin:{n}"]["slowest_rank_median_us"],
                "speedup_vs_official": (official_us / res[f"pin:{n}"]["slowest_rank_median_us"])
                if official_us else None,
                "verify_ok": verify[f"pin:{n}"]["ok"] and post[f"pin:{n}"],
                "phases": res[f"pin:{n}"].get("phases"), "env": pin_arms[n]}
            for n in pin_arms if f"pin:{n}" in res}
        ok_pins = [(n, v["us"]) for n, v in out["pin_ablation"].items() if v["verify_ok"]]
        if ok_pins:
            bn, bu = min(ok_pins, key=lambda kv: kv[1])
            out["pin_best"] = {"arm": bn, "us": bu,
                               "speedup_vs_official": (official_us / bu) if official_us else None}
    if args.save_trace and rank == 0:
        out["trace"] = weave.trace()
    if rank == 0:
        save_json(cell_dir / "result.json", out)
        sp = f"{speedup:.3f}x" if speedup else "NA"
        log(f"[race] {spec.name:18s} S={s_val:6d} official={official_us} weave={weave_us:.1f} "
            f"{sp} sel={sel_info['source']}/{sel_info['variant']} cos={verify['weave']['min_cosine']:.6f}")
        if pin_arms:
            log("[race]   pins: " + " ".join(
                f"{n}={v['us']:.1f}({v['speedup_vs_official']:.3f}x)"
                for n, v in sorted(out["pin_ablation"].items(), key=lambda kv: kv[1]["us"])
                if v["speedup_vs_official"]))
    return out


def worker(local_rank, args):
    import torch
    import torch.distributed as dist
    from weave_moe.utils.dist import init_dist
    rank, world, group = init_dist(local_rank, args.num_processes)
    device = torch.device("cuda", local_rank)
    torch.set_num_threads(1)
    log = print if rank == 0 else (lambda *a, **k: None)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    seqlens = [int(s) for s in args.seqlens.split(",") if s.strip()]
    official_arms = [a.strip() for a in args.official.split(",") if a.strip()]
    s_max = max(seqlens)
    max_tokens = (s_max + world - 1) // world

    # Phase 0: weights (natural + CK preshuffle) on CPU BEFORE aiter import.
    cpu_weights = {}
    routes = {}
    for m in models:
        spec = B.MODEL_SPECS[m]
        wb = B.generate_model_weights(spec, rank, world, args.weight_seed, torch, "cpu")
        cpu_weights[m] = wb
        idx, w, sha = B.load_route_table_cpu(args.routes_dir, spec, torch)
        routes[m] = (idx, w, sha)
    log(f"[race] phase0 weights+routes ready ({len(models)} models)")
    dist.barrier(group=group)

    # Phase 1: official package. ``import aiter`` does not re-export the MoE entry
    # points (they live in the aiter.fused_moe submodule); bind that submodule as the
    # official API surface. It carries fused_moe / fused_moe_1stage / fused_moe_2stages
    # / moe_sorting plus QuantType / ActivationType (imported there from aiter).
    import aiter
    import aiter.fused_moe as ait_fm
    if any(a.startswith("ck2") for a in official_arms):
        install_ck2_stage_override(ait_fm)
        log("[race] ck2 arm: forced genuine CK 2-stage metadata "
            "(aiter token>32 run_1stage heuristic bypassed)")
    fp8 = torch.float8_e4m3fnuz
    log(f"[race] aiter {getattr(aiter, '__version__', '0.1.11')} imported (fused_moe submodule bound)")

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        save_json(args.out_dir / "meta.json", {
            "world": world, "models": models, "seqlens": seqlens, "official_arms": official_arms,
            "aiter_version": getattr(aiter, "__version__", "0.1.11"),
            "torch": torch.__version__, "hip": torch.version.hip,
            "weight_seed": args.weight_seed, "act_seed": args.act_seed,
            "route_sha256": {m: routes[m][2] for m in models},
            "official_def": ("min(" + ", ".join(official_arms) + ") over FP64-passing forced arms; "
                             "GOAL default asm1=AITER 1-stage ASM, ck2=genuine CK 2-stage (vLLM ROCm); "
                             "full step incl selective-dedup dispatch/combine A2A + home reduce"),
            "weave_def": "public weave_mega_moe(config=None) default-entry selection; kernel timed prepare-hoisted",
        })
    dist.barrier(group=group)

    rows = []
    for m in models:
        spec = B.MODEL_SPECS[m]
        wb = cpu_weights[m]
        natural = {k: wb[k].to(device).contiguous() for k in ("w13_u8", "w2_u8", "sf13", "sf2")}
        ck = (wb["ck_w1_u8"].to(device).contiguous(), natural["sf13"],
              wb["ck_w2_u8"].to(device).contiguous(), natural["sf2"])
        w1 = ck[0].view(fp8); w2 = ck[2].view(fp8)
        w1.is_shuffled = True; w2.is_shuffled = True
        aiter_weights = (w1, w2, ck[1], ck[3])
        weave = WeaveArm(torch, dist, group, rank, world, spec, natural, ck, max_tokens, device)
        official = {"arms": official_arms, "aiter": ait_fm, "aiter_weights": aiter_weights,
                    "natural": natural, "routes": routes[m]}
        # Prefill before decode, as in serving: decode steps (S <= DECODE_GLOBAL_TOKENS)
        # never extract a routing sample, they reuse the last prefill sample's expert
        # heat scaled to the decode token count (periodic._synthetic). Measuring decode
        # first would exercise the never-sampled fallback instead of the product path.
        for s in sorted(seqlens, reverse=True):
            cell_dir = args.out_dir / "cells" / f"{m}_S{s}"
            t0 = time.perf_counter()
            row = run_cell(torch, dist, group, rank, world, spec, s, args, weave, official, device, cell_dir)
            if rank == 0:
                row["wall_s"] = round(time.perf_counter() - t0, 2)
                rows.append(row)
            dist.barrier(group=group)
        weave.destroy()
        del weave, natural, ck, w1, w2, aiter_weights, official
        torch.cuda.empty_cache()
        dist.barrier(group=group)
        log(f"[race] model {m} done")

    if rank == 0:
        ok_cells = [r for r in rows if r["weave_verify_ok"] and r["speedup_weave_vs_official"]]
        wins = [r for r in ok_cells if r["speedup_weave_vs_official"] > 1.0]
        geo = B.geomean([r["speedup_weave_vs_official"] for r in ok_cells]) if ok_cells else None
        save_json(args.out_dir / "summary.json", {
            "cells": len(rows), "verified_cells": len(ok_cells), "wins_gt_1": len(wins),
            "geomean_speedup": geo, "rows": rows,
        })
        log(f"[race] SUMMARY cells={len(rows)} verified={len(ok_cells)} wins={len(wins)} geomean={geo}")
    dist.destroy_process_group()


def main():
    args = parse_args()
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=args.num_processes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
