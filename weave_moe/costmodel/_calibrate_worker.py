"""Calibration worker: synthetic point generation, measurement and profile build."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import model as cm
from ._calibrate_design import (
    CDNA3_ADAPTIVE_BMS,
    _canon_mma,
    _is_cdna3_adaptive,
    design_roofline,
    select_cdna3_adaptive_bm,
    variants_roofline,
)
from ..backends.nv.v2 import buffer_kernel_base
from ..mega.config import WeaveConfig, act_row_bytes, get_startup_env, static_legal
from ..mega.fingerprint import default_mma_type, query_fingerprint, resolve_model_preset

def build_calibration_topk(point: Dict[str, Any], num_experts: int, num_topk: int,
                           world: int, seed: int = 20261126) -> Tuple[List[List[int]], int, str, int]:
    """Build deterministic purely synthetic ``(topk, S, tag, weight_seed)`` for one calibration point.

    Never invokes ``workload.make_routing``, so calibration shares no routing generator
    with validation.
    """
    p = point
    kind = p["kind"]
    if kind == "k_hot":
        topk, s = cm.grid_topk_k_hot(
            num_experts, num_topk, world, p["a"], p["t_r"],
            p["k_hot"], p["hot_share"],
            hot_rank_share=p.get("hot_rank_share"),
            hot_rank=int(p.get("hot_rank", 0)),
        )
        hrs = p.get("hot_rank_share")
        hrs_tag = f"_r{hrs}" if hrs is not None else ""
        tag = f"khot_a{p['a']}_t{p['t_r']}_k{p['k_hot']}_h{p['hot_share']}{hrs_tag}"
        wseed = seed + 67 * p["t_r"] + 13 * p["k_hot"] + p["a"]
        return topk, s, tag, wseed
    if kind == "imbalanced":
        if "hot_slots" in p:
            topk, s = cm.grid_topk_imbalanced(num_experts, num_topk, world, p["a"], p["t_r"], p["hot_slots"])
            wseed = seed + 71 * p["t_r"] + p["hot_slots"]
            tag = f"imbal_a{p['a']}_t{p['t_r']}_hs{p['hot_slots']}"
            return topk, s, tag, wseed
        shares = [1.0 / world] * world
        shares[0] = float(p["hot_share"])
        for j in range(1, world):
            shares[j] = (1.0 - shares[0]) / (world - 1)
        topk, s = cm.grid_topk_imbalanced(num_experts, num_topk, world, p["a"], p["t_r"], shares,
                                          hot_expert_share=p.get("hot_expert_share", 0.0))
        tag = f"imb_a{p['a']}_t{p['t_r']}_h{p['hot_share']}_e{p.get('hot_expert_share', 0.0)}"
        wseed = seed + 53 * p["t_r"] + p["a"]
        return topk, s, tag, wseed
    if kind == "grid":
        topk, s = cm.grid_topk(num_experts, num_topk, world, p["a"], p["r"])
        return topk, s, f"grid_a{p['a']}_r{p['r']}", seed + 17 * p["r"] + p["a"]
    if kind == "spread":
        topk, s = cm.grid_topk_spread(num_experts, num_topk, world, p["a"], p["r"], p["spread"])
        return topk, s, f"spread_a{p['a']}_r{p['r']}_d{p['spread']}", seed + 59 * p["r"] + p["a"]
    if kind == "comm":
        topk, s = cm.grid_topk_comm(num_experts, num_topk, world, p["a"], p["t_r"], p["kr"])
        return topk, s, f"comm_a{p['a']}_t{p['t_r']}_kr{p['kr']}", seed + 31 * p["t_r"] + 7 * p["kr"] + p["a"]
    if kind == "concentrated":
        topk, s = cm.grid_topk_concentrated(num_experts, num_topk, world, p["a"], p["t_r"])
        return topk, s, f"conc_a{p['a']}_t{p['t_r']}", seed + 43 * p["t_r"] + p["a"]
    if kind == "skew":
        topk, s = cm.grid_topk_skew(num_experts, num_topk, world, p["a"], p["t_r"], p["hot_pct"])
        return topk, s, f"skew_a{p['a']}_t{p['t_r']}_h{p['hot_pct']}", seed + 59 * p["t_r"] + p["a"] + p["hot_pct"]
    if kind == "hotrank":
        topk, s = cm.grid_topk_hotrank(num_experts, num_topk, world, p["a"], p["t_r"], p["k_hot"], p["hot_rank"])
        return topk, s, f"hot_a{p['a']}_t{p['t_r']}_k{p['k_hot']}", seed + 59 * p["t_r"] + 7 * p["k_hot"] + p["a"]
    raise ValueError(f"unsupported calibration point kind: {kind!r}")


def l0_comm_bounds(hwp, hidden: int, dispatch_warps: int = 4, mma_type: str = "fp8xfp4") -> Dict[str, object]:
    """L0 reference lower bounds for exposed per-row ingress and egress."""
    mma = _canon_mma(mma_type)
    if mma == "fp4xfp4":
        row_in_bytes = float(hidden) * (0.5 + 1.0 / 16.0)
    elif mma == "bf16":
        row_in_bytes = 2.0 * float(hidden)
    else:
        row_in_bytes = float(hidden) * (1.0 + 1.0 / 32.0)
    row_out_bytes = 2.0 * float(hidden)
    w_key = str(dispatch_warps)
    pi_in = (round(row_in_bytes / (hwp.b_in(hwp.num_sms, dispatch_warps) * 1e3), 6)
             if (hwp is not None and hwp.b_in_gbps.get(w_key)) else None)
    pi_out = (round(row_out_bytes / (hwp.b_out(hwp.num_sms, dispatch_warps) * 1e3), 6)
              if (hwp is not None and hwp.b_out_gbps.get(w_key)) else None)
    return dict(row_in_bytes=int(round(row_in_bytes)), row_out_bytes=int(round(row_out_bytes)),
                pi_lb_in_us=pi_in, pi_lb_out_us=pi_out)


def resolve_hf_moe_shape(path_or_dir: str) -> Tuple[int, int, int, int, str]:
    """Parse ``(E, K, H, I, label)`` from a HuggingFace model directory or ``config.json``."""
    import json
    p = Path(path_or_dir).expanduser()
    cfg_path = p / "config.json" if p.is_dir() else p
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        cfg = {**cfg, **cfg["text_config"]}
    E = cfg.get("num_experts") or cfg.get("n_routed_experts") or cfg.get("num_local_experts")
    K = cfg.get("num_experts_per_tok") or cfg.get("top_k") or cfg.get("moe_top_k")
    H = cfg.get("hidden_size")
    I = cfg.get("moe_intermediate_size") or cfg.get("intermediate_size")
    if not all(isinstance(v, int) and v > 0 for v in (E, K, H, I)):
        raise ValueError(f"Could not extract (E, K, H, I) from {cfg_path}: got E={E}, K={K}, H={H}, I={I}")
    label = str(cfg.get("model_type") or cfg_path.parent.name or "hf_moe")
    return int(E), int(K), int(H), int(I), label


def _resolve_shape_from_args(args) -> Tuple[int, int, int, int, str]:
    if getattr(args, "hf_config", None):
        return resolve_hf_moe_shape(args.hf_config)
    if getattr(args, "model", None):
        E, K, H, I = resolve_model_preset(args.model)
        return E, K, H, I, str(args.model)
    vals = (getattr(args, "num_experts", None), getattr(args, "top_k", None),
            getattr(args, "hidden_size", None), getattr(args, "intermediate_size", None))
    if all(v is not None for v in vals):
        E, K, H, I = (int(v) for v in vals)
        return E, K, H, I, f"E{E}_K{K}_H{H}_I{I}"
    raise ValueError(
        "Provide --model, --hf-config, or all four of "
        "--num-experts/--top-k/--hidden-size/--intermediate-size"
    )


def _phase_measurements(timer, arm_names: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Return one complete phase document per measured arm, failing closed on gaps."""
    keys = ("route_plan_us", "gemm1_us", "gemm2_us", "combine_us", "total_us")
    phases = getattr(timer, "last_phases", None)
    if phases is None or len(phases) != len(arm_names):
        raise RuntimeError("CDNA3 calibration requires one captured phase view per arm")
    out: Dict[str, Dict[str, float]] = {}
    for name, view in zip(arm_names, phases):
        if not isinstance(view, dict) or any(key not in view for key in keys):
            raise RuntimeError(f"CDNA3 calibration arm {name} has incomplete phase capture")
        vals = {key: float(view[key]) for key in keys}
        if any(not math.isfinite(value) or value < 0.0 for value in vals.values()) or vals["total_us"] <= 0.0:
            raise RuntimeError(f"CDNA3 calibration arm {name} has invalid phase capture: {vals}")
        out[name] = {key: round(value, 3) for key, value in vals.items()}
    return out


def worker(local_rank: int, args):
    import torch
    import torch.distributed as dist
    from weave_moe.utils.dist import init_dist
    from ..mega.workload import MoEWorkload, Timer, _all_reduce_scalar, _cos

    nprocs = int(getattr(args, "ep", None) or args.num_processes)
    rank, world, group = init_dist(local_rank, nprocs)
    hw = query_fingerprint(world)
    fam = hw.family
    from ..mega.precision import canonical_precision, check_shape_precision_supported
    E, K, H, I, model_label = _resolve_shape_from_args(args)
    prec_arg = getattr(args, "precision", None) or getattr(args, "mma_type", "auto")
    mma = (default_mma_type(fam) if prec_arg in (None, "", "auto")
           else canonical_precision(prec_arg))
    shape_err = check_shape_precision_supported(E, K, H, I, mma, fam, world)
    if shape_err:
        raise ValueError(f"Unsupported calibration shape/precision for {model_label}: {shape_err}")
    if args.hw_profile:
        hwp = cm.load_hw_profile(args.hw_profile)
    else:
        hwp = cm.find_hw_profile(hw.hw_id, override_dir=get_startup_env().costmodel_dir)
    row_bytes = act_row_bytes(H, mma)
    base: Dict[str, str] = {}
    variants = variants_roofline(fam, hw=hw, hwp=hwp, ep=world, row_bytes=row_bytes,
                                 only=args.only, mma_type=mma, model_dims=(E, K, H, I))

    n_candidates = len(variants)
    legal = []
    for v in variants:
        why = static_legal({**base, **v.env}, fam, ep=world, row_bytes=row_bytes, mma_type=mma,
                           num_experts=E, intermediate_hidden=I)
        if why:
            if rank == 0:
                print(f"[cm-calib] drop {v.name}: {why}")
        else:
            legal.append(v)
    variants = legal
    if not variants:
        raise ValueError(
            f"no candidate variant for E={E} K={K} H={H} I={I} mma={mma} ep={world}: "
            f"static_legal rejected all {n_candidates} candidates"
        )
    log = print if rank == 0 else (lambda *a, **k: None)
    s_max = args.buffer_s
    if fam == "cdna3":
        from ..backends.amd.runtime import AMDEP8Timer, AMDEP8Workload
        if world != 8:
            raise ValueError("cdna3 .co calibration requires EP8")
        wl = AMDEP8Workload(group, hw, E, K, H, I, mma, (s_max + world - 1) // world, seed=args.seed)
        timer = AMDEP8Timer(wl, rounds=args.rounds, capture_phases=True)
    else:
        wl = MoEWorkload(group, hw, E, K, H, I, mma, (s_max + world - 1) // world, seed=args.seed)
        timer = Timer(wl, "graph" if fam == "blackwell" else "eager", rounds=args.rounds)
    pts = design_roofline(E, K, world, s_max, mma_type=mma, family=fam)
    log(f"[cm-calib] {hw.hw_id} {model_label} design=roofline "
        f"variants={[v.name for v in variants]} points={len(pts)}")

    def set_point(p):
        topk, s, tag, seed = build_calibration_topk(p, E, K, world, seed=args.seed)
        ti = torch.as_tensor(topk, dtype=torch.int64)
        g = torch.Generator().manual_seed(seed)
        w = torch.softmax(torch.randn((s, K), generator=g, device="cpu"), dim=-1).float()
        timer.drop()
        wl.set_inputs(s, tag, topk=ti, weights=w)
        return topk, s

    # Guard: compile + accuracy of every variant on a mid-size point using explicit WeaveConfig.
    set_point(pts[len(pts) // 2])
    rows_ref = torch.arange(min(64, wl.tokens), device="cuda")
    ref = wl.reference_rows(rows_ref)
    if fam == "cdna3":
        wl.prebuild([{**base, **v.env} for v in variants], [v.name for v in variants])
    ok_vars, skipped = [], []
    for v in variants:
        cfg = WeaveConfig.from_env({**base, **v.env}, allow_extra=(fam == "cdna3"))
        ok, why = 1.0, ""
        try:
            wl.y.zero_()
            wl.launch(config=cfg)
            torch.cuda.synchronize()
            cos = _cos(wl.y[:rows_ref.numel()], ref)
            fin = bool(torch.isfinite(wl.y).all())
            dev_err = wl.device_error() if fam == "cdna3" else 0
            if not (fin and cos > args.cos_gate and dev_err == 0):
                ok, why = 0.0, f"accuracy cos={cos:.5f} finite={fin} device_error={dev_err}"
        except Exception as exc:
            ok, why = 0.0, f"{type(exc).__name__}: {str(exc)[:200]}"
        if _all_reduce_scalar(ok, "min", group) >= 1.0:
            ok_vars.append(v)
        else:
            skipped.append(dict(variant=v.name, reason=why or "failed on another rank"))
            log(f"[cm-calib]   skip {v.name}: {why}")
    variants = ok_vars
    if not variants:
        raise ValueError(
            f"no candidate variant survived compile/accuracy gate for "
            f"E={E} K={K} H={H} I={I} mma={mma} ep={world} (cos_gate={args.cos_gate}): "
            + "; ".join(f"{s['variant']}: {s['reason']}" for s in skipped)
        )
    all_bms = sorted(
        {int(v.block_m) for v in variants} | {v.bm2() for v in variants}
        | (set(CDNA3_ADAPTIVE_BMS) if fam == "cdna3" and any(_is_cdna3_adaptive(v) for v in variants) else set())
    )
    if fam == "cdna3":
        arms = [{**base, **v.env} for v in variants] + [dict(base), {}]
        arm_names = [v.name for v in variants] + ["hw_default", "compiled_default"]
        wl.prebuild(arms, arm_names)
    else:
        arms = [WeaveConfig.from_env({**base, **v.env}) for v in variants] + [WeaveConfig()]
        arm_names = [v.name for v in variants] + ["compiled_default"]

    # Measurements
    meas = []
    t_start = time.time()
    for p in pts:
        topk, s = set_point(p)
        times = timer.measure_set(arms)
        feats = cm.features_from_topk(topk, E, world, all_bms)
        feat = max(feats, key=lambda f: (f["rows"], f.get("r_in", 0), f.get("hot_rows", 0),
                                         sum(f["k_tiles"].values())))
        row = dict(p, S=s, feat=feat, us={n: round(t, 3) for n, t in zip(arm_names, times)})
        if fam == "cdna3":
            row["phases"] = _phase_measurements(timer, arm_names)
        meas.append(row)
        log(f"[cm-calib] {p['kind']:12s} a={p.get('a', 0):4d} S={s:6d} " +
            " ".join(f"{n}={t:8.1f}" for n, t in zip(arm_names, times)))

    # Fit (single canonical roofline model)
    legacy_adaptive = [v for v in variants if not getattr(v, "adaptive_plan", False)]
    adaptive_fit = select_cdna3_adaptive_bm(legacy_adaptive, meas) if fam == "cdna3" else None
    flat_vars = None
    cm.fit_roofline_group(variants, meas, flat_variants=flat_vars,
                          family=fam, model_dims=(E, K, H, I))
    for v in variants:
        log(f"[cm-calib] fit {v.name:14s} BM={v.block_m:3d}/{v.bm2():3d} "
            f"T0={v.t0_us:6.2f} tau={v.tau_us:6.3f} tx1={v.tau_extra_us:6.3f} "
            f"gam={v.gamma_us*1e3:5.2f}ns psi={v.psi_us*1e3:5.2f}ns dup={v.dup_us*1e3:5.2f}ns "
            f"imb={v.imbal_us*1e3:5.2f}ns hot={v.hot_us*1e3:5.2f}ns flat={v.flat_us*1e3:5.2f}ns "
            f"cr={v.comp_row_us*1e3:5.2f}ns span={v.span_us:5.2f} "
            f"reg={v.regime_max_load:4.1f} inv_p={v.overlap_inv_p:.2f} rms={v.fit['rms_rel']*100:4.2f}%")
    if rank == 0:
        if mma == "fp4xfp4":
            we = 3 * H * I * (0.5 + 1 / 16)
        elif mma == "bf16":
            we = 3 * H * I * 2.0
        elif fam == "blackwell":
            we = 3 * H * I * (0.5 + 1 / 32)
        else:
            we = 3 * H * I * (1 + 4 / 128 / 128)
        method = dict(
            design="roofline", points=meas, skipped=skipped, timing=timer.mode, rounds=args.rounds,
            weight_pass_lower_bound_us=(round(we / (hwp.b_hbm_gbps * 1e3), 4) if hwp else None),
            # provenance label only: basename, never a host-specific absolute path
            hw_profile=(Path(args.hw_profile).name if args.hw_profile else ""),
            wall_s=round(time.time() - t_start, 1),
            created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            base_env_policy="empty (comm knobs are per-step variants)",
            **l0_comm_bounds(hwp, H, mma_type=mma),
        )
        if fam == "cdna3":
            method["runtime"] = "precompiled gfx942 .co; immutable content-keyed artifacts"
            if adaptive_fit is not None:
                method["adaptive_candidate"] = adaptive_fit
            plan_names = [v.name for v in variants if getattr(v, "adaptive_plan", False)]
            if plan_names:
                method["adaptive_plan_variants"] = plan_names
                method["adaptive_plan_rule"] = (
                    "inner BM<=64 MFMA loop (k_tiles[64]) + greedy tile ladder "
                    "(plan_tiles from direct_gather_and_greedy_tiles.hpp) + per-rank comp_row_us "
                    "+ Graham single-CU straggler span_us + global combine mean_rows")
            method["amd_artifacts"] = {name: wl.artifacts[name] for name in arm_names}
        prof = cm.OpProfile(
            hw_id=hw.hw_id,
            model=dict(E=E, K=K, H=H, I=I, shared=0, mma_type=mma, ep=world,
                       kernel_base=buffer_kernel_base(wl.buffer)),
            base_env=base, variants=variants, method=method)
        startup = get_startup_env()
        out = Path(args.out) if args.out else cm.op_profile_path(
            hw.hw_id, E, K, H, I, 0, mma,
            override_file=startup.costmodel_file, override_dir=startup.costmodel_dir)
        cm.save_json(prof.to_dict(), out)
        log(f"[cm-calib] wrote {out}")
    dist.barrier(group=group)
    del wl
    dist.destroy_process_group()
