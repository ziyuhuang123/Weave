#!/usr/bin/env python3
"""Post-install verification harness for a pip-installed ``weave-moe`` package.

Designed to be run from outside the source tree (e.g. ``cwd=/tmp``) inside a
fresh virtual environment where ``weave-moe`` was installed from either an sdist
or a wheel.

Checks performed:
  1. ``import weave_moe`` resolves inside ``--venv-root`` (not a source checkout)
     and loads ``weave_moe._C`` (CUDA) or the ROCm stub (AMD).
  2. ``weave-moe info --ep <EP>`` exits 0, reports a sanitized public GPU
     fingerprint, and lists the package-bundled profiles.
  3. ``weave-moe select`` matches a package-bundled OpProfile even when
     ``WEAVE_COSTMODEL_DIR`` points to an empty directory.
  3b. ``weave-moe explain`` reproduces that selection from a routing preview and
     reports the physical term decomposition, bottleneck and candidate ranking
     (CPU only: no GPU is used for this check).
  4. ``weave-moe hwprobe --ep <EP>`` compiles and runs the hardware probe and
     emits a valid ``weave_costmodel_hw/v1`` profile.
  5. A real-shape multi-GPU ``weave_mega_moe`` launch (default: Qwen3.5-35B-A3B,
     E=256 K=8 H=2048 I=512, S_global=1024) matches the bundled profile
     (``source == "costmodel"``, profile under ``--venv-root``) and passes
     numerical verification (min cosine similarity > 0.99 across all ranks vs
     an independent FP32 reference).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional


_BOTTLENECKS = {
    "compute", "communicate", "balanced",
    "compute_bound", "communicate_bound", "balanced_bound",
    "launch_bound", "memory_bound",
}


def slot_ok(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0
    )


def _path_in_venv(path_str: Any, venv_root: str) -> bool:
    raw = str(path_str or "").strip()
    if not raw or not venv_root:
        return False
    try:
        p = Path(raw)
        if not p.is_file():
            return False
        return p.resolve().is_relative_to(Path(venv_root).resolve())
    except (OSError, ValueError):
        return False


def _validate_explain_doc(
    exp_doc: Dict[str, Any],
    venv_root: str,
    *,
    expected_hw_id: Optional[str] = None,
):
    """Validate a ``weave-moe explain --json`` document (hwmodel or legacy OpProfile)."""
    sel_raw = exp_doc.get("selected")
    if isinstance(sel_raw, dict) and "hardware" in exp_doc and "routing" in exp_doc:
        sel = sel_raw
        hardware = exp_doc.get("hardware") or {}
        routing = exp_doc.get("routing") or {}
        model = exp_doc.get("model") or {}
        decision = exp_doc.get("decision") or {}
        names = [c.get("name") for c in exp_doc.get("candidates", [])]
        ep = int(model.get("ep", 0) or 0)
        recv = routing.get("recv_rows_per_rank") or []
        active = routing.get("active_experts_per_rank") or []
        pu = sel.get("predicted_us")
        bottleneck = sel.get("bottleneck")
        profile_path = decision.get("profile_path", "")
        hw_id = str(hardware.get("hw_id", "") or "")
        hw_ok = bool(hw_id) if expected_hw_id is None else (hw_id == expected_hw_id)
        ok = bool(
            sel.get("name") in names
            and slot_ok(pu)
            and bottleneck in _BOTTLENECKS
            and decision.get("source") == "hwmodel"
            and hw_ok
            and ep > 0
            and len(recv) == ep
            and len(active) == ep
            and _path_in_venv(profile_path, venv_root)
            and not bool(decision.get("no_plan"))
        )
        return ok, {
            "schema": "weave_hwmodel_explanation/v1",
            "selected": sel.get("name"),
            "decision": decision.get("source"),
            "bottleneck": bottleneck,
            "predicted_us": pu,
        }
    names = [v["name"] for v in exp_doc.get("variants", [])]
    terms = next(
        (v["terms"] for v in exp_doc.get("variants", []) if v["name"] == exp_doc.get("selected")),
        {},
    )
    ok = bool(
        exp_doc.get("schema") == "weave_selection_explanation/v1"
        and exp_doc.get("selected") in names
        and len(exp_doc.get("features", [])) == int(exp_doc["model"]["ep"])
        and slot_ok(terms.get("compute_us"))
        and slot_ok(terms.get("communicate_us"))
        and terms.get("bottleneck") in ("compute", "communicate", "balanced")
        and _path_in_venv(exp_doc.get("profile", ""), venv_root)
    )
    return ok, {
        "schema": exp_doc.get("schema"),
        "selected": exp_doc.get("selected"),
        "decision": exp_doc.get("decision"),
        "bottleneck": terms.get("bottleneck"),
        "predicted_us": exp_doc.get("predicted_us"),
    }


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _detect_platform() -> str:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA or ROCm GPU device available")
    if getattr(getattr(torch, "version", None), "hip", None):
        return "gfx942"
    major, _minor = torch.cuda.get_device_capability(0)
    if major == 10:
        return "sm100"
    if major == 9:
        return "sm90"
    raise RuntimeError(f"Unsupported GPU compute capability major={major}")


def _quantize_block_fp8(w, fp8_dtype, fp8_max: float):
    g, n, k = w.shape
    w_view = w.float().view(g, n // 128, 128, k // 128, 128)
    amax = w_view.abs().amax(dim=(-1, -3)).clamp_min(1e-4)
    sf = (amax / fp8_max).contiguous()
    w_q = (w_view / sf.unsqueeze(-1).unsqueeze(-3)).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    return w_q.view(g, n, k).contiguous(), sf


def _dequant_block_fp8(w_fp8, sf):
    g, n, k = w_fp8.shape
    return (
        w_fp8.float().view(g, n // 128, 128, k // 128, 128)
        * sf.float().unsqueeze(-1).unsqueeze(-3)
    ).view(g, n, k)


def _dequant_act_fp8(x_fp8, sf):
    m, h = x_fp8.shape
    return (x_fp8.float().view(m, h // 128, 128) * sf.float().unsqueeze(-1)).view(m, h)


def _dequant_mxfp4_group(w_bf16):
    import torch
    from weave_moe.utils.math import per_token_cast_to_fp4

    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32, device=w_bf16.device,
    )
    g, n, k = w_bf16.shape
    out = torch.empty((g, n, k), dtype=torch.float32, device=w_bf16.device)
    for e in range(g):
        q, sf = per_token_cast_to_fp4(
            w_bf16[e].float(), use_ue8m0=True, gran_k=32, use_packed_ue8m0=False,
        )
        qb = q.view(torch.uint8)
        lo = lut[(qb & 0x0F).long()]
        hi = lut[((qb >> 4) & 0x0F).long()]
        vals = torch.stack((lo, hi), dim=-1).view(n, k // 32, 32)
        out[e] = (vals * sf.float().unsqueeze(-1)).view(n, k)
    return out


def _reference_moe_ep(
    x_f32_local, topk_idx_local, topk_w_local,
    w13_f32_local, w2_f32_local,
    rank: int, world: int, group, num_experts: int, hidden: int, inter: int,
):
    import torch
    import torch.distributed as dist

    t_local = int(x_f32_local.shape[0])
    epr = num_experts // world

    x_list = [torch.empty_like(x_f32_local) for _ in range(world)]
    idx_list = [torch.empty_like(topk_idx_local) for _ in range(world)]
    w_list = [torch.empty_like(topk_w_local) for _ in range(world)]
    dist.all_gather(x_list, x_f32_local, group=group)
    dist.all_gather(idx_list, topk_idx_local, group=group)
    dist.all_gather(w_list, topk_w_local, group=group)

    x_all = torch.cat(x_list, dim=0)
    idx_all = torch.cat(idx_list, dim=0)
    tw_all = torch.cat(w_list, dim=0)
    s_global = int(x_all.shape[0])

    partial = torch.zeros((s_global, hidden), dtype=torch.float32, device=x_all.device)
    e_lo = rank * epr

    for lid in range(epr):
        ge = e_lo + lid
        mask = (idx_all == ge)
        if not bool(mask.any()):
            continue
        tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
        x_sel = x_all[tok_ids]
        rw = tw_all[tok_ids, slot_ids].float().unsqueeze(1)
        gu = x_sel @ w13_f32_local[lid].T
        act = torch.nn.functional.silu(gu[:, :inter]) * gu[:, inter:]
        out = (act @ w2_f32_local[lid].T) * rw
        partial.index_add_(0, tok_ids, out)

    dist.all_reduce(partial, op=dist.ReduceOp.SUM, group=group)
    lo, hi = rank * t_local, (rank + 1) * t_local
    return partial[lo:hi].contiguous()


def _ep_worker(rank: int, cfg: Dict[str, Any]) -> None:
    import torch
    import torch.distributed as dist

    world = int(cfg["ep"])
    platform = str(cfg["platform"])
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(cfg["port"])
    os.environ["WEAVE_COSTMODEL_DIR"] = str(cfg["empty_cm_dir"])
    for k in ("WEAVE_COSTMODEL_FILE", "WEAVE_COSTMODEL", "WEAVE_COSTMODEL_LAG"):
        os.environ.pop(k, None)

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{cfg['port']}",
        rank=rank,
        world_size=world,
    )
    group = dist.group.WORLD

    import weave_moe

    E, K, H, I = int(cfg["E"]), int(cfg["K"]), int(cfg["H"]), int(cfg["I"])
    t_local = int(cfg["tokens_per_rank"])
    epr = E // world
    precision = "fp8xfp4" if platform == "sm100" else "fp8xfp8"

    buf = weave_moe.allocate_symm_buffer(
        group,
        num_experts=E,
        num_max_tokens_per_rank=t_local,
        num_topk=K,
        hidden_size=H,
        intermediate_size=I,
        precision_mode=precision,
    )

    gen = torch.Generator(device="cpu").manual_seed(20261202 + rank * 131)
    w13_bf16 = (torch.randn((epr, 2 * I, H), generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16).to(device)
    w2_bf16 = (torch.randn((epr, H, I), generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16).to(device)

    if platform == "sm100":
        tw = weave_moe.transform_moe_weights(
            w13_bf16, w2_bf16, sym_buffer=buf, weight_format="fp4",
        )
        # Compare against the dequantized MXFP4 weights (matching the FP8xFP8 branch below),
        # so the >0.99 cosine gate verifies kernel numerical accuracy rather than E2M1 quant loss.
        w13_f32_ref = _dequant_mxfp4_group(w13_bf16)
        w2_f32_ref = _dequant_mxfp4_group(w2_bf16)
    else:
        is_rocm = platform == "gfx942"
        fp8_dtype = torch.float8_e4m3fnuz if is_rocm else torch.float8_e4m3fn
        fp8_max = 240.0 if is_rocm else 448.0
        w13_fp8, s13 = _quantize_block_fp8(w13_bf16, fp8_dtype, fp8_max)
        w2_fp8, s2 = _quantize_block_fp8(w2_bf16, fp8_dtype, fp8_max)
        tw = weave_moe.transform_moe_weights(
            w13_fp8, w2_fp8, w13_scale=s13, w2_scale=s2, sym_buffer=buf,
        )
        w13_f32_ref = _dequant_block_fp8(w13_fp8, s13)
        w2_f32_ref = _dequant_block_fp8(w2_fp8, s2)

    x_bf16 = (torch.randn((t_local, H), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16).to(device)
    scores = torch.randn((t_local, E), generator=gen, dtype=torch.float32)
    topk_vals, topk_idx_cpu = torch.topk(scores, k=K, dim=1)
    topk_idx = topk_idx_cpu.to(torch.int32).to(device).contiguous()
    topk_weights = torch.softmax(topk_vals, dim=1).to(torch.float16).to(torch.float32).to(device).contiguous()

    y = torch.zeros((t_local, H), dtype=torch.bfloat16, device=device)

    t0 = time.time()
    for _step in range(2):
        y.zero_()
        weave_moe.weave_mega_moe(
            y, tw, sym_buffer=buf,
            hidden_states=x_bf16, topk_idx=topk_idx, topk_weights=topk_weights,
            site=0,
        )
        torch.cuda.synchronize(device)
    wall_s = time.time() - t0

    sel = buf.last_selection
    dev_err = int(buf._inner.runtime.device_error()) if platform == "gfx942" else 0
    finite_ok = bool(torch.isfinite(y).all().item())

    x_f32_ref = (
        x_bf16.float().contiguous()
        if platform == "sm100"
        else _dequant_act_fp8(buf.x[:t_local], buf.x_sf[:t_local]).contiguous()
    )
    ref = _reference_moe_ep(
        x_f32_ref, buf.topk_idx[:t_local], buf.topk_weights[:t_local],
        w13_f32_ref, w2_f32_ref,
        rank, world, group, E, H, I,
    )
    yf = y.float().reshape(-1)
    rf = ref.float().reshape(-1)
    cos = float(torch.nn.functional.cosine_similarity(yf.unsqueeze(0), rf.unsqueeze(0)).item())
    rel_l2 = float((torch.linalg.norm(yf - rf) / torch.linalg.norm(rf).clamp_min(1e-12)).item())

    all_info = [None] * world
    local_info = {
        "rank": rank,
        "cos": cos,
        "rel_l2": rel_l2,
        "finite": finite_ok,
        "device_error": dev_err,
        "source": getattr(sel, "source", None),
        "variant": getattr(sel, "variant", None),
        "profile_path": getattr(sel, "profile_path", None),
        "predicted_us": getattr(sel, "predicted_us", None),
        "wall_s": round(wall_s, 2),
        "weave_moe_file": weave_moe.__file__,
    }
    dist.all_gather_object(all_info, local_info, group=group)

    if rank == 0:
        min_cos = min(r["cos"] for r in all_info)
        max_rel_l2 = max(r["rel_l2"] for r in all_info)
        all_finite = all(r["finite"] for r in all_info)
        all_err0 = all(r["device_error"] == 0 for r in all_info)
        sources = sorted({r["source"] for r in all_info})
        variants = sorted({r["variant"] for r in all_info})
        profiles = sorted({str(r["profile_path"]) for r in all_info})
        venv_root = str(Path(cfg["venv_root"]).resolve())
        require_bundled = bool(cfg.get("require_bundled_profile", True))
        profile_in_venv = all(
            p.startswith(venv_root) and (
                "weave_moe/mega/profiles/op__" in p.replace("\\", "/")
                or "weave_moe/mega/profiles/hwmodel__" in p.replace("\\", "/")
                or "weave_moe/mega/profiles/measured__" in p.replace("\\", "/")
            )
            for p in profiles
        )
        # The shipped measured tables / hwmodels are part of the wheel and outrank the
        # fitted cost model, so the selection source is "measured*" or "hwmodel".
        # This gate means "a bundled profile in the venv drove the launch".
        bundle_sources = {"costmodel", "hwmodel", "measured", "measured_decode",
                          "measured_nosample", "measured_default"}
        profile_ok = (all(s in bundle_sources for s in sources)
                      and len(variants) == 1 and profile_in_venv) if require_bundled else True
        ok = bool(min_cos > 0.99 and all_finite and all_err0 and profile_ok)
        result = {
            "ok": ok,
            "platform": platform,
            "shape": {"E": E, "K": K, "H": H, "I": I, "ep": world, "S_global": t_local * world, "precision": precision},
            "min_cos": round(min_cos, 6),
            "max_rel_l2": round(max_rel_l2, 6),
            "all_finite": all_finite,
            "all_device_error_zero": all_err0,
            "sources": sources,
            "variants": variants,
            "profiles": profiles,
            "profile_in_venv": profile_in_venv,
            "wall_s": round(wall_s, 2),
            "per_rank": all_info,
        }
        Path(cfg["ep_out"]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    buf.destroy()
    dist.barrier(group=group)
    dist.destroy_process_group()


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--platform", choices=("auto", "sm100", "sm90", "gfx942", "h20", "amd"), default="auto")
    ap.add_argument("--venv-root", required=True, help="Root of the fresh virtual environment under test")
    ap.add_argument("--label", default="verify", help="Short label recorded in the JSON report")
    ap.add_argument("--out", required=True, help="Path to write JSON verification report")
    ap.add_argument("--ep", type=int, default=0, help="EP size (default: 4 on sm100, 8 on sm90/gfx942)")
    ap.add_argument("--tokens-per-rank", type=int, default=128)
    ap.add_argument("--skip-hwprobe", action="store_true")
    ap.add_argument("--skip-gpu", action="store_true", help="Run CPU/import/info/select checks only")
    ap.add_argument("--hw-out", default=None)
    args = ap.parse_args(argv)

    venv_root = Path(args.venv_root).resolve()
    weave_cli = venv_root / "bin" / "weave-moe"
    if not weave_cli.is_file():
        raise SystemExit(f"CLI entry point missing: {weave_cli}")

    os.chdir("/tmp")

    alias = {"h20": "sm90", "amd": "gfx942"}
    platform = alias.get(args.platform, args.platform)
    if platform == "auto":
        platform = _detect_platform()
    ep = int(args.ep) if args.ep > 0 else (4 if platform == "sm100" else 8)

    report: Dict[str, Any] = {
        "label": args.label,
        "platform": platform,
        "ep": ep,
        "venv_root": str(venv_root),
        "python": sys.executable,
        "cwd": os.getcwd(),
    }

    # 1. Import check
    import torch
    import weave_moe

    wm_file = str(Path(weave_moe.__file__).resolve())
    in_venv = wm_file.startswith(str(venv_root))
    is_rocm = bool(getattr(getattr(torch, "version", None), "hip", None))
    ext_ok = (
        (weave_moe._HAS_CUDA_EXT is False and bool(getattr(weave_moe._C, "_weave_rocm_stub", False)))
        if platform == "gfx942"
        else (weave_moe._HAS_CUDA_EXT is True)
    )
    report["import"] = {
        "ok": bool(in_venv and weave_moe.__version__ == "0.1.0" and ext_ok),
        "version": weave_moe.__version__,
        "file": wm_file,
        "in_venv": in_venv,
        "has_cuda_ext": bool(weave_moe._HAS_CUDA_EXT),
        "is_rocm": is_rocm,
        "torch_version": torch.__version__,
    }
    assert report["import"]["ok"], f"import check failed: {report['import']}"

    with tempfile.TemporaryDirectory(prefix="wv_empty_cm_") as empty_cm_dir:
        env_clean = dict(os.environ)
        env_clean["WEAVE_COSTMODEL_DIR"] = empty_cm_dir
        for k in ("WEAVE_COSTMODEL_FILE", "WEAVE_COSTMODEL", "WEAVE_COSTMODEL_LAG"):
            env_clean.pop(k, None)

        # 2. weave-moe info
        p_info = subprocess.run(
            [str(weave_cli), "info", "--ep", str(ep)],
            cwd="/tmp", env=env_clean, capture_output=True, text=True, timeout=120,
        )
        assert p_info.returncode == 0, f"weave-moe info failed: {p_info.stderr}\n{p_info.stdout}"
        info_doc = json.loads(p_info.stdout)
        gpu_hw_id = str((info_doc.get("gpu") or {}).get("hw_id", ""))
        matched = {
            key: [
                p for p in (info_doc.get("profiles") or {}).get(key, [])
                if gpu_hw_id and gpu_hw_id in p and _path_in_venv(p, str(venv_root))
            ]
            for key in ("hw", "gemm", "hwmodel", "op")
        }
        bundled_hw_ids = {
            p.name.split("__")[1]
            for pat in ("hwmodel__*.json", "op__*.json")
            for p in weave_moe.costmodel.bundled_dir().glob(pat)
        }
        bundled_expected = gpu_hw_id in bundled_hw_ids
        report["bundled_hw_ids"] = sorted(bundled_hw_ids)
        has_bundled = len(matched["hwmodel"]) >= 1 or len(matched["op"]) >= 6
        report["info"] = {
            "ok": bool(
                info_doc.get("package") == "weave-moe"
                and bool(gpu_hw_id)
                and (has_bundled if bundled_expected else True)
            ),
            "hw_id": gpu_hw_id,
            "device_name": (info_doc.get("gpu") or {}).get("device_name"),
            "cuda_extension_loaded": info_doc.get("cuda_extension_loaded"),
            "matched_bundled_hw": len(matched["hw"]),
            "matched_bundled_gemm": len(matched["gemm"]),
            "matched_bundled_hwmodel": len(matched["hwmodel"]),
            "matched_bundled_ops": len(matched["op"]),
            "toolchains": info_doc.get("toolchains"),
        }
        assert report["info"]["ok"], f"info check failed: {report['info']}"

        # 3. weave-moe select (bundled profile match check when hardware has bundled profiles)
        if bundled_expected:
            p_sel = subprocess.run(
                [str(weave_cli), "select", "--model", "qwen3.5-35b", "--ep", str(ep), "--tokens", "1024"],
                cwd="/tmp", env=env_clean, capture_output=True, text=True, timeout=120,
            )
            assert p_sel.returncode == 0, f"weave-moe select failed: {p_sel.stderr}\n{p_sel.stdout}"
            sel_doc = json.loads(p_sel.stdout)
            report["select"] = {
                "ok": bool(
                    sel_doc.get("hw_id") == gpu_hw_id
                    and _path_in_venv(sel_doc.get("profile", ""), str(venv_root))
                    and bool(sel_doc.get("selected_variant"))
                    and slot_ok(sel_doc.get("predicted_us"))
                ),
                "hw_id": sel_doc.get("hw_id"),
                "profile": sel_doc.get("profile"),
                "selected_variant": sel_doc.get("selected_variant"),
                "predicted_us": sel_doc.get("predicted_us"),
            }
            assert report["select"]["ok"], f"select check failed: {report['select']}"
        else:
            report["select"] = {"ok": True, "skipped": f"no bundled profile expected for {gpu_hw_id}"}

        # 3b. weave-moe explain (CPU-only: routing preview -> physical terms)
        if bundled_expected:
            p_exp = subprocess.run(
                [str(weave_cli), "explain", "--model", "qwen3.5-35b", "--ep", str(ep),
                 "--tokens", "1024", "--routing", "zipf:1.2", "--json"],
                cwd="/tmp", env=env_clean, capture_output=True, text=True, timeout=120,
            )
            assert p_exp.returncode == 0, (
                f"weave-moe explain failed: {p_exp.stderr[-2000:]}\n{p_exp.stdout[-2000:]}")
            exp_doc = json.loads(p_exp.stdout)
            ok, detail = _validate_explain_doc(exp_doc, str(venv_root), expected_hw_id=gpu_hw_id)
            report["explain"] = {
                "ok": bool(ok),
                "selected": detail.get("selected"),
                "decision": detail.get("decision"),
                "bottleneck": detail.get("bottleneck"),
                "predicted_us": detail.get("predicted_us"),
                "schema": detail.get("schema"),
            }
            assert report["explain"]["ok"], f"explain check failed: {report['explain']}"
        else:
            report["explain"] = {"ok": True, "skipped": f"no bundled profile expected for {gpu_hw_id}"}

        if not args.skip_gpu:
            # 4. weave-moe hwprobe
            if not args.skip_hwprobe:
                hw_out = Path(args.hw_out) if args.hw_out else Path(empty_cm_dir) / f"hw_{args.label}.json"
                p_hw = subprocess.run(
                    [str(weave_cli), "hwprobe", "--ep", str(ep), "--out", str(hw_out)],
                    cwd="/tmp", env=env_clean, capture_output=True, text=True, timeout=600,
                )
                assert p_hw.returncode == 0, (
                    f"weave-moe hwprobe failed (rc={p_hw.returncode}): "
                    f"{p_hw.stderr[-2000:]}\n{p_hw.stdout[-2000:]}"
                )
                hw_summary = json.loads(p_hw.stdout.strip().splitlines()[-1])
                hw_doc = json.loads(hw_out.read_text(encoding="utf-8"))
                report["hwprobe"] = {
                    "ok": bool(
                        hw_doc.get("hw_id") == gpu_hw_id
                        and float(hw_doc.get("b_hbm_gbps", 0)) > 0
                        and float(hw_doc.get("l_flag_us", 0)) > 0
                    ),
                    "hw_id": hw_doc.get("hw_id"),
                    "device": hw_doc.get("source", {}).get("device"),
                    "b_hbm_gbps": hw_doc.get("b_hbm_gbps"),
                    "b_copy_gbps": hw_doc.get("b_copy_gbps"),
                    "l_peer_us": hw_doc.get("l_peer_us"),
                    "l_flag_us": hw_doc.get("l_flag_us"),
                    "summary": hw_summary,
                }
                assert report["hwprobe"]["ok"], f"hwprobe check failed: {report['hwprobe']}"

            # 5. Real-shape EP weave_mega_moe
            ep_out = Path(empty_cm_dir) / "ep_result.json"
            worker_cfg = {
                "platform": platform,
                "ep": ep,
                "port": _find_free_port(),
                "empty_cm_dir": empty_cm_dir,
                "venv_root": str(venv_root),
                "ep_out": str(ep_out),
                "require_bundled_profile": bundled_expected,
                "E": 256,
                "K": 8,
                "H": 2048,
                "I": 512,
                "tokens_per_rank": int(args.tokens_per_rank),
            }
            import torch.multiprocessing as mp
            mp.spawn(_ep_worker, args=(worker_cfg,), nprocs=ep, join=True)
            ep_doc = json.loads(ep_out.read_text(encoding="utf-8"))
            report["ep_mega_moe"] = ep_doc
            assert ep_doc["ok"], f"ep weave_mega_moe failed: {json.dumps(ep_doc, indent=2)}"

    checks = [report["import"]["ok"], report["info"]["ok"], report["select"]["ok"]]
    if not args.skip_gpu:
        if not args.skip_hwprobe:
            checks.append(report["hwprobe"]["ok"])
        checks.append(report["ep_mega_moe"]["ok"])
    report["ok"] = all(checks)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "ep_mega_moe"}
    if "ep_mega_moe" in report:
        summary["ep_mega_moe"] = {k: v for k, v in report["ep_mega_moe"].items() if k != "per_rank"}
    print(json.dumps(summary, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
