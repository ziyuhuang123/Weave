"""Unified ``weave-moe`` command-line interface.

Subcommands:
    weave-moe hwprobe      ...   Run L0 hardware microbenchmark probe
    weave-moe calibrate    ...   Run L1 per-variant roofline calibration
    weave-moe recalibrate  ...   Run resumable L0/L1/holdout/report/bundle pipeline
    weave-moe select       ...   Offline L2 variant selection preview
    weave-moe explain      ...   Explain one selection: terms, bottleneck, margin
    weave-moe info               Inspect version, GPU fingerprint, toolchains, and profiles
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence

from .__version__ import __version__
from ._cli_explain import (
    _cmd_explain,
    _explain_via_op_profile as _explain_via_op_profile,
    _is_synthetic_routing as _is_synthetic_routing,
    _load_routing_arg as _load_routing_arg,
    _synthetic_routing_vec as _synthetic_routing_vec,
)
from .costmodel import calibrate as _calib
from .costmodel import hwprobe as _hwprobe
from .costmodel import model as _cm
from .mega import config as _cfg
from .mega import fingerprint as _fp
from .mega import precision as _precision


def _cmd_info(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="weave-moe info", description="Show Weave MoE environment and cached profiles.")
    ap.add_argument("--ep", type=int, default=4, help="EP size used to display the hardware fingerprint (default: 4)")
    args = ap.parse_args(argv)

    startup = _cfg.get_startup_env()
    dirs = _cm.search_dirs(startup.costmodel_dir)
    info: Dict[str, Any] = {
        "package": "weave-moe",
        "module": "weave_moe",
        "version": __version__,
        "cache_root": str(_cm.default_cache_root()),
        "jit_cache_dir": os.environ.get("WEAVE_JIT_CACHE_DIR", str(_cm.default_cache_root() / "jit")),
        "costmodel_dir": str(_cm.default_dir(startup.costmodel_dir)),
        "bundled_profiles_dir": str(_cm.bundled_dir()),
        "search_dirs": [str(d) for d in dirs],
        "toolchains": {
            "nvcc": shutil.which(os.environ.get("NVCC", "nvcc")),
            "hipcc": shutil.which(os.environ.get("HIPCC", "hipcc")),
        },
        "cuda_extension_loaded": False,
        "gpu": None,
        "profiles": {"hw": [], "gemm": [], "hwmodel": [], "op": []},
    }
    import weave_moe as wm
    info["cuda_extension_loaded"] = bool(getattr(wm, "_HAS_CUDA_EXT", False))

    try:
        import torch
        if torch.cuda.is_available():
            fp = _fp.query_fingerprint(args.ep)
            info["gpu"] = fp.to_dict()
            info["gpu"]["device_count"] = int(torch.cuda.device_count())
            info["gpu"]["hip_version"] = getattr(torch.version, "hip", None)
            info["gpu"]["cuda_version"] = getattr(torch.version, "cuda", None)
    except Exception as exc:
        info["gpu_probe_error"] = str(exc)

    seen = {"hw": set(), "gemm": set(), "hwmodel": set(), "op": set()}
    for d in dirs:
        if not d.is_dir():
            continue
        for key, pat in (("hw", "hw__*.json"), ("gemm", "gemm__*.json"),
                         ("hwmodel", "hwmodel__*.json"), ("op", "op__*.json")):
            for p in sorted(d.glob(pat)):
                if p.name not in seen[key]:
                    seen[key].add(p.name)
                    info["profiles"][key].append(str(p))

    print(json.dumps(info, indent=2))
    return 0


def _cmd_select(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="weave-moe select",
        description="Offline L2 cost-model selection preview without launching multi-GPU kernels.",
    )
    ap.add_argument("--model", default=None, help="model preset name")
    ap.add_argument("--hf-config", default=None, help="HuggingFace model directory or config.json")
    ap.add_argument("--num-experts", type=int, default=None)
    ap.add_argument("--top-k", "--num-topk", dest="top_k", type=int, default=None)
    ap.add_argument("--hidden-size", "--hidden", dest="hidden_size", type=int, default=None)
    ap.add_argument("--intermediate-size", "--intermediate-hidden", dest="intermediate_size", type=int, default=None)
    ap.add_argument("--precision", default="auto")
    ap.add_argument("--ep", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=4096, help="global token count S_global")
    ap.add_argument("--routing", default="uniform", help="uniform | concentrated")
    ap.add_argument("--profile", default=None, help="explicit path to an op__*.json profile")
    ap.add_argument("--hw-id", default=None, help="explicit hw_id override for offline lookup")
    ap.add_argument("--kernel-base", default=None, help="kernel base (v1 | v2) for hwmodel lookup")
    args = ap.parse_args(argv)

    startup = _cfg.get_startup_env()
    if args.profile:
        prof = _cm.load_op_profile(args.profile)
        m = prof.model
        E, K, H, I = int(m["E"]), int(m["K"]), int(m["H"]), int(m["I"])
        ep = int(m.get("ep", args.ep))
        mma = str(m.get("mma_type", "fp8xfp4"))
        profile_path = str(args.profile)
    else:
        E, K, H, I, _ = _calib._resolve_shape_from_args(args)
        ep = int(args.ep)
        hw_id = args.hw_id
        fam = "blackwell"
        if not hw_id:
            try:
                fp = _fp.query_fingerprint(ep)
                hw_id = fp.hw_id
                fam = fp.family or "blackwell"
            except Exception as exc:
                raise SystemExit(f"Cannot query local GPU ({exc}); pass --profile or --hw-id") from exc
        else:
            if hw_id.startswith("sm90"):
                fam = "hopper"
            elif hw_id.startswith("gfx942"):
                fam = "cdna3"
        mma = (
            _fp.default_mma_type(fam)
            if args.precision in ("", "auto")
            else _precision.canonical_precision(args.precision)
        )
        p = _cm.find_op_profile_path(
            hw_id, E, K, H, I, 0, mma,
            override_file=startup.costmodel_file, override_dir=startup.costmodel_dir)
        if p is not None:
            prof = _cm.load_op_profile(p)
            profile_path = str(p)
        else:
            # Clean V5 hardware-model profile path (no legacy op__ calibration needed).
            kb = args.kernel_base
            if kb is None:
                if fam == "blackwell" and mma == "fp8xfp4":
                    kb = "v2"
                elif fam == "hopper" and ep in (2, 4):
                    kb = "v1"
            doc = _cm.load_deploy_doc(hw_id, mma, override_dir=startup.costmodel_dir,
                                      kernel_base=kb)
            doc_path = _cm.deploy_doc_path(hw_id, mma, override_dir=startup.costmodel_dir,
                                           kernel_base=kb)
            if doc is None:
                raise SystemExit(
                    f"No OpProfile or hardware-model doc found for hw_id={hw_id!r}, "
                    f"E={E}, K={K}, H={H}, I={I}, mma={mma}. "
                    f"Searched: {[str(d) for d in _cm.search_dirs(startup.costmodel_dir)]}"
                )
            hw = _cm.find_hw_profile(hw_id, override_dir=startup.costmodel_dir)
            if hw is None or not (0 < ep <= 64) or E % ep:
                raise SystemExit(f"Cannot build selector table for hw_id={hw_id!r}, ep={ep}")
            hp = _cm.HwParams.from_dict(doc)
            dims = dict(E=E, K=K, H=H, I=I, mma_type=mma, ep=ep,
                        kernel_base=str(doc.get("kernel_base", "v1") or "v1"))
            variants = _cm.filter_legal_variants(_cm.variants_from_doc(doc), dims, hw.family)
            if not variants:
                raise SystemExit(f"No legal variants for hw_id={hw_id!r}, mma={mma}")
            table = _cm.pack_hw_table(hp, hw, variants, dims)
            vec = _synthetic_routing_vec(
                "concentrated" if args.routing == "concentrated" else args.routing,
                E, K, ep, args.tokens)
            # accept uniform/zipf/hot specs via _synthetic_routing_vec
            if args.routing not in ("uniform", "auto", "concentrated") and not (
                    args.routing.startswith("zipf") or args.routing.startswith("hot:")):
                raise SystemExit(f"unknown --routing {args.routing!r}")
            idx, us, margin = _cm.select_hw_table_vec(table, vec, E, ep, scale=1.0)
            result = {
                "profile": str(doc_path),
                "hw_id": hw_id,
                "shape": {"E": E, "K": K, "H": H, "I": I, "ep": ep, "mma_type": mma},
                "tokens": args.tokens,
                "routing": args.routing,
                "selected_variant": table.names[idx],
                "predicted_us": round(us, 6),
                "margin": margin,
                "ranking": [
                    {"variant": table.names[i], "us": None}
                    for i in range(table.num_variants)
                ],
            }
            print(json.dumps(result, indent=2))
            return 0

    bms = prof.block_ms()
    if args.routing == "concentrated":
        epr = max(1, E // ep)
        rows_per_rank = max(1, (args.tokens * K + ep - 1) // ep)
        hot = max(1, min(epr, K))
        base, rem = divmod(rows_per_rank, hot)
        hist = [base + (1 if i < rem else 0) for i in range(hot)] + [0] * (epr - hot)
        r_in = int(round(rows_per_rank * (ep - 1) / float(ep))) if ep > 1 else 0
        u_in = min(r_in, max(1, args.tokens // ep)) if ep > 1 else 0
        feat = _cm.features_from_hists([hist], bms)[0]
        feat["r_in"] = r_in
        feat["u_in"] = u_in
        feats = [dict(feat, k_tiles=dict(feat["k_tiles"])) for _ in range(ep)]
    else:
        feats = _cm.balanced_expected_features(ep, E, K, args.tokens, bms)

    env, preds = _cm.select_features(prof, feats)
    result = {
        "profile": profile_path,
        "hw_id": prof.hw_id,
        "shape": {"E": E, "K": K, "H": H, "I": I, "ep": ep, "mma_type": mma},
        "tokens": args.tokens,
        "routing": args.routing,
        "selected_variant": preds[0].variant,
        "predicted_us": round(preds[0].us, 3),
        "env": env,
        "ranking": [
            {"variant": p.variant, "us": round(p.us, 3), "bottleneck_rank": int(p.bottleneck_rank),
             "k_tiles": int(p.k_tiles), "rows": int(p.rows)}
            for p in preds
        ],
    }
    print(json.dumps(result, indent=2))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv_list: List[str] = list(sys.argv[1:] if argv is None else argv)
    if not argv_list or argv_list[0] in ("-h", "--help"):
        print(
            f"weave-moe {__version__}\n\n"
            "Usage: weave-moe <command> [args...]\n\n"
            "Commands:\n"
            "  hwprobe      Measure L0 hardware bandwidth/latency parameters\n"
            "  calibrate    Calibrate L1 per-variant roofline cost model\n"
            "  select       Preview L2 offline variant selection\n"
            "  explain      Explain a selection (routing, physics terms, bottleneck, margin, C++ parity)\n"
            "  info         Show version, GPU fingerprint, and cached profiles\n"
        )
        return 0
    if argv_list[0] in ("-V", "--version"):
        print(f"weave-moe {__version__}")
        return 0

    cmd, rest = argv_list[0], argv_list[1:]
    if cmd == "hwprobe":
        return int(_hwprobe.main(rest))
    if cmd == "calibrate":
        return int(_calib.main(rest))
    if cmd == "select":
        return int(_cmd_select(rest))
    if cmd == "explain":
        return int(_cmd_explain(rest))
    if cmd == "info":
        return int(_cmd_info(rest))

    print(f"weave-moe: unknown command {cmd!r} (expected hwprobe, calibrate, select, explain, info)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
