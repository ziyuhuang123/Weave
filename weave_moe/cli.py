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
from .mega import config as _cfg
from .mega import costmodel as _cm
from .mega import costmodel_calibrate as _calib
from .mega import fingerprint as _fp
from .mega import hwmodel as _hm
from .mega import hwprobe as _hwprobe
from .mega import precision as _precision
from .mega import recalibrate as _recalibrate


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
        for key, pat in (
            ("hw", "hw__*.json"),
            ("gemm", "gemm__*.json"),
            ("hwmodel", "hwmodel__*.json"),
            ("op", "op__*.json"),
        ):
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
    ap.add_argument("--routing", default="uniform", help="uniform | concentrated | zipf:<a> | hot:<share>")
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
            kb = args.kernel_base
            if kb is None:
                if fam == "blackwell" and mma == "fp8xfp4":
                    kb = "v2"
                elif fam == "hopper" and ep in (2, 4):
                    kb = "v1"
            doc = _hm.load_deploy_doc(
                hw_id, mma, override_dir=startup.costmodel_dir, kernel_base=kb
            )
            doc_path = _hm.deploy_doc_path(
                hw_id, mma, override_dir=startup.costmodel_dir, kernel_base=kb
            )
            if doc is None:
                raise SystemExit(
                    f"No OpProfile or hardware-model doc found for hw_id={hw_id!r}, "
                    f"E={E}, K={K}, H={H}, I={I}, mma={mma}. "
                    f"Searched: {[str(d) for d in _cm.search_dirs(startup.costmodel_dir)]}"
                )
            hw = _cm.find_hw_profile(hw_id, override_dir=startup.costmodel_dir)
            if hw is None or not (0 < ep <= 64) or E % ep:
                raise SystemExit(f"Cannot build selector table for hw_id={hw_id!r}, ep={ep}")
            hp = _hm.HwParams.from_dict(doc)
            dims = dict(
                E=E, K=K, H=H, I=I, mma_type=mma, ep=ep,
                kernel_base=str(doc.get("kernel_base", "v1") or "v1"),
            )
            variants = _hm.filter_legal_variants(_hm.variants_from_doc(doc), dims, hw.family)
            if not variants:
                raise SystemExit(f"No legal variants for hw_id={hw_id!r}, mma={mma}")
            table = _hm.pack_hw_table(hp, hw, variants, dims)
            kind = "hot:0.9" if args.routing == "concentrated" else args.routing
            vec = _synthetic_routing_vec(kind, E, K, ep, args.tokens)
            idx, us, margin = _hm.select_hw_table_vec(table, vec, E, ep, scale=1.0)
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


def _synthetic_routing_vec(kind: str, num_experts: int, num_topk: int, world: int,
                           tokens: int) -> List[int]:
    """Build the ``[hist(E), r_in(world), u_in(world)]`` vector the runtime selector sees.

    ``hist`` holds each rank's *local* routed-row count, so every rank segment is
    scaled to ``tokens_per_rank * K`` rows.  Preview-only: no torch, no GPU, and no
    dependency on the workload routing generator, so ``weave-moe explain`` runs
    inside a clean CPU venv.
    """
    rows_per_rank = max(0, int(tokens) * num_topk // max(1, world))
    epr = max(1, num_experts // world)
    # the skew is over a rank's *own* epr experts; every rank sees the same shape
    if kind in ("", "uniform", "auto"):
        w = [1.0] * epr
    elif kind.startswith("zipf"):
        a = float(kind.split(":", 1)[1]) if ":" in kind else 1.0
        w = [1.0 / ((e + 1) ** a) for e in range(epr)]
    elif kind.startswith("hot"):
        # hot:SHARE => the first K local experts take SHARE of all routed rows
        share = float(kind.split(":", 1)[1]) if ":" in kind else 0.5
        hot = max(1, min(epr, num_topk))
        rest = (1.0 - share) / float(max(1, epr - hot))
        w = [share / hot if e < hot else rest for e in range(epr)]
    else:
        raise SystemExit(f"unknown --routing {kind!r} (use uniform, zipf:<a> or hot:<share>)")
    total = sum(w)
    local = [int(round(x / total * rows_per_rank)) for x in w] if total else [0] * epr
    local[0] += rows_per_rank - sum(local)
    hist = local * max(1, world)
    # every rank receives rows destined to its own experts from the other W-1 ranks
    per_dest = rows_per_rank // max(1, world) if world > 1 else 0
    r_in = [per_dest] * world
    tokens_per_rank = max(0, int(tokens) // max(1, world))
    hit_p = 1.0 - (1.0 - 1.0 / world) ** num_topk if world > 1 else 0.0
    u_in = [min(per_dest, int(round(tokens_per_rank * hit_p)))] * world
    return hist + r_in + u_in


def _is_synthetic_routing(val: Optional[str]) -> bool:
    if not val:
        return False
    return val in ("uniform", "auto") or val.startswith("zipf") or val.startswith("hot:")


def _explain_via_op_profile(args: argparse.Namespace) -> Optional[int]:
    """Legacy OpProfile explain path; returns None when synthetic routing falls back to hwmodel."""
    from .mega import explain as _explain

    startup = _cfg.get_startup_env()
    ep = 8 if args.ep is None else args.ep
    tokens = 1024 if args.tokens is None else args.tokens
    routing_kind = args.routing or "uniform"
    explicit_op = bool(
        args.profile or args.hf_config or args.vec or args.vec_file or args.rows_file
        or args.default_block_m is not None or args.min_gain is not None
        or args.variants is not None
    )
    if args.profile:
        prof = _cm.load_op_profile(args.profile)
        profile_path = str(args.profile)
    else:
        E, K, H, I, _ = _calib._resolve_shape_from_args(args)
        hw_id = args.hw_id
        fam = "blackwell"
        if not hw_id:
            try:
                fp = _fp.query_fingerprint(ep)
                hw_id = fp.hw_id
                fam = fp.family or "blackwell"
            except Exception as exc:
                if explicit_op:
                    raise SystemExit(
                        f"Cannot query local GPU ({exc}); pass --profile or --hw-id"
                    ) from exc
                return None
        elif hw_id.startswith("sm90"):
            fam = "hopper"
        elif hw_id.startswith("gfx942"):
            fam = "cdna3"
        prec = args.precision or "auto"
        mma = (
            _fp.default_mma_type(fam) if prec in ("", "auto")
            else _precision.canonical_precision(prec)
        )
        p = _cm.find_op_profile_path(
            hw_id, E, K, H, I, 0, mma,
            override_file=startup.costmodel_file, override_dir=startup.costmodel_dir,
        )
        if p is None:
            if explicit_op:
                raise SystemExit(
                    f"No OpProfile found for hw_id={hw_id!r}, E={E}, K={K}, H={H}, I={I}, mma={mma}"
                )
            return None
        prof = _cm.load_op_profile(p)
        profile_path = str(p)

    m = prof.model
    E, K = int(m["E"]), int(m["K"])
    W = int(m.get("ep", ep))
    rows = None
    vec = None
    if args.rows_file:
        rows = json.loads(open(args.rows_file, encoding="utf-8").read())
    elif args.vec_file:
        vec = json.loads(open(args.vec_file, encoding="utf-8").read())
    elif args.vec:
        vec = [int(x) for x in args.vec.replace(" ", "").split(",") if x != ""]
    else:
        vec = _synthetic_routing_vec(routing_kind, E, K, W, tokens)
    ex = _explain.explain_selection(
        prof, vec, rows=rows, num_experts=E, world=W,
        tokens=None if rows is not None else float(tokens),
        routing=None if rows is not None else routing_kind,
        default_block_m=args.default_block_m, min_gain=args.min_gain,
        profile_path=profile_path,
    )
    text = ex.to_json() if args.json else _explain.format_text(ex, variants=args.variants or 6)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(ex.to_json() + "\n")
    return 0


def _cmd_explain(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="weave-moe explain",
        description="Explain a runtime variant selection: routing features, physical formula "
                    "terms, bottleneck, margin, rejections, and C++ parity. No GPU launch.",
    )
    ap.add_argument("--profile", default=None, help="path to an op__*.json profile (OpProfile mode)")
    ap.add_argument("--model", default=None, help="model preset name (see weave_moe.mega.fingerprint.model_catalog)")
    ap.add_argument("--hf-config", default=None)
    ap.add_argument("--num-experts", type=int, default=None)
    ap.add_argument("--top-k", "--num-topk", dest="top_k", type=int, default=None)
    ap.add_argument("--hidden-size", "--hidden", dest="hidden_size", type=int, default=None)
    ap.add_argument("--intermediate-size", "--intermediate-hidden", dest="intermediate_size", type=int, default=None)
    ap.add_argument("--tokens", type=int, default=None, help="global token count S")
    ap.add_argument("--routing", default=None,
                    help="routing file (.pt / JSON) or synthetic spec (uniform | zipf:<a> | hot:<share>)")
    ap.add_argument("--offset", type=int, default=0, help="row offset into the routing file")
    ap.add_argument("--ep", type=int, default=None)
    ap.add_argument("--hw-id", default=None, help="hardware id (default: query the local GPU)")
    ap.add_argument("--precision", default=None)
    ap.add_argument("--kernel-base", default=None)
    ap.add_argument("--candidates", type=int, default=5, help="how many rivals to decompose (hwmodel mode)")
    ap.add_argument("--no-sample", action="store_true", help="explain the no-routing-sample (decode) decision")
    ap.add_argument("--buffer-capacity", type=int, default=None,
                    help="per-rank buffer capacity for the host-BM guard "
                         "(default: max(ceil(S/EP), 16), aligned like SymmBufferV2)")
    ap.add_argument("--vec", default=None, help="explicit routing vector, comma separated (OpProfile mode)")
    ap.add_argument("--vec-file", default=None, help="JSON file holding the routing vector (OpProfile mode)")
    ap.add_argument("--rows-file", default=None, help="JSON file holding the reduced feature matrix (OpProfile mode)")
    ap.add_argument("--default-block-m", type=int, default=None,
                    help="host heuristic BLOCK_M the error guard compares against (OpProfile mode)")
    ap.add_argument("--min-gain", type=float, default=None, help="override the switch margin (OpProfile mode)")
    ap.add_argument("--variants", type=int, default=None, help="how many candidates to print (OpProfile mode)")
    ap.add_argument("--json", action="store_true", help="print the full JSON object instead of the summary")
    ap.add_argument("--out", default=None, help="also write the JSON object to this path")
    args = ap.parse_args(argv)

    use_op_profile = bool(
        args.profile
        or args.hf_config
        or args.vec
        or args.vec_file
        or args.rows_file
        or args.default_block_m is not None
        or args.min_gain is not None
        or args.variants is not None
        or (args.hw_id and str(args.hw_id).startswith("gfx942"))
        or (_is_synthetic_routing(args.routing) and args.kernel_base != "v2"
            and not (args.hw_id and str(args.hw_id).startswith("sm10")))
    )

    from .mega import explain as _explain

    if use_op_profile:
        op_result = _explain_via_op_profile(args)
        if op_result is not None:
            return op_result

    if args.model:
        model: Any = args.model
    elif None not in (args.num_experts, args.top_k, args.hidden_size, args.intermediate_size):
        model = {"E": args.num_experts, "K": args.top_k,
                 "H": args.hidden_size, "I": args.intermediate_size}
    else:
        raise SystemExit("weave-moe explain: pass --profile, --model, or all of "
                         "--num-experts/--top-k/--hidden-size/--intermediate-size")
    ep = 2 if args.ep is None else args.ep
    hw_id_s = str(args.hw_id or "")
    if args.precision:
        prec_eff = args.precision
    elif hw_id_s.startswith(("sm90", "gfx942")):
        prec_eff = "fp8xfp8"
    else:
        prec_eff = "fp8xfp4"
    if args.kernel_base:
        kb_eff = args.kernel_base
    elif hw_id_s.startswith(("sm90", "gfx942")):
        kb_eff = "v1"
    else:
        kb_eff = "v2"
    routing: Any = None
    if args.routing:
        if _is_synthetic_routing(args.routing):
            if isinstance(model, str):
                E_s, K_s, _, _ = _fp.resolve_model_preset(model)
            else:
                E_s, K_s = int(model["E"]), int(model["K"])
            tok = 1024 if args.tokens is None else int(args.tokens)
            routing = _synthetic_routing_vec(args.routing, E_s, K_s, ep, tok)
        else:
            routing = _load_routing_arg(args.routing, args.offset, args.tokens)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exp = _explain.explain_selection(
            model=model, ep=ep, hw_id=args.hw_id,
            precision=prec_eff,
            kernel_base=kb_eff, tokens=args.tokens, routing=routing,
            top_k=args.candidates, sampled=not args.no_sample,
            buffer_capacity=args.buffer_capacity)
    text = exp.to_json() if args.json else exp.summary()
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(exp.to_json() + "\n")
    if exp.parity.get("pass") or not exp.parity.get("cpp_available"):
        return 0
    return 1


def _load_routing_arg(path: str, offset: int, tokens: Optional[int]) -> Any:
    """Read a routing file for offline explanation (.pt topk_idx or JSON hist/topk)."""
    p = os.path.abspath(path)
    if p.endswith(".json"):
        with open(p, encoding="utf-8") as fh:
            doc = json.load(fh)
        if "topk" in doc:
            rows = doc["topk"][offset:]
            return rows[:tokens] if tokens else rows
        return doc
    import torch
    doc = torch.load(p, map_location="cpu", weights_only=False)
    idx = doc["topk_idx"] if isinstance(doc, dict) else doc
    rows = idx[offset:]
    if tokens:
        rows = rows[:tokens]
    return rows.tolist()


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv_list: List[str] = list(sys.argv[1:] if argv is None else argv)
    if not argv_list or argv_list[0] in ("-h", "--help"):
        print(
            f"weave-moe {__version__}\n\n"
            "Usage: weave-moe <command> [args...]\n\n"
            "Commands:\n"
            "  hwprobe      Measure L0 hardware bandwidth/latency parameters\n"
            "  calibrate    Calibrate L1 per-variant roofline cost model\n"
            "  recalibrate  Run resumable L0/L1/holdout/report/bundle pipeline\n"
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
    if cmd == "recalibrate":
        return int(_recalibrate.main(rest))
    if cmd == "select":
        return int(_cmd_select(rest))
    if cmd == "explain":
        return int(_cmd_explain(rest))
    if cmd == "info":
        return int(_cmd_info(rest))

    print(
        f"weave-moe: unknown command {cmd!r} "
        "(expected hwprobe, calibrate, recalibrate, select, explain, info)",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
