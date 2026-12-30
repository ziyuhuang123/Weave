"""Offline routing and selection-explanation helpers for :mod:`weave_moe.cli`."""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, List, Optional, Sequence

from .costmodel import calibrate as _calib
from .costmodel import model as _cm
from .mega import config as _cfg
from .mega import fingerprint as _fp
from .mega import precision as _precision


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


def _resolve_hw_ep(args: argparse.Namespace) -> None:
    """Keep the preview world size consistent with an explicit hardware fingerprint."""
    if args.profile or not args.hw_id:
        return
    _, sep, suffix = args.hw_id.rpartition("_ep")
    if sep and suffix.isdecimal():
        ep = int(suffix)
        if ep <= 0 or (args.ep is not None and args.ep != ep):
            raise SystemExit(f"--ep {args.ep} is inconsistent with --hw-id {args.hw_id!r}")
        args.ep = ep


def _explain_via_op_profile(args: argparse.Namespace) -> Optional[int]:
    """Legacy OpProfile explain path; returns None when synthetic routing may fall back
    to the hardware-model path because no legacy op__ profile exists."""
    from .mega import explain as _explain

    startup = _cfg.get_startup_env()
    ep = 8 if args.ep is None else args.ep
    tokens = 1024 if args.tokens is None else args.tokens
    routing_kind = args.routing or "uniform"
    explicit_op = bool(
        args.profile or args.hf_config or args.vec or args.vec_file or args.rows_file
        or args.default_block_m is not None or args.min_gain is not None
        or args.variants is not None)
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
                        f"Cannot query local GPU ({exc}); pass --profile or --hw-id") from exc
                return None
        elif hw_id.startswith("sm90"):
            fam = "hopper"
        elif hw_id.startswith("gfx942"):
            fam = "cdna3"
        prec = args.precision or "auto"
        mma = (_fp.default_mma_type(fam) if prec in ("", "auto")
               else _precision.canonical_precision(prec))
        p = _cm.find_op_profile_path(hw_id, E, K, H, I, 0, mma,
                                     override_file=startup.costmodel_file,
                                     override_dir=startup.costmodel_dir)
        if p is None:
            if explicit_op:
                raise SystemExit(
                    f"No OpProfile found for hw_id={hw_id!r}, E={E}, K={K}, H={H}, I={I}, mma={mma}")
            # Synthetic routing with no legacy op profile: use the hwmodel explain path.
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
        profile_path=profile_path)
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
    _resolve_hw_ep(args)

    explicit_op_mode = bool(
        args.profile
        or args.hf_config
        or args.vec
        or args.vec_file
        or args.rows_file
        or args.default_block_m is not None
        or args.min_gain is not None
        or args.variants is not None
    )
    use_op_profile = bool(
        explicit_op_mode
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
            precision=args.precision or None,
            kernel_base=args.kernel_base or None, tokens=args.tokens, routing=routing,
            top_k=args.candidates, sampled=not args.no_sample,
            buffer_capacity=args.buffer_capacity)
    text = exp.to_json() if args.json else exp.summary()
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(exp.to_json() + "\n")
    if exp.parity.get("pass"):
        return 0
    # A CPU-only build has no compiled selector to cross-check against; that is an
    # unavailable oracle, not a parity failure, so offline explain still succeeds.
    if not exp.parity.get("cpp_available"):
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
