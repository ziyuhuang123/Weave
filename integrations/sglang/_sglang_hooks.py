"""Runtime SGLang hooks; facade-injected names preserve standalone compatibility."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from weave_moe import ops as weave_ops

MoeQuantInfo = globals().get("MoeQuantInfo", object)


def _hook(name: str) -> Any:
    facade = globals().get("_FACADE")
    return getattr(facade, name) if facade is not None else globals()[name]


def allocate_weave_moe_buffers(
    model_or_ep_group: Any = None,
    layer_configs: Optional[Iterable[Mapping[str, Any]]] = None,
    *,
    max_tokens_per_rank: Optional[int] = None,
    precision_mode: str = "auto",
    activation: str = "swiglu",
    kernel_base: Optional[str] = None,
    decode_buckets: Optional[Iterable[int]] = None,
    model: Any = None,
    ep_group: Any = None,
) -> WeaveMoEBackend:
    """Validate scanned layers, allocate shared pools, and bind layer buffers.

    Buffers are resident before KV-cache sizing.  Both ``(model)`` and the explicit
    ``(ep_group, layer_configs)`` call forms are supported.
    """
    if model_or_ep_group is not None:
        if callable(getattr(model_or_ep_group, "modules", None)):
            model = model_or_ep_group if model is None else model
        elif ep_group is None:
            ep_group = model_or_ep_group
    configs: List[Mapping[str, Any]] = list(layer_configs or ())
    if model is not None:
        configs.extend(_hook("_scan_model_layers")(model))
    if not configs:
        raise ValueError(
            "allocate_weave_moe_buffers found no MoE layers: pass layer_configs= or a model= "
            "whose MoE modules expose num_experts/hidden_size/intermediate_size(_per_partition)")
    cap = int(max_tokens_per_rank if max_tokens_per_rank is not None
              else _hook("resolve_weave_max_tokens_per_rank")())
    if ep_group is None:
        ep_group = _sglang_ep_group()
    backend = _hook("WeaveMoEBackend")(
        ep_group,
        max_tokens_per_rank=cap,
        precision_mode=precision_mode,
        activation=activation,
        kernel_base=kernel_base,
        decode_buckets=decode_buckets,
        precompile=False,
    )
    for cfg in configs:
        spec = _hook("BufferSpec")(
            num_experts=int(cfg["num_experts"]),
            num_max_tokens_per_rank=cap,
            num_topk=int(cfg.get("num_topk", cfg.get("top_k"))),
            hidden_size=int(cfg["hidden_size"]),
            intermediate_size=int(cfg.get("intermediate_size",
                                          cfg.get("intermediate_size_per_partition"))),
            precision_mode=str(cfg.get("precision_mode", precision_mode)),
            num_shared_experts=int(cfg.get("num_shared_experts", 0)),
            activation=_hook("_activation_name")(cfg.get("activation", activation)),
            kernel_base=cfg.get("kernel_base", kernel_base),
        )
        _hook("validate_weave_layer")(
            ep_group,
            num_experts=spec.num_experts, num_topk=spec.num_topk,
            hidden_size=spec.hidden_size, intermediate_size=spec.intermediate_size,
            precision_mode=spec.precision_mode, num_shared_experts=spec.num_shared_experts,
            activation=spec.activation, kernel_base=spec.kernel_base,
        )
        pool = _hook("get_shared_buffer")(ep_group, spec)
        # Duplicate layer configs share one acquisition and one eventual release.
        backend._acquire_pool(pool)
        mod = cfg.get("_module")
        if mod is not None:
            mod._weave_buffer = pool.buffer
    return backend


def _scan_model_layers(model: Any) -> List[Dict[str, Any]]:
    """Collect converted Weave MoE layer shapes from an ``nn.Module`` tree."""
    out: List[Dict[str, Any]] = []
    modules = model.modules() if hasattr(model, "modules") else [model]
    for m in modules:
        if not hasattr(m, "num_experts") or not hasattr(m, "hidden_size"):
            continue
        inter = getattr(m, "intermediate_size_per_partition", None)
        if inter is None:
            inter = getattr(m, "intermediate_size", None)
        if inter is None:
            continue
        cfg = getattr(m, "moe_runner_config", None)
        topk = getattr(cfg, "top_k", None) or getattr(m, "top_k", None)
        if topk is None:
            continue
        runner = getattr(getattr(m, "quant_method", None), "runner", None)
        backend = getattr(runner, "runner_backend", None)
        is_weave = getattr(backend, "is_weave", None)
        if callable(is_weave) and not is_weave():
            continue
        backends = []
        for obj in (m, getattr(m, "moe_runner", None), getattr(m, "runner", None),
                    runner, getattr(m, "quant_method", None), cfg):
            if obj is None:
                continue
            if isinstance(obj, str):
                backends.append(obj.strip().lower())
                continue
            for attr in ("moe_runner_backend", "runner_backend", "backend"):
                val = getattr(obj, attr, None)
                if val is not None:
                    backends.append(str(getattr(val, "value", val)).strip().lower())
        explicit_backends = [b for b in backends if b and b not in ("auto", "default")]
        if explicit_backends and not any("weave" in b for b in explicit_backends):
            continue
        prec = getattr(m, "_weave_precision", None)
        weights = getattr(m, "_weave_weights", None)
        if prec is None and weights is not None:
            prec = getattr(weights, "precision_mode", None)
        layer_id = getattr(m, "layer_id", None)
        if weights is None or prec is None or not str(prec).strip():
            raise ValueError(
                f"weave_moe layer {layer_id!r} has not run prepare_moe_weights_for_weave: "
                "convert its weights (and set layer._weave_precision) before "
                "allocate_weave_moe_buffers")
        out.append(dict(
            num_experts=int(m.num_experts), hidden_size=int(m.hidden_size),
            intermediate_size=int(inter), num_topk=int(topk),
            precision_mode=str(prec),
            activation=getattr(cfg, "activation", "swiglu"),
            layer_id=layer_id,
            _module=m,
        ))
    return out


def resolve_weave_max_tokens_per_rank() -> int:
    """Resolve positive capacity explicitly, or derive it from the SGLang schedule."""
    import os
    raw = os.environ.get("SGLANG_WEAVE_MAX_TOKENS_PER_RANK", "").strip()
    configured = int(raw) if raw else 0
    if configured < 0:
        raise ValueError(
            f"SGLANG_WEAVE_MAX_TOKENS_PER_RANK={configured} must be 0 (auto) or positive.")
    if configured > 0:
        return configured
    try:  # pragma: no cover - requires an SGLang install
        from sglang.srt.runtime_context import cutedsl_moe_max_num_tokens
        derived = int(cutedsl_moe_max_num_tokens())
        if derived > 0:
            return derived
    except Exception:
        pass
    return max(_hook("DEFAULT_DECODE_BUCKETS"))


def _sglang_ep_group() -> Any:
    from sglang.srt.runtime_context import get_parallel
    return get_parallel().moe_ep_group.device_group


def _dp_global_tokens(ep_size: int) -> Tuple[Optional[int], bool]:
    """Return real DP global counts, or ``(None, False)`` when unavailable."""
    try:
        from sglang.srt.layers.dp_attention import get_dp_global_num_tokens
        counts = get_dp_global_num_tokens()
    except Exception:
        return None, False
    if counts and ep_size % len(counts) == 0:
        return int(sum(counts)) * (ep_size // len(counts)), len(set(counts)) == 1
    return None, False


def _resolve_global_tokens(local_tokens: int, ep_size: int, *,
                           num_global_tokens: Optional[int] = None,
                           tokens_uniform: Optional[bool] = None
                           ) -> Tuple[int, bool]:
    """Strict shared global-token resolution for prefill and fused entry points."""
    if num_global_tokens is not None:
        return (int(num_global_tokens),
                bool(tokens_uniform) if tokens_uniform is not None else True)
    dp_global, dp_uniform = _hook("_dp_global_tokens")(int(ep_size))
    if dp_global is not None:
        return int(dp_global), bool(dp_uniform)
    if tokens_uniform is True:
        return int(local_tokens) * int(ep_size), True
    if tokens_uniform is False:
        raise ValueError(
            "tokens_uniform=False requires an explicit num_global_tokens (the count "
            "summed over all ranks); this rank's local share cannot stand in for it "
            "under DP attention")
    raise ValueError(
        "cannot derive num_global_tokens: DP token statistics are missing and "
        "tokens_uniform is not confirmed True. Pass an explicit num_global_tokens "
        "(the count summed over all ranks), or tokens_uniform=True to confirm every "
        "EP rank has this local count.")


def is_weave_moe_available() -> bool:
    """True when the optional ``weave_moe`` package is importable."""
    import importlib.util
    import sys

    if "weave_moe" in sys.modules:
        return sys.modules["weave_moe"] is not None
    try:
        return importlib.util.find_spec("weave_moe") is not None
    except (ModuleNotFoundError, ValueError):
        return False


_PRECISION_OVERRIDES: Dict[str, Tuple[str, str]] = {
    "fp8xfp4": ("fp8xfp4", "mxfp4"),
    "mxfp4": ("fp8xfp4", "mxfp4"),
    "fp8xfp8": ("fp8xfp8", "fp8"),
    "fp8": ("fp8xfp8", "fp8"),
    "mxfp8": ("fp8xfp8", "fp8"),
    "fp4xfp4": ("fp4xfp4", "auto"),
    "nvfp4": ("fp4xfp4", "auto"),
    "bf16": ("bf16", "auto"),
}


def _sglang_env(name: str, default: str = "") -> str:
    """Read SGLang's environment facade, falling back to ``os.environ``."""
    try:  # pragma: no cover - requires an SGLang install
        from sglang.srt.environ import envs
        return str(getattr(envs, name).get())
    except Exception:
        import os
        return os.environ.get(name, default)


def validate_weave_envs() -> None:
    """Eagerly validate Weave environment knobs during server argument resolution."""
    configured = int(_hook("_sglang_env")("SGLANG_WEAVE_MAX_TOKENS_PER_RANK", "0") or "0")
    if configured < 0:
        raise ValueError(
            f"SGLANG_WEAVE_MAX_TOKENS_PER_RANK={configured} must be 0 (auto) or positive.")
    override = _hook("_sglang_env")("SGLANG_WEAVE_PRECISION", "").strip().lower()
    if override not in ("", "auto") and override not in _PRECISION_OVERRIDES:
        raise ValueError(
            f"SGLANG_WEAVE_PRECISION must be one of auto/{'/'.join(_PRECISION_OVERRIDES)}, "
            f"got {override!r}.")


@dataclass
class WeaveMoeQuantInfo(MoeQuantInfo):  # type: ignore[misc,valid-type]
    """Runtime payload passed from ``QuantMethod.apply()`` into ``run_weave_moe``."""
    layer: Any = None
    apply_routed_scaling_factor: bool = False


def weave_quant_info(layer: Any) -> WeaveMoeQuantInfo:
    """Build the quant payload every quantization method hands to the runner."""
    return _hook("WeaveMoeQuantInfo")(
        layer=layer,
        apply_routed_scaling_factor=not getattr(
            layer, "should_fuse_routed_scaling_factor_in_topk", False),
    )


def _rebind_param(layer: Any, attr: str, value: Any) -> None:
    """Rebind a parameter so the original storage is freed, not duplicated."""
    try:  # pragma: no cover - requires an SGLang install
        from sglang.srt.layers.utils import copy_or_rebind_param
        copy_or_rebind_param(layer, attr, value)
        return
    except Exception:
        pass
    existing = getattr(layer, attr, None)
    if existing is not None and hasattr(existing, "data"):
        existing.data = value
    else:
        setattr(layer, attr, value)


def prepare_moe_weights_for_weave(
    layer: Any,
    *,
    precision_mode: str,
    weight_format: str = "auto",
    w13_scale: Any = None,
    w2_scale: Any = None,
    scale_names: Optional[Tuple[str, str]] = None,
    block_size: Optional[Tuple[int, int]] = None,
    has_bias: bool = False,
    transform_kwargs: Optional[Mapping[str, Any]] = None,
) -> Any:
    """Convert loaded weights and their scales into Weave's layout in place."""
    if has_bias:
        raise ValueError("Weave MoE does not support expert bias tensors.")
    cfg = getattr(layer, "moe_runner_config", None)
    transformed = weave_ops.transform_moe_weights(
        layer.w13_weight.data, layer.w2_weight.data,
        w13_scale=w13_scale, w2_scale=w2_scale,
        precision_mode=precision_mode, weight_format=weight_format,
        block_size=block_size,
        activation=_hook("_activation_name")(getattr(cfg, "activation", "swiglu")),
        **dict(transform_kwargs or {}),
    )
    for attr, value, scale_name in (
        ("w13_weight", transformed.l1_weights, scale_names[0] if scale_names else None),
        ("w2_weight", transformed.l2_weights, scale_names[1] if scale_names else None),
    ):
        if isinstance(value, tuple):
            _rebind_param(layer, attr, value[0])
            if scale_name is not None:
                _rebind_param(layer, scale_name, value[1])
        else:
            _rebind_param(layer, attr, value)
    layer._weave_weights = transformed
    layer._weave_precision = precision_mode
    layer._weave_buffer = None
    return transformed


def run_weave_moe(backend: WeaveMoEBackend, *args: Any, **kwargs: Any) -> Any:
    return backend.forward(*args, **kwargs)


def forward_weave_moe(backend: WeaveMoEBackend, *args: Any, **kwargs: Any) -> Any:
    return backend.forward(*args, **kwargs)


def _run_weave_moe_fused_impl(dispatch_output: Any, quant_info: Any,
                              runner_config: Any) -> Any:
    """Execute Weave's fused EP All-to-All + GEMM1 + SwiGLU + GEMM2 + combine."""
    import torch

    if not isinstance(quant_info, WeaveMoeQuantInfo):
        raise TypeError(f"Unexpected quant_info type for weave backend: {type(quant_info)}")
    layer = quant_info.layer
    buf = getattr(layer, "_weave_buffer", None)
    if buf is None:
        raise RuntimeError(
            f"Weave MoE layer {layer.layer_id} has no symmetric buffer; "
            "allocate_weave_moe_buffers must run before graph capture")
    x = dispatch_output.hidden_states
    topk = dispatch_output.topk_output
    num_tokens = int(x.shape[0])
    cap = int(buf.num_max_tokens_per_rank)
    if num_tokens > cap:
        raise ValueError(
            f"Weave MoE: num_tokens={num_tokens} exceeds the per-rank capacity {cap}; "
            "raise SGLANG_WEAVE_MAX_TOKENS_PER_RANK or lower --chunked-prefill-size")
    rsf = getattr(runner_config, "routed_scaling_factor", None)
    routed = float(rsf) if quant_info.apply_routed_scaling_factor and rsf is not None else 1.0
    capturing = bool(torch.cuda.is_current_stream_capturing())
    global_tokens, uniform = _hook("_resolve_global_tokens")(num_tokens, int(buf.ep_size))
    y = torch.empty((num_tokens, layer.hidden_size), dtype=torch.bfloat16, device=x.device)
    weave_ops.weave_mega_moe(
        y, layer._weave_weights, None, sym_buffer=buf,
        hidden_states=x, topk_idx=topk.topk_ids, topk_weights=topk.topk_weights,
        activation=getattr(runner_config, "activation", "swiglu"),
        activation_clamp=getattr(runner_config, "swiglu_limit", None),
        routed_scaling_factor=routed,
        num_global_tokens=global_tokens, tokens_uniform=uniform,
        cuda_graph_safe=capturing,
        **_hook("_is_capturing_kwargs")(weave_ops.weave_mega_moe, capturing),
        site=layer.layer_id,
    )
    if y.dtype != x.dtype:
        y = y.to(x.dtype)
    return _hook("_combine_input")(y)
