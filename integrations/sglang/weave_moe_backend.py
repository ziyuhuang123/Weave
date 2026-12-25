"""Thin SGLang adapter for Weave MegaMoE.

This module deliberately depends only on the five stable public APIs exported by
:mod:`weave_moe.ops`:

* ``supports_moe_config``
* ``allocate_symm_buffer``
* ``transform_moe_weights``
* ``precompile_mega_moe_variants``
* ``weave_mega_moe``

It contains no Weave internals. It attempts optional top-level ``try/except``
imports of ``sglang.srt.layers.moe.moe_runner.base`` and
``sglang.srt.layers.moe.token_dispatcher`` solely for ``@register_fused_func``
registration; each import degrades gracefully when SGLang is absent or lacks
the ``"weave"`` MoE backend, and all other SGLang imports are deferred into runtime helpers.
It contains no GPU-side logic beyond forwarding arguments and pooling symmetric
buffers by shape/group.
"""
from __future__ import annotations

import importlib.util
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from weave_moe import ops as weave_ops

try:  # pragma: no cover - exercised only inside an SGLang install
    from sglang.srt.layers.moe.moe_runner.base import (
        MoeQuantInfo,
        MoeRunnerConfig,
        register_fused_func,
    )
    from sglang.srt.layers.moe.token_dispatcher import DispatchOutput, StandardCombineInput

    _HAS_SGLANG = True
except Exception:  # pragma: no cover
    MoeQuantInfo = object  # type: ignore[assignment,misc]
    MoeRunnerConfig = object  # type: ignore[assignment,misc]
    StandardCombineInput = None  # type: ignore[assignment]
    DispatchOutput = None  # type: ignore[assignment]
    register_fused_func = None  # type: ignore[assignment]
    _HAS_SGLANG = False


def _load_sibling(stem: str, initial: Optional[Mapping[str, Any]] = None) -> Any:
    """Load a private sibling for package and standalone import modes."""
    name = f"{__package__}.{stem}" if __package__ else f"_{__name__}_{stem[1:]}"
    if __package__ and name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().with_name(f"{stem}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load SGLang adapter sibling: {path}")
    module = importlib.util.module_from_spec(spec)
    for key, value in (initial or {}).items():
        setattr(module, key, value)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


_buffer_pool = _load_sibling("_buffer_pool")
DEFAULT_DECODE_BUCKETS = _buffer_pool.DEFAULT_DECODE_BUCKETS
inspect = _buffer_pool.inspect
_is_capturing_kwargs = _buffer_pool._is_capturing_kwargs
_activation_name = _buffer_pool._activation_name
normalize_decode_buckets = _buffer_pool.normalize_decode_buckets
decode_bucket_for = _buffer_pool.decode_bucket_for
BufferSpec = _buffer_pool.BufferSpec
SharedBufferPool = _buffer_pool.SharedBufferPool
_BUFFER_POOL = _buffer_pool._BUFFER_POOL
_BUFFER_POOL_LOCK = _buffer_pool._BUFFER_POOL_LOCK
clear_buffer_pool = _buffer_pool.clear_buffer_pool
get_shared_buffer = _buffer_pool.get_shared_buffer
supports_weave_layer = _buffer_pool.supports_weave_layer
validate_weave_layer = _buffer_pool.validate_weave_layer
prepare_weights_for_weave = _buffer_pool.prepare_weights_for_weave

_POOL_NAMES = (
    "DEFAULT_DECODE_BUCKETS", "_is_capturing_kwargs", "_activation_name",
    "normalize_decode_buckets", "decode_bucket_for", "BufferSpec", "SharedBufferPool",
    "clear_buffer_pool", "get_shared_buffer", "supports_weave_layer", "validate_weave_layer",
)
_sglang_hooks = _load_sibling("_sglang_hooks", {
    "MoeQuantInfo": MoeQuantInfo,
    "_FACADE": sys.modules[__name__],
    **{name: globals()[name] for name in _POOL_NAMES},
})
allocate_weave_moe_buffers = _sglang_hooks.allocate_weave_moe_buffers
_scan_model_layers = _sglang_hooks._scan_model_layers
resolve_weave_max_tokens_per_rank = _sglang_hooks.resolve_weave_max_tokens_per_rank
_sglang_ep_group = _sglang_hooks._sglang_ep_group
_dp_global_tokens = _sglang_hooks._dp_global_tokens
_resolve_global_tokens = _sglang_hooks._resolve_global_tokens
is_weave_moe_available = _sglang_hooks.is_weave_moe_available
_PRECISION_OVERRIDES = _sglang_hooks._PRECISION_OVERRIDES
_sglang_env = _sglang_hooks._sglang_env
validate_weave_envs = _sglang_hooks.validate_weave_envs
WeaveMoeQuantInfo = _sglang_hooks.WeaveMoeQuantInfo
weave_quant_info = _sglang_hooks.weave_quant_info
_rebind_param = _sglang_hooks._rebind_param
prepare_moe_weights_for_weave = _sglang_hooks.prepare_moe_weights_for_weave
run_weave_moe = _sglang_hooks.run_weave_moe
forward_weave_moe = _sglang_hooks.forward_weave_moe
_run_weave_moe_fused_impl = _sglang_hooks._run_weave_moe_fused_impl


@dataclass
class WeaveMoELayerState:
    layer_id: Any
    weights: Any
    pool: SharedBufferPool
    site: Any = None
    last_selection: Any = None
    last_num_tokens: Optional[int] = None
    last_bucket: Optional[int] = None


class WeaveMoEBackend:
    """Per-process SGLang backend: pooled buffers, weight hooks, prefill/decode dispatch."""

    def __init__(self, ep_group: Any, *, max_tokens_per_rank: int,
                 precision_mode: str = "auto", activation: str = "swiglu",
                 kernel_base: Optional[str] = None,
                 decode_buckets: Optional[Iterable[int]] = None,
                 precompile: bool = False, max_workers: int = 8) -> None:
        self.ep_group = ep_group
        self.max_tokens_per_rank = int(max_tokens_per_rank)
        self.precision_mode = str(precision_mode)
        self.activation = _activation_name(activation)
        self.kernel_base = kernel_base
        self.decode_buckets = normalize_decode_buckets(decode_buckets)
        self.max_workers = int(max_workers)
        self._precompile_enabled = bool(precompile)
        self._layers: Dict[Any, WeaveMoELayerState] = {}
        self._pools_by_key: Dict[Tuple[Any, ...], SharedBufferPool] = {}
        # Acquire each pool key once so destruction balances duplicate layer shapes.
        self._acquired_keys: set = set()
        self._lock = threading.RLock()

    def _acquire_pool(self, pool: SharedBufferPool) -> SharedBufferPool:
        """Acquire ``pool`` once per backend instance."""
        if pool.key not in self._acquired_keys:
            pool.acquire()
            self._acquired_keys.add(pool.key)
        self._pools_by_key[pool.key] = pool
        return pool

    @property
    def ep_size(self) -> int:
        return int(self.ep_group.size()) if hasattr(self.ep_group, "size") else 1

    def check_supported(self, *, num_experts: int, num_topk: int, hidden_size: int,
                        intermediate_size: int, precision_mode: Optional[str] = None,
                        num_shared_experts: int = 0, activation: Optional[str] = None,
                        backend_override: Optional[str] = None) -> Any:
        return supports_weave_layer(
            self.ep_group, num_experts=num_experts, num_topk=num_topk,
            hidden_size=hidden_size, intermediate_size=intermediate_size,
            precision_mode=precision_mode or self.precision_mode,
            num_shared_experts=num_shared_experts,
            activation=activation or self.activation,
            backend_override=backend_override, kernel_base=self.kernel_base)

    def build_layer(self, layer_id: Any, w13_weight: Any, w2_weight: Any, *,
                    num_experts: int, num_topk: int, hidden_size: int,
                    intermediate_size: int, num_shared_experts: int = 0,
                    precision_mode: Optional[str] = None, activation: Optional[str] = None,
                    use_fp8_dispatch: Any = None, site: Any = None,
                    weight_kwargs: Optional[Mapping[str, Any]] = None) -> WeaveMoELayerState:
        prec = str(precision_mode or self.precision_mode)
        act = _activation_name(activation if activation is not None else self.activation)
        report = self.check_supported(
            num_experts=num_experts, num_topk=num_topk, hidden_size=hidden_size,
            intermediate_size=intermediate_size, precision_mode=prec,
            num_shared_experts=num_shared_experts, activation=act)
        if not getattr(report, "supported", False):
            raise ValueError(f"weave_moe does not support layer {layer_id!r}: {getattr(report, 'reason', report)}")
        spec = BufferSpec(
            num_experts=int(num_experts), num_max_tokens_per_rank=int(self.max_tokens_per_rank),
            num_topk=int(num_topk), hidden_size=int(hidden_size),
            intermediate_size=int(intermediate_size), precision_mode=prec,
            num_shared_experts=int(num_shared_experts), activation=act,
            kernel_base=self.kernel_base)
        with self._lock:
            existing = self._layers.get(layer_id)
            if existing is not None and not existing.pool._destroyed:
                return existing
            pool = self._pools_by_key.get(spec.key(self.ep_group))
            if pool is None or pool._destroyed:
                pool = get_shared_buffer(self.ep_group, spec)
            self._acquire_pool(pool)
            kwargs = dict(weight_kwargs or {})
            kwargs.setdefault("precision_mode", prec)
            kwargs.setdefault("activation", act)
            weights = weave_ops.transform_moe_weights(
                w13_weight, w2_weight, sym_buffer=pool.buffer, **kwargs)
            state = WeaveMoELayerState(layer_id=layer_id, weights=weights, pool=pool,
                                       site=layer_id if site is None else site)
            self._layers[layer_id] = state
            if self._precompile_enabled:
                pool.precompile(weights, None, mma_type=prec, precision_mode=prec,
                                activation=act, max_workers=self.max_workers)
            return state

    def precompile(self, l1_weights: Any = None, l2_weights: Any = None, *,
                   layer_id: Any = None, **kwargs: Any) -> int:
        """Precompile once per shared buffer pool; cached across layers."""
        state = self._layers.get(layer_id) if layer_id is not None else None
        if state is None:
            pools = list({p.key: p for p in self._pools_by_key.values()}.values())
        else:
            pools = [state.pool]
        total = 0
        for pool in pools:
            w = l1_weights if l1_weights is not None else (state.weights if state else None)
            total += pool.precompile(w, l2_weights, max_workers=self.max_workers, **kwargs)
        return total

    def precompile_all_layers(self, *, mma_type: Optional[str] = None,
                              max_workers: Optional[int] = None) -> int:
        """Precompile each unique shared buffer pool exactly once."""
        seen: set = set()
        total = 0
        for state in self._layers.values():
            if state.pool.key in seen:
                continue
            seen.add(state.pool.key)
            total += state.pool.precompile(
                state.weights, None, mma_type=mma_type,
                precision_mode=state.pool.spec.precision_mode,
                activation=state.pool.spec.activation,
                max_workers=self.max_workers if max_workers is None else int(max_workers))
        return total

    def forward(self, y: Any, *, layer_id: Any, hidden_states: Any, topk_idx: Any,
                topk_weights: Any, is_capturing: Optional[bool] = False,
                cuda_graph_bucket: Optional[int] = None,
                num_global_tokens: Optional[int] = None,
                tokens_uniform: Optional[bool] = None, mma_type: Optional[str] = None,
                routed_scaling_factor: float = 1.0, config: Any = None, **kwargs: Any) -> Any:
        """Dispatch eager prefill or static-bucket decode through ``weave_mega_moe``."""
        state = self._layers.get(layer_id)
        if state is None:
            raise KeyError(f"weave_moe layer {layer_id!r} has not been built")
        local_tokens = int(hidden_states.shape[0])
        capturing = bool(is_capturing)
        bucket: Optional[int] = None
        if capturing:
            if cuda_graph_bucket is None:
                bucket = decode_bucket_for(local_tokens, self.decode_buckets)
            else:
                bucket = int(cuda_graph_bucket)
                if bucket < local_tokens:
                    raise ValueError(
                        f"CUDA graph bucket {bucket} is smaller than local tokens {local_tokens}")
            global_tokens = int(bucket) * self.ep_size
            uniform = True
        else:
            global_tokens, uniform = _resolve_global_tokens(
                local_tokens, self.ep_size, num_global_tokens=num_global_tokens,
                tokens_uniform=tokens_uniform)
        state.last_num_tokens = local_tokens
        state.last_bucket = bucket
        out = weave_ops.weave_mega_moe(
            y, state.weights, None, sym_buffer=state.pool.buffer,
            mma_type=mma_type if mma_type is not None else state.pool.spec.precision_mode,
            hidden_states=hidden_states, topk_idx=topk_idx, topk_weights=topk_weights,
            routed_scaling_factor=float(routed_scaling_factor),
            num_global_tokens=global_tokens, tokens_uniform=uniform,
            cuda_graph_safe=capturing,
            **_is_capturing_kwargs(weave_ops.weave_mega_moe, capturing),
            site=state.site, config=config, **kwargs)
        state.last_selection = getattr(state.pool.buffer, "last_selection", None)
        return out

    def destroy(self, *, layer_id: Any = None) -> None:
        if layer_id is not None:
            state = self._layers.pop(layer_id, None)
            if state is not None:
                self._release_pool(state.pool)
            return
        self._layers.clear()
        for pool in list(self._pools_by_key.values()):
            self._release_pool(pool)
        self._pools_by_key.clear()
        self._acquired_keys.clear()

    def _release_pool(self, pool: SharedBufferPool) -> None:
        """Release this backend's reference; other backends retain their pool."""
        if any(s.pool is pool for s in self._layers.values()):
            return
        with _BUFFER_POOL_LOCK:
            if pool.refcount <= 1:
                _BUFFER_POOL.pop(pool.key, None)
        self._pools_by_key.pop(pool.key, None)
        self._acquired_keys.discard(pool.key)
        pool.release()


WeaveMoEAdapter = WeaveMoEBackend


def _combine_input(hidden_states: Any) -> Any:
    """Return SGLang's ``StandardCombineInput`` when its types exist, else the tensor."""
    if StandardCombineInput is not None:
        return StandardCombineInput(hidden_states=hidden_states)
    return hidden_states


if _HAS_SGLANG:  # pragma: no cover - requires an SGLang install
    try:
        @register_fused_func("weave", "weave")
        def run_weave_moe_fused(dispatch_output: "DispatchOutput", quant_info: "MoeQuantInfo",
                                runner_config: "MoeRunnerConfig") -> Any:
            return _run_weave_moe_fused_impl(dispatch_output, quant_info, runner_config)
    except (ValueError, KeyError, AttributeError, TypeError):
        def run_weave_moe_fused(dispatch_output: Any, quant_info: Any,
                                runner_config: Any) -> Any:
            return _run_weave_moe_fused_impl(dispatch_output, quant_info, runner_config)
else:
    def run_weave_moe_fused(dispatch_output: Any, quant_info: Any,
                            runner_config: Any) -> Any:
        return _run_weave_moe_fused_impl(dispatch_output, quant_info, runner_config)


__all__ = [
    "DEFAULT_DECODE_BUCKETS", "BufferSpec", "SharedBufferPool", "WeaveMoELayerState",
    "WeaveMoEBackend", "WeaveMoEAdapter", "normalize_decode_buckets", "decode_bucket_for",
    "clear_buffer_pool", "get_shared_buffer", "supports_weave_layer", "validate_weave_layer",
    "prepare_weights_for_weave", "prepare_moe_weights_for_weave", "weave_quant_info",
    "WeaveMoeQuantInfo", "resolve_weave_max_tokens_per_rank", "allocate_weave_moe_buffers",
    "is_weave_moe_available", "validate_weave_envs", "run_weave_moe", "forward_weave_moe",
    "run_weave_moe_fused",
]
