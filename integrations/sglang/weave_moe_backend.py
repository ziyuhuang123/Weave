"""Thin SGLang adapter for Weave MegaMoE.

This module deliberately depends only on the five stable public APIs exported by
:mod:`weave_moe.ops`:

* ``supports_moe_config``
* ``allocate_symm_buffer``
* ``transform_moe_weights``
* ``precompile_mega_moe_variants``
* ``weave_mega_moe``

It contains no Weave internals, no hard SGLang imports, and no GPU-side logic beyond
forwarding arguments and pooling symmetric buffers by shape/group.
"""
from __future__ import annotations

import inspect
import threading
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from weave_moe import ops as weave_ops

DEFAULT_DECODE_BUCKETS: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
_NAMED_KWARG_CACHE: Dict[Tuple[int, str], bool] = {}


def _supports_named_kwarg(fn: Any, name: str) -> bool:
    """Return True only when ``fn`` declares ``name`` as an explicit named parameter."""
    key = (id(fn), name)
    supported = _NAMED_KWARG_CACHE.get(key)
    if supported is None:
        try:
            param = inspect.signature(fn).parameters.get(name)
            supported = (
                param is not None
                and param.kind in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                )
            )
        except (TypeError, ValueError):
            supported = False
        _NAMED_KWARG_CACHE[key] = supported
    return supported


def _is_capturing_kwargs(capturing: bool) -> Dict[str, Any]:
    """Return ``{'is_capturing': capturing}`` only when ``weave_mega_moe`` explicitly accepts it.

    Frozen V0 exposes ``**kwargs`` on ``ops.weave_mega_moe`` and forwards unknown keywords
    into native kernels that reject ``is_capturing`` with ``TypeError``. Treating
    ``VAR_KEYWORD`` as support breaks V0 compatibility, so require an explicit named parameter.
    """
    return {"is_capturing": capturing} if _supports_named_kwarg(weave_ops.weave_mega_moe, "is_capturing") else {}


def _activation_name(activation: Any) -> str:
    a = str(activation or "swiglu").strip().lower()
    return "swiglu" if a in ("silu", "swiglu") else a


def normalize_decode_buckets(capture_bs: Optional[Iterable[int]] = None) -> Tuple[int, ...]:
    """Return sorted, positive, de-duplicated CUDA Graph batch-size buckets."""
    raw = DEFAULT_DECODE_BUCKETS if capture_bs is None else capture_bs
    vals = sorted({int(v) for v in raw if int(v) > 0})
    if not vals:
        raise ValueError("capture_bs must contain at least one positive bucket")
    return tuple(vals)


def decode_bucket_for(num_tokens: int, buckets: Optional[Iterable[int]] = None) -> int:
    """Smallest captured CUDA Graph bucket >= ``num_tokens`` (no runtime chunking)."""
    n = int(num_tokens)
    if n <= 0:
        raise ValueError("decode token count must be positive")
    vals = normalize_decode_buckets(buckets)
    for b in vals:
        if b >= n:
            return b
    raise ValueError(
        f"decode tokens {n} exceed the largest captured CUDA Graph bucket {vals[-1]}; "
        "raise --cuda-graph-max-bs-decode or reduce --chunked-prefill-size")


@dataclass(frozen=True)
class BufferSpec:
    num_experts: int
    num_max_tokens_per_rank: int
    num_topk: int
    hidden_size: int
    intermediate_size: int
    precision_mode: str = "auto"
    num_shared_experts: int = 0
    activation: str = "swiglu"
    kernel_base: Optional[str] = None

    def key(self, ep_group: Any) -> Tuple[Any, ...]:
        return (
            id(ep_group),
            int(ep_group.size()) if hasattr(ep_group, "size") else 0,
            int(self.num_experts),
            int(self.num_max_tokens_per_rank),
            int(self.num_topk),
            int(self.hidden_size),
            int(self.intermediate_size),
            str(self.precision_mode),
            int(self.num_shared_experts),
            _activation_name(self.activation),
            str(self.kernel_base or ""),
        )


@dataclass
class SharedBufferPool:
    """One symmetric buffer shared by every same-shaped MoE layer in an EP group."""
    spec: BufferSpec
    key: Tuple[Any, ...]
    buffer: Any
    precompile_count: int = 0
    _precompiled: bool = False
    _destroyed: bool = False
    refcount: int = 0

    def acquire(self) -> "SharedBufferPool":
        """Register one more owner of this shared buffer."""
        if self._destroyed:
            raise RuntimeError("shared weave_moe buffer pool has been destroyed")
        self.refcount += 1
        return self

    def release(self) -> int:
        """Drop one owner; destroy the buffer and evict from pool when last owner leaves."""
        self.refcount = max(0, self.refcount - 1)
        if self.refcount == 0:
            self.destroy()
            with _BUFFER_POOL_LOCK:
                if _BUFFER_POOL.get(self.key) is self:
                    _BUFFER_POOL.pop(self.key, None)
        return self.refcount

    def allocate_weights_into_buffer(self, *args: Any, **kwargs: Any) -> Any:
        if self._destroyed:
            raise RuntimeError("shared weave_moe buffer pool has been destroyed")
        return self.buffer

    def precompile(self, l1_weights: Any, l2_weights: Any = None, *,
                   mma_type: Optional[str] = None, precision_mode: Optional[str] = None,
                   activation: Optional[str] = None, activation_clamp: Optional[float] = None,
                   max_workers: int = 8) -> int:
        """Precompile the selectable envelope once per shared buffer pool."""
        if self._destroyed:
            raise RuntimeError("shared weave_moe buffer pool has been destroyed")
        if self._precompiled:
            return 0
        act = _activation_name(activation if activation is not None else self.spec.activation)
        n = weave_ops.precompile_mega_moe_variants(
            self.buffer, l1_weights, l2_weights,
            mma_type=mma_type,
            precision_mode=precision_mode if precision_mode is not None else self.spec.precision_mode,
            activation=act,
            activation_clamp=activation_clamp,
            max_workers=int(max_workers),
        )
        self.precompile_count = int(n or 0)
        self._precompiled = self.precompile_count > 0
        return self.precompile_count

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        destroy = getattr(self.buffer, "destroy", None)
        if callable(destroy):
            destroy()


_BUFFER_POOL: Dict[Tuple[Any, ...], SharedBufferPool] = {}
_BUFFER_POOL_LOCK = threading.RLock()


def clear_buffer_pool(destroy: bool = False) -> None:
    """Drop all cached shared buffers (optionally calling their ``destroy``)."""
    with _BUFFER_POOL_LOCK:
        pools = list(_BUFFER_POOL.values())
        _BUFFER_POOL.clear()
    if destroy:
        for p in pools:
            p.destroy()


def get_shared_buffer(ep_group: Any, spec: BufferSpec) -> SharedBufferPool:
    """Process-wide single shared buffer pool keyed by group + layer shape."""
    key = spec.key(ep_group)
    with _BUFFER_POOL_LOCK:
        pool = _BUFFER_POOL.get(key)
        if pool is not None and not pool._destroyed:
            return pool
        buffer = weave_ops.allocate_symm_buffer(
            ep_group,
            num_experts=spec.num_experts,
            num_max_tokens_per_rank=spec.num_max_tokens_per_rank,
            num_topk=spec.num_topk,
            hidden_size=spec.hidden_size,
            intermediate_size=spec.intermediate_size,
            precision_mode=spec.precision_mode,
            num_shared_experts=spec.num_shared_experts,
            activation=_activation_name(spec.activation),
            kernel_base=spec.kernel_base,
        )
        pool = SharedBufferPool(spec=spec, key=key, buffer=buffer)
        _BUFFER_POOL[key] = pool
        return pool


def supports_weave_layer(
    ep_group: Any,
    *,
    num_experts: int,
    num_topk: int,
    hidden_size: int,
    intermediate_size: int,
    precision_mode: str = "auto",
    num_shared_experts: int = 0,
    activation: str = "swiglu",
    kernel_base: Optional[str] = None,
    backend_override: Optional[str] = None,
) -> Any:
    """Call the stable capability probe; returns ``CapabilityReport`` unchanged."""
    extra: Dict[str, Any] = {}
    if _supports_named_kwarg(weave_ops.supports_moe_config, "kernel_base"):
        extra["kernel_base"] = kernel_base
    return weave_ops.supports_moe_config(
        num_experts=num_experts,
        top_k=num_topk,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        ep_size=int(ep_group.size()) if hasattr(ep_group, "size") else 1,
        precision_mode=precision_mode,
        num_shared_experts=num_shared_experts,
        activation=_activation_name(activation),
        backend_override=backend_override,
        **extra,
    )


def validate_weave_layer(ep_group: Any, **kwargs: Any) -> Any:
    """Raise ``ValueError`` when the layer is outside the Weave support envelope."""
    report = supports_weave_layer(ep_group, **kwargs)
    if not getattr(report, "supported", False):
        raise ValueError(f"weave_moe does not support this MoE layer: {getattr(report, 'reason', report)}")
    return report


def prepare_weights_for_weave(
    w13_weight: Any,
    w2_weight: Any,
    **kwargs: Any,
) -> Any:
    """Framework weight-loading hook: delegates to ``transform_moe_weights``."""
    if "activation" in kwargs:
        kwargs = dict(kwargs)
        kwargs["activation"] = _activation_name(kwargs["activation"])
    return weave_ops.transform_moe_weights(w13_weight, w2_weight, **kwargs)


def _dp_global_tokens(ep_size: int) -> Tuple[Optional[int], bool]:
    """Real DP global token count, or ``(None, False)`` when SGLang reports no counts."""
    try:
        from sglang.srt.layers.dp_attention import get_dp_global_num_tokens
        counts = get_dp_global_num_tokens()
    except Exception:
        return None, False
    if counts and ep_size % len(counts) == 0:
        return int(sum(counts)) * (ep_size // len(counts)), len(set(counts)) == 1
    return None, False


def _resolve_global_tokens(
    local_tokens: int,
    ep_size: int,
    *,
    num_global_tokens: Optional[int] = None,
    tokens_uniform: Optional[bool] = None,
) -> Tuple[int, bool]:
    """Strict shared global-token resolution for prefill and fused SGLang entry points."""
    if num_global_tokens is not None:
        return (
            int(num_global_tokens),
            bool(tokens_uniform) if tokens_uniform is not None else True,
        )
    dp_global, dp_uniform = _dp_global_tokens(int(ep_size))
    if dp_global is not None:
        return int(dp_global), bool(dp_uniform)
    if tokens_uniform is True:
        return int(local_tokens) * int(ep_size), True
    if tokens_uniform is False:
        raise ValueError(
            "tokens_uniform=False requires an explicit num_global_tokens (summed over all ranks); "
            "this rank's local share cannot stand in for it under DP attention"
        )
    raise ValueError(
        "cannot derive num_global_tokens: DP token statistics are missing and "
        "tokens_uniform is not confirmed True. Pass an explicit num_global_tokens "
        "(summed over all ranks), or tokens_uniform=True to confirm every EP rank has this local count."
    )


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

    def __init__(
        self,
        ep_group: Any,
        *,
        max_tokens_per_rank: int,
        precision_mode: str = "auto",
        activation: str = "swiglu",
        kernel_base: Optional[str] = None,
        decode_buckets: Optional[Iterable[int]] = None,
        precompile: bool = False,
        max_workers: int = 8,
    ) -> None:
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
        self._acquired_keys: set = set()
        self._lock = threading.RLock()

    def _acquire_pool(self, pool: SharedBufferPool) -> SharedBufferPool:
        """Acquire ``pool`` once per backend instance (idempotent across duplicate layers)."""
        if pool.key not in self._acquired_keys:
            pool.acquire()
            self._acquired_keys.add(pool.key)
        self._pools_by_key[pool.key] = pool
        return pool

    @property
    def ep_size(self) -> int:
        return int(self.ep_group.size()) if hasattr(self.ep_group, "size") else 1

    def check_supported(
        self,
        *,
        num_experts: int,
        num_topk: int,
        hidden_size: int,
        intermediate_size: int,
        precision_mode: Optional[str] = None,
        num_shared_experts: int = 0,
        activation: Optional[str] = None,
        kernel_base: Optional[str] = None,
        backend_override: Optional[str] = None,
    ) -> Any:
        kb = self.kernel_base if kernel_base is None else kernel_base
        return supports_weave_layer(
            self.ep_group,
            num_experts=num_experts,
            num_topk=num_topk,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            precision_mode=precision_mode or self.precision_mode,
            num_shared_experts=num_shared_experts,
            activation=activation or self.activation,
            kernel_base=kb,
            backend_override=backend_override,
        )

    def build_layer(
        self,
        layer_id: Any,
        w13_weight: Any,
        w2_weight: Any,
        *,
        num_experts: int,
        num_topk: int,
        hidden_size: int,
        intermediate_size: int,
        num_shared_experts: int = 0,
        precision_mode: Optional[str] = None,
        activation: Optional[str] = None,
        use_fp8_dispatch: Any = None,
        site: Any = None,
        weight_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> WeaveMoELayerState:
        del use_fp8_dispatch
        prec = str(precision_mode or self.precision_mode)
        act = _activation_name(activation if activation is not None else self.activation)
        report = self.check_supported(
            num_experts=num_experts,
            num_topk=num_topk,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            precision_mode=prec,
            num_shared_experts=num_shared_experts,
            activation=act,
            kernel_base=self.kernel_base,
        )
        if not getattr(report, "supported", False):
            raise ValueError(
                f"weave_moe does not support layer {layer_id!r}: {getattr(report, 'reason', report)}"
            )
        spec = BufferSpec(
            num_experts=int(num_experts),
            num_max_tokens_per_rank=int(self.max_tokens_per_rank),
            num_topk=int(num_topk),
            hidden_size=int(hidden_size),
            intermediate_size=int(intermediate_size),
            precision_mode=prec,
            num_shared_experts=int(num_shared_experts),
            activation=act,
            kernel_base=self.kernel_base,
        )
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
                w13_weight, w2_weight, sym_buffer=pool.buffer, **kwargs
            )
            state = WeaveMoELayerState(
                layer_id=layer_id,
                weights=weights,
                pool=pool,
                site=layer_id if site is None else site,
            )
            self._layers[layer_id] = state
            if self._precompile_enabled:
                pool.precompile(
                    weights, None, mma_type=prec,
                    precision_mode=prec, activation=act, max_workers=self.max_workers,
                )
            return state

    def precompile(
        self, l1_weights: Any = None, l2_weights: Any = None, *,
        layer_id: Any = None, **kwargs: Any,
    ) -> int:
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

    def precompile_all_layers(
        self, *, mma_type: Optional[str] = None, max_workers: Optional[int] = None,
    ) -> int:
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
                max_workers=self.max_workers if max_workers is None else int(max_workers),
            )
        return total

    def forward(
        self,
        y: Any,
        *,
        layer_id: Any,
        hidden_states: Any,
        topk_idx: Any,
        topk_weights: Any,
        is_capturing: Optional[bool] = False,
        cuda_graph_bucket: Optional[int] = None,
        num_global_tokens: Optional[int] = None,
        tokens_uniform: Optional[bool] = None,
        mma_type: Optional[str] = None,
        routed_scaling_factor: float = 1.0,
        config: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Dispatch one MoE call through the stable ``weave_mega_moe`` entry point."""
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
                        f"CUDA graph bucket {bucket} is smaller than local tokens {local_tokens}"
                    )
            global_tokens = int(bucket) * self.ep_size
            uniform = True
        else:
            global_tokens, uniform = _resolve_global_tokens(
                local_tokens,
                self.ep_size,
                num_global_tokens=num_global_tokens,
                tokens_uniform=tokens_uniform,
            )
        state.last_num_tokens = local_tokens
        state.last_bucket = bucket
        out = weave_ops.weave_mega_moe(
            y,
            state.weights,
            None,
            sym_buffer=state.pool.buffer,
            mma_type=mma_type if mma_type is not None else state.pool.spec.precision_mode,
            hidden_states=hidden_states,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            routed_scaling_factor=float(routed_scaling_factor),
            num_global_tokens=global_tokens,
            tokens_uniform=uniform,
            cuda_graph_safe=capturing,
            **_is_capturing_kwargs(capturing),
            site=state.site,
            config=config,
            **kwargs,
        )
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
        """Release this backend's reference; a pool another backend still uses survives."""
        if any(s.pool is pool for s in self._layers.values()):
            return
        with _BUFFER_POOL_LOCK:
            if pool.refcount <= 1:
                _BUFFER_POOL.pop(pool.key, None)
        self._pools_by_key.pop(pool.key, None)
        self._acquired_keys.discard(pool.key)
        pool.release()


WeaveMoEAdapter = WeaveMoEBackend


def run_weave_moe(backend: WeaveMoEBackend, *args: Any, **kwargs: Any) -> Any:
    return backend.forward(*args, **kwargs)


def forward_weave_moe(backend: WeaveMoEBackend, *args: Any, **kwargs: Any) -> Any:
    return backend.forward(*args, **kwargs)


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
    """Startup hook: validate layers, allocate the shared pool(s), bind ``layer._weave_buffer``."""
    if model_or_ep_group is not None:
        if callable(getattr(model_or_ep_group, "modules", None)):
            model = model_or_ep_group if model is None else model
        elif ep_group is None:
            ep_group = model_or_ep_group
    configs: List[Mapping[str, Any]] = list(layer_configs or ())
    if model is not None:
        configs.extend(_scan_model_layers(model))
    if not configs:
        raise ValueError(
            "allocate_weave_moe_buffers found no MoE layers: pass layer_configs= or a model= "
            "whose MoE modules expose num_experts/hidden_size/intermediate_size(_per_partition)"
        )
    cap = int(
        max_tokens_per_rank
        if max_tokens_per_rank is not None
        else resolve_weave_max_tokens_per_rank()
    )
    if ep_group is None:
        ep_group = _sglang_ep_group()
    backend = WeaveMoEBackend(
        ep_group,
        max_tokens_per_rank=cap,
        precision_mode=precision_mode,
        activation=activation,
        kernel_base=kernel_base,
        decode_buckets=decode_buckets,
        precompile=False,
    )
    for cfg in configs:
        spec = BufferSpec(
            num_experts=int(cfg["num_experts"]),
            num_max_tokens_per_rank=cap,
            num_topk=int(cfg.get("num_topk", cfg.get("top_k"))),
            hidden_size=int(cfg["hidden_size"]),
            intermediate_size=int(
                cfg.get("intermediate_size", cfg.get("intermediate_size_per_partition"))
            ),
            precision_mode=str(cfg.get("precision_mode", precision_mode)),
            num_shared_experts=int(cfg.get("num_shared_experts", 0)),
            activation=_activation_name(cfg.get("activation", activation)),
            kernel_base=cfg.get("kernel_base", kernel_base),
        )
        validate_weave_layer(
            ep_group,
            num_experts=spec.num_experts,
            num_topk=spec.num_topk,
            hidden_size=spec.hidden_size,
            intermediate_size=spec.intermediate_size,
            precision_mode=spec.precision_mode,
            num_shared_experts=spec.num_shared_experts,
            activation=spec.activation,
            kernel_base=spec.kernel_base,
            backend_override=cfg.get("backend_override"),
        )
        pool = get_shared_buffer(ep_group, spec)
        backend._acquire_pool(pool)
        mod = cfg.get("_module")
        if mod is not None:
            mod._weave_buffer = pool.buffer
    return backend


def _scan_model_layers(model: Any) -> List[Dict[str, Any]]:
    """Collect prepared Weave MoE layer shapes from an ``nn.Module`` tree."""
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
        qm = getattr(m, "quant_method", None)
        qm_runner = getattr(qm, "runner", None)
        qm_backend = getattr(qm_runner, "runner_backend", None)
        is_weave_fn = getattr(qm_backend, "is_weave", None)
        if callable(is_weave_fn) and not is_weave_fn():
            continue
        backends = []
        for obj in (m, getattr(m, "moe_runner", None), getattr(m, "runner", None), qm, qm_runner, cfg):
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
                "convert its weights (setting both layer._weave_weights and layer._weave_precision) "
                "before allocate_weave_moe_buffers"
            )
        out.append(
            dict(
                num_experts=int(m.num_experts),
                hidden_size=int(m.hidden_size),
                intermediate_size=int(inter),
                num_topk=int(topk),
                precision_mode=str(prec),
                activation=getattr(cfg, "activation", "swiglu"),
                layer_id=layer_id,
                _module=m,
            )
        )
    return out


def resolve_weave_max_tokens_per_rank() -> int:
    """Per-rank capacity: 0/auto derives from the schedule bound, negative is rejected."""
    import os

    raw = os.environ.get("SGLANG_WEAVE_MAX_TOKENS_PER_RANK", "").strip()
    configured = int(raw) if raw else 0
    if configured < 0:
        raise ValueError(
            f"SGLANG_WEAVE_MAX_TOKENS_PER_RANK={configured} must be 0 (auto) or positive."
        )
    if configured > 0:
        return configured
    try:  # pragma: no cover - requires an SGLang install
        from sglang.srt.runtime_context import cutedsl_moe_max_num_tokens
        derived = int(cutedsl_moe_max_num_tokens())
        if derived > 0:
            return derived
    except Exception:
        pass
    return max(DEFAULT_DECODE_BUCKETS)


def _sglang_ep_group() -> Any:
    from sglang.srt.runtime_context import get_parallel
    return get_parallel().moe_ep_group.device_group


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
    """Read an SGLang env knob via ``sglang.srt.environ.envs`` when present, else os.environ."""
    try:  # pragma: no cover - requires an SGLang install
        from sglang.srt.environ import envs
        return str(getattr(envs, name).get())
    except Exception:
        import os
        return os.environ.get(name, default)


def validate_weave_envs() -> None:
    """Eagerly validate the Weave env knobs at server argument resolution."""
    configured = int(_sglang_env("SGLANG_WEAVE_MAX_TOKENS_PER_RANK", "0") or "0")
    if configured < 0:
        raise ValueError(
            f"SGLANG_WEAVE_MAX_TOKENS_PER_RANK={configured} must be 0 (auto) or positive."
        )
    override = _sglang_env("SGLANG_WEAVE_PRECISION", "").strip().lower()
    if override not in ("", "auto") and override not in _PRECISION_OVERRIDES:
        raise ValueError(
            f"SGLANG_WEAVE_PRECISION must be one of auto/{'/'.join(_PRECISION_OVERRIDES)}, "
            f"got {override!r}."
        )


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


@dataclass
class WeaveMoeQuantInfo(MoeQuantInfo):  # type: ignore[misc,valid-type]
    """Runtime payload passed from ``QuantMethod.apply()`` into ``run_weave_moe_fused``."""

    layer: Any = None
    apply_routed_scaling_factor: bool = False


def weave_quant_info(layer: Any) -> WeaveMoeQuantInfo:
    """Build the quant payload every quantization method hands to the runner."""
    return WeaveMoeQuantInfo(
        layer=layer,
        apply_routed_scaling_factor=not getattr(
            layer, "should_fuse_routed_scaling_factor_in_topk", False
        ),
    )


def _rebind_param(layer: Any, attr: str, value: Any) -> None:
    """Rebind a layer parameter in place so the original storage is freed, not duplicated."""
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
    """Convert one quantization method's loaded weights into Weave's layout in place."""
    if has_bias:
        raise ValueError("Weave MoE does not support expert bias tensors.")
    cfg = getattr(layer, "moe_runner_config", None)
    transformed = weave_ops.transform_moe_weights(
        layer.w13_weight.data,
        layer.w2_weight.data,
        w13_scale=w13_scale,
        w2_scale=w2_scale,
        precision_mode=precision_mode,
        weight_format=weight_format,
        block_size=block_size,
        activation=_activation_name(getattr(cfg, "activation", "swiglu")),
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


def _combine_input(hidden_states: Any) -> Any:
    """Return SGLang's ``StandardCombineInput`` when its types exist, else the tensor."""
    if StandardCombineInput is not None:
        return StandardCombineInput(hidden_states=hidden_states)
    return hidden_states


def _run_weave_moe_fused_impl(
    dispatch_output: Any, quant_info: Any, runner_config: Any
) -> Any:
    """Execute Weave's fused EP All-to-All + GEMM1 + SwiGLU + GEMM2 + combine."""
    import torch

    if not isinstance(quant_info, WeaveMoeQuantInfo):
        raise TypeError(f"Unexpected quant_info type for weave backend: {type(quant_info)}")
    layer = quant_info.layer
    buf = getattr(layer, "_weave_buffer", None)
    if buf is None:
        raise RuntimeError(
            f"Weave MoE layer {layer.layer_id} has no symmetric buffer; "
            "allocate_weave_moe_buffers must run before graph capture"
        )
    x = dispatch_output.hidden_states
    topk = dispatch_output.topk_output
    num_tokens = int(x.shape[0])
    cap = int(buf.num_max_tokens_per_rank)
    if num_tokens > cap:
        raise ValueError(
            f"Weave MoE: num_tokens={num_tokens} exceeds the per-rank capacity {cap}; "
            "raise SGLANG_WEAVE_MAX_TOKENS_PER_RANK or lower --chunked-prefill-size"
        )
    rsf = getattr(runner_config, "routed_scaling_factor", None)
    routed = float(rsf) if quant_info.apply_routed_scaling_factor and rsf is not None else 1.0
    capturing = bool(torch.cuda.is_current_stream_capturing())
    global_tokens, uniform = _resolve_global_tokens(num_tokens, int(buf.ep_size))
    y = torch.empty((num_tokens, layer.hidden_size), dtype=torch.bfloat16, device=x.device)
    weave_ops.weave_mega_moe(
        y,
        layer._weave_weights,
        None,
        sym_buffer=buf,
        hidden_states=x,
        topk_idx=topk.topk_ids,
        topk_weights=topk.topk_weights,
        activation=getattr(runner_config, "activation", "swiglu"),
        activation_clamp=getattr(runner_config, "swiglu_limit", None),
        routed_scaling_factor=routed,
        num_global_tokens=global_tokens,
        tokens_uniform=uniform,
        cuda_graph_safe=capturing,
        **_is_capturing_kwargs(capturing),
        site=layer.layer_id,
    )
    if y.dtype != x.dtype:
        y = y.to(x.dtype)
    return _combine_input(y)


if _HAS_SGLANG:  # pragma: no cover - requires an SGLang install
    @register_fused_func("weave", "weave")
    def run_weave_moe_fused(
        dispatch_output: "DispatchOutput",
        quant_info: "MoeQuantInfo",
        runner_config: "MoeRunnerConfig",
    ) -> Any:
        return _run_weave_moe_fused_impl(dispatch_output, quant_info, runner_config)
else:
    def run_weave_moe_fused(
        dispatch_output: Any, quant_info: Any, runner_config: Any
    ) -> Any:
        return _run_weave_moe_fused_impl(dispatch_output, quant_info, runner_config)


__all__ = [
    "DEFAULT_DECODE_BUCKETS",
    "BufferSpec",
    "SharedBufferPool",
    "WeaveMoELayerState",
    "WeaveMoEBackend",
    "WeaveMoEAdapter",
    "normalize_decode_buckets",
    "decode_bucket_for",
    "clear_buffer_pool",
    "get_shared_buffer",
    "supports_weave_layer",
    "validate_weave_layer",
    "prepare_weights_for_weave",
    "prepare_moe_weights_for_weave",
    "weave_quant_info",
    "WeaveMoeQuantInfo",
    "resolve_weave_max_tokens_per_rank",
    "allocate_weave_moe_buffers",
    "is_weave_moe_available",
    "validate_weave_envs",
    "run_weave_moe",
    "forward_weave_moe",
    "run_weave_moe_fused",
]
