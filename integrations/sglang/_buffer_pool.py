"""Shape-keyed symmetric buffer pooling and public Weave capability hooks."""
from __future__ import annotations

import inspect
import threading
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Tuple

from weave_moe import ops as weave_ops

DEFAULT_DECODE_BUCKETS: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


def _is_capturing_kwargs(fn: Any, is_capturing: Any = False) -> Dict[str, Any]:
    """Return ``{'is_capturing': value}`` only when ``fn`` explicitly declares it.

    A ``**kwargs`` catch-all must NEVER count as support: frozen V0's
    ``weave_mega_moe`` accepts ``**kwargs`` and forwards them to ``fp8_mega_moe()``,
    which has no ``is_capturing`` parameter and raises ``TypeError``.
    """
    try:
        param = inspect.signature(fn).parameters.get("is_capturing")
    except (TypeError, ValueError):
        return {}
    supported = param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    if not supported:
        return {}
    return {"is_capturing": is_capturing}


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
    """Smallest captured CUDA Graph bucket >= ``num_tokens`` (no runtime chunking).

    Bucket height is also the ``y.shape[0]`` the public entry validates; the staged
    [t:bucket] tail is scrubbed by ops.stage_inputs so a replay never reads stale rows.
    """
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
        """Drop one owner; the buffer is destroyed only when the last owner leaves."""
        self.refcount = max(0, self.refcount - 1)
        if self.refcount == 0:
            self.destroy()
        return self.refcount

    def allocate_weights_into_buffer(self, *args: Any, **kwargs: Any) -> Any:
        if self._destroyed:
            raise RuntimeError("shared weave_moe buffer pool has been destroyed")
        return self.buffer

    def precompile(self, l1_weights: Any, l2_weights: Any = None, *,
                   mma_type: Optional[str] = None, precision_mode: Optional[str] = None,
                   activation: Optional[str] = None, activation_clamp: Optional[float] = None,
                   max_workers: int = 8) -> int:
        """Precompile the selectable envelope exactly once per shared buffer pool."""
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
        # A zero-build result must remain retryable by the first real launch.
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
    backend_override: Optional[str] = None,
    kernel_base: Optional[str] = None,
) -> Any:
    """Call the stable capability probe; returns ``CapabilityReport`` unchanged.

    Forward an explicit ``kernel_base`` only when the installed public probe declares
    that named parameter, preserving compatibility with the frozen V0 entry point.
    """
    extra: Dict[str, Any] = {}
    if kernel_base is not None:
        try:
            params = inspect.signature(weave_ops.supports_moe_config).parameters
        except (TypeError, ValueError):
            params = {}
        p = params.get("kernel_base")
        if p is not None and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                        inspect.Parameter.KEYWORD_ONLY):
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


def validate_weave_layer(ep_group: Any, *, kernel_base: Optional[str] = None,
                         **kwargs: Any) -> Any:
    """Raise ``ValueError`` when the layer is outside the Weave support envelope."""
    report = supports_weave_layer(ep_group, kernel_base=kernel_base, **kwargs)
    if not getattr(report, "supported", False):
        raise ValueError(f"weave_moe does not support this MoE layer: {getattr(report, 'reason', report)}")
    return report


def prepare_weights_for_weave(w13_weight: Any, w2_weight: Any, **kwargs: Any) -> Any:
    """Framework weight-loading hook: delegates to ``transform_moe_weights``."""
    if "activation" in kwargs:
        kwargs = dict(kwargs)
        kwargs["activation"] = _activation_name(kwargs["activation"])
    return weave_ops.transform_moe_weights(w13_weight, w2_weight, **kwargs)
