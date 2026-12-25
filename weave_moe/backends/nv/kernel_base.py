"""Upstream MegaMoE base (``WEAVE_KERNEL_BASE=v2``).

Python side of the v2 snapshot.  The kernel, its host heuristics and its buffer layout
are verbatim upstream: ``sgl-project/DeepGEMM`` branch ``dev`` (commit ``6b10678``),
MIT License.  The classes and functions below mirror that commit's
``deep_gemm/mega/__init__.py``; the only weave-side changes are the lazy ``torch``
import (weave must stay importable without CUDA), the ``_C.v2`` namespace, and dropping
the BF16 / SM90 / pre-dispatch entry points that weave already has its own newer
versions of.

One kernel serves both precisions: ``mma_type`` is passed straight through to the host,
which turns it into the ``MmaKind`` template argument (``fp8xfp4`` -> ``MXFP8FP4``,
``nvfp4xnvfp4`` -> ``NVFP4``, ``mxf4xmxf4`` -> ``MXFP4``).

The v2 buffer layout differs from weave's legacy one: it adds ``x_scales`` (per-token
FP32 global scales for NVFP4) and an optional ``gathered_y`` tail for ``broadcast_y``.
A v2 buffer therefore cannot be reused as a legacy base, or vice versa.  ``dev`` also
sizes the SF views from the recipe's K granularity (``gran_k``), so a blockwise-128
FP8 buffer is a different layout from the default per-32 one.

Measured against the installed ``release/v0.2.9`` wheel on B300 (6 model shapes x
EP{1,2,4} x both precisions): outputs are bit-identical, and weave is consistently
0.3-1.3% *faster*.  The kernel source is byte-identical; the difference is the compile
target.  weave's JIT builds SM103 as ``sm_103f`` (see csrc/runtime/jit.hpp) while that
wheel builds it as ``sm_100f``, which costs a 192 B stack frame plus 180 local loads.
The snapshot shipped here has since been upgraded to ``dev`` (6b10678, see NOTICE), so
that stack-frame note describes the older reference, not the current base.  On ``dev``
the arch string also selects the mainloop / dispatch-pull policy (``get_sm10x_arch``),
so the compile target is no longer a codegen-only difference.

Tuning knobs (all unset by default, so the default path stays faithful to upstream).
They are translated into the offline hooks the verbatim upstream host already reads,
scoped to one call, in ``csrc/nv/apis/weave_v2_knobs.hpp``:

``WEAVE_V2_SIMT_PULL``
    ``1`` forces the register-direct SIMT dispatch pull (one remote round trip per
    token, no SMEM send buffer); ``0`` forces it off; unset applies weave's size-gated
    NVFP4 default (on when the actual per-rank token count is >= 1024, off otherwise).
    The pull is output-bit-identical to upstream, so the default only flips it on where
    it was measured not to regress (B200, EP2 and EP4, six models, S in
    {16,128,1024,8192,16384}); short sequences keep upstream's TMA pull.  Upstream
    ``dev`` (#174) already enables it by default on SM103 for NVFP4 with
    ``BLOCK_M <= 128``, so for fp4xfp4 this is **upstream's feature, not ours** -- the
    knob only overrides it.  It remains an independent choice for fp8xfp4, which
    upstream still leaves off on SM103.
``WEAVE_V2_FP8_COMBINE``
    Opt-in only; unset keeps upstream's OFF.  ``1`` enables upstream's FP8 combine:
    the expert output is quantized to FP8 (8 bytes per lane + one UE8M0 scale per 128
    columns) for the cross-card writeback and dequantized by the receiver, roughly
    halving the return traffic.  The output is then **no longer bit-identical** to
    upstream's BF16 combine, so this knob changes the numeric format of the result and
    is never enabled by default nor chosen by the cost model -- the caller opts in.
    It also halves the combine region of the symmetric buffer, so it must be set before
    the buffer is built and every rank must agree on it (the rendezvous enforces equal
    buffer sizes).  ``0`` forces upstream's BF16 path; an explicit ``DG_USE_FP8_COMBINE``
    is honoured directly by upstream.
``WEAVE_V2_BLOCK_M``
    Forces a tile from the device's candidate set {8,16,32,64,96,128,192,240},
    including 96, which the upstream heuristic never walks.  Experimental: measured
    on the 10 cells where 96 pads fewer rows, it was bit-identical and never slower
    but gained only +0.0-1.4%, below the bar, so it is not recommended.
    **On fp4xfp4 this knob can undo an upstream measurement.**  The shipped ``dev``
    heuristic caps NVFP4 at 192 rows because 192 measured faster than 240 at uniform
    and skewed routing (``csrc/nv/jit_kernels/heuristics/mega_moe.hpp``, the
    ``block_m = std::min(block_m, 192)`` arm).  The cap runs inside the heuristic,
    before the tile override, so ``WEAVE_V2_BLOCK_M=240`` still returns 240 on fp4xfp4.
    That is intended override semantics, not a bug, but it discards that measurement,
    so do not set 240 on fp4xfp4 expecting a win.  fp8xfp4 is uncapped.
"""
from __future__ import annotations

import os
import types  # noqa: F401  (historical module surface, re-exported by the ``v2`` shim)
from typing import Any, Optional, Tuple, Union  # noqa: F401  (Union: same historical surface)

# The v2 buffer marker, weight transforms and launch wrappers live in the sibling
# module; they resolve constants / lazy torch / the retired ABI back through here.
from ._kernel_base_v2_ops import (  # noqa: F401
    SymmBufferV2,
    _interleave_weights,
    _interleave_weights_packed_fp4,
    _transpose_sf_for_utccp,
    _validate_global_num_tokens,
    _validate_weight_layout,
    fp8_fp4_mega_moe_v2,
    get_block_m_for_mega_moe_v2,
    nvfp4_mega_moe_v2,
    transform_scales_for_mega_moe_v2,
    transform_weights_for_mega_moe_v2,
)

torch = None  # type: ignore[assignment]
symm_mem = None  # type: ignore[assignment]
dist = None  # type: ignore[assignment]

KERNEL_BASE_ENV = "WEAVE_KERNEL_BASE"


def normalize_kernel_base(raw: Optional[Any], default: str = "v2", *, allow_sgl: bool = False) -> str:
    """Normalize ``WEAVE_KERNEL_BASE``: ``v2`` (default) or ``v1`` (alias ``legacy``)."""
    if raw is None:
        return default
    val = str(raw).strip().lower()
    if not val:
        return default
    if val in ("v2", "2"):
        return "v2"
    if val in ("v1", "1", "legacy"):
        return "v1"
    if allow_sgl and val == "v2_sgl":
        return "v2_sgl"
    raise ValueError(f"Invalid WEAVE_KERNEL_BASE={raw!r} (expected 'v2' or 'v1')")


def kernel_base(default: str = "v2") -> str:
    """``WEAVE_KERNEL_BASE``: ``v2`` selects the upstream v2 base (default), ``v1``/``legacy`` falls back."""
    return normalize_kernel_base(os.environ.get(KERNEL_BASE_ENV), default=default)


def use_v2() -> bool:
    return kernel_base() == "v2"


def sm100_precision_base_legality(canonical_precision: str, kernel_base: Optional[Any] = None,
                                  config: Optional[Any] = None) -> Tuple[Optional[str], Optional[Exception]]:
    """ONE (precision, kernel_base) legality predicate shared by the SM10x buffer factory
    and ``ops.supports_moe_config``.

    Returns ``(normalized_kb, error)``.  ``error`` is ``None`` when the combination is
    deliverable, otherwise the exact exception the factory would raise (``ValueError`` for
    the removed fp8xfp4 v1 base, ``NotImplementedError`` for the retired verbatim-upstream
    base).  The capability probe reports ``supported=False`` with ``str(error)`` so it can
    never advertise a config the factory rejects.
    """
    kb_raw = kernel_base
    if kb_raw is None:
        if isinstance(config, dict):
            kb_raw = config.get(KERNEL_BASE_ENV)
        elif config is not None and hasattr(config, "to_env_dict"):
            kb_raw = config.to_env_dict().get(KERNEL_BASE_ENV)
    if kb_raw is None:
        kb_raw = os.environ.get(KERNEL_BASE_ENV)
    default_kb = "v1" if canonical_precision == "fp4xfp4" else "v2"
    try:
        kb = normalize_kernel_base(kb_raw, default=default_kb, allow_sgl=True)
    except ValueError as exc:
        return None, exc
    if canonical_precision == "fp8xfp4" and kb == "v1":
        return kb, ValueError(
            "WEAVE_KERNEL_BASE=v1 is no longer supported for fp8xfp4: the legacy "
            "sm100_fp8_fp4_mega_moe kernel was removed after the v2 inference base beat it "
            "on all 30 B200 EP4 ShareGPT cells. Use WEAVE_KERNEL_BASE=v2 (the default), or "
            "v2_sgl for the sgl_deep_gemm 0.2.9 parity base. fp4xfp4 and bf16 still accept v1.")
    if (canonical_precision == "fp4xfp4" and kb in ("v2", "v2_sgl")) or (
            canonical_precision == "fp8xfp4" and kb == "v2_sgl"):
        return kb, NotImplementedError(
            f"WEAVE_KERNEL_BASE={kb} for {canonical_precision} selects the verbatim-upstream "
            "MegaMoE base, which is not delivered in this build (`_C` registers no `v2` "
            "submodule; rebuilding cannot enable it). Use WEAVE_KERNEL_BASE=v2 (the default) "
            "for fp8xfp4, or v1 for fp4xfp4.")
    return kb, None


def buffer_kernel_base(sym_buffer: Any) -> str:
    """Calibration identity of the kernel base a buffer actually launches on.

    ``SymmBufferV2`` is the verbatim upstream base (``v2_sgl``); a ``SymmBuffer``
    carries its own ``kernel_base`` (``v1``, or Weave's ``v2`` inference base). SM90 /
    gfx942 buffers have no v2 path. Objects without the attribute (test doubles) are
    ``v1``, which is what profiles written before the field existed were measured on.
    """
    if getattr(sym_buffer, "upstream_v2_base", False):
        return "v2_sgl"
    return normalize_kernel_base(getattr(sym_buffer, "kernel_base", "v1"), default="v1")


def _ensure_torch():
    global torch, symm_mem, dist
    if torch is None:
        import torch as _torch
        torch = _torch
        try:
            import torch.distributed._symmetric_memory as _symm_mem
            import torch.distributed as _dist
            symm_mem = _symm_mem
            dist = _dist
        except Exception:
            pass
    return torch


def _align(x: int, y: int) -> int:
    return ((x + y - 1) // y) * y


_C_V2 = None


_RETIRED_ABI = (
    "The verbatim-upstream MegaMoE base (WEAVE_KERNEL_BASE=v2_sgl, and v2 for fp4xfp4) "
    "is not delivered in this build: `_C` registers no `v2` submodule. Rebuilding cannot "
    "enable it. Use the supported SM100 fp8xfp4 inference base (WEAVE_KERNEL_BASE=v2, "
    "the default) or fp4xfp4 on v1."
)


def _c():
    """Retired upstream ABI.  Never probes ``_C.v2``: that submodule does not exist."""
    raise NotImplementedError(_RETIRED_ABI)


# Upstream refuses the fork's retired FP4 env vars rather than silently remapping them:
# honouring them would hand packed-layout kernels unpacked weights.
def _check_legacy_fp4_acts_env() -> None:
    for name in ("DG_USE_FP4_ACTS", "DG_USE_MXF4_KIND"):
        if int(os.environ.get(name, "0")) != 0:
            raise RuntimeError(
                f"`{name}` is no longer supported; it is replaced by the symmetric buffer's "
                f"`mma_type`. Pass mma_type='mxf4xmxf4' (per-32 UE8M0 scales) or "
                f"'nvfp4xnvfp4' (per-16 UE4M3) to the v2 buffer, and the SAME mma_type to "
                f"transform_weights_for_mega_moe_v2()."
            )


# Upstream spells the MMA kinds differently from weave's canonical precision names.
_WEAVE_PRECISION = {"fp8xfp4": "fp8xfp4", "nvfp4xnvfp4": "fp4xfp4"}

_MEGA_MOE_ACTIVATIONS = frozenset(("swiglu", "swigluoai", "situ", "powlu_3p5", "relu2"))

_DEFAULT_SF_GRAN_K = {"fp8xfp4": 32, "fp8xfp8": 32, "mxf4xmxf4": 32, "nvfp4xnvfp4": 16, "bf16xbf16": 0}


def _recipe_gran_k(recipe, recipe_a, mma_type: str) -> int:
    if recipe_a is not None:
        return recipe_a[1]
    if recipe is not None:
        return recipe[2]
    return _DEFAULT_SF_GRAN_K[mma_type]


_WEIGHT_LAYOUTS = {
    "gate_up_block8": "gate_up_block8", "megamoe": "gate_up_block8",
    "row_shuffled": "row_shuffled", "trtllm": "row_shuffled",
    "gate_up_interleaved": "gate_up_interleaved",
    "up_gate_block16": "up_gate_block16",
}
