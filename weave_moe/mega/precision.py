# ==============================================================================
# 跨硬件精度白名单与形状合法性检查（weave_moe/mega/precision.py）
# - 明确 B300 (FP8xFP4/FP4/BF16)、H20 (FP8)、MI308X (FP8) 各自支持的精度与维度
# - 不支持的配置在启动前直接报错，绝不静默跑错
# ==============================================================================
"""Unified ``WEAVE_PRECISION_MODE`` resolution for the MegaMoE Python API.

This module is pure Python: it imports neither ``torch`` nor the compiled
``_C`` extension at module load, so the selection rules can be unit-tested on
hosts without CUDA (covered by the packaging/ops unit tests).

Public selector (``README.md`` / ``README_zh.md``)::

    export WEAVE_PRECISION_MODE=fp4xfp4

Accepted spellings (case-insensitive, surrounding blanks ignored):

====  ===========  =============  ==================================  ===========
code  canonical    aliases        backend kernel                      hardware
====  ===========  =============  ==================================  ===========
0     fp8xfp4      --             sm100_fp8_fp4_mega_moe_inference.cuh SM10x
1     fp4xfp4      nvfp4          sm100_fp4_fp4_mega_moe.cuh          SM10x
2     fp8xfp8      fp8            sm90_fp8_mega_moe.cuh / gfx942 .co  SM90 / MI308X
3     bf16         bf16xbf16      sm100_bf16_mega_moe.cuh             SM10x
====  ===========  =============  ==================================  ===========

``SM10x`` is the compute-capability-10 family (SM100 and SM103 / B300).
Hardware support matrix, checked before any symmetric buffer is allocated:

* SM10x accepts ``0``, ``1`` and ``3`` and rejects ``2`` with ``ValueError``;
* SM90 and CDNA3/gfx942 accept only ``2`` and reject ``0``, ``1`` and ``3`` with ``ValueError``;
* any other device (or no visible CUDA device) is not validated here; the C++
  dispatchers keep their own architecture assertions.

Resolution precedence: an explicit argument wins over ``WEAVE_PRECISION_MODE``
(then the legacy spelling ``WEAVE_KNOB_PRECISION_MODE``), which wins over the
symmetric buffer's own precision and finally the default ``fp8xfp4``.  ``None``
and ``"auto"`` both mean "not specified".

One legacy spelling is kept on purpose: ``SymmBuffer(mma_type='fp8xfp8')`` on
SM10x builds the fp8xfp4-layout buffer that the fp8xfp4 backend
(``fp8_fp4_mega_moe``) uses for FP8-E4M3 weights.  It is backend ``0``, not the
SM90 backend ``2``; only the explicit ``SymmBuffer`` argument selects it.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

# Index == WEAVE_PRECISION_MODE code (mirrors weave::PrecisionMode in weave_knobs.cuh).
PRECISION_NAMES: Tuple[str, ...] = ("fp8xfp4", "fp4xfp4", "fp8xfp8", "bf16")
DEFAULT_PRECISION = "fp8xfp4"
ENV_NAMES: Tuple[str, ...] = ("WEAVE_PRECISION_MODE", "WEAVE_KNOB_PRECISION_MODE")

# Every accepted spelling -> canonical name.  The C++ parser
# (weave_knobs::precision_mode_env in weave_knob_config.hpp) accepts the same set.
PRECISION_ALIASES: Mapping[str, str] = {
    "0": "fp8xfp4", "fp8xfp4": "fp8xfp4",
    "1": "fp4xfp4", "fp4xfp4": "fp4xfp4", "nvfp4": "fp4xfp4",
    "2": "fp8xfp8", "fp8xfp8": "fp8xfp8", "fp8": "fp8xfp8",
    "3": "bf16", "bf16": "bf16", "bf16xbf16": "bf16",
}
ACCEPTED_SPELLINGS: Tuple[str, ...] = tuple(PRECISION_ALIASES)

# Canonical precision -> SymmBuffer.mma_type string understood by the C++
# layout helpers (csrc/apis/mega_moe.hpp: 'fp4xfp4' selects the NVFP4 layout,
# 'bf16xbf16' the BF16 layout, every other string the MXFP8 layout).
SYMM_BUFFER_MMA_TYPES: Mapping[str, str] = {
    "fp8xfp4": "fp8xfp4", "fp4xfp4": "fp4xfp4", "bf16": "bf16xbf16",
}
LEGACY_SM10X_FP8_WEIGHT_BUFFER = "fp8xfp8"

SUPPORTED_PRECISIONS: Mapping[str, Tuple[str, ...]] = {
    "sm10x": ("fp8xfp4", "fp4xfp4", "bf16"),
    "sm90": ("fp8xfp8",),
    "cdna3": ("fp8xfp8",),
}
_BACKEND_KERNELS: Mapping[str, str] = {
    "fp8xfp4": "sm100_fp8_fp4_mega_moe_inference.cuh",
    "fp4xfp4": "sm100_fp4_fp4_mega_moe.cuh",
    "fp8xfp8": "sm90_fp8_mega_moe.cuh",
    "bf16": "sm100_bf16_mega_moe.cuh",
}
_SPELLING_HELP = "0/fp8xfp4, 1/fp4xfp4 (nvfp4), 2/fp8xfp8 (fp8), 3/bf16 (bf16xbf16), or auto"


@dataclass(frozen=True)
class GpuArch:
    """Coarse device family used by the support matrix."""
    family: str  # "sm10x" or "sm90"
    name: str    # e.g. "sm_103"


def is_auto(value) -> bool:
    """``None``, an empty string and ``"auto"`` mean "not specified"."""
    return value is None or str(value).strip().lower() in ("", "auto")


def canonical_precision(value, source: str = "mma_type") -> str:
    """Map any accepted spelling to its canonical name, else raise ``ValueError``."""
    key = str(value).strip().lower()
    if key not in PRECISION_ALIASES:
        raise ValueError(f"{source}={value!r} is not a MegaMoE precision; expected {_SPELLING_HELP}")
    return PRECISION_ALIASES[key]


def precision_code(value) -> int:
    """Numeric ``WEAVE_PRECISION_MODE`` code of a spelling."""
    return PRECISION_NAMES.index(canonical_precision(value))


def describe(precision: str) -> str:
    return f"{PRECISION_NAMES.index(precision)}={precision}"


def precision_from_env(environ: Optional[Mapping[str, str]] = None) -> Optional[Tuple[str, str]]:
    """Return ``(canonical, "NAME='raw'")`` from the environment, or ``None`` if unset/auto."""
    env = os.environ if environ is None else environ
    for name in ENV_NAMES:
        raw = env.get(name)
        if raw is None:
            continue
        if is_auto(raw):
            return None
        return canonical_precision(raw, source=name), f"{name}={raw!r}"
    return None


def arch_from_capability(capability, is_hip: bool = False) -> Optional[GpuArch]:
    """Classify a ``(major, minor)`` compute capability; ROCm devices are not classified."""
    if is_hip or capability is None:
        return None
    major, minor = int(capability[0]), int(capability[1])
    name = f"sm_{major}{minor}"
    if major == 10:
        return GpuArch("sm10x", name)
    if major == 9:
        return GpuArch("sm90", name)
    return None


_ARCH_MISS = object()
_GPU_ARCH_CACHE: dict = {}


def current_gpu_arch(device=None) -> Optional[GpuArch]:
    """Family of ``device`` (default: the current CUDA device); ``None`` if unknown."""
    try:
        import torch
    except Exception:
        return None
    try:
        cuda_mod = torch.cuda
        is_avail_fn = cuda_mod.is_available
        get_cap_fn = cuda_mod.get_device_capability
        hip_ver = getattr(torch.version, "hip", None)
        if device is not None:
            if getattr(device, "type", "cuda") != "cuda":
                return None
            dev_key = getattr(device, "index", device)
        else:
            dev_key = None
        props_fn = getattr(cuda_mod, "get_device_properties", None) if hip_ver else None
        cache_key = (id(is_avail_fn), id(get_cap_fn), id(props_fn), hip_ver, dev_key)
        hit = _GPU_ARCH_CACHE.get(cache_key, _ARCH_MISS)
        if hit is not _ARCH_MISS:
            return hit
        if not is_avail_fn():
            return None
        if hip_ver:
            props = cuda_mod.get_device_properties(device)
            gcn = str(getattr(props, "gcnArchName", "") or "").split(":")[0].lower()
            res = GpuArch("cdna3", gcn) if gcn.startswith("gfx94") else None
        else:
            res = arch_from_capability(get_cap_fn(device))
        if len(_GPU_ARCH_CACHE) < 64:
            _GPU_ARCH_CACHE[cache_key] = res
        return res
    except Exception:
        return None


def check_precision_supported(precision: str, arch: Optional[GpuArch], source: str) -> None:
    """Raise ``ValueError`` if ``precision`` cannot run on ``arch`` (no-op when ``arch`` is None)."""
    if arch is None or precision in SUPPORTED_PRECISIONS[arch.family]:
        return
    supported = ", ".join(describe(p) for p in SUPPORTED_PRECISIONS[arch.family])
    if arch.family == "sm10x":
        hint = (f"{describe(precision)} selects the SM90/H20 backend {_BACKEND_KERNELS[precision]}; "
                f"SM10x supports {supported} (FP8-E4M3 weights run through 0=fp8xfp4 with a "
                f"SymmBuffer(mma_type='fp8xfp8') buffer)")
    elif arch.family == "cdna3":
        hint = f"gfx942 EP8 supports only {supported} via Gfx942Ep8Buffer and a precompiled .co"
    else:
        hint = (f"{describe(precision)} selects the SM10x backend {_BACKEND_KERNELS[precision]}; "
                f"SM90/H20 supports only {supported} via SM90SymmBuffer / fp8_mega_moe")
    raise ValueError(f"{source} is not supported on this GPU ({arch.name}, {arch.family} family): {hint}")


def resolve_symm_buffer_mma_type(mma_type=None, arch: Optional[GpuArch] = None,
                                 environ: Optional[Mapping[str, str]] = None) -> str:
    """Resolve and validate the ``mma_type`` of an SM10x ``SymmBuffer``.

    Returns the C++ layout string (``fp8xfp4``, ``fp4xfp4``, ``bf16xbf16`` or the
    legacy explicit ``fp8xfp8``).  With ``mma_type`` omitted and the environment
    unset this is ``'fp8xfp4'``, the historical default.
    """
    if is_auto(mma_type):
        found = precision_from_env(environ)
        precision, source = found if found is not None else (DEFAULT_PRECISION, "default mma_type='fp8xfp4'")
    else:
        if str(mma_type).strip().lower() == LEGACY_SM10X_FP8_WEIGHT_BUFFER:
            if arch is not None and arch.family != "sm10x":
                raise ValueError(
                    f"SymmBuffer(mma_type={mma_type!r}) is the SM10x fp8xfp4-layout buffer for FP8 "
                    f"weights and is not supported on {arch.name}; on SM90/H20 use SM90SymmBuffer")
            return LEGACY_SM10X_FP8_WEIGHT_BUFFER
        precision, source = canonical_precision(mma_type), f"mma_type={mma_type!r}"
    if precision == "fp8xfp8" and (arch is None or arch.family == "sm90"):
        raise ValueError(
            f"{source} ({describe(precision)}) selects the SM90 backend; SymmBuffer is the SM10x MegaMoE "
            "buffer, use SM90SymmBuffer / get_symm_buffer_for_sm90_mega_moe instead")
    check_precision_supported(precision, arch, source)
    return SYMM_BUFFER_MMA_TYPES[precision]


def symm_buffer_precision(mma_type: str) -> str:
    """Backend precision served by an SM10x ``SymmBuffer`` with the given ``mma_type``."""
    if str(mma_type).strip().lower() == LEGACY_SM10X_FP8_WEIGHT_BUFFER:
        return "fp8xfp4"
    return canonical_precision(mma_type, source="SymmBuffer.mma_type")


def resolve_weave_precision(mma_type=None, precision_mode=None,
                            buffer_precision: Optional[str] = None,
                            arch: Optional[GpuArch] = None,
                            environ: Optional[Mapping[str, str]] = None) -> str:
    """Resolve the backend precision of one ``weave_mega_moe`` call.

    ``buffer_precision`` is the backend precision the symmetric buffer was built
    for (``None`` if unknown).  A resolved precision that disagrees with it is a
    layout mismatch and raises ``ValueError`` instead of launching the wrong
    kernel on the buffer.
    """
    if (mma_type is None and precision_mode is None and buffer_precision is not None
            and environ is None
            and os.environ.get("WEAVE_PRECISION_MODE") is None
            and os.environ.get("WEAVE_KNOB_PRECISION_MODE") is None
            and (arch is None or buffer_precision in SUPPORTED_PRECISIONS[arch.family])):
        return buffer_precision
    explicit = []
    if not is_auto(mma_type):
        explicit.append((canonical_precision(mma_type), f"mma_type={mma_type!r}"))
    if not is_auto(precision_mode):
        explicit.append((canonical_precision(precision_mode, "precision_mode"),
                         f"precision_mode={precision_mode!r}"))
    if len(explicit) == 2 and explicit[0][0] != explicit[1][0]:
        raise ValueError(f"{explicit[0][1]} conflicts with {explicit[1][1]}")
    if explicit:
        precision, source = explicit[0]
    else:
        found = precision_from_env(environ)
        if found is not None:
            precision, source = found
        elif buffer_precision is not None:
            precision, source = buffer_precision, f"the symmetric buffer precision {buffer_precision!r}"
        else:
            raise ValueError(
                "weave_mega_moe requires mma_type, precision_mode, WEAVE_PRECISION_MODE or a "
                "symmetric buffer with a known precision")
    check_precision_supported(precision, arch, source)
    if buffer_precision is not None and buffer_precision != precision:
        raise ValueError(
            f"{source} resolves to {describe(precision)} but the symmetric buffer was built for "
            f"{describe(buffer_precision)}; build the buffer with the same precision (for SymmBuffer, "
            f"pass mma_type={SYMM_BUFFER_MMA_TYPES.get(precision, precision)!r} or omit mma_type so it "
            "follows WEAVE_PRECISION_MODE)")
    return precision


def knob_defaults_key(mma_type) -> str:
    """Spelling passed to ``_C.weave_knobs.defaults`` (keeps the ``'mi308x'`` selector)."""
    if str(mma_type).strip().lower() == "mi308x":
        return "mi308x"
    if is_auto(mma_type):
        found = precision_from_env()
        return found[0] if found is not None else DEFAULT_PRECISION
    return canonical_precision(mma_type)


# =============================================================================
# Exact per-hardware & per-shape precision legality (verified from C++/CUDA/HIP)
# =============================================================================

_FAMILY_TO_ARCH: Mapping[str, str] = {
    "blackwell": "sm10x", "sm10x": "sm10x", "sm100": "sm10x", "sm103": "sm10x", "b300": "sm10x", "b200": "sm10x",
    "hopper": "sm90", "sm90": "sm90", "h20": "sm90", "h100": "sm90", "h200": "sm90",
    "cdna3": "cdna3", "gfx942": "cdna3", "mi308x": "cdna3", "mi300x": "cdna3",
}

# Shapes with pre-configured MODEL_SPECS entries in amd/ep8/bench_ep8.py:74-81.
# All other CDNA3-legal shapes satisfy ISA kernel assertions and only need a .co build entry.
AMD_EP8_PREBUILT_SHAPES = frozenset({
    (512, 10, 8192, 2048),  # qwen3.8-2.4t
    (256, 8, 2048, 512),    # qwen3.5-35b
    (256, 8, 3072, 1024),   # qwen3.5-122b
    (512, 10, 4096, 1024),  # qwen3.5-397b
    (128, 4, 6144, 3072),   # minimax-m3
    (256, 6, 4096, 2048),   # dskv4-flash
})


def normalize_arch_family(family: str) -> str:
    """Normalize hardware family spelling to one of ``'sm10x'``, ``'sm90'``, ``'cdna3'``."""
    key = str(family or "").strip().lower()
    if key not in _FAMILY_TO_ARCH:
        raise ValueError(f"unsupported GPU family {family!r}; expected blackwell/sm10x, hopper/sm90, or cdna3/gfx942")
    return _FAMILY_TO_ARCH[key]


def amd_ep8_prebuilt_supported(num_experts: int, num_topk: int,
                               hidden: int, intermediate_hidden: int) -> bool:
    """True if ``(E, K, H, I)`` already has a named entry in ``amd/ep8/bench_ep8.py:MODEL_SPECS``."""
    return (int(num_experts), int(num_topk), int(hidden), int(intermediate_hidden)) in AMD_EP8_PREBUILT_SHAPES


def fp8xfp4_intermediate_align(kernel_base: Optional[str] = None) -> int:
    """Required ``intermediate_hidden`` alignment for SM10x fp8xfp4, per kernel base.

    v1 stores one UE8M0 byte per 32 elements in M-major rows that must be 16B TMA
    aligned, so ``I % 512`` (``layout/mega_moe.cuh:390`` asserts ``num_bytes % 16``).
    The v2 bases only assert ``intermediate_hidden % block_k == 0`` with a default
    ``block_k`` of 128 (``csrc/apis/sm100_fp8_fp4_mega_moe.cpp:214-219,305``).

    Measured on b300 at H=2048: I=768 fails to build on v1 with that assertion, and
    builds, launches and matches the FP32 reference on v2 (cos 0.9968442916870117).
    See ``results/mega_moe/fp8xfp4_i_alignment_v1_v2.json``.
    """
    from ..backends.nv.v2 import kernel_base as _env_base, normalize_kernel_base
    base = normalize_kernel_base(kernel_base, default=_env_base(), allow_sgl=True)
    return 512 if base == "v1" else 128


def fp8xfp4_activation_elem_bytes(kernel_base: Optional[str] = None) -> int:
    """Bytes per activation element in the SM10x fp8xfp4 register-pull path.

    The v2 bases pull FP8 activations (``get_num_mma_elem_bytes_v2`` returns 1 for
    every non-BF16 MMA kind), while v1 stages BF16.  The pull config caps the hidden
    row at 16384 *bytes*, so the element ceiling is base-dependent: H=10240 has a
    dedicated v2 pull config and must not be rejected by a BF16-sized budget.
    """
    from ..backends.nv.v2 import kernel_base as _env_base, normalize_kernel_base
    base = normalize_kernel_base(kernel_base, default=_env_base(), allow_sgl=True)
    return 2 if base == "v1" else 1


def check_shape_precision_supported(
    num_experts: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    precision: str,
    family: str,
    ep: int,
    *,
    kernel_base: Optional[str] = None,
) -> Optional[str]:
    """Return a human-readable rejection reason if ``(shape, precision, family, ep)`` violates
    the C++/CUDA/HIP kernel legality assertions, or ``None`` if fully legal.

    Sources verified:
      - SM10x fp8xfp4: ``v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh``,
        ``csrc/apis/mega_moe.hpp`` (the legacy v1 fp8xfp4 kernel was removed)
      - SM10x fp4xfp4: ``csrc/jit_kernels/heuristics/nvfp4_mega_moe.hpp:58,129``
      - SM10x bf16:    ``csrc/apis/mega_moe.hpp:94``, ``sm100_bf16_mega_moe.cuh:1312-1322``
      - SM90  fp8xfp8: ``csrc/apis/sm90_mega.hpp:34-43``, ``sm90_mega_moe.hpp:612-613``
      - CDNA3 fp8xfp8: ``weave_moe/mega/amd_ep8.py:58-70``, ``megamoe_amd_ep8.hip:1339``
    """
    try:
        prec = canonical_precision(precision)
    except ValueError as exc:
        return str(exc)
    try:
        arch_fam = normalize_arch_family(family)
    except ValueError as exc:
        return str(exc)

    E, K, H, I, ep_n = int(num_experts), int(num_topk), int(hidden), int(intermediate_hidden), int(ep)
    if E <= 0 or K <= 0 or H <= 0 or I <= 0 or ep_n <= 0:
        return f"all shape/EP dimensions must be positive (got E={E}, K={K}, H={H}, I={I}, ep={ep_n})"
    if E % ep_n != 0:
        return f"num_experts={E} must be divisible by ep={ep_n}"
    if K > E:
        return f"num_topk={K} exceeds num_experts={E}"
    if prec not in SUPPORTED_PRECISIONS[arch_fam]:
        sup = ", ".join(SUPPORTED_PRECISIONS[arch_fam])
        return f"precision={prec!r} is not supported on {arch_fam} (supported: {sup})"

    if arch_fam == "sm10x":
        if K > 32:
            return f"{prec} on SM10x requires 1 <= num_topk <= 32 (got K={K})"
        if prec == "fp8xfp4":
            if H % 512 != 0:
                return f"fp8xfp4 on SM10x requires hidden % 512 == 0 (got H={H})"
            i_align = fp8xfp4_intermediate_align(kernel_base)
            if I % i_align != 0:
                return (f"fp8xfp4 on SM10x requires intermediate_hidden % {i_align} == 0 "
                        f"(got I={I})")
        elif prec == "fp4xfp4":
            if H % 512 != 0:
                return f"fp4xfp4 on SM10x requires hidden % 512 == 0 (got H={H})"
            if I % 512 != 0:
                return f"fp4xfp4 on SM10x requires intermediate_hidden % 512 == 0 (got I={I})"
        elif prec == "bf16":
            if H > 8192:
                return f"bf16 on SM10x requires hidden <= 8192 (got H={H})"
            if H % 256 != 0:
                return f"bf16 on SM10x requires hidden % 256 == 0 (got H={H})"
            if H > 4096 and H % 512 != 0:
                return f"bf16 on SM10x with hidden > 4096 requires hidden % 512 == 0 (got H={H})"
            if I % 128 != 0:
                return f"bf16 on SM10x requires intermediate_hidden % 128 == 0 (got I={I})"
    elif arch_fam == "sm90":
        if K > 32:
            return f"fp8xfp8 on SM90 requires 1 <= num_topk <= 32 (got K={K})"
        if H > 8192:
            return f"fp8xfp8 on SM90 requires hidden <= 8192 (got H={H})"
        if H % 256 != 0:
            return f"fp8xfp8 on SM90 requires hidden % 256 == 0 (got H={H})"
        if I % 128 != 0:
            return f"fp8xfp8 on SM90 requires intermediate_hidden % 128 == 0 (got I={I})"
    elif arch_fam == "cdna3":
        if ep_n != 8:
            return f"fp8xfp8 on CDNA3 .co runtime requires ep == 8 (got ep={ep_n})"
        if (E // ep_n) > 64:
            return f"fp8xfp8 on CDNA3 EP8 requires E // 8 <= 64 (got E//8={E // ep_n})"
        if K > 12:
            return f"fp8xfp8 on CDNA3 EP8 requires 1 <= num_topk <= 12 (got K={K})"
        if H % 128 != 0:
            return f"fp8xfp8 on CDNA3 EP8 requires hidden % 128 == 0 (got H={H})"
        if I % 128 != 0:
            return f"fp8xfp8 on CDNA3 EP8 requires intermediate_hidden % 128 == 0 (got I={I})"
    return None


def supported_precisions_for_shape(
    num_experts: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    family: str,
    ep: int,
) -> Tuple[str, ...]:
    """Return the tuple of canonical precisions legally supported for this shape on ``family``."""
    arch_fam = normalize_arch_family(family)
    return tuple(
        p for p in SUPPORTED_PRECISIONS[arch_fam]
        if check_shape_precision_supported(num_experts, num_topk, hidden, intermediate_hidden, p, arch_fam, ep) is None
    )
