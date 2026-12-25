"""Capability probing and activation quantization for the ``weave_moe.ops`` facade."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Tuple, Union

from . import ops as _ops  # API symbols resolve through the facade: ops stays the patch point
from .exceptions import WeaveUnsupportedConfigError
from .mega import precision as _precision
if TYPE_CHECKING:
    import torch  # noqa: F401  (annotations are strings; torch is imported lazily at runtime)


@dataclass(frozen=True)
class CapabilityReport:
    """Result of probing whether Weave supports a given MoE layer configuration."""

    supported: bool
    backend: Optional[str]              # "sm100" | "sm90" | "gfx942" | None
    canonical_precision: Optional[str]  # "fp8xfp4" | "fp4xfp4" | "fp8xfp8" | "bf16" | None
    reason: str


def _detect_backend(device: Optional[Any] = None) -> Tuple[Optional[str], str]:
    """Detect ``('sm100' | 'sm90' | 'gfx942' | None, detail_str)`` without failing on CPU hosts."""
    try:
        torch = _ops._get_torch()
    except Exception:
        return None, "PyTorch is not installed"
    try:
        if not torch.cuda.is_available():
            return None, "No CUDA/ROCm GPU device available"
        dev = torch.cuda.current_device() if device is None else device
        if getattr(torch.version, "hip", None):
            props = torch.cuda.get_device_properties(dev)
            gcn = str(getattr(props, "gcnArchName", "") or "").split(":")[0].lower()
            if gcn.startswith("gfx942"):
                return "gfx942", gcn
            return None, f"Unsupported ROCm architecture {gcn!r} (Weave supports gfx942)"
        major, minor = torch.cuda.get_device_capability(dev)
        if major == 10:
            return "sm100", f"sm_{major}{minor}"
        if major == 9:
            return "sm90", f"sm_{major}{minor}"
        return None, f"Unsupported CUDA compute capability sm_{major}{minor} (Weave supports SM90 and SM10x)"
    except Exception as exc:
        return None, f"Failed to query GPU device: {exc}"


def supports_moe_config(
    *,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
    ep_size: int,
    precision_mode: str = "auto",
    num_shared_experts: int = 0,
    activation: str = "swiglu",
    device: Optional[Any] = None,
    backend_override: Optional[str] = None,
    kernel_base: Optional[str] = None,
) -> CapabilityReport:
    """Side-effect-free capability check for inference framework routing and fallback."""
    if backend_override is not None:
        backend, detail = str(backend_override), str(backend_override)
    else:
        backend, detail = _ops._detect_backend(device)
    if backend is None:
        return _ops.CapabilityReport(False, None, None, detail)

    canon, prec_err = _ops._resolve_precision_for_backend(backend, precision_mode)
    if prec_err is not None or canon is None:
        return _ops.CapabilityReport(False, backend, None, prec_err or "Unsupported precision")

    E, K, H, I, ep, shared = (
        int(num_experts), int(top_k), int(hidden_size),
        int(intermediate_size), int(ep_size), int(num_shared_experts),
    )
    act = str(activation or "swiglu").strip().lower()
    if act == "silu":
        act = "swiglu"

    if ep < 1:
        return _ops.CapabilityReport(False, backend, canon, f"ep_size must be >= 1, got {ep}")
    if E <= 0 or E % ep != 0:
        return _ops.CapabilityReport(
            False, backend, canon,
            f"num_experts ({E}) must be positive and divisible by ep_size ({ep})")
    if E > 2048 or (E // ep) > 512:
        return _ops.CapabilityReport(
            False, backend, canon,
            f"num_experts={E} (local={E // ep}) exceeds Weave limits (E<=2048, E/EP<=512)")
    if K <= 0 or K > E:
        return _ops.CapabilityReport(False, backend, canon, f"top_k ({K}) must satisfy 1 <= top_k <= num_experts ({E})")
    if H <= 0 or I <= 0:
        return _ops.CapabilityReport(
            False, backend, canon,
            f"hidden_size ({H}) and intermediate_size ({I}) must be positive")
    if shared < 0:
        return _ops.CapabilityReport(False, backend, canon, f"num_shared_experts ({shared}) must be >= 0")
    if shared > 0:
        # No backend fuses shared experts yet and transform_moe_weights refuses the
        # weights, so capability must not advertise a config that silently drops them.
        return _ops.CapabilityReport(
            False, backend, canon,
            f"shared experts are not implemented (num_shared_experts={shared}); "
            "run them as a separate dense path")
    # csrc/nv/apis/mega_moe_validation.hpp: num_topk <= 32 for every NV precision.
    if backend in ("sm100", "sm90") and K > 32:
        return _ops.CapabilityReport(False, backend, canon,
                                     f"Weave NV kernels require top_k <= 32, got {K}")
    # layout/sym_buffer.cuh: kNumMaxRanks = 72 sizes the per-rank offset table.
    if backend in ("sm100", "sm90") and ep > 72:
        return _ops.CapabilityReport(False, backend, canon,
                                     f"Weave NV symmetric buffer supports at most 72 ranks "
                                     f"(kNumMaxRanks), got ep_size={ep}")

    if backend == "sm100":
        if act != "swiglu":
            return _ops.CapabilityReport(False, backend, canon, f"SM10x Weave supports swiglu only, got {activation!r}")
        # Share the factory's exact (precision, kernel_base) legality predicate so a
        # removed/retired base (fp8xfp4 v1, fp8xfp4 v2_sgl, fp4xfp4 v2) is reported
        # unsupported here instead of supported=True followed by a factory raise.
        from .backends.nv.kernel_base import sm100_precision_base_legality
        _, base_err = sm100_precision_base_legality(canon, kernel_base)
        if base_err is not None:
            return _ops.CapabilityReport(False, backend, canon, str(base_err))
        if canon == "fp4xfp4":
            if H % 512 != 0 or I % 512 != 0:
                return _ops.CapabilityReport(
                    False, backend, canon,
                    f"SM10x NVFP4 (fp4xfp4) requires hidden_size%512==0 and intermediate_size%512==0, got H={H}, I={I}",
                )
            if K + (1 if shared > 0 else 0) > 32:
                return _ops.CapabilityReport(
                    False, backend, canon,
                    f"SM10x NVFP4 requires top_k + has_shared <= 32, got K={K}")
        elif canon == "fp8xfp4":
            # hidden/32 must be 16B TMA aligned on both bases. The intermediate
            # alignment depends on the base: v1's M-major per-32 scale rows need
            # I%512, the v2 bases only need I%block_k (128 by default). Applying the
            # v1 rule everywhere wrongly rejected I=768 on the default v2 base.
            i_align = _precision.fp8xfp4_intermediate_align(kernel_base)
            if H % 512 != 0 or I % i_align != 0:
                return _ops.CapabilityReport(
                    False, backend, canon,
                    f"SM10x fp8xfp4 requires hidden_size%512==0 and "
                    f"intermediate_size%{i_align}==0, got H={H}, I={I}",
                )
            # The pull config caps the hidden row at 16384 activation *bytes*; the
            # element ceiling depends on the base (v2 pulls 1B FP8, v1 stages 2B BF16).
            elem_bytes = _precision.fp8xfp4_activation_elem_bytes(kernel_base)
            if elem_bytes * H > 16384:
                return _ops.CapabilityReport(
                    False, backend, canon,
                    f"SM10x fp8xfp4 pull config caps the hidden row at 16384 bytes "
                    f"({16384 // elem_bytes} elements at {elem_bytes}B/element on this "
                    f"kernel base), got H={H}",
                )
        else:
            # BF16 combine (sm100_bf16_mega_moe.cuh): kNumChunkBytes = 2*H/kNumChunks
            # must be a multiple of 512B (32 uint4 per lane), and kNumChunks is 1 only
            # while H <= 4096. H%128 alone lets H=1152 through to a static_assert failure.
            if H > 8192 or H % 256 != 0 or (H > 4096 and H % 512 != 0) or I % 128 != 0:
                return _ops.CapabilityReport(
                    False, backend, canon,
                    f"SM10x {canon} requires hidden_size<=8192, hidden_size%256==0 "
                    f"(hidden_size%512==0 when hidden_size>4096) and intermediate_size%128==0, "
                    f"got H={H}, I={I}",
                )
        return _ops.CapabilityReport(True, backend, canon, "ok")

    if backend == "sm90":
        if act != "swiglu":
            return _ops.CapabilityReport(False, backend, canon, f"SM90 Weave supports swiglu only, got {activation!r}")
        if shared != 0:
            return _ops.CapabilityReport(False, backend, canon,
                                         f"SM90 Weave does not fuse shared experts (got {shared})")
        if H % 256 != 0 or I % 128 != 0:
            return _ops.CapabilityReport(
                False, backend, canon,
                f"SM90 fp8xfp8 requires hidden_size%256==0 and intermediate_size%128==0, got H={H}, I={I}",
            )
        return _ops.CapabilityReport(True, backend, canon, "ok")

    if backend == "gfx942":
        if act != "swiglu":
            return _ops.CapabilityReport(False, backend, canon,
                                         f"MI308X gfx942 supports swiglu only, got {activation!r}")
        if shared != 0:
            return _ops.CapabilityReport(False, backend, canon,
                                         f"MI308X gfx942 does not fuse shared experts (got {shared})")
        if ep != 8:
            return _ops.CapabilityReport(
                False, backend, canon,
                f"MI308X gfx942 unified runtime currently requires ep_size==8, got {ep}")
        if (E // ep) > 64:
            # The EP8 device entry guard refuses local_experts > 64 and returns
            # without writing y, so accepting it here would silently produce zeros.
            return _ops.CapabilityReport(
                False, backend, canon,
                f"MI308X gfx942 requires num_experts/ep_size <= 64, got E={E}, ep={ep}")
        if not (1 <= K <= 12):
            return _ops.CapabilityReport(False, backend, canon, f"MI308X gfx942 requires 1 <= top_k <= 12, got {K}")
        if H % 128 != 0 or I % 128 != 0:
            return _ops.CapabilityReport(
                False, backend, canon,
                f"MI308X gfx942 requires hidden_size%128==0 and intermediate_size%128==0, got H={H}, I={I}",
            )
        # The production EP8 buffer only allocates for the six prebuilt model shapes
        # (Gfx942Ep8Buffer.__init__ -> _known_spec); advertise exactly that set.
        from .backends.amd.ep8_runtime import MODEL_SPECS
        if not any((s.experts, s.topk, s.hidden, s.intermediate) == (E, K, H, I)
                   for s in MODEL_SPECS.values()):
            supported = ", ".join(
                f"({s.experts},{s.topk},{s.hidden},{s.intermediate})" for s in MODEL_SPECS.values())
            return _ops.CapabilityReport(
                False, backend, canon,
                f"MI308X gfx942 prebuilt artifacts cover only {supported}; "
                f"got (E={E},K={K},H={H},I={I})",
            )
        return _ops.CapabilityReport(True, backend, canon, "ok")

    return _ops.CapabilityReport(False, backend, canon, f"Unsupported backend {backend!r}")


def _quantize_to_fp4_e2m1_rne(x: "torch.Tensor") -> "torch.Tensor":
    """Round-to-nearest-even E2M1 quantization matching ``cvt.rn.satfinite.e2m1x2.f32``."""
    torch = _ops._get_torch()
    ax = x.abs()
    code = torch.zeros_like(x, dtype=torch.uint8)
    for boundary in (0.25, 1.25, 2.5, 5.0):
        code += (ax > boundary).to(torch.uint8)
    for boundary in (0.75, 1.75, 3.5):
        code += (ax >= boundary).to(torch.uint8)
    code |= (((x < 0) & (code != 0)).to(torch.uint8) << 3)
    return code.view(torch.int8)


def quantize_nvfp4(
    x: "torch.Tensor",
    inv_global_scale: Optional[Union[float, "torch.Tensor"]] = None,
    pack_sf: bool = True,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """CUDA-graph-safe per-16-element NVFP4 (E2M1 + E4M3) quantization.

    ``inv_global_scale`` equals ``1.0 / global_scale`` (ModelOpt ``input_scale_quant``).
    Produces packed ``int8`` ``[M, N // 2]`` and (when ``pack_sf=True``) packed ``int32``
    ``[M, N // 64]`` without any host-device synchronization.
    """
    torch = _ops._get_torch()
    gran_k = 16
    m, n = x.shape
    if n % (gran_k * 4) != 0:
        raise WeaveUnsupportedConfigError(f"NVFP4 quantization requires N % 64 == 0, got N={n}")
    blocks = x.float().view(m, n // gran_k, gran_k)
    amax = blocks.abs().amax(dim=2)
    if inv_global_scale is None:
        sf_e4m3 = (amax / 6.0).clamp(2.0 ** -9, 448.0).to(torch.float8_e4m3fn)
        elem_inv_scale = 1.0 / sf_e4m3.float()
    else:
        inv_g = inv_global_scale.float() if isinstance(inv_global_scale, torch.Tensor) else float(inv_global_scale)
        sf_e4m3 = (amax / 6.0 * inv_g).clamp(2.0 ** -9, 448.0).to(torch.float8_e4m3fn)
        elem_inv_scale = inv_g / sf_e4m3.float()
    codes = _ops._quantize_to_fp4_e2m1_rne(blocks * elem_inv_scale.unsqueeze(2)).view(m, n // 2, 2)
    packed = ((codes[:, :, 0] & 0x0F) | ((codes[:, :, 1] & 0x0F) << 4)).contiguous()
    if pack_sf:
        return packed, sf_e4m3.view(torch.uint8).contiguous().view(torch.int32)
    return packed, sf_e4m3.float()


def mega_moe_pre_dispatch(
    hidden_states: "torch.Tensor",
    topk_idx: "torch.Tensor",
    topk_weights: "torch.Tensor",
    sym_buffer: Any,
    *,
    mma_type: Optional[str] = None,
    weight_scale: float = 1.0,
    inv_global_scale: float = 1.0,
    per_token_scale: bool = False,
) -> int:
    """Quantize BF16 activations straight into the symmetric buffer, in one launch.

    Produces byte-identical ``x`` / ``x_sf`` / ``topk_idx`` / ``topk_weights``
    slots to the elementwise path in :meth:`BaseSymmBuffer.stage_inputs`, without
    the intermediate tensors and ~40 kernel launches that path needs.
    CUDA-graph-safe. SM10x ``fp4xfp4`` (NVFP4) and ``fp8xfp4`` (MXFP8) only;
    returns the number of staged rows.

    ``per_token_scale`` selects upstream's NVFP4 recipe (the v2 kernel contract):
    the outer scale is per token, ``pts = max(row_absmax, 1e-4) / (448*6)``, and is
    written to the buffer's ``x_scales`` slot. Requires a v2 buffer.
    """
    from . import _C

    torch = _ops._get_torch()
    inner = getattr(sym_buffer, "_inner", sym_buffer)
    mma = str(mma_type or getattr(inner, "mma_type", "fp4xfp4"))
    if mma not in ("fp4xfp4", "fp8xfp4"):
        raise WeaveUnsupportedConfigError(f"mega_moe_pre_dispatch supports fp4xfp4/fp8xfp4, got {mma!r}")
    t = int(hidden_states.shape[0])
    if t == 0:
        inner.topk_idx[:0].copy_(topk_idx[:0].to(inner.topk_idx.dtype))
        return 0
    if t > int(inner.num_max_tokens_per_rank):
        raise WeaveUnsupportedConfigError(
            f"num_tokens ({t}) exceeds buffer num_max_tokens_per_rank ({inner.num_max_tokens_per_rank})"
        )
    if hidden_states.dtype != torch.bfloat16:
        hidden_states = hidden_states.to(torch.bfloat16)
    x_scales = None
    if per_token_scale:
        if mma != "fp4xfp4":
            raise WeaveUnsupportedConfigError(
                f"per_token_scale is NVFP4 only, got mma_type={mma!r}")
        x_scales = getattr(inner, "x_scales", None)
        if x_scales is None:
            raise WeaveUnsupportedConfigError(
                "per_token_scale needs a v2 symmetric buffer (the v1 NVFP4 layout has no "
                "x_scales slot); allocate with WEAVE_KERNEL_BASE=v2")
    _C.mega_moe_pre_dispatch(
        hidden_states.contiguous(), topk_idx.contiguous(), topk_weights.contiguous(),
        inner.x, inner.x_sf, inner.topk_idx, inner.topk_weights,
        mma_type=mma, weight_scale=float(weight_scale),
        inv_global_scale=float(inv_global_scale),
        buf_x_scales=x_scales,
    )
    return t
