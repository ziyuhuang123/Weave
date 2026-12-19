"""Framework-facing stable public API for ``weave_moe``.

All inference framework integrations (such as SGLang's ``weave_moe_backend``)
call only the symbols exported here:
  - :class:`CapabilityReport`, :func:`supports_moe_config`
  - :class:`BaseSymmBuffer`, :func:`allocate_symm_buffer`
  - :class:`TransformedMoEWeights`, :func:`transform_moe_weights`
  - :func:`weave_mega_moe`
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional, Tuple, Union

from .exceptions import WeaveIPCError, WeaveUnsupportedConfigError
from .mega import precision as _precision


def _get_torch():
    import torch
    return torch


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
        torch = _get_torch()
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


def _resolve_precision_for_backend(backend: str, precision_mode: str) -> Tuple[Optional[str], Optional[str]]:
    raw = str(precision_mode or "auto").strip().lower()
    if raw in ("", "auto"):
        return ("fp8xfp4", None) if backend == "sm100" else ("fp8xfp8", None)
    if backend == "sm100" and raw in ("fp8xfp8", "fp8", "mxfp8"):
        # The SM10x mega MoE heuristics only accept fp8xfp4 / fp4xfp4 / bf16xbf16;
        # an fp8xfp8 symmetric buffer trips DG_HOST_ASSERT(mma_type_str == "fp8xfp4").
        return None, (
            "fp8xfp8 (FP8 weights) is not available on SM10x; use fp8xfp4 (MXFP4 weights, "
            "FP8 activations), fp4xfp4 (NVFP4) or bf16"
        )
    try:
        canon = _precision.canonical_precision(raw, source="precision_mode")
    except ValueError as exc:
        return None, str(exc)
    if backend == "sm100" and canon not in ("fp8xfp4", "fp4xfp4", "bf16"):
        return None, f"precision_mode={precision_mode!r} is unsupported on SM10x (expected fp8xfp4/fp4xfp4/bf16)"
    if backend in ("sm90", "gfx942") and canon != "fp8xfp8":
        return None, f"precision_mode={precision_mode!r} is unsupported on {backend} (expected fp8xfp8)"
    return canon, None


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
        backend, detail = _detect_backend(device)
    if backend is None:
        return CapabilityReport(False, None, None, detail)

    canon, prec_err = _resolve_precision_for_backend(backend, precision_mode)
    if prec_err is not None or canon is None:
        return CapabilityReport(False, backend, None, prec_err or "Unsupported precision")

    E, K, H, I, ep, shared = (
        int(num_experts), int(top_k), int(hidden_size),
        int(intermediate_size), int(ep_size), int(num_shared_experts),
    )
    act = str(activation or "swiglu").strip().lower()
    if act == "silu":
        act = "swiglu"

    if ep < 1:
        return CapabilityReport(False, backend, canon, f"ep_size must be >= 1, got {ep}")
    if E <= 0 or E % ep != 0:
        return CapabilityReport(False, backend, canon, f"num_experts ({E}) must be positive and divisible by ep_size ({ep})")
    if E > 2048 or (E // ep) > 512:
        return CapabilityReport(False, backend, canon, f"num_experts={E} (local={E // ep}) exceeds Weave limits (E<=2048, E/EP<=512)")
    if K <= 0 or K > E:
        return CapabilityReport(False, backend, canon, f"top_k ({K}) must satisfy 1 <= top_k <= num_experts ({E})")
    if H <= 0 or I <= 0:
        return CapabilityReport(False, backend, canon, f"hidden_size ({H}) and intermediate_size ({I}) must be positive")
    if shared < 0:
        return CapabilityReport(False, backend, canon, f"num_shared_experts ({shared}) must be >= 0")
    if shared > 0:
        # No backend fuses shared experts yet and transform_moe_weights refuses the
        # weights, so capability must not advertise a config that silently drops them.
        return CapabilityReport(
            False, backend, canon,
            f"shared experts are not implemented (num_shared_experts={shared}); "
            "run them as a separate dense path")
    # csrc/apis/mega_moe_validation.hpp: num_topk <= 32 for every NV precision.
    if backend in ("sm100", "sm90") and K > 32:
        return CapabilityReport(False, backend, canon, f"Weave NV kernels require top_k <= 32, got {K}")
    # layout/sym_buffer.cuh: kNumMaxRanks = 72 sizes the per-rank offset table.
    if backend in ("sm100", "sm90") and ep > 72:
        return CapabilityReport(
            False, backend, canon,
            f"Weave NV symmetric buffer supports at most 72 ranks (kNumMaxRanks), got ep_size={ep}",
        )

    if backend == "sm100":
        if act != "swiglu":
            return CapabilityReport(False, backend, canon, f"SM10x Weave supports swiglu only, got {activation!r}")
        raw_kb = kernel_base if kernel_base is not None else os.environ.get("WEAVE_KERNEL_BASE")
        kb_s = str(raw_kb or "").strip().lower()
        if not kb_s or kb_s == "auto":
            eff_kb = "v1" if canon == "fp4xfp4" else "v2"
        elif kb_s in ("v1", "legacy"):
            eff_kb = "v1"
        elif kb_s in ("v2", "v2_inference", "inference"):
            eff_kb = "v2"
        elif kb_s in ("v2_sgl", "sgl", "upstream"):
            eff_kb = "v2_sgl"
        else:
            return CapabilityReport(False, backend, canon, f"Unsupported SM10x kernel_base={raw_kb!r}")
        if canon == "fp8xfp4" and eff_kb == "v1":
            return CapabilityReport(
                False, backend, canon,
                "WEAVE_KERNEL_BASE=v1 is no longer supported for SM10x fp8xfp4; use v2 or v2_sgl",
            )
        if canon == "fp4xfp4":
            if H % 512 != 0 or I % 512 != 0:
                return CapabilityReport(
                    False, backend, canon,
                    f"SM10x NVFP4 (fp4xfp4) requires hidden_size%512==0 and intermediate_size%512==0, got H={H}, I={I}",
                )
            if K + (1 if shared > 0 else 0) > 32:
                return CapabilityReport(False, backend, canon, f"SM10x NVFP4 requires top_k + has_shared <= 32, got K={K}")
        elif canon == "fp8xfp4":
            i_align = 512 if eff_kb == "v1" else _precision.fp8xfp4_intermediate_align()
            if H % 512 != 0 or I % i_align != 0:
                return CapabilityReport(
                    False, backend, canon,
                    f"SM10x fp8xfp4 requires hidden_size%512==0 and "
                    f"intermediate_size%{i_align}==0, got H={H}, I={I}",
                )
            # Pull config caps the hidden row at 16384 activation bytes:
            # v2 pulls 1B FP8 elements (up to H=16384), v1 stages 2B BF16 (up to H=8192).
            elem_bytes = 2 if eff_kb == "v1" else 1
            if elem_bytes * H > 16384:
                return CapabilityReport(
                    False, backend, canon,
                    f"SM10x fp8xfp4 pull config caps hidden row at 16384 bytes "
                    f"({16384 // elem_bytes} elements at {elem_bytes}B/elem), got H={H}",
                )
        else:
            # BF16 combine (sm100_bf16_mega_moe.cuh): kNumChunkBytes = 2*H/kNumChunks
            # must be a multiple of 512B (32 uint4 per lane), and kNumChunks is 1 only
            # while H <= 4096. H%128 alone lets H=1152 through to a static_assert failure.
            if H > 8192 or H % 256 != 0 or (H > 4096 and H % 512 != 0) or I % 128 != 0:
                return CapabilityReport(
                    False, backend, canon,
                    f"SM10x {canon} requires hidden_size<=8192, hidden_size%256==0 "
                    f"(hidden_size%512==0 when hidden_size>4096) and intermediate_size%128==0, "
                    f"got H={H}, I={I}",
                )
        return CapabilityReport(True, backend, canon, "ok")

    if backend == "sm90":
        if act != "swiglu":
            return CapabilityReport(False, backend, canon, f"SM90 Weave supports swiglu only, got {activation!r}")
        if shared != 0:
            return CapabilityReport(False, backend, canon, f"SM90 Weave does not fuse shared experts (got {shared})")
        if H % 256 != 0 or I % 128 != 0:
            return CapabilityReport(
                False, backend, canon,
                f"SM90 fp8xfp8 requires hidden_size%256==0 and intermediate_size%128==0, got H={H}, I={I}",
            )
        return CapabilityReport(True, backend, canon, "ok")

    if backend == "gfx942":
        if act != "swiglu":
            return CapabilityReport(False, backend, canon, f"MI308X gfx942 supports swiglu only, got {activation!r}")
        if shared != 0:
            return CapabilityReport(False, backend, canon, f"MI308X gfx942 does not fuse shared experts (got {shared})")
        if ep != 8:
            return CapabilityReport(False, backend, canon, f"MI308X gfx942 unified runtime currently requires ep_size==8, got {ep}")
        if (E // ep) > 64:
            # The EP8 device entry guard refuses local_experts > 64 and returns
            # without writing y, so accepting it here would silently produce zeros.
            return CapabilityReport(False, backend, canon, f"MI308X gfx942 requires num_experts/ep_size <= 64, got E={E}, ep={ep}")
        if not (1 <= K <= 12):
            return CapabilityReport(False, backend, canon, f"MI308X gfx942 requires 1 <= top_k <= 12, got {K}")
        if H % 128 != 0 or I % 128 != 0:
            return CapabilityReport(
                False, backend, canon,
                f"MI308X gfx942 requires hidden_size%128==0 and intermediate_size%128==0, got H={H}, I={I}",
            )
        return CapabilityReport(True, backend, canon, "ok")

    return CapabilityReport(False, backend, canon, f"Unsupported backend {backend!r}")


def _quantize_to_fp4_e2m1_rne(x: "torch.Tensor") -> "torch.Tensor":
    """Round-to-nearest-even E2M1 quantization matching ``cvt.rn.satfinite.e2m1x2.f32``."""
    torch = _get_torch()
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
    torch = _get_torch()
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
    codes = _quantize_to_fp4_e2m1_rne(blocks * elem_inv_scale.unsqueeze(2)).view(m, n // 2, 2)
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

    torch = _get_torch()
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


class BaseSymmBuffer:
    """Unified framework-facing wrapper over SM10x, SM90, and MI308X symmetric buffers."""

    def __init__(self, inner: Any, backend_name: str, precision_mode: str,
                 kernel_base: Optional[str] = None):
        self._inner = inner
        self.backend_name = backend_name
        self.precision_mode = precision_mode
        self.kernel_base = kernel_base if kernel_base is not None else getattr(inner, "kernel_base", "v1")
        self.last_selection: Any = None
        self._destroyed = False

    @property
    def group(self):
        return self._inner.group

    @property
    def ep_size(self) -> int:
        return int(self._inner.group.size()) if self._inner.group is not None else 0

    @property
    def rank(self) -> int:
        return int(self._inner.group.rank()) if self._inner.group is not None else 0

    @property
    def num_experts(self) -> int:
        return int(self._inner.num_experts)

    @property
    def num_topk(self) -> int:
        return int(self._inner.num_topk)

    @property
    def hidden(self) -> int:
        return int(self._inner.hidden)

    @property
    def intermediate_hidden(self) -> int:
        return int(self._inner.intermediate_hidden)

    @property
    def num_shared_experts(self) -> int:
        return int(getattr(self._inner, "num_shared_experts", 0) or 0)

    @property
    def num_max_tokens_per_rank(self) -> int:
        return int(self._inner.num_max_tokens_per_rank)

    @property
    def mma_type(self) -> str:
        return str(getattr(self._inner, "mma_type", self.precision_mode))

    @property
    def x(self):
        return self._inner.x

    @property
    def x_sf(self):
        return self._inner.x_sf

    @property
    def topk_idx(self):
        return self._inner.topk_idx

    @property
    def topk_weights(self):
        return self._inner.topk_weights

    def stage_inputs(
        self,
        hidden_states: "torch.Tensor",
        topk_idx: "torch.Tensor",
        topk_weights: "torch.Tensor",
        *,
        x_scale: Optional["torch.Tensor"] = None,
        routed_scaling_factor: float = 1.0,
        input_scale_quant: Optional[Union[float, "torch.Tensor"]] = None,
        bucket_tokens: Optional[int] = None,
    ) -> int:
        """Stage input activations and routing metadata into symmetric slots (CUDA-graph-safe)."""
        if self._destroyed:
            raise WeaveIPCError("Symmetric buffer has already been destroyed")
        torch = _get_torch()
        t = int(hidden_states.shape[0])
        bucket = t if bucket_tokens is None else int(bucket_tokens)
        if t < 0 or bucket < t or bucket > self.num_max_tokens_per_rank:
            raise WeaveUnsupportedConfigError(
                f"invalid token/bucket shape: num_tokens={t}, bucket={bucket}, "
                f"capacity={self.num_max_tokens_per_rank}"
            )
        if int(topk_idx.shape[0]) not in (t, bucket) or int(topk_weights.shape[0]) not in (t, bucket):
            raise ValueError(
                f"routing row mismatch: topk_idx={tuple(topk_idx.shape)}, "
                f"topk_weights={tuple(topk_weights.shape)} vs valid={t}, bucket={bucket}"
            )
        inner = self._inner

        def _scrub_tail() -> None:
            if bucket <= t:
                return
            if getattr(inner, "x", None) is not None:
                inner.x[t:bucket].zero_()
            if getattr(inner, "x_sf", None) is not None:
                inner.x_sf[t:bucket].zero_()
            inner.topk_idx[t:bucket].fill_(-1)
            inner.topk_weights[t:bucket].zero_()

        if x_scale is not None:
            if x_scale.ndim != 2:
                raise ValueError(f"x_scale must be 2D [tokens, scale_cols], got shape {tuple(x_scale.shape)}")
            if int(x_scale.shape[0]) not in (t, bucket):
                raise ValueError(f"x_scale rows ({x_scale.shape[0]}) must match valid={t} or bucket={bucket}")
            if self.precision_mode == "bf16" or hidden_states.dtype == torch.bfloat16:
                raise ValueError("x_scale cannot be supplied with unquantized BF16 hidden_states")
            x_scale = x_scale[:t]
            slot_sf = getattr(inner, "x_sf", None)
            if slot_sf is not None:
                if int(x_scale.shape[1]) != int(slot_sf.shape[1]):
                    raise ValueError(
                        f"x_scale width mismatch: got {tuple(x_scale.shape)}, expected cols={slot_sf.shape[1]}"
                    )
                if self.backend_name == "sm100" and self.precision_mode == "fp4xfp4":
                    if x_scale.dtype not in (torch.int32, torch.uint8):
                        raise ValueError(f"SM100 fp4xfp4 x_scale dtype must be int32/uint8, got {x_scale.dtype}")
                elif x_scale.dtype != slot_sf.dtype:
                    raise ValueError(f"x_scale dtype mismatch: got {x_scale.dtype}, expected {slot_sf.dtype}")

        topk_idx = topk_idx[:t]
        topk_weights = topk_weights[:t]

        if t == 0:
            # A 0-row copy still bumps topk_idx._version so version-tracking callers
            # stay in lockstep across busy and idle (0-token) EP ranks.
            inner.topk_idx[:0].copy_(topk_idx[:0].to(inner.topk_idx.dtype))
            _scrub_tail()
            return 0

        fold_routed = (self.precision_mode != "fp4xfp4" or self.kernel_base == "v2")
        # The v2 (upstream) NVFP4 kernel dequantizes activations as
        # e2m1 * e4m3(sf) * x_scales[token]: the outer scale is per token and lives
        # in the buffer, so staging must write that slot too (per_token_scale).
        v2_nvfp4 = (self.kernel_base == "v2" and self.precision_mode == "fp4xfp4")
        if (self.backend_name == "sm100" and self.precision_mode in ("fp4xfp4", "fp8xfp4")
                and x_scale is None
                and (v2_nvfp4
                     or (hidden_states.dtype == torch.bfloat16
                         and (input_scale_quant is None
                              or (self.precision_mode == "fp4xfp4"
                                  and isinstance(input_scale_quant, float)))))):
            inv_g = (float(input_scale_quant)
                     if not v2_nvfp4 and self.precision_mode == "fp4xfp4"
                     and input_scale_quant is not None
                     else 1.0)
            staged = mega_moe_pre_dispatch(
                hidden_states, topk_idx, topk_weights, inner,
                mma_type=self.precision_mode,
                weight_scale=float(routed_scaling_factor) if fold_routed else 1.0,
                inv_global_scale=inv_g,
                per_token_scale=v2_nvfp4,
            )
            _scrub_tail()
            return staged
        if self.backend_name == "sm100":
            if self.precision_mode == "bf16":
                inner.x[:t].copy_(hidden_states.to(torch.bfloat16))
            elif self.precision_mode == "fp4xfp4":
                if hidden_states.dtype in (torch.uint8, torch.int8) and x_scale is not None:
                    inner.x[:t].copy_(hidden_states.view(torch.uint8))
                    inner.x_sf[:t].copy_(x_scale.view(torch.int32))
                else:
                    x_q, x_sf = quantize_nvfp4(hidden_states, inv_global_scale=input_scale_quant, pack_sf=True)
                    inner.x[:t].copy_(x_q.view(torch.uint8))
                    inner.x_sf[:t].copy_(x_sf)
            else:
                # SM10x fp8xfp4 (MXFP8 per-32 packed UE8M0 activations)
                if hidden_states.dtype == torch.float8_e4m3fn and x_scale is not None and x_scale.dtype == torch.int32:
                    inner.x[:t].copy_(hidden_states)
                    inner.x_sf[:t].copy_(x_scale)
                else:
                    from .utils.math import per_token_cast_to_fp8
                    x_fp8, x_sf = per_token_cast_to_fp8(
                        hidden_states, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True
                    )
                    inner.x[:t].copy_(x_fp8)
                    inner.x_sf[:t].copy_(x_sf)
        elif self.backend_name == "sm90":
            if hidden_states.dtype == torch.float8_e4m3fn and x_scale is not None and x_scale.dtype == torch.float32:
                inner.x[:t].copy_(hidden_states)
                inner.x_sf[:t].copy_(x_scale)
            else:
                from .utils.math import per_token_cast_to_fp8
                x_fp8, x_sf = per_token_cast_to_fp8(hidden_states, use_ue8m0=False, gran_k=128)
                inner.x[:t].copy_(x_fp8)
                inner.x_sf[:t].copy_(x_sf)
        elif self.backend_name == "gfx942":
            fp8_dtype = getattr(torch, "float8_e4m3fnuz", torch.float8_e4m3fn)
            if hidden_states.dtype == fp8_dtype and x_scale is not None and x_scale.dtype == torch.float32:
                inner.x[:t].copy_(hidden_states)
                inner.x_sf[:t].copy_(x_scale)
            else:
                h = hidden_states.shape[1]
                blocks = hidden_states.float().view(t, h // 128, 128)
                sf = (blocks.abs().amax(dim=2) / 240.0).clamp_min(1e-4)
                x_q = (blocks / sf.unsqueeze(2)).to(fp8_dtype).view(t, h)
                inner.x[:t].copy_(x_q)
                inner.x_sf[:t].copy_(sf)
        else:
            raise WeaveUnsupportedConfigError(f"Unsupported backend {self.backend_name!r}")

        inner.topk_idx[:t].copy_(topk_idx.to(inner.topk_idx.dtype))
        tw = topk_weights.to(inner.topk_weights.dtype)
        if routed_scaling_factor != 1.0 and fold_routed:
            tw = tw * float(routed_scaling_factor)
        inner.topk_weights[:t].copy_(tw)
        _scrub_tail()
        return t

    def destroy(self) -> None:
        """Idempotently release underlying symmetric / IPC memory handles."""
        if self._destroyed:
            return
        self._destroyed = True
        if hasattr(self._inner, "destroy"):
            self._inner.destroy()


def allocate_symm_buffer(
    group: Any,
    *,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden_size: int,
    intermediate_size: int,
    precision_mode: str = "auto",
    num_shared_experts: int = 0,
    activation: str = "swiglu",
    base: Optional[BaseSymmBuffer] = None,
    kernel_base: Optional[str] = None,
) -> BaseSymmBuffer:
    """Allocate a hardware-appropriate symmetric communication buffer for Weave MoE.

    On SM10x, ``kernel_base`` (or ``WEAVE_KERNEL_BASE``) selects
    the shared v2 base across ``fp8xfp4`` (v2_inference) and ``fp4xfp4``
    (``SymmBufferV2``). ``'v1'`` (or ``'legacy'``) selects the v1 fallback for
    ``fp4xfp4`` and ``bf16``; ``fp8xfp4`` rejects it because its v1 kernel was removed.
    """
    ep_size = int(group.size())
    report = supports_moe_config(
        num_experts=num_experts,
        top_k=num_topk,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        ep_size=ep_size,
        precision_mode=precision_mode,
        num_shared_experts=num_shared_experts,
        activation=activation,
        kernel_base=kernel_base,
    )
    if not report.supported or report.backend is None or report.canonical_precision is None:
        raise WeaveUnsupportedConfigError(report.reason)

    act = "swiglu" if str(activation).strip().lower() == "silu" else str(activation).strip().lower()
    from .mega import (
        Gfx942Ep8Buffer,
        create_sm100_symm_buffer,
        get_symm_buffer_for_sm90_mega_moe,
    )

    try:
        if report.backend == "sm100":
            base_inner = base._inner if isinstance(base, BaseSymmBuffer) else base
            inner = create_sm100_symm_buffer(
                group,
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                hidden_size,
                intermediate_size,
                num_shared_experts=num_shared_experts,
                canonical_precision=report.canonical_precision,
                activation=act,
                base=base_inner,
                kernel_base=kernel_base,
            )
            return BaseSymmBuffer(inner, "sm100", report.canonical_precision,
                                  kernel_base=getattr(inner, "kernel_base", "v1"))

        if report.backend == "sm90":
            inner = get_symm_buffer_for_sm90_mega_moe(
                group,
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                hidden_size,
                intermediate_size,
                use_fp8_dispatch=True,
                activation=act,
            )
            return BaseSymmBuffer(inner, "sm90", "fp8xfp8")

        if report.backend == "gfx942":
            inner = Gfx942Ep8Buffer(
                group,
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                hidden_size,
                intermediate_size,
                num_shared_experts=num_shared_experts,
                mma_type="fp8xfp8",
                activation=act,
            )
            return BaseSymmBuffer(inner, "gfx942", "fp8xfp8")
    except WeaveUnsupportedConfigError:
        raise
    except Exception as exc:
        raise WeaveIPCError(f"Failed to allocate Weave symmetric buffer on {report.backend}: {exc}") from exc

    raise WeaveUnsupportedConfigError(f"Unsupported backend {report.backend!r}")


@dataclass
class TransformedMoEWeights:
    """Converted MoE weights ready for :func:`weave_mega_moe`."""

    l1_weights: Any
    l2_weights: Any
    shared_l1_weights: Any = None
    shared_l2_weights: Any = None
    precision_mode: str = ""
    backend_name: str = ""
    l1_alphas: Optional[Any] = None
    l2_alphas: Optional[Any] = None
    a2_scales: Optional[Any] = None
    input_scale_quant: Optional[float] = None


def _dequant_block_fp8_2d(
    w_fp8: "torch.Tensor",
    scale_inv: "torch.Tensor",
    block_n: int = 128,
    block_k: int = 128,
) -> "torch.Tensor":
    n, k = w_fp8.shape
    return (
        w_fp8.float().view(n // block_n, block_n, k // block_k, block_k)
        * scale_inv.float().view(n // block_n, 1, k // block_k, 1)
    ).reshape(n, k)


def transform_moe_weights(
    w13_weight: "torch.Tensor",
    w2_weight: "torch.Tensor",
    *,
    w13_scale: Optional["torch.Tensor"] = None,
    w2_scale: Optional["torch.Tensor"] = None,
    precision_mode: str = "auto",
    shared_w13: Optional[Tuple["torch.Tensor", ...]] = None,
    shared_w2: Optional[Tuple["torch.Tensor", ...]] = None,
    sym_buffer: Optional[BaseSymmBuffer] = None,
    g1_alphas: Optional["torch.Tensor"] = None,
    g1_alphas_up: Optional["torch.Tensor"] = None,
    g2_alphas: Optional["torch.Tensor"] = None,
    w13_input_scale_quant: Optional["torch.Tensor"] = None,
    w2_input_scale_quant: Optional["torch.Tensor"] = None,
    weight_format: str = "auto",
    block_size: Optional[Tuple[int, int]] = None,
    activation: str = "swiglu",
) -> TransformedMoEWeights:
    """Convert framework-loaded MoE weights into the hardware layout required by Weave."""
    if shared_w13 is not None or shared_w2 is not None:
        # No backend fuses shared experts yet. Accepting and dropping them silently
        # returns numerically wrong output, so refuse until the path is implemented.
        raise NotImplementedError(
            "transform_moe_weights does not support shared experts yet "
            "(shared_w13 / shared_w2 were provided); run them as a separate dense path")
    try:
        torch = _get_torch()
    except Exception as exc:
        raise WeaveUnsupportedConfigError("PyTorch is required for transform_moe_weights") from exc

    if sym_buffer is not None and isinstance(sym_buffer, BaseSymmBuffer):
        backend = sym_buffer.backend_name
        canon_prec = sym_buffer.precision_mode if str(precision_mode).lower() in ("", "auto") else _resolve_precision_for_backend(backend, precision_mode)[0]
    else:
        backend, detail = _detect_backend(w13_weight.device if w13_weight.is_cuda else None)
        if backend is None:
            raise WeaveUnsupportedConfigError(detail)
        canon_prec, err = _resolve_precision_for_backend(backend, precision_mode)
        if err is not None:
            raise WeaveUnsupportedConfigError(err)

    from . import _C
    from .mega import (
        transform_sm100_mega_moe_weights,
        transform_weights_for_mega_moe,
        transform_weights_for_mega_moe_gfx942,
        transform_weights_for_mega_moe_sm90,
    )
    from .utils.math import per_token_cast_to_fp4, per_token_cast_to_fp8

    act = "swiglu" if str(activation).strip().lower() == "silu" else str(activation).strip().lower()
    e_local = int(w13_weight.shape[0])

    wfmt = str(weight_format or "auto").strip().lower()

    # ---- SM10x BF16 ----
    # Only infer BF16 from unscaled bfloat16 weights when neither sym_buffer nor
    # precision_mode nor weight_format requests a quantized target (fp8xfp4/fp4xfp4).
    infer_bf16 = (
        sym_buffer is None
        and w13_scale is None
        and w13_weight.dtype == torch.bfloat16
        and str(precision_mode or "auto").strip().lower() in ("", "auto")
        and wfmt in ("", "auto", "bf16", "bf16xbf16")
    )
    if backend == "sm100" and (canon_prec == "bf16" or infer_bf16):
        l1_t, l2_t = transform_weights_for_mega_moe(
            w13_weight.to(torch.bfloat16).contiguous(),
            w2_weight.to(torch.bfloat16).contiguous(),
            activation=act,
        )
        return TransformedMoEWeights(
            l1_weights=l1_t,
            l2_weights=l2_t,
            precision_mode="bf16",
            backend_name="sm100",
        )

    # ---- SM10x NVFP4 (fp4xfp4 / ModelOpt) ----
    if backend == "sm100" and canon_prec == "fp4xfp4":
        if w13_scale is None or w2_scale is None:
            raise WeaveUnsupportedConfigError("NVFP4 transform_moe_weights requires w13_scale and w2_scale")
        w13_i8 = w13_weight.contiguous().view(torch.int8)
        w2_i8 = w2_weight.contiguous().view(torch.int8)

        def _pack_nvfp4_sf(sf: "torch.Tensor", n: int, k: int) -> "torch.Tensor":
            if sf.dtype == torch.int32 and sf.shape == (e_local, n, k // 64):
                sf_i32 = sf
            else:
                sf_i32 = sf.contiguous().view(torch.uint8).view(torch.int32).reshape(e_local, n, k // 64)
            return sf_i32.transpose(-1, -2).contiguous().transpose(-1, -2)

        n1, k1 = int(w13_i8.shape[1]), int(w13_i8.shape[2]) * 2
        n2, k2 = int(w2_i8.shape[1]), int(w2_i8.shape[2]) * 2
        sf1_mn = _pack_nvfp4_sf(w13_scale, n1, k1)
        sf2_mn = _pack_nvfp4_sf(w2_scale, n2, k2)
        l1_t, l2_t = transform_sm100_mega_moe_weights(
            (w13_i8, sf1_mn), (w2_i8, sf2_mn),
            sym_buffer=sym_buffer, canonical_precision="fp4xfp4", activation=act,
        )

        a1_inv_global: Optional[float] = None
        l1_alphas_out: Optional["torch.Tensor"] = None
        l2_alphas_out: Optional["torch.Tensor"] = None
        a2_scales_out: Optional["torch.Tensor"] = None

        from .mega import uses_v2_fp4_layout
        if uses_v2_fp4_layout(sym_buffer):
            # Upstream v2 contract: the activation outer scale is per token and
            # lives in the buffer (stage_inputs writes x_scales), so nothing is
            # folded into sf and the v1 ratio compensation below does not apply.
            # l2_act_scales is 1/w2_input_scale, which is w2_input_scale_quant
            # itself; the v1 path uses its reciprocal, i.e. the opposite contract.
            #
            # l1_alphas must be the WEIGHT global scale only. SGLang's megamoe
            # weight prep builds them with `_compute_gemm1_alphas(w13_weight_scale_2,
            # ones, ...)` -- explicitly "activations are quantized per token at
            # dispatch, so w13_input_scale is not used" -- while the g1_alphas handed
            # to this function were built with the real w13_input_scale. Dividing by
            # it (i.e. multiplying by w13_input_scale_quant) recovers the weight-only
            # alpha. Keeping the activation scale here double-counts it against
            # x_scales and produces GSM8K 0.000 with 100% invalid outputs in serving.
            inv_s1 = (w13_input_scale_quant.float().expand(e_local)
                      if w13_input_scale_quant is not None else None)
            if g1_alphas is not None:
                g1_gate = g1_alphas.float().expand(e_local)
                g1_up = (g1_alphas_up if g1_alphas_up is not None else g1_alphas).float().expand(e_local)
                if inv_s1 is not None:
                    g1_gate = g1_gate * inv_s1
                    g1_up = g1_up * inv_s1
                l1_alphas_out = torch.stack([g1_gate, g1_up], dim=1).contiguous()
            if g2_alphas is not None:
                l2_alphas_out = g2_alphas.float().expand(e_local).contiguous()
            if w2_input_scale_quant is not None:
                a2_scales_out = w2_input_scale_quant.float().expand(e_local).contiguous()
            return TransformedMoEWeights(
                l1_weights=l1_t,
                l2_weights=l2_t,
                precision_mode="fp4xfp4",
                backend_name="sm100",
                l1_alphas=l1_alphas_out,
                l2_alphas=l2_alphas_out,
                a2_scales=a2_scales_out,
                input_scale_quant=None,
            )

        if w13_input_scale_quant is not None:
            inv_s1 = w13_input_scale_quant.float()
            s1 = 1.0 / inv_s1
            a1_scale = float(s1.max().item())
            a1_inv_global = 1.0 / a1_scale if a1_scale > 0.0 else 1.0
            ratio = (a1_scale * inv_s1).expand(e_local)
        else:
            ratio = None

        if g1_alphas is not None:
            g1_gate = g1_alphas.float().expand(e_local)
            g1_up = (g1_alphas_up if g1_alphas_up is not None else g1_alphas).float().expand(e_local)
            if ratio is not None:
                g1_gate = g1_gate * ratio
                g1_up = g1_up * ratio
            l1_alphas_out = torch.stack([g1_gate, g1_up], dim=1).contiguous()

        if g2_alphas is not None:
            if w2_input_scale_quant is not None:
                inv_s2 = w2_input_scale_quant.float().expand(e_local)
                a2_scales_out = (1.0 / inv_s2).contiguous()
                l2_alphas_out = (g2_alphas.float().expand(e_local) * inv_s2).contiguous()
            else:
                l2_alphas_out = g2_alphas.float().expand(e_local).contiguous()
        elif w2_input_scale_quant is not None:
            a2_scales_out = (1.0 / w2_input_scale_quant.float().expand(e_local)).contiguous()

        return TransformedMoEWeights(
            l1_weights=l1_t,
            l2_weights=l2_t,
            precision_mode="fp4xfp4",
            backend_name="sm100",
            l1_alphas=l1_alphas_out,
            l2_alphas=l2_alphas_out,
            a2_scales=a2_scales_out,
            input_scale_quant=a1_inv_global,
        )

    # ---- SM10x FP8xFP4 (MXFP8/MXFP4 per-32 UE8M0) ----
    if backend == "sm100":
        dev = w13_weight.device
        # Case A: Native MXFP4 packed uint8/int8 weights + uint8/fp32 per-32 E8M0 scales
        if w13_weight.dtype in (torch.uint8, torch.int8):
            if w13_scale is None or w2_scale is None:
                raise WeaveUnsupportedConfigError("MXFP4 weights require w13_scale and w2_scale")
            w13_q = w13_weight.contiguous().view(torch.int8)
            w2_q = w2_weight.contiguous().view(torch.int8)
            n1, k1 = int(w13_q.shape[1]), int(w13_q.shape[2]) * 2
            n2, k2 = int(w2_q.shape[1]), int(w2_q.shape[2]) * 2

            def _to_fp32_ue8m0(sf: "torch.Tensor") -> "torch.Tensor":
                if sf.dtype == torch.uint8:
                    return (sf.to(torch.int32) << 23).view(torch.float32)
                return sf.float()

            sf1_t = _C.transform_sf_into_required_layout(_to_fp32_ue8m0(w13_scale), n1, k1, (1, 32), e_local)
            sf2_t = _C.transform_sf_into_required_layout(_to_fp32_ue8m0(w2_scale), n2, k2, (1, 32), e_local)
            l1_t, l2_t = transform_weights_for_mega_moe((w13_q, sf1_t), (w2_q, sf2_t), activation=act)
            return TransformedMoEWeights(l1_t, l2_t, precision_mode="fp8xfp4", backend_name="sm100")

        # Case B: FP8 or BF16 source weights -> SM10x FP8-E4M3 (lossless) or MXFP4 (compressed)
        n1, k1 = int(w13_weight.shape[1]), int(w13_weight.shape[2])
        n2, k2 = int(w2_weight.shape[1]), int(w2_weight.shape[2])
        compress_fp4 = wfmt in ("fp4", "mxfp4", "fp8xfp4")

        # Detect native per-32 MXFP8 scales across ALL scale dtypes (uint8, float8_e8m0fnu,
        # float32) on either w13_scale or w2_scale BEFORE entering block-FP8 dequantization.
        is_per32_w13 = (
            w13_scale is not None and tuple(w13_scale.shape) == (e_local, n1, k1 // 32)
        )
        is_per32_w2 = (
            w2_scale is not None and tuple(w2_scale.shape) == (e_local, n2, k2 // 32)
        )
        if w13_weight.dtype == torch.float8_e4m3fn and (is_per32_w13 or is_per32_w2):
            if compress_fp4:
                raise NotImplementedError(
                    "Native per-32 MXFP8 -> MXFP4 weight compression is not implemented yet; "
                    "pass weight_format='fp8' or dequantize per-32 weights explicitly first."
                )
            if is_per32_w13 and is_per32_w2 and w13_scale.dtype == torch.uint8 and w2_scale.dtype == torch.uint8:
                sf1_f = (w13_scale.to(torch.int32) << 23).view(torch.float32)
                sf2_f = (w2_scale.to(torch.int32) << 23).view(torch.float32)
                sf1_t = _C.transform_sf_into_required_layout(sf1_f, n1, k1, (1, 32), e_local)
                sf2_t = _C.transform_sf_into_required_layout(sf2_f, n2, k2, (1, 32), e_local)
                l1_t, l2_t = transform_weights_for_mega_moe(
                    (w13_weight.contiguous(), sf1_t), (w2_weight.contiguous(), sf2_t), activation=act
                )
                return TransformedMoEWeights(l1_t, l2_t, precision_mode="fp8xfp4", backend_name="sm100")
            raise NotImplementedError(
                f"Native per-32 MXFP8 lossless transform requires uint8 E8M0 scales on both w13 and w2 "
                f"(got w13_scale={getattr(w13_scale, 'dtype', None)}, w2_scale={getattr(w2_scale, 'dtype', None)})"
            )

        # Streaming per-expert conversion from Block-FP8 (128,128) or BF16 to (1,32) UE8M0 FP8 or MXFP4
        bn, bk = block_size if block_size is not None else (128, 128)
        if compress_fp4:
            l1_q = torch.empty((e_local, n1, k1 // 2), dtype=torch.int8, device=dev)
            l2_q = torch.empty((e_local, n2, k2 // 2), dtype=torch.int8, device=dev)
        else:
            l1_q = torch.empty((e_local, n1, k1), dtype=torch.float8_e4m3fn, device=dev)
            l2_q = torch.empty((e_local, n2, k2), dtype=torch.float8_e4m3fn, device=dev)
        l1_sf = torch.empty((e_local, n1, k1 // 32), dtype=torch.float32, device=dev)
        l2_sf = torch.empty((e_local, n2, k2 // 32), dtype=torch.float32, device=dev)

        for e in range(e_local):
            if w13_weight.dtype == torch.float8_e4m3fn and w13_scale is not None:
                w1_f = _dequant_block_fp8_2d(w13_weight[e], w13_scale[e], bn, bk)
                w2_f = _dequant_block_fp8_2d(w2_weight[e], w2_scale[e], bn, bk)
            else:
                w1_f = w13_weight[e].float()
                w2_f = w2_weight[e].float()
            if compress_fp4:
                l1_q[e], l1_sf[e] = per_token_cast_to_fp4(w1_f, use_ue8m0=True, gran_k=32, use_packed_ue8m0=False)
                l2_q[e], l2_sf[e] = per_token_cast_to_fp4(w2_f, use_ue8m0=True, gran_k=32, use_packed_ue8m0=False)
            else:
                l1_q[e], l1_sf[e] = per_token_cast_to_fp8(w1_f, use_ue8m0=True, gran_k=32, use_packed_ue8m0=False)
                l2_q[e], l2_sf[e] = per_token_cast_to_fp8(w2_f, use_ue8m0=True, gran_k=32, use_packed_ue8m0=False)
            del w1_f, w2_f

        sf1_t = _C.transform_sf_into_required_layout(l1_sf, n1, k1, (1, 32), e_local)
        sf2_t = _C.transform_sf_into_required_layout(l2_sf, n2, k2, (1, 32), e_local)
        del l1_sf, l2_sf
        l1_t, l2_t = transform_weights_for_mega_moe((l1_q, sf1_t), (l2_q, sf2_t), activation=act)
        return TransformedMoEWeights(l1_t, l2_t, precision_mode="fp8xfp4", backend_name="sm100")

    # ---- SM90 FP8xFP8 (Block 128x128) ----
    if backend == "sm90":
        if w13_weight.dtype == torch.float8_e4m3fn and w13_scale is not None and w2_scale is not None:
            l1_raw = (w13_weight.contiguous(), w13_scale.float().contiguous())
            l2_raw = (w2_weight.contiguous(), w2_scale.float().contiguous())
        else:
            from .mega.workload import _quantize_grouped_fp8_block_128_128
            l1_raw = _quantize_grouped_fp8_block_128_128(w13_weight)
            l2_raw = _quantize_grouped_fp8_block_128_128(w2_weight)
        l1_t, l2_t = transform_weights_for_mega_moe_sm90(l1_raw, l2_raw)
        return TransformedMoEWeights(l1_t, l2_t, precision_mode="fp8xfp8", backend_name="sm90")

    # ---- MI308X gfx942 FP8xFP8 (Block 128x128 e4m3fnuz) ----
    if backend == "gfx942":
        if w13_scale is None or w2_scale is None:
            raise WeaveUnsupportedConfigError("gfx942 transform_moe_weights requires Block-FP8 weights and scales")
        l1_t, l2_t = transform_weights_for_mega_moe_gfx942(
            (w13_weight.contiguous(), w13_scale.float().contiguous()),
            (w2_weight.contiguous(), w2_scale.float().contiguous()),
        )
        return TransformedMoEWeights(l1_t, l2_t, precision_mode="fp8xfp8", backend_name="gfx942")

    raise WeaveUnsupportedConfigError(f"Unsupported backend {backend!r}")


_MEGA_DISPATCH = None


def weave_mega_moe(
    y: "torch.Tensor",
    l1_weights: Any,
    l2_weights: Any = None,
    sym_buffer: Any = None,
    mma_type: Optional[str] = None,
    *,
    hidden_states: Optional["torch.Tensor"] = None,
    x_scale: Optional["torch.Tensor"] = None,
    topk_idx: Optional["torch.Tensor"] = None,
    topk_weights: Optional["torch.Tensor"] = None,
    precision_mode: Optional[str] = None,
    activation: str = "swiglu",
    activation_clamp: Optional[float] = None,
    fast_math: bool = True,
    routing_stats: Optional[Any] = None,
    num_global_tokens: Optional[int] = None,
    cuda_graph_safe: Optional[bool] = None,
    tokens_uniform: Optional[bool] = None,
    routed_scaling_factor: float = 1.0,
    input_scale_quant: Optional[Union[float, "torch.Tensor"]] = None,
    site: Optional[Any] = None,
    config: Optional[Any] = None,
    is_capturing: Optional[bool] = None,
    **kwargs,
) -> "torch.Tensor":
    """Unified fused MoE execution entry point.

    ``site`` is the caller's call-site id (SGLang passes ``layer_id``): layers
    sharing one symmetric buffer keep independent fixed-lag selector state keyed
    by ``(sym_buffer, site)``. ``config`` is an explicit ``WeaveConfig`` or knob
    mapping that bypasses selection and is passed directly to C++ (no ``os.environ``
    mutation). ``is_capturing`` forwards the caller's already-known CUDA-graph capture
    state so the selector skips a redundant driver query for the same fact.

    ``num_global_tokens`` is the token count summed over all ranks (globally
    consistent). It lets runtime selection rescale its periodic routing sample to
    the current step immediately; without it, a token-count change is only picked
    up at the next extract (up to 16 steps later). ``tokens_uniform=True`` is the
    caller's guarantee that every rank holds the same local token count, deriving
    the hint as ``local x world``; if the guarantee is wrong the first-call
    cross-rank agreement check raises instead of launching mismatched variants.
    """
    if sym_buffer is None:
        raise WeaveUnsupportedConfigError("sym_buffer must be provided to weave_mega_moe")
    if int(getattr(sym_buffer, "num_shared_experts", 0) or 0) > 0:
        raise NotImplementedError(
            "weave_mega_moe does not fuse shared experts yet "
            f"(buffer num_shared_experts={sym_buffer.num_shared_experts}); "
            "run them as a separate dense path")
    if isinstance(l1_weights, TransformedMoEWeights) and (
            l1_weights.shared_l1_weights is not None or l1_weights.shared_l2_weights is not None):
        raise NotImplementedError(
            "weave_mega_moe does not fuse shared experts yet (shared weights were provided); "
            "run them as a separate dense path")

    # Unpack TransformedMoEWeights metadata when passed as the 2nd argument.
    eff_input_scale_quant = input_scale_quant
    if isinstance(l1_weights, TransformedMoEWeights):
        if eff_input_scale_quant is None:
            eff_input_scale_quant = l1_weights.input_scale_quant
        if (l1_weights.precision_mode == "fp4xfp4" and routed_scaling_factor != 1.0
                and not (isinstance(sym_buffer, BaseSymmBuffer)
                         and sym_buffer.kernel_base == "v2"
                         and hidden_states is not None)):
            kwargs.setdefault("routed_scaling_factor", float(routed_scaling_factor))

    # Optional input staging (when caller passes raw hidden_states/topk_idx/topk_weights).
    if hidden_states is not None:
        if topk_idx is None or topk_weights is None:
            raise WeaveUnsupportedConfigError("topk_idx and topk_weights are required when hidden_states is passed")
        if isinstance(sym_buffer, BaseSymmBuffer):
            t_valid = int(hidden_states.shape[0])
            bucket = int(y.shape[0]) if y is not None else t_valid
            sym_buffer.stage_inputs(
                hidden_states,
                topk_idx,
                topk_weights,
                x_scale=x_scale,
                routed_scaling_factor=routed_scaling_factor,
                input_scale_quant=eff_input_scale_quant,
                bucket_tokens=bucket,
            )
            if y is not None and bucket > t_valid:
                y[t_valid:bucket].zero_()
        else:
            raise WeaveUnsupportedConfigError(
                "Passing hidden_states directly requires a BaseSymmBuffer from allocate_symm_buffer()"
            )

    act = str(activation).strip().lower()
    if act in ("swiglu", "silu"):
        act = "swiglu"
    if activation_clamp is not None:
        kwargs["activation_clamp"] = activation_clamp
    if not isinstance(sym_buffer, BaseSymmBuffer) or sym_buffer.backend_name != "gfx942":
        kwargs.setdefault("activation", act)
        kwargs.setdefault("fast_math", fast_math)

    global _MEGA_DISPATCH
    if _MEGA_DISPATCH is None:
        from .mega import weave_mega_moe as _md
        _MEGA_DISPATCH = _md

    return _MEGA_DISPATCH(
        y,
        l1_weights,
        l2_weights,
        sym_buffer,
        mma_type,
        precision_mode=precision_mode,
        routing_stats=routing_stats,
        num_global_tokens=num_global_tokens,
        cuda_graph_safe=cuda_graph_safe,
        tokens_uniform=tokens_uniform,
        site=site,
        config=config,
        is_capturing=is_capturing,
        **kwargs,
    )


__all__ = [
    "CapabilityReport",
    "supports_moe_config",
    "quantize_nvfp4",
    "mega_moe_pre_dispatch",
    "BaseSymmBuffer",
    "allocate_symm_buffer",
    "TransformedMoEWeights",
    "transform_moe_weights",
    "weave_mega_moe",
]
