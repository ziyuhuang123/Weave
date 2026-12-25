"""MoE weight conversion into the hardware layout required by the Weave kernels."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Tuple

from . import ops as _ops  # API symbols resolve through the facade: ops stays the patch point
from .exceptions import WeaveUnsupportedConfigError

if TYPE_CHECKING:
    import torch  # noqa: F401  (annotations are strings; torch is imported lazily at runtime)

    from ._ops_buffer import BaseSymmBuffer  # noqa: F401  (annotation only)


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
    # Physical weight element format actually stored in l1/l2_weights.  ``precision_mode``
    # names the *kernel* family (sm100 "fp8xfp4" accepts both FP8 and packed-FP4 weights),
    # so it cannot tell a caller whether its FP8 checkpoint was compressed to FP4.
    weight_format: str = ""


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
    try:
        torch = _ops._get_torch()
    except Exception as exc:
        raise WeaveUnsupportedConfigError("PyTorch is required for transform_moe_weights") from exc

    if sym_buffer is not None and isinstance(sym_buffer, _ops.BaseSymmBuffer):
        backend = sym_buffer.backend_name
        if str(precision_mode).lower() in ("", "auto"):
            canon_prec = sym_buffer.precision_mode
        else:
            canon_prec, prec_err = _ops._resolve_precision_for_backend(backend, precision_mode)
            # Dropping prec_err here let an unsupported request (e.g. SM100 FP8xFP8)
            # fall through and be labelled with the buffer's fp8xfp4 metadata.
            if prec_err is not None or canon_prec is None:
                raise WeaveUnsupportedConfigError(prec_err or "Unsupported precision")
    else:
        backend, detail = _ops._detect_backend(w13_weight.device if w13_weight.is_cuda else None)
        if backend is None:
            raise WeaveUnsupportedConfigError(detail)
        canon_prec, err = _ops._resolve_precision_for_backend(backend, precision_mode)
        if err is not None:
            raise WeaveUnsupportedConfigError(err)

    from . import _C
    from .mega import (
        transform_sm100_mega_moe_weights,
        transform_weights_for_mega_moe,
        transform_weights_for_mega_moe_gfx942,
        transform_weights_for_mega_moe_sm90,
    )
    from .utils.math import per_token_cast_to_fp4

    act = "swiglu" if str(activation).strip().lower() == "silu" else str(activation).strip().lower()
    e_local = int(w13_weight.shape[0])

    if shared_w13 is not None or shared_w2 is not None:
        # No backend fuses shared experts yet.  Accepting and dropping them silently
        # returns numerically wrong output, so refuse until the path is implemented.
        raise NotImplementedError(
            "transform_moe_weights does not support shared experts yet "
            "(shared_w13 / shared_w2 were provided); run them as a separate dense path")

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
        return _ops.TransformedMoEWeights(
            l1_weights=l1_t,
            l2_weights=l2_t,
            precision_mode="bf16",
            backend_name="sm100",
            weight_format="bf16",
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
            return _ops.TransformedMoEWeights(
                l1_weights=l1_t,
                l2_weights=l2_t,
                precision_mode="fp4xfp4",
                backend_name="sm100",
                weight_format="nvfp4",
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

        return _ops.TransformedMoEWeights(
            l1_weights=l1_t,
            l2_weights=l2_t,
            precision_mode="fp4xfp4",
            backend_name="sm100",
            weight_format="nvfp4",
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
            return _ops.TransformedMoEWeights(l1_t, l2_t, precision_mode="fp8xfp4", backend_name="sm100",
                                              weight_format="mxfp4")

        # Case B: FP8 or BF16 source weights -> SM10x FP8-E4M3 (lossless) or MXFP4 (compressed)
        n1, k1 = int(w13_weight.shape[1]), int(w13_weight.shape[2])
        n2, k2 = int(w2_weight.shape[1]), int(w2_weight.shape[2])
        compress_fp4 = wfmt in ("fp4", "mxfp4", "fp8xfp4")

        # Native per-32 E8M0 MXFP8 -> MXFP4 compression is not implemented.  The
        # block-FP8 dequant below expects (n/128, k/128) scales; feeding it a per-32
        # (n, k/32) scale (uint8, float8_e8m0fnu, float32, ...) reshape-fails mid-
        # conversion.  Detect both scales by their per-32 shape regardless of dtype
        # and weight_format, and refuse cleanly upfront BEFORE any dequantization.
        def _is_per32_scale(sf, n: int, k: int) -> bool:
            return (
                sf is not None
                and getattr(sf, "ndim", 0) == 3
                and k % 32 == 0
                and int(sf.shape[0]) == e_local
                and int(sf.shape[1]) == n
                and int(sf.shape[2]) == k // 32
            )

        # Refuse before touching any expert weights: a mid-loop reshape failure would leave
        # half-populated output buffers and make the error depend on weight ordering.
        bad_scale = None
        if _is_per32_scale(w13_scale, n1, k1):
            bad_scale = "w13_scale"
        elif _is_per32_scale(w2_scale, n2, k2):
            bad_scale = "w2_scale"
        if bad_scale is not None:
            raise WeaveUnsupportedConfigError(
                "SM10x Weave cannot compress native per-32 E8M0 MXFP8 weights to MXFP4: "
                f"that conversion is not implemented ({bad_scale} has per-32 shape; the "
                "block-FP8 dequant expects (128,128) scales, not per-32 E8M0). Provide "
                "BF16 or block-FP8 (128,128) weights, or native MXFP4 packed weights.")

        # Native MXFP8 (uint8 E8M0 per-32 scales) without compression
        if (
            not compress_fp4
            and w13_weight.dtype == torch.float8_e4m3fn
            and w13_scale is not None
            and w13_scale.dtype == torch.uint8
            and tuple(w13_scale.shape) == (e_local, n1, k1 // 32)
        ):
            # Keeping these weights in FP8 would compute FP8xFP8, which the SM10x
            # mega MoE heuristics do not implement.  Labelling the result "fp8xfp4"
            # hid that mismatch behind metadata the kernel never honoured.
            raise WeaveUnsupportedConfigError(
                "SM10x Weave has no FP8xFP8 compute path: native MXFP8 weights would be "
                "kept in FP8. Request weight_format='mxfp4' to compress them to MXFP4, "
                "or run this checkpoint on SM90 / gfx942."
            )

        # Streaming per-expert conversion from Block-FP8 (128,128) or BF16 to (1,32) UE8M0 FP8 or MXFP4
        bn, bk = block_size if block_size is not None else (128, 128)
        if not compress_fp4:
            raise WeaveUnsupportedConfigError(
                "SM10x Weave has no FP8xFP8 compute path: this conversion would emit FP8 "
                "weights. Request weight_format='mxfp4' (fp8xfp4) or 'nvfp4' (fp4xfp4), "
                "or run this checkpoint on SM90 / gfx942."
            )
        l1_q = torch.empty((e_local, n1, k1 // 2), dtype=torch.int8, device=dev)
        l2_q = torch.empty((e_local, n2, k2 // 2), dtype=torch.int8, device=dev)
        l1_sf = torch.empty((e_local, n1, k1 // 32), dtype=torch.float32, device=dev)
        l2_sf = torch.empty((e_local, n2, k2 // 32), dtype=torch.float32, device=dev)

        for e in range(e_local):
            if w13_weight.dtype == torch.float8_e4m3fn and w13_scale is not None:
                w1_f = _ops._dequant_block_fp8_2d(w13_weight[e], w13_scale[e], bn, bk)
                w2_f = _ops._dequant_block_fp8_2d(w2_weight[e], w2_scale[e], bn, bk)
            else:
                w1_f = w13_weight[e].float()
                w2_f = w2_weight[e].float()
            l1_q[e], l1_sf[e] = per_token_cast_to_fp4(w1_f, use_ue8m0=True, gran_k=32, use_packed_ue8m0=False)
            l2_q[e], l2_sf[e] = per_token_cast_to_fp4(w2_f, use_ue8m0=True, gran_k=32, use_packed_ue8m0=False)
            del w1_f, w2_f

        sf1_t = _C.transform_sf_into_required_layout(l1_sf, n1, k1, (1, 32), e_local)
        sf2_t = _C.transform_sf_into_required_layout(l2_sf, n2, k2, (1, 32), e_local)
        del l1_sf, l2_sf
        l1_t, l2_t = transform_weights_for_mega_moe((l1_q, sf1_t), (l2_q, sf2_t), activation=act)
        return _ops.TransformedMoEWeights(l1_t, l2_t, precision_mode="fp8xfp4", backend_name="sm100",
                                          weight_format="mxfp4")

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
        return _ops.TransformedMoEWeights(l1_t, l2_t, precision_mode="fp8xfp8", backend_name="sm90",
                                          weight_format="fp8_block128")

    # ---- MI308X gfx942 FP8xFP8 (Block 128x128 e4m3fnuz) ----
    if backend == "gfx942":
        if w13_scale is None or w2_scale is None:
            raise WeaveUnsupportedConfigError("gfx942 transform_moe_weights requires Block-FP8 weights and scales")
        l1_t, l2_t = transform_weights_for_mega_moe_gfx942(
            (w13_weight.contiguous(), w13_scale.float().contiguous()),
            (w2_weight.contiguous(), w2_scale.float().contiguous()),
        )
        return _ops.TransformedMoEWeights(l1_t, l2_t, precision_mode="fp8xfp8", backend_name="gfx942",
                                          weight_format="fp8_block128_fnuz")

    raise WeaveUnsupportedConfigError(f"Unsupported backend {backend!r}")
