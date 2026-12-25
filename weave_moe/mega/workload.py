"""Synthetic routing generators, MoE calibration workload, and palindromic GPU timer.

Used by ``weave_moe.mega.costmodel_calibrate`` and end-to-end validation scripts.
Passes explicit immutable ``WeaveConfig`` objects to kernel launches (never
mutating ``os.environ``).
"""
from __future__ import annotations

import os
from typing import Any, Dict, Mapping, Optional, Union

from ._workload_quant import (  # noqa: F401
    EAGER_HEAD_START_CYCLES, Timer, _all_reduce_scalar, _as_config, _cast_to_nvfp4,
    _cos, _dequant_fp4, _dequant_nvfp4, _e2m1_table, _fp8_round_trip, _make_routing_cpu,
    _quantize_grouped_fp8_block_128_128, _quantize_to_fp4_e2m1_rne, _to_cpu,
    make_routing,
)
from .config import WeaveConfig, env_key  # noqa: F401
from .fingerprint import HardwareFingerprint


class MoEWorkload:
    """One rank's MoE layer (weights, symmetric buffer, routing) for calibration/benchmarks."""

    def __init__(self, group, hw: HardwareFingerprint, num_experts: int, num_topk: int, hidden: int,
                 intermediate_hidden: int, mma_type: str, max_tokens_per_rank: int, seed: int = 20261123,
                 activation_clamp: float = 10.0, raw_on_cpu: bool = False):
        import torch
        import weave_moe
        from weave_moe.utils import per_token_cast_to_fp4
        self.torch = torch
        self.dg = weave_moe
        self.group = group
        self.world = group.size()
        self.rank = group.rank()
        self.hw = hw
        self.family = hw.family
        from .precision import canonical_precision
        mma_type = canonical_precision(mma_type)
        self.E, self.K, self.H, self.I = num_experts, num_topk, hidden, intermediate_hidden
        self.epr = num_experts // self.world
        self.mma = mma_type
        self.clamp = activation_clamp
        self.seed = seed
        self.raw_on_cpu = bool(raw_on_cpu)
        if self.family == "blackwell" and mma_type not in ("fp8xfp4", "fp4xfp4", "bf16"):
            raise NotImplementedError(f"calibration measurement supports fp8xfp4/fp4xfp4/bf16 on SM10x (got {mma_type})")
        if self.family == "hopper" and mma_type != "fp8xfp8":
            raise NotImplementedError(f"calibration measurement supports fp8xfp8 on SM90 (got {mma_type})")
        gen_dev = torch.Generator(device="cuda")
        gen_dev.manual_seed(seed + 7919 * self.rank)
        E_r, H, I = self.epr, hidden, intermediate_hidden
        if self.family == "blackwell" and mma_type == "fp4xfp4":
            self.buffer = weave_moe.get_symm_buffer_for_mega_moe(
                group, num_experts, max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
                num_shared_experts=0, mma_type="fp4xfp4")
            l1_q = torch.empty((E_r, 2 * I, H // 2), dtype=torch.int8, device="cuda")
            l1_sf = torch.empty((E_r, 2 * I, H // 64), dtype=torch.int32, device="cuda")
            l2_q = torch.empty((E_r, H, I // 2), dtype=torch.int8, device="cuda")
            l2_sf = torch.empty((E_r, H, I // 64), dtype=torch.int32, device="cuda")
            for e in range(E_r):
                w1 = 0.1 * torch.randn((2 * I, H), dtype=torch.bfloat16, device="cuda", generator=gen_dev)
                l1_q[e], l1_sf[e] = _cast_to_nvfp4(w1, pack_sf=True)
                w2 = 0.1 * torch.randn((H, I), dtype=torch.bfloat16, device="cuda", generator=gen_dev)
                l2_q[e], l2_sf[e] = _cast_to_nvfp4(w2, pack_sf=True)
                del w1, w2
            l1_sf = l1_sf.transpose(-1, -2).contiguous().transpose(-1, -2)
            l2_sf = l2_sf.transpose(-1, -2).contiguous().transpose(-1, -2)
            self.l1_raw = (l1_q, l1_sf)
            self.l2_raw = (l2_q, l2_sf)
            self.l1, self.l2 = weave_moe.transform_weights_for_mega_moe((l1_q, l1_sf), (l2_q, l2_sf))
        elif self.family == "blackwell" and mma_type == "bf16":
            self.buffer = weave_moe.get_symm_buffer_for_mega_moe(
                group, num_experts, max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
                num_shared_experts=0, mma_type="bf16xbf16")
            l1_bf16 = 0.1 * torch.randn((E_r, 2 * I, H), dtype=torch.bfloat16, device="cuda", generator=gen_dev)
            l2_bf16 = 0.1 * torch.randn((E_r, H, I), dtype=torch.bfloat16, device="cuda", generator=gen_dev)
            self.l1_raw = l1_bf16
            self.l2_raw = l2_bf16
            self.l1, self.l2 = weave_moe.transform_weights_for_mega_moe(l1_bf16, l2_bf16)
        elif self.family == "blackwell":
            self.buffer = weave_moe.get_symm_buffer_for_mega_moe(
                group, num_experts, max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
                num_shared_experts=0, mma_type="fp8xfp4")
            if raw_on_cpu:
                self.l1, self.l2, self.l1_raw, self.l2_raw = self._fp8xfp4_chunked(
                    E_r, H, I, gen_dev)
            else:
                l1_q = torch.empty((E_r, 2 * I, H // 2), dtype=torch.int8, device="cuda")
                l1_sf = torch.empty((E_r, 2 * I, H // 32), dtype=torch.float, device="cuda")
                l2_q = torch.empty((E_r, H, I // 2), dtype=torch.int8, device="cuda")
                l2_sf = torch.empty((E_r, H, I // 32), dtype=torch.float, device="cuda")
                for e in range(E_r):
                    w1 = torch.randn((2 * I, H), dtype=torch.bfloat16, device="cuda", generator=gen_dev)
                    l1_q[e], l1_sf[e] = per_token_cast_to_fp4(w1, use_ue8m0=True, gran_k=32)
                    w2 = torch.randn((H, I), dtype=torch.bfloat16, device="cuda", generator=gen_dev)
                    l2_q[e], l2_sf[e] = per_token_cast_to_fp4(w2, use_ue8m0=True, gran_k=32)
                    del w1, w2
                self.l1_raw = (l1_q, l1_sf.clone())
                self.l2_raw = (l2_q, l2_sf.clone())
                t1 = weave_moe.transform_sf_into_required_layout(l1_sf, 2 * I, H, (1, 32), E_r)
                t2 = weave_moe.transform_sf_into_required_layout(l2_sf, H, I, (1, 32), E_r)
                self.l1, self.l2 = weave_moe.transform_weights_for_mega_moe((l1_q, t1), (l2_q, t2))
        else:
            self.buffer = weave_moe.get_symm_buffer_for_sm90_mega_moe(
                group, num_experts, max_tokens_per_rank, num_topk, hidden, intermediate_hidden)
            ws1, sf1, ws2, sf2 = [], [], [], []
            for s0 in range(0, E_r, 16):
                cnt = min(16, E_r - s0)
                wb = torch.randn((cnt, 2 * I, H), dtype=torch.bfloat16, device="cuda", generator=gen_dev) * 0.05
                q, s = _quantize_grouped_fp8_block_128_128(wb)
                ws1.append(q); sf1.append(s); del wb
                wb = torch.randn((cnt, H, I), dtype=torch.bfloat16, device="cuda", generator=gen_dev) * 0.05
                q, s = _quantize_grouped_fp8_block_128_128(wb)
                ws2.append(q); sf2.append(s); del wb
            self.l1_raw = (torch.cat(ws1).contiguous(), torch.cat(sf1).contiguous())
            self.l2_raw = (torch.cat(ws2).contiguous(), torch.cat(sf2).contiguous())
            self.l1, self.l2 = weave_moe.transform_weights_for_mega_moe_sm90(self.l1_raw, self.l2_raw)
        if raw_on_cpu:
            # The raw operands are read only by reference_rows, one expert at a time, while
            # the transformed copies must stay resident for every launch. Keeping both on the
            # device costs ~2x the expert table: E896 K16 H7168 I3072 at EP2 needs ~40 GB,
            # which does not fit beside a co-resident service's reservation on a shared card.
            self.l1_raw = _to_cpu(self.l1_raw)
            self.l2_raw = _to_cpu(self.l2_raw)
        torch.cuda.empty_cache()
        self.max_tokens = int(self.buffer.num_max_tokens_per_rank)
        self.tokens = 0
        self.y = None
        self.routing_kind = None
        self.s_global = None

    def _fp8xfp4_chunked(self, E_r: int, H: int, I: int, gen_dev):
        """Quantize and transform in expert chunks; raw operands stay in host memory.

        The whole-table path needs ~3x the expert table transiently: ``_interleave_weights``
        materializes a gate copy, an up copy, a ``stack`` and an ``empty_like`` result. At
        E=896 K16 H7168 I3072 EP2 that peak does not fit beside a co-resident service's
        reservation on a shared card. Chunking leaves only the two transformed tables
        resident. The draw order (w1 then w2, expert by expert) and every transform are the
        same as the whole-table path, so the weights are bit-identical.
        """
        torch = self.torch
        import weave_moe
        from weave_moe.utils import per_token_cast_to_fp4
        chunk = 8
        out = None
        # init_dist sets the default device to cuda: host tensors must say so explicitly.
        raw = [torch.empty((E_r, 2 * I, H // 2), dtype=torch.int8, device="cpu"),
               torch.empty((E_r, 2 * I, H // 32), dtype=torch.float, device="cpu"),
               torch.empty((E_r, H, I // 2), dtype=torch.int8, device="cpu"),
               torch.empty((E_r, H, I // 32), dtype=torch.float, device="cpu")]
        for s0 in range(0, E_r, chunk):
            cnt = min(chunk, E_r - s0)
            q1 = torch.empty((cnt, 2 * I, H // 2), dtype=torch.int8, device="cuda")
            s1 = torch.empty((cnt, 2 * I, H // 32), dtype=torch.float, device="cuda")
            q2 = torch.empty((cnt, H, I // 2), dtype=torch.int8, device="cuda")
            s2 = torch.empty((cnt, H, I // 32), dtype=torch.float, device="cuda")
            for e in range(cnt):
                w1 = torch.randn((2 * I, H), dtype=torch.bfloat16, device="cuda", generator=gen_dev)
                q1[e], s1[e] = per_token_cast_to_fp4(w1, use_ue8m0=True, gran_k=32)
                w2 = torch.randn((H, I), dtype=torch.bfloat16, device="cuda", generator=gen_dev)
                q2[e], s2[e] = per_token_cast_to_fp4(w2, use_ue8m0=True, gran_k=32)
                del w1, w2
            sl = slice(s0, s0 + cnt)
            raw[0][sl].copy_(q1); raw[1][sl].copy_(s1)
            raw[2][sl].copy_(q2); raw[3][sl].copy_(s2)
            t1 = weave_moe.transform_sf_into_required_layout(s1, 2 * I, H, (1, 32), cnt)
            t2 = weave_moe.transform_sf_into_required_layout(s2, H, I, (1, 32), cnt)
            a1, a2 = weave_moe.transform_weights_for_mega_moe((q1, t1), (q2, t2))
            if out is None:
                # The transformed SF is a stride permutation, not a contiguous tensor, and
                # the kernel asserts on it (layout.hpp sf.stride(-3) == stride(-1)*size(-1)).
                # Reproduce the chunk's strides over E_r groups instead of copying into a
                # contiguous table, which would silently destroy that layout.
                out = [torch.empty_strided((E_r,) + tuple(t.shape[1:]), tuple(t.stride()),
                                           dtype=t.dtype, device="cuda")
                       for t in (a1[0], a1[1], a2[0], a2[1])]
            out[0][sl].copy_(a1[0]); out[1][sl].copy_(a1[1])
            out[2][sl].copy_(a2[0]); out[3][sl].copy_(a2[1])
            del q1, s1, q2, s2, t1, t2, a1, a2
        return ((out[0], out[1]), (out[2], out[3]),
                (raw[0], raw[1]), (raw[2], raw[3]))

    def set_inputs(self, s_global: int, routing: str = "uniform", topk=None, weights=None):
        torch = self.torch
        from weave_moe.utils import per_token_cast_to_fp8
        assert s_global % self.world == 0, "S_global must be a multiple of the EP size"
        tokens = s_global // self.world
        assert tokens <= self.max_tokens, f"S_global {s_global} exceeds the buffer capacity"
        if topk is None:
            topk, weights = make_routing(routing, s_global, self.E, self.K, self.world, self.seed)
        self.topk_global = topk
        lo, hi = self.rank * tokens, (self.rank + 1) * tokens
        g = torch.Generator(device="cuda")
        g.manual_seed(self.seed * 31 + s_global * 131 + self.rank)
        x = torch.randn((tokens, self.H), dtype=torch.bfloat16, device="cuda", generator=g)
        # Only reference_rows reads the bf16 activations, one small row slice at a time; the
        # kernel reads the dispatched fp8 copy in the symmetric buffer.
        self.x_bf16 = x.cpu() if self.raw_on_cpu else x
        if self.family == "blackwell" and self.mma == "fp4xfp4":
            x_packed, x_sf_packed = _cast_to_nvfp4(x, pack_sf=True)
            self.buffer.x[:tokens].copy_(x_packed.view(torch.uint8))
            self.buffer.x_sf[:tokens].copy_(x_sf_packed)
            self.x_nvfp4 = (x_packed, x_sf_packed)
        elif self.family == "blackwell" and self.mma == "bf16":
            self.buffer.x[:tokens].copy_(x)
        elif self.family == "blackwell":
            if self.raw_on_cpu:
                # per_token_cast_to_fp8 materializes two full-size float32 temporaries (the
                # amax reduction and the scaled product). At 67200 tokens x 7168 that is
                # ~3.6 GiB on top of the weights and the symmetric buffer, which does not fit
                # beside a co-resident service. The cast is row-independent, so chunking rows
                # is bit-identical and bounds the transient by the chunk.
                step = 4096
                for s0 in range(0, tokens, step):
                    s1 = min(s0 + step, tokens)
                    q, sf = per_token_cast_to_fp8(x[s0:s1], use_ue8m0=True, gran_k=32,
                                                  use_packed_ue8m0=True)
                    self.buffer.x[s0:s1].copy_(q)
                    self.buffer.x_sf[s0:s1].copy_(sf)
                    del q, sf
            else:
                x_fp8, x_sf = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
                self.buffer.x[:tokens].copy_(x_fp8)
                self.buffer.x_sf[:tokens].copy_(x_sf)
        else:
            x_fp8, x_sf = per_token_cast_to_fp8(x, use_ue8m0=False)
            self.buffer.x[:tokens].copy_(x_fp8)
            self.buffer.x_sf[:tokens].copy_(x_sf)
            self.x_deq = (x_fp8.float().view(tokens, self.H // 128, 128) * x_sf.float().unsqueeze(-1)).view(tokens, self.H)
        self.buffer.topk_idx[:tokens].copy_(topk[lo:hi].to(self.buffer.topk_idx.dtype))
        self.buffer.topk_weights[:tokens].copy_(weights[lo:hi].to(self.buffer.topk_weights.dtype))
        self.topk_local = topk[lo:hi].cuda()
        self.w_local = weights[lo:hi].cuda()
        self.tokens = tokens
        self.s_global = s_global
        self.routing_kind = routing
        self.y = torch.empty((tokens, self.H), dtype=torch.bfloat16, device="cuda")
        torch.cuda.synchronize()
        if self.raw_on_cpu:
            # Return the freed bf16 activation block to the driver: on a shared card the
            # per-arm launches that follow need contiguous room, not cached fragments.
            del x
            torch.cuda.empty_cache()
        import torch.distributed as dist
        dist.barrier(group=self.group)

    def launch(self, config: Optional[Union[WeaveConfig, Mapping[str, Any]]] = None, *,
               use_weave_entry: bool = False, site: Any = None, phase_only: str = ""):
        dg = self.dg
        cfg = _as_config(config)
        if use_weave_entry:
            from weave_moe.mega import weave_mega_moe
            kw: Dict[str, Any] = dict(activation_clamp=self.clamp, fast_math=True, site=site, config=cfg)
            if self.family == "hopper":
                kw["recipe"] = (128, 128, 128)
            return weave_mega_moe(self.y, self.l1, self.l2, self.buffer, **kw)
        if self.family == "blackwell" and self.mma == "fp4xfp4":
            dg.fp4_fp4_mega_moe(
                y=self.y, l1_weights=self.l1, l2_weights=self.l2, sym_buffer=self.buffer,
                activation_clamp=self.clamp, fast_math=True, config=cfg)
        elif self.family == "blackwell" and self.mma == "bf16":
            dg.bf16_mega_moe(
                y=self.y, l1_weights=self.l1, l2_weights=self.l2, sym_buffer=self.buffer,
                activation_clamp=self.clamp, fast_math=True, config=cfg)
        elif self.family == "blackwell":
            dg.fp8_fp4_mega_moe(
                y=self.y, l1_weights=self.l1, l2_weights=self.l2, sym_buffer=self.buffer,
                activation_clamp=self.clamp, fast_math=True, config=cfg)
        else:
            dg.fp8_mega_moe(
                self.y, self.l1, self.l2, self.buffer, recipe=(128, 128, 128),
                activation="swiglu", activation_clamp=self.clamp, fast_math=True, config=cfg,
                phase_only=phase_only)

    def compile_only(self, config: Optional[Union[WeaveConfig, Mapping[str, Any]]] = None):
        """Build (JIT) the kernel for ``config`` without launching it."""
        cfg = _as_config(config)
        if self.family == "blackwell":
            prev = os.environ.get("WEAVE_JIT_COMPILE_ONLY")
            os.environ["WEAVE_JIT_COMPILE_ONLY"] = "1"
            try:
                self.launch(config=cfg)
            finally:
                if prev is None:
                    os.environ.pop("WEAVE_JIT_COMPILE_ONLY", None)
                else:
                    os.environ["WEAVE_JIT_COMPILE_ONLY"] = prev
        else:
            from .config import to_cpp_config
            self.dg._C.fp8_mega_moe_compile_only(
                self.world, self.E, self.max_tokens, self.K, self.H, self.I,
                self.tokens, self.clamp, True, to_cpp_config(cfg))

    def reference_rows(self, rows):
        """FP32 reference of this rank's output rows ``rows`` from dequantized operands."""
        torch, dist = self.torch, __import__("torch.distributed", fromlist=["x"])
        rows = rows.cuda()
        n = rows.numel()
        if self.family == "blackwell" and self.mma == "fp4xfp4":
            xr = _dequant_nvfp4(self.x_nvfp4[0][rows], self.x_nvfp4[1][rows])
        elif self.family == "blackwell":
            idx = rows if self.x_bf16.is_cuda else rows.cpu()
            xr = self.x_bf16[idx].cuda().float()
            if self.mma == "fp8xfp4":
                # The kernel consumes FP8 activations, so an unquantized reference measures
                # the quantization error of the *reference*, not of the kernel.
                xr = _fp8_round_trip(xr)
        else:
            xr = self.x_deq[rows]
        ti = self.topk_local[rows]
        tw = self.w_local[rows]
        xs = [torch.empty_like(xr) for _ in range(self.world)]
        tis = [torch.empty_like(ti) for _ in range(self.world)]
        tws = [torch.empty_like(tw) for _ in range(self.world)]
        dist.all_gather(xs, xr.contiguous(), group=self.group)
        dist.all_gather(tis, ti.contiguous(), group=self.group)
        dist.all_gather(tws, tw.contiguous(), group=self.group)
        X, TI, TW = torch.cat(xs), torch.cat(tis), torch.cat(tws)
        out = torch.zeros((X.shape[0], self.H), dtype=torch.float32, device="cuda")
        e0 = self.rank * self.epr
        I, H = self.I, self.H
        for le in range(self.epr):
            t, k = torch.where(TI == e0 + le)
            if t.numel() == 0:
                continue
            if self.family == "blackwell" and self.mma == "fp4xfp4":
                w1 = _dequant_nvfp4(self.l1_raw[0][le].cuda(), self.l1_raw[1][le].cuda())
                w2 = _dequant_nvfp4(self.l2_raw[0][le].cuda(), self.l2_raw[1][le].cuda())
                h = X[t] @ w1.t()
                gate = h[:, :I].bfloat16().clamp(max=self.clamp).float()
                up = h[:, I:].bfloat16().clamp(min=-self.clamp, max=self.clamp).float()
                act = torch.nn.functional.silu(gate) * up
                act_q, act_sf = _cast_to_nvfp4(act)
                act_dq = _dequant_fp4(act_q, act_sf, gran_k=16)
                partial = (act_dq @ w2.t()).bfloat16().float() * TW[t, k].unsqueeze(1)
                out.index_add_(0, t, partial.bfloat16().float())
                continue
            if self.family == "blackwell" and self.mma == "bf16":
                w1 = self.l1_raw[le].cuda().float()
                w2 = self.l2_raw[le].cuda().float()
            elif self.family == "blackwell":
                w1 = _dequant_fp4(self.l1_raw[0][le].cuda(), self.l1_raw[1][le].cuda())
                w2 = _dequant_fp4(self.l2_raw[0][le].cuda(), self.l2_raw[1][le].cuda())
            else:
                w1 = (self.l1_raw[0][le].cuda().float().view(2 * I // 128, 128, H // 128, 128)
                      * self.l1_raw[1][le].cuda().view(2 * I // 128, 1, H // 128, 1)).reshape(2 * I, H)
                w2 = (self.l2_raw[0][le].cuda().float().view(H // 128, 128, I // 128, 128)
                      * self.l2_raw[1][le].cuda().view(H // 128, 1, I // 128, 1)).reshape(H, I)
            h = X[t] @ w1.t()
            gate = h[:, :I].clamp(max=self.clamp)
            up = h[:, I:].clamp(min=-self.clamp, max=self.clamp)
            a = torch.nn.functional.silu(gate) * up
            if self.family == "blackwell" and self.mma == "fp8xfp4":
                # GEMM2 also reads FP8: quantize the intermediate BEFORE the routing weight,
                # which the kernel applies after the GEMM2 epilogue.
                a = _fp8_round_trip(a)
            a = a * TW[t, k].unsqueeze(1)
            out.index_add_(0, t, a @ w2.t())
        dist.all_reduce(out, group=self.group)
        return out[self.rank * n:(self.rank + 1) * n]
