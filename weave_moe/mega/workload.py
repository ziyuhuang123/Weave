"""Synthetic routing generators, MoE calibration workload, and palindromic GPU timer.

Used by ``weave_moe.mega.costmodel_calibrate`` and end-to-end validation scripts.
Passes explicit immutable ``WeaveConfig`` objects to kernel launches (never
mutating ``os.environ``).
"""
from __future__ import annotations

import os
import statistics
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from .config import WeaveConfig, env_key
from .fingerprint import HardwareFingerprint

EAGER_HEAD_START_CYCLES = 2_000_000


def _e2m1_table(device):
    import torch
    mags = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32, device=device)
    return torch.cat([mags, -mags])


def _dequant_fp4(packed, sf, gran_k: int = 32):
    """packed int8 (n, k/2) + float sf (n, k/gran) -> fp32 (n, k)."""
    import torch
    tab = _e2m1_table(packed.device)
    p = packed.view(torch.uint8).to(torch.int64)
    lo, hi = p & 0x0F, (p >> 4) & 0x0F
    n, k2 = packed.shape
    codes = torch.stack([lo, hi], dim=-1).view(n, 2 * k2)
    vals = tab[codes]
    return (vals.view(n, -1, gran_k) * sf.view(n, -1, 1)).view(n, 2 * k2)


def _quantize_to_fp4_e2m1_rne(x):
    import torch
    ax = x.abs()
    code = torch.zeros_like(x, dtype=torch.uint8)
    for boundary in (0.25, 1.25, 2.5, 5.0):
        code += (ax > boundary).to(torch.uint8)
    for boundary in (0.75, 1.75, 3.5):
        code += (ax >= boundary).to(torch.uint8)
    code |= (((x < 0) & (code != 0)).to(torch.uint8) << 3)
    return code.view(torch.int8)


def _cast_to_nvfp4(x, pack_sf: bool = False):
    import torch
    gran_k = 16
    m, n = x.shape
    assert n % (gran_k * 4) == 0
    blocks = x.float().view(m, n // gran_k, gran_k)
    sf_e4m3 = (blocks.abs().amax(dim=2) / 6.0).clamp(min=2.0 ** -9, max=448.0).to(torch.float8_e4m3fn)
    sf = sf_e4m3.float()
    codes = _quantize_to_fp4_e2m1_rne(blocks / sf.unsqueeze(2)).view(m, n // 2, 2)
    packed = ((codes[:, :, 0] & 0x0F) | ((codes[:, :, 1] & 0x0F) << 4)).contiguous()
    return (packed, sf_e4m3.view(torch.uint8).contiguous().view(torch.int32)) if pack_sf else (packed, sf)


def _dequant_nvfp4(packed, packed_sf):
    import torch
    sf = packed_sf.contiguous().view(torch.uint8).view(torch.float8_e4m3fn).float()
    return _dequant_fp4(packed, sf, gran_k=16)


def _quantize_grouped_fp8_block_128_128(w):
    """Block (128, 128) FP8 quantization along (N, K)."""
    import torch
    g, n, k = w.shape
    w_view = w.view(g, n // 128, 128, k // 128, 128).float()
    amax = w_view.abs().amax(dim=(-1, -3)).clamp(1e-4)
    sf = amax / 448.0
    w_fp8 = (w_view / sf.unsqueeze(-1).unsqueeze(-3)).to(torch.float8_e4m3fn)
    return w_fp8.view(g, n, k).contiguous(), sf.contiguous()


def make_routing(kind: str, s_global: int, num_experts: int, num_topk: int, world: int,
                 seed: int = 20261123, skew: float = 2.0):
    """Deterministic global (S, K) top-k table on CPU, identical on every rank."""
    import torch
    with torch.device("cpu"):
        return _make_routing_cpu(kind, s_global, num_experts, num_topk, world, seed, skew)


def _make_routing_cpu(kind: str, s_global: int, num_experts: int, num_topk: int, world: int,
                      seed: int = 20261123, skew: float = 2.0):
    import torch
    g = torch.Generator().manual_seed(int(seed) * 1000003 + int(s_global) * 7 + num_experts)
    E, K = num_experts, num_topk
    epr = E // world
    if kind == "uniform" or kind == "skew" or kind.startswith("zipf"):
        scores = torch.randn((s_global, E), generator=g)
        if kind == "skew":
            bias = torch.linspace(float(skew), 0.0, E)[torch.randperm(E, generator=g)]
            scores = scores + bias.unsqueeze(0)
        elif kind.startswith("zipf"):
            a = float(kind.split(":", 1)[1]) if ":" in kind else 1.2
            rank_of = torch.randperm(E, generator=g).float()
            u = torch.rand((s_global, E), generator=g).clamp(1e-9, 1 - 1e-9)
            scores = -a * torch.log(rank_of + 1.0).unsqueeze(0) - torch.log(-torch.log(u))
        w, idx = torch.topk(scores, K, dim=-1, largest=True, sorted=False)
        w = torch.softmax(w, dim=-1)
    elif kind in ("spread", "concentrated"):
        idx = torch.empty((s_global, K), dtype=torch.int64)
        if kind == "spread":
            # The archived validation profiles were recorded with a generator that drew
            # (and discarded) one randperm(world) here.  The draw is part of the seed ->
            # routing contract: dropping it shifts every later randint and makes the
            # recorded `spread` cells unreplayable.  Keep it, and keep it first.
            torch.randperm(world, generator=g)
            off = torch.randint(0, world, (s_global,), generator=g)
            for k in range(K):
                r = (off + k) % world
                slot = k // world
                local = torch.randint(0, epr, (s_global,), generator=g)
                idx[:, k] = r * epr + (local + slot * 7919) % epr
        else:
            r0 = torch.randint(0, world, (s_global,), generator=g)
            r1 = (r0 + 1 + torch.randint(0, world - 1, (s_global,), generator=g)) % world if world > 1 else r0
            for k in range(K):
                r = torch.where(torch.tensor(k % 2 == 0), r0, r1)
                local = torch.randint(0, epr, (s_global,), generator=g)
                idx[:, k] = r * epr + local
        for _ in range(8):
            srt, _ = torch.sort(idx, dim=1)
            dup = (srt[:, 1:] == srt[:, :-1]).any(dim=1)
            if not bool(dup.any()):
                break
            rows = dup.nonzero().flatten()
            for k in range(1, K):
                clash = (idx[rows, k:k + 1] == idx[rows, :k]).any(dim=1)
                rr = rows[clash]
                idx[rr, k] = (idx[rr, k] // epr) * epr + (idx[rr, k] % epr + 1 + k) % epr
        srt, _ = torch.sort(idx, dim=1)
        for r in (srt[:, 1:] == srt[:, :-1]).any(dim=1).nonzero().flatten().tolist():
            ranks = sorted(set((idx[r] // epr).tolist()))
            pool = torch.cat([torch.arange(q * epr, (q + 1) * epr) for q in ranks])
            if pool.numel() < K:
                pool = torch.arange(E)
            idx[r] = pool[torch.randperm(pool.numel(), generator=g)[:K]]
        w = torch.softmax(torch.randn((s_global, K), generator=g), dim=-1)
    else:
        raise ValueError(f"unknown routing kind {kind!r}")
    return idx.to(torch.int64).contiguous(), w.to(torch.float32).contiguous()


def _as_config(cfg: Optional[Union[WeaveConfig, Mapping[str, Any]]]) -> Optional[WeaveConfig]:
    if cfg is None or isinstance(cfg, WeaveConfig):
        return cfg
    return WeaveConfig.from_env(cfg, allow_extra=True, allow_precision=True)


def _to_cpu(raw):
    """Move a raw weight operand (tensor or (quantized, scale) pair) to host memory."""
    if isinstance(raw, tuple):
        return tuple(t.cpu() for t in raw)
    return raw.cpu()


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


def _fp8_round_trip(x):
    """Quantize to the kernel's FP8 activation format and back (UE8M0 scales, gran_k=32)."""
    from weave_moe.utils import per_token_cast_to_fp8
    from weave_moe.utils.math import cast_back_from_fp8
    q, sf = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    return cast_back_from_fp8(q, sf, gran_k=32, use_packed_ue8m0=True)


def _cos(a, b) -> float:
    import torch
    a, b = a.float().flatten(), b.float().flatten()
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0, eps=1e-30))


def _all_reduce_scalar(value: float, op: str, group) -> float:
    import torch
    import torch.distributed as dist
    t = torch.tensor([float(value)], dtype=torch.float64, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX if op == "max" else dist.ReduceOp.MIN, group=group)
    return float(t.item())


class Timer:
    """Paired palindromic timing, slowest rank per window (explicit ``WeaveConfig``)."""

    def __init__(self, wl: MoEWorkload, mode: str, iters: int = 0, rounds: int = 3):
        import torch
        self.wl = wl
        self.mode = mode
        self.rounds = rounds
        self.iters = iters
        self.graphs: Dict[str, Any] = {}
        l2 = max(wl.hw.l2_bytes, 64 << 20)
        self.flush = torch.empty(int(2 * l2 // 4), dtype=torch.int32, device="cuda")
        self.sync_tok = torch.ones((1,), dtype=torch.int32, device="cuda")

    def drop(self):
        self.graphs.clear()

    def _graph(self, env: Union[WeaveConfig, Mapping[str, str]]):
        import torch
        cfg = _as_config(env)
        assert cfg is not None
        key = cfg.cache_key()
        g = self.graphs.get(key)
        if g is not None:
            return g
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self.wl.launch(config=cfg)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self.wl.launch(config=cfg)
        torch.cuda.synchronize()
        self.graphs[key] = g
        return g

    def _slot(self, env: Union[WeaveConfig, Mapping[str, str]], iters: int) -> float:
        import torch
        import torch.distributed as dist
        cfg = _as_config(env)
        assert cfg is not None
        if self.mode == "graph":
            g = self._graph(cfg)
            ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
            for i in range(iters):
                self.flush.zero_()
                ev[i][0].record()
                g.replay()
                ev[i][1].record()
            torch.cuda.synchronize()
            return statistics.median(a.elapsed_time(b) * 1e3 for a, b in ev)
        vals = []
        for _ in range(iters):
            st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            dist.barrier(group=self.wl.group)
            torch.cuda._sleep(EAGER_HEAD_START_CYCLES)
            dist.all_reduce(self.sync_tok, group=self.wl.group)
            st.record()
            self.wl.launch(config=cfg)
            en.record()
            en.synchronize()
            vals.append(st.elapsed_time(en) * 1e3)
        return statistics.median(vals)

    def _iters_for(self, env: Union[WeaveConfig, Mapping[str, str]]) -> int:
        if self.iters:
            return self.iters
        t = self._slot(env, 1)
        t = _all_reduce_scalar(t, "max", self.wl.group)
        if self.mode == "graph":
            return int(min(20, max(3, 15000.0 / max(t, 1.0))))
        return int(min(5, max(2, 8000.0 / max(t, 1.0))))

    def compare(self, env_a: Union[WeaveConfig, Mapping[str, str]],
                env_b: Union[WeaveConfig, Mapping[str, str]]) -> Tuple[float, float, List[float]]:
        import torch
        import torch.distributed as dist
        iters = self._iters_for(env_a)
        order_slots: List[Tuple[str, float]] = []
        for _ in range(self.rounds):
            for which in ("a", "b", "b", "a"):
                env = env_a if which == "a" else env_b
                order_slots.append((which, self._slot(env, iters)))
        t = torch.tensor([v for _, v in order_slots], dtype=torch.float64, device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.wl.group)
        vals = t.tolist()
        a = [v for (w, _), v in zip(order_slots, vals) if w == "a"]
        b = [v for (w, _), v in zip(order_slots, vals) if w == "b"]
        deltas = [(b[2 * i] + b[2 * i + 1] - a[2 * i] - a[2 * i + 1]) / 2.0 for i in range(self.rounds)]
        return statistics.median(a), statistics.median(b), deltas

    def measure_set(self, envs: List[Union[WeaveConfig, Mapping[str, str]]],
                    rounds: Optional[int] = None) -> List[float]:
        import torch
        import torch.distributed as dist
        rounds = rounds or self.rounds
        iters = self._iters_for(envs[0])
        slots = []
        for _ in range(rounds):
            for order in (list(range(len(envs))), list(reversed(range(len(envs))))):
                for i in order:
                    slots.append((i, self._slot(envs[i], iters)))
        t = torch.tensor([v for _, v in slots], dtype=torch.float64, device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.wl.group)
        vals = t.tolist()
        return [statistics.median(v for (j, _), v in zip(slots, vals) if j == i) for i in range(len(envs))]
