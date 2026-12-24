"""Quantization, routing, accuracy and timing helpers for calibration workloads."""
from __future__ import annotations

import statistics
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Tuple, Union

from .config import WeaveConfig

if TYPE_CHECKING:
    from .workload import MoEWorkload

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
