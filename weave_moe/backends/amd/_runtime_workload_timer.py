"""AMDEP8 calibration workload, phase decoding, and ABBA timing."""
from __future__ import annotations

import statistics
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _runtime():
    from . import runtime
    return runtime


class AMDEP8Workload:
    """AMDEP8 calibration workload with the same small interface as MoEWorkload."""

    def __init__(self, group, hw, num_experts: int, num_topk: int, hidden: int,
                 intermediate_hidden: int, mma_type: str, max_tokens_per_rank: int,
                 seed: int = 20261123, activation_clamp: Optional[float] = None):
        import torch
        import torch.distributed as dist

        if hw.family != "cdna3" or hw.ep != 8 or mma_type != "fp8xfp8":
            raise ValueError("AMDEP8Workload requires cdna3 EP8 fp8xfp8")
        if activation_clamp is not None:
            raise NotImplementedError("AMDEP8 reference/kernel has no activation_clamp")
        self.torch = torch
        self.group = group
        self.world = group.size()
        self.rank = group.rank()
        self.hw = hw
        self.family = hw.family
        self.E, self.K, self.H, self.I = num_experts, num_topk, hidden, intermediate_hidden
        self.epr = self.E // self.world
        self.mma = mma_type
        self.seed = seed
        self.buffer = _runtime().Gfx942Ep8Buffer(
            group, self.E, max_tokens_per_rank, self.K, self.H, self.I, mma_type=mma_type)
        self.max_tokens = max_tokens_per_rank
        spec = self.buffer.spec
        generated = self.bench.generate_model_weights(
            spec, self.rank, self.world, seed_base=seed, torch=torch, weight_device="cpu")
        self.natural = {
            key: generated[key].to(self.buffer.device).contiguous()
            for key in ("w13_u8", "w2_u8", "sf13", "sf2")
        }
        self.l1 = (self.natural["w13_u8"], self.natural["sf13"])
        self.l2 = (self.natural["w2_u8"], self.natural["sf2"])
        del generated
        self.rccl_group = dist.new_group(backend="nccl")
        self.tokens = 0
        self.s_global = None
        self.routing_kind = None
        self.y = None
        self.expected_full = None
        self.artifacts: Dict[str, Dict[str, Any]] = {}

    @property
    def bench(self):
        return _runtime()._bench_module()

    @property
    def runtime(self):
        return self.buffer.runtime

    def set_inputs(self, s_global: int, routing: str = "uniform", topk=None, weights=None):
        import torch
        import torch.distributed as dist
        from weave_moe.mega.workload import make_routing

        if s_global <= 0 or s_global % self.world:
            raise ValueError("S_global must be a positive multiple of EP8")
        tokens = s_global // self.world
        if tokens > self.max_tokens:
            raise ValueError("S_global exceeds the EP8 buffer capacity")
        if topk is None:
            topk, weights = make_routing(routing, s_global, self.E, self.K, self.world, self.seed)
        topk = topk.cpu()
        weights = weights.cpu()
        lo, hi = self.rank * tokens, (self.rank + 1) * tokens
        ids = topk[lo:hi].to(torch.int32).contiguous()
        route_weights = weights[lo:hi].to(torch.float16).to(torch.float32).contiguous()
        self.x_bf16 = self.bench.make_activation_cpu(tokens, self.rank, self.H, self.seed, torch)
        x_fp8, x_scale = self.bench.quantize_activation(self.x_bf16.to(self.buffer.device), torch)
        self.buffer.x[:tokens].copy_(x_fp8)
        self.buffer.x_sf[:tokens].copy_(x_scale)
        self.buffer.topk_idx[:tokens].copy_(ids.to(self.buffer.device))
        self.buffer.topk_weights[:tokens].copy_(route_weights.to(self.buffer.device))
        self.topk_global = topk
        self.topk_local = ids.to(self.buffer.device)
        self.w_local = route_weights.to(self.buffer.device)
        self.tokens = tokens
        self.s_global = s_global
        self.routing_kind = routing
        self.y = torch.zeros((tokens, self.H), dtype=torch.bfloat16, device=self.buffer.device)
        self.expected_full = None
        torch.cuda.synchronize(self.buffer.device)
        dist.barrier(group=self.group)

    def launch(self, config=None, *, use_weave_entry: bool = False, site=None,
               num_global_tokens=None, tokens_uniform=None):
        from weave_moe.mega import weave_mega_moe
        return weave_mega_moe(self.y, self.l1, self.l2, self.buffer, mma_type="fp8xfp8",
                              site=site, config=config,
                              num_global_tokens=num_global_tokens,
                              tokens_uniform=tokens_uniform)

    def reference_rows(self, rows):
        import torch.distributed as dist
        if self.expected_full is None:
            # Calibration asks for the reference before the lazy HIP runtime exists.
            from ...include.amd.gfx942.ep8.support.actual_input_reference import compute as compute_reference

            local = {key: value for key, value in (
                ("x_bf16", self.x_bf16), ("topk_ids", self.buffer.topk_idx[:self.tokens].cpu()),
                ("topk_weights", self.buffer.topk_weights[:self.tokens].cpu()))}
            sources: List[Any] = [None] * self.world
            dist.all_gather_object(sources, local, group=self.group)
            self.expected_full, _, _ = compute_reference(
                sources=sources, natural=self.natural, rank=self.rank, world=self.world,
                spec=self.buffer.spec, device=self.buffer.device, rccl_group=self.rccl_group,
                save_route_stages=False)
        return self.expected_full[rows]

    def prebuild(self, envs: Sequence[Dict[str, str]], names: Sequence[str]):
        for name, env in zip(names, envs):
            key = tuple(sorted(_runtime().normalize_ep8_env(env).items()))
            artifact = self.buffer.prebuilt.get(key)
            if artifact is None:
                artifact = self.buffer.registry.ensure(self.buffer.model_name, env, name=name)
                self.buffer.prebuilt[key] = artifact
            elif artifact.get("name") != name:
                artifact = dict(artifact)
                artifact["name"] = name
            self.artifacts[name] = artifact
        return self.artifacts

    def artifact_for(self, name: str):
        return self.artifacts[name]

    def device_error(self) -> int:
        return self.runtime.device_error()

    def stats(self, bm2: int):
        from weave_moe.costmodel import model as cm
        feats = cm.features_from_topk(self.topk_global.tolist(), self.E, self.world, [bm2])
        return dict(
            rank_rows=[f["rows"] for f in feats],
            r_in=[f.get("r_in", 0) for f in feats],
            u_in=[f.get("u_in", 0) for f in feats],
            k_tiles_by_bm={str(bm2): [f["k_tiles"][bm2] for f in feats]},
        )


_PHASE_KEYS = ("route_plan_us", "gemm1_us", "gemm2_us", "combine_us", "total_us")


def phase_view(trace) -> Optional[Dict[str, float]]:
    """Decode Q4 landmarks into rank-local phase microseconds (max over valid CTAs).

    Slot ``i`` of CTA ``c`` is ``16 + c*16+i``; s_memrealtime runs at 100 MHz.
    Landmarks are entry=0, route=5, GEMM1=6, GEMM2=8, done=9.  As in Q4,
    empty/invalid CTAs are skipped and an entirely missing capture returns None;
    the calibration timer rejects None explicitly.
    """
    if hasattr(trace, "detach"):
        trace = trace.detach().cpu()
    vals = trace.tolist() if hasattr(trace, "tolist") else list(trace)
    if len(vals) < 16 + 80 * 16:
        return None
    views = []
    for cta in range(80):
        t0 = int(vals[16 + cta * 16])
        t9 = int(vals[16 + cta * 16 + 9])
        if not t0 or not t9 or t9 <= t0:
            continue
        t5 = int(vals[16 + cta * 16 + 5])
        t6 = int(vals[16 + cta * 16 + 6])
        t8 = int(vals[16 + cta * 16 + 8])
        views.append(((t5 - t0) / 100.0, (t6 - t5) / 100.0,
                      (t8 - t6) / 100.0, (t9 - t8) / 100.0, (t9 - t0) / 100.0))
    if not views:
        return None
    return {key: round(max(view[i] for view in views), 1)
            for i, key in enumerate(_PHASE_KEYS)}


def _rank_max_phase(views: Sequence[Dict[str, float]]) -> Dict[str, float]:
    if not views:
        raise RuntimeError("AMD EP8 phase capture has no ranks")
    for view in views:
        missing = set(_PHASE_KEYS) - set(view)
        if missing:
            raise RuntimeError(f"AMD EP8 phase capture missing {sorted(missing)}")
    return {key: max(float(view[key]) for view in views) for key in _PHASE_KEYS}


def _median_phase(views: Sequence[Dict[str, float]]) -> Dict[str, float]:
    if not views:
        raise RuntimeError("AMD EP8 phase capture has no timed slots")
    return {key: statistics.median(float(view[key]) for view in views) for key in _PHASE_KEYS}


class AMDEP8Timer:
    """ABBA timing with EP8 state reset outside the recorded kernel window."""

    def __init__(self, wl: AMDEP8Workload, mode: str = "eager", iters: int = 3, rounds: int = 3,
                 capture_phases: bool = False):
        if mode != "eager":
            raise ValueError("gfx942 EP8 supports eager event timing only")
        self.wl = wl
        self.mode = "eager"
        self.rounds = int(rounds)
        self.iters = int(iters)
        self.capture_phases = bool(capture_phases)
        self.last_phases = None
        self._slot_phase = None
        self._artifacts = {}
        self._sync_tok = None
        self._hbm_prime_bufs = None

    def drop(self):
        """Idempotent release of the timer's own device scratch and cached artifacts."""
        self._artifacts.clear()
        self._sync_tok = None
        self._hbm_prime_bufs = None
        self._slot_phase = None
        self.last_phases = None

    def _resolve_artifact(self, env: Dict[str, str]):
        key = tuple(sorted(env.items()))
        if key not in self._artifacts:
            prebuilt = getattr(self.wl.buffer, "prebuilt", {})
            self._artifacts[key] = prebuilt.get(key) or self.wl.runtime.registry.resolve_manual(
                self.wl.buffer.model_name, env)
        return self._artifacts[key]

    def _slot(self, env: Dict[str, str], iters: int) -> float:
        import torch
        from weave_moe.mega.config import WeaveConfig
        from weave_moe.costmodel.selector import Selection

        vals = []
        self._slot_phase = None
        selection = Selection(config=WeaveConfig.from_env(env, allow_extra=True, allow_precision=True),
                              source="manual")
        artifact = self._resolve_artifact(env)
        for it in range(iters):
            self.wl.runtime.prepare(self.wl.y, self.wl.l1, self.wl.l2, selection, artifact=artifact)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            self.wl.runtime.launch_prepared()
            end.record()
            trace = (self.wl.runtime._ctx["trace"][:1296].clone()
                     if self.capture_phases and it + 1 == iters else None)
            end.synchronize()
            if self.wl.device_error() != 0:
                raise RuntimeError(f"gfx942 EP8 device_error={self.wl.device_error()}")
            vals.append(start.elapsed_time(end) * 1000.0)
            if trace is not None:
                # clone() is asynchronous; finish it before the host decode.
                torch.cuda.synchronize()
                self._slot_phase = phase_view(trace)
        if self.capture_phases and self._slot_phase is None:
            raise RuntimeError("AMD EP8 phase capture missing from fallback timer")
        return statistics.median(vals)

    def _can_stream_batch(self) -> bool:
        rt = getattr(self.wl, "runtime", None)
        return (
            getattr(self.wl, "rccl_group", None) is not None
            and rt is not None
            and hasattr(rt, "prepare")
            and hasattr(rt, "launch_prepared")
            and hasattr(rt, "_ctx")
        )

    def _hbm_prime(self, copies: int = 2) -> None:
        import torch
        if self._hbm_prime_bufs is None:
            dev = self.wl.buffer.device
            a = torch.ones((32 * 1024 * 1024,), dtype=torch.float32, device=dev)
            b = torch.empty_like(a)
            self._hbm_prime_bufs = (a, b)
        a, b = self._hbm_prime_bufs
        for _ in range(copies):
            b.copy_(a)

    def measure_set(self, envs: List[Dict[str, str]], rounds: Optional[int] = None) -> List[float]:
        import torch
        import torch.distributed as dist

        rounds = rounds or self.rounds
        self.last_phases = None
        if not envs:
            if self.capture_phases:
                self.last_phases = []
            return []
        if not self._can_stream_batch():
            slots = []
            for _ in range(rounds):
                for order in (list(range(len(envs))), list(reversed(range(len(envs))))):
                    for index in order:
                        value = self._slot(envs[index], self.iters)
                        slots.append((index, value, self._slot_phase))
            values = torch.tensor([value for _, value, _ in slots], dtype=torch.float64, device="cuda")
            dist.all_reduce(values, op=dist.ReduceOp.MAX, group=self.wl.group)
            flat = values.tolist()
            if self.capture_phases:
                local = [phase for _, _, phase in slots]
                if any(phase is None for phase in local):
                    raise RuntimeError("AMD EP8 fallback timer produced an incomplete phase capture")
                gathered: List[Any] = [None] * self.wl.group.size()
                dist.all_gather_object(gathered, local, group=self.wl.group)
                per_arm = [[] for _ in envs]
                for pos, (index, _, _) in enumerate(slots):
                    per_arm[index].append(_rank_max_phase([rank[pos] for rank in gathered]))
                self.last_phases = [_median_phase(views) for views in per_arm]
            return [statistics.median(value for (index, _, _), value in zip(slots, flat) if index == i)
                    for i in range(len(envs))]

        # Pre-prepare unique arms, then keep all GPUs active inside each round using
        # in-stream barriers and light HBM priming to avoid host-side clock drops.
        from weave_moe.mega.config import WeaveConfig
        from weave_moe.costmodel.selector import Selection

        uniq_envs: List[Dict[str, str]] = []
        key_to_u: Dict[Tuple[Tuple[str, str], ...], int] = {}
        env_to_u: List[int] = []
        for env in envs:
            ne = _runtime().normalize_ep8_env(env)
            k = tuple(sorted(ne.items()))
            if k not in key_to_u:
                key_to_u[k] = len(uniq_envs)
                uniq_envs.append(ne)
            env_to_u.append(key_to_u[k])

        rt = self.wl.runtime
        entries = []
        for ne in uniq_envs:
            sel = Selection(config=WeaveConfig.from_env(ne, allow_extra=True, allow_precision=True),
                            source="manual")
            art = self._resolve_artifact(ne)
            rt.prepare(self.wl.y, self.wl.l1, self.wl.l2, sel, artifact=art)
            entries.append((sel, rt._entry, art))

        if self._sync_tok is None:
            self._sync_tok = torch.ones((1,), dtype=torch.int32, device=self.wl.buffer.device)
        sync_tok = self._sync_tok
        rccl_group = self.wl.rccl_group
        zero_sync = rt._ctx["zero_sync_only"]

        # Warm up clocks and launch arm 0 twice before Round 0 so slot 0 is hot.
        self._hbm_prime(8)
        rt._selection, rt._entry, rt._artifact = entries[0]
        for _ in range(2):
            dist.all_reduce(sync_tok, group=rccl_group)
            zero_sync(in_stream=True)
            dist.all_reduce(sync_tok, group=rccl_group)
            rt.launch_prepared()
        torch.cuda.synchronize(self.wl.buffer.device)
        if self.wl.device_error() != 0:
            raise RuntimeError(f"gfx942 EP8 device_error={self.wl.device_error()}")

        n_u = len(entries)
        warmup_per_slot = 1
        timed_iters = max(3, self.iters)
        per_arm_slots: List[List[float]] = [[] for _ in range(n_u)]
        per_arm_phases: List[List[Dict[str, float]]] = [[] for _ in range(n_u)]

        for _ in range(rounds):
            rnd_evs = []
            for order in (list(range(n_u)), list(reversed(range(n_u)))):
                for u_idx in order:
                    rt._selection, rt._entry, rt._artifact = entries[u_idx]
                    self._hbm_prime(2)
                    evs = []
                    trace = None
                    for _it in range(warmup_per_slot + timed_iters):
                        dist.all_reduce(sync_tok, group=rccl_group)
                        zero_sync(in_stream=True)
                        dist.all_reduce(sync_tok, group=rccl_group)
                        st = torch.cuda.Event(enable_timing=True)
                        en = torch.cuda.Event(enable_timing=True)
                        st.record()
                        rt.launch_prepared()
                        en.record()
                        if self.capture_phases and _it + 1 == warmup_per_slot + timed_iters:
                            # Keep the timed loop asynchronous and device-only.
                            trace = rt._ctx["trace"][:1296].clone()
                        evs.append((st, en))
                    rnd_evs.append((u_idx, evs, trace))
            torch.cuda.synchronize(self.wl.buffer.device)
            if self.wl.device_error() != 0:
                raise RuntimeError(f"gfx942 EP8 device_error={self.wl.device_error()}")
            raw = [
                statistics.median([st.elapsed_time(en) * 1000.0 for st, en in evs][warmup_per_slot:])
                for _, evs, _ in rnd_evs
            ]
            values = torch.tensor(raw, dtype=torch.float64, device=self.wl.buffer.device)
            dist.all_reduce(values, op=dist.ReduceOp.MAX, group=self.wl.group)
            for (u_idx, _, _), val in zip(rnd_evs, values.tolist()):
                per_arm_slots[u_idx].append(val)
            if self.capture_phases:
                # Decode after the device round, then apply slot median / slowest rank.
                local = [phase_view(trace) if trace is not None else None
                         for _, _, trace in rnd_evs]
                if any(view is None for view in local):
                    raise RuntimeError("AMD EP8 stream timer produced an incomplete phase capture")
                gathered: List[Any] = [None] * self.wl.group.size()
                dist.all_gather_object(gathered, local, group=self.wl.group)
                for pos, (u_idx, _, _) in enumerate(rnd_evs):
                    per_arm_phases[u_idx].append(
                        _rank_max_phase([rank[pos] for rank in gathered]))

        uniq_meds = [statistics.median(vs) for vs in per_arm_slots]
        if self.capture_phases:
            uniq_phases = [_median_phase(views) for views in per_arm_phases]
            self.last_phases = [uniq_phases[u_idx] for u_idx in env_to_u]
        return [uniq_meds[u_idx] for u_idx in env_to_u]
