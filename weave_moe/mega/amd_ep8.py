"""gfx942 EP8 runtime for the unified :func:`weave_mega_moe` entry point."""
from __future__ import annotations

import importlib.util
import json
import os
import statistics
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .amd_co import AMDCoRegistry, normalize_ep8_env

_REPO = Path(__file__).resolve().parents[2]
_EP8 = _REPO / "weave_moe" / "include" / "deep_gemm" / "impls" / "amd" / "ep8"
_BENCH = None


def _bench_module():
    global _BENCH
    if _BENCH is not None:
        return _BENCH
    for path in (str(_EP8), str(_EP8 / "support")):
        if path not in sys.path:
            sys.path.insert(0, path)
    name = "_weave_unified_amd_ep8_bench"
    spec = importlib.util.spec_from_file_location(name, _EP8 / "bench_ep8.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    _BENCH = module
    return module


def _known_spec(num_experts: int, num_topk: int, hidden: int, intermediate_hidden: int):
    bench = _bench_module()
    for spec in bench.MODEL_SPECS.values():
        if (spec.experts, spec.topk, spec.hidden, spec.intermediate) == (
                num_experts, num_topk, hidden, intermediate_hidden):
            return spec
    raise ValueError(
        "gfx942 EP8 prebuilt artifacts currently cover the six repository model shapes; "
        f"got E={num_experts} K={num_topk} H={hidden} I={intermediate_hidden}")


class Gfx942Ep8Buffer:
    """Caller-visible EP8 inputs plus lazily initialized persistent IPC runtime."""

    def __init__(self, group, num_experts: int, num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int, num_shared_experts: int = 0,
                 mma_type: Optional[str] = "fp8xfp8", activation: str = "swiglu"):
        import torch
        import torch.distributed as dist

        if not getattr(torch.version, "hip", None):
            raise RuntimeError("Gfx942Ep8Buffer requires ROCm/PyTorch")
        if str(getattr(torch.cuda.get_device_properties(), "gcnArchName", "")).split(":")[0] != "gfx942":
            raise RuntimeError("Gfx942Ep8Buffer requires an MI308X/gfx942 device")
        if group.size() != 8 or dist.get_world_size() != 8:
            raise ValueError("gfx942 MegaMoE requires EP8 and the torchrun world group")
        if group.rank() != dist.get_rank():
            raise ValueError("gfx942 MegaMoE requires the world process group")
        if num_shared_experts or activation != "swiglu":
            raise NotImplementedError("gfx942 EP8 supports routed swiglu experts only")
        if mma_type not in (None, "auto", "2", "fp8", "fp8xfp8"):
            raise ValueError("gfx942 EP8 supports only fp8xfp8")
        if not (0 < num_max_tokens_per_rank <= 4096) or not (1 <= num_topk <= 12):
            raise ValueError("invalid EP8 token capacity or top-k")
        if hidden % 128 or intermediate_hidden % 128 or num_experts % 8:
            raise ValueError("EP8 requires E%8=0 and H/I divisible by 128")
        if num_experts // 8 > 64:
            # The EP8 device entry guard refuses local_experts > 64 and returns without
            # writing y, so refuse here instead of launching a kernel that produces zeros.
            raise ValueError("gfx942 EP8 requires num_experts/8 <= 64")

        self.group = group
        self.num_experts = int(num_experts)
        self.num_max_tokens_per_rank = int(num_max_tokens_per_rank)
        self.num_topk = int(num_topk)
        self.hidden = int(hidden)
        self.intermediate_hidden = int(intermediate_hidden)
        self.num_shared_experts = 0
        self.mma_type = "fp8xfp8"
        self.activation = "swiglu"
        self.spec = _known_spec(self.num_experts, self.num_topk, self.hidden, self.intermediate_hidden)
        self.model_name = self.spec.name
        self.device = torch.device("cuda", group.rank())
        torch.cuda.set_device(self.device)
        self.x = torch.empty(
            (self.num_max_tokens_per_rank, self.hidden),
            dtype=torch.float8_e4m3fnuz, device=self.device)
        self.x_sf = torch.empty(
            (self.num_max_tokens_per_rank, self.hidden // 128), dtype=torch.float32, device=self.device)
        self.topk_idx = torch.empty(
            (self.num_max_tokens_per_rank, self.num_topk), dtype=torch.int32, device=self.device)
        self.topk_weights = torch.empty(
            (self.num_max_tokens_per_rank, self.num_topk), dtype=torch.float32, device=self.device)
        self.registry = AMDCoRegistry(source_root=_REPO)
        self.prebuilt = {}
        self._runtime = None

    @property
    def runtime(self):
        if self._runtime is None:
            self._runtime = AMDEP8Runtime(self)
        return self._runtime

    def destroy(self):
        if self._runtime is not None:
            self._runtime.close()
        self._runtime = None
        self.x = self.x_sf = self.topk_idx = self.topk_weights = None
        self.group = None


def get_symm_buffer_for_gfx942_ep8(group, num_experts: int, num_max_tokens_per_rank: int,
                                   num_topk: int, hidden: int, intermediate_hidden: int,
                                   num_shared_experts: int = 0, mma_type: str = "fp8xfp8",
                                   activation: str = "swiglu") -> Gfx942Ep8Buffer:
    return Gfx942Ep8Buffer(
        group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
        num_shared_experts=num_shared_experts, mma_type=mma_type, activation=activation)


get_symm_buffer_for_gfx942_mega_moe = get_symm_buffer_for_gfx942_ep8


def transform_weights_for_mega_moe_gfx942(l1_weights, l2_weights):
    """Pass through contiguous Block-FP8 (e4m3fnuz + fp32 scale) for AMDEP8Runtime preshuffling."""
    return l1_weights, l2_weights


class AMDEP8Runtime:
    _WEIGHT_CACHE_SLOTS = 8

    def __init__(self, buffer: Gfx942Ep8Buffer):
        import torch
        import torch.distributed as dist

        self.buffer = buffer
        self.group = buffer.group
        self.rank = self.group.rank()
        self.world = self.group.size()
        self.spec = buffer.spec
        self.bench = _bench_module()
        self.registry = buffer.registry
        rt_err = None
        if self.rank == 0:
            try:
                self.registry.ensure_runtime_libs()
            except Exception as exc:
                rt_err = f"{type(exc).__name__}: {exc}"
        rt_errs: List[Any] = [None] * self.world
        dist.all_gather_object(rt_errs, rt_err, group=self.group)
        if rt_errs[0] is not None:
            raise RuntimeError(f"gfx942 EP8 runtime library build failed on rank 0: {rt_errs[0]}")
        launcher, ipc_lib = self.registry.ensure_runtime_libs()
        os.environ["EP8_IPC_LIB"] = str(ipc_lib.resolve())
        for path in (str(_EP8), str(_EP8 / "support")):
            if path not in sys.path:
                sys.path.insert(0, path)
        import ep8_overlap_abi
        import ep8_envelope_abi as abi
        import ep8_ipc
        ep8_ipc.LIB_PATH = ipc_lib.resolve()
        from ep8_ipc import Ep8IpcViews

        self.ep8_overlap_abi = ep8_overlap_abi
        self.abi = abi
        self.bench.install_general_ep8_abi(abi, ep8_overlap_abi)
        self.dist = dist
        work = Path(os.environ.get(
            "WEAVE_AMD_RUNTIME_DIR", Path.home() / ".weave_moe" / "weave_amd_runtime" / str(os.getpid())))
        self.pool = self.bench.PersistentLauncherPool(launcher, work, self.rank)
        self.arena = self.bench.MaxIpcArena(
            torch=torch, Ep8IpcViews=Ep8IpcViews, abi=abi, rank=self.rank, world=self.world,
            max_capacity=buffer.num_max_tokens_per_rank, max_hidden=buffer.hidden, device=buffer.device)
        e = torch.arange(self.spec.experts, dtype=torch.int32)
        epr = self.spec.experts // self.world
        self.expert_map = (((e // epr) << 16) | (e % epr)).contiguous().to(buffer.device)
        self._ctx = None
        self._ctx_key = None
        self._entry = None
        self._artifact = None
        self._selection = None
        self._weight_key = None
        self._ck_weights = None
        self._weight_cache: OrderedDict = OrderedDict()
        self._weight_refs: Dict[Any, Any] = {}
        self._weight_generation = 0
        self.trust_weight_generation = False
        self._collective_key = None
        self._artifact_generation = 0
        self._artifact_cache = {}
        self._entry_cache = {}
        self._profile_probe_cache = {}
        self._profile_path_cache: Dict[str, str] = {}
        self._barrier_token = None
        self.last_artifact = None

    @staticmethod
    def _profile_has_variant_artifact(profile_path: str, variant: str) -> bool:
        try:
            with Path(profile_path).expanduser().open("r", encoding="utf-8") as stream:
                profile = json.load(stream)
            artifacts = profile.get("method", {}).get("amd_artifacts")
            entry = artifacts.get(variant) if isinstance(artifacts, dict) else None
            return isinstance(entry, dict) and isinstance(entry.get("co"), str) and bool(entry["co"])
        except Exception:
            return False

    def _profile_probe(self, profile_path: str, variant: str) -> bool:
        """``_profile_has_variant_artifact`` re-reads the whole profile JSON, so keep
        the answer until the file's mtime/size change instead of once per launch."""
        key = (profile_path, variant)
        try:
            stat = Path(profile_path).stat()
        except OSError:
            return False
        stamp = (stat.st_mtime_ns, stat.st_size)
        cached = self._profile_probe_cache.get(key)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        has = self._profile_has_variant_artifact(profile_path, variant)
        self._profile_probe_cache[key] = (stamp, has)
        return has

    def _launcher_entry(self, artifact: Dict[str, Any]) -> Dict[str, Any]:
        """``PersistentLauncherPool.get`` hashes the whole code object on every call,
        which is once per launch.  The artifact dict was validated by ``_resolve``
        (mtime/size/cache key), so the handle keyed by its SHA is authoritative
        without a second stat of a 100 MB code object."""
        co = str(artifact["co"])
        key = (co, artifact["symbol"], str(artifact.get("co_sha256", "")))
        cached = self._entry_cache.get(key)
        if cached is not None:
            return cached
        entry = self.pool.get(Path(co), artifact["symbol"])
        self._entry_cache[key] = entry
        return entry

    def _resolve_key(self, selection) -> Tuple[Any, ...]:
        if selection.source == "costmodel":
            if not selection.profile_path or not selection.variant:
                raise RuntimeError("AMD cost-model selection lacks profile path or variant")
            resolved_prof = self._profile_path_cache.get(selection.profile_path)
            if resolved_prof is None:
                resolved_prof = str(Path(selection.profile_path).resolve())
                self._profile_path_cache[selection.profile_path] = resolved_prof
            if self._profile_probe(resolved_prof, selection.variant):
                return ("profile", resolved_prof, selection.variant)
            raw_env = (selection.config.to_env_dict() if hasattr(selection, "config")
                       else getattr(selection, "env", {}))
            env = normalize_ep8_env(raw_env) if raw_env else {}
            return ("manual", self.buffer.model_name, tuple(sorted(env.items())))
        raw_env = (selection.config.to_env_dict() if hasattr(selection, "config")
                   else getattr(selection, "env", {}))
        env = normalize_ep8_env(raw_env) if raw_env else (
            normalize_ep8_env(os.environ) if selection.source == "manual" else {})
        return ("manual", self.buffer.model_name, tuple(sorted(env.items())))

    def _check_artifact(self, artifact: Dict[str, Any]) -> None:
        if artifact.get("abi") != "ep8-800B-v1" or artifact.get("symbol") != self.bench.DEFAULT_SYMBOL:
            raise RuntimeError(f"incompatible AMD EP8 artifact: {artifact.get('co')}")

    def _local_artifact(self, key: Tuple[Any, ...]) -> Optional[Dict[str, Any]]:
        """Rank-local artifact lookup only: never issues a collective, never builds."""
        cached = self._artifact_cache.get(key)
        if cached is not None:
            artifact, mtime_ns, size = cached
            try:
                stat = Path(artifact["co"]).stat()
                if stat.st_mtime_ns == mtime_ns and stat.st_size == size:
                    return artifact
            except OSError:
                pass
        if key[0] == "profile":
            artifact = self.registry.resolve_profile(key[1], key[2])
        else:
            artifact = self.buffer.prebuilt.get(key[2])
            if artifact is None:
                try:
                    artifact = self.registry.resolve_manual(key[1], dict(key[2]))
                except RuntimeError as exc:
                    if "is not published" not in str(exc):
                        raise
                    artifact = None
        if artifact is None:
            return None
        self._check_artifact(artifact)
        stat = Path(artifact["co"]).stat()
        self._artifact_cache[key] = (artifact, stat.st_mtime_ns, stat.st_size)
        return artifact

    def _resolve(self, selection, local_tokens: Optional[int] = None,
                 pre_err: Optional[str] = None) -> Dict[str, Any]:
        """Resolve launch artifact in strict lockstep across all ranks (1/2/3 collectives)."""
        variant_name = str(getattr(selection, "variant", "") or "")
        local_err = pre_err
        artifact = None
        key = None
        if local_err is None:
            try:
                key = self._resolve_key(selection)
                artifact = self._local_artifact(key)
            except Exception as exc:
                local_err = f"{type(exc).__name__}: {exc}"
        sha = None if artifact is None else str(artifact.get("co_sha256", ""))
        art_gen = getattr(self, "_artifact_generation", 0)

        # Collective 1/3: exchange pre-launch validation error, key, generation, sha, local_tokens.
        states: List[Any] = [None] * self.world
        self.dist.all_gather_object(
            states, (key, art_gen, sha, local_err, local_tokens), group=self.group)
        errs = [s[3] for s in states if s[3] is not None]
        if errs:
            raise RuntimeError(f"AMD EP8 artifact resolution failed: {errs[0]}")
        empty = [i for i, s in enumerate(states) if s[4] is not None and int(s[4]) == 0]
        if empty:
            raise RuntimeError(
                f"AMD EP8 batch rejected on all ranks: empty local token ranks {empty}")
        if len({repr(s[0]) for s in states}) != 1:
            raise RuntimeError(f"AMD EP8 ranks resolved different artifact keys: {states}")
        agreed = (artifact is not None
                  and len({s[1] for s in states}) == 1
                  and len({s[2] for s in states}) == 1
                  and sha is not None)

        build_err = None
        if not agreed:
            self._artifact_cache.clear()
            self._entry_cache.clear()
            if key[0] == "profile":
                build_err = ("AMD EP8 profile artifact is missing or inconsistent across ranks: "
                             f"{key[1]}::{key[2]}")
            elif self.rank == 0:
                try:
                    self.registry.ensure(key[1], dict(key[2]), name=variant_name)
                except Exception as exc:
                    build_err = f"{type(exc).__name__}: {exc}"

        # Collective 2/3: always issued on every rank (including cache-hit path).
        build_errs: List[Any] = [None] * self.world
        self.dist.all_gather_object(build_errs, build_err, group=self.group)
        b_err = next((e for e in build_errs if e is not None), None)
        if b_err is not None:
            raise RuntimeError(f"AMD EP8 code-object build failed on rank 0: {b_err}")

        resolve_err = None
        if not agreed:
            try:
                artifact = self._local_artifact(key)
                if artifact is None:
                    resolve_err = f"AMD EP8 artifact unavailable after build: {key}"
            except Exception as exc:
                resolve_err = f"{type(exc).__name__}: {exc}"
        sha3 = None if artifact is None else str(artifact.get("co_sha256", ""))

        # Collective 3/3: always issued on every rank, carrying post-build (error, sha).
        results: List[Any] = [None] * self.world
        self.dist.all_gather_object(results, (resolve_err, sha3), group=self.group)
        errs3 = [r[0] for r in results if r[0] is not None]
        if errs3:
            raise RuntimeError(f"AMD EP8 artifact resolution failed: {errs3[0]}")
        shas = [r[1] for r in results]
        if None in shas or len(set(shas)) != 1:
            raise RuntimeError(f"AMD EP8 ranks selected different code objects: {shas}")
        return artifact

    def invalidate_artifact_cache(self) -> int:
        """Drop resolved code objects; the exchanged generation forces all ranks to rebuild."""
        self._artifact_generation = getattr(self, "_artifact_generation", 0) + 1
        self._artifact_cache.clear()
        self._entry_cache.clear()
        self._collective_key = None
        return self._artifact_generation

    def _weights(self, l1_weights, l2_weights):
        import torch

        pairs = []
        for name, pair, shape in (
                ("l1_weights", l1_weights, (self.spec.experts // 8, 2 * self.spec.intermediate, self.spec.hidden)),
                ("l2_weights", l2_weights, (self.spec.experts // 8, self.spec.hidden, self.spec.intermediate))):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise TypeError(f"{name} must be an (FP8-FNUZ weight, FP32 scale) pair")
            weight, scale = pair
            if weight.dtype not in (torch.uint8, torch.float8_e4m3fnuz) or scale.dtype != torch.float32:
                raise TypeError(f"{name} requires FP8-FNUZ/uint8 weights and FP32 scales")
            if tuple(weight.shape) != shape or not weight.is_contiguous():
                raise ValueError(f"{name} weight must be contiguous with shape {shape}")
            expected_sf = (shape[0], shape[1] // 128, shape[2] // 128)
            if tuple(scale.shape) != expected_sf or not scale.is_contiguous():
                raise ValueError(f"{name} scale must be contiguous with shape {expected_sf}")
            if weight.device != self.buffer.device or scale.device != weight.device:
                raise ValueError(f"{name} must be on the buffer device")
            pairs.append((weight, scale))
        if not hasattr(self, "_weight_cache"):
            self._weight_cache = OrderedDict()
        if not hasattr(self, "_weight_refs"):
            self._weight_refs = {}
        if not hasattr(self, "_weight_generation"):
            self._weight_generation = 0
        if not hasattr(self, "trust_weight_generation"):
            self.trust_weight_generation = False
        key = tuple(self._tensor_generation(t) for pair in pairs for t in pair)
        cached = self._weight_cache.get(key)
        if cached is not None:
            self._weight_cache.move_to_end(key)
        else:
            cached = (
                self.bench.shuffle_weight_16x16(pairs[0][0].view(torch.uint8)).contiguous(),
                pairs[0][1].contiguous(),
                self.bench.shuffle_weight_16x16(pairs[1][0].view(torch.uint8)).contiguous(),
                pairs[1][1].contiguous(),
            )
            self._weight_cache[key] = cached
            self._weight_refs[key] = tuple(pairs)
            while len(self._weight_cache) > self._WEIGHT_CACHE_SLOTS:
                old, _ = self._weight_cache.popitem(last=False)
                self._weight_refs.pop(old, None)
        if key != self._weight_key:
            self._weight_key = key
            self._ctx_key = None
        self._ck_weights = cached
        return cached

    @staticmethod
    def _content_fingerprint(t) -> str:
        """Exact digest of an inference tensor's current bytes.

        Inference tensors carry no version counter, so an in-place ``copy_()``
        leaves id/data_ptr/shape/dtype/device unchanged and an identity-keyed
        cache would keep serving stale shuffled weights. Callers that bump
        ``invalidate_weight_cache()`` on every rebind can set
        ``trust_weight_generation = True`` to trade this read-back for the
        explicit counter.
        """
        import hashlib

        import torch

        raw = t.view(torch.uint8).reshape(-1)
        if raw.device.type != "cpu":
            raw = raw.to("cpu")
        return hashlib.blake2b(raw.numpy(), digest_size=16).hexdigest()

    def _tensor_generation(self, t):
        """Cache identity of one weight tensor, safe under ``torch.inference_mode()``."""
        base = (int(t.data_ptr()), tuple(t.shape), str(t.dtype), str(t.device))
        gen = getattr(self, "_weight_generation", 0)
        is_inf = getattr(t, "is_inference", None)
        if callable(is_inf) and is_inf():
            stamp = ("managed" if getattr(self, "trust_weight_generation", False)
                     else self._content_fingerprint(t))
            return (id(t), base, gen, stamp)
        return (base, int(t._version), gen)

    def invalidate_weight_cache(self) -> int:
        """Bump the weight generation after an in-place rebind / checkpoint reload."""
        self._weight_generation = getattr(self, "_weight_generation", 0) + 1
        if hasattr(self, "_weight_cache"):
            self._weight_cache.clear()
        if hasattr(self, "_weight_refs"):
            self._weight_refs.clear()
        self._weight_key = None
        self._ctx_key = None
        self._ck_weights = None
        return self._weight_generation

    @property
    def weight_generation(self) -> int:
        return getattr(self, "_weight_generation", 0)

    def _validate_io(self, y, selection):
        import torch

        if y.dtype != torch.bfloat16 or y.ndim != 2 or not y.is_contiguous():
            raise TypeError("gfx942 EP8 output must be contiguous BF16 [tokens, hidden]")
        tokens = int(y.size(0))
        # Empty local ranks (tokens == 0) are rejected uniformly via Collective 1 in
        # _resolve() rather than locally here, avoiding a 7-rank collective hang.
        if not (0 <= tokens <= self.buffer.num_max_tokens_per_rank) or int(y.size(1)) != self.buffer.hidden:
            raise ValueError("gfx942 EP8 output shape exceeds the buffer layout")
        if y.device != self.buffer.device:
            raise ValueError("gfx942 EP8 output must be on the buffer device")
        for name, tensor in (("x", self.buffer.x), ("x_sf", self.buffer.x_sf),
                             ("topk_idx", self.buffer.topk_idx), ("topk_weights", self.buffer.topk_weights)):
            if tensor is None or tensor.device != self.buffer.device:
                raise ValueError(f"invalid EP8 buffer tensor {name}")
        if selection is None:
            raise ValueError("AMD EP8 launch requires a runtime selection")
        return tokens

    def prepare(self, y, l1_weights, l2_weights, selection, artifact=None):
        import torch

        pre_err = None
        tokens: Optional[int] = None
        try:
            tokens = self._validate_io(y, selection)
        except Exception as exc:
            pre_err = f"{type(exc).__name__}: {exc}"
        resolved_here = artifact is None
        if resolved_here:
            artifact = self._resolve(selection, local_tokens=tokens, pre_err=pre_err)
        else:
            if self.world > 1:
                io_states: List[Any] = [None] * self.world
                self.dist.all_gather_object(io_states, (pre_err, tokens), group=self.group)
                io_errs = [s[0] for s in io_states if s[0] is not None]
                if io_errs:
                    raise RuntimeError(f"AMD EP8 pre-launch validation failed: {io_errs[0]}")
                empty = [i for i, s in enumerate(io_states) if s[1] is not None and int(s[1]) == 0]
                if empty:
                    raise RuntimeError(
                        f"AMD EP8 batch rejected on all ranks: empty local token ranks {empty}")
            elif pre_err is not None:
                raise RuntimeError(f"AMD EP8 pre-launch validation failed: {pre_err}")
            elif tokens == 0:
                raise RuntimeError("AMD EP8 batch rejected on all ranks: empty local token ranks [0]")
        assert tokens is not None
        ck_b, ck_b_scale, ck_w2, ck_w2_scale = self._weights(l1_weights, l2_weights)
        key = (tokens, int(y.data_ptr()), int(self.buffer.x.data_ptr()),
               int(self.buffer.x_sf.data_ptr()), int(self.buffer.topk_idx.data_ptr()),
               int(self.buffer.topk_weights.data_ptr()), self._weight_key)
        if key != self._ctx_key:
            self._ctx = self.bench.allocate_ep8_general(
                torch=torch, dist=self.dist, abi=self.abi, ep8_overlap_abi=self.ep8_overlap_abi,
                ipc_arena=self.arena, rank=self.rank, world=self.world,
                t_local=tokens, capacity=tokens, spec=self.spec, device=self.buffer.device,
                ck_b=ck_b, ck_b_scale=ck_b_scale, ck_w2=ck_w2, ck_w2_scale=ck_w2_scale,
                x_fp8=self.buffer.x, x_scale=self.buffer.x_sf,
                ids=self.buffer.topk_idx, weights=self.buffer.topk_weights,
                expert_map=self.expert_map, block_m=16, gemm_width=128, final_output=y)
            self._ctx_key = key
        # Gate the cross-rank code-object SHA check on the globally agreed
        # selection identity; _resolve() already verified identical SHAs in lockstep.
        sel_cfg = getattr(selection, "config", None)
        collective_key = (
            getattr(selection, "source", ""),
            getattr(selection, "variant", None),
            sel_cfg.cache_key() if hasattr(sel_cfg, "cache_key") else str(getattr(selection, "env", "")),
        )
        if not resolved_here and collective_key != self._collective_key:
            shas: List[Any] = [None] * self.world
            self.dist.all_gather_object(shas, artifact["co_sha256"], group=self.group)
            if len(set(shas)) != 1:
                raise RuntimeError(f"AMD EP8 ranks selected different code objects: {shas}")
            self._collective_key = collective_key
        self._entry = self._launcher_entry(artifact)
        if self._entry["co_sha256"] != artifact["co_sha256"]:
            raise RuntimeError("launcher code-object SHA differs from the selected artifact")
        self.pool.set_kernarg(self._entry, self._ctx["full_kernarg"])
        self._artifact = artifact
        self._selection = selection
        # The per-step sync-state reset must land only after *every* rank finished its
        # previous kernel, and it must be ordered on the device: a peer that is still
        # retiring can otherwise lose the return-row flag it is waiting on, which shows
        # up as device_error 210/211 at tiny S (measured: minimax S=16 and qwen38max
        # S=1024 across separate runs).  A host-side all-reduce is NOT enough -- with
        # RCCL over the Socket transport the collective's *enqueue* costs 0.6-0.9 ms and
        # an async_op wait does not order the following device work behind it, so the
        # zeros still raced (and the wait itself made S=16 3x slower: 997 us vs 320 us
        # pinned).  Removing this barrier therefore needs a kernel-level epoch (no
        # per-launch zeroing at all), not a cheaper host primitive; until then the
        # barrier + device synchronise pair is the contract.  WEAVE_AMD_PREPARE_BARRIER=0
        # keeps the experimental in-stream path for kernel work in progress.
        barrier_reset = os.environ.get("WEAVE_AMD_PREPARE_BARRIER", "1") not in ("", "0")
        if barrier_reset:
            self._ctx["zero_sync_only"](in_stream=False)
        else:
            if self._barrier_token is None:
                import torch
                self._barrier_token = torch.zeros((1,), dtype=torch.int32,
                                                  device=self.buffer.device)
            self.dist.all_reduce(self._barrier_token, op=self.dist.ReduceOp.SUM,
                                 group=self.group)
            self._ctx["zero_sync_only"](in_stream=True)
        return artifact

    def launch_prepared(self):
        import torch

        if self._ctx is None or self._entry is None or self._selection is None:
            raise RuntimeError("AMD EP8 launch_prepared requires prepare() on every rank")
        stream = int(torch.cuda.current_stream(self.buffer.device).cuda_stream)
        self.pool.launch(self._entry, stream)
        try:
            setattr(self._selection, "artifact_co", str(self._artifact["co"]))
            setattr(self._selection, "artifact_sha256", str(self._artifact["co_sha256"]))
        except AttributeError:
            pass
        self.last_artifact = dict(self._artifact)
        return self._ctx["final_output"]

    def launch(self, y, l1_weights, l2_weights, selection):
        self.prepare(y, l1_weights, l2_weights, selection)
        return self.launch_prepared()

    def device_error(self) -> int:
        return 0 if self._ctx is None else int(self._ctx["error"][0].item())

    def close(self):
        self._ctx = None
        self._ctx_key = None
        try:
            if self.arena is not None:
                self.arena.close()
        finally:
            self.arena = None
            pool = getattr(self, "pool", None)
            try:
                if pool is not None:
                    pool.close()
            finally:
                self.pool = None


def weave_mega_moe(y, l1_weights, l2_weights, buffer: Gfx942Ep8Buffer, selection, **kwargs):
    if kwargs.get("activation", "swiglu") != "swiglu":
        raise NotImplementedError("gfx942 EP8 implements swiglu only")
    if kwargs.get("activation_clamp") is not None:
        raise NotImplementedError("gfx942 EP8 does not implement activation_clamp")
    if kwargs.get("fast_math", True) is not True:
        raise NotImplementedError("gfx942 EP8 has only its native fast-math path")
    unsupported = set(kwargs) - {"activation", "activation_clamp", "fast_math"}
    if unsupported:
        raise ValueError(f"unsupported gfx942 EP8 arguments: {sorted(unsupported)}")
    return buffer.runtime.launch(y, l1_weights, l2_weights, selection)


def gfx942_fp8_mega_moe(y, l1_weights, l2_weights, sym_buffer: Gfx942Ep8Buffer, selection=None, **kwargs):
    return weave_mega_moe(y, l1_weights, l2_weights, sym_buffer, selection, **kwargs)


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
        self.buffer = Gfx942Ep8Buffer(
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
        return _bench_module()

    @property
    def runtime(self):
        return self.buffer.runtime

    def set_inputs(self, s_global: int, routing: str = "uniform", topk=None, weights=None):
        import torch
        import torch.distributed as dist
        from .workload import make_routing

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

    def launch(self, config=None, *, use_weave_entry: bool = False, site=None):
        from . import weave_mega_moe
        return weave_mega_moe(self.y, self.l1, self.l2, self.buffer, mma_type="fp8xfp8",
                              site=site, config=config)

    def reference_rows(self, rows):
        import torch.distributed as dist
        from actual_input_reference import compute as compute_reference
        if self.expected_full is None:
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
            key = tuple(sorted(normalize_ep8_env(env).items()))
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
        from . import costmodel as cm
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
        pass

    def _resolve_artifact(self, env: Dict[str, str]):
        key = tuple(sorted(env.items()))
        if key not in self._artifacts:
            prebuilt = getattr(self.wl.buffer, "prebuilt", {})
            self._artifacts[key] = prebuilt.get(key) or self.wl.runtime.registry.resolve_manual(
                self.wl.buffer.model_name, env)
        return self._artifacts[key]

    def _slot(self, env: Dict[str, str], iters: int) -> float:
        import torch
        from .config import WeaveConfig
        from .selector import Selection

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

        # Continuous-stream ABBA timing: pre-prepare each unique arm once outside the
        # timed loop, then keep all 8 GPUs continuously active inside each round using
        # in-stream RCCL barriers + zero_sync_only(in_stream=True) + light HBM priming
        # so MI308X DPM (auto) stays locked at peak clocks instead of stepping down
        # during host-side Gloo barrier gaps.
        from .config import WeaveConfig
        from .selector import Selection

        uniq_envs: List[Dict[str, str]] = []
        key_to_u: Dict[Tuple[Tuple[str, str], ...], int] = {}
        env_to_u: List[int] = []
        for env in envs:
            ne = normalize_ep8_env(env)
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

        # Warm up GPU clocks and launch arm 0 twice before Round 0 so slot 0 is hot.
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
                            # Async and device-only here: no host read in the timed loop.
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
                # The device round is complete.  Decode locally, then apply the same
                # slot median / slowest-rank rule as event timing outside the timed window.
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
