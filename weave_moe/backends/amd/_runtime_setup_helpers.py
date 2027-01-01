"""Initialization, code-object, weight-cache, and lifecycle helpers for AMDEP8Runtime."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from .runtime import Gfx942Ep8Buffer


def _runtime():
    from . import runtime
    return runtime


class _RuntimeSetup:
    _WEIGHT_CACHE_SLOTS = 8

    def __init__(self, buffer: Gfx942Ep8Buffer):
        import torch
        import torch.distributed as dist

        facade = _runtime()
        self.buffer = buffer
        self.group = buffer.group
        self.rank = self.group.rank()
        self.world = self.group.size()
        self.spec = buffer.spec
        self.bench = facade._bench_module()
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
        for path in (str(facade._EP8), str(facade._EP8 / "support")):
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
        work = Path(os.environ.get("WEAVE_AMD_RUNTIME_DIR")
                    or (facade.cache_root() / "weave_amd_runtime" / str(os.getpid())))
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
        self._weight_cache: "OrderedDict[Any, Any]" = OrderedDict()
        self._weight_refs: Dict[Any, Any] = {}
        self._weight_generation = 0
        self.trust_weight_generation = False
        self._last_kernarg_state = None
        self._fast_prepare_state = None
        self._collective_key = None
        self._artifact_cache = {}
        self._artifact_generation = 0
        self._entry_cache = {}
        self._published: Dict[Tuple[Any, ...], Tuple[int, Dict[str, Any]]] = {}
        self._published_prebuilt: Dict[Tuple[str, str], Tuple[int, Dict[str, Any]]] = {}
        self._fast_entry_cache: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        self._sel_key_cache: Dict[int, Tuple[Any, int, Any]] = {}
        self._last_artifact_src: Optional[Dict[str, Any]] = None
        from ...mega.agreement import lockstep_verify_enabled
        self._lockstep_verify = lockstep_verify_enabled()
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
        """Refresh both the artifact probe and its target when a profile changes."""
        key = (profile_path, variant)
        try:
            stat = Path(profile_path).stat()
        except OSError:
            self._profile_probe_cache.pop(key, None)
            self._artifact_cache.pop(("profile", *key), None)
            return False
        stamp = (stat.st_mtime_ns, stat.st_size, stat.st_dev, stat.st_ino)
        cached = self._profile_probe_cache.get(key)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        # A new profile can point at B while A is still on disk with the
        # same SHA and stat. Rechecking only the previous .co would accept A.
        self._artifact_cache.pop(("profile", *key), None)
        has = self._profile_has_variant_artifact(profile_path, variant)
        self._profile_probe_cache[key] = (stamp, has)
        return has

    def _launcher_entry(self, artifact: Dict[str, Any]) -> Dict[str, Any]:
        """Reuse published handles in production; stat code objects in lockstep mode."""
        co = str(artifact["co"])
        sym = artifact["symbol"]
        sha = str(artifact.get("co_sha256", ""))
        fast_key = (co, sym, sha)
        if not getattr(self, "_lockstep_verify", False):
            fast = getattr(self, "_fast_entry_cache", None)
            if fast is not None and fast_key in fast:
                return fast[fast_key]
        stat = Path(co).stat()
        key = (co, sym, sha, stat.st_mtime_ns, stat.st_size)
        cached = self._entry_cache.get(key)
        if cached is not None:
            if not getattr(self, "_lockstep_verify", False):
                fast = getattr(self, "_fast_entry_cache", None)
                if fast is not None:
                    fast[fast_key] = cached
            return cached
        entry = self.pool.get(Path(co), artifact["symbol"])
        self._entry_cache[key] = entry
        if not getattr(self, "_lockstep_verify", False):
            fast = getattr(self, "_fast_entry_cache", None)
            if fast is not None:
                fast[fast_key] = entry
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
            env = _runtime().normalize_ep8_env(raw_env) if raw_env else {}
            return ("manual", self.buffer.model_name, tuple(sorted(env.items())))
        raw_env = (selection.config.to_env_dict() if hasattr(selection, "config")
                   else getattr(selection, "env", {}))
        env = _runtime().normalize_ep8_env(raw_env) if raw_env else (
            _runtime().normalize_ep8_env(os.environ) if selection.source == "manual" else {})
        return ("manual", self.buffer.model_name, tuple(sorted(env.items())))

    def _check_artifact(self, artifact: Dict[str, Any]) -> None:
        if artifact.get("abi") != "ep8-800B-v1" or artifact.get("symbol") != self.bench.DEFAULT_SYMBOL:
            raise RuntimeError(f"incompatible AMD EP8 artifact: {artifact.get('co')}")

    def _local_artifact(self, key: Tuple[Any, ...]) -> Optional[Dict[str, Any]]:
        """Rank-local resolution only: never issues a collective, never builds."""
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

    def _artifact_status(self, artifact: Any):
        """Validate a caller artifact without unsafe indexing before the gather."""
        try:
            if not isinstance(artifact, dict):
                raise TypeError(f"artifact must be a dict, got {type(artifact).__name__}")
            co = artifact["co"]
            sha = artifact["co_sha256"]
            if not isinstance(co, str) or not co.strip():
                raise ValueError("artifact 'co' must be a non-empty path string")
            if not isinstance(sha, str) or not sha.strip():
                raise ValueError("artifact 'co_sha256' must be a non-empty string")
            self._check_artifact(artifact)
            co_path = Path(co)
            if not co_path.is_file():
                raise FileNotFoundError(f"artifact code object not found: {co}")
            digest = hashlib.sha256()
            with co_path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(chunk)
            actual = digest.hexdigest()
            if actual != sha:
                raise ValueError(
                    f"artifact code object SHA256 mismatch at {co}: "
                    f"declared={sha}, actual={actual}")
            return actual, None
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"

    def _first_status_exchange(self, local_error: Optional[str], artifact: Any,
                               local_tokens: Optional[int], *,
                               key: Any = None, generation: Any = None,
                               validate_artifact: bool = False):
        """Exchange local errors, code-object SHA, and empty-rank state uniformly."""
        sha = None
        if artifact is not None:
            if validate_artifact:
                sha, art_err = self._artifact_status(artifact)
                if art_err is not None and local_error is None:
                    local_error = art_err
            else:
                try:
                    raw = artifact.get("co_sha256", "") if isinstance(artifact, dict) else ""
                    sha = str(raw) if raw else None
                except Exception:
                    sha = None
        zero = local_tokens is not None and int(local_tokens) == 0
        states: List[Any] = [None] * self.world
        self.dist.all_gather_object(
            states, (local_error, sha, zero, key, generation, local_tokens),
            group=self.group)
        return states, sha

    def _checked_weight_pairs(self, l1_weights, l2_weights):
        """Validate weight/scale pairs without shuffling (safe to run pre-collective)."""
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
        return pairs

    def _weights(self, l1_weights, l2_weights):
        import torch

        hint = getattr(self, "_checked_pairs_hint", None)
        self._checked_pairs_hint = None
        pairs = (
            hint[2]
            if (hint is not None and hint[0] is l1_weights and hint[1] is l2_weights)
            else self._checked_weight_pairs(l1_weights, l2_weights)
        )
        key = tuple(self._tensor_generation(t) for pair in pairs for t in pair)
        cached = self._weight_cache.get(key)
        if cached is not None:
            if len(self._weight_cache) > 1:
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
        """Digest current inference-tensor bytes, which have no version counter."""
        import hashlib

        import torch

        raw = t.view(torch.uint8).reshape(-1)
        if raw.device.type != "cpu":
            raw = raw.to("cpu")
        return hashlib.blake2b(raw.numpy(), digest_size=16).hexdigest()

    def _tensor_generation(self, t):
        """Build a cache identity from tensor metadata, version, and generation."""
        base = (int(t.data_ptr()), t.shape, t.dtype, t.device)
        if t.is_inference():
            stamp = ("managed" if self.trust_weight_generation
                     else self._content_fingerprint(t))
            return (id(t), base, self._weight_generation, stamp)
        return (base, int(t._version), self._weight_generation)

    def invalidate_weight_cache(self) -> int:
        """Bump the weight generation after an in-place rebind or checkpoint reload."""
        self._weight_generation += 1
        self._weight_cache.clear()
        self._weight_refs.clear()
        self._weight_key = None
        self._ctx_key = None
        self._ck_weights = None
        self._fast_prepare_state = None
        return self._weight_generation

    @property
    def weight_generation(self) -> int:
        return self._weight_generation

    def invalidate_artifact_cache(self) -> int:
        """Call on every rank after replacing production profiles or code objects."""
        self._artifact_generation += 1
        self._artifact_cache.clear()
        if getattr(self, "_profile_probe_cache", None) is not None:
            self._profile_probe_cache.clear()
        if getattr(self, "_profile_path_cache", None) is not None:
            self._profile_path_cache.clear()
        self._entry_cache.clear()
        if getattr(self, "_published", None) is not None:
            self._published.clear()
        if getattr(self, "_published_prebuilt", None) is not None:
            self._published_prebuilt.clear()
        if getattr(self, "_fast_entry_cache", None) is not None:
            self._fast_entry_cache.clear()
        if getattr(self, "_sel_key_cache", None) is not None:
            self._sel_key_cache.clear()
        self._last_kernarg_state = None
        self._fast_prepare_state = None
        self._collective_key = None
        return self._artifact_generation

    def launch_prepared(self):
        import torch

        if self._ctx is None or self._entry is None or self._selection is None:
            raise RuntimeError("AMD EP8 launch_prepared requires prepare() on every rank")
        stream = int(torch.cuda.current_stream(self.buffer.device).cuda_stream)
        self.pool.launch(self._entry, stream)
        dc_params = getattr(type(self._selection), "__dataclass_params__", None)
        if not (dc_params is not None and getattr(dc_params, "frozen", False)):
            try:
                setattr(self._selection, "artifact_co", str(self._artifact["co"]))
                setattr(self._selection, "artifact_sha256", str(self._artifact["co_sha256"]))
            except AttributeError:
                pass
        if getattr(self, "_last_artifact_src", None) is not self._artifact:
            self.last_artifact = dict(self._artifact)
            self._last_artifact_src = self._artifact
        return self._ctx["final_output"]

    def close(self):
        """Idempotent: releasing twice (or after a failed prepare) must not raise."""
        self._ctx = None
        self._ctx_key = None
        self._entry = None
        self._artifact = None
        self._selection = None
        self._weight_key = None
        self._ck_weights = None
        self._weight_cache.clear()
        self._weight_refs.clear()
        self._artifact_cache.clear()
        self._entry_cache.clear()
        if getattr(self, "_published", None) is not None:
            self._published.clear()
        if getattr(self, "_published_prebuilt", None) is not None:
            self._published_prebuilt.clear()
        if getattr(self, "_fast_entry_cache", None) is not None:
            self._fast_entry_cache.clear()
        self._last_kernarg_state = None
        self._fast_prepare_state = None
        self._last_artifact_src = None
        self._collective_key = None
        # Always attempt both cleanup operations, including after an arena failure.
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
