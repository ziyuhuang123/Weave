"""Collective resolution, preparation, synchronization, and launch helpers."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

from ._ep8_ipc_arena import _rebind_ep8_output


class _RuntimeExec:
    @staticmethod
    def _same_hwmodel_plan(previous, current) -> bool:
        # Periodic sampling creates a fresh Selection for age/step/prediction
        # changes. The resolved hardware plan still owns the very same frozen
        # config. Leave manual/environment and artifact-backed plans alone.
        from weave_moe.costmodel.selector import Selection
        from weave_moe.mega.config import WeaveConfig

        return (type(previous) is Selection and type(current) is Selection
                and current.source == previous.source == "hwmodel"
                and current.config is previous.config and type(current.config) is WeaveConfig
                and current.variant == previous.variant
                and current.profile_path == previous.profile_path)

    def _resolve(self, selection, local_tokens: Optional[int] = None,
                 local_error: Optional[str] = None, *,
                 uneven_layout: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
        """Resolve the launch artifact in lockstep across every rank.

        The normal completed path issues exactly three collectives on *every* rank.
        Early unified rejection ends at the first-round status exchange. ``local_error``
        carries a pre-collective local failure into that exchange so all ranks reject.
        """
        variant_name = str(getattr(selection, "variant", "") or "")
        local_err = local_error
        artifact = None
        key = None
        # Production steady state reuses an artifact published at the current generation.
        lockstep = getattr(self, "_lockstep_verify", False)
        published = getattr(self, "_published", None)
        if (uneven_layout is None and not lockstep and published is not None and local_err is None
                and not (local_tokens is not None and int(local_tokens) == 0)):
            try:
                skc = getattr(self, "_sel_key_cache", None)
                dc_params = getattr(type(selection), "__dataclass_params__", None)
                is_frozen_sel = bool(dc_params is not None and getattr(dc_params, "frozen", False))
                sid = id(selection)
                ent = skc.get(sid) if (is_frozen_sel and skc is not None) else None
                if ent is not None and ent[0] is selection and ent[1] == self._artifact_generation:
                    key = ent[2]
                else:
                    key = self._resolve_key(selection)
                    if is_frozen_sel and skc is not None:
                        if len(skc) >= 128:
                            skc.clear()
                        skc[sid] = (selection, self._artifact_generation, key)
                rec = published.get(key)
                if rec is not None and rec[0] == self._artifact_generation:
                    return rec[1]
            except Exception as exc:
                local_err = f"{type(exc).__name__}: {exc}"
        try:
            # Local key/profile failures must still join collective 1.
            if key is None:
                key = self._resolve_key(selection)
            artifact = self._local_artifact(key)
        except Exception as exc:
            if local_err is None:
                local_err = f"{type(exc).__name__}: {exc}"

        # Collective 1/3: validate resolved on-disk bytes before the first gather.
        states, sha = self._first_status_exchange(
            local_err, artifact, local_tokens,
            key=key if uneven_layout is None else (key, uneven_layout),
            generation=self._artifact_generation,
            validate_artifact=(artifact is not None))
        errs = [s[0] for s in states if s[0] is not None]
        if errs:
            raise RuntimeError(f"AMD EP8 artifact resolution failed: {errs[0]}")
        empty = [i for i, s in enumerate(states) if s[2]]
        if empty and uneven_layout is None:
            raise RuntimeError(
                f"AMD EP8 batch rejected on all ranks: empty local token ranks {empty}")
        if len({repr(s[3]) for s in states}) != 1:
            raise RuntimeError(f"AMD EP8 ranks resolved different artifact keys: {states}")
        if uneven_layout is not None:
            # All peers use one IPC stride, including ranks that send no rows.
            total, capacity = uneven_layout
            counts = [s[5] for s in states]
            if (total <= 0 or capacity <= 0
                    or any(n is None or not 0 <= n <= capacity for n in counts)
                    or sum(counts) != total):
                raise RuntimeError(
                    f"AMD EP8 inconsistent token counts {counts} for total={total}, capacity={capacity}")
        agreed = (artifact is not None
                  and len({s[4] for s in states}) == 1
                  and len({s[1] for s in states}) == 1
                  and sha is not None)

        build_err = None
        if not agreed:
            # Exchanged generations invalidate every rank's entries together.
            self._artifact_cache.clear()
            self._entry_cache.clear()
            if getattr(self, "_published", None) is not None:
                self._published.clear()
            if getattr(self, "_published_prebuilt", None) is not None:
                self._published_prebuilt.clear()
            if getattr(self, "_fast_entry_cache", None) is not None:
                self._fast_entry_cache.clear()
            if key[0] == "profile":
                build_err = ("AMD EP8 profile artifact is missing or inconsistent across ranks: "
                             f"{key[1]}::{key[2]}")
            elif self.rank == 0:
                try:
                    self.registry.ensure(key[1], dict(key[2]), name=variant_name)
                except Exception as exc:
                    build_err = f"{type(exc).__name__}: {exc}"

        # Collective 2/3: carry build status and order re-resolution after rank 0.
        build_errs: List[Any] = [None] * self.world
        self.dist.all_gather_object(build_errs, build_err, group=self.group)
        if build_errs[0] is not None:
            raise RuntimeError(f"AMD EP8 code-object build failed on rank 0: {build_errs[0]}")
        resolve_err = None
        if not agreed:
            try:
                artifact = self._local_artifact(key)
                if artifact is None:
                    resolve_err = f"AMD EP8 artifact unavailable after build: {key}"
            except Exception as exc:
                resolve_err = f"{type(exc).__name__}: {exc}"
        # Launcher failures also ride collective 3 instead of launching alone.
        entry_err = None
        if resolve_err is None and artifact is not None and getattr(self, "pool", None) is not None:
            try:
                self._launcher_entry(artifact)
            except Exception as exc:
                entry_err = f"launcher preparation failed: {type(exc).__name__}: {exc}"
        sha3 = None if artifact is None else str(artifact.get("co_sha256", ""))

        # Collective 3/3: require one error-free, identical code object everywhere.
        results: List[Any] = [None] * self.world
        self.dist.all_gather_object(results, (resolve_err, sha3, entry_err),
                                    group=self.group)
        errs3 = [r[0] for r in results if r[0] is not None]
        if errs3:
            raise RuntimeError(f"AMD EP8 artifact resolution failed: {errs3[0]}")
        entry_errs = [r[2] for r in results if len(r) > 2 and r[2] is not None]
        if entry_errs:
            raise RuntimeError(f"AMD EP8 launcher preparation failed: {entry_errs[0]}")
        shas = [r[1] for r in results]
        if None in shas or len(set(shas)) != 1:
            raise RuntimeError(f"AMD EP8 ranks selected different code objects: {shas}")
        if key is not None and artifact is not None and getattr(self, "_published", None) is not None:
            self._published[key] = (self._artifact_generation, artifact)
        return artifact

    def _validate_io(self, y, selection):
        import torch

        if y.dtype != torch.bfloat16 or y.ndim != 2 or not y.is_contiguous():
            raise TypeError("gfx942 EP8 output must be contiguous BF16 [tokens, hidden]")
        tokens = int(y.size(0))
        # Zero-row participants are legal only in an agreed uneven batch.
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

    def _run_zero_sync(self) -> None:
        """Reset per-step sync state using batch C++ hipMemsetAsync when available."""
        barrier_reset = os.environ.get("WEAVE_AMD_PREPARE_BARRIER", "1") not in ("", "0")
        entry = self._entry
        ctx = self._ctx
        zero_fn = None
        if (entry is not None and entry.get("zero_regions_fn") is not None
                and ctx.get("sync_ptrs") is not None
                and hasattr(self.pool, "zero_regions")):
            pool = self.pool
            zero_fn = lambda ptrs, sizes, cnt, sh: pool.zero_regions(entry, ptrs, sizes, cnt, sh)
        if barrier_reset:
            if zero_fn is not None:
                ctx["zero_sync_only"](in_stream=False, zero_fn=zero_fn)
            else:
                ctx["zero_sync_only"](in_stream=False)
        else:
            if self._barrier_token is None:
                import torch
                self._barrier_token = torch.zeros((1,), dtype=torch.int32,
                                                  device=self.buffer.device)
            self.dist.all_reduce(self._barrier_token, op=self.dist.ReduceOp.SUM,
                                 group=self.group)
            if zero_fn is not None:
                ctx["zero_sync_only"](in_stream=True, zero_fn=zero_fn)
            else:
                ctx["zero_sync_only"](in_stream=True)

    def prepare(self, y, l1_weights, l2_weights, selection, artifact=None, local_error=None,
                *, uneven_total=None):
        # Production steady state skips validation/resolution for unchanged frozen inputs.
        fs = getattr(self, "_fast_prepare_state", None)
        if (fs is not None and artifact is None and local_error is None
                and uneven_total is None and not getattr(self, "_lockstep_verify", False)
                and getattr(self, "_published", None) is not None):
            (f_sel, f_y_ptr, f_tokens, f_y_dtype, f_dev,
             f_l1w, f_l1w_ptr, f_l1w_ver, f_l1s, f_l1s_ptr, f_l1s_ver,
             f_l2w, f_l2w_ptr, f_l2w_ver, f_l2s, f_l2s_ptr, f_l2s_ver,
             f_buf_ptrs, f_wgen, f_agen) = fs
            buf = self.buffer
            if ((selection is f_sel or self._same_hwmodel_plan(f_sel, selection))
                    and self._weight_generation == f_wgen
                    and self._artifact_generation == f_agen
                    and isinstance(l1_weights, (tuple, list)) and len(l1_weights) == 2
                    and isinstance(l2_weights, (tuple, list)) and len(l2_weights) == 2
                    and l1_weights[0] is f_l1w and l1_weights[1] is f_l1s
                    and l2_weights[0] is f_l2w and l2_weights[1] is f_l2s
                    and int(y.data_ptr()) == f_y_ptr and y.ndim == 2
                    and int(y.size(0)) == f_tokens and int(y.size(1)) == buf.hidden
                    and y.dtype == f_y_dtype and y.device == f_dev and y.is_contiguous()
                    and buf.x is not None and buf.x_sf is not None
                    and buf.topk_idx is not None and buf.topk_weights is not None
                    and (int(buf.x.data_ptr()), int(buf.x_sf.data_ptr()),
                         int(buf.topk_idx.data_ptr()), int(buf.topk_weights.data_ptr())) == f_buf_ptrs
                    and int(f_l1w.data_ptr()) == f_l1w_ptr and int(f_l1s.data_ptr()) == f_l1s_ptr
                    and int(f_l2w.data_ptr()) == f_l2w_ptr and int(f_l2s.data_ptr()) == f_l2s_ptr
                    and (self.trust_weight_generation or (
                        not f_l1w.is_inference() and not f_l1s.is_inference()
                        and not f_l2w.is_inference() and not f_l2s.is_inference()
                        and int(f_l1w._version) == f_l1w_ver and int(f_l1s._version) == f_l1s_ver
                        and int(f_l2w._version) == f_l2w_ver and int(f_l2s._version) == f_l2s_ver))):
                self._selection = selection
                self._run_zero_sync()
                return self._artifact
        # The snapshot describes the live entry, context and kernarg together.
        # A prebuilt, uneven or lockstep call skips the guard above and can
        # replace those objects. Retire the snapshot before any full prepare.
        self._fast_prepare_state = None

        import torch

        # Rank-local validation failures ride the collective-1 status exchange.
        tokens = None
        checked_pairs = None
        try:
            tokens = self._validate_io(y, selection)
            checked_pairs = self._checked_weight_pairs(l1_weights, l2_weights)
        except Exception as exc:
            if local_error is None:
                local_error = f"{type(exc).__name__}: {exc}"
        # Explicit uneven launches always enter the collective with one arena stride.
        capacity = tokens
        uneven_layout = None
        if uneven_total is not None:
            capacity = min(self.buffer.num_max_tokens_per_rank, uneven_total)
            uneven_layout = (uneven_total, capacity)
            if artifact is not None:
                local_error = "Uneven AMD EP8 launches require a resolved selection"
        resolved_here = artifact is None
        if resolved_here:
            artifact = self._resolve(selection, local_tokens=tokens,
                                     local_error=local_error, uneven_layout=uneven_layout)
        else:
            # Reuse verified caller artifacts in production; cold/debug paths gather.
            lockstep = uneven_layout is not None or getattr(self, "_lockstep_verify", False)
            pub_pre = getattr(self, "_published_prebuilt", None)
            pre_key = (
                (str(artifact.get("co", "")), str(artifact.get("co_sha256", "")))
                if isinstance(artifact, dict) else None
            )
            pre_hit = (
                not lockstep and pub_pre is not None and local_error is None
                and not (tokens is not None and int(tokens) == 0)
                and pre_key is not None and pre_key in pub_pre
                and pub_pre[pre_key][0] == self._artifact_generation
            )
            if not pre_hit:
                status, _sha = self._first_status_exchange(
                    local_error, artifact, tokens, validate_artifact=True)
                bad = [f"rank{r}: {s[0]}" for r, s in enumerate(status) if s[0] is not None]
                if bad:
                    raise RuntimeError("AMD EP8 launch rejected on all ranks: " + "; ".join(bad))
                empty = [i for i, s in enumerate(status) if s[2]]
                if empty:
                    raise RuntimeError(
                        f"AMD EP8 batch rejected on all ranks: empty local token ranks {empty}")
                if (len({repr(s[3]) for s in status}) != 1
                        or len({s[4] for s in status}) != 1):
                    raise RuntimeError(
                        "AMD EP8 ranks disagree on artifact resolution mode: " + str(status))
                shas = [s[1] for s in status]
                if None in shas or len(set(shas)) != 1:
                    raise RuntimeError(f"AMD EP8 ranks selected different code objects: {shas}")
                if pub_pre is not None and pre_key is not None:
                    pub_pre[pre_key] = (self._artifact_generation, artifact)
        if checked_pairs is not None:
            self._checked_pairs_hint = (l1_weights, l2_weights, checked_pairs)
        try:
            ck_b, ck_b_scale, ck_w2, ck_w2_scale = self._weights(l1_weights, l2_weights)
        finally:
            self._checked_pairs_hint = None
        key = (tokens, capacity, int(y.data_ptr()), int(self.buffer.x.data_ptr()),
               int(self.buffer.x_sf.data_ptr()), int(self.buffer.topk_idx.data_ptr()),
               int(self.buffer.topk_weights.data_ptr()), self._weight_key)
        if key != self._ctx_key:
            previous_key = self._ctx_key
            rebound = (
                tokens is not None and tokens > 0
                and previous_key is not None and self._ctx is not None
                and key[:2] == previous_key[:2]
                and key[3:] == previous_key[3:]
                and _rebind_ep8_output(self._ctx, y, self.ep8_overlap_abi)
            )
            if not rebound:
                self._ctx = self.bench.allocate_ep8_general(
                    torch=torch, dist=self.dist, abi=self.abi,
                    ep8_overlap_abi=self.ep8_overlap_abi,
                    ipc_arena=self.arena, rank=self.rank, world=self.world,
                    t_local=tokens, capacity=capacity, spec=self.spec,
                    device=self.buffer.device,
                    ck_b=ck_b, ck_b_scale=ck_b_scale,
                    ck_w2=ck_w2, ck_w2_scale=ck_w2_scale,
                    x_fp8=self.buffer.x, x_scale=self.buffer.x_sf,
                    ids=self.buffer.topk_idx, weights=self.buffer.topk_weights,
                    expert_map=self.expert_map, block_m=16, gemm_width=128,
                    final_output=y)
            self._ctx_key = key
            self._last_kernarg_state = None
        # Selection identity is globally agreed, never based on local tensor pointers.
        sel_cfg = getattr(selection, "config", None)
        collective_key = (
            getattr(selection, "source", ""),
            getattr(selection, "variant", None),
            sel_cfg.cache_key() if hasattr(sel_cfg, "cache_key") else str(getattr(selection, "env", "")),
        )
        self._collective_key = collective_key
        self._entry = self._launcher_entry(artifact)
        if self._entry["co_sha256"] != artifact["co_sha256"]:
            raise RuntimeError("launcher code-object SHA differs from the selected artifact")
        kernarg = self._ctx["full_kernarg"]
        # Strong references prevent id reuse; invalidate on every context/entry change.
        prev = getattr(self, "_last_kernarg_state", None)
        if not (prev is not None and prev[0] is self._entry
                and prev[1] == self._entry["co_sha256"]
                and prev[2] is kernarg and prev[3] == self._ctx_key):
            self.pool.set_kernarg(self._entry, kernarg)
            self._last_kernarg_state = (
                self._entry, self._entry["co_sha256"], kernarg, self._ctx_key
            )
        self._artifact = artifact
        self._selection = selection
        # Snapshot only uniform, non-empty, safely versioned steady-state inputs.
        if (resolved_here and local_error is None and uneven_layout is None
                and tokens is not None and int(tokens) > 0
                and not getattr(self, "_lockstep_verify", False)
                and getattr(self, "_published", None) is not None):
            dc_params = getattr(type(selection), "__dataclass_params__", None)
            if dc_params is not None and getattr(dc_params, "frozen", False):
                w1, s1 = l1_weights
                w2, s2 = l2_weights
                if self.trust_weight_generation or not (
                        w1.is_inference() or s1.is_inference()
                        or w2.is_inference() or s2.is_inference()):
                    self._fast_prepare_state = (
                        selection, int(y.data_ptr()), int(tokens), y.dtype, self.buffer.device,
                        w1, int(w1.data_ptr()), -1 if w1.is_inference() else int(w1._version),
                        s1, int(s1.data_ptr()), -1 if s1.is_inference() else int(s1._version),
                        w2, int(w2.data_ptr()), -1 if w2.is_inference() else int(w2._version),
                        s2, int(s2.data_ptr()), -1 if s2.is_inference() else int(s2._version),
                        (int(self.buffer.x.data_ptr()), int(self.buffer.x_sf.data_ptr()),
                         int(self.buffer.topk_idx.data_ptr()), int(self.buffer.topk_weights.data_ptr())),
                        self._weight_generation, self._artifact_generation,
                    )
        # Reset only after every rank finishes its previous kernel. The barrier and
        # device synchronization order this reset ahead of the next launch.
        self._run_zero_sync()
        return artifact

    def launch(self, y, l1_weights, l2_weights, selection, artifact=None, local_error=None,
               *, uneven_total=None):
        self.prepare(y, l1_weights, l2_weights, selection, artifact=artifact,
                     local_error=local_error, uneven_total=uneven_total)
        return self.launch_prepared()

    def device_error(self) -> int:
        return 0 if self._ctx is None else int(self._ctx["error"][0].item())
