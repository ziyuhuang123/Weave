"""JIT precompile orchestration and public WEAVE_* knob schema/default helpers."""
from __future__ import annotations

import sys
import threading
from typing import Any, Optional

from ...costmodel.model import (
    HwProfile as WeaveHwProfile,
    OpProfile as WeaveOpProfile,
    Variant as WeaveCostModelVariant,
    Prediction as WeaveCostModelPrediction,
    load_hw_profile as load_weave_hw_profile,
    load_op_profile as load_weave_op_profile,
    select as weave_select_costmodel,
    select_features as weave_select_costmodel_features,
)
from ...mega.config import COMPILED_DEFAULT_CONFIG
from ...mega.knobs import (
    KNOBS as WEAVE_KNOBS,
    REQUIRED as WEAVE_KNOB_REQUIRED,
    CATEGORIES as WEAVE_KNOB_CATEGORIES,
    RETIRED_INTERNAL as WEAVE_KNOB_RETIRED_INTERNAL,
    LEGACY_ALIASES as WEAVE_KNOB_LEGACY_ALIASES,
    by_name as weave_knob_by_name,
    as_dicts as weave_knob_dicts,
)

_nv = sys.modules[__package__]

_PRECOMPILE_ENV_LOCK = threading.Lock()
# Startup precompile runs on worker threads.  Its state must be thread-scoped so a
# concurrent real forward keeps launching kernels and recording its own selections.
_PRECOMPILE_TLS = threading.local()


def _precompile_active() -> bool:
    return bool(getattr(_nv._PRECOMPILE_TLS, "active", False))


def selectable_variant_configs(sym_buffer: Any, mma_type: str) -> dict:
    """Enumerate the selectable variant configs for a buffer (no collectives).

    Goes through ``selector._plan`` rather than ``_load_profile`` alone: with no per-model
    calibration the runtime selects from the hardware-model candidate set, so a profile-only
    enumeration would return {} and precompile nothing on a fresh machine.

    Returns {} when no usable plan exists (compiled defaults only). Used by
    startup precompile; lives here to keep selector.py within its size budget.
    """
    sel = _nv.get_runtime_selector()
    try:
        _source, _detail, loaded = sel._plan(sym_buffer, mma_type)
    except Exception:
        return {}
    return dict(loaded.variant_configs) if loaded is not None else {}


def precompile_mega_moe_variants(sym_buffer: Any,
                                 l1_weights: Any,
                                 l2_weights: Any = None,
                                 *,
                                 mma_type: Optional[str] = None,
                                 precision_mode: Optional[str] = None,
                                 activation: str = 'swiglu',
                                 activation_clamp: Optional[float] = None,
                                 max_workers: int = 8) -> int:
    """JIT-build every selectable (variant, token-bucket) kernel without launching.

    Covers ``SymmBuffer`` (SM10x, both v1 and the ``v2`` inference base) and
    ``SM90SymmBuffer``; gfx942 prebuilds its ROCm ``.co`` artifacts through
    ``AMDCoRegistry``; ``SymmBufferV2`` warns once and returns 0. Compile-only is
    requested per worker thread (``_C.set_thread_compile_only``), never through a
    process-global env var, so a concurrent real forward never sees the build branch.
    Returns the number of (config, token) builds issued.
    """
    import concurrent.futures

    from ...ops import BaseSymmBuffer

    outer_buf = sym_buffer if isinstance(sym_buffer, BaseSymmBuffer) else None
    if outer_buf is not None:
        sym_buffer = outer_buf._inner
    if isinstance(sym_buffer, _nv.Gfx942Ep8Buffer):
        # gfx942 has no JIT: its kernels are ROCm .co artifacts.  Prebuild them through
        # AMDCoRegistry instead of reporting "nothing to do", so the first launch does not
        # pay a hipcc/clang build.  Local builds only -- no collective is entered here.
        from ..amd.amd_co import normalize_ep8_env

        registry = sym_buffer.registry
        registry.ensure_runtime_libs()
        built = 0
        for name, cfg in _nv.selectable_variant_configs(sym_buffer, "fp8xfp8").items():
            env = cfg.to_env_dict()
            key = tuple(sorted(normalize_ep8_env(env).items()))
            if sym_buffer.prebuilt.get(key) is None:
                sym_buffer.prebuilt[key] = registry.ensure(sym_buffer.model_name, env, name=name)
            built += 1
        return built
    if isinstance(sym_buffer, _nv.SymmBufferV2):
        # deep_jit does offer compile_without_load, and weave's own hosts call it under
        # WEAVE_JIT_COMPILE_ONLY (csrc/jit/compiler.hpp, csrc/apis/sm100_fp8_fp4_mega_moe.cpp,
        # sm100_fp4_fp4_mega_moe.hpp, sm100_bf16_mega_moe.hpp). The v2_sgl host is a
        # verbatim upstream snapshot that only calls jit->compile() from inside its
        # launch path, and must not be edited, so there is no compile-only entry to reach.
        _nv._selector._warn_once(
            "precompile_mega_moe_variants: the verbatim-upstream v2_sgl MegaMoE base "
            "(SymmBufferV2) exposes no compile-only entry, so its kernels are JIT-compiled "
            "on first launch instead of at startup. Warm up with real inputs before serving "
            "traffic. On SM10x fp8xfp4 the default WEAVE_KERNEL_BASE=v2 inference base does "
            "precompile; fp4xfp4 defaults to v1, so only an explicit WEAVE_KERNEL_BASE=v2 "
            "(v2_sgl) opt-in is affected.")
        return 0
    if not isinstance(sym_buffer, (_nv.SymmBuffer, _nv.SM90SymmBuffer)):
        return 0

    mode = _nv._precision.resolve_weave_precision(
        mma_type, precision_mode,
        buffer_precision=_nv._buffer_precision(sym_buffer),
        arch=_nv._precision.current_gpu_arch())
    if str(activation).strip().lower() in ("silu", "swiglu"):
        activation = "swiglu"

    configs = list(_nv.selectable_variant_configs(sym_buffer, mode).values())
    configs.append(COMPILED_DEFAULT_CONFIG)
    seen = set()
    unique = []
    for cfg in configs:
        key = cfg.cache_key()
        if key not in seen:
            seen.add(key)
            unique.append(cfg)

    ep = int(sym_buffer.group.size())
    E, K = int(sym_buffer.num_experts), int(sym_buffer.num_topk)
    cap = int(sym_buffer.num_max_tokens_per_rank)
    scale = ep * K / max(1, E)
    reps = {1, min(cap, 1024)}
    for edge in (8.5, 16.5, 32.5, 64.5, 96.5):
        nt = int(edge / scale)
        for cand in (nt, nt + 1):
            if 1 <= cand <= cap:
                reps.add(cand)
    reps = sorted(reps)

    H = int(sym_buffer.hidden)
    torch = _nv.torch
    dev = sym_buffer.buffer.device if hasattr(sym_buffer, "buffer") else sym_buffer.device
    ys = {nt: torch.empty((nt, H), dtype=torch.bfloat16, device=dev) for nt in reps}

    # 12 token buckets cover every wave-quantization regime the selector can choose;
    # each (config, bucket) pair is one JIT build and none of them touches a collective.
    # Put token buckets outer and unique configs inner so the first ThreadPoolExecutor
    # wave builds max_workers distinct configs in parallel instead of stalling
    # len(reps)-1 threads on the same per-hash compile lock for each config.
    pairs = [(cfg, nt) for nt in reps for cfg in unique]

    if isinstance(sym_buffer, _nv.SM90SymmBuffer):
        # H20 has an explicit compile-only entry point.  Use it instead of routing through
        # weave_mega_moe: the real SM90 kernel is a collective, and launching it from a
        # threadpool would deadlock or corrupt the symmetric buffer.  No env var is needed.
        # Must match the real launch default (sm90_mega.hpp: value_or(+inf)); a 0.0
        # default precompiled a different kernel identity than the forward pass uses.
        clamp = float("inf") if activation_clamp is None else float(activation_clamp)
        hidden, inter = int(sym_buffer.hidden), int(sym_buffer.intermediate_hidden)
        cap_aligned = int(sym_buffer.num_max_tokens_per_rank)

        def build_sm90(pair):
            cfg, nt = pair
            _nv._C.fp8_mega_moe_compile_only(
                ep, E, cap_aligned, K, hidden, inter, nt, clamp, True,
                cfg.to_cpp_config(), nt * ep)

        with concurrent.futures.ThreadPoolExecutor(
                max_workers=max_workers,
                initializer=torch.cuda.set_device, initargs=(dev,)) as pool:
            list(pool.map(build_sm90, pairs))
        return len(pairs)

    def build_one(pair):
        cfg, nt = pair
        kwargs = {"activation": activation}
        if activation_clamp is not None:
            kwargs["activation_clamp"] = activation_clamp
        # Thread-scoped on both sides: the C++ guard keeps a concurrent real forward
        # out of the build-only branch, and the Python flag keeps this precompile from
        # publishing last_selection / site snapshots over the forward's state.
        set_compile_only = getattr(_nv._C, "set_thread_compile_only", None)
        if not callable(set_compile_only):
            # Fail closed: without the thread-scoped C++ guard the dispatch below would
            # silently fall through to a LIVE collective launch from the precompile
            # threadpool, deadlocking or corrupting the symmetric buffer.
            raise RuntimeError(
                "SM100 precompile requires the _C.set_thread_compile_only binding; "
                "refusing to fall through to a live launch (fail closed)")
        # BOTH the setter and the getter are required: restoring the previous C++
        # thread-local state needs an authoritative read, and guessing False could
        # leave a worker's pre-existing compile-only guard cleared.  Missing getter
        # fails closed before any compile call.
        read_state = getattr(_nv._C, "get_thread_compile_only", None)
        if not callable(read_state):
            raise RuntimeError(
                "SM100 precompile requires the _C.get_thread_compile_only binding "
                "to restore thread-local compile-only state; refusing to compile "
                "(fail closed)")
        prev_cpp = bool(read_state())
        prev_py = bool(getattr(_nv._PRECOMPILE_TLS, "active", False))
        try:
            set_compile_only(True)
            _nv._PRECOMPILE_TLS.active = True
            _nv.weave_mega_moe(
                ys[nt], l1_weights, l2_weights, sym_buffer,
                mma_type=mode, config=cfg, num_global_tokens=nt * ep, tokens_uniform=True, **kwargs)
        finally:
            # Nested finally restores Python and C++ TLS independently: an exception
            # while restoring one must still restore the other, and an exception
            # mid-build must not leak either guard.
            try:
                _nv._PRECOMPILE_TLS.active = prev_py
            finally:
                set_compile_only(prev_cpp)

    with concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers,
            initializer=torch.cuda.set_device, initargs=(dev,)) as pool:
        list(pool.map(build_one, pairs))
    return len(pairs)


def get_weave_knob_schema():
    """Return the public knob schema (name, category, values, mechanism) of the 14 public knobs."""
    torch = _nv.torch
    if torch is not None and getattr(getattr(torch, 'version', None), 'hip', None):
        return weave_knob_dicts()
    try:
        return _nv._C.weave_knobs.schema()
    except AttributeError:
        return weave_knob_dicts()


def get_weave_knob_names():
    """Return the public knob names in schema order."""
    return [entry["name"] for entry in get_weave_knob_schema()]


def get_weave_knob_defaults(mma_type: Optional[str] = "fp8xfp4"):
    """Return the compiled defaults for one backend/precision selection.

    Any WEAVE_PRECISION_MODE spelling is accepted; ``None`` / ``'auto'`` follow the
    environment, and ``'mi308x'`` selects the MI308X defaults.
    """
    torch = _nv.torch
    if torch is not None and getattr(getattr(torch, 'version', None), 'hip', None):
        return {k.name: k.default for k in WEAVE_KNOBS}
    try:
        return dict(_nv._C.weave_knobs.defaults(_nv._precision.knob_defaults_key(mma_type)))
    except AttributeError:
        return {k.name: k.default for k in WEAVE_KNOBS}
