"""Pure-Python host-runnable regression contracts for GOAL_CORRECTNESS fixes.

Runs without torch/numpy so every fix can be verified locally on the host in
addition to the B300 EP4 GPU tests.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest

REPO = Path(__file__).resolve().parents[1]


def _read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


class _FakeTensor:
    def __init__(self, shape=(64,), *, is_cuda=True, events=None):
        self._shape = tuple(shape)
        self.is_cuda = is_cuda
        self._events = events if events is not None else []
        self._ptr = id(self)
        self.nbytes = 1
        for d in self._shape:
            self.nbytes *= max(1, d)

    def dim(self):
        return len(self._shape)

    def size(self, dim):
        return self._shape[dim]

    def numel(self):
        n = 1
        for d in self._shape:
            n *= d
        return n

    def data_ptr(self):
        return self._ptr

    def zero_(self):
        self._events.append("zero_")
        return self


def _load_mega_with_fakes(monkeypatch, *, events=None, ring_tokens=3840, sf_ring_tokens=3840):
    events = events if events is not None else []
    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.int8 = "int8"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.empty = lambda nbytes, dtype=None, device=None: _FakeTensor(
        (nbytes,), is_cuda=(device == "cuda"), events=events
    )
    fake_cuda = types.SimpleNamespace(
        synchronize=lambda: events.append("synchronize"),
        empty_cache=lambda: events.append("empty_cache"),
        is_available=lambda: False,
        get_device_capability=lambda dev=None: (10, 3),
    )
    fake_torch.cuda = fake_cuda
    fake_dist = types.ModuleType("torch.distributed")
    fake_dist.ProcessGroup = object
    fake_symm = types.ModuleType("torch.distributed._symmetric_memory")
    fake_symm.empty = lambda nbytes, dtype=None, device=None: _FakeTensor(
        (nbytes,), is_cuda=(device == "cuda"), events=events
    )
    fake_symm.rendezvous = lambda buf, group=None: types.SimpleNamespace(
        buffer_ptrs=[buf.data_ptr()] * group.size()
    )
    fake_torch.distributed = fake_dist
    fake_dist._symmetric_memory = fake_symm

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_dist)
    monkeypatch.setitem(sys.modules, "torch.distributed._symmetric_memory", fake_symm)

    pkg = types.ModuleType("_dg_corr_test")
    pkg.__path__ = []

    def _slicer(raw):
        views = [
            _FakeTensor((1920, 512), is_cuda=raw.is_cuda, events=events),  # x
            _FakeTensor((1920, 4), is_cuda=raw.is_cuda, events=events),    # x_sf
            _FakeTensor((1920, 2), is_cuda=raw.is_cuda, events=events),    # topk_idx
            _FakeTensor((1920, 2), is_cuda=raw.is_cuda, events=events),    # topk_weights
            _FakeTensor((1920, 512), is_cuda=raw.is_cuda, events=events),  # shared_l1_acts
            _FakeTensor((), is_cuda=raw.is_cuda, events=events),           # shared_l1_acts_sf
            _FakeTensor((), is_cuda=raw.is_cuda, events=events),           # shared_l2_acts
            _FakeTensor((), is_cuda=raw.is_cuda, events=events),           # shared_l2_acts_sf
            _FakeTensor((ring_tokens, 512), is_cuda=raw.is_cuda, events=events),     # l1_acts
            _FakeTensor((sf_ring_tokens, 4), is_cuda=raw.is_cuda, events=events),    # l1_acts_sf
            _FakeTensor((ring_tokens, 256), is_cuda=raw.is_cuda, events=events),     # l2_acts
            _FakeTensor((sf_ring_tokens, 2), is_cuda=raw.is_cuda, events=events),    # l2_acts_sf
        ]
        return tuple(views)

    def _sm90_slicer(raw):
        return tuple(_FakeTensor((128, 256), is_cuda=raw.is_cuda, events=events) for _ in range(8))

    pkg._C = types.SimpleNamespace(
        get_num_sms=Mock(return_value=148),
        get_token_alignment_for_mega_moe=lambda mma="fp8xfp4": 384 if mma == "fp4xfp4" else 1920,
        get_token_alignment_for_sm90_mega_moe=lambda: 128,
        get_symm_buffer_size_for_mega_moe=Mock(return_value=(4096, _slicer)),
        get_symm_buffer_size_for_sm90_mega_moe=Mock(return_value=(4096, _sm90_slicer)),
        fp8_fp4_mega_moe=Mock(),
        bf16_mega_moe=Mock(),
        fp4_fp4_mega_moe=Mock(),
        fp8_mega_moe=Mock(),
        extract_routing_vec=Mock(),
        reduce_routing_vec=Mock(),
    )
    utils = types.ModuleType("_dg_corr_test.utils")
    math_mod = types.ModuleType("_dg_corr_test.utils.math")
    math_mod.align = lambda n, alignment: (n + alignment - 1) // alignment * alignment
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    monkeypatch.setitem(sys.modules, math_mod.__name__, math_mod)

    mega_pkg = types.ModuleType("_dg_corr_test.mega")
    mega_pkg.__path__ = [str(REPO / "weave_moe" / "mega")]
    monkeypatch.setitem(sys.modules, mega_pkg.__name__, mega_pkg)

    # Load real pure-Python mega submodules without requiring compiled _C.
    for sub in ("knobs", "precision", "costmodel"):
        spec = importlib.util.spec_from_file_location(
            f"_dg_corr_test.mega.{sub}", REPO / "weave_moe" / "mega" / f"{sub}.py"
        )
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, mod)
        spec.loader.exec_module(mod)
        setattr(mega_pkg, sub, mod)

    spec = importlib.util.spec_from_file_location(
        "_dg_corr_test.mega", REPO / "weave_moe" / "mega" / "__init__.py"
    )
    mega_mod = importlib.util.module_from_spec(spec)
    mega_mod.__path__ = [str(REPO / "weave_moe" / "mega")]
    monkeypatch.setitem(sys.modules, spec.name, mega_mod)
    spec.loader.exec_module(mega_mod)
    # Keep GPU arch detection deterministic (SM103/B300) without torch CUDA.
    monkeypatch.setattr(mega_mod._precision, "current_gpu_arch", lambda device=None: None)
    return mega_mod, pkg._C, events


# ---------------------------------------------------------------------------
# CORR-05: D1 ready-group multi-group loop, multi-word bitmap reads, 4-bit
# rank guard, and full 28-bit descriptor mask when D7 local dedup is inactive.
# ---------------------------------------------------------------------------


def test_corr05_d1_multi_group_loop_and_multi_word_bitmap():
    sched = _read("weave_moe/include/deep_gemm/scheduler/mega_moe.cuh")

    # 1. The legacy v1 fp8xfp4 kernel was pruned in favour of v2_inference, which
    #    uses per-token arrival rather than D1/D7 ready bitmaps.
    assert not (REPO / "weave_moe/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh").exists()
    assert not (REPO / "csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe.hpp").exists()

    # 2. The shared scheduler still used by bf16 must sum __popcll across all
    #    bitmap words instead of reading only word 0.
    assert "workspace.get_d1_ready_bitmap_word_ptr(expert_idx, 0)" not in sched
    assert "workspace.get_d1_ready_bitmap_word_ptr(expert_idx, w)" in sched


# ---------------------------------------------------------------------------
# CORR-07.1: activation="situ" must fail closed until kernel implements SiTU.
# ---------------------------------------------------------------------------


def test_corr07_1_situ_rejected_in_python_and_cpp(monkeypatch):
    mega, _C, _ = _load_mega_with_fakes(monkeypatch)
    group = types.SimpleNamespace(size=lambda: 1, rank=lambda: 0, barrier=lambda: None)

    with pytest.raises((NotImplementedError, ValueError)):
        mega.SymmBuffer(group, 4, 1920, 2, 512, 256, mma_type="fp8xfp4", activation="situ")

    with pytest.raises((NotImplementedError, ValueError)):
        mega.transform_weights_for_mega_moe(None, None, activation="situ")

    buf = mega.SymmBuffer(group, 4, 1920, 2, 512, 256, mma_type="fp8xfp4", activation="swiglu")
    with pytest.raises((NotImplementedError, ValueError)):
        mega.fp8_fp4_mega_moe(
            _FakeTensor((16, 512)), (None, None), (None, None), buf,
            activation="situ", situ_beta=1.0, situ_linear_beta=1.0,
        )
    _C.fp8_fp4_mega_moe.assert_not_called()

    # C++ entry points must also fail closed on "situ".
    api_hpp = _read("csrc/apis/mega_moe.hpp")
    v2_cpp = _read("csrc/apis/mega_moe_v2.cpp")
    assert 'activation == "swiglu" or (mma_type == "fp8xfp4" and activation == "situ")' not in api_hpp
    assert 'activation == "swiglu" or activation == "situ"' not in api_hpp
    assert 'DG_HOST_ASSERT(activation == "swiglu");' in v2_cpp


# ---------------------------------------------------------------------------
# CORR-04: from_blob views retain underlying buffer storage, destroy() clears
# all 12 views, and cross-layout base reuse synchronizes, zeros, and barriers.
# ---------------------------------------------------------------------------


def test_corr04_destroy_clears_all_views_and_base_reuse_zeros(monkeypatch):
    events = []
    mega, _C, _ = _load_mega_with_fakes(monkeypatch, events=events)
    group = types.SimpleNamespace(
        size=lambda: 2, rank=lambda: 0, barrier=lambda: events.append("barrier")
    )

    base = mega.SymmBuffer(group, 4, 3840, 2, 512, 256, mma_type="fp8xfp4")
    assert events == ["empty_cache", "zero_", "synchronize", "barrier"]
    events.clear()

    # Identical layout reuse must NOT redundantly zero the buffer or trim the cache.
    same = mega.SymmBuffer(group, 4, 3840, 2, 512, 256, mma_type="fp8xfp4", base=base)
    assert "zero_" not in events
    assert "empty_cache" not in events

    # Different layout reuse MUST synchronize, zero, and barrier.
    events.clear()
    shrunk = mega.SymmBuffer(group, 4, 1920, 2, 512, 256, mma_type="fp8xfp4", base=base)
    assert "zero_" in events
    assert "synchronize" in events
    assert "barrier" in events
    z_idx = events.index("zero_")
    assert events.index("synchronize") < z_idx
    assert any(i > z_idx and e == "synchronize" for i, e in enumerate(events))
    assert any(i > z_idx and e == "barrier" for i, e in enumerate(events))

    # destroy() must clear ALL 12 view attributes plus buffer/handle/group.
    shrunk.destroy()
    for attr in (
        "handle", "buffer", "group",
        "x", "x_sf", "topk_idx", "topk_weights",
        "shared_l1_acts", "shared_l1_acts_sf",
        "shared_l2_acts", "shared_l2_acts_sf",
        "l1_acts", "l1_acts_sf", "l2_acts", "l2_acts_sf",
    ):
        assert getattr(shrunk, attr) is None, f"SymmBuffer.destroy() leaked {attr}"

    same.destroy()
    base.destroy()

    # C++ slice functions must not use deleter-less torch::from_blob directly.
    for rel in ("csrc/apis/mega_moe.hpp", "csrc/apis/nvfp4_mega_moe.hpp", "csrc/apis/sm90_mega.hpp"):
        src = _read(rel)
        assert "torch::from_blob(" not in src, f"deleter-less torch::from_blob still in {rel}"
        assert "make_buffer_view(" in src
    helper = _read("csrc/apis/mega_moe_buffer_view.hpp")
    assert "[keep = buffer]" in helper


# ---------------------------------------------------------------------------
# CORR-03: Allocation-time layout parameters (num_ring_tokens,
# num_sf_ring_tokens) are saved on SymmBuffer and forwarded to launch; launch
# must not re-derive buffer offsets from WEAVE_RING_BLOCKS / WEAVE_BLOCK_M.
# ---------------------------------------------------------------------------


def test_corr03_persists_layout_params_to_launch(monkeypatch):
    mega, _C, _ = _load_mega_with_fakes(monkeypatch, ring_tokens=7680, sf_ring_tokens=15360)
    group = types.SimpleNamespace(size=lambda: 1, rank=lambda: 0, barrier=lambda: None)

    buf = mega.SymmBuffer(group, 4, 1920, 2, 512, 256, mma_type="fp8xfp4")
    assert getattr(buf, "num_ring_tokens", None) == 7680
    assert getattr(buf, "num_sf_ring_tokens", None) == 15360

    y = _FakeTensor((16, 512))
    mega.fp8_fp4_mega_moe(y, (None, None), (None, None), buf)
    assert _C.fp8_fp4_mega_moe.called
    kw = _C.fp8_fp4_mega_moe.call_args.kwargs
    assert kw.get("num_ring_tokens") == 7680
    assert kw.get("num_sf_ring_tokens") == 15360

    mega.bf16_mega_moe(y, None, None, buf)
    assert _C.bf16_mega_moe.called
    kw_bf16 = _C.bf16_mega_moe.call_args.kwargs
    assert kw_bf16.get("num_ring_tokens") == 7680

    # C++ launch entries must accept explicit layout params and slice without env lookup.
    api_hpp = _read("csrc/apis/mega_moe.hpp")
    nv_hpp = _read("csrc/apis/nvfp4_mega_moe.hpp")
    heur_hpp = _read("csrc/jit_kernels/heuristics/mega_moe.hpp")
    assert "num_ring_tokens_opt" in api_hpp
    assert "num_ring_tokens_opt" in nv_hpp
    assert "build_mega_moe_buffer_and_slicer(" in api_hpp
    assert "build_mega_moe_buffer_and_slicer(" in nv_hpp
    assert "num_ring_tokens % block_m == 0" in heur_hpp


# ---------------------------------------------------------------------------
# CORR-09.1: SymmBuffer and SM90SymmBuffer init order must be
# zero_() -> torch.cuda.synchronize() -> group.barrier().
# ---------------------------------------------------------------------------


def test_corr09_1_symm_buffer_init_sync_before_barrier(monkeypatch):
    events = []
    mega, _C, _ = _load_mega_with_fakes(monkeypatch, events=events)
    group = types.SimpleNamespace(
        size=lambda: 2, rank=lambda: 0, barrier=lambda: events.append("barrier")
    )

    events.clear()
    b1 = mega.SymmBuffer(group, 4, 1920, 2, 512, 256, mma_type="fp8xfp4")
    assert events == ["empty_cache", "zero_", "synchronize", "barrier"], \
        f"SymmBuffer init order wrong: {events}"
    b1.destroy()

    events.clear()
    b2 = mega.SM90SymmBuffer(group, 4, 128, 2, 512, 256)
    assert events == ["zero_", "synchronize", "barrier"], f"SM90SymmBuffer init order wrong: {events}"
    b2.destroy()


# ---------------------------------------------------------------------------
# CORR-09.3: SM90 split-L2 recv count spin must use ld_acq_sys and timeout.
# ---------------------------------------------------------------------------


def test_corr09_3_sm90_recv_count_spin_uses_acquire_and_timeout():
    cuh = _read("weave_moe/include/deep_gemm/impls/sm90_fp8_mega_moe.cuh")
    assert "ptx::ld_volatile(workspace.get_expert_recv_count_sum_ptr(e))" not in cuh
    # Confirm the split-L2 branch spins with ld_acq_sys and kNumTimeoutCycles.
    m = re.search(
        r"while\s*\(static_cast<uint32_t>\(v >> 32\) != kNumSMs \* kNumRanks\)",
        cuh,
    )
    assert m is not None
    window = cuh[max(0, m.start() - 350) : m.end()]
    assert "ptx::ld_acq_sys(workspace.get_expert_recv_count_sum_ptr(e))" in window
    assert "comm::kNumTimeoutCycles" in window


# ---------------------------------------------------------------------------
# CORR-11.1 & CORR-11.2: Shared NVIDIA MegaMoE argument validation across all
# 4 entries, and per-device sync-free locality_domain cache.
# ---------------------------------------------------------------------------


def test_corr11_shared_validation_and_per_device_locality_domain():
    val_hpp = _read("csrc/apis/mega_moe_validation.hpp")
    assert "validate_mega_moe_common_args(" in val_hpp
    assert "a.y.dim() == 2" in val_hpp
    assert "a.y.is_cuda()" in val_hpp
    assert "torch::kBFloat16" in val_hpp
    assert "a.y.is_contiguous()" in val_hpp
    assert "a.hidden > 0 and a.intermediate_hidden > 0" in val_hpp
    assert "layout::kNumMaxRanks" in val_hpp
    assert "a.sym_buffer_ptrs[a.rank_idx] == reinterpret_cast<int64_t>(a.sym_buffer.data_ptr())" in val_hpp

    # All 4 NVIDIA entry points must call the shared validator.
    mega_hpp = _read("csrc/apis/mega_moe.hpp")
    nv_hpp = _read("csrc/apis/nvfp4_mega_moe.hpp")
    sm90_hpp = _read("csrc/apis/sm90_mega.hpp")
    assert mega_hpp.count("validate_mega_moe_common_args(") >= 2
    assert nv_hpp.count("validate_mega_moe_common_args(") >= 1
    assert sm90_hpp.count("validate_mega_moe_common_args(") >= 1

    # CORR-11.2: locality_domain must cache per device, drop `.item()`/`.nonzero()`
    # from the default balanced path, and handle non-multiple-of-4 SM counts.
    loc_hpp = _read("csrc/apis/locality_domain.hpp")
    loc_code = "\n".join(line.split("//", 1)[0] for line in loc_hpp.splitlines())
    rt_hpp = _read("csrc/runtime/runtime.hpp")
    assert "balanced_sm_locality_domains_by_device" in rt_hpp
    assert "locality_domain_mutex" in rt_hpp
    assert "currentStreamCaptureStatusMayInitCtx()" in loc_code
    assert ".item<int64_t>()" not in loc_code
    assert ".nonzero()" not in loc_code
    assert "DG_HOST_ASSERT(num_sms % (kNumSMsPerTPC * kNumDeviceLocalityDomains) == 0);" not in loc_code


# ---------------------------------------------------------------------------
# CORR-10: 64-bit workspace offset math, overflow guards for the remaining
# 32-bit capacity fields, narrow-bitfield guards, and the SM90 BLOCK_M envelope.
# The numeric behaviour is covered by tests/test_corr10_layout_offsets.py.
# ---------------------------------------------------------------------------


def test_corr10_widened_offsets_and_capacity_guards():
    sm100 = _read("weave_moe/include/deep_gemm/layout/mega_moe.cuh")
    sm90 = _read("weave_moe/include/deep_gemm/layout/nv_moe_workspace.cuh")

    # 1. `E_local * R * (R * S_max)` element indices must be computed in 64 bits.
    for src in (sm100, sm90):
        assert "expert_idx * (num_ranks * num_max_recv_tokens_per_expert)" not in src
        assert "static_cast<uint64_t>(expert_idx) * num_ranks * num_max_recv_tokens_per_expert" in src
        assert "static_cast<uint64_t>(rank_idx) * num_experts_per_rank + expert_idx" in src

    # 2. Byte-size accumulators must not multiply two uint32 counts first.
    assert "num_experts_per_rank * num_ranks * num_max_recv_tokens_per_expert * sizeof(int)" not in sm90
    assert "get_num_scatter_slots() * get_max_scatter_chunks() * sizeof(uint32_t)" not in sm90
    assert "get_num_scatter_chunk_count_words()" in sm90

    # 3. Remaining 32-bit capacity fields are guarded, not silently truncated.
    for src in (sm100, sm90):
        assert "get_num_max_pool_tokens<uint64_t>(" in src
    assert "DG_UNIFIED_ASSERT(d7_queue_capacity_raw <= 0xffffffffull);" in sm100

    # 4. `S_max * R * topk` is derived in 64 bits with a representability guard.
    for rel in ("csrc/apis/mega_moe.hpp", "csrc/apis/nvfp4_mega_moe.hpp"):
        api = _read(rel)
        assert "num_max_tokens_per_rank * num_ranks * num_active_topk" not in api
        assert "static_cast<int64_t>(num_max_tokens_per_rank) * num_ranks * num_active_topk" in api
        assert "num_max_routed_tokens <= std::numeric_limits<int>::max()" in api

    # 5. The legacy v1 fp8xfp4 kernel was pruned in favour of v2_inference, which
    #    has no 128-expert D4 ready-queue cap and guards num_max_routed_tokens in
    #    64 bits on its own allocation path.
    v2_cpp = _read("csrc/apis/mega_moe_v2.cpp")
    assert "num_max_routed_tokens <= std::numeric_limits<int>::max()" in v2_cpp
    assert not (REPO / "weave_moe/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh").exists()
    assert not (REPO / "csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe.hpp").exists()

    # 6. D4 LUT: runtime guards on the actual packed fields (all branches).
    sched = _read("weave_moe/include/deep_gemm/scheduler/mega_moe.cuh")
    assert "DG_DEVICE_ASSERT(num_total_m_blocks <= 0xfffu);" in sched
    assert "DG_DEVICE_ASSERT(tok <= 0xfffffu);" in sched
    assert "DG_DEVICE_ASSERT(math::ceil_div(tok, select_expert_bm<BLOCK_M>(tok)) <= 0xffu);" in sched

    # 7. SM90 BLOCK_M must stay inside the pool padding / ring alignment envelope.
    sm90_heur = _read("csrc/jit_kernels/heuristics/sm90_mega_moe.hpp")
    assert "one_of({0, 16, 32, 64, 80, 96, 128, 192, 240, 256});" not in sm90_heur
    assert "one_of({0, 8, 16, 32, 64, 96, 128, 192});" in sm90_heur
    sm90_impl = _read("csrc/jit_kernels/impls/sm90_fp8_mega_moe.hpp")
    assert "bm <= layout::nv_moe::kMaxCandidateBlockM" in sm90_impl
    assert "layout::nv_moe::kLCMCandidateBlockM % bm == 0" in sm90_impl


# ---------------------------------------------------------------------------
# CORR-06: the tile profiler must write into a dedicated, capacity-bounded
# buffer, never into `cumulative_local_expert_recv_stats`.
# ---------------------------------------------------------------------------


def test_corr06_tile_profiler_uses_bounded_dedicated_buffer(monkeypatch):
    # The legacy v1 fp8xfp4 tile profiler was retired with
    # sm100_fp8_fp4_mega_moe.{cuh,hpp}. v2_inference must not profile into the
    # recv-stats tensor either, and the Python entry point still forwards a buffer.
    v2_cuh = _read("weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh")
    assert "tile_prof::record(cumulative_local_expert_recv_stats" not in v2_cuh
    assert "(DG_SHARED_L2_EARLY_BLOCKS == 77u)" not in v2_cuh

    mega, _C, _ = _load_mega_with_fakes(monkeypatch)
    group = types.SimpleNamespace(size=lambda: 1, rank=lambda: 0, barrier=lambda: None)
    buf = mega.SymmBuffer(group, 4, 1920, 2, 512, 256, mma_type="fp8xfp4")
    prof = _FakeTensor((1024 + 4 * 64,))
    mega.fp8_fp4_mega_moe(_FakeTensor((16, 512)), (None, None), (None, None), buf,
                          profiler_buf=prof, profiler_max_records=64)
    kw = _C.fp8_fp4_mega_moe.call_args.kwargs
    assert kw.get("profiler_buf") is prof
    assert kw.get("profiler_max_records") == 64
    api = _read("csrc/apis/mega_moe.hpp")
    assert 'pybind11::arg("profiler_buf")' in api
    assert 'pybind11::arg("profiler_max_records")' in api


# ---------------------------------------------------------------------------
# Decoupled GEMM1/GEMM2 BLOCK_M and 20-warp (dispatch/scatter warps = 8)
# deadlock and TMEM overlap correctness contracts.
# ---------------------------------------------------------------------------


def test_deadlock_decoupled_scheduler_and_host_guards():
    sched = _read("weave_moe/include/deep_gemm/scheduler/mega_moe.cuh")
    heur = _read("csrc/jit_kernels/heuristics/mega_moe.hpp")
    api = _read("csrc/apis/mega_moe.hpp")
    ptx = _read("weave_moe/include/deep_gemm/ptx/ld_st.cuh")

    # 1. CAS-bounded pool-block-aware decoupled scheduler replaces fixed ratio.
    assert "atom.global.cas.b32" in ptx
    assert "uint32_t try_claim_task_lt(" in sched
    assert "uint32_t tile_to_pool_block(" in sched
    assert "uint32_t pool_block_to_tile_end(" in sched
    assert "interleave_l1_credit" not in sched
    assert "if constexpr (kL2KBlockDep != 0u and not kSubTileActive)" in sched

    # 2. Odd SF TMEM column sub-tiles (e.g. 32x*, 96x192, 192x96) and
    #    EPI_REG_STAGES >= 2 with dynamic epilogue rejected pre-launch on host.
    assert "lo % 64 != 0" in heur
    assert "kTileBML1 % 64u == 0u or kTileBML1 == BLOCK_M" in sched
    assert "kTileBML2 % 64u == 0u or kTileBML2 == BLOCK_M" in sched
    assert "knobs.epi_reg_stages >= 2u and codegen.dyn_epi != 0" in heur

    # 3. Locality domains need num_sms % 4 == 0; devices that do not satisfy it
    #    fall back to a single domain instead of launching a bad mapping. Ring
    #    alignment uses std::lcm.
    locality = _read("csrc/apis/locality_domain.hpp")
    assert "if (num_sms % (kNumSMsPerTPC * kNumDeviceLocalityDomains) != 0) {" in locality
    assert "ring_alignment = static_cast<int>(std::lcm(" in api


def test_arch01_set_num_sms_unified_and_jit_cache_mutex():
    cfg_hpp = _read("csrc/apis/config.hpp")
    cache_hpp = _read("csrc/jit/cache.hpp")
    v2_cpp = _read("csrc/apis/mega_moe_v2.cpp")
    sm90_api = _read("csrc/apis/sm90_mega.hpp")

    assert "runtime->set_num_sms(new_num_sms);" in cfg_hpp
    assert "device_runtime->set_num_sms(new_num_sms);" in cfg_hpp
    assert "std::mutex mutex_;" in cache_hpp
    assert "std::lock_guard<std::mutex> lock(mutex_);" in cache_hpp
    assert "const auto num_sms = runtime->get_num_sms();" in v2_cpp
    assert "device_runtime->get_num_sms()" not in v2_cpp
    # Fast plan must run before slice(sym_buffer) so hits avoid 8 view allocations.
    assert sm90_api.index("try_launch_weave_sm90_sm90_fast_plan(") < sm90_api.index("= slice(sym_buffer);")


def test_heapfix_process_exit_guard_covers_all_tus():
    exit_hpp = _read("csrc/utils/process_exit.hpp")
    dev_rt = _read("csrc/jit/device_runtime.hpp")
    rt = _read("csrc/runtime/runtime.hpp")
    v2_rt = _read("csrc/v2/runtime/runtime.hpp")
    v2_cpp = _read("csrc/apis/mega_moe_v2.cpp")
    v2_heur_rt = _read("csrc/v2/jit_kernels/heuristics/runtime.hpp")

    # Inline singletons ensure one shared exit flag across python_api.cpp, mega_moe_v2.cpp, python_api_v2.cpp.
    assert "inline std::atomic<bool>& process_exiting_flag()" in exit_hpp
    assert "inline void register_process_exit_flag()" in exit_hpp
    assert "inline bool process_exiting()" in exit_hpp

    # Both cuBLASLt-owning singletons register exit flag and skip cublasLtDestroy during process exit.
    for src in (dev_rt, rt):
        assert '#include "../utils/process_exit.hpp"' in src
        assert "register_process_exit_flag();" in src
        assert "not process_exiting()" in src

    # v2 translation units reuse the shared protected runtime singleton and own no raw cuBLASLt handles.
    assert "inline auto runtime = deep_jit::LazyInit<Runtime>" in rt
    assert '#include "../../runtime/runtime.hpp"' in v2_rt
    assert '#include "../runtime/runtime.hpp"' in v2_cpp
    for src in (v2_rt, v2_cpp, v2_heur_rt):
        assert "cublasLtCreate" not in src
        assert "cublasLtDestroy" not in src


def _function_body(text: str, signature: str) -> str:
    """Slice out one function body so assertions cannot match a different function."""
    start = text.index(signature)
    depth, i = 0, text.index("{", start)
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j + 1]
    raise AssertionError(f"unbalanced braces after {signature}")


def test_rev_cpp_cublaslt_handles_owned_before_any_throw():
    """Every cuBLASLt handle must be owned before the next check can throw.

    Before the fix, `call_cublaslt_api` freed desc/pref/layouts only in a trailing
    block, so a failed heuristic lookup leaked all five handles per call.
    """
    hpp = _read("csrc/jit_kernels/impls/smxx_cublaslt.hpp")
    body = _function_body(hpp, "static void call_cublaslt_api(")

    # The three caller-owned layouts are taken over at entry, before the first assert.
    first_assert = body.index("DG_HOST_ASSERT")
    for layout in ("layout_a", "layout_b", "layout_d"):
        owner = body.index(f"CublasLtOwner<cublasLtMatrixLayout_t> {layout}_owner")
        assert owner < first_assert, f"{layout} must be owned before the first throw point"

    # Each Create is immediately followed by its owner, with no check in between.
    for create, owner in (
        ("cublasLtMatmulDescCreate(&desc", "CublasLtOwner<cublasLtMatmulDesc_t> desc_owner"),
        ("cublasLtMatmulPreferenceCreate(&pref", "CublasLtOwner<cublasLtMatmulPreference_t> pref_owner"),
    ):
        gap = body[body.index(create):body.index(owner)]
        assert "DG_" not in gap, f"a throw between {create} and its owner would leak it"

    # No hand-written destroy call left that an exception could skip; the only
    # Destroy references are the function pointers handed to the owners.
    assert "Destroy(" not in body
    assert "~CublasLtOwner() { if (handle != nullptr) destroy(handle); }" in hpp

    layout_body = _function_body(hpp, "static auto get_cublaslt_layout(")
    assert "CublasLtOwner<cublasLtMatrixLayout_t> owner" in layout_body
    assert layout_body.index("owner{layout") < layout_body.index("DG_HOST_ASSERT")
    assert "owner.handle = nullptr;" in layout_body


def test_rev_cpp_stream_caches_are_mutex_guarded():
    """deep_jit drops the GIL around compile/launch, so these maps are shared state."""
    runtime_hpp = _read("csrc/runtime/runtime.hpp")
    assert "std::mutex cublaslt_workspace_mutex;" in runtime_hpp
    ws = _function_body(runtime_hpp, "torch::Tensor get_cublaslt_workspace(")
    assert ws.index("std::lock_guard<std::mutex> lock(cublaslt_workspace_mutex);") < ws.index("cublaslt_workspaces[stream]")

    mhc = _read("csrc/apis/mega_mhc.hpp")
    barriers = _function_body(mhc, "static const torch::Tensor& get_split_barriers(")
    assert barriers.index("std::lock_guard<std::mutex> lock(mutex);") < barriers.index("split_barriers_by_stream[stream]")
    # The returned reference points into the map, so nodes must never be erased.
    assert ".erase(" not in barriers


def test_rev_cpp_diagnostic_env_read_once_but_tuning_env_stays_live():
    """Diagnostics are frozen at first use; knobs that Python toggles must not be."""
    for rel in (
        "csrc/apis/mega_moe.hpp",
        "csrc/apis/nvfp4_mega_moe.hpp",
    ):
        text = _read(rel)
        assert 'get_env<int>("WEAVE_COMM_KERNEL_DEBUG")' not in text, rel
        assert 'static const bool kCommDebug = deep_jit::get_env<int>("WEAVE_COMM_KERNEL_DEBUG", 0) != 0;' in text, rel

    for rel in (
        "csrc/jit_kernels/impls/runtime_utils.hpp",
        "csrc/jit_kernels/impls/sm100_bf16_mega_gate.hpp",
        "csrc/jit_kernels/impls/sm100_mega_mhc.hpp",
        "csrc/jit_kernels/impls/sm100_bmk_bnk_mn.hpp",
        "csrc/jit_kernels/impls/sm90_bmk_bnk_mn.hpp",
        "csrc/jit_kernels/impls/sm100_tf32_hc_prenorm_gemm.hpp",
        "csrc/jit_kernels/impls/sm90_tf32_hc_prenorm_gemm.hpp",
    ):
        text = _read(rel)
        assert 'if (deep_jit::get_env<int>("WEAVE_PRINT_CONFIGS"))' not in text, rel
        assert 'static const bool kPrintConfigs = deep_jit::get_env<int>("WEAVE_PRINT_CONFIGS", 0) != 0;' in text, rel

    # mega/__init__.py and mega/workload.py set WEAVE_JIT_COMPILE_ONLY in-process and
    # restore it, so freezing it would silently break precompile_mega_moe_variants.
    compile_only = _read("csrc/jit/compile_only.hpp")
    assert "static" not in _function_body(compile_only, "inline bool compile_only_enabled()")
    profiler_host = _read("csrc/jit_kernels/impls/sm90_weave_profiler_host.hpp")
    env_mode = _function_body(profiler_host, "inline int get_env_mode()")
    assert "static" not in env_mode
    assert 'std::getenv("WEAVE_PROFILER_LEVEL")' in env_mode


def test_rev_cpp_extension_links_nvrtc():
    """csrc/jit/compiler.hpp calls NVRTC directly, so the link line must name it.

    Without -lnvrtc the built extension carries undefined nvrtc* symbols and only
    imports if something else already loaded libnvrtc globally. weave_moe's loader
    turns that ImportError into a RuntimeWarning and degrades to the CPU-only API,
    so a clean install silently loses every CUDA kernel.
    """
    setup_py = _read("setup.py")
    assert '#include <nvrtc.h>' in _read("csrc/jit/compiler.hpp")
    assert 'libraries=["cudart", "nvrtc"]' in setup_py

    # When an extension has been built, confirm the dependency really landed in
    # DT_NEEDED rather than only in the link command.
    built = sorted((REPO / "weave_moe").glob("_C*.so"))
    if not built:
        pytest.skip("extension not built in this checkout")
    import shutil
    import subprocess
    readelf = shutil.which("readelf")
    if readelf is None:
        pytest.skip("readelf unavailable")
    needed = subprocess.run([readelf, "-d", str(built[0])], capture_output=True, text=True).stdout
    assert "libnvrtc.so" in needed, needed


def test_rev_cpp_set_pdl_updates_both_runtimes():
    """Legacy JIT launches read device_runtime->get_pdl(), not deep_jit's option.

    Before the fix, set_pdl only wrote jit->default_launch_options.enable_pdl, so
    device_runtime->enable_pdl stayed false and set_pdl(True) was a no-op for the
    WEAVE_KERNEL_BASE=v1 path that launches through KernelRuntime.
    """
    cfg = _read("csrc/apis/config.hpp")
    body = _function_body(cfg, 'm.def("set_pdl"')
    assert "jit->default_launch_options.enable_pdl = new_enable_pdl;" in body
    assert "device_runtime->set_pdl(new_enable_pdl);" in body
    # The legacy launch path really does read the other runtime.
    assert "launch_args.enable_pdl = device_runtime->get_pdl();" in _read("csrc/jit/kernel_runtime.hpp")

def test_rev_cpp_lazy_init_is_thread_safe():
    """First use can happen on two threads at once because the JIT drops the GIL.

    A bare `if (ptr == nullptr) ptr = factory();` races on ptr and can run the
    factory twice, producing two singletons with separate device caches/handles.
    """
    lazy = _read("csrc/utils/lazy_init.hpp")
    body = _function_body(lazy, "T* operator -> ()")
    assert "std::call_once(once, [this] { ptr = factory(); });" in body
    assert "if (ptr == nullptr)" not in body
    assert "std::once_flag once;" in lazy
    assert "#include <mutex>" in lazy

    # The legacy singletons that use it are the ones holding device state.
    assert "LazyInit<Compiler>" in _read("csrc/jit/compiler.hpp")
    assert "LazyInit<DeviceRuntime>" in _read("csrc/jit/device_runtime.hpp")

def test_rev_cpp_gemm_config_parse_error_names_the_knob():
    """A bad WEAVE_GEMM*_CONFIG must not surface as a bare `ValueError: stoi`.

    std::stoi throws std::invalid_argument / std::out_of_range, which pybind turns
    into ValueError("stoi") / IndexError with no knob name, field index or value.
    """
    src = _read("csrc/apis/mega_moe_v2.cpp")
    body = _function_body(src, "inline GemmTupleV2 parse_gemm_tuple_v2(")
    assert "std::stoi" not in body
    assert "std::from_chars" in body
    assert "DG_HOST_UNREACHABLE" in body
    assert "bm:store_bm:bk:stages:epi" in body
    assert "#include <charconv>" in src
    # Every call site passes the knob name so the message can name it.
    assert src.count('parse_gemm_tuple_v2(cfg.raw("WEAVE_GEMM1_CONFIG"), "WEAVE_GEMM1_CONFIG")') == 2
    assert src.count('parse_gemm_tuple_v2(cfg.raw("WEAVE_GEMM2_CONFIG"), "WEAVE_GEMM2_CONFIG")') == 2

def test_rev_cpp_heuristic_knobs_reach_both_v1_and_v2():
    """The default kernel base is v2, which reads a different heuristics singleton.

    Before, these three setters only wrote deep_gemm::heuristics_runtime, so on
    WEAVE_KERNEL_BASE=v2 they were silent no-ops even though they are public API.
    """
    cfg = _read("csrc/apis/config.hpp")
    assert '#include "../v2/jit_kernels/heuristics/runtime.hpp"' in cfg
    for setter, arg in (
        ("use_deterministic_algorithms", "enabled"),
        ("set_ignore_compile_dims", "new_value"),
    ):
        body = _function_body(cfg, f'm.def("{setter}"')
        assert f"heuristics_runtime->{setter}({arg});" in body
        assert f"v2::heuristics_runtime->{setter}({arg});" in body
    body = _function_body(cfg, 'm.def("set_block_size_multiple_of"')
    assert body.count("v2::heuristics_runtime->set_block_size_multiple_of(") == 2

    # The v2 readers really do consult the v2 singleton, not the v1 one.
    v2_utils = _read("csrc/v2/jit_kernels/impls/runtime_utils.hpp")
    assert "heuristics_runtime->get_ignore_compile_dims()" in v2_utils
    v2_sm100 = _read("csrc/v2/jit_kernels/heuristics/sm100.hpp")
    assert "heuristics_runtime->get_block_m_multiple_of()" in v2_sm100
    assert "namespace deep_gemm::v2" in _read("csrc/v2/jit_kernels/heuristics/runtime.hpp")

    # The include must stay device-header-free so it is legal in weave's main TU.
    for shim in ("csrc/v2/runtime/jit.hpp", "csrc/v2/utils/exception.hpp"):
        text = _read(shim)
        assert "#include <deep_gemm/" not in text, shim
    v2_rt = _read("csrc/v2/jit_kernels/heuristics/runtime.hpp")
    assert "#include <deep_gemm/" not in v2_rt

def test_rev_cpp_global_runtime_destructors_cannot_terminate_at_exit():
    """Both runtimes are namespace-scope globals destroyed during static destruction.

    Before the fix they were `noexcept(false)` and wrapped cublasLtDestroy in
    DG_CUBLASLT_CHECK. Once CUDA is unloaded that check throws, and an exception
    escaping static destruction calls std::terminate. tests/test_sanitizer.py only
    dodged the tensor half of this by setting WEAVE_USE_TEMP_CUBLASLT_WORKSPACE=1;
    the default path stayed exposed.
    """
    runtime_hpp = _read("csrc/runtime/runtime.hpp")
    device_hpp = _read("csrc/jit/device_runtime.hpp")

    for text, dtor, caches in (
        (runtime_hpp, "~Runtime() noexcept {",
         ("cublaslt_workspaces", "sm_locality_domains_by_device", "balanced_sm_locality_domains_by_device")),
        (device_hpp, "~DeviceRuntime() noexcept {", ("cublaslt_workspace",)),
    ):
        assert dtor in text, dtor
        assert "noexcept(false)" not in text
        body = _function_body(text, dtor)
        # A throwing check in a destructor body is the bug; the destroy must be unchecked.
        assert "DG_CUBLASLT_CHECK" not in body
        assert "(void) cublasLtDestroy(cublaslt_handle);" in body
        # Cached CUDA tensors must be released inside the body's try block, because
        # member destruction runs after it and cannot be guarded from there.
        assert "try {" in body and "catch (...) {" in body
        for cache in caches:
            assert cache in body[body.index("try {"):], cache

    # The precedent this follows: teardown errors are tolerated, not fatal.
    assert "error == cudaSuccess or error == cudaErrorCudartUnloading" in _read("csrc/jit/handle.hpp")


    # KernelRuntime objects live in the process-wide kernel_runtime_cache, so they
    # are destroyed during static destruction too. unload_library tolerates the
    # unloaded-driver case but still throws on anything else.
    kr = _read("csrc/jit/kernel_runtime.hpp")
    assert "~KernelRuntime() noexcept {" in kr
    kr_body = _function_body(kr, "~KernelRuntime() noexcept {")
    assert "try {" in kr_body and "catch (...) {" in kr_body
    assert "unload_library(library);" in kr_body
    assert "inline auto kernel_runtime_cache" in _read("csrc/jit/cache.hpp")
def test_rev_cpp_include_parser_cache_is_locked():
    """include_parser is process-wide and the JIT compiles with the GIL released.

    get_hash_value_by_path did cache.count / cache[path] / insert with no mutex, so
    two threads compiling at once could rehash the map under each other. The lock
    must be recursive: the walk re-enters through get_hash_value.
    """
    hpp = _read("csrc/jit/include_parser.hpp")
    assert "std::recursive_mutex mutex_;" in hpp
    assert "#include <mutex>" in hpp
    body = _function_body(hpp, "std::string get_hash_value_by_path(")
    assert body.index("std::lock_guard<std::recursive_mutex> lock(mutex_);") < body.index("cache.count(path)")
    # The recursive call really is inside the guarded region.
    assert "get_hash_value(code, false)" in body
    assert "get_hash_value_by_path(library_include_path / i)" in _function_body(hpp, "std::string get_hash_value(")

def test_rev_cpp_include_hash_is_a_guarded_static():
    """`static std::string s; if (s.empty()) s = ...;` is a check-then-set race.

    Magic-static initialization is thread-safe; the manual empty() guard is not.
    Two threads generating kernel code with the GIL released could both assign the
    same std::string and race on its buffer. Semantics are unchanged: the comment
    already requires generate_impl's includes never to change.
    """
    hpp = _read("csrc/jit/kernel_runtime.hpp")
    body = _function_body(hpp, "static std::string generate(")
    assert "static const std::string include_hash = include_parser->get_hash_value(code);" in body
    assert "if (include_hash.empty())" not in body

def test_rev_cpp_legacy_jit_singletons_are_process_wide():
    """`static` at namespace scope in a header means one copy per translation unit.

    _C is built from three TUs. runtime/jit were already `inline` (STB_GNU_UNIQUE,
    one per process), but compiler/device_runtime/kernel_runtime_cache/include_parser
    were `static`, so any second TU including them would get its own DeviceRuntime -
    a second cuBLASLt handle and a second 32 MiB workspace - plus a split JIT cache.
    """
    for rel, decl in (
        ("csrc/jit/device_runtime.hpp", "inline auto device_runtime = LazyInit<DeviceRuntime>("),
        ("csrc/jit/compiler.hpp", "inline auto compiler = LazyInit<Compiler>("),
        ("csrc/jit/cache.hpp", "inline auto kernel_runtime_cache = std::make_shared<KernelRuntimeCache>();"),
        ("csrc/jit/include_parser.hpp", "inline auto include_parser = std::make_shared<IncludeParser>();"),
    ):
        text = _read(rel)
        assert decl in text, rel
        assert "\nstatic auto " not in text, rel

    # Confirm at the symbol level when objects are available: `u` (GNU unique) is
    # merged by the linker, `b`/`d` (local) would be one private copy per TU.
    objs = sorted((REPO / "build").glob("temp.*/csrc/**/*.o"))
    if not objs:
        pytest.skip("no built objects in this checkout")
    import shutil
    import subprocess
    nm = shutil.which("nm")
    if nm is None:
        pytest.skip("nm unavailable")
    names = {"device_runtime", "compiler", "kernel_runtime_cache", "include_parser", "runtime", "jit"}
    for obj in objs:
        out = subprocess.run([nm, "-C", str(obj)], capture_output=True, text=True).stdout
        for line in out.splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[2].startswith("deep_gemm::"):
                short = parts[2][len("deep_gemm::"):]
                if short in names:
                    assert parts[1] == "u", f"{obj.name}: {short} is {parts[1]}, expected u"

def test_rev_cpp_build_tracks_header_dependencies():
    """Editing a header must rebuild the extension instead of silently reusing it.

    setuptools only compares `sources + ext.depends` against the built .so, and
    _setup_compile does no per-object dependency check at all. With depends empty,
    a header-only edit left the extension "up to date" and shipped the old binary.
    """
    import ast

    setup_py = _read("setup.py")
    assert "depends=_extension_depends()," in setup_py

    tree = ast.parse(setup_py)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_extension_depends")
    ns = {"Path": Path, "current_dir": str(REPO)}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<setup.py>", "exec"), ns)
    depends = ns["_extension_depends"]()

    assert depends, "depends must not be empty"
    rel = {Path(os.path.relpath(p, REPO)).as_posix() for p in depends}
    # Headers from every include root that reaches the three translation units,
    # including the device headers mega_moe_v2.cpp compiles in directly.
    for required in (
        "csrc/runtime/runtime.hpp",
        "csrc/jit/device_runtime.hpp",
        "csrc/apis/mega_moe_v2.hpp",
        "weave_moe/include/deep_gemm/v2_inference/layout/mega_moe_inference.cuh",
    ):
        assert required in rel, required
    assert all(Path(p).suffix in {".h", ".hpp", ".cuh", ".inl"} for p in depends)

def test_rev_cpp_no_undecodable_internal_codenames():
    """Public source must not carry codenames an outside reader cannot resolve.

    "pure-21" / "p21" labelled the unified SM90 skeleton, "D7" labelled the scatter
    mode, and "surface-gate harnesses" described an internal workflow. None of these
    are defined anywhere a user can read. The measured numbers next to them are kept.
    """
    # Case-insensitive: "Pure 21-knob relock" used to slip past a lowercase-only scan.
    patterns = [r"\bpure[- ]21\b", r"\bp21\b", r"surface-gate harness"]
    offenders = []
    for path in sorted((REPO / "csrc").rglob("*")):
        if path.suffix not in {".h", ".hpp", ".cpp", ".cuh"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for pat in patterns:
            if re.search(pat, text, re.IGNORECASE):
                offenders.append(f"{path.relative_to(REPO)}: {pat}")
    assert not offenders, offenders

    # The MI308X trees carried internal model/revision codenames and milestone labels
    # in their header comments. Vendored CK excerpts and the hash-pinned 6-model header
    # are excluded: the former are official upstream code, the latter is a measured
    # artifact whose LF sha256 is pinned by tests/test_ep16_shared_experts.py.
    amd_patterns = [r"\bOpus \d", r"\bHorse [12]\b", r"\bSubagent \d",
                    r"Milestone \d+ \(r\d+"]
    amd = REPO / "weave_moe/include/deep_gemm/impls/amd"
    amd_offenders = []
    for path in sorted(amd.rglob("*")):
        if path.suffix not in {".h", ".hpp", ".hip", ".inc"}:
            continue
        rel = path.relative_to(REPO).as_posix()
        if "third_party_overlay" in rel or path.name == "sub6_6models_generalize.hpp":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for pat in amd_patterns:
            if re.search(pat, text):
                amd_offenders.append(f"{rel}: {pat}")
    assert not amd_offenders, amd_offenders

    # The codename filenames are gone and the readable replacements are in place.
    for old, new in (("gemm_bk64_winner.hpp", "gemm_bk64.hpp"),
                     ("v46_run.hpp", "dual_cta_run.hpp"),
                     ("v46_sp.hpp", "dual_cta_scheduler.hpp"),
                     ("hr1_gemm_8wave.hpp", "dual_cta_gemm_8wave.hpp"),
                     ("weave_comm_4wave_turbo.hpp", "weave_comm_4wave.hpp")):
        assert not list(amd.rglob(old)), f"retired codename filename still present: {old}"
        assert list(amd.rglob(new)), f"readable replacement missing: {new}"
    assert not (amd / "ep16/dual_cta/kernel/include/rb43").exists()

    # The user-visible diagnostic names the public knobs, not an internal mode label.
    sm90 = _read("weave_moe/include/deep_gemm/impls/sm90_fp8_mega_moe.cuh")
    assert "D7 mode" not in sm90
    assert "WEAVE_SCATTER_OWNER=comm_only requires smem or hbm_dedup staging" in sm90
    # hbm_dedup itself must stay: it is a real accepted value of WEAVE_SCATTER_STAGING.
    knob_cfg = _read("csrc/jit_kernels/heuristics/weave_knob_config.hpp")
    assert 'std::strcmp(raw, "hbm_dedup") == 0' in knob_cfg
