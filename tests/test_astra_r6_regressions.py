"""ASTRA R6 surgical counterexample suite (CPU-only).

Each test reproduces the exact defect the R6 audit measured and pins the corrected
contract:

  P0-A  AMD EP8 lockstep: an empty rank / a missing post-build artifact raises UNIFORMLY
        on all 8 ranks with identical collective counts ([1]*8 / [3]*8), never a desync.
  P0-B  Explicit eager configs verify in lockstep every call: a post-warmup config change
        on one rank never diverges the collective counts ([1, 1] uniform raise).
  P0-C  SM100 precompile is a dedicated compile-only path: 0 collectives, 0 record_sample,
        0 agreed mutations, 0 _weave_lc entries across all 264 B300 builds.
  P0-D  Public ops Graph bucket accepts 0 <= t <= bucket <= capacity with idx_rows in
        {t, bucket}, scrubs the tail, and refuses a broadcastable x_scale width.
  P0-E  Rows ABI refuses hist_epr=0 / expected-1 instead of silently drifting the pick.
  P0-F  SGLang adapter: refcount 1->0 on destroy with duplicate configs, scale rebinding,
        allocate_weave_moe_buffers(model), is_weave_moe_available / validate_weave_envs.
  P0-G  supports_moe_config shares the factory's (precision, kernel_base) legality; native
        per-32 MXFP8 -> MXFP4 compression is refused upfront.
  5.1   explain Scheme B terms.predicted_us == predicted_us; no-plan fallback does not crash.
"""
from __future__ import annotations

import hashlib
import threading
import types
from pathlib import Path
from unittest import mock

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / "weave_moe" / "costmodel" / "profiles"


# --------------------------------------------------------------------- cross-thread dist
class ThreadDist:
    """Real cross-thread ``all_gather_object`` with a barrier and per-rank call counts."""

    def __init__(self, world: int):
        self.world = int(world)
        self._bar = threading.Barrier(world)
        self._lock = threading.Lock()
        self._slots = [None] * world
        self.counts = [0] * world

    def all_gather_object(self, out, obj, group=None):
        rank = int(group.rank())
        with self._lock:
            self.counts[rank] += 1
            self._slots[rank] = obj
        self._bar.wait()
        for i in range(self.world):
            out[i] = self._slots[i]
        self._bar.wait()

    def snapshot(self):
        with self._lock:
            return list(self.counts)


def _group(world, rank):
    return types.SimpleNamespace(size=lambda: world, rank=lambda: rank)


# --------------------------------------------------------------------- P0-A: AMD lockstep
def _amd_double(rank, world, dist, buffer, registry):
    from weave_moe.backends.amd.runtime import AMDEP8Runtime

    rt = object.__new__(AMDEP8Runtime)
    rt.rank, rt.world = rank, world
    rt.group = _group(world, rank)
    rt.dist = dist
    rt.bench = types.SimpleNamespace(DEFAULT_SYMBOL="weave_ep8_entry")
    rt.buffer = buffer
    rt.registry = registry
    rt.spec = types.SimpleNamespace(experts=buffer.num_experts,
                                    intermediate=buffer.intermediate_hidden,
                                    hidden=buffer.hidden)
    rt._artifact_cache = {}
    rt._entry_cache = {}
    rt._profile_path_cache = {}
    rt._artifact_generation = 0
    rt._collective_key = None
    return rt


def _ep8_weight_pairs(rt):
    """Real-shaped CPU weight/scale pairs: prepare() validates both halves on every rank."""
    s = rt.spec
    g = s.experts // 8
    l1 = torch.zeros((g, 2 * s.intermediate, s.hidden), dtype=torch.uint8)
    l2 = torch.zeros((g, s.hidden, s.intermediate), dtype=torch.uint8)
    return ((l1, torch.ones((g, 2 * s.intermediate // 128, s.hidden // 128), dtype=torch.float32)),
            (l2, torch.ones((g, s.hidden // 128, s.intermediate // 128), dtype=torch.float32)))


def _gfx942_inner(rank, world, dist, tmp_path, *, empty_artifact=False, tokens=8):
    from weave_moe.backends.amd.runtime import Gfx942Ep8Buffer

    cap, H, K, E = 16, 256, 2, 16
    fp8 = getattr(torch, "float8_e4m3fnuz", torch.float8_e4m3fn)
    inner = object.__new__(Gfx942Ep8Buffer)
    inner.device = torch.device("cpu")
    inner.num_max_tokens_per_rank = cap
    inner.hidden, inner.num_topk, inner.num_experts = H, K, E
    inner.intermediate_hidden = H
    inner.model_name = "m"
    inner.x = torch.zeros((cap, H), dtype=fp8)
    inner.x_sf = torch.zeros((cap, H // 128), dtype=torch.float32)
    inner.topk_idx = torch.zeros((cap, K), dtype=torch.int32)
    inner.topk_weights = torch.zeros((cap, K), dtype=torch.float32)
    inner.group = _group(world, rank)
    inner.last_selection = None
    co = tmp_path / f"r{rank}.co"
    co.write_bytes(b"\x7fELF fake")
    artifact = {"co": str(co), "co_sha256": hashlib.sha256(co.read_bytes()).hexdigest(), "abi": "ep8-800B-v1",
                "symbol": "weave_ep8_entry"}
    inner.prebuilt = {} if empty_artifact else {(): artifact}

    def resolve_manual(model, env):
        return None if empty_artifact else artifact

    registry = types.SimpleNamespace(
        resolve_manual=resolve_manual,
        resolve_profile=lambda *a: None,
        ensure=lambda *a, **k: artifact,
    )
    inner.registry = registry
    inner._runtime = _amd_double(rank, world, dist, inner, registry)
    return inner


def _run_threads(world, fn):
    results = [None] * world
    errors = [None] * world

    def worker(rank):
        try:
            results[rank] = fn(rank)
        except Exception as exc:  # noqa: BLE001 - recorded per rank
            errors[rank] = exc

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads), "a rank hung in a collective (desync)"
    return results, errors


@pytest.mark.parametrize("total_error", [0, 1])
def test_amd_uneven_layout_on_published_artifact(tmp_path, total_error):
    from weave_moe.backends import nv
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG
    from weave_moe.mega.selector import Selection

    counts = (4, 0, 2, 3, 1, 0, 4, 1)
    world = len(counts)
    dist = ThreadDist(world)
    dist._bar = threading.Barrier(world, timeout=10)
    selection = Selection(config=COMPILED_DEFAULT_CONFIG, source="explicit")
    allocations = {}

    class Allocated(Exception):
        pass

    def call(rank):
        n = counts[rank]
        buf = _gfx942_inner(rank, world, dist, tmp_path, tokens=n)
        rt = buf._runtime
        key = rt._resolve_key(selection)
        rt._published = {key: (0, buf.prebuilt[()])}
        rt._weights = lambda *args: (None,) * 4
        rt._weight_key = rt._ctx_key = None
        rt.abi = rt.ep8_overlap_abi = rt.arena = rt.expert_map = None

        def allocate(**kwargs):
            allocations[rank] = (kwargs["t_local"], kwargs["capacity"],
                                 kwargs["final_output"].shape[0])
            raise Allocated

        rt.bench.allocate_ep8_general = allocate
        y = torch.empty((n, buf.hidden), dtype=torch.bfloat16)
        nv.weave_mega_moe(y, *_ep8_weight_pairs(rt), buf, mma_type="fp8xfp8",
                          tokens_uniform=False, num_global_tokens=sum(counts) + total_error)

    arch = nv._precision.GpuArch("cdna3", "gfx942")
    with mock.patch.object(nv._selector, "select_launch_config", return_value=selection), \
            mock.patch.object(nv._precision, "current_gpu_arch", return_value=arch):
        _, errors = _run_threads(world, call)

    if total_error:
        assert not allocations
        assert all("inconsistent token counts" in str(e) for e in errors), errors
        assert dist.counts == [1] * world
    else:
        assert all(isinstance(e, Allocated) for e in errors), errors
        assert dist.counts == [3] * world
        assert allocations == {i: (n, sum(counts), n) for i, n in enumerate(counts)}


@pytest.mark.parametrize("counts,expect_ok", [
    ((0, 4, 4, 4, 4, 4, 4, 4), True),   # single rank 0-token
    ((0, 0, 0, 2, 0, 3, 0, 0), True),   # multi rank 0-token
    ((0, 0, 0, 0, 0, 0, 0, 0), False),  # all ranks 0-token rejected uniformly
])
def test_amd_uneven_zero_token_edge_cases(tmp_path, counts, expect_ok):
    from weave_moe.backends import nv
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG
    from weave_moe.mega.selector import Selection

    world = len(counts)
    dist = ThreadDist(world)
    dist._bar = threading.Barrier(world, timeout=10)
    selection = Selection(config=COMPILED_DEFAULT_CONFIG, source="explicit")
    allocations = {}

    class Allocated(Exception):
        pass

    def call(rank):
        n = counts[rank]
        buf = _gfx942_inner(rank, world, dist, tmp_path, tokens=n)
        rt = buf._runtime
        rt._weights = lambda *args: (None,) * 4
        rt._weight_key = rt._ctx_key = None
        rt.abi = rt.ep8_overlap_abi = rt.arena = rt.expert_map = None

        def allocate(**kwargs):
            allocations[rank] = (kwargs["t_local"], kwargs["capacity"])
            raise Allocated

        rt.bench.allocate_ep8_general = allocate
        y = torch.empty((n, buf.hidden), dtype=torch.bfloat16)
        nv.weave_mega_moe(y, *_ep8_weight_pairs(rt), buf, mma_type="fp8xfp8",
                          tokens_uniform=False, num_global_tokens=max(0, sum(counts)))

    arch = nv._precision.GpuArch("cdna3", "gfx942")
    with mock.patch.object(nv._selector, "select_launch_config", return_value=selection), \
            mock.patch.object(nv._precision, "current_gpu_arch", return_value=arch):
        _, errors = _run_threads(world, call)

    if expect_ok:
        assert all(isinstance(e, Allocated) for e in errors), errors
        assert dist.counts == [3] * world
        cap = min(16, sum(counts))
        assert allocations == {i: (n, cap) for i, n in enumerate(counts)}
    else:
        assert not allocations
        assert all(isinstance(e, RuntimeError) for e in errors), errors
        assert dist.counts == [1] * world


def test_p0a_public_ops_empty_rank_raises_uniformly_on_all_eight(tmp_path):
    from weave_moe import ops
    from weave_moe.backends.amd import runtime as amd_rt
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG
    from weave_moe.mega.selector import Selection

    world = 8
    dist = ThreadDist(world)
    inners = [_gfx942_inner(r, world, dist, tmp_path, tokens=(0 if r == 1 else 8))
              for r in range(world)]
    bases = [ops.BaseSymmBuffer(inner, "gfx942", "fp8xfp8") for inner in inners]
    sel = Selection(config=COMPILED_DEFAULT_CONFIG, source="explicit")

    def fake_dispatch(y, l1, l2, sym_buffer, mma_type, **kwargs):
        return amd_rt.weave_mega_moe(y, l1, l2, sym_buffer._inner, sel)

    def call(rank):
        t = 0 if rank == 1 else 8
        x = torch.randn((t, 256), dtype=torch.bfloat16)
        idx = torch.zeros((t, 2), dtype=torch.int64)
        tw = torch.ones((t, 2), dtype=torch.float32)
        y = torch.empty((t, 256), dtype=torch.bfloat16)
        l1, l2 = _ep8_weight_pairs(inners[rank]._runtime)
        ops.weave_mega_moe(
            y, l1, l2, sym_buffer=bases[rank], mma_type="fp8xfp8",
            hidden_states=x, topk_idx=idx, topk_weights=tw,
            num_global_tokens=64, tokens_uniform=True, is_capturing=False)

    with mock.patch.object(ops, "_MEGA_DISPATCH", fake_dispatch):
        _res, errors = _run_threads(world, call)

    assert all(isinstance(e, RuntimeError) for e in errors), errors
    assert all("empty local token ranks" in str(e) for e in errors)
    assert dist.counts == [1] * world, dist.counts


def test_p0a_missing_post_build_artifact_raises_uniformly_after_three_collectives(tmp_path):
    from weave_moe.backends.amd import runtime as amd_rt
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG
    from weave_moe.mega.selector import Selection

    world = 8
    dist = ThreadDist(world)
    # rank 1 never resolves an artifact (prebuilt empty, resolve_manual -> None); the
    # other seven hit.  The build succeeds on rank 0 but rank 1 stays missing, so the
    # error must ride collective 3 and raise on ALL ranks (never [3,2,3,...]).
    inners = [_gfx942_inner(r, world, dist, tmp_path, empty_artifact=(r == 1))
              for r in range(world)]
    sel = Selection(config=COMPILED_DEFAULT_CONFIG, source="explicit")

    def call(rank):
        y = torch.empty((8, 256), dtype=torch.bfloat16)
        l1, l2 = _ep8_weight_pairs(inners[rank]._runtime)
        amd_rt.weave_mega_moe(y, l1, l2, inners[rank], sel)

    _res, errors = _run_threads(world, call)
    assert all(isinstance(e, RuntimeError) for e in errors), errors
    assert all("artifact resolution failed" in str(e) for e in errors)
    assert dist.counts == [3] * world, dist.counts


# --------------------------------------------------------------------- P0-B: explicit agreement
def test_p0b_post_warmup_explicit_config_change_never_diverges_collectives():
    from weave_moe.mega import agreement
    from weave_moe.mega.config import WeaveConfig

    world = 2
    dist = ThreadDist(world)
    bar = threading.Barrier(world)
    snap = {}

    def call(rank):
        buf = types.SimpleNamespace(group=_group(world, rank))
        cache = {}
        cfg = WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})
        # warmup: identical configs agree (one lockstep exchange each).
        agreement.agree_config(buf, "fp8xfp4", "explicit", cfg, cache,
                               kernel_base="v2", global_tokens=64)
        bar.wait()
        if rank == 0:
            snap["before"] = dist.snapshot()
        bar.wait()
        if rank == 1:
            cfg = WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "128:32:128"})
        try:
            agreement.agree_config(buf, "fp8xfp4", "explicit", cfg, cache,
                                   kernel_base="v2", global_tokens=64)
            return "no_raise"
        except RuntimeError:
            return "raised"

    with mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        results, errors = _run_threads(world, call)

    assert errors == [None, None], errors
    assert results == ["raised", "raised"], results
    after = dist.snapshot()
    delta = [after[r] - snap["before"][r] for r in range(world)]
    assert delta == [1, 1], (delta, after, snap["before"])
