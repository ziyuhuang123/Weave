"""8-thread CPU barrier tests for AMD EP8 unified collective-1/3 error exchange (Astra R8 PR 07)."""
from __future__ import annotations

import threading
import types
from unittest import mock

import pytest

torch = pytest.importorskip("torch")


class ThreadDist:
    """Real cross-thread all_gather_object with finite-timeout barrier & per-rank counts."""

    def __init__(self, world: int, timeout: float = 5.0):
        self.world = int(world)
        self._bar = threading.Barrier(world, timeout=timeout)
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


def _group(world: int, rank: int):
    return types.SimpleNamespace(size=lambda: world, rank=lambda: rank)


def _make_inner(rank: int, world: int, dist: ThreadDist, tmp_path, *,
                empty_artifact: bool = False, bad_key: bool = False):
    from weave_moe.mega.amd_ep8 import AMDEP8Runtime, Gfx942Ep8Buffer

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
    artifact = {"co": str(co), "co_sha256": "sha_identical", "abi": "ep8-800B-v1",
                "symbol": "weave_ep8_entry"}
    inner.prebuilt = {} if empty_artifact else {(): artifact}

    registry = types.SimpleNamespace(
        resolve_manual=lambda model, env: (None if empty_artifact else artifact),
        resolve_profile=lambda *a: None,
        ensure=lambda *a, **k: artifact,
    )
    inner.registry = registry

    rt = object.__new__(AMDEP8Runtime)
    rt.rank, rt.world = rank, world
    rt.group = _group(world, rank)
    rt.dist = dist
    rt.bench = types.SimpleNamespace(DEFAULT_SYMBOL="weave_ep8_entry")
    rt.buffer = inner
    rt.registry = registry
    rt._artifact_cache = {}
    rt._entry_cache = {}
    rt._profile_probe_cache = {}
    rt._profile_path_cache = {}
    rt._artifact_generation = 0
    rt._collective_key = None
    if bad_key:
        def _boom(_sel):
            raise ValueError("simulated local key error")
        rt._resolve_key = _boom
    inner._runtime = rt
    return inner


def _run_threads(world: int, fn):
    results = [None] * world
    errors = [None] * world

    def worker(r):
        try:
            results[r] = fn(r)
        except Exception as exc:  # noqa: BLE001
            errors[r] = exc

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert not any(t.is_alive() for t in threads), "rank hung in collective"
    return results, errors


def test_amd_ep8_single_rank_fp32_y_dtype_mismatch_raises_uniformly_no_hang(tmp_path):
    """Astra R8 counterexample: rank 1 passes FP32 y while 7 peers pass BF16 y -> [1]*8, 0 hangs."""
    from weave_moe.mega import amd_ep8
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG
    from weave_moe.mega.selector import Selection

    world = 8
    dist = ThreadDist(world)
    inners = [_make_inner(r, world, dist, tmp_path) for r in range(world)]
    sel = Selection(config=COMPILED_DEFAULT_CONFIG, source="explicit")

    def call(r):
        dtype = torch.float32 if r == 1 else torch.bfloat16
        y = torch.empty((8, 256), dtype=dtype)
        amd_ep8.weave_mega_moe(y, None, None, inners[r], sel)

    _res, errors = _run_threads(world, call)
    assert all(isinstance(e, RuntimeError) for e in errors), errors
    assert all("TypeError" in str(e) and "BF16" in str(e) for e in errors), errors
    assert dist.counts == [1] * world, dist.counts


def test_amd_ep8_empty_rank_raises_uniformly_on_all_eight(tmp_path):
    """Rank 1 has 0 local tokens via public ops -> all 8 ranks reject uniformly with [1]*8."""
    from weave_moe import ops
    from weave_moe.mega import amd_ep8
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG
    from weave_moe.mega.selector import Selection

    world = 8
    dist = ThreadDist(world)
    inners = [_make_inner(r, world, dist, tmp_path) for r in range(world)]
    bases = [ops.BaseSymmBuffer(inner, "gfx942", "fp8xfp8") for inner in inners]
    sel = Selection(config=COMPILED_DEFAULT_CONFIG, source="explicit")

    def fake_dispatch(y, l1, l2, sym_buffer, mma_type, **kwargs):
        return amd_ep8.weave_mega_moe(y, l1, l2, sym_buffer._inner, sel)

    def call(r):
        t = 0 if r == 1 else 8
        x = torch.randn((t, 256), dtype=torch.bfloat16)
        idx = torch.zeros((t, 2), dtype=torch.int64)
        tw = torch.ones((t, 2), dtype=torch.float32)
        y = torch.empty((t, 256), dtype=torch.bfloat16)
        ops.weave_mega_moe(
            y, None, None, sym_buffer=bases[r], mma_type="fp8xfp8",
            hidden_states=x, topk_idx=idx, topk_weights=tw,
            num_global_tokens=56, tokens_uniform=True, is_capturing=False)

    with mock.patch.object(ops, "_MEGA_DISPATCH", fake_dispatch):
        _res, errors = _run_threads(world, call)
    assert all(isinstance(e, RuntimeError) for e in errors), errors
    assert all("empty local token ranks [1]" in str(e) for e in errors), errors
    assert dist.counts == [1] * world, dist.counts


def test_amd_ep8_missing_post_build_artifact_raises_uniformly_after_3_collectives(tmp_path):
    """Rank 1 still misses artifact after rank 0 build -> all 8 ranks raise after [3]*8 collectives."""
    from weave_moe.mega import amd_ep8
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG
    from weave_moe.mega.selector import Selection

    world = 8
    dist = ThreadDist(world)
    inners = [_make_inner(r, world, dist, tmp_path, empty_artifact=(r == 1)) for r in range(world)]
    sel = Selection(config=COMPILED_DEFAULT_CONFIG, source="explicit")

    def call(r):
        y = torch.empty((8, 256), dtype=torch.bfloat16)
        amd_ep8.weave_mega_moe(y, None, None, inners[r], sel)

    _res, errors = _run_threads(world, call)
    assert all(isinstance(e, RuntimeError) for e in errors), errors
    assert all("artifact resolution failed" in str(e) for e in errors), errors
    assert dist.counts == [3] * world, dist.counts


def test_amd_ep8_single_rank_resolve_key_error_raises_uniformly_after_1_collective(tmp_path):
    """Rank 1 raises inside _resolve_key -> all 8 ranks reject uniformly with [1]*8."""
    from weave_moe.mega import amd_ep8
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG
    from weave_moe.mega.selector import Selection

    world = 8
    dist = ThreadDist(world)
    inners = [_make_inner(r, world, dist, tmp_path, bad_key=(r == 1)) for r in range(world)]
    sel = Selection(config=COMPILED_DEFAULT_CONFIG, source="explicit")

    def call(r):
        y = torch.empty((8, 256), dtype=torch.bfloat16)
        amd_ep8.weave_mega_moe(y, None, None, inners[r], sel)

    _res, errors = _run_threads(world, call)
    assert all(isinstance(e, RuntimeError) for e in errors), errors
    assert all("simulated local key error" in str(e) for e in errors), errors
    assert dist.counts == [1] * world, dist.counts


def test_amd_ep8_lockstep_resolve_success_runs_3_collectives_identically(tmp_path):
    """All 8 valid ranks execute exact [3]*8 lockstep collectives and agree on artifact SHA."""
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG
    from weave_moe.mega.selector import Selection

    world = 8
    dist = ThreadDist(world)
    inners = [_make_inner(r, world, dist, tmp_path) for r in range(world)]
    sel = Selection(config=COMPILED_DEFAULT_CONFIG, source="explicit")

    results, errors = _run_threads(world, lambda r: inners[r]._runtime._resolve(sel, local_tokens=8))
    assert errors == [None] * world, errors
    assert all(res["co_sha256"] == "sha_identical" for res in results)
    assert dist.counts == [3] * world, dist.counts
