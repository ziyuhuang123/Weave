"""Astra Round 10 regressions: the eight remaining P0/P1 findings, closed.

Every test is CPU-only (no GPU, no compiled ``_C``, no SGLang install) and fails on
the pre-fix tree.  The counterexamples mirror ``ASTRA_R10_AUDIT.md`` §3.2, §4.2,
§5.2, §6.2-6.4, §7.2, §8.1, §11.1 and §11.2.
"""
from __future__ import annotations

import hashlib
import struct
import threading
import types
from pathlib import Path
from unittest import mock

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _lockstep_debug_mode(monkeypatch):
    """Opt this module into per-step cross-rank lockstep checking (debug mode).

    These regressions exercise the per-step lockstep protocol (every eager call
    exchanges mode/plan/S across ranks).  Since R15 that protocol is opt-in via
    ``WEAVE_LOCKSTEP_VERIFY=1``; the production default issues zero per-step
    collectives (see test_entry_overhead_contracts.py / test_amd_ep8_host_caching.py).
    Selectors read the flag at construction, and every test here builds its own.
    """
    monkeypatch.setenv("WEAVE_LOCKSTEP_VERIFY", "1")


def _bits(x):
    return struct.pack("<d", float(x))


# --------------------------------------------------------------------------- helpers
class ThreadDist:
    """Real cross-thread ``all_gather_object`` with a FINITE barrier wait.

    A rank that exits before its peers' gather must surface as BrokenBarrierError
    (counted by the test), never as an unbounded hang.
    """

    def __init__(self, world: int, timeout: float = 15.0):
        self.world = int(world)
        self.timeout = float(timeout)
        self._bar = threading.Barrier(world)
        self._lock = threading.Lock()
        self._slots = [None] * world
        self.counts = [0] * world

    def all_gather_object(self, out, obj, group=None):
        rank = int(group.rank())
        with self._lock:
            self.counts[rank] += 1
            self._slots[rank] = obj
        self._bar.wait(timeout=self.timeout)
        for i in range(self.world):
            out[i] = self._slots[i]
        self._bar.wait(timeout=self.timeout)


def _group(world, rank):
    return types.SimpleNamespace(size=lambda: world, rank=lambda: rank)


def _run_threads(world, fn, join_timeout=60):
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
        t.join(timeout=join_timeout)
    assert not any(t.is_alive() for t in threads), "a rank hung in a collective (desync)"
    return results, errors


def _broken(errors):
    return sum(isinstance(e, threading.BrokenBarrierError) for e in errors)


# Reduced expert count keeps the CPU weight doubles small; H=2048 is the real
# Qwen3.5-35B hidden width so the (8, 2047) output-width counterexample is exact.
E_AMD, K_AMD, H_AMD, I_AMD, CAP_AMD = 32, 8, 2048, 512, 16


def _gfx942_inner(rank, world, dist, tmp_path, *, empty_artifact=False):
    from weave_moe.backends.amd.runtime import AMDEP8Runtime, Gfx942Ep8Buffer

    fp8 = getattr(torch, "float8_e4m3fnuz", torch.float8_e4m3fn)
    inner = object.__new__(Gfx942Ep8Buffer)
    inner.device = torch.device("cpu")
    inner.num_max_tokens_per_rank = CAP_AMD
    inner.hidden, inner.num_topk, inner.num_experts = H_AMD, K_AMD, E_AMD
    inner.intermediate_hidden = I_AMD
    inner.model_name = "m"
    inner.x = torch.zeros((CAP_AMD, H_AMD), dtype=fp8)
    inner.x_sf = torch.zeros((CAP_AMD, H_AMD // 128), dtype=torch.float32)
    inner.topk_idx = torch.zeros((CAP_AMD, K_AMD), dtype=torch.int32)
    inner.topk_weights = torch.zeros((CAP_AMD, K_AMD), dtype=torch.float32)
    inner.group = _group(world, rank)
    inner.last_selection = None
    co = tmp_path / f"r{rank}.co"
    co.write_bytes(b"\x7fELF fake")
    artifact = {"co": str(co), "co_sha256": hashlib.sha256(co.read_bytes()).hexdigest(), "abi": "ep8-800B-v1",
                "symbol": "weave_ep8_entry"}
    inner.prebuilt = {} if empty_artifact else {(): artifact}
    registry = types.SimpleNamespace(
        resolve_manual=lambda model, env: None if empty_artifact else artifact,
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
    rt.spec = types.SimpleNamespace(experts=E_AMD, intermediate=I_AMD, hidden=H_AMD)
    rt._artifact_cache = {}
    rt._entry_cache = {}
    rt._profile_path_cache = {}
    rt._artifact_generation = 0
    rt._collective_key = None
    inner._runtime = rt
    return inner


def _ep8_weight_pairs():
    """One real-shaped CPU weight/scale pair set, shared read-only by all 8 ranks."""
    g = E_AMD // 8
    l1 = torch.zeros((g, 2 * I_AMD, H_AMD), dtype=torch.uint8)
    l2 = torch.zeros((g, H_AMD, I_AMD), dtype=torch.uint8)
    return ((l1, torch.ones((g, 2 * I_AMD // 128, H_AMD // 128), dtype=torch.float32)),
            (l2, torch.ones((g, H_AMD // 128, I_AMD // 128), dtype=torch.float32)))


def _amd_env():
    from weave_moe.mega import config as cfgmod
    return cfgmod.StartupEnv(costmodel_enabled=False, costmodel_lag=0)


def _amd_harness(tmp_path, world=8, empty_artifact_ranks=()):
    from weave_moe import ops
    from weave_moe.costmodel.selector import RuntimeSelector

    dist = ThreadDist(world)
    inners = [_gfx942_inner(r, world, dist, tmp_path,
                            empty_artifact=(r in empty_artifact_ranks))
              for r in range(world)]
    bases = [ops.BaseSymmBuffer(inner, "gfx942", "fp8xfp8") for inner in inners]
    selectors = [RuntimeSelector(startup_env=_amd_env()) for _ in range(world)]
    return dist, inners, bases, selectors


def _amd_dispatch(inners, selectors, weights, *, prebuilt=False):
    """Public-entry stand-in: real RuntimeSelector lockstep + real AMD dispatch."""
    from weave_moe.backends.amd import runtime as amd_rt

    def fake_dispatch(y, l1, l2, sym_buffer, mma_type, **kwargs):
        rank = int(sym_buffer._inner.group.rank())
        selection = selectors[rank].select(
            sym_buffer, int(y.shape[0]), mma_type,
            site=kwargs.get("site"), config=kwargs.get("config"),
            num_global_tokens=kwargs.get("num_global_tokens"),
            tokens_uniform=kwargs.get("tokens_uniform"),
            is_capturing=kwargs.get("is_capturing"))
        extra = {k: v for k, v in kwargs.items()
                 if k in ("activation", "activation_clamp", "fast_math", "_amd_local_error")}
        if prebuilt:
            return inners[rank].runtime.launch(
                y, l1, l2, selection, artifact=inners[rank].prebuilt[()],
                local_error=extra.pop("_amd_local_error", None))
        return amd_rt.weave_mega_moe(y, l1, l2, sym_buffer._inner, selection, **extra)

    return fake_dispatch


# --------------------------------------------------------------------------- P0-1
@pytest.mark.parametrize("case", ["fp32_y", "zero_token", "missing_artifact", "resolve_key"])
def test_p0_1_original_four_counterexamples_stay_uniform(tmp_path, case):
    """R10 §3.1: the four R8 counterexamples keep their exact collective counts."""
    from weave_moe import ops
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG

    world = 8
    empty = (1,) if case == "missing_artifact" else ()
    dist, inners, bases, selectors = _amd_harness(tmp_path, world, empty)
    l1, l2 = _ep8_weight_pairs()
    dispatch = _amd_dispatch(inners, selectors, (l1, l2))

    if case == "resolve_key":
        real_key = type(inners[1].runtime)._resolve_key

        def bad_key(self, selection):
            if self.rank == 1:
                raise RuntimeError("injected _resolve_key failure")
            return real_key(self, selection)

        key_patch = mock.patch.object(type(inners[1].runtime), "_resolve_key", bad_key)
    else:
        key_patch = mock.patch.object(ops, "_MEGA_DISPATCH", dispatch)

    def call(rank):
        t = 0 if (case == "zero_token" and rank == 1) else 8
        x = torch.randn((t, H_AMD), dtype=torch.bfloat16)
        idx = torch.zeros((t, K_AMD), dtype=torch.int64)
        tw = torch.ones((t, K_AMD), dtype=torch.float32)
        dt = torch.float32 if (case == "fp32_y" and rank == 1) else torch.bfloat16
        y = torch.empty((t, H_AMD), dtype=dt)
        ops.weave_mega_moe(
            y, l1, l2, sym_buffer=bases[rank], mma_type="fp8xfp8",
            hidden_states=x, topk_idx=idx, topk_weights=tw,
            num_global_tokens=64, tokens_uniform=True, is_capturing=False,
            config=COMPILED_DEFAULT_CONFIG, site=0)

    with mock.patch.object(ops, "_MEGA_DISPATCH", dispatch), key_patch, \
            mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        _res, errors = _run_threads(world, call)

    assert _broken(errors) == 0, errors
    assert all(isinstance(e, RuntimeError) for e in errors), errors
    # zero_token now rejects one step earlier in the eager lockstep because the R11
    # P0-2 payload binds the site and token bucket; the other cases keep their counts.
    expected = 4 if case == "missing_artifact" else (1 if case == "zero_token" else 2)
    assert dist.counts == [expected] * world, (case, dist.counts)


@pytest.mark.parametrize("case", ["y_width_2047", "activation_clamp", "l2_weights_none"])
def test_p0_1_new_rank_local_defects_reject_on_all_eight(tmp_path, case):
    """R10 §3.2: staging width, unsupported argument and a missing weight half.

    Pre-fix these produced [1,0,1,...] / [2,1,2,...] with 7 BrokenBarrierErrors, or
    let 7 ranks reach native context allocation.  All must now be [2]*8.
    """
    from weave_moe import ops
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG

    world = 8
    dist, inners, bases, selectors = _amd_harness(tmp_path, world)
    l1, l2 = _ep8_weight_pairs()
    dispatch = _amd_dispatch(inners, selectors, (l1, l2))

    def call(rank):
        bad = rank == 1
        x = torch.randn((8, H_AMD), dtype=torch.bfloat16)
        idx = torch.zeros((8, K_AMD), dtype=torch.int64)
        tw = torch.ones((8, K_AMD), dtype=torch.float32)
        width = (H_AMD - 1) if (bad and case == "y_width_2047") else H_AMD
        y = torch.empty((8, width), dtype=torch.bfloat16)
        kwargs = {}
        if bad and case == "activation_clamp":
            kwargs["activation_clamp"] = 1.5
        use_l2 = None if (bad and case == "l2_weights_none") else l2
        ops.weave_mega_moe(
            y, l1, use_l2, sym_buffer=bases[rank], mma_type="fp8xfp8",
            hidden_states=x, topk_idx=idx, topk_weights=tw,
            num_global_tokens=64, tokens_uniform=True, is_capturing=False,
            config=COMPILED_DEFAULT_CONFIG, site=0, **kwargs)

    with mock.patch.object(ops, "_MEGA_DISPATCH", dispatch), \
            mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        _res, errors = _run_threads(world, call)

    assert _broken(errors) == 0, errors
    assert all(isinstance(e, RuntimeError) for e in errors), errors
    assert dist.counts == [2] * world, (case, dist.counts)


def test_p0_1_prebuilt_artifact_local_error_rejects_uniformly(tmp_path):
    """A caller-supplied artifact must exchange status before any rank-local raise."""
    from weave_moe import ops
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG

    world = 8
    dist, inners, bases, selectors = _amd_harness(tmp_path, world)
    l1, l2 = _ep8_weight_pairs()
    dispatch = _amd_dispatch(inners, selectors, (l1, l2), prebuilt=True)

    def call(rank):
        width = (H_AMD - 1) if rank == 1 else H_AMD
        x = torch.randn((8, H_AMD), dtype=torch.bfloat16)
        idx = torch.zeros((8, K_AMD), dtype=torch.int64)
        tw = torch.ones((8, K_AMD), dtype=torch.float32)
        y = torch.empty((8, width), dtype=torch.bfloat16)
        ops.weave_mega_moe(
            y, l1, l2, sym_buffer=bases[rank], mma_type="fp8xfp8",
            hidden_states=x, topk_idx=idx, topk_weights=tw,
            num_global_tokens=64, tokens_uniform=True, is_capturing=False,
            config=COMPILED_DEFAULT_CONFIG, site=0)

    with mock.patch.object(ops, "_MEGA_DISPATCH", dispatch), \
            mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        _res, errors = _run_threads(world, call)

    assert _broken(errors) == 0, errors
    assert all(isinstance(e, RuntimeError) for e in errors), errors
    assert len(set(dist.counts)) == 1, dist.counts
