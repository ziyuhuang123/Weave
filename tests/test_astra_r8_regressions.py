"""Astra Round 8 regressions: surgical closures for every remaining P0/P1 finding.

Every test is CPU-only (no GPU, no compiled ``_C``, no SGLang install) and fails on
the pre-fix tree.  The tests mirror the exact counterexamples from
``ASTRA_R8_AUDIT.md``.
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
PROFILES = ROOT / "weave_moe" / "costmodel" / "profiles"


# --------------------------------------------------------------------------- helpers
class ThreadDist:
    """Real cross-thread ``all_gather_object`` with a barrier and per-rank counts."""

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


def _gfx942_inner(rank, world, dist, tmp_path, *, tokens=8):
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
    inner.prebuilt = {(): artifact}
    registry = types.SimpleNamespace(
        resolve_manual=lambda model, env: artifact,
        resolve_profile=lambda *a: None,
        ensure=lambda *a, **k: artifact,
    )
    inner.registry = registry
    from weave_moe.backends.amd.runtime import AMDEP8Runtime

    rt = object.__new__(AMDEP8Runtime)
    rt.rank, rt.world = rank, world
    rt.group = _group(world, rank)
    rt.dist = dist
    rt.bench = types.SimpleNamespace(DEFAULT_SYMBOL="weave_ep8_entry")
    rt.buffer = inner
    rt.registry = registry
    rt.spec = types.SimpleNamespace(experts=E, intermediate=inner.intermediate_hidden, hidden=H)
    rt._artifact_cache = {}
    rt._entry_cache = {}
    rt._profile_path_cache = {}
    rt._artifact_generation = 0
    rt._collective_key = None
    inner._runtime = rt
    return inner


def _ep8_weight_pairs(rt):
    """Real-shaped CPU weight/scale pairs: prepare() validates both halves on every rank."""
    s = rt.spec
    g = s.experts // 8
    l1 = torch.zeros((g, 2 * s.intermediate, s.hidden), dtype=torch.uint8)
    l2 = torch.zeros((g, s.hidden, s.intermediate), dtype=torch.uint8)
    return ((l1, torch.ones((g, 2 * s.intermediate // 128, s.hidden // 128), dtype=torch.float32)),
            (l2, torch.ones((g, s.hidden // 128, s.intermediate // 128), dtype=torch.float32)))


# --------------------------------------------------------------------------- P0-A
def test_p0a_rank1_fp32_y_rejects_uniformly_after_two_collectives(tmp_path):
    """rank 1's local FP32-y validation error rides selector lockstep + _resolve c1."""
    from weave_moe import ops
    from weave_moe.backends.amd import runtime as amd_rt
    from weave_moe.costmodel.selector import RuntimeSelector
    from weave_moe.mega import config as cfgmod
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG

    world = 8
    dist = ThreadDist(world)
    inners = [_gfx942_inner(r, world, dist, tmp_path) for r in range(world)]
    bases = [ops.BaseSymmBuffer(inner, "gfx942", "fp8xfp8") for inner in inners]
    env = cfgmod.StartupEnv(costmodel_enabled=False, costmodel_lag=0)
    selectors = [RuntimeSelector(startup_env=env) for _ in range(world)]

    def fake_dispatch(y, l1, l2, sym_buffer, mma_type, **kwargs):
        selection = selectors[int(sym_buffer._inner.group.rank())].select(
            sym_buffer, int(y.shape[0]), mma_type,
            site=kwargs.get("site"), config=kwargs.get("config"),
            num_global_tokens=kwargs.get("num_global_tokens"),
            is_capturing=kwargs.get("is_capturing"))
        return amd_rt.weave_mega_moe(y, l1, l2, sym_buffer._inner, selection)

    def call(rank):
        x = torch.randn((8, 256), dtype=torch.bfloat16)
        idx = torch.zeros((8, 2), dtype=torch.int64)
        tw = torch.ones((8, 2), dtype=torch.float32)
        y = torch.empty((8, 256), dtype=torch.float32 if rank == 1 else torch.bfloat16)
        l1, l2 = _ep8_weight_pairs(inners[rank]._runtime)
        ops.weave_mega_moe(
            y, l1, l2, sym_buffer=bases[rank], mma_type="fp8xfp8",
            hidden_states=x, topk_idx=idx, topk_weights=tw,
            num_global_tokens=64, tokens_uniform=True, is_capturing=False,
            config=COMPILED_DEFAULT_CONFIG, site=0)

    with mock.patch.object(ops, "_MEGA_DISPATCH", fake_dispatch), \
            mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        _res, errors = _run_threads(world, call)

    assert all(isinstance(e, RuntimeError) for e in errors), errors
    assert all("bfloat16" in str(e).lower() or "bf16" in str(e).lower() for e in errors), errors
    assert dist.counts == [2] * world, dist.counts


# --------------------------------------------------------------------------- P0-B
class _SelBuf:
    def __init__(self, world, rank):
        self.group = _group(world, rank)


def _selector_env():
    from weave_moe.mega import config as cfgmod
    return cfgmod.StartupEnv(costmodel_enabled=False, costmodel_lag=0)


def test_p0b_lockstep_mode_plan_s_agreement_six_steps_no_deadlock():
    """All six Astra R8 §4.2 steps: [1,1], [1,1], [1,1], [2,2], [1,1], [1,1]."""
    from weave_moe.costmodel.selector import RuntimeSelector
    from weave_moe.mega import config as cfgmod

    world = 2
    dist = ThreadDist(world)
    bar = threading.Barrier(world)
    cfg_a = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})
    cfg_b = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "128:32:128"})

    def call(rank):
        s = RuntimeSelector(startup_env=_selector_env())
        buf = _SelBuf(world, rank)
        recs = []

        def step(config=None, s_global=None, rank_override=None):
            before = dist.counts[rank]
            outcome = None
            try:
                sel = s.select(buf, 16, "fp8xfp4", site=0, config=config,
                               num_global_tokens=s_global, is_capturing=False)
                outcome = ("ok", sel.source, cfgmod.WeaveConfig.from_env(
                    sel.config.to_env_dict()).cache_key() if sel.config else "none")
            except RuntimeError as exc:
                outcome = ("raised", str(exc))
            after = dist.counts[rank]
            recs.append((after - before, outcome))
            bar.wait()

        # 1 explicit A / explicit A -> one lockstep exchange each, PASS
        step(config=cfg_a, s_global=64)
        # 2 explicit A / explicit B -> [1,1] uniform reject
        step(config=cfg_a if rank == 0 else cfg_b, s_global=64)
        # 3 explicit A S=64 / S=128 -> [1,1] uniform reject
        step(config=cfg_a, s_global=64 if rank == 0 else 128)
        # 4 auto first call -> [2,2] (plan agreement + lockstep mode/plan/S)
        step(config=None, s_global=64)
        # 5 auto cache hit -> [1,1]
        step(config=None, s_global=64)
        # 6 rank0 auto cache hit vs rank1 explicit A -> [1,1] uniform reject
        step(config=None if rank == 0 else cfg_a, s_global=64)
        return recs

    with mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        results, errors = _run_threads(world, call)

    assert errors == [None, None], errors
    deltas = [[r[0] for r in recs] for recs in results]
    outcomes = [[r[1] for r in recs] for recs in results]
    assert deltas[0] == [1, 1, 1, 2, 1, 1], deltas
    assert deltas[1] == [1, 1, 1, 2, 1, 1], deltas
    # step 1, 4, 5 succeed; steps 2, 3, 6 reject uniformly on BOTH ranks
    for r in range(world):
        assert outcomes[r][0][0] == "ok", outcomes[r][0]
        assert outcomes[r][3][0] == "ok" and outcomes[r][4][0] == "ok", outcomes[r]
        for idx in (1, 2, 5):
            assert outcomes[r][idx][0] == "raised", (r, idx, outcomes[r][idx])
            assert "differs across ranks" in outcomes[r][idx][1]


def test_p0b_graph_capture_verifies_pinned_site_bucket_precision_config_s():
    from weave_moe.costmodel.selector import RuntimeSelector
    from weave_moe.mega import config as cfgmod

    s = RuntimeSelector(startup_env=_selector_env())
    buf = _SelBuf(1, 0)
    # Warm up the exact tuple: site=1, bucket=16, precision=fp8xfp4, S=64.
    warm = s.select(buf, 16, "fp8xfp4", site=1, num_global_tokens=64, is_capturing=False)
    pinned = s.select(buf, 16, "fp8xfp4", site=1, num_global_tokens=64, is_capturing=True)
    assert pinned.source == "graph_pinned"
    assert pinned.config == warm.config

    with pytest.raises(RuntimeError, match="pinned selection"):
        s.select(buf, 32, "fp8xfp4", site=1, num_global_tokens=64, is_capturing=True)
    with pytest.raises(RuntimeError, match="pinned selection"):
        s.select(buf, 16, "fp8xfp8", site=1, num_global_tokens=64, is_capturing=True)
    with pytest.raises(RuntimeError, match="pinned selection"):
        s.select(buf, 16, "fp8xfp4", site=1, num_global_tokens=128, is_capturing=True)
    other = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "96:16"})
    with pytest.raises(RuntimeError, match="pinned selection"):
        s.select(buf, 16, "fp8xfp4", site=1, num_global_tokens=64, config=other,
                 is_capturing=True)
    # Explicit pin with a bound tuple is verified as well.
    s.pin(buf, warm.config, site=7, bucket=16, precision="fp8xfp4", num_global_tokens=64)
    s.verify_pins(buf)
    assert s.select(buf, 16, "fp8xfp4", site=7, num_global_tokens=64,
                    is_capturing=True).source == "graph_pinned"
    with pytest.raises(RuntimeError, match="pinned selection"):
        s.select(buf, 8, "fp8xfp4", site=7, num_global_tokens=32, is_capturing=True)


# --------------------------------------------------------------------------- P0-C
def _precompile_buf_stub():
    import weave_moe.backends.nv as nv

    buf = object.__new__(nv.SymmBuffer)
    buf.mma_type = "fp8xfp4"
    buf.kernel_base = "v2"
    buf.buffer = types.SimpleNamespace(device="cpu")
    buf.handle = types.SimpleNamespace(buffer_ptrs=[0])
    buf.group = _group(1, 0)
    buf.num_max_tokens_per_rank = 16
    buf.num_experts, buf.num_topk = 16, 2
    buf.hidden, buf.intermediate_hidden = 256, 128
    buf.recipe = (1, 1, 32)
    buf.num_ring_tokens = None
    buf.topk_idx = types.SimpleNamespace(device="cpu")
    return buf


def _fake_precompile_torch():
    return types.SimpleNamespace(
        bfloat16="bfloat16", Tensor=type("Tensor", (), {}),
        empty=lambda shape, dtype=None, device=None: types.SimpleNamespace(shape=shape),
        cuda=types.SimpleNamespace(set_device=lambda dev: None))


def test_p0c_missing_getter_fails_closed_with_zero_compile_calls():
    import weave_moe.backends.nv as nv
    from weave_moe.mega.config import WeaveConfig

    buf = _precompile_buf_stub()
    compile_calls = []
    guard_calls = []
    fake_C = types.SimpleNamespace(
        set_thread_compile_only=lambda enabled: guard_calls.append(bool(enabled)),
        # Legacy alias present but the required getter missing: must still fail closed.
        thread_compile_only_enabled=lambda: True,
        fp8_fp4_mega_moe=lambda *a, **k: compile_calls.append(1),
    )
    with mock.patch.object(nv, "_C", fake_C), \
            mock.patch.object(nv, "torch", _fake_precompile_torch()), \
            mock.patch.object(nv, "selectable_variant_configs",
                              lambda sb, mode: {"a": WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})}), \
            mock.patch.object(nv._precision, "current_gpu_arch", lambda *a, **k: "sm100"), \
            mock.patch.object(nv._precision, "resolve_weave_precision", lambda *a, **k: "fp8xfp4"):
        with pytest.raises(RuntimeError, match="get_thread_compile_only"):
            nv.precompile_mega_moe_variants(buf, None, None, mma_type="fp8xfp4",
                                            precision_mode="fp8xfp4", max_workers=1)
    assert compile_calls == [], "missing getter must fail before any compile call"
    assert guard_calls == [], "missing getter must not even toggle the C++ guard"


def test_p0c_nested_finally_restores_python_tls_when_cpp_restore_raises():
    import weave_moe.backends.nv as nv
    from weave_moe.mega.config import WeaveConfig

    buf = _precompile_buf_stub()
    calls = []
    state = {"on": False}

    def setter(v):
        calls.append(bool(v))
        if bool(v):
            state["on"] = True
        else:
            raise OSError("restore failed")

    fake_C = types.SimpleNamespace(
        set_thread_compile_only=setter,
        get_thread_compile_only=lambda: state["on"],
        fp8_fp4_mega_moe=lambda *a, **k: None,
    )
    nv._PRECOMPILE_TLS.active = False
    try:
        with mock.patch.object(nv, "_C", fake_C), \
                mock.patch.object(nv, "torch", _fake_precompile_torch()), \
                mock.patch.object(nv, "selectable_variant_configs",
                                  lambda sb, mode: {"a": WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})}), \
                mock.patch.object(nv._precision, "current_gpu_arch", lambda *a, **k: "sm100"), \
                mock.patch.object(nv._precision, "resolve_weave_precision", lambda *a, **k: "fp8xfp4"):
            with pytest.raises((OSError, RuntimeError)):
                nv.precompile_mega_moe_variants(buf, None, None, mma_type="fp8xfp4",
                                                precision_mode="fp8xfp4", max_workers=1)
        assert calls == [True, False], calls
        assert getattr(nv._PRECOMPILE_TLS, "active", False) is False
    finally:
        nv._PRECOMPILE_TLS.active = False
