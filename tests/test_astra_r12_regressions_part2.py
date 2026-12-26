"""Astra Round 12 regressions (part 2): P0-2 site identity/lockstep and item-3 SGLang import compatibility."""
from __future__ import annotations

import importlib.util
import sys
import threading
import types
from pathlib import Path
from unittest import mock

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_astra_r10_regressions as r10  # noqa: E402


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


# =========================================================================== P0-2
class _UnevenBuf:
    def __init__(self, topk, rank, world, mma_type="fp8xfp8"):
        self.topk_idx = torch.tensor(topk, dtype=torch.int64).reshape(len(topk), 2)
        self.num_experts, self.num_topk = 8, 2
        self.hidden, self.intermediate_hidden = 64, 32
        self.num_shared_experts = 0
        self.num_max_tokens_per_rank = 4096
        self.group = r10._group(world, rank)
        self.mma_type = mma_type
        self.last_selection = None


def test_p0_2_uneven_token_eager_lockstep_passes_with_real_cross_rank_gather():
    """tokens=[96,64,32,64], S=256, tokens_uniform=False: all 4 ranks reach dispatch."""
    from weave_moe.backends import nv
    from weave_moe.costmodel import selector as selmod
    from weave_moe.costmodel.selector import RuntimeSelector
    from weave_moe.mega import config as cfgmod
    from weave_moe.mega import weave_mega_moe as real_mega

    world = 4
    tokens = [96, 64, 32, 64]
    dist = r10.ThreadDist(world)
    env = cfgmod.StartupEnv(costmodel_enabled=False, costmodel_lag=0)
    selectors = [RuntimeSelector(startup_env=env) for _ in range(world)]
    bufs = [_UnevenBuf([[0, 1]] * t, r, world) for r, t in enumerate(tokens)]
    tl = threading.local()
    dispatched = [None] * world
    dispatch_configs = [None] * world

    def route_select(sym_buffer, num_tokens, mma_type, **kwargs):
        rank = int(sym_buffer.group.rank())
        return selectors[rank].select(sym_buffer, num_tokens, mma_type, **kwargs)

    def route_selector():
        return selectors[getattr(tl, "rank", 0)]

    def fake_dispatch(mode, y, l1, l2, sym_buffer, launch_cfg, kwargs):
        rank = int(sym_buffer.group.rank())
        dispatched[rank] = True
        dispatch_configs[rank] = launch_cfg.cache_key()
        return y

    def call(rank):
        tl.rank = rank
        y = torch.empty((tokens[rank], 64), dtype=torch.bfloat16)
        real_mega(y, "L1", "L2", bufs[rank], mma_type="fp8xfp8", site=0,
                  num_global_tokens=256, tokens_uniform=False, is_capturing=False)

    with mock.patch.object(nv, "SymmBuffer", _UnevenBuf), \
            mock.patch.object(nv, "SM90SymmBuffer", _UnevenBuf), \
            mock.patch.object(nv, "_weave_dispatch", fake_dispatch), \
            mock.patch.object(selmod, "select_launch_config", route_select), \
            mock.patch.object(selmod, "get_runtime_selector", route_selector), \
            mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        _res, errors = r10._run_threads(world, call)

    assert all(e is None for e in errors), errors
    assert dispatched == [True] * world
    assert len(set(dispatch_configs)) == 1, dispatch_configs
    assert len(set(dist.counts)) == 1, dist.counts
    assert dist.counts[0] >= 2, dist.counts  # agree + lockstep, real gather


def test_p0_2_site_type_collision_is_rejected_uniformly():
    from weave_moe.costmodel.selector import RuntimeSelector
    from weave_moe.mega.agreement import site_identity
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG

    assert site_identity(10) == "builtins.int:10"
    assert site_identity("10") == "builtins.str:'10'"
    assert site_identity(None) == "builtins.NoneType:None"
    assert site_identity(1) != site_identity(True)

    world = 2
    dist = r10.ThreadDist(world)
    selectors = [RuntimeSelector(startup_env=r10._amd_env()) for _ in range(world)]

    class Buf:
        def __init__(self, rank):
            self.group = r10._group(world, rank)

    bufs = [Buf(r) for r in range(world)]

    def call(rank):
        selectors[rank].select(
            bufs[rank], 16, "fp8xfp4", site=10 if rank == 0 else "10",
            config=COMPILED_DEFAULT_CONFIG, num_global_tokens=64,
            is_capturing=False)

    with mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        _res, errors = r10._run_threads(world, call)

    assert r10._broken(errors) == 0, errors
    assert all(isinstance(e, RuntimeError) for e in errors), errors
    assert all("site=" in str(e) for e in errors), errors
    assert dist.counts == [1, 1], dist.counts


@pytest.mark.parametrize("missing_mode", ["no_state", "empty_pins"])
def test_p0_2_verify_pins_missing_state_is_collective_safe(missing_mode):
    """A rank without buffer state/pins still joins the gather and rejects uniformly."""
    from weave_moe.costmodel.selector import RuntimeSelector
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG

    world = 2
    dist = r10.ThreadDist(world)
    selectors = [RuntimeSelector(startup_env=r10._amd_env()) for _ in range(world)]

    class Buf:
        def __init__(self, rank):
            self.group = r10._group(world, rank)

    bufs = [Buf(r) for r in range(world)]
    selectors[0].pin(bufs[0], COMPILED_DEFAULT_CONFIG, site=3, bucket=16,
                     precision="fp8xfp4", num_global_tokens=64)
    if missing_mode == "empty_pins":
        selectors[1]._get_buffer_state(bufs[1], create=True)

    def call(rank):
        selectors[rank].verify_pins(bufs[rank])

    with mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        _res, errors = r10._run_threads(world, call)

    assert r10._broken(errors) == 0, errors
    assert all(isinstance(e, RuntimeError) for e in errors), errors
    if missing_mode == "no_state":
        assert all("no pinned sites" in str(e) for e in errors), errors
    else:
        assert all("differ across ranks" in str(e) for e in errors), errors
    assert dist.counts == [1, 1], dist.counts


def test_p0_2_capture_rejects_site_type_collision():
    """Pinned site 1 must not accept capture site True (Python 1 == True trap)."""
    from weave_moe.costmodel.selector import RuntimeSelector
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG

    class Buf:
        def __init__(self):
            self.group = r10._group(1, 0)

    buf = Buf()
    sel = RuntimeSelector(startup_env=r10._amd_env())
    sel.pin(buf, COMPILED_DEFAULT_CONFIG, site=1, bucket=16,
            precision="fp8xfp4", num_global_tokens=64)
    sel.verify_pins(buf)
    with pytest.raises(RuntimeError, match="site"):
        sel.select(buf, 16, "fp8xfp4", site=True, num_global_tokens=64,
                   is_capturing=True)

    sel.pin(buf, COMPILED_DEFAULT_CONFIG, site=10, bucket=16,
            precision="fp8xfp4", num_global_tokens=64)
    sel.verify_pins(buf)
    with pytest.raises(RuntimeError, match="site"):
        sel.select(buf, 16, "fp8xfp4", site="10", num_global_tokens=64,
                   is_capturing=True)


# =========================================================================== Item 3
def _load_weave_backend_with_fake_sglang(module_name, *, old_stock):
    calls = []
    registered = []

    class MoeQuantInfo:
        pass

    class MoeRunnerConfig:
        pass

    class DispatchOutput:
        pass

    class StandardCombineInput:
        pass

    base = types.ModuleType("sglang.srt.layers.moe.moe_runner.base")
    base.__path__ = []
    base.MoeQuantInfo = MoeQuantInfo
    base.MoeRunnerConfig = MoeRunnerConfig
    if old_stock:
        def register_fused_func(a, b):
            calls.append((a, b))
            raise ValueError("No MoeA2ABackend member for value weave")
    else:
        def register_fused_func(a, b):
            calls.append((a, b))
            def deco(fn):
                registered.append(fn)
                return fn
            return deco
    base.register_fused_func = register_fused_func

    tok = types.ModuleType("sglang.srt.layers.moe.token_dispatcher")
    tok.__path__ = []
    tok.DispatchOutput = DispatchOutput
    tok.StandardCombineInput = StandardCombineInput

    mods = {}
    for name in ("sglang", "sglang.srt", "sglang.srt.layers",
                 "sglang.srt.layers.moe", "sglang.srt.layers.moe.moe_runner"):
        m = types.ModuleType(name)
        m.__path__ = []
        mods[name] = m
    mods["sglang.srt.layers.moe.moe_runner.base"] = base
    mods["sglang.srt.layers.moe.token_dispatcher"] = tok

    path = ROOT / "integrations" / "sglang" / "weave_moe_backend.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    try:
        with mock.patch.dict(sys.modules, mods):
            spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(module_name, None)
    return mod, calls, registered


def test_item3_old_stock_sglang_import_does_not_crash():
    mod, calls, registered = _load_weave_backend_with_fake_sglang(
        "weave_moe_backend_r12_old", old_stock=True)
    assert mod._HAS_SGLANG is True
    assert calls == [("weave", "weave")]
    assert registered == []
    assert callable(mod.run_weave_moe_fused)


def test_item3_weave_enabled_sglang_registers_fused_func():
    mod, calls, registered = _load_weave_backend_with_fake_sglang(
        "weave_moe_backend_r12_new", old_stock=False)
    assert calls == [("weave", "weave")]
    assert len(registered) == 1
    assert mod.run_weave_moe_fused is registered[0]
