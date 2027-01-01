"""Astra Round 10 regressions (part 2): P0-2 selector lockstep, P0-3 rows ABI, P0-4 layer scan."""
from __future__ import annotations

import json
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


# --------------------------------------------------------------------------- P0-2
class _SelBuf:
    def __init__(self, world, rank):
        self.group = _group(world, rank)


def _sel_env():
    from weave_moe.mega import config as cfgmod
    return cfgmod.StartupEnv(costmodel_enabled=False, costmodel_lag=0)


def test_p0_2_warmed_site_captures_and_unwarmed_site_is_refused():
    from weave_moe.costmodel.selector import RuntimeSelector

    s = RuntimeSelector(startup_env=_sel_env())
    buf = _SelBuf(1, 0)
    s.select(buf, 32, "fp8xfp4", site=1, num_global_tokens=64, is_capturing=False)
    got = s.select(buf, 32, "fp8xfp4", site=1, num_global_tokens=64, is_capturing=True)
    assert got.source == "graph_pinned"
    with pytest.raises(RuntimeError, match="No pinned selection for this capture site"):
        s.select(buf, 32, "fp8xfp4", site=2, num_global_tokens=64, is_capturing=True)


def test_p0_2_two_rank_site_divergence_is_blocked_with_zero_collectives():
    """R10 §4.2: rank0 site=1 (graph_pinned) vs rank1 site=2 (compiled_default)."""
    from weave_moe.costmodel.selector import RuntimeSelector

    world = 2
    dist = ThreadDist(world)
    bar = threading.Barrier(world)

    def call(rank):
        s = RuntimeSelector(startup_env=_sel_env())
        buf = _SelBuf(world, rank)
        s.select(buf, 32, "fp8xfp4", site=1, num_global_tokens=64, is_capturing=False)
        bar.wait(timeout=15)
        before = dist.counts[rank]
        site = 1 if rank == 0 else 2
        try:
            sel = s.select(buf, 32, "fp8xfp4", site=site, num_global_tokens=64,
                           is_capturing=True)
            outcome = ("ok", sel.source)
        except RuntimeError as exc:
            outcome = ("raised", str(exc))
        return outcome, dist.counts[rank] - before

    with mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        results, errors = _run_threads(world, call)

    assert errors == [None, None], errors
    assert _broken(errors) == 0
    assert results[0][0][0] == "ok" and results[0][0][1] == "graph_pinned", results[0]
    assert results[1][0][0] == "raised", results[1]
    assert "No pinned selection for this capture site" in results[1][0][1]
    assert [r[1] for r in results] == [0, 0], results


@pytest.mark.parametrize("missing", ["bucket", "precision", "S"])
def test_p0_2_incomplete_pin_is_rejected(missing):
    from weave_moe.costmodel.selector import RuntimeSelector
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG

    s = RuntimeSelector(startup_env=_sel_env())
    buf = _SelBuf(1, 0)
    kw = dict(site=1, bucket=32, precision="fp8xfp4", num_global_tokens=64)
    kw.pop("num_global_tokens" if missing == "S" else missing)
    with pytest.raises(RuntimeError, match="Incomplete graph selection metadata"):
        s.pin(buf, COMPILED_DEFAULT_CONFIG, **kw)


def test_p0_2_six_eager_lockstep_steps_and_capture_collective_counts():
    """R10 §4.1/§4.2: eager deltas stay [1,1,1,2,1,1]; capture adds [0,0]."""
    from weave_moe.costmodel.selector import RuntimeSelector
    from weave_moe.mega import config as cfgmod

    world = 2
    dist = ThreadDist(world)
    bar = threading.Barrier(world)
    cfg_a = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})
    cfg_b = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "128:32:128"})

    def call(rank):
        s = RuntimeSelector(startup_env=_sel_env())
        buf = _SelBuf(world, rank)
        deltas = []

        def step(config=None, s_global=64):
            before = dist.counts[rank]
            try:
                s.select(buf, 16, "fp8xfp4", site=0, config=config,
                         num_global_tokens=s_global, is_capturing=False)
            except RuntimeError:
                pass
            deltas.append(dist.counts[rank] - before)
            bar.wait(timeout=15)

        step(config=cfg_a)
        step(config=cfg_a if rank == 0 else cfg_b)
        step(config=cfg_a, s_global=64 if rank == 0 else 128)
        step(config=None)
        step(config=None)
        step(config=None if rank == 0 else cfg_a)
        # Warm site=1 identically on both ranks, then capture it.
        s.select(buf, 32, "fp8xfp4", site=1, num_global_tokens=64, is_capturing=False)
        bar.wait(timeout=15)
        before = dist.counts[rank]
        sel = s.select(buf, 32, "fp8xfp4", site=1, num_global_tokens=64, is_capturing=True)
        return deltas, dist.counts[rank] - before, sel.source

    with mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        results, errors = _run_threads(world, call)

    assert errors == [None, None], errors
    for r in range(world):
        assert results[r][0] == [1, 1, 1, 2, 1, 1], results[r]
        assert results[r][2] == "graph_pinned", results[r]
    assert [results[r][1] for r in range(world)] == [0, 0], results


# --------------------------------------------------------------------------- P0-3
def _loaded_for(hwid, ep, mma, kb, env, *, experts=256, topk=8, hidden=2048, inter=512):
    from weave_moe.costmodel import explain as ex, model as cm
    from weave_moe.mega import planload as pl

    class _Buf:
        pass

    _Buf.num_experts, _Buf.num_topk = experts, topk
    _Buf.hidden, _Buf.intermediate_hidden = hidden, inter
    _Buf.num_shared_experts, _Buf.num_max_tokens_per_rank = 0, 128
    _Buf.group = types.SimpleNamespace(size=staticmethod(lambda e=ep: e))

    hw = ex._fingerprint_from_l0(
        json.loads(cm.resolve_hw_profile_path(hwid).read_text()), ep)
    loaded, _ = pl.hwmodel_plan(env, hw, _Buf(), mma, kb, threading.Lock(), {})
    assert loaded is not None
    return loaded


H20 = ("sm90_nvidia_h20_78sm_ep2", 2), ("sm90_nvidia_h20_78sm_ep4", 4)
MI308X = ("gfx942_amd_instinct_mi308x_80cu_ep8", 8)


def _vec(i, ep):
    return [((i * 7 + j * 13) % 11) for j in range(256)] + [0] * (2 * ep)


def test_p0_3_legacy_cpp_short_rows_fall_back_to_the_python_reduction(tmp_path):
    """R10 §6.2: a 8+n_bm native row must never be published as the 18+n_bm ABI."""
    import torch
    from weave_moe.costmodel import model as cm
    from weave_moe.mega import config as cfgmod, features as ft

    env = cfgmod.StartupEnv(costmodel_enabled=True, costmodel_dir=str(tmp_path))
    checked = 0
    cpp_calls = [0]
    for hwid, ep in (*H20, MI308X):
        loaded = _loaded_for(hwid, ep, "fp8xfp8", "v1", env)
        table = loaded.hwmodel["table"]
        bms = tuple(cm._distinct_bms(loaded.hwmodel["variants"]))
        epr = 256 // ep
        real_reduce = ft._CPP_REDUCE
        for i in range(108):
            vec = _vec(i, ep)
            tvec = torch.tensor(vec, dtype=torch.int32)
            with mock.patch.object(ft, "_CPP_REDUCE", None):
                full = ft.reduce_routing_vec(tvec, 256, ep, bms)
            assert all(len(r) == 18 + len(bms) for r in full)
            short = [list(r[:8 + len(bms)]) for r in full]

            def legacy_reduce(cpu_vec, num_experts, world, bm_list, _short=short):
                cpp_calls[0] += 1
                return [list(r) for r in _short]

            with mock.patch.object(ft, "_CPP_REDUCE", legacy_reduce):
                got = ft.reduce_routing_vec(tvec, 256, ep, bms)
            assert got == full, (hwid, i, "short native rows were published")
            ref = cm.select_hw_table_vec(table, vec, 256, ep)
            out = cm.select_hw_table_rows(table, got, hists=vec[:256], hist_epr=epr)
            assert out[0] == ref[0], (hwid, i, out, ref)
            assert _bits(out[1]) == _bits(ref[1]), (hwid, i, out[1], ref[1])
            assert _bits(out[2]) == _bits(ref[2]), (hwid, i)
            checked += 1
        assert real_reduce is ft._CPP_REDUCE
    assert checked == 324, checked
    assert cpp_calls[0] == 324, ("the legacy _CPP_REDUCE stub was never exercised", cpp_calls)


def test_p0_3_truncated_by_one_rows_are_rejected_everywhere(tmp_path):
    """R10 §6.3: equal-width truncation must not re-derive a smaller n_bm."""
    from weave_moe.costmodel import model as cm
    from weave_moe.mega import config as cfgmod, features as ft

    env = cfgmod.StartupEnv(costmodel_enabled=True, costmodel_dir=str(tmp_path))
    sb = fixed = tiered = 0
    for hwid, ep in (*H20, MI308X):
        loaded = _loaded_for(hwid, ep, "fp8xfp8", "v1", env)
        table = loaded.hwmodel["table"]
        bms = tuple(cm._distinct_bms(loaded.hwmodel["variants"]))
        epr = 256 // ep
        is_sb = type(table).__name__ == "SbTable"
        for i in range(108):
            vec = _vec(i, ep)
            rows = ft.reduce_routing_vec(vec, 256, ep, bms)
            bad = [list(r[:-1]) for r in rows]
            with pytest.raises(ValueError, match="width"):
                cm.select_hw_table_rows(table, bad, hists=vec[:256], hist_epr=epr)
            if is_sb:
                sb += 1
            elif getattr(table, "layout", "") == "tiered5":
                tiered += 1
            else:
                fixed += 1
    assert (sb, tiered) == (216, 108), (sb, tiered, fixed)


def test_p0_3_wrong_world_rows_and_hists_are_rejected(tmp_path):
    """R10 §6.4: rows[:-1] + hists[:-epr] with the ORIGINAL hist_epr."""
    from weave_moe.costmodel import model as cm
    from weave_moe.mega import config as cfgmod, features as ft

    env = cfgmod.StartupEnv(costmodel_enabled=True, costmodel_dir=str(tmp_path))
    seen = 0
    for hwid, ep in (*H20, MI308X):
        loaded = _loaded_for(hwid, ep, "fp8xfp8", "v1", env)
        table = loaded.hwmodel["table"]
        bms = tuple(cm._distinct_bms(loaded.hwmodel["variants"]))
        epr = 256 // ep
        for i in range(108):
            vec = _vec(i, ep)
            rows = ft.reduce_routing_vec(vec, 256, ep, bms)
            with pytest.raises(ValueError, match="world"):
                cm.select_hw_table_rows(table, rows[:-1], hists=vec[:256 - epr],
                                        hist_epr=epr)
            seen += 1
    assert seen == 324, seen


def test_p0_3_sb_table_packs_n_bm_and_never_infers_it(tmp_path):
    from weave_moe.costmodel import model as cm
    from weave_moe.mega import config as cfgmod

    env = cfgmod.StartupEnv(costmodel_enabled=True, costmodel_dir=str(tmp_path))
    for hwid, ep in H20:
        loaded = _loaded_for(hwid, ep, "fp8xfp8", "v1", env)
        table = loaded.hwmodel["table"]
        assert type(table).__name__ == "SbTable"
        assert table.n_bm == len(cm._distinct_bms(loaded.hwmodel["variants"]))
        assert table.n_bm > 0


def test_p0_3_cpp_plan_accum_publishes_the_full_18_plus_n_bm_layout():
    """Static ABI check: the C++ reducer must mirror features.py column for column."""
    src = (ROOT / "csrc" / "nv" / "apis" / "routing_features.hpp").read_text(encoding="utf-8")
    assert '#include "../../common/routing_plan.hpp"' in src
    src += (ROOT / "csrc" / "common" / "routing_plan.hpp").read_text(encoding="utf-8")
    assert "const size_t cols = 18 + n_bm;" in src
    assert "const size_t cols = 8 + n_bm;" not in src
    for needle in ("full_tiers[5]", "full_firsts[5]", "cap_tiers[5]", "cap_firsts[5]",
                   "out[8 + n_bm + static_cast<size_t>(t)] = tiers[t];",
                   "out[13 + n_bm + static_cast<size_t>(t)] = firsts[t];"):
        assert needle in src, needle
    # cap64 switch and the ascending tier thresholds must match features.py exactly.
    py = (ROOT / "weave_moe" / "mega" / "features.py").read_text(encoding="utf-8")
    assert "if wsum < 2560:" in py and "wsum < 2560" in src


# --------------------------------------------------------------------------- P0-4
def _moe_layer(prec, weights, *, runner_backend=None, layer_id=0):
    cfg = types.SimpleNamespace(top_k=8, activation="swiglu")
    m = types.SimpleNamespace(
        num_experts=256, hidden_size=2048, intermediate_size_per_partition=512,
        moe_runner_config=cfg, layer_id=layer_id,
        _weave_precision=prec, _weave_weights=weights,
    )
    if runner_backend is not None:
        m.quant_method = types.SimpleNamespace(
            runner=types.SimpleNamespace(runner_backend=runner_backend))
    return m


def test_p0_4_real_triton_runner_with_unconverted_weights_is_skipped():
    from integrations.sglang.weave_moe_backend import _scan_model_layers

    triton = types.SimpleNamespace(is_weave=lambda: False, value="triton")
    m = _moe_layer(None, None, runner_backend=triton)
    assert _scan_model_layers(m) == []


def test_p0_4_precision_marker_without_converted_weights_is_refused():
    from integrations.sglang.weave_moe_backend import _scan_model_layers

    weave = types.SimpleNamespace(is_weave=lambda: True, value="weave")
    for m in (_moe_layer("bf16", None),
              _moe_layer("bf16", None, runner_backend=weave)):
        with pytest.raises(ValueError, match="prepare_moe_weights_for_weave"):
            _scan_model_layers(m)


def test_p0_4_transformed_mixed_precision_layers_still_get_two_pools():
    from integrations.sglang.weave_moe_backend import _scan_model_layers

    weave = types.SimpleNamespace(is_weave=lambda: True, value="weave")
    w8 = types.SimpleNamespace(precision_mode="fp8xfp8")
    wbf = types.SimpleNamespace(precision_mode="bf16")
    layers = [_moe_layer("fp8xfp8", w8, runner_backend=weave, layer_id=0),
              _moe_layer("bf16", wbf, runner_backend=weave, layer_id=1)]
    model = types.SimpleNamespace(modules=lambda: layers)
    out = _scan_model_layers(model)
    assert [c["precision_mode"] for c in out] == ["fp8xfp8", "bf16"]
    keys = {(c["num_experts"], c["hidden_size"], c["intermediate_size"],
             c["num_topk"], c["precision_mode"]) for c in out}
    assert len(keys) == 2, keys
