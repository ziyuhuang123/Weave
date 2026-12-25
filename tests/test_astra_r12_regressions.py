"""Astra Round 12 regressions: final 6-item WS1 closure (CPU-only).

Covers:
  1. P0-1 AMD EP8 local-conversion / prebuilt content-SHA sync (hint validation,
     non-positive S, 0-dim y, and same-length/same-mtime .co content swap).
  2. P0-2 NV eager type-safe site identity, uneven-token eager restoration,
     collective-safe verify_pins() and capture metadata collision guards.
  3. Stock-SGLang import compatibility + accurate comment.
  4. P1-1 verify_pkg profile kind / precision / kernel_base / finite legacy terms.
  5. P1-3/P1-4 recursive research-script guard + exact private-CD allowlist.
  6. P1-5 authoritative 39-profile/core-module verify_dist + accurate comments.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import threading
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_astra_r10_regressions as r10  # noqa: E402


def _verify_pkg():
    spec = importlib.util.spec_from_file_location(
        "verify_pkg_r12", ROOT / "tools" / "ci" / "verify_pkg.py")
    vp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vp)
    return vp


# =========================================================================== P0-1
def test_p0_1_invalid_num_global_tokens_is_collective_safe_in_selector(tmp_path):
    """Rank 1's non-int hint must ride the payload, not raise before all_gather."""
    from weave_moe import ops
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG

    world = 8
    dist, inners, bases, selectors = r10._amd_harness(tmp_path, world)
    l1, l2 = r10._ep8_weight_pairs()
    dispatch = r10._amd_dispatch(inners, selectors, (l1, l2))

    def call(rank):
        x = torch.randn((8, r10.H_AMD), dtype=torch.bfloat16)
        idx = torch.zeros((8, r10.K_AMD), dtype=torch.int64)
        tw = torch.ones((8, r10.K_AMD), dtype=torch.float32)
        y = torch.empty((8, r10.H_AMD), dtype=torch.bfloat16)
        ops.weave_mega_moe(
            y, l1, l2, sym_buffer=bases[rank], mma_type="fp8xfp8",
            hidden_states=x, topk_idx=idx, topk_weights=tw,
            num_global_tokens="x" if rank == 1 else 64,
            tokens_uniform=False, is_capturing=False,
            config=COMPILED_DEFAULT_CONFIG, site=0)

    with mock.patch.object(ops, "_MEGA_DISPATCH", dispatch), \
            mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        _res, errors = r10._run_threads(world, call)

    assert r10._broken(errors) == 0, errors
    assert all(isinstance(e, RuntimeError) for e in errors), errors
    assert all("num_global_tokens" in str(e) or "differs across ranks" in str(e)
               for e in errors), errors
    # Rejected by the selector's one lockstep collective; never reaches runtime/_weights.
    assert dist.counts == [1] * world, dist.counts


@pytest.mark.parametrize("case", ["str", "bool", "zero_all", "neg_all"])
def test_p0_1_ops_local_error_defers_invalid_or_nonpositive_hint(tmp_path, case):
    """AMD ops must hand invalid/bool/S<=0 hints to runtime round-1 before _weights."""
    from weave_moe import ops
    from weave_moe.costmodel.selector import Selection
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG

    world = 8
    dist, inners, bases, _selectors = r10._amd_harness(tmp_path, world)
    l1, l2 = r10._ep8_weight_pairs()

    def defer_dispatch(y, l1_, l2_, sym_buffer, mma_type, **kwargs):
        rank = int(sym_buffer._inner.group.rank())
        selection = Selection(config=COMPILED_DEFAULT_CONFIG, source="explicit")
        return inners[rank].runtime.launch(
            y, l1_, l2_, selection, artifact=inners[rank].prebuilt[()],
            local_error=kwargs.get("_amd_local_error"))

    def call(rank):
        x = torch.randn((8, r10.H_AMD), dtype=torch.bfloat16)
        idx = torch.zeros((8, r10.K_AMD), dtype=torch.int64)
        tw = torch.ones((8, r10.K_AMD), dtype=torch.float32)
        y = torch.empty((8, r10.H_AMD), dtype=torch.bfloat16)
        if case == "str":
            hint = "x" if rank == 1 else 64
        elif case == "bool":
            hint = True if rank == 1 else 64
        elif case == "zero_all":
            hint = 0
        else:
            hint = -32
        ops.weave_mega_moe(
            y, l1, l2, sym_buffer=bases[rank], mma_type="fp8xfp8",
            hidden_states=x, topk_idx=idx, topk_weights=tw,
            num_global_tokens=hint, tokens_uniform=False, is_capturing=False,
            config=COMPILED_DEFAULT_CONFIG, site=0)

    with mock.patch.object(ops, "_MEGA_DISPATCH", defer_dispatch), \
            mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        _res, errors = r10._run_threads(world, call)

    assert r10._broken(errors) == 0, errors
    assert all(isinstance(e, RuntimeError) for e in errors), errors
    assert all("rejected on all ranks" in str(e) for e in errors), errors
    assert all("num_global_tokens" in str(e) for e in errors), errors
    # Only the single round-1 status exchange; _weights was never entered.
    assert dist.counts == [1] * world, dist.counts


@pytest.mark.parametrize("hint", [0, -4, True])
def test_p0_1_nonpositive_s_is_rejected_uniformly_even_when_all_agree(tmp_path, hint):
    """S<=0/bool on every rank must fail in the eager lockstep before _weights."""
    from weave_moe.costmodel.selector import RuntimeSelector
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG

    world = 4
    dist = r10.ThreadDist(world)
    selectors = [RuntimeSelector(startup_env=r10._amd_env()) for _ in range(world)]

    class Buf:
        def __init__(self, rank):
            self.group = r10._group(world, rank)

    bufs = [Buf(r) for r in range(world)]

    def call(rank):
        selectors[rank].select(
            bufs[rank], 16, "fp8xfp4", site=0, config=COMPILED_DEFAULT_CONFIG,
            num_global_tokens=hint, is_capturing=False)

    with mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        _res, errors = r10._run_threads(world, call)

    assert r10._broken(errors) == 0, errors
    assert all(isinstance(e, RuntimeError) for e in errors), errors
    assert all("num_global_tokens" in str(e) for e in errors), errors
    assert dist.counts == [1] * world, dist.counts


def test_p0_1_coerce_global_tokens_rules():
    from weave_moe.mega.agreement import coerce_global_tokens

    assert coerce_global_tokens(None) == (None, None)
    assert coerce_global_tokens(64) == (64, None)
    assert coerce_global_tokens("64") == (64, None)
    assert coerce_global_tokens(64.0) == (64, None)
    for bad in (True, False, "x", "64.5", 0, -8, 64.5, float("inf"), float("nan")):
        val, err = coerce_global_tokens(bad)
        assert val is None and err and "num_global_tokens" in err, (bad, val, err)


@pytest.mark.parametrize("tokens_uniform", [False, True])
def test_p0_1_zero_dim_y_on_one_rank_joins_round_one_sync(tmp_path, tokens_uniform):
    """A 0-dim y on rank 1 must not IndexError before the collective round-1 sync."""
    from weave_moe import ops
    from weave_moe.backends.amd import runtime as amd_rt
    from weave_moe.costmodel import selector as selmod
    from weave_moe.mega import weave_mega_moe as real_mega
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG

    world = 8
    dist, inners, bases, selectors = r10._amd_harness(tmp_path, world)
    l1, l2 = r10._ep8_weight_pairs()
    tl = threading.local()

    def route_select(sym_buffer, num_tokens, mma_type, **kwargs):
        rank = int(sym_buffer.group.rank())
        return selectors[rank].select(sym_buffer, num_tokens, mma_type, **kwargs)

    def route_selector():
        return selectors[getattr(tl, "rank", 0)]

    def fake_amd_entry(y, l1_, l2_, buffer, selection, **kwargs):
        local_error = kwargs.pop("_amd_local_error", None)
        return buffer.runtime.prepare(
            y, l1_, l2_, selection, artifact=buffer.prebuilt[()],
            local_error=local_error)

    def call(rank):
        tl.rank = rank
        x = torch.randn((8, r10.H_AMD), dtype=torch.bfloat16)
        idx = torch.zeros((8, r10.K_AMD), dtype=torch.int64)
        tw = torch.ones((8, r10.K_AMD), dtype=torch.float32)
        y = (torch.empty((), dtype=torch.bfloat16) if rank == 1 else
             torch.empty((8, r10.H_AMD), dtype=torch.bfloat16))
        ops.weave_mega_moe(
            y, l1, l2, sym_buffer=bases[rank], mma_type="fp8xfp8",
            hidden_states=x, topk_idx=idx, topk_weights=tw,
            num_global_tokens=64, tokens_uniform=tokens_uniform,
            is_capturing=False, config=COMPILED_DEFAULT_CONFIG, site=0)

    with mock.patch.object(ops, "_MEGA_DISPATCH", real_mega), \
            mock.patch.object(amd_rt, "weave_mega_moe", fake_amd_entry), \
            mock.patch.object(selmod, "select_launch_config", route_select), \
            mock.patch.object(selmod, "get_runtime_selector", route_selector), \
            mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        _res, errors = r10._run_threads(world, call)

    assert r10._broken(errors) == 0, errors
    assert all(isinstance(e, RuntimeError) for e in errors), errors
    assert all("rejected on all ranks" in str(e) for e in errors), errors
    assert all("at least 1-D" in str(e) for e in errors), errors
    # Selector lockstep (1) + AMD round-1 status exchange (1); never reaches _weights.
    assert dist.counts == [2] * world, dist.counts


def test_p0_1_prebuilt_artifact_content_sha_mismatch_rejects_round_one(tmp_path):
    """Same-length / restored-mtime .co content swap on rank 1 fails at round 1."""
    from weave_moe import ops
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG

    world = 8
    dist, inners, bases, selectors = r10._amd_harness(tmp_path, world)
    l1, l2 = r10._ep8_weight_pairs()
    dispatch = r10._amd_dispatch(inners, selectors, (l1, l2), prebuilt=True)

    co1 = Path(inners[1].prebuilt[()]["co"])
    old_stat = co1.stat()
    old_bytes = co1.read_bytes()
    assert len(old_bytes) > 1
    co1.write_bytes(bytes([old_bytes[0] ^ 0x20]) + old_bytes[1:])
    os.utime(co1, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
    new_stat = co1.stat()
    assert new_stat.st_size == old_stat.st_size
    assert new_stat.st_mtime_ns == old_stat.st_mtime_ns

    def call(rank):
        x = torch.randn((8, r10.H_AMD), dtype=torch.bfloat16)
        idx = torch.zeros((8, r10.K_AMD), dtype=torch.int64)
        tw = torch.ones((8, r10.K_AMD), dtype=torch.float32)
        y = torch.empty((8, r10.H_AMD), dtype=torch.bfloat16)
        ops.weave_mega_moe(
            y, l1, l2, sym_buffer=bases[rank], mma_type="fp8xfp8",
            hidden_states=x, topk_idx=idx, topk_weights=tw,
            num_global_tokens=64, tokens_uniform=False, is_capturing=False,
            config=COMPILED_DEFAULT_CONFIG, site=0)

    with mock.patch.object(ops, "_MEGA_DISPATCH", dispatch), \
            mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        _res, errors = r10._run_threads(world, call)

    assert r10._broken(errors) == 0, errors
    assert all(isinstance(e, RuntimeError) for e in errors), errors
    assert all("rejected on all ranks" in str(e) for e in errors), errors
    assert all("SHA256 mismatch" in str(e) for e in errors), errors
    # Selector lockstep (1) + caller-artifact round-1 exchange (1); no _weights.
    assert dist.counts == [2] * world, dist.counts
