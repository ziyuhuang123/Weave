"""Check EP8 reset ordering without a GPU or process group."""

import sys
import types
from types import SimpleNamespace as NS

import pytest

from weave_moe.backends.amd._runtime_exec_helpers import _RuntimeExec

_ENV = "WEAVE_AMD_PREPARE_BARRIER"


class FakeDist:
    class ReduceOp:
        SUM = "sum"

    def __init__(self, backend, events):
        self.backend, self.events = backend, events

    def get_backend(self, group=None):
        return self.backend

    def all_reduce(self, tensor, op=None, group=None, async_op=False):
        self.events.append(("fence", tensor, op, group, async_op))


class _Torch(types.ModuleType):
    def __init__(self):
        super().__init__("torch")
        self.int32 = "int32"
        self.zeros_calls = 0

    def zeros(self, shape, dtype=None, device=None):
        self.zeros_calls += 1
        return object()


@pytest.fixture
def fake_torch(monkeypatch):
    torch = _Torch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.delenv(_ENV, raising=False)
    return torch


def _rt(torch, backend="nccl", regions=False):
    events = []
    rt = _RuntimeExec()
    rt.buffer = NS(device="dev")
    rt.group = object()
    rt.dist = FakeDist(backend, events)
    rt._stream_reset = rt.dist.get_backend(rt.group) == "nccl"
    rt._barrier_token = None
    rt.pool = NS()
    if regions:
        rt.pool.zero_regions = lambda *args: events.append(("regions", args))

    def reset(in_stream, zero_fn=None):
        events.append(("reset", in_stream))
        if zero_fn is not None:
            zero_fn("ptrs", "sizes", 2, "stream")

    rt._entry = {"zero_regions_fn": object()} if regions else None
    rt._ctx = {"sync_ptrs": object() if regions else None, "zero_sync_only": reset}
    return rt, events


def _kinds(events):
    return [event[0] for event in events]


@pytest.mark.parametrize("override", [None, "0"])
def test_reset_surrounded_by_stream_dependencies(fake_torch, monkeypatch, override):
    if override is not None:
        monkeypatch.setenv(_ENV, override)
    rt, events = _rt(fake_torch)
    run = rt._run_zero_sync
    run()
    token = rt._barrier_token
    run()
    assert _kinds(events) == ["fence", "reset", "fence"] * 2
    assert [event[1] for event in events if event[0] == "reset"] == [True, True]
    fences = [event for event in events if event[0] == "fence"]
    assert all(event[1] is token and not event[4] for event in fences)
    assert all(event[2] is FakeDist.ReduceOp.SUM and event[3] is rt.group
               for event in fences)
    assert fake_torch.zeros_calls == 1


def test_zero_regions_reset_runs_between_fences(fake_torch):
    rt, events = _rt(fake_torch, regions=True)
    rt._run_zero_sync()
    assert _kinds(events) == ["fence", "reset", "regions", "fence"]
    args = events[2][1]
    assert args[0] is rt._entry
    assert args[1:] == ("ptrs", "sizes", 2, "stream")


@pytest.mark.parametrize("backend,env", [
    ("nccl", "1"), ("gloo", None), ("gloo", "0")
])
def test_legacy_and_host_backends_keep_blocking_reset(fake_torch, monkeypatch, backend, env):
    if env is not None:
        monkeypatch.setenv(_ENV, env)
    rt, events = _rt(fake_torch, backend)
    rt._run_zero_sync()
    assert events == [("reset", False)]
    assert fake_torch.zeros_calls == 0


def test_validation_failure_precedes_resolution_and_stream_fences(fake_torch, monkeypatch):
    rt, events = _rt(fake_torch)
    order = []

    def invalid(*args):
        order.append("validate")
        raise TypeError("bad output")

    def resolve(*args, **kwargs):
        order.append("resolve")
        raise RuntimeError("rejected")

    monkeypatch.setattr(rt, "_validate_io", invalid)
    monkeypatch.setattr(rt, "_resolve", resolve)
    monkeypatch.setattr(rt, "_run_zero_sync", lambda: order.append("reset"))
    with pytest.raises(RuntimeError, match="rejected"):
        rt.prepare(object(), None, None, object())
    assert order == ["validate", "resolve"]
    assert events == []


class _NativeWork:
    def __init__(self, group, index):
        self.group = group
        self.index = index
        self.wait_calls = 0

    def wait(self):
        self.wait_calls += 1
        self.group.events.append(("wait", self))
        if self.group.failure == "wait" and self.index == self.group.fail_at:
            raise self.group.error


class _NativeProcessGroup:
    def __init__(self, events, failure=None, fail_at=1):
        self.events = events
        self.failure = failure
        self.fail_at = fail_at
        self.error = RuntimeError(f"{failure} boom")
        self.allreduce_calls = 0
        self.works = []

    def allreduce(self, tensors, opts):
        self.allreduce_calls += 1
        self.events.append(("native", tensors, opts))
        if self.failure == "allreduce" and self.allreduce_calls == self.fail_at:
            raise self.error
        work = _NativeWork(self, self.allreduce_calls)
        self.works.append(work)
        return work


class _NativeDist:
    class ReduceOp:
        SUM = "sum"

    class AllreduceOptions:
        asyncOp = True

    ProcessGroup = _NativeProcessGroup

    def __init__(self, events):
        self.events = events
        self.fallback_calls = 0

    def all_reduce(self, tensor, op=None, group=None, async_op=False):
        self.fallback_calls += 1
        self.events.append(("fallback", tensor, op, group, async_op))


def _native_rt(fake_torch, failure=None, fail_at=1):
    rt, events = _rt(fake_torch)
    dist = _NativeDist(events)
    group = dist.ProcessGroup(events, failure=failure, fail_at=fail_at)
    rt.dist = dist
    rt.group = group
    return rt, dist, group, events


def test_native_pg_reset_reuses_options_and_waits_around_reset(fake_torch):
    rt, dist, group, events = _native_rt(fake_torch)
    run = rt._run_zero_sync
    run()
    token = rt._barrier_token
    run()

    assert _kinds(events) == ["native", "wait", "reset", "native", "wait"] * 2
    native = [event for event in events if event[0] == "native"]
    opts = rt._reset_opts
    assert len(native) == 4
    assert all(event[2] is opts for event in native)
    assert opts.reduceOp == dist.ReduceOp.SUM
    assert opts.asyncOp is False
    assert all(len(event[1]) == 1 and event[1][0] is token for event in native)
    assert len(group.works) == 4
    assert all(work.wait_calls == 1 for work in group.works)
    assert dist.fallback_calls == 0
    assert fake_torch.zeros_calls == 1


@pytest.mark.parametrize("failure,fail_at,expected", [
    ("allreduce", 1, ["native"]),
    ("allreduce", 2, ["native", "wait", "reset", "native"]),
    ("wait", 1, ["native", "wait"]),
    ("wait", 2, ["native", "wait", "reset", "native", "wait"]),
])
def test_native_pg_reset_errors_propagate_without_retry_or_fallback(
        fake_torch, failure, fail_at, expected):
    rt, dist, group, events = _native_rt(fake_torch, failure, fail_at)

    with pytest.raises(RuntimeError) as caught:
        rt._run_zero_sync()

    assert caught.value is group.error
    assert _kinds(events) == expected
    assert group.allreduce_calls == fail_at
    assert dist.fallback_calls == 0


def test_native_pg_reset_without_work_object(fake_torch, monkeypatch):
    rt, dist, group, events = _native_rt(fake_torch)

    def enqueue(tensors, opts):
        assert not opts.asyncOp
        assert tensors == [rt._barrier_token]
        events.append(("synchronous",))

    monkeypatch.setattr(group, "allreduce", enqueue)
    rt._run_zero_sync()
    assert _kinds(events) == ["synchronous", "reset", "synchronous"]
    assert dist.fallback_calls == 0


def test_old_process_group_api_waits_for_both_fences(fake_torch, monkeypatch):
    rt, dist, group, events = _native_rt(fake_torch)
    monkeypatch.setattr(dist, "AllreduceOptions", NS)
    rt._run_zero_sync()
    assert _kinds(events) == ["native", "wait", "reset", "native", "wait"]
    assert all(work.wait_calls == 1 for work in group.works)
    assert not hasattr(rt._reset_opts, "asyncOp")
