from __future__ import annotations

import sys
import types

from weave_moe.backends.amd import runtime as module
# Imported eagerly so the lazy imports inside AMDEP8Timer._slot resolve from
# sys.modules while the test replaces torch with a CPU-only double.
from weave_moe.mega.config import WeaveConfig  # noqa: F401
from weave_moe.costmodel.selector import Selection  # noqa: F401


def test_calibration_reference_before_runtime_setup(monkeypatch):
    """The first accuracy check runs before the runtime can register any support path."""
    from weave_moe.include.amd.gfx942.ep8.support import actual_input_reference

    torch = types.ModuleType("torch")
    torch.distributed = types.ModuleType("torch.distributed")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", torch.distributed)
    monkeypatch.setitem(sys.modules, "actual_input_reference", None)
    calls = []

    def gather(sources, local, group):
        assert group is workload.group
        sources[:] = [local] * 8

    def compute(**kwargs):
        assert len(kwargs["sources"]) == 8
        assert kwargs["sources"][0]["x_bf16"] is workload.x_bf16
        calls.append(kwargs["spec"])
        return [17, 29], None, None

    class Rows:
        def __getitem__(self, key):
            return self

        def cpu(self):
            return self

    torch.distributed.all_gather_object = gather
    monkeypatch.setattr(actual_input_reference, "compute", compute)
    workload = object.__new__(module.AMDEP8Workload)
    workload.buffer = types.SimpleNamespace(
        topk_idx=Rows(), topk_weights=Rows(), spec=object(), device="cpu")
    workload.world, workload.rank, workload.tokens = 8, 0, 2
    workload.group, workload.rccl_group = object(), object()
    workload.expected_full, workload.natural, workload.x_bf16 = None, {}, object()
    assert workload.reference_rows(1) == 29
    assert workload.reference_rows(0) == 17
    assert calls == [workload.buffer.spec]


def test_timer_resolves_each_arm_once(monkeypatch) -> None:
    class Event:
        def record(self):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return 1.0

    torch = types.ModuleType("torch")
    torch.__path__ = []
    torch.cuda = types.SimpleNamespace(Event=lambda enable_timing: Event())
    distributed = types.ModuleType("torch.distributed")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", distributed)

    class Registry:
        def __init__(self):
            self.calls = 0

        def resolve_manual(self, model, env):
            self.calls += 1
            return {"model": model, "env": dict(env)}

    class Runtime:
        def __init__(self):
            self.registry = Registry()
            self.prepares = 0

        def prepare(self, y, l1, l2, selection, artifact):
            self.prepares += 1

        def launch_prepared(self):
            pass

    runtime = Runtime()
    workload = types.SimpleNamespace(
        runtime=runtime,
        buffer=types.SimpleNamespace(model_name="model"),
        y=object(), l1=object(), l2=object(), device_error=lambda: 0,
    )
    timer = module.AMDEP8Timer(workload, iters=2)
    timer._slot({"WEAVE_ADAPT_BM": "0"}, 2)
    timer._slot({"WEAVE_ADAPT_BM": "0"}, 2)
    assert runtime.registry.calls == 1
    assert runtime.prepares == 4
    timer._slot({"WEAVE_ADAPT_BM": "0", "WEAVE_GEMM1_CONFIG": "32"}, 2)
    assert runtime.registry.calls == 2
    prebuilt_env = {"WEAVE_GEMM1_CONFIG": "64"}
    prebuilt_key = tuple(sorted(prebuilt_env.items()))
    workload.buffer.prebuilt = {prebuilt_key: {"co": "prebuilt.co"}}
    timer._slot(prebuilt_env, 2)
    assert runtime.registry.calls == 2
    assert timer.last_phases is None  # Runtime above has no _ctx/trace: default never touches them.

    raw = [0] * 1296
    for cta, marks in ((0, (1000, 2000, 3500, 5000, 6500)),
                       (1, (2000, 4500, 6000, 6100, 9000))):
        for landmark, value in zip((0, 5, 6, 8, 9), marks):
            raw[16 + cta * 16 + landmark] = value
    want = {"route_plan_us": 25.0, "gemm1_us": 15.0, "gemm2_us": 15.0,
            "combine_us": 29.0, "total_us": 70.0}
    assert module.phase_view(raw) == want
    assert module._rank_max_phase([
        {"route_plan_us": 10.0, "gemm1_us": 20.0, "gemm2_us": 30.0,
         "combine_us": 40.0, "total_us": 100.0},
        {"route_plan_us": 15.0, "gemm1_us": 10.0, "gemm2_us": 35.0,
         "combine_us": 30.0, "total_us": 90.0},
    ]) == {"route_plan_us": 15.0, "gemm1_us": 20.0, "gemm2_us": 35.0,
           "combine_us": 40.0, "total_us": 100.0}
    assert module._median_phase([want, want, want]) == want
    assert module.phase_view([0] * 100) is None
    assert module.phase_view([0] * 1296) is None
    bad = [0] * 1296
    bad[16] = bad[16 + 9] = 100
    assert module.phase_view(bad) is None

    class Trace:
        def __init__(self, data, clones):
            self.data = list(data)
            self.clones = clones

        def __getitem__(self, item):
            return Trace(self.data[item], self.clones)

        def clone(self):
            self.clones[0] += 1
            return Trace(self.data, self.clones)

        def tolist(self):
            return list(self.data)

    clones = [0]
    runtime._ctx = {"trace": Trace(raw, clones)}
    torch.cuda.synchronize = lambda: None
    capturing = module.AMDEP8Timer(workload, iters=2, capture_phases=True)
    capturing._slot(prebuilt_env, 2)
    assert clones == [1]  # only the final launch of the fallback slot is captured
    assert capturing._slot_phase == want
