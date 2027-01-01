"""CPU mocks exercise the CUDA handoff without GPU hardware."""

from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock
import weave_moe as mega
from weave_moe.mega import _fixed_routing as fr
from weave_moe.mega import _periodic_engine_ops as ops


class Buf:
    def __init__(self, n):
        self.values = [0] * n
        self.copies = 0

    def __getitem__(self, i):
        return self.values[i]

    def copy_(self, src, non_blocking=False):
        assert non_blocking
        self.values = src.values.copy()
        self.copies += 1


class Picker:
    def __init__(self):
        self.calls = []

    def run(self, vec, ref, guard, scale, idx, scores):
        self.calls.append((list(vec), ref, guard, scale))
        idx.values = [1]
        scores.values = [0.75, 0]


def fixed_env(monkeypatch, flags=(0, 0), capture=False):
    h, s = fr.abi.HW_META_HEADER, fr.abi.HW_META_STRIDE
    meta = [0] * (h + s * len(flags))
    for i, flag in enumerate(flags):
        meta[h + 2 + i * s] = flag
    table = NS(
        layout="fixed",
        curve_buf=None,
        world=4,
        epr=2,
        num_variants=len(flags),
        meta_buf=meta,
        default_idx=0,
        bms=[64],
        params_buf=[],
        adtab_buf=[],
        names=["v0", "v1"][: len(flags)],
    )
    loaded = NS(hwmodel={"guard_residual": 0.5}, variant_list=table.names)
    stream = object()
    picker = Picker()
    cuda = NS(
        is_current_stream_capturing=Mock(return_value=capture),
        current_stream=Mock(return_value=stream),
        stream=Mock(side_effect=lambda _: nullcontext()),
    )
    pipe = NS(
        _torch=NS(version=NS(hip=None), cuda=cuda),
        world=4,
        num_experts=8,
        _is_cuda=True,
        _stream=stream,
        _gen=0,
        _fixed_slots={},
        _device=NS(index=0),
        _red=list(range(32)),
        vec_len=16,
        _active_sites=2,
        _host_view=lambda: None,
        _tag_base=lambda: 32,
        _cpu=[0] * 35 + [12, 16, 0],
        _event=object(),
        _event_ready_gen=0,
    )
    pipe._event_ready_obj = pipe._event
    factory = Mock(return_value=picker)
    monkeypatch.setattr(mega, "_C", NS(_FixedRoutingPicker=factory), raising=False)
    monkeypatch.setattr(fr.abi, "_CPP_HW_VEC", (), raising=False)
    monkeypatch.setattr(fr, "_request_buffers", lambda _: (Buf(1), Buf(2), Buf(1), Buf(2)))
    monkeypatch.setattr(fr, "_fixed_reference", Mock(return_value=(table, 3)))
    return NS(pipe=pipe, loaded=loaded, table=table, picker=picker, factory=factory)


def ready(e):
    fr.register(e.pipe, e.loaded, 1, 10, 64, 0)
    e.pipe._gen += 1
    e.pipe._event_ready_gen = e.pipe._gen
    fr.after_all_reduce(e.pipe, e.pipe._red)
    return NS(idx=1, used=10, sampled=10, tag=(3, 4), vec_table=e.table, vec_guard=0.5)


def test_register_rejects_capture_and_unsupported_packed_flags(monkeypatch):
    e = fixed_env(monkeypatch, capture=True)
    fr.register(e.pipe, e.loaded, 1, 10, 64, 0)
    assert e.pipe._fixed_slots == {}
    e.factory.assert_not_called()
    bad = max(0, fr._HOPPER, fr._HOPPER | fr.abi.HW_FLAG_SPLIT) + 1
    e = fixed_env(monkeypatch, flags=(0, bad))
    fr.register(e.pipe, e.loaded, 1, 10, 64, 0)
    assert e.pipe._fixed_slots == {}
    e.factory.assert_not_called()


def test_fixed_routing_capture_generations_and_stale_results(monkeypatch):
    e = fixed_env(monkeypatch)
    p = e.pipe
    fr.register(p, e.loaded, 1, 10, 64, 0)
    slot = p._fixed_slots[1]
    p._gen = p._event_ready_gen = 1
    st = NS(idx=1, used=10, sampled=10, tag=(3, 4), vec_table=e.table, vec_guard=0.5)
    assert fr.select(p, st, e.loaded, 64, 0) is None
    cuda = p._torch.cuda
    cuda.is_current_stream_capturing.return_value = True
    fr.after_all_reduce(p, p._red)
    assert e.picker.calls == []
    cuda.is_current_stream_capturing.return_value = False
    cuda.current_stream.return_value = object()
    fr.after_all_reduce(p, p._red)
    assert slot.ready_gen == -1
    cuda.current_stream.return_value = p._stream
    fr.after_all_reduce(p, p._red)
    assert e.picker.calls == [(list(range(16, 32)), 3, 0.5, 1.0)]
    assert fr.select(p, st, e.loaded, 64, 0) == (1, 0.75, "v1")
    assert fr.select(p, st, e.loaded, 64, 0) is None
    fr.register(p, e.loaded, 1, 11, 64, 0)
    assert slot.gen == 2 and slot.ready_gen == -1
    p._gen = p._event_ready_gen = 2
    st.used = st.sampled = 11
    assert fr.select(p, st, e.loaded, 64, 0) is None
    fr.after_all_reduce(p, p._red)
    assert fr.select(p, st, e.loaded, 64, 0) == (1, 0.75, "v1")
    p._gen = p._event_ready_gen = 3
    assert fr.select(p, st, e.loaded, 64, 0) is None
    fr.after_all_reduce(p, p._red)
    assert len(e.picker.calls) == 2
    assert slot.idx_cpu.copies == slot.scores_cpu.copies == 2


def test_select_rejects_slot_token_guard_and_event_mismatches(monkeypatch):
    e = fixed_env(monkeypatch)
    st = ready(e)
    p = e.pipe
    cases = [
        (st, "idx", 0),
        (st, "used", 11),
        (st, "vec_guard", 0.25),
        (st, "vec_table", None),
        (p, "_event_ready_gen", 0),
        (p, "_event_ready_obj", object()),
        (p, "_stream", object()),
    ]
    for obj, name, value in cases:
        old = getattr(obj, name)
        setattr(obj, name, value)
        assert fr.select(p, st, e.loaded, 64, 0) is None, name
        setattr(obj, name, old)
    assert fr.select(p, st, e.loaded, 32, 0) is None
    assert fr.select(p, st, NS(), 64, 0) is None
    slot = p._fixed_slots[1]
    slot.ref_bm = 4
    assert fr.select(p, st, e.loaded, 64, 0) is None


def eval_env(monkeypatch, active=False, selected=None):
    measured = NS(
        active=Mock(return_value=active),
        select=Mock(return_value=selected),
        unwrap=Mock(side_effect=lambda value: value),
    )
    choose = Mock(return_value=(1, 2.5, "fitted"))
    module = NS(measured=measured)
    monkeypatch.setattr(ops, "_module_for", lambda _: module)
    module._token_bin = int
    module._select_vec = choose
    st = NS(
        vec=[4, 0, 1, 1],
        vec_tokens=100.0,
        vec_bin=100,
        vec_plan=None,
        by_bin={},
        by_bin_ver=0,
        last_tokens=-1.0,
        last_res=None,
        used=5,
    )
    loaded = NS(variant_list=["a", "b"], hwmodel=None)
    return NS(measured=measured, choose=choose, st=st, loaded=loaded)


def test_evaluate_scaled_bin_uses_costmodel_fallback(monkeypatch):
    e = eval_env(monkeypatch)
    picked = Mock()
    monkeypatch.setattr(fr, "select", picked)
    live = [8, 0, 2, 2]
    res = ops.evaluate(object(), e.st, e.loaded, 200, 2, 1, 2, 7, live_vec=live, cap=9, fixed=object())
    assert res == ("b", "costmodel", "fitted", 2.5, 7, 5)
    e.measured.select.assert_called_once_with(e.loaded, e.st.vec, 2, 2, 200.0, 9, scale=2.0, prev_name=None)
    e.choose.assert_called_once_with(e.loaded, e.st.vec, 2, 2, 200.0, 9, scale=2.0)
    picked.assert_not_called()


def test_evaluate_fixed_path_and_measured_precedence(monkeypatch):
    e = eval_env(monkeypatch)
    fixed = object()
    live = [4, 0, 1, 1]
    picked = Mock(return_value=(1, 0.5, "fixed"))
    monkeypatch.setattr(fr, "select", picked)
    res = ops.evaluate(object(), e.st, e.loaded, 100, 2, 1, 2, 7, live_vec=live, cap=9, fixed=fixed)
    assert res == ("b", "costmodel", "fixed", 0.5, 7, 5)
    picked.assert_called_once_with(fixed, e.st, e.loaded, 100.0, 9)
    e.choose.assert_not_called()
    cfg = object()
    e = eval_env(monkeypatch, active=True, selected=(cfg, "raw", 8.0))
    picked = Mock()
    monkeypatch.setattr(fr, "select", picked)
    res = ops.evaluate(object(), e.st, e.loaded, 100, 2, 1, 2, 7, live_vec=live, cap=9, fixed=object())
    assert res == (cfg, "measured", "raw", 8.0, 7, 5)
    picked.assert_not_called()
    e.choose.assert_not_called()


def test_partial_identity_and_stale_sample_fall_back(monkeypatch):
    e = fixed_env(monkeypatch)
    st = ready(e)
    st.sampled += 1
    assert fr.select(e.pipe, st, e.loaded, 64, 0) is None
    st.sampled = st.used
    e.pipe._cpu[35:37] = [9, 12]
    assert fr.select(e.pipe, st, e.loaded, 64, 0) is None


def test_snapshot_picker_is_opt_in():
    from weave_moe.mega.config import capture_startup_env

    assert not capture_startup_env({}).cuda_picker
    assert not capture_startup_env({"WEAVE_CUDA_PICKER": "0"}).cuda_picker
    assert capture_startup_env({"WEAVE_CUDA_PICKER": "1"}).cuda_picker


def test_hip_ep8_and_cuda_flags_do_not_cross_enable(monkeypatch):
    from weave_moe.mega import _hip_picker

    e = fixed_env(monkeypatch)
    p = e.pipe
    factory = Mock(return_value=e.picker)
    monkeypatch.setattr(_hip_picker, "HipPicker", factory)
    monkeypatch.setattr(_hip_picker, "available", lambda pipe: True)
    fr.register(p, e.loaded, 1, 10, 64, 0, cuda=False, hip=True)
    e.factory.assert_not_called()
    p._torch.version.hip = "7"
    fr.register(p, e.loaded, 1, 10, 64, 0, hip=True)
    assert p._fixed_slots == {}
    p.world = 8
    e.table.world, e.table.epr = 8, 1
    fr.register(p, e.loaded, 1, 10, 64, 0, hip=True)
    assert p._fixed_slots == {}
    e.table.layout = "tiered5"
    fr.register(p, e.loaded, 1, 10, 64, 0)
    factory.assert_not_called()
    fr.register(p, e.loaded, 1, 10, 64, 0, hip=True)
    factory.assert_called_once_with(p, e.table)
    p._gen = p._event_ready_gen = 1
    p._cpu[35:37] = [24, 32]
    fr.after_all_reduce(p, p._red)
    st = NS(idx=1, used=10, sampled=10, tag=(3, 4), vec_table=e.table, vec_guard=0.5)
    assert fr.select(p, st, e.loaded, 64, 0) == (1, 0.75, "v1")
    assert fr.select(p, st, e.loaded, 64, 0) is None
    e.factory.assert_not_called()
