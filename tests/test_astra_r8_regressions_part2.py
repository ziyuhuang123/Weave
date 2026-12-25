"""Astra Round 8 regressions (part 2): P0-D graph bucket, P0-E rows ABI, P0-F SGLang adapter."""
from __future__ import annotations

import json
import struct
import sys
import threading
import types
from unittest import mock

import pytest

torch = pytest.importorskip("torch")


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


# --------------------------------------------------------------------------- P0-D
def _stage_buffer(cap=16, hidden=256, topk=2):
    from weave_moe import ops

    inner = types.SimpleNamespace(
        x=torch.zeros((cap, hidden), dtype=torch.float8_e4m3fn),
        x_sf=torch.zeros((cap, hidden // 128), dtype=torch.float32),
        topk_idx=torch.zeros((cap, topk), dtype=torch.int32),
        topk_weights=torch.zeros((cap, topk), dtype=torch.float32),
        num_max_tokens_per_rank=cap, mma_type="fp8xfp8",
        hidden=hidden, num_topk=topk, num_experts=16, intermediate_hidden=hidden,
    )
    return ops.BaseSymmBuffer(inner, "sm90", "fp8xfp8")


@pytest.mark.parametrize("capacity,idx_rows", [(16, 9), (16, 16), (32, 9), (32, 16)])
def test_p0d_bucket_scrub_only_t_bucket_preserves_capacity_tail(capacity, idx_rows):
    from weave_moe import ops

    buf = _stage_buffer(cap=capacity, hidden=256)
    inner = buf._inner
    t, bucket = 9, 16
    sentinel = {}
    if capacity > bucket:
        inner.x[bucket:].fill_(1.0)
        inner.x_sf[bucket:].fill_(2.5)
        inner.topk_idx[bucket:].fill_(7)
        inner.topk_weights[bucket:].fill_(3.5)
        sentinel = {name: getattr(inner, name)[bucket:].clone()
                    for name in ("x", "x_sf", "topk_idx", "topk_weights")}
    # poison the in-bucket tail so the scrub is observable
    inner.topk_idx[t:bucket].fill_(5)
    inner.topk_weights[t:bucket].fill_(9.0)
    inner.x_sf[t:bucket].fill_(4.5)

    x = torch.randn((t, 256), dtype=torch.bfloat16)
    idx = torch.full((idx_rows, 2), 3, dtype=torch.int64)
    tw = torch.ones((idx_rows, 2), dtype=torch.float32)
    y = torch.full((bucket, 256), 7.0, dtype=torch.bfloat16)

    with mock.patch.object(ops, "_MEGA_DISPATCH", lambda *a, **k: a[0]):
        ops.weave_mega_moe(
            y, None, None, sym_buffer=buf, mma_type="fp8xfp8",
            hidden_states=x, topk_idx=idx, topk_weights=tw,
            num_global_tokens=64, tokens_uniform=True, is_capturing=True)

    assert torch.all(inner.topk_idx[t:bucket] == -1)
    assert torch.all(inner.topk_weights[t:bucket] == 0)
    assert torch.all(inner.x[t:bucket] == 0)
    assert torch.all(inner.x_sf[t:bucket] == 0)
    assert torch.all(y[t:bucket] == 0)
    assert torch.all(inner.topk_idx[:t] == 3)
    if capacity > bucket:
        for name, saved in sentinel.items():
            assert torch.equal(getattr(inner, name)[bucket:], saved), (
                f"{name}[bucket:capacity] was modified by a smaller graph bucket")


def test_p0d_rejects_1d_and_wrong_dtype_x_scale():
    from weave_moe import ops

    buf = _stage_buffer(cap=16, hidden=256)
    x = torch.randn((2, 256), dtype=torch.bfloat16)
    idx = torch.zeros((2, 2), dtype=torch.int64)
    tw = torch.ones((2, 2), dtype=torch.float32)
    y = torch.empty((2, 256), dtype=torch.bfloat16)
    with mock.patch.object(ops, "_MEGA_DISPATCH", lambda *a, **k: a[0]):
        with pytest.raises(ValueError, match="x_scale"):
            ops.weave_mega_moe(
                y, None, None, sym_buffer=buf, mma_type="fp8xfp8",
                hidden_states=x, topk_idx=idx, topk_weights=tw,
                x_scale=torch.ones((2,), dtype=torch.float32),
                num_global_tokens=64, tokens_uniform=True, is_capturing=False)

    buf2 = _stage_buffer(cap=16, hidden=256)
    x2 = torch.randn((9, 256), dtype=torch.bfloat16)
    idx2 = torch.zeros((9, 2), dtype=torch.int64)
    tw2 = torch.ones((9, 2), dtype=torch.float32)
    y2 = torch.empty((9, 256), dtype=torch.bfloat16)
    with mock.patch.object(ops, "_MEGA_DISPATCH", lambda *a, **k: a[0]):
        with pytest.raises(ValueError, match="dtype"):
            ops.weave_mega_moe(
                y2, None, None, sym_buffer=buf2, mma_type="fp8xfp8",
                hidden_states=x2, topk_idx=idx2, topk_weights=tw2,
                x_scale=torch.ones((9, 2), dtype=torch.float64),
                num_global_tokens=64, tokens_uniform=True, is_capturing=False)
        # FP8 input with exact float32 scale is accepted and staged.
        fp8_x = torch.ones((9, 256), dtype=torch.float8_e4m3fn)
        scale = torch.ones((9, 2), dtype=torch.float32)
        ops.weave_mega_moe(
            y2, None, None, sym_buffer=buf2, mma_type="fp8xfp8",
            hidden_states=fp8_x, topk_idx=idx2, topk_weights=tw2, x_scale=scale,
            num_global_tokens=64, tokens_uniform=True, is_capturing=False)
    assert torch.allclose(buf2._inner.x_sf[:9], scale)


# --------------------------------------------------------------------------- P0-E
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


def test_p0e_scheme_b_rows_exact_match_and_shrunk_hist_rejected(tmp_path):
    from weave_moe.costmodel import model as cm
    from weave_moe.mega import config as cfgmod
    from weave_moe.mega.features import reduce_routing_vec

    env = cfgmod.StartupEnv(costmodel_enabled=True, costmodel_dir=str(tmp_path))
    total = 0
    for hwid, ep in (("sm90_nvidia_h20_78sm_ep2", 2), ("sm90_nvidia_h20_78sm_ep4", 4)):
        loaded = _loaded_for(hwid, ep, "fp8xfp8", "v1", env)
        table = loaded.hwmodel["table"]
        assert type(table).__name__ == "SbTable"
        assert (table.world, table.epr) == (ep, 256 // ep)
        bms = tuple(cm._distinct_bms(loaded.hwmodel["variants"]))
        epr = 256 // ep
        for i in range(108):
            vec = [((i * 7 + j * 13) % 11) for j in range(256)] + [0] * (2 * ep)
            rows = reduce_routing_vec(vec, 256, ep, bms)
            ref = cm.select_hw_table_vec(table, vec, 256, ep)
            got = cm.select_hw_table_rows(table, rows, hists=vec[:256], hist_epr=epr)
            assert got[0] == ref[0], (hwid, i, got, ref)
            assert struct.pack("<d", float(got[1])) == struct.pack("<d", float(ref[1])), (hwid, i)
            assert struct.pack("<d", float(got[2])) == struct.pack("<d", float(ref[2])), (hwid, i)
            shrunk_epr = epr - 1
            shrunk_hists = vec[:256 - ep]
            with pytest.raises(ValueError, match="Scheme B rows selector"):
                cm.select_hw_table_rows(table, rows, hists=shrunk_hists,
                                        hist_epr=shrunk_epr)
            with pytest.raises(ValueError, match="Scheme B rows selector"):
                cm.select_hw_table_rows(table, rows, hists=vec[:255], hist_epr=epr)
            total += 1
    assert total == 216

    # Ragged rows and a wrong world are rejected.
    loaded = _loaded_for("sm90_nvidia_h20_78sm_ep2", 2, "fp8xfp8", "v1", env)
    table = loaded.hwmodel["table"]
    bms = tuple(cm._distinct_bms(loaded.hwmodel["variants"]))
    vec = [4] * 256 + [0] * 4
    rows = reduce_routing_vec(vec, 256, 2, bms)
    with pytest.raises(ValueError, match="Scheme B rows selector"):
        cm.select_hw_table_rows(table, rows[:1], hists=vec[:256], hist_epr=128)
    ragged = [list(r) for r in rows]
    ragged[1] = ragged[1][:-1]
    with pytest.raises(ValueError, match="width"):
        cm.select_hw_table_rows(table, ragged, hists=vec[:256], hist_epr=128)


def test_p0e_tiered5_strict_histogram_abi_rejects_bad_hists(tmp_path):
    from weave_moe.costmodel import model as cm
    from weave_moe.mega import config as cfgmod
    from weave_moe.mega.features import reduce_routing_vec

    env = cfgmod.StartupEnv(costmodel_enabled=True, costmodel_dir=str(tmp_path))
    loaded = _loaded_for("gfx942_amd_instinct_mi308x_80cu_ep8", 8, "fp8xfp8", "v1", env)
    table = loaded.hwmodel["table"]
    assert table.layout == "tiered5"
    assert (table.world, table.epr) == (8, 32)
    bms = tuple(cm._distinct_bms(loaded.hwmodel["variants"]))
    for i in range(108):
        vec = [((i * 7 + j * 13) % 11) for j in range(256)] + [0] * 16
        rows = reduce_routing_vec(vec, 256, 8, bms)
        ref = cm.select_hw_table_vec(table, vec, 256, 8)
        got = cm.select_hw_table_rows(table, rows, hists=vec[:256], hist_epr=32)
        assert got[0] == ref[0], (i, got, ref)
        assert abs(float(got[1]) - float(ref[1])) <= 1e-12, (i, got, ref)
        with pytest.raises(ValueError, match="tiered5 histogram"):
            cm.select_hw_table_rows(table, rows, hists=vec[:256], hist_epr=0)
        with pytest.raises(ValueError, match="tiered5 histogram"):
            cm.select_hw_table_rows(table, rows, hists=vec[:256], hist_epr=31)
        with pytest.raises(ValueError, match="tiered5 histogram"):
            cm.select_hw_table_rows(table, rows, hists=vec[:255], hist_epr=32)
        with pytest.raises(ValueError, match="tiered5 histogram"):
            cm.select_hw_table_rows(table, rows, hists=None, hist_epr=32)


# --------------------------------------------------------------------------- P0-F
def test_p0f_is_capturing_kwargs_never_treats_var_keyword_as_support():
    from integrations.sglang.weave_moe_backend import _is_capturing_kwargs

    def frozen_v0_mega_moe(y, l1, l2=None, sym_buffer=None, mma_type=None, **kwargs):
        return y

    def explicit_kw_mega_moe(y, l1, l2=None, sym_buffer=None, mma_type=None,
                             is_capturing=None):
        return y

    def kwonly_mega_moe(y, l1, l2=None, sym_buffer=None, mma_type=None, *, is_capturing=False):
        return y

    assert _is_capturing_kwargs(frozen_v0_mega_moe, False) == {}
    assert _is_capturing_kwargs(frozen_v0_mega_moe, True) == {}
    assert _is_capturing_kwargs(explicit_kw_mega_moe, True) == {"is_capturing": True}
    assert _is_capturing_kwargs(kwonly_mega_moe, False) == {"is_capturing": False}


def test_p0f_forward_to_frozen_v0_receives_no_is_capturing_kwarg():
    from integrations.sglang import weave_moe_backend as ad

    ad.clear_buffer_pool()
    group = types.SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    seen = []

    def frozen_v0_mega_moe(y, l1, l2=None, sym_buffer=None, mma_type=None, **kwargs):
        seen.append(dict(kwargs))
        return y

    be = ad.WeaveMoEBackend(group, max_tokens_per_rank=8)
    pool = ad.SharedBufferPool(spec=ad.BufferSpec(
        num_experts=16, num_max_tokens_per_rank=8, num_topk=2,
        hidden_size=256, intermediate_size=128, precision_mode="fp8xfp8"),
        key=("k",), buffer=object())
    be._layers[0] = ad.WeaveMoELayerState(layer_id=0, weights=object(), pool=pool)
    try:
        with mock.patch.object(ad.weave_ops, "weave_mega_moe", frozen_v0_mega_moe):
            be.forward(torch.zeros((4, 256)), layer_id=0,
                       hidden_states=torch.zeros((4, 256)),
                       topk_idx=torch.zeros((4, 2), dtype=torch.int64),
                       topk_weights=torch.ones((4, 2)),
                       num_global_tokens=16)
        assert seen and "is_capturing" not in seen[0], seen
        assert seen[0]["num_global_tokens"] == 16
    finally:
        ad.clear_buffer_pool()


def _fake_fused_inputs(ad, ep_size=2):
    buf = types.SimpleNamespace(ep_size=ep_size, num_max_tokens_per_rank=8)
    layer = types.SimpleNamespace(layer_id=0, hidden_size=256,
                                  _weave_buffer=buf, _weave_weights=object())
    qi = ad.WeaveMoeQuantInfo(layer=layer)
    topk = types.SimpleNamespace(topk_ids=torch.zeros((4, 2), dtype=torch.int64),
                                 topk_weights=torch.ones((4, 2), dtype=torch.float32))
    dispatch = types.SimpleNamespace(hidden_states=torch.zeros((4, 256), dtype=torch.bfloat16),
                                    topk_output=topk)
    runner_cfg = types.SimpleNamespace(routed_scaling_factor=None,
                                       activation="swiglu", swiglu_limit=None)
    return dispatch, qi, runner_cfg


def _install_fake_sglang_dp(sequence):
    fake_sglang = types.ModuleType("sglang")
    fake_srt = types.ModuleType("sglang.srt")
    fake_layers = types.ModuleType("sglang.srt.layers")
    fake_dp = types.ModuleType("sglang.srt.layers.dp_attention")
    calls = {"n": 0}

    def get_dp_global_num_tokens():
        val = sequence[min(calls["n"], len(sequence) - 1)]
        calls["n"] += 1
        return val

    fake_dp.get_dp_global_num_tokens = get_dp_global_num_tokens
    return {
        "sglang": fake_sglang,
        "sglang.srt": fake_srt,
        "sglang.srt.layers": fake_layers,
        "sglang.srt.layers.dp_attention": fake_dp,
    }, calls


@pytest.mark.parametrize("dp_counts", [[[1, 3, 5]], [None]])
def test_p0f_run_weave_moe_fused_rejects_missing_or_bad_dp_counts(dp_counts):
    from integrations.sglang import weave_moe_backend as ad

    dispatch, qi, runner_cfg = _fake_fused_inputs(ad)
    mods, _calls = _install_fake_sglang_dp(dp_counts)
    with mock.patch.dict(sys.modules, mods), \
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False):
        with pytest.raises(ValueError, match="not confirmed True"):
            ad.run_weave_moe_fused(dispatch, qi, runner_cfg)


def test_p0f_run_weave_moe_fused_uses_real_dp_counts(tmp_path):
    from integrations.sglang import weave_moe_backend as ad

    dispatch, qi, runner_cfg = _fake_fused_inputs(ad, ep_size=2)
    mods, _calls = _install_fake_sglang_dp([[3, 5]])
    seen = []

    def fake_mega(y, l1, l2=None, sym_buffer=None, **kwargs):
        seen.append(dict(kwargs))
        return y

    with mock.patch.dict(sys.modules, mods), \
            mock.patch.object(ad.weave_ops, "weave_mega_moe", fake_mega), \
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False):
        ad.run_weave_moe_fused(dispatch, qi, runner_cfg)
    assert seen and seen[0]["num_global_tokens"] == 8, seen
    assert seen[0]["tokens_uniform"] is False
    assert "is_capturing" not in seen[0]


def test_p0f_scan_preserves_precision_and_rejects_untransformed_layers():
    from integrations.sglang import weave_moe_backend as ad

    class Layer:
        num_experts, hidden_size, intermediate_size, top_k = 16, 256, 128, 2

    class Model:
        def __init__(self, modules):
            self._modules = modules

        def modules(self):
            return iter(self._modules)

    ad.clear_buffer_pool()
    group = types.SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    l_fp8, l_bf16 = Layer(), Layer()
    l_fp8.layer_id, l_bf16.layer_id = 0, 1
    l_fp8._weave_precision, l_fp8._weave_weights = "fp8xfp8", object()
    l_bf16._weave_precision, l_bf16._weave_weights = "bf16", object()
    n_alloc = [0]

    def fake_alloc(*a, **k):
        n_alloc[0] += 1
        return types.SimpleNamespace(destroy=lambda: None)

    try:
        with mock.patch.object(ad, "validate_weave_layer", lambda *a, **k: None), \
                mock.patch.object(ad.weave_ops, "allocate_symm_buffer", fake_alloc):
            backend = ad.allocate_weave_moe_buffers(
                Model([l_fp8, l_bf16]), ep_group=group, max_tokens_per_rank=8)
            assert n_alloc[0] == 2, "distinct precisions must allocate distinct buffers"
            assert len(backend._pools_by_key) == 2
            assert l_fp8._weave_buffer is not l_bf16._weave_buffer
            backend.destroy()
    finally:
        ad.clear_buffer_pool()

    # A Weave-shaped layer that never ran prepare_moe_weights_for_weave is rejected.
    bad = Layer()
    bad.layer_id = 9
    with pytest.raises(ValueError, match="prepare_moe_weights_for_weave"):
        ad.allocate_weave_moe_buffers(Model([bad]), ep_group=group,
                                      max_tokens_per_rank=8)

    # A module explicitly assigned to another runner backend is filtered out.
    other = Layer()
    other.layer_id = 10
    other.moe_runner_backend = "triton"
    good = Layer()
    good.layer_id = 11
    good._weave_precision, good._weave_weights = "fp8xfp8", object()
    ad.clear_buffer_pool()
    try:
        with mock.patch.object(ad, "validate_weave_layer", lambda *a, **k: None), \
                mock.patch.object(ad.weave_ops, "allocate_symm_buffer", fake_alloc):
            backend = ad.allocate_weave_moe_buffers(
                Model([other, good]), ep_group=group, max_tokens_per_rank=8)
            assert getattr(other, "_weave_buffer", None) is None
            assert getattr(good, "_weave_buffer", None) is not None
            assert len(backend._pools_by_key) == 1
            backend.destroy()
    finally:
        ad.clear_buffer_pool()
