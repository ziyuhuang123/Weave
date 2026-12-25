"""ASTRA R6 surgical counterexample suite (part 2): P0-C precompile, P0-D bucket, P0-E hist ABI, P0-F adapter."""
from __future__ import annotations

import json
import threading
import types
from unittest import mock

import pytest

torch = pytest.importorskip("torch")


def _group(world, rank):
    return types.SimpleNamespace(size=lambda: world, rank=lambda: rank)


# --------------------------------------------------------------------- P0-C: SM100 compile-only
def test_p0c_sm100_precompile_is_collective_and_cache_free():
    import weave_moe.backends.nv as nv
    from weave_moe.mega import agreement
    from weave_moe.mega.config import WeaveConfig

    cap, H, E, K, ep = 1024, 2048, 256, 8, 4
    buf = object.__new__(nv.SymmBuffer)
    buf.mma_type = "fp8xfp4"
    buf.kernel_base = "v2"
    buf.buffer = types.SimpleNamespace(device="cpu")
    buf.handle = types.SimpleNamespace(buffer_ptrs=[0] * ep)
    buf.group = _group(ep, 0)
    buf.num_max_tokens_per_rank = cap
    buf.num_experts, buf.num_topk = E, K
    buf.hidden, buf.intermediate_hidden = H, 512
    buf.recipe = (1, 1, 32)
    buf.num_ring_tokens = None
    buf.topk_idx = types.SimpleNamespace(device="cpu")

    configs = {f"v{i}": WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": f"{64 + i}:16:128"})
               for i in range(21)}

    compile_calls = []
    guard_events = []
    guard_lock = threading.Lock()
    guard_tls = threading.local()

    def read_compile_only():
        return bool(getattr(guard_tls, "state", False))

    def set_compile_only(v):
        guard_tls.state = bool(v)
        with guard_lock:
            guard_events.append((threading.get_ident(), bool(v)))

    fake_C = types.SimpleNamespace(
        set_thread_compile_only=set_compile_only,
        get_thread_compile_only=read_compile_only,
        thread_compile_only_enabled=read_compile_only,
        fp8_fp4_mega_moe=lambda *a, **k: compile_calls.append(1),
    )
    fake_torch = types.SimpleNamespace(
        bfloat16="bfloat16",
        Tensor=type("Tensor", (), {}),
        empty=lambda shape, dtype=None, device=None: types.SimpleNamespace(shape=shape),
        cuda=types.SimpleNamespace(set_device=lambda dev: None),
    )
    agree_calls = []
    sample_calls = []
    selector_stub = types.SimpleNamespace(record_sample=lambda *a, **k: sample_calls.append(1))

    with mock.patch.object(nv, "_C", fake_C), \
            mock.patch.object(nv, "torch", fake_torch), \
            mock.patch.object(nv, "selectable_variant_configs", lambda sb, mode: configs), \
            mock.patch.object(nv._precision, "current_gpu_arch", lambda *a, **k: "sm100"), \
            mock.patch.object(nv._precision, "resolve_weave_precision", lambda *a, **k: "fp8xfp4"), \
            mock.patch.object(agreement, "agree_config", lambda *a, **k: agree_calls.append(1)), \
            mock.patch.object(agreement, "agree", lambda *a, **k: agree_calls.append(1)), \
            mock.patch.object(nv._selector, "get_runtime_selector", lambda: selector_stub):
        n = nv.precompile_mega_moe_variants(buf, None, None, mma_type="fp8xfp4",
                                            precision_mode="fp8xfp4", max_workers=4)

    # 22 unique configs (21 + compiled default) x 12 token buckets = 264 B300 builds.
    assert n == 264, n
    assert len(compile_calls) == 264
    assert agree_calls == [], "precompile issued a cross-rank agreement collective"
    assert sample_calls == [], "precompile called record_sample"
    assert not hasattr(buf, "_weave_lc") or buf._weave_lc == {}, "precompile touched the launch cache"
    assert not hasattr(buf, "last_selection"), "precompile published last_selection"
    # Workers run concurrently, so verify the True/False guard sequence per thread rather
    # than as one globally ordered list: every thread restores idle state after each build.
    by_thread = {}
    for tid, flag in guard_events:
        by_thread.setdefault(tid, []).append(flag)
    assert sum(seq.count(True) for seq in by_thread.values()) == 264
    assert sum(seq.count(False) for seq in by_thread.values()) == 264
    for seq in by_thread.values():
        assert len(seq) % 2 == 0 and seq and seq[0] is True and seq[-1] is False
        assert all(seq[i] is True and seq[i + 1] is False for i in range(0, len(seq), 2))
    assert read_compile_only() is False


def test_p0c_precompile_fails_closed_without_compile_only_binding():
    import weave_moe.backends.nv as nv
    from weave_moe.mega.config import WeaveConfig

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
    fake_C = types.SimpleNamespace(fp8_fp4_mega_moe=lambda *a, **k: None)  # no guard binding
    fake_torch = types.SimpleNamespace(
        bfloat16="bfloat16", Tensor=type("Tensor", (), {}),
        empty=lambda shape, dtype=None, device=None: types.SimpleNamespace(shape=shape),
        cuda=types.SimpleNamespace(set_device=lambda dev: None))
    with mock.patch.object(nv, "_C", fake_C), \
            mock.patch.object(nv, "torch", fake_torch), \
            mock.patch.object(nv, "selectable_variant_configs",
                              lambda sb, mode: {"a": WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})}), \
            mock.patch.object(nv._precision, "current_gpu_arch", lambda *a, **k: "sm100"), \
            mock.patch.object(nv._precision, "resolve_weave_precision", lambda *a, **k: "fp8xfp4"):
        with pytest.raises(RuntimeError, match="set_thread_compile_only"):
            nv.precompile_mega_moe_variants(buf, None, None, mma_type="fp8xfp4",
                                            precision_mode="fp8xfp4", max_workers=1)


# --------------------------------------------------------------------- P0-D: Graph bucket rows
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


@pytest.mark.parametrize("idx_rows", [9, 16])
def test_p0d_public_ops_graph_bucket_valid_rows_and_tail_scrub(idx_rows):
    from weave_moe import ops

    buf = _stage_buffer(cap=16, hidden=256)
    inner = buf._inner
    t, bucket = 9, 16
    x = torch.randn((t, 256), dtype=torch.bfloat16)
    idx = torch.full((idx_rows, 2), 3, dtype=torch.int64)
    tw = torch.ones((idx_rows, 2), dtype=torch.float32)
    y = torch.full((bucket, 256), 7.0, dtype=torch.bfloat16)
    # poison the tail so the scrub is observable
    inner.topk_idx[t:bucket].fill_(5)
    inner.topk_weights[t:bucket].fill_(9.0)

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
    # the valid rows were staged from the (possibly bucket-height) routing, sliced to [:t]
    assert torch.all(inner.topk_idx[:t] == 3)


def test_p0d_public_ops_rejects_broadcastable_x_scale_width():
    from weave_moe import ops

    buf = _stage_buffer(cap=16, hidden=256)  # x_sf width = 256 // 128 = 2
    x = torch.randn((9, 256), dtype=torch.bfloat16)
    idx = torch.zeros((9, 2), dtype=torch.int64)
    tw = torch.ones((9, 2), dtype=torch.float32)
    y = torch.empty((16, 256), dtype=torch.bfloat16)
    bad_scale = torch.ones((9, 1), dtype=torch.float32)  # broadcastable into [9, 2]
    with mock.patch.object(ops, "_MEGA_DISPATCH", lambda *a, **k: a[0]):
        with pytest.raises(ValueError):
            ops.weave_mega_moe(
                y, None, None, sym_buffer=buf, mma_type="fp8xfp8",
                hidden_states=x, topk_idx=idx, topk_weights=tw, x_scale=bad_scale,
                num_global_tokens=64, tokens_uniform=True, is_capturing=True)


# --------------------------------------------------------------------- P0-E: rows hist_epr ABI
def _h20_ep8_table():
    import threading as _th

    from weave_moe.costmodel import explain as ex, model as cm
    from weave_moe.mega import planload as pl
    from weave_moe.mega.config import get_startup_env

    class _Buf:
        num_experts, num_topk = 256, 8
        hidden, intermediate_hidden = 2048, 512
        num_shared_experts, num_max_tokens_per_rank = 0, 128
        group = types.SimpleNamespace(size=staticmethod(lambda: 8))

    hwid = "sm90_nvidia_h20_78sm_ep8"
    hw = ex._fingerprint_from_l0(json.loads(cm.resolve_hw_profile_path(hwid).read_text()), 8)
    loaded, _ = pl.hwmodel_plan(get_startup_env(), hw, _Buf(), "fp8xfp8", "v1", _th.Lock(), {})
    return loaded.hwmodel["table"]


@pytest.mark.parametrize("bad_epr", [0, 31])
def test_p0e_rows_rejects_wrong_hist_epr_instead_of_drifting(bad_epr):
    from weave_moe.costmodel import model as cm
    from weave_moe.mega.features import reduce_routing_vec

    table = _h20_ep8_table()
    expected_epr = int(table.params_buf[20])
    assert expected_epr == 32
    vec = [4] * 256 + [0] * 16
    rows = reduce_routing_vec(vec, 256, 8, table.bms)
    with pytest.raises(ValueError, match="per-expert-curve candidate requires"):
        cm.select_hw_table_rows(table, rows, hists=vec[:256], hist_epr=bad_epr)
    # the exact epr still replays the vec form bit-for-bit
    ref = cm.select_hw_table_vec(table, vec, 256, 8)
    got = cm.select_hw_table_rows(table, rows, hists=vec[:256], hist_epr=expected_epr)
    assert got[0] == ref[0] and abs(got[1] - ref[1]) <= 1e-9


# --------------------------------------------------------------------- P0-F: SGLang adapter
def _sglang_spec():
    from integrations.sglang.weave_moe_backend import BufferSpec

    return BufferSpec(num_experts=16, num_max_tokens_per_rank=8, num_topk=2,
                      hidden_size=256, intermediate_size=128, precision_mode="fp8xfp8")


def _fake_alloc_factory():
    destroyed = [0]

    def fake_alloc(*a, **k):
        return types.SimpleNamespace(destroy=lambda: destroyed.__setitem__(0, destroyed[0] + 1))

    return fake_alloc, destroyed


def test_p0f_destroy_drives_refcount_to_zero_with_duplicate_layer_configs():
    from integrations.sglang import weave_moe_backend as ad

    ad.clear_buffer_pool()
    group = types.SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    cfg = dict(num_experts=16, num_topk=2, hidden_size=256, intermediate_size=128,
               precision_mode="fp8xfp8")
    fake_alloc, destroyed = _fake_alloc_factory()
    try:
        with mock.patch.object(ad, "validate_weave_layer", lambda *a, **k: None), \
                mock.patch.object(ad.weave_ops, "allocate_symm_buffer", fake_alloc):
            backend = ad.allocate_weave_moe_buffers(group, [cfg, dict(cfg)], max_tokens_per_rank=8)
            pools = list(backend._pools_by_key.values())
            assert len(pools) == 1, "duplicate configs must share one pool"
            pool = pools[0]
            assert pool.refcount == 1, f"duplicate configs double-acquired: {pool.refcount}"
            backend.destroy()
            assert pool.refcount == 0
            assert destroyed[0] == 1
    finally:
        ad.clear_buffer_pool()


def test_p0f_allocate_weave_moe_buffers_model_positional_binds_layer_buffer():
    from integrations.sglang import weave_moe_backend as ad

    ad.clear_buffer_pool()
    group = types.SimpleNamespace(size=lambda: 1, rank=lambda: 0)

    class Layer:
        num_experts, hidden_size, intermediate_size, top_k = 16, 256, 128, 2
        layer_id = 0
        _weave_precision = "fp8xfp8"
        _weave_weights = object()

    layer = Layer()

    class Model:
        def modules(self):
            return iter([self, layer])

    model = Model()
    fake_alloc, _destroyed = _fake_alloc_factory()
    try:
        with mock.patch.object(ad, "validate_weave_layer", lambda *a, **k: None), \
                mock.patch.object(ad.weave_ops, "allocate_symm_buffer", fake_alloc):
            backend = ad.allocate_weave_moe_buffers(model, ep_group=group, max_tokens_per_rank=8)
            assert getattr(layer, "_weave_buffer", None) is not None
            assert len(backend._pools_by_key) == 1
            backend.destroy()
    finally:
        ad.clear_buffer_pool()


def test_p0f_prepare_weights_rebinds_weight_and_scale_with_scale_names():
    import weave_moe
    from integrations.sglang import weave_moe_backend as ad
    from weave_moe import ops

    E, H, I = 2, 256, 128
    layer = types.SimpleNamespace(
        w13_weight=types.SimpleNamespace(data=torch.randint(0, 255, (E, 2 * I, H // 2), dtype=torch.uint8)),
        w2_weight=types.SimpleNamespace(data=torch.randint(0, 255, (E, H, I // 2), dtype=torch.uint8)),
        w13_scale_inv=types.SimpleNamespace(data=torch.ones((E, 2 * I, H // 64), dtype=torch.int32)),
        w2_scale_inv=types.SimpleNamespace(data=torch.ones((E, H, I // 64), dtype=torch.int32)),
        moe_runner_config=types.SimpleNamespace(activation="swiglu"),
    )
    with mock.patch.object(ops, "_detect_backend", lambda *a, **k: ("sm100", "fake")), \
            mock.patch.object(weave_moe, "_C", mock.MagicMock()):
        out = ad.prepare_moe_weights_for_weave(
            layer, precision_mode="fp4xfp4", weight_format="nvfp4",
            w13_scale=layer.w13_scale_inv.data, w2_scale=layer.w2_scale_inv.data,
            scale_names=("w13_scale_inv", "w2_scale_inv"), has_bias=False)
        assert out is layer._weave_weights
        # both weight and scale parameters were rebound in place (tuple -> data + scale)
        assert layer.w13_weight.data.shape[0] == E
        assert hasattr(layer.w13_scale_inv, "data")
        with pytest.raises(ValueError, match="bias"):
            ad.prepare_moe_weights_for_weave(layer, precision_mode="fp4xfp4", has_bias=True)


def test_p0f_availability_and_env_validation_hooks_exist():
    from integrations.sglang import weave_moe_backend as ad

    assert ad.is_weave_moe_available() is True
    ad.validate_weave_envs()  # default env is valid
    with mock.patch.dict("os.environ", {"SGLANG_WEAVE_MAX_TOKENS_PER_RANK": "-1"}):
        with pytest.raises(ValueError):
            ad.validate_weave_envs()
    with mock.patch.dict("os.environ", {"SGLANG_WEAVE_PRECISION": "bogus"}):
        with pytest.raises(ValueError):
            ad.validate_weave_envs()


def test_p0f_forward_refuses_unconfirmed_uniform_without_dp_stats():
    from integrations.sglang import weave_moe_backend as ad

    ad.clear_buffer_pool()
    group = types.SimpleNamespace(size=lambda: 4, rank=lambda: 0)
    be = ad.WeaveMoEBackend(group, max_tokens_per_rank=8)
    pool = ad.SharedBufferPool(spec=_sglang_spec(), key=("k",), buffer=object())
    be._layers[0] = ad.WeaveMoELayerState(layer_id=0, weights=object(), pool=pool)
    try:
        with pytest.raises(ValueError, match="not confirmed True"):
            be.forward(torch.zeros((4, 256)), layer_id=0,
                       hidden_states=torch.zeros((4, 256)),
                       topk_idx=torch.zeros((4, 2), dtype=torch.int64),
                       topk_weights=torch.ones((4, 2)))
    finally:
        ad.clear_buffer_pool()
