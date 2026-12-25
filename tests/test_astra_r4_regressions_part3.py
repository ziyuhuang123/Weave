"""Astra Round 4 regressions (part 3): explain, AMD lifecycle, SGLang contract, legacy paths."""
from __future__ import annotations

import json
import subprocess
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------- B13: explain
def test_explain_fingerprint_handles_gfx942_and_round_trips_every_platform():
    from weave_moe.costmodel import explain as ex, model as cm

    for hwid, ep in (("gfx942_amd_instinct_mi308x_80cu_ep8", 8),
                     ("sm90_nvidia_h20_78sm_ep8", 8),
                     ("sm103_nvidia_b300_148sm_ep4", 4)):
        doc = json.loads(cm.resolve_hw_profile_path(hwid).read_text())
        hw = ex._fingerprint_from_l0(doc, ep)
        assert hw.hw_id == hwid, f"{hwid} round-tripped as {hw.hw_id}"
    amd = ex._fingerprint_from_l0(
        json.loads(cm.resolve_hw_profile_path("gfx942_amd_instinct_mi308x_80cu_ep8").read_text()), 8)
    assert amd.family == "cdna3" and amd.gcn_arch == "gfx942"


@pytest.mark.parametrize("hwid,ep,base", [
    ("gfx942_amd_instinct_mi308x_80cu_ep8", 8, "v1"),
    ("sm90_nvidia_h20_78sm_ep2", 2, "v1"),
    ("sm90_nvidia_h20_78sm_ep4", 4, "v1"),
    ("sm90_nvidia_h20_78sm_ep8", 8, "v1"),
    ("sm103_nvidia_b300_148sm_ep4", 4, "v2"),
])
def test_explain_matches_the_production_evaluator_bit_exactly(hwid, ep, base):
    import warnings

    from weave_moe.costmodel.explain import explain_selection

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = explain_selection(model=dict(E=256, K=8, H=2048, I=512), ep=ep,
                              hw_id=hwid, tokens=1024)
    assert d.decision["kernel_base"] == base
    sel = d.selected
    runtime_us, formula_us = sel["predicted_us"], sel["formula_predicted_us"]
    assert runtime_us is not None and formula_us is not None
    assert abs(runtime_us - formula_us) <= 1e-9, f"{hwid}: {runtime_us} vs {formula_us}"


def test_explain_empty_candidate_plan_does_not_crash(monkeypatch):
    """The compiled default with no heuristic block_m must still decompose, not crash.

    ``max()`` over the candidate block_m list used to raise on an empty sequence.  Drive
    the real fallback: the plan selects ``compiled_default`` and the host heuristic has no
    block_m for the shape, so explain must fall back to the candidates' own block_m.
    """
    import warnings

    from weave_moe.costmodel import explain as ex
    from weave_moe.mega import periodic as pe

    monkeypatch.setattr(pe, "_select_vec", lambda *a, **k: (0, None, "compiled_default"))
    monkeypatch.setattr(pe, "_cpp_default_block_m", lambda *a, **k: None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = ex.explain_selection(model=dict(E=256, K=8, H=2048, I=512), ep=8,
                                 hw_id="sm90_nvidia_h20_78sm_ep8", tokens=1024)
    assert d.selected["name"] == "compiled_default"
    assert d.selected["formula_predicted_us"] > 0.0
    assert d.candidates, "the fallback must still produce a decomposition"


def test_missing_site_snapshot_returns_none_instead_of_another_layers_selection():
    """A shared buffer's global last_selection belongs to another layer: report missing."""
    from weave_moe.costmodel import explain as ex

    class _Group:
        @staticmethod
        def size():
            return 4

    class _Buf:
        num_experts, num_topk = 256, 8
        hidden, intermediate_hidden = 2048, 512
        num_shared_experts, num_max_tokens_per_rank = 0, 128
        group = _Group()
        # A dispatch on some *other* site left this buffer-global selection behind.
        last_selection = types.SimpleNamespace(
            source="explicit", variant="bm64+dw8", predicted_us=1.0,
            profile_path=None, features_age=0, sample_step=0)

    assert ex.explain_last_selection(_Buf(), site="layer_7") is None


def test_site_snapshot_is_recorded_only_after_a_successful_dispatch():
    src = (ROOT / "weave_moe/backends/nv/__init__.py").read_text()
    dispatch = src.index("out = _weave_dispatch(")
    record = src.index("_record_site_snapshot(sym_buffer, outer_buf, site, selection,", dispatch)
    assert record > dispatch, "the snapshot must follow the dispatch, not precede it"


# --------------------------------------------------------- B14: AMD lifecycle + cache root
def test_amd_cache_root_prefers_xdg_over_home(tmp_path, monkeypatch):
    from weave_moe.backends.amd.amd_co import cache_root

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert cache_root() == tmp_path / "weave_moe"
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert cache_root() == Path.home() / ".cache" / "weave_moe"


def test_persistent_launcher_pool_close_is_idempotent(tmp_path):
    from weave_moe.backends.amd.ep8_runtime import PersistentLauncherPool

    launcher = tmp_path / "launcher.so"
    launcher.write_bytes(b"stub")
    work = tmp_path / "work"
    work.mkdir()
    pool = PersistentLauncherPool(launcher, work, 0)
    pool.close()
    pool.close()
    assert pool._closed and not pool._handles


def test_amd_runtime_close_is_idempotent():
    from weave_moe.backends.amd.runtime import AMDEP8Runtime

    rt = AMDEP8Runtime.__new__(AMDEP8Runtime)
    for attr in ("_ctx", "_ctx_key", "_entry", "_artifact", "_selection", "_weight_key",
                 "_ck_weights", "_collective_key"):
        setattr(rt, attr, None)
    rt._weight_cache, rt._weight_refs = {}, {}
    rt._artifact_cache, rt._entry_cache = {}, {}
    rt.arena = None
    rt.pool = None
    rt.close()
    rt.close()
    assert rt.pool is None and rt.arena is None


def test_amd_timer_drop_releases_scratch_and_is_idempotent():
    from weave_moe.backends.amd.runtime import AMDEP8Timer

    t = AMDEP8Timer.__new__(AMDEP8Timer)
    t._artifacts = {"a": object()}
    t._sync_tok = object()
    t._hbm_prime_bufs = [object()]
    t.drop()
    t.drop()
    assert not t._artifacts and t._sync_tok is None and t._hbm_prime_bufs is None


def test_benchmark_history_tables_left_the_production_runtime():
    from weave_moe.backends.amd import ep8_runtime as R

    for name in ("SGLANG_EP8_US", "AITER_EP8_US", "DACSM_AMDBASE_EP8_US",
                 "SGLANG_US", "VLLM_EP8_US"):
        assert not hasattr(R, name), f"{name} is still in the production runtime"
    gfx = ROOT / "weave_moe/include/amd/gfx942"
    for rel in ("ep8/bench_ep8.py", "ep8/bench_race_ep8.py", "ep8/soak_race_ep8.py",
                "ep8/make_real_routes.py", "ep16/host/run_turbo512_vs_rccl.py"):
        assert not (gfx / rel).exists(), f"legacy research script still present: {rel}"


# ------------------------------------------------------------------- B15: SGLang contract
def _sglang_spec(**kw):
    from integrations.sglang.weave_moe_backend import BufferSpec

    base = dict(num_experts=16, num_max_tokens_per_rank=8, num_topk=2,
                hidden_size=256, intermediate_size=128)
    base.update(kw)
    return BufferSpec(**base)


def test_shared_pool_refcount_survives_another_backends_destroy(monkeypatch):
    from integrations.sglang import weave_moe_backend as ad

    ad.clear_buffer_pool()
    monkeypatch.setattr(ad.weave_ops, "allocate_symm_buffer",
                        lambda *a, **k: types.SimpleNamespace(destroy=lambda: None))
    group = types.SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    spec = _sglang_spec()
    p1 = ad.get_shared_buffer(group, spec).acquire()
    p2 = ad.get_shared_buffer(group, spec).acquire()
    assert p1 is p2 and p1.refcount == 2
    assert p1.release() == 1
    assert not p1._destroyed, "destroying one owner killed the other backend's pool"
    assert p1.release() == 0
    assert p1._destroyed
    ad.clear_buffer_pool()


def test_precompiled_latch_only_set_when_something_was_compiled(monkeypatch):
    from integrations.sglang import weave_moe_backend as ad

    pool = ad.SharedBufferPool(spec=_sglang_spec(), key=("k",), buffer=object())
    monkeypatch.setattr(ad.weave_ops, "precompile_mega_moe_variants", lambda *a, **k: 0)
    assert pool.precompile(None) == 0
    assert pool._precompiled is False, "a zero-build precompile must stay retryable"
    monkeypatch.setattr(ad.weave_ops, "precompile_mega_moe_variants", lambda *a, **k: 3)
    assert pool.precompile(None) == 3
    assert pool._precompiled is True
    assert pool.precompile(None) == 0


def test_build_layer_is_idempotent(monkeypatch):
    from integrations.sglang import weave_moe_backend as ad

    ad.clear_buffer_pool()
    group = types.SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    calls = []
    monkeypatch.setattr(ad.weave_ops, "allocate_symm_buffer",
                        lambda *a, **k: types.SimpleNamespace(destroy=lambda: None))
    monkeypatch.setattr(ad.weave_ops, "transform_moe_weights",
                        lambda *a, **k: calls.append(1) or object())
    monkeypatch.setattr(ad, "supports_weave_layer",
                        lambda *a, **k: types.SimpleNamespace(supported=True, reason="ok"))
    be = ad.WeaveMoEBackend(group, max_tokens_per_rank=8)
    kw = dict(num_experts=16, num_topk=2, hidden_size=256, intermediate_size=128)
    s1 = be.build_layer(0, object(), object(), **kw)
    s2 = be.build_layer(0, object(), object(), **kw)
    assert s1 is s2 and len(calls) == 1, "duplicate build_layer re-transformed the weights"
    ad.clear_buffer_pool()


def test_allocate_weave_moe_buffers_scans_layer_configs_and_model(monkeypatch):
    from integrations.sglang import weave_moe_backend as ad

    ad.clear_buffer_pool()
    group = types.SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    made = []
    monkeypatch.setattr(ad.weave_ops, "allocate_symm_buffer",
                        lambda *a, **k: made.append(k) or types.SimpleNamespace(destroy=lambda: None))
    monkeypatch.setattr(ad, "validate_weave_layer", lambda *a, **k: None)
    cfgs = [dict(num_experts=16, top_k=2, hidden_size=256, intermediate_size=128)]
    be = ad.allocate_weave_moe_buffers(group, cfgs, max_tokens_per_rank=8)
    assert len(made) == 1 and be._pools_by_key

    class _Layer:
        num_experts, hidden_size, intermediate_size_per_partition, top_k = 16, 256, 128, 2
        layer_id = 3
        _weave_precision = "fp8xfp8"
        _weave_weights = object()

    class _Model:
        def modules(self):
            return [_Layer()]

    made.clear()
    ad.clear_buffer_pool()
    be2 = ad.allocate_weave_moe_buffers(group, model=_Model(), max_tokens_per_rank=8)
    assert len(made) == 1 and be2._pools_by_key
    with pytest.raises(ValueError, match="found no MoE layers"):
        ad.allocate_weave_moe_buffers(group, [], max_tokens_per_rank=8)
    ad.clear_buffer_pool()


def test_sglang_contract_entrypoints_exist():
    from integrations.sglang import weave_moe_backend as ad

    for name in ("weave_quant_info", "prepare_moe_weights_for_weave",
                 "allocate_weave_moe_buffers", "WeaveMoeQuantInfo",
                 "resolve_weave_max_tokens_per_rank"):
        assert hasattr(ad, name), f"missing SGLang contract entrypoint {name}"
    info = ad.weave_quant_info(types.SimpleNamespace(
        should_fuse_routed_scaling_factor_in_topk=False))
    assert info.apply_routed_scaling_factor is True
    src = (ROOT / "integrations/sglang/weave_moe_backend.py").read_text()
    assert '@register_fused_func("weave", "weave")' in src
    assert "StandardCombineInput(hidden_states=" in src


def test_non_uniform_batch_without_global_count_is_refused():
    from integrations.sglang import weave_moe_backend as ad

    ad.clear_buffer_pool()
    group = types.SimpleNamespace(size=lambda: 4, rank=lambda: 0)
    be = ad.WeaveMoEBackend(group, max_tokens_per_rank=8)
    pool = ad.SharedBufferPool(spec=_sglang_spec(), key=("k",), buffer=object())
    be._layers[0] = ad.WeaveMoELayerState(layer_id=0, weights=object(), pool=pool)
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError, match="tokens_uniform=False requires"):
        be.forward(torch.zeros((4, 256)), layer_id=0,
                   hidden_states=torch.zeros((4, 256)),
                   topk_idx=torch.zeros((4, 2), dtype=torch.int64),
                   topk_weights=torch.ones((4, 2)),
                   tokens_uniform=False)
    ad.clear_buffer_pool()


def test_adapter_still_calls_only_the_five_public_ops_apis():
    import re

    src = (ROOT / "integrations/sglang/weave_moe_backend.py").read_text()
    used = set(re.findall(r"weave_ops\.([A-Za-z_][A-Za-z0-9_]*)", src))
    allowed = {"supports_moe_config", "allocate_symm_buffer", "transform_moe_weights",
               "precompile_mega_moe_variants", "weave_mega_moe"}
    assert used <= allowed, f"adapter reached beyond the public API: {used - allowed}"


# --------------------------------------------------------------- B16: legacy file migration
@pytest.mark.parametrize("rel,stale", [
    ("tests/test_amd_ep8_timer.py", "mega/amd_ep8.py"),
    ("tests/test_amd_ep8_host_caching.py", 'MEGA / "amd_ep8.py"'),
    ("tests/test_amd_knob_build_matrix.py", "include/deep_gemm/impls/amd"),
    ("tests/test_amd_ep8_repo_runtime.py", "include/deep_gemm/impls/amd"),
    ("tests/test_b3v2_v2_knob_contracts.py", "v2_inference"),
    ("tools/ci/verify_pkg.py", "weave_moe/mega/profiles/"),
    ("CMakeLists.txt", "csrc/python_api.cpp"),
])
def test_legacy_files_no_longer_reference_pre_refactor_paths(rel, stale):
    text = (ROOT / rel).read_text()
    assert stale not in text, f"{rel} still references {stale}"


def test_cmakelists_points_at_the_vendor_first_sources():
    text = (ROOT / "CMakeLists.txt").read_text()
    assert "csrc/nv/python_api.cpp" in text
    assert "csrc/nv/indexing/main.cu" in text
    assert "weave_moe/include/nv" in text and "weave_moe/include/amd" in text
    assert (ROOT / "csrc/nv/python_api.cpp").is_file()
    assert (ROOT / "csrc/nv/indexing/main.cu").is_file()


def test_amd_ep8_do_scatter_preprocessor_matrix_compiles_and_matches_contract(tmp_path):
    """R26-1: small-token CTA cap and V1988_DRAIN_GATED must compose cleanly across all 4 guard states."""
    import shutil

    hdr = (ROOT / "weave_moe/include/amd/gfx942/ep8/include/weave_comm_4wave.hpp").read_text(encoding="utf-8")
    start_marker = "  bool do_scatter = true;"
    end_marker = "  if (do_scatter)\n  {"
    i0 = hdr.index(start_marker)
    i1 = hdr.index(end_marker, i0) + len(end_marker)
    snippet = hdr[i0:i1]
    assert "if (allow_scatter)" not in snippet and "if (v1988_drain)" not in snippet

    cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if cxx is None:
        return  # Linux GH CI always has g++; static snippet check already passed above.

    harness = (
        "#include <cstdio>\n"
        "#include <cstdint>\n"
        "static inline unsigned __builtin_amdgcn_readfirstlane(unsigned x) { return x; }\n"
        "struct E { unsigned t_local; unsigned world; };\n"
        "static bool eval_scatter(unsigned cta, unsigned tid, unsigned t_local, unsigned world) {\n"
        "  E e{t_local, world};\n"
        "  (void)e; (void)cta; (void)tid;\n"
        "  bool entered = false;\n"
        + snippet + "\n"
        "    entered = true;\n"
        "  }\n"
        "  return entered;\n"
        "}\n"
        "int main() {\n"
        "  const unsigned ws[2] = {4u, 8u};\n"
        "  const unsigned ctas[2] = {63u, 64u};\n"
        "  const unsigned ts[4] = {0u, 1u, 8u, 9u};\n"
        "  const unsigned waves[4] = {0u, 3u, 4u, 7u};\n"
        "  for (unsigned w : ws)\n"
        "    for (unsigned c : ctas)\n"
        "      for (unsigned t : ts)\n"
        "        for (unsigned wv : waves)\n"
        "          std::printf(\"%u,%u,%u,%u:%d\\n\", w, c, t, wv, eval_scatter(c, wv << 6u, t, w) ? 1 : 0);\n"
        "  return 0;\n"
        "}\n"
    )
    src = tmp_path / "test_do_scatter.cpp"
    src.write_text(harness, encoding="utf-8")

    # All 4 combinations of (small-token CTA cap active/inactive) x (V1988_DRAIN_GATED 0/1)
    # including Variant P (WEAVE_SCATTER_OWNER=comm_only, active_sms=0, wave_split=1).
    cases = [
        ("cap1_gated0", dict(WEAVE_SCATTER_ACTIVE_SMS=0, WEAVE_CU_WAVE_SPLIT=0, WEAVE_SM0_STREAM_SCHED=0,
                             V1988_DRAIN_GATED=0, V1988_SCATTER_CTAS=80, WEAVE_SCATTER_WARPS=0,
                             WEAVE_SCATTER_OWNER_EXPLICIT=0, WEAVE_SCATTER_OWNER=0)),
        ("cap1_gated1_variantP", dict(WEAVE_SCATTER_ACTIVE_SMS=0, WEAVE_CU_WAVE_SPLIT=1, WEAVE_SM0_STREAM_SCHED=0,
                                      V1988_DRAIN_GATED=1, V1988_SCATTER_CTAS=80, WEAVE_SCATTER_WARPS=0,
                                      WEAVE_SCATTER_OWNER_EXPLICIT=1, WEAVE_SCATTER_OWNER=1)),
        ("cap1_gated1_sw4", dict(WEAVE_SCATTER_ACTIVE_SMS=0, WEAVE_CU_WAVE_SPLIT=0, WEAVE_SM0_STREAM_SCHED=0,
                                 V1988_DRAIN_GATED=1, V1988_SCATTER_CTAS=80, WEAVE_SCATTER_WARPS=4,
                                 WEAVE_SCATTER_OWNER_EXPLICIT=0, WEAVE_SCATTER_OWNER=0)),
        ("cap0_split3_gated1", dict(WEAVE_SCATTER_ACTIVE_SMS=0, WEAVE_CU_WAVE_SPLIT=3, WEAVE_SM0_STREAM_SCHED=0,
                                    V1988_DRAIN_GATED=1, V1988_SCATTER_CTAS=80, WEAVE_SCATTER_WARPS=0,
                                    WEAVE_SCATTER_OWNER_EXPLICIT=1, WEAVE_SCATTER_OWNER=0)),
        ("cap0_sm0_gated0", dict(WEAVE_SCATTER_ACTIVE_SMS=0, WEAVE_CU_WAVE_SPLIT=0, WEAVE_SM0_STREAM_SCHED=1,
                                 V1988_DRAIN_GATED=0, V1988_SCATTER_CTAS=80, WEAVE_SCATTER_WARPS=0,
                                 WEAVE_SCATTER_OWNER_EXPLICIT=0, WEAVE_SCATTER_OWNER=0)),
        ("cap0_sms64_gated1", dict(WEAVE_SCATTER_ACTIVE_SMS=64, WEAVE_CU_WAVE_SPLIT=0, WEAVE_SM0_STREAM_SCHED=0,
                                   V1988_DRAIN_GATED=1, V1988_SCATTER_CTAS=64, WEAVE_SCATTER_WARPS=0,
                                   WEAVE_SCATTER_OWNER_EXPLICIT=0, WEAVE_SCATTER_OWNER=0)),
    ]
    for name, defs in cases:
        exe = tmp_path / f"bin_{name}"
        flags = [f"-D{k}={v}" for k, v in defs.items()]
        comp = subprocess.run([cxx, "-std=c++17", "-Wall", "-Werror", *flags, str(src), "-o", str(exe)],
                              capture_output=True, text=True)
        assert comp.returncode == 0, f"{name} compile failed:\n{comp.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        cap_on = (defs["WEAVE_SCATTER_ACTIVE_SMS"] == 0 and defs["WEAVE_CU_WAVE_SPLIT"] != 3
                  and defs["WEAVE_SM0_STREAM_SCHED"] == 0)
        for line in run.stdout.splitlines():
            lhs, rhs = line.split(":")
            w, c, t, wv = (int(x) for x in lhs.split(","))
            exp = True
            if cap_on:
                exp = exp and ((c < 64) or (w != 8) or (((t - 1) & 0xFFFFFFFF) >= 8))
            if defs["V1988_DRAIN_GATED"]:
                gated = c < defs["V1988_SCATTER_CTAS"]
                if defs["WEAVE_SCATTER_WARPS"] != 0:
                    gated = gated and (wv < defs["WEAVE_SCATTER_WARPS"])
                if defs["WEAVE_SCATTER_OWNER_EXPLICIT"] != 0:
                    gated = gated and ((wv < 4) if defs["WEAVE_SCATTER_OWNER"] == 0 else (wv >= 4))
                exp = exp and gated
            assert int(rhs) == int(exp), f"{name} mismatch at (w={w},c={c},t={t},wv={wv}): got {rhs}, exp {int(exp)}"
