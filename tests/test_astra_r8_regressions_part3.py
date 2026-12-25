"""Astra Round 8 regressions (part 3): P0-G scale guards and P1 operational contracts."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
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


def _group(world, rank):
    return types.SimpleNamespace(size=lambda: world, rank=lambda: rank)


# --------------------------------------------------------------------------- P0-G
def test_p0g_allocate_symm_buffer_forwards_explicit_kernel_base_over_env():
    from weave_moe import ops

    seen = {}

    class Report:
        supported = True
        backend = "sm90"
        canonical_precision = "fp8xfp8"
        reason = ""

    def fake_supports(**kwargs):
        seen.update(kwargs)
        return Report()

    class FakeSm90Inner:
        def __init__(self):
            self.kernel_base = "v2"

    with mock.patch.dict(os.environ, {"WEAVE_KERNEL_BASE": "v1"}), \
            mock.patch.object(ops, "supports_moe_config", fake_supports), \
            mock.patch("weave_moe.mega.get_symm_buffer_for_sm90_mega_moe",
                       lambda *a, **k: FakeSm90Inner()):
        buf = ops.allocate_symm_buffer(
            _group(1, 0), num_experts=256, num_max_tokens_per_rank=16, num_topk=8,
            hidden_size=2048, intermediate_size=512, precision_mode="fp8xfp8",
            kernel_base="v2")
    assert seen.get("kernel_base") == "v2", seen
    assert isinstance(buf, ops.BaseSymmBuffer)


def _dtype_variants():
    variants = [("uint8", torch.uint8), ("float32", torch.float32)]
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if e8m0 is not None:
        variants.append(("float8_e8m0fnu", e8m0))
    return variants


@pytest.mark.parametrize("which", ["w13_scale", "w2_scale"])
@pytest.mark.parametrize("dtype_name", [n for n, _ in _dtype_variants()])
def test_p0g_per32_mxfp8_scales_refused_upfront_for_both_scales_all_dtypes(which, dtype_name):
    from weave_moe import ops

    E, H, I = 2, 512, 512
    dtype = dict(_dtype_variants())[dtype_name]
    w13 = torch.zeros((E, 2 * I, H), dtype=torch.float8_e4m3fn)
    w2 = torch.zeros((E, H, I), dtype=torch.float8_e4m3fn)
    # valid block-128 scales for the non-bad side
    ok_s13 = torch.ones((E, 2 * I, H // 128), dtype=torch.uint8)
    ok_s2 = torch.ones((E, H, I // 128), dtype=torch.uint8)
    bad_s13 = (torch.ones((E, 2 * I, H // 32), dtype=dtype)
               if which == "w13_scale" else ok_s13)
    bad_s2 = (torch.ones((E, H, I // 32), dtype=dtype)
              if which == "w2_scale" else ok_s2)
    buf = ops.BaseSymmBuffer(types.SimpleNamespace(), "sm100", "fp8xfp4")
    dequant_calls = []
    with mock.patch.object(ops, "_dequant_block_fp8_2d",
                           lambda *a, **k: dequant_calls.append(1)):
        with pytest.raises(ValueError, match="per-32"):
            ops.transform_moe_weights(
                w13, w2, w13_scale=bad_s13, w2_scale=bad_s2, sym_buffer=buf,
                precision_mode="fp8xfp4", weight_format="mxfp4")
    assert dequant_calls == [], "per-32 MXFP8 scales must be refused before any dequant"


# --------------------------------------------------------------------------- P1
def test_p1_summary_formats_none_durations_as_na_while_json_keeps_null():
    from weave_moe.costmodel.model import SelectionExplanation

    exp = SelectionExplanation(
        hardware={"hw_id": "sm103_nvidia_b300_148sm_ep4", "ep": 4},
        model={"E": 256, "K": 8, "H": 2048, "I": 512, "ep": 4,
               "mma_type": "fp8xfp4", "kernel_base": "v1"},
        routing={"S": 2048, "rows_total": 16384, "routing_form": "uniform"},
        selected={"name": "compiled_default", "predicted_us": None,
                  "bottleneck": None, "decomposition_available": False,
                  "terms": {"T_mma_tc": None, "predicted_us": None}},
        candidates=[{"name": "rival", "predicted_us": None, "bottleneck": None}],
        decision={}, parity={})
    text = exp.summary()
    assert "predicted n/a us" in text
    assert "T_mma_tc=n/a" in text
    assert "rival rival" in text and "n/a us" in text
    doc = json.loads(exp.to_json())
    assert doc["selected"]["predicted_us"] is None
    assert doc["selected"]["terms"]["T_mma_tc"] is None

    # Reproduce the exact ASTRA R8 crash context: B300 v1 MiniMax-M3 S=2048 has no
    # plan/variant terms; summary() must render n/a instead of raising on None.__format__.
    import warnings
    from weave_moe.costmodel.explain import explain_selection

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        real = explain_selection(model="minimax-m3", ep=4,
                                 hw_id="sm103_nvidia_b300_148sm_ep4",
                                 precision="fp8xfp4", kernel_base="v1", tokens=2048)
    txt = real.summary()
    assert isinstance(txt, str)
    assert "predicted n/a us" in txt
    assert "T_mma_tc=n/a" in txt
    real_doc = json.loads(real.to_json())
    assert real_doc["selected"]["predicted_us"] is None
    # Human-readable CLI must not crash with NoneType.__format__ either.
    p_cli = subprocess.run(
        [sys.executable, "-m", "weave_moe.cli", "explain", "--model", "minimax-m3",
         "--hw-id", "sm103_nvidia_b300_148sm_ep4", "--ep", "4",
         "--precision", "fp8xfp4", "--kernel-base", "v1",
         "--tokens", "2048", "--routing", "zipf:1.2"],
        cwd=str(ROOT), capture_output=True, text=True)
    assert p_cli.returncode == 0, (p_cli.returncode, p_cli.stdout[-1500:], p_cli.stderr[-1500:])
    assert "selected compiled_default" in p_cli.stdout
    assert "predicted n/a us" in p_cli.stdout


def test_p1_cli_synthetic_routing_explain_passes_on_all_platforms():
    import importlib.util as _ilu

    spec = _ilu.spec_from_file_location("verify_pkg_r8", ROOT / "tools" / "ci" / "verify_pkg.py")
    vp = _ilu.module_from_spec(spec)
    spec.loader.exec_module(vp)

    for hwid, ep in (("sm103_nvidia_b300_148sm_ep2", 2),
                     ("sm103_nvidia_b300_148sm_ep4", 4),
                     ("sm90_nvidia_h20_78sm_ep2", 2),
                     ("gfx942_amd_instinct_mi308x_80cu_ep8", 8)):
        p = subprocess.run(
            [sys.executable, "-m", "weave_moe.cli", "explain",
             "--model", "qwen3.5-35b", "--hw-id", hwid, "--ep", str(ep),
             "--tokens", "1024", "--routing", "zipf:1.2", "--json"],
            cwd=str(ROOT), capture_output=True, text=True)
        assert p.returncode == 0, (hwid, p.returncode, p.stdout[-2000:], p.stderr[-2000:])
        doc = json.loads(p.stdout)
        assert doc["selected"]["predicted_us"] is not None
        assert doc["routing"]["form"] in ("flat_vector", "synthetic")
        assert doc["routing"]["S"] == 1024
        assert len(doc["routing"]["vec"]) == 256 + 2 * ep
        ok, detail = vp._validate_explain_doc(doc, str(ROOT))
        assert ok, (hwid, detail)


def test_p1_guard_bare_txt_and_lst_missing_files_fail_closed(tmp_path):
    for name in ("__r8_missing__.txt", "__r8_missing__.lst"):
        env = dict(os.environ, WEAVE_GUARD_DENYLIST=name)
        p = subprocess.run([sys.executable, str(ROOT / "tools/ci/guard.py"), "--check"],
                           capture_output=True, text=True, env=env, cwd=str(ROOT))
        assert p.returncode != 0, name
        assert "missing or unreadable" in (p.stdout + p.stderr), p.stderr


def test_p1_guard_inline_terms_env_is_separate_from_file_denylist():
    env = dict(os.environ, WEAVE_GUARD_DENYLIST_INLINE="routing_cost_core")
    p = subprocess.run([sys.executable, str(ROOT / "tools/ci/guard.py"), "--check"],
                       capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert p.returncode != 0
    assert "denylisted private identity" in (p.stdout + p.stderr), p.stderr


def test_p1_guard_fails_closed_on_stat_and_read_oserror():
    spec = importlib.util.spec_from_file_location("guard_r8", ROOT / "tools/ci/guard.py")
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    target = guard.ROOT / "weave_moe" / "ops.py"
    orig_stat = Path.stat
    orig_read = Path.read_text

    def bad_stat(self, *a, **k):
        if self == target:
            raise OSError("stat denied")
        return orig_stat(self, *a, **k)

    def bad_read(self, *a, **k):
        if self == target:
            raise OSError("read denied")
        return orig_read(self, *a, **k)

    guard.ERRORS.clear()
    with mock.patch.object(guard, "_tracked_files", lambda: [target]), \
            mock.patch.object(Path, "stat", bad_stat):
        guard.check_sanitization()
    assert any("cannot stat scanned file" in e for e in guard.ERRORS), guard.ERRORS

    guard.ERRORS.clear()
    with mock.patch.object(guard, "_tracked_files", lambda: [target]), \
            mock.patch.object(Path, "read_text", bad_read):
        guard.check_sanitization()
    assert any("cannot read scanned file" in e for e in guard.ERRORS), guard.ERRORS


def test_p1_amd_runtime_close_nested_finally_all_four_outcomes():
    from weave_moe.backends.amd.runtime import AMDEP8Runtime

    def make(arena_raises=False, pool_raises=False):
        rt = object.__new__(AMDEP8Runtime)
        rt._ctx = rt._ctx_key = rt._entry = rt._artifact = rt._selection = None
        rt._weight_key = rt._ck_weights = rt._collective_key = None
        rt._weight_cache, rt._weight_refs = {}, {}
        rt._artifact_cache, rt._entry_cache = {}, {}
        calls = []

        class Res:
            def __init__(self, name, raises):
                self.name, self.raises = name, raises

            def close(self):
                calls.append(self.name)
                if self.raises:
                    raise RuntimeError(f"{self.name} boom")

        rt.arena = Res("arena", arena_raises)
        rt.pool = Res("pool", pool_raises)
        return rt, calls

    # ok
    rt, calls = make()
    rt.close()
    assert calls == ["arena", "pool"] and rt.arena is None and rt.pool is None
    rt.close()  # idempotent
    assert calls == ["arena", "pool"]

    # arena raises: pool.close MUST still run, arena error propagates
    rt, calls = make(arena_raises=True)
    with pytest.raises(RuntimeError, match="arena boom"):
        rt.close()
    assert calls == ["arena", "pool"] and rt.arena is None and rt.pool is None

    # pool raises: arena closed, pool error propagates
    rt, calls = make(pool_raises=True)
    with pytest.raises(RuntimeError, match="pool boom"):
        rt.close()
    assert calls == ["arena", "pool"] and rt.arena is None and rt.pool is None

    # both raise: both attempted, state cleared, RuntimeError propagates
    rt, calls = make(arena_raises=True, pool_raises=True)
    with pytest.raises(RuntimeError, match="pool boom"):
        rt.close()
    assert calls == ["arena", "pool"] and rt.arena is None and rt.pool is None


def test_p1_ep8_pool_close_checks_megakernel_unload_rc_and_releases_all_entries():
    from weave_moe.backends.amd.ep8_runtime import PersistentLauncherPool

    class UnloadFn:
        def __init__(self, rc, record):
            self._rc = rc
            self._record = record
            self.argtypes = None
            self.restype = None

        def __call__(self, err, length):
            self._record.append((err, length))
            return self._rc

    pool = object.__new__(PersistentLauncherPool)
    pool._closed = False
    pool.work_dir = None
    calls = []
    libs = []
    handles = {}
    for i, rc in enumerate((0, 7, 3)):
        fn = UnloadFn(rc, calls)
        lib = types.SimpleNamespace(megakernel_unload=fn, _handle=None)
        libs.append(lib)
        handles[("co", "sym", str(i))] = {"lib": lib, "err": None, "packet": b"p"}
    pool._handles = handles
    with pytest.raises(RuntimeError) as ctx:
        pool.close()
    msg = str(ctx.value)
    assert "megakernel_unload" in msg and "rc=7" in msg and "rc=3" in msg, msg
    assert len(calls) == 3, "all remaining handles must be released before raising"
    assert pool._handles == {}
    assert all(entry["lib"] is None for entry in handles.values())
    assert pool._closed is True
