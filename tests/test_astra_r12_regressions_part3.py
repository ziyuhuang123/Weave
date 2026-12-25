"""Astra Round 12 regressions (part 3): P1-1 profile validation, P1-3/P1-4 guard, P1-5 dist, item-6 comments."""
from __future__ import annotations

import importlib.util
import io
import json
import sys
import tarfile
import warnings
import zipfile
from pathlib import Path
from unittest import mock

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / "weave_moe" / "costmodel" / "profiles"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_astra_r11_regressions as r11  # noqa: E402


def _verify_pkg():
    spec = importlib.util.spec_from_file_location(
        "verify_pkg_r12", ROOT / "tools" / "ci" / "verify_pkg.py")
    vp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vp)
    return vp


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


# =========================================================================== P1-1
def _valid_op_profile(root, filename="op__legacy.json"):
    path = root / filename
    op = {
        "schema": "weave_costmodel_op/v1",
        "hw_id": "hw_r12_legacy",
        "model": {"E": 8, "K": 2, "H": 64, "I": 32, "mma_type": "fp8xfp4", "ep": 4},
        "variants": [],
    }
    path.write_text(json.dumps(op), encoding="utf-8")
    return path, op


def _valid_legacy_doc(op_path, *, hw_id="hw_r12_legacy"):
    return {
        "schema": "weave_selection_explanation/v1",
        "profile": str(op_path),
        "model": {"ep": 2, "mma_type": "fp8xfp4"},
        "features": [{}, {}],
        "variants": [{"name": "v1", "terms": {
            "compute_us": 1.5, "communicate_us": 2.5, "bottleneck": "compute",
            "tau_us": 0.5, "t0_us": 0.1}}],
        "selected": "v1",
        "predicted_us": 3.0,
        "hardware": {"hw_id": hw_id},
    }


def test_p1_1_verify_pkg_closes_profile_purpose_precision_kernel_base(tmp_path):
    vp = _verify_pkg()
    hwid = "sm103_nvidia_b300_148sm_ep2"
    root = tmp_path / "venv"
    root.mkdir()

    doc = r11._modern_explain_doc()
    src_prof = Path(doc["decision"]["profile_path"])
    good = root / "hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2.json"
    good.write_text(src_prof.read_text(encoding="utf-8"), encoding="utf-8")

    def check_modern(profile_path):
        d = r11._modern_explain_doc()
        d["decision"]["profile_path"] = str(profile_path)
        return vp._validate_explain_doc(d, str(root), expected_hw_id=hwid)

    def _pdetail(detail):
        return detail.get("profile", "") if isinstance(detail, dict) else str(detail)

    ok, detail = check_modern(good)
    assert ok, detail

    # Same-GPU L0 hw__*.json swapped into modern explain is rejected (schema + prefix).
    l0 = PROFILES / "hw__sm103_nvidia_b300_148sm_ep2.json"
    l0_copy = root / l0.name
    l0_copy.write_text(l0.read_text(encoding="utf-8"), encoding="utf-8")
    ok, detail = check_modern(l0_copy)
    assert not ok and "hwmodel" in _pdetail(detail), detail
    l0_as_hwmodel = root / "hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2_l0.json"
    l0_as_hwmodel.write_text(l0.read_text(encoding="utf-8"), encoding="utf-8")
    ok, _ = check_modern(l0_as_hwmodel)
    assert not ok

    # Valid hwmodel content under a foreign hw__ filename is rejected by prefix too.
    good_as_hw = root / "hw__sm103_nvidia_b300_148sm_ep2.json"
    good_as_hw.write_text(src_prof.read_text(encoding="utf-8"), encoding="utf-8")
    ok, detail = check_modern(good_as_hw)
    assert not ok and "hwmodel__" in _pdetail(detail), detail

    # Wrong precision (bf16 / fp4xfp4) with the same hw_id/schema is rejected.
    base_doc = json.loads(src_prof.read_text(encoding="utf-8"))
    for bad_prec in ("bf16", "fp4xfp4"):
        bad = dict(base_doc)
        bad["precision"] = bad_prec
        bad_path = root / f"hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2_bad_{bad_prec}.json"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        ok, detail = check_modern(bad_path)
        assert not ok and "precision" in _pdetail(detail), detail

    # kernel_base mismatch is rejected when the explain document specifies one.
    bad_kb = dict(base_doc)
    bad_kb["kernel_base"] = "v1"
    bad_kb_path = root / "hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2_bad_kb.json"
    bad_kb_path.write_text(json.dumps(bad_kb), encoding="utf-8")
    ok, detail = check_modern(bad_kb_path)
    assert not ok and "kernel_base" in _pdetail(detail), detail

    # Cross-schema: op__ profile swapped into modern explain is rejected.
    op_path, op = _valid_op_profile(root)
    ok, _ = check_modern(op_path)
    assert not ok

    # Legacy OpProfile explain: valid op__ passes; hwmodel/hw__ swaps rejected.
    d_legacy = _valid_legacy_doc(op_path)
    ok, detail = vp._validate_explain_doc(d_legacy, str(root), expected_hw_id=None)
    assert ok, detail

    d_legacy["profile"] = str(good)
    ok, _ = vp._validate_explain_doc(d_legacy, str(root), expected_hw_id=None)
    assert not ok

    hw_legacy_path = root / "op__l0_swap.json"
    hw_legacy_path.write_text(l0.read_text(encoding="utf-8"), encoding="utf-8")
    d_legacy["profile"] = str(hw_legacy_path)
    ok, _ = vp._validate_explain_doc(d_legacy, str(root), expected_hw_id=None)
    assert not ok

    # Legacy wrong precision rejected.
    bad_op = dict(op)
    bad_op["model"] = dict(op["model"], mma_type="bf16")
    bad_op_path = root / "op__bad_precision.json"
    bad_op_path.write_text(json.dumps(bad_op), encoding="utf-8")
    d_legacy["profile"] = str(bad_op_path)
    ok, detail = vp._validate_explain_doc(d_legacy, str(root), expected_hw_id=None)
    assert not ok and "precision" in _pdetail(detail), detail


def test_p1_1_legacy_nonfinite_or_negative_terms_are_rejected(tmp_path):
    vp = _verify_pkg()
    root = tmp_path / "venv"
    root.mkdir()
    op_path, _op = _valid_op_profile(root)
    base = _valid_legacy_doc(op_path)
    ok, detail = vp._validate_explain_doc(base, str(root), expected_hw_id=None)
    assert ok, detail

    for field, bad in (
            ("compute_us", float("inf")),
            ("communicate_us", float("inf")),
            ("compute_us", float("nan")),
            ("tau_us", float("inf")),
            ("tau_us", -1.0),
            ("t0_us", float("nan"))):
        d = json.loads(json.dumps(base))
        d["variants"][0]["terms"][field] = bad
        ok, _ = vp._validate_explain_doc(d, str(root), expected_hw_id=None)
        assert not ok, (field, bad)

    d = json.loads(json.dumps(base))
    d["variants"][0]["total_us"] = float("inf")
    ok, _ = vp._validate_explain_doc(d, str(root), expected_hw_id=None)
    assert not ok


# =========================================================================== P1-3/P1-4
def test_p1_3_p1_4_guard_recursive_scripts_and_exact_private_cd(tmp_path):
    guard = r11._guard_module()
    assert guard.PRIVATE_CD_GPU_TESTS == {
        "test_sm103_quant_reference.py", "test_perf_selector_identity.py",
        "test_gpu_ci_bridge.py", "test_gpu_ci_r7_closure.py",
        "test_gpu_ci_r9_closure.py", "test_gpu_ci_r11_closure.py",
        "test_gpu_ci_r12_closure.py", "test_gpu_ci_r13_closure.py",
        "test_gpu_ci_r31_sclk_guard.py", "test_gpu_ci_r31_8_readiness.py",
        "test_gpu_ci_r31_8_cgroup.py", "test_gpu_ci_r31_8_prebuild_order.py",
        "test_gpu_ci_r31_8_gloo_leadin.py", "test_gpu_ci_r31_8_active_leadin.py",
        "test_gpu_ci_r31_9_counterbalance.py",
    }
    root = r11._minimal_guard_root(tmp_path)
    for name in guard.TOOLS_CI_FILES | guard.PRIVATE_CD_TOOLS_CI:
        (root / "tools/ci" / name).write_text("x\n", encoding="utf-8")
    (root / "tests/gpu").mkdir()
    for name in guard.PRIVATE_CD_GPU_FILES:
        (root / "tests/gpu" / name).write_text("x\n", encoding="utf-8")
    for name in guard.PRIVATE_CD_GPU_TESTS:
        (root / "tests" / name).write_text("x\n", encoding="utf-8")
    (root / "weave_moe/sub").mkdir(parents=True, exist_ok=True)
    (root / "weave_moe/include/amd/gfx942/ep8").mkdir(parents=True, exist_ok=True)
    (root / "weave_moe/include/amd/gfx942/ep8/make_route.py").write_text(
        "x\n", encoding="utf-8")

    with mock.patch.object(guard, "ROOT", root):
        guard.ERRORS.clear()
        guard.check_blueprint_tree(allow_private_cd=True)
        assert not guard.ERRORS, guard.ERRORS
        guard.ERRORS.clear()
        guard.check_blueprint_tree()
        errs = list(guard.ERRORS)
        for name in guard.PRIVATE_CD_GPU_TESTS:
            assert any(name in e for e in errs), (name, errs)
        assert any("agentmail_gpu_bridge.py" in e for e in errs), errs
        assert any("tests/: gpu/" in e for e in errs), errs

    for rel in ("tests/fixtures/make_real_routes.py",
                "tests/fixtures/run_turbo512_vs_rccl.py",
                "tests/fixtures/bench_ep8.py",
                "tests/fixtures/bench_race_ep8.py",
                "tests/fixtures/soak_race_ep8.py",
                "tests/fixtures/foo_bench_bar.py",
                "weave_moe/sub/bench_ep8.py",
                "weave_moe/sub/soak_race_ep8.py"):
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x\n", encoding="utf-8")
        with mock.patch.object(guard, "ROOT", root):
            guard.ERRORS.clear()
            guard.check_blueprint_tree(allow_private_cd=True)
            assert any(Path(rel).name in e for e in guard.ERRORS), (rel, guard.ERRORS)
        target.unlink()

    (root / "tests/test_gpu_ci_bench_ep8.py").write_text("x\n", encoding="utf-8")
    with mock.patch.object(guard, "ROOT", root):
        guard.ERRORS.clear()
        guard.check_blueprint_tree(allow_private_cd=True)
        assert any("test_gpu_ci_bench_ep8.py" in e for e in guard.ERRORS), guard.ERRORS
        guard.ERRORS.clear()
        guard.check_blueprint_tree()
        assert any("test_gpu_ci_bench_ep8.py" in e for e in guard.ERRORS), guard.ERRORS


# =========================================================================== P1-5
def _rewrite_wheel(src, dst, *, drop=(), rename=None, extra=()):
    with zipfile.ZipFile(src) as zin:
        entries = [(info.filename, zin.read(info.filename)) for info in zin.infolist()]
    with zipfile.ZipFile(dst, "w") as zout:
        for name, payload in entries:
            if name in drop:
                continue
            if rename and name in rename:
                name = rename[name]
            zout.writestr(name, payload)
        for name, payload in extra:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                zout.writestr(name, payload)


def _rewrite_sdist(src, dst, *, root="weave_moe-0.1.0",
                   drop_rel=(), rename_rel=None, extra_rel=()):
    with tarfile.open(src) as tin:
        entries = []
        for m in tin.getmembers():
            data = tin.extractfile(m).read() if m.isfile() else None
            entries.append((m, data))
    with tarfile.open(dst, "w:gz") as tout:
        for m, data in entries:
            rel = m.name.split("/", 1)[1] if "/" in m.name else m.name
            if rel in drop_rel:
                continue
            if rename_rel and rel in rename_rel:
                rel = rename_rel[rel]
            if m.isfile():
                info = tarfile.TarInfo(f"{root}/{rel}")
                info.size = len(data)
                tout.addfile(info, io.BytesIO(data))
            elif m.isdir():
                info = tarfile.TarInfo(f"{root}/{rel}")
                info.type = tarfile.DIRTYPE
                tout.addfile(info)
        for rel, data in extra_rel:
            info = tarfile.TarInfo(f"{root}/{rel}")
            info.size = len(data)
            tout.addfile(info, io.BytesIO(data))


def _variant_dist(tmp_path, name, wheel_kw=None, sdist_kw=None):
    from tools.ci import verify_dist as vd

    base = tmp_path / (name + "_src")
    r11._write_fake_dist(base)
    src_whl = base / "weave_moe-0.1.0-py3-none-any.whl"
    src_sd = base / "weave_moe-0.1.0.tar.gz"
    out = tmp_path / name
    out.mkdir(parents=True, exist_ok=True)
    _rewrite_wheel(src_whl, out / src_whl.name, **(wheel_kw or {}))
    _rewrite_sdist(src_sd, out / src_sd.name, **(sdist_kw or {}))
    return vd, out


def test_p1_5_verify_dist_authoritative_profiles_and_core_modules(tmp_path):
    from tools.ci import verify_dist as vd

    assert set(vd.REQUIRED_CORE_MODULES) == {
        "weave_moe/__init__.py", "weave_moe/ops.py", "weave_moe/cli.py",
        "weave_moe/costmodel/model.py", "weave_moe/costmodel/tiles.py",
        "weave_moe/costmodel/hwprobe.py", "weave_moe/costmodel/gemmcurve.py",
        "weave_moe/costmodel/calibrate.py", "weave_moe/costmodel/selector.py",
        "weave_moe/costmodel/explain.py", "weave_moe/mega/agreement.py",
    }
    assert len(vd.AUTHORITATIVE_PROFILES) == 39

    # Renaming one profile in BOTH wheel and sdist is rejected by exact set equality.
    old = "weave_moe/costmodel/profiles/hwmodel__sm100_nvidia_b200_152sm_ep4__fp8xfp4.json"
    new = "weave_moe/costmodel/profiles/hwmodel__renamed_fake__fp8xfp4.json"
    vd, out = _variant_dist(
        tmp_path, "renamed_both",
        wheel_kw={"rename": {old: new}},
        sdist_kw={"rename_rel": {old: new}})
    with pytest.raises(SystemExit) as exc:
        vd.main([str(out)])
    assert exc.value.code == 1

    # Missing core module in the wheel is rejected.
    vd, out = _variant_dist(
        tmp_path, "wheel_no_core",
        wheel_kw={"drop": {"weave_moe/costmodel/selector.py"}})
    with pytest.raises(SystemExit) as exc:
        vd.main([str(out)])
    assert exc.value.code == 1

    # Missing core module in the sdist is rejected.
    vd, out = _variant_dist(
        tmp_path, "sdist_no_core",
        sdist_kw={"drop_rel": {"weave_moe/mega/agreement.py"}})
    with pytest.raises(SystemExit) as exc:
        vd.main([str(out)])
    assert exc.value.code == 1

    # Duplicate wheel archive entry is rejected even if the profile set is intact.
    vd, out = _variant_dist(
        tmp_path, "wheel_dup",
        wheel_kw={"extra": [("weave_moe/ops.py", b"duplicate")]})
    with pytest.raises(SystemExit) as exc:
        vd.main([str(out)])
    assert exc.value.code == 1

    # Duplicate sdist archive entry is rejected.
    vd, out = _variant_dist(
        tmp_path, "sdist_dup",
        sdist_kw={"extra_rel": [("weave_moe/ops.py", b"duplicate")]})
    with pytest.raises(SystemExit) as exc:
        vd.main([str(out)])
    assert exc.value.code == 1


def test_item6_comments_match_enforced_contracts():
    model = (ROOT / "weave_moe" / "costmodel" / "model.py").read_text(encoding="utf-8")
    head = model.split('"""', 2)[1]
    assert "weave_moe/mega/features.py" in head
    assert "lazy ``import torch``" in head
    assert "four-step" in head

    agreement = (ROOT / "weave_moe" / "mega" / "agreement.py").read_text(encoding="utf-8")
    assert "def site_identity" in agreement
    assert "verify_pins" in agreement
    assert "tokens_uniform=True" in agreement
    assert "buffer state" in agreement and "no pinned sites" in agreement

    nv = (ROOT / "weave_moe" / "backends" / "nv" / "__init__.py").read_text(encoding="utf-8")
    assert "type-preserving site identity" in nv
    assert "tokens_uniform=True" in nv
    assert "fails closed instead of falling back to compiled" in nv

    sglang = (ROOT / "integrations" / "sglang" / "weave_moe_backend.py").read_text(
        encoding="utf-8")
    assert "optional top-level ``try/except``" in sglang
    assert "sglang.srt.layers.moe.moe_runner.base" in sglang
    assert "degrades gracefully" in sglang
    assert "deferred into runtime helpers" in sglang
