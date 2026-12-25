"""Astra Round 11 regressions (part 3): P1-1 legacy explain, P1-2 verify_pkg, P1-3/4 guard, P1-5a dist."""
from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / "weave_moe" / "costmodel" / "profiles"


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


# --------------------------------------------------------------------------- P1-1
def _legacy_profile(hw_id="hw_r11_legacy"):
    from weave_moe.costmodel import model as cm

    variants = [
        cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16:128",
                            "WEAVE_GEMM2_CONFIG": "64:16:128"},
                   64, t0_us=4.0, tau_us=10.0, gamma_us=0.05),
        cm.Variant("bm96", {"WEAVE_GEMM1_CONFIG": "96:16", "WEAVE_GEMM2_CONFIG": "96:8"},
                   96, t0_us=4.0, tau_us=12.0, gamma_us=0.05),
    ]
    return cm.OpProfile(hw_id, {"E": 8, "K": 2, "H": 64, "I": 32, "shared": 0,
                                "mma_type": "fp8xfp4", "ep": 4}, {}, variants)


def test_p1_1_legacy_op_profile_json_explain_works():
    from weave_moe.costmodel import explain as ex, model as cm

    prof = _legacy_profile()
    vec = [2] * 8 + [1] * 4 + [1] * 4
    exp = ex.explain_selection(prof, vec, num_experts=8, world=4, tokens=1.0,
                               routing="uniform", profile_path="/tmp/op__legacy.json")
    doc = json.loads(exp.to_json())
    assert doc["schema"] == "weave_selection_explanation/v1"
    assert doc["selected"] in [v["name"] for v in doc["variants"]]
    assert math.isfinite(float(doc["predicted_us"])) and float(doc["predicted_us"]) > 0


def test_p1_1_legacy_cli_explain_json_works(tmp_path):
    from weave_moe.costmodel import model as cm

    path = tmp_path / "op__legacy.json"
    cm.save_json(_legacy_profile().to_dict(), path)
    vec = [2] * 8 + [1] * 4 + [1] * 4
    proc = subprocess.run(
        [sys.executable, "-m", "weave_moe.cli", "explain", "--profile", str(path),
         "--vec", ",".join(str(v) for v in vec), "--json"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    doc = json.loads(proc.stdout)
    assert doc["schema"] == "weave_selection_explanation/v1"
    assert doc["selected"]


# --------------------------------------------------------------------------- P1-2
def _verify_pkg():
    spec = importlib.util.spec_from_file_location(
        "verify_pkg_r11", ROOT / "tools" / "ci" / "verify_pkg.py")
    vp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vp)
    return vp


_MODERN_DOC = None


def _modern_explain_doc():
    global _MODERN_DOC
    if _MODERN_DOC is None:
        proc = subprocess.run(
            [sys.executable, "-m", "weave_moe.cli", "explain", "--model", "qwen3.5-35b",
             "--hw-id", "sm103_nvidia_b300_148sm_ep2", "--ep", "2", "--tokens", "1024",
             "--routing", "zipf:1.2", "--json"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=180)
        assert proc.returncode == 0, (proc.stdout, proc.stderr)
        _MODERN_DOC = json.loads(proc.stdout)
    return json.loads(json.dumps(_MODERN_DOC))


def _legacy_doc(profile_path, *, hw_id="hw_r11_legacy", predicted_us=3.0):
    return {
        "schema": "weave_selection_explanation/v1",
        "profile": str(profile_path),
        "model": {"ep": 2, "mma_type": "fp8xfp4"},
        "features": [{}, {}],
        "variants": [{"name": "v1", "terms": {"compute_us": 1.5, "communicate_us": 2.5,
                                              "bottleneck": "compute"}}],
        "selected": "v1",
        "predicted_us": predicted_us,
        "hardware": {"hw_id": hw_id},
    }


def test_p1_2_verify_pkg_profile_json_and_identity_validation(tmp_path):
    vp = _verify_pkg()
    hwid = "sm103_nvidia_b300_148sm_ep2"
    root = tmp_path / "venv"
    root.mkdir()
    doc = _modern_explain_doc()
    src_prof = Path(doc["decision"]["profile_path"])
    good = root / "hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2.json"
    good.write_text(src_prof.read_text(encoding="utf-8"), encoding="utf-8")

    d = _modern_explain_doc()
    d["decision"]["profile_path"] = str(good)
    ok, detail = vp._validate_explain_doc(d, str(root), expected_hw_id=hwid)
    assert ok, detail

    # README.md is not a JSON profile.
    readme = root / "README.md"
    readme.write_text("# not json\n", encoding="utf-8")
    d = _modern_explain_doc()
    d["decision"]["profile_path"] = str(readme)
    ok, _ = vp._validate_explain_doc(d, str(root), expected_hw_id=hwid)
    assert not ok

    # A real JSON object that is not a Weave profile is rejected too.
    other = root / "other.json"
    other.write_text(json.dumps({"schema": "not_a_profile"}), encoding="utf-8")
    d = _modern_explain_doc()
    d["decision"]["profile_path"] = str(other)
    ok, _ = vp._validate_explain_doc(d, str(root), expected_hw_id=hwid)
    assert not ok

    # Swapping in another GPU's profile fails the embedded hw_id check.
    h20 = next(PROFILES.glob("hwmodel__sm90_nvidia_h20_78sm_ep2__*.json"))
    swapped = root / "hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2_swapped.json"
    swapped.write_text(h20.read_text(encoding="utf-8"), encoding="utf-8")
    d = _modern_explain_doc()
    d["decision"]["profile_path"] = str(swapped)
    ok, _ = vp._validate_explain_doc(d, str(root), expected_hw_id=hwid)
    assert not ok

    # Sibling prefix directory holding a real profile is outside venv_root.
    sibling = Path(str(root) + "_evil")
    sibling.mkdir()
    sib_prof = sibling / "hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2.json"
    sib_prof.write_text(src_prof.read_text(encoding="utf-8"), encoding="utf-8")
    d = _modern_explain_doc()
    d["decision"]["profile_path"] = str(sib_prof)
    ok, _ = vp._validate_explain_doc(d, str(root), expected_hw_id=hwid)
    assert not ok

    # Non-finite / non-positive predicted_us is rejected on modern AND legacy schemas.
    for bad in (float("inf"), float("-inf"), float("nan")):
        d = _modern_explain_doc()
        d["decision"]["profile_path"] = str(good)
        d["selected"]["predicted_us"] = bad
        ok, _ = vp._validate_explain_doc(d, str(root), expected_hw_id=hwid)
        assert not ok

    op_path = root / "op__legacy.json"
    op = {"schema": "weave_costmodel_op/v1", "hw_id": "hw_r11_legacy",
          "model": {"E": 8, "K": 2, "H": 64, "I": 32, "mma_type": "fp8xfp4", "ep": 4},
          "variants": []}
    op_path.write_text(json.dumps(op), encoding="utf-8")
    legacy = _legacy_doc(op_path)
    ok, detail = vp._validate_explain_doc(legacy, str(root), expected_hw_id="hw_r11_legacy")
    assert ok, detail
    for bad in (float("inf"), float("-inf"), float("nan"), 0.0, -1.0):
        l = _legacy_doc(op_path, predicted_us=bad)
        ok, _ = vp._validate_explain_doc(l, str(root), expected_hw_id="hw_r11_legacy")
        assert not ok, bad
    # hardware.hw_id mismatch is rejected on the legacy schema too.
    for expected in ("hw_r11_legacy", None):
        l = _legacy_doc(op_path, hw_id="hw_other")
        ok, _ = vp._validate_explain_doc(l, str(root), expected_hw_id=expected)
        assert not ok, expected
    # Legacy profile identity mismatch / README / sibling prefix are all rejected.
    swapped_hw = root / "op__other_hw.json"
    swapped_hw.write_text(json.dumps({**op, "hw_id": "hw_other"}), encoding="utf-8")
    ok, _ = vp._validate_explain_doc(_legacy_doc(swapped_hw), str(root),
                                     expected_hw_id="hw_r11_legacy")
    assert not ok
    ok, _ = vp._validate_explain_doc(_legacy_doc(readme), str(root),
                                     expected_hw_id="hw_r11_legacy")
    assert not ok
    sib_op = sibling / "op__legacy.json"
    sib_op.write_text(op_path.read_text(encoding="utf-8"), encoding="utf-8")
    ok, _ = vp._validate_explain_doc(_legacy_doc(sib_op), str(root),
                                     expected_hw_id="hw_r11_legacy")
    assert not ok


# --------------------------------------------------------------------------- P1-3/4
def _guard_module():
    spec = importlib.util.spec_from_file_location(
        "guard_r11", ROOT / "tools" / "ci" / "guard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _minimal_guard_root(tmp_path):
    root = tmp_path / "repo"
    for d in ("csrc", "integrations", "tests", "tools", "weave_moe",
              "tests/fixtures", "tools/ci"):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "README.md").write_text("x\n", encoding="utf-8")
    return root


def test_p1_3_research_scripts_removed_from_repo_and_manifest(tmp_path):
    gfx = ROOT / "weave_moe/include/amd/gfx942"
    for rel in ("ep8/bench_ep8.py", "ep8/bench_race_ep8.py", "ep8/soak_race_ep8.py",
                "ep8/make_real_routes.py", "ep16/host/run_turbo512_vs_rccl.py"):
        assert not (gfx / rel).exists(), rel
    assert (gfx / "ep8/make_route.py").is_file()
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    for name in ("bench_ep8.py", "bench_race_ep8.py", "soak_race_ep8.py",
                 "make_real_routes.py", "run_turbo512_vs_rccl.py"):
        assert name in manifest
        assert name in (ROOT / "setup.py").read_text(encoding="utf-8")

    # Recursive tests/ clutter guard: nested fixture names are rejected.
    guard = _guard_module()
    root = _minimal_guard_root(tmp_path)
    (root / "tests/fixtures/bench_r11.py").write_text("x\n", encoding="utf-8")
    (root / "tests/fixtures/test_sm120_r11.py").write_text("x\n", encoding="utf-8")
    (root / "tests/fixtures/make_real_routes.py").write_text("x\n", encoding="utf-8")
    (root / "tests/fixtures/run_turbo512_vs_rccl.py").write_text("x\n", encoding="utf-8")
    (root / "weave_moe/bench_ep8.py").write_text("x\n", encoding="utf-8")
    with mock.patch.object(guard, "ROOT", root):
        guard.ERRORS.clear()
        guard.check_blueprint_tree()
        errs = list(guard.ERRORS)
    assert any("bench_r11.py" in e for e in errs), errs
    assert any("test_sm120_r11.py" in e for e in errs), errs
    assert any("make_real_routes.py" in e for e in errs), errs
    assert any("run_turbo512_vs_rccl.py" in e for e in errs), errs
    assert any("weave_moe/bench_ep8.py" in e for e in errs), errs


def test_p1_4_guard_private_cd_is_opt_in_and_exact(tmp_path):
    guard = _guard_module()
    root = _minimal_guard_root(tmp_path)
    for name in guard.TOOLS_CI_FILES | {"agentmail_gpu_bridge.py", "check_ptxas.py", "gpu_gate.sh"}:
        (root / "tools/ci" / name).write_text("x\n", encoding="utf-8")
    (root / "tests/gpu").mkdir()
    (root / "tests/gpu/run_b300_ci.py").write_text("x\n", encoding="utf-8")
    (root / "tests/gpu/runner_common.py").write_text("x\n", encoding="utf-8")
    (root / "tests/test_gpu_ci_bridge.py").write_text("x\n", encoding="utf-8")

    with mock.patch.object(guard, "ROOT", root):
        guard.ERRORS.clear()
        guard.check_blueprint_tree(allow_private_cd=True)
        assert not guard.ERRORS, guard.ERRORS
        guard.ERRORS.clear()
        guard.check_blueprint_tree()
        errs = list(guard.ERRORS)
        assert any("agentmail_gpu_bridge.py" in e for e in errs), errs
        assert any("tests/: gpu/" in e for e in errs), errs
        assert any("test_gpu_ci_bridge.py" in e for e in errs), errs
        # Extra stray files are still rejected in private-CD mode.
        (root / "tests/gpu/evil.py").write_text("x\n", encoding="utf-8")
        (root / "tests/fixtures/test_sm120_r11.py").write_text("x\n", encoding="utf-8")
        (root / "tests/test_gpu_ci_bench_ep8.py").write_text("x\n", encoding="utf-8")
        guard.ERRORS.clear()
        guard.check_blueprint_tree(allow_private_cd=True)
        errs = list(guard.ERRORS)
        assert any("evil.py" in e for e in errs), errs
        assert any("test_sm120_r11.py" in e for e in errs), errs
        assert any("test_gpu_ci_bench_ep8.py" in e for e in errs), errs


# --------------------------------------------------------------------------- P1-5a
def _write_fake_dist(dist_dir, *, sdist_profiles=None, include_pyi=True,
                     extra_wheel=(), extra_sdist=()):
    import tarfile
    import zipfile
    from tools.ci import verify_dist as vd

    dist_dir.mkdir(parents=True, exist_ok=True)
    req_profiles = [Path(n).name for n in vd.REQUIRED_WHEEL
                    if "/costmodel/profiles/" in n and n.endswith(".json")]
    profiles = sorted(Path(n).name for n in vd.AUTHORITATIVE_PROFILES)
    assert len(profiles) == 39
    assert all(name in profiles for name in req_profiles)
    dist_info = "weave_moe-0.0.0.dist-info"
    whl_entries = {}
    for rel in vd.REQUIRED_WHEEL:
        if rel == "weave_moe/_C.pyi" and not include_pyi:
            continue
        whl_entries[rel] = b""
    for rel in vd.REQUIRED_CORE_MODULES:
        whl_entries[rel] = b""
    for rel in vd.REQUIRED_TRACE_HEADERS:
        whl_entries[rel] = b""
    for name in profiles:
        whl_entries[f"weave_moe/costmodel/profiles/{name}"] = b"{}"
    whl_entries[f"{dist_info}/entry_points.txt"] = b"[console_scripts]\n"
    for name, payload in extra_wheel:
        whl_entries[name] = payload
    whl_path = dist_dir / "weave_moe-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(whl_path, "w") as zf:
        for name, payload in whl_entries.items():
            zf.writestr(name, payload)

    root = "weave_moe-0.1.0"
    sd_prof = profiles if sdist_profiles is None else list(sdist_profiles)
    sd_entries = {
        "setup.py": b"", "pyproject.toml": b"", "MANIFEST.in": b"",
        "LICENSE": b"", "NOTICE": b"",
        "csrc/common/routing_cost_core.hpp": b"",
        "weave_moe/ops.py": b"",
        "tools/ci/generate_pyi.py": b"",
    }
    for rel in vd.REQUIRED_CORE_MODULES:
        sd_entries[rel] = b""
    for rel in vd.REQUIRED_TRACE_HEADERS:
        sd_entries[rel] = b""
    for name in sd_prof:
        sd_entries[f"weave_moe/costmodel/profiles/{name}"] = b"{}"
    for name, payload in extra_sdist:
        sd_entries[name] = payload
    sd_path = dist_dir / "weave_moe-0.1.0.tar.gz"
    with tarfile.open(sd_path, "w:gz") as tf:
        for name, payload in sd_entries.items():
            import io
            info = tarfile.TarInfo(f"{root}/{name}")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    return profiles


def test_p1_5a_verify_dist_checks_profiles_pyi_and_research_scripts(tmp_path):
    from tools.ci import verify_dist as vd

    assert "weave_moe/_C.pyi" in vd.REQUIRED_WHEEL
    for name in ("bench_x.py", "soak_y.py", "make_real_routes.py",
                 "run_turbo512_vs_rccl.py", "bench_ep8.py"):
        assert vd._forbidden_script(name)
    assert not vd._forbidden_script("generate_pyi.py")

    base = tmp_path / "ok"
    _write_fake_dist(base)
    assert vd.main([str(base)]) == 0

    # sdist with only ONE shipped profile must fail.
    one = tmp_path / "one_profile"
    profiles = _write_fake_dist(one, sdist_profiles=["hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4__v2.json"])
    assert len(profiles) == 39
    with pytest.raises(SystemExit) as exc:
        vd.main([str(one)])
    assert exc.value.code == 1

    # wheel missing _C.pyi must fail.
    nopyi = tmp_path / "no_pyi"
    _write_fake_dist(nopyi, include_pyi=False)
    with pytest.raises(SystemExit):
        vd.main([str(nopyi)])

    # Forbidden research scripts in wheel or sdist must fail.
    for extra_wheel, extra_sdist in (
            ([("weave_moe/bench_extra.py", b"x")], []),
            ([], [("weave_moe/soak_extra.py", b"x")]),
            ([], [("weave_moe/make_real_routes.py", b"x")]),
            ([], [("weave_moe/run_turbo512_vs_rccl.py", b"x")])):
        bad = tmp_path / ("bad_" + str(abs(hash(str((extra_wheel, extra_sdist))))))
        _write_fake_dist(bad, extra_wheel=extra_wheel, extra_sdist=extra_sdist)
        with pytest.raises(SystemExit):
            vd.main([str(bad)])


def test_p1_5a_ci_installs_numpy_for_cpu_tests():
    for wf in ("ci_correctness.yml", "ci_performance.yml"):
        text = (ROOT / ".github" / "workflows" / wf).read_text(encoding="utf-8")
        assert "-m pip install pytest numpy" in text, wf
