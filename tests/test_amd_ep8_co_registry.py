from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "weave_moe" / "mega" / "amd_co.py"
SPEC = importlib.util.spec_from_file_location("amd_co_registry_tested", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
amd_co = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = amd_co
SPEC.loader.exec_module(amd_co)


def _make_source(root: Path) -> None:
    ep8 = root / "weave_moe" / "include" / "deep_gemm" / "impls" / "amd" / "ep8"
    amd = ep8.parent
    files = {
        ep8 / "build_one.sh": "# fake build_one; executed by FakeRunner\n",
        ep8 / "build_runtime.sh": "# fake runtime build\n",
        ep8 / "megamoe_amd_ep8.hip": '#include "local.hpp"\n',
        ep8 / "include" / "local.hpp": "#define LOCAL_VALUE 1\n",
        ep8 / "runtime" / "frozen_host_launcher.cpp": "// launcher\n",
        ep8 / "support" / "ep8_ipc_driver.cpp": "// ipc\n",
        amd / "tools" / "relax_amdgpu_inline_branches_v1.py": "# relax\n",
        amd / "tools" / "audit_isa.py": "# audit\n",
    }
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def _tool_env(root: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    result = {
        "WEAVE_CLANG": str(root / "tools" / "clang"),
        "WEAVE_LLD": str(root / "tools" / "ld.lld"),
        "WEAVE_HIPCC": str(root / "tools" / "hipcc"),
        "WEAVE_PY": str(root / "tools" / "python"),
        "WEAVE_SNAP_DIR": str(root / "snap"),
        "WEAVE_V3225_DIR": str(root / "v3225"),
        "WEAVE_AITER_SITE": str(root / "aiter"),
        "WEAVE_PY_SITE": str(root / "py_site"),
    }
    result.update(extra or {})
    return result


class FakeRunner:
    def __init__(self, source_root: Path):
        self.build_one = source_root / "weave_moe" / "include" / "deep_gemm" / "impls" / "amd" / "ep8" / "build_one.sh"
        self.defines = [
            "-DWEAVE_BLOCK_M_L1=0u",
            "-DWEAVE_BLOCK_M_L2=0u",
            "-DWEAVE_PROFILER_LEVEL=0",
        ]
        self.toolchain_tag = "toolchain-a"
        self.co_bytes = b"fake-amd-code-object"
        self.builds = 0
        self.fail_build = False
        self.build_delay = 0.0
        self.audit = {"passed": True}

    def __call__(self, argv: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        env = kwargs["env"]
        if len(argv) > 1 and Path(argv[1]) == self.build_one:
            if env.get("WEAVE_DRY_RUN") == "1":
                return subprocess.CompletedProcess(argv, 0, stdout="\n".join(self.defines) + "\n")
            self.builds += 1
            if self.build_delay:
                time.sleep(self.build_delay)
            output = Path(env["WEAVE_BUILD_DIR"]) / "P"
            (output / "logs").mkdir(parents=True, exist_ok=True)
            (output / "obj").mkdir(parents=True, exist_ok=True)
            (output / "obj" / "kernel.o").write_bytes(b"\0" * (1 << 20))
            if self.fail_build:
                return subprocess.CompletedProcess(argv, 7, stdout="synthetic clang failure\n")
            (output / "P.co").write_bytes(self.co_bytes)
            (output / "logs" / "isa_audit.json").write_text(json.dumps(self.audit) + "\n", encoding="utf-8")
            return subprocess.CompletedProcess(argv, 0, stdout="synthetic build ok\n")
        name = Path(argv[0]).name
        return subprocess.CompletedProcess(argv, 0, stdout=f"{name}: {self.toolchain_tag}\n")


@pytest.fixture
def fake_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source_root = tmp_path / "source"
    _make_source(source_root)
    runner = FakeRunner(source_root)
    monkeypatch.setattr(amd_co.subprocess, "run", runner)
    monkeypatch.setattr(amd_co.AMDCoRegistry, "_bash", lambda self: "bash")
    registry = amd_co.AMDCoRegistry(source_root=source_root, cache_dir=tmp_path / "cache")
    return registry, runner, _tool_env(tmp_path)


def test_normalize_aliases_conflicts_and_filtering() -> None:
    normalized = amd_co.normalize_ep8_env({
        "WEAVE_BLOCK_M_L1": "64",
        "WEAVE_GEMM2_CONFIG": "32",
        "WEAVE_BLOCK_M_L2": "32",
        "WEAVE_COSTMODEL_FILE": "not-a-compile-input.json",
        "WEAVE_CLANG": "/toolchain/clang",
        "DG_FOO": "7",
        "V_HEAD": "9",
        "WEAVE_V_HEAD": "",
    })
    assert normalized == {"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "32"}
    assert amd_co.normalize_ep8_env(None) == {}
    with pytest.raises(ValueError, match="conflicting EP8 settings"):
        amd_co.normalize_ep8_env({"WEAVE_BLOCK_M_L1": "64", "WEAVE_GEMM1_CONFIG": "32"})
    with pytest.raises(ValueError, match="whitespace"):
        amd_co.normalize_ep8_env({"WEAVE_PARALLEL_ROUTE_PLAN": "1 -DINJECTED=1"})


def test_key_covers_env_defines_source_and_toolchain(fake_registry) -> None:
    registry, runner, env = fake_registry
    base = registry._cache_key(registry._key_material("model", env))
    alias = registry._cache_key(registry._key_material(
        "model", {**env, "WEAVE_BLOCK_M_L1": "64"}))
    canonical = registry._cache_key(registry._key_material(
        "model", {**env, "WEAVE_GEMM1_CONFIG": "64"}))
    assert alias == canonical

    changed_env = registry._cache_key(registry._key_material(
        "model", {**env, "WEAVE_GEMM1_CONFIG": "64"}))
    runner.defines = [*runner.defines, "-DWEAVE_V_HEAD=3u"]
    changed_define = registry._cache_key(registry._key_material("model", env))
    runner.defines.pop()
    header = registry.ep8 / "include" / "local.hpp"
    header.write_text("#define LOCAL_VALUE 2\n", encoding="utf-8")
    changed_source = registry._cache_key(registry._key_material("model", env))
    header.write_text("#define LOCAL_VALUE 1\n", encoding="utf-8")
    runner.toolchain_tag = "toolchain-b"
    changed_toolchain = registry._cache_key(registry._key_material("model", env))
    assert len({base, changed_env, changed_define, changed_source, changed_toolchain}) == 5


def test_ensure_publishes_absolute_artifact_and_cache_hit(fake_registry) -> None:
    registry, runner, env = fake_registry
    artifact = registry.ensure("model", env, name="variant-a")
    assert runner.builds == 1
    assert artifact["schema"] == "amd-ep8-co/v1"
    assert artifact["name"] == "variant-a"
    assert artifact["model"] == "model"
    assert artifact["env"] == {}
    assert artifact["symbol"] == "v1864_ov1_runtime_roles"
    assert artifact["abi"] == "ep8-800B-v1"
    assert artifact["co_sha256"] == amd_co.sha256_file(artifact["co"])
    assert Path(artifact["co"]).is_absolute()
    assert Path(artifact["co"]) == registry.cache_dir / artifact["cache_key"] / "P.co"
    assert Path(artifact["isa_audit"]).is_absolute()
    assert Path(artifact["build_log"]).is_file()
    assert any(path.endswith("local.hpp") for path in artifact["source_sha256"])
    assert any(path.endswith("frozen_host_launcher.cpp") for path in artifact["source_sha256"])
    assert "-DWEAVE_PARALLEL_ROUTE_PLAN=1" in artifact["defines"]
    assert "-DFI_LEVEL=0" in artifact["defines"]

    again = registry.ensure("model", env, name="variant-a")
    assert again == artifact
    assert runner.builds == 1
    resolved = registry.resolve_manual("model", env)
    assert resolved["co"] == artifact["co"]
    assert runner.builds == 1


def test_resolve_manual_detects_same_path_sha_change(fake_registry) -> None:
    registry, runner, env = fake_registry
    artifact = registry.ensure("model", env)
    Path(artifact["co"]).write_bytes(b"tampered-at-the-same-path")
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        registry.resolve_manual("model", env)
    assert runner.builds == 1

    runner.co_bytes = b"rebuilt-after-sha-mismatch"
    rebuilt = registry.ensure("model", env)
    assert runner.builds == 2
    assert rebuilt["cache_key"] == artifact["cache_key"]
    assert rebuilt["co_sha256"] == amd_co.sha256_file(rebuilt["co"])
    assert registry.resolve_manual("model", env)["co_sha256"] == rebuilt["co_sha256"]


def test_missing_manual_artifact_requests_explicit_prebuild(fake_registry) -> None:
    registry, runner, env = fake_registry
    with pytest.raises(RuntimeError, match="prebuild/calibrate"):
        registry.resolve_manual("model", env)
    assert runner.builds == 0


def test_profile_roundtrip_missing_variant_and_bad_abi(fake_registry, tmp_path: Path) -> None:
    registry, runner, env = fake_registry
    artifact = registry.ensure("model", env, name="v0")
    profile_path = tmp_path / "op.json"
    profile_path.write_text(json.dumps({
        "method": {"amd_artifacts": {"v0": artifact}},
    }), encoding="utf-8")
    resolved = registry.resolve_profile(profile_path, "v0")
    assert resolved["co"] == artifact["co"]
    assert resolved["co_sha256"] == artifact["co_sha256"]
    with pytest.raises(RuntimeError, match="no artifact variant 'missing'"):
        registry.resolve_profile(profile_path, "missing")

    bad_abi = copy.deepcopy(artifact)
    bad_abi["abi"] = "wrong-abi"
    profile_path.write_text(json.dumps({
        "method": {"amd_artifacts": {"v0": bad_abi}},
    }), encoding="utf-8")
    with pytest.raises(RuntimeError, match="ABI mismatch"):
        registry.resolve_profile(profile_path, "v0")
    assert runner.builds == 1


def test_failed_build_preserves_log_and_does_not_publish(fake_registry) -> None:
    registry, runner, env = fake_registry
    runner.fail_build = True
    with pytest.raises(RuntimeError, match=r"build log: .*build_one\.log") as caught:
        registry.ensure("model", env)
    log = Path(str(caught.value).split("build log: ", 1)[1])
    assert log.is_file()
    assert "synthetic clang failure" in log.read_text(encoding="utf-8")
    assert list(registry.cache_dir.glob("*/artifact.json")) == []


def test_failed_isa_audit_is_not_published(fake_registry) -> None:
    registry, runner, env = fake_registry
    runner.audit = {"passed": False}
    with pytest.raises(RuntimeError, match="ISA audit did not pass"):
        registry.ensure("model", env)
    assert list(registry.cache_dir.glob("*/artifact.json")) == []


def _work_files(registry) -> list[Path]:
    work = registry.cache_dir / "work"
    return sorted(p for p in work.rglob("*") if p.is_file()) if work.exists() else []


def test_failed_build_discards_the_object_tree(fake_registry) -> None:
    registry, runner, env = fake_registry
    runner.fail_build = True
    with pytest.raises(RuntimeError, match=r"build log: .*build_one\.log") as caught:
        registry.ensure("model", env)
    log = Path(str(caught.value).split("build log: ", 1)[1])
    assert _work_files(registry) == [log]
    for _ in range(3):
        with pytest.raises(RuntimeError):
            registry.ensure("model", env)
    files = _work_files(registry)
    assert len(files) == 4
    assert all(f.name == "build_one.log" for f in files)
    assert sum(f.stat().st_size for f in files) < 4096


def test_failed_audit_discards_the_object_tree(fake_registry) -> None:
    registry, runner, env = fake_registry
    runner.audit = {"passed": False}
    with pytest.raises(RuntimeError, match="ISA audit did not pass") as caught:
        registry.ensure("model", env)
    log = Path(str(caught.value).split("build log: ", 1)[1])
    files = _work_files(registry)
    assert log in files
    # The audit sits next to the log and is a diagnostic too; the objects are not.
    assert all(f.name in ("build_one.log", "isa_audit.json") for f in files)
    work = registry.cache_dir / "work"
    assert not list(work.rglob("kernel.o")) and not list(work.rglob("P.co"))


def test_successful_build_leaves_no_work_directory(fake_registry) -> None:
    registry, runner, env = fake_registry
    registry.ensure("model", env)
    assert _work_files(registry) == []


def test_concurrent_ensure_builds_once_under_content_key_lock(fake_registry) -> None:
    registry, runner, env = fake_registry
    runner.build_delay = 0.1
    with ThreadPoolExecutor(max_workers=2) as pool:
        artifacts = list(pool.map(lambda _: registry.ensure("model", env), range(2)))
    assert runner.builds == 1
    assert artifacts[0]["cache_key"] == artifacts[1]["cache_key"]
    assert artifacts[0]["co_sha256"] == artifacts[1]["co_sha256"]


def test_ensure_runtime_libs_builds_into_cache_and_reuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source_root = tmp_path / "source"
    _make_source(source_root)
    rt_builds = {"count": 0}

    def fake_run(argv: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        if len(argv) >= 3 and Path(argv[1]).name == "build_runtime.sh":
            rt_builds["count"] += 1
            out_dir = Path(argv[2])
            (out_dir / "runtime").mkdir(parents=True, exist_ok=True)
            (out_dir / "support").mkdir(parents=True, exist_ok=True)
            (out_dir / "runtime" / "frozen_host_launcher.so").write_bytes(b"ELF-launcher")
            (out_dir / "support" / "libep8_ipc_driver.so").write_bytes(b"ELF-ipc")
            return subprocess.CompletedProcess(argv, 0, stdout="built runtime\n")
        return subprocess.CompletedProcess(argv, 0, stdout="HIP version: 7.2\n")

    monkeypatch.setattr(amd_co.subprocess, "run", fake_run)
    monkeypatch.setattr(amd_co.AMDCoRegistry, "_bash", lambda self: "bash")
    monkeypatch.delenv("WEAVE_EP8_LAUNCHER", raising=False)
    monkeypatch.delenv("WEAVE_EP8_IPC_LIB", raising=False)
    registry = amd_co.AMDCoRegistry(source_root=source_root, cache_dir=tmp_path / "cache")

    launcher, ipc = registry.ensure_runtime_libs({"WEAVE_HIPCC": str(tmp_path / "hipcc")})
    assert rt_builds["count"] == 1
    assert launcher.is_file() and ipc.is_file()
    cache_root = (tmp_path / "cache").resolve()
    assert launcher.resolve().is_relative_to(cache_root)
    assert ipc.resolve().is_relative_to(cache_root)

    launcher2, ipc2 = registry.ensure_runtime_libs({"WEAVE_HIPCC": str(tmp_path / "hipcc")})
    assert rt_builds["count"] == 1
    assert (launcher2, ipc2) == (launcher, ipc)


def test_build_environment_forwards_resolved_toolchain_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source_root = tmp_path / "source"
    _make_source(source_root)
    for var in amd_co.TOOLCHAIN_ENV:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("WEAVE_PY_INC", raising=False)
    registry = amd_co.AMDCoRegistry(source_root=source_root, cache_dir=tmp_path / "cache")
    benv = registry._build_environment({})
    assert benv["WEAVE_PY"] == str(Path(sys.executable).resolve(strict=False))
    assert "WEAVE_PY_SITE" in benv and benv["WEAVE_PY_SITE"]
    assert "WEAVE_AITER_SITE" in benv and benv["WEAVE_AITER_SITE"]
    assert "WEAVE_HIPCC" in benv and benv["WEAVE_HIPCC"]


def test_bundled_mi308x_profile_detected_as_portable_not_local_co(tmp_path: Path) -> None:
    import types

    mega = ROOT / "weave_moe" / "mega"
    pkg = types.ModuleType("_amd_ep8_prof_check")
    pkg.__path__ = [str(mega)]
    sys.modules["_amd_ep8_prof_check"] = pkg
    sys.modules["_amd_ep8_prof_check.amd_co"] = amd_co
    spec = importlib.util.spec_from_file_location("_amd_ep8_prof_check.amd_ep8", mega / "amd_ep8.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    bundled = ROOT / "weave_moe" / "mega" / "profiles" / (
        "op__gfx942_amd_instinct_mi308x_80cu_ep8__E256_K8_H2048_I512_S0_fp8xfp8.json"
    )
    assert bundled.is_file()
    assert mod.AMDEP8Runtime._profile_has_variant_artifact(str(bundled), "auto") is False

    local_prof = tmp_path / "local_op.json"
    local_prof.write_text(json.dumps({
        "method": {"amd_artifacts": {"auto": {"co": "/abs/path/P.co"}}}
    }), encoding="utf-8")
    assert mod.AMDEP8Runtime._profile_has_variant_artifact(str(local_prof), "auto") is True
