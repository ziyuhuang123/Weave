import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "csrc/amd/host_fast_native.cpp",
    "csrc/common/host_fast.hpp",
    "csrc/amd/routing_pick.hip",
    "csrc/amd/routing_pick_native.cpp",
    "csrc/common/routing_cost_core.hpp",
    "csrc/common/routing_plan.hpp",
    "csrc/common/routing_cost_legacy.hpp",
    "csrc/common/routing_cost_hw_eval.hpp",
    "csrc/common/routing_cost_sb_eval.hpp",
)


def make_tree(tmp_path):
    for rel in ("setup.py", "MANIFEST.in", "weave_moe/__version__.py", *SOURCES):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)
    (tmp_path / "weave_moe/__init__.py").write_text("", encoding="utf-8")
    # Any accidental torch import fails the build immediately.
    (tmp_path / "torch.py").write_text(
        "raise RuntimeError('torch must not be imported')\n", encoding="utf-8"
    )
    for rel in ("weave_moe/costmodel/profiles", "weave_moe/costmodel/hwprobe"):
        (tmp_path / rel).mkdir(parents=True)
    return tmp_path


def run_setup(tree, *args, enabled="1", hostfast="0", hipcc=None, target="auto"):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["WEAVE_USE_LOCAL_VERSION"] = "0"
    env.update(
        WEAVE_BUILD_HIP_PICKER=enabled,
        WEAVE_BUILD_HIP_HOSTFAST=hostfast,
        WEAVE_SKIP_CUDA_BUILD="0" if target == "cuda" else "1",
        DG_SKIP_CUDA_BUILD="0",
        WEAVE_BUILD_CUDA_PICKER="0",
        WEAVE_TARGET=target,
    )
    if hipcc is None:
        env.pop("HIPCC", None)
    else:
        env["HIPCC"] = str(hipcc)
    return subprocess.run(
        [sys.executable, "setup.py", *args],
        cwd=tree,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.mark.skipif(os.name == "nt", reason="fake hipcc uses a POSIX launcher")
def test_hip_picker_packaging_and_switching(tmp_path):
    tree = make_tree(tmp_path)
    log = tmp_path / "calls.jsonl"
    fake = tmp_path / "hipcc"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        f"with open({str(log)!r}, 'a') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
        "out.write_bytes(b'fake')\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)

    run_setup(tree, "build_ext", "--inplace", hipcc=fake)
    artifact = next((tree / "weave_moe").glob("_hip_routing_native*.so"))

    # Opt-out should leave a manually built in-place extension alone.
    run_setup(tree, "build_ext", "--inplace", enabled="0", hipcc=fake)
    assert artifact.is_file()

    run_setup(
        tree, "bdist_wheel", "--dist-dir", str(tree / "dist"), hipcc=fake
    )
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == 2  # one invocation per enabled build, none when disabled

    for args in calls:
        assert args[:8] == [
            "-x", "hip", "-shared", "-std=c++17",
            "--offload-arch=gfx942", "-ffp-contract=off",
            "-fno-fast-math", "-fPIC",
        ]
        assert sum(a.endswith("csrc/amd/routing_pick.hip") for a in args) == 1
        assert sum(a.endswith("csrc/amd/routing_pick_native.cpp") for a in args) == 1
        assert not any(a.startswith(("-L", "-l")) for a in args)

    wheel = next((tree / "dist").glob("*.whl"))
    with zipfile.ZipFile(wheel) as zf:
        assert any(
            "weave_moe/_hip_routing_native" in name and name.endswith(".so")
            for name in zf.namelist()
        )

    # Exercise the same build_lib path with an explicit opt-out.
    stage = tmp_path / "staging"
    run_setup(tree, "build_ext", "--build-lib", str(stage), hipcc=fake)
    assert len(list((stage / "weave_moe").glob("_hip_routing_native*.so"))) == 1
    with pytest.raises(subprocess.CalledProcessError) as err:
        run_setup(tree, "build_py", "--build-lib", str(stage), enabled="0", hipcc=fake)
    assert "use a fresh build directory" in err.value.stderr
    assert len(list((stage / "weave_moe").glob("_hip_routing_native*.so"))) == 1
    cuda = stage / "weave_moe/_C.so"
    cuda.write_bytes(b"cuda")
    with pytest.raises(subprocess.CalledProcessError) as err:
        run_setup(tree, "build_py", "--build-lib", str(stage), hipcc=fake)
    assert "stale _C extension" in err.value.stderr
    assert cuda.read_bytes() == b"cuda"
    assert artifact.is_file()
    run_setup(tree, "sdist", "--dist-dir", str(tree / "dist"), enabled="0")
    assert len(log.read_text().splitlines()) == 3
    archive = next((tree / "dist").glob("*.tar.gz"))
    with tarfile.open(archive) as tf:
        names = tf.getnames()
    for rel in SOURCES:
        assert any(name.endswith("/" + rel) for name in names)


def test_reject_hip_picker_on_cuda(tmp_path):
    with pytest.raises(subprocess.CalledProcessError) as err:
        run_setup(make_tree(tmp_path), "build_ext", target="cuda")
    assert "HIP picker requires an AMD build" in err.value.stderr


@pytest.mark.skipif(
    os.name == "nt" or shutil.which("hipcc") is None,
    reason="requires a ROCm hipcc installation",
)
def test_real_import_and_cdll(tmp_path):
    tree = make_tree(tmp_path)
    run_setup(tree, "build_ext", "--inplace")
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import ctypes, weave_moe._hip_routing_native as m; "
            "lib = ctypes.CDLL(m.__file__); "
            "assert lib.weave_launch_pick_tiered_ep8_gfx942",
        ],
        cwd=tree,
        check=True,
    )


def make_hostfast_tree(tmp_path):
    tree = make_tree(tmp_path)
    for rel in ("weave_moe/mega/hostfast.py",):
        dst = tree / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)
    mega = tree / "weave_moe/mega"
    (mega / "__init__.py").write_text("", encoding="utf-8")
    (mega / "periodic.py").write_text("", encoding="utf-8")
    (mega / "config.py").write_text(
        "COMPILED_DEFAULT_CONFIG = None\n", encoding="utf-8"
    )
    return tree


def test_hostfast_without_hip_picker_fails(tmp_path):
    with pytest.raises(subprocess.CalledProcessError) as err:
        run_setup(
            make_hostfast_tree(tmp_path),
            "build_ext",
            enabled="0",
            hostfast="1",
        )
    assert (
        "WEAVE_BUILD_HIP_HOSTFAST=1 requires WEAVE_BUILD_HIP_PICKER=1"
        in err.value.stderr
    )


@pytest.mark.parametrize("stub,installed", [(True, True), (False, True), (True, False)])
def test_hostfast_import_is_amd_specific(tmp_path, stub, installed):
    tree = make_hostfast_tree(tmp_path)
    (tree / "weave_moe/_C.py").write_text(
        f"_weave_rocm_stub = {stub}\n", encoding="utf-8"
    )
    exports = ("step", "sync", "sync_record", "sync_scalars", "pull", "clear_side", "drop")
    if installed:
        (tree / "weave_moe/_hip_hostfast.py").write_text(
            "".join(f"weave_hostfast_{name} = lambda *args: -1\n" for name in exports),
            encoding="utf-8",
        )
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import weave_moe.mega.hostfast as hf; "
            + ("from weave_moe import _hip_hostfast as native; "
               "assert hf._step is native.weave_hostfast_step"
               if stub and installed else "assert hf._step is None"),
        ],
        cwd=tree,
        env=env,
        check=True,
    )


def test_hostfast_header_requirement_is_limited_to_binary_builds(tmp_path):
    tree = make_tree(tmp_path)
    # torch.py is poisoned and has no bundled headers.
    run_setup(tree, "egg_info", hostfast="1")
    with pytest.raises(subprocess.CalledProcessError) as err:
        run_setup(tree, "build_ext", hostfast="1")
    assert "requires torch's pybind11 headers" in err.value.stderr


def test_reject_stale_hip_hostfast(tmp_path):
    tree = make_tree(tmp_path)
    stage = tree / "staging"
    stale = stage / "weave_moe/_hip_hostfast.so"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"existing")
    with pytest.raises(subprocess.CalledProcessError) as err:
        run_setup(tree, "build_py", "--build-lib", str(stage))
    assert "stale _hip_hostfast extension" in err.value.stderr
    assert stale.read_bytes() == b"existing"


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or not shutil.which("g++"),
    reason="requires a Linux C++ toolchain",
)
def test_hip_hostfast_wheel_and_import(tmp_path):
    spec = importlib.util.find_spec("torch")
    if not spec or not spec.origin:
        pytest.skip("requires torch headers")
    headers = Path(spec.origin).parent / "include"
    if not (headers / "pybind11/pybind11.h").is_file():
        pytest.skip("requires pybind11 headers")
    tree = make_tree(tmp_path)
    # Preserve the poisoned torch.py to catch accidental imports in setup.
    (tree / "include").symlink_to(headers, target_is_directory=True)
    fake = tree / "hipcc"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "assert not any('host_fast_native.cpp' in x for x in sys.argv)\n"
        "pathlib.Path(sys.argv[sys.argv.index('-o') + 1]).write_bytes(b'fake')\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    run_setup(tree, "bdist_wheel", "--dist-dir", "dist", hipcc=fake, hostfast="1")
    stage = tree / "stage"
    with zipfile.ZipFile(next((tree / "dist").glob("*.whl"))) as zf:
        assert any("_hip_routing_native" in name for name in zf.namelist())
        assert any("_hip_hostfast" in name for name in zf.namelist())
        zf.extractall(stage)
    # Read the platform's actual FE constants. Only the disposable child
    # process below changes its floating-point environment.
    subprocess.run(
        ["g++", "-x", "c++", "-fPIC", "-shared", "-o", "rounding.so", "-"],
        input="""
        #include <cfenv>
        extern "C" int set_mode(int i) {
            const int modes[] = {FE_TONEAREST, FE_TOWARDZERO, FE_DOWNWARD, FE_UPWARD};
            return std::fesetround(modes[i]);
        }
        """,
        text=True,
        cwd=stage,
        check=True,
    )
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    subprocess.run(
        [
            sys.executable, "-c",
            """
import ctypes, math, sys
from weave_moe import _hip_hostfast as m
assert "torch" not in sys.modules
set_mode = ctypes.CDLL("./rounding.so").set_mode
expected = [round(4 * math.log2(max(t, 1))) for t in range(129)]
# With E=256 and K=8, decode requests all land in coarse bucket zero.
# Map each fine-grained split key to a distinct result id.
site = (0, False, 0., 0, -1, -1, 0, -1., -1, [], [(1000+j, j) for j in range(30)])
buf = (1, 256, 8, 1024, 8, 0, 0, -1, False, 0, -1, -1, 0, -1,
       False, False, -1, -1, True, False, 0, True, [])
for mode in range(4):
    assert set_mode(mode) == 0
    m.weave_hostfast_reset()
    assert m.weave_hostfast_step(7, 1, 16, 128, 16, 1) == -1
    m.weave_hostfast_sync(7, 1, buf, site)
    for t, key in enumerate(expected):
        got = m.weave_hostfast_step(7, 1, t, t, 16, 12)
        assert got == key, (mode, t, key, got)
    assert m.weave_hostfast_pull(7)[0] == len(expected)
    m.weave_hostfast_drop(7)
    assert not m.weave_hostfast_pull(7)
""",
        ],
        cwd=stage,
        env=env,
        check=True,
    )
