# ==============================================================================
# Weave 统一 pip 打包脚本（只分 NVIDIA 和 AMD 两种 GPU 平台）
# - NVIDIA (WEAVE_TARGET=nv / cuda)：编译 CUDA C++ 扩展 weave_moe._C，并只导出
#   PyInit__C，保证与原版 deep_gemm 装在同一环境里零冲突；
# - AMD (WEAVE_TARGET=amd / rocm)：跳过 CUDA 扩展编译，安装 Python 运行时与 AMD
#   HIP 核函数源码，上卡时由 hipcc 编译执行；
# - 默认 WEAVE_TARGET=auto 会自动检测当前环境是 NVIDIA 还是 AMD。
#   （WEAVE_SKIP_CUDA_BUILD=1 仅用于无卡 CI 打包/语法检查跳过 nvcc，不是 CPU 后端。）
# ==============================================================================
import ast
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

import setuptools
from setuptools import find_packages
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist as _sdist

current_dir = os.path.dirname(os.path.realpath(__file__))

def _env_flag(*names: str) -> bool:
    return any(os.getenv(n, "").strip().lower() in ("1", "true", "yes") for n in names)


# Either spelling counts: an explicit WEAVE_SKIP_CUDA_BUILD=0 must not mask a
# DG_SKIP_CUDA_BUILD=1 that the caller also set.
WEAVE_BUILD_HIP_PICKER = _env_flag("WEAVE_BUILD_HIP_PICKER")
WEAVE_BUILD_HIP_HOSTFAST = _env_flag("WEAVE_BUILD_HIP_HOSTFAST")
WEAVE_SKIP_CUDA_BUILD = _env_flag("WEAVE_SKIP_CUDA_BUILD", "DG_SKIP_CUDA_BUILD")
WEAVE_TARGET = (os.getenv("WEAVE_TARGET", "auto").strip().lower() or "auto")
WEAVE_USE_LOCAL_VERSION = os.getenv("WEAVE_USE_LOCAL_VERSION", "0").strip().lower() in ("1", "true", "yes")

_VALID_TARGETS = ("auto", "nv", "cuda", "amd", "rocm")


def _resolved_target() -> str:
    """Normalize WEAVE_TARGET into 'auto', 'cuda' (NVIDIA), or 'rocm' (AMD)."""
    t = (WEAVE_TARGET or "auto").strip().lower()
    if t not in _VALID_TARGETS:
        raise RuntimeError(
            f"weave-moe: invalid WEAVE_TARGET={WEAVE_TARGET!r}; "
            "Weave supports NVIDIA (nv/cuda) and AMD (amd/rocm) GPUs only "
            "(allowed: auto, nv, cuda, amd, rocm)."
        )
    if t in ("nv", "cuda"):
        return "cuda"
    if t in ("amd", "rocm"):
        return "rocm"
    return "auto"

third_party_include_dirs = [
    "third-party/cutlass/include/cute",
    "third-party/cutlass/include/cutlass",
]

# AMD research harnesses are removed from the public tree and never release payload.
# Names are exact: a "*race*" glob would also match the v119x_*_trace.hpp production headers.
RESEARCH_SCRIPTS = ("bench_ep8.py", "bench_race_ep8.py", "soak_race_ep8.py",
                    "make_real_routes.py", "run_turbo512_vs_rccl.py")


def get_package_version() -> str:
    version_file = Path(current_dir) / "weave_moe" / "__version__.py"
    version_match = re.search(
        r"^__version__\s*=\s*(.*)$",
        version_file.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    if version_match is None:
        raise RuntimeError(f"Could not find __version__ in {version_file}")
    public_version = ast.literal_eval(version_match.group(1))

    if not WEAVE_USE_LOCAL_VERSION:
        return str(public_version)
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=current_dir,
            stderr=subprocess.DEVNULL,
        ).decode("ascii").strip()
        return f"{public_version}+git{sha}"
    except Exception:
        return f"{public_version}+local"


def _torch_flavour():
    try:
        import torch
    except Exception:
        return None
    if getattr(getattr(torch, "version", None), "hip", None):
        return "rocm"
    if getattr(getattr(torch, "version", None), "cuda", None):
        return "cuda"
    return "cpu"


def _has_headers(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    return any(p.is_file() for p in directory.rglob("*"))


def _require_submodules_for_cuda(context: str, *, allow_vendored: bool = False) -> None:
    missing = []
    for rel in third_party_include_dirs:
        src_dir = Path(current_dir) / rel
        alt_dir = Path(current_dir) / "weave_moe" / "include" / src_dir.name
        if _has_headers(src_dir):
            continue
        if allow_vendored and _has_headers(alt_dir):
            continue
        missing.append(rel)
    deep_jit_inc = Path(current_dir) / "third-party" / "deep_jit" / "include"
    if not _has_headers(deep_jit_inc):
        missing.append("third-party/deep_jit/include")
    if not allow_vendored:
        cutlass_lic = Path(current_dir) / "third-party" / "cutlass" / "LICENSE.txt"
        if not cutlass_lic.is_file():
            missing.append("third-party/cutlass/LICENSE.txt")
    if missing:
        raise RuntimeError(
            f"weave-moe ({context}): required third-party headers are missing or empty: "
            f"{', '.join(missing)}. Run `git submodule update --init --recursive` before building."
        )


def _require_cuda_target(context: str) -> None:
    """Fail closed when an explicit CUDA target cannot actually produce ``_C``."""
    flavour = _torch_flavour()
    if flavour != "cuda":
        raise RuntimeError(
            f"weave-moe ({context}): WEAVE_TARGET={WEAVE_TARGET} (NVIDIA) was requested but a "
            f"CUDA-enabled PyTorch is not importable in the build environment "
            f"(detected flavour: {flavour or 'none'}). Install a CUDA torch build and build "
            "without PEP 517 isolation (`python -m build --no-isolation`), or use "
            "WEAVE_TARGET=amd (or rocm) on AMD ROCm machines. Refusing to emit an NVIDIA "
            "wheel without the _C extension."
        )
    from torch.utils.cpp_extension import CUDA_HOME

    if not CUDA_HOME:
        raise RuntimeError(
            f"weave-moe ({context}): WEAVE_TARGET=cuda was requested but the CUDA toolchain was not "
            "found (CUDA_HOME unset and nvcc not on PATH). Install the CUDA toolkit or set CUDA_HOME."
        )
    _require_submodules_for_cuda(context, allow_vendored=True)


def _should_build_cuda_ext() -> bool:
    target = _resolved_target()
    # An explicit NVIDIA target must win over the skip switches: silently returning
    # ext_modules=[] would ship an NVIDIA-labelled wheel with no _C extension at all.
    if target == "cuda" and WEAVE_SKIP_CUDA_BUILD:
        raise RuntimeError(
            "conflicting build config: WEAVE_TARGET=cuda with SKIP_CUDA_BUILD"
        )
    if WEAVE_SKIP_CUDA_BUILD or target == "rocm":
        return False
    if target == "cuda":
        _require_cuda_target("CUDA extension build")
        return True
    return _torch_flavour() == "cuda"


def _is_binary_build_cmd() -> bool:
    return any(
        c in sys.argv
        for c in ("bdist_wheel", "build_ext", "build", "install", "develop", "editable_wheel")
    )


_HIP_PICKER_NAME = "weave_moe._hip_routing_native"
_HIP_PICKER_SOURCES = (
    "csrc/amd/routing_pick.hip",
    "csrc/amd/routing_pick_native.cpp",
)
_HIP_PICKER_DEPENDS = (
    "csrc/common/routing_cost_core.hpp",
    "csrc/common/routing_plan.hpp",
    "csrc/common/routing_cost_legacy.hpp",
    "csrc/common/routing_cost_hw_eval.hpp",
    "csrc/common/routing_cost_sb_eval.hpp",
)


def _make_hip_picker_extension():
    missing = [
        rel
        for rel in (*_HIP_PICKER_SOURCES, *_HIP_PICKER_DEPENDS)
        if not (Path(current_dir) / rel).is_file()
    ]
    if missing:
        raise RuntimeError(
            "weave-moe: WEAVE_BUILD_HIP_PICKER=1 but required files are missing: "
            + ", ".join(missing)
        )
    return setuptools.Extension(
        name=_HIP_PICKER_NAME,
        sources=list(_HIP_PICKER_SOURCES),
        depends=list(_HIP_PICKER_DEPENDS),
        include_dirs=[sysconfig.get_path("include")],
        language="c++",
        # Deliberately no libraries/library_dirs: hipcc supplies its normal ROCm
        # runtime, and Python symbols resolve when the extension is imported.
    )


def _make_hip_hostfast_extension():
    # Optional host-only scalar cache. Neither the HIP picker nor metadata
    # generation should require importing torch or building CUDA objects.
    from importlib.util import find_spec

    spec = find_spec("torch")
    root = Path(spec.origin).parent / "include" if spec and spec.origin else None
    if root is None or not (root / "pybind11" / "pybind11.h").is_file():
        raise RuntimeError("WEAVE_BUILD_HIP_HOSTFAST=1 requires torch's pybind11 headers")
    return setuptools.Extension(
        name="weave_moe._hip_hostfast",
        sources=["csrc/amd/host_fast_native.cpp"],
        depends=["csrc/common/host_fast.hpp"],
        include_dirs=[str(root)],
        extra_compile_args=["-O3", "-std=c++17", "-fvisibility=hidden", "-ffp-contract=off", "-fno-fast-math"],
        language="c++",
    )


def get_ext_modules():
    target = _resolved_target()
    # The conflict check must run for EVERY command (sdist/egg_info included), not only
    # binary builds: get_ext_modules() is evaluated at setup() time for all commands, so
    # checking here rejects a conflicting WEAVE_TARGET=cuda + SKIP_CUDA_BUILD even when
    # _is_binary_build_cmd() is False and no extension would be built.
    if target == "cuda" and WEAVE_SKIP_CUDA_BUILD:
        raise RuntimeError(
            "conflicting build config: WEAVE_TARGET=cuda with SKIP_CUDA_BUILD"
        )
    if WEAVE_BUILD_HIP_HOSTFAST and not WEAVE_BUILD_HIP_PICKER:
        raise RuntimeError("WEAVE_BUILD_HIP_HOSTFAST=1 requires WEAVE_BUILD_HIP_PICKER=1")
    if not _is_binary_build_cmd():
        return []
    if WEAVE_BUILD_HIP_PICKER:
        if target == "cuda" or (target == "auto" and not WEAVE_SKIP_CUDA_BUILD
                                and _torch_flavour() == "cuda"):
            raise RuntimeError("the HIP picker requires an AMD build")
        modules = [_make_hip_picker_extension()]
        if WEAVE_BUILD_HIP_HOSTFAST:
            modules.append(_make_hip_hostfast_extension())
        return modules
    if not _should_build_cuda_ext():
        if not WEAVE_SKIP_CUDA_BUILD and target == "auto" and _torch_flavour() not in ("cuda", "rocm"):
            raise RuntimeError(
                "weave-moe: Weave only runs on NVIDIA (CUDA) or AMD (ROCm) GPUs, but neither "
                "CUDA nor ROCm PyTorch was detected in this environment. Install CUDA/ROCm "
                "PyTorch and run `pip install --no-build-isolation .`, or explicitly pass "
                "WEAVE_TARGET=amd on AMD ROCm machines (WEAVE_SKIP_CUDA_BUILD=1 is for "
                "headless CI/sdist packaging checks only)."
            )
        return []

    import torch
    from torch.utils.cpp_extension import CUDAExtension, CUDA_HOME

    if not CUDA_HOME:
        raise RuntimeError(
            "CUDA_HOME is not set and nvcc was not found; set CUDA_HOME or WEAVE_SKIP_CUDA_BUILD=1"
        )
    _require_submodules_for_cuda("CUDA extension build", allow_vendored=True)

    cxx_flags = [
        "-std=c++20",
        "-O3",
        # The host cost-model selectors must reproduce the pure-Python reference bit-for-bit;
        # disable FMA contraction so a*b+c rounds exactly like Python.
        "-ffp-contract=off",
        "-fPIC",
        "-Wno-psabi",
        "-Wno-deprecated-declarations",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
        "-idirafter",
        os.path.join(current_dir, "csrc", "nv", "compat"),
    ]
    build_include_dirs = [
        f"{CUDA_HOME}/include",
        f"{CUDA_HOME}/include/cccl",
        # Vendor-first DeepGEMM layout: every <deep_gemm/...> include resolves here.
        os.path.join(current_dir, "weave_moe", "include", "nv"),
        os.path.join(current_dir, "weave_moe", "include", "amd"),
        os.path.join(current_dir, "weave_moe", "include"),
        "third-party/deep_jit/include",
        "third-party/cutlass/include",
    ]
    link_flags = []
    if sys.platform.startswith("linux"):
        # Bind weave's own C++ symbols locally and hide them from the global
        # scope: a framework may load a second DeepGEMM build in the same
        # process, and interposed symbols make the two runtimes share state.
        link_flags += [
            "-Wl,-Bsymbolic",
            f"-Wl,--version-script={os.path.join(current_dir, 'csrc', 'nv', 'weave_moe.map')}",
        ]
    return [
        CUDAExtension(
            name="weave_moe._C",
            sources=[
                "csrc/nv/python_api.cpp",
                "csrc/nv/apis/sm100_fp8_fp4_mega_moe.cpp",
            ],
            depends=_extension_depends(),
            include_dirs=build_include_dirs,
            libraries=["cudart", "nvrtc"],
            library_dirs=[f"{CUDA_HOME}/lib64"],
            extra_compile_args=cxx_flags,
            extra_link_args=link_flags,
        )
    ]


def _extension_depends() -> list:
    roots = [
        "csrc",
        "weave_moe/include/nv",
        "weave_moe/include/amd",
        "third-party/deep_jit/include",
        "third-party/cutlass/include",
    ]
    suffixes = {".h", ".hpp", ".cuh", ".inl"}
    depends = []
    for root in roots:
        base = Path(current_dir) / root
        if not base.is_dir():
            continue
        depends.extend(
            str(path) for path in sorted(base.rglob("*"))
            if path.is_file() and path.suffix in suffixes
        )
    return depends


def _copy_tree_overwrite(src: Path, dst: Path, extra_ignore=()) -> None:
    if not src.exists():
        return
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            shutil.rmtree(dst)
    shutil.copytree(
        src,
        dst,
        symlinks=False,
        ignore=shutil.ignore_patterns(
            "__pycache__", "*.pyc", "*.pyo", "*.o", "*.so", "*.co", "*.cubin", "*.tmp", "compiler_work",
            *extra_ignore,
        ),
    )


class CustomSdist(_sdist):
    def run(self):
        if not WEAVE_SKIP_CUDA_BUILD and _resolved_target() != "rocm":
            _require_submodules_for_cuda("sdist", allow_vendored=False)
        super().run()


def _compiler_supports_std_format(cxx: str) -> bool:
    if not cxx:
        return False
    try:
        proc = subprocess.run(
            [cxx, "-std=c++20", "-x", "c++", "-fsyntax-only", "-"],
            input="#include <format>\nauto f(){return std::format(\"{}\", 1);}\n",
            text=True,
            capture_output=True,
            timeout=15,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _select_preferred_cxx() -> str:
    if not sys.platform.startswith("linux"):
        return ""
    explicit = os.environ.get("CXX", "").strip()
    if explicit:
        return ""
    default_cxx = shutil.which("g++") or shutil.which("c++") or ""
    if default_cxx and _compiler_supports_std_format(default_cxx):
        return ""
    candidates = [
        "/opt/rh/gcc-toolset-15/root/usr/bin/g++",
        "/opt/rh/gcc-toolset-14/root/usr/bin/g++",
        "/opt/rh/gcc-toolset-13/root/usr/bin/g++",
        shutil.which("g++-15") or "",
        shutil.which("g++-14") or "",
        shutil.which("g++-13") or "",
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            if _compiler_supports_std_format(cand):
                return cand
    return ""


class CustomBuildExt(build_ext):
    def build_extension(self, ext):
        if ext.name != _HIP_PICKER_NAME:
            return super().build_extension(ext)

        output = Path(self.get_ext_fullpath(ext.name)).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)

        command = [
            os.environ.get("HIPCC") or "hipcc",
            "-x", "hip",
            "-shared",
            "-std=c++17",
            "--offload-arch=gfx942",
            "-ffp-contract=off",
            "-fno-fast-math",
            "-fPIC", "-O3",
            *(f"-I{path}" for path in ext.include_dirs),
            *(str(Path(current_dir) / source) for source in ext.sources),
        ]
        with tempfile.TemporaryDirectory(dir=output.parent) as stage:
            staged = Path(stage) / output.name
            subprocess.run([*command, "-o", str(staged)], cwd=current_dir, check=True)
            os.replace(staged, output)

    def build_extensions(self):
        preferred_cxx = _select_preferred_cxx()
        if preferred_cxx:
            cc = str(Path(preferred_cxx).with_name(Path(preferred_cxx).name.replace("g++", "gcc")))
            if not os.path.isfile(cc):
                cc = preferred_cxx
            for attr in (
                "compiler_so",
                "compiler_cxx",
                "compiler_so_cxx",
                "linker_so",
                "linker_so_cxx",
                "linker_exe_cxx",
            ):
                cur = getattr(self.compiler, attr, None)
                if isinstance(cur, list) and cur:
                    self.compiler.set_executable(attr, [preferred_cxx, *cur[1:]])
            cur_c = getattr(self.compiler, "compiler", None)
            if isinstance(cur_c, list) and cur_c:
                self.compiler.set_executable("compiler", [cc, *cur_c[1:]])
        super().build_extensions()


class CustomBuildPy(build_py):
    def run(self):
        # A reused build_lib can silently put the previous backend in a wheel.
        # Avoid deleting anything in a user-supplied build directory.
        package = Path(self.build_lib) / "weave_moe"
        if package.resolve() != (Path(current_dir) / "weave_moe").resolve():
            if not WEAVE_BUILD_HIP_HOSTFAST and any(package.glob("_hip_hostfast.*so")):
                raise RuntimeError(f"stale _hip_hostfast extension in {package}, use a fresh build directory")
            conflict = "_C" if WEAVE_BUILD_HIP_PICKER else "_hip_routing_native"
            if any(package.glob(conflict + ".*so")):
                raise RuntimeError(
                    f"stale {conflict} extension in {package}, use a fresh build directory"
                )
        build_py.run(self)
        self.prepare_includes()
        self.prepare_hwprobe_sources()
        self.prepare_bundled_profiles()
        self.generate_default_envs()
        self.generate_pyi_file()
        self.prepare_agent_files()
        self.prepare_licenses()

    def prepare_includes(self):
        build_include_dir = Path(self.build_lib) / "weave_moe" / "include"
        build_include_dir.mkdir(parents=True, exist_ok=True)
        for name in ("nv", "amd"):
            src_dir = Path(current_dir) / "weave_moe" / "include" / name
            if src_dir.is_dir():
                _copy_tree_overwrite(src_dir, build_include_dir / name,
                                     extra_ignore=RESEARCH_SCRIPTS)
        if _should_build_cuda_ext():
            _require_submodules_for_cuda("CUDA wheel build", allow_vendored=True)
        for rel in third_party_include_dirs:
            src_dir = Path(current_dir) / rel
            if _has_headers(src_dir):
                _copy_tree_overwrite(src_dir, build_include_dir / src_dir.name)
            else:
                alt_dir = Path(current_dir) / "weave_moe" / "include" / src_dir.name
                if _has_headers(alt_dir):
                    _copy_tree_overwrite(alt_dir, build_include_dir / src_dir.name)

    def prepare_hwprobe_sources(self):
        src_hw = Path(current_dir) / "weave_moe" / "costmodel" / "hwprobe"
        dst_hw = Path(self.build_lib) / "weave_moe" / "costmodel" / "hwprobe"
        _copy_tree_overwrite(src_hw, dst_hw)

    def prepare_bundled_profiles(self):
        src_prof = Path(current_dir) / "weave_moe" / "costmodel" / "profiles"
        dst_prof = Path(self.build_lib) / "weave_moe" / "costmodel" / "profiles"
        _copy_tree_overwrite(src_prof, dst_prof)

    def prepare_agent_files(self):
        package_dir = Path(self.build_lib) / "weave_moe"
        src_csrc = Path(current_dir) / "csrc"
        if src_csrc.is_dir():
            _copy_tree_overwrite(src_csrc, package_dir / "csrc")

    def prepare_licenses(self):
        notice = Path(current_dir) / "NOTICE"
        if notice.is_file():
            shutil.copy2(notice, Path(self.build_lib) / "weave_moe" / "THIRD_PARTY_LICENSES")
        cutlass_license = Path(current_dir) / "third-party" / "cutlass" / "LICENSE.txt"
        if cutlass_license.is_file():
            target = Path(self.build_lib) / "weave_moe" / "include" / "cutlass" / "LICENSE.txt"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cutlass_license, target)

    def generate_pyi_file(self):
        try:
            if current_dir not in sys.path:
                sys.path.insert(0, current_dir)
            from tools.ci.generate_pyi import generate_pyi_file
            csrc_root = Path(current_dir) / "csrc"
            with tempfile.TemporaryDirectory() as tmp_stubs:
                generate_pyi_file(name="_C", root=str(csrc_root), output_dir=tmp_stubs)
                pyi_source = Path(tmp_stubs) / "_C.pyi"
                pyi_target = Path(self.build_lib) / "weave_moe" / "_C.pyi"
                if pyi_source.is_file():
                    pyi_target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(pyi_source, pyi_target)
        except Exception as exc:
            print(f"Warning: skipping _C.pyi generation ({exc})")

    def generate_default_envs(self):
        code = "# Pre-installed environment variables\npersistent_envs = dict()\n"
        # WEAVE_JIT_CACHE_DIR is deliberately excluded: it is an absolute path on the build
        # machine and baking it into the wheel would redirect every install's JIT cache there.
        for name in ("WEAVE_JIT_PRINT_COMPILER_COMMAND", "WEAVE_JIT_CPP_STANDARD"):
            if name in os.environ:
                code += f"persistent_envs[{name!r}] = {os.environ[name]!r}\n"
        target = Path(self.build_lib) / "weave_moe" / "envs.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(code, encoding="utf-8")


if __name__ == "__main__":
    setuptools.setup(
        name="weave-moe",
        version=get_package_version(),
        packages=find_packages(include=["weave_moe", "weave_moe.*"]),
        package_data={
            "weave_moe": [
                "include/nv/**/*",
                "include/amd/**/*",
                "include/cute/**/*",
                "include/cutlass/**/*",
                "costmodel/hwprobe/*.cu",
                "costmodel/hwprobe/*.hip",
                "costmodel/profiles/*.json",
                "THIRD_PARTY_LICENSES",
                "_C.pyi",
            ]
        },
        include_package_data=True,
        ext_modules=get_ext_modules(),
        entry_points={
            "console_scripts": [
                "weave-moe=weave_moe.cli:main",
                "weave-hwprobe=weave_moe.costmodel.hwprobe:main",
                "weave-calibrate=weave_moe.costmodel.calibrate:main",
            ]
        },
        zip_safe=False,
        cmdclass={"build_py": CustomBuildPy, "build_ext": CustomBuildExt, "sdist": CustomSdist},
    )
