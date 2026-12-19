import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import setuptools
from setuptools import find_packages
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist as _sdist

current_dir = os.path.dirname(os.path.realpath(__file__))

def _env_truthy(name: str) -> bool:
    return os.getenv(name, "0").strip().lower() in ("1", "true", "yes")


WEAVE_SKIP_CUDA_BUILD = _env_truthy("WEAVE_SKIP_CUDA_BUILD") or _env_truthy("DG_SKIP_CUDA_BUILD")
WEAVE_TARGET = os.getenv("WEAVE_TARGET", "auto").strip().lower()
WEAVE_USE_LOCAL_VERSION = _env_truthy("WEAVE_USE_LOCAL_VERSION")

third_party_include_dirs = [
    "third-party/cutlass/include/cute",
    "third-party/cutlass/include/cutlass",
]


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


def _validate_build_config() -> None:
    if WEAVE_TARGET == "cuda" and WEAVE_SKIP_CUDA_BUILD:
        raise RuntimeError(
            "weave-moe: conflicting build configuration: WEAVE_TARGET=cuda cannot be "
            "combined with WEAVE_SKIP_CUDA_BUILD=1 or DG_SKIP_CUDA_BUILD=1."
        )


def _should_build_cuda_ext() -> bool:
    _validate_build_config()
    if WEAVE_TARGET == "cuda":
        if _torch_flavour() != "cuda":
            raise RuntimeError(
                "weave-moe: WEAVE_TARGET=cuda requested, but PyTorch with CUDA support is not "
                "importable in the build environment. Refusing to produce a wheel without _C."
            )
        return True
    if WEAVE_SKIP_CUDA_BUILD or WEAVE_TARGET in ("rocm", "cpu", "none"):
        return False
    return _torch_flavour() == "cuda"


def _is_binary_build_cmd() -> bool:
    return any(
        c in sys.argv
        for c in ("bdist_wheel", "build_ext", "build", "install", "develop", "editable_wheel")
    )


def get_ext_modules():
    _validate_build_config()
    if not _is_binary_build_cmd():
        return []
    if not _should_build_cuda_ext():
        # A CUDA wheel silently built without torch (e.g. `python -m build` with
        # default PEP 517 isolation) ships no `weave_moe._C` and only fails at
        # runtime, so refuse it unless the caller explicitly opted out.
        if not WEAVE_SKIP_CUDA_BUILD and WEAVE_TARGET == "auto" and _torch_flavour() in (None, "cpu"):
            raise RuntimeError(
                "weave-moe: cannot build the CUDA extension because PyTorch (CUDA build) is not "
                "importable in the build environment. Install torch first and build without PEP 517 "
                "isolation: `pip install --no-build-isolation .` or `python -m build --no-isolation`. "
                "For a pure-Python CPU/ROCm wheel set WEAVE_SKIP_CUDA_BUILD=1 or WEAVE_TARGET=rocm."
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
        # The host cost-model selectors (costmodel + hwmodel) must reproduce the pure-Python
        # reference bit-for-bit; disable FMA contraction so a*b+c rounds exactly like Python.
        "-ffp-contract=off",
        "-fPIC",
        "-Wno-psabi",
        "-Wno-deprecated-declarations",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
        "-idirafter",
        os.path.join(current_dir, "csrc", "compat"),
    ]
    build_include_dirs = [
        f"{CUDA_HOME}/include",
        f"{CUDA_HOME}/include/cccl",
        "weave_moe/include",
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
            f"-Wl,--version-script={os.path.join(current_dir, 'csrc', 'weave_moe.map')}",
        ]
    return [
        CUDAExtension(
            name="weave_moe._C",
            sources=["csrc/python_api.cpp", "csrc/apis/mega_moe_v2.cpp", "csrc/v2/python_api_v2.cpp"],
            depends=_extension_depends(),
            include_dirs=build_include_dirs,
            # csrc/jit/compiler.hpp calls NVRTC directly. Without -lnvrtc the
            # extension carries undefined nvrtc* symbols and only imports when
            # something else already loaded libnvrtc globally; otherwise
            # weave_moe silently degrades to its CPU-only API.
            libraries=["cudart", "nvrtc"],
            library_dirs=[f"{CUDA_HOME}/lib64"],
            extra_compile_args=cxx_flags,
            extra_link_args=link_flags,
        )
    ]


def _extension_depends() -> list:
    """Headers the extension is built from, so editing one triggers a rebuild.

    setuptools only compares `sources + depends` against the built .so; without
    this, touching a header leaves the extension "up to date" and silently ships
    the old binary. Every include root that reaches the three translation units
    is listed, including the device headers under weave_moe/include.
    """
    roots = [
        "csrc",
        "weave_moe/include",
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


def _copy_tree_overwrite(src: Path, dst: Path) -> None:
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
            "__pycache__", "*.pyc", "*.pyo", "*.o", "*.so", "*.co", "*.cubin", "*.tmp", "compiler_work"
        ),
    )


class CustomSdist(_sdist):
    def run(self):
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
    """Prefer a host C++20 compiler with native <format> (e.g. gcc-toolset-13) if available."""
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

        # Ensure every nested JIT / HIP / runtime header and source under weave_moe/include/deep_gemm is copied
        src_dg_inc = Path(current_dir) / "weave_moe" / "include" / "deep_gemm"
        _copy_tree_overwrite(src_dg_inc, build_include_dir / "deep_gemm")

        # Bundle CUTLASS / CuTe headers (only include/{cute,cutlass}, never proprietary subtrees)
        if _should_build_cuda_ext():
            _require_submodules_for_cuda("CUDA wheel build", allow_vendored=True)
        for rel in third_party_include_dirs:
            src_dir = Path(current_dir) / rel
            if _has_headers(src_dir):
                _copy_tree_overwrite(src_dir, build_include_dir / src_dir.name)
            else:
                # Fallback: already vendored/linked inside weave_moe/include
                alt_dir = Path(current_dir) / "weave_moe" / "include" / src_dir.name
                if _has_headers(alt_dir):
                    _copy_tree_overwrite(alt_dir, build_include_dir / src_dir.name)

    def prepare_hwprobe_sources(self):
        src_hw = Path(current_dir) / "weave_moe" / "mega" / "hwprobe"
        dst_hw = Path(self.build_lib) / "weave_moe" / "mega" / "hwprobe"
        _copy_tree_overwrite(src_hw, dst_hw)

    def prepare_bundled_profiles(self):
        src_prof = Path(current_dir) / "weave_moe" / "mega" / "profiles"
        dst_prof = Path(self.build_lib) / "weave_moe" / "mega" / "profiles"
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
            # PEP 517 backends do not put the source tree on sys.path, so `scripts`
            # is only importable after inserting it explicitly (sdist builds).
            if current_dir not in sys.path:
                sys.path.insert(0, current_dir)
            from scripts.generate_pyi import generate_pyi_file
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
        # Never bake build-host filesystem paths (such as WEAVE_JIT_CACHE_DIR) into wheels.
        code = "# Pre-installed environment variables\npersistent_envs = dict()\n"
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
                "include/deep_gemm/**/*",
                "include/cute/**/*",
                "include/cutlass/**/*",
                "mega/hwprobe/*.cu",
                "mega/hwprobe/*.hip",
                "mega/profiles/*.json",
                "mega/measured/*.json",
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
