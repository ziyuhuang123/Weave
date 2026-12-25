"""The wheel must not share C++ symbols with another DeepGEMM build.

SGLang loads its own DeepGEMM fork (``sgl-deep-gemm``) into the same process.
Both extensions are built from the same sources, so if weave exports its C++
symbols the dynamic linker interposes them and the two runtimes share global
state: measured on B300, ``deep_gemm.set_num_sms(64)`` changed
``weave_moe._C.get_num_sms()`` from 148 to 64 and every weave launch then failed
with ``CUDA_ERROR_INVALID_VALUE``.

The checks below are CPU-only and work both on a source checkout and on an
installed wheel / in-place build.
"""

import shutil
import site
import subprocess
import sys
import unittest
from pathlib import Path

import weave_moe

ROOT = Path(__file__).resolve().parents[1]


def _extension_path() -> Path:
    roots = [Path(weave_moe.__file__).parent]
    # Running from the source tree shadows the installed wheel, which is where
    # the shipped extension lives.
    for entry in site.getsitepackages():
        roots.append(Path(entry) / "weave_moe")
    for root in roots:
        matches = sorted(root.glob("_C*.so")) + sorted(root.glob("_C*.pyd"))
        if matches:
            return matches[0]
    raise unittest.SkipTest("weave_moe built without the CUDA extension")


class TestSymbolIsolation(unittest.TestCase):
    def test_version_script_and_setup_symbol_isolation_wired(self):
        vmap = (ROOT / "csrc" / "nv" / "weave_moe.map").read_text(encoding="utf-8")
        self.assertIn("PyInit__C;", vmap)
        self.assertIn("local:", vmap)
        setup_py = (ROOT / "setup.py").read_text(encoding="utf-8")
        self.assertIn("-Wl,-Bsymbolic", setup_py)
        self.assertIn("--version-script=", setup_py)
        self.assertIn("weave_moe.map", setup_py)

    def test_only_module_init_is_exported(self):
        nm = shutil.which("nm")
        if nm is None or sys.platform != "linux":
            # Non-Linux host without GNU nm: the version script itself pins the export list.
            vmap = (ROOT / "csrc" / "nv" / "weave_moe.map").read_text(encoding="utf-8")
            self.assertIn("PyInit__C;", vmap)
            self.assertIn("local:", vmap)
            return
        try:
            target = _extension_path()
        except unittest.SkipTest:
            # Host-only CPU checkout: compile a tiny shared object linked with the real
            # version script to prove that only PyInit__C escapes the dynamic symbol table.
            import tempfile
            cxx = shutil.which("g++") or shutil.which("c++")
            if cxx is None:
                vmap = (ROOT / "csrc" / "nv" / "weave_moe.map").read_text(encoding="utf-8")
                self.assertIn("PyInit__C;", vmap)
                self.assertIn("local:", vmap)
                return
            with tempfile.TemporaryDirectory() as td:
                src = Path(td) / "stub.cpp"
                src.write_text(
                    'extern "C" void* PyInit__C() { return nullptr; }\n'
                    'extern "C" void weave_internal_leak() {}\n', encoding="utf-8")
                so = Path(td) / "libstub.so"
                subprocess.run(
                    [cxx, "-shared", "-fPIC", str(src), "-o", str(so),
                     "-Wl,-Bsymbolic",
                     f"-Wl,--version-script={ROOT / 'csrc' / 'nv' / 'weave_moe.map'}"],
                    capture_output=True, text=True, check=True)
                out = subprocess.run([nm, "-D", "--defined-only", str(so)],
                                     capture_output=True, text=True, check=True).stdout
            names = [line.split()[-1] for line in out.splitlines() if line.strip()]
            self.assertEqual(names, ["PyInit__C"])
            return
        out = subprocess.run(
            [nm, "-D", "--defined-only", str(target)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        names = [line.split()[-1] for line in out.splitlines() if line.strip()]
        self.assertEqual(
            names,
            ["PyInit__C"],
            "weave_moe._C must export only PyInit__C; leaked symbols get "
            "interposed by another DeepGEMM build in the same process",
        )

    def test_python_module_is_not_deep_gemm(self):
        self.assertNotEqual(weave_moe.__name__, "deep_gemm")
        self.assertTrue(weave_moe.__file__.endswith("__init__.py"))
        self.assertIn("weave_moe", weave_moe.__file__)


if __name__ == "__main__":
    unittest.main()
