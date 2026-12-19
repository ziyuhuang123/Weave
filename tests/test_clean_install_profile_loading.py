"""Host-only contracts: a clean install must load calibration for EVERY shipped model.

A B300 EP4 acceptance run of ``minimax_m3`` failed three times with
``runtime_auto loaded NO profile!`` while the per-model calibration arm on the same
worker, same buffer and same fingerprint loaded
``op__sm103_nvidia_b300_148sm_ep4__E128_K4_H6144_I3072_S0_fp8xfp4.json`` every time.
The installed wheel was built from a tree whose hardware-model documents were not in
``weave_moe/mega/profiles/``: the no-calibration arm then found no deploy doc, warned
once and served compiled defaults with an empty ``profile_path``, which is exactly the
assertion that fired. Nothing in the host battery covered "every shipped model x every
platform resolves a profile from the package directory alone", so the gap was invisible.

These contracts close it on CPU, with no GPU, no compiler and no built extension:

  * every bundled ``op__`` profile is selected by the default entry with an EMPTY user
    profile directory (what a fresh wheel install has) and the kernel base the real
    buffer factory defaults to;
  * the same grid with ``WEAVE_COSTMODEL_FORCE_HWMODEL=1`` resolves a bundled hardware
    model document, so the no-calibration arm is never pathless;
  * every document the deployment manifest names is shipped AND is the file the runtime
    resolver actually returns;
  * the real build step (``CustomBuildPy.prepare_bundled_profiles``, executed here against
    a temporary ``build_lib``) and the declared ``package_data`` globs both carry every
    bundled profile into the wheel.

Expectations come from the shipped files and the runtime's own resolver, never from a
hand-written list of models, so adding a calibration cannot silently skip the gate.
"""
from __future__ import annotations

import ast
import fnmatch
import json
import re
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))

from weave_test_doubles import FakeBuffer, install, load_mega  # noqa: E402

M = load_mega()
cm = M["costmodel"]
cfgmod = M["config"]
fp = M["fingerprint"]
sel = M["selector"]
planload = sel.planload
hwmodel = planload.hwmodel

PROFILES = REPO / "weave_moe" / "mega" / "profiles"
MANIFEST = REPO / "results" / "costmodel" / "hwmodel" / "deploy_manifest.json"
SETUP = REPO / "setup.py"

# Real device facts of the supported platforms, as the driver reports them; the canonical
# ids are computed from these, not typed out (same convention as test_shipped_profile_hw_id).
PLATFORM_FACTS = (
    (9, 0, "NVIDIA H20", 78, ""),
    (10, 0, "NVIDIA B200", 152, ""),
    (10, 3, "NVIDIA B300", 148, ""),
    (9, 4, "AMD Instinct MI308X", 80, "gfx942"),
)
OP_RE = re.compile(r"^op__(.+)__E(\d+)_K(\d+)_H(\d+)_I(\d+)_S(\d+)_(.+)\.json$")

# What allocate_symm_buffer() defaults to per precision. fp8xfp4 runs the v2 inference
# base, fp4xfp4 is still v1 by default, bf16 / fp8xfp8 have no v2 path at all.
DEFAULT_KB = {"fp8xfp4": "v2", "fp4xfp4": "v1", "bf16": "v1", "fp8xfp8": "v1"}


def fingerprint_for(hw_id: str):
    ep = int(hw_id.rsplit("_ep", 1)[1])
    for maj, mnr, name, sms, gcn in PLATFORM_FACTS:
        hw = fp.HardwareFingerprint(maj, mnr, name, sms, 232448, 52428800, ep, gcn)
        if hw.hw_id == hw_id:
            return hw
    return None


def shipped_cells():
    """(hw_id, E, K, H, I, shared, mma, path, profile_kernel_base) per bundled op profile."""
    cells = []
    for p in sorted(PROFILES.glob("op__*.json")):
        m = OP_RE.match(p.name)
        if m is None:
            raise AssertionError(f"unparsable bundled profile name {p.name}")
        hid = m.group(1)
        E, K, H, I, S = map(int, m.groups()[1:6])
        mma = m.group(7)
        doc = json.loads(p.read_text(encoding="utf-8"))
        cells.append((hid, E, K, H, I, S, mma, p, cm.profile_kernel_base(doc.get("model", {}))))
    return cells


def _topk(n, e, k):
    return [[(t * 7 + j) % max(k, e // 8) for j in range(k)] for t in range(n)]


def select_clean_install(hid, E, K, H, I, S, mma, kb, *, force_hwmodel=False):
    """One default-entry selection with an empty user dir, as a fresh wheel install has.

    Scoped to the formula/hwmodel calibration-discovery contract this file guards: the
    measured-table layer (covered by test_measured_selector.py) is disabled here so the
    check verifies the bundled op__/hwmodel__ documents resolve through the costmodel /
    hwmodel path, independent of measured selection."""
    import importlib
    measured = importlib.import_module("_weave_mega_test_pkg.measured")
    measured.set_enabled(False)
    try:
        hw = fingerprint_for(hid)
        assert hw is not None, f"{hid} is not an id the runtime produces for a supported platform"
        with tempfile.TemporaryDirectory() as empty_user_dir:
            startup = cfgmod.StartupEnv(costmodel_dir=empty_user_dir, costmodel_lag=0,
                                        costmodel_force_hwmodel=force_hwmodel)
            selector = sel.RuntimeSelector(startup_env=startup, hw_querier=lambda ep, dev=None: hw)
            buf = FakeBuffer(_topk(64, E, K), E, hw.ep, 0, hidden=H, intermediate_hidden=I,
                             num_shared_experts=S)
            buf.kernel_base = kb
            with install(all_reduce=lambda v, op=None, group=None: None):
                return selector.select(buf, 64, mma, site="clean-install")
    finally:
        measured.set_enabled(True)


def _setup_ast():
    return ast.parse(SETUP.read_text(encoding="utf-8"))


def _setup_node(name, cls=None):
    tree = _setup_ast()
    if cls is not None:
        tree = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == cls)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            return node
    raise AssertionError(f"setup.py has no {cls or ''}.{name}")


def doc_fields(name):
    """(hw_id, precision, kernel_base|None) of a deploy-doc filename.

    Split on the ``__`` separator rather than a greedy regex: the hw_id itself contains
    single underscores, and a base suffix must not be swallowed into the precision.
    """
    stem = name[len("hwmodel__"):-len(".json")]
    parts = stem.split("__")
    if len(parts) == 2:
        return parts[0], parts[1], None
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    raise AssertionError(f"unparsable deploy doc name {name}")


class CleanInstallProfileLoadingTests(unittest.TestCase):
    def test_shipped_grid_is_not_empty(self):
        cells = shipped_cells()
        self.assertGreaterEqual(len(cells), 32, "the shipped calibration grid shrank")
        platforms = {c[0] for c in cells}
        self.assertEqual(len(platforms), 4, f"expected all four platforms, got {sorted(platforms)}")

    def test_default_entry_loads_every_shipped_calibration(self):
        for hid, E, K, H, I, S, mma, path, pkb in shipped_cells():
            kb = DEFAULT_KB[mma]
            self.assertEqual(
                pkb, kb,
                f"{path.name} was measured on kernel_base={pkb!r} but the default entry "
                f"launches {kb!r}; the selector would reject it and serve compiled defaults",
            )
            got = select_clean_install(hid, E, K, H, I, S, mma, kb)
            import importlib
            hwm_mod = importlib.import_module("_weave_mega_test_pkg.hwmodel")
            if hwm_mod.default_preferred(hid, mma, kernel_base=kb):
                self.assertEqual(got.source, "hwmodel", f"{path.name}: default_preferred must select hwmodel")
                self.assertIsNotNone(got.variant, f"{path.name}: no variant selected")
                continue
            self.assertEqual(
                got.source, "costmodel",
                f"{path.name}: a clean install fell back to {got.source!r} instead of loading "
                f"the calibration shipped beside the package",
            )
            self.assertEqual(str(got.profile_path), str(path), f"{path.name}: wrong profile resolved")
            self.assertIsNotNone(got.variant, f"{path.name}: no variant selected")

    def test_no_calibration_arm_resolves_a_shipped_hardware_model_doc(self):
        for hid, E, K, H, I, S, mma, path, _pkb in shipped_cells():
            got = select_clean_install(hid, E, K, H, I, S, mma, DEFAULT_KB[mma],
                                       force_hwmodel=True)
            self.assertEqual(got.source, "hwmodel", f"{path.name}: force-hwmodel gave {got.source!r}")
            self.assertTrue(
                got.profile_path,
                f"{hid} {mma} E{E}_K{K}_H{H}_I{I}: the no-calibration arm loaded NO document; "
                f"a wheel whose hwmodel docs are missing from the package dir fails exactly here",
            )
            pp = Path(str(got.profile_path))
            self.assertEqual(pp.parent, PROFILES, f"{pp} is not a package-bundled document")
            self.assertTrue(pp.name.startswith("hwmodel__"), pp.name)
            self.assertTrue(pp.is_file(), f"{pp} does not exist")

    def test_every_manifest_document_is_shipped_and_resolvable(self):
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(manifest), 6)
        for key, entry in manifest.items():
            hid, precision = key.split("/", 1)
            shipped = PROFILES / entry["file"]
            self.assertTrue(shipped.is_file(), f"{key}: manifest names {entry['file']} which is not shipped")
            doc = hwmodel.load_deploy_doc(hid, precision)
            self.assertIsNotNone(doc, f"{key}: the runtime resolver cannot load the shipped document")
            resolved = hwmodel.deploy_doc_path(hid, precision)
            self.assertTrue(resolved.is_file(), f"{key}: resolved path {resolved} does not exist")

    def test_base_specific_documents_resolve_for_their_own_base(self):
        checked = 0
        for p in sorted(PROFILES.glob("hwmodel__*.json")):
            hid, precision, kb = doc_fields(p.name)
            if kb is None:
                continue
            checked += 1
            resolved = hwmodel.deploy_doc_path(hid, precision, kernel_base=kb)
            self.assertEqual(resolved, p, f"{p.name}: base {kb!r} resolves to {resolved}")
            self.assertIsNotNone(hwmodel.load_deploy_doc(hid, precision, kernel_base=kb))
        self.assertGreaterEqual(checked, 1, "no base-specific hardware-model document is shipped")

    def test_build_step_copies_every_bundled_profile_into_build_lib(self):
        """Execute the real build step against a temporary build_lib (no compiler needed)."""
        ns = {"Path": Path, "shutil": shutil, "current_dir": str(REPO)}
        helper = _setup_node("_copy_tree_overwrite")
        method = _setup_node("prepare_bundled_profiles")
        exec(compile(ast.Module(body=[helper], type_ignores=[]), str(SETUP), "exec"), ns)
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(SETUP), "exec"), ns)
        with tempfile.TemporaryDirectory() as build_lib:
            stub = types.SimpleNamespace(build_lib=build_lib)
            ns["prepare_bundled_profiles"](stub)
            dst = Path(build_lib) / "weave_moe" / "mega" / "profiles"
            want = {p.name for p in PROFILES.iterdir() if p.is_file()}
            got = {p.name for p in dst.iterdir() if p.is_file()} if dst.is_dir() else set()
            self.assertEqual(got, want, f"build step dropped {sorted(want - got)} / added {sorted(got - want)}")

    def test_declared_package_data_covers_every_bundled_profile(self):
        patterns = None
        for node in ast.walk(_setup_ast()):
            if isinstance(node, ast.keyword) and node.arg == "package_data":
                patterns = ast.literal_eval(node.value)
        self.assertIsNotNone(patterns, "setup.py declares no package_data")
        globs = patterns.get("weave_moe", [])
        self.assertIn("mega/profiles/*.json", globs)
        for p in sorted(PROFILES.iterdir()):
            if not p.is_file():
                continue
            rel = p.relative_to(REPO / "weave_moe").as_posix()
            self.assertTrue(
                any(fnmatch.fnmatch(rel, g) for g in globs),
                f"{rel} is not matched by any declared package_data glob {globs}; "
                f"it would be left out of the wheel",
            )

    def test_build_py_runs_the_profile_copy_step(self):
        run = _setup_node("run", cls="CustomBuildPy")
        called = [n.func.attr for n in ast.walk(run)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
        self.assertIn("prepare_bundled_profiles", called,
                      "CustomBuildPy.run no longer copies the bundled profiles into the wheel")

    def test_default_kernel_base_table_matches_the_real_factory(self):
        """The kb this audit selects with must be the one allocate_symm_buffer() defaults to."""
        factory = (REPO / "weave_moe" / "mega" / "__init__.py").read_text(encoding="utf-8")
        m = re.search(r'default_kb\s*=\s*"(\w+)"\s+if\s+canonical_precision\s*==\s*"(\w+)"\s+else\s+"(\w+)"',
                      factory)
        self.assertIsNotNone(m, "allocate_symm_buffer no longer declares its default kernel base")
        odd, odd_precision, even = m.group(1), m.group(2), m.group(3)
        for mma in ("fp8xfp4", "fp4xfp4"):
            self.assertEqual(DEFAULT_KB[mma], odd if mma == odd_precision else even,
                             f"DEFAULT_KB[{mma!r}] disagrees with the factory default")
        # bf16 returns before that default is used, and SymmBuffer pins v1 for every
        # mma_type outside the v2-capable set -- so its base comes from that expression.
        m2 = re.search(r'self\.kernel_base\s*=\s*resolved_kb\s+if\s+mma_type\s+in\s+\(([^)]*)\)'
                       r'\s+else\s+"(\w+)"', factory)
        self.assertIsNotNone(m2, "SymmBuffer no longer pins the kernel base per mma_type")
        v2_capable = {s.strip().strip('"\'') for s in m2.group(1).split(",") if s.strip()}
        self.assertNotIn("bf16", v2_capable)
        self.assertEqual(DEFAULT_KB["bf16"], m2.group(2))
        # fp8xfp8 ships only for hopper / cdna3, which have no v2 path at all.
        self.assertEqual(DEFAULT_KB["fp8xfp8"], "v1")
        for cell in shipped_cells():
            if cell[6] == "fp8xfp8":
                self.assertIn(fingerprint_for(cell[0]).family, ("hopper", "cdna3"))


if __name__ == "__main__":
    unittest.main()
