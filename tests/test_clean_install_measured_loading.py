"""Host-only contracts: a clean install must ship and resolve EVERY measured table.

The measured tables (``weave_moe/mega/measured/*.json``) are a second class of bundled
data beside the ``op__`` / ``hwmodel__`` calibration documents, and their failure mode is
quieter: when a table file is absent, ``measured.table_for`` returns None and ``periodic``
keeps the formula path.  No warning, no error -- just the loss of the measured pick
(B300 EP4 fp8xfp4 on the paper's routes: prefill geomean 8.2% faster than the official
DeepGEMM, decode 3.0%; ``wsp_host/results/cm-measured.txt`` section 8).

Nothing in the host battery could see a wheel that dropped them:

  * ``test_measured_selector.py`` drives every case through ``set_search_dirs((tmp,))``
    with synthetic tables, so it never reads the shipped directory;
  * ``test_clean_install_profile_loading.py`` disables the measured layer on purpose, to
    keep the calibration-discovery contract independent of it.

These contracts close the gap on CPU, with no GPU, no compiler and no built extension:

  * every shipped table parses through the real ``MeasuredTable`` validator, and its
    filename is the key the runtime computes from the document itself;
  * with an EMPTY user profile directory -- what a fresh wheel install has -- the default
    entry resolves the shipped calibration AND the shipped table, and the engine's
    decision comes from the measured layer rather than the formula;
  * the real build step (``CustomBuildPy``, executed here against a temporary
    ``build_lib``) and the declared ``package_data`` globs both carry every shipped table;
  * in-profile combos launch through the selector's own loaded config, out-of-profile
    combos through the env the sweep recorded.

Expectations come from the shipped files and the runtime's own resolver, never from a
hand-written list of models, so adding a table cannot silently skip the gate.
"""
from __future__ import annotations

import ast
import fnmatch
import importlib
import json
import re
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))

from weave_test_doubles import FakeBuffer, install, load_mega  # noqa: E402
# The platform facts and the factory-default kernel-base table are themselves pinned to
# the runtime by test_clean_install_profile_loading; both audits must select with them.
from test_clean_install_profile_loading import (  # noqa: E402
    DEFAULT_KB, fingerprint_for,
)

M = load_mega()
cm = M["costmodel"]
cfgmod = M["config"]
sel = M["selector"]
measured = importlib.import_module("_weave_mega_test_pkg.measured")
hwmodel_mod = importlib.import_module("_weave_mega_test_pkg.hwmodel")

MEASURED = REPO / "weave_moe" / "mega" / "measured"
PROFILES = REPO / "weave_moe" / "mega" / "profiles"
SETUP = REPO / "setup.py"
MT_RE = re.compile(r"^mt__(.+)__(E\d+_K\d+_H\d+_I\d+_S\d+_.+)__(\w+)\.json$")


def shipped_tables():
    """(path, hw_id, model_key, kernel_base, doc) per bundled measured table."""
    out = []
    for p in sorted(MEASURED.glob("mt__*.json")):
        m = MT_RE.match(p.name)
        if m is None:
            raise AssertionError(f"unparsable bundled measured table name {p.name}")
        hid, mk, kb = m.groups()
        out.append((p, hid, mk, kb, json.loads(p.read_text(encoding="utf-8"))))
    return out


def table_cells(doc):
    """(E, K, H, I, shared, mma) of a measured document, as the runtime reads them."""
    m = doc["model"]
    return (int(m["E"]), int(m["K"]), int(m["H"]), int(m["I"]),
            int(m.get("shared", 0)), str(m["mma_type"]))


def _topk(n, e, k):
    return [[(t * 7 + j) % max(k, e // 8) for j in range(k)] for t in range(n)]


def clean_install_selector(hid, E, K, H, I, S, mma, kb):
    """A default-entry selector with an empty user dir, as a fresh wheel install has."""
    hw = fingerprint_for(hid)
    assert hw is not None, f"{hid} is not an id the runtime produces for a supported platform"
    empty = tempfile.TemporaryDirectory()
    startup = cfgmod.StartupEnv(costmodel_dir=empty.name, costmodel_lag=0)
    selector = sel.RuntimeSelector(startup_env=startup, hw_querier=lambda ep, dev=None: hw)
    buf = FakeBuffer(_topk(64, E, K), E, hw.ep, 0, hidden=H, intermediate_hidden=I,
                     num_shared_experts=S)
    buf.kernel_base = kb
    return selector, buf, empty


def resolved_plan(selector, buf, mma):
    """(source, loaded plan) the engine actually used, from its own per-buffer cache."""
    bs = selector._get_buffer_state(buf, create=False)
    assert bs is not None and mma in bs.resolved, "the engine resolved no plan for this buffer"
    source, loaded, _dpath = bs.resolved[mma]
    return source, loaded


def _setup_ast():
    return ast.parse(SETUP.read_text(encoding="utf-8"))


def _setup_kwargs():
    """The real ``setup()`` arguments, captured without building or installing anything."""
    import os
    import setuptools

    captured = {}
    original = setuptools.setup
    argv, cwd = sys.argv, os.getcwd()
    # setup.py decides whether to declare the CUDA extension from sys.argv, and
    # find_packages() scans the *working directory*: pin both to what a real
    # `python setup.py ...` in the repo root has, or the captured package list is empty
    # and build_py silently carries no package_data at all.
    sys.argv = ["setup.py"]
    os.chdir(REPO)
    setuptools.setup = lambda **kw: captured.update(kw)
    try:
        exec(compile(SETUP.read_text(encoding="utf-8"), str(SETUP), "exec"),
             {"__name__": "__main__", "__file__": str(SETUP)})
    finally:
        setuptools.setup = original
        sys.argv = argv
        os.chdir(cwd)
    return captured


class CleanInstallMeasuredLoadingTests(unittest.TestCase):
    def setUp(self):
        # Every contract here must resolve through the package directory alone.
        self.assertEqual(measured._OVERRIDE_DIRS, (),
                         "a search-dir override leaked from another test")
        self.assertTrue(measured._ENABLED)

    def test_shipped_measured_grid_is_not_empty(self):
        tables = shipped_tables()
        self.assertGreaterEqual(len(tables), 6, "the shipped measured grid shrank")
        for p, hid, mk, kb, doc in tables:
            self.assertEqual(doc.get("schema"), measured.SCHEMA, p.name)
            self.assertEqual(str(doc["hw_id"]), hid, p.name)
            self.assertEqual(str(doc.get("kernel_base", "v1")), kb, p.name)

    def test_every_shipped_table_parses_and_is_named_by_its_own_key(self):
        for p, hid, mk, kb, doc in shipped_tables():
            tab = measured.MeasuredTable(doc, p)  # the runtime's own validator
            self.assertTrue(tab.points, p.name)
            self.assertTrue(tab.names, p.name)
            E, K, H, I, S, mma = table_cells(doc)
            self.assertEqual(
                mk, cm.model_key(E, K, H, I, S, mma),
                f"{p.name}: filename key is not the key the runtime computes from the model",
            )
            # _table_key reads the base off the *calibration* the runtime loaded, not off
            # the measured document: a table whose base disagrees with the shipped op
            # profile of its own cell would be looked up under a different name.
            # The calibration a table rides on is either a per-model op profile or the
            # platform hardware-model deploy doc, which is what a shape with no per-model
            # calibration (B300 EP2) loads. Both carry the base the lookup key is built from.
            op = PROFILES / f"op__{hid}__{mk}.json"
            hwdoc = PROFILES / f"hwmodel__{hid}__{mma}__{kb}.json"
            self.assertTrue(op.is_file() or hwdoc.is_file(),
                            f"{p.name}: no shipped calibration for this cell")
            if op.is_file():
                op_doc = json.loads(op.read_text(encoding="utf-8"))
                self.assertEqual(
                    kb, cm.profile_kernel_base(op_doc["model"]),
                    f"{p.name}: base disagrees with {op.name}; the lookup key would differ",
                )
            else:
                hw_doc = json.loads(hwdoc.read_text(encoding="utf-8"))
                self.assertEqual(
                    kb, str(hw_doc.get("kernel_base", "v1")),
                    f"{p.name}: base disagrees with {hwdoc.name}; the lookup key would differ",
                )
            self.assertEqual(
                p.name, f"mt__{hid}__{mk}__{kb}.json",
                f"{p.name}: the resolver would look for a different filename",
            )

    def test_default_entry_resolves_every_shipped_table_from_the_package_dir_alone(self):
        for p, hid, mk, kb, doc in shipped_tables():
            E, K, H, I, S, mma = table_cells(doc)
            if hwmodel_mod.default_preferred(hid, mma, kernel_base=kb):
                continue
            self.assertEqual(
                kb, DEFAULT_KB[mma],
                f"{p.name}: table was measured on kernel_base={kb!r} but the default entry "
                f"launches {DEFAULT_KB[mma]!r}; the table would never be consulted",
            )
            tab = measured.MeasuredTable(doc, p)
            selector, buf, empty = clean_install_selector(hid, E, K, H, I, S, mma, kb)
            try:
                with install(all_reduce=lambda v, op=None, group=None: None):
                    selector.select(buf, 64, mma, site="clean-install-measured",
                                    num_global_tokens=tab.s_levels[0])
                source, loaded = resolved_plan(selector, buf, mma)
                self.assertIn(
                    source, ("costmodel", "hwmodel"),
                    f"{p.name}: a clean install resolved {source!r} instead of the calibration "
                    f"shipped beside the package",
                )
                self.assertIsNotNone(loaded, f"{p.name}: no plan loaded")
                got = measured.table_for(loaded)
                self.assertIsNotNone(
                    got,
                    f"{p.name}: a clean install resolved NO measured table; a wheel whose "
                    f"mega/measured/*.json are missing fails exactly here, silently",
                )
                self.assertEqual(Path(got.path), p, f"{p.name}: wrong table resolved")
                self.assertTrue(measured.active(loaded), p.name)
            finally:
                empty.cleanup()

    def test_engine_decision_comes_from_the_shipped_table(self):
        for p, hid, mk, kb, doc in shipped_tables():
            E, K, H, I, S, mma = table_cells(doc)
            if hwmodel_mod.default_preferred(hid, mma, kernel_base=kb):
                continue
            tab = measured.MeasuredTable(doc, p)
            picked = 0
            for level in tab.s_levels:
                selector, buf, empty = clean_install_selector(hid, E, K, H, I, S, mma, kb)
                try:
                    with install(all_reduce=lambda v, op=None, group=None: None):
                        got = selector.select(buf, 64, mma, site=f"clean-install-measured-{level}",
                                              num_global_tokens=level)
                    self.assertTrue(
                        str(got.source).startswith("measured"),
                        f"{p.name} S={level}: a clean install decided via {got.source!r}, "
                        f"so the shipped table did not steer",
                    )
                    if got.variant is not None:
                        picked += 1
                        self.assertIn(got.variant, tab.names, f"{p.name} S={level}")
                        ld = resolved_plan(selector, buf, mma)[1]
                        want = tab.config_for(tab.index_of(got.variant), ld)
                        if got.variant in getattr(ld, "variant_configs", {}):
                            # In-profile: the selector's own loaded object, not a copy.
                            self.assertIs(
                                got.config, want,
                                f"{p.name} S={level}: the launched config is not the table's own",
                            )
                        else:
                            # Out-of-profile (a table may also record compiled_default, and
                            # serve it when it really is fastest): each MeasuredTable instance
                            # builds its own config from the recorded env, so identity across
                            # two instances is not the contract -- the knobs are.
                            self.assertEqual(
                                got.config.to_env_dict(), want.to_env_dict(),
                                f"{p.name} S={level}: the launched config is not the table's own",
                            )
                finally:
                    empty.cleanup()
            self.assertGreater(picked, 0, f"{p.name}: no token level yields a usable combo")
            # With the layer off the same call must keep the existing path: that is what a
            # wheel missing the tables does silently, and it must not be the default.
            selector, buf, empty = clean_install_selector(hid, E, K, H, I, S, mma, kb)
            try:
                measured.set_enabled(False)
                try:
                    with install(all_reduce=lambda v, op=None, group=None: None):
                        bare = selector.select(buf, 64, mma, site="clean-install-formula",
                                               num_global_tokens=tab.s_levels[0])
                finally:
                    measured.set_enabled(True)
                self.assertFalse(str(bare.source).startswith("measured"),
                                 f"{p.name}: disabling the layer still returned {bare.source!r}")
            finally:
                empty.cleanup()

    def test_an_uncalibrated_shape_still_selects_from_the_platform_document(self):
        """A shape nobody measured must not fall back to compiled defaults on a covered platform.

        The hardware-model document is per (hw_id, precision, kernel_base), not per model, so
        an unseen (E, K, H, I) resolves to it, gets its own legal candidate subset, and picks
        a combo -- with no measured table and no per-model calibration anywhere.
        """
        hid = "sm103_nvidia_b300_148sm_ep2"
        if not (PROFILES / f"hwmodel__{hid}__fp8xfp4__v2.json").is_file():
            self.skipTest("no EP2 fp8xfp4 v2 deploy document shipped")
        for E, K, H, I in ((256, 8, 4096, 1024), (128, 4, 6144, 3072), (64, 8, 2048, 512)):
            selector, buf, empty = clean_install_selector(hid, E, K, H, I, 0, "fp8xfp4", "v2")
            try:
                with install(all_reduce=lambda v, op=None, group=None: None):
                    got = selector.select(buf, 64, "fp8xfp4", site=f"unseen-{E}-{H}",
                                          num_global_tokens=1024)
                loaded = resolved_plan(selector, buf, "fp8xfp4")[1]
                self.assertEqual(got.source, "hwmodel", (E, K, H, I))
                self.assertIsNotNone(got.variant, (E, K, H, I))
                self.assertFalse(measured.active(loaded),
                                 f"E{E} H{H}: an unmeasured shape must not claim a table")
                self.assertGreater(len(loaded.hwmodel["variants"]), 0)
            finally:
                empty.cleanup()

    def test_in_profile_combos_reuse_the_selector_config(self):
        for p, hid, mk, kb, doc in shipped_tables():
            E, K, H, I, S, mma = table_cells(doc)
            if hwmodel_mod.default_preferred(hid, mma, kernel_base=kb):
                continue
            tab = measured.MeasuredTable(doc, p)
            selector, buf, empty = clean_install_selector(hid, E, K, H, I, S, mma, kb)
            try:
                with install(all_reduce=lambda v, op=None, group=None: None):
                    selector.select(buf, 64, mma, site="clean-install-combos",
                                    num_global_tokens=tab.s_levels[0])
                loaded = resolved_plan(selector, buf, mma)[1]
                got = measured.table_for(loaded)
                self.assertIsNotNone(got, p.name)
                cfgs = loaded.variant_configs
                self.assertTrue([n for n in got.names if n in cfgs],
                                f"{p.name}: no combo shares the calibration's variant names")
                for idx, name in enumerate(got.names):
                    cfg = got.config_for(idx, loaded)
                    if name in cfgs:
                        self.assertIs(
                            cfg, cfgs[name],
                            f"{p.name} {name}: a measured pick must launch through the very "
                            f"config the cost-model pick would use",
                        )
                    elif got.envs[idx]:
                        self.assertFalse(cfg.is_empty(), f"{p.name} {name}: empty launch config")
                    else:
                        # An out-of-profile combo with no recorded env is the compiled
                        # default anchor: it must launch empty, not invent a config.
                        self.assertTrue(cfg.is_empty(),
                                        f"{p.name} {name}: no env recorded but a config was built")
            finally:
                empty.cleanup()

    def test_declared_package_data_covers_every_shipped_table(self):
        patterns = None
        for node in ast.walk(_setup_ast()):
            if isinstance(node, ast.keyword) and node.arg == "package_data":
                patterns = ast.literal_eval(node.value)
        self.assertIsNotNone(patterns, "setup.py declares no package_data")
        globs = patterns.get("weave_moe", [])
        self.assertIn("mega/measured/*.json", globs)
        for p in sorted(MEASURED.iterdir()):
            if not p.is_file():
                continue
            rel = p.relative_to(REPO / "weave_moe").as_posix()
            self.assertTrue(
                any(fnmatch.fnmatch(rel, g) for g in globs),
                f"{rel} is not matched by any declared package_data glob {globs}; "
                f"it would be left out of the wheel",
            )

    def test_real_build_py_carries_every_shipped_table_into_build_lib(self):
        """Run the real build_py command against a temporary build_lib (no compiler needed)."""
        import os
        import setuptools

        cwd = os.getcwd()
        os.chdir(REPO)  # package dirs are relative, exactly as in `python setup.py build`
        try:
            kwargs = _setup_kwargs()
            self.assertIn("mega/measured/*.json", kwargs["package_data"]["weave_moe"])
            self.assertIn("weave_moe.mega", kwargs["packages"])
            # distutils.core.setup() fills these in from the invocation; a Distribution
            # built by hand needs them to resolve package dirs the same way.
            kwargs.update(script_name="setup.py", script_args=["build_py"])
            dist = setuptools.Distribution(kwargs)
            with tempfile.TemporaryDirectory() as build_lib:
                # A private egg-info dir: include_package_data pulls the file list from the
                # manifest, which must be generated fresh here -- never read back from a
                # previous build's SOURCES.txt, and never written into the checkout.
                egg_base = Path(build_lib) / "_egg"
                egg_base.mkdir()
                dist.get_command_obj("egg_info").egg_base = str(egg_base)
                cmd = dist.get_command_obj("build_py")
                cmd.build_lib = build_lib
                cmd.ensure_finalized()
                # setuptools warns that every data-only directory is "absent from packages";
                # the real wheel build emits the same notices.  What matters here is asserted
                # below on the actual files, so the build's own chatter is not captured.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    cmd.run()
                dst = Path(build_lib) / "weave_moe" / "mega" / "measured"
                want = {p.name: p for p in MEASURED.iterdir() if p.is_file()}
                got = {p.name: p for p in dst.iterdir() if p.is_file()} if dst.is_dir() else {}
                self.assertEqual(
                    set(got), set(want),
                    f"build_py dropped {sorted(set(want) - set(got))} / "
                    f"added {sorted(set(got) - set(want))}",
                )
                for name, src in want.items():
                    self.assertEqual(
                        got[name].read_bytes(), src.read_bytes(),
                        f"{name}: the built copy differs from the shipped table",
                    )
        finally:
            os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
