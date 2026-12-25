"""Profile loading, selection sources, decode and site-state contracts."""

from __future__ import annotations

import gc
import inspect
import json
import sys
import tempfile
import unittest
import warnings
import weakref
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _runtime_selector_helpers import (  # noqa: E402
    B300, E, FakeBuffer, H, I, K, M, MEGA_DIR, MMA, REPO, SHARED, cfgmod, cm, feat, fp,
    global_routing_vec, install, make_profile, make_selector, sel, skewed_topk, uniform_topk,
    write_profile,
)


class SelectorTests(unittest.TestCase):
    def test_d10_costmodel_only_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            with install(all_reduce=lambda v, op=None, group=None: None):
                first = s.select(buf, 64, MMA)
                self.assertEqual(first.source, "compiled_default")  # step 0 has no lag-1 features
                second = s.select(buf, 64, MMA)
            self.assertEqual(second.source, "costmodel")
            self.assertIn(second.variant, ("bm64", "bm96"))
            self.assertEqual(second.features_age, M["periodic"].RECOMPUTE_N)
            self.assertIsInstance(second.config, cfgmod.WeaveConfig)
        for legacy in ("Calibrator", "apply_rules", "select_bucket", "cold_start_env", "precompile"):
            self.assertFalse(hasattr(sel, legacy))
        self.assertFalse((MEGA_DIR / "autotune.py").exists())

    def test_d03_two_sites_on_one_buffer_do_not_cross_contaminate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            buf = FakeBuffer(uniform_topk(64), E, 1, 0)
            plans = {0: uniform_topk(64), 1: skewed_topk(4096)}
            got = {0: [], 1: []}
            with install():
                for _ in range(6):
                    for site, table in plans.items():
                        buf.set_topk(table)
                        got[site].append(s.select(buf, len(table), MMA, site=site).variant)
            self.assertEqual(got[0][1:], ["bm64"] * 5, got)
            self.assertEqual(got[1][1:], ["bm96"] * 5, got)
            # Isolation, not bias: on a fresh selector (no pin/cache history), identical
            # routing on both sites must give the same variant.
            s2 = make_selector(path)
            buf2 = FakeBuffer(uniform_topk(64), E, 1, 0)
            with install():
                for _ in range(2):
                    for site in (0, 1):
                        buf2.set_topk(uniform_topk(64))
                        s2.select(buf2, 64, MMA, site=site)
                a = s2.select(buf2, 64, MMA, site=0).variant
                b = s2.select(buf2, 64, MMA, site=1).variant
            self.assertEqual(a, b)

    def test_d09_state_is_weakly_keyed_not_id_keyed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            with install(all_reduce=lambda v, op=None, group=None: None):
                s.select(buf, 64, MMA)
                s.select(buf, 64, MMA)
                self.assertEqual(len(s._buffer_sites), 1)
            ref = weakref.ref(buf)
            del buf
            gc.collect()
            self.assertIsNone(ref())
            self.assertEqual(len(s._buffer_sites), 0)
            self.assertNotIn("id(sym_buffer)", inspect.getsource(sel.RuntimeSelector))

    def test_d05_no_decision_depends_on_tensor_version_or_local_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            bufs = [FakeBuffer(uniform_topk(64), E, 4, r) for r in range(4)]
            glob = global_routing_vec(feat, bufs, [64] * 4)
            outs = []
            with install(all_reduce=lambda v, op=None, group=None: v.copy_(glob)):
                for r in range(4):
                    s.select(bufs[r], 64, MMA)
                    outs.append(s.select(bufs[r], 64, MMA))
            self.assertEqual(len({o.variant for o in outs}), 1)
            # Different local token counts, identical all-reduced features -> identical choice.
            s2 = make_selector(path)
            counts = [10, 64, 0, 30]
            for r, n in enumerate(counts):
                bufs[r].set_topk(uniform_topk(n) if n else [[0] * K])
            glob2 = global_routing_vec(feat, bufs, counts)
            outs2 = []
            with install(all_reduce=lambda v, op=None, group=None: v.copy_(glob2)):
                for r in range(4):
                    s2.select(bufs[r], counts[r], MMA)
                    outs2.append(s2.select(bufs[r], counts[r], MMA))
            self.assertEqual(len({o.config for o in outs2}), 1)
            src = inspect.getsource(sel.RuntimeSelector)
            self.assertNotIn("_version", src)
            self.assertNotIn("s_global", src)

    def test_explicit_config_and_manual_and_disabled_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            explicit = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "32:16:128"})
            s = make_selector(path)
            # An explicit config now joins the cross-rank identity exchange, so the
            # multi-rank buffer needs the collective double installed.
            with install(all_gather_object=lambda out, val, group=None: out.__setitem__(
                    slice(None), [val] * len(out))):
                got = s.select(buf, 64, MMA, config=explicit)
            self.assertEqual((got.source, got.config), ("explicit", explicit))
            m = make_selector(path, manual={"WEAVE_GEMM1_CONFIG": "96:16"})
            d = make_selector(path, enabled=False)
            with install(all_reduce=lambda v, op=None, group=None: None):
                self.assertEqual(m.select(buf, 64, MMA).source, "manual")
                self.assertEqual(d.select(buf, 64, MMA).source, "disabled")
                self.assertTrue(d.select(buf, 64, MMA).config.is_empty())

    def test_tool_env_vars_never_disable_costmodel(self):
        # Tool/build WEAVE_* vars (e.g. WEAVE_NVCC, WEAVE_JIT_CACHE_DIR) must not trigger manual mode.
        snap = cfgmod.capture_startup_env({
            "WEAVE_NVCC": "/usr/local/cuda/bin/nvcc",
            "WEAVE_JIT_CACHE_DIR": "/tmp/cache",
            "WEAVE_SOME_FUTURE_TOOL_FLAG": "1",
        })
        self.assertEqual(snap.manual_keys, ())
        self.assertTrue(snap.manual_config.is_empty())
        # Public tuning knobs DO trigger manual mode.
        snap2 = cfgmod.capture_startup_env({"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_NVCC": "nvcc"})
        self.assertEqual(snap2.manual_keys, ("WEAVE_GEMM1_CONFIG",))

    def test_mismatched_or_broken_profile_falls_back_to_compiled_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            wrong = make_profile(hw=fp.HardwareFingerprint(10, 0, "NVIDIA B200", 148, 0, 0, 4))
            path = write_profile(tmp, wrong)
            s = make_selector(path)
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            with install(all_reduce=lambda v, op=None, group=None: None):
                self.assertEqual(s.select(buf, 64, MMA).source, "compiled_default")
            Path(path).write_text("{not json", encoding="utf-8")
            s2 = make_selector(path)
            with install(all_reduce=lambda v, op=None, group=None: None):
                self.assertEqual(s2.select(buf, 64, MMA).source, "compiled_default")
            s3 = make_selector(None)
            with install(all_reduce=lambda v, op=None, group=None: None):
                self.assertEqual(s3.select(buf, 64, MMA).source, "compiled_default")
            empty_dir = Path(tmp) / "empty"
            empty_dir.mkdir()
            empty = cm.OpProfile(
                B300.hw_id,
                {"E": E, "K": K, "H": H, "I": I, "shared": SHARED, "mma_type": MMA, "ep": 4},
                {}, [])
            s4 = make_selector(write_profile(empty_dir, empty))
            with install(all_reduce=lambda v, op=None, group=None: None):
                self.assertEqual(s4.select(buf, 64, MMA).source, "compiled_default")

    def test_profile_kernel_base_must_match_the_buffer(self):
        """Timings measured on one kernel base must not steer another one."""
        noop = lambda v, op=None, group=None: None

        def buf_with(base=None, upstream=False):
            b = FakeBuffer(uniform_topk(64), E, 4, 0)
            if base is not None:
                b.kernel_base = base
            if upstream:
                b.upstream_v2_base = True
            return b

        def tagged(kb):
            p = make_profile()
            if kb is not None:
                p.model["kernel_base"] = kb
            return p

        def sources(profile, buf):
            with tempfile.TemporaryDirectory() as tmp:
                s = make_selector(write_profile(tmp, profile))
                with install(all_reduce=noop):
                    return [s.select(buf, 64, MMA).source for _ in range(3)]

        def mismatch(profile, buf, base):
            """A rejected per-model profile must never steer this buffer.

            Since the hardware-model fallback exists, "no plan at all" is no longer the only
            safe outcome: the fallback may serve, but only from the deploy doc for THIS
            buffer's kernel base, and the plan's dims must carry that base (the residual
            guard's host BLOCK_M query only answers for it).  Both are pinned here.
            """
            from weave_moe.mega import hwmodel as hm
            with tempfile.TemporaryDirectory() as tmp:
                s = make_selector(write_profile(tmp, profile))
                with install(all_reduce=noop):
                    got = [s.select(buf, 64, MMA) for _ in range(3)]
                self.assertNotIn("costmodel", [r.source for r in got])
                want = hm.deploy_doc_path(B300.hw_id, MMA, kernel_base=base)
                for r in got:
                    self.assertIn(r.source, ("compiled_default", "hwmodel"))
                    if r.source == "hwmodel":
                        self.assertEqual(Path(r.profile_path), want)
                        _src, _digest, loaded = s._plan(buf, MMA)
                        self.assertEqual(loaded.hwmodel["dims"]["kernel_base"], base)
                return [r.source for r in got]

        # Legacy profiles omit the field and were measured on v1.
        legacy = tagged(None)
        self.assertEqual(cm.profile_kernel_base({}), "v1")
        self.assertEqual(legacy.model["kernel_base"], "v1")
        raw = json.loads(json.dumps(legacy.to_dict()))
        del raw["model"]["kernel_base"]
        self.assertEqual(cm.OpProfile.from_dict(raw).to_dict(), legacy.to_dict())
        self.assertEqual(sources(legacy, buf_with())[-1], "costmodel")
        self.assertEqual(sources(legacy, buf_with("v1"))[-1], "costmodel")

        # A v2 buffer must not select from v1 measurements.
        mismatch(legacy, buf_with("v2"), "v2")
        mismatch(legacy, buf_with(upstream=True), "v2_sgl")
        # ... and a v1 buffer must not select from v2 measurements.
        mismatch(tagged("v2"), buf_with(), "v1")
        self.assertEqual(sources(tagged("v2"), buf_with("v2"))[-1], "costmodel")
        self.assertEqual(sources(tagged("v2_sgl"), buf_with(upstream=True))[-1], "costmodel")
        mismatch(tagged("v2_sgl"), buf_with("v2"), "v2")

        # buffer_kernel_base is the single mapping used by both sides.
        self.assertEqual(sel.buffer_kernel_base(buf_with()), "v1")
        self.assertEqual(sel.buffer_kernel_base(buf_with("v2")), "v2")
        self.assertEqual(sel.buffer_kernel_base(buf_with(upstream=True)), "v2_sgl")

        # One warning per distinct message, not one per step.
        with tempfile.TemporaryDirectory() as tmp:
            s = make_selector(write_profile(tmp, legacy))
            sel._WARNED.clear()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with install(all_reduce=noop):
                    for _ in range(4):
                        s.select(buf_with("v2"), 64, MMA)
            kb_warns = [w for w in caught if "kernel_base" in str(w.message)]
            self.assertEqual(len(kb_warns), 1, [str(w.message) for w in caught])
            self.assertIn("WEAVE_KERNEL_BASE=v2", str(kb_warns[0].message))

        # The profile cache is keyed by base, so one selector serves both buffers.
        with tempfile.TemporaryDirectory() as tmp:
            s = make_selector(write_profile(tmp, legacy))
            with install(all_reduce=noop):
                v1_buf, v2_buf = buf_with("v1"), buf_with("v2")
                for _ in range(3):
                    a = s.select(v1_buf, 64, MMA)
                    b = s.select(v2_buf, 64, MMA)
            self.assertEqual(a.source, "costmodel")
            self.assertNotEqual(b.source, "costmodel")
            if b.source == "hwmodel":
                from weave_moe.mega import hwmodel as hm
                self.assertEqual(Path(b.profile_path),
                                 hm.deploy_doc_path(B300.hw_id, MMA, kernel_base="v2"))

    def test_decode_uses_fixed_config_without_collective(self):
        from weave_test_doubles import all_gather_object_factory
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            buf = FakeBuffer(uniform_topk(8), E, 4, 0)
            calls = []
            with install(all_reduce=lambda v, op=None, group=None: calls.append(1),
                         all_gather_object=all_gather_object_factory()):
                sels = [s.select(buf, 8, MMA, num_global_tokens=32) for _ in range(100)]
            self.assertEqual(len(calls), 0, "decode must not issue a feature collective")
            self.assertTrue(all(x.source == "decode_fixed" for x in sels), sels[:5])
            self.assertEqual(len({x.config.cache_key() for x in sels}), 1)

    def test_decode_with_no_rows_per_expert_uses_the_compiled_default(self):
        """``global_tokens * K < E``: the synthetic histogram is empty, so a fitted ranking
        is extrapolation outside the calibration domain and must not steer.

        Measured on B300 EP4 with the paper's S=16 routes (6 models x 3 rounds, GPU-only,
        same cards per round): the fitted decode choice was up to 1.41x slower than the
        published baseline, while the host heuristic's own config was never slower
        (geomean 0.9838, max 1.0113, 0/6 over 2%). The decode contract is unchanged --
        one fixed config, zero collective -- only the config served changes.
        """
        from weave_test_doubles import all_gather_object_factory
        default_key = M["config"].COMPILED_DEFAULT_CONFIG.cache_key()
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            calls = []
            buf = FakeBuffer(uniform_topk(1), E, 4, 0)
            with install(all_reduce=lambda v, op=None, group=None: calls.append(1),
                         all_gather_object=all_gather_object_factory()):
                sels = [s.select(buf, 1, MMA, num_global_tokens=2) for _ in range(20)]
            self.assertEqual(calls, [], "decode must not issue a feature collective")
            self.assertTrue(all(x.source == "decode_fixed" for x in sels), sels[:3])
            self.assertEqual({x.config.cache_key() for x in sels}, {default_key},
                             "an empty decode histogram must serve the compiled default")
            self.assertTrue(all(x.variant is None for x in sels))
            # a decode shape that DOES have rows per expert is still steered by the model
            buf2 = FakeBuffer(uniform_topk(8), E, 4, 0)
            with install(all_reduce=lambda v, op=None, group=None: calls.append(1),
                         all_gather_object=all_gather_object_factory()):
                wide = [s.select(buf2, 8, MMA, num_global_tokens=64) for _ in range(5)]
            self.assertEqual(calls, [], "decode must not issue a feature collective")
            self.assertTrue(all(x.source == "decode_fixed" for x in wide))
            self.assertTrue(all(x.variant is not None for x in wide),
                            "a decode shape with rows per expert must still be steered")

    def test_selector_module_is_small(self):
        n = len((REPO / "weave_moe" / "costmodel" / "selector.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(n, 300, f"selector.py has {n} lines (budget 300)")

    def test_d08_selection_path_never_reads_the_environment(self):
        import inspect
        from weave_moe.mega import planload
        for mod, obj in ((sel, sel.RuntimeSelector), (feat, feat.FixedLagFeatureTracker),
                         (cm, cm.OpProfile),
                         (planload, planload.costmodel_plan), (planload, planload.hwmodel_plan),
                         (planload, planload.fallback_plan), (planload, planload.distrust_doc_path)):
            src = inspect.getsource(obj)
            self.assertNotIn("os.environ", src, mod.__name__)
            self.assertNotIn("getenv", src, mod.__name__)
        for name in ("default_dir", "op_profile_path", "hw_profile_path"):
            self.assertNotIn("os.environ", inspect.getsource(getattr(cm, name)))
        # Only the startup snapshot may look at the process environment.
        import ast
        tree = ast.parse((MEGA_DIR / "config.py").read_text(encoding="utf-8"))
        allowed = {"capture_startup_env", "manual_env_keys"}
        owners = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for sub in ast.walk(node):
                    owners.setdefault(id(sub), node.name)
        for node in ast.walk(tree):
            if (isinstance(node, ast.Attribute) and node.attr == "environ"
                    and isinstance(node.value, ast.Name) and node.value.id == "os"):
                owner = owners.get(id(node))
                self.assertTrue(owner in allowed or owner is None,
                                f"os.environ read outside the startup snapshot: line {node.lineno}")


if __name__ == "__main__":
    unittest.main()
