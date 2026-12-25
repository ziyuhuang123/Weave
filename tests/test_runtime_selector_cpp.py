"""C++ entry-point, fused-selector and extract-kernel contract tests."""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _runtime_selector_helpers import (  # noqa: E402
    B300, E, FakeBuffer, H, I, K, M, MEGA_DIR, MMA, REPO, SHARED, cm, feat, fill_group_sum,
    global_routing_vec, install, make_profile, make_selector, skewed_topk, uniform_topk, write_profile,
)


class SelectorTests(unittest.TestCase):
    def test_r2_cpp_entry_points_resolved_once(self):
        import inspect
        src = (MEGA_DIR / "features.py").read_text(encoding="utf-8")
        self.assertIn("_CPP_EXTRACT, _CPP_REDUCE = _resolve_cpp()", src)
        self.assertNotIn("_get_cpp_extract", src)
        self.assertNotIn("_get_cpp_reduce", src)
        resolve_src = inspect.getsource(feat._resolve_cpp)
        self.assertIn("raise RuntimeError", resolve_src)
        self.assertNotIn("except Exception", resolve_src)

    def test_compact_coeff_table_sgl_serving_alignment_and_cpp_contract(self):
        # 1. Compact CoeffTable buffer layout matches C++ routing_features.hpp constants
        prof = cm.OpProfile(
            B300.hw_id,
            {"E": E, "K": K, "H": H, "I": I, "shared": SHARED, "mma_type": MMA, "ep": 4},
            {},
            [
                cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16"}, 64, t0_us=40.0, tau_us=1.0,
                           tau_extra_us=0.5, gamma_us=0.01, fit={"rms_rel": 0.02}),
                cm.Variant("bm128", {"WEAVE_GEMM1_CONFIG": "128:32"}, 128, t0_us=39.0, tau_us=1.0,
                           tau_extra_us=0.4, gamma_us=0.01, fit={"rms_rel": 0.02}),
                cm.Variant("bm192", {"WEAVE_GEMM1_CONFIG": "192:32"}, 192, t0_us=40.0, tau_us=0.7,
                           tau_extra_us=0.3, gamma_us=0.01, fit={"rms_rel": 0.01}),
            ],
        )
        bms = tuple(prof.block_ms())
        table = cm.pack_coeff_table(prof, bms)
        self.assertEqual(table.num_variants, 3)
        self.assertEqual(memoryview(table.params_buf).itemsize, 8)
        self.assertEqual(memoryview(table.meta_buf).itemsize, 4)
        self.assertEqual(len(table.params_buf), 3 * cm.COEFF_STRIDE)
        self.assertEqual(len(table.meta_buf), 3 * cm.META_STRIDE)

        # 2. sgl_serving select_matrix(return_margin=True, default_block_m=..., min_gain=...)
        feats = cm.features_from_hists([[16, 16]] * 4, bms)
        rows = [[f["experts"], f["rows"], *[f["k_tiles"][bm] for bm in bms],
                 0, 0, f["hot_rows"], f["flat_rows"], f["plan_pad"], f["plan_tiles"]] for f in feats]
        # Raw winner is bm192 (40 + 1.4 + 0.32 = 41.72), runner-up bm128 (39 + 2.0 + 0.32 = 41.32 -> wait: bm128 wins!)
        env0, name0, us0, margin0 = cm.select_matrix(prof, rows, bms, return_margin=True)
        self.assertEqual(name0, "bm128")
        self.assertGreater(margin0, 0.0)
        # With default_block_m=64: bm128 beats bm64 (42.32) by ~2.36%, which is INSIDE sum(rms_rel)=4% -> keep bm64!
        _, name_guarded, us_guarded, _ = cm.select_matrix(
            prof, rows, bms, return_margin=True, default_block_m=64)
        self.assertEqual(name_guarded, "bm64")
        self.assertGreater(us_guarded, us0)
        # With explicit min_gain=0.01: 2.36% gain clears 1% -> switch to bm128!
        _, name_clear, _, _ = cm.select_matrix(
            prof, rows, bms, return_margin=True, default_block_m=64, min_gain=0.01)
        self.assertEqual(name_clear, "bm128")
        # skip_env=True returns {} while selecting identical variant and cost
        env_skip, name_skip, us_skip = cm.select_matrix(
            prof, rows, bms, coeff_table=table, skip_env=True)
        self.assertEqual(env_skip, {})
        self.assertEqual((name_skip, us_skip), (name0, us0))

        # 3. Mock C++ fused vector selector path in RuntimeSelector
        vec_calls = []
        def fake_cpp_vec(cpu_vec, n_exp, world, bms_arg, pbuf, mbuf, nvar, didx, dbm, mg):
            vec_calls.append((n_exp, world, list(bms_arg), nvar, memoryview(pbuf).itemsize, memoryview(mbuf).itemsize))
            r = feat.reduce_routing_vec(cpu_vec, n_exp, world, tuple(bms_arg))
            return cm._select_table_rows_py(table, r)

        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, prof)
            s = make_selector(path, lag=0)
            buf = FakeBuffer(uniform_topk(32), E, 4, 0)
            orig_vec = cm._CPP_SELECT_VEC
            cm._CPP_SELECT_VEC = fake_cpp_vec
            try:
                # Re-bind fake table inside closure to the loaded profile's table
                with install(all_reduce=lambda v, op=None, group=None: None):
                    got = s.select(buf, 32, MMA)
            finally:
                cm._CPP_SELECT_VEC = orig_vec
            self.assertEqual(got.source, "costmodel")
            self.assertEqual(len(vec_calls), 1)
            self.assertEqual(vec_calls[0], (E, 4, list(bms), 3, 8, 4))

        # 4. BatchedFeaturePipeline matches FixedLagFeatureTracker across multiple sites
        buf_b = FakeBuffer(uniform_topk(16), E, 4, 0)
        with install(all_reduce=lambda v, op=None, group=None: None):
            pipe = feat.BatchedFeaturePipeline(buf_b, capacity=4)
            pipe.extract(0, buf_b, 16)
            buf_b.set_topk(skewed_topk(16))
            pipe.extract(1, buf_b, 16)
            pipe.flush(buf_b.group)
            r0 = pipe.rows(0, bms)
            r1 = pipe.rows(1, bms)
            self.assertNotEqual(r0, r1)
            self.assertEqual(sum(row[1] for row in r0), 16 * K)
            with self.assertRaises(RuntimeError):
                pipe.extract(4, buf_b, 16)

        # 5. C++ header routing_features.hpp stays lockstep with Python CoeffTable layout
        hdr = (REPO / "csrc" / "nv" / "apis" / "routing_features.hpp").read_text(encoding="utf-8")
        core = (REPO / "csrc" / "common" / "routing_cost_core.hpp").read_text(encoding="utf-8")
        self.assertIn(f"kCoeffStride = {cm.COEFF_STRIDE};", core)
        self.assertIn(f"kMetaStride = {cm.META_STRIDE};", core)
        self.assertIn('m.def("select_variant_from_rows"', hdr)
        self.assertIn('m.def("select_variant_from_vec"', hdr)

    def test_cpp_default_block_m_uses_cpp_launch_config_and_reports_sample_step(self):
        N = M["periodic"].RECOMPUTE_N
        seen_cfgs = []

        class FakeCppLaunchConfig:
            def __init__(self, entries=None):
                self.entries = dict(entries or {})

        def fake_get_bm(W, E_, cap, nt, K_, mma, cfg):
            self.assertIsInstance(cfg, FakeCppLaunchConfig)
            self.assertEqual(cfg.entries.get("WEAVE_KERNEL_BASE"), "v2")
            seen_cfgs.append((W, E_, cap, nt, K_, mma))
            return 128

        fake_c = types.SimpleNamespace(
            WeaveLaunchConfig=FakeCppLaunchConfig,
            get_block_m_for_mega_moe=fake_get_bm,
        )
        per = M["periodic"]
        cfgmod = M["config"]
        old_per_pkg, old_cfg_pkg = per.__package__, cfgmod.__package__
        old_cache = dict(cfgmod._CPP_CFG_CACHE)
        root_name = "_weave_cpp_bm_root"
        mega_name = f"{root_name}.mega"
        root_mod = types.ModuleType(root_name)
        root_mod._C = fake_c
        mega_mod = types.ModuleType(mega_name)
        mega_mod.config = cfgmod
        try:
            sys.modules[root_name] = root_mod
            sys.modules[mega_name] = mega_mod
            sys.modules[f"{mega_name}.config"] = cfgmod
            sys.modules[f"{mega_name}.precision"] = M["precision"]
            per.__package__ = mega_name
            cfgmod.__package__ = mega_name
            cfgmod._CPP_CFG_CACHE.clear()
            got = per._cpp_default_block_m("fp8xfp4", "v2", 256, 8, 4, 4096, 4096)
            self.assertEqual(got, 128)
            self.assertEqual(seen_cfgs, [(4, 256, 4096, 1024, 8, "fp8xfp4")])
        finally:
            per.__package__ = old_per_pkg
            cfgmod.__package__ = old_cfg_pkg
            for k in (root_name, mega_name, f"{mega_name}.config", f"{mega_name}.precision"):
                sys.modules.pop(k, None)
            cfgmod._CPP_CFG_CACHE.clear()
            cfgmod._CPP_CFG_CACHE.update(old_cache)

        with tempfile.TemporaryDirectory() as tmp:
            s = make_selector(write_profile(tmp, make_profile()), lag=1)
            buf = FakeBuffer(uniform_topk(512), E, 4, 0)
            glob = global_routing_vec(feat, [buf] * 4, [512] * 4)
            steps = []
            L = M["periodic"].CONSUME_LAG
            with install(all_reduce=lambda v, op=None, group=None: fill_group_sum(v, glob, 4, E + 2 * 4)):
                for _ in range(N + L + 3):
                    sel = s.select(buf, 512, MMA, site=0, num_global_tokens=2048, defer_sample=True)
                    s.record_sample(buf, 512, site=0)
                    steps.append(sel.sample_step)
            self.assertIsNone(steps[0])
            # The first sample is consumed at once (nothing is queued yet); later ones wait
            # CONSUME_LAG steps so the blocking host read leaves GPU work in flight.
            self.assertEqual(steps[1:N + L], [0] * (N + L - 1))
            self.assertEqual(steps[N + L:N + L + 3], [N] * 3)

    def test_commit12_extract_v0_parity_and_abba_untrimmed_contract(self):
        """Commit 12 invariants: routing-extract kernel stays on the 30-register V0
        parity path (cudaMemsetAsync + atomicAdd, no gridDim.x==1 register bump)
        and ABBA runner retains untrimmed diagnostic means."""
        hpp = (REPO / "csrc" / "nv" / "apis" / "routing_features.hpp").read_text(encoding="utf-8")
        cuh = (REPO / "weave_moe" / "include" / "nv" / "deep_gemm" / "impls" / "weave_routing_features.cuh").read_text(encoding="utf-8")
        self.assertIn("weave_extract_routing_vec_i64", hpp)
        self.assertIn("weave_extract_routing_vec_i32", hpp)
        self.assertIn("cudaMemsetAsync", hpp)
        self.assertNotIn("if (gridDim.x == 1)", cuh)
        rc_path = REPO / "tests" / "gpu" / "runner_common.py"
        if rc_path.is_file():  # Private-CD GPU runner (intentionally excluded from public Weave)
            rc_src = rc_path.read_text(encoding="utf-8")
            self.assertIn('"untrimmed_v0_mean_us": untrimmed_v0', rc_src)
            self.assertIn('"untrimmed_new_mean_us": untrimmed_new', rc_src)


if __name__ == "__main__":
    unittest.main()
