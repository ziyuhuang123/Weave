"""The imported upstream v2 snapshot must stay self-contained and attributed.

GOAL_ABSORB (fp4xfp4): the v2 base is `sgl-project/DeepGEMM` branch `dev`
(commit 6b10678), whose unified kernel handles nvfp4xnvfp4.  Official DeepGEMM
09e7d8e has no NVFP4 MegaMoE, so it cannot be the fp4xfp4 base.
"""
import re
import pathlib
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
INCLUDE = REPO / "weave_moe" / "include"
V2 = INCLUDE / "deep_gemm" / "v2"
V2_INF = INCLUDE / "deep_gemm" / "v2_inference"
INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.M)


class UpstreamV2Snapshot(unittest.TestCase):
    def test_snapshot_exists_and_is_attributed(self):
        files = sorted(V2.rglob("*.cuh"))
        self.assertTrue(files, "v2 snapshot is missing; run tools/import_upstream_v2.py")
        for p in files:
            head = p.read_text(encoding="utf-8")[:1200]
            self.assertIn("Verbatim upstream snapshot", head, str(p))
            self.assertIn("MIT", head, str(p))
            self.assertIn("6b10678", head, str(p))
            self.assertIn("sgl-project/DeepGEMM dev", head, str(p))

    def test_no_dangling_or_unrewritten_includes(self):
        for p in sorted(V2.rglob("*.cuh")):
            for m in INCLUDE_RE.finditer(p.read_text(encoding="utf-8")):
                h = m.group(1)
                if h.startswith("deep_gemm/v2/"):
                    self.assertTrue((INCLUDE / h).is_file(), f"{p.name}: dangling {h}")
                else:
                    # every deep_gemm include must point into the snapshot, never at
                    # weave's modified headers
                    self.assertFalse(h.startswith("deep_gemm/"), f"{p.name}: unrewritten {h}")

    def test_external_dependencies_are_already_shipped(self):
        # `cuda.h` is the driver API header (dev's MegaMoE buffer queries VMM granularity);
        # it ships with the CUDA toolkit, like the runtime headers below.
        allowed = {"cstddef", "cstdint", "cuda", "cuda.h", "cuda_bf16.h", "cuda_fp8.h",
                   "cute", "cutlass", "utility"}
        for p in sorted(V2.rglob("*.cuh")):
            for m in INCLUDE_RE.finditer(p.read_text(encoding="utf-8")):
                h = m.group(1)
                if not h.startswith("deep_gemm/"):
                    self.assertIn(h.split("/")[0], allowed, f"{p.name}: new external dep {h}")

    def test_cutlass_is_available_somewhere(self):
        # the wheel bundles cutlass/cute under weave_moe/include; a source checkout gets
        # them from the cutlass submodule, which may be uninitialized
        for root in ("cutlass", "cute"):
            if (INCLUDE / root).is_dir() or (
                    REPO / "third-party" / "cutlass" / "include" / root).is_dir():
                return
        self.skipTest("cutlass submodule not initialized and no wheel include/ in this checkout")

    def test_nvfp4_mode_is_present(self):
        kernel = V2 / "impls" / "sm100_fp8_fp4_mega_moe_inference.cuh"
        self.assertTrue(kernel.is_file())
        self.assertIn("nvfp4", kernel.read_text(encoding="utf-8").lower())

    def test_fp8_inference_09e7d8e_snapshot(self):
        files = sorted(V2_INF.rglob("*.cuh"))
        self.assertTrue(files, "v2_inference snapshot is missing; run tools/import_upstream_v2.py --profile fp8")
        allowed = {"algorithm", "cstddef", "cstdint", "cuda", "cuda.h", "cuda_bf16.h", "cuda_fp8.h",
                   "cute", "cutlass", "limits", "utility"}
        for p in files:
            text = p.read_text(encoding="utf-8")
            head = text[:1200]
            self.assertIn("MIT", head, str(p))
            self.assertIn("09e7d8e", head, str(p))
            for m in INCLUDE_RE.finditer(text):
                h = m.group(1)
                if h.startswith("deep_gemm/v2_inference/"):
                    self.assertTrue((INCLUDE / h).is_file(), f"{p.name}: dangling {h}")
                else:
                    self.assertFalse(h.startswith("deep_gemm/"), f"{p.name}: unrewritten {h}")
                    self.assertIn(h.split("/")[0], allowed, f"{p.name}: unexpected external dep {h}")
        kernel = V2_INF / "impls" / "sm100_fp8_fp4_mega_moe_inference.cuh"
        self.assertTrue(kernel.is_file())
        body = kernel.read_text(encoding="utf-8")
        for marker in ("partial_act_maps", "combine_ready_count", "kNumPullTokens", "get_expert_block_m"):
            self.assertIn(marker, body)

    def test_fp8_v2_verified_opt_extensions(self):
        kernel = (V2_INF / "impls" / "sm100_fp8_fp4_mega_moe_inference.cuh").read_text(encoding="utf-8")
        layout = (V2_INF / "layout" / "mega_moe_inference.cuh").read_text(encoding="utf-8")
        host = (REPO / "csrc" / "apis" / "mega_moe_v2.cpp").read_text(encoding="utf-8")
        for marker in ("kRegPullBytes", "kDispatchActiveSMs", "STORE_BLOCK_M_L2", "kMaxCtaRegisters"):
            self.assertIn(marker, kernel)
        self.assertIn("16, 32, 64, 80, 96, 128, 160, 192, 240", layout)
        for knob in ("WEAVE_REG_PULL_BYTES", "WEAVE_DISPATCH_ACTIVE_SMS", "WEAVE_DISPATCH_WARPS",
                     "WEAVE_GEMM1_CONFIG", "WEAVE_GEMM2_CONFIG"):
            self.assertIn(knob, host)

    def test_fp8_v2_host_wiring_and_bf16_isolation(self):
        setup_py = (REPO / "setup.py").read_text(encoding="utf-8")
        self.assertIn("csrc/apis/mega_moe_v2.cpp", setup_py)
        api_hpp = (REPO / "csrc" / "apis" / "mega_moe.hpp").read_text(encoding="utf-8")
        self.assertIn('#include "mega_moe_v2.hpp"', api_hpp)
        self.assertIn("mega_v2::is_v2_kernel_base", api_hpp)
        # bf16_mega_moe must stay on v1 (upstream-sync 7ed0707)
        bf16_body = api_hpp.split("static void bf16_mega_moe(")[1].split("static void register_apis(")[0]
        self.assertNotIn("mega_v2::", bf16_body)
        # mega_moe_v2.hpp must not pull in v2_inference device headers into weave's main TU
        v2_hpp = (REPO / "csrc" / "apis" / "mega_moe_v2.hpp").read_text(encoding="utf-8")
        for m in INCLUDE_RE.finditer(v2_hpp):
            self.assertNotIn("v2_inference/", m.group(1))
            self.assertFalse(m.group(1).startswith("deep_gemm/"))

    def test_kernel_base_env_and_buffer_propagation(self):
        import os
        import sys
        import types
        from unittest.mock import Mock, patch

        sys.path.insert(0, str(REPO / "tests"))
        from weave_test_doubles import load_mega

        mods = load_mega()
        cfg = mods["config"]
        self.assertIn("WEAVE_KERNEL_BASE", cfg.NON_TUNING_ENV)
        self.assertEqual(cfg.manual_env_keys({"WEAVE_KERNEL_BASE": "v1"}), [])
        self.assertEqual(cfg.manual_env_keys({"WEAVE_KERNEL_BASE": "v2"}), [])

        # Validate SymmBuffer kernel_base normalization, layout fingerprint, and launch propagation.
        import importlib
        import weave_moe.mega as mega

        class _FakeTensor:
            is_cuda = False
            def __init__(self, shape=(16, 512), nbytes=4096):
                self.shape = tuple(shape)
                self._nbytes = nbytes
            def dim(self): return len(self.shape)
            def size(self, d): return self.shape[d]
            def zero_(self): return self
            def data_ptr(self): return 0x1000
            @property
            def nbytes(self): return self._nbytes

        class _FakeCppCfg:
            def __init__(self, mapping=None):
                self.mapping = dict(mapping or {})
            @classmethod
            def startup_env(cls):
                return cls({"__startup__": "1"})

        def _slicer(_raw):
            return (
                _FakeTensor((16, 512)), _FakeTensor((16, 4)),
                _FakeTensor((16, 2)), _FakeTensor((16, 2)),
                _FakeTensor((16, 512)), _FakeTensor(),
                _FakeTensor(), _FakeTensor(),
                _FakeTensor((3840, 512)), _FakeTensor((3840, 4)),
                _FakeTensor((3840, 256)), _FakeTensor((3840, 2)),
            )

        fake_C = types.SimpleNamespace(
            WeaveLaunchConfig=_FakeCppCfg,
            get_token_alignment_for_mega_moe=Mock(return_value=1920),
            get_symm_buffer_size_for_mega_moe=Mock(return_value=(4096, _slicer)),
            fp8_fp4_mega_moe=Mock(),
        )
        fake_torch = types.SimpleNamespace(
            int8="int8",
            empty=lambda nbytes, dtype=None, device=None: _FakeTensor((nbytes,), nbytes),
            cuda=types.SimpleNamespace(synchronize=lambda: None),
        )
        group = types.SimpleNamespace(size=lambda: 1, rank=lambda: 0, barrier=lambda: None)

        with patch.object(mega, "_C", fake_C), \
             patch.object(mega, "torch", fake_torch), \
             patch.object(mega._precision, "current_gpu_arch", lambda *_a, **_kw: None), \
             patch("weave_moe._C", fake_C), \
             patch.dict(os.environ, {}, clear=False):
            os.environ.pop("WEAVE_KERNEL_BASE", None)
            mega.config._CPP_CFG_CACHE.clear() if hasattr(mega, "config") else None
            cfg_mod = importlib.import_module("weave_moe.mega.config")
            cfg_mod._CPP_CFG_CACHE.clear()

            # Default env -> v2
            buf_v2 = mega.SymmBuffer(group, 4, 1920, 2, 512, 256, mma_type="fp8xfp4")
            self.assertEqual(buf_v2.kernel_base, "v2")

            # fp8xfp4 v1 was pruned: the request must fail closed with a message
            # that names the knob and the surviving bases, not reach _C.
            for spelling in ("v1", "1", "legacy"):
                with self.assertRaises(ValueError) as ctx:
                    mega.SymmBuffer(group, 4, 1920, 2, 512, 256, mma_type="fp8xfp4",
                                    config={"WEAVE_KERNEL_BASE": spelling})
                msg = str(ctx.exception)
                self.assertIn("WEAVE_KERNEL_BASE=v1", msg)
                self.assertIn("fp8xfp4", msg)
                self.assertIn("v2", msg)

            # Passing WeaveConfig without WEAVE_KERNEL_BASE preserves buffer's kernel_base
            mega.fp8_fp4_mega_moe(_FakeTensor((16, 512)), (None, None), (None, None), buf_v2,
                                  config=mega.COMPILED_DEFAULT_CONFIG)
            self.assertEqual(
                fake_C.fp8_fp4_mega_moe.call_args.kwargs["config"].mapping.get("WEAVE_KERNEL_BASE"),
                "v2",
            )

            # Invalid WEAVE_KERNEL_BASE is rejected cleanly
            with self.assertRaises(ValueError):
                mega.SymmBuffer(group, 4, 1920, 2, 512, 256, mma_type="fp8xfp4",
                                config={"WEAVE_KERNEL_BASE": "v99"})

            cfg_mod._CPP_CFG_CACHE.clear()


class UpstreamV2HostSnapshot(unittest.TestCase):
    """Snapshot contract A1: the host closure must be the same upstream commit as the device one."""

    HOST = REPO / "csrc" / "v2"
    SHIMS = {"runtime/runtime.hpp", "runtime/jit.hpp", "utils/exception.hpp", "utils/compatibility.hpp"}
    # hand-written weave-side adaptations, attributed but not byte-identical upstream
    GLUE = {"runtime/driver_compat.hpp", "apis/pybind_glue.hpp"}
    WEAVE_ONLY = {"register.hpp", "apis/weave_v2_knobs.hpp"}

    def _verbatim_files(self):
        for p in sorted(self.HOST.rglob("*.hpp")):
            rel = p.relative_to(self.HOST).as_posix()
            if rel not in self.SHIMS | self.GLUE | self.WEAVE_ONLY:
                yield rel, p

    def test_glue_is_attributed_too(self):
        for rel in sorted(self.GLUE):
            head = (self.HOST / rel).read_text(encoding="utf-8")[:1600]
            self.assertIn("MIT", head, rel)
            self.assertIn("upstream", head.lower(), rel)

    def test_host_snapshot_exists_and_is_attributed(self):
        files = list(self._verbatim_files())
        self.assertTrue(files, "v2 host snapshot is missing; run tools/import_upstream_v2_host.py")
        for rel, p in files:
            head = p.read_text(encoding="utf-8")[:1600]
            self.assertIn("Verbatim upstream", head, rel)
            self.assertIn("MIT", head, rel)
            self.assertIn("6b10678", head, rel)

    def test_device_includes_all_point_into_the_snapshot(self):
        for rel, p in self._verbatim_files():
            for m in INCLUDE_RE.finditer(p.read_text(encoding="utf-8")):
                h = m.group(1)
                if h.startswith("deep_gemm/"):
                    self.assertTrue(h.startswith("deep_gemm/v2/"), f"{rel}: unrewritten {h}")
                    self.assertTrue((INCLUDE / h).is_file(), f"{rel}: dangling {h}")

    def test_namespace_is_isolated_from_weave(self):
        # weave's forked headers define the same deep_gemm symbols with different bodies,
        # so every v2 host declaration must live in deep_gemm::v2
        decl = re.compile(r"^namespace deep_gemm(?:::\w+)*", re.M)
        for rel, p in self._verbatim_files():
            for m in decl.finditer(p.read_text(encoding="utf-8")):
                self.assertTrue(m.group(0).startswith("namespace deep_gemm::v2"),
                                f"{rel}: unisolated `{m.group(0)}`")

    def test_jit_source_keeps_the_device_namespace_and_a_v2_kernel_name(self):
        impl = (self.HOST / "jit_kernels" / "impls" / "sm100_fp8_fp4_mega_moe_inference.hpp").read_text(encoding="utf-8")
        # the generated device TU really is in `deep_gemm`, so this must NOT be rewritten
        self.assertIn("using namespace deep_gemm;", impl)
        self.assertNotIn("using namespace deep_gemm::v2;", impl)
        self.assertIn('jit->compile("sm100_fp8_fp4_mega_moe_v2"', impl)

    def test_generic_infrastructure_is_shared_not_duplicated(self):
        # a second JIT/runtime singleton would split the cache and ignore set_num_sms
        for rel in sorted(self.SHIMS):
            text = (self.HOST / rel).read_text(encoding="utf-8")
            self.assertIn(f'#include "../../{rel}"', text, rel)

    def test_v2_translation_unit_is_built_and_registered(self):
        setup_py = (REPO / "setup.py").read_text(encoding="utf-8")
        self.assertIn("csrc/apis/mega_moe_v2.cpp", setup_py)
        self.assertIn("csrc/v2/python_api_v2.cpp", setup_py)
        api = (REPO / "csrc" / "python_api.cpp").read_text(encoding="utf-8")
        self.assertIn('#include "v2/register.hpp"', api)
        self.assertIn("deep_gemm::v2::register_apis(m);", api)
        # the declaration-only header must not drag v2 device headers into weave's TU
        reg = (self.HOST / "register.hpp").read_text(encoding="utf-8")
        self.assertNotIn("mega_moe.hpp", reg)


class UnifiedV2EntryTests(unittest.TestCase):
    """Chunk 6 (fp8xfp4 v2_inference) + Chunk 7 (fp4xfp4 SymmBufferV2) share one entry."""

    def test_public_exports_present(self):
        import weave_moe

        for sym in (
            "SymmBufferV2",
            "fp8_fp4_mega_moe_v2",
            "nvfp4_mega_moe_v2",
            "get_block_m_for_mega_moe_v2",
            "transform_weights_for_mega_moe_v2",
            "transform_scales_for_mega_moe_v2",
            "weave_kernel_base",
            "weave_use_v2",
        ):
            self.assertTrue(hasattr(weave_moe, sym), f"missing export {sym}")
            self.assertIn(sym, weave_moe.__all__)

    def test_unified_sm100_buffer_factory_and_dispatch(self):
        import os
        import types
        from unittest.mock import Mock, patch
        import weave_moe
        import weave_moe.mega as mega
        import weave_moe.mega.v2 as mega_v2

        events = []

        class _FakeTensor:
            is_cuda = False

            def __init__(self, shape=(16, 512), nbytes=4096):
                self.shape = tuple(shape)
                self._nbytes = nbytes

            def dim(self): return len(self.shape)
            def size(self, d): return self.shape[d]
            def zero_(self):
                events.append("zero")
                return self
            def data_ptr(self): return 0x2000
            @property
            def nbytes(self): return self._nbytes

        def _slicer12(_raw):
            return (
                _FakeTensor((16, 512)), _FakeTensor((16, 4)),
                _FakeTensor((16, 2)), _FakeTensor((16, 2)),
                _FakeTensor((16, 512)), _FakeTensor(),
                _FakeTensor(), _FakeTensor(),
                _FakeTensor((3840, 512)), _FakeTensor((3840, 4)),
                _FakeTensor((3840, 256)), _FakeTensor((3840, 2)),
            )

        def _slicer13(_raw, *_args):
            return _slicer12(_raw) + (_FakeTensor((16,)),)

        fake_v2_c = types.SimpleNamespace(
            get_token_alignment_for_mega_moe=Mock(return_value=1920),
            get_symm_buffer_size_for_mega_moe=Mock(return_value=8192),
            slice_symm_buffer_for_mega_moe=Mock(side_effect=_slicer13),
            fp8_fp4_mega_moe=Mock(),
        )
        fake_C = types.SimpleNamespace(
            v2=fake_v2_c,
            get_num_sms=Mock(return_value=148),
            get_token_alignment_for_mega_moe=Mock(return_value=1920),
            get_symm_buffer_size_for_mega_moe=Mock(return_value=(4096, _slicer12)),
            fp8_fp4_mega_moe=Mock(),
            fp4_fp4_mega_moe=Mock(),
            bf16_mega_moe=Mock(),
        )
        fake_torch = types.SimpleNamespace(
            int8="int8",
            bfloat16="bfloat16",
            empty=lambda nbytes, dtype=None, device=None: _FakeTensor((nbytes,), nbytes),
            cuda=types.SimpleNamespace(synchronize=lambda: events.append("sync")),
        )
        group = types.SimpleNamespace(
            size=lambda: 1, rank=lambda: 0, barrier=lambda: events.append("barrier")
        )

        with patch.object(mega, "_C", fake_C), \
             patch.object(mega, "torch", fake_torch), \
             patch.object(mega_v2, "_C_V2", fake_v2_c), \
             patch.object(mega_v2, "torch", fake_torch), \
             patch.object(mega._precision, "current_gpu_arch", lambda *_a, **_kw: None), \
             patch("weave_moe._C", fake_C), \
             patch.dict(os.environ, {}, clear=False):
            os.environ.pop("WEAVE_KERNEL_BASE", None)

            # Default env: fp8xfp4 -> SymmBuffer(v2), fp4xfp4 -> SymmBuffer(v1), bf16 -> SymmBuffer(v1)
            b_fp8 = mega.create_sm100_symm_buffer(
                group, 4, 1920, 2, 512, 256, canonical_precision="fp8xfp4")
            self.assertIsInstance(b_fp8, mega.SymmBuffer)
            self.assertEqual(b_fp8.kernel_base, "v2")

            # v2 staging writes the per-token activation scales now, but v2 is not yet cleared
            # end-to-end on a real checkpoint: never the default, and a loud opt-in.
            b_fp4_default = mega.create_sm100_symm_buffer(
                group, 4, 1920, 2, 512, 256, canonical_precision="fp4xfp4")
            self.assertIsInstance(b_fp4_default, mega.SymmBuffer)
            self.assertEqual((b_fp4_default.mma_type, b_fp4_default.kernel_base), ("fp4xfp4", "v1"))

            events.clear()
            with self.assertWarnsRegex(RuntimeWarning, "experimental for fp4xfp4"):
                b_fp4 = mega.create_sm100_symm_buffer(
                    group, 4, 1920, 2, 512, 256, canonical_precision="fp4xfp4", kernel_base="v2")
            self.assertIsInstance(b_fp4, mega.SymmBufferV2)
            self.assertEqual(b_fp4.mma_type, "nvfp4xnvfp4")
            self.assertEqual(b_fp4.weave_precision, "fp4xfp4")
            self.assertEqual(b_fp4.kernel_base, "v2")
            # CORR-09.1 order preserved on SymmBufferV2
            self.assertEqual(events, ["zero", "sync", "barrier"])

            b_bf16 = mega.create_sm100_symm_buffer(
                group, 4, 1920, 2, 512, 256, canonical_precision="bf16")
            self.assertIsInstance(b_bf16, mega.SymmBuffer)
            self.assertEqual(b_bf16.kernel_base, "v1")

            # fp8xfp4 v1 was pruned; fp4xfp4 keeps its SymmBuffer(v1) fallback.
            with self.assertRaises(ValueError) as ctx:
                mega.create_sm100_symm_buffer(
                    group, 4, 1920, 2, 512, 256, canonical_precision="fp8xfp4", kernel_base="v1")
            self.assertIn("WEAVE_KERNEL_BASE=v1", str(ctx.exception))

            b_fp4_v1 = mega.create_sm100_symm_buffer(
                group, 4, 1920, 2, 512, 256, canonical_precision="fp4xfp4", kernel_base="legacy")
            self.assertIsInstance(b_fp4_v1, mega.SymmBuffer)
            self.assertEqual(b_fp4_v1.mma_type, "fp4xfp4")
            self.assertEqual(b_fp4_v1.kernel_base, "v1")

            # Explicit v2_sgl on fp8xfp4 -> SymmBufferV2(fp8xfp4)
            b_fp8_sgl = mega.create_sm100_symm_buffer(
                group, 4, 1920, 2, 512, 256, canonical_precision="fp8xfp4", kernel_base="v2_sgl")
            self.assertIsInstance(b_fp8_sgl, mega.SymmBufferV2)
            self.assertEqual(b_fp8_sgl.mma_type, "fp8xfp4")

            # weave_mega_moe fast-path for BaseSymmBuffer(SymmBufferV2): skips selector, maps a2_scales
            wrapped_fp4 = weave_moe.BaseSymmBuffer(b_fp4, "sm100", "fp4xfp4")
            self.assertEqual(wrapped_fp4.kernel_base, "v2")
            y = _FakeTensor((16, 512))
            w_pair = (_FakeTensor((4, 512, 256)), _FakeTensor((4, 512, 8)))
            a2 = _FakeTensor((4,))
            with patch.object(mega._selector, "select_launch_config", side_effect=AssertionError("selector must be skipped")):
                mega.weave_mega_moe(y, w_pair, w_pair, wrapped_fp4, mma_type="nvfp4", a2_scales=a2)
                self.assertEqual(fake_v2_c.fp8_fp4_mega_moe.call_count, 1)
                args_passed = fake_v2_c.fp8_fp4_mega_moe.call_args.args
                # dev (6b10678) inserted recipe_a/recipe_b after recipe, shifting every
                # later positional slot by two.
                self.assertEqual(args_passed[11], (1, 1, 16))
                self.assertIsNone(args_passed[12])
                self.assertIsNone(args_passed[13])
                self.assertEqual(args_passed[14], "nvfp4xnvfp4")
                self.assertIs(args_passed[26], a2)

                # Reject precision conflict, x_bf16, and routed_scaling_factor != 1.0
                with self.assertRaises(ValueError):
                    mega.weave_mega_moe(y, w_pair, w_pair, wrapped_fp4, mma_type="fp8xfp4")
                with self.assertRaises(ValueError):
                    mega.weave_mega_moe(y, w_pair, w_pair, wrapped_fp4, x_bf16=_FakeTensor((16, 512)))
                with self.assertRaises(ValueError):
                    mega.weave_mega_moe(y, w_pair, w_pair, wrapped_fp4, routed_scaling_factor=2.0)

            # precompile_mega_moe_variants safely returns 0 on SymmBufferV2 (no launch under COMPILE_ONLY)
            self.assertEqual(mega.precompile_mega_moe_variants(wrapped_fp4, w_pair, w_pair), 0)

            # SymmBufferV2.destroy() clears all views cleanly
            b_fp4.destroy()
            for attr in ("buffer", "handle", "group", "x", "x_sf", "topk_idx", "x_scales", "l1_acts"):
                self.assertIsNone(getattr(b_fp4, attr))


if __name__ == "__main__":
    unittest.main()
