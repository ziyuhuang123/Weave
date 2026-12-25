"""CPU contracts for the SGLang host-path overhead reduction (source 203f08d).

Three per-layer host costs are removed from the steady state:

* the selector issued a ``cudaStreamIsCapturing`` driver query even when the
  caller already knew the answer -- ``is_capturing=`` forwards that fact through
  ``weave_mega_moe`` -> ``select_launch_config`` -> ``RuntimeSelector.select``
  and skips the redundant query without changing any decision;
* ``PeriodicEngine`` re-read the buffer's fixed shape/capacity attributes on
  every call -- they are resolved once per buffer and cached on ``_Buf``;
* ``Selection`` re-stringified the profile path on every step -- ``path_str``
  is computed once when the profile loads.

No CUDA, no torch, no ``_C``: the doubles in ``weave_test_doubles.py`` stand in
for tensors and ``torch.distributed``.  The entry-layer forwarding is pinned by
AST so the contract holds without importing the compiled extension.
"""
from __future__ import annotations

import ast
import inspect
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from weave_test_doubles import FakeBuffer, install, load_mega  # noqa: E402

M = load_mega()
cm, cfgmod, fp, per, sel = (M["costmodel"], M["config"], M["fingerprint"],
                            M["periodic"], M["selector"])

REPO = Path(__file__).resolve().parents[1]
E, K, H, I, SHARED, MMA = 8, 2, 64, 32, 0, "fp8xfp4"
B300 = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, 4)


def make_profile(hw=B300, ep=4):
    variants = [
        cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "64:16:128"},
                   64, t0_us=4.0, tau_us=10.0, gamma_us=0.05),
        cm.Variant("bm96", {"WEAVE_GEMM1_CONFIG": "96:16", "WEAVE_GEMM2_CONFIG": "96:8"},
                   96, t0_us=4.0, tau_us=12.0, gamma_us=0.05),
    ]
    return cm.OpProfile(
        hw.hw_id,
        {"E": E, "K": K, "H": H, "I": I, "shared": SHARED, "mma_type": MMA, "ep": ep},
        {}, variants)


def write_profile(tmpdir, profile):
    path = Path(tmpdir) / "op.json"
    cm.save_json(profile.to_dict(), path)
    return path


def make_selector(profile_path):
    env = cfgmod.capture_startup_env({})
    env = cfgmod.StartupEnv(
        manual_keys=env.manual_keys, manual_config=env.manual_config,
        costmodel_enabled=True, costmodel_file=str(profile_path),
        costmodel_dir=None, costmodel_lag=1, costmodel_sync=False)
    return sel.RuntimeSelector(startup_env=env, hw_querier=lambda ep, device=None: B300)


def uniform_topk(tokens, e=E, k=K):
    return [[(t * k + j) % e for j in range(k)] for t in range(tokens)]


def make_loaded(profile, path=Path("op.json")):
    """Mirror RuntimeSelector._load_profile's construction without any I/O."""
    bms = tuple(profile.block_ms())
    ctab = cm.pack_coeff_table(profile, bms)
    cfgs = {v.name: cfgmod.WeaveConfig.from_env({**profile.base_env, **v.env})
            for v in profile.variants}
    return sel._LoadedProfile(
        profile=profile, path=path, bms=bms, variant_configs=cfgs, digest="test",
        coeff_table=ctab, variant_list=tuple(cfgs[n] for n in ctab.names),
        path_str=str(path))


class CountingBuffer(FakeBuffer):
    """FakeBuffer whose fixed-attribute reads are counted (shape is allocation-fixed)."""

    def __init__(self, *a, **kw):
        self.reads = {"num_experts": 0, "num_topk": 0, "num_max_tokens_per_rank": 0}
        self._cap = 0
        super().__init__(*a, **kw)

    @property
    def num_experts(self):
        self.reads["num_experts"] += 1
        return self._e

    @num_experts.setter
    def num_experts(self, v):
        self._e = int(v)

    @property
    def num_topk(self):
        self.reads["num_topk"] += 1
        return self._k

    @num_topk.setter
    def num_topk(self, v):
        self._k = int(v)

    @property
    def num_max_tokens_per_rank(self):
        self.reads["num_max_tokens_per_rank"] += 1
        return self._cap


class CaptureHintContracts(unittest.TestCase):
    def test_eager_hint_skips_the_driver_query_and_keeps_the_decision(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            with install(all_reduce=lambda v, op=None, group=None: None):
                s.select(buf, 64, MMA, site=3)
                ref = s.select(buf, 64, MMA, site=3)
            self.assertEqual(ref.source, "costmodel")
            queries = []
            real = sel._is_stream_capturing
            sel._is_stream_capturing = lambda b: queries.append(1) or False
            try:
                with install(all_reduce=lambda v, op=None, group=None: None):
                    hinted = s.select(buf, 64, MMA, site=3, is_capturing=False)
                    self.assertEqual(queries, [])
                    unhinted = s.select(buf, 64, MMA, site=3)
                    self.assertEqual(len(queries), 1)
            finally:
                sel._is_stream_capturing = real
            self.assertEqual((hinted.source, hinted.config), (ref.source, ref.config))
            self.assertEqual((unhinted.source, unhinted.config), (ref.source, ref.config))

    def test_capture_hint_true_uses_pinned_config_without_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            with install(all_reduce=lambda v, op=None, group=None: None):
                s.select(buf, 64, MMA, site=3, num_global_tokens=64)
                pinned = s.select(buf, 64, MMA, site=3, num_global_tokens=64)
            queries = []
            real = sel._is_stream_capturing
            sel._is_stream_capturing = lambda b: queries.append(1) or True
            try:
                during = s.select(buf, 64, MMA, site=3, num_global_tokens=64, is_capturing=True)
                self.assertEqual(queries, [])
                self.assertEqual((during.source, during.config), ("graph_pinned", pinned.config))
                # The hint must not bypass the unwarmed-multirank safety check.
                fresh = make_selector(path)
                cold = FakeBuffer(uniform_topk(64), E, 4, 0)
                with self.assertRaises(RuntimeError) as ctx:
                    fresh.select(cold, 64, MMA, site=0, is_capturing=True)
                self.assertIn("warmup", str(ctx.exception).lower())
                self.assertEqual(queries, [])
            finally:
                sel._is_stream_capturing = real

    def test_explicit_config_hint_controls_the_side_stream_wait(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            explicit = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "32:16:128"})
            queries, waits = [], []
            real = sel._is_stream_capturing
            sel._is_stream_capturing = lambda b: queries.append(1) or False
            try:
                with mock.patch.object(s._periodic, "wait_if_side_inflight",
                                       side_effect=lambda b: waits.append(1)):
                    # R8: an explicit config that was never pre-validated is refused
                    # during CUDA graph capture instead of being accepted unchecked.
                    with self.assertRaises(RuntimeError) as ctx:
                        s.select(buf, 64, MMA, config=explicit, is_capturing=True)
                    self.assertIn("pre-validated", str(ctx.exception))
                    self.assertEqual(waits, [])
                    # Eager explicit selection still waits for the side stream and
                    # records the pre-validated pinned tuple for later capture.
                    with install(all_gather_object=lambda out, val, group=None:
                                 out.__setitem__(slice(None), [val] * len(out))):
                        got = s.select(buf, 64, MMA, config=explicit,
                                       num_global_tokens=64, is_capturing=False)
                        self.assertEqual((got.source, got.config), ("explicit", explicit))
                        self.assertEqual(len(waits), 1)
                        got = s.select(buf, 64, MMA, config=explicit,
                                       num_global_tokens=64, is_capturing=True)
                        self.assertEqual((got.source, got.config), ("graph_pinned", explicit))
                        self.assertEqual(len(waits), 1)
                self.assertEqual(queries, [])
            finally:
                sel._is_stream_capturing = real

    def test_select_launch_config_forwards_the_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            with install(all_reduce=lambda v, op=None, group=None: None):
                s.select(buf, 64, MMA, site=3)
            queries = []
            real = sel._is_stream_capturing
            sel._is_stream_capturing = lambda b: queries.append(1) or False
            try:
                with mock.patch.object(sel, "get_runtime_selector", lambda: s):
                    with install(all_reduce=lambda v, op=None, group=None: None):
                        got = sel.select_launch_config(buf, 64, MMA, site=3, is_capturing=False)
                self.assertEqual(queries, [])
                self.assertEqual(got.source, "costmodel")
            finally:
                sel._is_stream_capturing = real

    def test_path_str_is_precomputed_at_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_profile(tmp, make_profile())
            s = make_selector(path)
            buf = FakeBuffer(uniform_topk(64), E, 4, 0)
            with install(all_reduce=lambda v, op=None, group=None: None):
                got = s.select(buf, 64, MMA, site=3)
            loaded = next(v for v in s._profiles.values() if v is not None)
            self.assertEqual(loaded.path_str, str(loaded.path))
            self.assertEqual(got.profile_path, loaded.path_str)
            src = inspect.getsource(sel.RuntimeSelector.select)
            self.assertIn("loaded.path_str", src)
            self.assertNotIn("str(loaded.path)", src)


class PeriodicShapeCacheContracts(unittest.TestCase):
    def test_shape_and_capacity_are_resolved_once_per_buffer(self):
        loaded = make_loaded(make_profile())
        engine = per.PeriodicEngine()
        buf = CountingBuffer(uniform_topk(8), E, 4, 0)
        results = []
        for _ in range(10):
            # num_global_tokens=64 <= DECODE_GLOBAL_TOKENS: the decode path reads
            # no routing features, so the only attribute reads are the resolved
            # shape/capacity block at the top of select().
            results.append(engine.select(buf, 0, 8, 64, loaded, lag=1))
        self.assertEqual(buf.reads, {"num_experts": 1, "num_topk": 1,
                                     "num_max_tokens_per_rank": 1})
        self.assertTrue(all(r[1] == "decode_fixed" for r in results))
        b = engine._buf(buf)
        self.assertEqual((b.experts, b.topk, b.cap), (E, K, 0))
        self.assertLessEqual(64, per.DECODE_GLOBAL_TOKENS)
        self.assertEqual(len({r[0] for r in results}), 1)


class EntryForwardingContracts(unittest.TestCase):
    """AST pins: both entry layers accept ``is_capturing`` and forward it verbatim."""

    def _entry_fn(self, relpath):
        tree = ast.parse((REPO / relpath).read_text(encoding="utf-8"))
        fns = [n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef) and n.name == "weave_mega_moe"]
        self.assertEqual(len(fns), 1, relpath)
        return fns[0]

    def test_ops_wrapper_accepts_and_forwards_the_hint(self):
        fn = self._entry_fn("weave_moe/ops.py")
        self.assertIn("is_capturing", [a.arg for a in fn.args.args + fn.args.kwonlyargs])
        fwd = [c for c in ast.walk(fn) if isinstance(c, ast.Call)
               and any(k.arg == "is_capturing" and isinstance(k.value, ast.Name)
                       and k.value.id == "is_capturing" for k in c.keywords)]
        self.assertEqual(len(fwd), 1)

    def test_mega_entry_forwards_the_hint_at_every_select_call_site(self):
        # The unified mega entry lives in the NV backend and re-exports through mega/__init__.
        fn = self._entry_fn("weave_moe/backends/nv/__init__.py")
        self.assertIn("is_capturing", [a.arg for a in fn.args.args + fn.args.kwonlyargs])
        sites = [c for c in ast.walk(fn) if isinstance(c, ast.Call)
                 and isinstance(c.func, ast.Attribute)
                 and c.func.attr == "select_launch_config"]
        self.assertGreaterEqual(len(sites), 2)
        for c in sites:
            self.assertTrue(
                any(k.arg == "is_capturing" and isinstance(k.value, ast.Name)
                    and k.value.id in ("is_capturing", "capturing") for k in c.keywords),
                "select_launch_config call site drops the is_capturing hint")


if __name__ == "__main__":
    unittest.main()
