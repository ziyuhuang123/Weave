"""Public-entry dispatch fast-path invariants split from test_entry_overhead_contracts.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _entry_overhead_helpers import (  # noqa: E402
    E,
    H,
    I,
    K,
    WORLD,
    EntryOverheadBase,
    _nv,
    cfgmod,
    sel,
)

import torch  # noqa: E402

from weave_test_doubles import FakeGroup  # noqa: E402


class EntryOverheadDispatchTests(EntryOverheadBase, unittest.TestCase):
    def test_h2_sm90_public_fast_path_invariants(self):
        """H2 (Astra R21): exact-type pre-staged SM90 public fast path matches regular
        launch semantics, preserves authoritative capture checks, records snapshots only
        after launch success, and falls back whenever dispatch hooks are monkeypatched."""
        import types
        from weave_moe import ops

        inner = object.__new__(_nv.SM90SymmBuffer)
        inner.group = FakeGroup(WORLD, 0)
        inner.num_experts = E
        inner.num_max_tokens_per_rank = 128
        inner.num_topk = K
        inner.hidden = H
        inner.intermediate_hidden = I
        inner.num_shared_experts = 0
        inner.mma_type = "fp8xfp8"
        inner.buffer = torch.zeros(64, dtype=torch.int8)
        inner.handle = types.SimpleNamespace(buffer_ptrs=[11, 22, 33, 44])
        inner.topk_idx = torch.zeros((4, K), dtype=torch.int64)
        inner.last_selection = None
        inner._weave_arch_cache = (_nv._precision.current_gpu_arch, torch.device("cpu"), "sm90")
        inner._weave_mode_cache = {("fp8xfp8", None, "fp8xfp8", "sm90"): "fp8xfp8"}

        outer = ops.BaseSymmBuffer(inner, "sm90", "fp8xfp8")
        tw = ops.TransformedMoEWeights(
            backend_name="sm90", precision_mode="fp8xfp8",
            l1_weights=("w1", "sf1"), l2_weights=("w2", "sf2"),
        )
        y = torch.zeros((4, H), dtype=torch.float32)
        chosen = sel.Selection(config=cfgmod.COMPILED_DEFAULT_CONFIG, source="hwmodel", variant="h32x64")

        calls = []
        cap_args = []
        rec_calls = []
        fake_c = types.SimpleNamespace(
            fp8_mega_moe=lambda *a, **kw: calls.append((a, kw)),
        )
        fake_sel_eng = types.SimpleNamespace(
            _periodic=None,
            record_sample=lambda buf, nt, site=None: rec_calls.append((buf, nt, site)),
        )

        def _fake_select(*a, **kw):
            cap_args.append(kw.get("is_capturing"))
            return chosen

        with mock.patch.object(_nv, "_C", fake_c), \
             mock.patch.object(_nv, "to_cpp_config", return_value="CPP_CFG"), \
             mock.patch.object(_nv._selector, "select_launch_config", side_effect=_fake_select), \
             mock.patch.object(_nv._selector, "get_runtime_selector", return_value=fake_sel_eng), \
             mock.patch.object(_nv._selector, "_is_stream_capturing", return_value=False):
            out = ops.weave_mega_moe(
                y, tw, None, outer, "fp8xfp8",
                num_global_tokens=16, tokens_uniform=True,
                activation_clamp=10.0, fast_math=True, site=0, is_capturing=False,
            )
            self.assertIs(out, y)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1]["num_global_tokens"], 16)
            self.assertEqual(calls[0][1]["config"], "CPP_CFG")
            self.assertIs(outer.last_selection, chosen)
            self.assertIs(inner.last_selection, chosen)
            self.assertEqual(cap_args, [False])
            self.assertEqual(len(rec_calls), 1)

            # Authoritative capture: is_capturing=False must NEVER mask live capture=True.
            with mock.patch.object(_nv._selector, "_is_stream_capturing", return_value=True):
                ops.weave_mega_moe(
                    y, tw, None, outer, "fp8xfp8",
                    num_global_tokens=16, tokens_uniform=True, site=0, is_capturing=False,
                )
            self.assertEqual(cap_args[-1], True)
            self.assertEqual(len(rec_calls), 1)  # no record_sample while capturing

            # Failed C++ launch must NOT publish last_selection or record_sample.
            outer.last_selection = None
            inner.last_selection = None
            fake_c.fp8_mega_moe = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("launch fail"))
            with self.assertRaisesRegex(RuntimeError, "launch fail"):
                ops.weave_mega_moe(
                    y, tw, None, outer, "fp8xfp8",
                    num_global_tokens=16, tokens_uniform=True, site=0, is_capturing=False,
                )
            self.assertIsNone(outer.last_selection)
            self.assertIsNone(inner.last_selection)
            self.assertEqual(len(rec_calls), 1)

            # Monkeypatching _weave_dispatch must transparently bypass the fast path.
            disp_hits = []
            with mock.patch.object(_nv, "_weave_dispatch", side_effect=lambda *a, **kw: (disp_hits.append(a[0]), y)[1]):
                ops.weave_mega_moe(
                    y, tw, None, outer, "fp8xfp8",
                    num_global_tokens=16, tokens_uniform=True, site=0, is_capturing=False,
                )
            self.assertEqual(disp_hits, ["fp8xfp8"])

    def test_b1a_sm100_public_fast_path_invariants(self):
        """B1a (Astra R25): exact-type pre-staged SM100 fast path covers fp8xfp4/bf16/fp4xfp4,
        caches rank keyed by group identity, preserves authoritative capture & failed-launch
        isolation, preserves live NVFP4 validation, and falls back when hooks are patched."""
        import types
        from weave_moe import ops

        def _make_buf(mma, kb, canon):
            inner = object.__new__(_nv.SymmBuffer)
            inner.group = FakeGroup(WORLD, 0)
            inner.num_experts = E
            inner.num_max_tokens_per_rank = 128
            inner.num_topk = K
            inner.hidden = H
            inner.intermediate_hidden = I
            inner.num_shared_experts = 0
            inner.mma_type = mma
            inner.kernel_base = kb
            inner.activation = "swiglu"
            inner.num_ring_tokens = 256
            inner.num_sf_ring_tokens = 256
            inner.buffer = torch.zeros(64, dtype=torch.int8)
            inner.handle = types.SimpleNamespace(buffer_ptrs=[11, 22, 33, 44])
            inner.topk_idx = torch.zeros((4, K), dtype=torch.int64)
            inner.last_selection = None
            inner._weave_arch_cache = (_nv._precision.current_gpu_arch, torch.device("cpu"), "sm103")
            inner._weave_mode_cache = {(canon, None, canon, "sm103"): canon}
            return inner, ops.BaseSymmBuffer(inner, "sm100", canon, kernel_base=kb)

        y = torch.zeros((4, H), dtype=torch.bfloat16)
        chosen = sel.Selection(config=cfgmod.COMPILED_DEFAULT_CONFIG, source="hwmodel", variant="bm64")

        for canon, mma, kb, c_attr in (
            ("fp8xfp4", "fp8xfp4", "v2", "fp8_fp4_mega_moe"),
            ("bf16", "bf16xbf16", "v1", "bf16_mega_moe"),
        ):
            with self.subTest(mode=canon):
                inner, outer = _make_buf(mma, kb, canon)
                tw = ops.TransformedMoEWeights(
                    backend_name="sm100", precision_mode=canon,
                    l1_weights=("w1", "sf1") if canon == "fp8xfp4" else "w1",
                    l2_weights=("w2", "sf2") if canon == "fp8xfp4" else "w2",
                )
                calls, cap_args, rec_calls = [], [], []
                fake_c = types.SimpleNamespace(**{c_attr: lambda *a, **kw: calls.append((a, kw))})
                fake_sel_eng = types.SimpleNamespace(
                    _periodic=None,
                    record_sample=lambda buf, nt, site=None: rec_calls.append((buf, nt, site)),
                )
                with mock.patch.object(_nv, "_C", fake_c), \
                     mock.patch.object(_nv, "to_cpp_config", return_value="CPP_CFG"), \
                     mock.patch.object(_nv._selector, "select_launch_config",
                                       side_effect=lambda *a, **kw: (cap_args.append(kw.get("is_capturing")), chosen)[1]), \
                     mock.patch.object(_nv._selector, "get_runtime_selector", return_value=fake_sel_eng), \
                     mock.patch.object(_nv._selector, "_is_stream_capturing", return_value=False):
                    out = ops.weave_mega_moe(
                        y, tw, None, outer, canon,
                        num_global_tokens=16, tokens_uniform=True,
                        activation_clamp=10.0, fast_math=True, site=0, is_capturing=False,
                    )
                    self.assertIs(out, y)
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(calls[0][0][8], 0)  # preserves rank 0
                    self.assertEqual(calls[0][1]["config"], "CPP_CFG")
                    self.assertIs(outer.last_selection, chosen)
                    self.assertEqual(cap_args, [False])
                    self.assertEqual(len(rec_calls), 1)

                    # Replacing group invalidates cached rank.
                    inner.group = FakeGroup(WORLD, 2)
                    ops.weave_mega_moe(
                        y, tw, None, outer, canon,
                        num_global_tokens=16, tokens_uniform=True,
                        activation_clamp=10.0, fast_math=True, site=0, is_capturing=False,
                    )
                    self.assertEqual(calls[-1][0][8], 2)

                    # Authoritative capture: is_capturing=False must NEVER mask live capture.
                    with mock.patch.object(_nv._selector, "_is_stream_capturing", return_value=True):
                        ops.weave_mega_moe(
                            y, tw, None, outer, canon,
                            num_global_tokens=16, tokens_uniform=True, site=0, is_capturing=False,
                        )
                    self.assertEqual(cap_args[-1], True)
                    self.assertEqual(len(rec_calls), 2)

                    # Failed launch must not publish last_selection or record_sample.
                    outer.last_selection = None
                    inner.last_selection = None
                    setattr(fake_c, c_attr, lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
                    with self.assertRaisesRegex(RuntimeError, "boom"):
                        ops.weave_mega_moe(
                            y, tw, None, outer, canon,
                            num_global_tokens=16, tokens_uniform=True, site=0, is_capturing=False,
                        )
                    self.assertIsNone(outer.last_selection)
                    self.assertIsNone(inner.last_selection)

                    # Monkeypatching _weave_dispatch transparently bypasses fast path.
                    disp_hits = []
                    with mock.patch.object(_nv, "_weave_dispatch",
                                           side_effect=lambda *a, **kw: (disp_hits.append(a[0]), y)[1]):
                        ops.weave_mega_moe(
                            y, tw, None, outer, canon,
                            num_global_tokens=16, tokens_uniform=True, site=0, is_capturing=False,
                        )
                    self.assertEqual(disp_hits, [canon])

        # NVFP4 fast path keeps live _nvfp4_layout_key / _validate_nvfp4_weights checks intact.
        inner4, outer4 = _make_buf("fp4xfp4", "v1", "fp4xfp4")
        inner4._nvfp4_layout_key = (WORLD, E, 128, K, H, I, 0, "fp4xfp4", "swiglu", 148)
        tw4 = ops.TransformedMoEWeights(
            backend_name="sm100", precision_mode="fp4xfp4",
            l1_weights=("bad_w1", "bad_sf1"), l2_weights=("bad_w2", "bad_sf2"),
        )
        fake_c4 = types.SimpleNamespace(get_num_sms=lambda: 148)
        with mock.patch.object(_nv, "_C", fake_c4), \
             mock.patch.object(_nv._selector, "select_launch_config", return_value=chosen), \
             mock.patch.object(_nv._selector, "_is_stream_capturing", return_value=False):
            with self.assertRaises(TypeError):
                ops.weave_mega_moe(
                    y, tw4, None, outer4, "fp4xfp4",
                    num_global_tokens=16, tokens_uniform=True, site=0, is_capturing=False,
                )
            self.assertIsNone(outer4.last_selection)


if __name__ == "__main__":
    raise SystemExit(unittest.main())
