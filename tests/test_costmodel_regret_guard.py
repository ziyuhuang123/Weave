# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Regret guard: do not gamble on a within-fit-error gain over the host heuristic.

Covers `select_matrix`, compact `CoeffTable` (`select_table_rows` / `select_table_vec`),
`select_features` + `chosen_prediction`, and per-architecture `_host_default_block_m`.
"""
from __future__ import annotations

import sys
import types
import unittest
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from weave_test_doubles import load_mega  # noqa: E402

M = load_mega()
cm = M["costmodel"]
feat = M["features"]
per = M["periodic"]

E, K, W = 128, 8, 4


def _profile():
    # bm128 predicted ~3.7% cheaper than bm192; fit rms 2.04% / 2.72% (sum 4.76%).
    v128 = cm.Variant("bm128", {"WEAVE_GEMM1_CONFIG": "128:32"}, 128,
                      t0_us=127.3, fit={"rms_rel": 0.0204})
    v192 = cm.Variant("bm192", {"WEAVE_GEMM1_CONFIG": "192:32"}, 192,
                      t0_us=132.2, fit={"rms_rel": 0.0272})
    return cm.OpProfile("hw", {"E": E, "K": K, "H": 4096, "I": 1536, "shared": 0,
                               "mma_type": "fp4xfp4", "ep": W}, {}, [v128, v192])


def _uniform_vec_and_rows(nt_per_rank=512):
    bms = (128, 192)
    vec = [0] * (E + 2 * W)
    for e in range(E):
        vec[e] = nt_per_rank * K * W // E
    for j in range(W):
        vec[E + j] = nt_per_rank * K * (W - 1) // W
        vec[E + W + j] = nt_per_rank * K * (W - 1) // W
    return vec, feat.reduce_routing_vec(vec, E, W, bms), bms


class RegretGuardTest(unittest.TestCase):
    def test_within_fit_error_keeps_host_default_across_all_selectors(self):
        prof = _profile()
        vec, rows, bms = _uniform_vec_and_rows()
        table = cm.pack_coeff_table(prof, bms)

        # Without a reference the raw argmin picks bm128.
        _, name_raw, _ = cm.select_matrix(prof, rows, bms)
        self.assertEqual(name_raw, "bm128")

        # With host heuristic BLOCK_M=192: 3.7% < 4.76% summed fit rms -> keep bm192.
        _, name_guard, _ = cm.select_matrix(prof, rows, bms, default_block_m=192)
        self.assertEqual(name_guard, "bm192")

        idx_r, _, _ = cm.select_table_rows(table, rows, default_block_m=192)
        idx_v, _, _ = cm.select_table_vec(table, vec, E, W, default_block_m=192)
        self.assertEqual(table.names[idx_r], "bm192")
        self.assertEqual(table.names[idx_v], "bm192")

        feats = feat.rows_to_feature_dicts(rows, bms)
        env_f, preds_f = cm.select_features(prof, feats, default_block_m=192)
        self.assertEqual(env_f, {})
        self.assertEqual(preds_f[0].variant, "bm128")
        self.assertEqual(cm.chosen_prediction(preds_f).variant, "bm192")

    def test_gain_clearing_error_still_switches(self):
        prof = _profile()
        prof.variant("bm128").t0_us = 80.0
        vec, rows, bms = _uniform_vec_and_rows()
        table = cm.pack_coeff_table(prof, bms)

        _, name, _ = cm.select_matrix(prof, rows, bms, default_block_m=192)
        self.assertEqual(name, "bm128")
        idx_v, _, _ = cm.select_table_vec(table, vec, E, W, default_block_m=192)
        self.assertEqual(table.names[idx_v], "bm128")

        feats = feat.rows_to_feature_dicts(rows, bms)
        env_f, preds_f = cm.select_features(prof, feats, default_block_m=192)
        self.assertEqual(env_f["WEAVE_GEMM1_CONFIG"], "128:32")
        self.assertEqual(cm.chosen_prediction(preds_f).variant, "bm128")

    def test_no_fit_stats_fallback_margin(self):
        prof = _profile()
        prof.variant("bm128").fit = {}
        prof.variant("bm192").fit = {}
        _, rows, bms = _uniform_vec_and_rows()
        # 3.7% gain > 3% fallback margin -> switches even without fit stats.
        _, name, _ = cm.select_matrix(prof, rows, bms, default_block_m=192)
        self.assertEqual(name, "bm128")

    def test_host_default_guard_respects_platform_and_precision(self):
        # SM100 NVFP4 (default_idx == -1) returns exact host heuristic BLOCK_M + full rms guard (None).
        p_nvfp4 = _profile()
        loaded_nvfp4 = types.SimpleNamespace(
            profile=p_nvfp4, coeff_table=cm.pack_coeff_table(p_nvfp4, tuple(p_nvfp4.block_ms())))
        self.assertEqual(per._host_default_guard(loaded_nvfp4, 2048, 128, 8, 4), (192, None))
        self.assertEqual(per._host_default_guard(loaded_nvfp4, 64, 128, 8, 4), (16, None))

        # SM100 fp8xfp4 uses host heuristic BLOCK_M + 1% noise-floor min_gain.
        p_fp8 = cm.OpProfile(
            "sm103_nvidia_b300_148sm_ep4",
            {"E": 128, "K": 8, "H": 4096, "I": 1536, "shared": 0, "mma_type": "fp8xfp4", "ep": 4},
            {},
            [cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16:128"}, 64, t0_us=50.0)],
        )
        loaded_fp8 = types.SimpleNamespace(
            profile=p_fp8, coeff_table=cm.pack_coeff_table(p_fp8, tuple(p_fp8.block_ms())))
        self.assertEqual(per._host_default_guard(loaded_fp8, 64, 128, 8, 4), (16, per.NOISE_MARGIN))

        # Hopper / CDNA3 (explicit env == {} compiled-default variant, default_idx >= 0) -> (None, None).
        p_h20 = cm.OpProfile(
            "sm90_nvidia_h20_78sm_ep8",
            {"E": 256, "K": 8, "H": 2048, "I": 512, "shared": 0, "mma_type": "fp8xfp8", "ep": 8},
            {},
            [cm.Variant("h_split", {}, 64, t0_us=50.0),
             cm.Variant("h32", {"WEAVE_GEMM1_CONFIG": "32"}, 32, t0_us=45.0)],
        )
        loaded_h20 = types.SimpleNamespace(
            profile=p_h20, coeff_table=cm.pack_coeff_table(p_h20, tuple(p_h20.block_ms())))
        self.assertEqual(per._host_default_guard(loaded_h20, 2048, 256, 8, 8), (None, None))

    def test_python_block_m_copies_still_match_the_cpp_heuristic(self):
        # The v1 fp8xfp4 ladder and the NVFP4 bucket table are Python copies of host
        # heuristics. They are only allowed to exist while they agree with C++; this
        # pins that agreement so a host-side change cannot silently drift the guard.
        # Measured on a b300 extension: 138 comparisons (2 precisions x 9 shapes x 8
        # token counts, minus the ones where nt > cap), 0 mismatches.
        try:
            from weave_moe import _C
            from weave_moe.mega import periodic as real_per
            from weave_moe.mega.config import WeaveConfig, to_cpp_config
        except ImportError:
            self.skipTest("CUDA extension not built")
        if not hasattr(_C, "get_block_m_for_mega_moe"):
            self.skipTest("extension has no get_block_m_for_mega_moe")
        cfg = to_cpp_config(WeaveConfig.from_env({"WEAVE_KERNEL_BASE": "v1"}, allow_extra=True))
        cap = 2048
        shapes = [(128, 8, 4), (256, 8, 4), (256, 8, 8), (512, 10, 4), (128, 4, 8),
                  (256, 6, 4), (512, 10, 8), (64, 2, 1), (32, 2, 2)]
        checked = 0
        for mma in ("fp8xfp4", "fp4xfp4"):
            model = {"mma_type": mma, "kernel_base": "v1"}
            loaded = types.SimpleNamespace(
                coeff_table=types.SimpleNamespace(default_idx=-1),
                profile=types.SimpleNamespace(model=model))
            for E, K, W in shapes:
                for gt in (64, 128, 256, 512, 1024, 2048, 4096, 8192):
                    nt = gt // W
                    if nt > cap:
                        continue  # C++ asserts num_tokens <= num_max_tokens_per_rank
                    guard, _ = real_per._host_default_guard(loaded, gt, E, K, W, cap)
                    cpp = _C.get_block_m_for_mega_moe(W, E, cap, nt, K, mma, cfg)
                    self.assertEqual(guard, cpp, (mma, E, K, W, gt, guard, cpp))
                    checked += 1
        self.assertGreaterEqual(checked, 100)

    def test_v2_guard_queries_the_cpp_heuristic(self):
        # The v2 ladder differs from the v1 mirror, so the guard must ask C++ for the
        # base the profile was measured on. Measured on b300 (E=256 K=8 EP4 cap=2048,
        # 2048 global tokens): v1 -> BLOCK_M 80, v2 -> BLOCK_M 128.
        try:
            from weave_moe import _C
            # The stub package used by load_mega() has no _C, so the query can only
            # be exercised through the real package import.
            from weave_moe.mega import periodic as real_per
        except ImportError:
            self.skipTest("CUDA extension not built")
        if not hasattr(_C, "get_block_m_for_mega_moe"):
            self.skipTest("extension has no get_block_m_for_mega_moe")

        def loaded(base):
            prof = cm.OpProfile(
                "sm103_nvidia_b300_148sm_ep4",
                {"E": 256, "K": 8, "H": 2048, "I": 512, "shared": 0,
                 "mma_type": "fp8xfp4", "ep": 4, "kernel_base": base},
                {},
                [cm.Variant("bm128", {"WEAVE_GEMM1_CONFIG": "128:16"}, 128, t0_us=50.0)],
            )
            return types.SimpleNamespace(
                profile=prof, coeff_table=cm.pack_coeff_table(prof, tuple(prof.block_ms())))

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(real_per._host_default_guard(loaded("v2"), 2048, 256, 8, 4, 2048),
                             (128, real_per.NOISE_MARGIN))
            self.assertEqual(real_per._host_default_guard(loaded("v1"), 2048, 256, 8, 4, 2048),
                             (80, real_per.NOISE_MARGIN))
            # The public "bf16" spelling must reach C++ as "bf16xbf16"; passing it
            # through unchanged used to trip a host assert and silently return None.
            self.assertIsInstance(real_per._cpp_default_block_m("bf16", "v2", 256, 8, 4, 2048, 2048), int)
            self.assertIsInstance(real_per._cpp_default_block_m("fp8xfp4", "v2", 256, 8, 4, 2048, 2048), int)


if __name__ == "__main__":
    unittest.main()
