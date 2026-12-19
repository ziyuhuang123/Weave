"""B3V2 v2-inference public-knob contracts that do not require a GPU."""
from __future__ import annotations

import unittest
from pathlib import Path

from weave_moe.mega.config import static_legal


ROOT = Path(__file__).resolve().parents[1]


def legal(env):
    return static_legal(env, "blackwell", ep=2, row_bytes=8192, mma_type="fp8xfp4")


class V2ScatterContracts(unittest.TestCase):
    def test_native_epilogue_smem_gears_are_selectable(self):
        for env in (
            {},
            {"WEAVE_SCATTER_OWNER": "epilogue_only", "WEAVE_SCATTER_STAGING": "smem"},
            {"WEAVE_SCATTER_OWNER": "0", "WEAVE_SCATTER_STAGING": "1"},
            {"WEAVE_SCATTER_STAGING": "smem"},
        ):
            with self.subTest(env=env):
                self.assertIsNone(legal(env))

    def test_non_native_scatter_gears_fail_before_candidate_selection(self):
        cases = [
            ({"WEAVE_SCATTER_OWNER": "comm_only"}, "epilogue-owned"),
            ({"WEAVE_SCATTER_STAGING": "reg"}, "SMEM"),
            ({"WEAVE_SCATTER_STAGING": "hbm"}, "SMEM"),
            ({"WEAVE_SCATTER_ACTIVE_SMS": "64"}, "no separate scatter"),
            ({"WEAVE_SCATTER_WARPS": "4"}, "no separate scatter"),
        ]
        for env, needle in cases:
            with self.subTest(env=env):
                reason = legal(env)
                self.assertIsNotNone(reason)
                self.assertIn(needle.lower(), reason.lower())

    def test_other_backends_keep_the_generic_staging_rule(self):
        env = {"WEAVE_SCATTER_OWNER": "epilogue_only", "WEAVE_SCATTER_STAGING": "smem"}
        self.assertIn("comm_only", static_legal(env, "hopper", ep=8) or "")


class V2ReadyGroupContract(unittest.TestCase):
    def test_unset_is_native_but_explicit_zero_is_full_expert(self):
        host = (ROOT / "csrc/apis/mega_moe_v2.cpp").read_text()
        kernel = (ROOT / "weave_moe/include/deep_gemm/v2_inference/impls" /
                  "sm100_fp8_fp4_mega_moe_inference.cuh").read_text()
        self.assertIn('cfg.get<int>("WEAVE_READY_GROUP_SIZE", nullptr, nullptr, 1)', host)
        self.assertIn("uint32_t kReadyGroupSize = 1", kernel)
        self.assertIn("kReadyGroupSize == 0u ? task_info.num_m_blocks", kernel)
        self.assertIn("if constexpr (kReadyGroupSize != 1u)", kernel)


class V2PullChainAutoContract(unittest.TestCase):
    def test_auto_pull_chain_disables_cleanly_for_multi_token_pulls(self):
        import weave_moe
        if not weave_moe._HAS_CUDA_EXT:
            host = (ROOT / "csrc/apis/mega_moe_v2.cpp").read_text()
            self.assertIn("if (pull_chain_req == 2)", host)
            self.assertIn("else if (pull_chain_req == 1)", host)
            return
        _C = weave_moe._C
        # H=2048 -> num_pull_tokens=2: auto WEAVE_PULL_CHAIN (=2) must resolve pull_chain=0,
        # not trip DG_HOST_ASSERT(num_pull_tokens == 1 and reg_pull_bytes == 0).
        sched = _C.get_schedule_config_for_mega_moe(
            2, 256, int(_C.get_token_alignment_for_mega_moe()), 128, 8,
            2048, 512, 148, "fp8xfp4", _C.WeaveLaunchConfig({}),
        )
        # Tuple index 8 is pull_chain (see weave_moe/mega/hwmodel.py)
        self.assertEqual(int(sched[8]), 0)
        # Explicit WEAVE_PULL_CHAIN=1 on H=2048 (multi-token pull) must still fail closed.
        with self.assertRaises(RuntimeError):
            _C.get_schedule_config_for_mega_moe(
                2, 256, int(_C.get_token_alignment_for_mega_moe()), 128, 8,
                2048, 512, 148, "fp8xfp4", _C.WeaveLaunchConfig({"WEAVE_PULL_CHAIN": "1"}),
            )



class V2BlockM256Contract(unittest.TestCase):
    def test_layout_constants(self):
        layout = (ROOT / "weave_moe/include/deep_gemm/v2_inference/layout" /
                  "mega_moe_inference.cuh").read_text()
        self.assertIn("kNumCandidateBlockMs = 10", layout)
        self.assertIn("192, 240, 256}", layout)
        self.assertIn("kMaxCandidateBlockM = 256", layout)
        self.assertIn("kLCMCandidateBlockM = 3840", layout)

    def test_host_store_tiles_tmem_and_alignment(self):
        import weave_moe
        if not weave_moe._HAS_CUDA_EXT:
            self.skipTest("CUDA extension not built")
        _C = weave_moe._C
        cfg = _C.WeaveLaunchConfig({"WEAVE_GEMM1_CONFIG": "256"})
        self.assertEqual(_C.get_token_alignment_for_mega_moe("fp8xfp4", cfg), 3840)
        self.assertEqual(_C.get_block_m_for_mega_moe(
            2, 256, 3840, 1024, 8, "fp8xfp4", cfg), 256)
        sched = _C.get_schedule_config_for_mega_moe(
            2, 256, 3840, 1024, 8, 2048, 512, 148, "fp8xfp4", cfg)
        self.assertEqual((sched[0], sched[1], sched[2], sched[10]), (256, 32, 8, 1))
        with self.assertRaises(RuntimeError):
            _C.get_schedule_config_for_mega_moe(
                2, 256, 3840, 1024, 8, 2048, 512, 148, "fp8xfp4",
                _C.WeaveLaunchConfig({"WEAVE_GEMM1_CONFIG": "256:::1:2"}))



class V2WarpSplitAliasContract(unittest.TestCase):
    def test_b300_host_accepts_named_gears_and_rejects_conflicts(self):
        import weave_moe
        if not weave_moe._HAS_CUDA_EXT:
            self.skipTest("CUDA extension not built")
        _C = weave_moe._C
        for value in ("auto", "0", "0-8", "4-4", "8-0"):
            _C.get_schedule_config_for_mega_moe(
                2, 256, 3840, 128, 8, 2048, 512, 148, "fp8xfp4",
                _C.WeaveLaunchConfig({"WEAVE_WARP_SPLIT": value}))
        _C.get_schedule_config_for_mega_moe(
            2, 256, 3840, 128, 8, 2048, 512, 148, "fp8xfp4",
            _C.WeaveLaunchConfig({"WEAVE_WARP_SPLIT": "8-0", "WEAVE_DISPATCH_WARPS": "8"}))
        for cfg in ({"WEAVE_WARP_SPLIT": "2-6"},
                    {"WEAVE_WARP_SPLIT": "8-0", "WEAVE_DISPATCH_WARPS": "4"}):
            with self.assertRaises(RuntimeError):
                _C.get_schedule_config_for_mega_moe(
                    2, 256, 3840, 128, 8, 2048, 512, 148, "fp8xfp4",
                    _C.WeaveLaunchConfig(cfg))


if __name__ == "__main__":
    unittest.main()
