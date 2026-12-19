"""Host contracts for the SM90 distinct-topk routing validator.

The dense-routing regression (tests/test_mega_moe_sm90_dense_routing.py) needs
Hopper. The validator itself is pure torch and the entry's opt-in gate is plain
Python, so both are pinned here without a device: what the check accepts and
rejects, and that the default path neither calls it nor syncs.
"""
from __future__ import annotations

import os
import types
import unittest
from unittest import mock

import torch

import weave_moe.mega as mega


def _idx(rows):
    return torch.tensor(rows, dtype=torch.int64)


class ValidatorLogic(unittest.TestCase):
    E = 8

    def _check(self, idx, num_tokens=None):
        n = idx.shape[0] if num_tokens is None else num_tokens
        mega._validate_sm90_topk_distinct(idx, n, self.E)

    def test_distinct_rows_pass_including_dense_topk_equal_experts(self):
        self._check(_idx([[0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0]]))
        self._check(_idx([[3], [0], [7]]))

    def test_masked_slots_are_not_duplicates(self):
        # -1 marks an unused slot; several of them in one row are legal.
        self._check(_idx([[-1, -1, -1, -1], [0, -1, -1, -1], [0, 1, -1, -1]]))

    def test_any_negative_id_is_a_masked_slot_exactly_as_the_kernel_treats_it(self):
        # The kernel's validity test is `expert_idx >= 0`
        # (weave_moe/include/deep_gemm/impls/sm90_fp8_mega_moe.cuh:4357), so every
        # negative id is masked, not only the conventional -1. The check must not
        # reject routing the kernel itself handles.
        self._check(_idx([[-2, -3], [0, -7]]))

    def test_duplicate_id_within_a_token_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate expert ids"):
            self._check(_idx([[0, 1, 2, 3, 4, 5, 6, 6]]))
        with self.assertRaisesRegex(ValueError, "duplicate expert ids"):
            self._check(_idx([[5, 5]]))

    def test_out_of_range_id_is_rejected(self):
        with self.assertRaisesRegex(ValueError, ">= num_experts"):
            self._check(_idx([[0, 1, 8]]))
        with self.assertRaisesRegex(ValueError, ">= num_experts"):
            self._check(_idx([[8]]))

    def test_only_the_live_rows_are_checked(self):
        # Rows past num_tokens are stale buffer contents, not this launch's routing.
        idx = _idx([[0, 1], [2, 2]])
        self._check(idx, num_tokens=1)
        with self.assertRaisesRegex(ValueError, "duplicate expert ids"):
            self._check(idx, num_tokens=2)

    def test_zero_tokens_is_a_noop(self):
        self._check(_idx([[0, 0]]), num_tokens=0)
        self._check(torch.zeros((0, 4), dtype=torch.int64))


def _fake_buffer(topk_idx):
    buf = object.__new__(mega.SM90SymmBuffer)
    buf.topk_idx = topk_idx
    buf.num_experts = 8
    buf.num_topk = topk_idx.shape[1]
    buf.hidden = 512
    buf.intermediate_hidden = 256
    buf.num_max_tokens_per_rank = max(1, topk_idx.shape[0])
    buf.buffer = torch.zeros(8, dtype=torch.int8)
    buf.handle = types.SimpleNamespace(buffer_ptrs=[0])
    buf.group = types.SimpleNamespace(rank=lambda: 0, size=lambda: 1)
    return buf


class EntryOptInGate(unittest.TestCase):
    def _run(self, topk_idx, value):
        buf = _fake_buffer(topk_idx)
        y = torch.zeros((topk_idx.shape[0], 512), dtype=torch.bfloat16)
        weights = (torch.zeros(1), torch.zeros(1))
        order = []
        real = mega._validate_sm90_topk_distinct

        def spy(*a, **k):
            order.append("validate")
            return real(*a, **k)

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("WEAVE_VALIDATE_ROUTING", None)
            if value is not None:
                os.environ["WEAVE_VALIDATE_ROUTING"] = value
            with mock.patch.object(mega, "to_cpp_config", return_value={}), \
                 mock.patch("weave_moe.mega.agreement.agree_sm90_global_tokens", return_value=8), \
                 mock.patch.object(mega, "_C", mock.MagicMock()) as native, \
                 mock.patch.object(mega, "_validate_sm90_topk_distinct", spy):
                native.fp8_mega_moe.side_effect = lambda *a, **k: order.append("kernel")
                mega.fp8_mega_moe(y, weights, weights, buf)
        return order

    def test_default_off_never_validates(self):
        dup = _idx([[0, 0]])
        for value in (None, "0", "", "true", "yes", "2"):
            self.assertEqual(self._run(dup, value), ["kernel"], repr(value))

    def test_exact_one_validates_before_the_launch_and_rejects(self):
        with self.assertRaisesRegex(ValueError, "duplicate expert ids"):
            self._run(_idx([[0, 0]]), "1")
        self.assertEqual(self._run(_idx([[0, 1]]), "1"), ["validate", "kernel"])


if __name__ == "__main__":
    unittest.main()
