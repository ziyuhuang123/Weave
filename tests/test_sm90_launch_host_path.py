"""Host contracts: the SM90 steady-state launch must not pay agreement work.

The r21 H20 acceptance gap was a CONSTANT additive offset (+7.3 us fitted, with a
+0.0054% proportional term) across kernels from 147 us to 8255 us, i.e. fixed
per-call host work rather than a different launch geometry. The acceptance harness
times one call in an empty-queue event window, so every microsecond the host spends
before the kernel is enqueued is counted as GPU time.

``fp8_mega_moe`` used to enter ``agree_sm90_global_tokens`` on every launch even when
the caller supplied ``num_global_tokens`` -- a hint that function returns verbatim
without exchanging anything. These pin both halves of the fix: the hinted path skips
the machinery, and the unhinted path still agrees (the idle-rank hang fix).
"""
from __future__ import annotations

import os
import types
import unittest
from unittest import mock

import torch

import weave_moe.mega as mega


def _fake_buffer():
    buf = object.__new__(mega.SM90SymmBuffer)
    buf.topk_idx = torch.tensor([[0, 1]], dtype=torch.int64)
    buf.num_experts = 8
    buf.num_topk = 2
    buf.hidden = 512
    buf.intermediate_hidden = 256
    buf.num_max_tokens_per_rank = 1
    buf.buffer = torch.zeros(8, dtype=torch.int8)
    buf.handle = types.SimpleNamespace(buffer_ptrs=[0])
    buf.group = types.SimpleNamespace(rank=lambda: 0)
    return buf


class HintedLaunchHostPath(unittest.TestCase):
    def _launch(self, **kw):
        buf = _fake_buffer()
        y = torch.zeros((1, 512), dtype=torch.bfloat16)
        w = (torch.zeros(1), torch.zeros(1))
        seen = {}
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("WEAVE_VALIDATE_ROUTING", None)
            with mock.patch.object(mega, "to_cpp_config", return_value=None), \
                 mock.patch.object(mega, "_C", mock.MagicMock()) as native:
                native.fp8_mega_moe.side_effect = lambda *a, **k: seen.update(k)
                mega.fp8_mega_moe(y, w, w, buf, **kw)
        return seen

    def test_caller_hint_never_enters_the_agreement_machinery(self):
        def boom(*a, **k):
            raise AssertionError("a caller hint must not enter agreement on the hot path")

        with mock.patch("weave_moe.mega.agreement.agree_sm90_global_tokens", boom):
            for hint in (1, 128, 4096, 65536):
                seen = self._launch(num_global_tokens=hint)
                self.assertEqual(seen["num_global_tokens"], hint)

    def test_hint_is_forwarded_verbatim_not_rescaled_by_the_local_share(self):
        # The buffer holds one local token; the hint is the global count. Scaling it
        # by the world size (or replacing it with the local share) would make every
        # rank resolve a different geometry for the same collective launch.
        seen = self._launch(num_global_tokens=4096)
        self.assertEqual(seen["num_global_tokens"], 4096)

    def test_unhinted_launch_still_agrees_so_the_idle_rank_fix_is_kept(self):
        with mock.patch("weave_moe.mega.agreement.agree_sm90_global_tokens",
                        return_value=8) as spy:
            seen = self._launch()
        spy.assert_called_once()
        self.assertEqual(seen["num_global_tokens"], 8)

    def test_unhinted_launch_passes_the_buffers_shape_to_agreement(self):
        with mock.patch("weave_moe.mega.agreement.agree_sm90_global_tokens",
                        return_value=8) as spy:
            self._launch()
        kw = spy.call_args.kwargs
        self.assertEqual(kw["num_tokens"], 1)
        self.assertEqual(kw["num_experts"], 8)
        self.assertEqual(kw["num_topk"], 2)
        self.assertEqual(kw["hidden"], 512)
        self.assertEqual(kw["intermediate_hidden"], 256)
        self.assertEqual(kw["num_max_tokens_per_rank"], 1)


if __name__ == "__main__":
    unittest.main()
