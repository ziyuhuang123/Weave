"""``MoEWorkload.compile_only`` must restore the caller's WEAVE_JIT_COMPILE_ONLY.

The Blackwell branch sets the flag to "1" and popped it in ``finally``, so a caller
that had already set it (for example an outer compile-only sweep) lost its value.
``precompile_mega_moe_variants`` does the same job with a correct save/restore; these
are two implementations of one operation and only one of them was side-effect free.

Torch-free: drives the unbound method with a stub ``self``.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from weave_test_doubles import load_mega  # noqa: E402

KEY = "WEAVE_JIT_COMPILE_ONLY"


class _StubWorkload:
    family = "blackwell"

    def __init__(self, raises=None):
        self.seen = []
        self._raises = raises

    def launch(self, config=None):
        self.seen.append(os.environ.get(KEY))
        if self._raises is not None:
            raise self._raises


class CompileOnlyEnvTests(unittest.TestCase):
    def setUp(self):
        self._prev = os.environ.get(KEY)
        self.wl = load_mega()["workload"].MoEWorkload

    def tearDown(self):
        if self._prev is None:
            os.environ.pop(KEY, None)
        else:
            os.environ[KEY] = self._prev

    def test_a_caller_set_value_survives(self):
        os.environ[KEY] = "0"
        stub = _StubWorkload()
        self.wl.compile_only(stub, None)
        self.assertEqual(stub.seen, ["1"])
        self.assertEqual(os.environ.get(KEY), "0")

    def test_an_unset_variable_stays_unset(self):
        os.environ.pop(KEY, None)
        stub = _StubWorkload()
        self.wl.compile_only(stub, None)
        self.assertEqual(stub.seen, ["1"])
        self.assertNotIn(KEY, os.environ)

    def test_the_value_is_restored_when_the_build_raises(self):
        os.environ[KEY] = "0"
        stub = _StubWorkload(raises=RuntimeError("nvcc failed"))
        with self.assertRaises(RuntimeError):
            self.wl.compile_only(stub, None)
        self.assertEqual(os.environ.get(KEY), "0")


if __name__ == "__main__":
    unittest.main()
