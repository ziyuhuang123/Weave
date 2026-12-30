"""CPU contracts for the SM90 global-token agreement on the default launch path.

The hang fix put a rank-consistent global token count into *every* SM90 MegaMoE
launch, the compiled default included, so ``agreement.agree_sm90_global_tokens``
sits on the hot path of ``fp8_mega_moe``. GOAL_INTEGRATE3 requirement #1 forbids a
collective on a step that does not recompute. The GPU harness
(``test_mega_moe_sm90_idle_rank_cfg.py``) pins the joint abort on a real EP group;
these pin the short-circuits and the per-(buffer, config) cache that keep the steady
state collective-free, on a host with no GPU.

The exchange is one-time per (buffer, config), not per recompute: a step that
recomputes and lands on an already-agreed config issues nothing.
"""
from __future__ import annotations

import gc
import importlib.util
import sys
import types
import unittest
import weakref
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from weave_test_doubles import (FakeBuffer, all_gather_object_factory, install,  # noqa: E402
                                load_mega)

MEGA_DIR = Path(__file__).resolve().parents[1] / "weave_moe" / "mega"
NV_DIR = Path(__file__).resolve().parents[1] / "weave_moe" / "backends" / "nv"
RECOMPUTE_N = load_mega()["periodic"].RECOMPUTE_N


def test_hopper_calibration_forwards_phase_and_agreed_tokens(monkeypatch):
    """Exercise the calibration caller and both public Python wrappers on the host."""
    import pytest
    import weave_moe
    from weave_moe.backends import nv
    from weave_moe.mega import agreement
    from weave_moe.mega.workload import MoEWorkload

    monkeypatch.delenv("WEAVE_VALIDATE_ROUTING", raising=False)
    calls = []
    native = types.SimpleNamespace(fp8_mega_moe=lambda *args, **kwargs: calls.append(kwargs))
    monkeypatch.setattr(nv, "_C", native)
    monkeypatch.setattr(nv, "to_cpp_config", lambda config: config)
    monkeypatch.setattr(agreement, "agree_sm90_global_tokens", lambda *a, **kw: kw["num_tokens"] * 8)

    buf = object.__new__(nv.SM90SymmBuffer)
    buf.num_experts, buf.num_topk = 256, 8
    buf.hidden, buf.intermediate_hidden = 2048, 512
    buf.num_max_tokens_per_rank = 128
    buf.group = types.SimpleNamespace(rank=lambda: 0)
    buf.handle = types.SimpleNamespace(buffer_ptrs=[0] * 8)
    buf.buffer = object()
    assert buf.mma_type == "fp8xfp8"

    work = object.__new__(MoEWorkload)
    work.dg, work.family, work.buffer = weave_moe, "hopper", buf
    work.y = types.SimpleNamespace(shape=(16, 2048))
    work.l1, work.l2, work.clamp = object(), object(), None
    work.launch()
    work.launch(phase_only="l1")
    work.launch(phase_only="l2")
    with pytest.raises(ValueError, match="phase_only"):
        work.launch(phase_only="misspelled")
    assert [c["phase_only"] for c in calls] == ["", "l1", "l2"]
    assert [c["num_global_tokens"] for c in calls] == [128] * 3

# agreement.py does `from .. import _C`, so it needs a two-level stub: the parent
# stands for weave_moe (and carries _C), the child for weave_moe.mega.
_PARENT = "_weave_sm90_agreement_pkg"
_CHILD = _PARENT + ".mega"


def _load_agreement():
    name = _CHILD + ".agreement"
    if name in sys.modules:
        return sys.modules[name]
    parent = types.ModuleType(_PARENT)
    parent.__path__ = []
    child = types.ModuleType(_CHILD)
    child.__path__ = [str(MEGA_DIR)]
    child.__package__ = _CHILD
    sys.modules[_PARENT], sys.modules[_CHILD] = parent, child
    parent.mega = child
    spec = importlib.util.spec_from_file_location(name, MEGA_DIR / "agreement.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    child.agreement = mod
    return mod


agreement = _load_agreement()
PKG = sys.modules[_PARENT]

SHAPE = dict(num_experts=256, num_topk=8, hidden=2048, intermediate_hidden=512,
             num_max_tokens_per_rank=16384)
RESOLVED_KEY = "block_m=64, block_n=256, num_epilogue_threads=256, swap_ab=false"


def cfg(key_hash: int):
    return types.SimpleNamespace(key_hash=int(key_hash))


class ResolveDouble:
    """Stands in for ``_C.sm90_mega_moe_resolve_config`` (resolve-only, no launch)."""

    def __init__(self, legal: bool = True):
        self.legal = bool(legal)
        self.calls = []

    def __call__(self, world, num_experts, num_max_tokens_per_rank, num_topk,
                 hidden, intermediate_hidden, num_tokens, cpp_cfg, global_tokens):
        self.calls.append(dict(world=world, local=int(num_tokens),
                               global_tokens=int(global_tokens), key_hash=cpp_cfg.key_hash))
        return dict(legal=self.legal, l1_legal=int(self.legal), l2_legal=int(self.legal),
                    key=RESOLVED_KEY)


@contextmanager
def harness(shares=(512, 512, 512, 512), legal=True, capturing=False):
    """Fake torch + resolve-only ``_C``; yields (buffer, gather_calls, resolve_double)."""
    world = len(shares)
    buf = FakeBuffer([[0] * SHAPE["num_topk"]], SHAPE["num_experts"], world, 0)
    calls, resolve = [], ResolveDouble(legal)
    plans = {r: (r, int(s)) for r, s in enumerate(shares)}
    had_c = hasattr(PKG, "_C")
    old_c = getattr(PKG, "_C", None)
    PKG._C = types.SimpleNamespace(sm90_mega_moe_resolve_config=resolve)
    try:
        with install(all_gather_object=all_gather_object_factory(plans=plans, calls=calls)) as torch:
            torch.cuda = types.SimpleNamespace(is_current_stream_capturing=lambda: capturing)
            yield buf, calls, resolve
    finally:
        if had_c:
            PKG._C = old_c
        else:
            del PKG._C


def agree(buf, cpp_cfg, num_tokens, **kw):
    return agreement.agree_sm90_global_tokens(buf, cpp_cfg, num_tokens=num_tokens,
                                              **SHAPE, **kw)


class Sm90GlobalTokenAgreementTests(unittest.TestCase):
    def test_caller_hint_short_circuits_every_collective(self):
        with harness() as (buf, calls, resolve):
            for step in range(100):
                got = agree(buf, cfg(step % 7), 512, num_global_tokens=4096)
                self.assertEqual(got, 4096)
            self.assertEqual(calls, [], "a caller hint must never exchange")
            self.assertEqual(resolve.calls, [], "a caller hint must not resolve either")

    def test_single_rank_uses_its_local_count_without_a_collective(self):
        with harness(shares=(77,)) as (buf, calls, resolve):
            self.assertEqual(agree(buf, cfg(0), 77), 77)
            self.assertEqual(calls, [])
            self.assertEqual(resolve.calls, [])

    def test_first_call_agrees_once_and_the_cache_is_silent_afterwards(self):
        with harness(shares=(1, 0, 3, 0)) as (buf, calls, resolve):
            for _ in range(100):
                self.assertEqual(agree(buf, cfg(0), 1), 4)
            self.assertEqual(len(calls), 1, "one exchange per (buffer, config)")
            self.assertEqual(len(resolve.calls), 1)
            self.assertEqual(resolve.calls[0]["global_tokens"], 4)

    def test_cache_is_keyed_by_config_hash_and_revisits_are_free(self):
        with harness() as (buf, calls, _):
            for key_hash in (11, 22, 11, 33, 22, 11):
                agree(buf, cfg(key_hash), 512)
            self.assertEqual(len(calls), 3, "one exchange per distinct config, not per call")

    def test_capture_returns_unknown_without_a_collective(self):
        with harness(capturing=True) as (buf, calls, resolve):
            self.assertEqual(agree(buf, cfg(0), 512), -1)
            self.assertEqual(calls, [])
            self.assertEqual(resolve.calls, [])

    def test_caller_hint_still_short_circuits_during_capture(self):
        """The documented escape hatch: a hint needs no exchange, so capture is safe."""
        with harness(shares=(512, 128), capturing=True) as (buf, calls, resolve):
            self.assertEqual(agree(buf, cfg(0), 512, num_global_tokens=4096), 4096)
            self.assertEqual(calls, [])
            self.assertEqual(resolve.calls, [])

    def test_capture_fallback_precondition_is_documented_on_both_entries(self):
        """The -1 fallback is only uniform/idle-safe, so the public low-level entry and
        the agreement function must both tell callers to warm up or pass the hint."""
        import ast
        with harness(shares=(512, 128), capturing=True) as (buf, calls, _):
            self.assertEqual(agree(buf, cfg(0), 512), -1)
            self.assertEqual(calls, [])
        tree = ast.parse((NV_DIR / "__init__.py").read_text(encoding="utf-8"))
        fn = next(n for n in tree.body
                  if isinstance(n, ast.FunctionDef) and n.name == "fp8_mega_moe")
        for doc in (ast.get_docstring(fn), agreement.agree_sm90_global_tokens.__doc__):
            low = (doc or "").lower()
            self.assertIn("capture", low)
            self.assertIn("warm", low)
            self.assertIn("num_global_tokens", low)

    def test_illegal_resolution_raises_with_every_rank_share_and_caches_nothing(self):
        with harness(shares=(1, 0), legal=False) as (buf, calls, _):
            with self.assertRaises(RuntimeError) as ctx:
                agree(buf, cfg(0), 1)
            msg = str(ctx.exception)
            self.assertIn("rank0=1", msg)
            self.assertIn("rank1=0", msg)
            self.assertIn("global_tokens=1", msg)
            self.assertIn("swap_ab=false", msg)
            self.assertEqual(len(calls), 1)
            # Nothing was cached, so a later call re-agrees rather than reusing a verdict.
            with self.assertRaises(RuntimeError):
                agree(buf, cfg(0), 1)
            self.assertEqual(len(calls), 2)

    def test_100_steps_changing_config_only_at_recompute_stays_within_the_bound(self):
        """GOAL_INTEGRATE3 #1: <= 100/N + 2 collectives over 100 steps, and zero on
        every step that does not recompute (here: keeps the already-agreed config)."""
        max_collectives = 100 // RECOMPUTE_N + 2
        with harness() as (buf, calls, _):
            per_step = []
            for step in range(100):
                before = len(calls)
                agree(buf, cfg(step // RECOMPUTE_N), 512)
                per_step.append(len(calls) - before)
            self.assertLessEqual(len(calls), max_collectives,
                                 f"{len(calls)} > {max_collectives}")
            self.assertEqual(len(calls), len({s // RECOMPUTE_N for s in range(100)}))
            for step, n in enumerate(per_step):
                if step % RECOMPUTE_N:
                    self.assertEqual(n, 0, f"step {step} is not a recompute step")

    def test_cached_agreement_never_queries_the_process_group(self):
        """The steady state must not pay ``group.size()`` (a pybind call) per launch.

        The cache is consulted before torch is imported or the group is touched, so a
        buffer whose group refuses to answer after the first exchange still resolves.
        """
        with harness(shares=(1, 0, 3, 0)) as (buf, calls, _):
            self.assertEqual(agree(buf, cfg(0), 1), 4)
            self.assertEqual(len(calls), 1)

            class RefusingGroup:
                def size(self):
                    raise AssertionError("a cached agreement must not query the group size")

                def rank(self):
                    raise AssertionError("a cached agreement must not query the rank")

            buf.group = RefusingGroup()
            for _ in range(100):
                self.assertEqual(agree(buf, cfg(0), 1), 4)
            self.assertEqual(len(calls), 1)

    def test_cache_does_not_keep_dead_buffers_alive(self):
        # A buffer owned by the test, not by the harness generator: the generator's
        # frame stays alive at the yield and would otherwise hold the last reference.
        with harness() as (_hbuf, calls, _):
            buf = FakeBuffer([[0] * SHAPE["num_topk"]], SHAPE["num_experts"], 4, 0)
            agree(buf, cfg(0), 512)
            ref = weakref.ref(buf)
            self.assertIn(buf, agreement._SM90_GLOBAL_TOKENS_CACHE)
            del buf
            gc.collect()
            self.assertIsNone(ref(), "the agreement cache must not pin a freed buffer")
            self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
