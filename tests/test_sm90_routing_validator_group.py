"""The opt-in routing validator must refuse on EVERY rank, not only the offending one.

``WEAVE_VALIDATE_ROUTING=1`` used to read this rank's ``topk_idx`` and raise locally.
On an EP group that turns "wrong routing" into "hang": the offending rank raises while
every other rank walks into the collective SM90 kernel and waits for it forever.

Reproduced here on the host with real torch tensors and a real barrier rendezvous
(3 ranks), so no GPU, compiler or built extension is needed:

  * one rank duplicates an expert id -> all three raise the SAME error naming that
    rank, and no rank reaches the launch;
  * an IDLE rank (zero live rows) still joins the exchange and refuses with the others
    (skipping the exchange on an empty rank would desync the group);
  * different violation kinds on different ranks still produce one identical verdict;
  * clean routing costs exactly one exchange per rank and raises nothing;
  * a single-rank group exchanges nothing and keeps the original local error;
  * the default (knob off) neither validates nor exchanges anything.
"""
from __future__ import annotations

import os
import threading
import types
import unittest
from unittest import mock

import torch

import weave_moe.mega as mega

E = 8
WORLD = 3


def _idx(rows):
    return torch.tensor(rows, dtype=torch.int64)


class _Group:
    def __init__(self, world, rank):
        self._world, self._rank = int(world), int(rank)

    def size(self):
        return self._world

    def rank(self):
        return self._rank


def _rendezvous(world):
    """Real barrier + per-call slot exchange; records each rank's call count/sizes."""
    barrier = threading.Barrier(world, timeout=60)
    lock = threading.Lock()
    stage = {}
    counts = [0] * world
    local = threading.local()
    desync = []

    def gather(out_list, obj, group=None):
        rank = local.rank
        with lock:
            idx = counts[rank]
            counts[rank] += 1
            stage[(rank, idx)] = obj
        barrier.wait()
        if rank == 0:
            rows = [stage.get((r, idx)) for r in range(world)]
            if any(r is None for r in rows):
                desync.append(idx)
            stage[("out", idx)] = rows
        barrier.wait()
        out_list[:] = stage[("out", idx)]

    return gather, counts, desync, local, barrier


def _run_ranks(routings, num_tokens=None, world=WORLD, validate=True):
    """Drive ``world`` threads through the validator with a real summing rendezvous.

    ``routings[r]`` is rank r's topk table (``None`` means the rank skips the call).
    Returns per-rank outcome dicts plus the collective bookkeeping.
    """
    gather, counts, desync, local, _ = _rendezvous(world)
    results = [None] * world
    errors = [None] * world

    def worker(rank):
        local.rank = rank
        try:
            rows = routings[rank]
            idx = _idx(rows)
            n = idx.shape[0] if num_tokens is None else num_tokens[rank]
            if validate:
                mega._validate_sm90_topk_distinct(idx, n, E, group=_Group(world, rank))
            results[rank] = "returned"
        except BaseException as exc:  # noqa: BLE001
            errors[rank] = (type(exc).__name__, str(exc))

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
    with mock.patch.object(torch.distributed, "all_gather_object", gather):
        for t in threads:
            t.start()
        for t in threads:
            t.join(90)
    return dict(results=results, errors=errors, counts=counts, desync=desync,
                alive=[t.is_alive() for t in threads])


class GroupVerdict(unittest.TestCase):
    def _assert_symmetric(self, res):
        self.assertFalse(any(res["alive"]), "a rank hung (collective desync?)")
        self.assertFalse(res["desync"], res["desync"])
        self.assertEqual(res["counts"], [res["counts"][0]] * WORLD, res["counts"])

    def _assert_all_refuse_identically(self, res, offender):
        self._assert_symmetric(res)
        self.assertEqual(res["results"], [None] * WORLD,
                         'a rank returned normally and would have launched the kernel')
        kinds = {e[0] for e in res["errors"]}
        self.assertEqual(kinds, {"ValueError"}, res["errors"])
        msgs = {e[1] for e in res["errors"]}
        self.assertEqual(len(msgs), 1, f'ranks raised different messages: {res["errors"]}')
        self.assertIn(f'rank{offender}', msgs.pop())

    def test_one_offending_rank_refuses_on_every_rank(self):
        clean = [[0, 1], [2, 3]]
        self._assert_all_refuse_identically(
            _run_ranks([clean, [[0, 0]], clean]), offender=1)

    def test_out_of_range_on_one_rank_refuses_on_every_rank(self):
        clean = [[0, 1]]
        res = _run_ranks([clean, clean, [[0, E]]])
        self._assert_all_refuse_identically(res, offender=2)
        self.assertIn('>= num_experts', res["errors"][0][1])

    def test_idle_rank_still_joins_and_refuses(self):
        # rank0 has no live rows this step. It must still enter the exchange, otherwise
        # the other two ranks block in the collective forever.
        res = _run_ranks([[[0, 1]], [[0, 0]], [[2, 3]]], num_tokens=[0, 1, 1])
        self._assert_all_refuse_identically(res, offender=1)
        self.assertEqual(res["counts"], [1] * WORLD)

    def test_different_violation_kinds_give_one_identical_verdict(self):
        res = _run_ranks([[[0, E]], [[0, 0]], [[0, 1]]])
        self._assert_symmetric(res)
        self.assertEqual(res["results"], [None] * WORLD)
        msgs = {e[1] for e in res["errors"]}
        self.assertEqual(len(msgs), 1, res["errors"])
        msg = msgs.pop()
        self.assertIn('rank0', msg)
        self.assertIn('rank1', msg)

    def test_clean_routing_costs_one_exchange_and_raises_nothing(self):
        res = _run_ranks([[[0, 1]], [[2, 3]], [[4, 5, 6, 7]]])
        self._assert_symmetric(res)
        self.assertEqual(res["errors"], [None] * WORLD)
        self.assertEqual(res["results"], ["returned"] * WORLD)
        self.assertEqual(res["counts"], [1] * WORLD)

    def test_masked_slots_are_not_duplicates_across_ranks(self):
        res = _run_ranks([[[-1, -1]], [[0, -1]], [[-2, -3]]])
        self._assert_symmetric(res)
        self.assertEqual(res["errors"], [None] * WORLD)

    def test_single_rank_group_exchanges_nothing(self):
        gather = mock.MagicMock(side_effect=AssertionError('must not exchange on EP1'))
        with mock.patch.object(torch.distributed, "all_gather_object", gather):
            mega._validate_sm90_topk_distinct(_idx([[0, 1]]), 1, E, group=_Group(1, 0))
            with self.assertRaisesRegex(ValueError, 'duplicate expert ids'):
                mega._validate_sm90_topk_distinct(_idx([[0, 0]]), 1, E, group=_Group(1, 0))
        gather.assert_not_called()

    def test_no_group_keeps_the_local_check(self):
        with mock.patch.object(torch.distributed, "all_gather_object",
                               side_effect=AssertionError('must not exchange without a group')):
            mega._validate_sm90_topk_distinct(_idx([[0, 1]]), 1, E)
            with self.assertRaisesRegex(ValueError, 'duplicate expert ids'):
                mega._validate_sm90_topk_distinct(_idx([[0, 0]]), 1, E)


def _fake_buffer(topk_idx, rank, world):
    buf = object.__new__(mega.SM90SymmBuffer)
    buf.topk_idx = topk_idx
    buf.num_experts = E
    buf.num_topk = topk_idx.shape[1]
    buf.hidden = 512
    buf.intermediate_hidden = 256
    buf.num_max_tokens_per_rank = max(1, topk_idx.shape[0])
    buf.buffer = torch.zeros(8, dtype=torch.int8)
    buf.handle = types.SimpleNamespace(buffer_ptrs=[0])
    buf.group = _Group(world, rank)
    return buf


class EntryRefusesEveryRank(unittest.TestCase):
    """At the real entry: with the knob on, no rank may reach ``_C.fp8_mega_moe``."""

    def _run(self, routings, value, world=WORLD):
        gather, counts, desync, local, _ = _rendezvous(world)
        launched = [0] * world
        errors = [None] * world

        def worker(rank):
            local.rank = rank
            try:
                idx = _idx(routings[rank])
                buf = _fake_buffer(idx, rank, world)
                y = torch.zeros((idx.shape[0], 512), dtype=torch.bfloat16)
                weights = (torch.zeros(1), torch.zeros(1))
                mega.fp8_mega_moe(y, weights, weights, buf, num_global_tokens=world)
            except BaseException as exc:  # noqa: BLE001
                errors[rank] = (type(exc).__name__, str(exc))

        def launch(*a, **k):
            launched[local.rank] += 1

        native = mock.MagicMock()
        native.fp8_mega_moe.side_effect = launch
        threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
        # The module-level patches live in the main thread: patching them per worker
        # would let one rank restore ``_C`` while another is still launching.
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('WEAVE_VALIDATE_ROUTING', None)
            if value is not None:
                os.environ['WEAVE_VALIDATE_ROUTING'] = value
            with mock.patch.object(mega, 'to_cpp_config', return_value={}), \
                 mock.patch.object(mega, '_C', native), \
                 mock.patch.object(torch.distributed, 'all_gather_object', gather):
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(90)
        return dict(launched=launched, errors=errors, counts=counts, desync=desync,
                    alive=[t.is_alive() for t in threads])

    def test_knob_on_one_bad_rank_means_no_rank_launches(self):
        res = self._run([[[0, 1]], [[0, 0]], [[2, 3]]], '1')
        self.assertFalse(any(res['alive']), 'a rank hung')
        self.assertEqual(res['launched'], [0] * WORLD,
                         'a rank launched the collective kernel while another refused')
        self.assertEqual({e[0] for e in res['errors']}, {'ValueError'})
        self.assertEqual(len({e[1] for e in res['errors']}), 1, res['errors'])
        self.assertEqual(res['counts'], [1] * WORLD)
        self.assertFalse(res['desync'])

    def test_knob_on_clean_routing_launches_on_every_rank(self):
        res = self._run([[[0, 1]], [[2, 3]], [[4, 5]]], '1')
        self.assertFalse(any(res['alive']))
        self.assertEqual(res['errors'], [None] * WORLD)
        self.assertEqual(res['launched'], [1] * WORLD)
        self.assertEqual(res['counts'], [1] * WORLD)

    def test_knob_off_never_exchanges_and_launches_even_with_bad_routing(self):
        for value in (None, '0', '2'):
            res = self._run([[[0, 1]], [[0, 0]], [[2, 3]]], value)
            self.assertFalse(any(res['alive']))
            self.assertEqual(res['errors'], [None] * WORLD, repr(value))
            self.assertEqual(res['launched'], [1] * WORLD, repr(value))
            self.assertEqual(res['counts'], [0] * WORLD, repr(value))


if __name__ == '__main__':
    unittest.main()
