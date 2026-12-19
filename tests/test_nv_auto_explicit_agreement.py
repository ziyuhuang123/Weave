"""2-thread CPU barrier tests for NV auto/explicit cross-rank agreement & Graph pin (Astra R8 PR 09)."""
from __future__ import annotations

import threading
import types
from unittest import mock

import pytest

torch = pytest.importorskip("torch")


class ThreadDist:
    def __init__(self, world: int, timeout: float = 5.0):
        self.world = int(world)
        self._bar = threading.Barrier(world, timeout=timeout)
        self._lock = threading.Lock()
        self._slots = [None] * world
        self.counts = [0] * world

    def all_gather_object(self, out, obj, group=None):
        rank = int(group.rank())
        with self._lock:
            self.counts[rank] += 1
            self._slots[rank] = obj
        self._bar.wait()
        for i in range(self.world):
            out[i] = self._slots[i]
        self._bar.wait()


class _FakeBuf:
    def __init__(self, rank: int, world: int):
        self.group = types.SimpleNamespace(size=lambda: world, rank=lambda: rank)
        self.num_experts = 256
        self.num_topk = 8
        self.hidden = 2048
        self.intermediate_hidden = 512
        self.num_shared_experts = 0
        self.num_max_tokens_per_rank = 128
        self.kernel_base = "v2"
        self.topk_idx = torch.zeros((128, 8), dtype=torch.int32)


def _make_buf(rank: int, world: int):
    return _FakeBuf(rank, world)


def _run2(fn):
    results, errors = [None, None], [None, None]

    def worker(r):
        try:
            results[r] = fn(r)
        except Exception as exc:  # noqa: BLE001
            errors[r] = exc

    ts = [threading.Thread(target=worker, args=(r,)) for r in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=15)
    assert not any(t.is_alive() for t in ts), "rank hung in collective"
    return results, errors


def test_explicit_config_post_warmup_change_and_s_mismatch_agree_in_lockstep():
    from weave_moe.mega.config import StartupEnv, WeaveConfig
    from weave_moe.mega.selector import RuntimeSelector

    dist = ThreadDist(2)
    bar = threading.Barrier(2, timeout=5.0)
    cfg_a = WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})
    cfg_b = WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "128:32:128"})
    sels = [RuntimeSelector(StartupEnv()) for _ in range(2)]
    bufs = [_make_buf(r, 2) for r in range(2)]

    def scenario(r):
        # Step 1: identical explicit configs agree ([1, 1])
        sels[r].select(bufs[r], 32, "fp8xfp4", config=cfg_a, num_global_tokens=64, is_capturing=False)
        bar.wait()
        # Step 2: rank 1 changes config A -> B -> both reject uniformly ([1, 1])
        with pytest.raises(RuntimeError, match="differs across ranks"):
            sels[r].select(bufs[r], 32, "fp8xfp4", config=(cfg_b if r == 1 else cfg_a),
                           num_global_tokens=64, is_capturing=False)
        bar.wait()
        # Step 3: rank 1 changes num_global_tokens 64 -> 128 -> both reject uniformly ([1, 1])
        with pytest.raises(RuntimeError, match="differs across ranks"):
            sels[r].select(bufs[r], 32, "fp8xfp4", config=cfg_a,
                           num_global_tokens=(128 if r == 1 else 64), is_capturing=False)
        return "ok"

    with mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        results, errors = _run2(scenario)
    assert errors == [None, None], errors
    assert results == ["ok", "ok"]
    assert dist.counts == [3, 3], dist.counts


def test_auto_warmup_then_single_rank_explicit_never_diverges_collectives():
    """Astra R8 counterexample 6: after auto warmup, steady-state auto stays 0-collective
    and a single-rank switch to explicit raises immediately without entering an orphaned collective."""
    from weave_moe.mega.config import StartupEnv, WeaveConfig
    from weave_moe.mega.fingerprint import HardwareFingerprint
    from weave_moe.mega.selector import RuntimeSelector

    dist = ThreadDist(2)
    bar = threading.Barrier(2, timeout=5.0)
    cfg_a = WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})
    hw = types.SimpleNamespace(hw_id="sm103_nvidia_b300_148sm_ep2", family="blackwell", ep=2)
    env = StartupEnv(costmodel_enabled=False)
    sels = [RuntimeSelector(env, hw_querier=lambda *a, **k: hw) for _ in range(2)]
    bufs = [_make_buf(r, 2) for r in range(2)]

    def scenario(r):
        # Step 1: auto warmup -> [1, 1]
        sels[r].select(bufs[r], 32, "fp8xfp4", num_global_tokens=64, is_capturing=False)
        bar.wait()
        # Step 2: auto cache hit -> [0, 0] (zero steady-state overhead!)
        sels[r].select(bufs[r], 32, "fp8xfp4", num_global_tokens=64, is_capturing=False)
        bar.wait()
        # Step 3: rank 0 stays auto, rank 1 tries explicit -> [0, 0], rank 1 raises immediately!
        if r == 0:
            sels[r].select(bufs[r], 32, "fp8xfp4", num_global_tokens=64, is_capturing=False)
            return "auto"
        with pytest.raises(RuntimeError, match="Cannot switch"):
            sels[r].select(bufs[r], 32, "fp8xfp4", config=cfg_a, num_global_tokens=64, is_capturing=False)
        return "rejected_no_collective"

    with mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        results, errors = _run2(scenario)
    assert errors == [None, None], errors
    assert results == ["auto", "rejected_no_collective"]
    assert dist.counts == [1, 1], dist.counts


def test_graph_capture_rejects_unagreed_explicit_and_mismatched_pin():
    from weave_moe.mega.config import StartupEnv, WeaveConfig
    from weave_moe.mega.selector import RuntimeSelector

    cfg_a = WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})
    cfg_b = WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "128:32:128"})
    sel = RuntimeSelector(StartupEnv())
    buf = _make_buf(0, 2)

    # Unagreed explicit config during capture on multi-rank buffer must fail closed
    with pytest.raises(RuntimeError, match="requires prior eager warmup or selector.pin"):
        sel.select(buf, 32, "fp8xfp4", site="L0", config=cfg_a, is_capturing=True)

    # Pin with precision and global tokens, then verify capture enforces both
    sel.pin(buf, cfg_a, site="L0", mma_type="fp8xfp4", num_global_tokens=64)
    got = sel.select(buf, 32, "fp8xfp4", site="L0", num_global_tokens=64, is_capturing=True)
    assert got.source == "graph_pinned" and got.config == cfg_a

    with pytest.raises(RuntimeError, match="precision mismatch"):
        sel.select(buf, 32, "bf16", site="L0", num_global_tokens=64, is_capturing=True)
    with pytest.raises(RuntimeError, match="num_global_tokens mismatch"):
        sel.select(buf, 32, "fp8xfp4", site="L0", num_global_tokens=128, is_capturing=True)
    with pytest.raises(RuntimeError, match="mismatches pinned config"):
        sel.select(buf, 32, "fp8xfp4", site="L0", config=cfg_b, is_capturing=True)
