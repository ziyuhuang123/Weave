from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EP8 = ROOT / "weave_moe" / "include" / "deep_gemm" / "impls" / "amd" / "ep8"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_runtime_sources_are_built_from_repo() -> None:
    assert (EP8 / "runtime" / "frozen_host_launcher.cpp").is_file()
    assert (EP8 / "support" / "ep8_ipc_driver.cpp").is_file()
    build = (EP8 / "build_one.sh").read_text(encoding="utf-8")
    assert 'bash "$WORK/build_runtime.sh"' in build
    bench = (EP8 / "bench_ep8.py").read_text(encoding="utf-8")
    assert 'str(here / "support")' in bench
    assert not re.search(r'["\']/(?:home|root)/', bench)


def test_balanced_route_and_cosine_gate(tmp_path: Path) -> None:
    if os.name == "nt":
        pytest.skip("the Windows host torch/MKL installation aborts during import")
    torch = pytest.importorskip("torch")
    sys.path.insert(0, str(EP8))
    sys.path.insert(0, str(EP8 / "support"))
    bench = _load("bench_ep8", EP8 / "bench_ep8.py")
    routes = _load("make_route", EP8 / "make_route.py")

    first = routes.make_balanced_route("qwen38max", 1024, tmp_path / "a")
    second = routes.make_balanced_route("qwen38max", 1024, tmp_path / "b")
    assert bench.file_sha256(first) == bench.file_sha256(second)
    payload = torch.load(first, map_location="cpu", weights_only=True)
    ids = payload["topk_idx"]
    assert ids.shape == (1024, 10)
    assert ids.dtype == torch.int32
    assert int(ids.min()) == 0 and int(ids.max()) == 511
    assert bool((ids.sort(dim=1).values[:, 1:] != ids.sort(dim=1).values[:, :-1]).all())
    assert torch.allclose(payload["topk_weights"].sum(dim=1), torch.ones(1024))

    expected = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    result = bench.full_compare_f64(expected.clone(), expected, 0, None, None)
    assert result["correct"] is True
    assert result["cosine"] == pytest.approx(1.0)
    wrong = bench.full_compare_f64(-expected, expected, 0, None, None)
    assert wrong["correct"] is False
    assert wrong["cosine"] == pytest.approx(-1.0)


def _make_views(ep8_ipc, rank: int, world: int, driver):
    views = object.__new__(ep8_ipc.Ep8IpcViews)
    views.rank = rank
    views.world_size = world
    views.driver = driver
    views.aliases = {
        name: {peer: (1000 + peer if peer != rank else 0) for peer in range(world)}
        for name in ep8_ipc.Ep8IpcViews.NAMES
    }
    return views


def test_ipc_close_reaches_barrier_and_releases_every_alias_on_failure(monkeypatch) -> None:
    pytest.importorskip("torch")
    ep8_ipc = _load("ep8_ipc_under_test", EP8 / "support" / "ep8_ipc.py")

    closed: list[int] = []
    barriers: list[int] = []

    class Driver:
        def close_view(self, alias: int) -> None:
            closed.append(alias)
            if alias == 1001:
                raise RuntimeError("hipIpcCloseMemHandle: invalid argument")

    monkeypatch.setattr(ep8_ipc, "dist", type("D", (), {"barrier": staticmethod(lambda: barriers.append(1))}))
    views = _make_views(ep8_ipc, rank=0, world=3, driver=Driver())

    with pytest.raises(RuntimeError, match="close_view failed"):
        views.close()

    # Every remote alias was attempted, the failure did not leak the rest, and the peers'
    # barrier was still reached -- otherwise the other ranks hang in dist.barrier().
    assert sorted(closed) == sorted([1001, 1002] * len(ep8_ipc.Ep8IpcViews.NAMES))
    assert barriers == [1]
    assert all(not aliases for aliases in views.aliases.values())

    views.close()
    assert sorted(closed) == sorted([1001, 1002] * len(ep8_ipc.Ep8IpcViews.NAMES))
    assert barriers == [1, 1]


def test_ipc_close_succeeds_without_error(monkeypatch) -> None:
    pytest.importorskip("torch")
    ep8_ipc = _load("ep8_ipc_ok", EP8 / "support" / "ep8_ipc.py")
    closed: list[int] = []
    barriers: list[int] = []

    class Driver:
        def close_view(self, alias: int) -> None:
            closed.append(alias)

    monkeypatch.setattr(ep8_ipc, "dist", type("D", (), {"barrier": staticmethod(lambda: barriers.append(1))}))
    views = _make_views(ep8_ipc, rank=1, world=2, driver=Driver())
    views.close()
    assert sorted(closed) == [1000] * len(ep8_ipc.Ep8IpcViews.NAMES)
    assert barriers == [1]


def test_ipc_open_failure_still_barriers_and_rolls_back(monkeypatch) -> None:
    pytest.importorskip("torch")
    ep8_ipc = _load("ep8_ipc_open", EP8 / "support" / "ep8_ipc.py")
    opened: list[int] = []
    closed: list[int] = []
    barriers: list[int] = []
    world = 3

    class Driver:
        def get_view(self, tensor):
            return dict(handle=b"h" * ep8_ipc.HANDLE_BYTES, base_addr=0, base_offset=0,
                        range_bytes=64, tensor_bytes=64, storage_bytes=64, handle_source=1)

        def open_view(self, handle):
            alias = 2000 + len(opened)
            opened.append(alias)
            if len(opened) == 2:
                raise RuntimeError("hipIpcOpenMemHandle: invalid device pointer")
            return alias

        def close_view(self, alias):
            closed.append(alias)

    def all_gather_object(out, local):
        for i in range(world):
            out[i] = {k: dict(v) for k, v in local.items()}

    monkeypatch.setattr(ep8_ipc, "get_driver", lambda: Driver())
    monkeypatch.setattr(ep8_ipc, "dist", type("D", (), {
        "all_gather_object": staticmethod(all_gather_object),
        "barrier": staticmethod(lambda: barriers.append(1)),
    }))

    with pytest.raises(RuntimeError, match="open_view failed"):
        ep8_ipc.Ep8IpcViews({n: object() for n in ep8_ipc.Ep8IpcViews.NAMES},
                            rank=0, world_size=world)

    assert barriers == [1], "peers would hang if the failing rank skipped the barrier"
    assert opened == [2000, 2001]
    assert closed == [2000], "the alias opened before the failure must be rolled back"


def test_maxrow_gate_policy_only_relaxes_official_code_arms() -> None:
    """The soft/hard split must never apply to Weave's own pull arm or an unknown arm."""
    sys.path.insert(0, str(EP8 / "support"))
    ref = _load("ep8_reference_gates", EP8 / "support" / "ep8_reference.py")
    classify, arm_of = ref._classify_per_rank, ref._arm_of_out_dir

    assert ref.REL_L2_GATE == 0.02
    assert ref.MAX_ROW_SOFT_GATE == 0.05
    assert ref.MAX_ROW_HARD_GATE == 0.10

    def entry(mr, rl=0.01, **kw):
        base = dict(rank=0, rel_l2=rl, max_row_rel_l2=mr, finite=True,
                    all_elements_checked=1, correct=True)
        base.update(kw)
        return base

    # Between the soft and hard gate: diagnostic for official arms, hard for everything else.
    for policy, expect_hard in (("hard", True), ("official_code_arm_maxrow_diagnostic", False)):
        hard, soft = classify([entry(0.06)], policy)
        assert bool(hard) is expect_hard, (policy, hard, soft)
        assert bool(soft) is not expect_hard

    # Above the hard gate, non-finite, errored, over rel_l2, or missing: always hard.
    for bad in (entry(0.11), entry(0.01, rl=0.03), entry(0.01, finite=False),
                entry(0.01, error="boom"), {}, None):
        for policy in ("hard", "official_code_arm_maxrow_diagnostic"):
            hard, soft = classify([bad], policy)
            assert hard and not soft, (policy, bad, hard, soft)

    # A clean rank passes under both policies.
    for policy in ("hard", "official_code_arm_maxrow_diagnostic"):
        hard, soft = classify([entry(0.04)], policy)
        assert not hard and not soft

    # Arm detection decides the policy: only three/official/home are relaxed.
    for name, expected in (("correctness_pull", "pull"), ("correctness_three", "three"),
                           ("post_correctness_official", "official"),
                           ("correctness_home", "home"), ("correctness_unknown", None),
                           ("whatever", None)):
        assert arm_of(name) == expected, name
        relaxed = expected in ref.OFFICIAL_CODE_ARMS
        assert relaxed is (expected in ("three", "official", "home"))


def test_cpu_generation_with_cuda_default_device() -> None:
    if os.name == "nt":
        pytest.skip("the Windows host torch/MKL installation aborts during import")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a ROCm device to reproduce init_dist's default CUDA device")
    bench = _load("bench_ep8", EP8 / "bench_ep8.py")
    spec = bench.ModelSpec(name="cpu_generation_test", hidden=128, intermediate=128,
                           experts=8, topk=1, route_file="unused.pt")
    torch.set_default_device("cuda")
    try:
        activation = bench.make_activation_cpu(2, 0, 128, 20261126, torch)
        generated = bench.generate_model_weights(spec, 0, 8, 20261126, torch, weight_device="cpu")
    finally:
        torch.set_default_device(None)
    assert activation.device.type == "cpu"
    assert all(value.device.type == "cpu" for value in generated.values() if torch.is_tensor(value))
