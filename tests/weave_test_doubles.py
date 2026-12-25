"""Torch-free test doubles for the Weave runtime selector / feature tracker.

The host that runs these unit tests has no usable PyTorch, so the doubles below
implement exactly the surface ``weave_moe/mega/features.py`` and
``weave_moe/mega/selector.py`` touch:

  * ``FakeVec``   - 1-D int32 staging vector (no ``scatter_add_``, so the pure
                    Python extraction path in ``features.py`` is exercised).
  * ``FakeTopK``  - 2-D (S, K) routing table supporting ``[:n]`` slicing.
  * ``FakeBuffer``- the subset of ``SymmBuffer`` the selector reads.
  * ``install``   - context manager putting a fake ``torch`` / ``torch.distributed``
                    into ``sys.modules`` for the duration of a test.

Nothing here imports torch, and nothing writes ``os.environ``.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence
from unittest import mock

MEGA_DIR = Path(__file__).resolve().parents[1] / "weave_moe" / "mega"
WEAVE_DIR = MEGA_DIR.parent
COST_DIR = WEAVE_DIR / "costmodel"
BACKENDS_DIR = WEAVE_DIR / "backends"
_PKG = "_weave_mega_test_pkg"
_LOAD_ORDER = ("costmodel", "config", "fingerprint", "features", "periodic", "selector",
               "costmodel_calibrate", "workload", "knobs", "precision")


def _stub_pkg(name: str, path: Path) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)]
    mod.__package__ = name
    sys.modules[name] = mod
    return mod


def _load_py(full: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(full, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    spec.loader.exec_module(mod)
    return mod


def load_mega() -> Dict[str, Any]:
    """Import the pure-Python mega/costmodel modules by path under a stub package (no ``_C``)."""
    if _PKG in sys.modules:
        pkg = sys.modules[_PKG]
        return {n: getattr(pkg, n) for n in tuple(_LOAD_ORDER) + ("hwmodel",) if hasattr(pkg, n)}
    pkg = _stub_pkg(_PKG, WEAVE_DIR)
    mega_pkg = _stub_pkg(f"{_PKG}.mega", MEGA_DIR)
    cost_pkg = _stub_pkg(f"{_PKG}.costmodel", COST_DIR)
    backends_pkg = _stub_pkg(f"{_PKG}.backends", BACKENDS_DIR)
    nv_pkg = _stub_pkg(f"{_PKG}.backends.nv", BACKENDS_DIR / "nv")
    pkg.mega = mega_pkg
    pkg.costmodel = cost_pkg
    # Load in dependency order: shared mega modules -> costmodel core -> periodic -> selector.
    mega_order = ("config", "fingerprint", "precision", "agreement", "features", "knobs", "workload")
    for name in mega_order:
        path = MEGA_DIR / f"{name}.py"
        if path.exists():
            mod = _load_py(f"{_PKG}.mega.{name}", path)
            setattr(mega_pkg, name, mod)
            if name in _LOAD_ORDER:
                setattr(pkg, name, mod)
    nv_pkg.kernel_base = _load_py(f"{_PKG}.backends.nv.kernel_base",
                                  BACKENDS_DIR / "nv" / "kernel_base.py")
    nv_pkg.v2 = _load_py(f"{_PKG}.backends.nv.v2", BACKENDS_DIR / "nv" / "v2.py")
    for name in ("tiles", "gemmcurve", "model", "calibrate", "selector", "explain"):
        path = COST_DIR / f"{name}.py"
        if path.exists():
            mod = _load_py(f"{_PKG}.costmodel.{name}", path)
            setattr(cost_pkg, name, mod)
    setattr(pkg, "costmodel", cost_pkg.model)
    setattr(pkg, "hwmodel", cost_pkg.model)
    setattr(pkg, "costmodel_calibrate", cost_pkg.calibrate)
    setattr(pkg, "selector", cost_pkg.selector)
    sys.modules[f"{_PKG}.hwmodel"] = cost_pkg.model
    sys.modules[f"{_PKG}.costmodel_calibrate"] = cost_pkg.calibrate
    sys.modules[f"{_PKG}.gemmcurve"] = cost_pkg.gemmcurve
    _measured = types.ModuleType(f"{_PKG}.measured")
    _measured.active = lambda loaded=None: False
    _measured.table_for = lambda loaded=None: None
    _measured.select = lambda *a, **k: None
    _measured.no_sample = lambda *a, **k: None
    _measured.unwrap = lambda m=None: (None, None, None)
    _measured.routing_summary = lambda *a, **k: None
    _measured.set_enabled = lambda *a, **k: None
    _measured.set_search_dirs = lambda *a, **k: None
    _measured.has_cpp_measured_selector = lambda *a, **k: False
    _measured.F_ROWS = 0
    sys.modules[f"{_PKG}.measured"] = _measured
    setattr(pkg, "measured", _measured)
    for name in ("periodic",):
        path = MEGA_DIR / f"{name}.py"
        if path.exists():
            mod = _load_py(f"{_PKG}.mega.{name}", path)
            setattr(mega_pkg, name, mod)
            setattr(pkg, name, mod)
    return {n: getattr(pkg, n) for n in tuple(_LOAD_ORDER) + ("hwmodel",) if hasattr(pkg, n)}


class FakeVec:
    """1-D int32 vector double (CPU, no scatter_add_ -> pure Python extract path)."""

    def __init__(self, n: int):
        self.data: List[int] = [0] * int(n)
        self.dtype = "int32"
        self.device = "cpu"
        self.is_cuda = False
        self.is_cpu = True

    def numel(self) -> int:
        return len(self.data)

    def zero_(self) -> "FakeVec":
        self.data = [0] * len(self.data)
        return self

    def copy_(self, src: Any, non_blocking: bool = False) -> "FakeVec":
        self.data = list(src.data if isinstance(src, FakeVec) else src)
        return self

    def tolist(self) -> List[int]:
        return list(self.data)

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self.data))
            assert step == 1
            return _FakeVecView(self, start, stop)
        return self.data[key]


class _FakeVecView:
    """In-place slice view over a ``FakeVec`` mirroring 1-D ``torch.Tensor`` slicing."""

    def __init__(self, parent: FakeVec, start: int, stop: int):
        self._parent = parent
        self._start = start
        self._stop = stop
        self.dtype = parent.dtype
        self.device = parent.device
        self.is_cuda = parent.is_cuda
        self.is_cpu = parent.is_cpu

    def numel(self) -> int:
        return self._stop - self._start

    def zero_(self) -> "_FakeVecView":
        for i in range(self._start, self._stop):
            self._parent.data[i] = 0
        return self

    def copy_(self, src: Any, non_blocking: bool = False) -> "_FakeVecView":
        vals = list(src.tolist() if hasattr(src, "tolist") else src)
        assert len(vals) == self.numel()
        self._parent.data[self._start:self._stop] = vals
        return self

    def tolist(self) -> List[int]:
        return list(self._parent.data[self._start:self._stop])


class FakeTopK:
    """2-D (S, K) int64 routing table double."""

    def __init__(self, rows: Sequence[Sequence[int]]):
        self.rows = [list(map(int, r)) for r in rows]
        self.dtype = "int64"
        self.device = "cpu"
        self.is_cuda = False

    @property
    def shape(self):
        return (len(self.rows), len(self.rows[0]) if self.rows else 0)

    def __getitem__(self, item):
        if isinstance(item, slice):
            return FakeTopK(self.rows[item])
        raise TypeError(item)

    def tolist(self) -> List[List[int]]:
        return [list(r) for r in self.rows]


class FakeGroup:
    def __init__(self, world: int, rank: int, tag: Any = None):
        self._world, self._rank, self.tag = int(world), int(rank), tag

    def size(self) -> int:
        return self._world

    def rank(self) -> int:
        return self._rank


class FakeBuffer:
    """Minimal SymmBuffer stand-in; hashable by identity so WeakKeyDictionary works."""

    def __init__(self, topk: Sequence[Sequence[int]], num_experts: int, world: int, rank: int,
                 hidden: int = 64, intermediate_hidden: int = 32, num_shared_experts: int = 0,
                 group: Optional[FakeGroup] = None):
        self.topk_idx = FakeTopK(topk)
        self.num_experts = int(num_experts)
        self.num_topk = self.topk_idx.shape[1]
        self.hidden = int(hidden)
        self.intermediate_hidden = int(intermediate_hidden)
        self.num_shared_experts = int(num_shared_experts)
        self.group = group if group is not None else FakeGroup(world, rank)

    def set_topk(self, topk: Sequence[Sequence[int]]) -> None:
        self.topk_idx = FakeTopK(topk)
        self.num_topk = self.topk_idx.shape[1]


class ControllableEvent:
    """Event double whose completion is driven explicitly by the test."""

    def __init__(self, complete_after_queries: int = 0):
        self.complete_after_queries = int(complete_after_queries)
        self.queries = 0
        self.syncs = 0
        self.recorded = 0
        self._done = True

    def record(self) -> None:
        self.recorded += 1
        self.queries = 0
        self._done = self.complete_after_queries <= 0

    def query(self) -> bool:
        self.queries += 1
        if not self._done and self.queries > self.complete_after_queries:
            self._done = True
        return self._done

    def synchronize(self) -> None:
        self.syncs += 1
        self._done = True


def make_fake_torch() -> types.ModuleType:
    torch = types.ModuleType("torch")
    torch.__path__ = []
    torch.int32 = "int32"
    torch.int64 = "int64"
    torch.zeros = lambda n, dtype=None, device=None, pin_memory=False: FakeVec(n)
    torch.empty = lambda n, dtype=None, device=None, pin_memory=False: FakeVec(n)
    dist = types.ModuleType("torch.distributed")
    dist.ReduceOp = types.SimpleNamespace(SUM="sum")

    def _unconfigured(*a, **k):
        raise AssertionError("fake torch.distributed.all_reduce was not configured")

    dist.all_reduce = _unconfigured
    dist.all_gather_object = all_gather_object_factory()
    torch.distributed = dist
    return torch


def all_gather_object_factory(plans: Optional[dict] = None, calls: Optional[list] = None):
    """Fake ``all_gather_object``; ``plans`` overrides what specific ranks contribute."""
    def _gather(out_list, obj, group=None):
        if calls is not None:
            calls.append(obj)
        world = int(group.size()) if group is not None else len(out_list)
        for r in range(world):
            out_list[r] = obj if plans is None else plans.get(r, obj)
    return _gather


@contextmanager
def install(all_reduce: Optional[Callable] = None, all_gather_object: Optional[Callable] = None):
    """Install fake ``torch`` / ``torch.distributed`` modules for the duration of a block."""
    torch = make_fake_torch()
    if all_reduce is not None:
        torch.distributed.all_reduce = all_reduce
    if all_gather_object is not None:
        torch.distributed.all_gather_object = all_gather_object
    with mock.patch.dict(sys.modules, {"torch": torch, "torch.distributed": torch.distributed}):
        yield torch


def fill_group_sum(v: Any, glob: Any, world: int, vec_len: int, tag_lanes: int = 3) -> None:
    """Model a real cross-rank SUM into a batched staging double.

    Every slot's feature region gets the group sum ``glob``; the trailing identity lanes
    (``features.TAG_LANES`` per slot) get ``world`` x the tag this rank staged, which is
    what a group whose ranks all register the same sites reduces to. Broadcasting ``glob``
    over the WHOLE buffer instead would overwrite the identity lanes with feature counts
    and trip the slot-identity guard. A single ``vec_len`` slice (``flush_slice``, lag=0)
    carries no identity lanes and just gets the group sum.

    The trailing ``world`` window-request lanes are per-rank (only rank r writes lane r,
    every other rank stages 0 there), so a real SUM leaves them exactly as staged;
    scaling them would request a window nobody asked for.
    """
    g = list(glob.data if hasattr(glob, "data") else glob)
    n = len(v.data)
    if n <= vec_len:
        v.copy_(g)
        return
    cap = n // (vec_len + tag_lanes)
    data = list(v.data)
    for i in range(cap):
        data[i * vec_len:(i + 1) * vec_len] = g
    for j in range(cap * vec_len, cap * (vec_len + tag_lanes)):
        data[j] *= world
    v.data = data


def global_routing_vec(features_mod: Any, buffers: Sequence[FakeBuffer],
                       token_counts: Sequence[int]) -> List[int]:
    """Sum the per-rank local routing vectors using the real extraction code path."""
    parts = []
    for rank, (buf, tokens) in enumerate(zip(buffers, token_counts)):
        vec = FakeVec(buf.num_experts + 2 * buf.group.size())
        features_mod.extract_routing_vec(buf, int(tokens), buf.num_experts,
                                         buf.group.size(), rank, vec)
        parts.append(vec.data)
    return [sum(col) for col in zip(*parts)]
