"""The gfx942 EP8 host path must not re-hash / re-parse files on every launch.

``AMDEP8Runtime.prepare`` runs once per ``weave_mega_moe`` call.  It used to

  * call ``PersistentLauncherPool.get``, which SHA256s the *whole* code object on
    every call (``bench_ep8.py:955-958``), and
  * for a cost-model selection, re-open and ``json.load`` the whole op profile to
    find out whether it carries a machine-local ``.co`` (``_profile_has_variant_artifact``).

Both answers only change when the underlying file changes.  These tests drive the
real ``prepare`` with torch-free doubles (no ROCm device needed) and count the file
work, so the per-launch cost is pinned rather than assumed.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MEGA = ROOT / "weave_moe" / "mega"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def ep8(monkeypatch):
    package = types.ModuleType("amd_host_cache_test")
    package.__path__ = [str(MEGA)]
    monkeypatch.setitem(sys.modules, "amd_host_cache_test", package)
    _load("amd_host_cache_test.amd_co", MEGA / "amd_co.py")
    _load("amd_host_cache_test.config", MEGA / "config.py")
    return _load("amd_host_cache_test.amd_ep8", MEGA / "amd_ep8.py")


class _Tensor:
    def __init__(self, shape, dtype, device, ptr):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self.ndim = len(self.shape)
        self._ptr = ptr
        self._version = 0

    def is_contiguous(self):
        return True

    def size(self, i):
        return self.shape[i]

    def data_ptr(self):
        return self._ptr

    def view(self, dtype):
        return self

    def contiguous(self):
        return self


def _fake_torch(monkeypatch):
    torch = types.ModuleType("torch")
    torch.__path__ = []
    torch.bfloat16 = "bf16"
    torch.float32 = "f32"
    torch.uint8 = "u8"
    torch.int32 = "i32"
    torch.float8_e4m3fnuz = "fp8fnuz"
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


class _Pool:
    """Counts code-object hashing the way PersistentLauncherPool.get does."""

    def __init__(self):
        self.get_calls = 0
        self.bytes_hashed = 0
        self.kernarg_calls = 0
        self.force_sha = None

    def get(self, co_path, symbol):
        self.get_calls += 1
        payload = Path(co_path).read_bytes()
        self.bytes_hashed += len(payload)
        sha = self.force_sha or hashlib.sha256(payload).hexdigest()
        return {"co_sha256": sha, "symbol": symbol, "packet": None}

    def set_kernarg(self, entry, kernarg):
        self.kernarg_calls += 1


class _Bench:
    DEFAULT_SYMBOL = "megakernel"

    def __init__(self):
        self.alloc_calls = 0
        self.zero_calls = 0
        self.last_kwargs = None

    def shuffle_weight_16x16(self, w):
        return w

    def allocate_ep8_general(self, **kwargs):
        self.alloc_calls += 1
        self.last_kwargs = kwargs
        return {"full_kernarg": b"\0" * 800, "final_output": kwargs["final_output"],
                "error": None, "zero_sync_only": self._zero}

    def _zero(self, in_stream=False):
        self.zero_calls += 1


class _Registry:
    def __init__(self, artifact):
        self.artifact = artifact
        self.profile_calls = 0
        self.manual_calls = 0

    def resolve_profile(self, path, variant):
        self.profile_calls += 1
        return dict(self.artifact)

    def resolve_manual(self, model, env):
        self.manual_calls += 1
        return dict(self.artifact)


class _Dist:
    def __init__(self, world):
        self.world = world
        self.gathers = 0

    def all_gather_object(self, out, value, group=None):
        self.gathers += 1
        for i in range(len(out)):
            out[i] = value


class _Config:
    def __init__(self, key="default"):
        self._key = key

    def to_env_dict(self):
        return {}

    def cache_key(self):
        return self._key


class _Selection:
    def __init__(self, source="compiled_default", variant=None, profile_path=None, key="default"):
        self.source = source
        self.variant = variant
        self.profile_path = profile_path
        self.config = _Config(key)


def _runtime(ep8, monkeypatch, tmp_path, co_bytes=b"\xa5" * 4096):
    torch = _fake_torch(monkeypatch)
    co = tmp_path / "kernel.co"
    co.write_bytes(co_bytes)
    sha = hashlib.sha256(co_bytes).hexdigest()
    artifact = {"co": str(co), "symbol": "megakernel", "co_sha256": sha,
                "abi": "ep8-800B-v1", "name": "auto"}
    device = "cuda:0"
    spec = types.SimpleNamespace(experts=256, topk=8, hidden=2048, intermediate=512,
                                 name="model")
    buffer = types.SimpleNamespace(
        num_max_tokens_per_rank=64, hidden=2048, device=device, model_name="model",
        spec=spec, prebuilt={(): dict(artifact)},
        x=_Tensor((64, 2048), torch.float8_e4m3fnuz, device, 1000),
        x_sf=_Tensor((64, 16), torch.float32, device, 2000),
        topk_idx=_Tensor((64, 8), torch.int32, device, 3000),
        topk_weights=_Tensor((64, 8), torch.float32, device, 4000))
    rt = object.__new__(ep8.AMDEP8Runtime)
    rt.buffer = buffer
    rt.group = object()
    rt.rank = 0
    rt.world = 8
    rt.spec = spec
    rt.bench = _Bench()
    rt.registry = _Registry(artifact)
    rt.dist = _Dist(8)
    rt.arena = None
    rt.expert_map = None
    rt.abi = None
    rt.ep8_overlap_abi = None
    rt.pool = _Pool()
    rt._ctx = None
    rt._ctx_key = None
    rt._entry = None
    rt._artifact = None
    rt._selection = None
    rt._weight_key = None
    rt._ck_weights = None
    rt._collective_key = None
    rt._artifact_cache = {}
    rt._entry_cache = {}
    rt._profile_probe_cache = {}
    y = _Tensor((8, 2048), torch.bfloat16, device, 5000)
    l1 = (_Tensor((32, 1024, 2048), torch.uint8, device, 6000),
          _Tensor((32, 8, 16), torch.float32, device, 7000))
    l2 = (_Tensor((32, 2048, 512), torch.uint8, device, 8000),
          _Tensor((32, 16, 4), torch.float32, device, 9000))
    return rt, y, l1, l2, co, artifact


def test_launcher_code_object_is_hashed_once_not_once_per_launch(ep8, monkeypatch, tmp_path):
    rt, y, l1, l2, co, artifact = _runtime(ep8, monkeypatch, tmp_path)
    sel = _Selection()
    for _ in range(20):
        rt.prepare(y, l1, l2, sel)
    assert rt.pool.get_calls == 1
    assert rt.pool.bytes_hashed == co.stat().st_size
    # Per-launch device work must still happen every time.
    assert rt.bench.zero_calls == 20
    assert rt.bench.alloc_calls == 1
    assert rt.pool.kernarg_calls == 20

    # A rebuilt code object (different size/mtime) must be picked up, with the
    # registry handing out the matching new record as it would after a rebuild.
    first_size = co.stat().st_size
    co.write_bytes(b"\xb6" * 8192)
    rt.buffer.prebuilt[()]["co_sha256"] = hashlib.sha256(co.read_bytes()).hexdigest()
    rt.prepare(y, l1, l2, sel)
    assert rt.pool.get_calls == 2
    assert rt.pool.bytes_hashed == first_size + co.stat().st_size


def test_stale_artifact_sha_is_still_rejected(ep8, monkeypatch, tmp_path):
    rt, y, l1, l2, co, artifact = _runtime(ep8, monkeypatch, tmp_path)
    sel = _Selection()
    rt.prepare(y, l1, l2, sel)
    # The file changed but the caller still holds the old artifact record.
    co.write_bytes(b"\xb6" * 8192)
    with pytest.raises(RuntimeError, match="launcher code-object SHA differs"):
        rt.prepare(y, l1, l2, sel)


def test_costmodel_profile_json_is_parsed_once_not_once_per_launch(ep8, monkeypatch, tmp_path):
    rt, y, l1, l2, co, artifact = _runtime(ep8, monkeypatch, tmp_path)
    profile = tmp_path / "op.json"
    profile.write_text(json.dumps({"method": {"amd_artifacts": {"auto": {"co": str(co)}}}}),
                       encoding="utf-8")
    probes = []
    original = ep8.AMDEP8Runtime._profile_has_variant_artifact

    def counting(path, variant):
        probes.append((path, variant))
        return original(path, variant)

    monkeypatch.setattr(ep8.AMDEP8Runtime, "_profile_has_variant_artifact",
                        staticmethod(counting))
    sel = _Selection(source="costmodel", variant="auto", profile_path=str(profile))
    for _ in range(20):
        rt.prepare(y, l1, l2, sel)
    assert len(probes) == 1
    assert rt.registry.profile_calls == 1
    assert rt.pool.get_calls == 1
    assert rt.bench.zero_calls == 20

    # Editing the profile must invalidate the cached answer.
    profile.write_text(json.dumps({"method": {"amd_artifacts": {}}}), encoding="utf-8")
    rt.prepare(y, l1, l2, sel)
    assert len(probes) == 2


def test_missing_profile_is_not_cached_as_a_permanent_answer(ep8, monkeypatch, tmp_path):
    rt, y, l1, l2, co, artifact = _runtime(ep8, monkeypatch, tmp_path)
    missing = tmp_path / "absent.json"
    sel = _Selection(source="costmodel", variant="auto", profile_path=str(missing))
    rt.prepare(y, l1, l2, sel)
    assert rt._profile_probe_cache == {}
    missing.write_text(json.dumps({"method": {"amd_artifacts": {"auto": {"co": str(co)}}}}),
                       encoding="utf-8")
    rt.prepare(y, l1, l2, sel)
    assert rt.registry.profile_calls == 1
