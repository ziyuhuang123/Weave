"""The gfx942 EP8 host path must not re-hash / re-parse files on every launch.

``AMDEP8Runtime.prepare`` runs once per ``weave_mega_moe`` call.  It used to

  * call ``PersistentLauncherPool.get``, which SHA256s the *whole* code object on
    every call (``weave_moe/backends/amd/ep8_runtime.py``), and
  * for a cost-model selection, re-open and ``json.load`` the whole op profile to
    find out whether it carries a machine-local ``.co`` (``_profile_has_variant_artifact``).

Both answers only change when the underlying file changes.  These tests drive the
real ``prepare`` with torch-free doubles (no ROCm device needed) and count the file
work, so the per-launch cost is pinned rather than assumed.
"""
from __future__ import annotations

import hashlib
import json
import sys
import types
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def ep8():
    from weave_moe.backends.amd import runtime
    return runtime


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

    def is_inference(self):
        return False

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
    rt._profile_path_cache = {}
    rt._weight_cache = OrderedDict()
    rt._weight_refs = {}
    rt._weight_generation = 0
    rt.trust_weight_generation = False
    rt._artifact_generation = 0
    rt._barrier_token = None
    rt.last_artifact = None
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
    # Per-launch device work must still happen every time; kernarg upload is
    # cached via strong references until entry/context changes.
    assert rt.bench.zero_calls == 20
    assert rt.bench.alloc_calls == 1
    assert rt.pool.kernarg_calls == 1

    # A rebuilt code object (different size/mtime) must be picked up, with the
    # registry handing out the matching new record as it would after a rebuild.
    first_size = co.stat().st_size
    co.write_bytes(b"\xb6" * 8192)
    rt.buffer.prebuilt[()]["co_sha256"] = hashlib.sha256(co.read_bytes()).hexdigest()
    rt.prepare(y, l1, l2, sel)
    assert rt.pool.get_calls == 2
    assert rt.pool.kernarg_calls == 2
    assert rt.pool.bytes_hashed == first_size + co.stat().st_size


def test_stale_artifact_sha_is_still_rejected(ep8, monkeypatch, tmp_path):
    rt, y, l1, l2, co, artifact = _runtime(ep8, monkeypatch, tmp_path)
    sel = _Selection()
    rt.prepare(y, l1, l2, sel)
    # The file changed on disk while the caller still holds the old artifact record:
    # round-1 on-disk SHA256 verification catches it before launching.
    co.write_bytes(b"\xb6" * 8192)
    with pytest.raises(RuntimeError, match="SHA256 mismatch|launcher code-object SHA differs"):
        rt.prepare(y, l1, l2, sel)


def test_production_published_steady_state_issues_zero_collectives_and_zero_disk_sha(
        ep8, monkeypatch, tmp_path):
    """Production AMD EP8 steady state (WEAVE_LOCKSTEP_VERIFY=0) must issue zero
    per-step all_gather_object collectives, zero stat() calls and zero disk SHA256 reads."""
    rt, y, l1, l2, co, artifact = _runtime(ep8, monkeypatch, tmp_path)
    rt._published = {}
    rt._published_prebuilt = {}
    rt._fast_entry_cache = {}
    rt._lockstep_verify = False
    sel = _Selection()

    # Cold step 1 runs the full 3-collective resolution + 1 launcher pool load.
    rt.prepare(y, l1, l2, sel)
    assert rt.dist.gathers == 3
    assert rt.pool.get_calls == 1

    # Steady-state steps 2..20 must reuse published artifact + fast launcher handle
    # with ZERO collectives, ZERO disk SHA256 hashing and ZERO stat() on the .co file.
    sha_calls = 0
    orig_sha = hashlib.sha256

    def counting_sha(*a, **kw):
        nonlocal sha_calls
        sha_calls += 1
        return orig_sha(*a, **kw)

    monkeypatch.setattr(ep8.hashlib, "sha256", counting_sha)
    gathers_before = rt.dist.gathers
    for _ in range(19):
        rt.prepare(y, l1, l2, sel)
    assert rt.dist.gathers == gathers_before, "steady state must issue 0 all_gather_object"
    assert sha_calls == 0, "steady state must issue 0 disk SHA256 hashes"
    assert rt.pool.get_calls == 1
    assert rt.bench.zero_calls == 20
    assert rt.pool.kernarg_calls == 1

    # Invalidation forces the next step back through the full 3-collective cold path
    # and re-installs the kernarg packet.
    rt.invalidate_artifact_cache()
    rt.prepare(y, l1, l2, sel)
    assert rt.dist.gathers == gathers_before + 3
    assert rt.pool.kernarg_calls == 2

    # Debug opt-in (WEAVE_LOCKSTEP_VERIFY=1) runs 3 collectives on every step.
    rt._lockstep_verify = True
    gathers_dbg = rt.dist.gathers
    rt.prepare(y, l1, l2, sel)
    assert rt.dist.gathers == gathers_dbg + 3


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


def test_legacy_research_scripts_are_not_shipped_in_repo():
    gfx = ROOT / "weave_moe" / "include" / "amd" / "gfx942"
    for rel in ("ep8/bench_ep8.py", "ep8/bench_race_ep8.py", "ep8/soak_race_ep8.py",
                "ep8/make_real_routes.py", "ep16/host/run_turbo512_vs_rccl.py"):
        assert not (gfx / rel).exists(), rel
    assert (gfx / "ep8" / "make_route.py").is_file()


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


@dataclass(frozen=True)
class _FastSelection:
    source: str = "compiled_default"
    variant: object = None
    profile_path: object = None
    config: object = None


def _fast_runtime(ep8, monkeypatch, tmp_path):
    rt, y, l1, l2, _co, artifact = _runtime(ep8, monkeypatch, tmp_path)
    rt._published = {}
    rt._published_prebuilt = {}
    rt._fast_entry_cache = {}
    rt._lockstep_verify = False
    return rt, y, l1, l2, artifact


def test_hwmodel_metadata_changes_reuse_same_config(ep8, monkeypatch, tmp_path):
    from dataclasses import replace
    from weave_moe.costmodel.selector import Selection
    from weave_moe.mega.config import WeaveConfig

    rt, y, l1, l2, _ = _fast_runtime(ep8, monkeypatch, tmp_path)
    sel = Selection(config=WeaveConfig(), source="hwmodel", profile_path="h",
                    variant="v", features_age=1, sample_step=3, predicted_us=100.)
    rt.prepare(y, l1, l2, sel)
    original = rt._resolve
    misses = []

    def resolve(s, *a, **kw):
        misses.append(s)
        return original(s, *a, **kw)

    monkeypatch.setattr(rt, "_resolve", resolve)
    fresh = replace(sel, features_age=0, sample_step=4, predicted_us=81.)
    rt.prepare(y, l1, l2, fresh)
    assert not misses
    assert rt._selection is fresh
    assert rt.bench.zero_calls == 2
    for change in (dict(variant="u"), dict(profile_path="h2"),
                   dict(config=WeaveConfig()), dict(source="explicit")):
        other = replace(fresh, **change)
        rt.prepare(y, l1, l2, other)
        assert misses.pop() is other
        fresh = other


def test_fast_prepare_state_hits_and_invalidates_safely(ep8, monkeypatch, tmp_path):
    """Steady-state fast prepare skips validation/resolve but catches shape/version/inference changes."""
    rt, y, l1, l2, _artifact = _fast_runtime(ep8, monkeypatch, tmp_path)
    sel = _FastSelection(config=_Config("default"))

    rt.prepare(y, l1, l2, sel)
    assert rt._fast_prepare_state is not None
    assert rt.bench.zero_calls == 1
    assert rt.dist.gathers == 3

    # Steady-state calls must hit the fast path without calling _validate_io or _weights.
    validate_calls = 0
    orig_val = rt._validate_io

    def counting_val(*a, **kw):
        nonlocal validate_calls
        validate_calls += 1
        return orig_val(*a, **kw)

    monkeypatch.setattr(rt, "_validate_io", counting_val)
    for _ in range(5):
        rt.prepare(y, l1, l2, sel)
    assert validate_calls == 0
    assert rt.bench.zero_calls == 6

    # Weight version bump must miss the fast path and re-run validation + shuffle.
    l1[0]._version += 1
    rt.prepare(y, l1, l2, sel)
    assert validate_calls == 1
    assert rt.bench.alloc_calls == 2

    # Output tensor pointer change must miss the fast path.
    y2 = _Tensor((8, 2048), y.dtype, y.device, 5555)
    rt.prepare(y2, l1, l2, sel)
    assert validate_calls == 2
    assert rt.bench.alloc_calls == 3

    # Inference tensor without trust_weight_generation must not populate fast path.
    rt._fast_prepare_state = None
    l1[0].is_inference = lambda: True
    monkeypatch.setattr(rt, "_content_fingerprint", staticmethod(lambda _t: "fp"))
    rt.prepare(y2, l1, l2, sel)
    assert rt._fast_prepare_state is None


def test_prebuilt_detour_restores_live_context_and_kernarg(ep8, monkeypatch, tmp_path):
    rt, y, l1, l2, artifact = _fast_runtime(ep8, monkeypatch, tmp_path)
    alloc = rt.bench.allocate_ep8_general

    def allocate(**kwargs):
        ctx = alloc(**kwargs)
        ctx["full_kernarg"] = bytearray(800)
        return ctx

    uploads = []
    set_kernarg = rt.pool.set_kernarg

    def record(entry, kernarg):
        uploads.append(kernarg)
        set_kernarg(entry, kernarg)

    monkeypatch.setattr(rt.bench, "allocate_ep8_general", allocate)
    monkeypatch.setattr(rt.pool, "set_kernarg", record)
    sel = _FastSelection(config=_Config("default"))
    y_b = _Tensor((8, 2048), y.dtype, y.device, 5555)
    rt.prepare(y, l1, l2, sel)
    assert rt._fast_prepare_state is not None
    ctx_a, key_a = rt._ctx, rt._ctx_key
    rt.prepare(y_b, l1, l2, sel, artifact=dict(artifact))
    ctx_b = rt._ctx
    assert ctx_b is not ctx_a and ctx_b["final_output"] is y_b
    assert uploads[-1] is ctx_b["full_kernarg"]
    rt.prepare(y, l1, l2, sel)
    assert rt._ctx is not ctx_b and rt._ctx_key == key_a
    assert rt._ctx["final_output"] is y
    assert rt._last_kernarg_state[2] is rt._ctx["full_kernarg"]
    assert uploads[-1] is rt._ctx["full_kernarg"]


def test_validation_error_invalidates_fast_prepare_state(ep8, monkeypatch, tmp_path):
    rt, y, l1, l2, artifact = _fast_runtime(ep8, monkeypatch, tmp_path)
    sel = _FastSelection(config=_Config("default"))
    rt.prepare(y, l1, l2, sel)
    bad_y = _Tensor((8, 2048), "f32", y.device, 6666)
    with pytest.raises(RuntimeError, match="launch rejected"):
        rt.prepare(bad_y, l1, l2, sel, artifact=dict(artifact))
    assert rt._fast_prepare_state is None


def test_output_only_detour_reuses_an_abi_aware_context(ep8, monkeypatch, tmp_path):
    rt, y, l1, l2, artifact = _fast_runtime(ep8, monkeypatch, tmp_path)
    sel = _FastSelection(config=_Config("default"))
    other = _Tensor((8, 2048), y.dtype, y.device, 8008)
    allocate = rt.bench.allocate_ep8_general

    @dataclass(frozen=True)
    class Output:
        final_output: int

        def pack(self):
            return self.final_output.to_bytes(8, "little")

    def build(**kwargs):
        ctx = allocate(**kwargs)
        out = kwargs["final_output"]
        ov1 = Output(out.data_ptr())
        ctx.update(t_local=out.size(0), output_storage=out, common_ov1={}, ov1_full=ov1,
                   non_ipc_zero_tensors=[out], full_kernarg=bytes(792) + ov1.pack(),
                   extension=types.SimpleNamespace(pack_with_ck=lambda: bytes(792)))
        return ctx

    rt.ep8_overlap_abi = types.SimpleNamespace(Ov1Extension=Output)
    monkeypatch.setattr(rt.bench, "allocate_ep8_general", build)
    rt.prepare(y, l1, l2, sel)
    original = rt._ctx
    for out, supplied in [(other, artifact), (y, None), (other, None)]:
        rt.prepare(out, l1, l2, sel, artifact=supplied)
        assert rt._ctx is original and original["final_output"] is out
        assert rt._last_kernarg_state[2] is original["full_kernarg"]
        assert original["full_kernarg"][-8:] == out.data_ptr().to_bytes(8, "little")
    assert rt.bench.alloc_calls == 1 and rt.bench.zero_calls == 4
    l1[0]._version += 1
    rt.prepare(y, l1, l2, sel)
    assert rt.bench.alloc_calls == 2
