"""Astra Round 11 regressions: final closure of all 8 WS1 findings.

Every test is CPU-only (no GPU, no compiled ``_C``) and exercises the exact
counterexamples from ``astra_r11_audit.md``.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
import subprocess
import sys
import threading
import types
from pathlib import Path
from unittest import mock

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _lockstep_debug_mode(monkeypatch):
    """Opt this module into per-step cross-rank lockstep checking (debug mode).

    These regressions exercise the per-step lockstep protocol (every eager call
    exchanges mode/plan/S across ranks).  Since R15 that protocol is opt-in via
    ``WEAVE_LOCKSTEP_VERIFY=1``; the production default issues zero per-step
    collectives (see test_entry_overhead_contracts.py / test_amd_ep8_host_caching.py).
    Selectors read the flag at construction, and every test here builds its own.
    """
    monkeypatch.setenv("WEAVE_LOCKSTEP_VERIFY", "1")
PROFILES = ROOT / "weave_moe" / "costmodel" / "profiles"


# --------------------------------------------------------------------------- helpers
class ThreadDist:
    def __init__(self, world: int):
        self.world = int(world)
        self._bar = threading.Barrier(world)
        self._lock = threading.Lock()
        self._slots: list = [None] * world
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


def _group(world, rank):
    return types.SimpleNamespace(size=lambda: world, rank=lambda: rank)


def _run_threads(world, fn):
    results = [None] * world
    errors = [None] * world

    def worker(rank):
        try:
            results[rank] = fn(rank)
        except Exception as exc:  # noqa: BLE001
            errors[rank] = exc

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads), "a rank hung in a collective (desync)"
    return results, errors


def _broken(errors):
    return sum(1 for e in errors if isinstance(e, threading.BrokenBarrierError))


def _bits(x: float) -> str:
    return f"{struct.unpack('<Q', struct.pack('<d', float(x)))[0]:016x}"


# --------------------------------------------------------------------------- P0-1
def _amd_rank_runtime(rank, world, dist, tmp_path, *, H=256, I=128, E=16, K=2, cap=16):
    from weave_moe.backends.amd.runtime import AMDEP8Runtime, Gfx942Ep8Buffer

    fp8 = getattr(torch, "float8_e4m3fnuz", torch.float8_e4m3fn)
    inner = object.__new__(Gfx942Ep8Buffer)
    inner.device = torch.device("cpu")
    inner.num_max_tokens_per_rank = cap
    inner.hidden, inner.num_topk, inner.num_experts = H, K, E
    inner.intermediate_hidden = I
    inner.model_name = "m"
    inner.x = torch.zeros((cap, H), dtype=fp8)
    inner.x_sf = torch.zeros((cap, H // 128), dtype=torch.float32)
    inner.topk_idx = torch.zeros((cap, K), dtype=torch.int32)
    inner.topk_weights = torch.zeros((cap, K), dtype=torch.float32)
    inner.group = _group(world, rank)
    inner.last_selection = None
    co = tmp_path / f"r{rank}.co"
    co.write_bytes(b"\x7fELF fake")
    artifact = {"co": str(co), "co_sha256": hashlib.sha256(co.read_bytes()).hexdigest(), "abi": "ep8-800B-v1",
                "symbol": "weave_ep8_entry"}
    inner.prebuilt = {(): artifact}
    registry = types.SimpleNamespace(resolve_manual=lambda model, env: artifact,
                                     resolve_profile=lambda *a: None,
                                     ensure=lambda *a, **k: artifact)
    inner.registry = registry
    rt = object.__new__(AMDEP8Runtime)
    rt.rank, rt.world = rank, world
    rt.group = _group(world, rank)
    rt.dist = dist
    rt.bench = types.SimpleNamespace(DEFAULT_SYMBOL="weave_ep8_entry")
    rt.buffer = inner
    rt.registry = registry
    rt.spec = types.SimpleNamespace(experts=E, intermediate=I, hidden=H)
    rt._artifact_cache = {}
    rt._entry_cache = {}
    rt._profile_path_cache = {}
    rt._artifact_generation = 0
    rt._collective_key = None
    inner._runtime = rt
    return inner, rt, artifact


def _prebuilt_prepare(tmp_path, case):
    world = 8
    dist = ThreadDist(world)
    weights_calls: list = []

    def call(rank):
        _inner, rt, artifact = _amd_rank_runtime(rank, world, dist, tmp_path)

        def hook(l1, l2):
            weights_calls.append(rank)
            raise AssertionError("_weights was reached before the unified rejection")

        rt._weights = hook
        H, I, E = 256, 128, 16
        tokens = 0 if (case == "zero_token" and rank == 1) else 8
        y = torch.empty((tokens, H), dtype=torch.bfloat16)
        l1 = (torch.zeros((E // 8, 2 * I, H), dtype=torch.uint8),
              torch.ones((E // 8, 2 * I // 128, H // 128), dtype=torch.float32))
        l2 = (torch.zeros((E // 8, H, I), dtype=torch.uint8),
              torch.ones((E // 8, H // 128, I // 128), dtype=torch.float32))
        sel = types.SimpleNamespace(variant="v", config=None, source="explicit")
        art = {} if (case == "malformed_artifact" and rank == 1) else artifact
        err = None
        if case == "local_error" and rank == 1:
            err = "ValueError: local staging failed"
        try:
            rt.prepare(y, l1, l2, sel, artifact=art, local_error=err)
            return "ok"
        except RuntimeError as exc:
            return str(exc)

    with mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        results, errors = _run_threads(world, call)
    return dist, results, errors, weights_calls


@pytest.mark.parametrize("case", ["malformed_artifact", "zero_token", "local_error"])
def test_p0_1_prebuilt_path_rejects_uniformly_before_weights(tmp_path, case):
    dist, results, errors, weights_calls = _prebuilt_prepare(tmp_path, case)
    assert errors == [None] * 8, errors
    assert _broken(errors) == 0
    assert all(isinstance(r, str) and r != "ok" for r in results), results
    assert weights_calls == [], "a rank reached _weights before the uniform rejection"
    assert dist.counts == [1] * 8, dist.counts
    if case == "zero_token":
        assert all("empty local token ranks" in r for r in results), results
    else:
        assert all("rejected on all ranks" in r for r in results), results


def test_p0_1_ops_defers_tokens_uniform_error_into_amd_runtime(tmp_path):
    from weave_moe import ops
    from weave_moe.mega.config import COMPILED_DEFAULT_CONFIG

    world = 8
    dist = ThreadDist(world)
    inners, bases = [], []
    for r in range(world):
        inner, _rt, _art = _amd_rank_runtime(r, world, dist, tmp_path)
        inners.append(inner)
        bases.append(ops.BaseSymmBuffer(inner, "gfx942", "fp8xfp8"))
    H, I, E, K = 256, 128, 16, 2
    l1 = (torch.zeros((E // 8, 2 * I, H), dtype=torch.uint8),
          torch.ones((E // 8, 2 * I // 128, H // 128), dtype=torch.float32))
    l2 = (torch.zeros((E // 8, H, I), dtype=torch.uint8),
          torch.ones((E // 8, H // 128, I // 128), dtype=torch.float32))

    def fake_dispatch(y, l1w, l2w, sym_buffer, mma_type, **kwargs):
        inner = sym_buffer._inner
        selection = types.SimpleNamespace(variant="v", config=None, source="explicit")
        # Drive the AMD runtime's unified first-round status exchange directly with the
        # deferred local error the public entry put into kwargs.
        return inner.runtime.prepare(
            y, l1w, l2w, selection, artifact=inner.prebuilt[()],
            local_error=kwargs.get("_amd_local_error"))

    def call(rank):
        y = torch.empty((8, H), dtype=torch.bfloat16)
        x = torch.randn((8, H), dtype=torch.bfloat16)
        idx = torch.zeros((8, K), dtype=torch.int64)
        tw = torch.ones((8, K), dtype=torch.float32)
        error = None
        try:
            ops.weave_mega_moe(
                y, l1, l2, sym_buffer=bases[rank], mma_type="fp8xfp8",
                hidden_states=x, topk_idx=idx, topk_weights=tw,
                tokens_uniform=False,
                num_global_tokens=None if rank == 1 else 64,
                is_capturing=False, config=COMPILED_DEFAULT_CONFIG, site=0)
        except RuntimeError as exc:
            error = str(exc)
        return error

    with mock.patch.object(ops, "_MEGA_DISPATCH", fake_dispatch), \
            mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        results, errors = _run_threads(world, call)
    assert errors == [None] * world, errors
    assert _broken(errors) == 0
    # Every rank joined the runtime status exchange (one collective each) and all
    # rejected with rank 1's deferred tokens_uniform ValueError.
    assert dist.counts == [1] * world, dist.counts
    assert all(isinstance(r, str) and "rejected on all ranks" in r for r in results), results
    assert all("tokens_uniform=False requires an explicit num_global_tokens" in r
               for r in results), results


_MODERN_DOC = None


def _modern_explain_doc():
    global _MODERN_DOC
    if _MODERN_DOC is None:
        proc = subprocess.run(
            [sys.executable, "-m", "weave_moe.cli", "explain", "--model", "qwen3.5-35b",
             "--hw-id", "sm103_nvidia_b300_148sm_ep2", "--ep", "2", "--tokens", "1024",
             "--routing", "zipf:1.2", "--json"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=180)
        assert proc.returncode == 0, (proc.stdout, proc.stderr)
        _MODERN_DOC = json.loads(proc.stdout)
    return json.loads(json.dumps(_MODERN_DOC))


def _guard_module():
    spec = importlib.util.spec_from_file_location(
        "guard_r11", ROOT / "tools" / "ci" / "guard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _minimal_guard_root(tmp_path):
    root = tmp_path / "repo"
    for d in ("csrc", "integrations", "tests", "tools", "weave_moe",
              "tests/fixtures", "tools/ci"):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "README.md").write_text("x\n", encoding="utf-8")
    return root


def _write_fake_dist(dist_dir, *, sdist_profiles=None, include_pyi=True,
                     extra_wheel=(), extra_sdist=()):
    import tarfile
    import zipfile
    from tools.ci import verify_dist as vd

    dist_dir.mkdir(parents=True, exist_ok=True)
    req_profiles = [Path(n).name for n in vd.REQUIRED_WHEEL
                    if "/costmodel/profiles/" in n and n.endswith(".json")]
    profiles = sorted(Path(n).name for n in vd.AUTHORITATIVE_PROFILES)
    assert len(profiles) == 39
    assert all(name in profiles for name in req_profiles)
    dist_info = "weave_moe-0.0.0.dist-info"
    whl_entries = {}
    for rel in vd.REQUIRED_WHEEL:
        if rel == "weave_moe/_C.pyi" and not include_pyi:
            continue
        whl_entries[rel] = b""
    for rel in vd.REQUIRED_CORE_MODULES:
        whl_entries[rel] = b""
    for rel in vd.REQUIRED_TRACE_HEADERS:
        whl_entries[rel] = b""
    for name in profiles:
        whl_entries[f"weave_moe/costmodel/profiles/{name}"] = b"{}"
    whl_entries[f"{dist_info}/entry_points.txt"] = b"[console_scripts]\n"
    for name, payload in extra_wheel:
        whl_entries[name] = payload
    whl_path = dist_dir / "weave_moe-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(whl_path, "w") as zf:
        for name, payload in whl_entries.items():
            zf.writestr(name, payload)

    root = "weave_moe-0.1.0"
    sd_prof = profiles if sdist_profiles is None else list(sdist_profiles)
    sd_entries = {
        "setup.py": b"", "pyproject.toml": b"", "MANIFEST.in": b"",
        "LICENSE": b"", "NOTICE": b"",
        "csrc/common/routing_cost_core.hpp": b"",
        "weave_moe/ops.py": b"",
        "tools/ci/generate_pyi.py": b"",
    }
    for rel in vd.REQUIRED_CORE_MODULES:
        sd_entries[rel] = b""
    for rel in vd.REQUIRED_TRACE_HEADERS:
        sd_entries[rel] = b""
    for name in sd_prof:
        sd_entries[f"weave_moe/costmodel/profiles/{name}"] = b"{}"
    for name, payload in extra_sdist:
        sd_entries[name] = payload
    sd_path = dist_dir / "weave_moe-0.1.0.tar.gz"
    with tarfile.open(sd_path, "w:gz") as tf:
        for name, payload in sd_entries.items():
            import io
            info = tarfile.TarInfo(f"{root}/{name}")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    return profiles
