"""Astra Round 4 regressions (part 2): AMD weight cache, lockstep resolve, graph bucket, guard, rows ABI."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _plan(hwid: str, ep: int, kb: str, mma: str = "fp8xfp4"):
    from weave_moe.costmodel import explain as ex, model as cm
    from weave_moe.mega import planload as pl
    from weave_moe.mega.config import get_startup_env

    class _Buf:
        num_experts, num_topk = 256, 8
        hidden, intermediate_hidden = 2048, 512
        num_shared_experts, num_max_tokens_per_rank = 0, 128
        group = types.SimpleNamespace(size=staticmethod(lambda e=ep: e))

    hw = ex._fingerprint_from_l0(json.loads(cm.resolve_hw_profile_path(hwid).read_text()), ep)
    loaded, _ = pl.hwmodel_plan(get_startup_env(), hw, _Buf(), mma, kb, threading.Lock(), {})
    return loaded


# --------------------------------------------- A7: AMD inference-tensor stale weight cache
def _amd_runtime_double(torch, *, experts=8, hidden=256, inter=128):
    from collections import OrderedDict

    from weave_moe.backends.amd.runtime import AMDEP8Runtime

    class _Bench:
        def __init__(self):
            self.calls = 0

        def shuffle_weight_16x16(self, w):
            self.calls += 1
            return w.clone()

    rt = AMDEP8Runtime.__new__(AMDEP8Runtime)
    rt.spec = types.SimpleNamespace(experts=experts, hidden=hidden, intermediate=inter)
    rt.buffer = types.SimpleNamespace(device=torch.device("cpu"))
    rt.bench = _Bench()
    rt._weight_key = None
    rt._ck_weights = None
    rt._ctx_key = None
    rt._weight_cache = OrderedDict()
    rt._weight_refs = {}
    rt._weight_generation = 0
    rt.trust_weight_generation = False
    return rt


def test_inference_tensor_inplace_copy_never_returns_stale_shuffled_bytes():
    """The exact P0-12 repro: randn under inference_mode, then in-place copy_()."""
    torch = pytest.importorskip("torch")
    epr, hidden, inter = 4, 256, 128
    l1shape, l2shape = (epr, 2 * inter, hidden), (epr, hidden, inter)

    def bytes_like(shape):
        # randn-derived bytes with real spread, so "stale" is measurable.
        return (torch.randn(shape) * 64.0).round().clamp(-128, 127).to(torch.int8).view(torch.uint8)

    def pair(shape):
        return (bytes_like(shape),
                torch.rand((shape[0], shape[1] // 128, shape[2] // 128), dtype=torch.float32))

    with torch.inference_mode():
        l1, l2 = pair(l1shape), pair(l2shape)
        assert l1[0].is_inference()
        rt = _amd_runtime_double(torch, experts=epr * 8, hidden=hidden, inter=inter)
        before = [t.clone() for t in rt._weights(l1, l2)]
        assert rt.bench.calls == 2
        # Rebind in place: id / data_ptr / shape / dtype / device are all unchanged.
        ptr = l1[0].data_ptr()
        l1[0].copy_(bytes_like(l1shape))
        l2[0].copy_(bytes_like(l2shape))
        assert l1[0].data_ptr() == ptr
        after = rt._weights(l1, l2)
        assert rt.bench.calls == 4, "an in-place rebind must re-shuffle"
        # Byte-exact correctness, not "some bytes changed": counting bytes that still
        # equal the old output is misleading, because random weights collide by chance.
        # The double's shuffle is the identity, so each shuffled output must equal the
        # *current* weight tensor exactly -- zero stale bytes.
        for out, src in ((after[0], l1[0]), (after[2], l2[0])):
            assert torch.equal(out, src), (
                f"stale shuffled bytes: {int((out != src).sum())}/{out.numel()} differ "
                "from the rebound weights")
        assert not torch.equal(before[0], after[0]), "the rebind did not change the output"


def test_invalidate_weight_cache_bumps_generation_and_clears_entries():
    torch = pytest.importorskip("torch")
    rt = _amd_runtime_double(torch)
    assert rt.weight_generation == 0
    assert rt.invalidate_weight_cache() == 1
    assert rt.weight_generation == 1
    assert not rt._weight_cache and not rt._weight_refs
    assert rt._weight_key is None and rt._ck_weights is None


def test_trust_weight_generation_skips_the_content_fingerprint():
    torch = pytest.importorskip("torch")
    rt = _amd_runtime_double(torch)
    rt.trust_weight_generation = True
    with torch.inference_mode():
        t = torch.randn((4, 8)).to(torch.uint8)
        a = rt._tensor_generation(t)
        t.copy_(torch.randn((4, 8)).to(torch.uint8))
        b = rt._tensor_generation(t)
    assert a == b, "managed mode trusts the caller's generation counter"
    rt.invalidate_weight_cache()
    assert rt._tensor_generation(t) != b


# ---------------------------------------------- A8: AMD lockstep resolve + empty-rank gate
class _CountingDist:
    """Records the collective count of each rank so hit/miss symmetry can be asserted."""

    def __init__(self):
        self.calls = 0

    def all_gather_object(self, out, val, group=None):
        self.calls += 1
        for i in range(len(out)):
            out[i] = val


def _resolve_runtime(tmp_path, *, warm: bool):
    from weave_moe.backends.amd.runtime import AMDEP8Runtime

    co = tmp_path / "kernel.co"
    co.write_bytes(b"code-object")
    artifact = {"co": str(co), "co_sha256": hashlib.sha256(co.read_bytes()).hexdigest(), "abi": "ep8-800B-v1",
                "symbol": "weave_ep8_entry"}
    rt = AMDEP8Runtime.__new__(AMDEP8Runtime)
    rt.rank, rt.world, rt.group = 0, 2, object()
    rt.dist = _CountingDist()
    rt.bench = types.SimpleNamespace(DEFAULT_SYMBOL="weave_ep8_entry")
    rt.buffer = types.SimpleNamespace(model_name="m", prebuilt={(): artifact})
    rt.registry = types.SimpleNamespace(
        resolve_manual=lambda model, env: artifact,
        resolve_profile=lambda *a: artifact,
        ensure=lambda *a, **k: artifact,
    )
    rt._artifact_cache = {}
    rt._entry_cache = {}
    rt._profile_path_cache = {}
    rt._artifact_generation = 0
    rt._collective_key = None
    sel = types.SimpleNamespace(source="manual", variant="", env={},
                                config=types.SimpleNamespace(to_env_dict=lambda: {}))
    if warm:
        rt._resolve(sel, local_tokens=8)
        rt.dist.calls = 0
    return rt, sel


def test_cache_hit_and_cache_miss_ranks_issue_identical_collective_counts(tmp_path):
    warm, sel = _resolve_runtime(tmp_path, warm=True)
    cold, _ = _resolve_runtime(tmp_path, warm=False)
    warm._resolve(sel, local_tokens=8)
    cold._resolve(sel, local_tokens=8)
    assert warm.dist.calls == cold.dist.calls > 0, (
        f"hit rank issued {warm.dist.calls} collectives, miss rank {cold.dist.calls}")


def test_resolve_collective_count_is_fixed_across_repeated_calls(tmp_path):
    rt, sel = _resolve_runtime(tmp_path, warm=False)
    counts = []
    for _ in range(4):
        rt.dist.calls = 0
        rt._resolve(sel, local_tokens=8)
        counts.append(rt.dist.calls)
    assert len(set(counts)) == 1, f"collective count varied per call: {counts}"


def test_empty_local_rank_is_rejected_on_every_rank(tmp_path):
    rt, sel = _resolve_runtime(tmp_path, warm=False)
    with pytest.raises(RuntimeError, match="empty local token ranks"):
        rt._resolve(sel, local_tokens=0)


def test_artifact_generation_is_exchanged_so_invalidation_is_global(tmp_path):
    rt, sel = _resolve_runtime(tmp_path, warm=True)
    assert rt.invalidate_artifact_cache() == 1
    rt._resolve(sel, local_tokens=8)
    assert rt.dist.calls > 0, "a bumped generation must force the exchange, not a local hit"


# ------------------------------------------- A9/A10: capability + precision + graph bucket
def test_nv_capability_enforces_72_rank_symmetric_buffer_limit():
    from weave_moe.ops import supports_moe_config

    for be in ("sm90", "sm100"):
        bad = supports_moe_config(num_experts=146, top_k=1, hidden_size=2048,
                                  intermediate_size=1024, ep_size=73, backend_override=be)
        assert not bad.supported and "72" in bad.reason
        ok = supports_moe_config(num_experts=144, top_k=1, hidden_size=2048,
                                 intermediate_size=1024, ep_size=72, backend_override=be)
        assert ok.supported, ok.reason


def test_fp8_hidden_byte_budget_is_base_aware():
    from weave_moe.ops import supports_moe_config

    def cap(h, base):
        return supports_moe_config(num_experts=256, top_k=8, hidden_size=h,
                                   intermediate_size=1024, ep_size=4,
                                   backend_override="sm100", precision_mode="fp8xfp4",
                                   kernel_base=base)

    assert cap(10240, "v2").supported, "H=10240 has a dedicated v2 pull config"
    assert not cap(16896, "v2").supported
    # ASTRA R6 P0-G: fp8xfp4 v1 was removed, so capability must reject it outright at
    # every H (factory parity), not advertise it as supported for a small hidden row.
    assert not cap(8192, "v1").supported
    assert not cap(10240, "v1").supported
    assert "v1" in cap(8192, "v1").reason


def test_sm100_fp8xfp8_is_rejected_not_relabelled_as_fp8xfp4():
    from weave_moe.ops import _resolve_precision_for_backend

    canon, err = _resolve_precision_for_backend("sm100", "fp8xfp8")
    assert canon is None and err and "fp8xfp4" in err
    src = (ROOT / "weave_moe/ops.py").read_text()
    assert "_resolve_precision_for_backend(backend, precision_mode)[0]" not in src, (
        "prec_err must not be discarded")
    assert "SM10x Weave has no FP8xFP8 compute path" in src


def _stage_buffer(torch, cap=16, hidden=256, topk=2):
    from weave_moe import ops

    inner = types.SimpleNamespace(
        x=torch.zeros((cap, hidden), dtype=torch.uint8),
        x_sf=torch.zeros((cap, hidden // 128), dtype=torch.int32),
        topk_idx=torch.zeros((cap, topk), dtype=torch.int64),
        topk_weights=torch.zeros((cap, topk), dtype=torch.float32),
        num_max_tokens_per_rank=cap, mma_type="bf16",
        hidden=hidden, num_topk=topk, num_experts=16, intermediate_hidden=hidden,
    )
    return ops.BaseSymmBuffer(inner, "sm100", "bf16")


def test_eager_staging_rejects_one_row_topk_weights_broadcast():
    torch = pytest.importorskip("torch")
    from weave_moe.exceptions import WeaveUnsupportedConfigError

    buf = _stage_buffer(torch)
    x = torch.zeros((4, 256), dtype=torch.bfloat16)
    idx = torch.zeros((4, 2), dtype=torch.int64)
    w = torch.ones((1, 2), dtype=torch.float32)
    with pytest.raises(WeaveUnsupportedConfigError, match="broadcast"):
        buf.stage_inputs(x, idx, w)


def test_eager_staging_validates_hidden_width_and_idx_rows():
    torch = pytest.importorskip("torch")
    from weave_moe.exceptions import WeaveUnsupportedConfigError

    buf = _stage_buffer(torch)
    idx = torch.zeros((4, 2), dtype=torch.int64)
    w = torch.ones((4, 2), dtype=torch.float32)
    with pytest.raises(WeaveUnsupportedConfigError, match="width"):
        buf.stage_inputs(torch.zeros((4, 128), dtype=torch.bfloat16), idx, w)
    with pytest.raises(WeaveUnsupportedConfigError):
        buf.stage_inputs(torch.zeros((4, 256), dtype=torch.bfloat16),
                         torch.zeros((3, 2), dtype=torch.int64), w)


def test_graph_bucket_scrubs_x_xsf_and_routing_tails():
    torch = pytest.importorskip("torch")
    buf = _stage_buffer(torch, cap=16)
    inner = buf._inner
    inner.x.fill_(7)
    inner.x_sf.fill_(7)
    inner.topk_idx.fill_(3)
    inner.topk_weights.fill_(3.0)
    valid = 5
    n = buf.stage_inputs(torch.zeros((valid, 256), dtype=torch.bfloat16),
                         torch.zeros((valid, 2), dtype=torch.int64),
                         torch.ones((valid, 2), dtype=torch.float32),
                         padded_bucket=True)
    assert n == valid
    assert int(inner.x[valid:].abs().sum()) == 0
    assert int(inner.x_sf[valid:].abs().sum()) == 0
    assert bool((inner.topk_idx[valid:] == -1).all())
    assert float(inner.topk_weights[valid:].abs().sum()) == 0.0


def test_invalidate_rows_clears_activations_not_only_routing():
    torch = pytest.importorskip("torch")
    buf = _stage_buffer(torch, cap=8)
    inner = buf._inner
    inner.x.fill_(9)
    inner.x_sf.fill_(9)
    buf.invalidate_rows(2, 8)
    assert int(inner.x[2:].abs().sum()) == 0
    assert int(inner.x_sf[2:].abs().sum()) == 0
    assert int(inner.x[:2].abs().sum()) != 0


def test_graph_bucket_mode_is_explicit_not_implied_by_row_mismatch():
    torch = pytest.importorskip("torch")
    from weave_moe.exceptions import WeaveUnsupportedConfigError

    buf = _stage_buffer(torch, cap=16)
    # Without padded_bucket the eager contract still requires exact row counts.
    with pytest.raises(WeaveUnsupportedConfigError):
        buf.stage_inputs(torch.zeros((4, 256), dtype=torch.bfloat16),
                         torch.zeros((16, 2), dtype=torch.int64),
                         torch.ones((16, 2), dtype=torch.float32))


# --------------------------------------------------------------- A11: guard scan + denylist
def test_guard_scans_every_tracked_text_file():
    cmd = [sys.executable, "tools/ci/guard.py", "--check"]
    if (ROOT / "tools/ci/agentmail_gpu_bridge.py").is_file():
        public = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        assert public.returncode == 1
        assert "unexpected file in tools/ci/: agentmail_gpu_bridge.py" in public.stdout
        cmd.append("--allow-private-cd")
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    n = len(tracked.stdout.splitlines())
    assert f"sanitized " in out.stdout
    scanned = int(out.stdout.split("sanitized ")[1].split(" ")[0])
    assert scanned >= n - 8, f"only {scanned} of {n} tracked files were scanned"


def test_guard_has_no_text_suffix_whitelist():
    src = (ROOT / "tools/ci/guard.py").read_text()
    assert "TEXT_SUFFIXES" not in src
    assert "BINARY_SUFFIXES" in src and "_is_binary" in src


def test_guard_denylist_file_rules_actually_load(tmp_path):
    f = tmp_path / "deny.txt"
    f.write_text("# comment\nrouting_cost_core\n")
    out = subprocess.run([sys.executable, "tools/ci/guard.py", "--check",
                          "--denylist-file", str(f)], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 1, "a non-empty denylist must actually match"
    assert "denylisted private identity" in out.stdout


def test_guard_env_denylist_pointing_at_a_file_loads_it(tmp_path):
    f = tmp_path / "deny.txt"
    f.write_text("routing_cost_core\n")
    env = dict(os.environ, WEAVE_GUARD_DENYLIST=str(f))
    out = subprocess.run([sys.executable, "tools/ci/guard.py", "--check"],
                         cwd=ROOT, capture_output=True, text=True, env=env)
    assert out.returncode == 1, "WEAVE_GUARD_DENYLIST naming a real file was ignored"
    assert "denylisted private identity" in out.stdout


def test_guard_missing_denylist_file_fails_closed(tmp_path):
    missing = tmp_path / "nope.txt"
    out = subprocess.run([sys.executable, "tools/ci/guard.py", "--check",
                          "--denylist-file", str(missing)], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 1
    assert "missing or unreadable" in out.stdout


# ------------------------------------------------------------------ B12: rows hist ABI
def test_rows_api_refuses_per_expert_candidate_without_hists():
    from weave_moe.costmodel import model as cm
    from weave_moe.mega.features import reduce_routing_vec

    loaded = _plan("sm90_nvidia_h20_78sm_ep8", 8, "v1", mma="fp8xfp8")
    assert loaded is not None
    t = loaded.hwmodel["table"]
    vec = [4] * 256 + [0] * 16
    rows = reduce_routing_vec(vec, 256, 8, t.bms)
    with pytest.raises(ValueError, match="per-expert-curve candidate requires"):
        cm.select_hw_table_rows(t, rows)
    ref = cm.select_hw_table_vec(t, vec, 256, 8)
    got = cm.select_hw_table_rows(t, rows, hists=vec[:256], hist_epr=32)
    assert got[0] == ref[0] and abs(got[1] - ref[1]) <= 1e-9


def test_rows_binding_exposes_hists_and_hist_epr():
    src = (ROOT / "csrc/nv/apis/routing_features.hpp").read_text()
    assert 'py::arg("hists") = std::nullopt' in src
    assert 'py::arg("hist_epr") = 0' in src
    assert "kHwFlagPerExpert" in src
