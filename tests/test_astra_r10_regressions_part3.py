"""Astra Round 10 regressions (part 3): P0-5 adapter, P1-1 scrub, P1-2 guard env, P1-3 explain docs."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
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


def _group(world, rank):
    return types.SimpleNamespace(size=lambda: world, rank=lambda: rank)


# --------------------------------------------------------------------------- P0-5
class _Report:
    supported = True
    reason = ""


def test_p0_5_explicit_kernel_base_reaches_both_adapter_entry_points(monkeypatch):
    from integrations.sglang import weave_moe_backend as ad

    seen = []

    def probe(*, kernel_base=None, **kwargs):
        seen.append(kernel_base)
        return _Report()

    monkeypatch.setenv("WEAVE_KERNEL_BASE", "v1")
    monkeypatch.setattr(ad.weave_ops, "supports_moe_config", probe)
    group = _group(4, 0)
    backend = ad.WeaveMoEBackend(group, max_tokens_per_rank=128,
                                 precision_mode="fp8xfp4", kernel_base="v2")
    rep = backend.check_supported(num_experts=256, num_topk=8, hidden_size=2048,
                                  intermediate_size=512, precision_mode="fp8xfp4")
    assert rep.supported and seen[-1] == "v2", seen

    spec = ad.BufferSpec(num_experts=256, num_max_tokens_per_rank=128, num_topk=8,
                         hidden_size=2048, intermediate_size=512,
                         precision_mode="fp8xfp4", kernel_base="v2")
    ad.validate_weave_layer(group, num_experts=spec.num_experts, num_topk=spec.num_topk,
                            hidden_size=spec.hidden_size,
                            intermediate_size=spec.intermediate_size,
                            precision_mode=spec.precision_mode,
                            kernel_base=spec.kernel_base)
    assert seen[-1] == "v2", seen

    allocated = []
    monkeypatch.setattr(ad, "get_shared_buffer",
                        lambda g, s: allocated.append(s.kernel_base) or types.SimpleNamespace(
                            buffer=object(), key=("k",), acquire=lambda: None))
    monkeypatch.setattr(ad, "resolve_weave_max_tokens_per_rank", lambda *a, **k: 128)
    ad.allocate_weave_moe_buffers(
        group, [{"num_experts": 256, "num_topk": 8, "hidden_size": 2048,
                 "intermediate_size": 512, "precision_mode": "fp8xfp4",
                 "kernel_base": "v2"}], precision_mode="fp8xfp4")
    assert allocated == ["v2"], allocated
    assert seen[-1] == "v2", seen


def test_p0_5_frozen_v0_probe_without_kernel_base_never_raises_typeerror(monkeypatch):
    from integrations.sglang import weave_moe_backend as ad

    calls = []

    def frozen_v0_probe(*, num_experts, top_k, hidden_size, intermediate_size,
                        ep_size, precision_mode, num_shared_experts, activation,
                        backend_override):
        calls.append(dict(num_experts=num_experts, ep_size=ep_size))
        return _Report()

    monkeypatch.setattr(ad.weave_ops, "supports_moe_config", frozen_v0_probe)
    rep = ad.supports_weave_layer(_group(4, 0), num_experts=256, num_topk=8,
                                  hidden_size=2048, intermediate_size=512,
                                  precision_mode="fp8xfp4", kernel_base="v2")
    assert rep.supported and len(calls) == 1

    # A **kwargs-only probe is NOT an explicit declaration either.
    def var_kw_probe(**kwargs):
        calls.append(kwargs)
        return _Report()

    monkeypatch.setattr(ad.weave_ops, "supports_moe_config", var_kw_probe)
    ad.supports_weave_layer(_group(4, 0), num_experts=256, num_topk=8,
                            hidden_size=2048, intermediate_size=512,
                            precision_mode="fp8xfp4", kernel_base="v2")
    assert "kernel_base" not in calls[-1], calls[-1]


def test_p0_5_all_has_no_duplicate_exports():
    from integrations.sglang import weave_moe_backend as ad

    assert len(ad.__all__) == len(set(ad.__all__)), ad.__all__
    assert ad.__all__.count("run_weave_moe_fused") == 1


def test_p0_5_compile_only_setter_must_be_callable():
    src = (ROOT / "weave_moe" / "backends" / "nv" / "__init__.py").read_text(encoding="utf-8")
    assert "if not callable(set_compile_only):" in src
    assert "if not callable(read_state):" in src


# --------------------------------------------------------------------------- P1-1
def _stage_buffer(cap=32, hidden=256):
    from weave_moe import ops

    inner = types.SimpleNamespace(
        device=torch.device("cpu"), num_max_tokens_per_rank=cap, hidden=hidden,
        num_topk=2, num_experts=16, intermediate_hidden=hidden,
        num_shared_experts=0,
        x=torch.zeros((cap, hidden), dtype=torch.float8_e4m3fn),
        x_sf=torch.zeros((cap, hidden // 128), dtype=torch.float32),
        topk_idx=torch.full((cap, 2), -1, dtype=torch.int32),
        topk_weights=torch.zeros((cap, 2), dtype=torch.float32),
        group=_group(1, 0),
    )
    return ops.BaseSymmBuffer(inner, "sm90", "fp8xfp8")


@pytest.mark.parametrize("prec,scale_shape,scale_dtype", [
    ("fp8xfp8", (2,), torch.float32),
    ("bf16xbf16", (9, 1), torch.float32),
    ("fp8xfp8", (9, 1), torch.float32),
    ("bf16xbf16", (9, 2), torch.float64),
])
def test_p1_1_invalid_scale_rejects_with_zero_buffer_writes(prec, scale_shape, scale_dtype):
    """R10 §5.2: all five buffers must be byte-identical after the refusal."""
    from weave_moe import ops

    buf = _stage_buffer(cap=32, hidden=256)
    inner = buf._inner
    # Poison every buffer so any write is observable.
    inner.x.view(torch.uint8).fill_(7)
    inner.x_sf.fill_(3.0)
    inner.topk_idx.fill_(5)
    inner.topk_weights.fill_(9.0)
    y = torch.full((16, 256), 7.0, dtype=torch.bfloat16)
    before = [inner.x.view(torch.uint8).clone(), inner.x_sf.clone(),
              inner.topk_idx.clone(), inner.topk_weights.clone(), y.clone()]

    x = torch.randn((9, 256), dtype=torch.bfloat16)
    idx = torch.zeros((9, 2), dtype=torch.int64)
    tw = torch.ones((9, 2), dtype=torch.float32)
    scale = torch.ones(scale_shape, dtype=scale_dtype)
    with mock.patch.object(ops, "_MEGA_DISPATCH", lambda *a, **k: a[0]):
        with pytest.raises((ValueError, TypeError)):
            ops.weave_mega_moe(
                y, None, None, sym_buffer=buf, mma_type=prec,
                hidden_states=x, topk_idx=idx, topk_weights=tw, x_scale=scale,
                num_global_tokens=64, tokens_uniform=True, is_capturing=True)

    after = [inner.x.view(torch.uint8), inner.x_sf, inner.topk_idx,
             inner.topk_weights, y]
    for name, b, a in zip(("x", "x_sf", "topk_idx", "topk_weights", "y"), before, after):
        assert torch.equal(b, a), f"{name} was written before the refusal"


def test_p1_1_valid_bucket_input_still_scrubs_the_tail():
    from weave_moe import ops

    buf = _stage_buffer(cap=32, hidden=256)
    inner = buf._inner
    t, bucket = 9, 16
    x = torch.randn((t, 256), dtype=torch.bfloat16)
    idx = torch.full((t, 2), 3, dtype=torch.int64)
    tw = torch.ones((t, 2), dtype=torch.float32)
    y = torch.full((bucket, 256), 7.0, dtype=torch.bfloat16)
    inner.topk_idx[t:bucket].fill_(5)
    inner.topk_weights[t:bucket].fill_(9.0)
    with mock.patch.object(ops, "_MEGA_DISPATCH", lambda *a, **k: a[0]):
        ops.weave_mega_moe(
            y, None, None, sym_buffer=buf, mma_type="fp8xfp8",
            hidden_states=x, topk_idx=idx, topk_weights=tw,
            num_global_tokens=64, tokens_uniform=True, is_capturing=True)
    assert torch.all(inner.topk_idx[t:bucket] == -1)
    assert torch.all(inner.topk_weights[t:bucket] == 0)
    assert torch.all(inner.x[t:bucket] == 0)
    assert torch.all(inner.x_sf[t:bucket] == 0)
    assert torch.all(y[t:bucket] == 0)
    assert torch.all(inner.topk_idx[:t] == 3)


# --------------------------------------------------------------------------- P1-2
@pytest.mark.parametrize("name", ["__absent_ws1_r10_rules_763981__.cfg",
                                  "__absent_ws1_r10_rules_763981__.yaml",
                                  "__absent_ws1_r10_rules_763981__"])
def test_p1_2_missing_denylist_file_fails_closed_for_any_suffix(name):
    env = dict(os.environ, WEAVE_GUARD_DENYLIST=name)
    env.pop("WEAVE_GUARD_DENYLIST_INLINE", None)
    p = subprocess.run([sys.executable, str(ROOT / "tools/ci/guard.py"), "--check"],
                       capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert p.returncode == 1, (name, p.returncode, p.stdout[-800:], p.stderr[-800:])
    assert "missing or unreadable" in (p.stdout + p.stderr)


def test_p1_2_inline_denylist_env_still_hits_and_plain_check_passes():
    cmd = [sys.executable, str(ROOT / "tools/ci/guard.py"), "--check"]
    if (ROOT / "tools/ci/agentmail_gpu_bridge.py").is_file():
        cmd.append("--allow-private-cd")
    env = dict(os.environ, WEAVE_GUARD_DENYLIST_INLINE="routing_cost_core")
    env.pop("WEAVE_GUARD_DENYLIST", None)
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert p.returncode == 1
    assert "denylisted private identity" in (p.stdout + p.stderr)

    env = dict(os.environ)
    env.pop("WEAVE_GUARD_DENYLIST", None)
    env.pop("WEAVE_GUARD_DENYLIST_INLINE", None)
    env.pop("WEAVE_GUARD_DENYLIST_FILE", None)
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert p.returncode == 0, (p.stdout[-1500:], p.stderr[-1500:])


def test_p1_2_denylist_source_separation_is_unconditional():
    src = (ROOT / "tools" / "ci" / "guard.py").read_text(encoding="utf-8")
    assert "_looks_like_denylist_file" not in src
    assert 'load_file(legacy_path, "WEAVE_GUARD_DENYLIST")' in src


# --------------------------------------------------------------------------- P1-3
PLATFORMS = (("sm103_nvidia_b300_148sm_ep2", 2),
             ("sm103_nvidia_b300_148sm_ep4", 4),
             ("sm90_nvidia_h20_78sm_ep2", 2),
             ("sm90_nvidia_h20_78sm_ep8", 8),
             ("gfx942_amd_instinct_mi308x_80cu_ep8", 8))


def _verify_pkg():
    spec = importlib.util.spec_from_file_location("verify_pkg_r10", ROOT / "tools" / "ci" / "verify_pkg.py")
    vp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vp)
    return vp


def _explain_docs():
    docs = []
    for hwid, ep in PLATFORMS:
        p = subprocess.run(
            [sys.executable, "-m", "weave_moe.cli", "explain",
             "--model", "qwen3.5-35b", "--hw-id", hwid, "--ep", str(ep),
             "--tokens", "1024", "--routing", "zipf:1.2", "--json"],
            cwd=str(ROOT), capture_output=True, text=True)
        assert p.returncode == 0, (hwid, p.returncode, p.stdout[-1500:], p.stderr[-1500:])
        docs.append((hwid, json.loads(p.stdout)))
    return docs


def test_p1_3_all_five_platform_explain_documents_validate():
    vp = _verify_pkg()
    docs = _explain_docs()
    assert len(docs) == 5
    for hwid, doc in docs:
        ok, detail = vp._validate_explain_doc(doc, str(ROOT), expected_hw_id=hwid)
        assert ok, (hwid, detail)
        assert doc["hardware"]["hw_id"] == hwid
        assert doc["decision"]["source"] == "hwmodel"


def test_p1_3_four_tampered_fields_are_all_rejected(tmp_path):
    vp = _verify_pkg()
    docs = _explain_docs()
    evil = tmp_path / "venv_evil"
    evil.mkdir()
    rejected = 0
    for hwid, doc in docs:
        # 1. sibling-prefix profile_path (a real file OUTSIDE the venv root)
        d = json.loads(json.dumps(doc))
        sibling = Path(str(ROOT) + "_evil") / "profile.json"
        d["decision"]["profile_path"] = str(sibling)
        ok, _ = vp._validate_explain_doc(d, str(ROOT), expected_hw_id=hwid)
        assert not ok, (hwid, "sibling-prefix profile_path accepted")
        rejected += 1
        # 2. non-finite predicted_us
        for bad in (float("inf"), float("-inf"), float("nan")):
            d = json.loads(json.dumps(doc))
            d["selected"]["predicted_us"] = bad
            ok, _ = vp._validate_explain_doc(d, str(ROOT), expected_hw_id=hwid)
            assert not ok, (hwid, bad, "non-finite predicted_us accepted")
            rejected += 1
        # 3. bogus decision.source
        d = json.loads(json.dumps(doc))
        d["decision"]["source"] = "costmodel_not_hwmodel"
        ok, _ = vp._validate_explain_doc(d, str(ROOT), expected_hw_id=hwid)
        assert not ok, (hwid, "bogus decision.source accepted")
        rejected += 1
        # 4. wrong hardware.hw_id
        d = json.loads(json.dumps(doc))
        d["hardware"]["hw_id"] = "sm90_nvidia_h20_78sm_ep2"
        if d["hardware"]["hw_id"] == hwid:
            d["hardware"]["hw_id"] = "sm103_nvidia_b300_148sm_ep2"
        ok, _ = vp._validate_explain_doc(d, str(ROOT), expected_hw_id=hwid)
        assert not ok, (hwid, "wrong hardware.hw_id accepted")
        rejected += 1
    assert rejected == 30, rejected


def test_p1_3_missing_profile_file_is_rejected():
    vp = _verify_pkg()
    hwid, doc = _explain_docs()[0]
    doc["decision"]["profile_path"] = str(ROOT / "__absent_ws1_r10_profile__.json")
    ok, _ = vp._validate_explain_doc(doc, str(ROOT), expected_hw_id=hwid)
    assert not ok
