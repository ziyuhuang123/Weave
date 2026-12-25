"""ASTRA R6 surgical counterexample suite (part 3): P0-G capability parity, 5.1 Scheme B, guard fail-closed."""
from __future__ import annotations

import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------- P0-G: capability parity
@pytest.mark.parametrize("prec,base", [
    ("fp8xfp4", "v1"), ("fp8xfp4", "v2_sgl"), ("fp4xfp4", "v2"),
])
def test_p0g_capability_matches_factory_rejection(prec, base):
    from weave_moe import ops

    rep = ops.supports_moe_config(
        num_experts=256, top_k=8, hidden_size=2048, intermediate_size=512,
        ep_size=4, backend_override="sm100", precision_mode=prec, kernel_base=base)
    assert rep.supported is False, (prec, base, rep)
    assert rep.reason


def test_p0g_supported_bases_still_pass_capability():
    from weave_moe import ops

    for prec, base in (("fp8xfp4", "v2"), ("fp4xfp4", "v1"), ("bf16", "v1")):
        rep = ops.supports_moe_config(
            num_experts=256, top_k=8, hidden_size=2048, intermediate_size=512,
            ep_size=4, backend_override="sm100", precision_mode=prec, kernel_base=base)
        assert rep.supported is True, (prec, base, rep)


def test_p0g_native_mxfp8_to_mxfp4_compression_refused_upfront():
    from weave_moe import ops

    E, H, I = 2, 512, 512
    w13 = torch.zeros((E, 2 * I, H), dtype=torch.float8_e4m3fn)
    w2 = torch.zeros((E, H, I), dtype=torch.float8_e4m3fn)
    s13 = torch.ones((E, 2 * I, H // 32), dtype=torch.uint8)  # native per-32 E8M0
    s2 = torch.ones((E, H, I // 32), dtype=torch.uint8)
    buf = ops.BaseSymmBuffer(types.SimpleNamespace(), "sm100", "fp8xfp4")
    with pytest.raises(ValueError, match="per-32 E8M0 MXFP8"):
        ops.transform_moe_weights(
            w13, w2, w13_scale=s13, w2_scale=s2, sym_buffer=buf,
            precision_mode="fp8xfp4", weight_format="mxfp4")


# --------------------------------------------------------------------- 5.1: explain Scheme B
@pytest.mark.parametrize("hwid,ep", [
    ("sm90_nvidia_h20_78sm_ep2", 2), ("sm90_nvidia_h20_78sm_ep4", 4),
])
def test_5_1_explain_scheme_b_terms_match_prediction(hwid, ep):
    import warnings

    from weave_moe.costmodel.explain import explain_selection

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = explain_selection(model=dict(E=256, K=8, H=2048, I=512), ep=ep,
                              hw_id=hwid, kernel_base="v1", mma_type="fp8xfp8",
                              tokens=1024, top_k=10000)
    sel = d.selected
    assert d.decision.get("evaluator") == "scheme_b"
    assert sel["predicted_us"] is not None
    assert sel["terms"]["predicted_us"] == pytest.approx(sel["predicted_us"], abs=1e-9)
    checked = 0
    for c in d.candidates:
        if c.get("evaluator") == "scheme_b":
            assert c["terms"]["predicted_us"] == pytest.approx(c["predicted_us"], abs=1e-9)
            checked += 1
    assert checked > 0


@pytest.mark.parametrize("hwid,ep", [
    ("sm90_nvidia_h20_78sm_ep2", 2), ("sm90_nvidia_h20_78sm_ep4", 4),
])
def test_5_1_explain_scheme_b_zero_diffs_across_108_routing_vectors(hwid, ep):
    import warnings

    from weave_moe.costmodel.explain import explain_selection

    total = 0
    diffs = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(108):
            vec = [((i * 7 + j * 13) % 11) for j in range(256)] + [0] * (2 * ep)
            d = explain_selection(model=dict(E=256, K=8, H=2048, I=512), ep=ep,
                                  hw_id=hwid, kernel_base="v1", mma_type="fp8xfp8",
                                  routing=vec, tokens=1024, top_k=10000)
            assert d.decision.get("evaluator") == "scheme_b"
            assert d.routing.get("form") == "flat_vector", d.routing
            # The exact flat vector must drive the reduced per-rank features, not balance
            # fallback: active experts are counted from each rank's 256/ep slice.
            epr = 256 // ep
            expected_active = [sum(1 for x in vec[rk * epr:(rk + 1) * epr] if x > 0)
                               for rk in range(ep)]
            assert d.routing["active_experts_per_rank"] == expected_active, d.routing
            assert d.routing["vec"] == vec
            assert d.routing["rows_total"] == sum(vec[:256])
            sel = d.selected
            if abs(sel["terms"]["predicted_us"] - sel["predicted_us"]) > 1e-9:
                diffs += 1
            for c in d.candidates:
                if c.get("evaluator") == "scheme_b":
                    total += 1
                    if abs(c["terms"]["predicted_us"] - c["predicted_us"]) > 1e-9:
                        diffs += 1
    assert total > 1000, total
    assert diffs == 0, f"{diffs}/{total} Scheme B candidates have terms != prediction"


def test_5_1_explain_no_plan_fallback_does_not_crash():
    import warnings

    from weave_moe.costmodel.explain import explain_selection

    # B300 (SM10x) has no fp8xfp8 hwmodel plan -> compiled_default fallback with no plan.
    # The physical decomposition is unavailable; explain must mark it, not crash on
    # NoneType.precision nor report a fabricated zero-time breakdown.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = explain_selection(model=dict(E=256, K=8, H=2048, I=512), ep=4,
                              hw_id="sm103_nvidia_b300_148sm_ep4", kernel_base="v1",
                              mma_type="fp8xfp8", tokens=1024)
    assert d.selected["name"] in ("compiled_default", "default")
    assert d.selected.get("decomposition_available") is False
    assert d.selected["predicted_us"] is None


# --------------------------------------------------------------------- guard fail-closed
def test_guard_missing_denylist_env_path_fails_closed(tmp_path):
    import subprocess
    import sys

    missing = tmp_path / "does_not_exist.txt"
    env = dict(__import__("os").environ, WEAVE_GUARD_DENYLIST=str(missing))
    p = subprocess.run([sys.executable, str(ROOT / "tools/ci/guard.py"), "--check"],
                       capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert p.returncode != 0, "a missing WEAVE_GUARD_DENYLIST path must fail closed"
    assert "missing or unreadable" in (p.stdout + p.stderr)
