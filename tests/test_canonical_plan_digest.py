"""Regression tests for canonical cross-rank hardware-model plan digest (Astra R2 P0-04 / R4 PR 20)."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))


def test_five_b300_ep4_shapes_produce_five_distinct_plan_digests():
    """Different model shapes on the same hardware must never share one hwmodel digest."""
    from weave_test_doubles import FakeBuffer, FakeGroup, load_mega
    from weave_moe.mega import planload

    M = load_mega()
    cfgmod, fp, sel = M["config"], M["fingerprint"], M["selector"]
    hw = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, 4)
    env = cfgmod.StartupEnv(
        manual_keys=(),
        manual_config=cfgmod.COMPILED_DEFAULT_CONFIG,
        costmodel_enabled=True,
        costmodel_file=None,
        costmodel_dir=None,
        costmodel_lag=1,
        costmodel_sync=False,
    )
    s = sel.RuntimeSelector(startup_env=env, hw_querier=lambda ep, device=None: hw)
    shapes = [
        (512, 10, 8192, 2048),
        (512, 10, 4096, 1024),
        (256, 8, 3072, 1024),
        (256, 8, 2048, 512),
        (128, 4, 6144, 3072),
    ]
    digests = []
    for E, K, H, I in shapes:
        buf = FakeBuffer([[0] * K], E, 4, 0, hidden=H, intermediate_hidden=I, group=FakeGroup(4, 0))
        buf.kernel_base = "v2"
        loaded, distrust = planload.hwmodel_plan(env, hw, buf, "fp8xfp4", "v2", s._lock, s._hw_plans)
        assert loaded is not None and distrust is None
        digests.append(loaded.digest)
    assert len(set(digests)) == 5, f"expected 5 distinct digests, got {digests}"


def test_hwmodel_plan_digest_changes_when_profile_or_candidates_change():
    """Mutating hwmodel doc, curve content, or candidate ordering must alter the digest."""
    from weave_moe.mega import agreement

    base_kw = dict(
        hw_id="sm103_nvidia_b300_148sm_ep4",
        lag=1,
        dims=dict(E=256, K=8, H=2048, I=512, shared=0, mma_type="fp8xfp4", ep=4),
        doc={"version": 5, "params": {"c_cont": 0.25}},
        l0=None,
        curve_docs=[{"H": 2048, "I": 512, "pts": [1.0, 2.0]}],
        candidates=[("bm64", {"WEAVE_BLOCK_M": "64"}), ("bm128", {"WEAVE_BLOCK_M": "128"})],
        guard_residual=0.02,
        default_preferred=True,
        kernel_base="v2",
    )
    d0 = agreement.hwmodel_plan_digest(**base_kw)
    d_doc = agreement.hwmodel_plan_digest(**{**base_kw, "doc": {"version": 5, "params": {"c_cont": 0.30}}})
    d_curve = agreement.hwmodel_plan_digest(**{**base_kw, "curve_docs": [{"H": 2048, "I": 512, "pts": [1.0, 2.5]}]})
    d_order = agreement.hwmodel_plan_digest(**{**base_kw, "candidates": list(reversed(base_kw["candidates"]))})
    assert len({d0, d_doc, d_curve, d_order}) == 4
