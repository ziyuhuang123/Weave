"""Regression gate for v5 default ('hwmodel') periodic sampling (Astra R2 P0-03)."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))


def test_hwmodel_periodic_sampling_fires_at_0_16_32_48():
    """64 deterministic steps on B300 EP4 hwmodel must sample at [0, 16, 32, 48]."""
    from weave_test_doubles import (
        FakeBuffer, FakeGroup, fill_group_sum, global_routing_vec, install, load_mega,
    )

    M = load_mega()
    cfgmod, fp, feat, sel, periodic = (
        M["config"], M["fingerprint"], M["features"], M["selector"], M["periodic"],
    )
    E, K, H, I, MMA = 256, 8, 2048, 512, "fp8xfp4"
    hw = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, 4)
    assert hw.hw_id == "sm103_nvidia_b300_148sm_ep4"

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
    table = [[(t * K + j) % E for j in range(K)] for t in range(64)]
    buf = FakeBuffer(table, E, 4, 0, hidden=H, intermediate_hidden=I, group=FakeGroup(4, 0))
    buf.kernel_base = "v2"

    from weave_moe.mega import planload
    loaded, distrust = planload.hwmodel_plan(env, hw, buf, MMA, "v2", s._lock, s._hw_plans)
    assert loaded is not None and distrust is None
    bs = s._get_buffer_state(buf, create=True)
    bs.agreed[MMA] = f"hwmodel|{loaded.digest}"
    bs.resolved[MMA] = ("hwmodel", loaded, "")

    assert periodic.RECOMPUTE_N == 16
    extracts, reduces, sources = [], [], set()
    glob = global_routing_vec(feat, [buf] * 4, [len(table)] * 4)
    for step in range(64):
        b = s._periodic._bufs.get(buf)
        before = None if b is None else b.extracted_step
        with install(all_reduce=lambda v, op=None, group=None: (
            reduces.append(step), fill_group_sum(v, glob, 4, len(v.data))
        )):
            got = s.select(
                buf, len(table), MMA, site=0, num_global_tokens=len(table) * 4,
                defer_sample=True, is_capturing=False,
            )
            s.record_sample(buf, len(table), site=0)
        sources.add(got.source)
        b = s._periodic._bufs.get(buf)
        after = None if b is None else b.extracted_step
        if after != before and after == step:
            extracts.append(step)

    assert "hwmodel" in sources, sources
    assert extracts == [0, 16, 32, 48], extracts
    assert len(reduces) == 4, reduces


def test_dispatch_wrapper_does_not_gate_record_sample_on_source():
    """Wrapper must defer sampling policy to selector.record_sample, not selection.source."""
    text = (ROOT / "weave_moe" / "mega" / "__init__.py").read_text(encoding="utf-8")
    assert 'selection.source in ("costmodel", "compiled_default")' not in text
    assert "if not capturing:" in text
