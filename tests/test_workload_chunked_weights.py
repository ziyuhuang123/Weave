"""The chunked fp8xfp4 weight build must be bit-identical to the whole-table build.

``MoEWorkload(raw_on_cpu=True)`` quantizes and transforms in expert chunks so a wide expert
table fits beside a co-resident service on a shared card.  Same draw order, same transforms,
so the transformed tables the kernel launches on and the raw operands the FP32 reference
dequantizes must both match the whole-table path exactly.  Needs one Blackwell GPU.
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

torch = pytest.importorskip("torch")

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)
if torch.cuda.get_device_capability(0)[0] != 10:
    pytest.skip("fp8xfp4 MegaMoE needs SM10x", allow_module_level=True)


@pytest.mark.parametrize("shape", [(32, 4, 2048, 512), (64, 8, 7168, 3072)])
def test_chunked_weights_match_whole_table(shape):
    import torch.distributed as dist
    from weave_moe.utils.dist import init_dist
    from weave_moe.mega import fingerprint as fp
    from weave_moe.mega import workload as wlmod
    E, K, H, I = shape
    rank, world, group = init_dist(0, 1)
    hw = fp.query_fingerprint(world)
    ref = wlmod.MoEWorkload(group, hw, E, K, H, I, "fp8xfp4", 64, seed=20261207)
    got = wlmod.MoEWorkload(group, hw, E, K, H, I, "fp8xfp4", 64, seed=20261207,
                            raw_on_cpu=True)
    try:
        for a, b in ((ref.l1, got.l1), (ref.l2, got.l2)):
            for x, y in zip(a, b):
                assert x.shape == y.shape and x.dtype == y.dtype
                assert x.stride() == y.stride(), "transformed table stride layout differs"
                assert torch.equal(x, y), "transformed table differs"
        for a, b in ((ref.l1_raw, got.l1_raw), (ref.l2_raw, got.l2_raw)):
            for x, y in zip(a, b):
                assert torch.equal(x.cpu(), y.cpu()), "raw reference operand differs"
        assert not got.l1_raw[0].is_cuda, "raw operands must be host-resident"
        # The kernel must accept the chunked tables and produce the same output.
        ref.set_inputs(64, "uniform")
        got.set_inputs(64, "uniform")
        # raw_on_cpu also casts the activations in row chunks; the dispatched operands must
        # be bit-identical to the whole-tensor cast.
        assert torch.equal(ref.buffer.x[:ref.tokens], got.buffer.x[:got.tokens])
        assert torch.equal(ref.buffer.x_sf[:ref.tokens], got.buffer.x_sf[:got.tokens])
        # The FP32 reference reads host-resident activations and weights on that path.
        rows = torch.arange(min(16, ref.tokens), device="cuda")
        assert torch.equal(ref.reference_rows(rows), got.reference_rows(rows))
        ref.launch()
        got.launch()
        torch.cuda.synchronize()
        assert torch.equal(ref.y, got.y), "kernel output differs"
    finally:
        del ref, got
        torch.cuda.empty_cache()
        dist.destroy_process_group()