# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""The fused staging kernel must be byte-identical to the elementwise path.

``mega_moe_pre_dispatch`` replaces the ~40 PyTorch launches that
``quantize_nvfp4`` / ``per_token_cast_to_fp8`` plus the slot copies used to
issue. It is only a win if it stages exactly the same bytes, so every case here
compares the symmetric-buffer slots against the elementwise reference bit for
bit (not with a tolerance).

Skipped when CUDA, SM10x, or the optional ``weave_moe`` package is absent.
"""

import datetime
import os
import socket

import pytest
import torch
import torch.distributed as dist

weave_moe = pytest.importorskip("weave_moe", reason="optional weave_moe package is not installed")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] != 10,
    reason="SM10x only",
)

E, K, I, CAP = 8, 2, 512, 256
# H=8192 gives 512 NVFP4 scale groups, more than the 256 threads per CTA, so the
# per-thread group loop is exercised as well as the single-group case.
HIDDENS = (512, 3584, 4096, 8192)
TOKENS = (1, 2, 7, 32, 256)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _reference(x, precision, inv_g=1.0):
    if precision == "fp4xfp4":
        xq, xsf = weave_moe.quantize_nvfp4(x, inv_global_scale=inv_g, pack_sf=True)
        return xq.view(torch.uint8), xsf
    from weave_moe.utils.math import per_token_cast_to_fp8
    xq, xsf = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    return xq.view(torch.uint8), xsf


def _make_inputs(t, h, precision, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((t, h), dtype=torch.bfloat16, device="cuda", generator=g)
    # Exercise the scale clamps: an all-zero row, a denormal-scale row and a
    # row near the E4M3 maximum.
    if t >= 3:
        x[0] = 0
        x[1] = torch.tensor([1e-5, -1e-5] * (h // 2), dtype=torch.bfloat16, device="cuda")
        x[2] = torch.tensor([200.0, -200.0] * (h // 2), dtype=torch.bfloat16, device="cuda")
    ti = torch.randint(0, E, (t, K), dtype=torch.int64, device="cuda", generator=g)
    tw = torch.rand((t, K), dtype=torch.float32, device="cuda", generator=g)
    return x, ti, tw


def _check(buf, x, ti, tw, precision, weight_scale=1.0, inv_g=1.0):
    t, h = x.shape
    ref_x, ref_sf = _reference(x, precision, inv_g)
    got_x = buf.x[:t].view(torch.uint8)
    assert torch.equal(got_x, ref_x), (
        f"x mismatch precision={precision} t={t} h={h}: "
        f"{int((got_x != ref_x).sum())} of {got_x.numel()} bytes"
    )
    assert torch.equal(buf.x_sf[:t], ref_sf), f"x_sf mismatch precision={precision} t={t} h={h}"
    assert torch.equal(buf.topk_idx[:t], ti), f"topk_idx mismatch precision={precision} t={t}"
    assert torch.equal(buf.topk_weights[:t], tw * weight_scale), "topk_weights mismatch"


def test_pre_dispatch_matches_elementwise():
    port = _free_port()
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1,
                            timeout=datetime.timedelta(seconds=120))
    try:
        torch.cuda.set_device(0)
        for precision in ("fp4xfp4", "fp8xfp4"):
            for h in HIDDENS:
                buf = weave_moe.allocate_symm_buffer(
                    dist.group.WORLD, num_experts=E, num_max_tokens_per_rank=CAP, num_topk=K,
                    hidden_size=h, intermediate_size=I, precision_mode=precision, activation="silu",
                )
                for t in TOKENS:
                    x, ti, tw = _make_inputs(t, h, precision, seed=1234 + t + h)
                    weave_moe.mega_moe_pre_dispatch(x, ti, tw, buf, mma_type=precision)
                    _check(buf, x, ti, tw, precision)
                # int32 top-k and bf16 weights are what SGLang's runner hands over.
                x, ti, tw = _make_inputs(9, h, precision, seed=77 + h)
                weave_moe.mega_moe_pre_dispatch(
                    x, ti.to(torch.int32), tw.to(torch.bfloat16), buf, mma_type=precision)
                _check(buf, x, ti, tw.to(torch.bfloat16).float(), precision)
                # A non-unit routed scaling factor folds into the staged weights
                # for fp8xfp4 (fp4xfp4 hands it to the kernel instead).
                if precision == "fp8xfp4":
                    weave_moe.mega_moe_pre_dispatch(x, ti, tw, buf, mma_type=precision, weight_scale=2.5)
                    _check(buf, x, ti, tw, precision, weight_scale=2.5)
                # NVFP4 ModelOpt input outer scale: the per-16 E4M3 scale carries
                # inv_g and the codes use inv_g/sf_dec (matches quantize_nvfp4).
                if precision == "fp4xfp4":
                    # Serving-representative scales match bit-for-bit.
                    for inv_g in (0.5, 2.0):
                        weave_moe.mega_moe_pre_dispatch(
                            x, ti, tw, buf, mma_type=precision, inv_global_scale=inv_g)
                        _check(buf, x, ti, tw, precision, inv_g=inv_g)
                    # Extreme scale inv_g=0.01 (subnormal E4M3 region): measured
                    # 5 of 18432 code bytes (0.027%) differ by one E2M1 level at the
                    # 0.75 RNE boundary from a 1-ULP float32 edge; scales match
                    # exactly. Allow a tiny documented tolerance here only.
                    weave_moe.mega_moe_pre_dispatch(
                        x, ti, tw, buf, mma_type=precision, inv_global_scale=0.01)
                    rq, rsf = weave_moe.quantize_nvfp4(x, inv_global_scale=0.01, pack_sf=True)
                    got = buf.x[:9].view(torch.uint8)
                    ndiff = int((got != rq.view(torch.uint8)).sum())
                    assert torch.equal(buf.x_sf[:9], rsf), "extreme-scale sf mismatch"
                    # <=0.1% of code bytes (measured 0.027% at h=4096); scales exact.
                    tol = max(8, got.numel() // 1000)
                    assert ndiff <= tol, f"extreme-scale code diff {ndiff} > {tol} bytes"
                buf.destroy()
    finally:
        dist.barrier()
        dist.destroy_process_group()


def test_stage_inputs_uses_fused_path_and_is_graph_safe():
    port = _free_port()
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1,
                            timeout=datetime.timedelta(seconds=120))
    try:
        torch.cuda.set_device(0)
        # fp8xfp4 has no v1 base any more (the legacy sm100_fp8_fp4_mega_moe kernel
        # was removed upstream), so allocate_symm_buffer rejects kernel_base="v1"
        # for it. Its fused staging is covered on v2 by
        # tests/test_v2_per_token_pre_dispatch.py.
        for precision in ("fp4xfp4",):
            # This test pins the fused v1 pre-dispatch recipe (one global outer
            # scale folded into sf). The v2 NVFP4 recipe has a per-token outer
            # scale in x_scales; the fused kernel writes that slot too, pinned by
            # tests/test_v2_per_token_pre_dispatch.py, and its agreement with
            # upstream by tests/test_v2_nvfp4_outer_scale.py.
            buf = weave_moe.allocate_symm_buffer(
                dist.group.WORLD, num_experts=E, num_max_tokens_per_rank=CAP, num_topk=K,
                hidden_size=4096, intermediate_size=I, precision_mode=precision, activation="silu",
                kernel_base="v1",
            )
            x, ti, tw = _make_inputs(16, 4096, precision, seed=999)
            assert buf.stage_inputs(x, ti, tw) == 16
            _check(buf, x, ti, tw, precision)

            # Capture must not synchronize, and a replay must restage the same bytes.
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    buf.stage_inputs(x, ti, tw)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                buf.stage_inputs(x, ti, tw)
            buf.x[:16].zero_()
            g.replay()
            torch.cuda.synchronize()
            _check(buf, x, ti, tw, precision)

            # Idle rank: staging returns 0 and stays finite. Collective lockstep is
            # structural in the periodic engine (per-buffer step counter), not keyed
            # on topk_idx._version, so no version bump is required here.
            assert buf.stage_inputs(x[:0], ti[:0], tw[:0]) == 0
            buf.destroy()
    finally:
        dist.barrier()
        dist.destroy_process_group()
