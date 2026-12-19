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
"""WEAVE_GEMM{1,2}_CONFIG must reach the NVFP4 kernel, and changing tiles must not change math.

The NVFP4 host used to parse and validate the tuple's BK field and then ignore it,
so ``16:8:256`` and ``16:8:512`` compiled the same kernel.  These cases read the
generated ``kernel.cu`` back out of the JIT cache and assert the template arguments
the host actually emitted, then check every tile against the compiled default's
output on the same operands.

Skipped when CUDA, SM10x, or the optional ``weave_moe`` package is absent.
"""

import datetime
import os
import re
import socket
import tempfile
from pathlib import Path

import pytest

import torch
import torch.distributed as dist

_IS_SM10 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] == 10
# The JIT cache root is fixed at import time, so pick a private one before importing on SM10x.
_CACHE = tempfile.mkdtemp(prefix="weave_tile_knobs_") if _IS_SM10 else ""
if _IS_SM10:
    os.environ["WEAVE_JIT_CACHE_DIR"] = _CACHE

weave_moe = pytest.importorskip("weave_moe", reason="optional weave_moe package is not installed")

pytestmark = pytest.mark.skipif(not _IS_SM10, reason="SM10x only")

E, K, H, I, CAP, T = 8, 2, 512, 512, 384, 64
# (spec, expected BLOCK_M, expected BLOCK_K, expected STORE_BLOCK_M)
CASES = (
    ("", 32, 256, 16),          # compiled default at 16 expected tokens/expert
    ("16:8:512", 16, 512, 8),   # the auto small-batch tile
    ("16:8:256", 16, 256, 8),   # same tile, upstream's BLOCK_K -- used to be ignored
    ("64:16:256", 64, 256, 16),
    ("192:48:256", 192, 256, 48),
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _kernel_dirs():
    root = Path(_CACHE) / "cache"
    return {p for p in root.glob("sm100_fp4_fp4_mega_moe.*") if p.is_dir()} if root.is_dir() else set()


def _template_args(d):
    """BLOCK_M, BLOCK_N, BLOCK_K and STORE_BLOCK_M from the generated instantiation."""
    src = (d / "kernel.cu").read_text()
    m = re.search(r"sm100_fp4_fp4_mega_moe_impl<\s*(.*?)>\s*\)", src, re.S)
    assert m, f"no instantiation in {d}/kernel.cu"
    vals = [v.strip() for v in m.group(1).split(",")]
    # layout: max_tokens, hidden, intermediate, E, shared, K, BM, BN, BK, STORE, ...
    return int(vals[6]), int(vals[7]), int(vals[8]), int(vals[9])


def _cos(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0, eps=1e-30))


def test_nvfp4_tile_tuple_reaches_the_kernel():
    port = _free_port()
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1,
                            timeout=datetime.timedelta(seconds=120))
    try:
        torch.cuda.set_device(0)
        from weave_moe.ops import quantize_nvfp4
        from weave_moe.mega import workload as wl

        g = torch.Generator(device="cuda").manual_seed(20261203)
        w1q = torch.empty((E, 2 * I, H // 2), dtype=torch.int8, device="cuda")
        w2q = torch.empty((E, H, I // 2), dtype=torch.int8, device="cuda")
        w1sf = torch.empty((E, 2 * I, H // 64), dtype=torch.int32, device="cuda")
        w2sf = torch.empty((E, H, I // 64), dtype=torch.int32, device="cuda")
        for e in range(E):
            w1 = torch.randn((2 * I, H), dtype=torch.bfloat16, device="cuda", generator=g)
            w2 = torch.randn((H, I), dtype=torch.bfloat16, device="cuda", generator=g)
            w1q[e], w1sf[e] = quantize_nvfp4(w1, pack_sf=True)
            w2q[e], w2sf[e] = quantize_nvfp4(w2, pack_sf=True)

        def mn_major(sf):
            return sf.transpose(-1, -2).contiguous().transpose(-1, -2)

        l1, l2 = weave_moe.transform_weights_for_mega_moe((w1q, mn_major(w1sf)), (w2q, mn_major(w2sf)))
        buf = weave_moe.get_symm_buffer_for_mega_moe(dist.group.WORLD, E, CAP, K, H, I,
                                                     num_shared_experts=0, mma_type="fp4xfp4")
        x = torch.randn((T, H), dtype=torch.bfloat16, device="cuda", generator=g)
        topk, weights = wl.make_routing("uniform", T, E, K, 1, 20261203)
        ti = topk.to(torch.int64).cuda()
        tw = weights.float().cuda()
        weave_moe.mega_moe_pre_dispatch(x, ti, tw, buf, mma_type="fp4xfp4")
        y = torch.empty((T, H), dtype=torch.bfloat16, device="cuda")

        def run(spec):
            env = None if not spec else {"WEAVE_GEMM1_CONFIG": spec, "WEAVE_GEMM2_CONFIG": spec}
            before = _kernel_dirs()
            weave_moe.fp4_fp4_mega_moe(y=y, l1_weights=l1, l2_weights=l2, sym_buffer=buf,
                                       activation_clamp=10.0, fast_math=True, config=env)
            torch.cuda.synchronize()
            new = _kernel_dirs() - before
            assert len(new) == 1, f"spec {spec!r} compiled {len(new)} kernels, expected exactly 1"
            return y.clone(), _template_args(new.pop())

        ref, args = run("")
        assert args == (32, 128, 256, 16), f"compiled default tile changed: {args}"
        assert bool(torch.isfinite(ref).all())
        for spec, bm, bk, store in CASES[1:]:
            out, args = run(spec)
            assert args == (bm, 128, bk, store), f"spec {spec!r} emitted {args}, expected BM={bm} BK={bk} STORE={store}"
            assert bool(torch.isfinite(out).all()), f"spec {spec!r} produced non-finite output"
            c = _cos(out, ref)
            assert c > 0.999, f"spec {spec!r} changed the result: cos={c:.6f}"
    finally:
        dist.barrier()
        dist.destroy_process_group()
