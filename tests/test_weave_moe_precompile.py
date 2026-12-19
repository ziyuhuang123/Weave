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
"""Startup variant precompile must eliminate mid-serving JIT compilation.

The mega kernel's JIT key includes the auto token bucket, so a variant first
used in a new bucket compiles mid-serving (~8 s nvcc stall, measured on B300
NVFP4 serving). ``precompile_mega_moe_variants`` builds the whole selectable
(variant, bucket) envelope into the persistent JIT cache via WEAVE_JIT_COMPILE_ONLY
(no launches, no collectives). This test (EP4, bundled B300 fp8xfp4 profile):
  * precompile returns (nvariants + default) x nbucket-reps builds and restores
    the environment;
  * afterwards, real forwards across token counts and routing skews add NO new
    JIT cache entries (every selection hits the cache).
"""

import datetime
import os
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

weave_moe = pytest.importorskip("weave_moe", reason="optional weave_moe package is not installed")

E, K, H, I, CAP = 256, 8, 2048, 512, 256


def _cache_entries():
    root = Path(os.environ.get("WEAVE_JIT_CACHE_DIR", Path.home() / ".cache" / "weave_moe" / "jit")) / "cache"
    if not root.is_dir():
        return set()
    return {p.name for p in root.iterdir() if p.is_dir() and "fp8_fp4_mega" in p.name}


def _worker(rank, world, port, queue):
    results = {}
    try:
        torch.cuda.set_device(rank)
        dist.init_process_group(
            "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
            timeout=datetime.timedelta(seconds=300),
        )
        dev = torch.device("cuda")
        buf = weave_moe.allocate_symm_buffer(
            dist.group.WORLD, num_experts=E, num_max_tokens_per_rank=CAP, num_topk=K,
            hidden_size=H, intermediate_size=I, precision_mode="fp8xfp4", activation="silu",
        )
        gen = torch.Generator(device=dev).manual_seed(5 + rank)
        epr = E // world
        w13 = torch.randn((epr, 2 * I, H), generator=gen, device=dev, dtype=torch.bfloat16) * 0.05
        w2 = torch.randn((epr, H, I), generator=gen, device=dev, dtype=torch.bfloat16) * 0.05
        w = weave_moe.transform_moe_weights(
            w13, w2, precision_mode="fp8xfp4", weight_format="mxfp4", activation="silu"
        )

        n_variants = len(weave_moe.mega.selectable_variant_configs(buf._inner, "fp8xfp4"))
        before = _cache_entries()
        env_before = os.environ.get("WEAVE_JIT_COMPILE_ONLY")
        n = weave_moe.precompile_mega_moe_variants(buf, w, precision_mode="fp8xfp4", activation="silu")
        results["n_builds"] = n
        results["n_variants"] = n_variants
        results["env_restored"] = os.environ.get("WEAVE_JIT_COMPILE_ONLY") == env_before
        torch.cuda.synchronize()
        results["new_entries"] = len(_cache_entries() - before)

        # Real forwards across token counts / skews must not compile anything new.
        pre = _cache_entries()
        for nt in (1, 4, 68, 132, 256):
            for skew in (False, True):
                x = torch.randn((nt, H), generator=gen, device=dev, dtype=torch.bfloat16)
                scores = torch.rand((nt, E), generator=gen, device=dev)
                if skew:
                    scores[:, :8] += 10.0
                tw, ti = torch.topk(scores, K, dim=-1)
                tw = torch.softmax(tw.float(), dim=-1).to(torch.bfloat16)
                y = torch.empty((nt, H), device=dev, dtype=torch.bfloat16)
                weave_moe.weave_mega_moe(
                    y, w, sym_buffer=buf, hidden_states=x, topk_idx=ti.to(torch.int32),
                    topk_weights=tw, activation="silu", site=0,
                )
                torch.cuda.synchronize()
                assert bool(torch.isfinite(y).all()), f"non-finite nt={nt} skew={skew}"
        results["compiled_during_forwards"] = len(_cache_entries() - pre)
        results["ok"] = True
    except Exception as exc:
        import traceback

        results["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        results["ok"] = False
    queue.put((rank, results))
    try:
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        pass


def test_precompile_eliminates_mid_serving_jit():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    world = min(4, torch.cuda.device_count())
    if world < 4:
        pytest.skip("needs 4 GPUs for the bundled B300 EP4 profile")
    queue = mp.get_context("spawn").Queue()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, args=(world, port, queue), nprocs=world, join=True)
    collected = dict(queue.get(timeout=600) for _ in range(world))
    for rank, res in sorted(collected.items()):
        assert res.get("ok"), f"rank {rank}: {res.get('error')}"
        assert res["env_restored"], f"rank {rank}: WEAVE_JIT_COMPILE_ONLY left set"
        assert res["n_builds"] > 0
        if res["n_variants"] > 0:
            # (variants + compiled default) x bucket reps, deduped by cache key.
            assert res["n_builds"] >= res["n_variants"] + 1, res
            # new_entries may be 0 when the persistent JIT cache is already warm
            # from earlier runs; the invariant is that forwards compile nothing new.
            assert res["compiled_during_forwards"] == 0, (
                f"rank {rank}: {res['compiled_during_forwards']} kernels compiled "
                "during real forwards after precompile"
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
