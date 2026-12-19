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
"""Regression: idle (0-token) EP ranks must keep selector collectives in lockstep.

History: the old version-keyed selector caches let an idle rank (whose
``topk_idx._version`` never advanced because ``stage_inputs`` early-returned at
``t == 0``) hit the cache and skip the feature all-reduce that busy ranks still
issued -> EP collective desync -> grid-sync deadlock in serving with idle DP
ranks (fixed by a3a3f29, then made structural by the fixed-lag runtime).

The current runtime (``mega/selector.py`` + ``periodic.PeriodicEngine``) advances
a per-buffer step counter on every forward (idle ranks included), extracts each
site's routing locally on extract steps, and issues ONE batched feature
all-reduce per recompute step (every RECOMPUTE_N steps) carrying all sites'
features; decode (few global tokens) uses a fixed config with no collective.
Plus a one-time ``agreement.agree`` all_gather_object per (buffer, mma_type).
This test counts the collectives each rank actually issues while replaying the
serving pattern (unequal token counts including idle ranks, multiple sites
sharing one buffer) and asserts:
  * every rank issues the same number of collectives (lockstep);
  * with a calibrated profile loaded, a batched flush really happens (count > 0)
    and far fewer collectives than layer-steps, with every rank picking the same
    variant each step;
  * repeated non-uniform forwards with idle ranks complete finite without hanging.

Skipped when CUDA or the optional ``weave_moe`` package is absent.
"""

import datetime
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

weave_moe = pytest.importorskip("weave_moe", reason="optional weave_moe package is not installed")

CAP = 256
# Unequal per-rank token counts, including fully-idle ranks (the serving pattern).
# Large global counts (> DECODE_GLOBAL_TOKENS) exercise the batched-flush path
# with idle ranks; the all-zero forward exercises the collective-free decode path.
COUNT_SEQ = ([200, 0, 0, 0], [256, 0, 0, 0], [0, 0, 0, 0], [200, 0, 0, 0], [128, 64, 0, 0])


def _run_arm(buf, w, world, rank, counts_seq, sites, dev):
    """Replay forwards; return (finite, per-step selection log, collective counts)."""
    gen = torch.Generator(device=dev).manual_seed(11 + rank)
    E, K, H = buf.num_experts, buf.num_topk, buf.hidden
    finite = True
    sel_log = []
    for counts in counts_seq:
        nt = counts[rank]
        for site in range(sites):
            x = torch.randn((nt, H), generator=gen, device=dev, dtype=torch.bfloat16)
            if nt:
                scores = torch.rand((nt, E), generator=gen, device=dev)
                tw, ti_r = torch.topk(scores, K, dim=-1)
                tw = torch.softmax(tw.float(), dim=-1).to(torch.bfloat16)
                ti_r = ti_r.to(torch.int32)
            else:
                tw = torch.zeros((0, K), device=dev, dtype=torch.bfloat16)
                ti_r = torch.zeros((0, K), device=dev, dtype=torch.int32)
            y = torch.empty((nt, H), device=dev, dtype=torch.bfloat16)
            weave_moe.weave_mega_moe(
                y, w, sym_buffer=buf, hidden_states=x, topk_idx=ti_r, topk_weights=tw,
                activation="silu", num_global_tokens=sum(counts),
                tokens_uniform=len(set(counts)) == 1, site=site,
            )
            torch.cuda.synchronize()
            if nt and not bool(torch.isfinite(y).all()):
                finite = False
            sel = buf.last_selection
            sel_log.append((tuple(counts), site, sel.source, sel.variant))
        dist.barrier()
    return finite, sel_log


def _worker(rank, world, port, queue):
    results = {}
    try:
        torch.cuda.set_device(rank)
        dist.init_process_group(
            "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
            timeout=datetime.timedelta(seconds=120),
        )
        dev = torch.device("cuda")

        # Count the collectives the selector issues on this rank.
        counts = {"all_reduce": 0, "all_gather_object": 0}
        orig_ar, orig_ago = dist.all_reduce, dist.all_gather_object

        def counting_all_reduce(*a, **kw):
            counts["all_reduce"] += 1
            return orig_ar(*a, **kw)

        def counting_all_gather_object(*a, **kw):
            counts["all_gather_object"] += 1
            return orig_ago(*a, **kw)

        dist.all_reduce = counting_all_reduce
        dist.all_gather_object = counting_all_gather_object

        gen = torch.Generator(device=dev).manual_seed(7 + rank)
        arms = {}
        try:
            # Arm 1: bf16 small shape, no profile -> compiled_default branch.
            # Guards the one-time agreement lockstep and idle-rank kernel launches.
            E, K, H, I = 8, 2, 512, 512
            buf = weave_moe.allocate_symm_buffer(
                dist.group.WORLD, num_experts=E, num_max_tokens_per_rank=CAP, num_topk=K,
                hidden_size=H, intermediate_size=I, precision_mode="bf16", activation="silu",
            )
            epr = E // world
            w13 = torch.randn((epr, 2 * I, H), generator=gen, device=dev, dtype=torch.bfloat16) * 0.05
            w2 = torch.randn((epr, H, I), generator=gen, device=dev, dtype=torch.bfloat16) * 0.05
            w = weave_moe.transform_moe_weights(
                w13, w2, precision_mode="bf16", weight_format="auto", activation="silu"
            )
            before = dict(counts)
            finite, sel_log = _run_arm(buf, w, world, rank, COUNT_SEQ, 2, dev)
            arms["bf16"] = {
                "finite": finite,
                "sel_log": sel_log,
                "collectives": {k: counts[k] - before[k] for k in counts},
            }

            # Arm 2: fp8xfp4 shape with a bundled B300 EP4 L1 profile -> costmodel
            # branch with a per-step feature all-reduce (where the old bug lived).
            E, K, H, I = 256, 8, 2048, 512
            buf = weave_moe.allocate_symm_buffer(
                dist.group.WORLD, num_experts=E, num_max_tokens_per_rank=CAP, num_topk=K,
                hidden_size=H, intermediate_size=I, precision_mode="fp8xfp4", activation="silu",
            )
            epr = E // world
            w13 = torch.randn((epr, 2 * I, H), generator=gen, device=dev, dtype=torch.bfloat16) * 0.05
            w2 = torch.randn((epr, H, I), generator=gen, device=dev, dtype=torch.bfloat16) * 0.05
            w = weave_moe.transform_moe_weights(
                w13, w2, precision_mode="fp8xfp4", weight_format="mxfp4", activation="silu"
            )
            before = dict(counts)
            finite, sel_log = _run_arm(buf, w, world, rank, COUNT_SEQ, 2, dev)
            arms["fp8xfp4"] = {
                "finite": finite,
                "sel_log": sel_log,
                "collectives": {k: counts[k] - before[k] for k in counts},
            }
        finally:
            dist.all_reduce, dist.all_gather_object = orig_ar, orig_ago
        results["arms"] = arms
    except Exception as exc:
        import traceback

        results["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    queue.put((rank, results))
    try:
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        pass


def test_idle_rank_selector_lockstep():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    world = min(4, torch.cuda.device_count())
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    queue = mp.get_context("spawn").Queue()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, args=(world, port, queue), nprocs=world, join=True)
    collected = dict(queue.get(timeout=120) for _ in range(world))
    for rank, results in sorted(collected.items()):
        assert "error" not in results, f"rank {rank}: {results.get('error')}"
    for arm in ("bf16", "fp8xfp4"):
        per_rank = {r: collected[r]["arms"][arm] for r in collected}
        ref = per_rank[0]
        for rank, res in sorted(per_rank.items()):
            assert res["finite"], f"arm {arm} rank {rank}: idle-rank forward not finite"
            assert res["collectives"] == ref["collectives"], (
                f"arm {arm}: collective desync: rank0={ref['collectives']} "
                f"rank{rank}={res['collectives']}"
            )
            assert res["sel_log"] == ref["sel_log"], (
                f"arm {arm}: rank {rank} selection log differs from rank0 "
                "(ranks must pick the same variant every step)"
            )
        # The one-time agreement collective must have happened on every rank.
        assert ref["collectives"]["all_gather_object"] >= 1, f"arm {arm}: no agreement collective"
        # When the costmodel branch is active (profile matched this hardware),
        # the batched flush all-reduce must really run (at least once), and far
        # fewer times than there are layer-steps (periodic + batched, not per-layer).
        if any(s == "costmodel" for _, _, s, _ in ref["sel_log"]):
            n_steps = len(ref["sel_log"])
            n_ar = ref["collectives"]["all_reduce"]
            assert 1 <= n_ar < n_steps, (
                f"arm {arm}: expected a batched flush (1 <= all_reduce < {n_steps}), got {n_ar}"
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
