"""The NVFP4 FP8 combine is an opt-in public knob, never a default.

`WEAVE_V2_FP8_COMBINE` translates to upstream's `DG_USE_FP8_COMBINE`. Upstream implements
the FP8 combine (expert output quantized to FP8 for the cross-card writeback, dequantized by
the receiver) but leaves it OFF, and weave keeps that default: it roughly halves the return
traffic but the output is no longer bit-identical to upstream's BF16 combine, so it must be
opted into explicitly and must never be chosen by the cost model.

The FP8 combine halves the combine region of the symmetric buffer and every later region is
chained off its end, so the hook must reach sizing, slicing and launch identically, and every
rank must agree on it. These tests pin:

* unset defaults to upstream's BF16 combine (same size as `WEAVE_V2_FP8_COMBINE=0`), for every
  capacity and shape -- including the wide-row shapes the old auto-default used to turn on,
* `WEAVE_V2_FP8_COMBINE=1` is the only way to enable it, and it shrinks the buffer,
* the layout (not just the total size) changes: the post-combine `x_scales` view shifts,
* sizing and slicing agree: a buffer sized for FP8 cannot be sliced as BF16,
* an explicit `DG_USE_FP8_COMBINE` is still honoured,
* fp8xfp4 is untouched by the knob's default,
* neither hook survives the call, and a previous value is restored,
* (GPU, 2 ranks) ranks that disagree on the knob fail the buffer rendezvous.

The size/layout cases are pure host arithmetic and run without a GPU. The cross-rank case
needs CUDA + 2 GPUs and is skipped otherwise. Skipped when `weave_moe._C.v2` is not built.
"""
import os
import subprocess
import sys
import unittest

HOOKS = ("WEAVE_V2_FP8_COMBINE", "DG_USE_FP8_COMBINE")

# (hidden, intermediate) for the six acceptance shapes. The first four have hidden/inter >= 3
# and were auto-enabled by the retired default; the last two have ratio 2.
SHAPES = ((2048, 512), (3072, 1024), (4096, 1024), (8192, 2048), (6144, 3072), (4096, 2048))
CAPACITIES = (1920, 3840, 5760)


def _load():
    try:
        from weave_moe import _C
    except Exception:
        return None
    return getattr(_C, "v2", None)


class V2Fp8CombineDefault(unittest.TestCase):
    def setUp(self):
        self.v2 = _load()
        if self.v2 is None:
            self.skipTest("weave_moe._C.v2 not built")
        self._saved = {k: os.environ.get(k) for k in HOOKS}
        for k in HOOKS:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _size(self, mma="nvfp4xnvfp4", capacity=5760, hidden=4096, inter=1024):
        return self.v2.get_symm_buffer_size_for_mega_moe(
            4, 256, capacity, 8, hidden, inter, mma, "swiglu", 0)

    def test_unset_defaults_to_upstreams_bf16_combine(self):
        # Every capacity x shape, including the wide-row shapes the old auto-default enabled.
        for capacity in CAPACITIES:
            for hidden, inter in SHAPES:
                default = self._size(capacity=capacity, hidden=hidden, inter=inter)
                os.environ["WEAVE_V2_FP8_COMBINE"] = "0"
                off = self._size(capacity=capacity, hidden=hidden, inter=inter)
                os.environ.pop("WEAVE_V2_FP8_COMBINE", None)
                self.assertEqual(default, off, f"cap={capacity} H={hidden} I={inter}")

    def test_explicit_on_is_the_only_way_to_shrink_the_buffer(self):
        for hidden, inter in SHAPES:
            off = self._size(hidden=hidden, inter=inter)
            os.environ["WEAVE_V2_FP8_COMBINE"] = "1"
            on = self._size(hidden=hidden, inter=inter)
            os.environ.pop("WEAVE_V2_FP8_COMBINE", None)
            self.assertLess(on, off, f"H={hidden} I={inter}")

    def test_explicit_zero_matches_the_default(self):
        default = self._size()
        os.environ["WEAVE_V2_FP8_COMBINE"] = "0"
        self.assertEqual(self._size(), default)

    def test_explicit_upstream_hook_is_honoured(self):
        off = self._size()
        os.environ["DG_USE_FP8_COMBINE"] = "1"
        self.assertLess(self._size(), off)
        os.environ["DG_USE_FP8_COMBINE"] = "0"
        self.assertEqual(self._size(), off)

    def test_weave_knob_overrides_the_upstream_hook(self):
        os.environ["DG_USE_FP8_COMBINE"] = "0"
        off = self._size()
        os.environ["WEAVE_V2_FP8_COMBINE"] = "1"
        self.assertLess(self._size(), off)

    def test_fp8xfp4_default_is_untouched(self):
        default = self._size(mma="fp8xfp4")
        os.environ["WEAVE_V2_FP8_COMBINE"] = "0"
        self.assertEqual(self._size(mma="fp8xfp4"), default)

    def test_layout_shifts_the_post_combine_region(self):
        # x_scales is chained after the combine region, so toggling the knob must move it.
        import torch
        off = self._size()
        os.environ["WEAVE_V2_FP8_COMBINE"] = "1"
        on = self._size()
        os.environ.pop("WEAVE_V2_FP8_COMBINE", None)
        big = torch.empty(off, dtype=torch.int8)
        args = (4, 256, 5760, 8, 4096, 1024, "nvfp4xnvfp4", "swiglu", 0)
        v_off = self.v2.slice_symm_buffer_for_mega_moe(big, *args)
        os.environ["WEAVE_V2_FP8_COMBINE"] = "1"
        v_on = self.v2.slice_symm_buffer_for_mega_moe(big, *args)
        os.environ.pop("WEAVE_V2_FP8_COMBINE", None)
        base = big.data_ptr()
        xs_off = v_off[-1].data_ptr() - base
        xs_on = v_on[-1].data_ptr() - base
        self.assertNotEqual(xs_off, xs_on, "x_scales must shift when the combine region shrinks")
        self.assertGreater(xs_off, xs_on, "FP8 combine must move x_scales earlier")
        self.assertLessEqual(xs_off - xs_on, off - on, "the shift cannot exceed the total saving")

    def test_sizing_and_slicing_agree_when_toggled(self):
        import torch
        os.environ["WEAVE_V2_FP8_COMBINE"] = "1"
        on = self._size()
        os.environ.pop("WEAVE_V2_FP8_COMBINE", None)
        args = (4, 256, 5760, 8, 4096, 1024, "nvfp4xnvfp4", "swiglu", 0)
        buf = torch.empty(on, dtype=torch.int8)
        # Sized for FP8, sliced for FP8: fine.
        os.environ["WEAVE_V2_FP8_COMBINE"] = "1"
        self.v2.slice_symm_buffer_for_mega_moe(buf, *args)
        os.environ.pop("WEAVE_V2_FP8_COMBINE", None)
        # Same buffer sliced as BF16 needs more bytes than it has: must reject.
        with self.assertRaises(Exception):
            self.v2.slice_symm_buffer_for_mega_moe(buf, *args)

    def test_no_hook_leaks_out_of_the_call(self):
        self._size()
        os.environ["WEAVE_V2_FP8_COMBINE"] = "1"
        self._size()
        os.environ.pop("WEAVE_V2_FP8_COMBINE", None)
        for k in HOOKS:
            self.assertNotIn(k, os.environ)

    def test_previous_hook_value_is_restored(self):
        os.environ["DG_USE_FP8_COMBINE"] = "0"
        os.environ["WEAVE_V2_FP8_COMBINE"] = "1"
        self._size()
        self.assertEqual(os.environ["DG_USE_FP8_COMBINE"], "0")
        self.assertEqual(os.environ["WEAVE_V2_FP8_COMBINE"], "1")


def _cross_rank_worker(rank, world_size, queue):
    # Rank 0 opts into the FP8 combine, rank 1 stays on BF16: the two symmetric buffers are
    # different sizes, so the rendezvous must fail rather than silently mis-layout the combine.
    import os
    os.environ["WEAVE_V2_FP8_COMBINE"] = "1" if rank == 0 else "0"
    import torch
    from weave_moe.utils.dist import init_dist
    from weave_moe.mega.v2 import SymmBufferV2
    _, _, group = init_dist(rank, world_size)
    try:
        SymmBufferV2(group, 256, 5760, 8, 4096, 1024, mma_type="nvfp4xnvfp4")
        queue.put((rank, "ok"))
    except Exception as e:  # noqa: BLE001 - any rejection is the expected outcome
        queue.put((rank, "raised:" + type(e).__name__))


def _cross_rank_main():
    import random
    import torch
    import torch.multiprocessing as mp
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(random.randint(20000, 60000))
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = []
    for rank in range(2):
        p = ctx.Process(target=_cross_rank_worker, args=(rank, 2, queue))
        p.start()
        procs.append(p)
    results = {}
    for _ in range(2):
        rank, verdict = queue.get(timeout=150)
        results[rank] = verdict
    for p in procs:
        p.join(timeout=30)
        if p.is_alive():
            p.terminate()
    ok = all(v.startswith("raised") for v in results.values()) and len(results) == 2
    print("cross-rank results:", results, "ok=", ok)
    sys.exit(0 if ok else 1)


class V2Fp8CombineCrossRank(unittest.TestCase):
    def test_inconsistent_ranks_fail_the_rendezvous(self):
        v2 = _load()
        if v2 is None:
            self.skipTest("weave_moe._C.v2 not built")
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            self.skipTest("needs CUDA + 2 GPUs")
        try:
            import torch.distributed._symmetric_memory  # noqa: F401
        except Exception:
            self.skipTest("torch symmetric memory unavailable")
        env = dict(os.environ)
        for k in HOOKS:
            env.pop(k, None)
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--cross-rank"],
                           env=env, capture_output=True, text=True, timeout=240)
        self.assertEqual(r.returncode, 0,
                         f"cross-rank check failed:\n{r.stdout}\n{r.stderr}")


if __name__ == "__main__":
    if "--cross-rank" in sys.argv:
        _cross_rank_main()
    else:
        unittest.main()