"""Unit tests for AMD EP8 runtime Part 2: general ABI installer and MaxIpcArena."""
from __future__ import annotations

import types
import pytest
import torch
from weave_moe.mega import ep8_runtime as rt


def test_install_general_ep8_abi_raises_max_topk_and_validates_geometry():
    abi = types.SimpleNamespace(MAX_TOPK=8)

    class _FakeOv1:
        __dataclass_fields__ = {"final_output": None}
        def __init__(self, **kw):
            self.__dict__.update(kw)

    rt.install_general_ep8_abi(abi, types.SimpleNamespace(Ov1Extension=_FakeOv1))
    assert abi.MAX_TOPK == 16
    base = dict(hidden=2048, intermediate=1024, gemm_width=128, n1_blocks=8,
                n2_blocks=16, block_m=64, mode=0, role_config=1, comm_chunk_rows=1)
    _FakeOv1(final_output=0x1000, **base)._check()
    with pytest.raises(ValueError, match="8-byte-aligned"):
        _FakeOv1(final_output=0x1003, **base)._check()


def test_max_ipc_arena_slice_bounds_and_close():
    closed = [0]

    class _FakeViews:
        def __init__(self, buffers, rank, world_size):
            self.base = int(buffers["ipc_arena"].data_ptr())
        def pointer(self, name, peer, offset):
            return self.base + offset
        def close(self):
            closed[0] += 1

    abi = types.SimpleNamespace(META_HEADER=64, META_STRIDE=32, PROGRESS_BYTES=64)
    arena = rt.MaxIpcArena(torch=torch, Ep8IpcViews=_FakeViews, abi=abi, rank=0, world=2,
                           max_capacity=16, max_hidden=256, device=torch.device("cpu"))
    assert arena.slice_tensor("home_arrival", (16,), torch.uint32).shape == (16,)
    assert arena.peer_ptr("home_arrival", 1, 0) >= arena.offsets["home_arrival"]
    with pytest.raises(RuntimeError, match="arena cap"):
        arena.slice_tensor("home_arrival", (1024 * 1024,), torch.uint32)
    arena.close()
    arena.close()
    assert closed[0] == 1
