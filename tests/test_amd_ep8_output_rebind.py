from dataclasses import fields
from types import SimpleNamespace

import pytest

from weave_moe.backends.amd._ep8_ipc_arena import _rebind_ep8_output
from weave_moe.include.amd.gfx942.ep8.support import ep8_overlap_abi


class FakeOutput:
    def __init__(self, ptr):
        self.ptr = ptr

    def data_ptr(self):
        return self.ptr


class RaisingOutput:
    def data_ptr(self):
        raise RuntimeError("new output data_ptr failed")


class AlwaysEqualOutput(FakeOutput):
    def __eq__(self, other):
        return isinstance(other, FakeOutput)


def make_common_ov1(final_output):
    common = {
        field.name: 0x1000 + 8 * index
        for index, field in enumerate(fields(ep8_overlap_abi.Ov1Extension))
        if field.name != "mode"
    }
    common.update(
        final_output=final_output,
        gemm_width=128,
        hidden=128,
        intermediate=128,
        n1_blocks=1,
        n2_blocks=1,
        block_m=16,
        comm_chunk_rows=1,
        role_config=0,
    )
    return common


def make_context(*, old_output=None, alias_storage=True):
    old_output = old_output if old_output is not None else FakeOutput(0xA000)
    common = make_common_ov1(old_output.data_ptr())
    ov1_full = ep8_overlap_abi.Ov1Extension(mode=0, **common)
    dispatch_kernarg = bytes(index % 251 for index in range(528))
    before, after = object(), object()
    return {
        "full_kernarg": dispatch_kernarg + ov1_full.pack(),
        "common_ov1": common,
        "ov1_full": ov1_full,
        "final_output": old_output,
        "output_storage": (
            old_output if alias_storage else FakeOutput(0xB000)
        ),
        "non_ipc_zero_tensors": [before, old_output, after],
        "extension": SimpleNamespace(pack_with_ck=lambda: dispatch_kernarg),
        "t_local": 4,
        "gemm2_output": object(),
        "zero_full": object(),
    }


def snapshot(ctx):
    return {
        "keys": set(ctx),
        "identities": {key: id(value) for key, value in ctx.items()},
        "common": dict(ctx["common_ov1"]),
        "zero_identities": [id(t) for t in ctx["non_ipc_zero_tensors"]],
        "kernarg": ctx["full_kernarg"],
        "ov1_pack": ctx["ov1_full"].pack(),
    }


def assert_unchanged(ctx, before):
    assert set(ctx) == before["keys"]
    assert {key: id(value) for key, value in ctx.items()} == before["identities"]
    assert ctx["common_ov1"] == before["common"]
    assert [id(t) for t in ctx["non_ipc_zero_tensors"]] == before["zero_identities"]
    assert ctx["full_kernarg"] == before["kernarg"]
    assert ctx["ov1_full"].pack() == before["ov1_pack"]


def test_output_rebind_reuses_context_and_repacks_only_ov1():
    ctx = make_context()
    old_output = ctx["final_output"]
    old_common = dict(ctx["common_ov1"])
    old_ov1 = ctx["ov1_full"]
    old_kernarg = ctx["full_kernarg"]
    zero_tensors = ctx["non_ipc_zero_tensors"]
    before, after = zero_tensors[0], zero_tensors[2]
    untouched = {
        key: ctx[key] for key in ("extension", "gemm2_output", "zero_full")
    }
    dispatch_kernarg = old_kernarg[:-len(old_ov1.pack())]
    new_output = FakeOutput(0xC000)

    assert _rebind_ep8_output(ctx, new_output, ep8_overlap_abi)

    expected_common = {**old_common, "final_output": new_output.data_ptr()}
    expected_ov1 = ep8_overlap_abi.Ov1Extension(mode=0, **expected_common)
    assert ctx["common_ov1"] == expected_common
    assert ctx["ov1_full"] is not old_ov1
    assert ctx["ov1_full"] == expected_ov1
    assert ctx["ov1_full"].mode == 0
    assert ctx["full_kernarg"] == dispatch_kernarg + expected_ov1.pack()
    assert len(ctx["full_kernarg"]) == 800

    assert ctx["final_output"] is new_output
    assert ctx["output_storage"] is new_output
    assert ctx["non_ipc_zero_tensors"] is zero_tensors
    assert len(zero_tensors) == 3
    assert zero_tensors[0] is before
    assert zero_tensors[1] is new_output
    assert zero_tensors[2] is after

    for key, value in untouched.items():
        assert ctx[key] is value

    # Previously published kernel arguments remain bound to the old output.
    assert old_ov1.final_output == old_output.data_ptr()
    assert old_kernarg == dispatch_kernarg + old_ov1.pack()


def test_zero_tensor_replacement_uses_identity_not_equality():
    old_output = AlwaysEqualOutput(0xA000)
    ctx = make_context(old_output=old_output)
    zero_tensors = ctx["non_ipc_zero_tensors"]
    before, after = zero_tensors[0], zero_tensors[2]
    equal_decoy = AlwaysEqualOutput(0xD000)
    zero_tensors.insert(0, equal_decoy)
    new_output = AlwaysEqualOutput(0xC000)

    assert _rebind_ep8_output(ctx, new_output, ep8_overlap_abi)

    assert ctx["non_ipc_zero_tensors"] is zero_tensors
    assert [id(t) for t in zero_tensors] == [
        id(equal_decoy), id(before), id(new_output), id(after)
    ]


@pytest.mark.parametrize(
    ("new_output", "exception"),
    [
        (RaisingOutput(), RuntimeError),
        (FakeOutput(0x2001), ValueError),
    ],
    ids=["data_ptr-failure", "ov1-pack-validation-failure"],
)
def test_new_output_failure_preserves_live_state_and_old_kernarg(new_output, exception):
    ctx = make_context()
    before = snapshot(ctx)

    with pytest.raises(exception):
        _rebind_ep8_output(ctx, new_output, ep8_overlap_abi)

    assert_unchanged(ctx, before)


def test_empty_cell_keeps_its_backing_storage():
    ctx = make_context(alias_storage=False)
    ctx["t_local"] = 0
    before = snapshot(ctx)
    assert not _rebind_ep8_output(ctx, FakeOutput(0xC000), ep8_overlap_abi)
    assert_unchanged(ctx, before)
