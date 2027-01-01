import array
from types import SimpleNamespace

import pytest
from weave_moe.mega._hip_picker import (
    AMD_COEFF_STRIDE, AMD_META_STRIDE, _validate_table, abi,
)

EXPERTS = 16


@pytest.fixture
def mixed_table():
    params = array.array("d", [0.0] * (2 * AMD_COEFF_STRIDE))
    for offset, bm1, bm2 in ((0, 16, 32), (AMD_COEFF_STRIDE, 32, 16)):
        params[offset + 25] = bm1
        params[offset + 26] = bm2
    meta = array.array("i", [abi.HW_META_MAGIC, 8, 2, 2])
    meta.extend((0, 1, 0, 0, 16))
    meta.extend((1, 0, 1, 0, 32))
    return SimpleNamespace(
        layout="tiered5", world=8, epr=2, num_variants=2,
        default_idx=0, bms=(16, 32), names=("fixed", "adaptive"),
        params_buf=params, meta_buf=meta,
        adtab_buf=array.array("d", range(20)),
    )


def test_positive_acceptance(mixed_table):
    assert _validate_table(mixed_table, EXPERTS) == ((16, 32), 0)


@pytest.mark.parametrize("field,value", [
    ("num_variants", 0), ("num_variants", 129),
    ("default_idx", -2), ("default_idx", 2),
])
def test_bounds(mixed_table, field, value):
    setattr(mixed_table, field, value)
    with pytest.raises(ValueError):
        _validate_table(mixed_table, EXPERTS)


@pytest.mark.parametrize("index", [-1, 2])
def test_block_size_index_bounds(mixed_table, index):
    mixed_table.meta_buf[abi.HW_META_HEADER] = index
    with pytest.raises(ValueError, match="block-size index"):
        _validate_table(mixed_table, EXPERTS)


@pytest.mark.parametrize("variant", [0, 1])
def test_bad_offset(mixed_table, variant):
    mixed_table.meta_buf[abi.HW_META_HEADER + variant * AMD_META_STRIDE + 3] = 1
    with pytest.raises(ValueError, match="adaptive-table offset"):
        _validate_table(mixed_table, EXPERTS)


def test_invalid_magic(mixed_table):
    mixed_table.meta_buf[0] += 1
    with pytest.raises(ValueError, match="metadata header"):
        _validate_table(mixed_table, EXPERTS)


def test_unknown_flags(mixed_table):
    mixed_table.meta_buf[abi.HW_META_HEADER + 2] = 4
    with pytest.raises(ValueError, match="unsupported.*flags"):
        _validate_table(mixed_table, EXPERTS)


@pytest.mark.parametrize("field", ["params_buf", "meta_buf", "adtab_buf"])
def test_truncated_buffers(mixed_table, field):
    getattr(mixed_table, field).pop()
    with pytest.raises(ValueError):
        _validate_table(mixed_table, EXPERTS)


@pytest.mark.parametrize("field", ["params_buf", "adtab_buf"])
def test_nan(mixed_table, field):
    getattr(mixed_table, field)[0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        _validate_table(mixed_table, EXPERTS)


def test_dtype_mismatch(mixed_table):
    mixed_table.params_buf = array.array("f", mixed_table.params_buf)
    with pytest.raises(TypeError, match="invalid packed d buffer type"):
        _validate_table(mixed_table, EXPERTS)


def test_build_and_startup_opt_in_are_independent(monkeypatch):
    from weave_moe.mega import _hip_picker
    from weave_moe.mega._startup_env import capture_startup_env
    from weave_moe.costmodel.selector import RuntimeSelector

    assert not capture_startup_env({"WEAVE_BUILD_HIP_PICKER": "1"}).hip_picker
    env = capture_startup_env({"WEAVE_HIP_PICKER": "1"})
    assert env.hip_picker and not env.cuda_picker and not env.manual_keys
    engine = RuntimeSelector(env)._periodic
    assert engine._device_picker and engine._hip_picker and not engine._cuda_picker
    monkeypatch.setattr(_hip_picker, "find_spec", lambda name: None)
    assert not _hip_picker.available(None)
