"""Run the real HIP launcher on a non-default stream, checking each guard byte."""

import ctypes

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def device():
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip("HIP/ROCm is not visible")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.fixture
def zero(device):
    from weave_moe.backends.amd.amd_co import AMDCoRegistry

    launcher_path, _ = AMDCoRegistry().ensure_runtime_libs()
    fn = ctypes.CDLL(str(launcher_path)).megakernel_zero_regions
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char),
        ctypes.c_size_t,
    ]
    fn.restype = ctypes.c_int
    return fn


def _layout(count):
    groups = []
    for i in range(count):
        offset = 16 + (i & 1)
        size = (1 << 20) + 3 if i == 8 else (1, 15, 16, 17, 0)[i % 5]
        groups.append((offset + size + 18, [(offset, size)]))
    return groups


def _run(fn, device, groups):
    stream = torch.cuda.Stream(device=device)
    assert stream.cuda_stream != torch.cuda.default_stream(device).cuda_stream
    with torch.cuda.device(device), torch.cuda.stream(stream):
        xs = [torch.empty(n, dtype=torch.uint8, device=device) for n, _ in groups]
        for x in xs:
            x.fill_(0xA5)
        expected = [x.clone() for x in xs]
        for want, (_, regions) in zip(expected, groups):
            for offset, size in regions:
                want[offset : offset + size].zero_()
        flat = [
            (x, offset, size) for x, (_, regions) in zip(xs, groups) for offset, size in regions
        ]
        ptrs = (ctypes.c_uint64 * len(flat))(*[x.data_ptr() + offset for x, offset, _ in flat])
        sizes = (ctypes.c_size_t * len(flat))(*[size for _, _, size in flat])
        err = ctypes.create_string_buffer(256)
        rc = fn(ptrs, sizes, len(flat), ctypes.c_void_p(stream.cuda_stream), err, len(err))
        actual = [x.clone() for x in xs]  # Same-stream read ordered after zeroing.
    stream.synchronize()
    assert rc == 0, err.value.decode("utf-8", "replace")
    for got, want in zip(actual, expected):
        assert torch.equal(got.cpu(), want.cpu())


@pytest.mark.parametrize("count", [17, 18])
def test_region_paths_and_nondefault_stream_order(zero, device, count):
    _run(zero, device, _layout(count))


def test_overlaps(zero, device):
    _run(zero, device, [(96, [(0, 1), (1, 15), (3, 17), (10, 16), (10, 17), (64, 15)])])


def test_guards(zero, device):
    err = ctypes.create_string_buffer(256)
    assert zero(None, None, 0, None, None, 0) == 0
    assert zero(None, None, -1, None, err, len(err)) != 0
    stream = torch.cuda.Stream(device=device)
    ptrs = (ctypes.c_uint64 * 2)(0, 0)
    sizes = (ctypes.c_size_t * 2)(1, 0)
    handle = ctypes.c_void_p(stream.cuda_stream)
    assert zero(None, sizes, 1, handle, err, len(err)) != 0
    assert zero(ptrs, None, 1, handle, err, len(err)) != 0
    assert zero(ptrs, sizes, 2, handle, err, len(err)) != 0
