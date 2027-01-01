"""Compare the CUDA fixed-table picker with the independent Python path."""

import ctypes
import json
import shutil
import subprocess
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.cuda, reason="requires a CUDA device"
)

SHIM = r"""#include "csrc/nv/routing_pick.cuh"

extern "C" int evaluate(
    const int32_t* vec, int64_t* rows, int64_t* hist, const double* params, const int32_t* meta,
    const double* adtab, const int32_t* bms, int E, int world, int n_bm, int variants, int def,
    int def_bm, double guard, double scale, int32_t* out_idx, double* out_time, cudaStream_t stream) {
    return deep_gemm::routing_features::launch_pick_fixed(
        vec, rows, hist, params, meta, adtab, bms, E, world, n_bm, variants, def,
        def_bm, guard, scale, out_idx, out_time, stream);
}
"""


@pytest.fixture(scope="module")
def evaluate(tmp_path_factory):
    nvcc = shutil.which("nvcc")
    if not nvcc:
        pytest.skip("nvcc is required to compile the test shim")
    root = Path(__file__).resolve().parents[1]
    tmp = tmp_path_factory.mktemp("routing")
    cu = tmp / "pick.cu"
    cu.write_text(SHIM)
    so = tmp / "pick.so"
    major, minor = torch.cuda.get_device_capability()
    subprocess.run(
        [
            nvcc,
            "-O3",
            "--std=c++17",
            "--shared",
            "-Xcompiler=-fPIC,-ffp-contract=off",
            "--fmad=false",
            "--expt-relaxed-constexpr",
            f"-arch=sm_{major}{minor}",
            "-I",
            str(root),
            str(cu),
            "-o",
            str(so),
        ],
        check=True,
    )
    ev = ctypes.CDLL(str(so)).evaluate
    ptr = ctypes.c_void_p
    ev.argtypes = [ptr] * 7 + [ctypes.c_int] * 6 + [ctypes.c_double] * 2 + [ptr] * 3
    ev.restype = ctypes.c_int
    return ev


def load_table(tag, shape):
    from weave_moe.costmodel import model
    from weave_moe.mega import hwmodel as hm

    nv = tag == "B"
    name = (
        "hwmodel__sm100_nvidia_b200_152sm_ep4__fp8xfp4.json"
        if nv
        else "hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8__v1.json"
    )
    doc = json.loads((Path(model.__file__).parent / "profiles" / name).read_text())
    hp = hm.HwParams.from_dict(doc)
    hw = model.find_hw_profile(doc["hw_id"])
    dims = dict(
        zip("EKHI", shape), ep=4 if nv else 8, mma_type=doc["precision"], kernel_base="v2" if nv else "v1"
    )
    vs = model.filter_legal_variants(hm.variants_from_doc(doc), dims, hp.family)
    return model.pack_hw_table(hp, hw, vs, dims)


def histograms(E, world, epr):
    yield "zero", [0] * E
    yield "ties", [64] * E
    skew = [0] * E
    for r in range(world):
        skew[r * epr + r % epr] = 4096 + 257 * r
    yield "skew", skew
    edge = [
        0,
        1,
        15,
        16,
        17,
        31,
        32,
        33,
        47,
        48,
        63,
        64,
        65,
        95,
        96,
        127,
        128,
        129,
        159,
        160,
        175,
        176,
        191,
        192,
        255,
        256,
        257,
    ]
    yield "mixed-tiers", [edge[i % len(edge)] for i in range(E)]
    for m in edge[1:]:
        h = [0] * E
        for r in range(world):
            h[r * epr] = m
        yield f"tier-{m}", h
    for target in (2544, 2560, 2576):  # cap64 switch: 16-rounded rows per rank
        q, rem = divmod(target // 16, epr)
        h = [16 * (q + (i % epr < rem)) for i in range(E)]
        yield f"cap64-{target}", h


@pytest.mark.parametrize(
    "tag,shape",
    [
        ("B", (512, 10, 4096, 1024)),
        ("B", (128, 4, 6144, 3072)),
        ("H", (256, 8, 2048, 512)),
        ("H", (512, 10, 8192, 2048)),
    ],
)
def test_selection(evaluate, tag, shape, monkeypatch):
    from weave_moe.costmodel import model
    from weave_moe.mega.features import reduce_routing_vec

    monkeypatch.setattr(model, "_CPP_HW_VEC", None)
    monkeypatch.setattr(model, "_CPP_HW_ROWS", None)
    tab = load_table(tag, shape)
    assert tab.layout == "fixed"
    E, world, epr = shape[0], tab.world, tab.epr
    with torch.cuda.stream(torch.cuda.Stream()):
        # Use the actual stream handle, including during CUDA graph capture.
        stream = torch.cuda.current_stream()

        def tensor(v, dtype):
            return torch.tensor(list(v), dtype=dtype, device="cuda")

        params = tensor(tab.params_buf, torch.float64)
        meta = tensor(tab.meta_buf, torch.int32)
        adtab = tensor(tab.adtab_buf, torch.float64)
        bms = tensor(tab.bms, torch.int32)
        rows = torch.empty((world, 18 + len(tab.bms)), dtype=torch.int64, device="cuda")
        hist = torch.empty(E, dtype=torch.int64, device="cuda")
        vec = torch.empty(E + 2 * world, dtype=torch.int32, device="cuda")
        idx = torch.empty(1, dtype=torch.int32, device="cuda")
        times = torch.empty(2, dtype=torch.float64, device="cuda")
        data = [x.data_ptr() for x in (vec, rows, hist, params, meta, adtab, bms)]

        def launch(default_bm, guard, scale, variants=tab.num_variants):
            return evaluate(
                *data,
                E,
                world,
                len(tab.bms),
                variants,
                tab.default_idx,
                default_bm,
                guard,
                scale,
                idx.data_ptr(),
                times.data_ptr(),
                stream.cuda_stream,
            )

        assert launch(-1, 0.0, 1.0, 129) != 0
        assert launch(-1, 0.0, float("nan")) != 0
        for scale, guard, default_bm in ((1.0, 0.0, -1), (0.5, 0.2, 64), (1.75, 1.0, 128)):
            vec.zero_()
            assert launch(default_bm, guard, scale) == 0
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                assert launch(default_bm, guard, scale) == 0
            for name, h in histograms(E, world, epr):
                sums = [sum(h[r * epr : (r + 1) * epr]) for r in range(world)]
                raw = h + sums + [(x + 1) // 2 for x in sums]
                scaled = [int(x * scale + 0.5) for x in raw]
                want = model.select_hw_table_vec(
                    tab, raw, E, world, default_block_m=default_bm, guard_residual=guard, scale=scale
                )
                vec.copy_(tensor(raw, torch.int32))
                graph.replay()
                assert idx.item() == want[0], name
                expected = torch.tensor(want[1:], dtype=torch.float64, device="cpu")
                assert torch.equal(times.cpu().view(torch.int64), expected.view(torch.int64)), name
                assert hist.cpu().tolist() == scaled[:E], name
                assert rows.cpu().tolist() == reduce_routing_vec(scaled, E, world, tab.bms), name


@pytest.mark.parametrize("tag,shape", [("B", (512, 10, 4096, 1024)), ("H", (256, 8, 2048, 512))])
def test_fixed_cuda_binding(tag, shape):
    from weave_moe import _C
    from weave_moe.costmodel import model

    picker = getattr(_C, "_FixedRoutingPicker", None)
    if picker is None:
        pytest.skip("set WEAVE_BUILD_CUDA_PICKER=1 and rebuild the extension")

    tab = load_table(tag, shape)
    device = torch.cuda.current_device()
    stream = torch.cuda.Stream()
    e, w = shape[0], tab.world
    meta = list(tab.meta_buf)

    def prepare(header):
        return picker(
            device, e, w, tab.default_idx, list(tab.bms), list(tab.params_buf), header, list(tab.adtab_buf)
        )

    with torch.cuda.stream(stream):
        for col, value in [(0, 0), (2, 0), (4, -1), (6, 1), (7, len(tab.adtab_buf)), (8, 257), (12, 0)]:
            bad = meta.copy()
            bad[col] = value
            with pytest.raises(RuntimeError):
                prepare(bad)

        plan = prepare(meta)
        vec = torch.zeros(e + 2 * w, dtype=torch.int32, device=device)
        idx = torch.empty(1, dtype=torch.int32, device=device)
        times = torch.empty(2, dtype=torch.float64, device=device)
        for wrong in (vec[:-1], vec.long(), vec.cpu(), torch.empty_like(vec).repeat(2)[::2]):
            with pytest.raises(RuntimeError):
                plan.run(wrong, -1, 0.0, 1.0, idx, times)
        with pytest.raises(RuntimeError):
            plan.run(vec, -1, 0.0, 1.0, vec[:1], times)
        for scale in (float("nan"), 0.0, float("inf")):
            with pytest.raises(RuntimeError):
                plan.run(vec, -1, 0.0, scale, idx, times)
        plan.run(vec, 64, 0.1, 0.5, idx, times)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            plan.run(vec, 64, 0.1, 0.5, idx, times)
        for name, h in histograms(e, w, tab.epr):
            totals = [sum(h[r * tab.epr : (r + 1) * tab.epr]) for r in range(w)]
            cpu = torch.tensor(h + totals + totals, dtype=torch.int32, device="cpu")
            expected = model.select_hw_table_vec(
                tab, cpu, e, w, default_block_m=64, guard_residual=0.1, scale=0.5
            )
            vec.copy_(cpu)
            graph.replay()
            assert idx.item() == expected[0], name
            expected_times = torch.tensor(expected[1:], dtype=torch.float64, device="cpu")
            assert torch.equal(times.cpu().view(torch.int64), expected_times.view(torch.int64)), name

    with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError, match="creation stream"):
        plan.run(vec, -1, 0.0, 1.0, idx, times)
