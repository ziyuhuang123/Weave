"""Single-node MI308X EP8, run from the checkout with

WEAVE_TEST_HIP_PICKER=1 torchrun --standalone --nproc-per-node=8 -m pytest -q tests/test_hip_routing_picker.py
"""
import ctypes
import json
import os
import struct
import subprocess
from datetime import timedelta
from pathlib import Path

import pytest

SHAPES = (
    (256, 8, 2048, 512), (256, 8, 3072, 1024),
    (512, 10, 4096, 1024), (256, 6, 4096, 2048),
    (128, 4, 6144, 3072), (512, 10, 8192, 2048),
)
pytestmark = pytest.mark.skipif(
    os.environ.get("WEAVE_TEST_HIP_PICKER") != "1",
    reason="opt in with WEAVE_TEST_HIP_PICKER=1 and eight gfx942 GPUs",
)


def fbits(value):
    return struct.unpack("=q", struct.pack("=d", float(value)))[0]


def check(got, want, where):
    ok = got[0] == want[0] and all(fbits(got[i]) == fbits(want[i]) for i in (1, 2))
    assert ok, f"{where}: got {got!r}, expected {want!r}"


def load_table(shape):
    from weave_moe.costmodel import model
    from weave_moe.mega import hwmodel as hm

    profiles = Path(model.__file__).parent / "profiles"
    docs = sorted(profiles.glob("hwmodel*gfx942*ep8*.json"))
    assert docs, "no public gfx942 EP8 profile shipped"
    doc = json.loads(docs[0].read_text())
    hp = hm.HwParams.from_dict(doc)
    hw = model.find_hw_profile(doc["hw_id"])
    dims = dict(zip("EKHI", shape), ep=8, mma_type=doc["precision"], kernel_base="v1")
    variants = model.filter_legal_variants(hm.variants_from_doc(doc), dims, hp.family)
    table = model.pack_hw_table(hp, hw, variants, dims)
    assert table.layout == "tiered5" and table.world == 8
    return table


def histograms(E, world, epr):
    yield "zero", [0] * E
    yield "ties", [64] * E
    skew = [0] * E
    for rank in range(world):
        skew[rank * epr + rank % epr] = 4096 + 257 * rank
    yield "skew", skew
    edge = [0, 1, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 95,
            96, 127, 128, 129, 159, 160, 175, 176, 191, 192, 255, 256, 257]
    yield "mixed-tiers", [edge[i % len(edge)] for i in range(E)]
    for value in edge[1:]:
        hist = [0] * E
        for rank in range(world):
            hist[rank * epr] = value
        yield f"tier-{value}", hist
    # The square of a rank total can overflow int64, even with int32 inputs.
    yield "wide", [(1 << 31) - 1 - i * i for i in range(E)]
    for target in (2544, 2560, 2576):
        quotient, remainder = divmod(target // 16, epr)
        hist = [16 * (quotient + (i % epr < remainder)) for i in range(E)]
        yield f"cap64-{target}", hist


def build_library(tmp_path):
    import torch.distributed as dist

    rank = dist.get_rank()
    worker_dir = tmp_path / f"worker-{rank}"
    worker_dir.mkdir()
    payload = [None, None]
    if rank == 0:
        try:
            source = Path(__file__).resolve().parents[1] / "csrc/amd/routing_pick.hip"
            library = worker_dir / "routing_pick.so"
            subprocess.run(
                ["hipcc", "-O3", "-shared", "-fPIC", "--offload-arch=gfx942",
                 "-std=c++17", "-ffp-contract=off", "-fno-fast-math", str(source), "-o", str(library)],
                check=True,
            )
            payload[0] = str(library)
        except Exception as exc:
            payload[1] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(payload, src=0)
    if payload[1] is not None:
        raise RuntimeError(f"rank 0 HIP build failed: {payload[1]}")
    return ctypes.CDLL(payload[0])


def run_shape(shape, library):
    import torch
    import torch.distributed as dist
    from weave_moe.costmodel._model_amd_table import _select_amd_rows_py
    from weave_moe.mega.features import reduce_routing_vec

    table = load_table(shape)
    pointer, integer, double = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    launch_hip = library.weave_launch_pick_tiered_ep8_gfx942
    launch_hip.argtypes = [pointer] * 6 + [integer] * 6 + [double, double] + [pointer] * 3
    launch_hip.restype = integer
    rank, world = dist.get_rank(), 8
    E, n_bm, variants = shape[0], len(table.bms), table.num_variants
    epr = E // world
    assert table.world == 8 and table.epr == epr and table.layout == "tiered5"

    def upload(values, dtype):
        return torch.tensor(list(values), dtype=dtype, device="cuda")

    params = upload(table.params_buf, torch.float64)
    meta = upload(table.meta_buf, torch.int32)
    adtab = upload(table.adtab_buf, torch.float64)
    bms = upload(table.bms, torch.int32)
    vec = torch.zeros(E + 16, device="cuda", dtype=torch.int32)
    rows = torch.empty((world, 18 + n_bm), device="cuda", dtype=torch.int64)
    index = torch.empty(1, device="cuda", dtype=torch.int32)
    values = torch.empty(2, device="cuda", dtype=torch.float64)
    data = [tensor.data_ptr() for tensor in (vec, rows, params, meta, adtab, bms)]
    stream = torch.cuda.current_stream()

    def launch(bm, guard, n=variants, scale=1.0, selected_world=world):
        return launch_hip(*data, E, selected_world, n_bm, n, table.default_idx, bm,
                          guard, scale, index.data_ptr(), values.data_ptr(), stream.cuda_stream)

    assert launch(-1, 0, n=0) != 0 and launch(-1, 0, n=129) != 0
    assert launch(-1, 0, scale=0.5) != 0 and launch(-1, float("nan")) != 0
    assert launch(-1, -1.0) != 0 and launch(-1, 1.01) != 0
    assert launch(-1, 0, selected_world=4) != 0
    for _ in range(4):
        assert launch(-1, 0.002) == 0
    stream.synchronize()
    cases, minimum = 0, 1.0
    for bm, guard in ((-1, 0.0), (64, 0.002), (16, 1.0)):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            assert launch(bm, guard) == 0
        for tag, hist in histograms(E, world, epr):
            sums = [min(2**31 - 1, sum(hist[r * epr:(r + 1) * epr])) for r in range(world)]
            raw = hist + sums + [(value + 1) // 2 for value in sums]
            local = [value if i % world == rank else 0 for i, value in enumerate(raw)]
            reduced = torch.tensor(local, device="cuda", dtype=torch.int32)
            dist.all_reduce(reduced)
            vec.copy_(reduced)
            rows.fill_(-1)
            index.fill_(-1)
            values.fill_(float("nan"))
            graph.replay()
            ideal = reduce_routing_vec(raw, E, world, table.bms)
            assert rows.cpu().tolist() == [list(row) for row in ideal], (shape, tag, rank)
            reference = _select_amd_rows_py(table, ideal, bm, guard)
            got = (int(index.item()), *values.cpu().tolist())
            check(got, reference, f"{shape} {tag}")
            cases += 1
            minimum = min(minimum, reference[2])
    results = [None] * world
    dist.all_gather_object(results, [cases, variants, minimum])
    assert cases == 102 and all(result == results[0] for result in results)
    assert minimum < 0, "guard did not produce a negative signed margin"
    return cases


def test_hip_routing_picker(tmp_path):
    import torch
    import torch.distributed as dist

    assert torch.version.hip and int(os.environ["LOCAL_WORLD_SIZE"]) == 8
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    assert properties.gcnArchName.startswith("gfx942")
    dist.init_process_group("nccl", timeout=timedelta(minutes=3))
    try:
        assert dist.get_world_size() == 8
        if dist.get_rank() == 0:
            print("GPU", torch.cuda.get_device_name(), torch.__version__, flush=True)
        library = build_library(tmp_path)
        cases = 0
        with torch.cuda.stream(torch.cuda.Stream()):
            for shape in SHAPES:
                cases += run_shape(shape, library)
        assert cases == 612
    finally:
        dist.destroy_process_group()
