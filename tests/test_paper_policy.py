"""Check the local selector in Sec. III-C of arXiv:2611.27765v1.

The rates below are synthetic. No policy from this test is used for an MoE
launch. To run the optional device check, set WEAVE_TEST_PAPER_GPU=1 on a
CUDA or gfx942 node. The CPU check uses g++ and needs no GPU.
"""
import ctypes
import math
import os
import struct
import subprocess
from ctypes import c_double, c_int32, c_void_p
from pathlib import Path

import pytest


class Hardware(ctypes.Structure):
    _fields_ = [(name, c_double) for name in
                ("B_mem", "B_link", "b_pull", "b_scat", "T_hoff")]


class Candidate(ctypes.Structure):
    _fields_ = ([(name, c_int32) for name in
                 ("Nc", "Ne", "B", "path", "epilogue")] +
                [("P_tc", c_double), ("B_epi", c_double)])


class GpuInput(ctypes.Structure):
    _fields_ = ([("m", c_void_p)] +
                [(name, c_int32) for name in
                 ("n_experts", "n_candidates", "D_in", "M_out", "H", "I")] +
                [("b_w", c_double), ("b_a", c_double), ("b_o", c_double),
                 ("hw", Hardware)])


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "csrc" / "common" / "paper_policy.cu"
HW = (100.0, 50.0, 1.0, 1.5, 1.0)
WIDTHS = (0.5, 1.0, 2.0)
CANDIDATES = [
    (1, 1, 1, 0, 0, 100.0, 100.0),
    (8, 8, 16, 1, 0, 1.0, 100.0),
    (1, 1, 1, 0, 0, 100.0, 100.0),
]
ZERO_WARPS = [(0, 0, 1, 0, 0, 100.0, 100.0)]
INDEPENDENT = [(nc, ne, b, path, 1, tc, epi) for nc, ne, b, path, _, tc, epi in CANDIDATES]
SATURATED = [(64, 64, 16, 1, 0, 1.0, 100.0), (50, 50, 16, 0, 0, 1.0, 100.0)]
RUNS = [
    ([4, 100, 750, 200], 32768, 65536, SATURATED, 1),
    ([3, 5], 0, 64, [(0, 4, 1, 0, 0, 100.0, 100.0)], 0),
    ([3, 5], 0, 64, [(0, 4, 1, 1, 0, 100.0, 100.0)], -1),
    ([3, 5], 8, 0, [(4, 0, 1, 0, 0, 100.0, 100.0)], 0),
    ([3, 5], 0, 64, [(4, 0, 1, 0, 0, 100.0, 100.0)], -1),
    ([2**31 - 1] * 32, 2**31 - 1, 2**31 - 1, INDEPENDENT, 1),
    ([3, 5], 0, 0, CANDIDATES, 0),
    ([4, 100, 750, 200], 512, 1024, CANDIDATES, 1),
    ([0, 0], 0, 0, CANDIDATES, 0),
    ([15, 16, 17, 63, 64, 65], 128, 224, INDEPENDENT, 1),
    ([31, 32, 33], 8, 35, [CANDIDATES[0]] * 128, 0),
    ([3, 5], 0, 0, ZERO_WARPS, 0),
    ([4, 100, 750, 200], 512, 1024, ZERO_WARPS, -1),
]


def oracle(m, d_in, d_out, candidate):
    nc, ne, block, path, epilogue, p_tc, b_epi = candidate
    u, total = 0.0, 0.0
    for tokens in m:
        u += float((tokens + block - 1) // block)
        total += float(tokens)
    h, i = 8.0, 16.0
    bw, ba, bo = WIDTHS
    f = (((u * float(block)) * 6.0) * h) * i
    v = ((((u * 3.0) * h) * i) * bw) + ((total * ba) * (h + i))
    t_mma = max(f / (1e6 * p_tc), v / (1e3 * HW[0]))
    t_epi = (total * ((ba * i) + (bo * h))) / (1e3 * b_epi)
    t_comp = max(t_mma, t_epi) if epilogue else t_mma + t_epi

    def move(count, warps, per_warp, element_bytes):
        if count == 0:
            return 0.0
        if warps == 0:
            return math.inf
        rate = min(HW[1], float(warps) * per_warp)
        return ((float(count) * h) * element_bytes) / (1e3 * rate)

    pull = move(d_in, nc, HW[2], ba)
    scatter = move(d_out, nc if path else ne, HW[3], bo)
    if path:
        return max(pull + scatter, t_comp + HW[4])
    return max(pull, t_comp + scatter)


def build(tmp_path, compiler):
    suffix = ".dll" if os.name == "nt" else ".so"
    output = tmp_path / f"paper_policy_{compiler}{suffix}"
    commands = {
        "g++": ["g++", "-x", "c++", "-std=c++17", "-ffp-contract=off",
                "-O2", "-shared", "-fPIC"],
        "hipcc": ["hipcc", "-x", "hip", "--offload-arch=gfx942", "-ffp-contract=off", "-std=c++17",
                  "-fno-fast-math", "-shared", "-fPIC"],
        "nvcc": ["nvcc", "-x", "cu", "--fmad=false", "-Xcompiler=-fPIC",
                 "-arch=native", "-std=c++17", "-shared"],
    }
    subprocess.run(commands[compiler] + [str(SOURCE), "-o", str(output)],
                   check=True, cwd=ROOT)
    lib = ctypes.CDLL(str(output))
    entry = lib.weave_paper_policy
    entry.restype = ctypes.c_int
    entry.argtypes = [GpuInput] + [c_void_p] * 4
    return lib


def run_cpu(lib, m, d_in, d_out, candidates):
    histogram = (c_int32 * len(m))(*m)
    cs = (Candidate * len(candidates))(*[Candidate(*c) for c in candidates])
    costs = (c_double * len(candidates))()
    best = c_int32(-7)
    gpu_input = GpuInput(ctypes.addressof(histogram), len(m), len(cs),
                         d_in, d_out, 8, 16, *WIDTHS, Hardware(*HW))
    rc = lib.weave_paper_policy(gpu_input, ctypes.addressof(cs),
                                ctypes.addressof(costs), ctypes.addressof(best), None)
    return rc, list(costs), best.value


def check(result, m, d_in, d_out, candidates, winner):
    rc, costs, best = result
    assert rc == 0
    expected = [oracle(m, d_in, d_out, c) for c in candidates]
    assert len(costs) == len(expected)
    for actual, reference in zip(costs, expected):
        assert struct.pack("d", actual) == struct.pack("d", reference)
    assert best == winner
    assert best == (min(range(len(costs)), key=costs.__getitem__) if math.isfinite(min(costs)) else -1)


def test_cpu_exact_costs_ties_and_rank_local_choices(tmp_path):
    assert (ctypes.sizeof(Hardware), ctypes.sizeof(Candidate),
            ctypes.sizeof(GpuInput)) == (40, 40, 96)
    lib = build(tmp_path, "g++")
    # An invalid count must fail before dereferencing any buffers.
    assert lib.weave_paper_policy(GpuInput(), None, None, None, None) != 0
    assert run_cpu(lib, [1], 0, 0, [CANDIDATES[0]] * 129)[0] == 1
    for case in RUNS:
        check(run_cpu(lib, *case[:4]), *case)


def run_gpu(lib, torch, device, m, d_in, d_out, candidates):
    histogram = torch.tensor(m, dtype=torch.int32, device=device)
    packed = bytearray((Candidate * len(candidates))(*(Candidate(*item) for item in candidates)))
    assert len(packed) == len(candidates) * ctypes.sizeof(Candidate)
    cs = torch.frombuffer(packed, dtype=torch.uint8).to(device)
    costs = torch.empty(len(candidates), dtype=torch.float64, device=device)
    best = torch.empty(1, dtype=torch.int32, device=device)
    gpu_input = GpuInput(histogram.data_ptr(), len(m), len(candidates),
                         d_in, d_out, 8, 16, *WIDTHS, Hardware(*HW))
    stream = torch.cuda.current_stream(device).cuda_stream
    rc = lib.weave_paper_policy(gpu_input, cs.data_ptr(), costs.data_ptr(),
                                best.data_ptr(), stream)
    torch.cuda.synchronize(device)
    return rc, costs.cpu().tolist(), best.item()


@pytest.mark.skipif(os.environ.get("WEAVE_TEST_PAPER_GPU") != "1",
                    reason="set WEAVE_TEST_PAPER_GPU=1 to enable GPU smoke tests")
def test_gpu_smoke(tmp_path):
    import torch
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    lib = build(tmp_path, "hipcc" if torch.version.hip else "nvcc")
    for case in RUNS:
        check(run_gpu(lib, torch, device, *case[:4]), *case)
