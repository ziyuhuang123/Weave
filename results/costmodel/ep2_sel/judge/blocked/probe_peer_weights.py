"""Debug probe (not a performance measurement): replicate the shared
judge_worker's pre-ready steps one at a time on 2 ranks, snapshotting
nvidia-smi after each, to isolate which call creates the peer-rank ~680 MiB
context on device 0. qwen38 dims, small ntok.
"""
import os
import subprocess

import torch
import torch.distributed as dist

rank = int(os.environ["PROBE_RANK"])
torch.cuda.set_device(rank)
dev = torch.device("cuda", rank)
WORLD = 2
E, K, H, I = 512, 10, 8192, 2048
epr = E // WORLD


def snap(tag):
    dist.barrier()
    torch.cuda.synchronize()
    if rank == 0:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
             "--format=csv,noheader"], timeout=30).decode()
        print(f"=== {tag} ===", flush=True)
        try:
            mine = {int(x) for x in open(os.environ["PID_FILE"]).read().split()}
        except Exception:
            mine = {os.getpid()}
        for line in out.splitlines():
            pid = int(line.split(",")[0])
            if pid in mine:
                print(line, flush=True)
    dist.barrier()


dist.init_process_group(
    "nccl", init_method=f"tcp://127.0.0.1:{os.environ['MASTER_PORT']}",
    rank=rank, world_size=WORLD, device_id=dev)
snap("00_after_init")

import weave_moe as dg
ut = __import__(dg.__name__ + ".utils", fromlist=["x"])
snap("01_after_import_weave")


def rand(seed, *shape, scale):
    g = torch.Generator(device=dev); g.manual_seed(seed)
    return (torch.randn(shape, dtype=torch.float32, device=dev, generator=g) * scale).bfloat16()


def quant(which, n, k):
    w = torch.empty((epr, n, k // 2), dtype=torch.int8, device=dev)
    sf = torch.empty((epr, n, k // 32), dtype=torch.float, device=dev)
    for i in range(epr):
        b = rand(10**6 * which + rank * epr + i, n, k, scale=0.2)
        w[i], sf[i] = ut.per_token_cast_to_fp4(b, use_ue8m0=True, gran_k=32)
    return w, sf


w1, s1 = quant(1, 2 * I, H)
snap("02_after_quant_w1")
w2, s2 = quant(2, H, I)
snap("03_after_quant_w2")

t1 = dg.transform_sf_into_required_layout(s1, 2 * I, H, (1, 32), epr)
t2 = dg.transform_sf_into_required_layout(s2, H, I, (1, 32), epr)
snap("04_after_transform_sf")

l1, l2 = dg.transform_weights_for_mega_moe((w1, t1), (w2, t2))
snap("05_after_transform_weights")

NTOK = 16384
xs = rand(77, NTOK, H, scale=0.5)
snap("06_after_xs_rand")
x8, xsf = ut.per_token_cast_to_fp8(xs, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
snap("07_after_cast_packed")
_, xsu = ut.per_token_cast_to_fp8(xs, use_ue8m0=True, gran_k=32, use_packed_ue8m0=False)
snap("08_after_cast_unpacked")

dist.barrier()
if rank == 0:
    print("PROBE_DONE", flush=True)
