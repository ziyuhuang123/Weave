"""Debug probe (not a performance measurement): isolate which step of a
judge-like 2-rank setup creates the peer-rank CUDA footprint (~682 MiB) on the
other card. Snapshots nvidia-smi compute-apps after each step.

Steps: A init_process_group(eager, device_id) -> B first all_reduce ->
C symm_mem.empty+rendezvous(64 MiB) -> D free.
"""
import os
import subprocess

import torch
import torch.distributed as dist

rank = int(os.environ["PROBE_RANK"])
torch.cuda.set_device(rank)
dev = torch.device("cuda", rank)


def snap(tag):
    dist.barrier()
    torch.cuda.synchronize()
    if rank == 0:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
             "--format=csv,noheader"], timeout=30).decode()
        print(f"=== {tag} ===", flush=True)
        print(out, flush=True)
    dist.barrier()


if rank == 0:
    print(f"visible={os.environ.get('CUDA_VISIBLE_DEVICES')} "
          f"nccl={torch.cuda.nccl.version()} torch={torch.__version__}", flush=True)
print(f"rank{rank} pid={os.getpid()}", flush=True)

dist.init_process_group(
    "nccl", init_method=f"tcp://127.0.0.1:{os.environ['MASTER_PORT']}",
    rank=rank, world_size=2, device_id=dev)
snap("A_after_init_process_group")

x = torch.ones(1024, device=dev)
dist.all_reduce(x)
torch.cuda.synchronize()
snap("B_after_first_all_reduce")

import torch.distributed._symmetric_memory as symm_mem

buf = symm_mem.empty(64 * 1024 * 1024, dtype=torch.int8, device="cuda")
h = symm_mem.rendezvous(buf, group=dist.group.WORLD)
buf.zero_()
torch.cuda.synchronize()
snap("C_after_symm_rendezvous_64MiB")

del h
del buf
torch.cuda.empty_cache()
snap("D_after_symm_free")

dist.barrier()
if rank == 0:
    print("PROBE_DONE", flush=True)
