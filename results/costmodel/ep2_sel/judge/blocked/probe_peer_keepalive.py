"""Debug probe (not a performance measurement): confirm that a background
thread creating torch.cuda.Stream() WITHOUT torch.cuda.set_device(rank) creates
a CUDA context on device 0 (the judge_worker keepalive pattern). Home=device 1.
Two fresh subprocesses: 'bad' (no set_device) and 'good' (set_device first).
"""
import os
import subprocess
import sys
import threading
import time

import torch

MODE = sys.argv[1]  # bad | good
HOME = 1
torch.cuda.set_device(HOME)
dev = torch.device("cuda", HOME)
torch.zeros(16, device=dev)
torch.cuda.synchronize()


def snap(tag):
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
         "--format=csv,noheader"], timeout=30).decode()
    print(f"=== {MODE} {tag} (pid={os.getpid()}) ===", flush=True)
    for line in out.splitlines():
        if int(line.split(",")[0]) == os.getpid():
            print(line, flush=True)


snap("before_thread")


def worker():
    if MODE == "good":
        torch.cuda.set_device(HOME)
    s = torch.cuda.Stream()  # bad: current device defaults to 0 in a new thread
    time.sleep(3)


t = threading.Thread(target=worker, daemon=True)
t.start()
time.sleep(1.5)
snap("during_thread")
t.join()
print(f"{MODE}_DONE", flush=True)
