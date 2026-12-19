#!/usr/bin/env python3
"""Read-only poll for the card-7 grant window (BOARD 2026-12-08 02:20Z plan).

gpu_share.sh grants the first two cards in ascending index order with free>=30000 MiB
and both lock families free. Card 7 (the only card whose free memory can clear the
judge's finite gate as rank0, which carries the peer keepalive ~682 MiB) is therefore
grantable only when exactly one of cards 0..6 is available. This poller takes no locks
and touches no processes: it reads nvidia-smi free memory and /proc/locks (matched
against the CURRENT lock-file inodes; the 22-day nsys agents hold orphaned old inodes).

Exit 0 = window observed (and queue lock free), 3 = budget exhausted / --once no window.
"""
import os
import subprocess
import sys
import time


def free_mib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        text=True)
    return {int(i): int(f) for i, f in (l.split(",") for l in out.strip().splitlines())}


def locked_inodes():
    inodes = set()
    with open("/proc/locks") as fh:
        for line in fh:
            p = line.split()
            if len(p) >= 6 and p[1] in ("FLOCK", "POSIX"):
                inodes.add(p[5].split(":")[-1])
    return inodes


def ino(path):
    return str(os.stat(path).st_ino)


def state():
    fm = free_mib()
    locked = locked_inodes()
    avail = []
    for g in range(8):
        w2 = ino(f"/tmp/weave2_b300_gpu{g}.lock")
        wl = ino(f"/tmp/w2loop_gpu{g}.lock")
        if fm.get(g, 0) >= 30000 and w2 not in locked and wl not in locked:
            avail.append(g)
    queue_busy = ino("/tmp/weave2_b300_queue.lock") in locked
    return fm, avail, queue_busy


def is_window(avail, queue_busy):
    return (not queue_busy and 7 in avail and len(avail) >= 2
            and sum(1 for g in avail if g < 7) == 1)


def main():
    once = "--once" in sys.argv
    budget = 1500.0
    if "--budget" in sys.argv:
        budget = float(sys.argv[sys.argv.index("--budget") + 1])
    t0 = time.time()
    while True:
        fm, avail, q = state()
        w = is_window(avail, q)
        print(f"{time.strftime('%H:%M:%S', time.gmtime())} avail={avail} "
              f"free={ {g: fm[g] for g in sorted(fm)} } queue_busy={q} window={w}",
              flush=True)
        if w:
            return 0
        if once or time.time() - t0 > budget:
            return 3
        time.sleep(15)


if __name__ == "__main__":
    sys.exit(main())
