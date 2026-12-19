"""Debug probe (not a performance measurement): drive the UNMODIFIED shared
judge_worker.py op-by-op on a tiny decode cell and snapshot nvidia-smi after
each step, to locate exactly which op creates the peer-rank ~682 MiB footprint
on the other card. Uses qwen38 decode bs=1 (S=2), ntok=16384 (small).
"""
import json
import os
import subprocess
import sys
import time

JUDGE = "<bench-root>/judge"
PY = "<bench-root>/SEL/SEL_q4/venv-weave/bin/python"
ROOT = "<bench-root>/SEL/SEL_q4/weave"
VENV = "<bench-root>/SEL/SEL_q4/venv-weave"
PORT = os.environ["MASTER_PORT"]
CVD = os.environ["CUDA_VISIBLE_DEVICES"]


def snap(tag):
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
         "--format=csv,noheader"], timeout=30).decode()
    print(f"=== {tag} ===", flush=True)
    print(out, flush=True)


procs = []
for rank in (0, 1):
    env = dict(os.environ)
    env["MASTER_PORT"] = PORT
    p = subprocess.Popen(
        [PY, "-u", f"{JUDGE}/judge_worker.py", "--arm", "weave", "--root", ROOT,
         "--venv", VENV, "--rank", str(rank), "--master-port", PORT,
         "--hw", "b300", "--model", "qwen38", "--routes-dir", f"{JUDGE}/routes",
         "--ntok", "16384"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, env=env, bufsize=1)
    procs.append(p)
print(f"worker pids: rank0={procs[0].pid} rank1={procs[1].pid} cvd={CVD}", flush=True)


def read_event(p):
    line = p.stdout.readline()
    if not line:
        raise RuntimeError(f"worker {p.pid} closed stdout")
    return json.loads(line)


# wait for ready from both
for rank, p in enumerate(procs):
    while True:
        ev = read_event(p)
        if ev.get("event") == "ready":
            print(f"rank{rank} ready mem_gb={ev.get('mem_gb')} "
                  f"hash={ev.get('weight_hash')}", flush=True)
            break
        elif ev.get("event") == "error":
            print(f"rank{rank} ERROR {ev.get('msg')}", flush=True)
            raise SystemExit(1)
snap("A_after_ready (init+weights+casts)")


def send(op):
    for p in procs:
        p.stdin.write(json.dumps(op) + "\n")
        p.stdin.flush()


send({"op": "size", "S": 2})
for rank, p in enumerate(procs):
    ev = read_event(p)
    print(f"rank{rank} size -> {ev.get('event')} "
          f"buffer_gib={ev.get('buffer_gib')}", flush=True)
snap("B_after_size (symm buffer + y)")

send({"op": "arm", "name": "default", "env": {}, "S": 2, "off": 0})
for rank, p in enumerate(procs):
    ev = read_event(p)
    print(f"rank{rank} arm -> ok={ev.get('ok')} cos={ev.get('cos')} "
          f"err={ev.get('err')}", flush=True)
snap("C_after_arm (kernel+reference+all_gather_object+graph)")

send({"op": "quit"})
for p in procs:
    try:
        p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        p.kill()
print("PROBE_DONE", flush=True)
