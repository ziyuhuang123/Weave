"""Regression test for the bf16 CTA-0 PolicyDecision SMEM budget (BLOCK_M=64 illegal address).

Pins the smallest reproducer (4 active experts x 16 rows, EP1, BLOCK_M=64) plus the
BLOCK_M=128 control and 32/128-expert pool sizes.  On SM100/SM103, the host heuristic
and device `#if WEAVE_RUNTIME_POLICY` guard must agree on `smem_weave_policy` so
BLOCK_M=64 never writes past dynamic SMEM.

Run on one SM100/SM103 GPU:
    python tests/test_bf16_cta0_smem.py
"""
import os
import sys

import torch

from weave_moe.utils.dist import init_dist
from weave_moe.mega import config as cfg_mod
from weave_moe.mega import costmodel as cm
from weave_moe.mega import fingerprint as fp
from weave_moe.mega import workload as wl_mod

MODEL = os.environ.get("PROBE_MODEL", "minimax-m3")
REPS = int(os.environ.get("PROBE_REPS", "8"))
COS_GATE = 0.99


def run_case(group, hw, a: int, r: int, bm: str, buf: int) -> float:
    E, K, H, I = fp.MODEL_PRESETS[MODEL]
    wl = wl_mod.MoEWorkload(group, hw, E, K, H, I, "bf16", buf, seed=20261126)
    topk, s = cm.grid_topk(E, K, 1, a, r)
    ti = torch.tensor(topk, dtype=torch.int64)
    g = torch.Generator().manual_seed(7)
    w = torch.softmax(torch.randn((s, K), generator=g, device="cpu"), dim=-1).float()
    wl.set_inputs(s, "cta0_smem", topk=ti, weights=w)
    cfg = cfg_mod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": bm, "WEAVE_GEMM2_CONFIG": bm})
    wl.y.zero_()
    wl.launch(config=cfg)
    torch.cuda.synchronize()
    rows = torch.arange(min(64, wl.tokens), device="cuda")
    cos = wl_mod._cos(wl.y[:rows.numel()], wl.reference_rows(rows))
    for _ in range(REPS):
        wl.y.zero_()
        wl.launch(config=cfg)
        torch.cuda.synchronize()
    return cos


def main() -> int:
    # (active experts, rows/expert, BM:STORE:BK, buffer) -- bm64 is the crashing case.
    cases = [(4, 16, "64:16:128", 2048),
             (4, 16, "128:32:128", 2048),
             (32, 16, "64:16:128", 2048),
             (128, 16, "64:16:128", 2048)]
    failures = []
    _rank, world, group = init_dist(0, 1)
    hw = fp.query_fingerprint(world)
    for a, r, bm, buf in cases:
        tag = f"a={a} r={r} bm={bm} buf={buf}"
        try:
            cos = run_case(group, hw, a, r, bm, buf)
        except Exception as exc:                      # noqa: BLE001 - reported per case
            print(f"[FAIL] {tag}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            failures.append(tag)
            continue
        ok = cos >= COS_GATE
        print(f"[{'ok' if ok else 'FAIL'}] {tag} cos={cos:.10f}", flush=True)
        if not ok:
            failures.append(tag)
    if failures:
        print(f"[test_bf16_cta0_smem] FAILED ({len(failures)}): {failures}", flush=True)
        return 1
    print("[test_bf16_cta0_smem] OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
