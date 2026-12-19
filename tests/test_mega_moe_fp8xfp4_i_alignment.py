#!/usr/bin/env python3
"""Which intermediate sizes does the SM10x fp8xfp4 kernel actually accept, per base?

Two Python gates disagree today:

  * ``ops.supports_moe_config`` requires ``H%512==0 and I%512==0``;
  * ``precision.check_shape_precision_supported`` (the legality source used by the
    calibration candidate enumerators) requires only ``H%512==0 and I%128==0``.

So models with I=768/1536 are enumerated as calibratable but rejected by the framework
gate. This harness settles it by measurement instead of by reading: for each
``(kernel_base, I)`` it builds a real EP1 workload, launches the kernel and compares
against the FP32 reference. Each combination runs in its own subprocess so a device-side
assert cannot poison the next one.

    python tests/test_mega_moe_fp8xfp4_i_alignment.py --out i_alignment.json

Needs one GPU. Run under ``gpu4.sh -n 1``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

H = 2048
E = 8
K = 2
S = 256
INTERMEDIATES = (512, 768, 1536)
BASES = ("v1", "v2")


def _gates(intermediate: int) -> dict:
    from weave_moe.ops import supports_moe_config
    from weave_moe.mega.precision import check_shape_precision_supported
    rep = supports_moe_config(num_experts=E, top_k=K, hidden_size=H,
                              intermediate_size=intermediate, ep_size=1,
                              precision_mode="fp8xfp4", backend_override="sm100")
    reason = check_shape_precision_supported(E, K, H, intermediate, "fp8xfp4", "sm10x", 1)
    return dict(ops_supported=bool(rep.supported), ops_reason=rep.reason,
                precision_reason=reason)


def _worker(base: str, intermediate: int) -> dict:
    import torch
    import weave_moe
    from weave_moe.mega.fingerprint import query_fingerprint
    from weave_moe.mega.workload import MoEWorkload, _cos
    from weave_moe.utils.dist import init_dist

    # Set the base before probing the gates: both read WEAVE_KERNEL_BASE.
    os.environ["WEAVE_KERNEL_BASE"] = base
    rec = dict(kernel_base=base, hidden=H, intermediate=intermediate, **_gates(intermediate))
    rank, world, group = init_dist(0, 1)
    hw = query_fingerprint(world)
    rec["hw_id"] = hw.hw_id
    wl = None
    try:
        try:
            wl = MoEWorkload(group, hw, E, K, H, intermediate, "fp8xfp4", S, seed=20261203)
            rec["buffer_class"] = type(wl.buffer).__name__
            rec["buffer_kernel_base"] = getattr(wl.buffer, "kernel_base", None)
            rec["constructed"] = True
        except Exception as exc:
            rec["constructed"] = False
            rec["construct_error"] = f"{type(exc).__name__}: {exc}"
            return rec
        try:
            wl.set_inputs(S, routing="uniform")
            wl.launch()
            torch.cuda.synchronize()
            rec["launched"] = True
        except Exception as exc:
            rec["launched"] = False
            rec["launch_error"] = f"{type(exc).__name__}: {exc}"
            return rec
        rows = torch.linspace(0, wl.tokens - 1, min(wl.tokens, 128)).long()
        ref = wl.reference_rows(rows)
        rec["cos"] = float(_cos(wl.y[rows], ref))
        rec["all_finite"] = bool(torch.isfinite(wl.y).all().item())
        rec["correct"] = bool(rec["all_finite"] and rec["cos"] > 0.99)
    finally:
        if wl is not None:
            try:
                wl.buffer.destroy()
            except Exception:
                pass
        torch.cuda.empty_cache()
    return rec


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--worker", nargs=2, metavar=("BASE", "I"), default=None)
    p.add_argument("--bases", default=",".join(BASES))
    p.add_argument("--intermediates", default=",".join(str(i) for i in INTERMEDIATES))
    args = p.parse_args()

    if args.worker is not None:
        base, intermediate = args.worker[0], int(args.worker[1])
        try:
            rec = _worker(base, intermediate)
        except Exception as exc:
            import traceback
            rec = dict(kernel_base=base, hidden=H, intermediate=intermediate,
                       constructed=False, launched=False,
                       construct_error=f"{type(exc).__name__}: {exc}",
                       traceback=traceback.format_exc())
        print("[IALIGN] " + json.dumps(rec), flush=True)
        Path(args.out).write_text(json.dumps(rec, indent=1), encoding="utf-8")
        return 0

    env = dict(os.environ)
    if not env.get("LD_PRELOAD"):
        # setup.py does not link libnvrtc yet, so the extension needs it preloaded.
        # Discover it instead of hardcoding one host's CUDA directory. The old
        # /usr/local/cuda/lib64 path did resolve on the build host through the
        # alternatives symlink, so this is portability, not a fix for a broken path here.
        import ctypes.util
        import glob
        cands = [ctypes.util.find_library("nvrtc")]
        cands += sorted(glob.glob("/usr/local/cuda*/lib64/libnvrtc.so"))
        env["LD_PRELOAD"] = next((c for c in cands if c), "")
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    records = []
    tmp = Path(args.out).with_suffix(".combo.json")
    for base in [b for b in args.bases.split(",") if b]:
        for intermediate in [int(i) for i in args.intermediates.split(",") if i]:
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", base,
                   str(intermediate), "--out", str(tmp)]
            print(f"[IALIGN] running base={base} I={intermediate}", flush=True)
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
            if tmp.exists():
                rec = json.loads(tmp.read_text(encoding="utf-8"))
                tmp.unlink()
            else:
                rec = dict(kernel_base=base, hidden=H, intermediate=intermediate,
                           constructed=False, launched=False,
                           construct_error=f"subprocess rc={proc.returncode} produced no record")
            rec["rc"] = proc.returncode
            rec["stderr_tail"] = proc.stderr[-2000:]
            records.append(rec)
            print("[IALIGN] " + json.dumps(rec), flush=True)

    doc = dict(schema="weave_mega_moe_fp8xfp4_i_alignment/v1", hidden=H,
               num_experts=E, num_topk=K, global_tokens=S, ep=1, records=records)
    Path(args.out).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print("[IALIGN-SUMMARY]")
    for r in records:
        print(f"  base={r['kernel_base']:>2} I={r['intermediate']:>5} "
              f"ops={r.get('ops_supported')} precision_legal={r.get('precision_reason') is None} "
              f"constructed={r.get('constructed')} launched={r.get('launched')} "
              f"cos={r.get('cos')} correct={r.get('correct')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
