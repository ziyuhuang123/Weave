#!/usr/bin/env python3
"""The legacy k-grouped GEMMs must mask the tail of each group's K range.

``a_fused_k_grouped_bf16_gemm_tn_contiguous_tl`` and its ``b_fused`` sibling walk
``range(k_start, k_end, BLOCK_SIZE_K)``.  Unless every group extent is a multiple of
``BLOCK_SIZE_K`` the last tile reaches past ``k_end``: it then accumulates the *next*
group's rows, and for the last group it reads past the end of ``k_indices``.  The
wrappers only assert that the *total* row count is a multiple of the MK alignment, so
an unaligned handle used to return silently wrong numbers.

``tests/test_legacy.py`` works around this by skipping every case whose
``k_alignment != 128``; this file pins the kernel behaviour instead.

Two modes:

  * ``--mode cpu`` (default, no GPU): ``TRITON_INTERPRET=1`` drives the kernel body
    with FP32 operands.  FP32 is required because Triton 3.6's interpreter miscomputes
    ``tl.dot`` on BF16 inputs (a 16x16x16 product measured max abs err 2.28e10), while
    BF16 *loads* are fine.  The masking logic is dtype independent.
  * ``--mode cuda``: BF16 operands through the public wrappers (autotune included) and
    through the kernel body with explicit block sizes.  Needs one GPU.

    python tests/test_legacy_k_grouped_tail.py --mode cpu --out tail.json

The shipped CUDA receipt is ``results/legacy_k_grouped_tail_cuda_b300.json``:
``--mode cuda``, 50 cases, ``all_ok: true`` at gate 0.05, Triton 3.6.0.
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

M, N = 32, 64
# (group extents, extra allocated rows).  pad=0 makes the last group's unmasked tail
# read past the end of k_indices; pad>0 keeps that read inside the allocation so the
# cross-group contamination can be measured without an out-of-bounds access.
CASES = (
    ((128, 128), 0),
    ((128, 128), 128),
    ((100, 156), 128),
    ((100, 156), 0),
    ((64, 192), 0),
)
BLOCK_K = (64, 128)


def _reference(a, b, k_indices, k_start, k_end, operand):
    import torch
    outs = []
    for g in range(k_start.numel()):
        lo, hi = int(k_start[g]), int(k_end[g])
        rows = k_indices[lo:hi].long()
        if operand == "a":
            outs.append(a[rows].float().T @ b[lo:hi].float())
        else:
            outs.append(a[lo:hi].float().T @ b[rows].float())
    return torch.stack(outs)


def _inputs(extents, pad, dtype, device):
    import torch
    total = sum(extents) + pad
    a = torch.zeros((total, M), dtype=dtype, device=device)
    b = torch.zeros((total, N), dtype=dtype, device=device)
    a[:sum(extents)].normal_()
    b[:sum(extents)].normal_()
    k_indices = torch.arange(total, dtype=torch.int32, device=device)
    k_start = torch.tensor([sum(extents[:i]) for i in range(len(extents))],
                           dtype=torch.int32, device=device)
    k_end = k_start + torch.tensor(extents, dtype=torch.int32, device=device)
    return a, b, k_indices, k_start, k_end


def _run_case(operand, extents, pad, block_k, dtype, device, acc, via_wrapper):
    import torch
    from weave_moe.legacy import a_fused_k_grouped_gemm as mod_a, b_fused_k_grouped_gemm as mod_b

    torch.manual_seed(1234)
    a, b, k_indices, k_start, k_end = _inputs(extents, pad, dtype, device)
    groups = len(extents)
    bias = torch.full((groups, M, N), 0.5, dtype=torch.float32, device=device)
    d = bias.clone() if acc else torch.zeros((groups, M, N), dtype=torch.float32, device=device)
    ref = _reference(a, b, k_indices, k_start, k_end, operand)
    if acc:
        ref = ref + bias
    if via_wrapper:
        fn = (mod_a.a_fused_k_grouped_bf16_gemm_tn_contiguous_tl if operand == "a"
              else mod_b.b_fused_k_grouped_bf16_gemm_tn_contiguous_tl)
        fn(a, b, d, (k_indices, k_start, k_end), acc)
    else:
        impl = (mod_a.a_fused_k_grouped_bf16_gemm_contiguous_tl_impl if operand == "a"
                else mod_b.b_fused_k_grouped_bf16_gemm_contiguous_tl_impl)
        grid = (1 * 1 * groups,)
        impl.fn[grid](a, b, d, k_indices, k_start, k_end, M, N, a.size(0), ACC=acc,
                      BLOCK_SIZE_M=32, BLOCK_SIZE_N=64, BLOCK_SIZE_K=block_k, GROUP_SIZE_M=8)
    if device != "cpu":
        torch.cuda.synchronize()
    scale = float(ref.abs().max())
    err = float((d - ref).abs().max())
    return dict(operand=operand, extents=list(extents), pad=pad, block_k=block_k,
                acc=acc, via_wrapper=via_wrapper, dtype=str(dtype), max_abs_err=err,
                ref_scale=scale, rel_err=(err / scale if scale else err),
                per_group_err=[round(float((d[g] - ref[g]).abs().max()), 6) for g in range(groups)])


def _worker(mode: str) -> dict:
    if mode == "cpu":
        # Must be set before triton is imported; the pytest entry point runs this file
        # in a subprocess so an already-imported triton cannot defeat it.
        os.environ["TRITON_INTERPRET"] = "1"
    import torch
    device = "cpu" if mode == "cpu" else "cuda"
    dtype = torch.float32 if mode == "cpu" else torch.bfloat16
    records = []
    for operand in ("a", "b"):
        for extents, pad in CASES:
            for block_k in BLOCK_K:
                for acc in (False, True):
                    records.append(_run_case(operand, extents, pad, block_k, dtype, device,
                                             acc, via_wrapper=False))
    if mode == "cuda":
        for operand in ("a", "b"):
            for extents, pad in CASES:
                records.append(_run_case(operand, extents, pad, 0, dtype, device,
                                         False, via_wrapper=True))
    gate = 2e-2 if mode == "cpu" else 5e-2
    for rec in records:
        rec["ok"] = bool(rec["rel_err"] <= gate)
    from weave_moe.legacy.tune_options import (get_k_grouped_gemm_configs,
                                               get_m_grouped_gemm_configs)

    def _config_census(fn):
        keys = [(tuple(sorted(c.kwargs.items())), c.num_stages, c.num_warps) for c in fn()]
        return dict(count=len(keys), unique=len(set(keys)))

    census = dict(m_grouped=_config_census(get_m_grouped_gemm_configs),
                  k_grouped=_config_census(get_k_grouped_gemm_configs))
    return dict(schema="weave_moe_legacy_k_grouped_tail/v1", mode=mode,
                triton=__import__("triton").__version__, torch=torch.__version__,
                gate=gate, records=records, autotune_configs=census,
                all_ok=all(r["ok"] for r in records))


def _worker_env(mode: str) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    if mode == "cpu":
        env["TRITON_INTERPRET"] = "1"
    else:
        env.pop("TRITON_INTERPRET", None)
    if not env.get("LD_PRELOAD"):
        probe = subprocess.run(
            [sys.executable, "-c", "import weave_moe, sys; sys.exit(0 if weave_moe._HAS_CUDA_EXT else 1)"],
            env=env, capture_output=True, text=True)
        if probe.returncode != 0:
            # The extension needs libnvrtc but setup.py does not link it yet.
            import ctypes.util
            import glob
            cands = [ctypes.util.find_library("nvrtc")]
            cands += sorted(glob.glob("/usr/local/cuda*/lib64/libnvrtc.so*"))
            try:
                import torch
                cands += sorted(glob.glob(str(Path(torch.__file__).parent / "lib" / "libnvrtc*")))
            except Exception:
                pass
            for cand in cands:
                if cand and Path(cand).exists():
                    env["LD_PRELOAD"] = cand
                    break
    return env


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    doc = _worker(args.mode)
    Path(args.out).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    bad = [r for r in doc["records"] if not r["ok"]]
    print(f"[KTAIL] mode={args.mode} cases={len(doc['records'])} failing={len(bad)}")
    for r in bad[:12]:
        print("  FAIL " + json.dumps(r))
    return 0 if doc["all_ok"] else 1


def test_k_grouped_tails_are_masked(tmp_path):
    """CPU regression: no GPU needed, runs the kernel body under Triton's interpreter."""
    import importlib.util

    import pytest

    if importlib.util.find_spec("triton") is None:
        pytest.skip("triton is not installed on this host (e.g. Windows)")
    out = tmp_path / "ktail.json"
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                           "--mode", "cpu", "--out", str(out)],
                          env=_worker_env("cpu"), capture_output=True, text=True, timeout=1800)
    if not out.exists():
        raise AssertionError(f"k-tail worker produced no record (rc={proc.returncode}):\n"
                             f"{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}")
    doc = json.loads(out.read_text(encoding="utf-8"))
    bad = [r for r in doc["records"] if not r["ok"]]
    assert not bad, f"{len(bad)} k-grouped tail cases wrong: {json.dumps(bad[:6], indent=1)}"
    for name, census in doc["autotune_configs"].items():
        assert census["count"] == census["unique"], (name, census)
        assert census["count"] > 0, (name, census)


if __name__ == "__main__":
    raise SystemExit(main())
