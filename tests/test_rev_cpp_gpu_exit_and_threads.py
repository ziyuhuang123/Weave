"""GPU checks for the rev_cpp host-side lifetime and concurrency fixes.

Covers what the pure-Python contracts in test_correctness_host_contracts.py can
only assert about source text:

* the legacy JIT path (compiler / device_runtime / include_parser /
  kernel_runtime_cache) and the cuBLASLt path both still produce correct results
  after those singletons became process-wide `inline` rather than per-TU `static`;
* concurrent calls from two Python threads are safe now that the stream-keyed
  caches and the include-hash cache are locked (the JIT drops the GIL);
* the process exits cleanly with the cached CUDA tensors still held, which is the
  path that used to be able to call std::terminate from a static destructor.

Run under gpu4.sh, e.g.
    gpu4.sh -n 1 600 /tmp/rev_cpp_gpu.log python -m pytest tests/test_rev_cpp_gpu_exit_and_threads.py -q
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

torch = pytest.importorskip("torch")

if not torch.cuda.is_available():
    pytest.skip("CUDA device required", allow_module_level=True)

weave_moe = pytest.importorskip("weave_moe")


def _reference(a, b):
    return (a.float() @ b.float().t()).to(torch.bfloat16)


def _check(fn, m=128, n=256, k=512):
    a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    d = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    fn(a, b, d)
    torch.cuda.synchronize()
    ref = _reference(a, b)
    assert torch.allclose(d.float(), ref.float(), atol=2e-1, rtol=2e-1), (
        f"{fn.__name__} mismatch: max abs diff "
        f"{(d.float() - ref.float()).abs().max().item()}"
    )


def test_legacy_jit_and_cublaslt_paths_agree_with_torch():
    """Both singleton families must still work after the linkage change."""
    _check(weave_moe.bf16_gemm_nt)
    _check(weave_moe.cublaslt_gemm_nt)


def test_concurrent_launches_from_two_threads():
    """The JIT releases the GIL, so these caches really are shared state."""
    import threading

    errors = []

    def worker():
        try:
            for _ in range(8):
                _check(weave_moe.cublaslt_gemm_nt, m=64, n=128, k=256)
                _check(weave_moe.bf16_gemm_nt, m=64, n=128, k=256)
        except BaseException as exc:  # noqa: BLE001 - report, do not swallow
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(300)
    assert not any(t.is_alive() for t in threads), "worker hung"
    assert not errors, errors


def test_clean_exit_while_holding_cached_cuda_tensors():
    """A child process must exit 0 with the cuBLASLt workspace cache populated.

    The default path holds CUDA tensors in a namespace-scope global. Before the
    fix the destructor was noexcept(false) and a late teardown error escaped
    static destruction, which calls std::terminate (negative signal exit code).
    """
    code = (
        "import torch, weave_moe;"
        "a = torch.randn(128, 512, dtype=torch.bfloat16, device='cuda');"
        "b = torch.randn(256, 512, dtype=torch.bfloat16, device='cuda');"
        "d = torch.empty(128, 256, dtype=torch.bfloat16, device='cuda');"
        "weave_moe.cublaslt_gemm_nt(a, b, d);"
        "weave_moe.bf16_gemm_nt(a, b, d);"
        "torch.cuda.synchronize();"
        "print('ok')"
    )
    env = dict(os.environ)
    # Deliberately do NOT set WEAVE_USE_TEMP_CUBLASLT_WORKSPACE: the point is to
    # exercise the default path that holds the tensors, not the sanitizer escape.
    env.pop("WEAVE_USE_TEMP_CUBLASLT_WORKSPACE", None)
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=str(REPO), env=env,
        capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, (
        f"exit code {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "ok" in proc.stdout
