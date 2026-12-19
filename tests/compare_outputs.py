#!/usr/bin/env python3
"""Bitwise comparison of two correctness dumps (CPU only)."""
import hashlib
import sys

import torch


def sha(t):
    b = t.contiguous()
    if b.dtype in (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2):
        b = b.view(torch.uint8)
    return hashlib.sha256(b.numpy().tobytes()).hexdigest()


def main():
    a = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
    b = torch.load(sys.argv[2], map_location="cpu", weights_only=True)
    keys = sorted(set(a) | set(b))
    nfail = 0
    for k in keys:
        if k not in a or k not in b:
            print(f"MISSING {k}: a={k in a} b={k in b}")
            nfail += 1
            continue
        ta, tb = a[k], b[k]
        same_shape = ta.shape == tb.shape and ta.dtype == tb.dtype
        eq = same_shape and torch.equal(ta, tb)
        sa, sb = sha(ta), sha(tb)
        mad = 0.0
        if same_shape and not eq and ta.dtype in (torch.bfloat16, torch.float32, torch.float16,
                                                  torch.float8_e4m3fn, torch.float8_e5m2):
            mad = float((ta.float() - tb.float()).abs().max())
        status = "PASS" if eq and sa == sb else "FAIL"
        if status == "FAIL":
            nfail += 1
        print(f"{status} {k} shape={tuple(ta.shape)} dtype={ta.dtype} "
              f"bitwise={eq} sha_equal={sa == sb} max_abs_diff={mad} sha_a={sa[:16]} sha_b={sb[:16]}")
    print(f"TOTAL keys={len(keys)} FAIL={nfail}")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()