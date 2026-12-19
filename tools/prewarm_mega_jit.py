#!/usr/bin/env python3
"""Pre-build the MegaMoE JIT kernels on ONE GPU, without launching any of them.

A contested multi-GPU window should not be spent on nvcc.  This tool walks the
same (model, precision, token-count) cells a correctness/benchmark matrix will
launch and builds each kernel into the JIT disk cache under
``WEAVE_JIT_COMPILE_ONLY=1``, so the real run only has to load cubins.

The symmetric buffer is a single local allocation handed to the host as every
rank's pointer (the trick tools/blackwell_compile_proof.py uses), which keeps the
EP layout, ring-token counts and therefore the JIT cache keys identical to the
real multi-rank run.  Weight transforms still run for real: they are small, and
warming them is part of the point.

    python tools/prewarm_mega_jit.py --world 4 --buffer-s 16384 \
        --tokens 256,4096 --state /tmp/prewarm_state.json

Resumable: cells recorded ``ok`` in ``--state`` are skipped, so the tool can be
called once per short GPU window until the whole matrix is warm.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MODELS = {
    "qwen3.8-2.4t": (512, 10, 8192, 2048),
    "qwen3.5-35b": (256, 8, 2048, 512),
    "qwen3.5-122b": (256, 8, 3072, 1024),
    "qwen3.5-397b": (512, 10, 4096, 1024),
    "minimax-m3": (128, 4, 6144, 3072),
    "dskv4-flash": (256, 6, 4096, 2048),
}
MMAS = ("fp8xfp4", "fp4xfp4", "bf16")


def make_buffer(wm, world, E, K, H, I, mma, max_tok):
    """A real SymmBuffer carrying the ``world``-rank layout over one local allocation."""
    import torch
    from weave_moe.mega import SymmBuffer
    align = wm._C.get_token_alignment_for_mega_moe(mma)
    max_tok = ((max_tok + align - 1) // align) * align
    nbytes, slicer = wm._C.get_symm_buffer_size_for_mega_moe(
        world, E, max_tok, K, H, I, mma, "swiglu", 0)
    storage = torch.zeros(nbytes, dtype=torch.int8, device="cuda")
    views = slicer(storage)
    b = SymmBuffer.__new__(SymmBuffer)
    b.group = types.SimpleNamespace(size=lambda: world, rank=lambda: 0, barrier=lambda: None)
    b.num_experts = E
    b.num_max_tokens_per_rank = max_tok
    b.num_topk = K
    b.hidden = H
    b.intermediate_hidden = I
    b.num_shared_experts = 0
    b.mma_type = mma
    b.activation = "swiglu"
    b.buffer = storage
    b.handle = types.SimpleNamespace(buffer_ptrs=[storage.data_ptr()] * world)
    (b.x, b.x_sf, b.topk_idx, b.topk_weights,
     b.shared_l1_acts, b.shared_l1_acts_sf, b.shared_l2_acts, b.shared_l2_acts_sf,
     b.l1_acts, b.l1_acts_sf, b.l2_acts, b.l2_acts_sf) = views
    b.num_ring_tokens = int(b.l1_acts.size(0)) if b.l1_acts is not None and b.l1_acts.dim() > 0 else 0
    b.num_sf_ring_tokens = int(b.l1_acts_sf.size(0)) if b.l1_acts_sf is not None and b.l1_acts_sf.dim() > 0 else 0
    return b


def make_weights(wm, mma, E_r, H, I):
    """Kernel-ready weights; contents are irrelevant because nothing is launched."""
    import torch
    dev = "cuda"
    if mma == "bf16":
        l1 = torch.zeros((E_r, 2 * I, H), dtype=torch.bfloat16, device=dev)
        l2 = torch.zeros((E_r, H, I), dtype=torch.bfloat16, device=dev)
        return wm.transform_weights_for_mega_moe(l1, l2)
    if mma == "fp4xfp4":
        l1_q = torch.zeros((E_r, 2 * I, H // 2), dtype=torch.int8, device=dev)
        l1_sf = torch.zeros((E_r, 2 * I, H // 64), dtype=torch.int32, device=dev)
        l2_q = torch.zeros((E_r, H, I // 2), dtype=torch.int8, device=dev)
        l2_sf = torch.zeros((E_r, H, I // 64), dtype=torch.int32, device=dev)
        l1_sf = l1_sf.transpose(-1, -2).contiguous().transpose(-1, -2)
        l2_sf = l2_sf.transpose(-1, -2).contiguous().transpose(-1, -2)
        return wm.transform_weights_for_mega_moe((l1_q, l1_sf), (l2_q, l2_sf))
    l1_q = torch.zeros((E_r, 2 * I, H // 2), dtype=torch.int8, device=dev)
    l1_sf = torch.zeros((E_r, 2 * I, H // 32), dtype=torch.float32, device=dev)
    l2_q = torch.zeros((E_r, H, I // 2), dtype=torch.int8, device=dev)
    l2_sf = torch.zeros((E_r, H, I // 32), dtype=torch.float32, device=dev)
    t1 = wm.transform_sf_into_required_layout(l1_sf, 2 * I, H, (1, 32), E_r)
    t2 = wm.transform_sf_into_required_layout(l2_sf, H, I, (1, 32), E_r)
    return wm.transform_weights_for_mega_moe((l1_q, t1), (l2_q, t2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True, help="resumable per-cell JSON ledger")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--mma-types", default=",".join(MMAS))
    ap.add_argument("--tokens", default="256,4096", help="per-rank token counts to build")
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--buffer-s", type=int, default=16384, help="global buffer size (as in the matrix)")
    ap.add_argument("--clamp", type=float, default=10.0)
    ap.add_argument("--target-arch", default="", help="WEAVE_JIT_TARGET_ARCH override (default: physical device)")
    ap.add_argument("--target-num-sms", type=int, default=0)
    ap.add_argument("--max-cells", type=int, default=0, help="stop after N cells (0 = all)")
    args = ap.parse_args()

    os.environ.setdefault("WEAVE_COSTMODEL", "0")
    os.environ.setdefault("WEAVE_AUTOTUNE", "0")

    import torch
    import weave_moe as wm
    assert wm._HAS_CUDA_EXT, "weave_moe CUDA extension is not loaded"
    prop = torch.cuda.get_device_properties(0)
    arch = args.target_arch
    if not arch:
        # Mirror csrc/jit/device_runtime.hpp: nvcc >= 12.9 gets the family suffix.
        base = ("103" if prop.minor == 3 else "100") if prop.major == 10 and prop.minor != 1 else str(prop.major * 10 + prop.minor)
        arch = base + ("f" if torch.version.cuda and tuple(int(x) for x in torch.version.cuda.split(".")[:2]) >= (12, 9) else "a")
    num_sms = args.target_num_sms or prop.multi_processor_count
    os.environ["WEAVE_JIT_TARGET_ARCH"] = arch
    os.environ["WEAVE_JIT_TARGET_NUM_SMS"] = str(num_sms)
    print(f"[prewarm] torch={torch.__version__} cc={prop.major}.{prop.minor} sms={prop.multi_processor_count} "
          f"target={arch}/{num_sms} world={args.world} "
          f"cache={os.environ.get('WEAVE_JIT_CACHE_DIR', '<default>')}", flush=True)

    state_path = Path(args.state)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    models = [m for m in args.models.split(",") if m]
    mmas = [m for m in args.mma_types.split(",") if m]
    tok_list = [int(t) for t in args.tokens.split(",") if t]
    max_tok = (args.buffer_s + args.world - 1) // args.world
    done = 0
    for model in models:
        E, K, H, I = MODELS[model]
        E_r = E // args.world
        for mma in mmas:
            key_w = f"{model}/{mma}/w{args.world}/b{args.buffer_s}"
            if all(state.get(f"{key_w}/t{t}", {}).get("ok") for t in tok_list):
                print(f"[prewarm] skip {key_w} (complete)", flush=True)
                continue
            t0 = time.time()
            buf = make_buffer(wm, args.world, E, K, H, I, mma, max_tok)
            l1_t, l2_t = make_weights(wm, mma, E_r, H, I)
            print(f"[prewarm] {key_w} weights+buffer {time.time() - t0:.1f}s "
                  f"ring={buf.num_ring_tokens} sf_ring={buf.num_sf_ring_tokens}", flush=True)
            for tokens in tok_list:
                key = f"{key_w}/t{tokens}"
                if state.get(key, {}).get("ok"):
                    continue
                y = torch.zeros((tokens, H), dtype=torch.bfloat16, device="cuda")
                t1 = time.time()
                rec = {"ok": False, "seconds": None, "error": ""}
                # COMPILE_ONLY is scoped to the MegaMoE launch: the weight transforms above
                # already ran for real, and the host must still see the physical device.
                os.environ["WEAVE_JIT_COMPILE_ONLY"] = "1"
                try:
                    if mma == "fp8xfp4":
                        wm.fp8_fp4_mega_moe(y, l1_t, l2_t, buf, activation_clamp=args.clamp, fast_math=True)
                    elif mma == "fp4xfp4":
                        wm.fp4_fp4_mega_moe(y, l1_t, l2_t, buf, activation_clamp=args.clamp, fast_math=True)
                    else:
                        wm.bf16_mega_moe(y, l1_t, l2_t, buf, activation_clamp=args.clamp, fast_math=True)
                    torch.cuda.synchronize()
                    rec["ok"] = True
                except BaseException as exc:  # noqa: BLE001
                    rec["error"] = f"{type(exc).__name__}: {exc}"[:600]
                finally:
                    os.environ.pop("WEAVE_JIT_COMPILE_ONLY", None)
                rec["seconds"] = round(time.time() - t1, 1)
                state[key] = rec
                state_path.write_text(json.dumps(state, indent=1))
                print(f"[prewarm] {key} ok={rec['ok']} {rec['seconds']}s {rec['error']}", flush=True)
                done += 1
                del y
                if args.max_cells and done >= args.max_cells:
                    print("[prewarm] max-cells reached", flush=True)
                    return 0
            del l1_t, l2_t, buf
            torch.cuda.empty_cache()
    n_ok = sum(1 for v in state.values() if v.get("ok"))
    print(f"[prewarm] DONE ok={n_ok}/{len(state)}", flush=True)
    return 0 if n_ok == len(state) else 1


if __name__ == "__main__":
    raise SystemExit(main())
