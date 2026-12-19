# Decoupled-tile measurements — pending correctness fix (NOT part of the variant set)

`WEAVE_GEMM_DECOUPLED` (GEMM1 BM != GEMM2 BM) deadlocks and loses accuracy on `minimax-m3`
(cos 0.66–0.69), so it is unsafe to ship even on the shapes where probes passed. Until that
correctness bug is fixed and verified, **no B300 variant set or extended oracle may contain a
decoupled combination**.

The two files here are the original coordinate-descent results for `qwen3.5-35b` S=16384
`uniform` / `zipf:1.5`, whose extended oracle selected GEMM1 `128:32:128:0:1` with GEMM2 `256:32`
(`dec_128x256+rp1024`). They are kept **only as evidence for the correctness task**:

Same-window head-to-head (`head_to_head.measured_us`, 3 rounds, cos gate 0.99):

| cell | ext oracle (decoupled) | W3 arm | best BM | compiled default |
|---|---|---|---|---|
| S=16384 uniform | 357.416 us | 373.296 us | 378.696 us | 380.104 us |
| S=16384 zipf:1.5 | 564.000 us | 637.024 us | 663.672 us | 663.872 us |

Both cells were re-measured with `--allow-decoupled 0`; the valid results live in `../coord2/`.
The `uniform` rerun selects `bm128+rp1024` (374.97 us, 0.994x the W3 arm in the same window), which
is now a member of `BLACKWELL_KNOB_COMBOS`.

`WEAVE_DISPATCH_WARPS=8` / `WEAVE_SCATTER_WARPS=8` are excluded for the same reason (four independent
25 s probes all deadlocked, rc=124); `WEAVE_READY_GROUP_SIZE>0` drops tokens on SM103
(`sm100_fp8_fp4_mega_moe.cuh:3307-3328,3427`). Sweep groups carrying those knobs are flagged invalid
in `../knob_delta_summary.txt` and are never turned into variants.
