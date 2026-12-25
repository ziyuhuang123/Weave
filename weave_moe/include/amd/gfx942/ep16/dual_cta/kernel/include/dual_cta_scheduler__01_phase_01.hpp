// =============================================================================================================
// SP -- generalized 3-mode CU scheduler + single-plan 4-pass continuous overlap (s13)
//
// Grid = 80 CTAs x 8 waves.  Three intra-CU wave ratios coexist (compile time, N08 + N44 + N80 == 80):
//   CTA [0, N08)            0/8 : 8 comm waves                       cw = 8*cta + w
//   CTA [N08, N08+N44)      4/4 : w0..3 compute group g = cta-N08    w4..7 comm, cw = 8*N08 + 4*(cta-N08) + (w-4)
//   CTA [N08+N44, 80)       8/0 : two compute groups g = N44 + 2k + (w>=4)   (one group when !dual)
//   n_comp_groups = N44 + 2*N80 ;  W_comm = 8*N08 + 4*N44
// Comm-wave roles (cw space; every 4-aligned range lies in one CTA half, so 4-wave LDS barriers are legal):
//   cw 0..3   RDMA engine (ep16_gda_wave4, QP channel = cw)
//   cw 4..7   inter-node RX watcher, then combine (NR > Home > Scatter)
//   cw 8 .. 8+4*NRP-1      v46_plan_remote (NRP 4-wave groups), then combine
//   next NNR  dedicated NodeReduce + HomeCombine pool (no scatter)
//   rest NPULL front stage -> pull q0 (with compute) -> pull q3 -> pull q1 -> pull q2 -> combine (Scatter > NR > Home)
// Single plan, 4 passes (s13), ONE descriptor array, ONE row space, no grid barrier between passes:
//   q0 = local-node  sources, t <  TSL   rows [0,R0)              descs [0,T0)            (plan_local)
//   q3 = local-node  sources, t >= TSL   rows [R0,R0+R3)          descs [T0,T0+T3)        (plan_local)
//   -- 64-row / 256-byte gap: the remote section never shares a cache line with a local-section table entry --
//   q1 = remote-node sources, t <  TSR   rows [RL, RL+R1)         descs [DL, DL+T1)       (plan_remote)
//   q2 = remote-node sources, t >= TSR   rows [RL+R1, ..)         descs [DL+T1, ..)       (plan_remote)
//   TSL = align64(NT*P0PCT/100) (default 25%), TSR = align64(NT*P1PCT/100) (default 50%)
// Every pass owns its GEMM1 / GEMM2 cursors (bounded CAS), so no descriptor is ever parked or relocated.
// The Atrex loop: one decision per item by tid0 of the 4-wave group, broadcast through LDS (group-uniform).
// Streaming scatter: a token is claimed when bucket_done == nexp; gated ONLY on LOCAL_RDY (q0/q3) / P1_PLAN (q1/q2).
// =============================================================================================================
#ifndef V46_SP
#define V46_SP 0
#endif
