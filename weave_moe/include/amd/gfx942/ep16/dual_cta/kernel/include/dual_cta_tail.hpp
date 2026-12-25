// dual_cta_tail.hpp -- tail serialization fixes on top of the v44 final
// combine loop (CbFQS2 = V44_COMBINE + V44_FASTTOK + V44_QUIET + V44_SAFE_ST=2).
//
// Everything here is compiled only with -DV45_TAIL=1; with V45_TAIL=0 the header defines only the
// V45_COMBINE_LOOP alias (= v44_combine_loop), so a build without -DV45_* is byte-identical to v44 final.
//
//   T1 (claim):    NodeReduce / HomeCombine visits pick one ready token per try among the first
//                  V45_SEL_WIN ready candidates of the 64-token block, the pick index being a per-wave,
//                  per-visit seed (v44: every wave picked the LOWEST ready token -> 1 winner per block per
//                  round, mean concurrency 1.3).  A lost fetch_or retries the next candidate immediately
//                  (up to V45_TRIES), never sleeps while ready work exists.
//   T2 (priority): one loop iteration runs C (NodeReduce); if C did work the wave re-visits the same block
//                  at once (drain) and skips D/B; otherwise D (Home), with the same drain rule; only when
//                  neither found work it runs one B (Scatter) claim.  v44 ran C,D,B unconditionally, so a
//                  wave spent ~110 us in B for every 9 us of C (scatter duty 63 %, NodeReduce 2.3 %).
//   T3 (scatter):  (V45_SCAT_FAST) a claimed batch (<= V45_SCAT_CLAIM cursor items) is copied with
//                  compiler-tracked buffer loads (sc1, same policy as the inline "global_load ... sc1") and
//                  compiler-tracked buffer stores (sc0 sc1, same write-through policy as the inline
//                  "global_store_dwordx4 ... sc0 sc1"), i.e. no s_waitcnt vmcnt(0) between the loads and the
//                  stores of a token and none between tokens; ONE s_waitcnt vmcnt(0) per batch, then the
//                  owning lanes publish their flags in parallel and lane 0 does one pf[80+b] decrement.
//                  Per-element arithmetic order of the multi-expert sum is identical to ep16_bucket_v41_data.
//   T4 (reduce):   (V45_NR_FAST) v44_node_reduce_fast with the two inline-asm sc0 sc1 stores per 1024 columns
//                  (each ending in s_waitcnt vmcnt(0) under SAFE_ST=2) replaced by compiler-tracked sc0 sc1
//                  buffer stores; one vmcnt(0) before node_ready, as before.  Arithmetic unchanged.
// No LDS, no new arrays indexed at run time, no s_barrier.  Compiler-generated stores are hazard-tracked by
// LLVM (no inline-asm store-data VGPR hazard), so CDNA3 store safety does not depend on V44_ASM_TAIL here.
#pragma once
#include "dual_cta_tail__01_phase_01.hpp"
#if V45_TAIL
#include "dual_cta_tail__02_v45_raw_buf_store_i32x4.hpp"
#include "dual_cta_tail__03_v45_sweep_mb.hpp"
#else   // !V45_TAIL
#include "dual_cta_tail__04_phase_04.hpp"
#endif  // V45_TAIL
