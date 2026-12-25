// dual_cta_combine.hpp -- unified dynamic combine worker loop.
//
// Replaces the static (worker, stride) 64-item slice ownership of v41_combine_loop.
// With stride = 592 compute waves, only t_local/64 (=16 for 1024 tokens) waves owned a
// NodeReduce / HomeCombine slice; every other wave saw pending==0 and returned, so the
// whole reduce/home tail ran on ~40 waves (r80 397b: NR 36 waves, Home 42 waves).
//
//   * Stage B (scatter): per-MB atomic cursor over a CHUNK-MAJOR item order
//       item = chunk(64 tokens) x src(remote node first) x token-in-chunk,
//     claimed V44_SCAT_CLAIM items at a time, started once MB b's GEMM2 is globally
//     complete (pf[48+b]); claim exclusivity is still enforced by the bucket_done CAS.
//   * Stage C (node reduce) / Stage D (home combine): every wave visits ALL 64-token
//     blocks (cyclic, rotated by worker id), claims at most V44_TOK_CLAIM ready tokens
//     per visit, and drops a block from its private bitmap only once all 64 tokens are
//     globally complete.  A wave returns only when all three stages are globally done.
//   * Per iteration the order is C (NodeReduce, unlocks RDMA return) -> D -> B.
#pragma once
#include "dual_cta_combine__01_phase_01.hpp"
#if V44_COMBINE
#include "dual_cta_combine__02_v44_mbcnt.hpp"
#include "dual_cta_combine__03_stage_b_one_chunk_major_cursor_c.hpp"
#endif  // V44_COMBINE
#include "dual_cta_combine__04_v44_cka_st16.hpp"
