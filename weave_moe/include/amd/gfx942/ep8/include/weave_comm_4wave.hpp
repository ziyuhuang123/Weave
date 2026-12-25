#pragma once
#include "weave_comm_4wave__01_weave_comm_clock.hpp"
#include "weave_comm_4wave__02_phase_2_link_parallel_sc0_sc1_me.hpp"
#if WEAVE_CU_WAVE_SPLIT == 3
#include "weave_comm_4wave__03_phase_03.hpp"
#else
#if (WEAVE_DISPATCH_ACTIVE_SMS > 0) && (WEAVE_DISPATCH_ACTIVE_SMS < 80)
  if (cta >= static_cast<unsigned>(WEAVE_DISPATCH_ACTIVE_SMS)) return;
  const unsigned kCommWorkers = static_cast<unsigned>(WEAVE_DISPATCH_ACTIVE_SMS) * 4u;
#elif (WEAVE_DISPATCH_ACTIVE_SMS == 0) && (WEAVE_CU_WAVE_SPLIT != 3) && (WEAVE_SM0_STREAM_SCHED == 0)
  // On small-token EP8 decode (1 <= t_local <= 8, S_global <= 64), 16 dispatch CTAs
  // (64 waves) cover all 8 peers and direct-dispatch slots while avoiding 320-wave
  // polling contention across idle CTAs. Explicit overrides and 8-0/SM0 bypass this.
  const unsigned t_disp = __builtin_amdgcn_readfirstlane(e.t_local);
  const bool cap_dispatch = (e.world == 8u) && ((t_disp - 1u) < 8u) && (gridDim.x > 16u);
  if (cap_dispatch && cta >= 16u) return;
  const unsigned kCommWorkers = (cap_dispatch ? 16u : gridDim.x) * 4u;
#else
  const unsigned kCommWorkers = gridDim.x * 4u;
#endif
#include "weave_comm_4wave__04_phase_04.hpp"
#endif
#include "weave_comm_4wave__05_phase_05.hpp"
#include "weave_comm_4wave__06_phase_3a_scatter_transfer_body_f.hpp"
  // predicate so drain_wave remains in scope when both preprocessor guards hold.
  bool do_scatter = true;
#if (WEAVE_SCATTER_ACTIVE_SMS == 0) && (WEAVE_CU_WAVE_SPLIT != 3) && (WEAVE_SM0_STREAM_SCHED == 0)
  // On small-token EP8 decode (1 <= t_local <= 8), cap post-GEMM2 scatter drain
  // to 64 CTAs to trim atomic contention on scat_cur[0..7] while leaving the
  // static home-sum loop below unconditional on every CTA.
  const unsigned t_sc = __builtin_amdgcn_readfirstlane(e.t_local);
  const bool allow_scatter = (cta < 64u) || (e.world != 8u) || ((t_sc - 1u) >= 8u);
  do_scatter = allow_scatter;
#endif
#if defined(V1988_DRAIN_GATED) && V1988_DRAIN_GATED
  const unsigned drain_wave = __builtin_amdgcn_readfirstlane(tid >> 6u);
  const bool v1988_drain = (cta < V1988_SCATTER_CTAS) &&
#if (WEAVE_SCATTER_WARPS) != 0
      ((unsigned)(drain_wave) < (unsigned)(WEAVE_SCATTER_WARPS)) &&
#endif
      ((WEAVE_SCATTER_OWNER_EXPLICIT == 0) ||
       (((WEAVE_SCATTER_OWNER) == 0u) ? (drain_wave < 4u) : (drain_wave >= 4u)));
  do_scatter = do_scatter && v1988_drain;
#endif
  if (do_scatter)
  {
    const unsigned region_bytes = V809_META_HEADER + e.capacity * V809_META_STRIDE;
    const unsigned n_remote = (e.world > 1u) ? (e.world - 1u) : 0u;
#include "weave_comm_4wave__07_phase_07.hpp"
