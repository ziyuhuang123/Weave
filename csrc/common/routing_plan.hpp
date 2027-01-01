#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define WEAVE_COST_HD __host__ __device__
#else
#define WEAVE_COST_HD
#endif

namespace deep_gemm::routing_features {

// Adaptive-plan tile totals for one rank, bit-for-bit mirroring the EP8 kernel
// planner (direct_gather_and_greedy_tiles.hpp, WEAVE_BM_TIER_MODE=2 /
// WEAVE_ROUNDUP_SINGLE_TILE=2): the full {256,128,64,32,16} greedy plan, and the
// cap64 {64,32,16} plan the kernel switches to when the rank's 16-rounded row
// total (wsum = sum of ceil(m_e/16)*16) is below 2560.
struct PlanAccum {
    int64_t wsum = 0;
    int64_t full_tiles = 0, full_pad = 0;
    int64_t cap_tiles = 0, cap_pad = 0;
    // Per-tier tile totals and per-expert FIRST (largest) tile counts, ascending
    // {16,32,64,128,256}; the cap64 plan only ever uses tiers 0..2.  Mirrors
    // weave_moe/mega/features.py exactly (same thresholds, same cap64 switch).
    int64_t full_tiers[5] = {0, 0, 0, 0, 0};
    int64_t full_firsts[5] = {0, 0, 0, 0, 0};
    int64_t cap_tiers[5] = {0, 0, 0, 0, 0};
    int64_t cap_firsts[5] = {0, 0, 0, 0, 0};

    WEAVE_COST_HD void add(int64_t m) {
        if (m <= 0)
            return;
        // Mirror the GPU tile-count rule exactly: 16-row quanta, full 5-tier greedy plan
        // for wsum >= 2560, cap64 (16/32/64 only) below it.  firsts[] records the largest
        // tier each expert touches (its first tile), used only for the cold-L2 penalty.
        const int64_t q = (m + 15) / 16;
        wsum += q * 16;
        const int64_t qbase = q / 16;
        const int64_t rem = q % 16;
        const int64_t n256 = qbase + (rem >= 12 ? 1 : 0);
        const int64_t n128 = (rem >= 6 && rem <= 11) ? 1 : 0;
        const int64_t n64 = (rem == 3 || rem == 4 || rem == 5 || rem == 11) ? 1 : 0;
        const int64_t n32 = (rem == 2 || rem == 10) ? 1 : 0;
        const int64_t n16 = (rem == 1 || rem == 5 || rem == 9) ? 1 : 0;
        full_tiles += n256 + n128 + n64 + n32 + n16;
        full_pad += 256 * n256 + 128 * n128 + 64 * n64 + 32 * n32 + 16 * n16;
        full_tiers[0] += n16; full_tiers[1] += n32; full_tiers[2] += n64;
        full_tiers[3] += n128; full_tiers[4] += n256;
        if (n256 > 0) ++full_firsts[4];
        else if (n128 > 0) ++full_firsts[3];
        else if (n64 > 0) ++full_firsts[2];
        else if (n32 > 0) ++full_firsts[1];
        else if (n16 > 0) ++full_firsts[0];
        const int64_t cbase = q / 4;
        const int64_t crem = q % 4;
        const int64_t c64 = cbase + (crem == 3 ? 1 : 0);
        const int64_t c32 = (crem == 2) ? 1 : 0;
        const int64_t c16 = (crem == 1) ? 1 : 0;
        cap_tiles += c64 + c32 + c16;
        cap_pad += 64 * c64 + 32 * c32 + 16 * c16;
        cap_tiers[0] += c16; cap_tiers[1] += c32; cap_tiers[2] += c64;
        if (c64 > 0) ++cap_firsts[2];
        else if (c32 > 0) ++cap_firsts[1];
        else if (c16 > 0) ++cap_firsts[0];
    }

    WEAVE_COST_HD bool capped() const { return wsum < 2560; }
    WEAVE_COST_HD int64_t tiles() const { return capped() ? cap_tiles : full_tiles; }
    WEAVE_COST_HD int64_t pad() const { return capped() ? cap_pad : full_pad; }
    WEAVE_COST_HD const int64_t* tiers() const { return capped() ? cap_tiers : full_tiers; }
    WEAVE_COST_HD const int64_t* firsts() const { return capped() ? cap_firsts : full_firsts; }
};

}  // namespace deep_gemm::routing_features

#undef WEAVE_COST_HD
