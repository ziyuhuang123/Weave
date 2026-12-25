
#include <stdint.h>

#ifndef WEAVE_PLAN_HOST_ONLY
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "v1262_subwave_barrier.hpp"
#endif

#ifndef V809_MAX_TOPK
#define V809_MAX_TOPK 12u
#endif
#ifndef V809_META_STRIDE
#define V809_META_STRIDE 64u
#endif
#ifndef V809_META_HEADER
#define V809_META_HEADER 4096u
#endif
#ifndef V809_PROGRESS_MAGIC
#define V809_PROGRESS_MAGIC 0x44385052u  /* "D8PR" */
#endif

struct alignas(16) WeaveMTileDesc {
    uint32_t expert_id;
    uint32_t row_start;
    uint16_t bm;
    uint16_t valid_rows;
    uint32_t tile_idx;
};
static_assert(sizeof(WeaveMTileDesc) == 16, "WeaveMTileDesc must be 16 bytes");

struct alignas(64) WeaveTilePlanTable {
    uint32_t total_m_tiles;      // total tiles across all BM buckets
    uint32_t num_tiles[5];       // [0]=256 [1]=128 [2]=64 [3]=32 [4]=reserved=0
    uint32_t bucket_offset[5];   // first table index of each BM bucket; [4]=end
    uint32_t total_padded_rows;  // run: dense rows including padding
    uint32_t pad_gather_slot;    // Stage-1 sentinel (= world*capacity)
    uint32_t total_valid_rows;   // sum of real routed tokens
    uint32_t padding_words[2];
};
static_assert(sizeof(WeaveTilePlanTable) == 64, "WeaveTilePlanTable must be 64 bytes");

__host__ __device__ __forceinline__ int weave_bm_to_bucket(uint32_t bm) {
    switch (bm) {
        case 256u: return 0;
        case 128u: return 1;
        case 64u:  return 2;
        case 32u:  return 3;
        default:   return -1;
    }
}

struct WeaveGreedyTilePlan {
    uint32_t rem_valid;
    uint32_t q32;
};

__host__ __device__ __forceinline__ WeaveGreedyTilePlan weave_greedy_plan_init(uint32_t c) {
    WeaveGreedyTilePlan p;
    p.rem_valid = c;
    p.q32 = (c + 31u) >> 5u;
    return p;
}

#ifndef WEAVE_BM_TIER_MODE
#ifdef WEAVE_KNOB_BM_TIER_MODE
#define WEAVE_BM_TIER_MODE WEAVE_KNOB_BM_TIER_MODE
#else
#define WEAVE_BM_TIER_MODE 2
#endif
#endif
static_assert(WEAVE_BM_TIER_MODE == 2,
              "EP16 requires adaptive BM_e in {32,64,128,256} in every arm");

__host__ __device__ __forceinline__ uint32_t weave_greedy_next_tile(
    WeaveGreedyTilePlan& p, uint32_t& valid_rows, uint32_t max_bm = 256u) {
    uint32_t bm;
    if (max_bm >= 256u && p.q32 >= 8u)      { bm = 256u; p.q32 -= 8u; }
    else if (max_bm >= 128u && p.q32 >= 4u) { bm = 128u; p.q32 -= 4u; }
    else if (p.q32 >= 2u)                   { bm = 64u;  p.q32 -= 2u; }
    else if (p.q32 == 1u)                   { bm = 32u;  p.q32 = 0u; }
    else                                    { valid_rows = 0u; return 0u; }
    valid_rows = p.rem_valid >= bm ? bm : p.rem_valid;
    p.rem_valid -= valid_rows;
    return bm;
}

__host__ __device__ __forceinline__ void weave_compute_expert_tile_counts(
    uint32_t q32, uint32_t* out5, uint32_t max_bm = 256u) {
    if (max_bm <= 64u) {
        out5[0] = 0u;
        out5[1] = 0u;
        out5[2] = q32 >> 1u;
        out5[3] = q32 & 1u;
        out5[4] = 0u;
        return;
    }
    if (max_bm <= 128u) {
        out5[0] = 0u;
        out5[1] = q32 >> 2u;
        q32 &= 3u;
        out5[2] = q32 >> 1u;
        out5[3] = q32 & 1u;
        out5[4] = 0u;
        return;
    }
    out5[0] = q32 >> 3u;
    q32 &= 7u;
    out5[1] = q32 >> 2u;
    q32 &= 3u;
    out5[2] = q32 >> 1u;
    out5[3] = q32 & 1u;
    out5[4] = 0u;
}

