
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

// Cross-rank readiness budget.  s_memrealtime runs at 100 MHz on MI308X, so
// 20,000,000 ticks = 200 ms.  This MUST match weave_comm_wait_ge_lane0's budget
// (weave_comm_4wave.hpp): the route-plan / payload waits and the comm
// dispatch waits are part of the same cross-rank rendezvous, so a host launch
// skew that is tolerable for one must be tolerable for all.  The previous 20 ms
// (meta/payload) and 40 ms (rp_wait) budgets fired spuriously under natural
// multi-process launch skew (device_error=120) while the comm path still had
// 180 ms of headroom, tearing down an otherwise-correct launch.
#ifndef WEAVE_EP8_READY_TIMEOUT_TICKS
#define WEAVE_EP8_READY_TIMEOUT_TICKS 20000000ull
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
    uint32_t num_tiles[5];       // [0]=256 [1]=128 [2]=64 [3]=32 [4]=16
    uint32_t bucket_offset[5];   // first table index of each BM bucket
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
        default:   return 4;  // 16
    }
}

struct WeaveGreedyTilePlan {
    uint32_t rem_valid;
    uint32_t q16;
};

__host__ __device__ __forceinline__ WeaveGreedyTilePlan weave_greedy_plan_init(uint32_t c) {
    WeaveGreedyTilePlan p;
    p.rem_valid = c;
    p.q16 = (c + 15u) >> 4u;
    return p;
}

// WEAVE_ROUNDUP_SINGLE_TILE:
//   0 = pure binary greedy {256, 128, 64, 32, 16}
//   1 = aggressive single-tile roundup
//   2 = smart hybrid (>=75% tile fill rounds up to avoid multi-tile B reloads without wasting FLOPs!)
#ifndef WEAVE_ROUNDUP_SINGLE_TILE
#define WEAVE_ROUNDUP_SINGLE_TILE 2
#endif

#ifndef WEAVE_BM_TIER_MODE
#define WEAVE_BM_TIER_MODE 2
#endif

__host__ __device__ __forceinline__ uint32_t weave_greedy_next_tile(
    WeaveGreedyTilePlan& p, uint32_t& valid_rows) {
    uint32_t bm;
#if WEAVE_BM_TIER_MODE == 0
    if (p.q16 == 0u) { valid_rows = 0u; return 0u; }
    bm = 64u;
    p.q16 = (p.q16 > 4u) ? (p.q16 - 4u) : 0u;
    valid_rows = p.rem_valid >= 64u ? 64u : p.rem_valid;
    p.rem_valid -= valid_rows;
    return bm;
#elif WEAVE_BM_TIER_MODE == 1
    if (p.q16 >= 4u)      { bm = 64u; p.q16 -= 4u; }
    else if (p.q16 == 3u) { bm = 64u; p.q16 = 0u; }
    else if (p.q16 == 2u) { bm = 32u; p.q16 = 0u; }
    else if (p.q16 == 1u) { bm = 16u; p.q16 = 0u; }
    else                  { valid_rows = 0u; return 0u; }
    valid_rows = p.rem_valid >= bm ? bm : p.rem_valid;
    p.rem_valid -= valid_rows;
    return bm;
#else
#if WEAVE_ROUNDUP_SINGLE_TILE == 1
    if (p.q16 >= 16u)      { bm = 256u; p.q16 -= 16u; }
    else if (p.q16 > 8u)   { bm = 256u; p.q16 = 0u; }
    else if (p.q16 > 4u)   { bm = 128u; p.q16 = 0u; }
    else if (p.q16 > 2u)   { bm = 64u;  p.q16 = 0u; }
    else if (p.q16 == 2u)  { bm = 32u;  p.q16 = 0u; }
    else if (p.q16 == 1u)  { bm = 16u;  p.q16 = 0u; }
    else                   { valid_rows = 0u; return 0u; }
#elif WEAVE_ROUNDUP_SINGLE_TILE == 2
    if (p.q16 >= 16u)      { bm = 256u; p.q16 -= 16u; }
    else if (p.q16 >= 12u) { bm = 256u; p.q16 = 0u; }
    else if (p.q16 >= 8u)  { bm = 128u; p.q16 -= 8u; }
    else if (p.q16 >= 6u)  { bm = 128u; p.q16 = 0u; }
    else if (p.q16 >= 4u)  { bm = 64u;  p.q16 -= 4u; }
    else if (p.q16 == 3u)  { bm = 64u;  p.q16 = 0u; }
    else if (p.q16 == 2u)  { bm = 32u;  p.q16 = 0u; }
    else if (p.q16 == 1u)  { bm = 16u;  p.q16 = 0u; }
    else                   { valid_rows = 0u; return 0u; }
#else
    if (p.q16 >= 16u)      { bm = 256u; p.q16 -= 16u; }
    else if (p.q16 >= 8u)  { bm = 128u; p.q16 -= 8u; }
    else if (p.q16 >= 4u)  { bm = 64u;  p.q16 -= 4u; }
    else if (p.q16 >= 2u)  { bm = 32u;  p.q16 -= 2u; }
    else if (p.q16 >= 1u)  { bm = 16u;  p.q16 -= 1u; }
    else                   { valid_rows = 0u; return 0u; }
#endif
    valid_rows = p.rem_valid >= bm ? bm : p.rem_valid;
    p.rem_valid -= valid_rows;
    return bm;
#endif
}

__host__ __device__ __forceinline__ void weave_compute_expert_tile_counts(
    uint32_t q, uint32_t* out5) {
    uint32_t rem = q;
#if WEAVE_BM_TIER_MODE == 0
    out5[0] = 0u; out5[1] = 0u;
    out5[2] = (rem == 0u) ? 0u : ((rem + 3u) >> 2u);
    out5[3] = 0u; out5[4] = 0u;
    return;
#elif WEAVE_BM_TIER_MODE == 1
    out5[0] = 0u; out5[1] = 0u;
    uint32_t b2 = rem >> 2u; rem &= 3u;
    uint32_t b3 = 0u, b4 = 0u;
    if (rem == 3u) { b2 += 1u; }
    else if (rem == 2u) { b3 = 1u; }
    else if (rem == 1u) { b4 = 1u; }
    out5[2] = b2; out5[3] = b3; out5[4] = b4;
    return;
#else
#if WEAVE_ROUNDUP_SINGLE_TILE == 1
    uint32_t b0 = rem >> 4u; rem &= 15u;
    uint32_t b1 = 0u, b2 = 0u, b3 = 0u, b4 = 0u;
    if (rem > 8u)       { b0 += 1u; }
    else if (rem > 4u)  { b1 = 1u; }
    else if (rem > 2u)  { b2 = 1u; }
    else if (rem == 2u) { b3 = 1u; }
    else if (rem == 1u) { b4 = 1u; }
    out5[0] = b0; out5[1] = b1; out5[2] = b2; out5[3] = b3; out5[4] = b4;
#elif WEAVE_ROUNDUP_SINGLE_TILE == 2
    uint32_t b0 = rem >> 4u; rem &= 15u;
    uint32_t b1 = 0u, b2 = 0u, b3 = 0u, b4 = 0u;
    if (rem >= 12u)     { b0 += 1u; rem = 0u; }
    if (rem >= 8u)      { b1 += 1u; rem -= 8u; }
    if (rem >= 6u)      { b1 += 1u; rem = 0u; }
    if (rem >= 4u)      { b2 += 1u; rem -= 4u; }
    if (rem == 3u)      { b2 += 1u; rem = 0u; }
    if (rem == 2u)      { b3 += 1u; rem = 0u; }
    if (rem == 1u)      { b4 += 1u; rem = 0u; }
    out5[0] = b0; out5[1] = b1; out5[2] = b2; out5[3] = b3; out5[4] = b4;
#else
    out5[0] = rem >> 4u; rem &= 15u;
    out5[1] = rem >> 3u; rem &= 7u;
    out5[2] = rem >> 2u; rem &= 3u;
    out5[3] = rem >> 1u; rem &= 1u;
    out5[4] = rem;
#endif
#endif
}

__host__ __device__ __forceinline__ uint32_t weave_greedy_next_tile_cap64(
    WeaveGreedyTilePlan& p, uint32_t& valid_rows) {
    uint32_t bm;
    if (p.q16 >= 4u)      { bm = 64u; p.q16 -= 4u; }
    else if (p.q16 == 3u) { bm = 64u; p.q16 = 0u; }
    else if (p.q16 == 2u) { bm = 32u; p.q16 = 0u; }
    else if (p.q16 == 1u) { bm = 16u; p.q16 = 0u; }
    else                  { valid_rows = 0u; return 0u; }
    valid_rows = p.rem_valid >= bm ? bm : p.rem_valid;
    p.rem_valid -= valid_rows;
    return bm;
}

__host__ __device__ __forceinline__ void weave_compute_expert_tile_counts_cap64(
    uint32_t q, uint32_t* out5) {
    uint32_t rem = q;
    out5[0] = 0u; out5[1] = 0u;
    uint32_t b2 = rem >> 2u; rem &= 3u;
    uint32_t b3 = 0u, b4 = 0u;
    if (rem == 3u) { b2 += 1u; }
    else if (rem == 2u) { b3 = 1u; }
    else if (rem == 1u) { b4 = 1u; }
    out5[2] = b2; out5[3] = b3; out5[4] = b4;
}

struct WeaveTilePlanTable;

// XCD-local LPT (bm_bucket DESC, expert) work queue metadata carved from the
// already-zeroed ck_a[:65536] header at byte offset 57600 (< 65,536).
// Within each XCD q, mt_order[xcd_mt_begin[q]..xcd_mt_begin[q+1]) lists ALL
// BM=256 tiles of XCD q's experts first, then BM=128, BM=64, BM=32, BM=16 last
// -> 100% 4-XCD L2 weight pinning + zero late BM=256 stragglers + O(1) claim!
static constexpr uint32_t WEAVE_XCD_PLAN_OFFSET = 57600u;
static constexpr uint32_t WEAVE_MAX_M_TILES     = 3068u;
struct alignas(64) WeaveXcdPlan {
    uint32_t s1_cur[4];
    uint32_t s2_cur[4];
    uint16_t xcd_mt_begin[5];
    uint16_t num_domains;
    uint16_t _pad0[2];
    uint16_t mt_order[WEAVE_MAX_M_TILES];
};
static_assert(WEAVE_XCD_PLAN_OFFSET + sizeof(WeaveXcdPlan) <= 65536u,
              "WeaveXcdPlan must fit inside zeroed ck_a[:65536] header");

