
#include <cstdint>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/layout/mega_moe_inference.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/scheduler/mega_moe/inference.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/ptx/math.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm {

namespace detail {
// `expert_token_count` and `dispatch_send_buffer` have strictly disjoint lifetimes
// (separated by the dispatch/epilogue sync before pulling), so they share a union
// (sgl-project/DeepGEMM #178 11f9132 / #179 6697ec1).
template <uint32_t kNumExperts_, uint32_t kSendBytes_, uint32_t kAlign_>
union DispatchSmemStorage {
    alignas(kAlign_) uint32_t expert_token_count[kNumExperts_];
    alignas(kAlign_) uint8_t dispatch_send_buffer[kSendBytes_];
    CUTLASS_DEVICE void* send_ptr() { return static_cast<void*>(dispatch_send_buffer); }
};

template <uint32_t kNumExperts_, uint32_t kAlign_>
union DispatchSmemStorage<kNumExperts_, 0u, kAlign_> {
    alignas(kAlign_) uint32_t expert_token_count[kNumExperts_];
    CUTLASS_DEVICE void* send_ptr() { return nullptr; }
};
} // namespace detail

template <
    uint32_t kNumMaxTokensPerRank,
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumExperts, uint32_t kNumSharedExperts,
    uint32_t kNumTopk,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t STORE_BLOCK_M,
    uint32_t SF_BLOCK_M, uint32_t SF_BLOCK_N,
    uint32_t kNumRingTokens,
    uint32_t kNumSFRingTokens,
    uint32_t kNumStages,
    uint32_t kNumBytesPerPull, uint32_t kNumPullTokens,
    uint32_t kNumDispatchThreads, uint32_t kNumNonEpilogueThreads,
    uint32_t kNumEpilogueThreads,
    uint32_t kNumSMs, uint32_t kNumRanks,
    float kActivationClamp,
    bool kFastMath, bool kWithRMSNorm,
    typename weight_dtype_t, typename output_dtype_t,
    uint32_t kRegPullBytes = 0,
    uint32_t kDispatchActiveSMs = 0,
    uint32_t STORE_BLOCK_M_L2 = STORE_BLOCK_M,
    // Named decode/scheduler configuration items (documented in weave_moe/mega/knobs.py):
    //   kPullLocate    WEAVE_PULL_LOCATE    0 = walk expert slots, 1 = prefix locate, 2 = auto
    //   kPullChain     WEAVE_PULL_CHAIN     0 = serialized chunk chain, 1 = all chunks in flight, 2 = auto
    //   kWeightL2Hint  WEAVE_WEIGHT_L2_HINT 0 = EVICT_NORMAL, 1 = EVICT_FIRST on decode tiles
    //   kSchedScanMode WEAVE_SCHED_SCAN_MODE 0..4 scheduler owner-scan / pool-offset caching
    uint32_t kPullLocate = 2,
    uint32_t kPullChain = 2,
    uint32_t kWeightL2Hint = 1,
    uint32_t kSchedScanMode = 4,
    //   kVHead          WEAVE_V_HEAD          helper head pull quota per non-dispatch dispatch warp
    //   kReadyGroupSize WEAVE_READY_GROUP_SIZE publish L1 readiness every N BLOCK_M tiles (0 = all)
    //   kDedupMode      WEAVE_DEDUP_MODE      per-warp remote pull deduplication
    //   kScatterOwner/Staging/ActiveSMs/Warps  WEAVE_SCATTER_* (native gears only, host-gated)
    //   kNumEpilogueStages  GEMM*_CONFIG EPI  TMEM accumulator stages the epilogue pipelines over
