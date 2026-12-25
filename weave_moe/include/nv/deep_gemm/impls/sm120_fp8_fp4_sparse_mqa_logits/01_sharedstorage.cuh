
#include <cuda_runtime.h>
#include <cutlass/cutlass.h>
#include <cutlass/arch/reg_reconfig.h>

#include <deep_gemm/common/sm120_utils.cuh>
#include <deep_gemm/layout/sparse_mqa_logits.cuh>
#include <deep_gemm/mma/sm120.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm::sm120_sparse_mqa_detail {

using namespace layout::sparse_mqa_logits;

template <bool kIsFP4, uint32_t SPARSE_BLOCK_KV, bool kPipeline>
struct SharedStorage {
    static constexpr uint32_t kRowBytes = kIsFP4 ? 64 : 128;
    static constexpr uint32_t kNumKVStages = kPipeline ? 2 : 1;

    alignas(1024) char q[2 * kNumHeads * kRowBytes];
    alignas(1024) char kv[kNumKVStages][64 * kRowBytes];
    uint32_t sf_q[2 * kNumHeads];
    uint32_t sf_kv[kNumKVStages][64];
    nv_bfloat16 weights[2 * kNumHeads];
    KVBlockInfo infos[kNumKVStages][64 / SPARSE_BLOCK_KV];
};

template <bool kIsFP4, uint32_t SPARSE_BLOCK_KV, bool kPipeline>
struct WarpSpecializedSharedStorage {
    using Barrier = cutlass::arch::ClusterBarrier;

    SharedStorage<kIsFP4, SPARSE_BLOCK_KV, kPipeline> tiles;
    Barrier full_q;
    Barrier empty_q;
    Barrier full_kv[2];
    Barrier empty_kv[2];
};

