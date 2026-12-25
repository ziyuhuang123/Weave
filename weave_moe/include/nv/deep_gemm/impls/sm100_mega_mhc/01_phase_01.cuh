#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <deep_gemm/common/cute_tie.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/ring_pipeline.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/layout/mega_mhc.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/scheduler/mega_mhc.cuh>
#include <deep_gemm/epilogue/sm100_mega_mhc.cuh>

namespace deep_gemm {

using namespace layout::mega_mhc;

namespace mega_mhc {

// A task is one (m-block, K-split) pair, subdivided into BLOCK_K blocks.
// UMMA_K is the per-route hidden width of one TF32 UMMA instruction.
constexpr uint32_t UMMA_K = 32 / sizeof(float);
constexpr uint32_t kNumTokenRowsPerLane = 2;

} // namespace mega_mhc

// Persistent mHC with static grid-stride roles and TMA-native layouts.
// Norm receives one arrival only after Shifted X1 stores and statistics are committed.
template <uint32_t kHidden, uint32_t kNumSplits, uint32_t kNumSMs,
          bool kIsShifted, bool kStoreBF16, bool kStoreFP8, uint32_t SF_BLOCK_M>
CUTLASS_GLOBAL void __launch_bounds__(kNumThreads, 1)
    sm100_mega_mhc_impl(const __grid_constant__ cute::TmaDescriptor tensor_map_residual,
                        const __grid_constant__ cute::TmaDescriptor tensor_map_x,
                        const __grid_constant__ cute::TmaDescriptor tensor_map_fn,
                        const __grid_constant__ cute::TmaDescriptor tensor_map_post_mix,
                        const __grid_constant__ cute::TmaDescriptor tensor_map_comb_res_mix,
                        const __grid_constant__ cute::TmaDescriptor tensor_map_shifted_prev_mix,
                        const __grid_constant__ cute::TmaDescriptor tensor_map_new_residual,
                        const __grid_constant__ cute::TmaDescriptor tensor_map_y_bf16,
                        const __grid_constant__ MixArgs mix_args,
                        const __grid_constant__ NormArgs norm_args,
                        void* gmem_scratch,
                        uint64_t* gmem_split_barriers) {
