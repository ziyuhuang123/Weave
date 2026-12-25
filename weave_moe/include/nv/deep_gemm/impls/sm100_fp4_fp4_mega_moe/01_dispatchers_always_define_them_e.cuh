
// Verified architectural knobs consumed by this translation unit.  Host
// dispatchers always define them explicitly; the defaults keep direct header
// users on the historical behavior.
#ifndef WEAVE_DISPATCH_WARPS
#define WEAVE_DISPATCH_WARPS 0
#endif
#ifndef WEAVE_SM0_STREAM_SCHED
#define WEAVE_SM0_STREAM_SCHED 0
#endif
#ifndef WEAVE_RUNTIME_POLICY
#define WEAVE_RUNTIME_POLICY 0
#endif
#ifndef WEAVE_RING_BLOCKS
#define WEAVE_RING_BLOCKS 0
#endif
#ifndef WEAVE_DISPATCH_ACTIVE_SMS
#define WEAVE_DISPATCH_ACTIVE_SMS 0
#endif
#ifndef WEAVE_BLOCK_M_L1
#define WEAVE_BLOCK_M_L1 0
#endif
#ifndef WEAVE_BLOCK_M_L2
#define WEAVE_BLOCK_M_L2 0
#endif
#ifndef WEAVE_STORE_BLOCK_M_L1
#define WEAVE_STORE_BLOCK_M_L1 0
#endif
// Issue the per-token routing-weight peer read together with the data TMA instead of
// after the SF pass, so its NVLink round trip overlaps the data/SF round trip.
// Default ON (verified bit-identical + faster on every measured cell); set 0 to disable.
#ifndef WEAVE_PULL_EARLY_WEIGHT
#define WEAVE_PULL_EARLY_WEIGHT 1
#endif

#include <cstdint>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/layout/nvfp4_mega_moe.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/scheduler/nvfp4_mega_moe.cuh>
#include <deep_gemm/scheduler/weave_policy_runtime.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm::nvfp4 {

#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)

template <typename T>
struct ReduceMax {
    CUTLASS_DEVICE T operator()(T a, T b) const { return a > b ? a : b; }
};

// Pack 2 FP32 values into one byte of 2 E2M1 values ({`hi`, `lo`} nibbles)
CUTLASS_DEVICE uint32_t cvt_into_e2m1x2(const float& hi, const float& lo) {
    uint32_t packed;
    asm volatile(
        "{\n"
        ".reg .b8 byte0;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %1, %2;\n"
        "mov.b32 %0, {byte0, byte0, byte0, byte0};\n"
        "}" : "=r"(packed) : "f"(hi), "f"(lo));
    return packed & 0xffu;
}

// NVFP4 SF: cast per-16-element amax into E4M3 block scales, for 2 tokens.
//
// The stored block SF is normalized by a per-tensor global scale so that it lands in
// E4M3's well-represented range: `sf = e4m3(amax / 6 * inv_global)`, where
// `inv_global = 1 / a2_scale` and `a2_scale` (the calibrated down-proj `input_scale`,
// modelopt convention) is later folded back into the L2 GEMM alpha. With `inv_global == 1`
// this degrades to the plain `sf = e4m3(amax / 6)` recipe.
//
// This matters because for small activations `amax / 6` falls into E4M3 subnormals (below
// 2^-6) or clamps at `kMinSF`, losing scale precision; `inv_global` (large for small
// tensors) lifts it back into the normal range, so the block scale is near-lossless.
// NOTES: the input is clamped so that the SF never rounds to zero (keeping `sf_inv` finite)
template <bool kFastMath>
CUTLASS_DEVICE void get_nvfp4_e4m3_sf_and_sf_inv(const float2& amax, const float& inv_global,
                                                 float2& sf_inv, uint32_t& sf_bytes) {
    // 2^-9 is the smallest E4M3 subnormal
    constexpr float kMinSF = 0.001953125f;
    constexpr float kE2M1MaxInv = 1.0f / 6.0f;
    const auto sf_fp8x2 = __nv_fp8x2_e4m3(make_float2(
        fmaxf(amax.x * kE2M1MaxInv * inv_global, kMinSF),
        fmaxf(amax.y * kE2M1MaxInv * inv_global, kMinSF)));
    sf_bytes = *reinterpret_cast<const uint16_t*>(&sf_fp8x2);
    const auto sf = static_cast<float2>(sf_fp8x2);
    // Element quant factor = 1 / (sf * a2_scale) = inv_global / sf
    if constexpr (kFastMath) {
        sf_inv = {inv_global * math::fast_rcp(sf.x), inv_global * math::fast_rcp(sf.y)};
    } else {
        sf_inv = {inv_global / sf.x, inv_global / sf.y};
    }
}

#endif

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
    uint32_t kNumBytesPerPull,
    uint32_t kNumDispatchThreads, uint32_t kNumNonEpilogueThreads,
    uint32_t kNumEpilogueThreads,
    uint32_t kNumSMs, uint32_t kNumRanks,
    float kActivationClamp,
    bool kFastMath,
    bool kHasShared = (kNumSharedExperts > 0),
    uint32_t L1_SHAPE_N = kIntermediateHidden * 2,
    uint32_t L1_SHAPE_K = kHidden,
    uint32_t L2_SHAPE_N = kHidden,
    uint32_t L2_SHAPE_K = kIntermediateHidden,
    uint32_t SHARED_L2_SHAPE_K = L2_SHAPE_K * kNumSharedExperts,
    uint32_t kNumDispatchWarps = kNumDispatchThreads / 32,
    uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32,
    uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32,
    uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4,
    uint32_t kNumThreads = kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads,
    uint32_t kNumTokensPerWarp = 32 / kNumTopk,
    uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks,
    uint32_t kNumRingBlocks = kNumRingTokens / BLOCK_M,
    typename task_info_t = sched::nvfp4::TaskInfo<kHasShared>
>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void
sm100_fp4_fp4_mega_moe_impl(void* y,
                            int* cumulative_local_expert_recv_stats,
                            const uint32_t num_tokens,
                            const float routed_scaling_factor,
                            // Optional per-local-expert scales: L1 has separate gate/up factors
                            // (e.g. modelopt's per-projection `weight_scale_2`)
                            const float2* l1_alphas, const float* l2_alphas,
                            // Optional per-local-expert down-proj input scale (modelopt's
                            // `input_scale`): normalizes the in-kernel intermediate NVFP4
                            // requant and is folded into the L2 alpha (`nullptr` => 1.0)
                            const float* a2_scales,
                            const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights_sf,
                            // BF16 shared expert descriptors (SF-free; fall back to routed maps when unused)
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_acts,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_weights,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_output,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_acts,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_weights) {
