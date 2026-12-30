// Compile-only instantiation of the v2_inference fp8xfp4 MegaMoE kernel body.
// Template argument order mirrors the JIT string in csrc/nv/apis/sm100_mega_moe/plan_build.hpp
// (build_v2_plan). Defaults mirror get_config_v2 for Qwen3.8 EP2 decode bs=1:
// E=512 K=10 H=8192 I=2048, BLOCK_M=16, STORE_BM=8, BLOCK_K=128, 4 dispatch warps.
// Override any knob with -D, e.g. -DT_PULL_CHAIN=1 -DT_SCHED_SCAN=0 -DT_BM=240.
// Build (no GPU needed; -cubin matches JIT's device-only compilation):
//   nvcc -std=c++20 --gpu-architecture=sm_103a -O3 --expt-relaxed-constexpr \
//     --expt-extended-lambda --ptxas-options=--verbose,--warn-on-local-memory-usage -cubin \
//     -I weave_moe/include/nv -I third-party/cutlass/include \
//     tests/fixtures/compile_sm100_fp8_fp4_v2_instantiate.cu -o /tmp/v2inst.cubin
// Run the EP4 compile matrix on a host with CUDA and the pinned CUTLASS checkout:
//   WEAVE_RUN_NVCC_TESTS=1 python -m pytest tests/test_astra_r4_regressions.py -k blackwell_cubin
#ifndef T_MAX_TOKENS
#define T_MAX_TOKENS 16
#endif
#ifndef T_HIDDEN
#define T_HIDDEN 8192
#endif
#ifndef T_INTER
#define T_INTER 2048
#endif
#ifndef T_NUM_EXPERTS
#define T_NUM_EXPERTS 512
#endif
#ifndef T_NUM_SHARED
#define T_NUM_SHARED 0
#endif
#ifndef T_NUM_TOPK
#define T_NUM_TOPK 10
#endif
#ifndef T_BM
#define T_BM 16
#endif
#ifndef T_BN
#define T_BN 128
#endif
#ifndef T_BK
#define T_BK 128
#endif
#ifndef T_STORE_M
#define T_STORE_M 8
#endif
#ifndef T_STORE_M_L2
#define T_STORE_M_L2 T_STORE_M
#endif
#ifndef T_SF_M
#define T_SF_M ((T_BM + 127) / 128 * 128)
#endif
#ifndef T_SF_N
#define T_SF_N 128
#endif
#ifndef T_RING
#define T_RING 3840
#endif
#ifndef T_SF_RING
#define T_SF_RING ((T_RING / T_BM) * ((T_BM + 127) / 128 * 128))
#endif
#ifndef T_STAGES
#define T_STAGES 8
#endif
#ifndef T_PULL_BYTES
#define T_PULL_BYTES 4096
#endif
#ifndef T_PULL_TOKENS
#define T_PULL_TOKENS 1
#endif
#ifndef T_DISPATCH_THREADS
#define T_DISPATCH_THREADS 128
#endif
#ifndef T_NON_EPI_THREADS
#define T_NON_EPI_THREADS 128
#endif
#ifndef T_EPI_THREADS
#define T_EPI_THREADS 256
#endif
#ifndef T_NUM_SMS
#define T_NUM_SMS 148
#endif
#ifndef T_NUM_RANKS
#define T_NUM_RANKS 2
#endif
#ifndef T_REG_PULL
#define T_REG_PULL 0
#endif
#ifndef T_DISPATCH_SMS
#define T_DISPATCH_SMS 0
#endif
#ifndef T_PULL_LOCATE
#define T_PULL_LOCATE 2
#endif
#ifndef T_PULL_CHAIN
#define T_PULL_CHAIN 0
#endif
#ifndef T_WEIGHT_L2
#define T_WEIGHT_L2 1
#endif
#ifndef T_SCHED_SCAN
#define T_SCHED_SCAN 4
#endif
#ifndef T_V_HEAD
#define T_V_HEAD 0
#endif
#ifndef T_READY_GROUP
#define T_READY_GROUP 1
#endif
#ifndef T_DEDUP
#define T_DEDUP 0
#endif
#ifndef T_SCATTER_OWNER
#define T_SCATTER_OWNER 0
#endif
#ifndef T_SCATTER_STAGING
#define T_SCATTER_STAGING 1
#endif
#ifndef T_SCATTER_SMS
#define T_SCATTER_SMS 0
#endif
#ifndef T_SCATTER_WARPS
#define T_SCATTER_WARPS 0
#endif
#ifndef T_EPI_STAGES
#define T_EPI_STAGES 2
#endif
#ifndef T_SPIN_BACKOFF
#define T_SPIN_BACKOFF 0
#endif

#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_mega_moe_inference_impl<
        T_MAX_TOKENS,
        T_HIDDEN, T_INTER,
        T_NUM_EXPERTS, T_NUM_SHARED,
        T_NUM_TOPK,
        T_BM, T_BN, T_BK,
        T_STORE_M,
        T_SF_M, T_SF_N,
        T_RING,
        T_SF_RING,
        T_STAGES,
        T_PULL_BYTES, T_PULL_TOKENS,
        T_DISPATCH_THREADS, T_NON_EPI_THREADS, T_EPI_THREADS,
        T_NUM_SMS, T_NUM_RANKS,
        10.0f,
        true, false,
        cutlass::detail::float_e2m1_unpacksmem_t,
        nv_bfloat16,
        T_REG_PULL,
        T_DISPATCH_SMS,
        T_STORE_M_L2,
        T_PULL_LOCATE,
        T_PULL_CHAIN,
        T_WEIGHT_L2,
        T_SCHED_SCAN,
        T_V_HEAD,
        T_READY_GROUP,
        T_DEDUP,
        T_SCATTER_OWNER,
        T_SCATTER_STAGING,
        T_SCATTER_SMS,
        T_SCATTER_WARPS,
        T_EPI_STAGES,
        T_SPIN_BACKOFF
    >);
    (void) ptr;
}
