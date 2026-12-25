
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <cute/arch/copy_sm80.hpp>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>

#include <deep_gemm/common/cute_tie.cuh>
#include <deep_gemm/common/packing.cuh>
#include <deep_gemm/common/ring_pipeline.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/layout/sparse_mqa_logits.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm {

namespace sparse_mqa_detail {

using namespace layout::sparse_mqa_logits;

template <uint32_t kSwizzleMode>
CUTLASS_DEVICE uint32_t get_swizzled_kv_chunk_idx(const uint32_t logical_chunk_idx) {
    constexpr uint32_t kMask = kSwizzleMode / 16 - 1;
    return (logical_chunk_idx & ~kMask) | ((logical_chunk_idx & kMask) ^ ((logical_chunk_idx >> 3u) & kMask));
}

template <uint32_t SPARSE_BLOCK_KV, typename qk_dtype_t>
struct ContiguousSparseKVAccessor {
    static constexpr bool kSupportsContiguousTMA = true;
    static constexpr uint32_t kNumQKBytesPerToken = kHeadDim / get_smem_pack_factor<qk_dtype_t>();
    using KVBlockRef = uint32_t;

    const uint8_t* kv;
    const uint32_t* sf_kv;
    const cute::TmaDescriptor* tensor_map_kv;
    const cute::TmaDescriptor* tensor_map_sf_kv;

    CUTLASS_HOST_DEVICE ContiguousSparseKVAccessor(const uint8_t* kv, const uint32_t* sf_kv,
                                                  const cute::TmaDescriptor* tensor_map_kv,
                                                  const cute::TmaDescriptor* tensor_map_sf_kv)
        : kv(kv), sf_kv(sf_kv), tensor_map_kv(tensor_map_kv), tensor_map_sf_kv(tensor_map_sf_kv) {}

    CUTLASS_DEVICE void prefetch_tma_descriptors() const {
        cute::prefetch_tma_descriptor(tensor_map_kv);
        cute::prefetch_tma_descriptor(tensor_map_sf_kv);
    }

    template <uint32_t SPLIT_KV>
    CUTLASS_DEVICE void copy_contiguous_kv_split(cutlass::arch::ClusterTransactionBarrier& kv_barrier,
                                                 cutlass::arch::ClusterTransactionBarrier& sf_barrier,
                                                 void* smem_kv, void* smem_sf_kv,
                                                 const uint32_t kv_token_start) const {
        DG_STATIC_ASSERT(SPLIT_KV % kNumKVTokensPerTMA == 0, "KV split must contain whole TMA tiles");
        // Publish the small SF transfer first so its transpose can overlap the bulk KV transfer.
        #pragma unroll
        for (uint32_t token_offset = 0; token_offset < SPLIT_KV; token_offset += kNumKVTokensPerTMA) {
            tma::copy<kNumKVTokensPerTMA, 1, 0>(tensor_map_sf_kv, &sf_barrier,
                static_cast<uint32_t*>(smem_sf_kv) + token_offset, kv_token_start + token_offset, 0);
        }
        sf_barrier.arrive_and_expect_tx(SPLIT_KV * sizeof(uint32_t));
        #pragma unroll
        for (uint32_t token_offset = 0; token_offset < SPLIT_KV; token_offset += kNumKVTokensPerTMA) {
            tma::copy<kHeadDim, kNumKVTokensPerTMA, 0>(tensor_map_kv, &kv_barrier,
                static_cast<uint8_t*>(smem_kv) + token_offset * kNumQKBytesPerToken, 0, kv_token_start + token_offset);
        }
        kv_barrier.arrive_and_expect_tx(SPLIT_KV * kNumQKBytesPerToken);
    }

    CUTLASS_DEVICE KVBlockRef resolve_kv_block(const uint32_t physical_kv_block_idx) const {
        return physical_kv_block_idx;
    }

    CUTLASS_DEVICE const uint8_t* get_kv_block(const KVBlockRef kv_block_ref,
                                               const uint32_t src_lane_idx) const {
        const uint32_t kv_token_start = ptx::exchange(kv_block_ref, src_lane_idx);
        // Tail reads rely on PyTorch allocator padding; extra logits are ignored
        return kv + static_cast<uint64_t>(kv_token_start) * kNumQKBytesPerToken;
    }

    CUTLASS_DEVICE const uint32_t* get_sf_kv_block(const KVBlockRef kv_block_ref,
                                                   const uint32_t src_lane_idx) const {
        return sf_kv + ptx::exchange(kv_block_ref, src_lane_idx);
    }
};

template <uint32_t PAGE_KV, uint32_t SPARSE_BLOCK_KV, typename qk_dtype_t>
struct PagedSparseKVAccessor {
    static constexpr bool kSupportsContiguousTMA = false;
    static constexpr uint32_t kNumQKBytesPerToken = kHeadDim / get_smem_pack_factor<qk_dtype_t>();

    struct KVBlockRef {
        const uint8_t* kv;
        const uint32_t* sf_kv;

        CUTLASS_DEVICE KVBlockRef(const uint8_t* kv, const uint32_t* sf_kv): kv(kv), sf_kv(sf_kv) {}
    };

    const uint8_t* fused_kv_cache;
    uint32_t kv_page_stride_bytes;

    CUTLASS_HOST_DEVICE PagedSparseKVAccessor(const uint8_t* fused_kv_cache,
                                             const uint32_t kv_page_stride_bytes)
        : fused_kv_cache(fused_kv_cache), kv_page_stride_bytes(kv_page_stride_bytes) {}

    CUTLASS_DEVICE KVBlockRef resolve_kv_block(const uint32_t physical_kv_block_idx) const {
        constexpr uint32_t kNumKVBlocksPerPage = PAGE_KV / SPARSE_BLOCK_KV;
        const uint32_t physical_page_idx = physical_kv_block_idx / kNumKVBlocksPerPage;
        const uint32_t kv_block_idx_in_page = physical_kv_block_idx % kNumKVBlocksPerPage;
        const auto page = fused_kv_cache + static_cast<uint64_t>(physical_page_idx) * kv_page_stride_bytes;
        const uint32_t token_idx_in_page = kv_block_idx_in_page * SPARSE_BLOCK_KV;
        return KVBlockRef(
            page + token_idx_in_page * kNumQKBytesPerToken,
            reinterpret_cast<const uint32_t*>(page + PAGE_KV * kNumQKBytesPerToken) + token_idx_in_page
        );
    }

    CUTLASS_DEVICE const uint8_t* get_kv_block(const KVBlockRef& kv_block_ref,
                                               const uint32_t src_lane_idx) const {
        return ptx::exchange(kv_block_ref.kv, src_lane_idx);
    }

    CUTLASS_DEVICE const uint32_t* get_sf_kv_block(const KVBlockRef& kv_block_ref,
                                                   const uint32_t src_lane_idx) const {
        return ptx::exchange(kv_block_ref.sf_kv, src_lane_idx);
    }
};

} // namespace sparse_mqa_detail

template <uint32_t SPARSE_BLOCK_KV, uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t kNumTmemStages, uint32_t kNumMathWarpGroups,
          uint32_t kNumSMs, uint32_t BLOCK_Q, bool kUseUnalignedKs,
          typename qk_dtype_t, typename KVAccessor>
CUTLASS_DEVICE void sm100_sparse_mqa_logits_core_impl(const uint32_t logits_stride, nv_bfloat16* logits,
        const uint8_t* metadata, const cute::TmaDescriptor& tensor_map_q,
        const cute::TmaDescriptor& tensor_map_sf_q, const cute::TmaDescriptor& tensor_map_weights,
        const KVAccessor& kv_accessor) {
    using namespace sparse_mqa_detail;
    using namespace layout::sparse_mqa_logits;

    // MMA configs
    constexpr bool kIsFP4 = cute::is_same_v<qk_dtype_t, cutlass::float_e2m1_t>;
    constexpr uint32_t kPackFactor = get_smem_pack_factor<qk_dtype_t>();
    constexpr uint32_t UMMA_M = 128;
    constexpr uint32_t UMMA_N = BLOCK_Q * kNumHeads;
    constexpr uint32_t UMMA_K = kIsFP4 ? 64 : 32;
    constexpr uint32_t SPLIT_KV = kNumMathWarpGroups * UMMA_M;

    // Thread and register configs
    constexpr uint32_t kNumThreads = get_num_threads(kNumMathWarpGroups);
    constexpr uint32_t kNumWarpGroups = kNumThreads / 128;
    constexpr uint32_t kNumMathThreads = kNumMathWarpGroups * 128;
    constexpr uint32_t kNumKVCopyThreads = kNumMathWarpGroups * 32;
    constexpr uint32_t kNumEntryRegisters = (512 / kNumWarpGroups / 8) * 8;
    constexpr uint32_t kNumControlRegisters = 64;
    constexpr uint32_t kNumKVCopyRegisters = 64;
    constexpr uint32_t kNumMathRegisters = cute::min(120u, ((kNumEntryRegisters * kNumWarpGroups - kNumControlRegisters -
        kNumKVCopyRegisters * (kNumKVCopyThreads / 128)) / kNumMathWarpGroups / 8) * 8);

    // Memory configs
    using smem_t = SharedStorage<BLOCK_Q, SPARSE_BLOCK_KV, SPLIT_KV,
                                 kNumQStages, kNumKVStages, kNumTmemStages, qk_dtype_t>;
    constexpr uint32_t kNumKVBlocksPerSplit = smem_t::kNumKVBlocksPerSplit;
    constexpr uint32_t kNumSFQ = smem_t::kNumSFQ;
    constexpr uint32_t kNumSFQCols = kNumSFQ / 32;
    constexpr uint32_t kNumSFKVColsPerStage = SPLIT_KV / 32;
    constexpr uint32_t kTmemStartColOfSFQ = UMMA_N * kNumTmemStages;
    constexpr uint32_t kTmemStartColOfSFKV = kTmemStartColOfSFQ + kNumQStages * kNumSFQCols;
    constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kTmemStartColOfSFKV + kNumKVStages * kNumSFKVColsPerStage>();

    // Template checks
    DG_STATIC_ASSERT(BLOCK_Q == 2 and UMMA_N == 64, "Sparse MQA requires BLOCK_Q=2");
    DG_STATIC_ASSERT(kNumMathWarpGroups == 4 or kNumMathWarpGroups == 5,
                     "Invalid number of math warpgroups");
    DG_STATIC_ASSERT(kNumTmemStages >= kNumMathWarpGroups, "Invalid TMEM stage count");
    DG_STATIC_ASSERT(kNumTmemCols <= 512 and kNumThreads <= 1024, "Sparse MQA resource overflow");
    DG_STATIC_ASSERT(kNumMathRegisters * kNumMathWarpGroups + kNumControlRegisters +
                     kNumKVCopyRegisters * (kNumKVCopyThreads / 128) <= kNumEntryRegisters * kNumWarpGroups,
                     "Register reconfiguration exceeds the CTA entry pool");

    // Thread indices
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx = ptx::get_lane_idx();
    const uint32_t warpgroup_idx = warp_idx / 4;
    constexpr uint32_t kQAndMetadataWarpIdx = kNumMathWarpGroups * 4;
    constexpr uint32_t kSFTransposeWarpIdx = kQAndMetadataWarpIdx + 1;

    // Shared memory
    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    auto& smem = *reinterpret_cast<smem_t*>(smem_buffer);
    const auto kv_splits = reinterpret_cast<const KVSplit<kNumKVBlocksPerSplit>*>(
        metadata + sizeof(MetadataHeader));

    // Initialization
    if (warp_idx == kQAndMetadataWarpIdx and cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tensor_map_q);
        cute::prefetch_tma_descriptor(&tensor_map_sf_q);
        cute::prefetch_tma_descriptor(&tensor_map_weights);
        if constexpr (KVAccessor::kSupportsContiguousTMA)
            kv_accessor.prefetch_tma_descriptors();
        #pragma unroll
        for (uint32_t stage_idx = 0; stage_idx < kNumQStages; ++ stage_idx) {
            smem.full_q_barriers[stage_idx].init(1);
            smem.full_sf_q_barriers[stage_idx].init(1);
            // Released by the producer warp, UMMA warp, and math warpgroups
            smem.empty_q_barriers[stage_idx].init(kNumMathThreads + 64);
        }
        #pragma unroll
        for (uint32_t stage_idx = 0; stage_idx < kNumKVStages; ++ stage_idx) {
            smem.full_metadata_barriers[stage_idx].init(32);
            smem.full_sf_copy_barriers[stage_idx].init(kNumKVCopyThreads);
            // The SF transpose warp contributes the final arrival after its UTCCP completes.
            smem.full_kv_barriers[stage_idx].init(kNumKVCopyThreads + 1);
            smem.empty_kv_barriers[stage_idx].init(kNumMathThreads + 1);
        }
        #pragma unroll
        for (uint32_t stage_idx = 0; stage_idx < kNumTmemStages; ++ stage_idx) {
            smem.full_tmem_barriers[stage_idx].init(1);
            smem.empty_tmem_barriers[stage_idx].init(128);
        }
        cutlass::arch::fence_barrier_init();
    }
    if (warp_idx == kSFTransposeWarpIdx)
        cute::TMEM::Allocator1Sm().allocate(kNumTmemCols, &smem.tmem_ptr_in_smem);

    // Zero padded Q scales for UTCCP
    constexpr uint32_t kNumSFQValues = BLOCK_Q * kNumHeads;
    constexpr uint32_t kNumSFQPaddingValues = kNumSFQ - kNumSFQValues;
    for (uint32_t padding_idx = threadIdx.x; padding_idx < kNumQStages * kNumSFQPaddingValues;
         padding_idx += kNumThreads) {
        const uint32_t q_stage_idx = padding_idx / kNumSFQPaddingValues;
        const uint32_t stage_padding_idx = padding_idx % kNumSFQPaddingValues;
        smem.sf_q[q_stage_idx][kNumSFQValues + stage_padding_idx] = 0;
    }
    __syncthreads();

    DG_DEVICE_ASSERT(blockDim.x == kNumThreads and gridDim.x == kNumSMs);
    DG_TRAP_ONLY_DEVICE_ASSERT(ptx::ld_shared(&smem.tmem_ptr_in_smem) == 0);
    cudaGridDependencySynchronize();

    constexpr uint32_t kUMMAWarpIdx = kQAndMetadataWarpIdx + 2;
    constexpr uint32_t kFirstKVCopyWarpIdx = kNumThreads / 32 - kNumMathWarpGroups;
    if (warp_idx == kQAndMetadataWarpIdx) {
        cutlass::arch::warpgroup_reg_dealloc<kNumControlRegisters>();
        RingPipeline<kNumQStages> q_pipeline;
        RingPipeline<kNumKVStages> kv_pipeline;

        const auto header = reinterpret_cast<const MetadataHeader*>(metadata);
        DG_DEVICE_ASSERT(header->use_unaligned_ks == kUseUnalignedKs);
        const uint32_t num_waves = header->num_waves;
        const auto schedule_entries = reinterpret_cast<const ScheduleEntry*>(
            kv_splits + header->num_kv_splits);
        for (uint32_t wave_idx = 0; wave_idx < num_waves; ++ wave_idx) {
            const auto entry = schedule_entries[wave_idx * kNumSMs + blockIdx.x];
            if (entry.kv_split_begin == entry.kv_split_end)
                continue;

            CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
            smem.empty_q_barriers[q_stage_idx].wait(q_phase ^ 1u);
            if (cute::elect_one_sync()) {
                smem.q_blocks[q_stage_idx] = QBlock(
                    entry.q_token_base, entry.num_q_tokens, entry.kv_split_end - entry.kv_split_begin);
                tma::copy<kHeadDim, BLOCK_Q * kNumHeads, 0>(&tensor_map_q, &smem.full_q_barriers[q_stage_idx],
                                                            smem.q[q_stage_idx][0], 0, entry.q_token_base * kNumHeads);
                tma::copy<BLOCK_Q * kNumHeads, 1, 0>(&tensor_map_sf_q, &smem.full_q_barriers[q_stage_idx],
                                                     smem.sf_q[q_stage_idx], 0, entry.q_token_base);
                tma::copy<kNumHeads, BLOCK_Q, 0>(&tensor_map_weights, &smem.full_q_barriers[q_stage_idx],
                                                 smem.weights[q_stage_idx], 0, entry.q_token_base);
                smem.full_q_barriers[q_stage_idx].arrive_and_expect_tx(
                    BLOCK_Q * kNumHeads * (kHeadDim / kPackFactor + sizeof(uint32_t) + sizeof(nv_bfloat16)));
            }

            for (uint32_t kv_split_idx = entry.kv_split_begin; kv_split_idx < entry.kv_split_end; ++ kv_split_idx) {
                CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
                smem.empty_kv_barriers[kv_stage_idx].wait(kv_phase ^ 1u);
                if (cute::elect_one_sync())
                    ptx::cp_async_cg<256>(reinterpret_cast<const uint4*>(&kv_splits[kv_split_idx].header),
                                          reinterpret_cast<uint4*>(&smem.kv_split_headers[kv_stage_idx]));
                #pragma unroll
                for (uint32_t chunk_idx = lane_idx; chunk_idx < kNumKVBlocksPerSplit / 2; chunk_idx += 32) {
                    ptx::cp_async_cg<256>(reinterpret_cast<const uint4*>(kv_splits[kv_split_idx].kv_block_infos) + chunk_idx,
                                          reinterpret_cast<uint4*>(smem.kv_block_infos[kv_stage_idx]) + chunk_idx);
                }
                cutlass::arch::cpasync_barrier_arrive_noinc(reinterpret_cast<uint64_t*>(&smem.full_metadata_barriers[kv_stage_idx]));
            }
            smem.empty_q_barriers[q_stage_idx].arrive();
        }

