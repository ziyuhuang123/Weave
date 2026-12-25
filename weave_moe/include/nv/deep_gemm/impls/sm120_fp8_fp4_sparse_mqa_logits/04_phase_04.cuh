
} // namespace deep_gemm::sm120_sparse_mqa_detail

namespace deep_gemm {

template <bool kIsFP4, bool kIsPaged, uint32_t SPARSE_BLOCK_KV, uint32_t PAGE_KV,
          uint32_t kNumSMs, bool kUseUnalignedKs, uint32_t kWorkPartitions = 1, bool kPipeline = false,
          bool kWarpSpecialized = false, bool kCacheQ = false, bool kEntryBalance = false>
CUTLASS_GLOBAL __launch_bounds__(kWarpSpecialized ? 256 : 128, kWarpSpecialized ? 4 : 1)
void sm120_fp8_fp4_sparse_mqa_logits_kernel(
    const uint8_t* q, const uint8_t* sf_q, const uint8_t* kv, const uint8_t* sf_kv,
    const nv_bfloat16* weights, const uint8_t* metadata, nv_bfloat16* logits,
    const uint64_t num_q_tokens, const uint64_t num_kv_tokens_or_pages,
    const uint64_t kv_page_stride, const uint64_t metadata_bytes,
    const uint64_t weights_stride, const uint64_t logits_stride, const uint32_t output_cols) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1200) and (__CUDA_ARCH__ < 1300)) or defined(__CLION_IDE__)
    using namespace sm120_sparse_mqa_detail;
    constexpr uint32_t kRowBytes = kIsFP4 ? 64 : 128;
    DG_STATIC_ASSERT(not kEntryBalance or kWarpSpecialized, "Entry balance requires the warp-specialized path");
    DG_STATIC_ASSERT(not kIsPaged or not kPipeline, "Paged sparse gather uses the synchronous path");
    DG_STATIC_ASSERT(not kWarpSpecialized or (not kIsPaged and kPipeline and kIsFP4 and SPARSE_BLOCK_KV == 8 and kWorkPartitions == 4),
                     "Warp-specialized sparse gather only supports nonpaged aligned MXFP4 S8 P4");
    cudaGridDependencySynchronize();
    if constexpr (kIsPaged) {
        DG_STATIC_ASSERT(PAGE_KV > 0 and PAGE_KV % SPARSE_BLOCK_KV == 0 and not kUseUnalignedKs, "Invalid paged sparse shape");
        const PagedKVAccessor<kRowBytes, SPARSE_BLOCK_KV, PAGE_KV> accessor = {kv, num_kv_tokens_or_pages, kv_page_stride};
        compute<kIsFP4, SPARSE_BLOCK_KV, kNumSMs, kUseUnalignedKs, kWorkPartitions, false>(q, sf_q, weights, metadata, logits,
            num_q_tokens, metadata_bytes, weights_stride, logits_stride, output_cols, accessor);
    } else {
        const ContiguousKVAccessor<kRowBytes> accessor = {kv, sf_kv, num_kv_tokens_or_pages};
        if constexpr (kWarpSpecialized) {
            DG_STATIC_ASSERT(kPipeline, "Warp-specialized gather requires aligned asynchronous copies");
            compute_warp_specialized<kIsFP4, SPARSE_BLOCK_KV, kNumSMs, kUseUnalignedKs, kWorkPartitions, kCacheQ, kEntryBalance>(
                q, sf_q, weights, metadata, logits, num_q_tokens, metadata_bytes, weights_stride, logits_stride, output_cols, accessor);
        } else {
            compute<kIsFP4, SPARSE_BLOCK_KV, kNumSMs, kUseUnalignedKs, kWorkPartitions, kPipeline>(q, sf_q, weights, metadata, logits,
                num_q_tokens, metadata_bytes, weights_stride, logits_stride, output_cols, accessor);
        }
    }
    cudaTriggerProgrammaticLaunchCompletion();
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only supports SM120 family");
#endif
}

} // namespace deep_gemm
