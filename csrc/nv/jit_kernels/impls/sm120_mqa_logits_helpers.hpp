#pragma once

#include "sm120_runtime.hpp"
#include "../heuristics/sm120.hpp"
#include "runtime_utils.hpp"

namespace deep_gemm {

class SM120FP8MQALogitsRuntime final: public SM120LaunchRuntime<SM120FP8MQALogitsRuntime> {
public:
    struct Args {
        int kv_splits;
        int seq_len;
        int seq_len_kv;
        int max_seqlen_k;
        int stride_logits;
        int num_heads, head_dim;
        bool is_compressed_logits;
        int num_q_stages, num_kv_stages;
        int block_q, block_kv;
        int* cu_seq_len_k_start;
        int* cu_seq_len_k_end;
        void* logits;
        CUtensorMap tensor_map_q;
        CUtensorMap tensor_map_kv;
        CUtensorMap tensor_map_kv_scales;
        CUtensorMap tensor_map_weights;
        at::ScalarType logits_dtype;
        int num_tma_threads, num_math_threads;
        SM120LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        DG_HOST_ASSERT(128 % args.num_heads == 0);
        return std::format(R"(
#include <deep_gemm/impls/sm120_fp8_mqa_logits.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm120_fp8_mqa_logits<
        {}, {}, {},
        {}, {}, {}, {},
        {}, {}, {}, {}
    >);
}};
)", args.num_heads, args.head_dim, args.is_compressed_logits,
    args.block_q, args.block_kv, args.num_q_stages, args.num_kv_stages,
    args.launch_args.blocks,
    args.num_tma_threads, args.num_math_threads, to_string(args.logits_dtype));
    }

    template <typename Kernel>
    static void launch_impl(const Kernel& kernel, const Args& args) {
        jit->launch(kernel, {
            .num_smem_bytes = args.launch_args.smem,
            .grid_dim = dim3(args.launch_args.blocks, args.kv_splits, 1),
            .block_dim = dim3(args.launch_args.threads, 1, 1),
        },
            static_cast<uint32_t>(args.seq_len), static_cast<uint32_t>(args.seq_len_kv),
            static_cast<uint32_t>(args.max_seqlen_k), static_cast<uint32_t>(args.stride_logits),
            args.cu_seq_len_k_start, args.cu_seq_len_k_end, args.logits,
            args.tensor_map_q, args.tensor_map_kv,
            args.tensor_map_kv_scales, args.tensor_map_weights);
    }
};

static void sm120_fp8_mqa_logits(const torch::Tensor& q,
                                 const torch::Tensor& kv,
                                 const torch::Tensor& kv_scales,
                                 const torch::Tensor& weights,
                                 const torch::Tensor& cu_seq_len_k_start,
                                 const torch::Tensor& cu_seq_len_k_end,
                                 const torch::Tensor& logits,
                                 const at::ScalarType& logits_dtype,
                                 const int& seq_len, const int& seq_len_kv,
                                 const int& max_seqlen_k, const int& stride_logits,
                                 const int& num_heads, const int& head_dim,
                                 const int& block_q, const int& block_kv) {
    constexpr int num_tma_threads = 128;
    constexpr int num_q_stages = 2, num_kv_stages = 3;
    constexpr int num_math_threads = 256;
    const int num_sms = deep_gemm::runtime->get_num_sms();
    const bool is_compressed_logits = max_seqlen_k > 0;

    // Split the KV range only when Q blocks underfill SM120. The split blocks
    // write disjoint output columns, so no reduction or atomic is needed.
    int kv_splits = 1;
    const int num_q_blocks = ceil_div(seq_len, block_q);
    const int max_kv_blocks = ceil_div(seq_len_kv, block_kv);
    if (num_q_blocks < num_sms and max_kv_blocks > 1) {
        const int max_splits = std::max(
            1, std::min(num_sms / std::max(1, num_q_blocks) + 1, max_kv_blocks / 4));
        double best_cost = 1e30;
        for (int s = 1; s <= max_splits; ++s) {
            const int waves = ceil_div(num_q_blocks * s, num_sms);
            const double cost = static_cast<double>(waves) / s;
            if (cost < best_cost - 1e-9) {
                best_cost = cost;
                kv_splits = s;
            }
        }
    }

    DG_HOST_ASSERT(jit->device.get_arch_major() == 12);
    DG_HOST_ASSERT(head_dim == 32 or head_dim == 64 or head_dim == 128);
    const auto tensor_map_q = make_tma_2d_desc(
        q, head_dim, seq_len * num_heads,
        head_dim, block_q * num_heads, head_dim, head_dim);
    const auto tensor_map_kv = make_tma_2d_desc(
        kv, head_dim, seq_len_kv, head_dim, block_kv, head_dim, head_dim);
    const auto tensor_map_kv_scales = make_tma_2d_desc(
        kv_scales,
        get_tma_aligned_size(seq_len_kv, static_cast<int>(kv_scales.element_size())),
        1, block_kv, 1, 0, 0);
    const auto tensor_map_weights = make_tma_2d_desc(
        weights, num_heads, seq_len, num_heads, block_q,
        static_cast<int>(weights.stride(0)), 0);

    int smem_size = 0;
    const int smem_q_size_per_stage =
        block_q * num_heads * head_dim * static_cast<int>(q.element_size());
    const int smem_weight_size_per_stage =
        block_q * num_heads * static_cast<int>(weights.element_size());
    const int smem_kv_size_per_stage =
        block_kv * head_dim * static_cast<int>(kv.element_size());
    const int kv_scale_size_per_stage =
        block_kv * static_cast<int>(kv_scales.element_size());
    smem_size += num_q_stages * smem_q_size_per_stage;
    smem_size += num_kv_stages * smem_kv_size_per_stage;
    smem_size += num_q_stages * smem_weight_size_per_stage;
    smem_size += num_kv_stages * kv_scale_size_per_stage;
    smem_size += (num_q_stages * 2 + num_kv_stages * 2) * 8;
    smem_size += 4;
    DG_HOST_ASSERT(smem_size <= SM120ArchSpec::smem_capacity);

    const SM120FP8MQALogitsRuntime::Args args = {
        .kv_splits = kv_splits,
        .seq_len = seq_len, .seq_len_kv = seq_len_kv,
        .max_seqlen_k = max_seqlen_k, .stride_logits = stride_logits,
        .num_heads = num_heads, .head_dim = head_dim,
        .is_compressed_logits = is_compressed_logits,
        .num_q_stages = num_q_stages, .num_kv_stages = num_kv_stages,
        .block_q = block_q, .block_kv = block_kv,
        .cu_seq_len_k_start = cu_seq_len_k_start.data_ptr<int>(),
        .cu_seq_len_k_end = cu_seq_len_k_end.data_ptr<int>(),
        .logits = logits.data_ptr(),
        .tensor_map_q = tensor_map_q, .tensor_map_kv = tensor_map_kv,
        .tensor_map_kv_scales = tensor_map_kv_scales,
        .tensor_map_weights = tensor_map_weights,
        .logits_dtype = logits_dtype,
        .num_tma_threads = num_tma_threads,
        .num_math_threads = num_math_threads,
        .launch_args = SM120LaunchArgs(num_sms,
                                  num_tma_threads + num_math_threads, smem_size, 1)
    };
    const auto code = SM120FP8MQALogitsRuntime::generate(args);
    const auto runtime = jit->compile("sm120_fp8_mqa_logits", code);
    SM120FP8MQALogitsRuntime::launch(runtime, args);
}

class SM120FP4MQALogitsRuntime final: public SM120LaunchRuntime<SM120FP4MQALogitsRuntime> {
public:
    struct Args {
        int seq_len, seq_len_kv, max_seqlen_k, stride_logits;
        int num_heads, head_dim;
        bool is_compressed_logits;
        int num_q_stages, num_kv_stages;
        int block_q, block_kv;
        int* cu_seq_len_k_start;
        int* cu_seq_len_k_end;
        void* logits;
        CUtensorMap tensor_map_q;
        CUtensorMap tensor_map_sf_q;
        CUtensorMap tensor_map_kv;
        CUtensorMap tensor_map_sf_kv;
        CUtensorMap tensor_map_weights;
        at::ScalarType logits_dtype;
        int num_tma_threads, num_math_threads;
        SM120LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        DG_HOST_ASSERT(128 % args.num_heads == 0);
        return std::format(R"(
#include <deep_gemm/impls/sm120_fp4_mqa_logits.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm120_fp4_mqa_logits<
        {}, {}, {},
        {}, {}, {}, {},
        {}, {}, {}, {}
    >);
}};
)", args.num_heads, args.head_dim, args.is_compressed_logits,
    args.block_q, args.block_kv, args.num_q_stages, args.num_kv_stages,
    args.launch_args.blocks,
    args.num_tma_threads, args.num_math_threads, to_string(args.logits_dtype));
    }

    template <typename Kernel>
    static void launch_impl(const Kernel& kernel, const Args& args) {
        sm120_launch_kernel(kernel, args.launch_args,
            static_cast<uint32_t>(args.seq_len), static_cast<uint32_t>(args.seq_len_kv),
            static_cast<uint32_t>(args.max_seqlen_k), static_cast<uint32_t>(args.stride_logits),
            args.cu_seq_len_k_start, args.cu_seq_len_k_end, args.logits,
            args.tensor_map_q, args.tensor_map_sf_q,
            args.tensor_map_kv, args.tensor_map_sf_kv, args.tensor_map_weights);
    }
};

static void sm120_fp4_mqa_logits(const torch::Tensor& q,
                                 const torch::Tensor& sf_q,
                                 const torch::Tensor& kv,
                                 const torch::Tensor& sf_kv,
                                 const torch::Tensor& weights,
                                 const torch::Tensor& cu_seq_len_k_start,
                                 const torch::Tensor& cu_seq_len_k_end,
                                 const torch::Tensor& logits,
                                 const at::ScalarType& logits_dtype,
                                 const int& seq_len, const int& seq_len_kv,
                                 const int& max_seqlen_k, const int& stride_logits,
                                 const int& num_heads, const int& head_dim,
                                 const int& block_q, const int& block_kv) {
    constexpr int num_tma_threads = 128;
    constexpr int num_math_threads = 256;
    constexpr int num_q_stages = 2, num_kv_stages = 5;
    const bool is_compressed_logits = max_seqlen_k > 0;

    DG_HOST_ASSERT(jit->device.get_arch_major() == 12);
    DG_HOST_ASSERT(head_dim == 128);
    const auto tensor_map_q = make_tma_2d_desc(
        q, head_dim, seq_len * num_heads,
        head_dim, block_q * num_heads, static_cast<int>(q.stride(1)),
        head_dim / 2, 0, false, false);
    const auto tensor_map_sf_q = make_tma_2d_desc(
        sf_q, num_heads, seq_len, num_heads, block_q,
        static_cast<int>(sf_q.stride(0)), 0);
    const auto tensor_map_weights = make_tma_2d_desc(
        weights, num_heads, seq_len, num_heads, block_q,
        static_cast<int>(weights.stride(0)), 0);
    const auto tensor_map_kv = make_tma_2d_desc(
        kv, head_dim, seq_len_kv, head_dim, block_kv,
        static_cast<int>(kv.stride(0)), head_dim / 2, 0, false, false);
    const auto tensor_map_sf_kv = make_tma_2d_desc(
        sf_kv,
        get_tma_aligned_size(seq_len_kv, static_cast<int>(sf_kv.element_size())),
        1, block_kv, 1, 0, 0);

    const int smem_q_size_per_stage = block_q * num_heads * head_dim / 2;
    const int smem_sf_q_size_per_stage = block_q * num_heads * sizeof(int);
    const int smem_kv_size_per_stage = block_kv * head_dim / 2;
    const int smem_sf_kv_size_per_stage = block_kv * sizeof(int);
    const int smem_weight_size_per_stage = block_q * num_heads * sizeof(float);
    const int smem_barriers = (num_q_stages + num_kv_stages) * 2 * 8;
    const int smem_size =
        num_q_stages * (smem_q_size_per_stage + smem_sf_q_size_per_stage +
                        smem_weight_size_per_stage) +
        num_kv_stages * (smem_kv_size_per_stage + smem_sf_kv_size_per_stage) +
        smem_barriers;
    DG_HOST_ASSERT(smem_size <= SM120ArchSpec::smem_capacity);

    const SM120FP4MQALogitsRuntime::Args args = {
        .seq_len = seq_len, .seq_len_kv = seq_len_kv,
        .max_seqlen_k = max_seqlen_k, .stride_logits = stride_logits,
        .num_heads = num_heads, .head_dim = head_dim,
        .is_compressed_logits = is_compressed_logits,
        .num_q_stages = num_q_stages, .num_kv_stages = num_kv_stages,
        .block_q = block_q, .block_kv = block_kv,
        .cu_seq_len_k_start = cu_seq_len_k_start.data_ptr<int>(),
        .cu_seq_len_k_end = cu_seq_len_k_end.data_ptr<int>(),
        .logits = logits.data_ptr(),
        .tensor_map_q = tensor_map_q, .tensor_map_sf_q = tensor_map_sf_q,
        .tensor_map_kv = tensor_map_kv, .tensor_map_sf_kv = tensor_map_sf_kv,
        .tensor_map_weights = tensor_map_weights,
        .logits_dtype = logits_dtype,
        .num_tma_threads = num_tma_threads,
        .num_math_threads = num_math_threads,
        .launch_args = SM120LaunchArgs(deep_gemm::runtime->get_num_sms(),
                                  num_tma_threads + num_math_threads, smem_size, 1)
    };
    const auto code = SM120FP4MQALogitsRuntime::generate(args);
    const auto runtime = jit->compile("sm120_fp4_mqa_logits", code);
    SM120FP4MQALogitsRuntime::launch(runtime, args);
}

static void sm120_mqa_logits(const torch::Tensor& q,
                             const std::optional<torch::Tensor>& sf_q,
                             const torch::Tensor& kv, const torch::Tensor& sf_kv,
                             const torch::Tensor& weights,
                             const torch::Tensor& cu_seq_len_k_start,
                             const torch::Tensor& cu_seq_len_k_end,
                             const torch::Tensor& logits,
                             const at::ScalarType& logits_dtype,
                             const int& num_q_tokens, const int& num_kv_tokens,
                             const int& max_seqlen_k, const int& stride_logits,
                             const int& num_heads, const int& head_dim,
                             const int& block_q, const int& split_kv,
                             const bool& is_mx_sf,
                             const at::ScalarType& qk_dtype) {
    if (qk_dtype == kPackedFP4) {
        DG_HOST_ASSERT(is_mx_sf and sf_q.has_value());
        sm120_fp4_mqa_logits(
            q, sf_q.value(), kv, sf_kv, weights,
            cu_seq_len_k_start, cu_seq_len_k_end, logits, logits_dtype,
            num_q_tokens, num_kv_tokens, max_seqlen_k, stride_logits,
            num_heads, head_dim, block_q, split_kv);
    } else {
        DG_HOST_ASSERT(qk_dtype == torch::kFloat8_e4m3fn and not is_mx_sf);
        sm120_fp8_mqa_logits(
            q, kv, sf_kv, weights,
            cu_seq_len_k_start, cu_seq_len_k_end, logits, logits_dtype,
            num_q_tokens, num_kv_tokens, max_seqlen_k, stride_logits,
            num_heads, head_dim, block_q, split_kv);
    }
}

static void sm120_clean_mqa_logits(const torch::Tensor& logits,
                                    const torch::Tensor& cu_seq_len_k_start,
                                    const torch::Tensor& cu_seq_len_k_end,
                                    const int seq_len, const int seq_len_kv,
                                    const uint64_t stride_logits) {
    const auto kernel = jit->compile("smxx_clean_logits", std::format(R"(
#include <deep_gemm/impls/smxx_clean_logits.cuh>

using namespace deep_gemm;
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&smxx_clean_logits<1, 8192, 8, {}>);
}};
)", to_string(logits.scalar_type())));
    sm120_launch_kernel(kernel, SM120LaunchArgs(runtime->get_num_sms(), 256, 8192 * sizeof(float), 1),
        static_cast<uint32_t>(seq_len), static_cast<uint32_t>(seq_len_kv), stride_logits,
        cu_seq_len_k_start.data_ptr<int>(), cu_seq_len_k_end.data_ptr<int>(), logits.data_ptr());
}

} // namespace deep_gemm
