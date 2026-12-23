#pragma once

#include <cmath>
#include "../../utils/format.hpp"
#include <optional>
#include <string>
#include <torch/python.h>

#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/host_fast_path.hpp"
#include "../../utils/math.hpp"

namespace deep_gemm {

// One fused launch that quantizes BF16 activations straight into the MegaMoE
// symmetric buffer and copies the routing metadata, replacing the ~40 separate
// PyTorch kernels the elementwise quantizer used to issue.
static void sm100_mega_moe_pre_dispatch(
    const torch::Tensor& x,
    const torch::Tensor& topk_idx,
    const torch::Tensor& topk_weights,
    const torch::Tensor& buf_x,
    const torch::Tensor& buf_x_sf,
    const torch::Tensor& buf_topk_idx,
    const torch::Tensor& buf_topk_weights,
    const std::string& mma_type,
    const double& weight_scale,
    const double& inv_global_scale,
    const std::optional<torch::Tensor>& buf_x_scales = std::nullopt) {
    HOST_PROF_SCOPE(PRE_TOTAL);
    const bool nvfp4 = mma_type == "fp4xfp4";
    const bool per_token_scale = buf_x_scales.has_value();
    DG_HOST_ASSERT(not per_token_scale or nvfp4);
    DG_HOST_ASSERT(nvfp4 or mma_type == "fp8xfp4");
    DG_HOST_ASSERT(x.dim() == 2 and x.is_cuda() and x.is_contiguous());
    DG_HOST_ASSERT(x.scalar_type() == torch::kBFloat16);
    const auto num_tokens = static_cast<int>(x.size(0));
    const auto hidden = static_cast<int>(x.size(1));
    const int group_size = nvfp4 ? 16 : 32;
    DG_HOST_ASSERT(hidden % group_size == 0);
    const auto num_groups = hidden / group_size;
    DG_HOST_ASSERT(num_tokens > 0);

    DG_HOST_ASSERT(topk_idx.dim() == 2 and topk_idx.is_contiguous());
    DG_HOST_ASSERT(topk_idx.scalar_type() == torch::kInt32 or topk_idx.scalar_type() == torch::kInt64);
    DG_HOST_ASSERT(topk_weights.dim() == 2 and topk_weights.is_contiguous());
    DG_HOST_ASSERT(topk_weights.scalar_type() == torch::kFloat32 or topk_weights.scalar_type() == torch::kBFloat16);
    const auto top_k = static_cast<int>(topk_idx.size(1));
    DG_HOST_ASSERT(static_cast<int>(topk_idx.size(0)) == num_tokens);
    DG_HOST_ASSERT(static_cast<int>(topk_weights.size(0)) == num_tokens);
    DG_HOST_ASSERT(static_cast<int>(topk_weights.size(1)) == top_k);
    DG_HOST_ASSERT(top_k <= 32);
    DG_HOST_ASSERT(std::isfinite(weight_scale));
    DG_HOST_ASSERT(std::isfinite(inv_global_scale) and inv_global_scale > 0.0);

    DG_HOST_ASSERT(buf_x.dim() == 2 and buf_x.is_cuda() and buf_x.is_contiguous());
    DG_HOST_ASSERT(buf_x.size(1) == (nvfp4 ? hidden / 2 : hidden));
    DG_HOST_ASSERT(buf_x.scalar_type() == (nvfp4 ? torch::kUInt8 : torch::kFloat8_e4m3fn));
    DG_HOST_ASSERT(buf_x_sf.dim() == 2 and buf_x_sf.is_contiguous() and buf_x_sf.scalar_type() == torch::kInt);
    DG_HOST_ASSERT(buf_x_sf.size(1) == num_groups / 4);
    DG_HOST_ASSERT(buf_topk_idx.dim() == 2 and buf_topk_idx.is_contiguous());
    DG_HOST_ASSERT(buf_topk_idx.scalar_type() == torch::kInt64 and buf_topk_idx.size(1) == top_k);
    DG_HOST_ASSERT(buf_topk_weights.dim() == 2 and buf_topk_weights.is_contiguous());
    DG_HOST_ASSERT(buf_topk_weights.scalar_type() == torch::kFloat32 and buf_topk_weights.size(1) == top_k);
    DG_HOST_ASSERT(buf_x.size(0) >= num_tokens and buf_x_sf.size(0) >= num_tokens);
    DG_HOST_ASSERT(buf_topk_idx.size(0) >= num_tokens and buf_topk_weights.size(0) >= num_tokens);
    if (per_token_scale) {
        const auto& xs = *buf_x_scales;
        DG_HOST_ASSERT(xs.dim() == 1 and xs.is_cuda() and xs.is_contiguous());
        DG_HOST_ASSERT(xs.scalar_type() == torch::kFloat32);
        DG_HOST_ASSERT(xs.size(0) >= num_tokens);
    }

    // Every thread owns whole scale groups; round the group count up to a warp.
    const int num_threads = std::min(256, std::max(32, align(num_groups, 32)));
    const auto idx_type = topk_idx.scalar_type() == torch::kInt32 ? "int32_t" : "int64_t";
    const auto weight_type = topk_weights.scalar_type() == torch::kFloat32 ? "float" : "__nv_bfloat16";

    // The kernel source depends only on these few template arguments; build it
    // once per distinct combination instead of on every call.
    const auto make_source = [&]() {
        return std::format(R"(
#include <deep_gemm/impls/sm100_mega_moe_pre_dispatch.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&mega_moe_pre_dispatch_kernel<
        {}, {}, {}, {}, {}, {}
    >);
}};
)", group_size, nvfp4 ? "true" : "false", per_token_scale ? "true" : "false",
       num_threads, idx_type, weight_type);
    };

    if (host_fast::enabled()) {
        // Fast path: the key is exactly the tuple of template arguments above.
        // Every tensor check still runs on every call; only the source
        // formatting, JIT cache-key hashing and lookup are skipped on a hit.
        host_fast::Key key;
        {
            HOST_PROF_SCOPE(PRE_KEY);
            key.push_i(group_size);
            key.push_i(nvfp4 ? 1 : 0);
            key.push_i(per_token_scale ? 1 : 0);
            key.push_i(num_threads);
            key.push_i(topk_idx.scalar_type() == torch::kInt32 ? 0 : 1);
            key.push_i(topk_weights.scalar_type() == torch::kFloat32 ? 0 : 1);
        }
        static host_fast::PlanCache<deep_jit::cuda::Kernel> cache;
        auto kernel = cache.find(key);
        if (kernel == nullptr) {
            std::string source;
            {
                HOST_PROF_SCOPE(PRE_FORMAT);
                source = make_source();
            }
            {
                HOST_PROF_SCOPE(PRE_COMPILE);
                kernel = jit->compile("mega_moe_pre_dispatch", source);
            }
            cache.insert(key, kernel);
        }
        HOST_PROF_SCOPE(PRE_LAUNCH);
        const auto opts = jit->default_launch_options.override_with({
            .grid_dim = dim3(static_cast<unsigned>(num_tokens), 1, 1),
            .block_dim = dim3(static_cast<unsigned>(num_threads), 1, 1),
        });
        host_fast::fast_launch(*kernel, opts, /*set_smem_attr=*/false,
            x.data_ptr(), topk_idx.data_ptr(), topk_weights.data_ptr(),
            buf_x.data_ptr(), buf_x_sf.data_ptr(),
            buf_topk_idx.data_ptr(), buf_topk_weights.data_ptr(),
            per_token_scale ? buf_x_scales->data_ptr() : nullptr,
            static_cast<uint32_t>(hidden), static_cast<uint32_t>(num_groups),
            static_cast<uint32_t>(top_k), static_cast<float>(weight_scale),
            static_cast<float>(inv_global_scale)
        );
        host_fast::prof_entry();
        return;
    }

    // Original per-call path (WEAVE_HOST_FAST_PATH=0), kept for attribution.
    std::string source;
    {
        HOST_PROF_SCOPE(PRE_FORMAT);
        source = make_source();
    }
    std::shared_ptr<deep_jit::cuda::Kernel> kernel;
    {
        HOST_PROF_SCOPE(PRE_COMPILE);
        kernel = jit->compile("mega_moe_pre_dispatch", source);
    }
    {
        HOST_PROF_SCOPE(PRE_LAUNCH);
        jit->launch(
            kernel, {
                .grid_dim = dim3(static_cast<unsigned>(num_tokens), 1, 1),
                .block_dim = dim3(static_cast<unsigned>(num_threads), 1, 1),
            },
            x.data_ptr(), topk_idx.data_ptr(), topk_weights.data_ptr(),
            buf_x.data_ptr(), buf_x_sf.data_ptr(),
            buf_topk_idx.data_ptr(), buf_topk_weights.data_ptr(),
            per_token_scale ? buf_x_scales->data_ptr() : nullptr,
            static_cast<uint32_t>(hidden), static_cast<uint32_t>(num_groups),
            static_cast<uint32_t>(top_k), static_cast<float>(weight_scale),
            static_cast<float>(inv_global_scale)
        );
    }
    host_fast::prof_entry();
}

} // namespace deep_gemm