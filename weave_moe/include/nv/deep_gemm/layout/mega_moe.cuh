#pragma once

#include <deep_gemm/layout/mega_moe_types.cuh>

namespace deep_gemm::layout {

struct Buffer {
    Data data_layout;
    uint32_t num_ranks;
    uint32_t num_max_tokens_per_rank;

    void* base;

    Buffer() = default;

    CUTLASS_HOST_DEVICE
    Buffer(const Data& data_layout,
           const uint32_t& num_ranks,
           const uint32_t& num_max_tokens_per_rank,
           void* base = nullptr) :
        data_layout(data_layout),
        num_ranks(num_ranks), num_max_tokens_per_rank(num_max_tokens_per_rank),
        base(base) {}

    CUTLASS_HOST_DEVICE
    uint64_t get_num_bytes_per_rank() const {
        return num_max_tokens_per_rank * data_layout.get_num_bytes<uint64_t>();
    }

    CUTLASS_HOST_DEVICE
    uint64_t get_num_bytes() const {
        return get_num_bytes_per_rank() * num_ranks;
    }

    template <typename dtype_t = void>
    CUTLASS_HOST_DEVICE dtype_t* get_base_ptr() const {
        return static_cast<dtype_t*>(base);
    }

    CUTLASS_HOST_DEVICE
    void* get_end_ptr() const {
        return math::advance_ptr(base, get_num_bytes());
    }

    static constexpr uint64_t kWeaveControlBytes =
        (static_cast<uint64_t>(sizeof(weave::PolicyControl)) + 127ull) & ~127ull;

    CUTLASS_DEVICE
    weave::PolicyControl* get_weave_policy_control_ptr() const {
        return reinterpret_cast<weave::PolicyControl*>(
            math::advance_ptr<uint8_t>(base, get_num_bytes() - kWeaveControlBytes));
    }

    CUTLASS_HOST_DEVICE
    Buffer get_rank_buffer(const uint32_t& rank_idx) const {
        return {
            data_layout,
            1, num_max_tokens_per_rank,
            math::advance_ptr(base, get_num_bytes_per_rank() * rank_idx)
        };
    }

    CUTLASS_HOST_DEVICE
    Data get_data_buffer(const uint32_t& token_idx, const bool& global = false) const {
        DG_DEVICE_ASSERT(num_ranks == 1 or global);
        return Data(
            data_layout.num_bytes,
            data_layout.require_tma_alignment,
            math::advance_ptr(base, data_layout.get_num_bytes<uint64_t>() * token_idx)
        );
    }
};

struct MegaMoEBuffer {
    Workspace workspace;

    // Input buffers (per-rank)
    Buffer input_token_buffer,
           input_sf_buffer,
           input_topk_idx_buffer,
           input_topk_weights_buffer;

    // Routed expert ring buffers
    // NOTE: shared L1 tokens reuse `input_token_buffer`.
    Buffer shared_l1_token_buffer, shared_l1_sf_buffer,
           shared_l2_token_buffer, shared_l2_sf_buffer;

    // Routed expert ring buffers
    Buffer l1_token_buffer,
           l1_sf_buffer,
           l1_topk_weights_buffer,
           l2_token_buffer,
           l2_sf_buffer,
           combine_token_buffer,
           // NVFP4 path: one FP32 top-k weight per routed pool token.  This is
           // larger than the ring-sized L1 weight buffer and is appended after
           // the D7 staging region so existing offsets stay unchanged.
           routed_topk_weights_buffer;

    // Axis 7 (D7 queue mode): global HBM scatter-ready descriptor store.
    // The queue is appended after the routed top-k weights so all pre-existing
    // offsets are unchanged.  Each slot contains an 8-byte descriptor plus a
    // 4-byte publication epoch; the control line is one 128B block.
    uint32_t d7_queue_capacity = 0;
    uint64_t d7_queue_offset = 0;
    uint64_t d7_queue_desc_offset = 0;
    uint64_t d7_queue_ready_offset = 0;
    uint64_t d7_queue_bytes = 0;

    CUTLASS_HOST_DEVICE
    MegaMoEBuffer(void* base,
                  const uint32_t& hidden,
                  const uint32_t& intermediate_hidden,
                  const uint32_t& num_ranks,
                  const uint32_t& num_experts,
                  const uint32_t& num_max_tokens_per_rank,
                  const uint32_t& num_topk,
                  const uint32_t& num_ring_tokens,
                  const uint32_t& num_sf_ring_tokens,
                  const bool& with_sf,
                  const uint32_t& num_shared_experts = 0,
                  const uint32_t& num_mma_elem_bits = 0u,
                  const uint32_t& sf_gran_k = 32u,
                  const uint32_t& shared_num_mma_elem_bits = 0u) {
        // Workspace
        workspace = Workspace(base, num_ranks, num_experts,
                              num_max_tokens_per_rank, num_topk, num_ring_tokens);

        // Shared
        const auto shared_intermediate_hidden = intermediate_hidden * num_shared_experts;
        const uint32_t mma_elem_bits = num_mma_elem_bits != 0u
            ? num_mma_elem_bits : (with_sf ? 8u : 16u);
        const uint32_t shared_mma_elem_bits = shared_num_mma_elem_bits != 0u
            ? shared_num_mma_elem_bits : (with_sf ? 8u : 16u);
        const bool shared_with_sf = with_sf && shared_mma_elem_bits != 16u;
        const auto num_max_shared_sf_tokens = shared_with_sf
            ? get_num_max_shared_sf_tokens(num_max_tokens_per_rank) : 0u;

        // Layouts
        const uint32_t num_mma_elem_bytes =
            math::ceil_div<uint32_t>(hidden * mma_elem_bits, 8u);
        const uint32_t intermediate_mma_elem_bytes =
            math::ceil_div<uint32_t>(intermediate_hidden * mma_elem_bits, 8u);
        const uint32_t shared_mma_elem_bytes =
            math::ceil_div<uint32_t>(shared_intermediate_hidden * shared_mma_elem_bits, 8u);
        const uint32_t input_sf_bytes =
            with_sf ? math::ceil_div<uint32_t>(hidden, sf_gran_k) : 0u;
        const uint32_t intermediate_sf_bytes =
            with_sf ? math::ceil_div<uint32_t>(intermediate_hidden, sf_gran_k) : 0u;
        const uint32_t shared_intermediate_sf_bytes =
            shared_with_sf ? math::ceil_div<uint32_t>(shared_intermediate_hidden, sf_gran_k) : 0u;
        const auto input_token_layout = layout::Data(num_mma_elem_bytes);
        const auto bf16_token_layout = layout::Data(hidden * 2);
        const auto intermediate_token_layout = layout::Data(intermediate_mma_elem_bytes);
        const auto shared_intermediate_token_layout = layout::Data(shared_mma_elem_bytes);
        const auto input_sf_layout = layout::Data(input_sf_bytes);
        const auto intermediate_sf_layout = layout::Data(intermediate_sf_bytes);
        const auto shared_intermediate_sf_layout = layout::Data(shared_intermediate_sf_bytes);
        const auto input_topk_idx_layout = layout::Data(num_topk * sizeof(int64_t), false);
        const auto input_topk_weights_layout = layout::Data(num_topk * sizeof(float), false);
        const auto l1_topk_weights_layout = layout::Data(sizeof(float), false);

        // Input buffers
        input_token_buffer = Buffer(
            input_token_layout, 1, num_max_tokens_per_rank,
            workspace.get_end_ptr());
        input_sf_buffer = Buffer(
            input_sf_layout, 1, num_max_tokens_per_rank,
            input_token_buffer.get_end_ptr());
        input_topk_idx_buffer = Buffer(
            input_topk_idx_layout, 1, num_max_tokens_per_rank,
            with_sf ? input_sf_buffer.get_end_ptr() : input_token_buffer.get_end_ptr());
        input_topk_weights_buffer = Buffer(
            input_topk_weights_layout, 1, num_max_tokens_per_rank,
            input_topk_idx_buffer.get_end_ptr());

        // Shared expert buffers.  The L1 input aliases the input token buffer;
        // shared L2 output is BF16 for NVFP4 (shared_num_mma_elem_bits=16).
        shared_l1_token_buffer = input_token_buffer;
        shared_l1_sf_buffer = Buffer(
            input_sf_layout, 1, num_max_shared_sf_tokens,
            input_topk_weights_buffer.get_end_ptr());
        shared_l2_token_buffer = Buffer(
            shared_intermediate_token_layout, 1, num_shared_experts > 0 ? num_max_tokens_per_rank : 0,
            shared_with_sf ? shared_l1_sf_buffer.get_end_ptr() : input_topk_weights_buffer.get_end_ptr());
        shared_l2_sf_buffer = Buffer(
            shared_intermediate_sf_layout, 1, num_max_shared_sf_tokens,
            shared_l2_token_buffer.get_end_ptr());

        // Routed expert ring buffers
        l1_token_buffer = Buffer(
            input_token_layout, 1, num_ring_tokens,
            num_shared_experts > 0 ?
                (shared_with_sf ? shared_l2_sf_buffer.get_end_ptr() : shared_l2_token_buffer.get_end_ptr()) :
                input_topk_weights_buffer.get_end_ptr()
        );
        l1_sf_buffer = Buffer(
            input_sf_layout, 1, num_sf_ring_tokens,
            l1_token_buffer.get_end_ptr());
        l1_topk_weights_buffer = Buffer(
            l1_topk_weights_layout, 1, num_ring_tokens,
            with_sf ? l1_sf_buffer.get_end_ptr() : l1_token_buffer.get_end_ptr());

        l2_token_buffer = Buffer(
            intermediate_token_layout, 1, num_ring_tokens,
            l1_topk_weights_buffer.get_end_ptr());
        l2_sf_buffer = Buffer(
            intermediate_sf_layout, 1, num_sf_ring_tokens,
            l2_token_buffer.get_end_ptr());

        combine_token_buffer = Buffer(
            bf16_token_layout, num_topk + (num_shared_experts > 0 ? 1u : 0u), num_max_tokens_per_rank,
            with_sf ? l2_sf_buffer.get_end_ptr() : l2_token_buffer.get_end_ptr());

        routed_topk_weights_buffer = Buffer(
            l1_topk_weights_layout, 1, workspace.num_max_pool_tokens,
            math::advance_ptr<uint8_t>(
                workspace.base,
                get_d7_local_row_offset() + get_d7_local_row_bytes()));

        // D7 queue: one descriptor per (destination rank, token, 128-column
        // hidden subtile) plus a small reservation slack.  Producers reserve
        // slots in batches, so the slack bounds the number of dummy slots that
        // can be left at the end of a CTA's batch.
        const uint64_t d7_queue_slots_per_token = math::ceil_div<uint64_t>(
            static_cast<uint64_t>(bf16_token_layout.num_bytes), 256ull);
        const uint64_t d7_queue_capacity_raw =
            static_cast<uint64_t>(workspace.num_max_pool_tokens) * d7_queue_slots_per_token + 262144ull;
        // The capacity is a device-side `uint32_t` counter domain; refuse the
        // scale instead of silently wrapping the queue tail.
        DG_UNIFIED_ASSERT(d7_queue_capacity_raw <= 0xffffffffull);
        d7_queue_capacity = static_cast<uint32_t>(d7_queue_capacity_raw);
        const uint64_t routed_topk_weights_end =
            get_d7_local_row_offset() + get_d7_local_row_bytes() +
            static_cast<uint64_t>(routed_topk_weights_buffer.data_layout.num_bytes) *
                static_cast<uint64_t>(workspace.num_max_pool_tokens);
        d7_queue_offset = math::align<uint64_t>(routed_topk_weights_end, 128ull);
        d7_queue_desc_offset = d7_queue_offset + 128ull;
        d7_queue_ready_offset = math::align<uint64_t>(
            d7_queue_desc_offset + static_cast<uint64_t>(d7_queue_capacity) * sizeof(uint64_t), 128ull);
        d7_queue_bytes = math::align<uint64_t>(
            d7_queue_ready_offset + static_cast<uint64_t>(d7_queue_capacity) * sizeof(uint32_t), 128ull) -
            d7_queue_offset;
    }

    static constexpr uint32_t kD6ReadyRowStride = 32u;

    CUTLASS_HOST_DEVICE
    uint64_t get_d6_ctrl_offset() const {
        const uint64_t combine_end_offset = static_cast<uint64_t>(
            static_cast<uint8_t*>(combine_token_buffer.get_end_ptr()) -
            static_cast<uint8_t*>(workspace.base));
        return math::align<uint64_t>(combine_end_offset, 128ull);
    }

    CUTLASS_HOST_DEVICE
    uint32_t get_d6_max_groups() const {
        return combine_token_buffer.data_layout.num_bytes / 256u;
    }

    CUTLASS_HOST_DEVICE
    uint64_t get_d6_ready_epoch_offset() const {
        return get_d6_ctrl_offset() + 128ull;
    }

    CUTLASS_HOST_DEVICE
    uint64_t get_d6_ready_epoch_bytes() const {
        // D6 readiness flags are u32 epoch slots: a publication stores the
        // current per-launch epoch with a relaxed sys-scope store issued after
        // a `fence.acq_rel.sys`, and the consumer compares its
        // `ld.acquire.sys` result against that epoch, so the stride is
        // sizeof(uint32_t).
        const uint64_t raw = static_cast<uint64_t>(workspace.num_max_tokens_per_rank) *
                             static_cast<uint64_t>(get_d6_max_groups()) *
                             static_cast<uint64_t>(kD6ReadyRowStride) * sizeof(uint32_t);
        return math::align<uint64_t>(raw, 128ull);
    }

    CUTLASS_HOST_DEVICE
    uint64_t get_d6_local_group_cnt_offset() const {
        return get_d6_ready_epoch_offset() + get_d6_ready_epoch_bytes();
    }

    CUTLASS_HOST_DEVICE
    uint32_t get_d6_routed_max_blocks() const {
        return workspace.num_max_pool_tokens / static_cast<uint32_t>(kMinCandidateBlockM);
    }

    CUTLASS_HOST_DEVICE
    uint64_t get_d6_local_group_cnt_bytes() const {
        const uint64_t total_blocks = static_cast<uint64_t>(
            get_d6_routed_max_blocks() + workspace.num_shared_l2_pool_blocks);
        const uint64_t raw = total_blocks * static_cast<uint64_t>(get_d6_max_groups()) * sizeof(uint32_t);
        return math::align<uint64_t>(raw, 128ull);
    }

    CUTLASS_DEVICE
    uint32_t* get_d6_epoch_ptr() const {
        return math::advance_ptr<uint32_t>(workspace.base, get_d6_ctrl_offset() + 64ull);
    }

    CUTLASS_DEVICE
    uint32_t* get_d6_ready_epoch_ptr(const uint32_t& token_idx, const uint32_t& group_idx) const {
        // u32 epoch flags (see get_d6_ready_epoch_bytes).
        auto* const base_ptr = math::advance_ptr<uint32_t>(workspace.base, get_d6_ready_epoch_offset());
        return base_ptr + (static_cast<uint64_t>(token_idx) * get_d6_max_groups() + group_idx) * kD6ReadyRowStride;
    }

    CUTLASS_DEVICE
    uint32_t* get_d6_ready_epoch_u32_ptr() const {
        return math::advance_ptr<uint32_t>(workspace.base, get_d6_ready_epoch_offset());
    }

    CUTLASS_DEVICE
    uint32_t get_d6_ready_epoch_num_u32() const {
        return static_cast<uint32_t>(get_d6_ready_epoch_bytes() / sizeof(uint32_t));
    }

    CUTLASS_DEVICE
    uint32_t* get_d6_local_group_cnt_ptr(
        const bool& is_shared, const uint32_t& pool_block_idx, const uint32_t& group_idx) const {
        auto* const base_ptr = math::advance_ptr<uint32_t>(workspace.base, get_d6_local_group_cnt_offset());
        const uint32_t blk = is_shared ? (get_d6_routed_max_blocks() + pool_block_idx) : pool_block_idx;
        return base_ptr + static_cast<uint64_t>(blk) * get_d6_max_groups() + group_idx;
    }

    // Axis 7 (D7 Mode 2): Local HBM/L2 deduplication / pre-reduction staging & subtile state
    CUTLASS_HOST_DEVICE
    uint64_t get_d7_subtile_state_offset() const {
        return math::align<uint64_t>(
            get_d6_local_group_cnt_offset() + get_d6_local_group_cnt_bytes(), 128ull);
    }

    CUTLASS_HOST_DEVICE
    uint64_t get_d7_subtile_state_bytes() const {
        const uint64_t raw = static_cast<uint64_t>(workspace.num_ranks) *
                             static_cast<uint64_t>(workspace.num_max_tokens_per_rank) *
                             static_cast<uint64_t>(get_d6_max_groups()) * sizeof(uint32_t);
        return math::align<uint64_t>(raw, 128ull);
    }

    CUTLASS_HOST_DEVICE
    uint64_t get_d7_local_row_offset() const {
        return get_d7_subtile_state_offset() + get_d7_subtile_state_bytes();
    }

    CUTLASS_HOST_DEVICE
    uint64_t get_d7_local_row_bytes() const {
        const uint64_t raw = static_cast<uint64_t>(workspace.num_ranks) *
                             static_cast<uint64_t>(workspace.num_max_tokens_per_rank) *
                             static_cast<uint64_t>(combine_token_buffer.data_layout.num_bytes);
        return math::align<uint64_t>(raw, 128ull);
    }

    CUTLASS_DEVICE
    uint32_t* get_d7_subtile_state_ptr(
        const uint32_t& dst_rank_idx, const uint32_t& dst_token_idx, const uint32_t& sub_n_idx) const {
        auto* const base_ptr = math::advance_ptr<uint32_t>(workspace.base, get_d7_subtile_state_offset());
        const uint64_t tok_linear = static_cast<uint64_t>(dst_rank_idx) * workspace.num_max_tokens_per_rank + dst_token_idx;
        return base_ptr + tok_linear * get_d6_max_groups() + sub_n_idx;
    }

    CUTLASS_DEVICE
    float4* get_d7_local_row_ptr(
        const uint32_t& dst_rank_idx, const uint32_t& dst_token_idx, const uint32_t& n_idx) const {
        auto* const base_ptr = math::advance_ptr<uint8_t>(workspace.base, get_d7_local_row_offset());
        const uint64_t tok_linear = static_cast<uint64_t>(dst_rank_idx) * workspace.num_max_tokens_per_rank + dst_token_idx;
        const uint64_t byte_off = tok_linear * combine_token_buffer.data_layout.num_bytes +
                                  static_cast<uint64_t>(n_idx) * sizeof(nv_bfloat16);
        return reinterpret_cast<float4*>(base_ptr + byte_off);
    }

    // Axis 7 (D7 queue mode): descriptor / publication / control pointers.
    CUTLASS_DEVICE
    uint32_t* get_d7_queue_epoch_ptr() const {
        return math::advance_ptr<uint32_t>(workspace.base, d7_queue_offset + 0ull);
    }

    CUTLASS_DEVICE
    uint32_t* get_d7_queue_tail_ptr() const {
        return math::advance_ptr<uint32_t>(workspace.base, d7_queue_offset + 4ull);
    }

    CUTLASS_DEVICE
    uint32_t* get_d7_queue_head_ptr() const {
        return math::advance_ptr<uint32_t>(workspace.base, d7_queue_offset + 8ull);
    }

    CUTLASS_DEVICE
    uint32_t* get_d7_queue_producer_done_ptr() const {
        return math::advance_ptr<uint32_t>(workspace.base, d7_queue_offset + 12ull);
    }

    CUTLASS_DEVICE
    uint32_t* get_d7_queue_consumer_done_ptr() const {
        return math::advance_ptr<uint32_t>(workspace.base, d7_queue_offset + 16ull);
    }

    CUTLASS_DEVICE
    uint64_t* get_d7_queue_desc_ptr() const {
        return math::advance_ptr<uint64_t>(workspace.base, d7_queue_desc_offset);
    }

    CUTLASS_DEVICE
    uint32_t* get_d7_queue_ready_ptr() const {
        return math::advance_ptr<uint32_t>(workspace.base, d7_queue_ready_offset);
    }

    CUTLASS_HOST_DEVICE
    int64_t get_num_bytes() const {
        return static_cast<int64_t>(d7_queue_offset + d7_queue_bytes);
    }
};

} // namespace deep_gemm::layout
