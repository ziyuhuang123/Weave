#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_set>

#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/scheduler/weave_knobs.cuh>
#include <deep_gemm/scheduler/weave_cost_model.cuh>

#include "../../utils/exception.hpp"
#include "../../utils/math.hpp"
#include "../../utils/system.hpp"
#include "sm100.hpp"
#include "weave_knob_config.hpp"

namespace deep_gemm {

// Code-generation switches resolved once per launch from the unified WEAVE_*
// knobs (plus the legacy env aliases).  The JIT generator, the SMEM planner and
// the TMA-descriptor builder all read this single copy, so the host SMEM budget
// always matches the kernel's SharedStorage and the declared kernel parameters.
struct MegaMoECodegen {
    // D7 scatter executor: 0 epilogue stores, 1 SMEM handoff to the comm warps,
    // 2 epilogue local bf16x2 dedup, 3 local dedup + HBM scatter queue.
    int d7_scatter_mode = 0;
    int d7_smem_alias = 1;
    int d7_handoff_wait = 1;
    // D3 dynamic epilogue / dynamic TMA-A boxes and the per-expert BM ladder.
    int dyn_epi = 0;
    int dyn_tma_a = 0;
    bool has_extra_tmas = false;
    int expert_step_mode = 0;
    // D6 fine-grained combine: N-tile group size and combine reduce warps.
    int d6_g = 0;
    int d6_rw = 0;
    // Fused SharedLinear2 + INT7 tail combine, derived from the
    // existing public WEAVE_* preset.  Disables D6 and the final combine.
    bool fused_shared_int7 = false;

    bool d7_handoff_active() const { return d7_scatter_mode == 1 and d7_handoff_wait != 0; }
    bool d7_queue_active() const { return d7_scatter_mode == 3; }
};

struct MegaMoEConfig {
    // Block tiling
    int block_m, block_n, block_k;
    int load_block_m, load_block_n;
    int store_block_m_l1, store_block_m_l2;

    // SF block sizes (UTCCP 128-aligned)
    int sf_block_m, sf_block_n;

    // Ring capacity and SF ring token count
    int num_ring_tokens;
    int num_sf_ring_tokens;

    // Swizzle modes for TMA descriptors
    int swizzle_acts_mode, swizzle_weights_mode;

    // Pipeline stages and shared memory
    int num_stages, smem_size;

    // Thread layout
    int num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads;

    // Dispatch pull config
    int num_bytes_per_pull;

    // Unified Weave knob request resolved for this launch.
    weave::WeaveKnobs knobs;
    uint32_t tmem_pipeline_mode;

    // Single-source codegen switches (see MegaMoECodegen).
    MegaMoECodegen codegen;

    friend std::ostream& operator << (std::ostream& os, const MegaMoEConfig& config) {
        os << "MegaMoEConfig("
           << "block_m=" << config.block_m << ", block_n=" << config.block_n << ", block_k=" << config.block_k
           << ", load_block_m=" << config.load_block_m << ", load_block_n=" << config.load_block_n
           << ", store_block_m_l1=" << config.store_block_m_l1
           << ", store_block_m_l2=" << config.store_block_m_l2
           << ", sf_block_m=" << config.sf_block_m << ", sf_block_n=" << config.sf_block_n
           << ", num_ring_tokens=" << config.num_ring_tokens
           << ", num_sf_ring_tokens=" << config.num_sf_ring_tokens
           << ", swizzle_acts_mode=" << config.swizzle_acts_mode << ", swizzle_weights_mode=" << config.swizzle_weights_mode
           << ", num_stages=" << config.num_stages << ", smem_size=" << config.smem_size
           << ", num_dispatch_threads=" << config.num_dispatch_threads
           << ", num_non_epilogue_threads=" << config.num_non_epilogue_threads
           << ", num_epilogue_threads=" << config.num_epilogue_threads
           << ", num_bytes_per_pull=" << config.num_bytes_per_pull
           << ", tmem_pipeline_mode=" << config.tmem_pipeline_mode
           << ", d7_scatter_mode=" << config.codegen.d7_scatter_mode
           << ", dyn_epi=" << config.codegen.dyn_epi
           << ", dyn_tma_a=" << config.codegen.dyn_tma_a
           << ", has_extra_tmas=" << config.codegen.has_extra_tmas
           << ", expert_step_mode=" << config.codegen.expert_step_mode
           << ", d6_g=" << config.codegen.d6_g << ", d6_rw=" << config.codegen.d6_rw
           << ", dispatch_warps=" << config.knobs.dispatch_warps
           << ", locality_domains=" << config.knobs.locality_domains
           << ", ring_blocks=" << config.knobs.ring_blocks << ")";
        return os;
    }
};

static MmaKind parse_mma_kind(const std::string& mma_type_str) {
    if (mma_type_str == "bf16xbf16")
        return MmaKind::BF16;
    // The legacy SM10x "fp8xfp8" spelling (FP8-E4M3 weights) reaches here from
    // fp8_fp4_mega_moe, but that weight path hangs on device, so keep rejecting
    // it loudly instead of launching it.
    DG_HOST_ASSERT(mma_type_str == "fp8xfp4");
    return MmaKind::MXFP8FP4;
}

static int get_num_mma_elem_bytes(const MmaKind& mma_kind) {
    return mma_kind == MmaKind::BF16 ? 2 : 1;
}

static bool is_mma_with_sf(const MmaKind& mma_kind) {
    return mma_kind == MmaKind::MXFP8FP4;
}

static bool is_d3_opt_enabled(const MmaKind& mma_kind,
                              const WeaveLaunchConfig& cfg = WeaveLaunchConfig::startup_env()) {
    if (mma_kind != MmaKind::MXFP8FP4)
        return false;
    return cfg.get<int>("WEAVE_ENABLE_BLOCK_TUNING", "DG_ISOLATED_D3_OPT", nullptr, 0) != 0 or
           cfg.get<int>("WEAVE_BLOCK_M", "DG_TUNE_D3_BM", "DG_D3_BM", 0) > 0 or
           cfg.get<int>("WEAVE_BLOCK_N", "DG_TUNE_D3_BN", "DG_D3_BN", 0) > 0 or
           cfg.get<int>("WEAVE_BLOCK_K", "DG_TUNE_D3_BK", "DG_D3_BK", 0) > 0 or
           cfg.get<int>("WEAVE_STORE_BLOCK_M", "DG_TUNE_D3_STORE_M", "DG_D3_STORE_M", 0) > 0 or
           cfg.get<int>("WEAVE_DYN_EPILOGUE", "DG_TUNE_D3_DYN_EPI", "DG_D3_DYN_EPI", 0) > 0 or
           cfg.get<int>("WEAVE_DYN_TMA_A", "DG_TUNE_D3_DYN_TMA_A", "DG_D3_DYN_TMA_A", 0) > 0 or
           cfg.get<int>("WEAVE_OVERLAP_EXPERT_SMEM", "DG_TUNE_D3_OVERLAP_SMEM", "DG_D3_OVERLAP_EXPERT_SMEM", 0) > 0;
}

static std::tuple<int, int, int, int, int, int> get_block_config_for_mega_moe(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& num_tokens,
    const MmaKind& mma_kind,
    const int& hidden = 0,
    const int& intermediate_hidden = 0,
    const WeaveLaunchConfig& cfg = WeaveLaunchConfig::startup_env()) {
    const bool d3_opt = is_d3_opt_enabled(mma_kind, cfg);

    auto [cluster_size, block_m, store_block_m_l1, block_k, num_epilogue_warpgroups] = [&]() -> std::tuple<int, int, int, int, int> {
        const float num_expected_tokens_per_expert = static_cast<float>(num_tokens) * num_ranks * num_topk / num_experts;
        // Reference SM103 MegaMoE producer: one M block costs roughly 128 extra rows
        // (each task re-reads its weight tiles). Use the fewest blocks per expert:
        // one block up to 192 rows, then blocks of up to 240 rows. A single 240-row
        // block only pays off with enough local experts (about 14 or more per rank).
        const float num_covered_tokens = num_expected_tokens_per_expert + std::sqrt(num_expected_tokens_per_expert);
        if (not d3_opt) {
            if (num_expected_tokens_per_expert <= 8.5) {
                return {2, 16, 8, 256, 2};
            } else if (num_expected_tokens_per_expert <= 16.5) {
                return {2, 32, 16, 128, 2};
            } else if (num_expected_tokens_per_expert <= 32.5) {
                // With more than 64 experts per rank, a 32-row tile that already
                // covers the expected rows (+1 sigma) in one block follows the
                // upstream rule (Qwen3.8-Max EP4, S_rank=256, 20 tokens/expert:
                // BM=32 593.9 us = upstream 593.9 us vs BM=64 614.5 us).
                if (num_covered_tokens <= 32.0f and num_experts / num_ranks > 64)
                    return {2, 32, 16, 128, 2};
                // Reference producer: 64-row tiles store 16 rows per warpgroup and
                // keep both epilogue warpgroups (512-thread geometry).
                return {2, 64, 16, 128, 2};
            } else if (num_expected_tokens_per_expert <= 64.5) {
                if (num_covered_tokens <= 80.0f and mma_kind == MmaKind::MXFP8FP4)
                    return {2, 80, 8, 128, 2};
                return {2, 96, 16, 128, 2};
            } else if (num_expected_tokens_per_expert <= 96.5) {
                // Verified SM103 auto tier: BM=80 with 8/8 epilogue stores
                // (710.53 us = 1.2405x vs BM=240 and 1.054x vs BM=128) beats
                // BM=96/16/8 (716.67 us) on the 4x SM103 EP4 fine-grained-D6
                // sweep, so the public WEAVE_* default picks it directly; 96
                // stays the BF16 fallback.
                // An 80-row tile only covers <= 80 rows in one block; between 80
                // and 96 covered rows most experts need two blocks, i.e. two
                // full weight reloads (cost ~ blocks * (128 + BM) rows: 2 * 208
                // vs 1 * 256 at BM=128).  Keep the verified BM=80 choice on the
                // 64-expert/rank EP4 shape it was measured on, and follow the
                // upstream single-block rule (BM=128) when each rank holds more
                // experts (Qwen3.8-Max EP4: 128 experts/rank, 80 tokens/expert:
                // BM=128 727.0 us vs BM=80 837.7 us, measured on 4x SM103 EP4).
                if (mma_kind == MmaKind::MXFP8FP4 and
                    (num_covered_tokens <= 80.0f or
                     (num_covered_tokens <= 96.0f and num_experts / num_ranks <= 64)))
                    return {2, 80, 8, 128, 2};
                return {2, 128, 32, 128, 2};
            } else {
                int num_blocks = static_cast<int>(std::ceil(num_covered_tokens / 240));
                if (num_blocks == 1 and num_covered_tokens > 192 and num_experts / num_ranks < 14)
                    num_blocks = 2;
                int chosen = 240;
                for (const int& candidate: {64, 80, 96, 128, 192, 240}) {
                    chosen = candidate;
                    if (num_blocks * candidate >= num_covered_tokens)
                        break;
                }
                const int chosen_store_m = chosen <= 64 ? 16 :
                                           (chosen == 80 and mma_kind == MmaKind::MXFP8FP4) ? 8 :
                                           (chosen == 96 and mma_kind == MmaKind::MXFP8FP4) ? 16 :
                                           chosen <= 192 ? 32 :
                                           mma_kind == MmaKind::MXFP8FP4 ? 24 : 40;
                return {2, chosen, chosen_store_m, 128, 2};
            }
        } else {
            if (num_expected_tokens_per_expert <= 16.5f) {
                return {2, 32, 16, 128, 2};
            } else if (num_expected_tokens_per_expert <= 32.5f) {
                return {2, 64, 32, 128, 1};
            } else if (num_expected_tokens_per_expert <= 96.5f) {
                return {2, 128, 32, 128, 2};
            } else {
                return {2, 256, 32, 128, 2};
            }
        }
    }();
    block_k /= get_num_mma_elem_bytes(mma_kind);

    block_m = cfg.get<int>("WEAVE_BLOCK_M", "DG_MEGA_BLOCK_M", nullptr, block_m);
    store_block_m_l1 = cfg.get<int>("WEAVE_STORE_BLOCK_M", "DG_MEGA_STORE_BLOCK_M", nullptr, store_block_m_l1);
    block_k = cfg.get<int>("WEAVE_BLOCK_K", "DG_MEGA_BLOCK_K", nullptr, block_k);
    num_epilogue_warpgroups = cfg.get<int>("WEAVE_EPILOGUE_WARPGROUPS", "DG_MEGA_EPILOGUE_WARPGROUPS", nullptr, num_epilogue_warpgroups);

    // Asymmetric L1/L2 store split for FP8xFP4:
    //   - BM=80 (8/8) & BM=96 (16/8) unlock 8 TMA stages on SM103;
    //   - BM=240 (24/8) unlocks 6 TMA stages inside 232,448B SMEM.
    int store_block_m_l2 = ((block_m == 80 or block_m == 96 or block_m == 240) and
                            mma_kind == MmaKind::MXFP8FP4) ? 8 : store_block_m_l1;

    const int d3_bm = cfg.get<int>("WEAVE_BLOCK_M", "DG_TUNE_D3_BM", "DG_D3_BM", 0);
    const int d3_store_m = cfg.get<int>("WEAVE_STORE_BLOCK_M", "DG_TUNE_D3_STORE_M", "DG_D3_STORE_M", 0);
    const int d3_store_m_l2 = cfg.get<int>("WEAVE_STORE_BLOCK_M_L2", "DG_TUNE_D3_STORE_M_L2", "DG_D3_STORE_M_L2", 0);
    const int d3_bk = cfg.get<int>("WEAVE_BLOCK_K", "DG_TUNE_D3_BK", "DG_D3_BK", 0);
    const int d3_epi_wg = cfg.get<int>("WEAVE_EPILOGUE_WARPGROUPS", "DG_TUNE_D3_EPI_WG", "DG_D3_EPI_WG", 0);
    if (d3_bm > 0) block_m = d3_bm;
    if (d3_epi_wg > 0) num_epilogue_warpgroups = d3_epi_wg;
    if (d3_store_m > 0) {
        store_block_m_l1 = d3_store_m;
    } else {
        if (mma_kind == MmaKind::MXFP8FP4) {
            if (block_m == 80) store_block_m_l1 = 8;
            else if (block_m == 96) store_block_m_l1 = 16;
            else if (block_m == 240) store_block_m_l1 = 24;
            else if (block_m == 256) store_block_m_l1 = 32;
        }
        if (store_block_m_l1 * num_epilogue_warpgroups > block_m)
            store_block_m_l1 = std::max(8, block_m / num_epilogue_warpgroups);
    }
    if (d3_store_m_l2 > 0) {
        store_block_m_l2 = d3_store_m_l2;
    } else if (d3_store_m > 0 or (block_m != 80 and block_m != 96 and block_m != 240)) {
        store_block_m_l2 = store_block_m_l1;
    }
    if (store_block_m_l2 * num_epilogue_warpgroups > block_m)
        store_block_m_l2 = std::max(8, block_m / num_epilogue_warpgroups);
    if (d3_bk > 0) block_k = d3_bk;

    // Axis 2 (D2): Modes 1..8 use 2 epilogue warpgroups (8E = 256 threads); Modes 11..15 keep default
    const int d2_mode = cfg.get<int>("WEAVE_WARP_SPLIT_MODE", "DG_TUNE_D2_MODE", "DG_ISOLATED_D2_MODE", 0);
    if (1 <= d2_mode and d2_mode <= 8) {
        num_epilogue_warpgroups = 2;
        if (store_block_m_l1 * num_epilogue_warpgroups > block_m)
            store_block_m_l1 = std::max(8, block_m / num_epilogue_warpgroups);
        if (store_block_m_l2 * num_epilogue_warpgroups > block_m)
            store_block_m_l2 = std::max(8, block_m / num_epilogue_warpgroups);
    }

    DG_HOST_ASSERT(std::any_of(
        layout::kCandidateBlockM, layout::kCandidateBlockM + layout::kNumCandidateBlockMs,
        [=](const auto& candidate) { return candidate == block_m; })
    );

    return {cluster_size, block_m, store_block_m_l1, store_block_m_l2, block_k, num_epilogue_warpgroups * 128};
}

static std::pair<int, int> get_pipeline_config_for_mega_moe(
    const int& smem_capacity,
    const int& num_experts, const int& hidden,
    const int& block_m, const int& block_n, const int& block_k,
    const int& num_bytes_per_pull, const int& store_block_m_l1, const int& store_block_m_l2,
    const int& sf_block_m, const int& sf_block_n, const int& gran_k,
    const int& num_dispatch_warps, const int& num_epilogue_warps,
    const MmaKind& mma_kind,
    const weave::WeaveKnobs& knobs,
    const MegaMoECodegen& codegen = MegaMoECodegen{},
    const WeaveLaunchConfig& cfg = WeaveLaunchConfig::startup_env()) {
    constexpr int kSmemAlignment = 1024;
    const int num_mma_elem_bytes = get_num_mma_elem_bytes(mma_kind);

    const int default_accum_stages = 2;
    const int num_epilogue_stages = cfg.get<int>("WEAVE_ACCUM_STAGES", "DG_D3_ACCUM_STAGES", "DG_MEGA_ACCUM_STAGES", default_accum_stages);
    DG_HOST_ASSERT(1 <= num_epilogue_stages and num_epilogue_stages <= 4);
    const int num_tma_store_stages = cfg.get<int>("WEAVE_TMA_STORE_STAGES", "DG_D3_TMA_STORE_STAGES", "DG_MEGA_TMA_STORE_STAGES", 2);
    DG_HOST_ASSERT(1 <= num_tma_store_stages and num_tma_store_stages <= 8);
    const int kNumScheduleStages = cfg.get<int>("WEAVE_SCHED_STAGES", "DG_TUNE_D3_SCHED_STAGES", "DG_D3_SCHED_STAGES", 2);

    const int d2_mode = cfg.get<int>("WEAVE_WARP_SPLIT_MODE", "DG_TUNE_D2_MODE", "DG_ISOLATED_D2_MODE", 0);
    const int d2_reg_pull_bytes = cfg.get<int>("WEAVE_REG_PULL_BYTES", "DG_TUNE_D2_REG_PULL_BYTES", "DG_ISOLATED_D2_REG_PULL_BYTES", 0);
    const bool d2_all_reg_pull = is_mma_with_sf(mma_kind) and (d2_reg_pull_bytes > 0);
    const bool d2_split_hybrid = is_mma_with_sf(mma_kind) and (not d2_all_reg_pull) and
        ((5 <= d2_mode and d2_mode <= 8) or d2_mode == 14);
    const int num_tma_dispatch_warps =
        d2_all_reg_pull ? 0 : (d2_split_hybrid ? std::min(4, num_dispatch_warps) : num_dispatch_warps);
    const int num_dispatch_barrier_slots =
        d2_all_reg_pull ? 1 : num_tma_dispatch_warps;

    const int d3_overlap_smem = cfg.get<int>("WEAVE_OVERLAP_EXPERT_SMEM", "DG_TUNE_D3_OVERLAP_SMEM", "DG_D3_OVERLAP_EXPERT_SMEM", 0);
    // D7 terms follow the resolved executor (owner/staging/local-dedup knobs or an
    // explicit WEAVE_SCATTER_MODE), exactly as the kernel's SharedStorage does.
    const int d7_smem_alias = codegen.d7_smem_alias;
    const bool d7_handoff_active = is_mma_with_sf(mma_kind) and codegen.d7_handoff_active();
    const bool d7_queue_active = is_mma_with_sf(mma_kind) and codegen.d7_queue_active();

    const int load_block_m = block_m / 2;
    const int smem_expert_count_size = align(
        num_experts * static_cast<int>(sizeof(uint32_t)), kSmemAlignment);
    const int num_smem_pull_bytes = codegen.fused_shared_int7
        ? std::max(num_bytes_per_pull, 5120) : num_bytes_per_pull;
    const int smem_send_buffers_size = (num_tma_dispatch_warps > 0 and num_bytes_per_pull > 0) ? align(
        static_cast<int>(layout::Buffer(layout::Data(num_smem_pull_bytes), num_tma_dispatch_warps, 1).get_num_bytes()),
        kSmemAlignment) : 0;

    int smem_dispatch_size = 0;
    if (d3_overlap_smem != 0 and (not d7_handoff_active or d7_smem_alias == 0)) {
        smem_dispatch_size = std::max(smem_expert_count_size, smem_send_buffers_size);
    } else if (d2_all_reg_pull and d7_handoff_active and d7_smem_alias != 0) {
        smem_dispatch_size = smem_expert_count_size + 8192;
    } else {
        smem_dispatch_size = smem_expert_count_size + smem_send_buffers_size;
    }

    const auto num_epilogue_warpgroups = num_epilogue_warps / 4;
    // Mirrors the kernel's DG_D7_RING_SLOTS: 4 slots for strict comm_only with
    // the register-direct pull, otherwise the 2-slot ping-pong.
    const int d7_ring_slots = (codegen.d7_handoff_wait == 3 and d2_all_reg_pull) ? 4 : 2;
    const int smem_d7_dedicated = (d7_handoff_active and d7_smem_alias == 0)
        ? (d7_ring_slots * num_epilogue_warpgroups * ((codegen.d7_handoff_wait == 3 and not d2_all_reg_pull) ? 8 : 16) * 256)
        : 0;

    const int l1_out_block_n = is_mma_with_sf(mma_kind) ? 64 : (block_n / 2);
    const int l2_out_block_n = is_mma_with_sf(mma_kind) ? ((block_n == 64) ? 64 : 128) : block_n;
    const int smem_cd_l1 = num_epilogue_warpgroups * store_block_m_l1 * l1_out_block_n * num_tma_store_stages * num_mma_elem_bytes;
    const int smem_cd_l2 = num_epilogue_warpgroups * store_block_m_l2 * l2_out_block_n * static_cast<int>(sizeof(nv_bfloat16));
    const int smem_cd = align(std::max(smem_cd_l1, smem_cd_l2), kSmemAlignment);

    const int smem_task_info = kNumScheduleStages * static_cast<int>(sizeof(sched::TaskInfo<true>));
    const int smem_barriers = (num_dispatch_barrier_slots + num_epilogue_stages * 2 + 2 + num_epilogue_warps * 2 + kNumScheduleStages * 2) * 8;
    const int smem_amax_reduction = is_mma_with_sf(mma_kind) ?
        store_block_m_l1 * num_epilogue_warps * static_cast<int>(sizeof(float)) : 0;

    const int smem_d2_meta = (is_mma_with_sf(mma_kind) and d2_mode >= 1) ? 8 : 0;
    // Handoff: scatter_jobs[2] + 4 barriers + epi_scatter_mode[4] + dispatch_pull_done.
    // Queue: dispatch_pull_done only (padded to 16 B).
    const int smem_d7_meta = d7_handoff_active ? (32 * d7_ring_slots + 32) : (d7_queue_active ? 16 : 0);
    // The kernel compiles its CTA-0 PolicyDecision block iff WEAVE_RUNTIME_POLICY
    // (explicit sm0_stream_sched, reduce_warps, or WEAVE_CTA0_ENABLE=1); plan
    // SMEM from weave_knobs::runtime_policy_enabled(knobs) so host and device match.
    const int smem_weave_policy = weave_knobs::runtime_policy_enabled(knobs, cfg)
        ? align(static_cast<int>(sizeof(weave::PolicyDecision)) + 5 * static_cast<int>(sizeof(uint32_t)), 16)
        : 0;
    const int smem_tmem_ptr = 4 + smem_d2_meta + smem_d7_meta;

    const int smem_sfa_per_stage = is_mma_with_sf(mma_kind) ? sf_block_m * (block_k / gran_k) : 0;
    const int smem_sfb_per_stage = is_mma_with_sf(mma_kind) ? sf_block_n * (block_k / gran_k) : 0;
    const int smem_a_size_per_stage = load_block_m * block_k * num_mma_elem_bytes;
    const int smem_b_size_per_stage = block_n * block_k * num_mma_elem_bytes;
    DG_HOST_ASSERT(smem_a_size_per_stage % kSmemAlignment == 0);
    DG_HOST_ASSERT(smem_b_size_per_stage % kSmemAlignment == 0);
    const int smem_stage_barriers = 2 * 8;
    const int smem_size_per_stage = smem_a_size_per_stage + smem_b_size_per_stage + smem_sfa_per_stage + smem_sfb_per_stage + smem_stage_barriers;

    const int smem_fixed = smem_dispatch_size + smem_d7_dedicated + smem_cd + smem_amax_reduction + smem_barriers +
        smem_task_info + smem_weave_policy + smem_tmem_ptr;

    const int max_num_stages = (smem_capacity - smem_fixed) / smem_size_per_stage;
    DG_HOST_ASSERT(max_num_stages >= 2);
    const int d3_stages = cfg.get<int>("WEAVE_GEMM_STAGES", "DG_TUNE_D3_STAGES", "DG_D3_STAGES", 0);
    // WEAVE_GEMM1_CONFIG / WEAVE_GEMM2_CONFIG STAGES field (launch-wide, both
    // tuples must agree); clamped to the largest legal count like WEAVE_GEMM_STAGES.
    const int tuple_stages1 = weave_knobs::gemm1_config_cfg(cfg).stages;
    const int tuple_stages2 = weave_knobs::gemm2_config_cfg(cfg).stages;
    DG_HOST_ASSERT(tuple_stages1 == 0 or tuple_stages2 == 0 or tuple_stages1 == tuple_stages2);
    const int tuple_stages = tuple_stages1 != 0 ? tuple_stages1 : tuple_stages2;
    const int num_stages = (d3_stages > 0) ? std::min(d3_stages, max_num_stages) :
        (tuple_stages > 0) ? std::min(tuple_stages, max_num_stages) :
        cfg.get<int>("WEAVE_GEMM_STAGES", "DG_MEGA_STAGES", nullptr, max_num_stages);
    DG_HOST_ASSERT(num_stages >= 2);
    DG_HOST_ASSERT(smem_fixed + num_stages * smem_size_per_stage <= smem_capacity);

    return {num_stages, smem_fixed + num_stages * smem_size_per_stage};
}

} // namespace deep_gemm
