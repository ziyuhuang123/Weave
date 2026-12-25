#pragma once

#include "mega_moe_helpers.hpp"

namespace deep_gemm {

static MegaMoEConfig get_mega_moe_config(
    const int& num_ranks, const int& num_experts, const int& num_experts_per_rank,
    const int& num_max_tokens_per_rank, const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const int& num_ring_tokens,
    const int& num_sf_ring_tokens,
    const MmaKind& mma_kind,
    const int& num_shared_experts = 0,
    const WeaveLaunchConfig& cfg = WeaveLaunchConfig::startup_env()) {

    auto [cluster_size, block_m_auto, store_block_m_l1_auto, store_block_m_l2_auto,
          block_k, num_epilogue_threads] =
        get_block_config_for_mega_moe(
            num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
            num_tokens, mma_kind, hidden, intermediate_hidden, cfg);
    int block_m = block_m_auto;
    int store_block_m_l1 = store_block_m_l1_auto;
    int store_block_m_l2 = store_block_m_l2_auto;

    const auto arch = weave::HardwareArch::B300_SM100;
    const auto precision = mma_kind == MmaKind::BF16
        ? weave::PrecisionMode::BF16 : weave::PrecisionMode::FP8xFP4;
    auto knobs = weave_knobs::from_config(arch, precision, cfg);

    // ---- WEAVE_ADAPT_GEMM_CONFIG / WEAVE_GEMM1_CONFIG / WEAVE_GEMM2_CONFIG ----
    // The whole GEMM config tuple (BM, BN, BK, store_BM_L1, store_BM_L2, smem
    // stages, TMEM pipeline mode, epilogue register stages, setmaxnreg split) is
    // a HOST decision taken once per launch from
    //   (M_expected = num_tokens * num_ranks * num_topk / num_experts, H, I).
    //   * ADAPT_GEMM_CONFIG = 1 (default when unset; legacy alias WEAVE_ADAPT_BM):
    //     the matched tuple from get_block_config_for_mega_moe (BM ladder
    //     {16, 32, 64, 80, 96, 128, 192, 240}, BK 128/256, asymmetric L1/L2
    //     store heights, auto max legal stages, epi reg stages 2 for 80/96/240)
    //     plus the 64/56/192 setmaxnreg rebalance when WEAVE_DEDUP_MODE=1.
    //     It NEVER chops a pool block into device-side sub-tiles: the old
    //     ADAPT_BM per-expert 64/32-row ladder (expert_step_mode / dyn_epi /
    //     dyn_tma_a) re-loaded every expert's weights once per sub-tile and
    //     measured +174..+719 us; it is only reachable through the internal
    //     WEAVE_EXPERT_STEP_MODE diagnostic now.
    //   * ADAPT_GEMM_CONFIG = 0 (and no GEMM1/GEMM2 tuple pinned): one fixed
    //     canonical tuple for every shape: BM=128, BN=128, BK=128, store 32/32,
    //     TMEM mode 200, epi reg stages 1, max legal stages, default setmaxnreg.
    //   * WEAVE_GEMM1_CONFIG / WEAVE_GEMM2_CONFIG pin the per-phase tuple
    //     "BM[:STORE_BM[:BK[:STAGES[:EPI_REG_STAGES]]]]" (legacy aliases
    //     WEAVE_BLOCK_M_L1 / WEAVE_BLOCK_M_L2 = BM only).  Equal BMs with
    //     different store heights (e.g. 96:16 / 96:8) are a clean asymmetric
    //     single-envelope build; different BMs keep the legacy decoupled
    //     max(L1, L2) envelope.
    const int adapt_gemm_config = weave_knobs::adapt_gemm_config_cfg(cfg);
    const auto gemm1_cfg = weave_knobs::gemm1_config_cfg(cfg);
    const auto gemm2_cfg = weave_knobs::gemm2_config_cfg(cfg);
    const bool fixed_gemm_tuple = adapt_gemm_config == 0 and not gemm1_cfg.set and not gemm2_cfg.set;
    const auto tuple_field = [](const int a, const int b, const char* what) {
        if (a != 0 and b != 0 and a != b) {
            printf("WEAVE_GEMM1_CONFIG / WEAVE_GEMM2_CONFIG disagree on the launch-wide %s (%d vs %d)\n", what, a, b);
            DG_HOST_ASSERT(false and "GEMM1/GEMM2 tuples disagree on a launch-wide field");
        }
        return a != 0 ? a : b;
    };
    const int tuple_bk = tuple_field(gemm1_cfg.bk, gemm2_cfg.bk, "BK");
    const int tuple_epi = tuple_field(gemm1_cfg.epi_reg_stages, gemm2_cfg.epi_reg_stages, "EPI_REG_STAGES");
    const bool epi_reg_env_set = cfg.is_set("WEAVE_EPI_REG_STAGES");
    const bool reg_balance_env_set = cfg.is_set("WEAVE_REG_BALANCE");
    if (fixed_gemm_tuple) {
        block_m = 128;
        store_block_m_l1 = store_block_m_l2 = 32;
        block_k = 128 / get_num_mma_elem_bytes(mma_kind);
        if (not epi_reg_env_set)
            knobs.epi_reg_stages = 1u;
        if (knobs.tmem_pipeline_mode == 0u)
            knobs.tmem_pipeline_mode = 200u;
    } else {
        if (tuple_bk > 0)
            block_k = tuple_bk / get_num_mma_elem_bytes(mma_kind);
        if (tuple_epi > 0 and not epi_reg_env_set)
            knobs.epi_reg_stages = static_cast<uint32_t>(tuple_epi);
        // Adaptive setmaxnreg fold: the dedup pull path (WEAVE_DEDUP_MODE=1)
        // keeps few live registers in the comm / TMA warps, so the 64/56/192
        // split (measured -37.1 us at Qwen3.5-35B S=16384) is the matched
        // choice.  An explicit WEAVE_REG_BALANCE still pins it.
        if (not reg_balance_env_set and adapt_gemm_config != 0 and mma_kind == MmaKind::MXFP8FP4 and
            knobs.dedup_mode == 1u)
            knobs.reg_balance = 1u;
    }
    // Per-GEMM envelopes: when L1 and L2 request distinct block_m profiles,
    // compile the CTA envelope at max(L1, L2) and bind each phase's synchronous
    // store height (store_block_m_l1 vs store_block_m_l2) and dynamic TMA/epi
    // sub-tile heights independently from its own profile.
    const int req_bm_l1 = knobs.block_m_l1 != 0u ? static_cast<int>(knobs.block_m_l1) : 0;
    const int req_bm_l2 = knobs.block_m_l2 != 0u ? static_cast<int>(knobs.block_m_l2) : 0;
    int block_m_resolved = (req_bm_l1 > 0 and req_bm_l2 > 0)
        ? std::max(req_bm_l1, req_bm_l2)
        : static_cast<int>(weave::resolve_block_m(
              knobs, knobs.block_m_l1, knobs.block_m_l2, static_cast<uint32_t>(block_m)));
    // A fixed 32-row sub-tile inside a larger envelope puts every second tile at
    // an odd 32-row offset, i.e. an odd block-scale TMEM column, which faults
    // with `misaligned address` on SM103 (measured for L1 and L2).  Reject it on
    // the host (the internal per-expert ladder only uses 32-row tiles as single tiles).
    if ((req_bm_l1 == 32 or req_bm_l2 == 32) and block_m_resolved > 32) {
        printf("WEAVE_BLOCK_M_L1/L2=32 inside a %d-row envelope is not supported (odd SF TMEM column)\n",
               block_m_resolved);
        DG_HOST_ASSERT(false and "32-row sub-tiles need a 32-row BLOCK_M envelope");
    }
    block_m = block_m_resolved;
    const int eff_bm_l1 = req_bm_l1 > 0 ? req_bm_l1 : block_m;
    const int eff_bm_l2 = req_bm_l2 > 0 ? req_bm_l2 : block_m;
    if (block_m != block_m_auto or req_bm_l1 != req_bm_l2) {
        const int num_epi_wgs = std::max(1, num_epilogue_threads / 128);
        const bool fp8fp4 = mma_kind == MmaKind::MXFP8FP4;
        auto derive_l1_store = [&](const int bm) {
            return bm <= 16 ? 8 : bm <= 64 ? 16 :
                   (bm == 80 and fp8fp4) ? 8 :
                   (bm == 96 and fp8fp4) ? 16 :
                   bm <= 192 ? 32 :
                   bm == 256 ? 32 : fp8fp4 ? 24 : 40;
        };
        store_block_m_l1 = derive_l1_store(eff_bm_l1);
        store_block_m_l2 = ((eff_bm_l2 == 80 or eff_bm_l2 == 96 or eff_bm_l2 == 240) and fp8fp4)
            ? 8 : derive_l1_store(eff_bm_l2);
        auto fix_divisibility = [&](int s_bm) {
            const int wg_bm = block_m / num_epi_wgs;
            while (s_bm > 8 and (s_bm > wg_bm or wg_bm % s_bm != 0))
                s_bm -= 8;
            return std::max(8, s_bm);
        };
        store_block_m_l1 = fix_divisibility(store_block_m_l1);
        store_block_m_l2 = fix_divisibility(store_block_m_l2);
    }
    if (knobs.store_block_m_l1 != 0u)
        store_block_m_l1 = static_cast<int>(knobs.store_block_m_l1);
    if (knobs.store_block_m_l2 != 0u)
        store_block_m_l2 = static_cast<int>(knobs.store_block_m_l2);

    // ---- Single-source codegen resolution --------------------------------------
    // Everything below is consumed verbatim by the JIT generator (macros and the
    // kernel signature), the SMEM planner and the TMA-descriptor builder.
    MegaMoECodegen codegen;
    const bool decoupled_l1_l2_bm = req_bm_l1 > 0 and req_bm_l2 > 0 and req_bm_l1 != req_bm_l2;
    if (mma_kind == MmaKind::MXFP8FP4) {
        // D7 executor.  Local dedup is epilogue-owned (mode 2) when the epilogue
        // explicitly owns the scatter, otherwise comm-owned with the HBM queue (mode 3).
        const int derived_scatter_mode =
            knobs.scatter_owner == 0u ? 0 : (knobs.scatter_staging == 2u ? 3 : 1);
        codegen.d7_scatter_mode = cfg.get<int>(
            "WEAVE_SCATTER_MODE", "DG_ISOLATED_D7_SCATTER", "DG_TUNE_D7_SCATTER_MODE", derived_scatter_mode);
        if (knobs.local_scatter_dedup != 0u)
            codegen.d7_scatter_mode = knobs.scatter_owner == 0u ? 2 : 3;
        DG_HOST_ASSERT(codegen.d7_scatter_mode >= 0 and codegen.d7_scatter_mode <= 3);
        codegen.d7_handoff_wait = cfg.get<int>("WEAVE_SCATTER_HANDOFF_WAIT", "DG_TUNE_D7_HANDOFF_WAIT", nullptr,
                                               codegen.d7_scatter_mode == 1 ? 3 : 1);
        codegen.d7_smem_alias = cfg.get<int>("WEAVE_SCATTER_SMEM_ALIAS", "DG_TUNE_D7_SMEM_ALIAS", nullptr,
                                             (codegen.d7_scatter_mode == 1 and codegen.d7_handoff_wait == 3) ? 0 : 1);
        if (codegen.d7_scatter_mode == 1) {
            DG_HOST_ASSERT(codegen.d7_handoff_wait >= 1 and codegen.d7_handoff_wait <= 3);
            DG_HOST_ASSERT(codegen.d7_handoff_wait != 3 or codegen.d7_smem_alias == 0);
        }
        if (codegen.d7_scatter_mode == 1 and codegen.d7_handoff_wait == 3) {
            const int public_dedup = cfg.get_single<int>("WEAVE_DEDUP_MODE", -1);
            const int d5_dedup = (public_dedup >= 0)
                ? (public_dedup == 1 ? 2 : 0)
                : cfg.get<int>("DG_TUNE_D5_DEDUP", "DG_ISOLATED_D5_DEDUP", nullptr, 0);
            if (d5_dedup == 2) {
                printf("WEAVE_SCATTER_OWNER=comm_only: WEAVE_DEDUP_MODE=1 falls back to handoff wait 2\n");
                codegen.d7_handoff_wait = 2;
            }
        }

        // D3 dynamic epilogue: decoupled L1/L2 tiles need 8-row granular stores.
        codegen.dyn_epi = cfg.get<int>(
            "WEAVE_DYN_EPILOGUE", "DG_TUNE_D3_DYN_EPI", "DG_D3_DYN_EPI", decoupled_l1_l2_bm ? 2 : 0);
        DG_HOST_ASSERT(codegen.dyn_epi >= 0 and codegen.dyn_epi <= 2);
        codegen.dyn_tma_a = cfg.get<int>(
            "WEAVE_DYN_TMA_A", "DG_TUNE_D3_DYN_TMA_A", "DG_D3_DYN_TMA_A",
            (decoupled_l1_l2_bm and codegen.dyn_epi == 2) ? 2 : 0);
        DG_HOST_ASSERT(codegen.dyn_tma_a >= 0 and codegen.dyn_tma_a <= 2);
        codegen.has_extra_tmas = (codegen.dyn_epi == 2) or (codegen.dyn_tma_a > 0);
        codegen.expert_step_mode = cfg.get<int>(
            "WEAVE_EXPERT_STEP_MODE", "DG_TUNE_D3_EXPERT_STEP_MODE", "DG_D3_EXPERT_STEP_MODE", 0);

        // D6 fine-grained combine (COMBINE_SYNC_CHUNK -> N-tile group size).
        const int chunk_to_d6_g = (knobs.combine_sync_chunk >= 896u) ? 56 :
                                  ((knobs.combine_sync_chunk >= 128u) ? 8 :
                                  ((knobs.combine_sync_chunk >= 64u) ? 4 :
                                  ((knobs.combine_sync_chunk >= 32u) ? 2 :
                                  ((knobs.combine_sync_chunk >= 16u) ? 1 : 0))));
        const int auto_d6_g = (chunk_to_d6_g > 0) ? chunk_to_d6_g :
                              ((knobs.early_stream_reduce != 0u or knobs.reduce_warps > 0u) ? 2 : 0);
        codegen.d6_g = cfg.get<int>("WEAVE_COMBINE_GROUP_TILES", "DG_TUNE_D6_G", "DG_ISOLATED_D6_G", auto_d6_g);
        const int default_d6_rw = (knobs.reduce_warps == 0u) ? 16 : 0;
        codegen.d6_rw = cfg.get<int>(
            "WEAVE_COMBINE_REDUCE_WARPS", "DG_TUNE_D6_REDUCE_WARPS", "DG_ISOLATED_D6_REDUCE_WARPS", default_d6_rw);
    }

    // Fused SharedLinear2 + INT7 request.  This is a pure function of the
    // existing 21-knob preset; the block/thread shape is checked below once the
    // resolved layout is known (a non-matching shape falls back losslessly).
    const bool fused_shared_int7_requested =
        knobs.combine_sync_chunk == 64u and knobs.reduce_warps == 0u and
        knobs.scatter_owner == 0u and knobs.scatter_staging == 0u and
        knobs.local_scatter_dedup == 0u and knobs.early_stream_reduce == 0u and
        knobs.epi_reg_stages == 1u and
        knobs.block_m_l1 == 0u and knobs.block_m_l2 == 0u and
        knobs.store_block_m_l1 == 0u and knobs.store_block_m_l2 == 0u and
        codegen.dyn_epi == 0 and codegen.dyn_tma_a == 0 and
        codegen.d7_scatter_mode == 0 and codegen.expert_step_mode == 0;

    // Per-phase / per-expert sub-tiling envelope (see sched::TaskInfo::get_m_row_offset).
    // On SM100/SM103 block-scaled MMA, each sub-tile reads token scale factors at
    // TMEM column `base + row_offset / 32`, and an odd SF TMEM column (`row_offset % 64 != 0`,
    // e.g. 32x* or 96x192/192x96) faults with `misaligned address`.  Require the smaller
    // tile to be a multiple of 64 and divide the larger tile.
    if (decoupled_l1_l2_bm) {
        const int lo = std::min(req_bm_l1, req_bm_l2), hi = std::max(req_bm_l1, req_bm_l2);
        if (mma_kind != MmaKind::MXFP8FP4 or hi % lo != 0 or lo % 64 != 0) {
            printf("WEAVE_BLOCK_M_L1=%d / WEAVE_BLOCK_M_L2=%d: decoupled tiles need FP8xFP4, a 64-row "
                   "multiple for the smaller tile (even SF TMEM column), and the smaller tile dividing "
                   "the larger one\n", req_bm_l1, req_bm_l2);
            DG_HOST_ASSERT(false and "unsupported decoupled WEAVE_BLOCK_M_L1/L2 pair");
        }
    }
    if (knobs.epi_reg_stages >= 2u and codegen.dyn_epi != 0) {
        printf("WEAVE_EPI_REG_STAGES=%u requires a static epilogue and cannot be combined with "
               "decoupled GEMM1/GEMM2 BLOCK_M or dynamic epilogue\n", knobs.epi_reg_stages);
        DG_HOST_ASSERT(false and "WEAVE_EPI_REG_STAGES>=2 incompatible with dynamic epilogue");
    }
    const bool sub_tile_l2 = codegen.expert_step_mode > 0 or (decoupled_l1_l2_bm and req_bm_l2 < block_m);
    if (codegen.expert_step_mode > 0 or decoupled_l1_l2_bm) {
        if (block_m % 32 != 0) {
            printf("WEAVE_ADAPT_BM / decoupled BLOCK_M_L1/L2 need a 32-row aligned BLOCK_M envelope (got %d)\n", block_m);
            DG_HOST_ASSERT(false and "unsupported sub-tiled BLOCK_M envelope");
        }
        // Sub-tiling is implemented on the default scheduler path only.
        DG_HOST_ASSERT(cfg.get<int>("WEAVE_READY_GROUP_SIZE", "DG_TUNE_D1_G", "DG_ISOLATED_D1_G", 0) == 0);
        DG_HOST_ASSERT(cfg.get_single<int>("WEAVE_DEDUP_MODE", 0) == 0);
        DG_HOST_ASSERT(weave_knobs::named_cfg(cfg, "WEAVE_READY_QUEUE", {"formula", "sm0_fifo"},
                       cfg.get<int>("DG_TUNE_D4_READYQ", "DG_ISOLATED_D4_READYQ", nullptr, 0)) == 0);
        DG_HOST_ASSERT(cfg.get<int>("WEAVE_EXPERTS_PER_WAVE", "DG_TUNE_D4_EPW", "DG_ISOLATED_D4_EPW", 0) == 0);
        DG_HOST_ASSERT(cfg.get<int>("WEAVE_STATIC_EXPERT_ORDER", "DG_TUNE_D4_STATIC", "DG_ISOLATED_D4_STATIC", 0) == 0);
    }
    if (sub_tile_l2 and codegen.d6_g > 1) {
        printf("WEAVE_COMBINE_SYNC_CHUNK > 16 counts N tiles per pool block and cannot be combined with "
               "sub-tiled GEMM2 tasks (WEAVE_ADAPT_BM=1 or WEAVE_BLOCK_M_L2 < WEAVE_BLOCK_M_L1)\n");
        DG_HOST_ASSERT(false and "unsupported COMBINE_SYNC_CHUNK with sub-tiled GEMM2");
    }

    // Effective store heights, exactly as the kernel derives STORE_BLOCK_M and
    // STORE_BLOCK_M_L2: dyn-epi 2 forces 16-row stores, any dyn-epi shares the L1
    // height with L2, and a static store never exceeds the rows of one warpgroup.
    {
        const int wg_block_m = block_m / std::max(1, num_epilogue_threads / 128);
        if (codegen.dyn_epi == 2) {
            store_block_m_l1 = 16;
        } else {
            store_block_m_l1 = std::min(store_block_m_l1, wg_block_m);
        }
        store_block_m_l2 = codegen.dyn_epi > 0 ? store_block_m_l1 : std::min(store_block_m_l2, wg_block_m);
    }

    int block_n = 128;
    const int d3_bn = cfg.get<int>("WEAVE_BLOCK_N", "DG_TUNE_D3_BN", "DG_D3_BN", 0);
    if (d3_bn > 0) {
        block_n = d3_bn;
        DG_HOST_ASSERT(block_n == 64 or block_n == 128 or block_n == 256);
    }

    const int load_block_m = block_m / 2;
    const int load_block_n = block_n;
    const auto [sf_block_m, sf_block_n] = is_mma_with_sf(mma_kind) ?
        SM100ArchSpec::get_sf_uttcp_aligned_block_sizes(block_m, block_n, MmaKind::MXFP8FP4) : std::pair(0, 0);
    const int swizzle_acts_mode = 128;
    const int swizzle_weights_mode = 128;
    const int gran_k = 32;

    // Thread layout (Axis 2 D2 & Axis 7 D7)
    const int d2_mode = cfg.get<int>("WEAVE_WARP_SPLIT_MODE", "DG_TUNE_D2_MODE", "DG_ISOLATED_D2_MODE", 0);
    const int d7_warps = cfg.get<int>("WEAVE_SCATTER_WARPS", "DG_TUNE_D7_WARPS", "DG_TUNE_D7_SCATTER_WARPS", cfg.get_single<int>("DG_SCATTER_WARPS", 0));
    const uint32_t dispatch_warps = weave::resolve_dispatch_warps(knobs, 4u);
    DG_HOST_ASSERT(dispatch_warps == 4u or dispatch_warps == 8u);
    int num_dispatch_threads = static_cast<int>(dispatch_warps) * 32;
    if (knobs.dispatch_warps == 0u)
        num_dispatch_threads = cfg.get<int>("WEAVE_DISPATCH_THREADS", "DG_MEGA_DISPATCH_THREADS", nullptr, num_dispatch_threads);
    // WEAVE_SCATTER_WARPS is an alias of the dispatch (comm) warp count; reject a
    // contradicting WEAVE_DISPATCH_WARPS instead of silently overriding it.
    if (d7_warps > 0 and knobs.dispatch_warps != 0u and static_cast<uint32_t>(d7_warps) != knobs.dispatch_warps) {
        printf("WEAVE_SCATTER_WARPS=%d contradicts WEAVE_DISPATCH_WARPS=%u (scatter runs on the dispatch warps)\n",
               d7_warps, knobs.dispatch_warps);
        DG_HOST_ASSERT(false and "WEAVE_SCATTER_WARPS != WEAVE_DISPATCH_WARPS");
    }
    if (d7_warps > 0)
        num_dispatch_threads = d7_warps * 32;
    if ((2 <= d2_mode and d2_mode <= 8) or (11 <= d2_mode and d2_mode <= 15))
        num_dispatch_threads = 256;
    DG_HOST_ASSERT(num_dispatch_threads != 192 and
                   (num_dispatch_threads == 128 or num_dispatch_threads == 256));
    const int num_non_epilogue_threads = cfg.get<int>("WEAVE_NON_EPILOGUE_THREADS", "DG_MEGA_NON_EPILOGUE_THREADS", nullptr, 128);

    // The fused-shared INT7 path needs the final dispatch thread count, so it is decided only after
    // the D2/D7 thread layout above (it was read before its declaration).
    codegen.fused_shared_int7 = fused_shared_int7_requested and mma_kind == MmaKind::MXFP8FP4 and
        num_shared_experts == 1 and hidden % 256 == 0 and block_n == 128 and
        block_m == 240 and store_block_m_l2 == 8 and num_epilogue_threads == 256 and
        num_dispatch_threads == 128 and num_topk <= 8;
    if (codegen.fused_shared_int7) {
        // The fused tail SharedLinear2 epilogue replaces the D6/final combine.
        codegen.d6_g = 0;
        codegen.d6_rw = 0;
    }

    // Pull bytes (Axis 2 D2 & Axis 3 D3)
    const int kPullThreshold = is_mma_with_sf(mma_kind) ? 8192 : 4096;
    int num_bytes_per_pull = hidden * get_num_mma_elem_bytes(mma_kind);
    while (num_bytes_per_pull > kPullThreshold) {
        DG_HOST_ASSERT(num_bytes_per_pull % 2 == 0);
        num_bytes_per_pull /= 2;
    }
    if ((2 <= d2_mode and d2_mode <= 4) or (11 <= d2_mode and d2_mode <= 13)) {
        num_bytes_per_pull = 2048;
    }
    const int d2_reg_pull_bytes = cfg.get<int>("WEAVE_REG_PULL_BYTES", "DG_TUNE_D2_REG_PULL_BYTES", "DG_ISOLATED_D2_REG_PULL_BYTES", 0);
    if (d2_reg_pull_bytes > 0) {
        num_bytes_per_pull = d2_reg_pull_bytes;
    }
    num_bytes_per_pull = cfg.get<int>("WEAVE_NUM_BYTES_PER_PULL", "DG_MEGA_NUM_BYTES_PER_PULL", nullptr, num_bytes_per_pull);
    DG_HOST_ASSERT(num_bytes_per_pull > 0);
    DG_HOST_ASSERT(hidden * get_num_mma_elem_bytes(mma_kind) % num_bytes_per_pull == 0);

    // Verify the allocated symmetric ring accommodates the resolved BLOCK_M(s).
    DG_HOST_ASSERT(num_ring_tokens > 0 and num_ring_tokens % block_m == 0);
    if (is_mma_with_sf(mma_kind)) {
        DG_HOST_ASSERT(layout::get_num_sf_ring_tokens(num_ring_tokens, block_m) <= num_sf_ring_tokens);
    }
    if (decoupled_l1_l2_bm) {
        DG_HOST_ASSERT(num_ring_tokens % req_bm_l1 == 0 and num_ring_tokens % req_bm_l2 == 0);
        if (is_mma_with_sf(mma_kind)) {
            DG_HOST_ASSERT(layout::get_num_sf_ring_tokens(num_ring_tokens, req_bm_l1) <= num_sf_ring_tokens);
            DG_HOST_ASSERT(layout::get_num_sf_ring_tokens(num_ring_tokens, req_bm_l2) <= num_sf_ring_tokens);
        }
    }

    // Pipeline
    auto [num_stages, smem_size] = get_pipeline_config_for_mega_moe(
        SM100ArchSpec::smem_capacity,
        num_experts, hidden,
        block_m, block_n, block_k, num_bytes_per_pull, store_block_m_l1, store_block_m_l2,
        sf_block_m, sf_block_n, gran_k,
        num_dispatch_threads / 32, num_epilogue_threads / 32,
        mma_kind, knobs, codegen, cfg);

    const auto config = MegaMoEConfig {
        block_m, block_n, block_k,
        load_block_m, load_block_n, store_block_m_l1, store_block_m_l2,
        sf_block_m, sf_block_n,
        num_ring_tokens, is_mma_with_sf(mma_kind) ? num_sf_ring_tokens : 0,
        swizzle_acts_mode, swizzle_weights_mode,
        num_stages, smem_size,
        num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads,
        num_bytes_per_pull,
        knobs,
        weave_knobs::resolve_tmem_pipeline_mode(knobs, static_cast<uint32_t>(block_m)),
        codegen
    };

    if (get_env<int>("WEAVE_JIT_DEBUG") or get_env<int>("WEAVE_PRINT_CONFIGS")) {
        const auto key = fmt::format(
            "MegaMoEConfig(num_ranks={}, num_experts={}, hidden={}, intermediate_hidden={}, num_max_tokens_per_rank={}, num_tokens={}, num_topk={})",
            num_ranks, num_experts, hidden, intermediate_hidden, num_max_tokens_per_rank, num_tokens, num_topk);
        static std::unordered_set<std::string> printed;
        if (printed.count(key) == 0) {
            std::cout << key << ": " << config << std::endl;
            printed.insert(key);
        }
    }
    return config;
}

} // namespace deep_gemm
