    // Initialization
    if constexpr (kRoleMode <= 1) {
    if (warp_idx == 0) {
        if constexpr (MegaMoEPhase::runs_linear1) {
            // Clean expert-count shared memory
            #pragma unroll
            for (uint32_t i = lane_idx; i < kNumExperts; i += 32)
                ptx::st_shared(smem_expert_count + i, 0u);
        }
    } else if (warp_idx == 1) {
        // Init dispatch m-barriers
        #pragma unroll
        for (uint32_t i = lane_idx; i < kNumDispatchWarps; i += 32)
            dispatch_barriers[i]->init(1);
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 2) {
        // Init GEMM full/empty barriers and combine barriers
        if (cute::elect_one_sync()) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumStages; ++ i) {
                // Producer arrivals: A(+SFA) + B.
                full_barriers[i]->init(2);
                empty_barriers[i]->init(kWeaveSm90Mcast * kNumEpilogueWarps);
            }
            if constexpr (MegaMoEPhase::runs_linear2) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumEpilogueWarps * 2; ++ i)
                    combine_barriers[i]->init(1);
            }
            if constexpr (kWeaveSm90DynSched) {
                #pragma unroll
                for (uint32_t i = 0; i < 8; ++ i) {
                    dyn_ready_barriers[i]->init(1);
                    dyn_free_barriers[i]->init(
                        kWeaveSm90Mcast == 2u ? (3u + 2u * kNumEpilogueWarps) : (1u + kNumEpilogueWarps));
                }
            }
            if constexpr (kTailFuseMax > 0u) {
                tail_empty_barriers[0]->init(kNumEpilogueWarps);
                tail_empty_barriers[1]->init(kNumEpilogueWarps);
            }
            if constexpr (kScatDispActive) {
                scat_ready_bar->init(kNumEpilogueWarps);
                scat_free_bar->init(kNumScatWarps);
                // The streaming Reduce warps read the terminate flag without
                // joining the scatter barrier, so it must start defined.
                if constexpr (kSmemStreamCombineActive) {
                    ptx::st_shared(scat_meta_ptr, 0u, 0u, 0u, 0u);
                }
            }
        }
        cutlass::arch::fence_barrier_init();
    }
    if constexpr (kWeaveSm90Mcast == 2u) {
        comm::cluster_sync_with_relaxed_arrive();
    } else {
        __syncthreads();
    }
    SM90_MOE_PROF_AFTER_CTA_INIT(MegaMoEPhase, sm_idx, thread_idx);
    if constexpr (kNeedCta0Policy and kGridFreeNotify) {
        // Policy-epoch entry handshake (replaces the ordering the removed Notify
        // grid_sync used to give): every thread of this CTA has read
        // weave_epoch_base before the CTA barrier above, so one release
        // increment per CTA tells CTA 0 that this SM can no longer observe this
        // launch's publish as its base.  CTA 0 waits for kNumSMs increments
        // before publishing (sole consumer, single counter, no grid barrier).
        if (threadIdx.x == 0u)
            asm volatile("red.release.gpu.global.add.u32 [%0], 1;"
                         :: "l"(workspace.get_weave_entry_count_ptr()) : "memory");
    }
    }

    // Scheduler (cluster=1)
    auto scheduler = sched::SM90MegaMoESchedulerAdapter<
        BLOCK_M, BLOCK_N, BLOCK_K,
        L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K,
        kNumExpertsPerRank, kNumExpertsPerWave, kNumSMs, kNumRanks,
        MegaMoEPhase::l2_nmajor_schedule,
        MegaMoEPhase::l1_nmajor_schedule>(workspace);

    // Pipeline state shared by TMA loaders and math warpgroups
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    // Intra-SM barrier indices (mirroring SM100)
    constexpr uint32_t kDispatchBarrierIdx              = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx  = 1;
    constexpr uint32_t kEpilogueFullBarrierIdx          = 2;
    constexpr uint32_t kEpilogueWGBarrierStartIdx       = 3;
    // All-warp tail Combine rendezvous (indices 3..6 are the per-WG epilogue
    // barriers, 7 is unused). CTA-local only: on the SMEM streaming engine every
    // warp meets here at the tail entry and exit (no grid / NVLink barrier
    // precedes it), so the ready-gated Combine runs on Dispatch + TMA-A/B + idle
    // frontend + all WGs.
    constexpr uint32_t kAllWarpCombineBarrierIdx        = 8;

    // Cross-rank NVLink barrier tags
    constexpr uint32_t kBeforeDispatchPullBarrierTag    = 1;
    constexpr uint32_t kBeforeCombineReduceBarrierTag   = 2;
    constexpr uint32_t kAfterWorkspaceCleanBarrierTag   = 3;

    // Register allocations keep each launch within Hopper's quantized CTA launch grant.
    constexpr uint32_t kNumCTAThreads =
        kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads;
    // Every CTA warp joins the all-idle tail Combine: Dispatch warps first,
    // then the GEMM TMA / idle frontend warps, then all Math/Epilogue warps.
    constexpr uint32_t kAllCombWarpsPerSM = kNumCTAThreads / 32u;
    // Streaming-Combine item space on the SMEM engine: one item = one BLOCK_N
    // hidden-column block of one token, i.e. exactly the unit the comm warps
    // scatter.  Readiness is therefore per (token, column block) -- a top-k row
    // unlocks its slice of y as soon as that slice lands, without waiting for the
    // row's other column blocks -- and a claimer keeps kStreamVecsPerLane uint4
    // loads plus 4*kStreamVecsPerLane FP32x2 accumulators live.  Items are claimed
    // through a per-token bitmask, so the mid-kernel Reduce warps, the epilogue
    // warps and the whole-CTA tail pass share one partition without ever writing
    // the same y element twice.
    // v12: an item is kStreamItemCols = max(BLOCK_N, 256) hidden columns.  With the
    // non-swap BLOCK_N = 128 tile (BLOCK_M = 128) one item spans two scatter column
    // blocks, so a top-k row lands an item in kStreamTilesPerItem = 2 arrivals and
    // the Reduce keeps whole-warp 256-column uint4 vectors (one per lane).
    constexpr uint32_t kStreamItemCols = BLOCK_N >= 256u ? BLOCK_N : 256u;
    constexpr uint32_t kStreamTilesPerItem = kStreamItemCols / BLOCK_N;
    constexpr uint32_t kStreamRowBlocks = kHidden / kStreamItemCols;
    constexpr uint32_t kStreamSubChunks = kStreamRowBlocks;
    constexpr uint32_t kStreamVecsPerLane = kStreamItemCols / 256u;
    constexpr uint32_t kStreamParticipants = kNumSMs * kAllCombWarpsPerSM;
    constexpr uint32_t kSmemCombChunk = static_cast<uint32_t>(WEAVE_SMEM_COMB_CHUNK);
    // COMBINE_SYNC_CHUNK=0: the documented "global barrier" form -- no middle
    // streaming Reduce; the ready-gated tail reduces every item.
    constexpr bool kStreamMidOff = kSmemCombChunk == 0u;
    constexpr bool kStreamColMajor = (kSmemCombChunk != 0u) and (kSmemCombChunk != 0xFFFFFFFFu);
    DG_STATIC_ASSERT((not kStreamColMajor) or kSmemCombChunk <= 128u,
                     "WEAVE_COMBINE_SYNC_CHUNK on the SMEM engine must be <= 128 tokens");
    DG_STATIC_ASSERT((not kSmemStreamCombineActive) or
                     (kHidden % kStreamItemCols == 0u and (BLOCK_N % 256u == 0u or BLOCK_N == 128u) and
                      kStreamRowBlocks > 0u and kStreamRowBlocks <= 32u),
                     "Streaming Combine needs BLOCK_N of 128 or a 256-multiple and <= 32 items per token");
    constexpr uint32_t kLaunchRegisterGrantUpperBound =
        (65536u / kNumCTAThreads / 8u) * 8u * kNumCTAThreads;
    constexpr bool kCompactFrontendWarpgroup = (kNumMMANonEpilogueWarps == 2);
    constexpr bool kSingleFrontendWarpgroup =
        (kNumDispatchThreads == 64 and kNumNonEpilogueThreads == 64);
    constexpr bool kWeaveSm90BoostFrontendRegs =
        kWeaveSm90UseExpertCache or kWeaveSm90FastPull or kWeaveSm90DedupDisp or
        kWeaveSm90FastSwapEpi or kWeaveSm90FastSwapL2 or kWeaveSm90FastClean or kWeaveSm90RegComb;
    constexpr bool kWeaveSm90Boost2Wg4W =
        (kNumEpilogueThreads == 256u) and (kNumDispatchWarps == 4u) and
        (kNumNonEpilogueThreads == 128u) and kWeaveSm90BoostFrontendRegs;
    constexpr bool kWeaveSm90TailFuse24Regs = kWeaveSm90Boost2Wg4W and (kTailFuseMax > 0u) and (kTailFuseMax <= 24u);
    constexpr bool kWeaveSm90TailFuse32Regs = kWeaveSm90Boost2Wg4W and (kTailFuseMax > 24u);
    constexpr uint32_t kDefaultDispatchRegisters =
        kNumEpilogueThreads == 512
            ? (kNumCTAThreads > 640u ? 24u : 32u)
            : ((kNumDispatchThreads == 192)
                   ? 56u
                   : ((kNumDispatchWarps >= 8u)
                          ? (kWeaveSm90DedupDispReq ? 56u : 48u)
                          : ((kWeaveSm90BoostFrontendRegs and kSingleFrontendWarpgroup) ? 72u :
                             (kWeaveSm90TailFuse32Regs ? 40u :
                              (kWeaveSm90TailFuse24Regs ? 56u :
                               (kWeaveSm90Boost2Wg4W ? 64u :
                                (kWeaveSm90BoostFrontendRegs ? 56u : 48u)))))));
#if defined(SM90_MOE_FRONT_REGS) && (SM90_MOE_FRONT_REGS > 0)
    constexpr uint32_t kNumDispatchRegisters = static_cast<uint32_t>(SM90_MOE_FRONT_REGS);
#else
    constexpr uint32_t kNumDispatchRegisters = kDefaultDispatchRegisters;
#endif
    constexpr uint32_t kDefaultNonEpilogueRegisters = kCompactFrontendWarpgroup
        ? kNumDispatchRegisters
        : (kNumEpilogueThreads == 512 ? 24u :
           ((kNumDispatchWarps >= 8u) ? 32u :
            ((kWeaveSm90TailFuse24Regs or kWeaveSm90TailFuse32Regs) ? 40u :
             (kWeaveSm90BoostFrontendRegs ? 32u : 40u))));
#if defined(SM90_MOE_NON_EPI_REGS) && (SM90_MOE_NON_EPI_REGS > 0)
    constexpr uint32_t kNumNonEpilogueRegisters = kCompactFrontendWarpgroup
        ? kNumDispatchRegisters
        : static_cast<uint32_t>(SM90_MOE_NON_EPI_REGS);
#else
    constexpr uint32_t kNumNonEpilogueRegisters = kDefaultNonEpilogueRegisters;
#endif
    // v10: WEAVE_REG_BALANCE=1 raises the front-end warps to 40 registers; on the
    // 4-WG (512 math threads) layout 112 math registers would then overflow the
    // launch grant (512*112 + 128*40 > 640*96), so the math WGs step down to the
    // already-supported 104.  Configurations that fit at 112 are unchanged.
    constexpr bool kMath112Overflows =
        kNumDispatchRegisters * kNumDispatchThreads + kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
        112u * kNumEpilogueThreads > kLaunchRegisterGrantUpperBound;
    constexpr uint32_t kDefaultEpilogueRegisters =
        kNumEpilogueThreads == 512
            ? ((kNumCTAThreads > 640u or kMath112Overflows) ? 104u : 112u)
            : ((kNumDispatchThreads == 192) ? 192u :
               ((kNumDispatchWarps >= 8u) ? (kWeaveSm90DedupDispReq ? 168u : 176u) :
                (kWeaveSm90TailFuse32Regs ? 216u : 208u)));
#if defined(SM90_MOE_MATH_REGS) && (SM90_MOE_MATH_REGS > 0)
    constexpr uint32_t kNumEpilogueRegisters = static_cast<uint32_t>(SM90_MOE_MATH_REGS);
#else
    constexpr uint32_t kNumEpilogueRegisters = kDefaultEpilogueRegisters;
#endif
    DG_STATIC_ASSERT(kNumDispatchRegisters * kNumDispatchThreads +
                     kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
                     kNumEpilogueRegisters * kNumEpilogueThreads <= kLaunchRegisterGrantUpperBound,
                     "Too many registers");

    constexpr uint32_t kDispatchGridSyncIndex = 0;
    constexpr uint32_t kEpilogueGridSyncIndex = 1;
    constexpr uint32_t kPreGemmSyncThreads    = kWeaveSm90UseExpertCache
        ? (kNumDispatchThreads + 64u + kNumEpilogueThreads)
        : (kNumDispatchThreads + kNumEpilogueThreads);

    uint32_t dyn_slot = 0, dyn_phase = 0;
    const auto advance_dyn_ring = [&]() {
        dyn_slot = (dyn_slot + 1u) & 7u;
        dyn_phase ^= (dyn_slot == 0u);
    };
    const auto dsmem_publish_peer_ring = [&](const uint32_t& slot, const uint32_t& peer_val) {
        const uint32_t local_smem_u32 = static_cast<uint32_t>(
            __cvta_generic_to_shared(smem_expert_cache->dyn_tile_ring + slot));
        uint32_t peer_dsmem_u32;
        asm volatile(
            "mapa.shared::cluster.u32 %0, %1, %2;\n"
            "st.shared::cluster.u32 [%0], %3;\n"
            "fence.acq_rel.cluster;\n"
            : "=r"(peer_dsmem_u32)
            : "r"(local_smem_u32), "r"(1u), "r"(peer_val)
            : "memory"
        );
        dyn_ready_barriers[slot]->arrive(1u);
    };

    const auto load_scheduler_from_expert_cache = [&]() {
        #pragma unroll
        for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumExpertsPerRank, 32u); ++ i) {
            const uint32_t e = i * 32u + lane_idx;
            scheduler.stored_num_tokens_per_expert[i] =
                (e < kNumExpertsPerRank) ? smem_expert_cache->recv_tokens[e] : 0u;
        }
        __syncwarp();
    };

