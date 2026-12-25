#if defined(SM90_MOE_COMPACT_NOTIFY) && SM90_MOE_COMPACT_NOTIFY
    constexpr bool kWeaveSm90CompactNotify = true;
#else
    constexpr bool kWeaveSm90CompactNotify = false;
#endif
#if defined(SM90_MOE_HOT_COLD_L1) && (SM90_MOE_HOT_COLD_L1 > 0)
    constexpr int kWeaveSm90HotColdMode = SM90_MOE_HOT_COLD_L1;
#else
    constexpr int kWeaveSm90HotColdMode = 0;
#endif
    // Warp-local bitonic permutation: one warp holds kNumExpertsPerRank keys in
    // registers, kWeaveSm90HotColdKeys of them per lane, laid out contiguously per lane
    // so a compare distance below kWeaveSm90HotColdKeys stays inside the lane.
    constexpr uint32_t kWeaveSm90HotColdKeys =
        kNumExpertsPerRank >= 32u ? (kNumExpertsPerRank / 32u) : 1u;
    constexpr bool kWeaveSm90HotColdSortable =
        (kNumExpertsPerRank == 32u * kWeaveSm90HotColdKeys) and
        (kWeaveSm90HotColdKeys == 1u or kWeaveSm90HotColdKeys == 2u or kWeaveSm90HotColdKeys == 4u) and
        ((kNumExpertsPerRank & (kNumExpertsPerRank - 1u)) == 0u);
    constexpr bool kWeaveSm90HotColdActive = (kWeaveSm90HotColdMode > 0) and kWeaveSm90HotColdSortable;
#if defined(SM90_MOE_ALL_IDLE_COMB) && SM90_MOE_ALL_IDLE_COMB
    constexpr bool kWeaveSm90AllIdleCombReq = true;
#else
    constexpr bool kWeaveSm90AllIdleCombReq = false;
#endif
#if (defined(SM90_MOE_DYN_SCHED) && SM90_MOE_DYN_SCHED) || (defined(SM90_MOE_INTERLEAVE_L1_L2) && (SM90_MOE_INTERLEAVE_L1_L2 > 0)) || (defined(SM90_MOE_HOT_COLD_L1) && (SM90_MOE_HOT_COLD_L1 > 0))
    constexpr bool kWeaveSm90DynSched = true;
#else
    constexpr bool kWeaveSm90DynSched = false;
#endif
    constexpr bool kWeaveSm90InterleaveActive =
        (kWeaveSm90InterleaveMode > 0) and MegaMoEPhase::is_fused and kWeaveSm90DynSched;
    // The fused kernel has exactly ONE L1/L2 execution path: the barrier-free
    // K-block-bitmap interleave (modes 5/6/7).  There is no "all L1 ->
    // all-SM grid barrier -> all L2" fallback; the host always emits
    // WEAVE_INTERLEAVE_L1_L2 for a fused launch.
    DG_STATIC_ASSERT(not MegaMoEPhase::is_fused or (kWeaveSm90InterleaveActive and kWeaveSm90KbDepInterleave),
                     "Fused SM90 MegaMoE requires the barrier-free L1<->L2 interleave "
                     "(WEAVE_INTERLEAVE_L1_L2 = 5/6/7 + WEAVE_DYN_SCHED)");
#if defined(SM90_MOE_CACHE_RANK_COUNTS) && SM90_MOE_CACHE_RANK_COUNTS
    constexpr bool kWeaveSm90CacheRankCountsReq = true;
#else
    constexpr bool kWeaveSm90CacheRankCountsReq = false;
#endif
    constexpr bool kWeaveSm90CacheRankCountsSmem =
        kWeaveSm90CacheRankCountsReq and MegaMoEPhase::runs_linear1;
    constexpr bool kWeaveSm90CacheRankCounts =
        kWeaveSm90CacheRankCountsSmem and (kNumMaxTokensPerRank <= 65535u);
    constexpr bool kWeaveSm90UseExpertCache =
        kWeaveSm90CompactNotify or kWeaveSm90DynSched or kWeaveSm90CacheRankCountsSmem;
#if defined(SM90_MOE_ADAPT_BM) && SM90_MOE_ADAPT_BM
    constexpr bool kWeaveSm90AdaptBmReq = true;
#else
    constexpr bool kWeaveSm90AdaptBmReq = false;
#endif
    constexpr bool kWeaveSm90AdaptBm =
        kWeaveSm90AdaptBmReq and kSwapABActive and (BLOCK_M == 64u) and kSplitNWarpgroups and kWeaveSm90UseExpertCache;
    // v10: under hot/cold the GEMM consumes experts in exec_expert[] order, so the
    // Dispatch pull (and the all-warp head) must walk the SAME order, otherwise the
    // first (hottest) GEMM tiles wait for tokens that are pulled last (measured
    // +300 us at S=1024 with the raw-order pull).  Pool slots are per expert
    // (pool_block_offset[e], adaptive BM), so only the visit order changes.
    constexpr bool kPullExecOrder = kWeaveSm90HotColdActive and kWeaveSm90AdaptBm;
#if defined(SM90_MOE_FAST_CLEAN) && SM90_MOE_FAST_CLEAN
    constexpr bool kWeaveSm90FastClean = true;
#else
    constexpr bool kWeaveSm90FastClean = false;
#endif
#if defined(SM90_MOE_STATIC_STRIDE) && SM90_MOE_STATIC_STRIDE
    constexpr bool kWeaveSm90StaticStride = true;
#else
    constexpr bool kWeaveSm90StaticStride = false;
#endif
#if defined(SM90_MOE_MCAST) && (SM90_MOE_MCAST == 2)
    constexpr uint32_t kWeaveSm90Mcast =
        (MegaMoEPhase::is_fused and kWeaveSm90DynSched and (kNumSMs % 2u == 0u) and
         ((L1_SHAPE_N / BLOCK_N) % 2u == 0u) and ((L2_SHAPE_N / BLOCK_N) % 2u == 0u)) ? 2u : 1u;
#else
    constexpr uint32_t kWeaveSm90Mcast = 1u;
#endif

#if defined(SM90_MOE_PIPE_WGMMA) && SM90_MOE_PIPE_WGMMA
    constexpr bool kWeaveSm90PipeWgmma = true;
#else
    constexpr bool kWeaveSm90PipeWgmma = false;
#endif
    constexpr bool kHybridTailEligible =
        (not kSwapABActive) and (BLOCK_M == 64u) and (BLOCK_K == 128u) and
        (WG_BLOCK_M == 64u) and (WG_BLOCK_N == 128u) and kSplitNWarpgroups;
#if defined(SM90_MOE_HYBRID_TAIL) && (SM90_MOE_HYBRID_TAIL > 0)
    constexpr uint32_t kHybridTailMax =
        kHybridTailEligible ? static_cast<uint32_t>(SM90_MOE_HYBRID_TAIL) : 0u;
#else
    constexpr uint32_t kHybridTailMax = 0u;
#endif
#if defined(SM90_MOE_TAIL_FUSE_MAX) && (SM90_MOE_TAIL_FUSE_MAX > 0)
    constexpr uint32_t kTailFuseMax =
        (kHybridTailEligible and kWeaveSm90UseExpertCache and (kWeaveSm90Mcast == 1u))
            ? static_cast<uint32_t>(SM90_MOE_TAIL_FUSE_MAX) : 0u;
#else
    constexpr uint32_t kTailFuseMax = 0u;
#endif
#if defined(SM90_MOE_FP32_PIPE) && (SM90_MOE_FP32_PIPE > 0)
    constexpr int kWeaveSm90Fp32Pipe =
        (kHybridTailEligible and not kBF16ScaledAccum) ? SM90_MOE_FP32_PIPE : 0;
#else
    constexpr int kWeaveSm90Fp32Pipe = 0;
#endif
#if defined(SM90_MOE_DEFER_L1_TMA) && SM90_MOE_DEFER_L1_TMA
    constexpr bool kWeaveSm90DeferL1Tma =
        (not MegaMoEPhase::is_fused) and MegaMoEPhase::runs_linear1 and kSplitNWarpgroups and not kSwapABActive;
#else
    constexpr bool kWeaveSm90DeferL1Tma = false;
#endif
    constexpr uint32_t SMEM_TAIL_A_SIZE =
        (kTailFuseMax > 0u) ? (2u * SMEM_A_SIZE_PER_STAGE) : 0u;
    constexpr uint32_t kTailSFAHalfStride = kL2SFAHalfStride;
    constexpr uint32_t SMEM_TAIL_SFA_SIZE =
        (kTailFuseMax > 0u) ? (2u * SMEM_SFA_SIZE_PER_STAGE) : 0u;
#if defined(SM90_MOE_SWAP_PIPE) && SM90_MOE_SWAP_PIPE
    constexpr bool kWeaveSm90SwapPipe = true;
#else
    constexpr bool kWeaveSm90SwapPipe = false;
#endif
#if defined(SM90_MOE_DEDUP_DISP) && SM90_MOE_DEDUP_DISP
    constexpr bool kWeaveSm90DedupDispReq = true;
#else
    constexpr bool kWeaveSm90DedupDispReq = false;
#endif
    constexpr bool kWeaveSm90DedupDisp =
        kWeaveSm90DedupDispReq and ((3u * (kNumMaxPoolTokens / 8u)) >= kNumRanks * kNumMaxTokensPerRank);
    constexpr uint32_t kRegPullBytes = static_cast<uint32_t>(WEAVE_REG_PULL_BYTES);
    DG_STATIC_ASSERT(kRegPullBytes == 0u or kRegPullBytes == 1024u or kRegPullBytes == 2048u or kRegPullBytes == 4096u,
                     "WEAVE_REG_PULL_BYTES must be 0, 1024, 2048 or 4096");
    constexpr uint32_t kRegPullVecsPerLane = kRegPullBytes == 0u ? 1u : kRegPullBytes / (32u * 16u);
    constexpr uint32_t kRegPullChunkVecs = 32u * kRegPullVecsPerLane;
    constexpr uint32_t kRegPullTokenVecs = kHidden / 16u;
    DG_STATIC_ASSERT(kHidden % 16u == 0u, "Register-direct pull moves whole uint4 vectors");
#if (defined(SM90_MOE_FAST_PULL) && SM90_MOE_FAST_PULL) || (defined(SM90_MOE_DEDUP_DISP) && SM90_MOE_DEDUP_DISP)
    constexpr bool kWeaveSm90FastPull = (kNumRanks >= 2u);
#else
    constexpr bool kWeaveSm90FastPull = false;
#endif
#if defined(SM90_MOE_DEDUP_SCAT) && SM90_MOE_DEDUP_SCAT
    constexpr bool kWeaveSm90DedupScatReq = true;
#else
    constexpr bool kWeaveSm90DedupScatReq = kHbmScatQueueReq;
#endif
    constexpr bool kDedupScatActive =
        kHbmScatQueueActive or
        ((not kWeaveSm90InterleaveActive) and (not kWeaveSm90ScatterRoleDisp) and
         kWeaveSm90DedupScatReq and (not kDirectL2Scatter) and
         (kNumMaxPoolTokens >= 2u * kNumRanks * kNumMaxTokensPerRank) and
         ((L2_SHAPE_N / WG_BLOCK_N) <= kNumExpertsPerRank * 6u));
#if defined(SM90_MOE_D_MASK_MODE) && SM90_MOE_D_MASK_MODE
    constexpr int kWeaveSm90DMaskMode = SM90_MOE_D_MASK_MODE;
#else
    constexpr int kWeaveSm90DMaskMode = 0;
#endif
    DG_STATIC_ASSERT(kWeaveSm90DMaskMode >= 0 and kWeaveSm90DMaskMode <= 5,
                     "Invalid SM90_MOE_D_MASK_MODE (expected 0..5)");
    constexpr bool kWeaveSm90HeteroD8D4 =
        (kWeaveSm90DMaskMode > 0) and
        (kNumDispatchWarps == 2u or kNumDispatchWarps == 6u or kNumDispatchWarps == 8u) and
        MegaMoEPhase::runs_linear1;
    // Zero-grid_sync Notify -> Pull handoff on the fused compact-notify engine:
    // per-expert local SM completion counters + per-expert cross-rank readiness
    // (high 32 bits of expert_recv_count_sum == kNumRanks) replace the Notify
    // grid_sync and the before-dispatch-pull NVLink barrier.
    constexpr bool kGridFreeNotify =
        MegaMoEPhase::is_fused and kWeaveSm90CompactNotify and kWeaveSm90UseExpertCache and
        (not kWeaveSm90HeteroD8D4) and (not kCombineSyncChunkActive);
    constexpr uint32_t kNumCTAWarpsHead =
        (kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads) / 32u;
    constexpr uint32_t kHeadSlots = kDispatchActiveSms * kNumCTAWarpsHead - 1u;
    constexpr uint32_t kHeadEPL = (kNumExpertsPerRank + 31u) / 32u;
    constexpr uint32_t kVHeadKnob =
        (static_cast<uint32_t>(WEAVE_V_HEAD) == 0xffffffffu) ? 0u : static_cast<uint32_t>(WEAVE_V_HEAD);
    constexpr bool kAllWarpHead =
        MegaMoEPhase::is_fused and MegaMoEPhase::runs_linear1 and kWeaveSm90UseExpertCache and
        (kNumNonEpilogueThreads == 64u) and (kNumEpilogueThreads % 128u == 0u) and kWeaveSm90FastPull and kWeaveSm90CacheRankCounts and
        (not kWeaveSm90HeteroD8D4) and (WEAVE_SM0_STREAM_SCHED == 0) and
        (kDispatchActiveSms > 0u and kDispatchActiveSms <= kNumSMs) and
        (WEAVE_HEAD_PULL_CHUNK == 0) and (kHeadEPL <= 8u) and (kNumRanks <= 32u) and
        (kHidden % (32u * 16u) == 0u) and (kHidden / 128u) % 4u == 0u and (kHidden / 128u) / 4u <= 32u;
    constexpr uint32_t kHeadQuota = kVHeadKnob > 0u ? kVHeadKnob : (kHeadSlots + 1u) / 2u;
    constexpr bool kNeedCta0Policy =
        (not kAllWarpHead) or (kNumReduceWarps > 0u and not kSmemStreamCombineActive) or kCombineSyncChunkActive;
    const uint32_t weave_epoch_base = kNeedCta0Policy
        ? *reinterpret_cast<volatile uint32_t*>(&weave_control->published_epoch) : 0u;
    const auto await_policy_epoch = [&]() -> bool {
        if constexpr (not kNeedCta0Policy) {
            return false;
        } else {
            uint32_t ok = 0u;
            if (lane_idx == 0u) {
                ok = weave::wait_policy_epoch(weave_control, weave_epoch_base + 1u) ? 1u : 0u;
            }
            return __shfl_sync(0xffffffffu, ok, 0) != 0u;
        }
    };
#if defined(SM90_MOE_REG_COMB) && SM90_MOE_REG_COMB
    constexpr int kWeaveSm90RegCombMode = SM90_MOE_REG_COMB;
#else
    constexpr int kWeaveSm90RegCombMode = 0;
#endif
    constexpr bool kWeaveSm90RegComb = kWeaveSm90RegCombMode > 0;
#if (defined(SM90_MOE_FAST_COMB) && SM90_MOE_FAST_COMB) || (defined(SM90_MOE_REG_COMB) && SM90_MOE_REG_COMB)
    constexpr bool kWeaveSm90FastComb = true;
#else
    constexpr bool kWeaveSm90FastComb = false;
#endif
#if defined(SM90_MOE_FAST_SWAP_EPI) && SM90_MOE_FAST_SWAP_EPI
    constexpr bool kWeaveSm90FastSwapEpi = true;
#else
    constexpr bool kWeaveSm90FastSwapEpi = false;
#endif
#if defined(SM90_MOE_SWIZZLE_TILES) && SM90_MOE_SWIZZLE_TILES
    constexpr bool kWeaveSm90SwizzleTiles = true;
#else
    constexpr bool kWeaveSm90SwizzleTiles = false;
#endif
#if defined(SM90_MOE_GROUP_M)
    constexpr uint32_t kWeaveSm90GroupMDefault = static_cast<uint32_t>(SM90_MOE_GROUP_M);
#else
    constexpr uint32_t kWeaveSm90GroupMDefault = 4u;
#endif
#if defined(SM90_MOE_L1_GROUP_M)
    constexpr uint32_t kWeaveSm90L1GroupM = static_cast<uint32_t>(SM90_MOE_L1_GROUP_M);
#else
    constexpr uint32_t kWeaveSm90L1GroupM = kWeaveSm90SwizzleTiles ? kWeaveSm90GroupMDefault : 0u;
#endif
#if defined(SM90_MOE_L2_GROUP_M)
    constexpr uint32_t kWeaveSm90L2GroupM = static_cast<uint32_t>(SM90_MOE_L2_GROUP_M);
#else
    constexpr uint32_t kWeaveSm90L2GroupM = kWeaveSm90SwizzleTiles ? kWeaveSm90GroupMDefault : 0u;
#endif

    constexpr bool kWeaveSm90AllIdleCombActive =
        kWeaveSm90AllIdleCombReq and MegaMoEPhase::is_fused and kWeaveSm90FastComb and kWeaveSm90RegComb and
        (not kCombineSyncChunkActive) and (not kSmemStreamCombineActive) and
        (not kHbmScatQueueActive) and ((kHidden % 512u) == 0u);
    constexpr uint32_t kExpertCacheBaseBytes =
        (7u * kNumExpertsPerRank + 19u) * static_cast<uint32_t>(sizeof(uint32_t));
    constexpr uint32_t kNumExpertWaves =
        math::constexpr_ceil_div(kNumExpertsPerRank, kNumExpertsPerWave);
    // Verified ring-reuse knob: 0 keeps the pool-derived ring, N must match it.
    constexpr uint32_t kNumRingBlocks = kNumMaxPoolTokens / BLOCK_M;
    DG_STATIC_ASSERT(WEAVE_RING_BLOCKS == 0 or WEAVE_RING_BLOCKS == kNumRingBlocks,
                     "WEAVE_RING_BLOCKS must match the allocated pool ring");
    constexpr bool kEarlyStreamReduceActive = WEAVE_EARLY_STREAM_REDUCE != 0;

    constexpr uint32_t kInterleaveDoneCapWords =
        (kWeaveSm90InterleaveMode == 3 or (kWeaveSm90KbDepInterleave and (2u * L1_OUT_BLOCK_N == BLOCK_K)))
            ? (kNumMaxPoolTokens / BLOCK_M)
            : (kWeaveSm90KbDepInterleave ? 0u : (kNumExpertsPerRank + kNumExpertWaves));
    DG_STATIC_ASSERT((not kWeaveSm90InterleaveActive) or
                     ((kWeaveSm90DedupDisp ? (kNumRanks * kNumMaxTokensPerRank) : 0u) +
                      kInterleaveDoneCapWords + (kNumMaxPoolTokens / BLOCK_M) <=
                      3u * (kNumMaxPoolTokens / 8u)),
                     "Interleave L1/L2 counters + ready queue must fit inside Workspace ring count buffers");
    constexpr uint32_t kExpertCacheRankBytes = kWeaveSm90CacheRankCountsSmem
        ? (kNumExpertsPerRank * kNumRanks * static_cast<uint32_t>(sizeof(uint16_t)))
        : 0u;
    constexpr uint32_t SMEM_EXPERT_CACHE_SIZE = kWeaveSm90UseExpertCache
        ? math::constexpr_align<uint32_t>(kExpertCacheBaseBytes + kExpertCacheRankBytes, 128u)
        : 0u;
    constexpr uint32_t kDedupFifoCap = 16u;
    constexpr uint32_t SMEM_DEDUP_FIFO_SIZE = (kWeaveSm90DedupDispReq and MegaMoEPhase::runs_linear1)
        ? kNumDispatchWarps * kDedupFifoCap * static_cast<uint32_t>(sizeof(WeaveSm90DedupDeferredEntry))
        : 0u;

    DG_STATIC_ASSERT(!kScatDispActive or (SMEM_DISPATCH_TOTAL_SIZE + SMEM_CD_SIZE >= kScatL2RawBytes),
                     "Dispatch scatter staging region must fit within pre-A shared memory");
    constexpr uint32_t SMEM_BEFORE_BARRIER_SIZE =
        SMEM_DISPATCH_TOTAL_SIZE + SMEM_CD_SIZE +
        kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE);

    constexpr uint32_t kCombineInputHiddenBytes = kHidden * kCombineElementBytes;
    constexpr uint32_t kCombineOutputHiddenBytes = kHidden * sizeof(nv_bfloat16);
    constexpr uint32_t kCombineNumChunks = layout::get_sm90_moe_combine_num_chunks(
        kHidden, kNumEpilogueWarps, SMEM_BEFORE_BARRIER_SIZE,
        kCombineElementBytes, sizeof(nv_bfloat16));
    constexpr uint32_t kCombineChunkElems = kHidden / kCombineNumChunks;
    constexpr uint32_t kCombineInputChunkBytes =
        kCombineInputHiddenBytes / kCombineNumChunks;
    constexpr uint32_t kCombineOutputChunkBytes =
        kCombineOutputHiddenBytes / kCombineNumChunks;
    constexpr uint32_t SMEM_COMBINE_ALIAS_SIZE = MegaMoEPhase::runs_linear2
        ? kNumEpilogueWarps *
            (2 * kCombineInputChunkBytes + kCombineOutputChunkBytes) : 0u;
    DG_STATIC_ASSERT(kHidden % kCombineNumChunks == 0, "Hidden must be divisible by number of combine chunks");
    DG_STATIC_ASSERT(layout::is_sm90_moe_combine_vectorization_legal(
                         kHidden, kNumEpilogueWarps, SMEM_BEFORE_BARRIER_SIZE,
                         kCombineElementBytes, sizeof(nv_bfloat16)),
                     "Hidden is incompatible with the combine vectorization");
    DG_STATIC_ASSERT(SMEM_COMBINE_ALIAS_SIZE <= SMEM_BEFORE_BARRIER_SIZE,
                     "Combine SMEM alias exceeds the pre-barrier scratch region");

    // SMEM pointers
    auto smem_expert_count = reinterpret_cast<uint32_t*>(smem_buffer);
#if (defined(SM90_MOE_ALIAS_DISPATCH_SMEM) && SM90_MOE_ALIAS_DISPATCH_SMEM) || (defined(SM90_MOE_L2_OMIT_DISPATCH_SMEM) && SM90_MOE_L2_OMIT_DISPATCH_SMEM)
    const auto smem_send_buffers = layout::Buffer(
        fp8_token_layout, kNumDispatchWarps, 1, smem_buffer);
#else
    const auto smem_send_buffers = layout::Buffer(
        fp8_token_layout, kNumDispatchWarps, 1,
        math::advance_ptr(smem_buffer, SMEM_EXPERT_COUNT_SIZE));
#endif

    auto smem_gemm_base = math::advance_ptr(
        smem_buffer, SMEM_DISPATCH_TOTAL_SIZE);

    auto smem_cd_base = smem_gemm_base;
    // CD output is shared by L1 and L2; reinterpret-cast as needed.
    auto smem_cd_l1 = reinterpret_cast<cutlass::float_e4m3_t*>(smem_cd_base);
    auto smem_cd_l2 = reinterpret_cast<nv_bfloat16*>(smem_cd_base);
    auto smem_cd_swap_l1_fp32 = reinterpret_cast<float*>(smem_cd_base);
    auto smem_cd_swap_l1_fp8 = reinterpret_cast<cutlass::float_e4m3_t*>(
        math::advance_ptr(smem_cd_base, SMEM_CD_SWAP_L1_FP32_SIZE));

    auto smem_a = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<a_dtype_t>(smem_gemm_base, SMEM_CD_SIZE + i * SMEM_A_SIZE_PER_STAGE);
    });
    auto smem_b = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<b_dtype_t>(smem_gemm_base, SMEM_CD_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE);
    });
    auto smem_a_tail = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<a_dtype_t>(smem_gemm_base,
            SMEM_CD_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE) +
            i * SMEM_A_SIZE_PER_STAGE);
    });
    auto sf_start_ptr = math::advance_ptr<uint8_t>(smem_gemm_base,
        SMEM_CD_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE) + SMEM_TAIL_A_SIZE);
    auto smem_sfa = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<float*>(sf_start_ptr + i * SMEM_SFA_SIZE_PER_STAGE);
    });
    auto smem_sfa_tail = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<float*>(sf_start_ptr + kNumStages * SMEM_SFA_SIZE_PER_STAGE +
            i * kNumL2SFAKGroups * kTailSFAHalfStride * sizeof(float));
    });
    using ExpertCacheT = WeaveSm90ExpertCache<kNumExpertsPerRank, kNumRanks, kWeaveSm90CacheRankCountsSmem>;
    DG_STATIC_ASSERT((not kWeaveSm90UseExpertCache) or (sizeof(ExpertCacheT) <= SMEM_EXPERT_CACHE_SIZE),
                     "SMEM_EXPERT_CACHE_SIZE must cover WeaveSm90ExpertCache");
    auto smem_expert_cache = reinterpret_cast<ExpertCacheT*>(
        sf_start_ptr + kNumStages * SMEM_SFA_SIZE_PER_STAGE + SMEM_TAIL_SFA_SIZE);
    auto smem_dedup_fifo_base = reinterpret_cast<WeaveSm90DedupDeferredEntry*>(
        sf_start_ptr + kNumStages * SMEM_SFA_SIZE_PER_STAGE + SMEM_TAIL_SFA_SIZE + SMEM_EXPERT_CACHE_SIZE);
    // Barriers live after the activation-SF stages (+ optional expert cache & dedup FIFO).
    auto barrier_start_ptr = reinterpret_cast<Barrier*>(
        sf_start_ptr + kNumStages * SMEM_SFA_SIZE_PER_STAGE + SMEM_TAIL_SFA_SIZE +
        SMEM_EXPERT_CACHE_SIZE + SMEM_DEDUP_FIFO_SIZE);
    auto dispatch_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + i; });
    auto full_barriers     = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kNumDispatchWarps + i; });
    auto empty_barriers    = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kNumDispatchWarps + kNumStages + i; });
    auto combine_barriers  = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kNumDispatchWarps + kNumStages * 2 + i; });
    constexpr uint32_t kDynBarrierOffset = kNumDispatchWarps + kNumStages * 2 + kNumEpilogueWarps * 2;
    auto dyn_ready_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kDynBarrierOffset + i; });
    auto dyn_free_barriers  = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kDynBarrierOffset + 8 + i; });
    constexpr uint32_t kTailBarrierOffset = kDynBarrierOffset + (kWeaveSm90DynSched ? 16u : 0u);
    auto tail_empty_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kTailBarrierOffset + i; });
    constexpr uint32_t kScatBarrierOffset = kTailBarrierOffset + (kTailFuseMax > 0u ? 2u : 0u);
    DG_STATIC_ASSERT(!kScatDispActive or ((kScatBarrierOffset + 2u) % 2u == 0u),
                     "scat_meta_ptr must be 16-byte aligned");
    Barrier* scat_ready_bar = barrier_start_ptr + kScatBarrierOffset;
    Barrier* scat_free_bar  = barrier_start_ptr + kScatBarrierOffset + 1;
    auto* scat_meta_ptr     = reinterpret_cast<uint4*>(barrier_start_ptr + kScatBarrierOffset + 2);
    // Launchability ceiling: the host picks num_stages against the same budget,
    // but the dispatch scratch grows with the dispatch warp count (the streaming
    // Reduce warps are carved out of it), so pin the total here as well.
    constexpr uint32_t kNumSmemBarriers =
        kScatBarrierOffset + (kScatDispActive ? 2u : 0u);
    constexpr uint32_t SMEM_TOTAL_SIZE =
        SMEM_DISPATCH_TOTAL_SIZE + SMEM_CD_SIZE +
        kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE + SMEM_SFA_SIZE_PER_STAGE) +
        SMEM_TAIL_A_SIZE + SMEM_TAIL_SFA_SIZE +
        SMEM_EXPERT_CACHE_SIZE + SMEM_DEDUP_FIFO_SIZE +
        kNumSmemBarriers * static_cast<uint32_t>(sizeof(Barrier)) +
        (kScatDispActive ? static_cast<uint32_t>(sizeof(uint4)) : 0u);
    DG_STATIC_ASSERT(SMEM_TOTAL_SIZE <= 232448u,
                     "SM90 fused MegaMoE shared memory exceeds the 227 KB per-CTA launch cap");
    // Comm-owned L2 scatter staging: always the CTA-private dispatch scratch at
    // smem_buffer[0] (disjoint from smem_cd_base on the fused engine).
    auto* smem_scat_l2      = reinterpret_cast<nv_bfloat16*>(smem_buffer);

