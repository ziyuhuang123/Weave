    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    constexpr uint32_t L1_SHAPE_N = kIntermediateHidden * 2;
    constexpr uint32_t L1_SHAPE_K = kHidden;
    constexpr uint32_t L2_SHAPE_N = kHidden;
    constexpr uint32_t L2_SHAPE_K = kIntermediateHidden;
    constexpr uint32_t kNumDispatchWarps = kNumDispatchThreads / 32;
    constexpr uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4;
    constexpr uint32_t kNumTokensPerWarp = 32 / kNumTopk;
    constexpr uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks;

    // Template checks
    DG_STATIC_ASSERT(kNumDispatchThreads == 64 or kNumDispatchThreads == 192 or kNumDispatchThreads % 128 == 0,
                     "Invalid number of dispatch threads");
    DG_STATIC_ASSERT((not MegaMoEPhase::runs_linear1) or WEAVE_BLOCK_M_L1 == 0 or WEAVE_BLOCK_M_L1 == BLOCK_M,
                     "L1 BLOCK_M disagrees with WEAVE_BLOCK_M_L1");
    DG_STATIC_ASSERT((not MegaMoEPhase::runs_linear2) or WEAVE_BLOCK_M_L2 == 0 or WEAVE_BLOCK_M_L2 == BLOCK_M,
                     "L2 BLOCK_M disagrees with WEAVE_BLOCK_M_L2");
    DG_STATIC_ASSERT(WEAVE_STORE_BLOCK_M_L1 == 0 or WEAVE_STORE_BLOCK_M_L1 == BLOCK_M,
                     "H20 stores the full block M in one pass");
    DG_STATIC_ASSERT(WEAVE_ADAPT_BM <= 1, "WEAVE_ADAPT_BM must be 0 or 1");
    // Common expert-pool padding granularity of a decoupled split L1/L2 launch.
    constexpr uint32_t kPoolBlockM =
        (static_cast<uint32_t>(WEAVE_POOL_BLOCK_M) > BLOCK_M) ? static_cast<uint32_t>(WEAVE_POOL_BLOCK_M) : BLOCK_M;
    DG_STATIC_ASSERT(kPoolBlockM % BLOCK_M == 0, "WEAVE_POOL_BLOCK_M must be a multiple of BLOCK_M");
    DG_STATIC_ASSERT(kPoolBlockM == BLOCK_M or (not MegaMoEPhase::is_fused and WEAVE_ADAPT_BM == 0),
                     "Decoupled pool granularity is only supported by the split L1/L2 kernels");
    // l1_full_count is incremented by the L1 Dispatch pull in WEAVE_BLOCK_M_L1 units;
    // the split L2 kernel clears it, so it must convert its pool offsets.
    constexpr uint32_t kL1CountBlockM =
        (MegaMoEPhase::runs_linear1 or WEAVE_BLOCK_M_L1 == 0) ? BLOCK_M : static_cast<uint32_t>(WEAVE_BLOCK_M_L1);
    DG_STATIC_ASSERT(kPoolBlockM % kL1CountBlockM == 0, "L1 count granularity must divide the pool granularity");
    DG_STATIC_ASSERT(WEAVE_LOCAL_SCATTER_DEDUP == 0 or WEAVE_HBM_SCATTER_QUEUE != 0 or WEAVE_SCATTER_STAGING == 2,
                     "WEAVE_LOCAL_SCATTER_DEDUP requires the HBM scatter queue");
    DG_STATIC_ASSERT(WEAVE_DISPATCH_WARPS == 0 or WEAVE_DISPATCH_WARPS == kNumDispatchWarps,
                     "WEAVE_DISPATCH_WARPS disagrees with the launch thread layout");
    DG_STATIC_ASSERT(kNumNonEpilogueThreads == 64 or kNumNonEpilogueThreads == 128,
                     "Invalid number of GEMM TMA warps (2 or 4 warps expected)");
    DG_STATIC_ASSERT(kNumEpilogueThreads % 128 == 0, "Invalid number of math/epilogue threads");
    DG_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");
    DG_STATIC_ASSERT((BLOCK_M % 64 == 0) or (kFP8SwapAB and (BLOCK_M == 32 or BLOCK_M == 16)),
                     "BLOCK_M must be a multiple of WGMMA::M (64), or 16/32 under swapAB");
    DG_STATIC_ASSERT(BLOCK_N == 64 or BLOCK_N == 128 or BLOCK_N == 256 or
                     BLOCK_N == 512,
                     "BLOCK_N must be 64/128/256/512 for this SM90 path");
    DG_STATIC_ASSERT(BLOCK_K == 128 or BLOCK_K == 256,
                     "BLOCK_K must be 128 or 256");
    DG_STATIC_ASSERT(kHidden % BLOCK_K == 0 and kIntermediateHidden % BLOCK_K == 0,
                     "GEMM K dimensions must be divisible by BLOCK_K");
    DG_STATIC_ASSERT(BLOCK_K % 128 == 0,
                     "BLOCK_K must comprise whole BK128 TMA tiles");
    DG_STATIC_ASSERT(BLOCK_N <= 512,
                     "BLOCK_N exceeds the two-box TMA staging contract");

    // Thread / warp identification
    const uint32_t sm_idx     = blockIdx.x;
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t warp_idx   = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx   = ptx::get_lane_idx();

    if constexpr (kRoleMode <= 1) {
        SM90_MOE_PROF_CTA_ENTRY(MegaMoEPhase, sm_idx, thread_idx, num_tokens);
        // Prefetch the TMA descriptors used by this split phase.
        if (warp_idx == 0 and cute::elect_one_sync()) {
            if constexpr (MegaMoEPhase::runs_linear1) {
                cute::prefetch_tma_descriptor(&tensor_map_l1_acts);
                cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf);
                cute::prefetch_tma_descriptor(&tensor_map_l1_weights);
                cute::prefetch_tma_descriptor(&tensor_map_l1_output);
            }
            if constexpr (MegaMoEPhase::runs_linear2) {
                cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
                cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf);
                cute::prefetch_tma_descriptor(&tensor_map_l2_weights);
            }
        }
    }

    // L2 activation SFs use per-64 K granularity in the nv_dev workspace.
    const auto workspace = layout::nv_moe::Workspace(
        sym_buffer.get_base_ptr(), kNumRanks, kNumExperts, kNumMaxTokensPerRank,
        kNumTopk, kNumMaxPoolTokens, kHidden);

    // The policy header is appended after all existing workspace offsets.
    auto* const weave_control = workspace.get_weave_policy_control_ptr();

    constexpr auto fp8_token_layout              = layout::Data(kHidden);
    constexpr auto fp8_intermediate_token_layout = layout::Data(kIntermediateHidden);
    // MN-major pool SFs keep a TMA-aligned 128-token outer stride even when
    // one logical token's SF byte count is not 16-byte aligned.
    constexpr auto fp8_sf_layout = layout::Data(kHidden / 32, false);
    constexpr auto fp8_intermediate_sf_layout = layout::Data(kIntermediateHidden / 16, false);
    constexpr auto input_topk_idx_layout         = layout::Data(kNumTopk * sizeof(int64_t), false);
    constexpr auto input_topk_weights_layout     = layout::Data(kNumTopk * sizeof(float), false);
    constexpr auto l1_topk_weights_layout        = layout::Data(sizeof(float), false);

    // Registered input area
    const auto input_token_buffer        = layout::Buffer(fp8_token_layout, 1, kNumMaxTokensPerRank, workspace.get_end_ptr());
    const auto input_sf_buffer           = layout::Buffer(fp8_sf_layout, 1, kNumMaxTokensPerRank, input_token_buffer.get_end_ptr());
    const auto input_topk_idx_buffer     = layout::Buffer(input_topk_idx_layout, 1, kNumMaxTokensPerRank, input_sf_buffer.get_end_ptr());
    const auto input_topk_weights_buffer = layout::Buffer(input_topk_weights_layout, 1, kNumMaxTokensPerRank, input_topk_idx_buffer.get_end_ptr());

    // L1 input area
    const auto l1_token_buffer        = layout::Buffer(fp8_token_layout, 1, kNumMaxPoolTokens, input_topk_weights_buffer.get_end_ptr());
    const auto l1_sf_buffer           = layout::Buffer(fp8_sf_layout, 1, kNumPaddedSFPoolTokens, l1_token_buffer.get_end_ptr());
    const auto l1_topk_weights_buffer = layout::Buffer(l1_topk_weights_layout, 1, kNumMaxPoolTokens, l1_sf_buffer.get_end_ptr());

    // L2 input area
    const auto l2_token_buffer = layout::Buffer(fp8_intermediate_token_layout, 1, kNumMaxPoolTokens, l1_topk_weights_buffer.get_end_ptr());
    const auto l2_sf_buffer    = layout::Buffer(fp8_intermediate_sf_layout, 1, kNumPaddedSFPoolTokens, l2_token_buffer.get_end_ptr());
    DG_STATIC_ASSERT(kSFPoolStrideTokens <= kNumPaddedSFPoolTokens,
                     "Logical SF pool stride must fit in the allocated SF pool capacity");

    // Combine input area stores BF16 L2 contributions for the final reduction.
    constexpr uint32_t kCombineElementBytes = sizeof(nv_bfloat16);
    constexpr auto combine_token_layout = layout::Data(kHidden * kCombineElementBytes);
    const auto combine_token_buffer = layout::Buffer(
        combine_token_layout, kNumTopk, kNumMaxTokensPerRank, l2_sf_buffer.get_end_ptr());

    // GEMM data types and shape constants
    using a_dtype_t = cutlass::float_e4m3_t;
    using b_dtype_t = cutlass::float_e4m3_t;
    constexpr auto kWarpgroupLayout = layout::get_sm90_moe_warpgroup_layout(
        BLOCK_M, BLOCK_N, kNumEpilogueWarpgroups);
    constexpr bool kSplitNWarpgroups = kWarpgroupLayout.split_n;
    constexpr uint32_t kWarpgroupSplitM = kWarpgroupLayout.split_m;
    constexpr uint32_t kWarpgroupSplitN = kWarpgroupLayout.split_n_count;
    constexpr uint32_t WG_BLOCK_M = kWarpgroupLayout.block_m;
    constexpr uint32_t WG_BLOCK_N = kWarpgroupLayout.block_n;
    constexpr uint32_t L1_OUT_BLOCK_N = BLOCK_N / 2;       // post-SwiGLU tile N
    constexpr uint32_t WG_L1_OUT_BLOCK_N = WG_BLOCK_N / 2; // post-SwiGLU per-WG N
    constexpr bool kSwapABActive =
        kFP8SwapAB and kSplitNWarpgroups and (BLOCK_M == 64 or BLOCK_M == 32 or BLOCK_M == 16) and
        WG_BLOCK_N == 64 and
        (kNumEpilogueWarpgroups == 2 or kNumEpilogueWarpgroups == 4);
    constexpr uint32_t kSwapABTokenChunks = BLOCK_M / 8;
    DG_STATIC_ASSERT(not kSwapABActive or (BLOCK_M % 8 == 0),
                     "swapAB epilogue token chunks assume BLOCK_M is a multiple of 8");
#if defined(SM90_MOE_INTERLEAVE_L1_L2) && (SM90_MOE_INTERLEAVE_L1_L2 > 0)
    constexpr int kWeaveSm90InterleaveMode = SM90_MOE_INTERLEAVE_L1_L2;
#elif WEAVE_L2_KBLOCK_DEP
    // Mode 5 is the 64-bit XOR L2KBlockDependency schedule with a tight
    // 1 L2 <-> 1 L1 alternating wave order.
    constexpr int kWeaveSm90InterleaveMode = 5;
#else
    constexpr int kWeaveSm90InterleaveMode = 0;
#endif
    DG_STATIC_ASSERT(kWeaveSm90InterleaveMode >= 0 and kWeaveSm90InterleaveMode <= 7,
                     "SM90_MOE_INTERLEAVE_L1_L2 must be 0..7 (4 = epw L1/L2, 5 = B300 epw + L2KBlockDependency, 6 = wave-lagged epw, 7 = lag-W expert task queue)");
    // Modes 5/6/7 share the per-(pool block) K-block readiness bitmap between the
    // L1 epilogue (red.release.gpu.or) and the L2 TMA-A producer (l2_ready_cache).
    constexpr bool kWeaveSm90KbDepInterleave =
        (kWeaveSm90InterleaveMode == 5 or kWeaveSm90InterleaveMode == 6 or kWeaveSm90InterleaveMode == 7);
    constexpr bool kInterleaveReq = (kWeaveSm90InterleaveMode > 0) and MegaMoEPhase::is_fused;
#if defined(SM90_MOE_SCATTER_ROLE_DISP) && SM90_MOE_SCATTER_ROLE_DISP
    constexpr bool kWeaveSm90ScatterRoleDispReq = true;
#else
    constexpr bool kWeaveSm90ScatterRoleDispReq = false;
#endif
    using ScatterPol = Sm90ScatterPolicy<
        static_cast<uint32_t>(WEAVE_SCATTER_OWNER),
        static_cast<uint32_t>(WEAVE_SCATTER_STAGING),
        kWeaveSm90ScatterRoleDispReq,
        (WEAVE_HBM_SCATTER_QUEUE != 0),
        (WEAVE_LOCAL_SCATTER_DEDUP != 0),
        static_cast<uint32_t>(WEAVE_SCATTER_ACTIVE_SMS),
        MegaMoEPhase::runs_linear2,
        MegaMoEPhase::is_fused>;
    using DispatchSmPol = Sm90PartialSmPolicy<
        static_cast<uint32_t>(WEAVE_DISPATCH_ACTIVE_SMS), kNumSMs>;
    using ScatterSmPol = Sm90PartialSmPolicy<
        static_cast<uint32_t>(WEAVE_SCATTER_ACTIVE_SMS), kNumSMs>;
    using CombineSyncPol = Sm90CombineSyncPolicy<
        static_cast<uint32_t>(WEAVE_COMBINE_SYNC_CHUNK),
        ScatterPol::kHbmQueueActive,
        MegaMoEPhase::is_fused>;
    constexpr bool kHbmScatQueueReq = ScatterPol::kHbmRequested;
    constexpr bool kScatterOwnerComm = ScatterPol::kCommOwned;
    constexpr bool kWeaveSm90ScatterRoleDisp = ScatterPol::kCommOwned;
    constexpr bool kScatDispActive = ScatterPol::kScatDispActive;
    constexpr bool kHbmScatQueueActive = ScatterPol::kHbmQueueActive;
    constexpr bool kCombineSyncChunkActive = CombineSyncPol::kActive;
    // WEAVE_REDUCE_WARPS on the fastest comm_only + SMEM-handoff engine.  The
    // scatter warps publish a per-token NVLink arrival count the moment every
    // hidden-column block of a (dst_rank, token) row has landed on the peer, so
    // the Reduce warps can claim ready tokens in the middle of the kernel
    // instead of idling until the whole-grid before-combine barrier.  The warp
    // count alone selects this path: no extra knob, and the hbm_dedup chunked
    // protocol above is left untouched.
    // Zero-grid_sync form: the per-(token, item) arrival counters are ALWAYS
    // published on the fused comm_owned SMEM engine, also with
    // WEAVE_REDUCE_WARPS == 0, because the tail Combine no longer sits behind a
    // before-combine grid/NVLink barrier: every tail warp waits on the arrival
    // counter of each item it owns (ready-gated tail, see run_stream_smem_tail_combine).
    constexpr bool kSmemStreamCombineActive =
        MegaMoEPhase::is_fused and kScatDispActive and (not kHbmScatQueueActive) and
        (not kCombineSyncChunkActive);
    // Fused comm_owned SMEM handoff: the L2 scatter staging tile lives in the
    // CTA-private dispatch scratch region smem_buffer[0, SMEM_DISPATCH_TOTAL_SIZE)
    // (expert-count words + per-warp pull send buffers), which this CTA stops
    // using once ALL of its own dispatch warps have finished Notify + Pull (a
    // dispatch-wide bar.sync before the first scat_free_bar arrive, see the
    // fused dispatch tail).  Other SMs' pulls never touch this CTA's SMEM.  The
    // region is padded to the full L2 staging tile, so the comm-side Scatter
    // (smem_buffer) and the Math WG L1/L2 epilogues (smem_cd_base) are disjoint:
    // the next L1 epilogue never waits for the previous L2 tile's scatter.
    constexpr bool kScatStagingInDispatch =
        MegaMoEPhase::is_fused and kScatDispActive and (not kHbmScatQueueActive);
    // WEAVE_REDUCE_WARPS: dedicated streaming Reduce warps (the last R dispatch
    // warps).  They need per-token readiness counters, which exist either in the
    // fused kernel with the HBM scatter queue (chunked) or on the comm-owned SMEM
    // handoff (per-token arrival counts published by the scatter warps).
    constexpr uint32_t kNumReduceWarps =
        (MegaMoEPhase::is_fused and
         ((kCombineSyncChunkActive and kHbmScatQueueActive) or kSmemStreamCombineActive))
            ? static_cast<uint32_t>(WEAVE_REDUCE_WARPS) : 0u;
    DG_STATIC_ASSERT(kNumReduceWarps <= kNumDispatchWarps,
                     "WEAVE_REDUCE_WARPS exceeds the CTA dispatch warp count");
    // WEAVE_SCATTER_WARPS: dispatch warps [0, kNumScatWarps) own the comm-side
    // scatter (SMEM handoff loop / HBM queue drain); reduce warps are excluded
    // (they drain the HBM queue cooperatively while reducing).
    constexpr uint32_t kReqScatWarps =
        (WEAVE_SCATTER_WARPS == 0u or WEAVE_SCATTER_WARPS > kNumDispatchWarps)
            ? kNumDispatchWarps : static_cast<uint32_t>(WEAVE_SCATTER_WARPS);
    // SMEM streaming engine (7.2a): the Reduce warps are a subset of the scatter
    // warps.  Every dispatch warp keeps its share of the L2 NVLink scatter, and
    // the last kNumReduceWarps of them additionally reduce ready items in the
    // tile gaps (non-blocking mbarrier.try_wait poll on scat_ready_bar) and in
    // the post-terminate rank-skew window.  Losing a scatter warp to a dedicated
    // Reduce role halved the R=1 scatter bandwidth.  An explicit
    // WEAVE_SCATTER_WARPS < dispatch warps keeps the dedicated-Reduce-warp form.
    constexpr bool kStreamGapReduce =
        kSmemStreamCombineActive and (kReqScatWarps == kNumDispatchWarps) and (kNumReduceWarps > 0u);
    constexpr uint32_t kNumScatWarps = kStreamGapReduce ? kReqScatWarps :
        ((kReqScatWarps + kNumReduceWarps > kNumDispatchWarps) ? (kNumDispatchWarps - kNumReduceWarps) : kReqScatWarps);
    DG_STATIC_ASSERT((not kStreamGapReduce) or kNumScatWarps >= kNumReduceWarps,
                     "Gap-Reduce warps must be scatter warps");
    DG_STATIC_ASSERT(kNumScatWarps >= 1u or kNumReduceWarps > 0u,
                     "Comm-side scatter needs at least one scatter warp");
    DG_STATIC_ASSERT(kHbmScatQueueActive or kNumScatWarps >= 1u,
                     "SMEM scatter handoff needs at least one scatter warp");
    // Post-terminate Dispatch<->Epilogue rendezvous (kDispatchWithEpilogueBarrierIdx)
    // orders the comm warps' last NVLink scatter stores before the epilogue hands
    // the CTA to the tail (on the SMEM streaming engine: scat_meta.w = 2, then the
    // CTA-local all-warp barrier; no cross-rank barrier).  The Reduce warps issue
    // no scatter stores, so they are NOT part of it: they keep streaming until
    // scat_meta.w == 2 and join the CTA at the tail rendezvous instead.  Every other path keeps the
    // full Dispatch + Epilogue width.
    constexpr uint32_t kScatHandoffSyncThreads = (kSmemStreamCombineActive and not kStreamGapReduce)
        ? (kNumDispatchWarps - kNumReduceWarps) * 32u + kNumEpilogueThreads
        : kNumDispatchThreads + kNumEpilogueThreads;
    // Streaming Reduce participants: every epilogue warp of every SM, followed by
    // the dedicated WEAVE_REDUCE_WARPS warps (they own the ids after them).
    constexpr uint32_t kTotalStreamWarps = kNumSMs * (kNumEpilogueWarps + kNumReduceWarps);
    constexpr uint32_t kCombineSyncChunk = CombineSyncPol::kChunkTokens > 0u ? CombineSyncPol::kChunkTokens : 32u;
    constexpr uint32_t kScatterActiveSms = ScatterSmPol::kActiveSms;
    constexpr uint32_t kDispatchActiveSms = DispatchSmPol::kActiveSms;
    constexpr bool kDirectL2Scatter =
        (!kSwapABActive) && (!kScatterOwnerComm) && MegaMoEPhase::direct_l2_scatter && WG_BLOCK_N == 128;
    constexpr bool kBF16ScaledAccum = kBF16ScaledAccumRequested;
    using L1WGMMA = typename mma::sm90::FP8MMASelector<WG_BLOCK_N>::type;
    static_assert(L1WGMMA::M == 64 and L1WGMMA::N == WG_BLOCK_N and L1WGMMA::K == 32,
                  "Unexpected WGMMA shape");
    DG_STATIC_ASSERT((!kSplitNWarpgroups) or
                     ((BLOCK_M == 64 or (kSwapABActive and (BLOCK_M == 32 or BLOCK_M == 16))) and
                      (WG_BLOCK_N == 64 or WG_BLOCK_N == 128)),
                     "Split-N path expects M64N64/M64N128 or swapAB M16/M32N64 consumers");

    // SM90 MegaMoE uses one CTA per work item; A and B are CTA-local.
    constexpr uint32_t LOAD_BLOCK_M    = BLOCK_M;
    constexpr uint32_t LOAD_BLOCK_N    = BLOCK_N;
    constexpr uint32_t kSwizzleAMode   = 128;
    constexpr uint32_t kSwizzleBMode   = 128;
    constexpr uint32_t kGranK          = 128;          // L1 acts SF, weights SF
    constexpr uint32_t kL2ActsSFGranK  = 64;           // L2 acts SF (per-64 K, SM90 only)
    constexpr uint32_t kTMATileK       = 128;
    constexpr uint32_t kNumTMATilesPerStage = BLOCK_K / kTMATileK;
    constexpr uint32_t kTMATileN = BLOCK_N > 256 ? 256 : BLOCK_N;
    constexpr uint32_t kNumTMANTilesPerStage = BLOCK_N / kTMATileN;
    DG_STATIC_ASSERT(BLOCK_N % kTMATileN == 0,
                     "BLOCK_N must comprise whole TMA N boxes");

    // Shared memory layout
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

    // Combine reuses the pre-barrier SMEM region, so split L2 keeps this
    // dispatch scratch capacity even though it does not run dispatch pull.
    constexpr uint32_t SMEM_EXPERT_COUNT_SIZE =
        math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment);
    constexpr uint32_t SMEM_SEND_BUFFER_SIZE =
        math::constexpr_align(fp8_token_layout.get_num_bytes() * kNumDispatchWarps, kSharedMemoryAlignment);
    constexpr uint32_t SMEM_A_SIZE_PER_STAGE = LOAD_BLOCK_M * BLOCK_K * sizeof(a_dtype_t);
    constexpr uint32_t SMEM_B_SIZE_PER_STAGE = LOAD_BLOCK_N * BLOCK_K * sizeof(b_dtype_t);
    // SFA holds one aligned BLOCK_M-float vector per 64 channels. L1 uses every
    // other vector (per-128); L2 uses all of them (per-64).
    constexpr uint32_t kL2SFAHalfStride =
        math::constexpr_align<uint32_t>(BLOCK_M * sizeof(float), 128u) / sizeof(float);
    constexpr uint32_t kNumL2SFAKGroups = BLOCK_K / kL2ActsSFGranK;
    constexpr uint32_t SMEM_SFA_SIZE_PER_STAGE =
        kNumL2SFAKGroups * kL2SFAHalfStride * sizeof(float);
    // CD output: max of L1 FP8 (BLOCK_M * (BLOCK_N/2) * 1 byte * num_wg) and
    // L2 BF16 contribution.
#if defined(SM90_MOE_FAST_SWAP_L2) && SM90_MOE_FAST_SWAP_L2
    constexpr bool kWeaveSm90FastSwapL2 = true;
#else
    constexpr bool kWeaveSm90FastSwapL2 = false;
#endif
#if defined(SM90_MOE_L2_OMIT_DISPATCH_SMEM) && SM90_MOE_L2_OMIT_DISPATCH_SMEM
    constexpr uint32_t SMEM_DISPATCH_BASE_SIZE =
        MegaMoEPhase::runs_linear1
            ? (SMEM_EXPERT_COUNT_SIZE > SMEM_SEND_BUFFER_SIZE ? SMEM_EXPERT_COUNT_SIZE : SMEM_SEND_BUFFER_SIZE)
            : 0u;
#elif defined(SM90_MOE_ALIAS_DISPATCH_SMEM) && SM90_MOE_ALIAS_DISPATCH_SMEM
    constexpr uint32_t SMEM_DISPATCH_BASE_SIZE =
        SMEM_EXPERT_COUNT_SIZE > SMEM_SEND_BUFFER_SIZE ? SMEM_EXPERT_COUNT_SIZE : SMEM_SEND_BUFFER_SIZE;
#else
    constexpr uint32_t SMEM_DISPATCH_BASE_SIZE =
        SMEM_EXPERT_COUNT_SIZE + SMEM_SEND_BUFFER_SIZE;
#endif
    constexpr uint32_t kL2SmemStrideN =
        (kWeaveSm90FastSwapL2 and kSwapABActive and not kWeaveSm90ScatterRoleDisp) ? (WG_BLOCK_N + 8u) : WG_BLOCK_N;
    constexpr uint32_t SMEM_CD_L1_SIZE = MegaMoEPhase::runs_linear1 ?
        kNumEpilogueWarpgroups * WG_BLOCK_M * WG_L1_OUT_BLOCK_N * sizeof(cutlass::float_e4m3_t) : 0u;
    constexpr uint32_t kScatL2RawBytes =
        kNumEpilogueWarpgroups * WG_BLOCK_M * kL2SmemStrideN * kCombineElementBytes;
    // Fused comm_owned SMEM handoff: dispatch scratch padded to the whole L2
    // staging tile (the tile is NOT in the CD region; see kScatStagingInDispatch).
    constexpr uint32_t SMEM_DISPATCH_TOTAL_SIZE = kScatStagingInDispatch
        ? cute::max(SMEM_DISPATCH_BASE_SIZE,
                    math::constexpr_align<uint32_t>(kScatL2RawBytes, kSharedMemoryAlignment))
        : SMEM_DISPATCH_BASE_SIZE;
    // The HBM queue path reuses the ordinary inline L2 SMEM staging tile before
    // publishing it to local HBM, so it needs the full tile allocation even when
    // scat_disp would otherwise alias it with the dispatch scratch region.
    constexpr bool kFullL2SmemStaging =
        (not kWeaveSm90ScatterRoleDisp) or (kHbmScatQueueReq and MegaMoEPhase::is_fused);
    constexpr uint32_t SMEM_CD_L2_SIZE = (!MegaMoEPhase::runs_linear2 || kDirectL2Scatter) ? 0u :
        (kFullL2SmemStaging
            ? kScatL2RawBytes
            : (kScatL2RawBytes > SMEM_DISPATCH_TOTAL_SIZE ? (kScatL2RawBytes - SMEM_DISPATCH_TOTAL_SIZE) : 0u));
    DG_STATIC_ASSERT(not kScatStagingInDispatch or
                     (SMEM_CD_L2_SIZE == 0u and SMEM_DISPATCH_TOTAL_SIZE >= kScatL2RawBytes),
                     "Fused comm-owned L2 staging must sit entirely in the dispatch scratch region");
    constexpr uint32_t SMEM_CD_SWAP_L1_FP32_SIZE =
        kSwapABActive ? BLOCK_M * L1_OUT_BLOCK_N * sizeof(float) : 0u;
    constexpr uint32_t SMEM_CD_SWAP_L1_FP8_SIZE =
        kSwapABActive ? BLOCK_M * L1_OUT_BLOCK_N * sizeof(cutlass::float_e4m3_t) : 0u;
    constexpr uint32_t SMEM_CD_SWAP_L1_SIZE =
        kSwapABActive ? (SMEM_CD_SWAP_L1_FP32_SIZE + SMEM_CD_SWAP_L1_FP8_SIZE) : 0u;
    constexpr uint32_t SMEM_CD_OUTPUT_BASE_SIZE =
        SMEM_CD_L1_SIZE > SMEM_CD_L2_SIZE ? SMEM_CD_L1_SIZE : SMEM_CD_L2_SIZE;
    constexpr uint32_t SMEM_CD_OUTPUT_WITH_SWAP_SIZE =
        SMEM_CD_OUTPUT_BASE_SIZE > SMEM_CD_SWAP_L1_SIZE ?
            SMEM_CD_OUTPUT_BASE_SIZE : SMEM_CD_SWAP_L1_SIZE;
    constexpr uint32_t SMEM_CD_OUTPUT_SIZE = math::constexpr_align(
        SMEM_CD_OUTPUT_WITH_SWAP_SIZE, kSharedMemoryAlignment);
    constexpr uint32_t SMEM_CD_SIZE = SMEM_CD_OUTPUT_SIZE;
    DG_STATIC_ASSERT(not (kWeaveSm90FastSwapL2 and kSwapABActive) or
                     SMEM_CD_L2_SIZE <= SMEM_CD_SWAP_L1_SIZE,
                     "Padded SwapAB L2 SMEM slice must fit inside SwapAB L1 staging region");

