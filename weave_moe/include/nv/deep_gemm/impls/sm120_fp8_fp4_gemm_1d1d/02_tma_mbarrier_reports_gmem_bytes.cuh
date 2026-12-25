    namespace sm120_mma = mma::sm120;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;

    static constexpr uint32_t MMA_M = 16;
    static constexpr uint32_t MMA_N = 8;
    static constexpr uint32_t MMA_K = kIsFP4 ? sm120_mma::FP4_MMA_K : sm120_mma::FP8_MMA_K;
    static constexpr uint32_t MMA_ACCUM = 4;

    DG_STATIC_ASSERT(cute::is_same_v<cd_dtype_t, float> or cute::is_same_v<cd_dtype_t, cutlass::bfloat16_t>,
                     "Only float or bfloat16 output supported");
    DG_STATIC_ASSERT(!(kIsFP4 && kBIsFP4), "Use kIsFP4 for symmetric FP4x4, not kBIsFP4");
    // kAIsFP4 = mixed FP4_A x FP8_B (swapAB of the FP8xFP4 mixed path): A fp4-unpacked at k32, B fp8.
    DG_STATIC_ASSERT(!(kAIsFP4 && (kIsFP4 || kBIsFP4)), "kAIsFP4 (fp4_A x fp8_B) is exclusive");
    DG_STATIC_ASSERT(!kBIsFP4 || kBKMajor, "Mixed FP8xFP4 requires K-major B");
    DG_STATIC_ASSERT(kNumTMAThreads > 0, "SM120a always uses warp-specialized pipeline");
    DG_STATIC_ASSERT(kNumMathThreads % 32 == 0, "Invalid math threads");
    DG_STATIC_ASSERT(BLOCK_M % MMA_M == 0 and BLOCK_N % MMA_N == 0 and BLOCK_K % MMA_K == 0, "Invalid block dims");

    static constexpr uint32_t kNumSFAStagesPerLoad = (4 * kGranKA) / BLOCK_K;
    static constexpr uint32_t kNumSFBStagesPerLoad = (4 * kGranKB) / BLOCK_K;

    static constexpr uint32_t kNumMathWarps = kNumMathThreads / 32;
    static constexpr uint32_t kNTiles = BLOCK_N / MMA_N;
    static constexpr uint32_t kKSteps = BLOCK_K / MMA_K;

    // Cooperative warp layout: warps split across M and N dimensions.
    // BLOCK_M < 64 cannot feed 4 M-warps (kMTilesPerWarp would be 0), so swap to a 2x4 layout;
    // it requires BLOCK_N % 32 == 0 (filtered in heuristics).
    static constexpr uint32_t kNWarps = (BLOCK_M < 64) ? 4 : 2;
    static constexpr uint32_t kMWarps = kNumMathWarps / kNWarps;
    static constexpr uint32_t kMTilesPerWarp = BLOCK_M / kMWarps / MMA_M;
    static constexpr uint32_t kNTilesPerWarp = kNTiles / kNWarps;
    static constexpr uint32_t kAccumPerWarp = kMTilesPerWarp * kNTilesPerWarp * MMA_ACCUM;

    DG_STATIC_ASSERT(BLOCK_M == kMWarps * kMTilesPerWarp * MMA_M, "M tiles must divide evenly");
    DG_STATIC_ASSERT(kNTiles % kNWarps == 0, "N tiles must divide evenly among N warps");
    DG_STATIC_ASSERT(not kBKMajor or kNTilesPerWarp >= 1, "Need at least 1 N-tile per warp");

    static constexpr uint32_t kTMARegisters = 40;
    static constexpr uint32_t kMMARegisters = 232;

    // SMEM D buffer for TMA store epilogue (sub-tile: kEpiSubM rows at a time)
    static constexpr bool kUseTMAStoreEpilogue = kSwizzleCDMode > 0
        and BLOCK_N * sizeof(cd_dtype_t) >= kSwizzleCDMode
        and (BLOCK_N * sizeof(cd_dtype_t)) % kSwizzleCDMode == 0;
    static constexpr uint32_t kNumEpiMSubs = kUseTMAStoreEpilogue ? (BLOCK_M / kEpiSubM) : 0;
    static constexpr uint32_t SMEM_D = kUseTMAStoreEpilogue
        ? static_cast<uint32_t>((BLOCK_N * sizeof(cd_dtype_t) / kSwizzleCDMode) * kSwizzleCDMode * kEpiSubM)
        : 0u;
    static constexpr uint32_t kSwizzleCDShift = kSwizzleCDMode > 0 ? (7 - __builtin_ctz(kSwizzleCDMode)) : 0;
    static constexpr uint32_t kSwizzleCDMask = kSwizzleCDMode > 0 ? (kSwizzleCDMode / 16 - 1) : 0;
    static constexpr uint32_t kTMAStoreInnerDim = kSwizzleCDMode / sizeof(cd_dtype_t);
    static constexpr uint32_t kNumTMAStores = kUseTMAStoreEpilogue
        ? BLOCK_N * sizeof(cd_dtype_t) / kSwizzleCDMode : 0;

    static constexpr uint32_t SMEM_TM = (is_k_grouped_contiguous(kGemmType) ? sizeof(cute::TmaDescriptor) * 2 : 0);
    // FP4 uses packed SMEM (4-bit per element = 0.5 bytes), FP8 uses 1 byte per element.
    static constexpr uint32_t kSMEMKBytes = kIsFP4 ? (BLOCK_K / 2) : BLOCK_K;
    static constexpr uint32_t SMEM_A  = BLOCK_M * kSMEMKBytes;
    static constexpr uint32_t kSMEMBRowBytes = kBKMajor ? kSMEMKBytes : BLOCK_N;
    static constexpr uint32_t SMEM_B  = kBKMajor ? (BLOCK_N * kSMEMKBytes) : (BLOCK_K * BLOCK_N);
    static constexpr uint32_t SMEM_SFA = math::constexpr_align(static_cast<uint32_t>(BLOCK_M * sizeof(int32_t)), 128u);
    static constexpr uint32_t SMEM_SFB = math::constexpr_align(static_cast<uint32_t>(BLOCK_N * sizeof(int32_t)), 128u);
    static constexpr uint32_t TMA_SFA_BYTES = BLOCK_M * sizeof(int32_t);
    static constexpr uint32_t TMA_SFB_BYTES = BLOCK_N * sizeof(int32_t);
    // TMA mbarrier reports GMEM bytes. For .b4x16_p64 (kBIsFP4): GMEM = SMEM/2 (packed).
    // For packed FP4 (kIsFP4): SMEM already uses packed size, so SMEM_B = GMEM bytes.
    static constexpr uint32_t TMA_B_BYTES = kBIsFP4 ? (SMEM_B / 2) : SMEM_B;
    // kAIsFP4: A is fp4 packed in GMEM (.b4x16 expands to unpacked SMEM), so GMEM = SMEM_A/2.
    static constexpr uint32_t TMA_A_BYTES = kAIsFP4 ? (SMEM_A / 2) : SMEM_A;
    static constexpr uint32_t SMEM_TMA_BYTES = TMA_A_BYTES + TMA_B_BYTES + TMA_SFA_BYTES + TMA_SFB_BYTES;
    // ldmatrix K stride in bytes: FP4 packed = MMA_K/2, FP8 = MMA_K. Both = 32 bytes.
    static constexpr uint32_t kLdmK = kIsFP4 ? (MMA_K / 2) : MMA_K;
    // tma::copy swizzle for split computation: FP4 packed with B64 has 64 byte rows = full BLOCK_K,
    // so one TMA copy covers the entire tile. Use 0 to get single-copy path.
    static constexpr uint32_t kTMACopySwizzleA = kIsFP4 ? 0u : kSwizzleAMode;
    static constexpr uint32_t kTMACopySwizzleB = kIsFP4 ? 0u : kSwizzleBMode;

    shape_m = SHAPE_M != 0 ? SHAPE_M : shape_m;
    shape_n = SHAPE_N != 0 ? SHAPE_N : shape_n;
    shape_k = SHAPE_K != 0 ? SHAPE_K : shape_k;

    const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
    const uint32_t lane_idx = threadIdx.x % 32;

    // SMEM layout: pipeline data first (1024-aligned for B128 swizzle),
    // tensor map descriptors at the end (K-grouped only)
    extern __shared__ __align__(1024) uint8_t smem_buffer[];

    auto smem_d_base = reinterpret_cast<cd_dtype_t*>(smem_buffer);

    constexpr uint32_t PIPE_BASE = SMEM_D;
    auto smem_a = utils::PatternVisitor([&](const uint32_t& s) {
        return reinterpret_cast<char*>(smem_buffer + PIPE_BASE + s * SMEM_A);
    });
    auto smem_b = utils::PatternVisitor([&](const uint32_t& s) {
        return reinterpret_cast<char*>(smem_buffer + PIPE_BASE + kNumStages * SMEM_A + s * SMEM_B);
    });
    constexpr uint32_t SF_BASE = PIPE_BASE + kNumStages * (SMEM_A + SMEM_B);
    auto smem_sfa = utils::PatternVisitor([&](const uint32_t& s) {
        return reinterpret_cast<char*>(smem_buffer + SF_BASE + s * SMEM_SFA);
    });
    auto smem_sfb = utils::PatternVisitor([&](const uint32_t& s) {
        return reinterpret_cast<char*>(smem_buffer + SF_BASE + kNumStages * SMEM_SFA + s * SMEM_SFB);
    });
    constexpr uint32_t BAR_BASE = SF_BASE + kNumStages * (SMEM_SFA + SMEM_SFB);
    auto full_barriers = utils::PatternVisitor([&](const uint32_t& s) {
        return reinterpret_cast<Barrier*>(smem_buffer + BAR_BASE + s * sizeof(Barrier));
    });
    auto empty_barriers = utils::PatternVisitor([&](const uint32_t& s) {
        return reinterpret_cast<Barrier*>(smem_buffer + BAR_BASE + (kNumStages + s) * sizeof(Barrier));
    });

    // Tensor map descriptors at the end of SMEM (K-grouped only)
    constexpr uint32_t TM_BASE = BAR_BASE + 2 * kNumStages * sizeof(Barrier);
    auto smem_tm_a = reinterpret_cast<cute::TmaDescriptor*>(smem_buffer + TM_BASE);
    auto smem_tm_b = smem_tm_a + 1;
    auto gmem_tm_a = tensor_map_buffer + blockIdx.x * 2;
    auto gmem_tm_b = gmem_tm_a + 1;

    // Prefetch TMA descriptors
    if (warp_idx == 0 and cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tensor_map_a_base);
        cute::prefetch_tma_descriptor(&tensor_map_b_base);
        cute::prefetch_tma_descriptor(&tensor_map_sfa);
        cute::prefetch_tma_descriptor(&tensor_map_sfb);
        cute::prefetch_tma_descriptor(&tensor_map_cd);
    }
    __syncwarp();

    // Barrier init (done by warp 1 before producer/consumer split)
    if (warp_idx == 1 and cute::elect_one_sync()) {
        if constexpr (is_k_grouped_contiguous(kGemmType)) {
            *smem_tm_a = tensor_map_a_base;
            *smem_tm_b = tensor_map_b_base;
        }
        #pragma unroll
        for (uint32_t i = 0; i < kNumStages; ++i) {
            full_barriers[i]->init(1);
            empty_barriers[i]->init(kNumMathWarps);
        }
        cutlass::arch::fence_barrier_init();
    }
    __syncthreads();

    cudaGridDependencySynchronize();

    // Persistent scheduler
    uint32_t m_block_idx, n_block_idx;
    static constexpr uint32_t kSFKAlignment = (kGranKA > kGranKB ? kGranKA : kGranKB) * 4;
    auto scheduler = sched_sm120::Scheduler<kGemmType, BLOCK_M, BLOCK_N, kNumGroups, 1, false, kNumSMs,
        false, kKAlignment, kSFKAlignment, sched_sm120::get_num_1d_blocks_per_group<kGemmType, BLOCK_M, BLOCK_N, kNumSMs, false>(), kSplitKFactor>(
        shape_m, shape_n, shape_k, grouped_layout);
    const auto get_pipeline = [=](const uint32_t& iter_idx) -> cute::tuple<uint32_t, uint32_t> {
        return {iter_idx % kNumStages, (iter_idx / kNumStages) & 1};
    };

    // PRODUCER WARP GROUP (TMA warps, 40 regs)
    if (warp_idx >= kNumMathWarps) {
        cutlass::arch::warpgroup_reg_dealloc<kTMARegisters>();

        const bool is_tma_leader = (warp_idx == kNumMathWarps and lane_idx == 0);
        uint32_t tma_iter_idx = 0;

        if (is_tma_leader) {
            uint32_t last_group_idx = kNumGroups;
            while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
                // Skip empty/padding tiles in the contiguous grouped layout: m_indices
                // is -1 for blocks with no routed tokens. The worst-case M_sum reserves a
                // block per local expert, but at decode only a few are routed; processing
                // the rest wastes a full-width GEMM tile (the dominant EP-decode cost).
                // Producer and consumer apply the identical check, so no barrier ops are
                // issued for skipped blocks and the pipeline stays in sync.
                if constexpr (kGemmType == GemmType::MGroupedContiguous) {
                    if (__ldg(grouped_layout + m_block_idx * BLOCK_M) < 0)
                        continue;
                }
                if constexpr (is_k_grouped_contiguous(kGemmType)) {
                    if (last_group_idx != scheduler.current_group_idx) {
                        last_group_idx = scheduler.current_group_idx;

                        const auto a_base = reinterpret_cast<const char*>(gmem_a_ptr);
                        const auto b_base = reinterpret_cast<const char*>(gmem_b_ptr);

                        if constexpr (kKGroupedConstantStride) {
                            const uint64_t a_k_byte_offset = kIsFP4
                                ? (static_cast<uint64_t>((kGemmType == GemmType::KGroupedContiguousWithPsumLayout ? scheduler.current_k_start : scheduler.current_k_cumsum)) / 2)
                                : (static_cast<uint64_t>((kGemmType == GemmType::KGroupedContiguousWithPsumLayout ? scheduler.current_k_start : scheduler.current_k_cumsum)));
                            const uint64_t b_k_byte_offset = (kIsFP4 || kBIsFP4)
                                ? (static_cast<uint64_t>((kGemmType == GemmType::KGroupedContiguousWithPsumLayout ? scheduler.current_k_start : scheduler.current_k_cumsum)) / 2)
                                : (static_cast<uint64_t>((kGemmType == GemmType::KGroupedContiguousWithPsumLayout ? scheduler.current_k_start : scheduler.current_k_cumsum)));
                            ptx::tensor_map_replace_global_addr_in_smem(smem_tm_a, a_base + a_k_byte_offset);
                            ptx::tensor_map_replace_global_addr_in_smem(smem_tm_b, b_base + b_k_byte_offset);
                            sm120::tensor_map_replace_global_dim_in_smem(smem_tm_a, scheduler.current_shape_k);
                            sm120::tensor_map_replace_global_dim_in_smem(smem_tm_b, scheduler.current_shape_k);
                        } else {
                            const uint64_t a_offset = kIsFP4
                                ? (static_cast<uint64_t>((kGemmType == GemmType::KGroupedContiguousWithPsumLayout ? scheduler.current_k_start : scheduler.current_k_cumsum)) * shape_m / 2)
                                : (static_cast<uint64_t>((kGemmType == GemmType::KGroupedContiguousWithPsumLayout ? scheduler.current_k_start : scheduler.current_k_cumsum)) * shape_m);
                            const uint64_t b_offset = (kIsFP4 || kBIsFP4)
                                ? (static_cast<uint64_t>((kGemmType == GemmType::KGroupedContiguousWithPsumLayout ? scheduler.current_k_start : scheduler.current_k_cumsum)) * shape_n / 2)
                                : (static_cast<uint64_t>((kGemmType == GemmType::KGroupedContiguousWithPsumLayout ? scheduler.current_k_start : scheduler.current_k_cumsum)) * shape_n);
                            ptx::tensor_map_replace_global_addr_in_smem(smem_tm_a, a_base + a_offset);
                            ptx::tensor_map_replace_global_addr_in_smem(smem_tm_b, b_base + b_offset);
                            const uint64_t a_new_stride = kIsFP4
                                ? static_cast<uint64_t>(scheduler.current_shape_k / 2)
                                : static_cast<uint64_t>(scheduler.current_shape_k);
                            const uint64_t b_new_stride = (kIsFP4 || kBIsFP4)
                                ? static_cast<uint64_t>(scheduler.current_shape_k / 2)
                                : static_cast<uint64_t>(scheduler.current_shape_k);
                            ptx::tensor_map_replace_global_inner_dim_stride_in_smem(
                                smem_tm_a, scheduler.current_shape_k, a_new_stride);
                            ptx::tensor_map_replace_global_inner_dim_stride_in_smem(
                                smem_tm_b, scheduler.current_shape_k, b_new_stride);
                        }

                        // Make sure the tensor maps are not used by in-flight TMA loads before updating GMEM
                        cute::tma_desc_commit_group();
                        cute::tma_desc_wait_group();
                        // Only used to prevent `ptxas` from moving the following GMEM stores before `cute::tma_desc_wait_group()`.
                        // Shouldn't be needed otherwise, since we only use one thread
                        __syncwarp(1u << lane_idx);

                        *gmem_tm_a = *smem_tm_a;
                        *gmem_tm_b = *smem_tm_b;
                        ptx::tensor_map_release_gpu();
                        ptx::tensor_map_acquire_gpu(gmem_tm_a);
                        ptx::tensor_map_acquire_gpu(gmem_tm_b);
                    }
                }

                const uint32_t current_shape_k = (is_k_grouped_contiguous(kGemmType) ? scheduler.current_shape_k : shape_k);
                const uint32_t num_k_blocks = math::ceil_div(current_shape_k, BLOCK_K);
                uint32_t kb_start = 0, kb_end = num_k_blocks;
                if constexpr (kSplitKFactor > 1) {
                    const uint32_t k_per_split = num_k_blocks / kSplitKFactor;
                    kb_start = scheduler.split_k_idx * k_per_split;
                    kb_end = (scheduler.split_k_idx == kSplitKFactor - 1) ? num_k_blocks : kb_start + k_per_split;
                }
                constexpr bool kAGroupOffset = (kGemmType == GemmType::MGroupedMasked);
                const uint32_t m_idx = scheduler.template get_global_idx<kAGroupOffset>(shape_m, BLOCK_M, m_block_idx);
                constexpr bool kBGroupOffset = not (kGemmType == GemmType::Normal or is_k_grouped_contiguous(kGemmType));
                const uint32_t n_idx = scheduler.template get_global_idx<kBGroupOffset>(shape_n, BLOCK_N, n_block_idx, m_block_idx);
                const auto tma_a_desc = (is_k_grouped_contiguous(kGemmType) ? gmem_tm_a : &tensor_map_a_base);
                const auto tma_b_desc = (is_k_grouped_contiguous(kGemmType) ? gmem_tm_b : &tensor_map_b_base);

                constexpr bool kIsBatchedMM = (kGemmType == GemmType::Batched);
                const uint32_t batch_idx = kIsBatchedMM ? scheduler.current_group_idx : 0;

                for (uint32_t kb = kb_start; kb < kb_end; ++kb) {
                    CUTE_TIE_DECL(get_pipeline(tma_iter_idx++), s, p);
                    empty_barriers[s]->wait(p ^ 1);

                    const uint32_t k_idx = kb * BLOCK_K;
                    uint32_t sfa_k, sfb_k;
                    if constexpr (is_k_grouped_contiguous(kGemmType)) {
                        sfa_k = scheduler.current_sf_k_cumsum + kb / kNumSFAStagesPerLoad;
                        sfb_k = scheduler.current_sf_k_cumsum + kb / kNumSFBStagesPerLoad;
                    } else {
                        const uint32_t shape_sfa_k = math::ceil_div(shape_k, BLOCK_K * kNumSFAStagesPerLoad);
                        const uint32_t shape_sfb_k = math::ceil_div(shape_k, BLOCK_K * kNumSFBStagesPerLoad);
                        constexpr bool kSFAGroupOffset = not is_m_grouped_contiguous(kGemmType);
                        sfa_k = scheduler.template get_global_idx<kSFAGroupOffset, sched_sm120::IndexType::SF_K>(
                            shape_sfa_k, 1, kb / kNumSFAStagesPerLoad, m_block_idx);
                        constexpr bool kSFBGroupOffset = not (kGemmType == GemmType::Normal);
                        sfb_k = scheduler.template get_global_idx<kSFBGroupOffset, sched_sm120::IndexType::SF_K>(
                            shape_sfb_k, 1, kb / kNumSFBStagesPerLoad, m_block_idx);
                    }
                    tma::copy<BLOCK_M, BLOCK_K, 0>(&tensor_map_sfa, full_barriers[s], smem_sfa[s], m_block_idx * BLOCK_M, sfa_k, 1);
                    tma::copy<BLOCK_N, BLOCK_K, 0>(&tensor_map_sfb, full_barriers[s], smem_sfb[s], n_block_idx * BLOCK_N, sfb_k, 1);
                    tma::copy<BLOCK_K, BLOCK_M, kTMACopySwizzleA, char, kIsBatchedMM>(tma_a_desc, full_barriers[s], smem_a[s], k_idx, m_idx, 1, batch_idx);
                    if constexpr (kBKMajor) {
                        tma::copy<BLOCK_K, BLOCK_N, kTMACopySwizzleB, char, kIsBatchedMM>(tma_b_desc, full_barriers[s], smem_b[s], k_idx, n_idx, 1, batch_idx);
                    } else {
                        tma::copy<BLOCK_N, BLOCK_K, kSwizzleBMode, char, kIsBatchedMM>(
                            tma_b_desc, full_barriers[s], smem_b[s],
                            n_idx, k_idx, 1, batch_idx);
                    }
                    full_barriers[s]->arrive_and_expect_tx(SMEM_TMA_BYTES);
                }
            }
        }
    }
    // CONSUMER WARP GROUPS (math warps, 232 regs)
    else {
        cutlass::arch::warpgroup_reg_alloc<kMMARegisters>();

        const uint32_t math_warp_idx = warp_idx;
        const uint32_t group_id = lane_idx / 4;
        const uint32_t thread_id = lane_idx % 4;
        const uint32_t warp_m = math_warp_idx / kNWarps;
        const uint32_t warp_n = math_warp_idx % kNWarps;
        const uint32_t m_tile_base = warp_m * kMTilesPerWarp;
        const uint32_t n_tile_base = warp_n * kNTilesPerWarp;

        float accum[kAccumPerWarp];
        uint32_t iter_idx = 0;

        while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
            // Skip empty/padding tiles (m_indices == -1); see the matching check in the
            // producer loop. Both warp groups skip identically, so barriers stay in sync.
            if constexpr (kGemmType == GemmType::MGroupedContiguous) {
                if (__ldg(grouped_layout + m_block_idx * BLOCK_M) < 0)
                    continue;
            }
            const uint32_t current_shape_k = (is_k_grouped_contiguous(kGemmType) ? scheduler.current_shape_k : shape_k);
            const uint32_t num_k_blocks_total = math::ceil_div(current_shape_k, BLOCK_K);
            uint32_t num_k_blocks_start = 0, num_k_blocks = num_k_blocks_total;
            if constexpr (kSplitKFactor > 1) {
                const uint32_t k_per_split = num_k_blocks_total / kSplitKFactor;
                num_k_blocks_start = scheduler.split_k_idx * k_per_split;
                num_k_blocks = ((scheduler.split_k_idx == kSplitKFactor - 1) ? num_k_blocks_total : num_k_blocks_start + k_per_split) - num_k_blocks_start;
            }

            #pragma unroll
            for (uint32_t i = 0; i < kAccumPerWarp; ++i) accum[i] = 0.f;

            // kAIsFP4 uses the regular (non-perNTileX4) path to keep the fp4-A load localized.
            static constexpr bool kUsePerNTileX4 = kBKMajor and not kBIsFP4 and not kAIsFP4 and (kKSteps >= 2);
            using sf_t = cute::conditional_t<kIsFP4, uint16_t, uint8_t>;

            // SF-major loop: when gran_k >= BLOCK_K, one packed int32 SF covers
            // kNumSFAStagesPerLoad K-blocks. Load SF into registers once per SF tile,
            // extract with compile-time byte index via cute::for_each.
            static constexpr bool kUseSFMajorLoop = (kGranKA >= BLOCK_K) and (kGranKB >= BLOCK_K)
                and (kNumSFAStagesPerLoad == kNumSFBStagesPerLoad);
            static_assert(!kUseSFMajorLoop || kNumSFAStagesPerLoad == kNumSFBStagesPerLoad,
                "SF-major loop requires matching A/B SF tile sizes");
            static constexpr uint32_t kSFTileKBlocks = kUseSFMajorLoop ? kNumSFAStagesPerLoad : 1;

            if constexpr (kUseSFMajorLoop) {
            // SF-MAJOR PATH: gran_k >= BLOCK_K
            // Load SF packed int32 into registers once per kSFTileKBlocks K-blocks,
            // extract bytes with compile-time index via cute::for_each.
            // SwizzleContext hoisted outside K-block loop (loop-invariant).
            uint32_t sf_packed_a[kMTilesPerWarp];
            uint32_t sf_packed_b[kNTilesPerWarp];
            const uint32_t num_full_sf_tiles = num_k_blocks / kSFTileKBlocks;
            const uint32_t kb_tail_start = num_full_sf_tiles * kSFTileKBlocks;

            sm120::SwizzleContext<kSwizzleAMode> a_ctx[kMTilesPerWarp];
            #pragma unroll
            for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt) {
                int a_row = (lane_idx & 7) + ((lane_idx >> 3) & 1) * 8 + (m_tile_base + mt) * 16;
                a_ctx[mt].init(a_row, kSMEMKBytes);
            }
            sm120::SwizzleContext<kSwizzleBMode> b_ctx[kNTilesPerWarp];
            #pragma unroll
            for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt) {
                int b_row = (lane_idx & 7) + (n_tile_base + nt) * 8;
                b_ctx[nt].init(b_row, kSMEMKBytes);
            }

            // Main body: compile-time unrolled K-blocks within each SF tile
            for (uint32_t sf_tile = 0; sf_tile < num_full_sf_tiles; ++sf_tile) {
            cute::for_each(cute::make_int_sequence<kSFTileKBlocks>{}, [&](auto kb_inner_ic) {
                constexpr uint32_t kb_inner = kb_inner_ic;
                CUTE_TIE_DECL(get_pipeline(iter_idx++), stage, phase);
                full_barriers[stage]->wait(phase);

                const uint32_t kb = sf_tile * kSFTileKBlocks + kb_inner;

                if constexpr (kUsePerNTileX4) {
                    uint32_t b_nt[kNTilesPerWarp][4];
                    uint32_t a_frag[2][kMTilesPerWarp][4];
                    sf_t sfb_hoisted[kNTilesPerWarp];
                    sf_t sfa_hoisted[kMTilesPerWarp];

                    if (kb_inner == 0) {
                        #pragma unroll
                        for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt)
                            sf_packed_b[nt] = sm120::load_sf(smem_sfb[stage], (n_tile_base + nt) * MMA_N + group_id);
                        #pragma unroll
                        for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt)
                            sf_packed_a[mt] = sm120::load_sf(smem_sfa[stage],
                                (m_tile_base + mt) * MMA_M + group_id + (thread_id & 1) * 8);
                    }

                    // Compile-time byte index: maps kb_inner to the correct byte within packed SF.
                    // For split-K: k_per_split must be aligned to kSFTileKBlocks so
                    // each partition starts at an SF tile boundary.
                    constexpr uint32_t sf_byte_a = (kb_inner * BLOCK_K / kGranKA) % 4;
                    constexpr uint32_t sf_byte_b = (kb_inner * BLOCK_K / kGranKB) % 4;

                    #pragma unroll
                    for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt) {
                        if constexpr (kIsFP4) {
                            uint8_t b = sm120_mma::extract_sf_byte(sf_packed_b[nt], sf_byte_b);
                            sfb_hoisted[nt] = static_cast<uint16_t>(b) | (static_cast<uint16_t>(b) << 8);
                        } else {
                            sfb_hoisted[nt] = sm120_mma::extract_sf_byte(sf_packed_b[nt], sf_byte_b);
                        }
                    }
                    #pragma unroll
                    for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt) {
                        if constexpr (kIsFP4) {
                            uint8_t b = sm120_mma::extract_sf_byte(sf_packed_a[mt], sf_byte_a);
                            sfa_hoisted[mt] = static_cast<uint16_t>(b) | (static_cast<uint16_t>(b) << 8);
                        } else {
                            sfa_hoisted[mt] = sm120_mma::extract_sf_byte(sf_packed_a[mt], sf_byte_a);
                        }
                    }

                    static constexpr uint32_t kKStepPairs = kKSteps / 2;
                    #pragma unroll
                    for (uint32_t kp = 0; kp < kKStepPairs; ++kp) {
                        const uint32_t ks_base = kp * 2;

