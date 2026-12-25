    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using Allocator = cute::TMEM::Allocator2Sm;
    constexpr bool kIsOutputFP32 = cute::is_same_v<output_dtype_t, float>;
    DG_STATIC_ASSERT(kIsOutputFP32 or cute::is_same_v<output_dtype_t, nv_bfloat16>, "Invalid output dtype");

    // Use one domain when clusters cannot split evenly across device locality domains
    constexpr uint32_t kNumLocalityDomains =
        L1_SHAPE_N % (BLOCK_N * 2 * kNumDeviceLocalityDomains) == 0 and
        L2_SHAPE_N % (BLOCK_N * 2 * kNumDeviceLocalityDomains) == 0 ? kNumDeviceLocalityDomains : 1;

    // Template checks
    DG_STATIC_ASSERT(kNumDispatchThreads % 128 == 0, "Invalid number of dispatch threads");
    DG_STATIC_ASSERT(kNumNonEpilogueThreads == 128, "Invalid number of MMA non-epilogue threads");
    DG_STATIC_ASSERT(kNumEpilogueThreads % 128 == 0, "Invalid number of MMA epilogue and combine threads");
    DG_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");
    // Scatter family: the v2 fp8xfp4 L2 epilogue is epilogue-owned and stages through shared memory
    // (the STSM transpose from the column-major TMEM load layout). The host refuses every other gear
    // before launch; these asserts keep a hand-written instantiation honest too.
    DG_STATIC_ASSERT(kScatterOwner == 0u, "v2 fp8xfp4 scatter is epilogue-owned (comm_only has no queue)");
    DG_STATIC_ASSERT(kScatterStaging == 1u, "v2 fp8xfp4 scatter must stage through shared memory");
    DG_STATIC_ASSERT(kScatterActiveSMs == 0u and kScatterWarps == 0u,
                     "v2 fp8xfp4 has no separate scatter warp/SM subset");
    DG_STATIC_ASSERT(kNumEpilogueStages >= 1u and kNumEpilogueStages <= 4u, "Invalid epilogue TMEM stages");
    DG_STATIC_ASSERT(kReadyGroupSize == 0u or kReadyGroupSize == 1u or kReadyGroupSize == 2u or
                     kReadyGroupSize == 4u or kReadyGroupSize == 8u or kReadyGroupSize == 16u,
                     "Invalid ready group size");

    // Thread indices
    const bool is_leader_cta = cute::block_rank_in_cluster() == 0;
    const uint32_t sm_idx = blockIdx.x;
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx = ptx::get_lane_idx();

    // Prefetch TMA descriptors at the very beginning
    if (warp_idx == 0) {
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_output);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_weights);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_output);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_weights);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_weights_sf);
    }

    // Workspaces and Buffer
    const auto buffer = layout::inference::MegaMoEBuffer(
        sym_buffer.get_base_ptr(),
        kHidden, kIntermediateHidden,
        kNumRanks, kNumExperts,
        kNumMaxTokensPerRank, kNumTopk,
        kNumRingTokens, kNumSFRingTokens,
        /*with_sf=*/ true,
        kNumSharedExperts
    );
    const auto workspace = buffer.workspace;

    using L2KBlockDependency = mega_moe::inference::L2KBlockDependency<L1_SHAPE_N, BLOCK_N, BLOCK_K, kSpinBackoffNs>;

    // SF and its buffer configs
    constexpr uint32_t kGranK = 32;
    constexpr uint32_t kNumUTCCPAlignedElems = 128;
    DG_STATIC_ASSERT(SF_BLOCK_M == math::constexpr_align(BLOCK_M, kNumUTCCPAlignedElems), "Invalid SF_BLOCK_M");
    DG_STATIC_ASSERT(SF_BLOCK_N == BLOCK_N, "No padding is needed for SFB");

    // Map a token index within a block to the UTCCP 4x32 SF layout
    const auto transform_sf_token_idx_in_block = [](const uint32_t& token_idx_in_block) {
        return (token_idx_in_block & ~127u) + (token_idx_in_block & 31u) * 4 + ((token_idx_in_block >> 5) & 3u);
    };

    // Data types
    // NOTES: activations and shared weights are FP8 (e4m3); routed weights may be FP8 or FP4 (e2m1)
    using a_dtype_t = cutlass::float_e4m3_t;
    using shared_b_dtype_t = cutlass::float_e4m3_t;
    constexpr bool kIsWeightFP8 = cute::is_same_v<weight_dtype_t, cutlass::float_e4m3_t>;
    DG_STATIC_ASSERT(kIsWeightFP8 or cute::is_same_v<weight_dtype_t, cutlass::detail::float_e2m1_unpacksmem_t>, "Invalid routed weight type");

    // MMA configs
    // NOTES: always swap A/B, 2-CTA MMA, and matrices are K-major
    constexpr uint32_t LAYOUT_AD_M = 128;
    constexpr uint32_t UMMA_M = LAYOUT_AD_M * 2;
    constexpr uint32_t UMMA_N = BLOCK_M;  // Swap AB
    constexpr uint32_t UMMA_BLOCK_K = 128;
    constexpr uint32_t UMMA_K = 32;
    constexpr uint32_t LOAD_BLOCK_M = BLOCK_M / 2;  // Multicast on A
    constexpr uint32_t LOAD_BLOCK_N = BLOCK_N;
    DG_STATIC_ASSERT(BLOCK_M % 16 == 0, "Invalid block M");
    DG_STATIC_ASSERT(BLOCK_N == LAYOUT_AD_M, "Invalid block N");

    // Swizzle configs
    constexpr uint32_t kSwizzleAMode = 128;
    constexpr uint32_t kSwizzleBMode = 128;
    constexpr uint32_t kSwizzleCDMode = 128;
    DG_STATIC_ASSERT(BLOCK_N % kSwizzleCDMode == 0, "Invalid block N");

    // Epilogue configs (kNumEpilogueStages is a template argument: GEMM*_CONFIG EPI)
    constexpr uint32_t kNumTMAStoreStages = 2;
    // Prefetch so the TMEM stage is released earlier, keeping the epilogue off the critical path
    constexpr uint32_t ATOM_M = 8;

    // Shared memory
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

    // Scheduler configs
    constexpr uint32_t kNumScheduleStages = 2;
    constexpr uint32_t kNumScheduleConsumerThreads = 2 * kNumEpilogueThreads;

    // Shared memory sizes
    // NOTES: FP8 CD output for L1 (2 TMA stages, BLOCK_N/2 post-SwiGLU), BF16 output for L2 (no TMA, a single stage)
    constexpr uint32_t L1_OUT_BLOCK_N = BLOCK_N / 2;
    constexpr uint32_t AMAX_REDUCTION_WARP_BUFFER_SIZE = STORE_BLOCK_M / 2; // float2

    // Single-token pulls keep every chunk of the token in flight at once when the chunk-chain
    // restructuring is enabled (kPullChain == 1), so each dispatch warp needs one SMEM slot per
    // chunk; otherwise (and for multi-token batches) one slot per token. Must match the host.
    constexpr uint32_t kNumPullSlots =
        (kNumPullTokens == 1u and kPullChain == 1u) ? cute::max(kHidden / kNumBytesPerPull, 1u) : kNumPullTokens;
    constexpr uint32_t kDispatchSendSmemBytes =
        kRegPullBytes > 0u ? 0u : (kNumDispatchWarps * kNumPullSlots * kNumBytesPerPull);
    // Scheduler pool-offset cache (kSchedScanMode >= 4): one uint32 per expert slot, written once
    // after the recv counts land. Lives in the combine-reusable region: combine only starts after
    // every GEMM task has been published and the scheduler has retired.
    constexpr uint32_t kNumSchedOffsetSlots =
        kSchedScanMode >= 4u ? math::constexpr_ceil_div(kNumExpertsPerRank, 32u) * 32u : 1u;
    struct SharedStorage {
        detail::DispatchSmemStorage<kNumExperts, kDispatchSendSmemBytes, kSharedMemoryAlignment> dispatch;
        union {
            struct {
                alignas(kSharedMemoryAlignment) cutlass::float_e4m3_t data[kNumEpilogueWarpgroups][kNumTMAStoreStages][STORE_BLOCK_M * L1_OUT_BLOCK_N];
                uint16_t packed_sf[kNumEpilogueWarpgroups][STORE_BLOCK_M];
            } l1;
            alignas(kSharedMemoryAlignment) nv_bfloat16 l2[kNumEpilogueWarpgroups][STORE_BLOCK_M_L2 * BLOCK_N];
        } smem_d;
        alignas(kSharedMemoryAlignment) a_dtype_t smem_a[kNumStages][LOAD_BLOCK_M * BLOCK_K];
        alignas(kSharedMemoryAlignment) weight_dtype_t smem_b[kNumStages][LOAD_BLOCK_N * BLOCK_K];
        uint32_t smem_sfa[kNumStages][SF_BLOCK_M * (BLOCK_K / 128)];
        uint32_t smem_sfb[kNumStages][SF_BLOCK_N * (BLOCK_K / 128)];
        union {
            float2 amax[kNumEpilogueWarps][AMAX_REDUCTION_WARP_BUFFER_SIZE];
            float sum_sq[2][kNumEpilogueWarps];
        } reduction;
        task_info_t task_infos[kNumScheduleStages];
        Barrier dispatch_barriers[kNumDispatchWarps];
        Barrier full_barriers[kNumStages];
        Barrier empty_barriers[kNumStages];
        Barrier tmem_full_barriers[kNumEpilogueStages];
        Barrier tmem_empty_barriers[kNumEpilogueStages];
        Barrier combine_barriers[kNumEpilogueWarps * 2];
        Barrier task_info_full_barriers[kNumScheduleStages];
        Barrier task_info_empty_barriers[kNumScheduleStages];
        uint32_t tmem_ptr_in_smem;
        // Trailing so the offsets of every field above match the upstream layout exactly.
        alignas(16) uint32_t sched_pool_offsets[kNumSchedOffsetSlots];
    };
    constexpr uint32_t kNumReusableSmemBytes = offsetof(SharedStorage, reduction);
    SharedStorage &shared_storage = *reinterpret_cast<SharedStorage*>(smem_buffer);

    // Send buffers (unused when kRegPullBytes > 0)
    constexpr auto pull_layout = layout::inference::Data(kNumBytesPerPull);
    const auto smem_send_buffers = layout::inference::Buffer(
        pull_layout, kNumDispatchWarps, kNumPullSlots,
        shared_storage.dispatch.send_ptr());

    // Tensor memory size
    constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumEpilogueStages;
    constexpr uint32_t kNumSFATmemCols = SF_BLOCK_M / 32;
    constexpr uint32_t kNumSFBTmemCols = SF_BLOCK_N / 32;
    constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols + kNumSFATmemCols + kNumSFBTmemCols>();
    constexpr uint32_t kTmemStartColOfSFA = kNumAccumTmemCols;
    constexpr uint32_t kTmemStartColOfSFB = kNumAccumTmemCols + kNumSFATmemCols;
    DG_STATIC_ASSERT(32 <= kNumTmemCols and kNumTmemCols <= 512, "Invalid tensor memory columns");

    // A cluster sync is essential for 2CTA tensor memory allocation
    comm::cluster_sync_with_relaxed_arrive();

    // Initialization
    if (warp_idx == 0) {
        // Clean shared memory
        if (cute::elect_one_sync()) {
            // The bytes must be 8 bytes aligned
            ptx::st_shared_bulk(
                shared_storage.dispatch.expert_token_count,
                math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment)
            );
        }
    } else if (warp_idx == 1) {
        // Init m-barriers for dispatch
        #pragma unroll
        for (uint32_t i = lane_idx; i < kNumDispatchWarps; i += 32)
            shared_storage.dispatch_barriers[i].init(1);
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 2) {
        // Init GEMM barriers
        if (cute::elect_one_sync()) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumStages; ++ i) {
                // Arrive at 2 CTAs, A + B
                shared_storage.full_barriers[i].init(2 * 2);
                shared_storage.empty_barriers[i].init(1);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueStages; ++ i) {
                // Arrive at all CTAs
                shared_storage.tmem_full_barriers[i].init(1);
                // Arrive only at the leader CTA
                shared_storage.tmem_empty_barriers[i].init(2 * kNumEpilogueThreads);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueWarps * 2; ++ i)
                shared_storage.combine_barriers[i].init(1);
            #pragma unroll
            for (uint32_t i = 0; i < kNumScheduleStages; ++ i) {
                shared_storage.task_info_full_barriers[i].init(1);
                shared_storage.task_info_empty_barriers[i].init(kNumScheduleConsumerThreads);
            }
        }
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 3) {
        // Allocate tensor memory
        Allocator().allocate(kNumTmemCols, &shared_storage.tmem_ptr_in_smem);
    }
    cute::cluster_sync();

    // Wait for primary kernel completion
    cudaGridDependencySynchronize();

    // Task scheduler
    auto scheduler = mega_moe::inference::MegaMoEScheduler<
        BLOCK_M, BLOCK_N, BLOCK_K,
        L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K,
        kNumExpertsPerRank,
        kNumSMs, kNumRanks,
        kNumRingBlocks, kNumLocalityDomains,
        kNumSharedExperts,
        /*kEnableLPTSwizzle=*/not kHasShared,
        /*kSchedScanMode=*/kSchedScanMode,
        /*kSpinBackoffNs=*/kSpinBackoffNs>(
            workspace,
            shared_storage.task_info_full_barriers,
            shared_storage.task_info_empty_barriers,
            shared_storage.task_infos,
            shared_storage.sched_pool_offsets
    );

    // MMA pipeline and TMA phases
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;

        // Flip phases only if reach the next first stage
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    // Intra-SM Barrier indices
    constexpr uint32_t kDispatchBarrierIdx = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx = 1;
    constexpr uint32_t kEpilogueFullBarrierIdx = 2;
    constexpr uint32_t kEpilogueWGBarrierStartIdx = 3;
    constexpr uint32_t kRMSNormBarrierStartIdx = kEpilogueWGBarrierStartIdx + kNumEpilogueWarpgroups;
    DG_STATIC_ASSERT(kRMSNormBarrierStartIdx + kNumEpilogueWarps / 2 <= 16, "Too many RMSNorm barriers");

    // NVLink barrier tags
    constexpr uint32_t kAfterWorkspaceCleanBarrierTag = 1;

    // Adjust registers
    // SM100 CTA register pool: floor(65536 / kNumThreads / 8) * 8 * kNumThreads - 1024.
    // 16 warps (512t) -> 64512; 20 warps (640t) -> 60416 (exceeding this deadlocks setmaxnreg.inc).
    constexpr uint32_t kLaunchMaxRegsPerThread = ((65536u / kNumThreads) / 8u) * 8u;
    constexpr uint32_t kMaxCtaRegisters = kNumThreads * kLaunchMaxRegsPerThread - 1024u;
    constexpr bool kIs20Warp = (kNumDispatchWarps == 8u and kNumEpilogueWarps == 8u);
    constexpr bool kUseMoreEpilogueRegisters = kNumExpertsPerRank <= 64u;
    // Above 256 experts per rank a scheduler lane holds more than 8 experts, and its create_task
    // scan no longer fits the narrow-table budget (Kimi-K3 E=896 at EP1/EP2 spilled 132/140 B).
    // Fund the scheduler warp from the epilogue share; the CTA pool total is unchanged.
    constexpr bool kWideExpertTable = kNumExpertsPerRank > 256u;
    constexpr uint32_t kWideNonEpilogueRegisters = 104u;
    // setmaxnreg.dec may only LOWER a warpgroup's allocation: __launch_bounds__(kNumThreads, 1)
    // starts every warp at kLaunchMaxRegsPerThread (96 for a 20-warp CTA, 128 for 16 warps), so a
    // dealloc target above that traps with an illegal instruction. The wide-expert-table budget
    // (104) is only reachable on the 16-warp CTA; cap it at the launch allocation otherwise.
    constexpr uint32_t kNumNonEpilogueRegisters = cute::min(kLaunchMaxRegsPerThread,
        kUseMoreEpilogueRegisters ? 40u
            : (kIs20Warp ? (kWideExpertTable ? kWideNonEpilogueRegisters : 72u)
                         : (kWideExpertTable ? kWideNonEpilogueRegisters : 88u)));
    constexpr uint32_t kNumDispatchRegisters = cute::min(kLaunchMaxRegsPerThread,
        kIs20Warp
            ? (kRegPullBytes >= 1536u ? 72u : (kUseMoreEpilogueRegisters ? 56u : 64u))
            : (kUseMoreEpilogueRegisters
                ? (kRegPullBytes >= 3072u ? 96u : (kRegPullBytes >= 1536u ? 72u : (kRegPullBytes > 0u ? 56u : 48u)))
                : 96u));
    constexpr uint32_t kNumEpilogueRegisters =
        (((kMaxCtaRegisters - kNumDispatchRegisters * kNumDispatchThreads - kNumNonEpilogueRegisters * kNumNonEpilogueThreads) / kNumEpilogueThreads) & ~7u);
    DG_STATIC_ASSERT(kNumDispatchRegisters * kNumDispatchThreads +
                     kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
                     kNumEpilogueRegisters * kNumEpilogueThreads <= kMaxCtaRegisters,
                     "Too many registers");

    // Grid sync index assignments (dispatch and epilogue use separate counters to avoid conflicts)
    constexpr uint32_t kDispatchGridSyncIndex = 0;
    constexpr uint32_t kEpilogueGridSyncIndex = 1;

    // Pull-set size: 0/auto means every SM pulls. The counting/publishing phases below are restricted
    // to these SMs so the rest enter GEMM1 without waiting on the per-expert arrival chain.
    constexpr uint32_t kActiveDispatchSMs =
        (kDispatchActiveSMs == 0u or kDispatchActiveSMs > kNumSMs) ? kNumSMs : kDispatchActiveSMs;

    // Different warp roles
    // Global-arrival polling loops have no hardware suspend (unlike mbarrier.try_wait.parity, which
    // suspends the warp), so a tight ld.acquire spin burns issue slots and power on every waiting
    // warp. WEAVE_SPIN_BACKOFF_NS backs those loops off with __nanosleep.
    const auto spin_backoff = [&]() {
        if constexpr (kSpinBackoffNs > 0u)
            __nanosleep(kSpinBackoffNs);
    };
    if (warp_idx < kNumDispatchWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();

        // Dispatch warps
        DG_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");
        constexpr uint32_t kNumActivateLanes = kNumPullTokensPerWarp * kNumTopk;
        // Only the pull-set SMs count / publish / write source indices: the remaining SMs enter
        // GEMM1 immediately (the documented WEAVE_DISPATCH_ACTIVE_SMS contract). Fewer participating
        // SMs also shorten the per-expert global-atomic arrival chain that gates the peer counts.
        const auto read_topk_idx = [&](const auto& process) {
            // TODO: figure out better unrolling
            // Now, `unroll` is better than `unroll 8`
            #pragma unroll
            for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumPullTokensPerWarp;
                 i < num_tokens;
                 i += kActiveDispatchSMs * kNumDispatchWarps * kNumPullTokensPerWarp) {
                // Allocate slots for each token-topk
                int expert_idx = -1;
                if (i + (lane_idx / kNumTopk) < num_tokens and lane_idx < kNumActivateLanes) {
                    expert_idx = static_cast<int>(
                        buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[i * kNumTopk + lane_idx]);
                    if (expert_idx >= 0)
                        process(i * kNumTopk + lane_idx, expert_idx);
                }
                __syncwarp();
            }
        };

        // Count experts' tokens, publish the per-expert totals and write the source indices.
        // Restricted to the pull-set SMs (see read_topk_idx); the arrival threshold below counts
        // exactly those SMs.
        if (sm_idx < kActiveDispatchSMs) {
        read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
           atomicAdd_block(shared_storage.dispatch.expert_token_count + expert_idx, 1);
        });
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

        // Get SM offsets; the last SM publishes the expert's total count to its owner rank.
        // Reverted to the official 09e7d8e per-expert distributed publishing: #179's single global
        // arrival atomic + one-SM-publishes-all + sys fence regressed fp8xfp4 decode (qwen3.5-397b
        // S=128 EP4 measured 0.896x vs 09e7d8e) by serializing all expert publishes through one SM.
        #pragma unroll
        for (uint32_t expert_idx = thread_idx; expert_idx < kNumExperts; expert_idx += kNumDispatchThreads) {
            const uint64_t send_value = (1ull << 32) | static_cast<uint64_t>(shared_storage.dispatch.expert_token_count[expert_idx]);
            const auto old_status = ptx::atomic_add(workspace.get_expert_send_count_ptr(expert_idx), send_value);
            shared_storage.dispatch.expert_token_count[expert_idx] = static_cast<uint32_t>(old_status);
            if (static_cast<uint32_t>(old_status >> 32) == kActiveDispatchSMs - 1) {
                const auto dst_rank_idx = expert_idx / kNumExpertsPerRank, dst_local_expert_idx = expert_idx % kNumExpertsPerRank;
                const auto expert_status = (1ull << 32) | static_cast<uint32_t>(old_status + send_value);
                ptx::st_relaxed_sys(
                    sym_buffer.map(workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx), dst_rank_idx),
                    expert_status);
                ptx::red_add_relaxed_sys(
                    sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx),
                    expert_status);
            }
        }
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

        // Write source indices (~2 us with 512 tokens)
        read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
            const auto dst_rank_idx = expert_idx / kNumExpertsPerRank;
            const auto dst_slot_idx = atomicAdd_block(shared_storage.dispatch.expert_token_count + expert_idx, 1);
            const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                expert_idx % kNumExpertsPerRank, sym_buffer.rank_idx, dst_slot_idx);
            ptx::st_relaxed_sys(sym_buffer.map(dst_ptr, dst_rank_idx), token_topk_idx + 1);
        });
        }

        // Wait for every source rank's token count
        scheduler.fetch_expert_recv_count();

        // Ensure all dispatch warps have read the counts before cleanup
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Pull token data and SF from the remote ranks into the local ring buffer
        uint32_t pull_mbarrier_phase = 0, num_pull_tokens = 0;
        const auto pull_buffer = smem_send_buffers.get_rank_buffer(warp_idx);
        const auto pull_mbarrier = &shared_storage.dispatch_barriers[warp_idx];
        const auto local_sf_ptr = buffer.l1_sf_buffer.get_base_ptr<uint32_t>();

