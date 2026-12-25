    // v924 CPU integration extraction: logical tile coordinates, no blockIdx read.
    template <bool HasMainKBlockLoop,
              InMemoryDataOperationEnum CGlobalMemoryDataOperation,
              TailNumber TailNum = TailNumber::Odd>
    __device__ static void RunAt(const index_t* p_sorted_token_ids,
                               const index_t* p_sorted_expert_ids,
                               const index_t* p_max_token_id,
                               const ADataType* p_a_grid,
                               const BDataType* p_b_grid,
                               DsGridPointer& p_ds_grid,
                               CDataType* p_c_grid,
                               const AScaleType* p_a_scale_grid,
                               const BScaleType* p_b_scale_grid,
                               void* p_shared,
                               const Problem& problem,
                               AElementwiseOperation a_element_op,
                               BElementwiseOperation b_element_op,
                               CElementwiseOperation c_element_op,
                               index_t logical_tile_n,
                               index_t logical_tile_m)
    {
        V1194_RUNAT_MARK(8u);  // RunAt entry
        V1198_SITE_SIMPLE(v1198d::kRunAtEntry, 0ull,
                          (unsigned long long)problem.NumTokens,
                          (unsigned long long)logical_tile_m);
#ifdef V1196_DEBUG_GUARD_TRACE
        {
            const unsigned long long probe_active = __ballot(1);
            V1196_GUARD_PROBE(v1196d::kRunAtEntry, probe_active, probe_active,
                              0, 0, 0, 0, 0, 0, problem.NumTokens,
                              logical_tile_n, logical_tile_m, 0u);
        }
#endif
#if defined(__gfx942__) || defined(__gfx950__)
        constexpr auto b_coherence_flag = NonTemporalLoadB
                                              ? AmdBufferCoherenceEnum::WAVE_NT1
                                              : AmdBufferCoherenceEnum::DefaultCoherence;
#else
        constexpr auto b_coherence_flag = AmdBufferCoherenceEnum::DefaultCoherence;
#endif
        ignore              = b_element_op;
        index_t BN0Shuffled = CalculateBN0Shuffled(problem.N * (IsInputGemm && IsSplitK ? 2 : 1));
        index_t BK0Shuffled = CalculateBK0Shuffled(problem.K);
        const auto a_grid_desc_ak0_m_ak1 = MakeAGridDescriptor_AK0_M_AK1(
            IsInputGemm ? problem.NumTokens : problem.NumTokens * problem.TopK,
            problem.MPadded,
            problem.K,
            problem.KPadded,
            problem.StrideA,
            problem.AK0);
        const auto b_grid_desc_bpreshuffled =
            MakeBGridDescriptor_Preshuffled(BN0Shuffled, BK0Shuffled);
        const auto c_grid_desc_m_n = MakeCGridDescriptor_M_N<CLayout>(
            IsInputGemm ? problem.NumTokens * problem.TopK : problem.NumTokens,
            problem.MPadded,
            problem.N * (IsInputGemm && IsSplitK ? 2 : 1),
            problem.NPadded * (IsInputGemm && IsSplitK ? 2 : 1),
            problem.StrideC);

        const auto a_scale_grid_desc_am_ak = make_naive_tensor_descriptor(
            make_tuple(math::integer_divide_ceil(IsInputGemm ? problem.NumTokens
                                                             : problem.NumTokens * problem.TopK,
                                                 ScaleBlockM),
                       math::integer_divide_ceil(problem.K, ScaleBlockK)),
            make_tuple(math::integer_divide_ceil(problem.K, ScaleBlockK), 1));
        const auto b_scale_grid_desc_bn_ak = make_naive_tensor_descriptor(
            make_tuple(math::integer_divide_ceil(problem.N * (IsInputGemm && IsSplitK ? 2 : 1),
                                                 ScaleBlockN),
                       math::integer_divide_ceil(problem.K, ScaleBlockK)),
            make_tuple(math::integer_divide_ceil(problem.K, ScaleBlockK), 1));

        const auto c_grid_desc_mblock_mperblock_nblock_nperblock =
            MakeCGridDescriptor_MBlock_MPerBlock_NBlock_NPerBlock(
                c_grid_desc_m_n, problem.MBlock, problem.NBlock);
        const index_t max_token_id = __builtin_amdgcn_readfirstlane(p_max_token_id[0]);
        // static_assert(NSwizzle == false, "to do fix: need another pr in sorting merged");
        const index_t expert_block_id = NSwizzle ? logical_tile_n / problem.NBlock : logical_tile_m;
        const bool v1196_expert_fail = expert_block_id * MPerBlock >= max_token_id;
#ifdef V1196_DEBUG_GUARD_TRACE
        {
            const unsigned long long probe_active = __ballot(1);
            const unsigned long long probe_pass = __ballot(!v1196_expert_fail);
            const unsigned probe_flags = v1196_expert_fail ? v1196d::kFlagExpertFail : 0u;
            V1196_GUARD_PROBE(v1196d::kExpertPre, probe_active, probe_pass,
                              max_token_id, expert_block_id, 0, 0, 0, 0,
                              problem.NumTokens, logical_tile_n, logical_tile_m,
                              probe_flags);
        }
#endif
        if(v1196_expert_fail) {
            V1198_SITE_SIMPLE(v1198d::kExpertReturn, 0ull,
                              (unsigned long long)max_token_id,
                              (unsigned long long)expert_block_id);
#ifdef V1196_DEBUG_GUARD_TRACE
            const unsigned long long probe_active = __ballot(1);
            V1196_GUARD_PROBE(v1196d::kExpertReturn, probe_active, 0ull,
                              max_token_id, expert_block_id, 0, 0, 0, 0,
                              problem.NumTokens, logical_tile_n, logical_tile_m,
                              v1196d::kFlagExpertFail |
                                  v1196d::kFlagCurrentDivergedReturn);
#endif
            return;
        }
#ifdef V1196_DEBUG_GUARD_TRACE
        {
            const unsigned long long probe_active = __ballot(1);
            V1196_GUARD_PROBE(v1196d::kExpertPass, probe_active, probe_active,
                              max_token_id, expert_block_id, 0, 0, 0, 0,
                              problem.NumTokens, logical_tile_n, logical_tile_m, 0u);
        }
#endif
        const index_t expert_id =
            __builtin_amdgcn_readfirstlane(p_sorted_expert_ids[expert_block_id]);
        const auto block_mn = [&]() -> std::pair<int, int> {
            if constexpr(NSwizzle)
            {
                const index_t ecnt_prefix  = p_max_token_id[1 + expert_id];
                const index_t prefix_block = ecnt_prefix * problem.NBlock;
                const index_t ecnt         = p_max_token_id[2 + expert_id] - ecnt_prefix;
                const index_t expert_swizzle =
                    ecnt > 0 ? ecnt : 1; // p_max_token_id[expert_id + 1]; // 2
                const index_t bid_new = logical_tile_n - prefix_block;
                const index_t nid     = __builtin_amdgcn_readfirstlane(
                    bid_new % 8 + bid_new / (8 * expert_swizzle) * 8);
                const index_t mid =
                    __builtin_amdgcn_readfirstlane(ecnt_prefix + bid_new / 8 % expert_swizzle);
                return {nid, mid};
            }
            else
            {
                return {logical_tile_n, logical_tile_m};
            }
        }();
        const index_t block_n_id = block_mn.first;
        const index_t block_m_id = block_mn.second;
        const index_t token0 =
            __builtin_amdgcn_readfirstlane(p_sorted_token_ids[block_m_id * MPerBlock] & 0xffffff);

        // constexpr auto M0 = ABlockTransferThreadClusterLengths_AK0_M_AK1{}.At(I1);
        constexpr auto AMThreads  = ABlockTransferThreadClusterLengths_AK0_M_AK1{}.At(I1);
        constexpr auto AK0Threads = ABlockTransferThreadClusterLengths_AK0_M_AK1{}.At(I0);
        constexpr auto AK1Threads = ABlockTransferThreadClusterLengths_AK0_M_AK1{}.At(I2);
        constexpr auto AKThreads  = AK0Threads * AK1Threads;
        constexpr auto AMRepeats  = MPerBlock / AMThreads;
        const index_t token_pos   = block_m_id * MPerBlock + threadIdx.x / AKThreads * AMRepeats;
        const bool v1196_token_pos_fail = token_pos >= max_token_id;
        const bool v1196_token0_fail = token0 >= problem.NumTokens;
#ifdef V1196_DEBUG_GUARD_TRACE
        {
            const unsigned long long probe_active = __ballot(1);
            const unsigned long long token_pos_fail_mask = __ballot(v1196_token_pos_fail);
            const unsigned long long token0_fail_mask = __ballot(v1196_token0_fail);
            const unsigned long long probe_pass = __ballot(
                !(v1196_token_pos_fail || v1196_token0_fail));
            unsigned probe_flags = 0u;
            if(token_pos_fail_mask != 0ull) probe_flags |= v1196d::kFlagTokenPosFailAny;
            if(token0_fail_mask != 0ull) probe_flags |= v1196d::kFlagToken0Fail;
            if(token_pos_fail_mask != 0ull && token_pos_fail_mask != probe_active)
                probe_flags |= v1196d::kFlagPartialWaveTokenFail;
            V1196_GUARD_PROBE(v1196d::kTokenPre, probe_active, probe_pass,
                              max_token_id, expert_block_id, block_m_id, token0,
                              0, token_pos, problem.NumTokens,
                              logical_tile_n, logical_tile_m, probe_flags);
        }
#endif
        if(v1196_token_pos_fail || v1196_token0_fail) {
            V1198_SITE_SIMPLE(v1198d::kTokenReturn, 0ull,
                              (unsigned long long)token_pos,
                              (unsigned long long)max_token_id);
#ifdef V1196_DEBUG_GUARD_TRACE
            const unsigned long long probe_active = __ballot(1);
            unsigned probe_flags = v1196d::kFlagCurrentDivergedReturn;
            if(v1196_token_pos_fail) probe_flags |= v1196d::kFlagTokenPosFailAny;
            if(v1196_token0_fail) probe_flags |= v1196d::kFlagToken0Fail;
            V1196_GUARD_PROBE(v1196d::kTokenReturn, probe_active, 0ull,
                              max_token_id, expert_block_id, block_m_id, token0,
                              0, token_pos, problem.NumTokens,
                              logical_tile_n, logical_tile_m, probe_flags);
#endif
            return;
        }
#ifdef V1196_DEBUG_GUARD_TRACE
        {
            const unsigned long long probe_active = __ballot(1);
            V1196_GUARD_PROBE(v1196d::kTokenPass, probe_active, probe_active,
                              max_token_id, expert_block_id, block_m_id, token0,
                              0, token_pos, problem.NumTokens,
                              logical_tile_n, logical_tile_m, 0u);
        }
#endif
        StaticallyIndexedArray<IndexType, AMRepeats> gather_offsets;
        static_for<0, AMRepeats, 1>{}([&](auto m0) {
            const index_t fused_token = p_sorted_token_ids[token_pos + m0];
            index_t token_offset      = fused_token & 0xffffff;
            if constexpr(!IsInputGemm)
            {
                token_offset = token_offset * problem.TopK + (fused_token >> 24);
            }
            gather_offsets(m0) = static_cast<IndexType>(token_offset) * problem.K;
        });
        const index_t expert_stride =
            __builtin_amdgcn_readfirstlane(problem.N * problem.K * (IsInputGemm ? 2 : 1));
        const index_t expert_scale_stride = __builtin_amdgcn_readfirstlane(
            math::integer_divide_ceil(problem.N, ScaleBlockN) * (IsInputGemm ? 2 : 1) *
            math::integer_divide_ceil(problem.K, ScaleBlockK));

        // N0, K0, Blocksize*KPack
        const index_t n_block_data_idx_on_grid =
            __builtin_amdgcn_readfirstlane(block_n_id * NXdlPerWave);

        const auto a_grid_buf = make_dynamic_buffer<AddressSpaceEnum::Global>(
            p_a_grid, a_grid_desc_ak0_m_ak1.GetElementSpaceSize());
        const auto b_grid_buf = make_dynamic_buffer<AddressSpaceEnum::Global, b_coherence_flag>(
            p_b_grid + expert_id * static_cast<long_index_t>(expert_stride) / BPackedSize,
            b_grid_desc_bpreshuffled.GetElementSpaceSize());

        const auto a_scale_grid_buf = make_dynamic_buffer<AddressSpaceEnum::Global>(
            p_a_scale_grid, a_scale_grid_desc_am_ak.GetElementSpaceSize());
        const auto b_scale_grid_buf =
            make_dynamic_buffer<AddressSpaceEnum::Global, b_coherence_flag>(
                p_b_scale_grid + expert_id * expert_scale_stride,
                b_scale_grid_desc_bn_ak.GetElementSpaceSize());

        // A matrix in LDS memory, dst of blockwise copy
        constexpr auto a_block_desc_ak0_m_ak1 =
            GetABlockDescriptor_AK0PerBlock_MPerBlock_AK1(get_device_arch());

        // B matrix in LDS memory, dst of blockwise copy
        // dummy
        constexpr auto b_block_desc_bk0_n_bk1 = GetBBlockDescriptor_BK0PerBlock_NPerBlock_BK1();
        // A matrix blockwise copy
        auto a_blockwise_copy = ThreadGroupTensorSliceTransfer_v4r1_gather<
            ThisThreadBlock,
            AElementwiseOperation,
            ck::tensor_operation::element_wise::PassThrough,
            InMemoryDataOperationEnum::Set,
            Sequence<AK0Number, MPerBlock, AK1Number>,
            ABlockTransferThreadClusterLengths_AK0_M_AK1,
            ABlockTransferThreadClusterArrangeOrder,
            ADataType,
            LDSTypeA,
            decltype(a_grid_desc_ak0_m_ak1),
            decltype(a_block_desc_ak0_m_ak1),
            ABlockTransferSrcAccessOrder,
            Sequence<0, 1, 2>,
            ABlockTransferSrcVectorDim,
            2,
            ABlockTransferSrcScalarPerVector,
            ABlockTransferDstScalarPerVector_AK1,
            1,
            1,
            AThreadTransferSrcResetCoordinateAfterRun,
            true,
            IndexType,
            1,
            BlockwiseGemmPipe::GlobalBufferNum>(a_grid_desc_ak0_m_ak1,
                                                make_multi_index(0, 0, 0),
                                                a_element_op,
                                                a_block_desc_ak0_m_ak1,
                                                make_multi_index(0, 0, 0),
                                                ck::tensor_operation::element_wise::PassThrough{},
                                                gather_offsets);

        // Thread-wise copy
        // K0 -> N0/NWave -> NWave -> KLane -> NLane -> KPack
        auto b_block_buf = make_static_buffer<AddressSpaceEnum::Vgpr, BDataType>(
            b_block_desc_bk0_n_bk1.GetElementSpaceSize());

        auto b_blockwise_copy = ThreadwiseTensorSliceTransfer_v2<
            BDataType,
            BDataType,
            decltype(b_grid_desc_bpreshuffled),
            decltype(b_block_desc_bk0_n_bk1),
            Sequence<Number<NXdlPerWave>{}, I1, Number<KRepeat>{}, Number<BK1Value>{}>,
            Sequence<1, 2, 0, 3>,
            3,
            BBlockTransferSrcScalarPerVector,
            BThreadTransferSrcResetCoordinateAfterRun,
            true>(b_grid_desc_bpreshuffled,
                  make_multi_index(n_block_data_idx_on_grid,
                                   get_warp_local_1d_id() % NWave,
                                   0,
                                   KPack / KGroup * (get_thread_local_1d_id() % WarpSize)));

        // LDS allocation for A and B: be careful of alignment
        // Cast after lds
        auto a_block_buf = make_dynamic_buffer<AddressSpaceEnum::Lds>(
            static_cast<LDSTypeA*>(p_shared), a_block_desc_ak0_m_ak1.GetElementSpaceSize());

        constexpr auto a_block_slice_copy_step = make_multi_index(KPerBlock / AK1Number, 0, 0);
        constexpr auto b_block_slice_copy_step = make_multi_index(0, 0, KRepeat, 0);

        // Blockwise GEMM pipeline
        static_assert(std::is_default_constructible_v<BlockwiseGemmPipe>);
        auto blockwise_gemm_pipeline = BlockwiseGemmPipe{};
        auto c_thread_buf            = blockwise_gemm_pipeline.GetCThreadBuffer();
        decltype(c_thread_buf) c_thread_buf_up;

        const index_t num_k_block_main_loop = __builtin_amdgcn_readfirstlane(
            problem.KBatch == 1
                ? (a_grid_desc_ak0_m_ak1.GetLength(I0) * a_grid_desc_ak0_m_ak1.GetLength(I2)) /
                      KPerBlock
                : problem.KBatch);
        constexpr index_t ScaleSliceSizeM = MXdlPerWave;
        constexpr index_t ScaleSliceSizeN = math::integer_divide_ceil(NPerBlock, ScaleBlockN);
        constexpr index_t ScaleSliceSizeK = math::integer_divide_ceil(KPerBlock, ScaleBlockK);

        // ScaleSliceSizeK is last dimension in A/B scale for vector memory access
        // ScaleSliceSizeK is first dimension in C scale for packed math
        constexpr auto a_scale_thread_desc = make_naive_tensor_descriptor_packed(
            make_tuple(Number<ScaleSliceSizeM>{}, Number<ScaleSliceSizeK>{}));

        constexpr index_t MWaves   = MPerBlock / (MXdlPerWave * MPerXdl);
        constexpr index_t NWaves   = NPerBlock / (NXdlPerWave * NPerXdl);
        constexpr index_t WaveSize = BlockSize / (MWaves * NWaves);
        auto a_thread_offset       = get_thread_local_1d_id() % MPerXdl +
                               (get_thread_local_1d_id() / WaveSize) / NWaves * MPerXdl;

        constexpr auto b_scale_thread_desc = make_naive_tensor_descriptor_packed(
            make_tuple(Number<ScaleSliceSizeN>{}, Number<ScaleSliceSizeK>{}));

        constexpr auto c_scale_thread_desc = make_naive_tensor_descriptor_packed(make_tuple(
            Number<ScaleSliceSizeK>{}, Number<ScaleSliceSizeM>{}, Number<ScaleSliceSizeN>{}));

        // get each thread's offset in the scale tensor
        // A scale
        const index_t token_scale_pos = block_m_id * MPerBlock / ScaleBlockM;
        const bool v1196_scale_pos_fail = token_scale_pos >= max_token_id;
        const bool v1196_scale_token0_fail = token0 >= problem.NumTokens;
#ifdef V1196_DEBUG_GUARD_TRACE
        {
            const unsigned long long probe_active = __ballot(1);
            const unsigned long long scale_pos_fail_mask = __ballot(v1196_scale_pos_fail);
            const unsigned long long token0_fail_mask = __ballot(v1196_scale_token0_fail);
            const unsigned long long probe_pass = __ballot(
                !(v1196_scale_pos_fail || v1196_scale_token0_fail));
            unsigned probe_flags = 0u;
            if(scale_pos_fail_mask != 0ull) probe_flags |= v1196d::kFlagScalePosFailAny;
            if(token0_fail_mask != 0ull) probe_flags |= v1196d::kFlagToken0Fail;
            V1196_GUARD_PROBE(v1196d::kScalePre, probe_active, probe_pass,
                              max_token_id, expert_block_id, block_m_id, token0,
                              token_scale_pos, token_pos, problem.NumTokens,
                              logical_tile_n, logical_tile_m, probe_flags);
        }
#endif
        if(v1196_scale_pos_fail || v1196_scale_token0_fail) {
            V1198_SITE_SIMPLE(v1198d::kScaleReturn, 0ull,
                              (unsigned long long)token_scale_pos,
                              (unsigned long long)max_token_id);
#ifdef V1196_DEBUG_GUARD_TRACE
            const unsigned long long probe_active = __ballot(1);
            unsigned probe_flags = v1196d::kFlagCurrentDivergedReturn;
            if(v1196_scale_pos_fail) probe_flags |= v1196d::kFlagScalePosFailAny;
            if(v1196_scale_token0_fail) probe_flags |= v1196d::kFlagToken0Fail;
            V1196_GUARD_PROBE(v1196d::kScaleReturn, probe_active, 0ull,
                              max_token_id, expert_block_id, block_m_id, token0,
                              token_scale_pos, token_pos, problem.NumTokens,
                              logical_tile_n, logical_tile_m, probe_flags);
#endif
            return;
        }
#ifdef V1196_DEBUG_GUARD_TRACE
        {
            const unsigned long long probe_active = __ballot(1);
            V1196_GUARD_PROBE(v1196d::kScalePass, probe_active, probe_active,
                              max_token_id, expert_block_id, block_m_id, token0,
                              token_scale_pos, token_pos, problem.NumTokens,
                              logical_tile_n, logical_tile_m, 0u);
        }
#endif
        V1194_RUNAT_MARK(9u);  // both early-return guards passed
        V1198_SITE_SIMPLE(v1198d::kScalePass, 0ull,
                          (unsigned long long)token_scale_pos,
                          (unsigned long long)token_pos);
        StaticallyIndexedArray<index_t, MXdlPerWave> scale_gather_offsets;
        static_for<0, MXdlPerWave, 1>{}([&](auto m0) {
            const index_t fused_token =
                p_sorted_token_ids[token_scale_pos + m0 * MPerXdl * MWaves + a_thread_offset];
            index_t token_offset = fused_token & 0xffffff;
            if constexpr(!IsInputGemm)
            {
                token_offset = token_offset * problem.TopK + (fused_token >> 24);
            }
            scale_gather_offsets(m0) =
                token_offset * math::integer_divide_ceil(problem.K, ScaleBlockK);
        });

        auto a_scale_thread_copy =
            ThreadwiseTensorSliceTransfer_v2_gather<AScaleType,
                                                    AScaleType,
                                                    decltype(a_scale_grid_desc_am_ak),
                                                    decltype(a_scale_thread_desc),
                                                    Sequence<1, ScaleSliceSizeK>,
                                                    Sequence<0, 1>,
                                                    1,
                                                    ScaleSliceSizeK,
                                                    1,
                                                    false,
                                                    MXdlPerWave>(
                a_scale_grid_desc_am_ak, make_multi_index(0, 0), scale_gather_offsets);

