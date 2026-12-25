        auto b_scale_thread_copy =
            ThreadwiseTensorSliceTransfer_v2<BScaleType,
                                             BScaleType,
                                             decltype(b_scale_grid_desc_bn_ak),
                                             decltype(b_scale_thread_desc),
                                             Sequence<ScaleSliceSizeN, ScaleSliceSizeK>,
                                             Sequence<0, 1>,
                                             1,
                                             ScaleSliceSizeK,
                                             1,
                                             false>(
                b_scale_grid_desc_bn_ak, make_multi_index(block_n_id * NPerBlock / ScaleBlockN, 0));

        // constexpr auto a_scale_thread_slice_copy_step = make_multi_index(0, 1);
        constexpr auto a_scale_thread_slice_copy_step =
            make_tuple(make_multi_index(0, 0), make_multi_index(0, ScaleSliceSizeK));
        constexpr auto b_scale_thread_slice_copy_step = make_multi_index(0, ScaleSliceSizeK);

        V1194_RUNAT_MARK(10u);  // descriptors and pipeline state ready
        constexpr auto NumKBlockPerScale = math::integer_divide_ceil(ScaleBlockK, KPerBlock);
        if constexpr(IsInputGemm && !IsSplitK)
        {
            const BDataType* p_b_grid_up = p_b_grid + expert_stride / 2 / BPackedSize;
            const auto b_grid_buf_up =
                make_dynamic_buffer<AddressSpaceEnum::Global, b_coherence_flag>(
                    p_b_grid_up +
                        expert_id * static_cast<long_index_t>(expert_stride) / BPackedSize,
                    b_grid_desc_bpreshuffled.GetElementSpaceSize());
            auto b_blockwise_copy_up = ThreadwiseTensorSliceTransfer_v2<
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
            const BScaleType* p_b_scale_grid_up =
                p_b_scale_grid + expert_scale_stride / 2 / BPackedSize;
            const auto b_scale_grid_buf_up =
                make_dynamic_buffer<AddressSpaceEnum::Global, b_coherence_flag>(
                    p_b_scale_grid_up + expert_id * expert_scale_stride,
                    b_scale_grid_desc_bn_ak.GetElementSpaceSize());
            auto b_scale_thread_copy_up =
                ThreadwiseTensorSliceTransfer_v2<BScaleType,
                                                 BScaleType,
                                                 decltype(b_scale_grid_desc_bn_ak),
                                                 decltype(b_scale_thread_desc),
                                                 Sequence<ScaleSliceSizeN, ScaleSliceSizeK>,
                                                 Sequence<0, 1>,
                                                 1,
                                                 ScaleSliceSizeK,
                                                 1,
                                                 false>(
                    b_scale_grid_desc_bn_ak,
                    make_multi_index(block_n_id * NPerBlock / ScaleBlockN, 0));

            V1194_RUNAT_MARK(11u);  // immediately before BlockwiseGemmPipe::Run
            blockwise_gemm_pipeline.template Run<HasMainKBlockLoop, NumKBlockPerScale, TailNum>(
                a_grid_desc_ak0_m_ak1,
                a_block_desc_ak0_m_ak1,
                a_blockwise_copy,
                a_grid_buf,
                a_block_buf,
                a_block_slice_copy_step,

                b_grid_desc_bpreshuffled,
                b_block_desc_bk0_n_bk1,
                b_blockwise_copy,
                b_blockwise_copy_up,
                b_grid_buf,
                b_grid_buf_up,
                b_block_buf,
                b_block_slice_copy_step,

                c_scale_thread_desc,
                c_thread_buf,
                c_thread_buf_up,

                a_scale_grid_desc_am_ak,
                a_scale_thread_desc,
                a_scale_thread_copy,
                a_scale_grid_buf,
                a_scale_thread_slice_copy_step,

                b_scale_grid_desc_bn_ak,
                b_scale_thread_desc,
                b_scale_thread_copy,
                b_scale_thread_copy_up,
                b_scale_grid_buf,
                b_scale_grid_buf_up,
                b_scale_thread_slice_copy_step,

                num_k_block_main_loop);
        }
        else
        {
            V1194_RUNAT_MARK(11u);  // immediately before BlockwiseGemmPipe::Run
            blockwise_gemm_pipeline.template Run<HasMainKBlockLoop, NumKBlockPerScale, TailNum>(
                a_grid_desc_ak0_m_ak1,
                a_block_desc_ak0_m_ak1,
                a_blockwise_copy,
                a_grid_buf,
                a_block_buf,
                a_block_slice_copy_step,

                b_grid_desc_bpreshuffled,
                b_block_desc_bk0_n_bk1,
                b_blockwise_copy,
                b_grid_buf,
                b_block_buf,
                b_block_slice_copy_step,

                c_scale_thread_desc,
                c_thread_buf,

                a_scale_grid_desc_am_ak,
                a_scale_thread_desc,
                a_scale_thread_copy,
                a_scale_grid_buf,
                a_scale_thread_slice_copy_step,

                b_scale_grid_desc_bn_ak,
                b_scale_thread_desc,
                b_scale_thread_copy,
                b_scale_grid_buf,
                b_scale_thread_slice_copy_step,

                num_k_block_main_loop);
        }

        V1194_RUNAT_MARK(12u);  // BlockwiseGemmPipe::Run returned
        // shuffle C and write out
        // TODO: hacky, fix it!
        // c_block_desc_m0_n0_m1_n1_m2_n2_n3_n4_tmp is only used to get lengths
        constexpr auto c_block_desc_m0_n0_m1_n1_m2_n2_n3_n4_tmp =
            BlockwiseGemmPipe::GetCBlockDescriptor_M0_N0_M1_N1_M2_N2_N3_N4();

        constexpr auto M0 = c_block_desc_m0_n0_m1_n1_m2_n2_n3_n4_tmp.GetLength(I0);
        constexpr auto N0 = c_block_desc_m0_n0_m1_n1_m2_n2_n3_n4_tmp.GetLength(I1);
        constexpr auto M1 = c_block_desc_m0_n0_m1_n1_m2_n2_n3_n4_tmp.GetLength(I2);
        constexpr auto N1 = c_block_desc_m0_n0_m1_n1_m2_n2_n3_n4_tmp.GetLength(I3);
        constexpr auto M2 = c_block_desc_m0_n0_m1_n1_m2_n2_n3_n4_tmp.GetLength(I4);
        constexpr auto N2 = c_block_desc_m0_n0_m1_n1_m2_n2_n3_n4_tmp.GetLength(I5);
        constexpr auto N3 = c_block_desc_m0_n0_m1_n1_m2_n2_n3_n4_tmp.GetLength(I6);
        constexpr auto N4 = c_block_desc_m0_n0_m1_n1_m2_n2_n3_n4_tmp.GetLength(I7);

        static_assert(N0 * N1 * N2 * N3 * N4 == NPerBlock);
        static_assert(M0 * M1 * M2 == MPerBlock);
        static_assert(N4 == 4 || N4 == 8);
        const index_t m1 = get_warp_local_1d_id() / NWave;
        const index_t m2 = threadIdx.x % get_warp_size() % M2;

        float topk_weight;
        static_for<0, MXdlPerWave, 1>{}([&](auto m0) { // MXDLPerWave
            static_for<0, NXdlPerWave, 1>{}([&](auto n0) {
                if constexpr(MulRoutedWeight)
                {
                    const index_t m_pos = block_m_id * MPerBlock + m0 * M1 * M2 + m1 * M2 + m2;
                    topk_weight         = p_ds_grid[I0][m_pos];
                }
                static_for<0, N2, 1>{}([&](auto n2) {     // num_groups_per_blk
                    static_for<0, N4, 1>{}([&](auto n4) { // inst_group_size
                        constexpr index_t c_offset =
                            BlockwiseGemmPipe::GetCThreadDesc().CalculateOffset(
                                make_tuple(m0, n0, n2 * N4 + n4));
                        constexpr auto cidx = Number<c_offset>{};
                        if constexpr(IsInputGemm && !IsSplitK) // gu fusion, elementwise
                        {
                            if constexpr(ActivationOperation == Activation::silu_and_mul)
                            {
                                float gate = c_thread_buf[cidx];
                                float up   = c_thread_buf_up[cidx];
                                if constexpr(MulRoutedWeight)
                                {
                                    gate = gate * topk_weight;
                                    up   = up * topk_weight;
                                }
                                if constexpr(is_same_v<remove_cvref_t<BDataType>, pk_i4_t>)
                                {
                                    gate *= 16;
                                    up *= 16;
                                }
                                tensor_operation::element_wise::Silu{}(gate, gate);
                                c_thread_buf(cidx) = gate * up;
                            }
                            else if(ActivationOperation == Activation::gelu_and_mul)
                            {
                                float gate = c_thread_buf[cidx];
                                float up   = c_thread_buf_up[cidx];
                                if constexpr(MulRoutedWeight)
                                {
                                    gate = gate * topk_weight;
                                    up   = up * topk_weight;
                                }
                                if constexpr(is_same_v<remove_cvref_t<BDataType>, pk_i4_t>)
                                {
                                    gate *= 16;
                                    up *= 16;
                                }
                                tensor_operation::element_wise::Gelu{}(gate, gate);
                                c_thread_buf(cidx) = gate * up;
                            }
                        }
                        else
                        {
                            if constexpr(MulRoutedWeight)
                            {
                                c_thread_buf(cidx) = c_thread_buf[cidx] * topk_weight;
                            }
                        }
                    });
                });
            });
        });

        auto problemN               = problem.N * (IsInputGemm && IsSplitK ? 2 : 1);
        auto problemNPadded         = problem.NPadded * (IsInputGemm && IsSplitK ? 2 : 1);
        const auto ds_grid_desc_m_n = MakeDsGridDescriptor_M_N(
            problem.M, problem.MPadded, problemN, problemNPadded, problem.StrideDs);
        const auto ds_grid_desc_mblock_mperblock_nblock_nperblock =
            MakeDsGridDescriptor_MBlock_MPerBlock_NBlock_NPerBlock(
                ds_grid_desc_m_n, problem.MBlock, problem.NBlock);
        V1194_RUNAT_MARK(13u);  // immediately before RunMoeEpilogue
        Base::template RunMoeEpilogue<CGlobalMemoryDataOperation, true, IsInputGemm, IndexType>(
            blockwise_gemm_pipeline,
            c_grid_desc_mblock_mperblock_nblock_nperblock,
            ds_grid_desc_mblock_mperblock_nblock_nperblock,
            c_thread_buf,
            block_m_id,
            block_n_id,
            p_shared,
            p_sorted_token_ids,
            p_c_grid,
            p_ds_grid,
            c_element_op,
            problem.TopK,
            problemN);
        V1194_RUNAT_MARK(14u);  // RunMoeEpilogue returned
        V1198_SITE_SIMPLE(v1198d::kRunAtExit, 0ull,
                          (unsigned long long)problem.NumTokens,
                          (unsigned long long)logical_tile_m);
    }

    template <bool HasMainKBlockLoop,
              InMemoryDataOperationEnum CGlobalMemoryDataOperation,
              TailNumber TailNum = TailNumber::Odd>
    __device__ static void Run_2Lds(const index_t* p_sorted_token_ids,
                                    const index_t* p_sorted_expert_ids,
                                    const index_t* p_max_token_id,
                                    const ADataType* p_a_grid,
                                    const BDataType* p_b_grid,
                                    DsGridPointer& p_ds_grid,
                                    CDataType* p_c_grid,
                                    const AScaleType* p_a_scale_grid,
                                    const BScaleType* p_b_scale_grid,
                                    void* p_shared,
                                    void* p_shared1,
                                    const Problem& problem,
                                    AElementwiseOperation a_element_op,
                                    BElementwiseOperation b_element_op,
                                    CElementwiseOperation c_element_op)
    {
#if defined(__gfx942__) || defined(__gfx950__)
        constexpr auto b_coherence_flag = NonTemporalLoadB
                                              ? AmdBufferCoherenceEnum::WAVE_NT1
                                              : AmdBufferCoherenceEnum::DefaultCoherence;
#else
        constexpr auto b_coherence_flag = AmdBufferCoherenceEnum::DefaultCoherence;
#endif
        ignore                           = b_element_op;
        index_t BN0Shuffled              = CalculateBN0Shuffled(problem.N);
        index_t BK0Shuffled              = CalculateBK0Shuffled(problem.K);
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
            make_tuple(math::integer_divide_ceil(problem.N, ScaleBlockN),
                       math::integer_divide_ceil(problem.K, ScaleBlockK)),
            make_tuple(math::integer_divide_ceil(problem.K, ScaleBlockK), 1));
        const auto c_grid_desc_mblock_mperblock_nblock_nperblock =
            MakeCGridDescriptor_MBlock_MPerBlock_NBlock_NPerBlock(
                c_grid_desc_m_n, problem.MBlock, problem.NBlock);
        const index_t max_token_id    = __builtin_amdgcn_readfirstlane(p_max_token_id[0]);
        const index_t expert_block_id = NSwizzle ? blockIdx.x / problem.NBlock : blockIdx.y;
        if(expert_block_id * MPerBlock >= max_token_id)
            return;
        const index_t expert_id =
            __builtin_amdgcn_readfirstlane(p_sorted_expert_ids[expert_block_id]);
        const auto block_mn = [&]() -> std::pair<int, int> {
            if constexpr(NSwizzle)
            {
                const index_t ecnt_prefix    = p_max_token_id[1 + expert_id];
                const index_t prefix_block   = ecnt_prefix * problem.NBlock;
                const index_t ecnt           = p_max_token_id[2 + expert_id] - ecnt_prefix;
                const index_t expert_swizzle = ecnt > 0 ? ecnt : 1;
                const index_t bid_new        = blockIdx.x - prefix_block;
                const index_t nid            = __builtin_amdgcn_readfirstlane(
                    bid_new % 8 + bid_new / (8 * expert_swizzle) * 8);
                const index_t mid =
                    __builtin_amdgcn_readfirstlane(ecnt_prefix + bid_new / 8 % expert_swizzle);
                return {nid, mid};
            }
            else
            {
                return {blockIdx.x, blockIdx.y};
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

        if(token_pos >= max_token_id || expert_block_id * MPerBlock >= max_token_id ||
           token0 >= problem.NumTokens)
            return;
        StaticallyIndexedArray<IndexType, AMRepeats>
            gather_offsets; //= p_sorted_token_ids[token_pos];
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

