        if(token_pos >= max_token_id || token0 >= problem.NumTokens)
            return;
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

        if(token_scale_pos >= max_token_id || token0 >= problem.NumTokens)
            return;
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
    }

