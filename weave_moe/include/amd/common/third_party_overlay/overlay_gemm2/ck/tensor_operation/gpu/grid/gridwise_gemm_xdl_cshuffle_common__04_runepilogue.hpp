    template <InMemoryDataOperationEnum CGlobalMemoryDataOperation,
              bool DoElementwiseBeforeCShuffle,
              bool TransposeC,
              typename BlockwiseGemmPipe,
              typename CGridDesc_MBlock_MPerBlock_NBlock_NPerBlock,
              typename CThreadBuffer,
              typename CDEElementwiseOperation>
    __device__ static void RunEpilogue(const BlockwiseGemmPipe& blockwise_gemm_pipeline,
                                       const CGridDesc_MBlock_MPerBlock_NBlock_NPerBlock&
                                           c_grid_desc_mblock_mperblock_nblock_nperblock,
                                       CThreadBuffer& c_thread_buf,
                                       index_t block_m_id,
                                       index_t block_n_id,
                                       void* p_shared,
                                       EDataType* p_c_grid,
                                       const CDEElementwiseOperation& cde_element_op)
    {
        static_assert(MXdlPerWave % CShuffleMXdlPerWavePerShuffle == 0 &&
                          NXdlPerWave % CShuffleNXdlPerWavePerShuffle == 0,
                      "wrong!");

        auto c_grid_buf = make_dynamic_buffer<AddressSpaceEnum::Global>(
            p_c_grid, c_grid_desc_mblock_mperblock_nblock_nperblock.GetElementSpaceSize());

        constexpr index_t MWave = MPerBlock / (MXdlPerWave * MPerXdl);
        constexpr index_t NWave = NPerBlock / (NXdlPerWave * NPerXdl);
        tensor_operation::element_wise::PassThrough pass_through{};
        const auto& vpgr_to_lds_element_op = [&] {
            if constexpr(DoElementwiseBeforeCShuffle)
            {
                return cde_element_op;
            }
            else
            {
                return pass_through;
            }
        };
        const auto& lds_to_global_element_op = [&] {
            if constexpr(!DoElementwiseBeforeCShuffle)
            {
                return cde_element_op;
            }
            else
            {
                return pass_through;
            }
        };

        constexpr auto c_shuffle_block_desc_mblock_mperblock_nblock_nperblock =
            GetCShuffleBlockDescriptor_MBlock_MPerBlock_NBlock_NPerBlock(get_device_arch());
        auto c_shuffle_block_buf = make_dynamic_buffer<AddressSpaceEnum::Lds>(
            static_cast<CShuffleDataType*>(p_shared),
            c_shuffle_block_desc_mblock_mperblock_nblock_nperblock.GetElementSpaceSize());

        constexpr auto c_thread_desc       = GetCThreadDescriptor<TransposeC, BlockwiseGemmPipe>();
        constexpr auto c_block_thread_desc = GetCBlockThreadDescriptor<
            TransposeC,
            BlockwiseGemmPipe,
            decltype(c_shuffle_block_desc_mblock_mperblock_nblock_nperblock)>();

        auto c_thread_copy_vgpr_to_lds = GetCThreadCopyVgprToLds<TransposeC>(
            blockwise_gemm_pipeline, c_thread_desc, c_block_thread_desc, vpgr_to_lds_element_op());

        // const auto c_thread_mtx_on_block =
        //     blockwise_gemm_pipeline.CalculateCThreadOriginDataIndex(I0, I0, I0, I0);

        // const index_t m_thread_data_on_block = c_thread_mtx_on_block[I0];
        // const index_t n_thread_data_on_block = c_thread_mtx_on_block[I1];

        // shuffle: blockwise copy C from LDS to global
        auto c_shuffle_block_copy_lds_to_global = ThreadGroupTensorSliceTransfer_v6r1<
            ThisThreadBlock, // ThreadGroup
            conditional_t<!DoElementwiseBeforeCShuffle,
                          CDEElementwiseOperation,
                          tensor_operation::element_wise::PassThrough>,
            CGlobalMemoryDataOperation, // DstInMemOp,
            Sequence<1,
                     CShuffleMXdlPerWavePerShuffle * MWave * MPerXdl,
                     1,
                     CShuffleNXdlPerWavePerShuffle * NWave * NPerXdl>, // BlockSliceLengths,
            CShuffleBlockTransferClusterLengths_MBlock_MPerBlock_NBlock_NPerBlock,
            Sequence<0, 1, 2, 3>, // typename ThreadClusterArrangeOrder,
            CShuffleDataType,     // typename SrcData,
            EDataType,            // typename DstData,
            decltype(c_shuffle_block_desc_mblock_mperblock_nblock_nperblock),
            decltype(c_grid_desc_mblock_mperblock_nblock_nperblock),
            Sequence<0, 1, 2, 3>,                           // typename DimAccessOrder,
            3,                                              // index_t VectorDim,
            CShuffleBlockTransferScalarPerVector_NPerBlock, // index_t ScalarPerVector,
            true,  // bool ThreadTransferSrcResetCoordinateAfterRun,
            false> // bool ThreadTransferDstResetCoordinateAfterRun>
            {c_shuffle_block_desc_mblock_mperblock_nblock_nperblock,
             make_multi_index(0, 0, 0, 0),
             c_grid_desc_mblock_mperblock_nblock_nperblock,
             make_multi_index(block_m_id, 0, block_n_id, 0),
             lds_to_global_element_op()};

        // space filling curve for threadwise C in VGPR
        constexpr auto sfc_c_vgpr =
            GetCThreadWiseSpaceFillingCurve<TransposeC, BlockwiseGemmPipe>();

        // space filling curve for shuffled blockwise C in global mem
        constexpr auto sfc_c_global =
            SpaceFillingCurve<Sequence<1, MPerBlock, 1, NPerBlock>,
                              Sequence<0, 2, 1, 3>,
                              Sequence<1,
                                       CShuffleMXdlPerWavePerShuffle * MWave * MPerXdl,
                                       1,
                                       CShuffleNXdlPerWavePerShuffle * NWave * NPerXdl>>{};

        constexpr index_t num_access = sfc_c_vgpr.GetNumOfAccess();

        static_assert(num_access == sfc_c_global.GetNumOfAccess(), "wrong!");

        static_for<0, num_access, 1>{}([&](auto access_id) {
            // make sure it's safe to write to LDS
            if constexpr(BlockSize == 256) { v1262_compute_barrier_4wave(); }
            else { block_sync_lds(); }

            // each thread write its data from VGPR to LDS
            c_thread_copy_vgpr_to_lds.Run(c_thread_desc,
                                          sfc_c_vgpr.GetIndexTupleOfNumber(access_id),
                                          c_thread_buf,
                                          c_block_thread_desc,
                                          c_shuffle_block_buf);

            // make sure it's safe to read from LDS
            if constexpr(BlockSize == 256) { v1262_compute_barrier_4wave(); }
            else { block_sync_lds(); }

            // each block copy its data from LDS to global
            c_shuffle_block_copy_lds_to_global.Run(
                c_shuffle_block_desc_mblock_mperblock_nblock_nperblock,
                c_shuffle_block_buf,
                c_grid_desc_mblock_mperblock_nblock_nperblock,
                c_grid_buf);

            if constexpr(access_id < num_access - 1)
            {
                constexpr auto c_global_step = sfc_c_global.GetForwardStep(access_id);

                // move on C
                c_shuffle_block_copy_lds_to_global.MoveDstSliceWindow(
                    c_grid_desc_mblock_mperblock_nblock_nperblock, c_global_step);
            }
        });
    }

    template <InMemoryDataOperationEnum CGlobalMemoryDataOperation,
              bool DoElementwiseBeforeCShuffle,
              bool TransposeC,
              bool IsLegacy,
              index_t NumDTensor_  = NumDTensor,
              typename DsDataType_ = DsDataType,
              typename BlockwiseGemmPipe,
              typename DsGridDescriptor_MBlock_MPerBlock_NBlock_NPerBlock,
              typename CGridDesc_MBlock_MPerBlock_NBlock_NPerBlock,
              typename CThreadBuffer,
              typename DsGridPointer,
              typename CDEElementwiseOperation>
    __device__ static void
    RunMultiDEpilogue(BlockwiseGemmPipe& blockwise_gemm_pipeline,
                      const DsGridDescriptor_MBlock_MPerBlock_NBlock_NPerBlock&
                          ds_grid_desc_mblock_mperblock_nblock_nperblock,
                      const CGridDesc_MBlock_MPerBlock_NBlock_NPerBlock&
                          c_grid_desc_mblock_mperblock_nblock_nperblock,
                      CThreadBuffer& c_thread_buf,
                      index_t block_m_id,
                      index_t block_n_id,
                      void* p_shared,
                      DsGridPointer& p_ds_grid,
                      EDataType* p_c_grid,
                      const CDEElementwiseOperation& cde_element_op)
    {
        static_assert(MXdlPerWave % CShuffleMXdlPerWavePerShuffle == 0 &&
                          NXdlPerWave % CShuffleNXdlPerWavePerShuffle == 0,
                      "wrong!");

        tensor_operation::element_wise::PassThrough pass_through{};
        const auto& vpgr_to_lds_element_op = [&] {
            if constexpr(DoElementwiseBeforeCShuffle)
            {
                return cde_element_op;
            }
            else
            {
                return pass_through;
            }
        };
        const auto& lds_to_global_element_op = [&] {
            if constexpr(!DoElementwiseBeforeCShuffle)
            {
                return cde_element_op;
            }
            else
            {
                return pass_through;
            }
        };

        auto c_grid_buf = make_dynamic_buffer<AddressSpaceEnum::Global>(
            p_c_grid, c_grid_desc_mblock_mperblock_nblock_nperblock.GetElementSpaceSize());

        constexpr index_t MWave = MPerBlock / (MXdlPerWave * MPerXdl);
        constexpr index_t NWave = NPerBlock / (NXdlPerWave * NPerXdl);
        constexpr auto c_shuffle_block_desc_mblock_mperblock_nblock_nperblock =
            GetCShuffleBlockDescriptor_MBlock_MPerBlock_NBlock_NPerBlock(get_device_arch());

        auto c_shuffle_block_buf = make_dynamic_buffer<AddressSpaceEnum::Lds>(
            static_cast<CShuffleDataType*>(p_shared),
            c_shuffle_block_desc_mblock_mperblock_nblock_nperblock.GetElementSpaceSize());

        constexpr auto c_thread_desc       = GetCThreadDescriptor<TransposeC, BlockwiseGemmPipe>();
        constexpr auto c_block_thread_desc = GetCBlockThreadDescriptor<
            TransposeC,
            BlockwiseGemmPipe,
            decltype(c_shuffle_block_desc_mblock_mperblock_nblock_nperblock)>();

        auto c_thread_copy_vgpr_to_lds = GetCThreadCopyVgprToLds<TransposeC>(
            blockwise_gemm_pipeline, c_thread_desc, c_block_thread_desc, vpgr_to_lds_element_op());

        // const auto c_thread_mtx_on_block =
        //     blockwise_gemm_pipeline.CalculateCThreadOriginDataIndex(I0, I0, I0, I0);

        // const index_t m_thread_data_on_block = c_thread_mtx_on_block[I0];
        // const index_t n_thread_data_on_block = c_thread_mtx_on_block[I1];

        const auto ds_grid_buf = generate_tuple(
            [&](auto i) {
                return make_dynamic_buffer<AddressSpaceEnum::Global>(
                    p_ds_grid[i],
                    ds_grid_desc_mblock_mperblock_nblock_nperblock[i].GetElementSpaceSize());
            },
            Number<NumDTensor_>{});

        // tuple of reference to C/Ds tensor descriptors
        const auto c_ds_desc_refs = concat_tuple_of_reference(
            tie(c_shuffle_block_desc_mblock_mperblock_nblock_nperblock),
            generate_tie([&](auto i) -> const auto& // return type should be reference
                         { return ds_grid_desc_mblock_mperblock_nblock_nperblock[i]; },
                         Number<NumDTensor_>{}));

        // tuple of reference to C/Ds tensor descriptors
        const auto c_ds_buf_refs = concat_tuple_of_reference(
            tie(c_shuffle_block_buf),
            generate_tie([&](auto i) -> const auto& // return type should be reference
                         { return ds_grid_buf[i]; },
                         Number<NumDTensor_>{}));

        // tuple of starting index of C/Ds blockwise copy
        const auto idx_c_ds_block_begin = container_concat(
            make_tuple(make_multi_index(0, 0, 0, 0)),
            generate_tuple([&](auto) { return make_multi_index(block_m_id, 0, block_n_id, 0); },
                           Number<NumDTensor_>{}));

        // shuffle: blockwise copy C from LDS to global
        auto cde_block_copy_lds_and_global = [&]() {
            if constexpr(IsLegacy)
            {
                return ThreadGroupTensorSliceTransfer_v7<
                    ThisThreadBlock,
                    decltype(container_concat(make_tuple(CShuffleDataType{}), DsDataType_{})),
                    Tuple<EDataType>,
                    decltype(c_ds_desc_refs),
                    decltype(tie(c_grid_desc_mblock_mperblock_nblock_nperblock)),
                    conditional_t<!DoElementwiseBeforeCShuffle,
                                  CDEElementwiseOperation,
                                  tensor_operation::element_wise::PassThrough>,
                    Sequence<static_cast<index_t>(CGlobalMemoryDataOperation)>, // FIXME: make
                                                                                // Sequence support
                                                                                // arbitray type
                    Sequence<1,
                             CShuffleMXdlPerWavePerShuffle * MWave * MPerXdl,
                             1,
                             CShuffleNXdlPerWavePerShuffle * NWave * NPerXdl>, // BlockSliceLengths,
                    CShuffleBlockTransferClusterLengths_MBlock_MPerBlock_NBlock_NPerBlock,
                    Sequence<0, 1, 2, 3>, // typename ThreadClusterArrangeOrder,
                    Sequence<0, 1, 2, 3>, // typename DimAccessOrder,
                    3,                    // index_t VectorDim,
                    CShuffleBlockTransferScalarPerVector_NPerBlock,
                    sequence_merge_t<Sequence<true>,
                                     uniform_sequence_gen_t<
                                         NumDTensor_,
                                         false>>, // ThreadTransferSrcResetCoordinateAfterRunFlags
                    Sequence<false>>              // ThreadTransferDstResetCoordinateAfterRunFlags
                    {c_ds_desc_refs,
                     idx_c_ds_block_begin,
                     tie(c_grid_desc_mblock_mperblock_nblock_nperblock),
                     make_tuple(make_multi_index(block_m_id, 0, block_n_id, 0)),
                     lds_to_global_element_op()};
            }
            else if constexpr(CDEShuffleBlockTransferScalarPerVectors::Size() == 1 &&
                              NumDTensor_ != 0)
            {
                return ThreadGroupTensorSliceTransfer_v7r2<
                    ThisThreadBlock,
                    decltype(container_concat(make_tuple(CShuffleDataType{}), DsDataType_{})),
                    Tuple<EDataType>,
                    decltype(c_ds_desc_refs),
                    decltype(tie(c_grid_desc_mblock_mperblock_nblock_nperblock)),
                    conditional_t<!DoElementwiseBeforeCShuffle,
                                  CDEElementwiseOperation,
                                  tensor_operation::element_wise::PassThrough>,
                    Sequence<static_cast<index_t>(CGlobalMemoryDataOperation)>, // FIXME: make
                                                                                // Sequence support
                                                                                // arbitray type
                    Sequence<1,
                             CShuffleMXdlPerWavePerShuffle * MWave * MPerXdl,
                             1,
                             CShuffleNXdlPerWavePerShuffle * NWave * NPerXdl>, // BlockSliceLengths,
                    CShuffleBlockTransferClusterLengths_MBlock_MPerBlock_NBlock_NPerBlock,
                    Sequence<0, 1, 2, 3>, // typename ThreadClusterArrangeOrder,
                    Sequence<0, 1, 2, 3>, // typename SrcDimAccessOrder,
                    Sequence<0, 1, 2, 3>, // typename DstDimAccessOrder,
                    3,                    // index_t SrcVectorDim,
                    3,                    // index_t DstVectorDim,
                    CShuffleBlockTransferScalarPerVector_NPerBlock,
                    CShuffleBlockTransferScalarPerVector_NPerBlock,
                    sequence_merge_t<Sequence<true>,
                                     uniform_sequence_gen_t<
                                         NumDTensor_,
                                         false>>, // ThreadTransferSrcResetCoordinateAfterRunFlags
                    Sequence<false>>              // ThreadTransferDstResetCoordinateAfterRunFlags
                    {c_ds_desc_refs,
                     idx_c_ds_block_begin,
                     tie(c_grid_desc_mblock_mperblock_nblock_nperblock),
                     make_tuple(make_multi_index(block_m_id, 0, block_n_id, 0)),
                     lds_to_global_element_op()};
            }
            else
            {
                return ThreadGroupTensorSliceTransfer_v7r3<
                    ThisThreadBlock,
                    decltype(container_concat(make_tuple(CShuffleDataType{}), DsDataType_{})),
                    Tuple<EDataType>,
                    decltype(c_ds_desc_refs),
                    decltype(tie(c_grid_desc_mblock_mperblock_nblock_nperblock)),
                    conditional_t<!DoElementwiseBeforeCShuffle,
                                  CDEElementwiseOperation,
                                  tensor_operation::element_wise::PassThrough>,
                    Sequence<static_cast<index_t>(CGlobalMemoryDataOperation)>, // FIXME: make
                                                                                // Sequence support
                                                                                // arbitray type
                    Sequence<1,
                             CShuffleMXdlPerWavePerShuffle * MWave * MPerXdl,
                             1,
                             CShuffleNXdlPerWavePerShuffle * NWave * NPerXdl>, // BlockSliceLengths,
                    CShuffleBlockTransferClusterLengths_MBlock_MPerBlock_NBlock_NPerBlock,
                    Sequence<0, 1, 2, 3>, // typename ThreadClusterArrangeOrder,
                    Sequence<0, 1, 2, 3>, // typename SrcDimAccessOrder,
                    Sequence<0, 1, 2, 3>, // typename DstDimAccessOrder,
                    3,                    // index_t SrcVectorDim,
                    3,                    // index_t DstVectorDim,
                    CDEShuffleBlockTransferScalarPerVectors,
                    CShuffleBlockTransferScalarPerVector_NPerBlock,
                    sequence_merge_t<Sequence<true>,
                                     uniform_sequence_gen_t<
                                         NumDTensor_,
                                         false>>, // ThreadTransferSrcResetCoordinateAfterRunFlags
                    Sequence<false>>              // ThreadTransferDstResetCoordinateAfterRunFlags
                    {c_ds_desc_refs,
                     idx_c_ds_block_begin,
                     tie(c_grid_desc_mblock_mperblock_nblock_nperblock),
                     make_tuple(make_multi_index(block_m_id, 0, block_n_id, 0)),
                     lds_to_global_element_op()};
            }
        }();

        // space filling curve for threadwise C in VGPR
        constexpr auto sfc_c_vgpr =
            GetCThreadWiseSpaceFillingCurve<TransposeC, BlockwiseGemmPipe>();
        // space filling curve for shuffled blockwise C in global mem
        constexpr auto sfc_c_global =
            SpaceFillingCurve<Sequence<1, MPerBlock, 1, NPerBlock>,
                              Sequence<0, 2, 1, 3>,
                              Sequence<1,
                                       CShuffleMXdlPerWavePerShuffle * MWave * MPerXdl,
                                       1,
                                       CShuffleNXdlPerWavePerShuffle * NWave * NPerXdl>>{};

        constexpr index_t num_access = sfc_c_vgpr.GetNumOfAccess();

        static_assert(num_access == sfc_c_global.GetNumOfAccess(), "wrong!");

        static_for<0, num_access, 1>{}([&](auto access_id) {
            // make sure it's safe to write to LDS
            if constexpr(BlockSize == 256) { v1262_compute_barrier_4wave(); }
            else { block_sync_lds(); }

            // each thread write its data from VGPR to LDS
            c_thread_copy_vgpr_to_lds.Run(c_thread_desc,
                                          sfc_c_vgpr.GetIndexTupleOfNumber(access_id),
                                          c_thread_buf,
                                          c_block_thread_desc,
                                          c_shuffle_block_buf);

            // make sure it's safe to read from LDS
            if constexpr(BlockSize == 256) { v1262_compute_barrier_4wave(); }
            else { block_sync_lds(); }

            // each block copy its data from LDS to global
            cde_block_copy_lds_and_global.Run(c_ds_desc_refs,
                                              c_ds_buf_refs,
                                              tie(c_grid_desc_mblock_mperblock_nblock_nperblock),
                                              tie(c_grid_buf));

            if constexpr(access_id < num_access - 1)
            {
                constexpr auto cde_lds_and_global_step = sfc_c_global.GetForwardStep(access_id);

