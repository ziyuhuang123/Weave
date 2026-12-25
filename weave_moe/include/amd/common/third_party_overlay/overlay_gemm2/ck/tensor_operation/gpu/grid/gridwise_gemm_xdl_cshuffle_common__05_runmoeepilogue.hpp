                // move on Ds
                static_for<0, NumDTensor_, 1>{}([&](auto i) {
                    cde_block_copy_lds_and_global.MoveSrcSliceWindow(
                        c_ds_desc_refs, i + I1, cde_lds_and_global_step);
                });

                // move on E
                cde_block_copy_lds_and_global.MoveDstSliceWindow(
                    tie(c_grid_desc_mblock_mperblock_nblock_nperblock),
                    I0,
                    cde_lds_and_global_step);
            }
        });
    }

    template <InMemoryDataOperationEnum CGlobalMemoryDataOperation,
              bool TransposeC,
              bool IsInputGemm,
              typename IndexType,
              typename BlockwiseGemmPipe,
              typename CGridDesc_MBlock_MPerBlock_NBlock_NPerBlock,
              typename DsGridDescriptor_MBlock_MPerBlock_NBlock_NPerBlock,
              typename CThreadBuffer,
              typename DsGridPointer,
              typename CDEElementwiseOperation>
    __device__ static void RunMoeEpilogue(BlockwiseGemmPipe& blockwise_gemm_pipeline,
                                          const CGridDesc_MBlock_MPerBlock_NBlock_NPerBlock&
                                              c_grid_desc_mblock_mperblock_nblock_nperblock,
                                          const DsGridDescriptor_MBlock_MPerBlock_NBlock_NPerBlock&
                                              ds_grid_desc_mblock_mperblock_nblock_nperblock,
                                          CThreadBuffer& c_thread_buf,
                                          index_t block_m_id,
                                          index_t block_n_id,
                                          void* p_shared,
                                          const index_t* p_sorted_token_ids,
                                          EDataType* p_c_grid,
                                          DsGridPointer& p_ds_grid,
                                          const CDEElementwiseOperation& cde_element_op,
                                          index_t problemTopK,
                                          index_t problemN)
    {

        static_assert(MXdlPerWave % CShuffleMXdlPerWavePerShuffle == 0 &&
                          NXdlPerWave % CShuffleNXdlPerWavePerShuffle == 0,
                      "wrong!");

        constexpr index_t MWave      = MPerBlock / (MXdlPerWave * MPerXdl);
        constexpr index_t NWave      = NPerBlock / (NXdlPerWave * NPerXdl);
        constexpr auto c_thread_desc = GetCThreadDescriptor<TransposeC, BlockwiseGemmPipe>();

        constexpr auto c_shuffle_block_desc_mblock_mperblock_nblock_nperblock =
            GetCShuffleBlockDescriptor_MBlock_MPerBlock_NBlock_NPerBlock(get_device_arch());
        auto c_shuffle_block_buf = make_dynamic_buffer<AddressSpaceEnum::Lds>(
            static_cast<CShuffleDataType*>(p_shared),
            c_shuffle_block_desc_mblock_mperblock_nblock_nperblock.GetElementSpaceSize());

        constexpr auto c_block_thread_desc = GetCBlockThreadDescriptor<
            TransposeC,
            BlockwiseGemmPipe,
            decltype(c_shuffle_block_desc_mblock_mperblock_nblock_nperblock)>();

        auto c_thread_copy_vgpr_to_lds =
            GetCThreadCopyVgprToLds<TransposeC>(blockwise_gemm_pipeline,
                                                c_thread_desc,
                                                c_block_thread_desc,
                                                ck::tensor_operation::element_wise::PassThrough{});

        const auto ds_grid_buf = generate_tuple(
            [&](auto i) {
                using DDataType       = remove_cvref_t<tuple_element_t<i.value, DsDataType>>;
                const DDataType* ptr_ = p_ds_grid[i];
                // hack logic here to support different kind of strides. todo fix it.
                // ascale t, 1; bscale E, N, 1, move ptr to E
                return make_dynamic_buffer<AddressSpaceEnum::Global>(
                    ptr_, ds_grid_desc_mblock_mperblock_nblock_nperblock[i].GetElementSpaceSize());
            },
            Number<NumDTensor>{});

        // tuple of reference to C/Ds tensor descriptors
        const auto c_ds_desc_refs = concat_tuple_of_reference(
            tie(c_shuffle_block_desc_mblock_mperblock_nblock_nperblock),
            generate_tie([&](auto i) -> const auto& // return type should be reference
                         { return ds_grid_desc_mblock_mperblock_nblock_nperblock[i]; },
                         Number<NumDTensor>{}));

        // tuple of reference to C/Ds tensor descriptors
        const auto c_ds_buf_refs = concat_tuple_of_reference(
            tie(c_shuffle_block_buf),
            generate_tie([&](auto i) -> const auto& // return type should be reference
                         { return ds_grid_buf[i]; },
                         Number<NumDTensor>{}));

        // tuple of starting index of C/Ds blockwise copy
        const auto idx_c_ds_block_begin =
            container_concat(make_tuple(make_multi_index(0, 0, 0, 0)),
                             generate_tuple(
                                 [&](auto) {
                                     return make_multi_index(block_m_id, 0, block_n_id, 0);
                                     // return make_multi_index(block_work_idx[I0], 0,
                                     // block_work_idx[I1], 0);
                                 },
                                 Number<NumDTensor>{}));

        const auto e_grid_desc_mblock_mperblock_nblock_nperblock =
            c_grid_desc_mblock_mperblock_nblock_nperblock;

        using CDEBlockTransferCluster =
            CShuffleBlockTransferClusterLengths_MBlock_MPerBlock_NBlock_NPerBlock;
        const auto EGlobalMemoryDataOperation = CGlobalMemoryDataOperation;
        constexpr index_t scatter_weight_idx =
            TransposeC ? 1 : 3; // IsInputGemm ? 1 : 1; // hack fix felix
        auto cde_block_copy_lds_and_global = ThreadGroupTensorSliceTransfer_v7r3_scatter<
            ThisThreadBlock,
            decltype(container_concat(make_tuple(CShuffleDataType{}), DsDataType{})),
            Tuple<EDataType>,
            decltype(c_ds_desc_refs),
            decltype(tie(e_grid_desc_mblock_mperblock_nblock_nperblock)),
            CDEElementwiseOperation,
            Sequence<static_cast<index_t>(EGlobalMemoryDataOperation)>, // FIXME: make Sequence
                                                                        // support arbitray type
            Sequence<1,
                     CShuffleMXdlPerWavePerShuffle * MWave * MPerXdl,
                     1,
                     CShuffleNXdlPerWavePerShuffle * NWave * NPerXdl>, // BlockSliceLengths,
            CDEBlockTransferCluster,
            Sequence<0, 1, 2, 3>, // typename ThreadClusterArrangeOrder,
            Sequence<0, 1, 2, 3>, // typename SrcDimAccessOrder,
            Sequence<0, 1, 2, 3>, // typename DstDimAccessOrder,
            3,                    // index_t SrcVectorDim,
            3,                    // index_t DstVectorDim,
            CDEShuffleBlockTransferScalarPerVectors,
            CShuffleBlockTransferScalarPerVector_NPerBlock,
            sequence_merge_t<
                Sequence<true>,
                uniform_sequence_gen_t<NumDTensor,
                                       false>>, // ThreadTransferSrcResetCoordinateAfterRunFlags
            Sequence<false>,                    // ThreadTransferDstResetCoordinateAfterRunFlags
            IndexType,
            1,                 // ScatterDim
            true,              // OutputScatter: false, only use scatter weights
            scatter_weight_idx // ScatterWeightIdx: ascale
            >{c_ds_desc_refs,
              idx_c_ds_block_begin,
              tie(e_grid_desc_mblock_mperblock_nblock_nperblock),
              make_tuple(make_multi_index(0, 0, block_n_id, 0)),
              cde_element_op};

        auto c_grid_buf = make_dynamic_buffer<AddressSpaceEnum::Global>(
            p_c_grid, c_grid_desc_mblock_mperblock_nblock_nperblock.GetElementSpaceSize());
        // space filling curve for threadwise C in VGPR
        constexpr auto sfc_c_vgpr =
            GetCThreadWiseSpaceFillingCurve<TransposeC, BlockwiseGemmPipe>();

        constexpr index_t num_access = sfc_c_vgpr.GetNumOfAccess();

        // space filling curve for shuffled blockwise C/D/E
        constexpr auto sfc_cde_block =
            SpaceFillingCurve<Sequence<1, MPerBlock, 1, NPerBlock>,
                              Sequence<0, 2, 1, 3>,
                              Sequence<1,
                                       CShuffleMXdlPerWavePerShuffle * MWave * MPerXdl,
                                       1,
                                       CShuffleNXdlPerWavePerShuffle * NWave * NPerXdl>>{};

        static_assert(num_access == sfc_cde_block.GetNumOfAccess(), "wrong!");
        constexpr auto EMThreads =
            CDEBlockTransferCluster{}.At(I0) * CDEBlockTransferCluster{}.At(I1);
        constexpr auto EMRepeats = CShuffleMXdlPerWavePerShuffle * MWave * MPerXdl / EMThreads;
        constexpr auto ENThreads =
            CDEBlockTransferCluster{}.At(I2) * CDEBlockTransferCluster{}.At(I3);
        static_for<0, num_access, 1>{}([&](auto access_id) {
            // make sure it's safe to write to LDS
            StaticallyIndexedArray<IndexType, EMRepeats> scatter_offsets;

            auto dstidx = sfc_cde_block.GetIndex(access_id);
            const index_t c_token_pos =
                block_m_id * MPerBlock + threadIdx.x / ENThreads * EMRepeats + dstidx(I1);
            static_for<0, EMRepeats, 1>{}([&](auto m0) {
                const index_t fused_token = p_sorted_token_ids[c_token_pos + m0];
                index_t token_offset      = fused_token & 0xffffff;
                if constexpr(IsInputGemm)
                {
                    token_offset = token_offset * problemTopK + (fused_token >> 24);
                }
                scatter_offsets(m0) = token_offset * problemN;
            });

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
                                              tie(e_grid_desc_mblock_mperblock_nblock_nperblock),
                                              tie(c_grid_buf),
                                              scatter_offsets);

            if constexpr(access_id < num_access - 1)
            {
                constexpr auto cde_lds_and_global_step = sfc_cde_block.GetForwardStep(access_id);

                // move on Ds
                static_for<0, NumDTensor, 1>{}([&](auto i) {
                    cde_block_copy_lds_and_global.MoveSrcSliceWindow(
                        c_ds_desc_refs, i + I1, cde_lds_and_global_step);
                });

                // move on E
                cde_block_copy_lds_and_global.MoveDstSliceWindow(
                    tie(e_grid_desc_mblock_mperblock_nblock_nperblock),
                    I0,
                    cde_lds_and_global_step);
            }
        });
    }
};

} // namespace ck
