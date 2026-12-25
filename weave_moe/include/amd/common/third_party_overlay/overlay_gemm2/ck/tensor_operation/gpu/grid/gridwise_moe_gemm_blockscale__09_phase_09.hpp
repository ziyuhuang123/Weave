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

        // shuffle C and write out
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
};

} // namespace ck
